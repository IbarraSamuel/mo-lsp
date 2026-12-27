"""Single unified CoreIR compile-time interpreter (`CoreInterpreter`).

Evaluates `CoreRegion` / `CoreBlock` / `CoreOp` from EITHER a memory-mapped
`.mojoc` `FrozenBaseImage` OR a source-lowered `CoreModule` through the exact
same execution path (`CoreIrSource` trait) with ZERO `mojo_source` vs
`mojoc_bytecode` branches and ZERO hardcoded stdlib method names.

# upstream: Mojo/lib/Interpreter/BytecodeInterpreter.cpp
# upstream: Mojo/lib/Interpreter/InterpreterState.cpp
# upstream: Mojo/lib/Interpreter/ParametricInterpreterState.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisStatus,
    CancelToken,
    DeclId,
    DiagId,
    Diagnostic,
    FileId,
    INVALID_RAW_ID,
    IndeterminateReason,
    ModuleId,
    Severity,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    ArgSpec,
    BlockId,
    CoreBlock,
    CoreDecl,
    CoreDeclKind,
    CoreDialect,
    CoreModule,
    CoreOp,
    CoreOpKind,
    CoreRegion,
    CoreTypeKind,
    CoreTypeRecord,
    DECL_FLAG_EXTERNAL,
    FieldSpec,
    OpId,
    OriginRef,
    ParamExprId,
    ParamExprNode,
    ParamExprStore,
    ParamOpKind,
    ParamSpec,
    RegionId,
    ValueId,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.query_db import FuelConfig, FuelCounter

from .builtins import (
    DTYPE_CODE_BFLOAT16,
    DTYPE_CODE_BOOL,
    DTYPE_CODE_FLOAT16,
    DTYPE_CODE_FLOAT32,
    DTYPE_CODE_FLOAT4_E2M1FN,
    DTYPE_CODE_FLOAT64,
    DTYPE_CODE_FLOAT6_E2M3FN,
    DTYPE_CODE_FLOAT6_E3M2FN,
    DTYPE_CODE_FLOAT8_E3M4,
    DTYPE_CODE_FLOAT8_E4M3FN,
    DTYPE_CODE_FLOAT8_E4M3FNUZ,
    DTYPE_CODE_FLOAT8_E5M2,
    DTYPE_CODE_FLOAT8_E5M2FNUZ,
    DTYPE_CODE_FLOAT8_E8M0FNU,
    DTYPE_CODE_INDEX,
    DTYPE_CODE_INT128,
    DTYPE_CODE_INT16,
    DTYPE_CODE_INT256,
    DTYPE_CODE_INT32,
    DTYPE_CODE_INT64,
    DTYPE_CODE_INT8,
    DTYPE_CODE_INVALID,
    DTYPE_CODE_UINDEX,
    DTYPE_CODE_UINT1,
    DTYPE_CODE_UINT128,
    DTYPE_CODE_UINT16,
    DTYPE_CODE_UINT2,
    DTYPE_CODE_UINT256,
    DTYPE_CODE_UINT32,
    DTYPE_CODE_UINT4,
    DTYPE_CODE_UINT64,
    DTYPE_CODE_UINT8,
    BuiltinResult,
    eval_array_get,
    eval_array_repeat,
    eval_array_replace,
    eval_builtin_op,
    eval_simd_shuffle,
    eval_simd_splat,
)
from .ffi import (
    ComptimeFFIAllowlist,
    ComptimeFFIPolicy,
    FFIResult,
    dispatch_comptime_ffi,
)
from .memory import ComptimeMemory, SlotId
from .symbolic import eval_param_expr
from .value import ComptimeStructVal, ComptimeValue, ComptimeValueKind, ComptimeValueStore


comptime DEFAULT_LOOP_UNROLL_WARN_THRESHOLD: UInt64 = UInt64(1024)
comptime _MAX_PARAM_EXPR_LIFT_DEPTH: Int = 64

# Control-flow transfer signals matching BytecodeInterpreter.cpp.
comptime _FLOW_NEXT: UInt8 = UInt8(0)
comptime _FLOW_RETURN: UInt8 = UInt8(1)
comptime _FLOW_YIELD: UInt8 = UInt8(2)
comptime _FLOW_BREAK: UInt8 = UInt8(3)
comptime _FLOW_CONTINUE: UInt8 = UInt8(4)
comptime _FLOW_RAISE: UInt8 = UInt8(5)
comptime _FLOW_STOP: UInt8 = UInt8(6)


def _trim_ascii(s: String) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and (bs[lo] == 32 or bs[lo] == 9):
        lo += 1
    while hi > lo and (bs[hi - 1] == 32 or bs[hi - 1] == 9):
        hi -= 1
    return String(StringSpan(unsafe_from_utf8=bs[lo:hi]))


def _parse_nonneg_int(s: String) -> Int:
    var t = _trim_ascii(s)
    var bs = t.as_bytes()
    if len(bs) == 0:
        return -1
    var acc = 0
    for i in range(len(bs)):
        var b = bs[i]
        if b < 48 or b > 57:
            return -1
        if acc > 1_000_000:
            return -1
        acc = acc * 10 + Int(b - 48)
    return acc


def _dtype_code_from_name(raw_name: String) -> UInt64:
    var n = _trim_ascii(raw_name)
    if n.startswith("DType."):
        var stripped = String(StringSpan(unsafe_from_utf8=n.as_bytes()[6:]))
        n = stripped^
    if n == "bool":
        return DTYPE_CODE_BOOL
    if n == "int" or n == "index" or n == "Int":
        return DTYPE_CODE_INDEX
    if n == "uint" or n == "uindex" or n == "UInt":
        return DTYPE_CODE_UINDEX
    if n == "uint1" or n == "UInt1":
        return DTYPE_CODE_UINT1
    if n == "uint2" or n == "UInt2":
        return DTYPE_CODE_UINT2
    if n == "uint4" or n == "UInt4":
        return DTYPE_CODE_UINT4
    if n == "uint8" or n == "UInt8" or n == "ui8" or n == "Byte":
        return DTYPE_CODE_UINT8
    if n == "int8" or n == "Int8" or n == "si8":
        return DTYPE_CODE_INT8
    if n == "uint16" or n == "UInt16" or n == "ui16":
        return DTYPE_CODE_UINT16
    if n == "int16" or n == "Int16" or n == "si16":
        return DTYPE_CODE_INT16
    if n == "uint32" or n == "UInt32" or n == "ui32":
        return DTYPE_CODE_UINT32
    if n == "int32" or n == "Int32" or n == "si32":
        return DTYPE_CODE_INT32
    if n == "uint64" or n == "UInt64" or n == "ui64":
        return DTYPE_CODE_UINT64
    if n == "int64" or n == "Int64" or n == "si64":
        return DTYPE_CODE_INT64
    if n == "uint128" or n == "UInt128" or n == "ui128":
        return DTYPE_CODE_UINT128
    if n == "int128" or n == "Int128" or n == "si128":
        return DTYPE_CODE_INT128
    if n == "uint256" or n == "UInt256" or n == "ui256":
        return DTYPE_CODE_UINT256
    if n == "int256" or n == "Int256" or n == "si256":
        return DTYPE_CODE_INT256
    if n == "float4_e2m1fn" or n == "Float4_e2m1fn":
        return DTYPE_CODE_FLOAT4_E2M1FN
    if n == "float6_e2m3fn" or n == "Float6_e2m3fn":
        return DTYPE_CODE_FLOAT6_E2M3FN
    if n == "float6_e3m2fn" or n == "Float6_e3m2fn":
        return DTYPE_CODE_FLOAT6_E3M2FN
    if n == "float8_e8m0fnu" or n == "Float8_e8m0fnu":
        return DTYPE_CODE_FLOAT8_E8M0FNU
    if n == "float8_e3m4" or n == "Float8_e3m4":
        return DTYPE_CODE_FLOAT8_E3M4
    if n == "float8_e4m3fn" or n == "Float8_e4m3fn":
        return DTYPE_CODE_FLOAT8_E4M3FN
    if n == "float8_e4m3fnuz" or n == "Float8_e4m3fnuz":
        return DTYPE_CODE_FLOAT8_E4M3FNUZ
    if n == "float8_e5m2" or n == "Float8_e5m2":
        return DTYPE_CODE_FLOAT8_E5M2
    if n == "float8_e5m2fnuz" or n == "Float8_e5m2fnuz":
        return DTYPE_CODE_FLOAT8_E5M2FNUZ
    if n == "float16" or n == "Float16" or n == "f16":
        return DTYPE_CODE_FLOAT16
    if n == "bfloat16" or n == "BFloat16" or n == "bf16":
        return DTYPE_CODE_BFLOAT16
    if n == "float32" or n == "Float32" or n == "f32":
        return DTYPE_CODE_FLOAT32
    if n == "float64" or n == "Float64" or n == "f64":
        return DTYPE_CODE_FLOAT64
    return DTYPE_CODE_INVALID


def _parse_dtype_code_from_type_str(tstr: String) -> UInt64:
    var t = _trim_ascii(tstr)
    if t == "Bool":
        return DTYPE_CODE_BOOL
    if t.startswith("SIMD[") and t.endswith("]"):
        var inner = String(StringSpan(unsafe_from_utf8=t.as_bytes()[5 : len(t.as_bytes()) - 1]))
        if case .some(comma) = inner.find(","):
            return _dtype_code_from_name(String(StringSpan(unsafe_from_utf8=inner.as_bytes()[:comma])))
        return _dtype_code_from_name(inner)
    if t.startswith("Scalar[") and t.endswith("]"):
        var inner = String(StringSpan(unsafe_from_utf8=t.as_bytes()[7 : len(t.as_bytes()) - 1]))
        return _dtype_code_from_name(inner)
    return _dtype_code_from_name(t)


def _parse_simd_width_from_type_str(tstr: String) -> Int:
    var t = _trim_ascii(tstr)
    if t.startswith("SIMD[") and t.endswith("]"):
        var inner = String(StringSpan(unsafe_from_utf8=t.as_bytes()[5 : len(t.as_bytes()) - 1]))
        if case .some(comma) = inner.find(","):
            return _parse_nonneg_int(String(StringSpan(unsafe_from_utf8=inner.as_bytes()[comma + 1 :])))
    if t.startswith("Scalar["):
        return 1
    return -1


def _parse_array_len_from_type_str(tstr: String) -> Int:
    var t = _trim_ascii(tstr)
    if t.startswith("InlineArray[") and t.endswith("]"):
        var inner = String(StringSpan(unsafe_from_utf8=t.as_bytes()[12 : len(t.as_bytes()) - 1]))
        if case .some(comma) = inner.rfind(","):
            return _parse_nonneg_int(String(StringSpan(unsafe_from_utf8=inner.as_bytes()[comma + 1 :])))
    if t.startswith("array<") and t.endswith(">"):
        var inner = String(StringSpan(unsafe_from_utf8=t.as_bytes()[6 : len(t.as_bytes()) - 1]))
        if case .some(comma) = inner.find(","):
            return _parse_nonneg_int(String(StringSpan(unsafe_from_utf8=inner.as_bytes()[:comma])))
    return -1


# ===-----------------------------------------------------------------------===#
# Configuration & result types
# ===-----------------------------------------------------------------------===#


struct InterpConfig(Copyable, Movable):
    """Configuration for compile-time CoreIR interpretation."""

    var fuel: FuelConfig
    var target_triple: String
    var defines: Dict[String, String]
    var ffi_policy: ComptimeFFIPolicy
    var loop_unroll_warn_threshold: UInt64
    var allowlist: ComptimeFFIAllowlist
    var cancel_token: CancelToken
    var mojo_version_major: Int64
    var mojo_version_minor: Int64
    var mojo_version_patch: Int64

    def __init__(
        out self,
        fuel: FuelConfig = FuelConfig.default(),
        target_triple: String = "x86_64-unknown-linux-gnu",
        defines: Dict[String, String] = Dict[String, String](),
        ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.DISABLED_CLI,
        loop_unroll_warn_threshold: UInt64 = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
        allowlist: ComptimeFFIAllowlist = ComptimeFFIAllowlist(),
        cancel_token: CancelToken = CancelToken.none(),
        mojo_version_major: Int64 = 1,
        mojo_version_minor: Int64 = 3,
        mojo_version_patch: Int64 = 0,
    ):
        self.fuel = fuel
        self.target_triple = target_triple
        self.defines = defines.copy()
        self.ffi_policy = ffi_policy
        self.loop_unroll_warn_threshold = loop_unroll_warn_threshold
        self.allowlist = allowlist.copy()
        self.cancel_token = cancel_token.copy()
        self.mojo_version_major = mojo_version_major
        self.mojo_version_minor = mojo_version_minor
        self.mojo_version_patch = mojo_version_patch

    @staticmethod
    def default_cli(
        allow_comptime_ffi: Bool = False,
        target_triple: String = "x86_64-unknown-linux-gnu",
        defines: Dict[String, String] = Dict[String, String](),
        loop_unroll_warn_threshold: UInt64 = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
        fuel: FuelConfig = FuelConfig.default(),
        cancel_token: CancelToken = CancelToken.none(),
    ) -> Self:
        var policy = (
            ComptimeFFIPolicy.ALLOW_CLI
            if allow_comptime_ffi
            else ComptimeFFIPolicy.DISABLED_CLI
        )
        return Self(
            fuel=fuel,
            target_triple=target_triple,
            defines=defines,
            ffi_policy=policy,
            loop_unroll_warn_threshold=loop_unroll_warn_threshold,
            allowlist=ComptimeFFIAllowlist(),
            cancel_token=cancel_token,
        )

    @staticmethod
    def default_lsp(
        target_triple: String = "x86_64-unknown-linux-gnu",
        defines: Dict[String, String] = Dict[String, String](),
        loop_unroll_warn_threshold: UInt64 = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD,
        fuel: FuelConfig = FuelConfig.default(),
        cancel_token: CancelToken = CancelToken.none(),
    ) -> Self:
        """Create an LSP config with comptime FFI unconditionally disabled."""
        return Self(
            fuel=fuel,
            target_triple=target_triple,
            defines=defines,
            ffi_policy=ComptimeFFIPolicy.DISABLED_LSP,
            loop_unroll_warn_threshold=loop_unroll_warn_threshold,
            allowlist=ComptimeFFIAllowlist(),
            cancel_token=cancel_token,
        )


struct InterpResult(Copyable, Movable):
    """Self-contained outcome of evaluating a declaration or CoreIR region."""

    var value: ComptimeValue
    var values: ComptimeValueStore
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var diagnostics: List[Diagnostic]
    var steps: UInt64
    var bytes_used: UInt64

    def __init__(
        out self,
        value: ComptimeValue = ComptimeValue.unit(),
        var values: ComptimeValueStore = ComptimeValueStore(),
        status: AnalysisStatus = AnalysisStatus.KNOWN,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        var diagnostics: List[Diagnostic] = List[Diagnostic](),
        steps: UInt64 = UInt64(0),
        bytes_used: UInt64 = UInt64(0),
    ):
        self.value = value
        self.values = values^
        self.status = status
        self.reason = reason
        self.diagnostics = diagnostics^
        self.steps = steps
        self.bytes_used = bytes_used

    @always_inline
    def is_known(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_failed(self) -> Bool:
        return self.status == AnalysisStatus.FAILED

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE

    def error_count(self) -> Int:
        var count = 0
        for i in range(len(self.diagnostics)):
            if self.diagnostics[i].severity == Severity.ERROR:
                count += 1
        return count

    def warning_count(self) -> Int:
        var count = 0
        for i in range(len(self.diagnostics)):
            if self.diagnostics[i].severity == Severity.WARNING:
                count += 1
        return count

    def has_warnings(self) -> Bool:
        return self.warning_count() > 0


# ===-----------------------------------------------------------------------===#
# Unified CoreIR read interface (zero source-vs-bytecode branching)
# ===-----------------------------------------------------------------------===#


trait CoreIrSource(Copyable):
    """Read-only view over CoreIR tables shared by `FrozenBaseImage` and `CoreModule`."""

    def get_decl(self, id: DeclId) -> Optional[CoreDecl]: ...
    def get_param(self, idx: UInt32) -> Optional[ParamSpec]: ...
    def get_arg(self, idx: UInt32) -> Optional[ArgSpec]: ...
    def get_field(self, idx: UInt32) -> Optional[FieldSpec]: ...
    def get_region(self, id: RegionId) -> Optional[CoreRegion]: ...
    def get_block(self, id: BlockId) -> Optional[CoreBlock]: ...
    def get_op(self, id: OpId) -> Optional[CoreOp]: ...
    def get_operand(self, idx: UInt32) -> ValueId: ...
    def get_result_value(self, idx: UInt32) -> ValueId: ...
    def get_block_arg(self, idx: UInt32) -> ValueId: ...
    def get_block_op(self, idx: UInt32) -> OpId: ...
    def get_region_block(self, idx: UInt32) -> BlockId: ...
    def get_op_region(self, idx: UInt32) -> RegionId: ...
    def get_value_type(self, id: ValueId) -> TypeId: ...
    def get_str(self, sym: SymId) -> String: ...
    def get_param_expr(self, id: ParamExprId) -> Optional[ParamExprNode]: ...
    def get_param_expr_arg(self, idx: UInt32) -> ParamExprId: ...
    def get_type_record(self, id: TypeId) -> Optional[CoreTypeRecord]: ...
    def get_type_child(self, idx: UInt32) -> TypeId: ...
    def get_type_param_arg(self, idx: UInt32) -> ParamExprId: ...
    def format_type(self, id: TypeId) -> String: ...
    def lookup_decl_by_name(self, name: String) -> Optional[DeclId]: ...


struct BaseImageIrView(Copyable, CoreIrSource, Movable):
    """Zero-copy `CoreIrSource` adapter over a memory-mapped `FrozenBaseImage`."""

    var image: FrozenBaseImage

    def __init__(out self, image: FrozenBaseImage):
        self.image = image

    def get_decl(self, id: DeclId) -> Optional[CoreDecl]:
        var opt = self.image.decl_record(id.raw)
        if not opt:
            return None
        var r = opt.unsafe_value()
        return Optional(
            CoreDecl(
                decl_id=DeclId(r.decl_id),
                kind=CoreDeclKind(r.kind),
                visibility=r.visibility,
                reserved=r.reserved0,
                flags=r.flags,
                name=SymId(r.name_sym),
                qualified_name=SymId(r.qualified_name_sym),
                module_id=ModuleId(r.module_id),
                parent_decl=DeclId(r.parent_decl),
                type_id=TypeId(r.type_id),
                return_type=TypeId(r.return_type),
                raises_type=TypeId(r.raises_type),
                value_expr=ParamExprId(r.value_expr),
                param_start=r.param_start,
                param_count=r.param_count,
                arg_start=r.arg_start,
                arg_count=r.arg_count,
                field_start=r.field_start,
                field_count=r.field_count,
                constraint_start=r.constraint_start,
                constraint_count=r.constraint_count,
                conformance_start=r.conformance_start,
                conformance_count=r.conformance_count,
                body_region=RegionId(r.body_region),
                span_start=r.span_start,
                span_end=r.span_end,
                file_id=FileId(r.file_id),
            )
        )

    def get_param(self, idx: UInt32) -> Optional[ParamSpec]:
        var ps = self.image.params()
        var i = Int(idx)
        if i < 0 or i >= len(ps):
            return None
        var r = ps[i]
        return Optional(
            ParamSpec(
                name=SymId(r.name_sym),
                type_id=TypeId(r.type_id),
                default_expr=ParamExprId(r.default_expr),
                origin=OriginRef(r.origin_raw),
                flags=r.flags,
                index=r.index,
                constraint_start=r.constraint_start,
                constraint_count=r.constraint_count,
            )
        )

    def get_arg(self, idx: UInt32) -> Optional[ArgSpec]:
        var ars = self.image.args()
        var i = Int(idx)
        if i < 0 or i >= len(ars):
            return None
        var r = ars[i]
        return Optional(
            ArgSpec(
                name=SymId(r.name_sym),
                type_id=TypeId(r.type_id),
                convention=ArgConvention(r.convention),
                flags=r.flags,
                reserved=r.reserved,
                origin=OriginRef(r.origin_raw),
                default_expr=ParamExprId(r.default_expr),
                index=r.index,
            )
        )

    def get_field(self, idx: UInt32) -> Optional[FieldSpec]:
        var fs = self.image.fields()
        var i = Int(idx)
        if i < 0 or i >= len(fs):
            return None
        var r = fs[i]
        return Optional(
            FieldSpec(
                name=SymId(r.name_sym),
                type_id=TypeId(r.type_id),
                default_expr=ParamExprId(r.default_expr),
                origin=OriginRef(r.origin_raw),
                offset_index=r.offset_index,
                flags=r.flags,
            )
        )

    def get_region(self, id: RegionId) -> Optional[CoreRegion]:
        var opt = self.image.region_record(id.raw)
        if not opt:
            return None
        var r = opt.unsafe_value()
        return Optional(
            CoreRegion(
                parent_op=OpId(r.parent_op),
                parent_decl=DeclId(r.parent_decl),
                block_start=r.block_start,
                block_count=r.block_count,
            )
        )

    def get_block(self, id: BlockId) -> Optional[CoreBlock]:
        var opt = self.image.block_record(id.raw)
        if not opt:
            return None
        var r = opt.unsafe_value()
        return Optional(
            CoreBlock(
                arg_start=r.arg_start,
                arg_count=r.arg_count,
                op_start=r.op_start,
                op_count=r.op_count,
            )
        )

    def get_op(self, id: OpId) -> Optional[CoreOp]:
        var opt = self.image.op_record(id.raw)
        if not opt:
            return None
        var r = opt.unsafe_value()
        return Optional(
            CoreOp(
                kind=CoreOpKind(r.kind),
                dialect=CoreDialect(r.dialect),
                flags=r.flags,
                type_id=TypeId(r.type_id),
                origin=OriginRef(r.origin_raw),
                callee_decl=DeclId(r.callee_decl),
                name_sym=SymId(r.name_sym),
                param_expr=ParamExprId(r.param_expr),
                operand_start=r.operand_start,
                operand_count=r.operand_count,
                result_start=r.result_start,
                result_count=r.result_count,
                region_start=r.region_start,
                region_count=r.region_count,
                span_start=r.span_start,
                span_end=r.span_end,
                reserved0=r.reserved0,
                reserved1=r.reserved1,
            )
        )

    def get_operand(self, idx: UInt32) -> ValueId:
        var s = self.image.operands()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return ValueId.INVALID
        return ValueId(s[i])

    def get_result_value(self, idx: UInt32) -> ValueId:
        var s = self.image.result_values()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return ValueId.INVALID
        return ValueId(s[i])

    def get_block_arg(self, idx: UInt32) -> ValueId:
        var s = self.image.block_args()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return ValueId.INVALID
        return ValueId(s[i])

    def get_block_op(self, idx: UInt32) -> OpId:
        var s = self.image.block_ops()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return OpId.INVALID
        return OpId(s[i])

    def get_region_block(self, idx: UInt32) -> BlockId:
        var s = self.image.region_blocks()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return BlockId.INVALID
        return BlockId(s[i])

    def get_op_region(self, idx: UInt32) -> RegionId:
        var s = self.image.op_regions()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return RegionId.INVALID
        return RegionId(s[i])

    def get_value_type(self, id: ValueId) -> TypeId:
        var s = self.image.value_types()
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(s):
            return TypeId.INVALID
        return TypeId(s[i])

    def get_str(self, sym: SymId) -> String:
        return String(self.image.get_str(sym))

    def get_param_expr(self, id: ParamExprId) -> Optional[ParamExprNode]:
        var opt = self.image.param_expr_record(id.raw)
        if not opt:
            return None
        var r = opt.unsafe_value()
        return Optional(
            ParamExprNode(
                op=ParamOpKind(r.op),
                flags=r.flags,
                sym_id=r.sym_id,
                decl_id=r.decl_id,
                arg_start=r.arg_start,
                arg_count=r.arg_count,
                aux=r.aux,
                payload=r.payload,
            )
        )

    def get_param_expr_arg(self, idx: UInt32) -> ParamExprId:
        var s = self.image.param_expr_args()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return ParamExprId.INVALID
        return ParamExprId(s[i])

    def get_type_record(self, id: TypeId) -> Optional[CoreTypeRecord]:
        var opt = self.image.type_record(id.raw)
        if not opt:
            return None
        var r = opt.unsafe_value()
        return Optional(
            CoreTypeRecord(
                kind=CoreTypeKind(r.kind),
                flags=r.flags,
                decl_id=r.decl_id,
                name_sym=r.name_sym,
                primary_type=r.primary_type,
                origin=OriginRef(r.origin_raw),
                param_expr=r.param_expr,
                child_start=r.child_start,
                child_count=r.child_count,
                param_start=r.param_start,
                param_count=r.param_count,
                aux=r.aux,
                reserved=r.reserved,
            )
        )

    def get_type_child(self, idx: UInt32) -> TypeId:
        var s = self.image.type_children()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return TypeId.INVALID
        return TypeId(s[i])

    def get_type_param_arg(self, idx: UInt32) -> ParamExprId:
        var s = self.image.type_param_args()
        var i = Int(idx)
        if i < 0 or i >= len(s):
            return ParamExprId.INVALID
        return ParamExprId(s[i])

    def format_type(self, id: TypeId) -> String:
        return self.image.format_type(id.raw)

    def lookup_decl_by_name(self, name: String) -> Optional[DeclId]:
        var hits = self.image.lookup_decls_by_name_global(name)
        if len(hits) == 0:
            return None
        return Optional(hits[0])


struct CoreModuleIrView[o: Origin](Copyable, CoreIrSource, Movable):
    """Zero-copy `CoreIrSource` adapter over an in-memory `CoreModule`."""

    var _ptr: ImmPointer[CoreModule, Self.o]

    def __init__(out self, ref[Self.o] module: CoreModule):
        self._ptr = ImmPointer(to=module)

    def get_decl(self, id: DeclId) -> Optional[CoreDecl]:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].decls):
            return None
        return Optional(self._ptr[].decls[i])

    def get_param(self, idx: UInt32) -> Optional[ParamSpec]:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].params):
            return None
        return Optional(self._ptr[].params[i])

    def get_arg(self, idx: UInt32) -> Optional[ArgSpec]:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].args):
            return None
        return Optional(self._ptr[].args[i])

    def get_field(self, idx: UInt32) -> Optional[FieldSpec]:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].fields):
            return None
        return Optional(self._ptr[].fields[i])

    def get_region(self, id: RegionId) -> Optional[CoreRegion]:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].regions):
            return None
        return Optional(self._ptr[].regions[i])

    def get_block(self, id: BlockId) -> Optional[CoreBlock]:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].blocks):
            return None
        return Optional(self._ptr[].blocks[i])

    def get_op(self, id: OpId) -> Optional[CoreOp]:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].ops):
            return None
        return Optional(self._ptr[].ops[i])

    def get_operand(self, idx: UInt32) -> ValueId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].operands):
            return ValueId.INVALID
        return self._ptr[].operands[i]

    def get_result_value(self, idx: UInt32) -> ValueId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].result_values):
            return ValueId.INVALID
        return self._ptr[].result_values[i]

    def get_block_arg(self, idx: UInt32) -> ValueId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].block_args):
            return ValueId.INVALID
        return self._ptr[].block_args[i]

    def get_block_op(self, idx: UInt32) -> OpId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].block_ops):
            return OpId.INVALID
        return self._ptr[].block_ops[i]

    def get_region_block(self, idx: UInt32) -> BlockId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].region_blocks):
            return BlockId.INVALID
        return self._ptr[].region_blocks[i]

    def get_op_region(self, idx: UInt32) -> RegionId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].op_regions):
            return RegionId.INVALID
        return self._ptr[].op_regions[i]

    def get_value_type(self, id: ValueId) -> TypeId:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].value_types):
            return TypeId.INVALID
        return self._ptr[].value_types[i]

    def get_str(self, sym: SymId) -> String:
        if not sym.is_valid():
            return String("")
        return self._ptr[].strings.resolve(sym)

    def get_param_expr(self, id: ParamExprId) -> Optional[ParamExprNode]:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].param_exprs.nodes):
            return None
        return Optional(self._ptr[].param_exprs.nodes[i])

    def get_param_expr_arg(self, idx: UInt32) -> ParamExprId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].param_exprs.args):
            return ParamExprId.INVALID
        return self._ptr[].param_exprs.args[i]

    def get_type_record(self, id: TypeId) -> Optional[CoreTypeRecord]:
        var i = Int(id.raw)
        if not id.is_valid() or i < 0 or i >= len(self._ptr[].types.records):
            return None
        return Optional(self._ptr[].types.records[i])

    def get_type_child(self, idx: UInt32) -> TypeId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].types.children):
            return TypeId.INVALID
        return self._ptr[].types.children[i]

    def get_type_param_arg(self, idx: UInt32) -> ParamExprId:
        var i = Int(idx)
        if i < 0 or i >= len(self._ptr[].types.param_args):
            return ParamExprId.INVALID
        return self._ptr[].types.param_args[i]

    def format_type(self, id: TypeId) -> String:
        return self._ptr[].types.format_type(id, self._ptr[].strings)

    def lookup_decl_by_name(self, name: String) -> Optional[DeclId]:
        for i in range(len(self._ptr[].decls)):
            var d = self._ptr[].decls[i]
            if self.get_str(d.name) == name:
                return Optional(d.decl_id)
        return None


# ===-----------------------------------------------------------------------===#
# Call frame & control flow state
# ===-----------------------------------------------------------------------===#


struct _CallFrame(Copyable, Movable):
    var decl_id: DeclId
    var env: Dict[UInt32, ComptimeValue]
    var param_env: List[ComptimeValue]
    var named_params: Dict[String, ComptimeValue]

    def __init__(out self, decl_id: DeclId = DeclId.INVALID):
        self.decl_id = decl_id
        self.env = Dict[UInt32, ComptimeValue]()
        self.param_env = List[ComptimeValue]()
        self.named_params = Dict[String, ComptimeValue]()


@fieldwise_init
struct _FlowOutcome(Equatable, TrivialRegisterPassable):
    var signal: UInt8
    var value: ComptimeValue

    @staticmethod
    def next(value: ComptimeValue = ComptimeValue.unit()) -> Self:
        return Self(_FLOW_NEXT, value)

    @staticmethod
    def ret(value: ComptimeValue) -> Self:
        return Self(_FLOW_RETURN, value)

    @staticmethod
    def yld(value: ComptimeValue) -> Self:
        return Self(_FLOW_YIELD, value)

    @staticmethod
    def brk(value: ComptimeValue = ComptimeValue.unit()) -> Self:
        return Self(_FLOW_BREAK, value)

    @staticmethod
    def cont() -> Self:
        return Self(_FLOW_CONTINUE, ComptimeValue.unit())

    @staticmethod
    def stop() -> Self:
        return Self(_FLOW_STOP, ComptimeValue.unit())


# ===-----------------------------------------------------------------------===#
# CoreInterpreter
# ===-----------------------------------------------------------------------===#


struct CoreInterpreter(Copyable, Movable):
    """Single compile-time evaluator over `CoreRegion`/`CoreBlock`/`CoreOp`.

    # upstream: Mojo/lib/Interpreter/BytecodeInterpreter.cpp
    # upstream: Mojo/lib/Interpreter/ParametricInterpreterState.cpp
    """

    var config: InterpConfig
    var fuel: FuelCounter
    var values: ComptimeValueStore
    var memory: ComptimeMemory
    var frames: List[_CallFrame]
    var diagnostics: List[Diagnostic]
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var _next_diag_id: UInt32
    var _current_file: String

    def __init__(out self, config: InterpConfig = InterpConfig()):
        self.config = config.copy()
        self.fuel = FuelCounter(
            config=self.config.fuel,
            cancel_token=self.config.cancel_token,
        )
        self.values = ComptimeValueStore()
        self.memory = ComptimeMemory()
        self.frames = List[_CallFrame]()
        self.diagnostics = List[Diagnostic]()
        self.status = AnalysisStatus.KNOWN
        self.reason = IndeterminateReason.NONE
        self._next_diag_id = UInt32(1)
        self._current_file = String("<comptime>")

    def _reset_run(mut self):
        self.fuel = FuelCounter(
            config=self.config.fuel,
            cancel_token=self.config.cancel_token,
        )
        self.values.clear()
        self.memory.reset()
        self.frames.clear()
        self.diagnostics.clear()
        self.status = AnalysisStatus.KNOWN
        self.reason = IndeterminateReason.NONE
        self._next_diag_id = UInt32(1)

    def _span_for_op(self, op: CoreOp) -> TextSpan:
        return TextSpan(
            file_path=self._current_file,
            start_byte=op.span_start,
            end_byte=op.span_end,
            line=UInt32(1),
            col=UInt32(1),
        )

    def _emit_diag(
        mut self,
        severity: Severity,
        code: String,
        message: String,
        span: TextSpan,
        depends_on_indeterminate: Bool = False,
    ) -> DiagId:
        var id = DiagId(self._next_diag_id)
        self._next_diag_id += UInt32(1)
        self.diagnostics.append(
            Diagnostic(
                id=id,
                severity=severity,
                code=code,
                message=message,
                span=span,
                depends_on_indeterminate=depends_on_indeterminate,
            )
        )
        return id

    def _trip_fuel_or_cancel(
        mut self, r: IndeterminateReason, span: TextSpan
    ) -> ComptimeValue:
        if r == IndeterminateReason.CANCELLED:
            self.status = AnalysisStatus.INDETERMINATE
            self.reason = IndeterminateReason.CANCELLED
            return ComptimeValue.indeterminate(IndeterminateReason.CANCELLED)
        var msg = self.fuel.diagnostic_msg
        if msg.byte_length() == 0:
            msg = String("evaluation limit exceeded")
        var did = self._emit_diag(
            Severity.ERROR, String("E_FUEL_EXHAUSTED"), msg, span
        )
        self.status = AnalysisStatus.INDETERMINATE
        self.reason = IndeterminateReason.FUEL_EXHAUSTED
        return ComptimeValue.indeterminate(
            IndeterminateReason.FUEL_EXHAUSTED, did
        )

    def _trip_failed(
        mut self, code: String, message: String, span: TextSpan
    ) -> ComptimeValue:
        var did = self._emit_diag(Severity.ERROR, code, message, span)
        self.status = AnalysisStatus.FAILED
        self.reason = IndeterminateReason.NONE
        return ComptimeValue.indeterminate(IndeterminateReason.UPSTREAM_ERROR, did)

    def _trip_indeterminate(
        mut self,
        reason: IndeterminateReason,
        diag_id: DiagId = DiagId.INVALID,
    ) -> ComptimeValue:
        self.status = AnalysisStatus.INDETERMINATE
        self.reason = reason
        return ComptimeValue.indeterminate(reason, diag_id)

    def _consume_step(mut self, span: TextSpan) -> Optional[ComptimeValue]:
        var r = self.fuel.consume(UInt64(1))
        if r != IndeterminateReason.NONE:
            return Optional(self._trip_fuel_or_cancel(r, span))
        return None

    def _finish(self, val: ComptimeValue) -> InterpResult:
        var final_status = self.status
        var final_reason = self.reason
        if final_status == AnalysisStatus.KNOWN and val.is_indeterminate():
            final_status = AnalysisStatus.INDETERMINATE
            final_reason = val.as_reason()
        elif final_status == AnalysisStatus.KNOWN and val.is_symbolic():
            final_status = AnalysisStatus.INDETERMINATE
            final_reason = IndeterminateReason.SYMBOLIC_PARAM
        return InterpResult(
            value=val,
            values=self.values.copy(),
            status=final_status,
            reason=final_reason,
            diagnostics=self.diagnostics.copy(),
            steps=self.fuel.steps,
            bytes_used=self.fuel.bytes_used,
        )

    # -- Frame SSA helpers --

    def _bind_value(mut self, vid: ValueId, val: ComptimeValue):
        if not vid.is_valid() or len(self.frames) == 0:
            return
        self.frames[len(self.frames) - 1].env[vid.raw] = val

    def _lookup_value(self, vid: ValueId) -> ComptimeValue:
        if not vid.is_valid() or len(self.frames) == 0:
            return ComptimeValue.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP
            )
        var top = len(self.frames) - 1
        if case .some(v) = self.frames[top].env.find(vid.raw):
            return v
        return ComptimeValue.indeterminate(IndeterminateReason.UNSUPPORTED_OP)

    def _bind_op_result[S: CoreIrSource](
        mut self, source: S, op: CoreOp, val: ComptimeValue
    ):
        if op.result_count == UInt32(0):
            return
        var rid = source.get_result_value(op.result_start)
        self._bind_value(rid, val)

    def _read_operands[S: CoreIrSource](
        self, source: S, op: CoreOp
    ) -> List[ComptimeValue]:
        var n = Int(op.operand_count)
        var out = List[ComptimeValue](capacity=n)
        for i in range(n):
            var vid = source.get_operand(op.operand_start + UInt32(i))
            out.append(self._lookup_value(vid))
        return out^

    def _resolve_op_name[S: CoreIrSource](self, source: S, op: CoreOp) -> String:
        if op.name_sym.is_valid():
            var s = source.get_str(op.name_sym)
            if s.byte_length() > 0:
                return s
        return String(op.kind.as_str())

    def _clone_args_from(
        mut self,
        args: Span[ComptimeValue, _],
        src_store: ComptimeValueStore,
    ) -> List[ComptimeValue]:
        var out = List[ComptimeValue](capacity=len(args))
        for i in range(len(args)):
            out.append(self.values.clone_value_from(src_store, args[i]))
        return out^

    # -- Public entry points (identical core evaluator for both sources) --

    def eval_decl[S: CoreIrSource](
        mut self,
        source: S,
        decl_id: DeclId,
        args: List[ComptimeValue] = List[ComptimeValue](),
    ) -> InterpResult:
        self._reset_run()
        var out = self._eval_decl_entry(source, decl_id, args)
        return self._finish(out)

    def eval_decl_with_args[S: CoreIrSource](
        mut self,
        source: S,
        decl_id: DeclId,
        args: Span[ComptimeValue, _],
        arg_store: ComptimeValueStore,
    ) -> InterpResult:
        self._reset_run()
        var cloned = self._clone_args_from(args, arg_store)
        var out = self._eval_decl_entry(source, decl_id, cloned)
        return self._finish(out)

    def eval_region[S: CoreIrSource](
        mut self,
        source: S,
        region_id: RegionId,
        args: List[ComptimeValue] = List[ComptimeValue](),
    ) -> InterpResult:
        self._reset_run()
        var d_opt = self.fuel.enter_depth()
        if d_opt != IndeterminateReason.NONE:
            return self._finish(
                self._trip_fuel_or_cancel(d_opt, TextSpan.unknown())
            )
        var frame = _CallFrame()
        frame.param_env = args.copy()
        self.frames.append(frame^)
        _ = self.memory.push_frame()
        var flow = self._exec_region(source, region_id, args, True)
        self.memory.pop_frame()
        _ = self.frames.pop()
        self.fuel.leave_depth()
        return self._finish(flow.value)

    def eval_base_decl(
        mut self,
        image: FrozenBaseImage,
        decl_id: DeclId,
        args: List[ComptimeValue] = List[ComptimeValue](),
    ) -> InterpResult:
        return self.eval_decl(BaseImageIrView(image), decl_id, args)

    def eval_base_decl_with_args(
        mut self,
        image: FrozenBaseImage,
        decl_id: DeclId,
        args: Span[ComptimeValue, _],
        arg_store: ComptimeValueStore,
    ) -> InterpResult:
        return self.eval_decl_with_args(
            BaseImageIrView(image), decl_id, args, arg_store
        )

    def eval_module_decl(
        mut self,
        module: CoreModule,
        decl_id: DeclId,
        args: List[ComptimeValue] = List[ComptimeValue](),
    ) -> InterpResult:
        return self.eval_decl(CoreModuleIrView(module), decl_id, args)

    def eval_module_decl_with_args(
        mut self,
        module: CoreModule,
        decl_id: DeclId,
        args: Span[ComptimeValue, _],
        arg_store: ComptimeValueStore,
    ) -> InterpResult:
        return self.eval_decl_with_args(
            CoreModuleIrView(module), decl_id, args, arg_store
        )

    def eval_base_region(
        mut self,
        image: FrozenBaseImage,
        region_id: RegionId,
        args: List[ComptimeValue] = List[ComptimeValue](),
    ) -> InterpResult:
        return self.eval_region(BaseImageIrView(image), region_id, args)

    def eval_module_region(
        mut self,
        module: CoreModule,
        region_id: RegionId,
        args: List[ComptimeValue] = List[ComptimeValue](),
    ) -> InterpResult:
        return self.eval_region(CoreModuleIrView(module), region_id, args)

    # -- Declaration invocation --

    def _eval_decl_entry[S: CoreIrSource](
        mut self,
        source: S,
        decl_id: DeclId,
        args: List[ComptimeValue],
    ) -> ComptimeValue:
        var d_opt = source.get_decl(decl_id)
        if not d_opt:
            return self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
        var decl = d_opt.unsafe_value()

        # Route external declarations strictly through the FFI guard.
        if (decl.flags & DECL_FLAG_EXTERNAL) != UInt32(0):
            var sym = source.get_str(decl.name)
            var ffi_res = dispatch_comptime_ffi(
                self.config.ffi_policy,
                self.config.allowlist,
                sym,
                args,
                self.values,
            )
            return self._apply_ffi_result(ffi_res, TextSpan.unknown())

        # Alias / global / constant decl backed by a ParamExpr.
        if decl.value_expr.is_valid() and not decl.body_region.is_valid():
            var empty_env = List[ComptimeValue]()
            return self._eval_param_expr_from_source(
                source, decl.value_expr, args, empty_env
            )

        if not decl.body_region.is_valid():
            return self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)

        var depth_err = self.fuel.enter_depth()
        if depth_err != IndeterminateReason.NONE:
            return self._trip_fuel_or_cancel(depth_err, TextSpan.unknown())

        var frame = _CallFrame(decl_id)
        frame.param_env = args.copy()
        for pi in range(Int(decl.param_count)):
            if pi >= len(args):
                break
            var p_opt = source.get_param(decl.param_start + UInt32(pi))
            if case .some(p) = p_opt:
                var pname = source.get_str(p.name)
                if pname.byte_length() > 0:
                    frame.named_params[pname] = args[pi]
        self.frames.append(frame^)
        _ = self.memory.push_frame()

        var flow = self._exec_region(source, decl.body_region, args, True)

        self.memory.pop_frame()
        _ = self.frames.pop()
        self.fuel.leave_depth()
        if flow.signal == _FLOW_STOP:
            return flow.value
        return flow.value

    def _apply_ffi_result(
        mut self, res: FFIResult, span: TextSpan
    ) -> ComptimeValue:
        if res.status == AnalysisStatus.KNOWN:
            return res.value
        if res.status == AnalysisStatus.FAILED:
            var code = (
                res.diag_code
                if res.diag_code.byte_length() > 0
                else String("E_FFI_DENIED")
            )
            var msg = (
                res.diag_message
                if res.diag_message.byte_length() > 0
                else String("comptime FFI call denied by policy")
            )
            return self._trip_failed(code, msg, span)
        return self._trip_indeterminate(res.reason)

    # -- ParamExpr lifting & evaluation (reuses symbolic.mojo) --

    def _lift_param_expr_dag[S: CoreIrSource](
        self,
        source: S,
        expr_id: ParamExprId,
        mut out_store: ParamExprStore,
        mut memo: Dict[UInt32, ParamExprId],
        depth: Int = 0,
    ) -> ParamExprId:
        if not expr_id.is_valid() or depth > _MAX_PARAM_EXPR_LIFT_DEPTH:
            return ParamExprId.INVALID
        if case .some(mapped) = memo.find(expr_id.raw):
            return mapped
        var node_opt = source.get_param_expr(expr_id)
        if not node_opt:
            return ParamExprId.INVALID
        var node = node_opt.unsafe_value()
        var op = node.op
        if op == ParamOpKind.INT_CONST:
            var res = out_store.int_const(Int64(node.payload))
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.BOOL_CONST:
            var res = out_store.bool_const(node.payload != UInt64(0))
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.FLOAT_CONST:
            var res = out_store.float_const_bits(node.payload, node.aux)
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.UNIT_CONST:
            var res = out_store.unit_const()
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.STRING_CONST:
            var res = out_store.string_const(SymId(node.sym_id))
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.DTYPE_CONST:
            var res = out_store.dtype_const(node.payload, SymId(node.sym_id))
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.DEBRUIJN:
            var d = UInt32(node.payload >> UInt64(32))
            var idx = UInt32(node.payload & UInt64(0xFFFF_FFFF))
            var res = out_store.debruijn(d, idx)
            memo[expr_id.raw] = res
            return res
        if op == ParamOpKind.PARAM_REF:
            var res = out_store.param_ref(
                DeclId(node.decl_id), SymId(node.sym_id), node.aux
            )
            memo[expr_id.raw] = res
            return res
        var argc = Int(node.arg_count)
        var lifted_args = List[ParamExprId](capacity=argc)
        for i in range(argc):
            var child = source.get_param_expr_arg(node.arg_start + UInt32(i))
            var lchild = self._lift_param_expr_dag(
                source, child, out_store, memo, depth + 1
            )
            if not lchild.is_valid():
                return ParamExprId.INVALID
            lifted_args.append(lchild)
        var res_id: ParamExprId
        if len(lifted_args) == 1:
            res_id = out_store.unary(op, lifted_args[0])
        elif len(lifted_args) == 2:
            res_id = out_store.binary(op, lifted_args[0], lifted_args[1])
        elif op == ParamOpKind.SELECT and len(lifted_args) == 3:
            res_id = out_store.select(
                lifted_args[0], lifted_args[1], lifted_args[2]
            )
        elif op == ParamOpKind.TUPLE:
            res_id = out_store.tuple_expr(lifted_args)
        elif op == ParamOpKind.LIST:
            res_id = out_store.list_expr(lifted_args)
        else:
            res_id = out_store.unknown_symbolic(SymId(node.sym_id))
        memo[expr_id.raw] = res_id
        return res_id

    def _eval_param_expr_from_source[S: CoreIrSource](
        mut self,
        source: S,
        expr_id: ParamExprId,
        param_env: List[ComptimeValue],
        local_env: List[ComptimeValue],
        depth: Int = 0,
    ) -> ComptimeValue:
        if not expr_id.is_valid() or depth > _MAX_PARAM_EXPR_LIFT_DEPTH:
            return ComptimeValue.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP
            )
        var node_opt = source.get_param_expr(expr_id)
        if not node_opt:
            return ComptimeValue.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP
            )
        var node = node_opt.unsafe_value()
        var op = node.op
        # Resolve string / dtype names directly from source string table.
        if op == ParamOpKind.STRING_CONST:
            return self.values.intern_string(source.get_str(SymId(node.sym_id)))
        if op == ParamOpKind.DTYPE_CONST:
            return self.values.intern_dtype(
                node.payload, source.get_str(SymId(node.sym_id))
            )
        if op == ParamOpKind.PARAM_REF:
            if len(self.frames) > 0:
                var pname = source.get_str(SymId(node.sym_id))
                var top = len(self.frames) - 1
                if pname.byte_length() > 0:
                    if case .some(bound) = self.frames[top].named_params.find(
                        pname
                    ):
                        return bound
            var idx = Int(node.aux)
            if idx >= 0 and idx < len(param_env):
                return param_env[idx]
            return ComptimeValue.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if op == ParamOpKind.DEBRUIJN:
            var idx = Int(node.payload & UInt64(0xFFFF_FFFF))
            if idx >= 0 and idx < len(param_env):
                return param_env[idx]
            if idx >= 0 and idx < len(local_env):
                return local_env[idx]
            return ComptimeValue.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        # Delegate concrete/symbolic folding to `symbolic.eval_param_expr`.
        var tmp_store = ParamExprStore()
        var memo = Dict[UInt32, ParamExprId]()
        var root = self._lift_param_expr_dag(source, expr_id, tmp_store, memo)
        if not root.is_valid():
            return ComptimeValue.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP
            )
        if len(param_env) > 0:
            return eval_param_expr(tmp_store, root, param_env, self.values)
        return eval_param_expr(tmp_store, root, local_env, self.values)

    # -- Region / block / op execution --

    def _exec_region[S: CoreIrSource](
        mut self,
        source: S,
        region_id: RegionId,
        block_args: List[ComptimeValue],
        is_fn_body: Bool,
    ) -> _FlowOutcome:
        var reg_opt = source.get_region(region_id)
        if not reg_opt:
            return _FlowOutcome.stop()
        var reg = reg_opt.unsafe_value()
        if reg.block_count == UInt32(0):
            return _FlowOutcome.next(ComptimeValue.unit())
        var entry_blk = source.get_region_block(reg.block_start)
        var flow = self._exec_block(source, entry_blk, block_args)
        if is_fn_body and (
            flow.signal == _FLOW_YIELD or flow.signal == _FLOW_RETURN
        ):
            return _FlowOutcome.next(flow.value)
        return flow

    def _exec_block[S: CoreIrSource](
        mut self,
        source: S,
        block_id: BlockId,
        block_args: List[ComptimeValue],
    ) -> _FlowOutcome:
        var blk_opt = source.get_block(block_id)
        if not blk_opt:
            return _FlowOutcome.stop()
        var blk = blk_opt.unsafe_value()
        var n_args = Int(blk.arg_count)
        for i in range(n_args):
            if i < len(block_args):
                var arg_vid = source.get_block_arg(blk.arg_start + UInt32(i))
                self._bind_value(arg_vid, block_args[i])
        var last_val = ComptimeValue.unit()
        for i in range(Int(blk.op_count)):
            var op_id = source.get_block_op(blk.op_start + UInt32(i))
            var flow = self._exec_op(source, op_id)
            if flow.signal != _FLOW_NEXT:
                return flow
            last_val = flow.value
        return _FlowOutcome.next(last_val)

    def _exec_op[S: CoreIrSource](
        mut self, source: S, op_id: OpId
    ) -> _FlowOutcome:
        var op_opt = source.get_op(op_id)
        if not op_opt:
            var v = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, v)
        var op = op_opt.unsafe_value()
        var span = self._span_for_op(op)

        # Fuel step & periodic CancelToken poll (every 256 steps inside FuelCounter).
        var stop_opt = self._consume_step(span)
        if case .some(sv) = stop_opt:
            return _FlowOutcome(_FLOW_STOP, sv)

        var k = op.kind
        var op_name = self._resolve_op_name(source, op)

        # -- Terminators & flow signals --
        if k == CoreOpKind.LIT_RETURN:
            var val = ComptimeValue.unit()
            if op.operand_count > UInt32(0):
                val = self._lookup_value(source.get_operand(op.operand_start))
            return _FlowOutcome.ret(val)

        if k == CoreOpKind.LIT_YIELD:
            var val = ComptimeValue.unit()
            if op.operand_count > UInt32(0):
                val = self._lookup_value(source.get_operand(op.operand_start))
            return _FlowOutcome.yld(val)

        if k == CoreOpKind.HLCF_BREAK:
            var val = ComptimeValue.unit()
            if op.operand_count > UInt32(0):
                val = self._lookup_value(source.get_operand(op.operand_start))
            return _FlowOutcome.brk(val)

        if k == CoreOpKind.HLCF_CONTINUE:
            return _FlowOutcome.cont()

        if k == CoreOpKind.HLCF_RAISE:
            var msg = String("compile-time raise")
            if op.operand_count > UInt32(0):
                var rv = self._lookup_value(source.get_operand(op.operand_start))
                if rv.kind == ComptimeValueKind.STRING:
                    msg = self.values.get_string(rv)
            var fv = self._trip_failed(String("E_COMPTIME_RAISE"), msg, span)
            return _FlowOutcome(_FLOW_STOP, fv)

        # Benign end-of-function, lifetime, and debuginfo markers emitted by MLIR lowering.
        # upstream: Mojo/include/Mojo/LITDialect/LITOps.td:1253,1655,1675
        if k == CoreOpKind.UNKNOWN_OP and (
            op_name == "lit.end_fn"
            or op_name == "lit.ownership.use"
            or op_name == "lit.ownership.mark_initialized"
            or op_name == "debuginfo.line_table_loc"
        ):
            return _FlowOutcome.next(ComptimeValue.unit())

        # `kgen.rebind` bridges parametric/alias type domains without changing runtime representation.
        # upstream: Mojo/include/Mojo/KGENDialect/KGENOps.td:953
        if op_name == "kgen.rebind":
            if op.operand_count < UInt32(1):
                var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                self._bind_op_result(source, op, u)
                return _FlowOutcome(_FLOW_STOP, u)
            var rv = self._lookup_value(source.get_operand(op.operand_start))
            if rv.is_indeterminate():
                var iv = self._trip_indeterminate(rv.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            self._bind_op_result(source, op, rv)
            return _FlowOutcome.next(rv)

        # -- Comptime control flow --
        if k == CoreOpKind.HLCF_COMPTIME_IF:
            return self._exec_comptime_if(source, op, span)
        if k == CoreOpKind.HLCF_COMPTIME_FOR:
            return self._exec_comptime_for(source, op, span)
        if k == CoreOpKind.HLCF_COMPTIME_WHILE:
            return self._exec_comptime_while(source, op, span)
        if k == CoreOpKind.HLCF_COMPTIME_MATCH:
            return self._exec_comptime_match(source, op, span)

        # -- Memory & aggregates --
        if k == CoreOpKind.LIT_ALLOCA:
            return self._exec_alloca(source, op, span)
        if (
            k == CoreOpKind.LIT_LOAD
            or k == CoreOpKind.POP_LOAD
            or k == CoreOpKind.INTERP_LOAD
        ):
            return self._exec_load(source, op, span)
        if (
            k == CoreOpKind.LIT_STORE
            or k == CoreOpKind.POP_STORE
            or k == CoreOpKind.INTERP_STORE
        ):
            return self._exec_store(source, op, span)
        if k == CoreOpKind.LIT_REF:
            return self._exec_ref(source, op, span)
        if k == CoreOpKind.LIT_GETATTR:
            return self._exec_getattr(source, op, span)
        if k == CoreOpKind.LIT_SETATTR:
            return self._exec_setattr(source, op, span)
        if k == CoreOpKind.LIT_DROP:
            return _FlowOutcome.next(ComptimeValue.unit())

        # -- Parameter constants, decl refs, assertions, pack/unpack --
        if k == CoreOpKind.KGEN_PARAM_CONSTANT or k == CoreOpKind.BUILTIN_CONST:
            return self._exec_param_constant(source, op, op_name, span)
        if k == CoreOpKind.KGEN_PARAM_DECL_REF or k == CoreOpKind.LIT_DECL_REF:
            return self._exec_decl_ref(source, op, op_name, span)
        if k == CoreOpKind.KGEN_PARAM_ASSERT:
            return self._exec_param_assert(source, op, op_name, span)
        if k == CoreOpKind.KGEN_PACK:
            var ops = self._read_operands(source, op)
            var tv = self.values.intern_tuple(ops)
            self._bind_op_result(source, op, tv)
            return _FlowOutcome.next(tv)
        if k == CoreOpKind.KGEN_UNPACK:
            return self._exec_unpack(source, op)

        # -- Calls, apply, and external FFI --
        if (
            k == CoreOpKind.LIT_CALL
            or k == CoreOpKind.KGEN_PARAM_APPLY
            or k == CoreOpKind.KGEN_PARAM_CALL
            or k == CoreOpKind.POP_CALL
            or k == CoreOpKind.INTERP_CALL
        ):
            return self._exec_call(source, op, op_name, span)

        # -- POP ops carrying lowered metadata in `op.param_expr` / `op.type_id` --
        if k == CoreOpKind.POP_SHUFFLE or op_name == "pop.simd.shuffle":
            var args = self._read_operands(source, op)
            var mask_val: ComptimeValue
            if len(args) == 2 and op.param_expr.is_valid():
                var param_env = (
                    self.frames[len(self.frames) - 1].param_env.copy()
                    if len(self.frames) > 0
                    else List[ComptimeValue]()
                )
                mask_val = self._eval_param_expr_from_source(
                    source, op.param_expr, param_env, List[ComptimeValue]()
                )
            elif len(args) == 3:
                mask_val = args[2]
            else:
                var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                self._bind_op_result(source, op, u)
                return _FlowOutcome(_FLOW_STOP, u)
            for ai in range(2):
                var av = args[ai]
                if av.is_indeterminate():
                    var iv = self._trip_indeterminate(av.as_reason())
                    self._bind_op_result(source, op, iv)
                    return _FlowOutcome(_FLOW_STOP, iv)
                if av.is_symbolic():
                    var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                    self._bind_op_result(source, op, iv)
                    return _FlowOutcome(_FLOW_STOP, iv)
            if mask_val.is_indeterminate():
                var iv = self._trip_indeterminate(mask_val.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if mask_val.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var br = eval_simd_shuffle(args[0], args[1], mask_val, self.values)
            return self._apply_builtin_result(source, op, br, span)

        if (
            k == CoreOpKind.POP_CAST or k == CoreOpKind.POP_BITCAST
        ) and op.operand_count == UInt32(1):
            var args = self._read_operands(source, op)
            if not op.type_id.is_valid():
                var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                self._bind_op_result(source, op, u)
                return _FlowOutcome(_FLOW_STOP, u)
            var dst_code = _parse_dtype_code_from_type_str(
                source.format_type(op.type_id)
            )
            if dst_code == DTYPE_CODE_INVALID:
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            args.append(ComptimeValue.dtype_val(dst_code))
            var br = eval_builtin_op(
                op_name,
                k,
                args,
                self.values,
                self.config.target_triple,
                self.config.defines,
            )
            if br.handled:
                return self._apply_builtin_result(source, op, br, span)

        if k == CoreOpKind.POP_CMP and op.operand_count == UInt32(2) and op_name == "pop.cmp" and op.param_expr.is_valid():
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var pred_v = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, List[ComptimeValue]()
            )
            if pred_v.is_indeterminate():
                var iv = self._trip_indeterminate(pred_v.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if pred_v.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var raw_args = self._read_operands(source, op)
            var full_args = List[ComptimeValue](capacity=3)
            full_args.append(pred_v)
            full_args.append(raw_args[0])
            full_args.append(raw_args[1])
            var br = eval_builtin_op(
                op_name,
                k,
                full_args,
                self.values,
                self.config.target_triple,
                self.config.defines,
            )
            if br.handled:
                return self._apply_builtin_result(source, op, br, span)

        if op_name == "pop.array.get" and op.operand_count == UInt32(1) and op.param_expr.is_valid():
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var idx_v = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, List[ComptimeValue]()
            )
            if idx_v.is_indeterminate():
                var iv = self._trip_indeterminate(idx_v.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if idx_v.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var arr_v = self._lookup_value(source.get_operand(op.operand_start))
            if arr_v.is_indeterminate():
                var iv = self._trip_indeterminate(arr_v.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if arr_v.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var br = eval_array_get(arr_v, idx_v, self.values)
            return self._apply_builtin_result(source, op, br, span)

        if op_name == "pop.array.replace" and op.operand_count == UInt32(2) and op.param_expr.is_valid():
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var idx_v = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, List[ComptimeValue]()
            )
            if idx_v.is_indeterminate():
                var iv = self._trip_indeterminate(idx_v.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if idx_v.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var val_v = self._lookup_value(source.get_operand(op.operand_start))
            var arr_v = self._lookup_value(source.get_operand(op.operand_start + UInt32(1)))
            if val_v.is_indeterminate():
                var iv = self._trip_indeterminate(val_v.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if val_v.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if arr_v.is_indeterminate():
                var iv = self._trip_indeterminate(arr_v.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if arr_v.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var br = eval_array_replace(val_v, arr_v, idx_v, self.values)
            return self._apply_builtin_result(source, op, br, span)

        if op_name == "pop.array.repeat" and op.type_id.is_valid():
            var target_len = _parse_array_len_from_type_str(
                source.format_type(op.type_id)
            )
            if target_len < 0:
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var args = self._read_operands(source, op)
            for ai in range(len(args)):
                var av = args[ai]
                if av.is_indeterminate():
                    var iv = self._trip_indeterminate(av.as_reason())
                    self._bind_op_result(source, op, iv)
                    return _FlowOutcome(_FLOW_STOP, iv)
                if av.is_symbolic():
                    var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                    self._bind_op_result(source, op, iv)
                    return _FlowOutcome(_FLOW_STOP, iv)
            var br = eval_array_repeat(args, target_len, self.values)
            return self._apply_builtin_result(source, op, br, span)

        if op_name == "pop.simd.splat" and op.operand_count == UInt32(1) and op.type_id.is_valid():
            var width = _parse_simd_width_from_type_str(
                source.format_type(op.type_id)
            )
            if width <= 0:
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var sc = self._lookup_value(source.get_operand(op.operand_start))
            if sc.is_indeterminate():
                var iv = self._trip_indeterminate(sc.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if sc.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            var br = eval_simd_splat(sc, width, self.values)
            return self._apply_builtin_result(source, op, br, span)

        # -- Genuine POP/KGEN primitives delegated to builtins.mojo --
        if (
            op.dialect == CoreDialect.DIALECT_POP
            or op.dialect == CoreDialect.DIALECT_KGEN
            or op_name.startswith("pop.")
            or op_name.startswith("kgen.")
        ):
            var args = self._read_operands(source, op)
            var br = eval_builtin_op(
                op_name,
                k,
                args,
                self.values,
                self.config.target_triple,
                self.config.defines,
            )
            if br.handled:
                return self._apply_builtin_result(source, op, br, span)

        # Fail cleanly on unlowered / unsupported CoreIR ops (never fake results).
        var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
        self._bind_op_result(source, op, u)
        return _FlowOutcome(_FLOW_STOP, u)

    def _apply_builtin_result[S: CoreIrSource](
        mut self,
        source: S,
        op: CoreOp,
        res: BuiltinResult,
        span: TextSpan,
    ) -> _FlowOutcome:
        if res.status == AnalysisStatus.KNOWN:
            self._bind_op_result(source, op, res.value)
            return _FlowOutcome.next(res.value)
        if res.status == AnalysisStatus.FAILED:
            var code = (
                res.diag_code
                if res.diag_code.byte_length() > 0
                else String("E_COMPTIME_BUILTIN")
            )
            var msg = (
                res.diag_message
                if res.diag_message.byte_length() > 0
                else String("compile-time builtin operation failed")
            )
            var fv = self._trip_failed(code, msg, span)
            self._bind_op_result(source, op, fv)
            return _FlowOutcome(_FLOW_STOP, fv)
        var iv = self._trip_indeterminate(res.reason)
        self._bind_op_result(source, op, iv)
        return _FlowOutcome(_FLOW_STOP, iv)

    # -- Control-flow ops --

    def _as_condition_bool(
        self, v: ComptimeValue
    ) -> Tuple[Bool, Bool, IndeterminateReason]:
        """Return `(decided, truth_value, indet_reason)`."""
        if v.is_indeterminate():
            return (False, False, v.as_reason())
        if v.is_symbolic():
            return (False, False, IndeterminateReason.SYMBOLIC_PARAM)
        if v.kind == ComptimeValueKind.BOOL:
            return (True, v.as_bool(), IndeterminateReason.NONE)
        if v.kind == ComptimeValueKind.INT or v.kind == ComptimeValueKind.UINT:
            return (True, v.bits != UInt64(0), IndeterminateReason.NONE)
        return (False, False, IndeterminateReason.UNSUPPORTED_OP)

    def _exec_comptime_if[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(1) or op.region_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var cond_val = self._lookup_value(source.get_operand(op.operand_start))
        var cond = self._as_condition_bool(cond_val)
        if not cond[0]:
            var iv = self._trip_indeterminate(cond[2])
            self._bind_op_result(source, op, iv)
            return _FlowOutcome(_FLOW_STOP, iv)
        var empty_args = List[ComptimeValue]()
        if cond[1]:
            var then_reg = source.get_op_region(op.region_start)
            var flow = self._exec_region(source, then_reg, empty_args, False)
            if flow.signal == _FLOW_YIELD or flow.signal == _FLOW_NEXT:
                self._bind_op_result(source, op, flow.value)
                return _FlowOutcome.next(flow.value)
            return flow
        if op.region_count >= UInt32(2):
            var else_reg = source.get_op_region(op.region_start + UInt32(1))
            var flow = self._exec_region(source, else_reg, empty_args, False)
            if flow.signal == _FLOW_YIELD or flow.signal == _FLOW_NEXT:
                self._bind_op_result(source, op, flow.value)
                return _FlowOutcome.next(flow.value)
            return flow
        var unit = ComptimeValue.unit()
        self._bind_op_result(source, op, unit)
        return _FlowOutcome.next(unit)

    def _maybe_warn_loop_unroll(
        mut self, iterations: UInt64, mut warned: Bool, span: TextSpan
    ):
        if (
            not warned
            and self.config.loop_unroll_warn_threshold > UInt64(0)
            and iterations > self.config.loop_unroll_warn_threshold
        ):
            warned = True
            _ = self._emit_diag(
                Severity.WARNING,
                String("W_LOOP_UNROLL"),
                String(
                    "comptime loop exceeded unroll warning threshold (",
                    self.config.loop_unroll_warn_threshold,
                    " iterations)",
                ),
                span,
            )

    def _exec_comptime_for[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(1) or op.region_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var body_reg = source.get_op_region(op.region_start)
        var op0 = self._lookup_value(source.get_operand(op.operand_start))
        if op0.is_indeterminate():
            var iv = self._trip_indeterminate(op0.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        if op0.is_symbolic():
            var iv = self._trip_indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
            return _FlowOutcome(_FLOW_STOP, iv)

        var last_val = ComptimeValue.unit()
        var warned = False
        var iters: UInt64 = 0

        # Aggregate iteration: single TUPLE or ARRAY operand.
        if (
            op.operand_count == UInt32(1)
            and (
                op0.kind == ComptimeValueKind.TUPLE
                or op0.kind == ComptimeValueKind.ARRAY
            )
        ):
            var elems = (
                self.values.get_tuple(op0)
                if op0.kind == ComptimeValueKind.TUPLE
                else self.values.get_array(op0)
            )
            for i in range(len(elems)):
                var stop_opt = self._consume_step(span)
                if case .some(sv) = stop_opt:
                    return _FlowOutcome(_FLOW_STOP, sv)
                iters += UInt64(1)
                self._maybe_warn_loop_unroll(iters, warned, span)
                var iter_args = List[ComptimeValue](capacity=1)
                iter_args.append(elems[i])
                var flow = self._exec_region(source, body_reg, iter_args, False)
                if flow.signal == _FLOW_BREAK:
                    last_val = flow.value
                    break
                if flow.signal == _FLOW_RETURN or flow.signal == _FLOW_STOP:
                    return flow
                if flow.signal == _FLOW_NEXT or flow.signal == _FLOW_YIELD:
                    last_val = flow.value
            self._bind_op_result(source, op, last_val)
            return _FlowOutcome.next(last_val)

        # Numeric range loop: (stop) | (start, stop) | (start, stop, step).
        var start: Int64 = 0
        var stop: Int64
        var step: Int64 = 1
        if op.operand_count == UInt32(1):
            if op0.kind != ComptimeValueKind.INT and op0.kind != ComptimeValueKind.UINT:
                var u = self._trip_indeterminate(
                    IndeterminateReason.UNSUPPORTED_OP
                )
                return _FlowOutcome(_FLOW_STOP, u)
            stop = op0.as_int()
        else:
            var op1 = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(1))
            )
            if op1.is_indeterminate():
                var iv = self._trip_indeterminate(op1.as_reason())
                return _FlowOutcome(_FLOW_STOP, iv)
            if op1.is_symbolic():
                var iv = self._trip_indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
                return _FlowOutcome(_FLOW_STOP, iv)
            if (
                (op0.kind != ComptimeValueKind.INT and op0.kind != ComptimeValueKind.UINT)
                or (op1.kind != ComptimeValueKind.INT and op1.kind != ComptimeValueKind.UINT)
            ):
                var u = self._trip_indeterminate(
                    IndeterminateReason.UNSUPPORTED_OP
                )
                return _FlowOutcome(_FLOW_STOP, u)
            start = op0.as_int()
            stop = op1.as_int()
            if op.operand_count >= UInt32(3):
                var op2 = self._lookup_value(
                    source.get_operand(op.operand_start + UInt32(2))
                )
                if op2.is_indeterminate():
                    var iv = self._trip_indeterminate(op2.as_reason())
                    return _FlowOutcome(_FLOW_STOP, iv)
                if op2.is_symbolic():
                    var iv = self._trip_indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    )
                    return _FlowOutcome(_FLOW_STOP, iv)
                step = op2.as_int()
        if step == Int64(0):
            var fv = self._trip_failed(
                String("E_COMPTIME_ERROR"),
                String("comptime for loop step must be non-zero"),
                span,
            )
            return _FlowOutcome(_FLOW_STOP, fv)

        var idx = start
        while (step > Int64(0) and idx < stop) or (
            step < Int64(0) and idx > stop
        ):
            var stop_opt = self._consume_step(span)
            if case .some(sv) = stop_opt:
                return _FlowOutcome(_FLOW_STOP, sv)
            iters += UInt64(1)
            self._maybe_warn_loop_unroll(iters, warned, span)
            var iter_args = List[ComptimeValue](capacity=1)
            iter_args.append(ComptimeValue.int_val(idx))
            var flow = self._exec_region(source, body_reg, iter_args, False)
            if flow.signal == _FLOW_BREAK:
                last_val = flow.value
                break
            if flow.signal == _FLOW_RETURN or flow.signal == _FLOW_STOP:
                return flow
            if flow.signal == _FLOW_NEXT or flow.signal == _FLOW_YIELD:
                last_val = flow.value
            idx += step

        self._bind_op_result(source, op, last_val)
        return _FlowOutcome.next(last_val)

    def _exec_comptime_while[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.region_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)

        var has_cond_region = op.region_count >= UInt32(2)
        var cond_reg = source.get_op_region(op.region_start)
        var body_reg = (
            source.get_op_region(op.region_start + UInt32(1))
            if has_cond_region
            else cond_reg
        )
        var iter_args = self._read_operands(source, op)
        var last_val = ComptimeValue.unit()
        var warned = False
        var iters: UInt64 = 0

        while True:
            var stop_opt = self._consume_step(span)
            if case .some(sv) = stop_opt:
                return _FlowOutcome(_FLOW_STOP, sv)

            if has_cond_region:
                var cflow = self._exec_region(source, cond_reg, iter_args, False)
                if cflow.signal == _FLOW_RETURN or cflow.signal == _FLOW_STOP:
                    return cflow
                var cond = self._as_condition_bool(cflow.value)
                if not cond[0]:
                    var iv = self._trip_indeterminate(cond[2])
                    return _FlowOutcome(_FLOW_STOP, iv)
                if not cond[1]:
                    break

            iters += UInt64(1)
            self._maybe_warn_loop_unroll(iters, warned, span)
            var bflow = self._exec_region(source, body_reg, iter_args, False)
            if bflow.signal == _FLOW_BREAK:
                last_val = bflow.value
                break
            if bflow.signal == _FLOW_RETURN or bflow.signal == _FLOW_STOP:
                return bflow
            if bflow.signal == _FLOW_NEXT or bflow.signal == _FLOW_YIELD:
                last_val = bflow.value
                if not has_cond_region:
                    var cond = self._as_condition_bool(bflow.value)
                    if not cond[0]:
                        var iv = self._trip_indeterminate(cond[2])
                        return _FlowOutcome(_FLOW_STOP, iv)
                    if not cond[1]:
                        break
                elif len(iter_args) == 1:
                    iter_args[0] = bflow.value

        self._bind_op_result(source, op, last_val)
        return _FlowOutcome.next(last_val)

    def _exec_comptime_match[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(1) or op.region_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var scrutinee = self._lookup_value(source.get_operand(op.operand_start))
        if scrutinee.is_indeterminate():
            var iv = self._trip_indeterminate(scrutinee.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        if scrutinee.is_symbolic():
            var iv = self._trip_indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
            return _FlowOutcome(_FLOW_STOP, iv)

        var pat_count = Int(op.operand_count) - 1
        var reg_count = Int(op.region_count)
        var empty_args = List[ComptimeValue]()
        for i in range(pat_count):
            if i >= reg_count:
                break
            var pat = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(i + 1))
            )
            if pat.is_indeterminate():
                var iv = self._trip_indeterminate(pat.as_reason())
                return _FlowOutcome(_FLOW_STOP, iv)
            if pat.is_symbolic():
                var iv = self._trip_indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
                return _FlowOutcome(_FLOW_STOP, iv)
            if self.values.values_equal(scrutinee, pat):
                var arm_reg = source.get_op_region(op.region_start + UInt32(i))
                var flow = self._exec_region(source, arm_reg, empty_args, False)
                if flow.signal == _FLOW_YIELD or flow.signal == _FLOW_NEXT:
                    self._bind_op_result(source, op, flow.value)
                    return _FlowOutcome.next(flow.value)
                return flow

        # Default/wildcard arm when regions outnumber explicit patterns.
        if reg_count > pat_count:
            var def_reg = source.get_op_region(
                op.region_start + UInt32(pat_count)
            )
            var flow = self._exec_region(source, def_reg, empty_args, False)
            if flow.signal == _FLOW_YIELD or flow.signal == _FLOW_NEXT:
                self._bind_op_result(source, op, flow.value)
                return _FlowOutcome.next(flow.value)
            return flow

        var unit = ComptimeValue.unit()
        self._bind_op_result(source, op, unit)
        return _FlowOutcome.next(unit)

    # -- Memory & aggregate ops --

    def _exec_alloca[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        var init_val = ComptimeValue.unit()
        if op.operand_count > UInt32(0):
            init_val = self._lookup_value(source.get_operand(op.operand_start))
        var slot_opt: Optional[SlotId]
        if init_val.kind == ComptimeValueKind.STRUCT:
            var st = self.values.get_struct(init_val)
            slot_opt = self.memory.alloc_aggregate(
                init_val, st.field_names, st.field_values, self.fuel
            )
        else:
            slot_opt = self.memory.alloc_slot(init_val, self.fuel)
        if not slot_opt:
            var rv = self._trip_fuel_or_cancel(self.memory.last_reason, span)
            return _FlowOutcome(_FLOW_STOP, rv)
        var ref_v = self.memory.make_ref(slot_opt.unsafe_value())
        self._bind_op_result(source, op, ref_v)
        return _FlowOutcome.next(ref_v)

    def _exec_load[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var ref_v = self._lookup_value(source.get_operand(op.operand_start))
        if ref_v.is_indeterminate():
            var iv = self._trip_indeterminate(ref_v.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        var val_opt = self.memory.read_ref(ref_v)
        if not val_opt:
            var fv = self._trip_failed(
                String("E_MEMORY_ERROR"),
                String("invalid or freed memory read in comptime evaluation"),
                span,
            )
            return _FlowOutcome(_FLOW_STOP, fv)
        var val = val_opt.unsafe_value()
        self._bind_op_result(source, op, val)
        return _FlowOutcome.next(val)

    def _exec_store[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(2):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var ref_v = self._lookup_value(source.get_operand(op.operand_start))
        var val = self._lookup_value(
            source.get_operand(op.operand_start + UInt32(1))
        )
        if ref_v.is_indeterminate():
            var iv = self._trip_indeterminate(ref_v.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        if not self.memory.write_ref(ref_v, val):
            var msg = (
                self.memory.last_error
                if self.memory.last_error.byte_length() > 0
                else String("invalid memory write in comptime evaluation")
            )
            var fv = self._trip_failed(String("E_MEMORY_ERROR"), msg, span)
            return _FlowOutcome(_FLOW_STOP, fv)
        return _FlowOutcome.next(ComptimeValue.unit())

    def _exec_ref[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var base = self._lookup_value(source.get_operand(op.operand_start))
        if base.kind == ComptimeValueKind.REF:
            if op.operand_count >= UInt32(2):
                var off_v = self._lookup_value(
                    source.get_operand(op.operand_start + UInt32(1))
                )
                if (
                    off_v.kind == ComptimeValueKind.INT
                    or off_v.kind == ComptimeValueKind.UINT
                ):
                    var sub = ComptimeValue.ref_val(
                        base.as_slot_raw(), UInt64(off_v.as_int() + 1)
                    )
                    self._bind_op_result(source, op, sub)
                    return _FlowOutcome.next(sub)
            self._bind_op_result(source, op, base)
            return _FlowOutcome.next(base)
        # Materialize value into a fresh frame slot and return its ref.
        var slot_opt = self.memory.alloc_slot(base, self.fuel)
        if not slot_opt:
            var rv = self._trip_fuel_or_cancel(self.memory.last_reason, span)
            return _FlowOutcome(_FLOW_STOP, rv)
        var ref_v = self.memory.make_ref(slot_opt.unsafe_value())
        self._bind_op_result(source, op, ref_v)
        return _FlowOutcome.next(ref_v)

    def _resolve_field_value(
        self, target: ComptimeValue, fname: String, fidx: Int
    ) -> Optional[ComptimeValue]:
        var val = target
        if val.kind == ComptimeValueKind.REF:
            var loaded = self.memory.read_ref(val)
            if not loaded:
                return None
            val = loaded.unsafe_value()
        if val.kind == ComptimeValueKind.STRUCT:
            var st = self.values.get_struct(val)
            if fname.byte_length() > 0:
                return st.get_field(fname)
            if fidx >= 0 and fidx < len(st.field_values):
                return Optional(st.field_values[fidx])
            return None
        if val.kind == ComptimeValueKind.TUPLE:
            var elems = self.values.get_tuple(val)
            if fidx >= 0 and fidx < len(elems):
                return Optional(elems[fidx])
            return None
        if val.kind == ComptimeValueKind.ARRAY:
            var elems = self.values.get_array(val)
            if fidx >= 0 and fidx < len(elems):
                return Optional(elems[fidx])
            return None
        return None

    def _exec_getattr[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        # `kgen.struct.gep` returns a pointer/REF to a field, not the field value.
        # Until ComptimeMemory models interior field subobject refs, fail soundly.
        # upstream: Mojo/include/Mojo/KGENDialect/KGENOps.td:1310,1375-1380
        if self._resolve_op_name(source, op) == "kgen.struct.gep":
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            self._bind_op_result(source, op, u)
            return _FlowOutcome(_FLOW_STOP, u)
        if op.operand_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var target = self._lookup_value(source.get_operand(op.operand_start))
        if target.is_indeterminate():
            var iv = self._trip_indeterminate(target.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        if target.is_symbolic():
            var iv = self._trip_indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
            return _FlowOutcome(_FLOW_STOP, iv)
        var fname = String("")
        var fidx = -1
        var has_explicit_idx = False
        if op.operand_count >= UInt32(2):
            var key = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(1))
            )
            if key.kind == ComptimeValueKind.STRING:
                fname = self.values.get_string(key)
            elif (
                key.kind == ComptimeValueKind.INT
                or key.kind == ComptimeValueKind.UINT
            ):
                fidx = Int(key.as_int())
                has_explicit_idx = True
        elif op.param_expr.is_valid():
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var key = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, List[ComptimeValue]()
            )
            if key.is_indeterminate():
                var iv = self._trip_indeterminate(key.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if key.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if key.kind == ComptimeValueKind.TUPLE or key.kind == ComptimeValueKind.ARRAY:
                var idxs = (
                    self.values.get_tuple(key)
                    if key.kind == ComptimeValueKind.TUPLE
                    else self.values.get_array(key)
                )
                var cur = target
                for ii in range(len(idxs)):
                    var iv = idxs[ii]
                    if iv.kind != ComptimeValueKind.INT and iv.kind != ComptimeValueKind.UINT:
                        var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                        self._bind_op_result(source, op, u)
                        return _FlowOutcome(_FLOW_STOP, u)
                    var cur_val = cur
                    if cur_val.kind == ComptimeValueKind.REF:
                        var cur_loaded = self.memory.read_ref(cur_val)
                        if not cur_loaded:
                            var iv = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                            self._bind_op_result(source, op, iv)
                            return _FlowOutcome(_FLOW_STOP, iv)
                        cur_val = cur_loaded.unsafe_value()
                    if (
                        cur_val.kind != ComptimeValueKind.STRUCT
                        and cur_val.kind != ComptimeValueKind.TUPLE
                        and cur_val.kind != ComptimeValueKind.ARRAY
                    ):
                        var iv = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                        self._bind_op_result(source, op, iv)
                        return _FlowOutcome(_FLOW_STOP, iv)
                    var next_opt = self._resolve_field_value(cur_val, String(""), Int(iv.as_int()))
                    if not next_opt:
                        var fv = self._trip_failed(
                            String("E_NO_FIELD"),
                            String("missing field in comptime getattr"),
                            span,
                        )
                        return _FlowOutcome(_FLOW_STOP, fv)
                    cur = next_opt.unsafe_value()
                self._bind_op_result(source, op, cur)
                return _FlowOutcome.next(cur)
            if key.kind == ComptimeValueKind.INT or key.kind == ComptimeValueKind.UINT:
                fidx = Int(key.as_int())
                has_explicit_idx = True
        elif op.name_sym.is_valid():
            var raw_name = source.get_str(op.name_sym)
            if (
                raw_name != "lit.getattr"
                and raw_name != "lit.struct.extract"
                and raw_name != "kgen.struct.extract"
            ):
                fname = raw_name
        if fname.byte_length() == 0 and fidx < 0 and not has_explicit_idx:
            var iv = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            self._bind_op_result(source, op, iv)
            return _FlowOutcome(_FLOW_STOP, iv)
        var deref_target = target
        if deref_target.kind == ComptimeValueKind.REF:
            var loaded = self.memory.read_ref(deref_target)
            if not loaded:
                var iv = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            deref_target = loaded.unsafe_value()
        if (
            deref_target.kind != ComptimeValueKind.STRUCT
            and deref_target.kind != ComptimeValueKind.TUPLE
            and deref_target.kind != ComptimeValueKind.ARRAY
        ):
            var iv = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            self._bind_op_result(source, op, iv)
            return _FlowOutcome(_FLOW_STOP, iv)
        var found = self._resolve_field_value(deref_target, fname, fidx)
        if not found:
            var fv = self._trip_failed(
                String("E_NO_FIELD"),
                String("missing field in comptime getattr"),
                span,
            )
            return _FlowOutcome(_FLOW_STOP, fv)
        var val = found.unsafe_value()
        self._bind_op_result(source, op, val)
        return _FlowOutcome.next(val)

    def _exec_setattr[S: CoreIrSource](
        mut self, source: S, op: CoreOp, span: TextSpan
    ) -> _FlowOutcome:
        var op_name = self._resolve_op_name(source, op)
        # `kgen.struct.create(e0, e1, ...)` builds a fresh struct value from its operands.
        # upstream: Mojo/include/Mojo/KGENDialect/KGENOps.td:1185
        if op_name == "kgen.struct.create":
            var elems = self._read_operands(source, op)
            var fnames = List[String](capacity=len(elems))
            for i in range(len(elems)):
                fnames.append(String(i))
            var st_val = self.values.intern_struct(
                ComptimeStructVal(
                    type_id=op.type_id,
                    type_name=source.format_type(op.type_id) if op.type_id.is_valid() else String("struct"),
                    field_names=fnames,
                    field_values=elems,
                )
            )
            self._bind_op_result(source, op, st_val)
            return _FlowOutcome.next(st_val)

        if op.operand_count < UInt32(2):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var target: ComptimeValue
        var fname = String("")
        var fidx = -1
        var new_val: ComptimeValue
        # `kgen.struct.replace` operand order is (value, container) with index in `op.param_expr`.
        # upstream: Mojo/include/Mojo/KGENDialect/KGENOps.td:1357
        if op_name == "kgen.struct.replace" and op.operand_count == UInt32(2) and op.param_expr.is_valid():
            new_val = self._lookup_value(source.get_operand(op.operand_start))
            target = self._lookup_value(source.get_operand(op.operand_start + UInt32(1)))
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var key = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, List[ComptimeValue]()
            )
            if key.is_indeterminate():
                var iv = self._trip_indeterminate(key.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if key.is_symbolic():
                var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            if key.kind == ComptimeValueKind.INT or key.kind == ComptimeValueKind.UINT:
                fidx = Int(key.as_int())
            else:
                var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                self._bind_op_result(source, op, u)
                return _FlowOutcome(_FLOW_STOP, u)
        elif op.operand_count >= UInt32(3):
            target = self._lookup_value(source.get_operand(op.operand_start))
            var key = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(1))
            )
            new_val = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(2))
            )
            if key.kind == ComptimeValueKind.STRING:
                fname = self.values.get_string(key)
            elif (
                key.kind == ComptimeValueKind.INT
                or key.kind == ComptimeValueKind.UINT
            ):
                fidx = Int(key.as_int())
        else:
            target = self._lookup_value(source.get_operand(op.operand_start))
            new_val = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(1))
            )
            if op.name_sym.is_valid():
                var raw_name = source.get_str(op.name_sym)
                if raw_name != "lit.setattr":
                    fname = raw_name

        if target.is_indeterminate():
            var iv = self._trip_indeterminate(target.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        if target.is_symbolic():
            var iv = self._trip_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
            return _FlowOutcome(_FLOW_STOP, iv)

        var is_ref = target.kind == ComptimeValueKind.REF
        var agg = target
        if is_ref:
            var loaded = self.memory.read_ref(target)
            if not loaded:
                var fv = self._trip_failed(
                    String("E_MEMORY_ERROR"),
                    String("invalid or freed target in comptime setattr"),
                    span,
                )
                return _FlowOutcome(_FLOW_STOP, fv)
            agg = loaded.unsafe_value()

        if agg.kind != ComptimeValueKind.STRUCT:
            var fv = self._trip_failed(
                String("E_NO_FIELD"),
                String("setattr target is not a struct value"),
                span,
            )
            return _FlowOutcome(_FLOW_STOP, fv)

        var st = self.values.get_struct(agg)
        var resolved_idx = (
            st.get_field_index(fname) if fname.byte_length() > 0 else fidx
        )
        if resolved_idx < 0 or resolved_idx >= len(st.field_values):
            var fv = self._trip_failed(
                String("E_NO_FIELD"),
                String("missing field in comptime setattr"),
                span,
            )
            return _FlowOutcome(_FLOW_STOP, fv)
        _ = st.set_field(resolved_idx, new_val)
        var updated = self.values.intern_struct(st)
        if is_ref:
            var sid = SlotId(target.as_slot_raw())
            _ = self.memory.write_field(sid, resolved_idx, new_val)
            _ = self.memory.write_slot(sid, updated)
        self._bind_op_result(source, op, updated)
        return _FlowOutcome.next(updated)

    def _exec_unpack[S: CoreIrSource](
        mut self, source: S, op: CoreOp
    ) -> _FlowOutcome:
        if op.operand_count < UInt32(1):
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var agg = self._lookup_value(source.get_operand(op.operand_start))
        if agg.is_indeterminate():
            var iv = self._trip_indeterminate(agg.as_reason())
            return _FlowOutcome(_FLOW_STOP, iv)
        var elems: List[ComptimeValue]
        if agg.kind == ComptimeValueKind.TUPLE:
            elems = self.values.get_tuple(agg)
        elif agg.kind == ComptimeValueKind.ARRAY:
            elems = self.values.get_array(agg)
        else:
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var rc = Int(op.result_count)
        var last = ComptimeValue.unit()
        for i in range(rc):
            if i < len(elems):
                last = elems[i]
                self._bind_value(
                    source.get_result_value(op.result_start + UInt32(i)), last
                )
        return _FlowOutcome.next(last)

    # -- Parameter / decl / assert ops --

    def _exec_param_constant[S: CoreIrSource](
        mut self, source: S, op: CoreOp, op_name: String, span: TextSpan
    ) -> _FlowOutcome:
        # upstream: Mojo/include/Mojo/LITDialect/LITOps.td:2279,2293,2307
        if op_name == "lit.mojo.version.major":
            var v = ComptimeValue.int_val(self.config.mojo_version_major, 64)
            self._bind_op_result(source, op, v)
            return _FlowOutcome.next(v)
        if op_name == "lit.mojo.version.minor":
            var v = ComptimeValue.int_val(self.config.mojo_version_minor, 64)
            self._bind_op_result(source, op, v)
            return _FlowOutcome.next(v)
        if op_name == "lit.mojo.version.patch":
            var v = ComptimeValue.int_val(self.config.mojo_version_patch, 64)
            self._bind_op_result(source, op, v)
            return _FlowOutcome.next(v)
        if op.param_expr.is_valid():
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var empty = List[ComptimeValue]()
            var val = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, empty
            )
            if val.is_indeterminate():
                var iv = self._trip_indeterminate(val.as_reason())
                self._bind_op_result(source, op, iv)
                return _FlowOutcome(_FLOW_STOP, iv)
            self._bind_op_result(source, op, val)
            return _FlowOutcome.next(val)
        if op_name != "kgen.param.constant" and op_name != "builtin.const":
            var args = self._read_operands(source, op)
            var br = eval_builtin_op(
                op_name,
                op.kind,
                args,
                self.values,
                self.config.target_triple,
                self.config.defines,
            )
            if br.handled:
                return self._apply_builtin_result(source, op, br, span)
        var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
        self._bind_op_result(source, op, u)
        return _FlowOutcome(_FLOW_STOP, u)

    def _exec_decl_ref[S: CoreIrSource](
        mut self, source: S, op: CoreOp, op_name: String, span: TextSpan
    ) -> _FlowOutcome:
        var target_decl = op.callee_decl
        if not target_decl.is_valid() and op_name != "kgen.param.decl_ref" and op_name != "lit.decl_ref":
            if case .some(found) = source.lookup_decl_by_name(op_name):
                target_decl = found
        if not target_decl.is_valid():
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            self._bind_op_result(source, op, u)
            return _FlowOutcome(_FLOW_STOP, u)
        var d_opt = source.get_decl(target_decl)
        if not d_opt:
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)
        var d = d_opt.unsafe_value()
        if d.value_expr.is_valid():
            var empty = List[ComptimeValue]()
            var val = self._eval_param_expr_from_source(
                source, d.value_expr, empty, empty
            )
            self._bind_op_result(source, op, val)
            return _FlowOutcome.next(val)
        var tv = ComptimeValue.type_val(d.type_id, d.decl_id)
        self._bind_op_result(source, op, tv)
        return _FlowOutcome.next(tv)

    def _exec_param_assert[S: CoreIrSource](
        mut self, source: S, op: CoreOp, op_name: String, span: TextSpan
    ) -> _FlowOutcome:
        var cond_val: ComptimeValue
        if op.operand_count >= UInt32(1):
            cond_val = self._lookup_value(source.get_operand(op.operand_start))
        elif op.param_expr.is_valid():
            var param_env = (
                self.frames[len(self.frames) - 1].param_env.copy()
                if len(self.frames) > 0
                else List[ComptimeValue]()
            )
            var empty = List[ComptimeValue]()
            cond_val = self._eval_param_expr_from_source(
                source, op.param_expr, param_env, empty
            )
        else:
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return _FlowOutcome(_FLOW_STOP, u)

        var cond = self._as_condition_bool(cond_val)
        if not cond[0]:
            var iv = self._trip_indeterminate(cond[2])
            return _FlowOutcome(_FLOW_STOP, iv)
        if cond[1]:
            return _FlowOutcome.next(ComptimeValue.unit())

        var msg = String("comptime assertion failed")
        if op.operand_count >= UInt32(2):
            var mv = self._lookup_value(
                source.get_operand(op.operand_start + UInt32(1))
            )
            if mv.kind == ComptimeValueKind.STRING:
                var custom = self.values.get_string(mv)
                if custom.byte_length() > 0:
                    msg = String("comptime assertion failed: ", custom)
        elif (
            op_name != "kgen.param.assert"
            and op_name != "kgen.param_assert"
            and op_name.byte_length() > 0
        ):
            msg = String("comptime assertion failed: ", op_name)

        var fv = self._trip_failed(String("E_COMPTIME_ASSERT"), msg, span)
        return _FlowOutcome(_FLOW_STOP, fv)

    # -- Calls, recursive dispatch, and FFI isolation --

    def _exec_call[S: CoreIrSource](
        mut self, source: S, op: CoreOp, op_name: String, span: TextSpan
    ) -> _FlowOutcome:
        var args = self._read_operands(source, op)

        # Explicit external/FFI call ops always route through `ffi.mojo`.
        if (
            op.kind == CoreOpKind.POP_CALL
            or op_name == "pop.external_call"
            or op_name == "kgen.external_call"
        ):
            var sym = op_name
            if op.callee_decl.is_valid():
                if case .some(cd) = source.get_decl(op.callee_decl):
                    sym = source.get_str(cd.name)
            var ffi_res = dispatch_comptime_ffi(
                self.config.ffi_policy,
                self.config.allowlist,
                sym,
                args,
                self.values,
            )
            var fv = self._apply_ffi_result(ffi_res, span)
            self._bind_op_result(source, op, fv)
            if self.status != AnalysisStatus.KNOWN:
                return _FlowOutcome(_FLOW_STOP, fv)
            return _FlowOutcome.next(fv)

        # Check genuine kgen/pop primitives via builtins.mojo (zero stdlib names).
        if (
            op.dialect == CoreDialect.DIALECT_POP
            or op.dialect == CoreDialect.DIALECT_KGEN
            or op_name.startswith("pop.")
            or op_name.startswith("kgen.")
        ):
            var br = eval_builtin_op(
                op_name,
                op.kind,
                args,
                self.values,
                self.config.target_triple,
                self.config.defines,
            )
            if br.handled:
                return self._apply_builtin_result(source, op, br, span)

        # Resolve callee declaration and invoke recursively on the same interpreter.
        var callee_id = op.callee_decl
        if not callee_id.is_valid():
            if (
                op_name != "lit.call"
                and op_name != "kgen.param.apply"
                and op_name != "kgen.param.call"
                and op_name != "interp.call"
            ):
                if case .some(found) = source.lookup_decl_by_name(op_name):
                    callee_id = found
        if not callee_id.is_valid():
            var u = self._trip_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            self._bind_op_result(source, op, u)
            return _FlowOutcome(_FLOW_STOP, u)

        var res = self._eval_decl_entry(source, callee_id, args)
        self._bind_op_result(source, op, res)
        if self.status != AnalysisStatus.KNOWN:
            return _FlowOutcome(_FLOW_STOP, res)
        return _FlowOutcome.next(res)
