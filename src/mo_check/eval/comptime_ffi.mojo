"""Isolated comptime C-FFI loader, policy gate, and typed C-ABI dispatch."""

from std.collections import List, Optional
from std.ffi import OwnedDLHandle
from std.memory import bitcast
from mo_check.ir.decls import DeclArena
from mo_check.ir.ids import ParamExprId, TypeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import PValue, ParamExprStore
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import TypeArena, TypeKind


enum ComptimeFFIPolicy(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Policy governing whether comptime `external_call` may invoke native dylibs.
    """

    case disabled_lsp
    case cli_opt_in_typed


enum FFIArgKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Supported scalar/pointer C-ABI argument and return kinds."""

    case i64
    case u64
    case i32
    case f64
    case ptr_raw
    case void_ret


@fieldwise_init
struct FFIArgValue(Equatable, Hashable, TrivialRegisterPassable):
    """Typed C-ABI value tagged with its verified `FFIArgKind`."""

    var kind: FFIArgKind
    var raw_bits: UInt64

    @staticmethod
    def from_i64(v: Int64) -> Self:
        return Self(FFIArgKind.i64, UInt64(v))

    @staticmethod
    def from_u64(v: UInt64) -> Self:
        return Self(FFIArgKind.u64, v)

    @staticmethod
    def from_i32(v: Int32) -> Self:
        return Self(FFIArgKind.i32, UInt64(UInt32(v)))

    @staticmethod
    def from_f64(v: Float64) -> Self:
        return Self(FFIArgKind.f64, bitcast[.uint64](v))

    @staticmethod
    def from_ptr_raw(addr: UInt64) -> Self:
        return Self(FFIArgKind.ptr_raw, addr)

    @staticmethod
    def void_val() -> Self:
        return Self(FFIArgKind.void_ret, UInt64(0))

    def as_i64(self) -> Int64:
        return Int64(self.raw_bits)

    def as_u64(self) -> UInt64:
        return self.raw_bits

    def as_i32(self) -> Int32:
        return Int32(UInt32(self.raw_bits & UInt64(0xFFFF_FFFF)))

    def as_f64(self) -> Float64:
        return bitcast[.float64](self.raw_bits)


enum FFIInvokeStatus(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case ok
    case policy_disabled
    case unsupported_abi
    case symbol_not_found
    case arity_exceeded


@fieldwise_init
struct FFIInvokeResult(Copyable, Deinitable):
    var status: FFIInvokeStatus
    var ret_val: FFIArgValue
    var err_code: String
    var err_msg: String

    def is_ok(self) -> Bool:
        return self.status == FFIInvokeStatus.ok

    @staticmethod
    def ok(val: FFIArgValue) -> Self:
        return Self(FFIInvokeStatus.ok, val, String(""), String(""))

    @staticmethod
    def fail(status: FFIInvokeStatus, code: String, msg: String) -> Self:
        return Self(status, FFIArgValue.void_val(), code, msg)


struct FFILibCache(Movable):
    """Keeps opened OwnedDLHandle instances alive across FFI calls so C dylib state persists.
    """

    var paths: List[String]
    var handles: List[OwnedDLHandle]

    def __init__(out self):
        self.paths = List[String]()
        self.handles = List[OwnedDLHandle]()

    def get_or_open(mut self, path: String) raises -> Int:
        for i in range(len(self.paths)):
            if self.paths[i] == path:
                return i
        var dl = OwnedDLHandle(path)
        var idx = len(self.handles)
        self.paths.append(path)
        self.handles.append(dl^)
        return idx


def _is_allowed_builtin_extern(sym_name: String) -> Bool:
    return (
        sym_name == "malloc"
        or sym_name == "free"
        or sym_name == "write"
        or sym_name == "KGEN_CompilerRT_GetStackTrace"
    )


def _is_asyncrt_extern(sym_name: String) -> Bool:
    return (
        sym_name.startswith("asyncrt")
        or sym_name.startswith("TaskGroup")
        or "asyncrt" in sym_name
    )


def classify_ffi_type_name(
    type_name: String, is_return: Bool = False
) -> Optional[FFIArgKind]:
    """Maps a known scalar/pointer C-ABI type spelling to `FFIArgKind`."""
    var sk = StdSymbols.classify_name(type_name)[0]
    if sk == StdSymbolKind.none_type:
        return FFIArgKind.void_ret if is_return else None
    if (
        sk == StdSymbolKind.int_type
        or sk == StdSymbolKind.int64
        or type_name == "c_long"
        or type_name == "c_long_long"
        or type_name == "c_ssize_t"
    ):
        return FFIArgKind.i64
    if (
        sk == StdSymbolKind.uint_type
        or sk == StdSymbolKind.uint64
        or type_name == "c_ulong"
        or type_name == "c_ulong_long"
        or type_name == "c_size_t"
    ):
        return FFIArgKind.u64
    if (
        sk == StdSymbolKind.int32
        or type_name == "c_int"
        or type_name == "c_pid_t"
    ):
        return FFIArgKind.i32
    if sk == StdSymbolKind.float64 or type_name == "c_double":
        return FFIArgKind.f64
    if StdSymbols.is_pointer_kind(sk):
        return FFIArgKind.ptr_raw
    return None


def _classify_dtype_code_for_ffi(dtype_code: UInt16) -> Optional[FFIArgKind]:
    if dtype_code == 3 or dtype_code == 141:  # int / int64
        return FFIArgKind.i64
    if dtype_code == 4 or dtype_code == 140:  # uint / uint64
        return FFIArgKind.u64
    if dtype_code == 139:  # int32
        return FFIArgKind.i32
    if dtype_code == 82:  # float64
        return FFIArgKind.f64
    return None


def _unwrap_ffi_dtype_code(
    expr_store: ParamExprStore, pe_in: ParamExprId
) -> UInt16:
    var cur = pe_in
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
            return UInt16(0)
        match expr_store.nodes[Int(cur.raw)]:
            case .value(.dtype_val(dc)):
                return dc
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.struct_val(_, fsp)) | .value(.simd_val(fsp, _)):
                var fv = expr_store.args_view(fsp)
                if len(fv) == 1:
                    cur = fv[0]
                else:
                    return UInt16(0)
            case _:
                return UInt16(0)
    return UInt16(0)


def _unwrap_ffi_int_val(
    expr_store: ParamExprStore, pe_in: ParamExprId
) -> Optional[Int64]:
    var cur = pe_in
    for _ in range(8):
        if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
            return None
        match expr_store.nodes[Int(cur.raw)]:
            case .value(.int_val(sv, _)):
                return sv
            case .upcast(inner, _) | .downcast(inner, _):
                cur = inner
            case .value(.struct_val(_, fsp)) | .value(.simd_val(fsp, _)):
                var fv = expr_store.args_view(fsp)
                if len(fv) == 1:
                    cur = fv[0]
                else:
                    return None
            case _:
                return None
    return None


def classify_ffi_arg_type(
    type_arena: TypeArena,
    decl_arena: DeclArena,
    expr_store: ParamExprStore,
    interner: StringInterner,
    tid: TypeId,
    is_return: Bool = False,
) -> Optional[FFIArgKind]:
    """Validates that `tid` maps to a supported typed C-ABI `FFIArgKind`."""
    if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
        return None
    var ct = type_arena.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return None
    match type_arena.get(ct).kind:
        case .none_type():
            return FFIArgKind.void_ret if is_return else None
        case .mlir_index_type():
            return FFIArgKind.i64
        case .mlir_int_type(w, is_signed):
            if w == 64:
                return FFIArgKind.i64 if is_signed else FFIArgKind.u64
            if w == 32 and is_signed:
                return FFIArgKind.i32
            if w == 1:
                return FFIArgKind.i32
            return None
        case .mlir_opaque_type(sym):
            if sym == StringInterner.SYM_F64:
                return FFIArgKind.f64
            return None
        case .pop_float_literal_type():
            return FFIArgKind.f64
        case .pointer_type(_, _, _):
            return FFIArgKind.ptr_raw
        case .simd_type(de, se):
            var width_ok = False
            if case .some(sv) = _unwrap_ffi_int_val(expr_store, se):
                width_ok = sv == 1
            if not width_ok:
                return None
            var dc = _unwrap_ffi_dtype_code(expr_store, de)
            if dc != 0:
                return _classify_dtype_code_for_ffi(dc)
            return None
        case .struct_type(sd, pspan):
            if not decl_arena.is_valid_id(sd):
                return None
            var ssym = decl_arena.get_entry(sd).name_sym
            var sk = StdSymbols.classify_sym(ssym, interner)[0]
            if sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar:
                var pv = type_arena.param_slice_view(pspan)
                if len(pv) == 0:
                    return None
                var dt_code = _unwrap_ffi_dtype_code(expr_store, pv[0])
                if sk == StdSymbolKind.simd:
                    if len(pv) < 2:
                        return None
                    var w_ok = False
                    if case .some(sv) = _unwrap_ffi_int_val(expr_store, pv[1]):
                        w_ok = sv == 1
                    if not w_ok:
                        return None
                return _classify_dtype_code_for_ffi(dt_code)
            return classify_ffi_type_name(
                String(interner.resolve_ref(ssym)), is_return=is_return
            )
        case _:
            return None


def classify_ffi_pvalue(
    pv: PValue,
    type_arena: TypeArena,
    decl_arena: DeclArena,
    expr_store: ParamExprStore,
    interner: StringInterner,
) -> Optional[FFIArgValue]:
    """Converts a comptime `PValue` into a typed `FFIArgValue`, rejecting unsupported ABI types.
    """
    match pv:
        case .int_val(iv, tv):
            if tv.is_valid():
                var k_opt = classify_ffi_arg_type(
                    type_arena, decl_arena, expr_store, interner, tv, False
                )
                if not k_opt:
                    return None
                var k = k_opt.value()
                if k == FFIArgKind.i64:
                    return FFIArgValue.from_i64(iv)
                if k == FFIArgKind.u64:
                    return FFIArgValue.from_u64(UInt64(iv))
                if k == FFIArgKind.i32:
                    return FFIArgValue.from_i32(Int32(iv))
                if k == FFIArgKind.ptr_raw:
                    return FFIArgValue.from_ptr_raw(UInt64(iv))
                return None
            return FFIArgValue.from_i64(iv)
        case .bool_val(bv):
            return FFIArgValue.from_i32(Int32(1) if bv else Int32(0))
        case .float_val(fbits, tv):
            if tv.is_valid():
                var k_opt = classify_ffi_arg_type(
                    type_arena, decl_arena, expr_store, interner, tv, False
                )
                if not k_opt or k_opt.value() != FFIArgKind.f64:
                    return None
            return FFIArgValue(FFIArgKind.f64, fbits)
        case _:
            return None


def _is_gpr64_kind(kind: FFIArgKind) -> Bool:
    return (
        kind == FFIArgKind.i64
        or kind == FFIArgKind.u64
        or kind == FFIArgKind.ptr_raw
    )


def _call_typed_c_fn[
    RetT: RegisterPassable
](
    dl: OwnedDLHandle,
    sym_name: String,
    args: List[FFIArgValue],
) raises -> Optional[RetT]:
    """Dispatches a verified C-ABI call via `OwnedDLHandle.get_function[RetT]`.

    Returns `None` if the argument-kind tuple is not a supported C-ABI signature,
    eliminating silent untyped `Int64` bitcast UB.
    """
    var argc = len(args)
    var f = dl.get_function[RetT](sym_name)
    if argc == 0:
        return f()
    if argc == 1:
        var a0 = args[0]
        if _is_gpr64_kind(a0.kind):
            return f(a0.as_u64())
        if a0.kind == FFIArgKind.i32:
            return f(a0.as_i32())
        if a0.kind == FFIArgKind.f64:
            return f(a0.as_f64())
        return None
    if argc == 2:
        var a0 = args[0]
        var a1 = args[1]
        if _is_gpr64_kind(a0.kind) and _is_gpr64_kind(a1.kind):
            return f(a0.as_u64(), a1.as_u64())
        if a0.kind == FFIArgKind.i32 and a1.kind == FFIArgKind.i32:
            return f(a0.as_i32(), a1.as_i32())
        if a0.kind == FFIArgKind.f64 and a1.kind == FFIArgKind.f64:
            return f(a0.as_f64(), a1.as_f64())
        if _is_gpr64_kind(a0.kind) and a1.kind == FFIArgKind.f64:
            return f(a0.as_u64(), a1.as_f64())
        if a0.kind == FFIArgKind.f64 and _is_gpr64_kind(a1.kind):
            return f(a0.as_f64(), a1.as_u64())
        if _is_gpr64_kind(a0.kind) and a1.kind == FFIArgKind.i32:
            return f(a0.as_u64(), a1.as_i32())
        if a0.kind == FFIArgKind.i32 and _is_gpr64_kind(a1.kind):
            return f(a0.as_i32(), a1.as_u64())
        if a0.kind == FFIArgKind.i32 and a1.kind == FFIArgKind.f64:
            return f(a0.as_i32(), a1.as_f64())
        if a0.kind == FFIArgKind.f64 and a1.kind == FFIArgKind.i32:
            return f(a0.as_f64(), a1.as_i32())
        return None

    var all_gpr64 = True
    var all_i32 = True
    var all_f64 = True
    for i in range(argc):
        var k = args[i].kind
        if not _is_gpr64_kind(k):
            all_gpr64 = False
        if k != FFIArgKind.i32:
            all_i32 = False
        if k != FFIArgKind.f64:
            all_f64 = False

    if all_gpr64:
        if argc == 3:
            return f(args[0].as_u64(), args[1].as_u64(), args[2].as_u64())
        if argc == 4:
            return f(
                args[0].as_u64(),
                args[1].as_u64(),
                args[2].as_u64(),
                args[3].as_u64(),
            )
        if argc == 5:
            return f(
                args[0].as_u64(),
                args[1].as_u64(),
                args[2].as_u64(),
                args[3].as_u64(),
                args[4].as_u64(),
            )
        if argc == 6:
            return f(
                args[0].as_u64(),
                args[1].as_u64(),
                args[2].as_u64(),
                args[3].as_u64(),
                args[4].as_u64(),
                args[5].as_u64(),
            )
    if all_i32:
        if argc == 3:
            return f(args[0].as_i32(), args[1].as_i32(), args[2].as_i32())
        if argc == 4:
            return f(
                args[0].as_i32(),
                args[1].as_i32(),
                args[2].as_i32(),
                args[3].as_i32(),
            )
        if argc == 5:
            return f(
                args[0].as_i32(),
                args[1].as_i32(),
                args[2].as_i32(),
                args[3].as_i32(),
                args[4].as_i32(),
            )
        if argc == 6:
            return f(
                args[0].as_i32(),
                args[1].as_i32(),
                args[2].as_i32(),
                args[3].as_i32(),
                args[4].as_i32(),
                args[5].as_i32(),
            )
    if all_f64:
        if argc == 3:
            return f(args[0].as_f64(), args[1].as_f64(), args[2].as_f64())
        if argc == 4:
            return f(
                args[0].as_f64(),
                args[1].as_f64(),
                args[2].as_f64(),
                args[3].as_f64(),
            )
        if argc == 5:
            return f(
                args[0].as_f64(),
                args[1].as_f64(),
                args[2].as_f64(),
                args[3].as_f64(),
                args[4].as_f64(),
            )
        if argc == 6:
            return f(
                args[0].as_f64(),
                args[1].as_f64(),
                args[2].as_f64(),
                args[3].as_f64(),
                args[4].as_f64(),
                args[5].as_f64(),
            )
    return None


def invoke_ffi_from_libs(
    sym_name: String,
    ffi_args: List[FFIArgValue],
    ret_kind: FFIArgKind,
    interpreter_libs: List[String],
    mut ffi_cache: FFILibCache,
    policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
) -> FFIInvokeResult:
    """Policy-gated, ABI-validated C-FFI invocation across cached `OwnedDLHandle`s.
    """
    if policy == ComptimeFFIPolicy.disabled_lsp:
        return FFIInvokeResult.fail(
            FFIInvokeStatus.policy_disabled,
            String("comptime-external-call"),
            String(
                (
                    "comptime C-FFI is disabled by LSP policy for external"
                    " symbol '"
                ),
                sym_name,
                "'",
            ),
        )
    var argc = len(ffi_args)
    if argc > 6:
        return FFIInvokeResult.fail(
            FFIInvokeStatus.arity_exceeded,
            String("comptime-external-call"),
            String(
                "external FFI call '", sym_name, "' exceeds 6-argument limit"
            ),
        )
    for i in range(argc):
        if ffi_args[i].kind == FFIArgKind.void_ret:
            return FFIInvokeResult.fail(
                FFIInvokeStatus.unsupported_abi,
                String("comptime-ffi-unsupported-abi"),
                String(
                    "external FFI call '",
                    sym_name,
                    "' has void argument in C-ABI signature",
                ),
            )
    if len(interpreter_libs) == 0 or sym_name.byte_length() == 0:
        return FFIInvokeResult.fail(
            FFIInvokeStatus.symbol_not_found,
            String("comptime-external-call"),
            String(
                "external FFI symbol '",
                sym_name,
                "' not found in --interpreter-libs",
            ),
        )
    for li in range(len(interpreter_libs)):
        try:
            var hidx = ffi_cache.get_or_open(interpreter_libs[li])
            ref dl = ffi_cache.handles[hidx]
            if dl.check_symbol(sym_name):
                match ret_kind:
                    case .void_ret:
                        var r = _call_typed_c_fn[NoneType](
                            dl, sym_name, ffi_args
                        )
                        if r:
                            return FFIInvokeResult.ok(FFIArgValue.void_val())
                    case .i64:
                        var r = _call_typed_c_fn[Int64](dl, sym_name, ffi_args)
                        if case .some(v) = r:
                            return FFIInvokeResult.ok(FFIArgValue.from_i64(v))
                    case .u64:
                        var r = _call_typed_c_fn[UInt64](dl, sym_name, ffi_args)
                        if case .some(v) = r:
                            return FFIInvokeResult.ok(FFIArgValue.from_u64(v))
                    case .i32:
                        var r = _call_typed_c_fn[Int32](dl, sym_name, ffi_args)
                        if case .some(v) = r:
                            return FFIInvokeResult.ok(FFIArgValue.from_i32(v))
                    case .f64:
                        var r = _call_typed_c_fn[Float64](
                            dl, sym_name, ffi_args
                        )
                        if case .some(v) = r:
                            return FFIInvokeResult.ok(FFIArgValue.from_f64(v))
                    case .ptr_raw:
                        var r = _call_typed_c_fn[UInt64](dl, sym_name, ffi_args)
                        if case .some(v) = r:
                            return FFIInvokeResult.ok(
                                FFIArgValue.from_ptr_raw(v)
                            )
                return FFIInvokeResult.fail(
                    FFIInvokeStatus.unsupported_abi,
                    String("comptime-ffi-unsupported-abi"),
                    String(
                        "external FFI call '",
                        sym_name,
                        "' uses unsupported mixed C-ABI argument signature",
                    ),
                )
        except:
            pass
    return FFIInvokeResult.fail(
        FFIInvokeStatus.symbol_not_found,
        String("comptime-external-call"),
        String(
            "external FFI symbol '",
            sym_name,
            "' not found in --interpreter-libs",
        ),
    )


def invoke_ffi_from_libs(
    sym_name: String,
    ffi_args: List[FFIArgValue],
    ret_kind: FFIArgKind,
    interpreter_libs: List[String],
    policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
) -> FFIInvokeResult:
    """Stateless convenience overload of typed `invoke_ffi_from_libs`."""
    var tmp_cache = FFILibCache()
    return invoke_ffi_from_libs(
        sym_name, ffi_args, ret_kind, interpreter_libs, tmp_cache, policy
    )
