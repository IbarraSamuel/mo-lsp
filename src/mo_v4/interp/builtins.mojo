"""Minimal table of genuine `kgen`/`pop` primitive ops for `mo_v4.interp`.

Implements only low-level compiler primitives — zero hardcoded stdlib method
names (`DType.is_integral`, `DType.is_floating_point`, `DType.is_signed`, etc.
MUST evaluate from real `FrozenBaseImage` CoreIR bodies via `pop.dtype.to_ui8`,
`pop.simd.and`, and `pop.cmp`).

Covers:
- Integer/uint/float/bitwise arithmetic (`add`, `sub`, `mul`, `div`,
  `floordiv`, `rem`, `and`, `or`, `xor`, `shl`, `shr`, `neg`, `not`, `abs`,
  `min`, `max`, `select`, `mul_no_wrap`)
- Comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`)
- Casts (`trunc`, `zext`, `sext`, `bitcast`, `fptosi`, `sitofp`, `cast`,
  `cast_to_builtin`, `cast_from_builtin`)
- Layout primitives (`sizeof`, `alignof`, `bitwidthof`) derived from target
  triple pointer/alignment rules
- Target triple & `-D` define queries (`target_os`, `target_arch`, `is_gpu`,
  `is_nvidia_gpu`, `is_amd_gpu`, `is_apple_silicon`, `has_define`,
  `get_define`, `is_run_in_comptime_interpreter`)
- Low-level `DType` UI8 integer code primitives (`pop.dtype.to_ui8`,
  `pop.dtype.from_ui8`)

# upstream: Mojo/include/Mojo/POPDialect/POPOps.td
# upstream: Mojo/include/Mojo/KGENDialect/KGENEnums.td
# upstream: Mojo/include/Mojo/KGENDialect/KGENDType.h
# upstream: Mojo/lib/KGENDialect/KGENAttrsFolders.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import Dict, List, Optional
from std.math import ceil, floor, fma, round, trunc
from std.memory.unsafe import bitcast

from mo_v4.base import AnalysisStatus, IndeterminateReason
from mo_v4.core_ir import CoreOpKind
from mo_v4.interp.value import (
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
)


# ===-----------------------------------------------------------------------===#
# Diagnostic codes
# ===-----------------------------------------------------------------------===#

comptime E_COMPTIME_DIV_BY_ZERO: StaticString = "E_COMPTIME_DIV_BY_ZERO"
comptime E_COMPTIME_OVERFLOW: StaticString = "E_COMPTIME_OVERFLOW"
comptime E_COMPTIME_SHIFT_OUT_OF_RANGE: StaticString = "E_COMPTIME_SHIFT_OUT_OF_RANGE"
comptime E_COMPTIME_CAST_ERROR: StaticString = "E_COMPTIME_CAST_ERROR"
comptime E_COMPTIME_TYPE_ERROR: StaticString = "E_COMPTIME_TYPE_ERROR"
comptime E_COMPTIME_ARITY_ERROR: StaticString = "E_COMPTIME_ARITY_ERROR"
comptime E_COMPTIME_UNDEFINED_DEFINE: StaticString = "E_COMPTIME_UNDEFINED_DEFINE"
comptime E_COMPTIME_INDEX_ERROR: StaticString = "E_COMPTIME_INDEX_ERROR"


# ===-----------------------------------------------------------------------===#
# Ground-truth `DType` UI8 integer codes (verified against `mojo 1.3.0` and
# `Mojo/stdlib/std/builtin/dtype.mojo` / `src/mo_v4/mojoc_base/lower.mojo`).
# Used ONLY for `pop.dtype.to_ui8`/`from_ui8` and target layout sizing — ZERO
# hardcoded `DType.is_integral` / `DType.is_floating_point` predicates!
# ===-----------------------------------------------------------------------===#

comptime DTYPE_CODE_INVALID: UInt64 = 0
comptime DTYPE_CODE_BOOL: UInt64 = 1
comptime DTYPE_CODE_INDEX: UInt64 = 3
comptime DTYPE_CODE_UINDEX: UInt64 = 4
comptime DTYPE_CODE_FLOAT4_E2M1FN: UInt64 = 64
comptime DTYPE_CODE_FLOAT6_E2M3FN: UInt64 = 65
comptime DTYPE_CODE_FLOAT6_E3M2FN: UInt64 = 66
comptime DTYPE_CODE_FLOAT8_E8M0FNU: UInt64 = 73
comptime DTYPE_CODE_FLOAT8_E3M4: UInt64 = 74
comptime DTYPE_CODE_FLOAT8_E4M3FN: UInt64 = 75
comptime DTYPE_CODE_FLOAT8_E4M3FNUZ: UInt64 = 76
comptime DTYPE_CODE_FLOAT8_E5M2: UInt64 = 77
comptime DTYPE_CODE_FLOAT8_E5M2FNUZ: UInt64 = 78
comptime DTYPE_CODE_FLOAT16: UInt64 = 79
comptime DTYPE_CODE_BFLOAT16: UInt64 = 80
comptime DTYPE_CODE_FLOAT32: UInt64 = 81
comptime DTYPE_CODE_FLOAT64: UInt64 = 82
comptime DTYPE_CODE_UINT1: UInt64 = 128
comptime DTYPE_CODE_UINT2: UInt64 = 130
comptime DTYPE_CODE_UINT4: UInt64 = 132
comptime DTYPE_CODE_UINT8: UInt64 = 134
comptime DTYPE_CODE_INT8: UInt64 = 135
comptime DTYPE_CODE_UINT16: UInt64 = 136
comptime DTYPE_CODE_INT16: UInt64 = 137
comptime DTYPE_CODE_UINT32: UInt64 = 138
comptime DTYPE_CODE_INT32: UInt64 = 139
comptime DTYPE_CODE_UINT64: UInt64 = 140
comptime DTYPE_CODE_INT64: UInt64 = 141
comptime DTYPE_CODE_UINT128: UInt64 = 142
comptime DTYPE_CODE_INT128: UInt64 = 143
comptime DTYPE_CODE_UINT256: UInt64 = 144
comptime DTYPE_CODE_INT256: UInt64 = 145


# ===-----------------------------------------------------------------------===#
# Result type (matches `#105` contract with `eval.mojo`)
# ===-----------------------------------------------------------------------===#


struct BuiltinResult(Copyable, Movable):
    """Outcome of evaluating a single `kgen`/`pop` builtin primitive op."""

    var handled: Bool
    var value: ComptimeValue
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var diag_code: String
    var diag_message: String

    def __init__(
        out self,
        handled: Bool,
        value: ComptimeValue,
        status: AnalysisStatus,
        reason: IndeterminateReason,
        diag_code: String = "",
        diag_message: String = "",
    ):
        self.handled = handled
        self.value = value
        self.status = status
        self.reason = reason
        self.diag_code = diag_code
        self.diag_message = diag_message

    @staticmethod
    def unhandled() -> Self:
        return Self(
            handled=False,
            value=ComptimeValue.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP
            ),
            status=AnalysisStatus.INDETERMINATE,
            reason=IndeterminateReason.UNSUPPORTED_OP,
        )

    @staticmethod
    def ok(value: ComptimeValue) -> Self:
        return Self(
            handled=True,
            value=value,
            status=AnalysisStatus.KNOWN,
            reason=IndeterminateReason.NONE,
        )

    @staticmethod
    def failed(diag_code: String, diag_message: String) -> Self:
        return Self(
            handled=True,
            value=ComptimeValue.indeterminate(
                IndeterminateReason.UPSTREAM_ERROR
            ),
            status=AnalysisStatus.FAILED,
            reason=IndeterminateReason.UPSTREAM_ERROR,
            diag_code=diag_code,
            diag_message=diag_message,
        )

    @staticmethod
    def indeterminate(
        reason: IndeterminateReason,
        diag_code: String = "",
        diag_message: String = "",
    ) -> Self:
        return Self(
            handled=True,
            value=ComptimeValue.indeterminate(reason),
            status=AnalysisStatus.INDETERMINATE,
            reason=reason,
            diag_code=diag_code,
            diag_message=diag_message,
        )


# ===-----------------------------------------------------------------------===#
# Bitwidth & overflow helpers
# ===-----------------------------------------------------------------------===#


def _norm_bw(bitwidth: UInt16) -> UInt16:
    if bitwidth == 0 or bitwidth > 64:
        return 64
    return bitwidth


def _mask_u64(v: UInt64, bitwidth: UInt16) -> UInt64:
    var bw = _norm_bw(bitwidth)
    if bw >= 64:
        return v
    return v & ((UInt64(1) << UInt64(bw)) - UInt64(1))


def _sext_i64(bits: UInt64, from_bw: UInt16) -> Int64:
    var bw = _norm_bw(from_bw)
    if bw >= 64:
        return Int64(bits)
    var masked = _mask_u64(bits, bw)
    var sign_bit = UInt64(1) << UInt64(bw - 1)
    if (masked & sign_bit) != 0:
        var fill = ~((UInt64(1) << UInt64(bw)) - UInt64(1))
        return Int64(masked | fill)
    return Int64(masked)


def _signed_min_i64(bw: UInt16) -> Int64:
    var w = _norm_bw(bw)
    if w >= 64:
        return Int64.min
    return -(Int64(1) << Int64(w - 1))


def _signed_max_i64(bw: UInt16) -> Int64:
    var w = _norm_bw(bw)
    if w >= 64:
        return Int64.max
    return (Int64(1) << Int64(w - 1)) - Int64(1)


def _f64_from_bits(bits: UInt64) -> Float64:
    return bitcast[DType.float64](bits)


def _bits_from_f64(v: Float64) -> UInt64:
    return bitcast[DType.uint64](v)


def _f32_from_bits(bits: UInt32) -> Float32:
    return bitcast[DType.float32](bits)


def _bits_from_f32(v: Float32) -> UInt32:
    return bitcast[DType.uint32](v)


def _is_nan_f64(v: Float64) -> Bool:
    return v != v


def checked_add_i64(a: Int64, b: Int64) -> Optional[Int64]:
    var sum_u = UInt64(a) + UInt64(b)
    var res = Int64(sum_u)
    if ((a > 0) and (b > 0) and (res < 0)) or (
        (a < 0) and (b < 0) and (res >= 0)
    ):
        return None
    return Optional(res)


def checked_sub_i64(a: Int64, b: Int64) -> Optional[Int64]:
    var diff_u = UInt64(a) - UInt64(b)
    var res = Int64(diff_u)
    if ((a >= 0) and (b < 0) and (res < 0)) or (
        (a < 0) and (b > 0) and (res >= 0)
    ):
        return None
    return Optional(res)


def checked_mul_i64(a: Int64, b: Int64) -> Optional[Int64]:
    if a == 0 or b == 0:
        return Optional(Int64(0))
    if (a == Int64.min and b == -1) or (b == Int64.min and a == -1):
        return None
    var prod = Int64(UInt64(a) * UInt64(b))
    if prod // b != a:
        return None
    return Optional(prod)


def checked_add_u64(a: UInt64, b: UInt64) -> Optional[UInt64]:
    if UInt64.max - a < b:
        return None
    return Optional(a + b)


def checked_sub_u64(a: UInt64, b: UInt64) -> Optional[UInt64]:
    if a < b:
        return None
    return Optional(a - b)


def checked_mul_u64(a: UInt64, b: UInt64) -> Optional[UInt64]:
    if a == 0 or b == 0:
        return Optional(UInt64(0))
    if UInt64.max // a < b:
        return None
    return Optional(a * b)


def _floor_div_i64(a: Int64, b: Int64) -> Int64:
    # Mojo's `//` is Python-style floor division (`-7 // 3 == -3`).
    return a // b


def _trunc_div_i64(a: Int64, b: Int64) -> Int64:
    # Caller guarantees b != 0 and not (a == Int64.min and b == -1).
    var abs_a = UInt64(0) - UInt64(a) if a < 0 else UInt64(a)
    var abs_b = UInt64(0) - UInt64(b) if b < 0 else UInt64(b)
    var q_u = abs_a // abs_b
    if (a < 0) != (b < 0):
        return Int64(UInt64(0) - q_u)
    return Int64(q_u)


def _trunc_rem_i64(a: Int64, b: Int64) -> Int64:
    var q = _trunc_div_i64(a, b)
    return Int64(UInt64(a) - UInt64(q) * UInt64(b))


def _ceil_div_i64(a: Int64, b: Int64) -> Int64:
    # Since `//` is floor division: ceil(a/b) == floor(a/b) + (a % b != 0).
    var q = a // b
    if a % b != 0:
        return q + 1
    return q


def _ceil_div_u64(a: UInt64, b: UInt64) -> UInt64:
    var q = a // b
    if a % b != 0:
        return q + 1
    return q


def _check_non_concrete_val(v: ComptimeValue) -> Optional[BuiltinResult]:
    if v.is_indeterminate():
        return Optional(BuiltinResult.indeterminate(v.as_reason()))
    if v.is_symbolic():
        return Optional(
            BuiltinResult.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        )
    return None


def _propagate_non_concrete(args: Span[ComptimeValue, _]) -> Optional[BuiltinResult]:
    for i in range(len(args)):
        if case .some(prop) = _check_non_concrete_val(args[i]):
            return Optional(prop.copy())
    return None


# ===-----------------------------------------------------------------------===#
# Target triple parsing & layout rules
# # upstream: Mojo/include/Mojo/KGENDialect/KGENEnums.td:54-65
# # upstream: Mojo/stdlib/std/sys/info.mojo
# ===-----------------------------------------------------------------------===#


def _to_lower_ascii(text: String) -> String:
    var bs = text.as_bytes()
    var out = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        var b = bs[i]
        if b >= 65 and b <= 90:
            out.append(b + 32)
        else:
            out.append(b)
    return String(StringSpan(unsafe_from_utf8=out))


def _starts_with(s: String, prefix: String) -> Bool:
    var sb = s.as_bytes()
    var pb = prefix.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _split_triple(triple: String) -> List[String]:
    var parts = List[String]()
    var bs = triple.as_bytes()
    var start = 0
    for i in range(len(bs)):
        if bs[i] == 45:  # '-'
            parts.append(String(StringSpan(unsafe_from_utf8=bs[start:i])))
            start = i + 1
    parts.append(String(StringSpan(unsafe_from_utf8=bs[start:len(bs)])))
    return parts^


struct TargetLayoutInfo(Copyable, Movable):
    """Target triple components and ABI scalar/pointer layout rules."""

    var triple: String
    var arch: String
    var vendor: String
    var os: String
    var env: String
    var pointer_bytes: UInt64
    var pointer_align: UInt64
    var index_bytes: UInt64
    var int64_align: UInt64
    var float64_align: UInt64
    var int128_align: UInt64
    var int256_align: UInt64

    def __init__(
        out self,
        triple: String,
        arch: String,
        vendor: String,
        os: String,
        env: String,
        pointer_bytes: UInt64,
        pointer_align: UInt64,
        index_bytes: UInt64,
        int64_align: UInt64,
        float64_align: UInt64,
        int128_align: UInt64,
        int256_align: UInt64,
    ):
        self.triple = triple
        self.arch = arch
        self.vendor = vendor
        self.os = os
        self.env = env
        self.pointer_bytes = pointer_bytes
        self.pointer_align = pointer_align
        self.index_bytes = index_bytes
        self.int64_align = int64_align
        self.float64_align = float64_align
        self.int128_align = int128_align
        self.int256_align = int256_align

    def is_nvidia_gpu(self) -> Bool:
        return self.arch == "nvptx64" or self.arch == "nvptx"

    def is_amd_gpu(self) -> Bool:
        # Match Mojo/stdlib/std/sys/info.mojo:813-815 (legacy amdgcn and amdgpu).
        return self.arch == "amdgcn" or self.arch == "amdgpu"

    def is_gpu(self) -> Bool:
        return (
            self.is_nvidia_gpu()
            or self.is_amd_gpu()
            or self.arch == "metal"
            or self.arch == "air64"
            or self.arch == "spirv"
            or self.arch == "spirv64"
        )

    def is_apple_silicon(self) -> Bool:
        var is_arm64 = self.arch == "arm64" or self.arch == "aarch64"
        var is_apple = (
            self.vendor == "apple"
            or self.os == "darwin"
            or self.os == "macos"
            or _starts_with(self.os, "macosx")
        )
        return is_arm64 and is_apple


def parse_target_triple(target_triple: String) -> TargetLayoutInfo:
    """Parse an LLVM-style target triple into layout and target query fields.

    Supports `x86_64`, `aarch64`/`arm64`, `nvptx64`, `amdgcn`/`amdgpu`,
    `riscv64`, `wasm64`, and 32-bit `i386`/`i686`/`arm`/`armv7`/`nvptx`/`wasm32`.
    """
    var lower = _to_lower_ascii(target_triple)
    var parts = _split_triple(lower)
    var arch = parts[0] if len(parts) >= 1 and parts[0].byte_length() > 0 else String("x86_64")
    var vendor = parts[1] if len(parts) >= 2 else String("unknown")
    var os = parts[2] if len(parts) >= 3 else String("unknown")
    var env = parts[3] if len(parts) >= 4 else String("")

    # Handle 2-part triples like "arm64-apple" or "nvptx64-cuda".
    if len(parts) == 2:
        if vendor == "linux" or vendor == "darwin" or vendor == "macos" or vendor == "windows" or vendor == "cuda" or vendor == "amdhsa":
            os = vendor
            vendor = String("unknown")

    var is_32bit = (
        arch == "i386"
        or arch == "i486"
        or arch == "i586"
        or arch == "i686"
        or arch == "arm"
        or _starts_with(arch, "armv")
        or arch == "nvptx"
        or arch == "wasm32"
        or arch == "riscv32"
    )
    var ptr_bytes: UInt64 = 4 if is_32bit else 8
    var is_x86_32 = arch == "i386" or arch == "i486" or arch == "i586" or arch == "i686"
    var i64_align: UInt64 = 4 if is_x86_32 else 8
    var f64_align: UInt64 = 4 if is_x86_32 else 8
    var i128_align: UInt64 = 8 if is_32bit else 16
    var i256_align: UInt64 = 8 if is_32bit else 32

    return TargetLayoutInfo(
        triple=lower,
        arch=arch,
        vendor=vendor,
        os=os,
        env=env,
        pointer_bytes=ptr_bytes,
        pointer_align=ptr_bytes,
        index_bytes=ptr_bytes,
        int64_align=i64_align,
        float64_align=f64_align,
        int128_align=i128_align,
        int256_align=i256_align,
    )


def _align_up(offset: UInt64, align: UInt64) -> UInt64:
    if align <= 1:
        return offset
    var rem = offset % align
    if rem == 0:
        return offset
    return offset + (align - rem)


# ===-----------------------------------------------------------------------===#
# Layout primitives: sizeof / alignof / bitwidthof
# # upstream: Mojo/include/Mojo/KGENDialect/KGENEnums.td:64-65
# # upstream: Mojo/stdlib/std/sys/info.mojo:1506-1666
# ===-----------------------------------------------------------------------===#


def dtype_sizeof(dtype_code: UInt64, target_triple: String) -> UInt64:
    """Return storage size in bytes for a `DType` UI8 code on `target_triple`."""
    var info = parse_target_triple(target_triple)
    if dtype_code == DTYPE_CODE_BOOL:
        return 1
    if dtype_code == DTYPE_CODE_INDEX or dtype_code == DTYPE_CODE_UINDEX:
        return info.index_bytes
    if (
        dtype_code == DTYPE_CODE_UINT1
        or dtype_code == DTYPE_CODE_UINT2
        or dtype_code == DTYPE_CODE_UINT4
        or dtype_code == DTYPE_CODE_UINT8
        or dtype_code == DTYPE_CODE_INT8
        or dtype_code == DTYPE_CODE_FLOAT4_E2M1FN
        or dtype_code == DTYPE_CODE_FLOAT6_E2M3FN
        or dtype_code == DTYPE_CODE_FLOAT6_E3M2FN
        or dtype_code == DTYPE_CODE_FLOAT8_E8M0FNU
        or dtype_code == DTYPE_CODE_FLOAT8_E3M4
        or dtype_code == DTYPE_CODE_FLOAT8_E4M3FN
        or dtype_code == DTYPE_CODE_FLOAT8_E4M3FNUZ
        or dtype_code == DTYPE_CODE_FLOAT8_E5M2
        or dtype_code == DTYPE_CODE_FLOAT8_E5M2FNUZ
    ):
        return 1
    if (
        dtype_code == DTYPE_CODE_UINT16
        or dtype_code == DTYPE_CODE_INT16
        or dtype_code == DTYPE_CODE_FLOAT16
        or dtype_code == DTYPE_CODE_BFLOAT16
    ):
        return 2
    if (
        dtype_code == DTYPE_CODE_UINT32
        or dtype_code == DTYPE_CODE_INT32
        or dtype_code == DTYPE_CODE_FLOAT32
    ):
        return 4
    if (
        dtype_code == DTYPE_CODE_UINT64
        or dtype_code == DTYPE_CODE_INT64
        or dtype_code == DTYPE_CODE_FLOAT64
    ):
        return 8
    if dtype_code == DTYPE_CODE_UINT128 or dtype_code == DTYPE_CODE_INT128:
        return 16
    if dtype_code == DTYPE_CODE_UINT256 or dtype_code == DTYPE_CODE_INT256:
        return 32
    return 0


def dtype_alignof(dtype_code: UInt64, target_triple: String) -> UInt64:
    """Return ABI alignment in bytes for a `DType` UI8 code on `target_triple`."""
    var info = parse_target_triple(target_triple)
    if dtype_code == DTYPE_CODE_INDEX or dtype_code == DTYPE_CODE_UINDEX:
        return info.pointer_align
    if dtype_code == DTYPE_CODE_UINT64 or dtype_code == DTYPE_CODE_INT64:
        return info.int64_align
    if dtype_code == DTYPE_CODE_FLOAT64:
        return info.float64_align
    if dtype_code == DTYPE_CODE_UINT128 or dtype_code == DTYPE_CODE_INT128:
        return info.int128_align
    if dtype_code == DTYPE_CODE_UINT256 or dtype_code == DTYPE_CODE_INT256:
        return info.int256_align
    return dtype_sizeof(dtype_code, target_triple)


def dtype_bitwidthof(dtype_code: UInt64, target_triple: String) -> UInt64:
    """Return storage bit width (`8 * sizeof`) matching `sys.info.bit_width_of`."""
    return dtype_sizeof(dtype_code, target_triple) * 8


def value_alignof(
    v: ComptimeValue, store: ComptimeValueStore, target_triple: String
) -> Optional[UInt64]:
    """Compute ABI alignment in bytes for a `ComptimeValue`."""
    var info = parse_target_triple(target_triple)
    var k = v.kind
    if k == ComptimeValueKind.UNIT:
        return Optional(UInt64(1))
    if k == ComptimeValueKind.BOOL:
        return Optional(UInt64(1))
    if k == ComptimeValueKind.INT or k == ComptimeValueKind.UINT:
        var bw = _norm_bw(v.bitwidth)
        if bw <= 8:
            return Optional(UInt64(1))
        if bw <= 16:
            return Optional(UInt64(2))
        if bw <= 32:
            return Optional(UInt64(4))
        return Optional(info.int64_align)
    if k == ComptimeValueKind.FLOAT:
        var bw = _norm_bw(v.bitwidth)
        if bw <= 8:
            return Optional(UInt64(1))
        if bw <= 16:
            return Optional(UInt64(2))
        if bw <= 32:
            return Optional(UInt64(4))
        return Optional(info.float64_align)
    if k == ComptimeValueKind.DTYPE:
        var a = dtype_alignof(v.as_dtype_code(), target_triple)
        return Optional(a) if a > 0 else None
    if k == ComptimeValueKind.REF:
        return Optional(info.pointer_align)
    if k == ComptimeValueKind.TUPLE:
        var elems = store.get_tuple(v)
        var max_a: UInt64 = 1
        for i in range(len(elems)):
            if case .some(ea) = value_alignof(elems[i], store, target_triple):
                if ea > max_a:
                    max_a = ea
            else:
                return None
        return Optional(max_a)
    if k == ComptimeValueKind.ARRAY:
        var elems = store.get_array(v)
        if len(elems) == 0:
            return Optional(UInt64(1))
        return value_alignof(elems[0], store, target_triple)
    if k == ComptimeValueKind.STRUCT:
        var sv = store.get_struct(v)
        var max_a: UInt64 = 1
        for i in range(len(sv.field_values)):
            if case .some(fa) = value_alignof(
                sv.field_values[i], store, target_triple
            ):
                if fa > max_a:
                    max_a = fa
            else:
                return None
        return Optional(max_a)
    return None


def value_sizeof(
    v: ComptimeValue, store: ComptimeValueStore, target_triple: String
) -> Optional[UInt64]:
    """Compute ABI storage size in bytes for a `ComptimeValue`."""
    var info = parse_target_triple(target_triple)
    var k = v.kind
    if k == ComptimeValueKind.UNIT:
        return Optional(UInt64(0))
    if k == ComptimeValueKind.BOOL:
        return Optional(UInt64(1))
    if (
        k == ComptimeValueKind.INT
        or k == ComptimeValueKind.UINT
        or k == ComptimeValueKind.FLOAT
    ):
        var bw = _norm_bw(v.bitwidth)
        return Optional(UInt64((Int(bw) + 7) // 8))
    if k == ComptimeValueKind.DTYPE:
        var s = dtype_sizeof(v.as_dtype_code(), target_triple)
        return Optional(s) if s > 0 else None
    if k == ComptimeValueKind.REF:
        return Optional(info.pointer_bytes)
    if k == ComptimeValueKind.TUPLE:
        var elems = store.get_tuple(v)
        var off: UInt64 = 0
        var max_a: UInt64 = 1
        for i in range(len(elems)):
            var es = value_sizeof(elems[i], store, target_triple)
            var ea = value_alignof(elems[i], store, target_triple)
            if case .some(s) = es:
                if case .some(a) = ea:
                    off = _align_up(off, a) + s
                    if a > max_a:
                        max_a = a
                else:
                    return None
            else:
                return None
        return Optional(_align_up(off, max_a))
    if k == ComptimeValueKind.ARRAY:
        var elems = store.get_array(v)
        if len(elems) == 0:
            return Optional(UInt64(0))
        if case .some(es) = value_sizeof(elems[0], store, target_triple):
            if case .some(ea) = value_alignof(elems[0], store, target_triple):
                return Optional(_align_up(es, ea) * UInt64(len(elems)))
        return None
    if k == ComptimeValueKind.STRUCT:
        var sv = store.get_struct(v)
        var off: UInt64 = 0
        var max_a: UInt64 = 1
        for i in range(len(sv.field_values)):
            var fs = value_sizeof(sv.field_values[i], store, target_triple)
            var fa = value_alignof(sv.field_values[i], store, target_triple)
            if case .some(s) = fs:
                if case .some(a) = fa:
                    off = _align_up(off, a) + s
                    if a > max_a:
                        max_a = a
                else:
                    return None
            else:
                return None
        return Optional(_align_up(off, max_a))
    return None


def value_bitwidthof(
    v: ComptimeValue, store: ComptimeValueStore, target_triple: String
) -> Optional[UInt64]:
    if case .some(sz) = value_sizeof(v, store, target_triple):
        return Optional(sz * 8)
    return None


# ===-----------------------------------------------------------------------===#
# Primitive evaluators: arithmetic, bitwise, comparisons, casts
# ===-----------------------------------------------------------------------===#


def eval_binary_arith(
    op: String, lhs: ComptimeValue, rhs: ComptimeValue
) -> BuiltinResult:
    """Evaluate binary arithmetic/bitwise op (`pop.add`/`sub`/`mul`/`div`/`rem`/`and`/`or`/`xor`/`shl`/`shr`/`min`/`max`/`floordiv`/`mul_no_wrap`)."""
    # Signed integer path
    if (
        lhs.kind == ComptimeValueKind.INT
        and rhs.kind == ComptimeValueKind.INT
    ):
        var bw = _norm_bw(lhs.bitwidth)
        var a = _sext_i64(UInt64(lhs.as_int()), bw)
        var b = _sext_i64(UInt64(rhs.as_int()), bw)
        if op == "add":
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(a) + UInt64(b), bw), bw)
            )
        if op == "sub":
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(a) - UInt64(b), bw), bw)
            )
        if op == "mul":
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(a) * UInt64(b), bw), bw)
            )
        if op == "mul_no_wrap":
            if case .some(p) = checked_mul_i64(a, b):
                if p < _signed_min_i64(bw) or p > _signed_max_i64(bw):
                    return BuiltinResult.failed(
                        String(E_COMPTIME_OVERFLOW),
                        String("signed integer multiplication overflow"),
                    )
                return BuiltinResult.ok(ComptimeValue.int_val(p, bw))
            return BuiltinResult.failed(
                String(E_COMPTIME_OVERFLOW),
                String("signed integer multiplication overflow"),
            )
        if op == "div":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            if a == _signed_min_i64(bw) and b == -1:
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer division overflow"),
                )
            return BuiltinResult.ok(ComptimeValue.int_val(a // b, bw))
        if op == "div_s":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            if a == _signed_min_i64(bw) and b == -1:
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer division overflow"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(_trunc_div_i64(a, b), bw)
            )
        if op == "div_u":
            var ua = _mask_u64(UInt64(a), bw)
            var ub = _mask_u64(UInt64(b), bw)
            if ub == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            return BuiltinResult.ok(ComptimeValue.uint_val(ua // ub, bw))
        if op == "floordiv" or op == "floor_div_s":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            if a == _signed_min_i64(bw) and b == -1:
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer floor division overflow"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(_floor_div_i64(a, b), bw)
            )
        if op == "ceil_div_s":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            if a == _signed_min_i64(bw) and b == -1:
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer ceil division overflow"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(_ceil_div_i64(a, b), bw)
            )
        if op == "ceil_div_u":
            var ua = _mask_u64(UInt64(a), bw)
            var ub = _mask_u64(UInt64(b), bw)
            if ub == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_ceil_div_u64(ua, ub), bw)
            )
        if op == "rem":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("remainder by zero in comptime evaluation"),
                )
            if a == _signed_min_i64(bw) and b == -1:
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer remainder overflow"),
                )
            return BuiltinResult.ok(ComptimeValue.int_val(a % b, bw))
        if op == "rem_s":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("remainder by zero in comptime evaluation"),
                )
            if a == _signed_min_i64(bw) and b == -1:
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer remainder overflow"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(_trunc_rem_i64(a, b), bw)
            )
        if op == "rem_u":
            var ua = _mask_u64(UInt64(a), bw)
            var ub = _mask_u64(UInt64(b), bw)
            if ub == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("remainder by zero in comptime evaluation"),
                )
            return BuiltinResult.ok(ComptimeValue.uint_val(ua % ub, bw))
        if op == "and":
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(a & b), bw), bw)
            )
        if op == "or":
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(a | b), bw), bw)
            )
        if op == "xor":
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(a ^ b), bw), bw)
            )
        if op == "shl":
            if b < 0 or b >= Int64(bw):
                return BuiltinResult.failed(
                    String(E_COMPTIME_SHIFT_OUT_OF_RANGE),
                    String("shift amount out of range"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(
                    _sext_i64(UInt64(a) << UInt64(b), bw), bw
                )
            )
        if op == "shr":
            if b < 0 or b >= Int64(bw):
                return BuiltinResult.failed(
                    String(E_COMPTIME_SHIFT_OUT_OF_RANGE),
                    String("shift amount out of range"),
                )
            return BuiltinResult.ok(ComptimeValue.int_val(a >> b, bw))
        if op == "min":
            return BuiltinResult.ok(
                ComptimeValue.int_val(a if a < b else b, bw)
            )
        if op == "max":
            return BuiltinResult.ok(
                ComptimeValue.int_val(a if a > b else b, bw)
            )
        return BuiltinResult.unhandled()

    # Unsigned integer path
    if (
        lhs.kind == ComptimeValueKind.UINT
        and rhs.kind == ComptimeValueKind.UINT
    ):
        var bw = _norm_bw(lhs.bitwidth)
        var a = _mask_u64(lhs.as_uint(), bw)
        var b = _mask_u64(rhs.as_uint(), bw)
        if op == "add":
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(a + b, bw), bw)
            )
        if op == "sub":
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(a - b, bw), bw)
            )
        if op == "mul":
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(a * b, bw), bw)
            )
        if op == "mul_no_wrap":
            if case .some(p) = checked_mul_u64(a, b):
                if p != _mask_u64(p, bw):
                    return BuiltinResult.failed(
                        String(E_COMPTIME_OVERFLOW),
                        String("unsigned integer multiplication overflow"),
                    )
                return BuiltinResult.ok(ComptimeValue.uint_val(p, bw))
            return BuiltinResult.failed(
                String(E_COMPTIME_OVERFLOW),
                String("unsigned integer multiplication overflow"),
            )
        if op == "div" or op == "div_u" or op == "floordiv":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            return BuiltinResult.ok(ComptimeValue.uint_val(a // b, bw))
        if op == "ceil_div_u":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("division by zero in comptime evaluation"),
                )
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_ceil_div_u64(a, b), bw)
            )
        if op == "rem" or op == "rem_u":
            if b == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_DIV_BY_ZERO),
                    String("remainder by zero in comptime evaluation"),
                )
            return BuiltinResult.ok(ComptimeValue.uint_val(a % b, bw))
        if op == "and":
            return BuiltinResult.ok(ComptimeValue.uint_val(a & b, bw))
        if op == "or":
            return BuiltinResult.ok(ComptimeValue.uint_val(a | b, bw))
        if op == "xor":
            return BuiltinResult.ok(ComptimeValue.uint_val(a ^ b, bw))
        if op == "shl":
            if b >= UInt64(bw):
                return BuiltinResult.failed(
                    String(E_COMPTIME_SHIFT_OUT_OF_RANGE),
                    String("shift amount out of range"),
                )
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(a << b, bw), bw)
            )
        if op == "shr":
            if b >= UInt64(bw):
                return BuiltinResult.failed(
                    String(E_COMPTIME_SHIFT_OUT_OF_RANGE),
                    String("shift amount out of range"),
                )
            return BuiltinResult.ok(ComptimeValue.uint_val(a >> b, bw))
        if op == "min":
            return BuiltinResult.ok(
                ComptimeValue.uint_val(a if a < b else b, bw)
            )
        if op == "max":
            return BuiltinResult.ok(
                ComptimeValue.uint_val(a if a > b else b, bw)
            )
        return BuiltinResult.unhandled()

    # Floating-point path (IEEE 754 semantics)
    if (
        lhs.kind == ComptimeValueKind.FLOAT
        and rhs.kind == ComptimeValueKind.FLOAT
    ):
        var bw = _norm_bw(lhs.bitwidth)
        var a = lhs.as_float()
        var b = rhs.as_float()
        if op == "add":
            var r = a + b
            if bw == 32:
                r = Float64(Float32(r))
            return BuiltinResult.ok(ComptimeValue.float_val(r, bw))
        if op == "sub":
            var r = a - b
            if bw == 32:
                r = Float64(Float32(r))
            return BuiltinResult.ok(ComptimeValue.float_val(r, bw))
        if op == "mul":
            var r = a * b
            if bw == 32:
                r = Float64(Float32(r))
            return BuiltinResult.ok(ComptimeValue.float_val(r, bw))
        if op == "div":
            var r = a / b
            if bw == 32:
                r = Float64(Float32(r))
            return BuiltinResult.ok(ComptimeValue.float_val(r, bw))
        if op == "rem":
            var r = a % b
            if bw == 32:
                r = Float64(Float32(r))
            return BuiltinResult.ok(ComptimeValue.float_val(r, bw))
        if op == "min":
            if _is_nan_f64(a):
                return BuiltinResult.ok(ComptimeValue.float_val(b, bw))
            if _is_nan_f64(b):
                return BuiltinResult.ok(ComptimeValue.float_val(a, bw))
            return BuiltinResult.ok(
                ComptimeValue.float_val(a if a < b else b, bw)
            )
        if op == "max":
            if _is_nan_f64(a):
                return BuiltinResult.ok(ComptimeValue.float_val(b, bw))
            if _is_nan_f64(b):
                return BuiltinResult.ok(ComptimeValue.float_val(a, bw))
            return BuiltinResult.ok(
                ComptimeValue.float_val(a if a > b else b, bw)
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("unsupported floating-point op '", op, "'"),
        )

    # Boolean logical/bitwise path
    if (
        lhs.kind == ComptimeValueKind.BOOL
        and rhs.kind == ComptimeValueKind.BOOL
    ):
        var a = lhs.as_bool()
        var b = rhs.as_bool()
        if op == "and":
            return BuiltinResult.ok(ComptimeValue.bool_val(a and b))
        if op == "or":
            return BuiltinResult.ok(ComptimeValue.bool_val(a or b))
        if op == "xor":
            return BuiltinResult.ok(ComptimeValue.bool_val(a != b))
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("unsupported bool op '", op, "'"),
        )

    return BuiltinResult.failed(
        String(E_COMPTIME_TYPE_ERROR),
        String("mismatched operand types for binary op '", op, "'"),
    )


def eval_unary_arith(op: String, v: ComptimeValue) -> BuiltinResult:
    """Evaluate unary primitive ops (`pop.neg`, `pop.abs`, `not`)."""
    if op == "neg":
        if v.kind == ComptimeValueKind.INT:
            var bw = _norm_bw(v.bitwidth)
            var a = _sext_i64(UInt64(v.as_int()), bw)
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(UInt64(0) - UInt64(a), bw), bw)
            )
        if v.kind == ComptimeValueKind.UINT:
            var bw = _norm_bw(v.bitwidth)
            var a = _mask_u64(v.as_uint(), bw)
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(UInt64(0) - a, bw), bw)
            )
        if v.kind == ComptimeValueKind.FLOAT:
            return BuiltinResult.ok(
                ComptimeValue.float_val(-v.as_float(), _norm_bw(v.bitwidth))
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR), String("invalid operand for neg")
        )
    if op == "abs":
        if v.kind == ComptimeValueKind.INT:
            var bw = _norm_bw(v.bitwidth)
            var a = _sext_i64(UInt64(v.as_int()), bw)
            if a == _signed_min_i64(bw):
                return BuiltinResult.failed(
                    String(E_COMPTIME_OVERFLOW),
                    String("signed integer abs overflow"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(-a if a < 0 else a, bw)
            )
        if v.kind == ComptimeValueKind.UINT:
            return BuiltinResult.ok(v)
        if v.kind == ComptimeValueKind.FLOAT:
            var f = v.as_float()
            return BuiltinResult.ok(
                ComptimeValue.float_val(
                    -f if f < 0.0 else f, _norm_bw(v.bitwidth)
                )
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR), String("invalid operand for abs")
        )
    if op == "not":
        if v.kind == ComptimeValueKind.BOOL:
            return BuiltinResult.ok(ComptimeValue.bool_val(not v.as_bool()))
        if v.kind == ComptimeValueKind.INT:
            var bw = _norm_bw(v.bitwidth)
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(~UInt64(v.as_int()), bw), bw)
            )
        if v.kind == ComptimeValueKind.UINT:
            var bw = _norm_bw(v.bitwidth)
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(~v.as_uint(), bw), bw)
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR), String("invalid operand for not")
        )
    return BuiltinResult.unhandled()


# ===-----------------------------------------------------------------------===#
# Pure rounding, FMA, array, and SIMD primitives
# # upstream: Mojo/include/Mojo/POPDialect/POPOps.td:90,110,130,150,527,788-944,1311-1459,2597-2620
# ===-----------------------------------------------------------------------===#


def eval_rounding_unary(op: String, v: ComptimeValue) -> BuiltinResult:
    """Evaluate `pop.floor`, `pop.ceil`, `pop.trunc`, and `pop.round` (round-half-to-even).

    Integer, unsigned, and boolean scalars pass through unchanged per POPOps.td.
    """
    if (
        v.kind == ComptimeValueKind.INT
        or v.kind == ComptimeValueKind.UINT
        or v.kind == ComptimeValueKind.BOOL
    ):
        return BuiltinResult.ok(v)
    if v.kind == ComptimeValueKind.FLOAT:
        var bw = v.bitwidth if v.bitwidth != 0 else UInt16(64)
        if bw != 32 and bw != 64:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported float width ", bw, " for ", op),
            )
        if bw == 32:
            var f32 = Float32(v.as_float())
            var r32: Float32
            if op == "floor":
                r32 = floor(f32)
            elif op == "ceil":
                r32 = ceil(f32)
            elif op == "trunc":
                r32 = trunc(f32)
            elif op == "round":
                r32 = round(f32)
            else:
                return BuiltinResult.unhandled()
            return BuiltinResult.ok(ComptimeValue.float_val(Float64(r32), 32))
        var f64 = v.as_float()
        var r64: Float64
        if op == "floor":
            r64 = floor(f64)
        elif op == "ceil":
            r64 = ceil(f64)
        elif op == "trunc":
            r64 = trunc(f64)
        elif op == "round":
            r64 = round(f64)
        else:
            return BuiltinResult.unhandled()
        return BuiltinResult.ok(ComptimeValue.float_val(r64, 64))
    return BuiltinResult.failed(
        String(E_COMPTIME_TYPE_ERROR),
        String("invalid operand type for ", op),
    )


def eval_fma(
    a: ComptimeValue,
    b: ComptimeValue,
    c: ComptimeValue,
    mut store: ComptimeValueStore,
) -> BuiltinResult:
    """Evaluate `pop.fma(a, b, c)` = `a * b + c` (fused for Float32/Float64)."""
    if case .some(prop) = _check_non_concrete_val(a):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(b):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(c):
        return prop.copy()
    if (
        a.kind == ComptimeValueKind.ARRAY
        and b.kind == ComptimeValueKind.ARRAY
        and c.kind == ComptimeValueKind.ARRAY
    ):
        var ea = store.get_array(a)
        var eb = store.get_array(b)
        var ec = store.get_array(c)
        if len(ea) != len(eb) or len(ea) != len(ec):
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("mismatched vector lengths for pop.fma"),
            )
        var out = List[ComptimeValue](capacity=len(ea))
        for i in range(len(ea)):
            var er = eval_fma(ea[i], eb[i], ec[i], store)
            if er.status != AnalysisStatus.KNOWN:
                return er.copy()
            out.append(er.value)
        return BuiltinResult.ok(store.intern_array(out))
    if (
        a.kind == ComptimeValueKind.FLOAT
        and b.kind == ComptimeValueKind.FLOAT
        and c.kind == ComptimeValueKind.FLOAT
    ):
        var bw_a = a.bitwidth if a.bitwidth != 0 else UInt16(64)
        var bw_b = b.bitwidth if b.bitwidth != 0 else UInt16(64)
        var bw_c = c.bitwidth if c.bitwidth != 0 else UInt16(64)
        if (
            (bw_a != 32 and bw_a != 64)
            or (bw_b != 32 and bw_b != 64)
            or (bw_c != 32 and bw_c != 64)
        ):
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported float width for pop.fma"),
            )
        if bw_a != bw_b or bw_a != bw_c:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("mismatched float operand widths for pop.fma"),
            )
        if bw_a == 32:
            var r32 = fma(
                Float32(a.as_float()),
                Float32(b.as_float()),
                Float32(c.as_float()),
            )
            return BuiltinResult.ok(ComptimeValue.float_val(Float64(r32), 32))
        var r64 = fma(a.as_float(), b.as_float(), c.as_float())
        return BuiltinResult.ok(ComptimeValue.float_val(r64, 64))
    if (
        a.kind == ComptimeValueKind.INT
        and b.kind == ComptimeValueKind.INT
        and c.kind == ComptimeValueKind.INT
    ):
        if a.bitwidth > 64 or b.bitwidth > 64 or c.bitwidth > 64:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported >64-bit integer width for pop.fma"),
            )
        var bw_a = _norm_bw(a.bitwidth)
        var bw_b = _norm_bw(b.bitwidth)
        var bw_c = _norm_bw(c.bitwidth)
        if bw_a != bw_b or bw_a != bw_c:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("mismatched integer operand widths for pop.fma"),
            )
        var av = UInt64(_sext_i64(UInt64(a.as_int()), bw_a))
        var bv = UInt64(_sext_i64(UInt64(b.as_int()), bw_a))
        var cv = UInt64(_sext_i64(UInt64(c.as_int()), bw_a))
        return BuiltinResult.ok(
            ComptimeValue.int_val(_sext_i64(av * bv + cv, bw_a), bw_a)
        )
    if (
        a.kind == ComptimeValueKind.UINT
        and b.kind == ComptimeValueKind.UINT
        and c.kind == ComptimeValueKind.UINT
    ):
        if a.bitwidth > 64 or b.bitwidth > 64 or c.bitwidth > 64:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported >64-bit unsigned integer width for pop.fma"),
            )
        var bw_a = _norm_bw(a.bitwidth)
        var bw_b = _norm_bw(b.bitwidth)
        var bw_c = _norm_bw(c.bitwidth)
        if bw_a != bw_b or bw_a != bw_c:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("mismatched unsigned operand widths for pop.fma"),
            )
        var av = _mask_u64(a.as_uint(), bw_a)
        var bv = _mask_u64(b.as_uint(), bw_a)
        var cv = _mask_u64(c.as_uint(), bw_a)
        return BuiltinResult.ok(
            ComptimeValue.uint_val(_mask_u64(av * bv + cv, bw_a), bw_a)
        )
    return BuiltinResult.failed(
        String(E_COMPTIME_TYPE_ERROR),
        String("mismatched operand types for pop.fma"),
    )


def _as_index_int(v: ComptimeValue) -> Optional[Int]:
    if v.kind == ComptimeValueKind.INT:
        return Optional(Int(v.as_int()))
    if v.kind == ComptimeValueKind.UINT:
        var u = v.as_uint()
        if u > UInt64(Int64.max):
            return None
        return Optional(Int(u))
    return None


def eval_array_create(
    args: Span[ComptimeValue, _], mut store: ComptimeValueStore
) -> BuiltinResult:
    """Evaluate `pop.array.create [e0, e1, ...]`."""
    if case .some(prop) = _propagate_non_concrete(args):
        return prop.copy()
    var elems = List[ComptimeValue](capacity=len(args))
    for i in range(len(args)):
        elems.append(args[i])
    return BuiltinResult.ok(store.intern_array(elems))


def eval_array_get(
    arr: ComptimeValue, idx_val: ComptimeValue, store: ComptimeValueStore
) -> BuiltinResult:
    """Evaluate `pop.array.get arr[idx]` with strict bounds checking."""
    if case .some(prop) = _check_non_concrete_val(arr):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(idx_val):
        return prop.copy()
    if arr.kind != ComptimeValueKind.ARRAY:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.array.get expects an array operand"),
        )
    var idx_opt = _as_index_int(idx_val)
    if not idx_opt:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.array.get index must be an integer"),
        )
    var elems = store.get_array(arr)
    var idx = idx_opt.unsafe_value()
    if idx < 0 or idx >= len(elems):
        return BuiltinResult.failed(
            String(E_COMPTIME_INDEX_ERROR),
            String("pop.array.get index ", idx, " out of bounds for length ", len(elems)),
        )
    if case .some(prop) = _check_non_concrete_val(elems[idx]):
        return prop.copy()
    return BuiltinResult.ok(elems[idx])


def eval_array_replace(
    new_val: ComptimeValue,
    arr: ComptimeValue,
    idx_val: ComptimeValue,
    mut store: ComptimeValueStore,
) -> BuiltinResult:
    """Evaluate `pop.array.replace value, arr[idx]` returning a new array."""
    if case .some(prop) = _check_non_concrete_val(new_val):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(arr):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(idx_val):
        return prop.copy()
    if arr.kind != ComptimeValueKind.ARRAY:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.array.replace expects an array operand"),
        )
    var idx_opt = _as_index_int(idx_val)
    if not idx_opt:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.array.replace index must be an integer"),
        )
    var elems = store.get_array(arr)
    var idx = idx_opt.unsafe_value()
    if idx < 0 or idx >= len(elems):
        return BuiltinResult.failed(
            String(E_COMPTIME_INDEX_ERROR),
            String(
                "pop.array.replace index ",
                idx,
                " out of bounds for length ",
                len(elems),
            ),
        )
    var out = List[ComptimeValue](capacity=len(elems))
    for i in range(len(elems)):
        var ev = new_val if i == idx else elems[i]
        if case .some(prop) = _check_non_concrete_val(ev):
            return prop.copy()
        out.append(ev)
    return BuiltinResult.ok(store.intern_array(out))


def eval_array_repeat(
    elems: Span[ComptimeValue, _],
    target_len: Int,
    mut store: ComptimeValueStore,
) -> BuiltinResult:
    """Evaluate `pop.array.repeat [e0, ...] : !pop.array<target_len, T>`."""
    if case .some(prop) = _propagate_non_concrete(elems):
        return prop.copy()
    if target_len < 0:
        return BuiltinResult.failed(
            String(E_COMPTIME_INDEX_ERROR),
            String("pop.array.repeat target length must be non-negative"),
        )
    if target_len == 0:
        return BuiltinResult.ok(store.intern_array(List[ComptimeValue]()))
    if len(elems) == 0:
        return BuiltinResult.failed(
            String(E_COMPTIME_ARITY_ERROR),
            String("pop.array.repeat requires at least 1 operand for non-empty array"),
        )
    var out = List[ComptimeValue](capacity=target_len)
    for i in range(target_len):
        out.append(elems[i % len(elems)])
    return BuiltinResult.ok(store.intern_array(out))


def eval_simd_splat(
    scalar: ComptimeValue, width: Int, mut store: ComptimeValueStore
) -> BuiltinResult:
    """Evaluate `pop.simd.splat scalar -> simd<width, T>`."""
    if case .some(prop) = _check_non_concrete_val(scalar):
        return prop.copy()
    if width <= 0:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.splat width must be positive"),
        )
    if (
        scalar.kind != ComptimeValueKind.INT
        and scalar.kind != ComptimeValueKind.UINT
        and scalar.kind != ComptimeValueKind.FLOAT
        and scalar.kind != ComptimeValueKind.BOOL
    ):
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.splat expects a scalar operand"),
        )
    if width == 1:
        return BuiltinResult.ok(scalar)
    var out = List[ComptimeValue](capacity=width)
    for _ in range(width):
        out.append(scalar)
    return BuiltinResult.ok(store.intern_array(out))


def eval_simd_extractelement(
    vec: ComptimeValue, pos_val: ComptimeValue, store: ComptimeValueStore
) -> BuiltinResult:
    """Evaluate `pop.simd.extractelement vec[pos]` with strict bounds checks."""
    var pos_opt = _as_index_int(pos_val)
    if not pos_opt:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.extractelement position must be an integer"),
        )
    var pos = pos_opt.unsafe_value()
    if vec.kind == ComptimeValueKind.ARRAY:
        var elems = store.get_array(vec)
        if pos < 0 or pos >= len(elems):
            return BuiltinResult.failed(
                String(E_COMPTIME_INDEX_ERROR),
                String(
                    "pop.simd.extractelement index ",
                    pos,
                    " out of bounds for width ",
                    len(elems),
                ),
            )
        return BuiltinResult.ok(elems[pos])
    if (
        vec.kind == ComptimeValueKind.INT
        or vec.kind == ComptimeValueKind.UINT
        or vec.kind == ComptimeValueKind.FLOAT
        or vec.kind == ComptimeValueKind.BOOL
    ):
        if pos != 0:
            return BuiltinResult.failed(
                String(E_COMPTIME_INDEX_ERROR),
                String("pop.simd.extractelement index ", pos, " out of bounds for scalar"),
            )
        return BuiltinResult.ok(vec)
    return BuiltinResult.failed(
        String(E_COMPTIME_TYPE_ERROR),
        String("pop.simd.extractelement expects a SIMD vector or scalar"),
    )


def eval_simd_insertelement(
    vec: ComptimeValue,
    elem_val: ComptimeValue,
    pos_val: ComptimeValue,
    mut store: ComptimeValueStore,
) -> BuiltinResult:
    """Evaluate `pop.simd.insertelement(vec, value, pos)` (POPOps.td operand order)."""
    var pos_opt = _as_index_int(pos_val)
    if not pos_opt:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.insertelement position must be an integer"),
        )
    var pos = pos_opt.unsafe_value()
    if vec.kind == ComptimeValueKind.ARRAY:
        var elems = store.get_array(vec)
        if pos < 0 or pos >= len(elems):
            return BuiltinResult.failed(
                String(E_COMPTIME_INDEX_ERROR),
                String(
                    "pop.simd.insertelement index ",
                    pos,
                    " out of bounds for width ",
                    len(elems),
                ),
            )
        var out = List[ComptimeValue](capacity=len(elems))
        for i in range(len(elems)):
            out.append(elem_val if i == pos else elems[i])
        return BuiltinResult.ok(store.intern_array(out))
    if (
        vec.kind == ComptimeValueKind.INT
        or vec.kind == ComptimeValueKind.UINT
        or vec.kind == ComptimeValueKind.FLOAT
        or vec.kind == ComptimeValueKind.BOOL
    ):
        if pos != 0:
            return BuiltinResult.failed(
                String(E_COMPTIME_INDEX_ERROR),
                String("pop.simd.insertelement index ", pos, " out of bounds for scalar"),
            )
        if elem_val.kind != vec.kind:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("pop.simd.insertelement element type mismatch"),
            )
        return BuiltinResult.ok(elem_val)
    return BuiltinResult.failed(
        String(E_COMPTIME_TYPE_ERROR),
        String("pop.simd.insertelement expects a SIMD vector or scalar"),
    )


def eval_simd_shuffle(
    lhs: ComptimeValue,
    rhs: ComptimeValue,
    mask_val: ComptimeValue,
    mut store: ComptimeValueStore,
) -> BuiltinResult:
    """Evaluate `pop.simd.shuffle lhs, rhs, mask`."""
    if case .some(prop) = _check_non_concrete_val(lhs):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(rhs):
        return prop.copy()
    if case .some(prop) = _check_non_concrete_val(mask_val):
        return prop.copy()
    var lhs_elems = List[ComptimeValue]()
    if lhs.kind == ComptimeValueKind.ARRAY:
        lhs_elems = store.get_array(lhs)
    elif (
        lhs.kind == ComptimeValueKind.INT
        or lhs.kind == ComptimeValueKind.UINT
        or lhs.kind == ComptimeValueKind.FLOAT
        or lhs.kind == ComptimeValueKind.BOOL
    ):
        lhs_elems.append(lhs)
    else:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.shuffle lhs must be a SIMD vector or scalar"),
        )

    var rhs_elems = List[ComptimeValue]()
    if rhs.kind == ComptimeValueKind.ARRAY:
        rhs_elems = store.get_array(rhs)
    elif (
        rhs.kind == ComptimeValueKind.INT
        or rhs.kind == ComptimeValueKind.UINT
        or rhs.kind == ComptimeValueKind.FLOAT
        or rhs.kind == ComptimeValueKind.BOOL
    ):
        rhs_elems.append(rhs)
    else:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.shuffle rhs must be a SIMD vector or scalar"),
        )

    if len(lhs_elems) != len(rhs_elems):
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String(
                "pop.simd.shuffle vector length mismatch: ",
                len(lhs_elems),
                " vs ",
                len(rhs_elems),
            ),
        )

    var mask_elems: List[ComptimeValue]
    if mask_val.kind == ComptimeValueKind.ARRAY:
        mask_elems = store.get_array(mask_val)
    elif mask_val.kind == ComptimeValueKind.TUPLE:
        mask_elems = store.get_tuple(mask_val)
    else:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.shuffle mask must be an array or tuple of indices"),
        )

    var n = len(lhs_elems)
    var total = n * 2
    var out = List[ComptimeValue](capacity=len(mask_elems))
    for i in range(len(mask_elems)):
        var mv = mask_elems[i]
        if mv.is_indeterminate() or mv.is_symbolic():
            return BuiltinResult.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
                if mv.is_symbolic()
                else mv.as_reason()
            )
        var idx_opt = _as_index_int(mv)
        if not idx_opt:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("pop.simd.shuffle mask element must be an integer"),
            )
        var idx = idx_opt.unsafe_value()
        if idx == -1:
            # Undef / poison lane is not concretely determined.
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("pop.simd.shuffle mask contains poison/undef lane -1"),
            )
        if idx < 0 or idx >= total:
            return BuiltinResult.failed(
                String(E_COMPTIME_INDEX_ERROR),
                String(
                    "pop.simd.shuffle mask index ",
                    idx,
                    " out of bounds for combined width ",
                    total,
                ),
            )
        var chosen = lhs_elems[idx] if idx < n else rhs_elems[idx - n]
        if case .some(prop) = _check_non_concrete_val(chosen):
            return prop.copy()
        out.append(chosen)
    return BuiltinResult.ok(store.intern_array(out))


def eval_simd_reduce(
    op: String, vec: ComptimeValue, store: ComptimeValueStore
) -> BuiltinResult:
    """Evaluate `pop.simd.reduce_and` or `pop.simd.reduce_or`."""
    var is_and = op == "reduce_and"
    if not is_and and op != "reduce_or":
        return BuiltinResult.unhandled()
    if case .some(prop) = _check_non_concrete_val(vec):
        return prop.copy()
    if (
        vec.kind == ComptimeValueKind.BOOL
        or vec.kind == ComptimeValueKind.INT
        or vec.kind == ComptimeValueKind.UINT
    ):
        return BuiltinResult.ok(vec)
    if vec.kind != ComptimeValueKind.ARRAY:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.", op, " expects a bool or integer SIMD vector"),
        )
    var elems = store.get_array(vec)
    if len(elems) == 0:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.", op, " expects a non-empty vector"),
        )
    var acc = elems[0]
    if case .some(prop) = _check_non_concrete_val(acc):
        return prop.copy()
    if (
        acc.kind != ComptimeValueKind.BOOL
        and acc.kind != ComptimeValueKind.INT
        and acc.kind != ComptimeValueKind.UINT
    ):
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.simd.", op, " element must be bool or integer"),
        )
    var bin_op = String("and") if is_and else String("or")
    for i in range(1, len(elems)):
        if case .some(prop) = _check_non_concrete_val(elems[i]):
            return prop.copy()
        var step = eval_binary_arith(bin_op, acc, elems[i])
        if step.status != AnalysisStatus.KNOWN:
            return step.copy()
        acc = step.value
    return BuiltinResult.ok(acc)


def _cmp_str(a: String, b: String) -> Int:
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var n = len(ab) if len(ab) < len(bb) else len(bb)
    for i in range(n):
        if ab[i] < bb[i]:
            return -1
        if ab[i] > bb[i]:
            return 1
    if len(ab) < len(bb):
        return -1
    if len(ab) > len(bb):
        return 1
    return 0


def eval_cmp(
    pred: String,
    lhs: ComptimeValue,
    rhs: ComptimeValue,
    store: ComptimeValueStore,
) -> BuiltinResult:
    """Evaluate `pop.cmp` predicate (`eq`, `ne`, `lt`, `le`, `gt`, `ge`).

    # upstream: Mojo/include/Mojo/POPDialect/POPOps.td:548
    # upstream: Mojo/include/Mojo/KGENDialect/KGENEnums.td:122-130
    """
    var p = _to_lower_ascii(pred)
    var res: Bool
    if (
        lhs.kind == ComptimeValueKind.INT
        and rhs.kind == ComptimeValueKind.INT
    ):
        var a = _sext_i64(UInt64(lhs.as_int()), _norm_bw(lhs.bitwidth))
        var b = _sext_i64(UInt64(rhs.as_int()), _norm_bw(rhs.bitwidth))
        if p == "eq":
            res = a == b
        elif p == "ne":
            res = a != b
        elif p == "lt":
            res = a < b
        elif p == "le":
            res = a <= b
        elif p == "gt":
            res = a > b
        elif p == "ge":
            res = a >= b
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("unknown comparison predicate '", pred, "'"),
            )
        return BuiltinResult.ok(ComptimeValue.bool_val(res))

    if (
        lhs.kind == ComptimeValueKind.UINT
        and rhs.kind == ComptimeValueKind.UINT
    ):
        var a = _mask_u64(lhs.as_uint(), _norm_bw(lhs.bitwidth))
        var b = _mask_u64(rhs.as_uint(), _norm_bw(rhs.bitwidth))
        if p == "eq":
            res = a == b
        elif p == "ne":
            res = a != b
        elif p == "lt":
            res = a < b
        elif p == "le":
            res = a <= b
        elif p == "gt":
            res = a > b
        elif p == "ge":
            res = a >= b
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("unknown comparison predicate '", pred, "'"),
            )
        return BuiltinResult.ok(ComptimeValue.bool_val(res))

    if (
        lhs.kind == ComptimeValueKind.FLOAT
        and rhs.kind == ComptimeValueKind.FLOAT
    ):
        var a = lhs.as_float()
        var b = rhs.as_float()
        if p == "eq":
            res = a == b
        elif p == "ne":
            res = a != b
        elif p == "lt":
            res = a < b
        elif p == "le":
            res = a <= b
        elif p == "gt":
            res = a > b
        elif p == "ge":
            res = a >= b
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("unknown comparison predicate '", pred, "'"),
            )
        return BuiltinResult.ok(ComptimeValue.bool_val(res))

    if (
        lhs.kind == ComptimeValueKind.BOOL
        and rhs.kind == ComptimeValueKind.BOOL
    ):
        var a = UInt8(1 if lhs.as_bool() else 0)
        var b = UInt8(1 if rhs.as_bool() else 0)
        if p == "eq":
            res = a == b
        elif p == "ne":
            res = a != b
        elif p == "lt":
            res = a < b
        elif p == "le":
            res = a <= b
        elif p == "gt":
            res = a > b
        elif p == "ge":
            res = a >= b
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("unknown comparison predicate '", pred, "'"),
            )
        return BuiltinResult.ok(ComptimeValue.bool_val(res))

    if (
        lhs.kind == ComptimeValueKind.DTYPE
        and rhs.kind == ComptimeValueKind.DTYPE
    ):
        var a = lhs.as_dtype_code()
        var b = rhs.as_dtype_code()
        if p == "eq":
            res = a == b
        elif p == "ne":
            res = a != b
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("unsupported DType comparison predicate '", pred, "'"),
            )
        return BuiltinResult.ok(ComptimeValue.bool_val(res))

    if (
        lhs.kind == ComptimeValueKind.STRING
        and rhs.kind == ComptimeValueKind.STRING
    ):
        var c = _cmp_str(store.get_string(lhs), store.get_string(rhs))
        if p == "eq":
            res = c == 0
        elif p == "ne":
            res = c != 0
        elif p == "lt":
            res = c < 0
        elif p == "le":
            res = c <= 0
        elif p == "gt":
            res = c > 0
        elif p == "ge":
            res = c >= 0
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("unknown comparison predicate '", pred, "'"),
            )
        return BuiltinResult.ok(ComptimeValue.bool_val(res))

    return BuiltinResult.failed(
        String(E_COMPTIME_TYPE_ERROR),
        String("mismatched operand types for cmp '", pred, "'"),
    )


def _pred_from_code(code: Int64) -> String:
    # Matches KGEN_CmpPredicate in Mojo/include/Mojo/KGENDialect/KGENEnums.td:122-130.
    if code == 0:
        return String("eq")
    if code == 1:
        return String("ne")
    if code == 2:
        return String("lt")
    if code == 3:
        return String("gt")
    if code == 4:
        return String("le")
    if code == 5:
        return String("ge")
    return String("")


def eval_cast(
    kind: String, v: ComptimeValue, target_bw_in: UInt16
) -> BuiltinResult:
    """Evaluate `trunc`, `zext`, `sext`, `bitcast`, `fptosi`, `sitofp`.

    # upstream: Mojo/include/Mojo/POPDialect/POPOps.td:130,672,745
    """
    var target_bw = _norm_bw(target_bw_in)
    if kind == "trunc":
        if v.kind == ComptimeValueKind.INT:
            var src_bw = _norm_bw(v.bitwidth)
            if target_bw > src_bw:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("trunc target bitwidth exceeds source bitwidth"),
                )
            if target_bw == 1:
                return BuiltinResult.ok(
                    ComptimeValue.bool_val((UInt64(v.as_int()) & 1) != 0)
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(
                    _sext_i64(UInt64(v.as_int()), target_bw), target_bw
                )
            )
        if v.kind == ComptimeValueKind.UINT:
            var src_bw = _norm_bw(v.bitwidth)
            if target_bw > src_bw:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("trunc target bitwidth exceeds source bitwidth"),
                )
            if target_bw == 1:
                return BuiltinResult.ok(
                    ComptimeValue.bool_val((v.as_uint() & 1) != 0)
                )
            return BuiltinResult.ok(
                ComptimeValue.uint_val(
                    _mask_u64(v.as_uint(), target_bw), target_bw
                )
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_CAST_ERROR), String("invalid source type for trunc")
        )

    if kind == "zext":
        if v.kind == ComptimeValueKind.BOOL:
            return BuiltinResult.ok(
                ComptimeValue.uint_val(
                    UInt64(1 if v.as_bool() else 0), target_bw
                )
            )
        if v.kind == ComptimeValueKind.UINT:
            var src_bw = _norm_bw(v.bitwidth)
            if target_bw < src_bw:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("zext target bitwidth is narrower than source"),
                )
            return BuiltinResult.ok(
                ComptimeValue.uint_val(_mask_u64(v.as_uint(), src_bw), target_bw)
            )
        if v.kind == ComptimeValueKind.INT:
            var src_bw = _norm_bw(v.bitwidth)
            if target_bw < src_bw:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("zext target bitwidth is narrower than source"),
                )
            return BuiltinResult.ok(
                ComptimeValue.uint_val(
                    _mask_u64(UInt64(v.as_int()), src_bw), target_bw
                )
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_CAST_ERROR), String("invalid source type for zext")
        )

    if kind == "sext":
        if v.kind == ComptimeValueKind.BOOL:
            return BuiltinResult.ok(
                ComptimeValue.int_val(
                    Int64(-1 if v.as_bool() else 0), target_bw
                )
            )
        if v.kind == ComptimeValueKind.INT:
            var src_bw = _norm_bw(v.bitwidth)
            if target_bw < src_bw:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("sext target bitwidth is narrower than source"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(
                    _sext_i64(UInt64(v.as_int()), src_bw), target_bw
                )
            )
        if v.kind == ComptimeValueKind.UINT:
            var src_bw = _norm_bw(v.bitwidth)
            if target_bw < src_bw:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("sext target bitwidth is narrower than source"),
                )
            return BuiltinResult.ok(
                ComptimeValue.int_val(_sext_i64(v.as_uint(), src_bw), target_bw)
            )
        return BuiltinResult.failed(
            String(E_COMPTIME_CAST_ERROR), String("invalid source type for sext")
        )

    if kind == "fptosi":
        if v.kind != ComptimeValueKind.FLOAT:
            return BuiltinResult.failed(
                String(E_COMPTIME_CAST_ERROR),
                String("invalid source type for fptosi"),
            )
        var f = v.as_float()
        if _is_nan_f64(f):
            return BuiltinResult.failed(
                String(E_COMPTIME_CAST_ERROR),
                String("cannot convert NaN to signed integer"),
            )
        var lo = Float64(_signed_min_i64(target_bw))
        var hi = Float64(_signed_max_i64(target_bw))
        if f < lo or f > hi:
            return BuiltinResult.failed(
                String(E_COMPTIME_OVERFLOW),
                String("floating-point to signed integer conversion overflow"),
            )
        # Float64(Int64.max) rounds up to 2^63; guard exact upper bound for 64-bit.
        if target_bw == 64 and f >= 9223372036854775808.0:
            return BuiltinResult.failed(
                String(E_COMPTIME_OVERFLOW),
                String("floating-point to signed integer conversion overflow"),
            )
        return BuiltinResult.ok(ComptimeValue.int_val(Int64(f), target_bw))

    if kind == "sitofp":
        var iv: Int64
        if v.kind == ComptimeValueKind.INT:
            iv = _sext_i64(UInt64(v.as_int()), _norm_bw(v.bitwidth))
        elif v.kind == ComptimeValueKind.BOOL:
            iv = Int64(1 if v.as_bool() else 0)
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_CAST_ERROR),
                String("invalid source type for sitofp"),
            )
        var fv = Float64(iv)
        if target_bw == 32:
            fv = Float64(Float32(fv))
        return BuiltinResult.ok(ComptimeValue.float_val(fv, target_bw))

    return BuiltinResult.failed(
        String(E_COMPTIME_CAST_ERROR),
        String("unsupported cast kind '", kind, "'"),
    )


def eval_bitcast(
    v: ComptimeValue, target_kind: ComptimeValueKind, target_bw_in: UInt16
) -> BuiltinResult:
    """Reinterpret bits between equal-width `INT`/`UINT`/`FLOAT`/`BOOL` values.

    # upstream: Mojo/include/Mojo/POPDialect/POPOps.td:672
    """
    var src_bw: UInt16 = 1 if v.kind == ComptimeValueKind.BOOL else (v.bitwidth if v.bitwidth != 0 else UInt16(64))
    var dst_bw: UInt16 = 1 if target_kind == ComptimeValueKind.BOOL else (target_bw_in if target_bw_in != 0 else UInt16(64))
    if src_bw > 64 or dst_bw > 64:
        return BuiltinResult.indeterminate(
            IndeterminateReason.UNSUPPORTED_OP,
            String(""),
            String("unsupported >64-bit bitcast width: source=", src_bw, " target=", dst_bw),
        )
    if (v.kind == ComptimeValueKind.FLOAT and src_bw != 32 and src_bw != 64) or (
        target_kind == ComptimeValueKind.FLOAT and dst_bw != 32 and dst_bw != 64
    ):
        return BuiltinResult.indeterminate(
            IndeterminateReason.UNSUPPORTED_OP,
            String(""),
            String("unsupported float bitcast width: source=", src_bw, " target=", dst_bw),
        )
    if src_bw != dst_bw:
        return BuiltinResult.failed(
            String(E_COMPTIME_CAST_ERROR),
            String(
                "bitcast bitwidth mismatch: source=",
                src_bw,
                " target=",
                dst_bw,
            ),
        )
    var raw_bits: UInt64
    if v.kind == ComptimeValueKind.BOOL:
        raw_bits = UInt64(1 if v.as_bool() else 0)
    elif v.kind == ComptimeValueKind.INT:
        raw_bits = _mask_u64(UInt64(v.as_int()), src_bw)
    elif v.kind == ComptimeValueKind.UINT:
        raw_bits = _mask_u64(v.as_uint(), src_bw)
    elif v.kind == ComptimeValueKind.FLOAT:
        if src_bw == 32:
            raw_bits = UInt64(_bits_from_f32(Float32(v.as_float())))
        elif src_bw == 64:
            raw_bits = _bits_from_f64(v.as_float())
        else:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported float bitcast width ", src_bw),
            )
    else:
        return BuiltinResult.failed(
            String(E_COMPTIME_CAST_ERROR),
            String("invalid source type for bitcast"),
        )

    if target_kind == ComptimeValueKind.BOOL:
        return BuiltinResult.ok(ComptimeValue.bool_val((raw_bits & 1) != 0))
    if target_kind == ComptimeValueKind.UINT:
        return BuiltinResult.ok(
            ComptimeValue.uint_val(_mask_u64(raw_bits, dst_bw), dst_bw)
        )
    if target_kind == ComptimeValueKind.INT:
        return BuiltinResult.ok(
            ComptimeValue.int_val(_sext_i64(raw_bits, dst_bw), dst_bw)
        )
    if target_kind == ComptimeValueKind.FLOAT:
        if dst_bw == 32:
            return BuiltinResult.ok(
                ComptimeValue.float_val(
                    Float64(_f32_from_bits(UInt32(raw_bits))), 32
                )
            )
        if dst_bw == 64:
            return BuiltinResult.ok(
                ComptimeValue.float_val(_f64_from_bits(raw_bits), 64)
            )
        return BuiltinResult.indeterminate(
            IndeterminateReason.UNSUPPORTED_OP,
            String(""),
            String("unsupported float bitcast width ", dst_bw),
        )
    return BuiltinResult.failed(
        String(E_COMPTIME_CAST_ERROR),
        String("invalid target type for bitcast"),
    )


def _dtype_to_kind_and_bw(
    code: UInt64, target_triple: String
) -> Optional[Tuple[ComptimeValueKind, UInt16]]:
    var info = parse_target_triple(target_triple)
    if code == DTYPE_CODE_BOOL:
        return Optional((ComptimeValueKind.BOOL, UInt16(1)))
    if code == DTYPE_CODE_INDEX:
        return Optional((ComptimeValueKind.INT, UInt16(info.index_bytes * 8)))
    if code == DTYPE_CODE_UINDEX:
        return Optional((ComptimeValueKind.UINT, UInt16(info.index_bytes * 8)))
    if code == DTYPE_CODE_UINT1:
        return Optional((ComptimeValueKind.UINT, UInt16(1)))
    if code == DTYPE_CODE_UINT2:
        return Optional((ComptimeValueKind.UINT, UInt16(2)))
    if code == DTYPE_CODE_UINT4:
        return Optional((ComptimeValueKind.UINT, UInt16(4)))
    if code == DTYPE_CODE_UINT8:
        return Optional((ComptimeValueKind.UINT, UInt16(8)))
    if code == DTYPE_CODE_INT8:
        return Optional((ComptimeValueKind.INT, UInt16(8)))
    if code == DTYPE_CODE_UINT16:
        return Optional((ComptimeValueKind.UINT, UInt16(16)))
    if code == DTYPE_CODE_INT16:
        return Optional((ComptimeValueKind.INT, UInt16(16)))
    if code == DTYPE_CODE_UINT32:
        return Optional((ComptimeValueKind.UINT, UInt16(32)))
    if code == DTYPE_CODE_INT32:
        return Optional((ComptimeValueKind.INT, UInt16(32)))
    if code == DTYPE_CODE_UINT64:
        return Optional((ComptimeValueKind.UINT, UInt16(64)))
    if code == DTYPE_CODE_INT64:
        return Optional((ComptimeValueKind.INT, UInt16(64)))
    if code == DTYPE_CODE_UINT128:
        return Optional((ComptimeValueKind.UINT, UInt16(128)))
    if code == DTYPE_CODE_INT128:
        return Optional((ComptimeValueKind.INT, UInt16(128)))
    if code == DTYPE_CODE_UINT256:
        return Optional((ComptimeValueKind.UINT, UInt16(256)))
    if code == DTYPE_CODE_INT256:
        return Optional((ComptimeValueKind.INT, UInt16(256)))
    if code == DTYPE_CODE_FLOAT4_E2M1FN:
        return Optional((ComptimeValueKind.FLOAT, UInt16(4)))
    if code == DTYPE_CODE_FLOAT6_E2M3FN or code == DTYPE_CODE_FLOAT6_E3M2FN:
        return Optional((ComptimeValueKind.FLOAT, UInt16(6)))
    if (
        code == DTYPE_CODE_FLOAT8_E8M0FNU
        or code == DTYPE_CODE_FLOAT8_E3M4
        or code == DTYPE_CODE_FLOAT8_E4M3FN
        or code == DTYPE_CODE_FLOAT8_E4M3FNUZ
        or code == DTYPE_CODE_FLOAT8_E5M2
        or code == DTYPE_CODE_FLOAT8_E5M2FNUZ
    ):
        return Optional((ComptimeValueKind.FLOAT, UInt16(8)))
    if code == DTYPE_CODE_FLOAT16 or code == DTYPE_CODE_BFLOAT16:
        return Optional((ComptimeValueKind.FLOAT, UInt16(16)))
    if code == DTYPE_CODE_FLOAT32:
        return Optional((ComptimeValueKind.FLOAT, UInt16(32)))
    if code == DTYPE_CODE_FLOAT64:
        return Optional((ComptimeValueKind.FLOAT, UInt16(64)))
    return None


# ===-----------------------------------------------------------------------===#
# Low-level DType UI8 code primitives (NO stdlib predicate methods!)
# # upstream: Mojo/include/Mojo/POPDialect/POPOps.td:2382,2407
# ===-----------------------------------------------------------------------===#


def eval_dtype_to_ui8(v: ComptimeValue) -> BuiltinResult:
    """`pop.dtype.to_ui8`: convert a `DType` value to its UI8 integer code."""
    if v.kind != ComptimeValueKind.DTYPE:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.dtype.to_ui8 expects a DType operand"),
        )
    return BuiltinResult.ok(
        ComptimeValue.uint_val(v.as_dtype_code() & UInt64(0xFF), 8)
    )


def eval_dtype_from_ui8(
    v: ComptimeValue, mut store: ComptimeValueStore
) -> BuiltinResult:
    """`pop.dtype.from_ui8`: convert a UI8 integer code to a `DType` value."""
    var code: UInt64
    if v.kind == ComptimeValueKind.UINT:
        code = v.as_uint()
    elif v.kind == ComptimeValueKind.INT:
        if v.as_int() < 0:
            return BuiltinResult.failed(
                String(E_COMPTIME_CAST_ERROR),
                String("pop.dtype.from_ui8 code must be in 0..255"),
            )
        code = UInt64(v.as_int())
    else:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String("pop.dtype.from_ui8 expects an integer operand"),
        )
    if code > 255:
        return BuiltinResult.failed(
            String(E_COMPTIME_CAST_ERROR),
            String("pop.dtype.from_ui8 code must be in 0..255"),
        )
    return BuiltinResult.ok(store.intern_dtype(code))


# ===-----------------------------------------------------------------------===#
# Target triple & `-D` define queries
# # upstream: Mojo/include/Mojo/KGENDialect/KGENEnums.td:54-61
# ===-----------------------------------------------------------------------===#


def eval_target_query(
    op: String,
    args: Span[ComptimeValue, _],
    mut store: ComptimeValueStore,
    target_triple: String,
) -> BuiltinResult:
    var info = parse_target_triple(target_triple)
    if op == "target_os":
        return BuiltinResult.ok(store.intern_string(info.os))
    if op == "target_arch":
        return BuiltinResult.ok(store.intern_string(info.arch))
    if op == "is_gpu":
        return BuiltinResult.ok(ComptimeValue.bool_val(info.is_gpu()))
    if op == "is_nvidia_gpu":
        if not info.is_nvidia_gpu():
            return BuiltinResult.ok(ComptimeValue.bool_val(False))
        if len(args) == 1 and args[0].kind == ComptimeValueKind.STRING:
            var subarch = _to_lower_ascii(store.get_string(args[0]))
            if subarch == "<any>" or subarch.byte_length() == 0:
                return BuiltinResult.ok(ComptimeValue.bool_val(True))
            return BuiltinResult.ok(ComptimeValue.bool_val(info.env == subarch))
        return BuiltinResult.ok(ComptimeValue.bool_val(True))
    if op == "is_amd_gpu":
        if not info.is_amd_gpu():
            return BuiltinResult.ok(ComptimeValue.bool_val(False))
        if len(args) == 1 and args[0].kind == ComptimeValueKind.STRING:
            var subarch = _to_lower_ascii(store.get_string(args[0]))
            if subarch == "<any>" or subarch.byte_length() == 0:
                return BuiltinResult.ok(ComptimeValue.bool_val(True))
            return BuiltinResult.ok(ComptimeValue.bool_val(info.env == subarch))
        return BuiltinResult.ok(ComptimeValue.bool_val(True))
    if op == "is_apple_silicon":
        return BuiltinResult.ok(ComptimeValue.bool_val(info.is_apple_silicon()))
    return BuiltinResult.unhandled()


def eval_define_query(
    op: String,
    args: Span[ComptimeValue, _],
    mut store: ComptimeValueStore,
    defines: Dict[String, String],
) -> BuiltinResult:
    if len(args) < 1 or args[0].kind != ComptimeValueKind.STRING:
        return BuiltinResult.failed(
            String(E_COMPTIME_TYPE_ERROR),
            String(op, " expects a string define name"),
        )
    var key = store.get_string(args[0])
    if op == "has_define":
        var found = False
        if case .some(_) = defines.find(key):
            found = True
        return BuiltinResult.ok(ComptimeValue.bool_val(found))
    if op == "get_define":
        if case .some(val) = defines.find(key):
            return BuiltinResult.ok(store.intern_string(val))
        if len(args) >= 2:
            return BuiltinResult.ok(args[1])
        return BuiltinResult.failed(
            String(E_COMPTIME_UNDEFINED_DEFINE),
            String("undefined comptime define '", key, "'"),
        )
    return BuiltinResult.unhandled()


# ===-----------------------------------------------------------------------===#
# Canonical dispatcher (`#105` contract)
# ===-----------------------------------------------------------------------===#


def _normalize_op_name(op_name: String, op_kind: CoreOpKind) -> String:
    var n = _to_lower_ascii(op_name)
    if n.byte_length() > 0:
        if _starts_with(n, "pop.simd."):
            return String(StringSpan(unsafe_from_utf8=n.as_bytes()[9:]))
        if _starts_with(n, "pop."):
            return String(StringSpan(unsafe_from_utf8=n.as_bytes()[4:]))
        if _starts_with(n, "kgen.param.expr<") and len(n.as_bytes()) > 17:
            var bs = n.as_bytes()
            if bs[len(bs) - 1] == 62:  # '>'
                return String(StringSpan(unsafe_from_utf8=bs[16 : len(bs) - 1]))
        if _starts_with(n, "kgen."):
            return String(StringSpan(unsafe_from_utf8=n.as_bytes()[5:]))
        return n
    if op_kind == CoreOpKind.POP_ADD:
        return String("add")
    if op_kind == CoreOpKind.POP_SUB:
        return String("sub")
    if op_kind == CoreOpKind.POP_MUL:
        return String("mul")
    if op_kind == CoreOpKind.POP_DIV:
        return String("div")
    if op_kind == CoreOpKind.POP_REM:
        return String("rem")
    if op_kind == CoreOpKind.POP_CMP:
        return String("cmp")
    if op_kind == CoreOpKind.POP_CAST:
        return String("cast")
    if op_kind == CoreOpKind.POP_BITCAST:
        return String("bitcast")
    if op_kind == CoreOpKind.POP_SHUFFLE:
        return String("shuffle")
    return String("")


def eval_builtin_op(
    op_name: String,
    op_kind: CoreOpKind,
    args: Span[ComptimeValue, _],
    mut store: ComptimeValueStore,
    target_triple: String,
    defines: Dict[String, String],
) -> BuiltinResult:
    """Dispatch a genuine `kgen`/`pop` primitive op.

    Returns `BuiltinResult.unhandled()` when `(op_name, op_kind)` is not a
    builtin primitive so the caller can fall back to IR evaluation or
    `Indeterminate(UNSUPPORTED_OP)`.
    """
    var op = _normalize_op_name(op_name, op_kind)
    if op.byte_length() == 0:
        return BuiltinResult.unhandled()

    # Check if this is a known builtin op before propagating non-concrete args
    # so unrecognized ops still report `handled=False`.
    var is_target = (
        op == "target_os"
        or op == "target_arch"
        or op == "is_gpu"
        or op == "is_nvidia_gpu"
        or op == "is_amd_gpu"
        or op == "is_apple_silicon"
    )
    if is_target:
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_target_query(op, args, store, target_triple)

    if (
        op == "current_target"
        or op == "target_has_feature"
        or op == "target_get_field"
        or op == "accelerator_arch"
        or op == "cross_compilation"
    ):
        # Soundly indeterminate: !kgen.target and target feature/host-vs-target metadata are not modeled.
        # upstream: Mojo/lib/KGENDialect/KGENAttrs.cpp:2772,4626
        # upstream: Mojo/stdlib/std/sys/info.mojo:39
        return BuiltinResult.indeterminate(
            IndeterminateReason.UNSUPPORTED_OP,
            String(""),
            String("target metadata query '", op, "' is not statically modeled"),
        )

    if op == "str_concat":
        if len(args) != 2:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("str_concat expects 2 arguments"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        if (
            args[0].kind != ComptimeValueKind.STRING
            or args[1].kind != ComptimeValueKind.STRING
        ):
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("str_concat expects string operands"),
            )
        return BuiltinResult.ok(
            store.intern_string(
                String(store.get_string(args[0]), store.get_string(args[1]))
            )
        )

    if op == "is_run_in_comptime_interpreter":
        # upstream: Mojo/include/Mojo/KGENDialect/KGENOps.td:1675
        return BuiltinResult.ok(ComptimeValue.bool_val(True))

    if op == "has_define" or op == "get_define" or op == "get_env":
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        var mapped = String("has_define") if op == "has_define" else String("get_define")
        return eval_define_query(mapped, args, store, defines)

    # Low-level DType UI8 code primitives.
    if op == "dtype.to_ui8":
        if len(args) != 1:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.dtype.to_ui8 expects 1 argument"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_dtype_to_ui8(args[0])

    if op == "dtype.from_ui8":
        if len(args) != 1:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.dtype.from_ui8 expects 1 argument"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_dtype_from_ui8(args[0], store)

    # Layout primitives.
    if (
        op == "sizeof"
        or op == "get_sizeof"
        or op == "alignof"
        or op == "get_alignof"
        or op == "bitwidthof"
        or op == "get_bitwidthof"
    ):
        if len(args) != 1:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 1 argument"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        var maybe_val: Optional[UInt64]
        if op == "sizeof" or op == "get_sizeof":
            maybe_val = value_sizeof(args[0], store, target_triple)
        elif op == "alignof" or op == "get_alignof":
            maybe_val = value_alignof(args[0], store, target_triple)
        else:
            maybe_val = value_bitwidthof(args[0], store, target_triple)
        if case .some(n) = maybe_val:
            return BuiltinResult.ok(ComptimeValue.int_val(Int64(n), 64))
        return BuiltinResult.indeterminate(
            IndeterminateReason.UNSUPPORTED_OP,
            String(""),
            String("layout unknown for operand in ", op),
        )

    # Unary ops.
    if op == "neg" or op == "abs" or op == "not":
        if len(args) != 1:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 1 argument"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        if args[0].kind == ComptimeValueKind.ARRAY:
            var elems = store.get_array(args[0])
            var out = List[ComptimeValue](capacity=len(elems))
            for i in range(len(elems)):
                if case .some(prop) = _check_non_concrete_val(elems[i]):
                    return prop.copy()
                var er = eval_unary_arith(op, elems[i])
                if er.status != AnalysisStatus.KNOWN:
                    return er.copy()
                out.append(er.value)
            return BuiltinResult.ok(store.intern_array(out))
        return eval_unary_arith(op, args[0])

    # Float rounding ops (`pop.floor`, `pop.ceil`, `pop.round`, and 1-arg `pop.trunc`).
    if (
        op == "floor"
        or op == "ceil"
        or op == "round"
        or (op == "trunc" and len(args) == 1)
    ):
        if len(args) != 1:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 1 argument"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        if args[0].kind == ComptimeValueKind.ARRAY:
            var elems = store.get_array(args[0])
            var out = List[ComptimeValue](capacity=len(elems))
            for i in range(len(elems)):
                if case .some(prop) = _check_non_concrete_val(elems[i]):
                    return prop.copy()
                var er = eval_rounding_unary(op, elems[i])
                if er.status != AnalysisStatus.KNOWN:
                    return er.copy()
                out.append(er.value)
            return BuiltinResult.ok(store.intern_array(out))
        return eval_rounding_unary(op, args[0])

    # FMA (`pop.fma(a, b, c)`).
    if op == "fma":
        if len(args) != 3:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.fma expects 3 arguments"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_fma(args[0], args[1], args[2], store)

    # Array & SIMD vector ops.
    if op == "array.create":
        return eval_array_create(args, store)

    if op == "array.get":
        if len(args) != 2:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("pop.array.get requires (array, index)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_array_get(args[0], args[1], store)

    if op == "array.replace":
        if len(args) != 3:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("pop.array.replace requires (value, array, index)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_array_replace(args[0], args[1], args[2], store)

    if op == "array.repeat":
        if len(args) < 2:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("pop.array.repeat requires target array length"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        var n_opt = _as_index_int(args[len(args) - 1])
        if not n_opt:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("pop.array.repeat target length must be an integer"),
            )
        var rep_elems = List[ComptimeValue](capacity=len(args) - 1)
        for i in range(len(args) - 1):
            rep_elems.append(args[i])
        return eval_array_repeat(rep_elems, n_opt.unsafe_value(), store)

    if op == "splat":
        if len(args) != 2:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("pop.simd.splat requires target vector width"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        var w_opt = _as_index_int(args[1])
        if not w_opt:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("pop.simd.splat width must be an integer"),
            )
        return eval_simd_splat(args[0], w_opt.unsafe_value(), store)

    if op == "extractelement":
        if len(args) != 2:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.simd.extractelement expects (vector, position)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_simd_extractelement(args[0], args[1], store)

    if op == "insertelement":
        if len(args) != 3:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.simd.insertelement expects (vector, value, position)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_simd_insertelement(args[0], args[1], args[2], store)

    if op == "shuffle":
        if len(args) != 3:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("pop.simd.shuffle requires (lhs, rhs, mask)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_simd_shuffle(args[0], args[1], args[2], store)

    if op == "reduce_and" or op == "reduce_or":
        if len(args) != 1:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.simd.", op, " expects 1 argument"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_simd_reduce(op, args[0], store)

    # Select / cond (scalar or elementwise SIMD).
    if op == "select" or op == "cond":
        if len(args) != 3:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 3 arguments"),
            )
        if args[0].is_indeterminate():
            return BuiltinResult.indeterminate(args[0].as_reason())
        if args[0].is_symbolic():
            return BuiltinResult.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if args[0].kind == ComptimeValueKind.ARRAY:
            if (
                args[1].kind != ComptimeValueKind.ARRAY
                or args[2].kind != ComptimeValueKind.ARRAY
            ):
                return BuiltinResult.failed(
                    String(E_COMPTIME_TYPE_ERROR),
                    String(op, " vector select expects array branches"),
                )
            var cs = store.get_array(args[0])
            var ts = store.get_array(args[1])
            var fs = store.get_array(args[2])
            if len(cs) != len(ts) or len(cs) != len(fs):
                return BuiltinResult.failed(
                    String(E_COMPTIME_TYPE_ERROR),
                    String(op, " vector select length mismatch"),
                )
            var out = List[ComptimeValue](capacity=len(cs))
            for i in range(len(cs)):
                if cs[i].is_indeterminate():
                    return BuiltinResult.indeterminate(cs[i].as_reason())
                if cs[i].is_symbolic():
                    return BuiltinResult.indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    )
                if cs[i].kind != ComptimeValueKind.BOOL:
                    return BuiltinResult.failed(
                        String(E_COMPTIME_TYPE_ERROR),
                        String(op, " vector condition elements must be Bool"),
                    )
                out.append(ts[i] if cs[i].as_bool() else fs[i])
            return BuiltinResult.ok(store.intern_array(out))
        if args[0].kind != ComptimeValueKind.BOOL:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String(op, " condition must be Bool"),
            )
        return BuiltinResult.ok(args[1] if args[0].as_bool() else args[2])

    # Binary arithmetic / bitwise ops (scalar or equal-length SIMD arrays).
    if (
        op == "add"
        or op == "sub"
        or op == "mul"
        or op == "mul_no_wrap"
        or op == "div"
        or op == "div_s"
        or op == "div_u"
        or op == "floordiv"
        or op == "floor_div_s"
        or op == "ceil_div_s"
        or op == "ceil_div_u"
        or op == "rem"
        or op == "rem_s"
        or op == "rem_u"
        or op == "and"
        or op == "or"
        or op == "xor"
        or op == "shl"
        or op == "shr"
        or op == "min"
        or op == "max"
    ):
        if len(args) != 2:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 2 arguments"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        if (
            args[0].kind == ComptimeValueKind.ARRAY
            and args[1].kind == ComptimeValueKind.ARRAY
        ):
            var la = store.get_array(args[0])
            var ra = store.get_array(args[1])
            if len(la) != len(ra):
                return BuiltinResult.failed(
                    String(E_COMPTIME_TYPE_ERROR),
                    String("mismatched vector lengths for binary op '", op, "'"),
                )
            var out = List[ComptimeValue](capacity=len(la))
            for i in range(len(la)):
                if case .some(prop) = _check_non_concrete_val(la[i]):
                    return prop.copy()
                if case .some(prop) = _check_non_concrete_val(ra[i]):
                    return prop.copy()
                var er = eval_binary_arith(op, la[i], ra[i])
                if er.status != AnalysisStatus.KNOWN:
                    return er.copy()
                out.append(er.value)
            return BuiltinResult.ok(store.intern_array(out))
        return eval_binary_arith(op, args[0], args[1])

    # Comparisons: `eq`/`ne`/`lt`/`le`/`gt`/`ge`, `cmp.<pred>`, or `cmp(pred, lhs, rhs)`.
    if (
        op == "eq"
        or op == "ne"
        or op == "lt"
        or op == "le"
        or op == "gt"
        or op == "ge"
    ):
        if len(args) != 2:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 2 arguments"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_cmp(op, args[0], args[1], store)

    if _starts_with(op, "cmp."):
        var pred = String(StringSpan(unsafe_from_utf8=op.as_bytes()[4:]))
        if len(args) != 2:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects 2 arguments"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        return eval_cmp(pred, args[0], args[1], store)

    if op == "cmp":
        if len(args) != 3:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String("pop.cmp expects (pred, lhs, rhs)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        var pred: String
        if args[0].kind == ComptimeValueKind.STRING:
            pred = store.get_string(args[0])
        elif args[0].kind == ComptimeValueKind.INT:
            pred = _pred_from_code(args[0].as_int())
        elif args[0].kind == ComptimeValueKind.UINT:
            pred = _pred_from_code(Int64(args[0].as_uint()))
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String("pop.cmp predicate must be string or KGEN pred code"),
            )
        return eval_cmp(pred, args[1], args[2], store)

    # Casts: `(value, target_dtype_or_bitwidth)`.
    if (
        op == "trunc"
        or op == "zext"
        or op == "sext"
        or op == "fptosi"
        or op == "sitofp"
        or op == "bitcast"
        or op == "cast"
        or op == "cast_to_builtin"
        or op == "cast_from_builtin"
    ):
        if len(args) != 2:
            return BuiltinResult.failed(
                String(E_COMPTIME_ARITY_ERROR),
                String(op, " expects (value, target)"),
            )
        if case .some(prop) = _propagate_non_concrete(args):
            return prop.copy()
        var dst_kind = args[0].kind
        var dst_bw: UInt16
        if args[1].kind == ComptimeValueKind.DTYPE:
            if case .some(pair) = _dtype_to_kind_and_bw(
                args[1].as_dtype_code(), target_triple
            ):
                dst_kind = pair[0]
                dst_bw = pair[1]
            else:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("unsupported target DType code for ", op),
                )
        elif args[1].kind == ComptimeValueKind.INT:
            var w = args[1].as_int()
            if w <= 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("invalid target bitwidth ", w, " for ", op),
                )
            if w > 64:
                return BuiltinResult.indeterminate(
                    IndeterminateReason.UNSUPPORTED_OP,
                    String(""),
                    String("unsupported >64-bit target bitwidth ", w, " for ", op),
                )
            dst_bw = UInt16(w)
        elif args[1].kind == ComptimeValueKind.UINT:
            var w = args[1].as_uint()
            if w == 0:
                return BuiltinResult.failed(
                    String(E_COMPTIME_CAST_ERROR),
                    String("invalid target bitwidth ", w, " for ", op),
                )
            if w > 64:
                return BuiltinResult.indeterminate(
                    IndeterminateReason.UNSUPPORTED_OP,
                    String(""),
                    String("unsupported >64-bit target bitwidth ", w, " for ", op),
                )
            dst_bw = UInt16(w)
        else:
            return BuiltinResult.failed(
                String(E_COMPTIME_TYPE_ERROR),
                String(op, " target must be a DType or bitwidth"),
            )

        if dst_bw > 64:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported >64-bit target width ", dst_bw, " for ", op),
            )
        if dst_kind == ComptimeValueKind.FLOAT and dst_bw != 32 and dst_bw != 64:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported float target width ", dst_bw, " for ", op),
            )
        if args[0].bitwidth > 64:
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported >64-bit source width ", args[0].bitwidth, " for ", op),
            )
        if (
            args[0].kind == ComptimeValueKind.FLOAT
            and args[0].bitwidth != 0
            and args[0].bitwidth != 32
            and args[0].bitwidth != 64
        ):
            return BuiltinResult.indeterminate(
                IndeterminateReason.UNSUPPORTED_OP,
                String(""),
                String("unsupported float source width ", args[0].bitwidth, " for ", op),
            )

        if op == "bitcast":
            return eval_bitcast(args[0], dst_kind, dst_bw)
        if op == "cast" or op == "cast_to_builtin" or op == "cast_from_builtin":
            var src = args[0]
            if src.kind == ComptimeValueKind.FLOAT and dst_kind == ComptimeValueKind.FLOAT:
                var fv = src.as_float()
                if dst_bw == 32:
                    fv = Float64(Float32(fv))
                return BuiltinResult.ok(ComptimeValue.float_val(fv, dst_bw))
            if src.kind == ComptimeValueKind.FLOAT and (
                dst_kind == ComptimeValueKind.INT
            ):
                return eval_cast(String("fptosi"), src, dst_bw)
            if (
                src.kind == ComptimeValueKind.INT
                or src.kind == ComptimeValueKind.BOOL
            ) and dst_kind == ComptimeValueKind.FLOAT:
                return eval_cast(String("sitofp"), src, dst_bw)
            if src.kind == ComptimeValueKind.UINT and dst_kind == ComptimeValueKind.FLOAT:
                var fv = Float64(src.as_uint())
                if dst_bw == 32:
                    fv = Float64(Float32(fv))
                return BuiltinResult.ok(ComptimeValue.float_val(fv, dst_bw))
            if (
                src.kind == ComptimeValueKind.INT
                or src.kind == ComptimeValueKind.UINT
                or src.kind == ComptimeValueKind.BOOL
            ):
                var src_bw: UInt16 = 1 if src.kind == ComptimeValueKind.BOOL else _norm_bw(src.bitwidth)
                var raw_bits: UInt64
                if src.kind == ComptimeValueKind.BOOL:
                    raw_bits = UInt64(1 if src.as_bool() else 0)
                elif src.kind == ComptimeValueKind.INT:
                    raw_bits = UInt64(_sext_i64(UInt64(src.as_int()), src_bw))
                else:
                    raw_bits = _mask_u64(src.as_uint(), src_bw)
                # Normalize strictly to dst_kind using C cast semantics (POPOps.td:752).
                if dst_kind == ComptimeValueKind.BOOL:
                    return BuiltinResult.ok(
                        ComptimeValue.bool_val(raw_bits != UInt64(0))
                    )
                if dst_kind == ComptimeValueKind.INT:
                    return BuiltinResult.ok(
                        ComptimeValue.int_val(_sext_i64(raw_bits, dst_bw), dst_bw)
                    )
                if dst_kind == ComptimeValueKind.UINT:
                    return BuiltinResult.ok(
                        ComptimeValue.uint_val(_mask_u64(raw_bits, dst_bw), dst_bw)
                    )
            return BuiltinResult.failed(
                String(E_COMPTIME_CAST_ERROR),
                String("unsupported cast operand combination"),
            )
        return eval_cast(op, args[0], dst_bw)

    return BuiltinResult.unhandled()
