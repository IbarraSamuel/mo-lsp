"""Target environment (`DefinesTable` and `TargetDescriptor`) with zero upward `eval/` dependencies."""

from std.collections import Dict, Optional, Set
from mo_check.ir.ids import TypeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import PValue, ParamOpCode


@fieldwise_init
struct DefineLookupResult(Copyable, Deinitable):
    """Pure lookup outcome from `DefinesTable` (no `EvalContext` dependency)."""

    var is_ok: Bool
    var value: PValue
    var err_code: String
    var err_msg: String

    @staticmethod
    def ok(value: PValue) -> Self:
        return Self(True, value, String(""), String(""))

    @staticmethod
    def err(code: String, msg: String) -> Self:
        return Self(False, PValue.none_val(), code, msg)


struct DefinesTable(Copyable, Deinitable):
    """`-D KEY[=VAL]` table backing `std.sys.defines` (`ParamOpCode.get_env`, 03 §3.3).
    """

    var entries: Dict[String, String]

    def __init__(out self):
        self.entries = Dict[String, String]()

    def set_define(mut self, key: String, val: String):
        self.entries[key] = val

    def parse_cli_define(mut self, raw: String):
        var eq_pos = raw.find("=")
        if case .some(idx) = eq_pos:
            var k = String(raw[byte=:idx])
            var v = String(raw[byte = idx + 1 :])
            self.entries[k] = v
        else:
            self.entries[raw] = String("1")

    def is_defined(self, name: String) -> Bool:
        return name in self.entries

    def lookup_defined_string(
        self,
        name: String,
        default_val: Optional[String],
        mut interner: StringInterner,
    ) -> DefineLookupResult:
        if case .some(v) = self.entries.find(name):
            return DefineLookupResult.ok(PValue.string_val(interner.intern(v)))
        if case .some(dv) = default_val:
            return DefineLookupResult.ok(PValue.string_val(interner.intern(dv)))
        return DefineLookupResult.err(
            String("comptime-undefined-env"),
            String("define '", name, "' is not defined"),
        )

    def lookup_defined_int(
        self,
        name: String,
        default_val: Optional[Int64],
        int_tid: TypeId,
    ) -> DefineLookupResult:
        if case .some(v) = self.entries.find(name):
            try:
                var parsed = Int64(Int(v))
                return DefineLookupResult.ok(PValue.int_val(parsed, int_tid))
            except:
                return DefineLookupResult.err(
                    String("comptime-invalid-define"),
                    String(
                        "define '", name, "' has non-integer value '", v, "'"
                    ),
                )
        if case .some(dv) = default_val:
            return DefineLookupResult.ok(PValue.int_val(dv, int_tid))
        return DefineLookupResult.err(
            String("comptime-undefined-env"),
            String("define '", name, "' is not defined"),
        )

    def lookup_defined_bool(
        self,
        name: String,
        default_val: Optional[Bool],
    ) -> DefineLookupResult:
        if case .some(v) = self.entries.find(name):
            if (
                v == "1"
                or v == "true"
                or v == "True"
                or v == "TRUE"
                or v == "on"
                or v == "On"
                or v == "ON"
            ):
                return DefineLookupResult.ok(PValue.bool_val(True))
            if (
                v == "0"
                or v == "false"
                or v == "False"
                or v == "FALSE"
                or v == "off"
                or v == "Off"
                or v == "OFF"
            ):
                return DefineLookupResult.ok(PValue.bool_val(False))
            return DefineLookupResult.err(
                String("comptime-invalid-define"),
                String("define '", name, "' has non-boolean value '", v, "'"),
            )
        if case .some(dv) = default_val:
            return DefineLookupResult.ok(PValue.bool_val(dv))
        return DefineLookupResult.err(
            String("comptime-undefined-env"),
            String("define '", name, "' is not defined"),
        )

    def lookup_defined_dtype(
        self,
        name: String,
        default_val: Optional[UInt16],
    ) -> DefineLookupResult:
        if case .some(v) = self.entries.find(name):
            if v == "bool":
                return DefineLookupResult.ok(PValue.dtype_val(1))
            if v == "int":
                return DefineLookupResult.ok(PValue.dtype_val(3))
            if v == "uint":
                return DefineLookupResult.ok(PValue.dtype_val(4))
            if v == "uint8":
                return DefineLookupResult.ok(PValue.dtype_val(134))
            if v == "int8":
                return DefineLookupResult.ok(PValue.dtype_val(135))
            if v == "uint16":
                return DefineLookupResult.ok(PValue.dtype_val(136))
            if v == "int16":
                return DefineLookupResult.ok(PValue.dtype_val(137))
            if v == "uint32":
                return DefineLookupResult.ok(PValue.dtype_val(138))
            if v == "int32":
                return DefineLookupResult.ok(PValue.dtype_val(139))
            if v == "uint64":
                return DefineLookupResult.ok(PValue.dtype_val(140))
            if v == "int64":
                return DefineLookupResult.ok(PValue.dtype_val(141))
            if v == "uint128":
                return DefineLookupResult.ok(PValue.dtype_val(142))
            if v == "int128":
                return DefineLookupResult.ok(PValue.dtype_val(143))
            if v == "uint256":
                return DefineLookupResult.ok(PValue.dtype_val(144))
            if v == "int256":
                return DefineLookupResult.ok(PValue.dtype_val(145))
            if v == "float16":
                return DefineLookupResult.ok(PValue.dtype_val(79))
            if v == "bfloat16":
                return DefineLookupResult.ok(PValue.dtype_val(80))
            if v == "float32":
                return DefineLookupResult.ok(PValue.dtype_val(81))
            if v == "float64":
                return DefineLookupResult.ok(PValue.dtype_val(82))
            return DefineLookupResult.err(
                String("comptime-invalid-define"),
                String("define '", name, "' has invalid DType '", v, "'"),
            )
        if case .some(dv) = default_val:
            return DefineLookupResult.ok(PValue.dtype_val(dv))
        return DefineLookupResult.err(
            String("comptime-undefined-env"),
            String("define '", name, "' is not defined"),
        )


def _is_version_suffix(s: String) -> Bool:
    """Returns True if `s` is a non-empty dotted numeric version suffix (e.g. '24.0.0').
    """
    var n = s.byte_length()
    if n == 0:
        return False
    var bytes = s.as_bytes()
    var prev_dot = False
    for i in range(n):
        var b = bytes[i]
        if b == 46:  # '.'
            if i == 0 or i == n - 1 or prev_dot:
                return False
            prev_dot = True
        elif b >= 48 and b <= 57:
            prev_dot = False
        else:
            return False
    return True


def _matches_darwin_triple_prefix(triple: String, prefix: String) -> Bool:
    if triple == prefix:
        return True
    if triple.startswith(prefix):
        var suffix = String(triple[byte = prefix.byte_length() :])
        return _is_version_suffix(suffix)
    return False


@fieldwise_init
struct TargetDescriptor(Copyable, Deinitable):
    """CompilationTarget descriptor (`!kgen.target`, 03 §3.3)."""

    var os_name: String
    var arch_name: String
    var pointer_bitwidth: UInt8
    var simd_width: UInt16
    var has_accel: Bool
    var is_cross: Bool
    var accel_arch: String
    var features: Set[String]
    var triple: String

    @staticmethod
    def supported_triples_summary() -> String:
        return (
            "arm64-apple-darwin, aarch64-apple-darwin, x86_64-apple-darwin, "
            "x86_64-unknown-linux-gnu, x86_64-linux-gnu, "
            "aarch64-unknown-linux-gnu, arm64-linux-gnu, "
            "nvptx64-nvidia-cuda, amdgcn-amd-amdhsa"
        )

    @staticmethod
    def host() -> Self:
        from std.sys.info import CompilationTarget

        comptime if CompilationTarget.is_macos():
            comptime if CompilationTarget.is_x86():
                return Self.macos_x86_64()
            else:
                return Self.macos_arm64()
        else:
            comptime if CompilationTarget.is_arm():
                return Self.linux_arm64()
            else:
                return Self.linux_x86_64()

    @staticmethod
    def macos_arm64(is_cross: Bool = False) -> Self:
        var feats = Set[String]()
        feats.add("neon")
        return Self(
            "macos",
            "arm64",
            64,
            16,
            False,
            is_cross,
            "",
            feats^,
            "arm64-apple-darwin",
        )

    @staticmethod
    def macos_x86_64(is_cross: Bool = False) -> Self:
        var feats = Set[String]()
        feats.add("avx2")
        feats.add("sse4.1")
        return Self(
            "macos",
            "x86_64",
            64,
            32,
            False,
            is_cross,
            "",
            feats^,
            "x86_64-apple-darwin",
        )

    @staticmethod
    def linux_x86_64(has_accel: Bool = False, is_cross: Bool = False) -> Self:
        var feats = Set[String]()
        feats.add("avx2")
        return Self(
            "linux",
            "x86_64",
            64,
            32,
            has_accel,
            is_cross,
            "sm_90" if has_accel else "",
            feats^,
            "x86_64-unknown-linux-gnu",
        )

    @staticmethod
    def linux_arm64(has_accel: Bool = False, is_cross: Bool = False) -> Self:
        var feats = Set[String]()
        feats.add("neon")
        return Self(
            "linux",
            "aarch64",
            64,
            16,
            has_accel,
            is_cross,
            "sm_90" if has_accel else "",
            feats^,
            "aarch64-unknown-linux-gnu",
        )

    @staticmethod
    def nvptx64_cuda(accel_arch: String = "sm_90") -> Self:
        return Self(
            "cuda",
            "nvptx64",
            64,
            16,
            True,
            True,
            accel_arch,
            Set[String](),
            "nvptx64-nvidia-cuda",
        )

    @staticmethod
    def amdgcn_amdhsa(accel_arch: String = "gfx942") -> Self:
        return Self(
            "amdhsa",
            "amdgcn",
            64,
            16,
            True,
            True,
            accel_arch,
            Set[String](),
            "amdgcn-amd-amdhsa",
        )

    @staticmethod
    def wasm32() -> Self:
        return Self(
            "wasi",
            "wasm32",
            32,
            16,
            False,
            True,
            "",
            Set[String](),
            "wasm32-unknown-wasi",
        )

    @staticmethod
    def from_triple(triple: String) -> Optional[Self]:
        """Deterministically parse a target triple string into a TargetDescriptor.

        Empty string returns the host target. Unknown triples return None.
        """
        if triple.byte_length() == 0:
            return Self.host()

        var h = Self.host()
        if (
            _matches_darwin_triple_prefix(triple, "arm64-apple-darwin")
            or _matches_darwin_triple_prefix(triple, "aarch64-apple-darwin")
            or _matches_darwin_triple_prefix(triple, "arm64-apple-macosx")
            or _matches_darwin_triple_prefix(triple, "aarch64-apple-macosx")
        ):
            var cross = not (h.is_macos() and h.is_arm())
            return Self.macos_arm64(is_cross=cross)

        if _matches_darwin_triple_prefix(
            triple, "x86_64-apple-darwin"
        ) or _matches_darwin_triple_prefix(triple, "x86_64-apple-macosx"):
            var cross = not (h.is_macos() and h.is_x86())
            return Self.macos_x86_64(is_cross=cross)

        if (
            triple == "x86_64-unknown-linux-gnu"
            or triple == "x86_64-linux-gnu"
            or triple == "x86_64-pc-linux-gnu"
            or triple == "x86_64-unknown-linux-musl"
            or triple == "x86_64-linux-musl"
        ):
            var cross = not (h.is_linux() and h.is_x86())
            return Self.linux_x86_64(has_accel=False, is_cross=cross)

        if (
            triple == "aarch64-unknown-linux-gnu"
            or triple == "aarch64-linux-gnu"
            or triple == "arm64-unknown-linux-gnu"
            or triple == "arm64-linux-gnu"
            or triple == "aarch64-unknown-linux-musl"
            or triple == "arm64-linux-musl"
        ):
            var cross = not (h.is_linux() and h.is_arm())
            return Self.linux_arm64(has_accel=False, is_cross=cross)

        if triple == "nvptx64-nvidia-cuda":
            return Self.nvptx64_cuda()

        if triple == "amdgcn-amd-amdhsa":
            return Self.amdgcn_amdhsa()

        if (
            triple == "wasm32-unknown-wasi"
            or triple == "wasm32-wasi"
            or triple == "wasm32-unknown-unknown"
        ):
            return Self.wasm32()

        return None

    def is_macos(self) -> Bool:
        return (
            self.os_name == "macos"
            or self.os_name == "darwin"
            or self.os_name == "macosx"
        )

    def is_linux(self) -> Bool:
        return self.os_name == "linux"

    def is_windows(self) -> Bool:
        return self.os_name == "windows"

    def is_arm(self) -> Bool:
        return (
            self.arch_name == "arm64"
            or self.arch_name == "aarch64"
            or self.arch_name == "arm"
        )

    def is_x86(self) -> Bool:
        return (
            self.arch_name == "x86_64"
            or self.arch_name == "x86"
            or self.arch_name == "i386"
        )

    def is_riscv(self) -> Bool:
        return self.arch_name == "riscv64" or self.arch_name == "riscv32"

    def is_apple_silicon(self) -> Bool:
        return self.is_macos() and self.is_arm()

    def is_64bit(self) -> Bool:
        return self.pointer_bitwidth == 64

    def is_32bit(self) -> Bool:
        return self.pointer_bitwidth == 32

    def is_nvidia_gpu(self) -> Bool:
        return (
            self.arch_name == "nvptx64"
            or self.arch_name == "nvptx"
            or self.os_name == "cuda"
        )

    def is_amd_gpu(self) -> Bool:
        return (
            self.arch_name == "amdgcn"
            or self.arch_name == "amdgpu"
            or self.os_name == "amdhsa"
        )

    def is_apple_gpu(self) -> Bool:
        return self.arch_name == "air64" or self.os_name == "metal"

    def is_metal(self) -> Bool:
        return self.is_apple_gpu()

    def is_gpu(self) -> Bool:
        return self.is_nvidia_gpu() or self.is_amd_gpu() or self.is_apple_gpu()

    def is_cpu(self) -> Bool:
        return self.is_x86() or self.is_arm() or self.is_riscv()

    def has_accelerator(self) -> Bool:
        return self.has_accel or self.is_gpu()

    def has_nvidia_gpu_accelerator(self) -> Bool:
        return self.is_nvidia_gpu() or (
            self.has_accel and self.accel_arch.startswith("sm_")
        )

    def has_amd_gpu_accelerator(self) -> Bool:
        return self.is_amd_gpu() or (
            self.has_accel and self.accel_arch.startswith("gfx")
        )

    def has_apple_gpu_accelerator(self) -> Bool:
        return self.is_apple_gpu()

    def matches_triple(self, query: String) -> Bool:
        if query == self.triple:
            return True
        if query.byte_length() == 0:
            return False
        if case .some(other) = Self.from_triple(query):
            return other.triple == self.triple
        return False

    def mlir_os_name(self) -> String:
        if self.is_macos():
            return String("darwin")
        return self.os_name.copy()

    def canonical_triple_arch(self) -> String:
        if self.arch_name == "arm64":
            return String("aarch64")
        if self.arch_name == "amdgcn":
            return String("amdgpu")
        return self.arch_name.copy()

    def has_feature(self, feat: String) -> Bool:
        return feat in self.features

    def eval_target_op(
        self,
        op: ParamOpCode,
        arg: String,
        mut interner: StringInterner,
        int_tid: TypeId,
    ) -> PValue:
        if op == ParamOpCode.current_target:
            return PValue.target_val(0)
        if op == ParamOpCode.target_has_feature:
            return PValue.bool_val(self.has_feature(arg))
        if op == ParamOpCode.accelerator_arch:
            return PValue.string_val(interner.intern(self.accel_arch))
        if op == ParamOpCode.cross_compilation:
            return PValue.bool_val(self.is_cross)
        if op == ParamOpCode.target_get_field:
            if arg == "os":
                return PValue.string_val(interner.intern(self.mlir_os_name()))
            if arg == "arch":
                var a = self.accel_arch if (
                    self.is_gpu() and self.accel_arch.byte_length() > 0
                ) else self.arch_name
                return PValue.string_val(interner.intern(a))
            if arg == "triple":
                return PValue.string_val(interner.intern(self.triple))
            if arg == "triple_arch":
                return PValue.string_val(
                    interner.intern(self.canonical_triple_arch())
                )
            if arg == "pointer_bitwidth":
                return PValue.int_val(Int64(self.pointer_bitwidth), int_tid)
            if arg == "simd_width":
                return PValue.int_val(Int64(self.simd_width), int_tid)
            if arg == "has_accelerator":
                return PValue.bool_val(self.has_accelerator())
        return PValue.none_val()
