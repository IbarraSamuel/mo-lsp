"""Unit regression suite for Stage 4 FINAL Phase 2 Wave T5-1 Adversarial Hardening.

Covers:
- Part A (`P0-1 .. P0-6`): `.mojoc` MLIR24 bytecode crash/OOM immunity (`kString`
  negative/huge `num_strings`, overflow-safe `pos + len > end` bounds checks,
  `kResourceOffset` negative `key_idx`, `kDialect` OOB `dialect_idx`, streamed
  zstd 2 GiB pre-allocation bomb), parser/bridge nesting depth limits (`1500`
  parens/brackets, `800` nested `if`, `400` nested `List[...]`), and iterative
  left-leaning `binary_op` flattening (`600` & `2000`-term flat `1 + 1 + ... + 1`).
- Part B (`T5-C1`): Frame-indexed `_AstParamEnv` lexical closure (`T3-R16 #45/#46`),
  positive 3-state comparison allowlist, targeted opaque `ParamExprNode.apply`
  lowering (`Float64(0.0)` vs `Float64(0)`, `AstBinaryOp.pow`, `TypeList.contains`
  vs user `FakeList.contains`, non-std `H.ok(n)`), trait-param receiver rejection
  (`PredAlias[T, n] = T.pred(n)`), and unsigned `UInt64` ordering (`T3-G3 #4a`).
- Part C (`T5-C2` + `P1-12`): Local & module-scope `comptime` call/subscript/raising
  validation, non-`Boolable` struct in `comptime if`, concrete `comptime assert
  conforms_to` (including `Deinitable` linear abandonment preservation), unqualified
  struct params in `comptime for`/`__guard`/`match`, function-local bare generic
  `List[DefBox]`, ambiguous comptime overload `pick[5, Int](10)`, `comptime if case
  .Some(v) = opt` binding propagation, and non-existent `TypeList.concat` poisoning.
- Part D (`T5-C5` + `P1-4`): All 7 duplicate redefinition decl kinds (struct field,
  runtime fn param, comptime fn param, comptime struct param, local `var`, `struct`,
  `trait`), stdlib name-shadowing for runtime `if b:` `Bool`, `MutUntrackedOrigin`/
  `MutAnyOrigin` in `ref[...]` & `Pointer[Int, ...]`, and Advisory A3 `__type_of`.
"""

from std.collections import ImmSpan, List
from _harness import (
    TestRunner,
    assert_equal,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.mojoc.mlir_bytecode import MLIRBytecodeFile
from mo_check.mojoc.mpkg import (
    decompress_mpkg_payload,
    parse_mpkg_header,
)


def _check_src_t5(
    src: String,
    name: String = "t5_adv_test.mojo",
) -> Tuple[Int, Int, List[String]]:
    """Checks `src` via `CheckerDriver.check_files` and returns
    `(exit_code, error_count, committed_codes)`."""
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    for i in range(len(res.diag.records)):
        if res.diag.is_discarded[i]:
            continue
        codes.append(res.diag.records[i].code)
    return (res.exit_code, res.error_count, codes^)


def _has_code_t5(codes: List[String], target: String) -> Bool:
    """Returns True if `target` appears in `codes`."""
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def _append_varint_t5(mut buf: List[UInt8], v: UInt64):
    """Appends an MLIR24 bytecode varint encoding of `v`."""
    if v < 128:
        buf.append(UInt8((v << 1) | 1))
        return
    buf.append(0)
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def _append_mlir_header_t5(mut buf: List[UInt8]):
    """Appends a minimal valid MLIR24 bytecode header."""
    buf.append(UInt8(ord("M")))
    buf.append(UInt8(ord("L")))
    buf.append(0xEF)
    buf.append(UInt8(ord("R")))
    _append_varint_t5(buf, 6)
    buf.append(UInt8(ord("t")))
    buf.append(UInt8(ord("e")))
    buf.append(UInt8(ord("s")))
    buf.append(UInt8(ord("t")))
    buf.append(0)


def _append_mlir_section_t5(
    mut buf: List[UInt8], sec_id: UInt8, payload: List[UInt8]
):
    """Appends an unaligned MLIR24 section header and payload."""
    buf.append(sec_id & 0x7F)
    _append_varint_t5(buf, UInt64(len(payload)))
    for i in range(len(payload)):
        buf.append(payload[i])


def _append_cstr_t5(mut buf: List[UInt8], s: String):
    """Appends a NUL-terminated UTF-8 string to `buf`."""
    var bs = s.as_bytes()
    for i in range(len(bs)):
        buf.append(bs[i])
    buf.append(0)


def _append_u16_le_t5(mut buf: List[UInt8], v: UInt16):
    """Appends a little-endian UInt16 to `buf`."""
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


def _append_u64_le_t5(mut buf: List[UInt8], v: UInt64):
    """Appends a little-endian UInt64 to `buf`."""
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def _expect_mlir_parse_error_t5(var buf: List[UInt8]) raises -> String:
    """Asserts that `MLIRBytecodeFile(buf^)` raises a clean Error and returns it.
    """
    var raised = False
    var msg = String("")
    try:
        var _bc = MLIRBytecodeFile(buf^)
        _ = _bc^
    except err:
        raised = True
        msg = String(err)
    assert_true(raised)
    return msg^


def test_t5_p0_1_mojoc_kstring_num_strings_oom_and_neg() raises:
    """Verifies P0-1: negative and huge `kString.num_strings` reject cleanly."""
    # P0-1A: negative num_strings = 0xFFFF_FFFF_FFFF_FFFF
    var b1 = List[UInt8]()
    _append_mlir_header_t5(b1)
    var s1 = List[UInt8]()
    _append_varint_t5(s1, 0xFFFF_FFFF_FFFF_FFFF)
    _append_mlir_section_t5(b1, 0, s1)
    var m1 = _expect_mlir_parse_error_t5(b1^)
    assert_true("kString" in m1)

    # P0-1B: huge num_strings = 1 << 50
    var b2 = List[UInt8]()
    _append_mlir_header_t5(b2)
    var s2 = List[UInt8]()
    _append_varint_t5(s2, UInt64(1) << 50)
    _append_mlir_section_t5(b2, 0, s2)
    var m2 = _expect_mlir_parse_error_t5(b2^)
    assert_true("kString" in m2)


def test_t5_p0_2_mojoc_signed_overflow_bounds() raises:
    """Verifies P0-2: signed Int64 `pos + len > end` overflow rejects cleanly.
    """
    # P0-2A: kProperties psz = 0x7FFF_FFFF_FFFF_FFFF
    var b1 = List[UInt8]()
    _append_mlir_header_t5(b1)
    var p1 = List[UInt8]()
    _append_varint_t5(p1, 2)
    _append_varint_t5(p1, 0x7FFF_FFFF_FFFF_FFFF)
    _append_varint_t5(p1, 1)
    _append_mlir_section_t5(b1, 8, p1)
    var m1 = _expect_mlir_parse_error_t5(b1^)
    assert_true("kProperties" in m1 or "out of bounds" in m1)

    # P0-2B: kString slen = 0x7FFF_FFFF_FFFF_FFFF
    var b2 = List[UInt8]()
    _append_mlir_header_t5(b2)
    var s2 = List[UInt8]()
    _append_varint_t5(s2, 1)
    _append_varint_t5(s2, 0x7FFF_FFFF_FFFF_FFFF)
    s2.append(UInt8(ord("a")))
    s2.append(0)
    _append_mlir_section_t5(b2, 0, s2)
    var m2 = _expect_mlir_parse_error_t5(b2^)
    assert_true("kString" in m2)


def test_t5_p0_3_mojoc_kresource_negative_key_idx() raises:
    """Verifies P0-3: negative `kResourceOffset` `key_idx` never OOB-aborts."""
    # P0-3A: external resource group with key_idx = 0xFFFF_FFFF_FFFF_FFFF
    var b1 = List[UInt8]()
    _append_mlir_header_t5(b1)
    var r1 = List[UInt8]()
    _append_varint_t5(r1, 1)
    _append_varint_t5(r1, 0)
    _append_varint_t5(r1, 1)
    _append_varint_t5(r1, 0xFFFF_FFFF_FFFF_FFFF)
    _append_varint_t5(r1, 0)
    r1.append(0)
    _append_mlir_section_t5(b1, 6, r1)
    _ = _expect_mlir_parse_error_t5(b1^)

    # P0-3B: dialect resource group with key_idx = 0xFFFF_FFFF_FFFF_FFF0
    var b2 = List[UInt8]()
    _append_mlir_header_t5(b2)
    var r2 = List[UInt8]()
    _append_varint_t5(r2, 0)
    _append_varint_t5(r2, 0)
    _append_varint_t5(r2, 1)
    _append_varint_t5(r2, 0xFFFF_FFFF_FFFF_FFF0)
    _append_varint_t5(r2, 0)
    r2.append(0)
    _append_mlir_section_t5(b2, 6, r2)
    _ = _expect_mlir_parse_error_t5(b2^)


def test_t5_p0_4_mojoc_dialect_oob_and_zstd_stream_bomb() raises:
    """Verifies P0-4: OOB `kDialect.dialect_idx` and streamed 2 GiB zstd bomb.
    """
    var b1 = List[UInt8]()
    _append_mlir_header_t5(b1)
    var kstr = List[UInt8]()
    _append_varint_t5(kstr, 1)
    _append_varint_t5(kstr, 4)
    _append_cstr_t5(kstr, "foo")
    _append_mlir_section_t5(b1, 0, kstr)
    var kdia = List[UInt8]()
    _append_varint_t5(kdia, 0)
    _append_varint_t5(kdia, 1)
    _append_varint_t5(kdia, 118)
    _append_varint_t5(kdia, 1)
    _append_varint_t5(kdia, 0)
    _append_mlir_section_t5(b1, 1, kdia)
    var m1 = _expect_mlir_parse_error_t5(b1^)
    assert_true("dialect_idx" in m1)

    # Streamed zstd bomb claiming uncompressed_size = 2 GiB - 1 with unknown frame size
    var mpkg = List[UInt8]()
    mpkg.append(UInt8(ord("M")))
    mpkg.append(UInt8(ord("P")))
    mpkg.append(UInt8(ord("K")))
    mpkg.append(UInt8(ord("G")))
    mpkg.append(2)
    mpkg.append(UInt8(ord(".")))
    mpkg.append(UInt8(ord(".")))
    mpkg.append(UInt8(ord(".")))
    mpkg.append(1)
    mpkg.append(3)
    _append_u16_le_t5(mpkg, 0)
    _append_cstr_t5(mpkg, "")
    mpkg.append(1)
    mpkg.append(3)
    _append_u16_le_t5(mpkg, 0)
    _append_cstr_t5(mpkg, "")
    _append_cstr_t5(mpkg, "")
    _append_u64_le_t5(mpkg, (UInt64(1) << 31) - 1)
    while (len(mpkg) % 8) != 0:
        mpkg.append(0)
    # Zstd frame magic + FHD=0x00 (unknown content size) + corrupt block
    mpkg.append(0x28)
    mpkg.append(0xB5)
    mpkg.append(0x2F)
    mpkg.append(0xFD)
    mpkg.append(0x00)
    mpkg.append(0x00)
    mpkg.append(0x01)
    mpkg.append(0x00)
    mpkg.append(0x00)
    var hdr = parse_mpkg_header(ImmSpan(mpkg), "zstd_bomb.mojoc")
    var raised = False
    try:
        var _out = decompress_mpkg_payload(
            hdr, ImmSpan(mpkg), "zstd_bomb.mojoc"
        )
        _ = _out^
    except err:
        raised = True
        assert_true("failed to decompress Mojo precompiled file" in String(err))
    assert_true(raised)


def test_t5_p0_5_parser_and_bridge_nesting_limits() raises:
    """Verifies P0-5a/5b: deep parens/brackets/unary/if/List emit clean errors.
    """
    var p_open = String("")
    var p_close = String("")
    for _ in range(1500):
        p_open += "("
        p_close += ")"
    var r1 = _check_src_t5(
        "def f():\n    var x = " + p_open + "1" + p_close + "\n    _ = x\n"
    )
    assert_equal(r1[0], 1)
    assert_true(_has_code_t5(r1[2], "E-PARSE-NESTING-LIMIT"))

    var u_neg = String("")
    for _ in range(2000):
        u_neg += "-"
    var r2 = _check_src_t5("def f():\n    var x = " + u_neg + "1\n    _ = x\n")
    assert_equal(r2[0], 1)
    assert_true(
        _has_code_t5(r2[2], "E-PARSE-NESTING-LIMIT")
        or _has_code_t5(r2[2], "E-INFER-NESTING-LIMIT")
    )

    var nested_if = String("def f(c: Bool):\n")
    var indent = String("    ")
    for _ in range(800):
        nested_if += indent + "if c:\n"
        indent += "    "
    nested_if += indent + "pass\n"
    var r3 = _check_src_t5(nested_if)
    assert_equal(r3[0], 1)
    assert_true(_has_code_t5(r3[2], "E-PARSE-NESTING-LIMIT"))

    var l_open = String("")
    var l_close = String("")
    for _ in range(400):
        l_open += "List["
        l_close += "]"
    var r4 = _check_src_t5("def f(x: " + l_open + "Int" + l_close + "): pass\n")
    assert_equal(r4[0], 1)
    assert_true(
        _has_code_t5(r4[2], "E-PARSE-NESTING-LIMIT")
        or _has_code_t5(r4[2], "E-BRIDGE-NESTING-LIMIT")
    )


def test_t5_p0_6_flat_binary_op_chain_pos() raises:
    """Verifies P0-6: flat 600-term and 2000-term binary chains pass cleanly."""
    var terms600 = String("1")
    for _ in range(599):
        terms600 += " + 1"
    var r1 = _check_src_t5(
        "def main():\n    var x = " + terms600 + "\n    _ = x\n"
    )
    assert_equal(r1[0], 0)
    assert_equal(r1[1], 0)

    var terms2000 = String("1")
    for _ in range(1999):
        terms2000 += " + 1"
    var r2 = _check_src_t5(
        "def main():\n    var x = " + terms2000 + "\n    _ = x\n"
    )
    assert_equal(r2[0], 0)
    assert_equal(r2[1], 0)

    var and600 = String("True")
    for _ in range(599):
        and600 += " and True"
    var r3 = _check_src_t5(
        "def main():\n    var x = " + and600 + "\n    _ = x\n"
    )
    assert_equal(r3[0], 0)
    assert_equal(r3[1], 0)


def test_t5_c1_r16_frame_env_closure() raises:
    """Verifies T5-C1: frame-indexed `_AstParamEnv` fixes T3-R16 #45 and #46."""
    var neg_src = """
struct S[dt: DType]:
    comptime Vec[T: AnyType] = T
    comptime V = S[DType.int32].Vec[SIMD[Self.dt, 1]](0.0)
def f() -> Int where S[DType.float64].V == S[DType.float64].V:
    return 1
def main():
    _ = f()
"""
    var r_neg = _check_src_t5(neg_src)
    assert_equal(r_neg[0], 1)
    assert_true(_has_code_t5(r_neg[2], "where-inconclusive"))

    var pos_src = """
struct S[dt: DType]:
    comptime Vec[T: AnyType] = T
    comptime V = S[DType.float64].Vec[SIMD[Self.dt, 1]](0)
def f() -> Int where S[DType.int32].V == S[DType.int32].V:
    return 1
def main():
    _ = f()
"""
    var r_pos = _check_src_t5(pos_src)
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t5_c1_where_float_pow_and_nonstd_methods() raises:
    """Verifies T5-C1: `Float64(0.0)`, `**`, and non-std staticmethod `where`.
    """
    var r_flt_neg = _check_src_t5(
        "def f() where Float64(0.0) == Float64(0.0): pass\ndef main(): f()\n"
    )
    assert_equal(r_flt_neg[0], 1)
    assert_true(_has_code_t5(r_flt_neg[2], "where-inconclusive"))

    var r_flt_pos = _check_src_t5(
        "def f() where Float64(0) == Float64(0): pass\ndef main(): f()\n"
    )
    assert_equal(r_flt_pos[0], 0)

    var r_pow = _check_src_t5(
        "def f[n: Int]() where n ** 2 == 16: pass\ndef main(): f[4]()\n"
    )
    assert_equal(r_pow[0], 1)
    assert_true(_has_code_t5(r_pow[2], "where-inconclusive"))

    var r_meth = _check_src_t5(
        """
struct H:
    @staticmethod
    def ok(n: Int) -> Bool: return n > 0
def f[n: Int]() where H.ok(n): pass
def main(): f[1]()
"""
    )
    assert_equal(r_meth[0], 1)
    assert_true(_has_code_t5(r_meth[2], "where-inconclusive"))


def test_t5_c1_where_typelist_contains_and_trait_pred() raises:
    """Verifies T5-C1: `TypeList.contains`, user `FakeList.contains`, `PredAlias`.
    """
    var r_tl_neg = _check_src_t5(
        "def f[*Ts: Copyable]() where TypeList[Ts].contains[Int](): pass\n"
        "def main(): f[String]()\n"
    )
    assert_equal(r_tl_neg[0], 1)
    assert_true(_has_code_t5(r_tl_neg[2], "where-violated"))

    var r_tl_pos = _check_src_t5(
        "def f[*Ts: Copyable]() where TypeList[Ts].contains[Int](): pass\n"
        "def main(): f[Int]()\n"
    )
    assert_equal(r_tl_pos[0], 0)

    var r_ell_neg = _check_src_t5(
        "def f[L: TypeList[...]]() where L.contains[Int](): pass\n"
        "def main(): f[TypeList.of[Trait=Copyable, String]()]()\n"
    )
    assert_equal(r_ell_neg[0], 1)
    assert_true(_has_code_t5(r_ell_neg[2], "where-violated"))

    var r_ell_pos = _check_src_t5(
        "def f[L: TypeList[...]]() where L.contains[Int](): pass\n"
        "def main(): f[TypeList.of[Trait=Copyable, Int]()]()\n"
    )
    assert_equal(r_ell_pos[0], 0)

    var r_fake = _check_src_t5(
        """
struct FakeList(TrivialRegisterPassable):
    def __init__(out self): pass
    @staticmethod
    def contains[T: AnyType]() -> Bool: return True
def f[L: FakeList]() where L.contains[Int](): pass
def main(): f[FakeList()]()
"""
    )
    assert_equal(r_fake[0], 1)
    assert_true(_has_code_t5(r_fake[2], "where-inconclusive"))

    var r_pred = _check_src_t5(
        """
trait Pred:
    @staticmethod
    def pred(n: Int) -> Bool: ...
struct AlwaysTrue(Pred):
    @staticmethod
    def pred(n: Int) -> Bool: return True
comptime PredAlias[T: Pred, n: Int] = T.pred(n)
def f[T: Pred, n: Int]() where PredAlias[T, n]: pass
def main(): f[AlwaysTrue, 1]()
"""
    )
    assert_equal(r_pred[0], 1)
    assert_true(_has_code_t5(r_pred[2], "where-inconclusive"))


def test_t5_c1_uint64_unsigned_ordering() raises:
    """Verifies T5-C1: unsigned `UInt64` ordering in `where` constraints."""
    var r_gt = _check_src_t5(
        "def f[a: UInt64, b: UInt64]() where a > b: pass\n"
        "def main(): f[UInt64(0xFFFF_FFFF_FFFF_FFFF), UInt64(1)]()\n"
    )
    assert_equal(r_gt[0], 0)

    var r_lt = _check_src_t5(
        "def f[a: UInt64, b: UInt64]() where a < b: pass\n"
        "def main(): f[UInt64(0xFFFF_FFFF_FFFF_FFFF), UInt64(1)]()\n"
    )
    assert_equal(r_lt[0], 1)
    assert_true(_has_code_t5(r_lt[2], "where-violated"))

    var r_lit_gt = _check_src_t5(
        "def f[a: UInt64, b: UInt64]() where a > b: pass\n"
        "def main(): f[0xFFFF_FFFF_FFFF_FFFF, 1]()\n"
    )
    assert_equal(r_lit_gt[0], 0)

    var r_lit_lt = _check_src_t5(
        "def f[a: UInt64, b: UInt64]() where a < b: pass\n"
        "def main(): f[0xFFFF_FFFF_FFFF_FFFF, 1]()\n"
    )
    assert_equal(r_lit_lt[0], 1)
    assert_true(_has_code_t5(r_lit_lt[2], "where-violated"))


def test_t5_c2_local_comptime_call_validation() raises:
    """Verifies T5-C2: function-body `comptime` calls validate args & bounds."""
    var r1 = _check_src_t5(
        """
def takes_int[n: Int]() -> Int: return n
def main():
    comptime bad = takes_int["oops"]()
    _ = bad
"""
    )
    assert_equal(r1[0], 1)
    assert_true(_has_code_t5(r1[2], "type-mismatch"))

    var r2 = _check_src_t5(
        """
def id[T: Copyable](x: T) -> T: return x.copy()
def main():
    comptime bad = id[Int]("not_an_int")
    _ = bad
"""
    )
    assert_equal(r2[0], 1)
    assert_true(_has_code_t5(r2[2], "type-mismatch"))

    var r3 = _check_src_t5(
        """
struct PosBox[n: Int] where n > 0:
    def __init__(out self): pass
def main():
    comptime bad = PosBox[-1]()
    _ = bad
"""
    )
    assert_equal(r3[0], 1)
    assert_true(_has_code_t5(r3[2], "where-violated"))

    var r4 = _check_src_t5(
        """
def main():
    comptime bad = ParameterList._concat[123]()
    _ = bad
"""
    )
    assert_equal(r4[0], 1)
    assert_true(
        _has_code_t5(r4[2], "invalid-param-value")
        or _has_code_t5(r4[2], "type-mismatch")
    )

    var r_pos = _check_src_t5(
        """
struct PosBox[n: Int] where n > 0:
    def __init__(out self): pass
def takes_int[n: Int]() -> Int: return n
def main():
    comptime ok1 = takes_int[5]()
    comptime ok2 = PosBox[1]()
    _ = ok1
    _ = ok2
"""
    )
    assert_equal(r_pos[0], 0)


def test_t5_c2_module_comptime_validation() raises:
    """Verifies T5-C2: module-scope `comptime` reflect/raising/member checks."""
    var r1 = _check_src_t5(
        """
from std.reflection import reflect
struct Pair:
    var a: Int
    var b: Int
comptime bad = reflect[Pair].field[99]
def main(): pass
"""
    )
    assert_equal(r1[0], 1)
    assert_true(_has_code_t5(r1[2], "type-mismatch"))

    var r2 = _check_src_t5(
        """
comptime S = Int("hello")
def main(): pass
"""
    )
    assert_equal(r2[0], 1)
    assert_true(_has_code_t5(r2[2], "comptime-raising-call"))

    var r3 = _check_src_t5(
        """
struct Box[dt: DType]:
    def __init__(out self): pass
comptime BBAD = Box[.bogus]
def main(): pass
"""
    )
    assert_equal(r3[0], 1)
    assert_true(_has_code_t5(r3[2], "undefined-member"))

    var r_ok = _check_src_t5(
        """
struct Box[dt: DType]:
    def __init__(out self): pass
comptime BOK = Box[.float32]
def main(): pass
"""
    )
    assert_equal(r_ok[0], 0)


def test_t5_c2_fakebool_and_concrete_assert_conforms_to() raises:
    """Verifies T5-C2: non-`Boolable` `comptime if` & concrete `conforms_to`."""
    var r1 = _check_src_t5(
        """
struct FakeBool(TrivialRegisterPassable):
    var v: Bool
    def __init__(out self, v: Bool): self.v = v
def main():
    comptime if FakeBool(True):
        pass
"""
    )
    assert_equal(r1[0], 1)
    assert_true(_has_code_t5(r1[2], "undefined-member"))

    var r2 = _check_src_t5(
        """
struct NoCopy(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def main():
    comptime assert conforms_to(NoCopy, Copyable)
"""
    )
    assert_equal(r2[0], 1)
    assert_true(_has_code_t5(r2[2], "comptime-assert-failed"))

    var r3 = _check_src_t5(
        """
struct Lin(Movable, not Deinitable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
    def close(deinit self): pass
def main():
    comptime assert conforms_to(Lin, Deinitable)
    var l = Lin(1)
"""
    )
    assert_equal(r3[0], 1)
    assert_true(_has_code_t5(r3[2], "comptime-assert-failed"))
    assert_true(_has_code_t5(r3[2], "E-LINEAR-ABANDONED"))


def test_t5_c2_unqualified_struct_param_cf_and_bare_generic() raises:
    """Verifies T5-C2: unqualified struct params in CF & local `List[DefBox]`.
    """
    var r_for = _check_src_t5(
        """
struct S[N: Int]:
    def f(self):
        comptime for i in range(N):
            _ = i
"""
    )
    assert_equal(r_for[0], 1)
    assert_true(_has_code_t5(r_for[2], "param-unqualified-struct"))

    var r_guard = _check_src_t5(
        """
struct S[N: Int]:
    def f(self):
        comptime __guard N > 0 else:
            return
"""
    )
    assert_equal(r_guard[0], 1)
    assert_true(_has_code_t5(r_guard[2], "param-unqualified-struct"))

    var r_match = _check_src_t5(
        """
struct S[N: Int]:
    def f(self):
        comptime match N:
            case 1: pass
            case _: pass
"""
    )
    assert_equal(r_match[0], 1)
    assert_true(_has_code_t5(r_match[2], "param-unqualified-struct"))

    var r_bare = _check_src_t5(
        """
struct DefBox[T: Copyable = Int](Copyable):
    var x: Self.T
    def __init__(out self, var x: Self.T): self.x = x^
def main():
    comptime Bad = List[DefBox]
    _ = Bad
"""
    )
    assert_equal(r_bare[0], 1)
    assert_true(_has_code_t5(r_bare[2], "param-not-concrete"))


def test_t5_c2_ambig_comptime_overload_and_if_case_bind() raises:
    """Verifies T5-C2 & R1-GAP-2: concrete specialization `pick[5, Int](10)`
    resolves to `(x: Int)` (matching Mojo 1.3), equal-specificity overloads
    emit `ambiguous-overload`, and `comptime if case .Some` binds `v`.
    """
    var r_spec = _check_src_t5(
        """
def pick[N: Int, T: Copyable](x: T) -> Int: return N
def pick[N: Int, T: Copyable](x: Int) -> Int: return N + 1
def main():
    comptime r = pick[5, Int](10)
    comptime assert r == 6
"""
    )
    assert_equal(r_spec[0], 0)
    assert_equal(r_spec[1], 0)

    var r_amb = _check_src_t5(
        """
def pick[N: Int, T: Copyable](x: T) -> Int where N >= 0: return N
def pick[N: Int, T: Copyable](x: T) -> Int where N <= 10: return N + 1
def main():
    comptime r = pick[5, Int](10)
    _ = r
"""
    )
    assert_equal(r_amb[0], 1)
    assert_true(_has_code_t5(r_amb[2], "ambiguous-overload"))

    var r_case = _check_src_t5(
        """
struct Box[n: Int]:
    def __init__(out self): pass
def main():
    comptime opt: Optional[Int] = Optional(42)
    comptime if case .Some(v) = opt:
        var b = Box[v]()
        _ = b
"""
    )
    assert_equal(r_case[0], 0)
    assert_equal(r_case[1], 0)


def test_t5_p1_12_typelist_nonexistent_concat() raises:
    """Verifies P1-12: non-existent `A.concat[B]()` rejects and poisons."""
    var r = _check_src_t5(
        """
def main():
    comptime A = TypeList.of[Trait=Copyable, Int]()
    comptime B = TypeList.of[Trait=Copyable, String]()
    comptime C = A.concat[B]()
    var bad: Int = C[1]("hi")
    _ = bad
"""
    )
    assert_equal(r[0], 1)
    assert_true(_has_code_t5(r[2], "undefined-member"))


def test_t5_p1_4_duplicate_redefinitions_all_7_kinds() raises:
    """Verifies P1-4: all 7 duplicate decl kinds fail; valid shadowing passes.
    """
    var r1 = _check_src_t5("struct S:\n    var x: Int\n    var x: String\n")
    assert_equal(r1[0], 1)
    assert_true(_has_code_t5(r1[2], "invalid-redefinition"))

    var r2 = _check_src_t5("def bad(x: Int, x: Int) -> Int:\n    return x\n")
    assert_equal(r2[0], 1)
    assert_true(_has_code_t5(r2[2], "invalid-redefinition"))

    var r3 = _check_src_t5(
        "def bad[T: AnyType, T: AnyType]() -> Int:\n    return 1\n"
    )
    assert_equal(r3[0], 1)
    assert_true(_has_code_t5(r3[2], "invalid-redefinition"))

    var r4 = _check_src_t5("struct S[T: AnyType, T: AnyType]:\n    pass\n")
    assert_equal(r4[0], 1)
    assert_true(_has_code_t5(r4[2], "invalid-redefinition"))

    var r5 = _check_src_t5(
        "def main():\n    var x = 1\n    var x = 2\n    _ = x\n"
    )
    assert_equal(r5[0], 1)
    assert_true(_has_code_t5(r5[2], "invalid-redefinition"))

    var r6 = _check_src_t5(
        "struct S:\n    var a: Int\nstruct S:\n    var b: String\n"
    )
    assert_equal(r6[0], 1)
    assert_true(_has_code_t5(r6[2], "invalid-redefinition"))

    var r7 = _check_src_t5("trait T:\n    pass\ntrait T:\n    pass\n")
    assert_equal(r7[0], 1)
    assert_true(_has_code_t5(r7[2], "invalid-redefinition"))

    # Positives: valid overloads, inner block shadowing, mutually exclusive comptime if
    var r_pos = _check_src_t5(
        """
def ov(x: Int) -> Int: return x
def ov(x: String) -> Int: return 0
def main():
    var x = 1
    if True:
        var x = 2
        _ = x
    comptime if True:
        var y = 10
        _ = y
    else:
        var y = 20
        _ = y
    _ = ov(x)
    _ = ov("hi")
"""
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t5_c5_stdlib_shadowing_bool_origins_type_of() raises:
    """Verifies T5-C5: `Bool`, `MutUntrackedOrigin`/`MutAnyOrigin`, `__type_of`.
    """
    var r_bool = _check_src_t5(
        """
struct Bool:
    var x: Int
    def __init__(out self, x: Int): self.x = x
def main():
    var b = Bool(1)
    if b:
        pass
"""
    )
    assert_equal(r_bool[0], 1)
    assert_true(_has_code_t5(r_bool[2], "undefined-member"))

    var r_ref = _check_src_t5(
        """
struct MutUntrackedOrigin:
    var x: Int
def bad() -> ref[MutUntrackedOrigin] Int:
    var x = 1
    return x
"""
    )
    assert_equal(r_ref[0], 1)
    assert_true(_has_code_t5(r_ref[2], "invalid-origin"))

    var r_ptr = _check_src_t5(
        """
struct MutAnyOrigin:
    var x: Int
def bad(p: Pointer[Int, MutAnyOrigin]):
    _ = p
"""
    )
    assert_equal(r_ptr[0], 1)
    assert_true(_has_code_t5(r_ptr[2], "invalid-origin"))

    var r_tof = _check_src_t5(
        """
def __type_of(x: Int) -> Int:
    return x
def main():
    var a: __type_of(1) = 2
    _ = a
"""
    )
    assert_equal(r_tof[0], 1)
    assert_true(_has_code_t5(r_tof[2], "expected-type"))

    var r_tof_pos = _check_src_t5(
        """
def main():
    var x: Int = 1
    var a: type_of(x) = 2
    _ = a
"""
    )
    assert_equal(r_tof_pos[0], 0)
    assert_equal(r_tof_pos[1], 0)


def test_t5_w2_c3_param_fn_bounds_and_errors() raises:
    """Verifies T5-C3 (`T4B-R2 #5a..5d`): parametric fn-type comptime count,
    contravariant bound tightening, typed raises variance, and symbolic vs
    concrete runtime param position."""
    # Comptime param count mismatch & bound tightening
    var r_cnt = _check_src_t5(
        """
def take_p[f: def[T: AnyType](T) thin -> Int]() -> Int: return 0
def two_p[T: AnyType, U: AnyType](x: T) -> Int: return 0
def main():
    _ = take_p[two_p]()
"""
    )
    assert_equal(r_cnt[0], 1)

    var r_bnd = _check_src_t5(
        """
def take_p[f: def[T: AnyType](T) thin -> Int]() -> Int: return 0
def strict_p[T: Copyable](x: T) -> Int: return 0
def main():
    _ = take_p[strict_p]()
"""
    )
    assert_equal(r_bnd[0], 1)

    # Typed raises variance (mismatch rejected, untyped/same-type accepted)
    var r_err_bad = _check_src_t5(
        """
struct ErrA(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
struct ErrB(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def take_r[f: def() raises ErrA thin -> Int]() -> Int: return 0
def fn_b() raises ErrB -> Int: raise ErrB(1)
def main():
    _ = take_r[fn_b]()
"""
    )
    assert_equal(r_err_bad[0], 1)

    var r_err_ok = _check_src_t5(
        """
struct ErrA(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def take_r[f: def() raises ErrA thin -> Int]() -> Int: return 0
def fn_a() raises ErrA -> Int: raise ErrA(1)
def take_u[f: def() raises thin -> Int]() -> Int: return 0
def fn_u() raises -> Int: raise Error("e")
def main():
    _ = take_r[fn_a]()
    _ = take_u[fn_u]()
"""
    )
    assert_equal(r_err_ok[0], 0)

    # Symbolic vs concrete runtime param position
    var r_sym_bad = _check_src_t5(
        """
def take_c[f: def[T: AnyType](Int) thin -> Int]() -> Int: return 0
def sym_fn[T: AnyType](x: T) -> Int: return 0
def main():
    _ = take_c[sym_fn]()
"""
    )
    assert_equal(r_sym_bad[0], 1)

    var r_sym_ok = _check_src_t5(
        """
def take_s[f: def[T: AnyType](T) thin -> Int]() -> Int: return 0
def sym_fn[T: AnyType](x: T) -> Int: return 0
def main():
    _ = take_s[sym_fn]()
"""
    )
    assert_equal(r_sym_ok[0], 0)


def test_t5_w2_c3_arity_defaults_kwonly_variadic_mutref() raises:
    """Verifies T5-C3 (`T4B-R3 #5a..5e`): trailing default arity, keyword-only
    mismatch, leading fixed params before `*args`, and `mut` for `ref[_]`."""
    # Trailing default arg rejected; same-arity default accepted
    var r_def_bad = _check_src_t5(
        """
def take_t[f: def(Int) thin -> Int]() -> Int: return f(1)
def fn_extra_def(x: Int, y: String = "hi") -> Int: return x
def main():
    _ = take_t[fn_extra_def]()
"""
    )
    assert_equal(r_def_bad[0], 1)

    var r_def_ok = _check_src_t5(
        """
def take_t[f: def(Int) thin -> Int]() -> Int: return f(1)
def ok_def(x: Int = 0) -> Int: return x
def main():
    _ = take_t[ok_def]()
"""
    )
    assert_equal(r_def_ok[0], 0)

    # Keyword-only param mismatch
    var r_kw_bad = _check_src_t5(
        """
def take_t[f: def(Int) thin -> Int]() -> Int: return f(1)
def kw_only_fn(*, x: Int = 0) -> Int: return x
def main():
    _ = take_t[kw_only_fn]()
"""
    )
    assert_equal(r_kw_bad[0], 1)

    # Leading fixed params before `*args`
    var r_var_bad = _check_src_t5(
        """
def take_t[f: def(Int) thin -> Int]() -> Int: return f(1)
def bad_var(x: String, *args: Int) -> Int: return 0
def main():
    _ = take_t[bad_var]()
"""
    )
    assert_equal(r_var_bad[0], 1)

    # `mut` passed for `ref[_]` rejected; `imm` accepted
    var r_mut_bad = _check_src_t5(
        """
def take_r[f: def(ref[_] Int) thin -> Int]() -> Int:
    var v = 1
    return f(v)
def takes_mut(mut x: Int) -> Int:
    x += 1
    return x
def main():
    _ = take_r[takes_mut]()
"""
    )
    assert_equal(r_mut_bad[0], 1)

    var r_imm_ok = _check_src_t5(
        """
def take_r[f: def(ref[_] Int) thin -> Int]() -> Int:
    var v = 1
    return f(v)
def takes_imm(x: Int) -> Int: return x
def main():
    _ = take_r[takes_imm]()
"""
    )
    assert_equal(r_imm_ok[0], 0)


def test_t5_w2_c4_rigid_generic_coercion() raises:
    """Verifies T5-C4 #1 (`T4B-R3 #1a..d`, `T1-R2 CF4`, `T3-G2 #3a`): rigid
    generic coercion rejected across `return`, `var`, `Tuple[T]`, `Ts[0]`, and
    wrong `where`; `rebind` and `where T == Int` accepted."""
    var r_ret = _check_src_t5(
        "def bad[T: Copyable](x: T) -> Int:\n    return x\ndef main(): pass\n"
    )
    assert_equal(r_ret[0], 1)

    var r_var = _check_src_t5(
        "def bad[T: Copyable](x: T):\n    var y: Int = x\n    _ = y\ndef"
        " main(): pass\n"
    )
    assert_equal(r_var[0], 1)

    var r_u = _check_src_t5(
        "def bad[T: Copyable, U: Copyable](x: T):\n    var y = x.copy()\n   "
        " var z: U = y.copy()\n    _ = z\ndef main(): pass\n"
    )
    assert_equal(r_u[0], 1)

    var r_tup = _check_src_t5(
        "def bad[T: Copyable](x: Tuple[T]) -> Tuple[Int]:\n    return x\ndef"
        " main(): pass\n"
    )
    assert_equal(r_tup[0], 1)

    var r_wrong_w = _check_src_t5(
        "def bad[T: Copyable](x: T) -> Int where T == String:\n    return"
        " x\ndef main(): pass\n"
    )
    assert_equal(r_wrong_w[0], 1)

    var r_ok = _check_src_t5(
        """
def ok_where[T: Copyable](x: T) -> Int where T == Int:
    return x
def ok_rebind[T: Copyable](x: T) -> Int where T == Int:
    return rebind[Int](x)
def main():
    _ = ok_where(1)
    _ = ok_rebind(2)
"""
    )
    assert_equal(r_ok[0], 0)


def test_t5_w2_c4_trait_member_ctor_and_assoc_proj() raises:
    """Verifies T5-C4 #2/#3/#4 (`T4B-R1 #4/#5/#6`): trait-bounded non-existent
    member, missing `__init__`, and distinct trait associated type projections.
    """
    var r_mem = _check_src_t5(
        """
trait TA:
    def ok(self) -> Int: ...
def bad[T: TA](x: T) -> Int:
    return x.nonexistent()
def main(): pass
"""
    )
    assert_equal(r_mem[0], 1)
    assert_true(_has_code_t5(r_mem[2], "undefined-member"))

    var r_ctor = _check_src_t5(
        """
trait NoInit:
    def f(self) -> Int: ...
def bad[T: NoInit]() -> T:
    return T()
def main(): pass
"""
    )
    assert_equal(r_ctor[0], 1)
    assert_true(_has_code_t5(r_ctor[2], "no-matching-overload"))

    var r_assoc_call = _check_src_t5(
        """
trait HasA:
    comptime Assoc: AnyType
trait HasB:
    comptime Assoc: AnyType
def takes_b[U: HasB](x: U.Assoc): pass
def bad[T: HasA, U: HasB](x: T.Assoc):
    takes_b[U](x)
def main(): pass
"""
    )
    assert_equal(r_assoc_call[0], 1)

    var r_assoc_ret = _check_src_t5(
        """
trait HasA:
    comptime Assoc: AnyType
def bad[T: HasA, U: HasA](x: T.Assoc) -> U.Assoc:
    return x
def main(): pass
"""
    )
    assert_equal(r_assoc_ret[0], 1)

    var r_pos = _check_src_t5(
        """
trait HasDef:
    comptime Assoc: Defaultable & Copyable
def ok_ctor[T: HasDef]() -> T.Assoc:
    return T.Assoc()
def ok_same[T: HasDef](x: T.Assoc) -> T.Assoc:
    return x.copy()
def main(): pass
"""
    )
    assert_equal(r_pos[0], 0)


def test_t5_w2_c4_unsubscriptable_and_typelist_mlir() raises:
    """Verifies T5-C4 #5 (`T4B-R3 #6`) & #6 (`T4A-R3 #7c`): unsubscriptable
    non-type value param in type position and bare `TypeList` vs `.values` in
    `!kgen.struct<:`."""
    var r_unsub = _check_src_t5(
        """
struct Foo[n: Int]:
    pass
def bad[Ts: Foo[1]](x: Ts[0]):
    _ = x
def main(): pass
"""
    )
    assert_equal(r_unsub[0], 1)

    var r_tl_bad = _check_src_t5(
        """
struct BadS:
    comptime TL = TypeList.of[Trait=AnyType, Int]()
    comptime T = __mlir_type[`!kgen.struct<:`, type_of(Self.TL), Self.TL, `>`]
def main(): pass
"""
    )
    assert_equal(r_tl_bad[0], 1)

    var r_tl_ok = _check_src_t5(
        """
struct OkS:
    comptime TL = TypeList.of[Trait=AnyType, Int]()
    comptime T = __mlir_type[`!kgen.struct<:`, type_of(Self.TL.values), Self.TL.values, `>`]
def main(): pass
"""
    )
    assert_equal(r_tl_ok[0], 0)


def test_t5_w2_c4_sizeof_fold_and_uneval_apply() raises:
    """Verifies T5-C4 #7 (`T4B-R1 #1a` + `T3-G2 #7`): concrete `size_of` folding
    and tightening the unevaluated comptime apply wildcard escape."""
    var r_sz_bad = _check_src_t5(
        """
from std.sys import size_of
def f(x: Array[UInt8, 16 - size_of[UInt16]() - size_of[UInt32]()]):
    _ = x
def main():
    var bad: Array[UInt8, 999] = Array[UInt8, 999](fill=0)
    f(bad)
"""
    )
    assert_equal(r_sz_bad[0], 1)

    var r_sz_ok = _check_src_t5(
        """
from std.sys import size_of
def f(x: Array[UInt8, 16 - size_of[UInt16]() - size_of[UInt32]()]):
    _ = x
def main():
    var ok: Array[UInt8, 10] = Array[UInt8, 10](fill=0)
    f(ok)
"""
    )
    assert_equal(r_sz_ok[0], 0)

    var r_bump = _check_src_t5(
        """
struct Vec[N: Int](Copyable):
    def __init__(out self): pass
def bump(n: Int) -> Int: return n + 1
def take4(v: Vec[4]): _ = v
def bad[N: Int](v: Vec[bump(N)]):
    take4(v)
def main(): pass
"""
    )
    assert_equal(r_bump[0], 1)


def test_t5_w2_c4_misc_phase3_parity() raises:
    """Verifies T5-C4 #8..#12 (`T2-R1 #4`, `T2-R2 #4`, `T2-R3 #2`, `T2-R3 #1b`,
    `T3-G2 #2`)."""
    # T2-R1 #4: concrete-only ternary tuple element not widened to Float64
    var r_tern_bad = _check_src_t5(
        """
def bad(c: Bool):
    var xs: List[Tuple[Int, Float64]] = [(1, 2 if c else 3)]
    _ = xs
def main(): pass
"""
    )
    assert_equal(r_tern_bad[0], 1)

    var r_tern_ok = _check_src_t5(
        """
def ok(c: Bool):
    var xs: List[Tuple[Int, Optional[Int]]] = [(1, 1 if c else None)]
    _ = xs
def main(): pass
"""
    )
    assert_equal(r_tern_ok[0], 0)

    # T2-R2 #4: runtime block import rejected; comptime if import accepted
    var r_imp_bad = _check_src_t5(
        """
if True:
    import std.math
def main(): pass
"""
    )
    assert_equal(r_imp_bad[0], 1)
    assert_true(_has_code_t5(r_imp_bad[2], "invalid-import-placement"))

    var r_imp_ok = _check_src_t5(
        """
comptime if True:
    import std.math
def main(): pass
"""
    )
    assert_equal(r_imp_ok[0], 0)

    # T2-R3 #2: nested alias with helper guiding `.float32`
    var r_alias_ok = _check_src_t5(
        """
struct Box[dt: DType]:
    def __init__(out self): pass
comptime GenAlias[dt: DType] = Box[dt]
def pick_dt(d: DType) -> DType: return d
def ok() -> Box[DType.float32]:
    return GenAlias[pick_dt(.float32)]()
def main():
    _ = ok()
"""
    )
    assert_equal(r_alias_ok[0], 0)

    var r_alias_bad = _check_src_t5(
        """
struct Box[dt: DType]:
    def __init__(out self): pass
comptime GenAlias[dt: DType] = Box[dt]
def pick_dt(d: DType) -> DType: return d
def bad() -> Box[DType.int32]:
    return GenAlias[pick_dt(.float32)]()
def main():
    _ = bad()
"""
    )
    assert_equal(r_alias_bad[0], 1)

    # T3-G2 #2: unique overload disambiguation for `FnWrap[ov]()`
    var r_ov_ok = _check_src_t5(
        """
struct FnWrap[f: def(Int) thin -> Int]:
    def __init__(out self): pass
def ov(x: Int) -> Int: return x
def ov(x: String) -> String: return x
def main():
    var w = FnWrap[ov]()
    _ = w
"""
    )
    assert_equal(r_ov_ok[0], 0)


def test_t5_w2_p1_2_nested_tuple_destructure() raises:
    """Verifies P1-2: recursive nested tuple destructuring & assignment."""
    var r_ok = _check_src_t5(
        """
def main():
    var (a, (b, c)) = (1, (2, "hi"))
    _ = a
    _ = b
    _ = c
    var x: Int = 0
    var y: Int = 0
    var z: String = ""
    (x, (y, z)) = (1, (2, String("hi")))
    _ = x
    _ = y
    _ = z
"""
    )
    assert_equal(r_ok[0], 0)

    var r_bad = _check_src_t5(
        """
def main():
    var (a, (b, c)) = (1, (2, 3, 4))
    _ = a
    _ = b
    _ = c
"""
    )
    assert_equal(r_bad[0], 1)


def test_t5_w2_p1_5_array_literal_length() raises:
    """Verifies P1-5: `std.collections.Array[T, N]` list-literal length check.
    """
    var r_short = _check_src_t5(
        "def main():\n    var a: Array[Int, 3] = [1, 2]\n    _ = a\n"
    )
    assert_equal(r_short[0], 1)

    var r_long = _check_src_t5(
        "def main():\n    var b: Array[Int, 2] = [1, 2, 3]\n    _ = b\n"
    )
    assert_equal(r_long[0], 1)

    var r_assign = _check_src_t5(
        "def main():\n    var c: Array[Int, 3] = [1, 2, 3]\n    c = [9, 9]\n   "
        " _ = c\n"
    )
    assert_equal(r_assign[0], 1)

    var r_ok = _check_src_t5(
        "def main():\n    var ok: Array[Int, 3] = [1, 2, 3]\n    ok = [4, 5,"
        " 6]\n    _ = ok\n"
    )
    assert_equal(r_ok[0], 0)


def test_t5_w2_p1_6_and_p1_7_ambig_merge_and_raises() raises:
    """Verifies P1-6 (`IntLiteral` + `FloatLiteral` merge) & P1-7 (typed
    `raises ErrA` propagated in `raises ErrB`)."""
    var r_list = _check_src_t5(
        "def main():\n    var xs = [1, 2.5]\n    _ = xs\n"
    )
    assert_equal(r_list[0], 1)

    var r_tern = _check_src_t5(
        "def f(c: Bool):\n    var x = 1 if c else 2.5\n    _ = x\ndef main():"
        " pass\n"
    )
    assert_equal(r_tern[0], 1)

    var r_guided = _check_src_t5(
        """
def f(c: Bool):
    var xs: List[Float64] = [1, 2.5]
    var x: Float64 = 1 if c else 2.5
    _ = xs
    _ = x
def main(): pass
"""
    )
    assert_equal(r_guided[0], 0)

    var r_err_ab = _check_src_t5(
        """
struct ErrA(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
struct ErrB(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def f() raises ErrA -> Int: raise ErrA(1)
def g() raises ErrB -> Int: return f()
def main(): pass
"""
    )
    assert_equal(r_err_ab[0], 1)
    assert_true(_has_code_t5(r_err_ab[2], "incompatible-error-type"))

    var r_err_nw = _check_src_t5(
        """
struct ErrA(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def f() raises ErrA -> Int: raise ErrA(1)
def g() raises -> Int: return f()
def main(): pass
"""
    )
    assert_equal(r_err_nw[0], 1)
    assert_true(_has_code_t5(r_err_nw[2], "incompatible-error-type"))

    var r_err_ok = _check_src_t5(
        """
struct ErrA(ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def f() raises ErrA -> Int: raise ErrA(1)
def g() raises ErrA -> Int: return f()
def main(): pass
"""
    )
    assert_equal(r_err_ok[0], 0)


def test_t5_w2_p1_10_eager_extension_validation() raises:
    """Verifies P1-10: eager `__extension` validation (reject comptime aliases,
    MOCO-522 orphans, and missing trait requirements even when unused)."""
    var r_alias = _check_src_t5(
        """
struct RealS:
    var x: Int
comptime AliasS = RealS
__extension AliasS:
    def f(self): pass
def main(): pass
"""
    )
    assert_equal(r_alias[0], 1)

    var r_int = _check_src_t5(
        "__extension Int(Hashable):\n    pass\ndef main(): pass\n"
    )
    assert_equal(r_int[0], 1)

    var r_orphan = _check_src_t5(
        "__extension Bool(Sized):\n    def __len__(self) -> Int: return 1\ndef"
        " main(): pass\n"
    )
    assert_equal(r_orphan[0], 1)

    var r_missing = _check_src_t5(
        """
struct LocalS:
    var x: Int
__extension LocalS(Sized):
    pass
def main(): pass
"""
    )
    assert_equal(r_missing[0], 1)

    var r_ok = _check_src_t5(
        """
struct LocalS:
    var x: Int
__extension LocalS(Sized):
    def __len__(self) -> Int: return 1
def main(): pass
"""
    )
    assert_equal(r_ok[0], 0)


def test_t5_w3_part_a_origin_param_and_anyorigin_conversions() raises:
    """Verifies T4A-R3 #2, #3a/3b/3c, and R3-FIX-6: parametric Pointer/Span
    origin mismatch rejection and exact Span/MutSpan/Pointer AnyOrigin
    conversion lattice."""
    # T4A-R3 #2: Pointer & Span distinct parametric origin mismatch
    var r_ptr_bad = _check_src_t5(
        """
from std.memory import Pointer
def take[o1: ImmOrigin](p: Pointer[UInt8, o1]): pass
def bad[o1: ImmOrigin, o2: ImmOrigin](p: Pointer[UInt8, o2]):
    take[o1](p)
"""
    )
    assert_equal(r_ptr_bad[0], 1)

    var r_span_bad = _check_src_t5(
        """
from std.collections import Span
def take[o1: ImmOrigin](s: Span[UInt8, o1]): pass
def bad[o1: ImmOrigin, o2: ImmOrigin](s: Span[UInt8, o2]):
    take[o1](s)
"""
    )
    assert_equal(r_span_bad[0], 1)

    var r_ptr_ok = _check_src_t5(
        """
from std.memory import Pointer
def take[o1: ImmOrigin](p: Pointer[UInt8, o1]): pass
def ok[o1: ImmOrigin](p: Pointer[UInt8, o1]):
    take[o1](p)
"""
    )
    assert_equal(r_ptr_ok[0], 0)

    # T4A-R3 #3a: MutSpan[o1] -> Span[ImmutAnyOrigin] (two-step mut->imm + widen) rejected
    var r_mutspan_immany = _check_src_t5(
        """
from std.collections import Span, MutSpan
def take_immut(s: Span[UInt8, ImmutAnyOrigin]): pass
def bad[o1: MutOrigin](m: MutSpan[UInt8, o1]):
    take_immut(m)
"""
    )
    assert_equal(r_mutspan_immany[0], 1)

    var r_span_mut_immany = _check_src_t5(
        """
from std.collections import Span
def take_immut(s: Span[mut=False, UInt8, ImmutAnyOrigin]): pass
def bad[o1: MutOrigin](m: Span[mut=True, UInt8, o1]):
    take_immut(m)
"""
    )
    assert_equal(r_span_mut_immany[0], 1)

    var r_mutptr_immany = _check_src_t5(
        """
from std.memory import Pointer, MutPointer
def take_immut(p: Pointer[UInt8, ImmutAnyOrigin]): pass
def bad[o1: MutOrigin](p: MutPointer[UInt8, o1]):
    take_immut(p)
"""
    )
    assert_equal(r_mutptr_immany[0], 1)

    var r_mutuntr_immany = _check_src_t5(
        """
from std.collections import Span, MutSpan
def take_immut(s: Span[UInt8, ImmutAnyOrigin]): pass
def bad(m: MutSpan[UInt8, MutUntrackedOrigin]):
    take_immut(m)
"""
    )
    assert_equal(r_mutuntr_immany[0], 1)

    # R3-FIX-6 preserved: Span[_] and MutSpan[_] -> Span[ImmutAnyOrigin] rejected
    var r_wild_immany = _check_src_t5(
        """
from std.collections import Span
def take_immut(s: Span[UInt8, ImmutAnyOrigin]): pass
def bad(s: Span[UInt8, _]):
    take_immut(s)
"""
    )
    assert_equal(r_wild_immany[0], 1)

    var r_mutwild_immany = _check_src_t5(
        """
from std.collections import Span, MutSpan
def take_immut(s: Span[UInt8, ImmutAnyOrigin]): pass
def bad(m: MutSpan[UInt8, _]):
    take_immut(m)
"""
    )
    assert_equal(r_mutwild_immany[0], 1)

    # T4A-R3 #3b/3c positive single-step conversions
    var r_pos_matrix = _check_src_t5(
        """
from std.collections import Span, MutSpan
def take_immut_any(s: Span[UInt8, ImmutAnyOrigin]): pass
def take_mut_any(s: MutSpan[UInt8, MutAnyOrigin]): pass
def take_imm_same[o1: MutOrigin](s: Span[UInt8, o1]): pass
def take_imm_static(s: Span[UInt8, ImmStaticOrigin]): pass
def ok_imm[o1: ImmOrigin](s: Span[UInt8, o1]):
    take_immut_any(s)
def ok_mut_to_imm_same[o1: MutOrigin](m: MutSpan[UInt8, o1]):
    take_imm_same[o1](m)
def ok_mut_to_mutany[o1: MutOrigin](m: MutSpan[UInt8, o1]):
    take_mut_any(m)
def ok_mutwild_to_mutany(m: MutSpan[UInt8, _]):
    take_mut_any(m)
def ok_mutany_to_immany(m: MutSpan[UInt8, MutAnyOrigin]):
    take_immut_any(m)
def ok_untr_to_static(s: Span[UInt8, ImmUntrackedOrigin]):
    take_imm_static(s)
"""
    )
    assert_equal(r_pos_matrix[0], 0)


def test_t5_w3_part_a_ref_mut_anyorigin_and_p1_3_local_rvalue_ref() raises:
    """Verifies T4B-R1 #2a/2b/2c (immutable borrow/ImmOrigin returned as
    ref[MutAnyOrigin]/MutUntrackedOrigin) and P1-3 (stack local as parametric
    ref[o] and rvalue temporary returned as ref)."""
    var r_imm_param = _check_src_t5(
        """
def bad(x: Int) -> ref[MutAnyOrigin] Int:
    return x
"""
    )
    assert_equal(r_imm_param[0], 1)
    assert_true(_has_code_t5(r_imm_param[2], "E-ORIGIN-MUTABILITY"))

    var r_imm_orig = _check_src_t5(
        """
def bad[o: ImmOrigin](ref[o] x: Int) -> ref[MutAnyOrigin] Int:
    return x
"""
    )
    assert_equal(r_imm_orig[0], 1)
    assert_true(_has_code_t5(r_imm_orig[2], "E-ORIGIN-MUTABILITY"))

    var r_imm_self = _check_src_t5(
        """
struct Box:
    var x: Int
    def bad(self) -> ref[MutUntrackedOrigin] Int:
        return self.x
"""
    )
    assert_equal(r_imm_self[0], 1)
    assert_true(_has_code_t5(r_imm_self[2], "E-ORIGIN-MUTABILITY"))

    var r_mut_self_ok = _check_src_t5(
        """
struct Box:
    var x: Int
    def ok(mut self) -> ref[MutAnyOrigin] Int:
        return self.x
"""
    )
    assert_equal(r_mut_self_ok[0], 0)

    # P1-3: stack local as parametric ref[o] & rvalue temporary as any ref[...]
    var r_local_param = _check_src_t5(
        """
def bad[o: MutOrigin]() -> ref[o] Int:
    var x = 42
    return x
"""
    )
    assert_equal(r_local_param[0], 1)

    var r_rval_imm = _check_src_t5(
        """
def bad() -> ref[ImmutAnyOrigin] Int:
    return 1 + 2
"""
    )
    assert_equal(r_rval_imm[0], 1)

    var r_rval_mut = _check_src_t5(
        """
def bad() -> ref[MutAnyOrigin] Int:
    return 1 + 2
"""
    )
    assert_equal(r_rval_mut[0], 1)

    var r_local_mutany_ok = _check_src_t5(
        """
def ok() -> ref[MutAnyOrigin] Int:
    var x = 42
    return x
"""
    )
    assert_equal(r_local_mutany_ok[0], 0)


def test_t5_w3_part_a_wildcard_skolemization_and_origin_attr() raises:
    """Verifies T4A-R3 #7b (distinct existential origins per wildcard `_`),
    explicit `a.origin` matching skolemized wildcard, `MutPointer[T, _]`
    preserving `mut=True`, and `Pointer(to=ctx[].chain)` deref origin."""
    var r_distinct_bad = _check_src_t5(
        """
from std.collections import Span
struct _Pair[o: ImmOrigin]:
    var a: Span[UInt8, Self.o]
    var b: Span[UInt8, Self.o]
    def __init__(out self, a: Span[UInt8, Self.o], b: Span[UInt8, Self.o]):
        self.a = a
        self.b = b
def bad(a: Span[UInt8, _], b: Span[UInt8, _]):
    _ = _Pair(a, b)
"""
    )
    assert_equal(r_distinct_bad[0], 1)

    var r_same_ok = _check_src_t5(
        """
from std.collections import Span
struct _Pair[o: ImmOrigin]:
    var a: Span[UInt8, Self.o]
    var b: Span[UInt8, Self.o]
    def __init__(out self, a: Span[UInt8, Self.o], b: Span[UInt8, Self.o]):
        self.a = a
        self.b = b
def ok(a: Span[UInt8, _]):
    _ = _Pair(a, a)
"""
    )
    assert_equal(r_same_ok[0], 0)

    var r_attr_origin_ok = _check_src_t5(
        """
from std.collections import Span
def pair[o: ImmOrigin](a: Span[UInt8, o]): pass
def ok(a: Span[mut=False, UInt8, _]):
    pair[a.origin](a)
"""
    )
    assert_equal(r_attr_origin_ok[0], 0)

    var r_mutptr_wild_ok = _check_src_t5(
        """
from std.memory import MutPointer
def take_mut[T: AnyType, o: MutOrigin, //](p: MutPointer[T, o]): pass
def ok[T: AnyType](p: MutPointer[T, _]):
    take_mut(p)
"""
    )
    assert_equal(r_mutptr_wild_ok[0], 0)

    var r_deref_field_origin_ok = _check_src_t5(
        """
from std.memory import Pointer, MutPointer
struct Chain:
    var x: Int
struct Ctx:
    var chain: Chain
def get_chain(ctx: MutPointer[Ctx, _]) -> Pointer[Chain, origin_of(ctx[].chain)]:
    return Pointer(to=ctx[].chain)
"""
    )
    assert_equal(r_deref_field_origin_ok[0], 0)


def test_t5_w3_part_b_nested_and_specialized_copy_synthesis() raises:
    """Verifies T4B-R3 #3a/3b (2-level nested Tuple/Optional/List conditional
    Copyable synthesis) and T4B-R3 #4a/4b (specialized generic copy ctor &
    raising copy ctor rejection)."""
    var r_tup_bad = _check_src_t5(
        """
struct Outer[T: Copyable & Deinitable, U: Movable & Deinitable](Copyable):
    var t: Tuple[Self.T, Tuple[Int, Self.U]]
    def __init__(out self, var t: Tuple[Self.T, Tuple[Int, Self.U]]):
        self.t = t^
"""
    )
    assert_equal(r_tup_bad[0], 1)

    var r_tup_ok = _check_src_t5(
        """
struct Outer[T: Copyable & Deinitable, U: Copyable & Deinitable](Copyable):
    var t: Tuple[Self.T, Tuple[Int, Self.U]]
    def __init__(out self, var t: Tuple[Self.T, Tuple[Int, Self.U]]):
        self.t = t^
"""
    )
    assert_equal(r_tup_ok[0], 0)

    var r_opt_bad = _check_src_t5(
        """
struct Outer[U: Movable & Deinitable](Copyable):
    var o: Optional[Optional[Self.U]]
    def __init__(out self): self.o = None
"""
    )
    assert_equal(r_opt_bad[0], 1)

    var r_opt_ok = _check_src_t5(
        """
struct Outer[U: Copyable & Deinitable](Copyable):
    var o: Optional[Optional[Self.U]]
    def __init__(out self): self.o = None
"""
    )
    assert_equal(r_opt_ok[0], 0)

    var r_list_opt_bad = _check_src_t5(
        """
struct Outer[U: Movable & Deinitable](Copyable):
    var o: List[Optional[Self.U]]
    def __init__(out self): self.o = List[Optional[Self.U]]()
"""
    )
    assert_equal(r_list_opt_bad[0], 1)

    # T4B-R3 #4a/4b: explicit copy ctor specialization & raises
    var r_copy_spec_bad = _check_src_t5(
        """
struct BadGenCopy[T: Copyable & Deinitable](Copyable):
    var x: Self.T
    def __init__(out self, var x: Self.T): self.x = x^
    def __init__(out self, *, copy: BadGenCopy[Int]):
        self.x = copy.x.copy()
"""
    )
    assert_equal(r_copy_spec_bad[0], 1)

    var r_copy_spec_ok = _check_src_t5(
        """
struct GoodGenCopy[T: Copyable & Deinitable](Copyable):
    var x: Self.T
    def __init__(out self, var x: Self.T): self.x = x^
    def __init__(out self, *, copy: GoodGenCopy[Self.T]):
        self.x = copy.x.copy()
"""
    )
    assert_equal(r_copy_spec_ok[0], 0)

    var r_copy_raises_bad = _check_src_t5(
        """
struct BadRaiseCopy(Copyable):
    var x: Int
    def __init__(out self, *, copy: Self) raises:
        self.x = copy.x
"""
    )
    assert_equal(r_copy_raises_bad[0], 1)

    var r_copy_raises_never_bad = _check_src_t5(
        """
struct BadRaiseNeverCopy(Copyable):
    var x: Int
    def __init__(out self, *, copy: Self) raises Never:
        self.x = copy.x
"""
    )
    assert_equal(r_copy_raises_never_bad[0], 1)


def test_t5_w3_part_b_closure_comp_typelist_and_trait_methods() raises:
    """Verifies T4B-R1 #8 (inherited closure trait composition), T4B-R2 #6a/6b
    (`where conforms_to(Ts[0], TraitB)` on Tuple[*Ts] & Ts[0]), T2-R3 #3a
    (sibling abstract trait method dedup), and T2-R3 #3b (`where` method merge).
    """
    var r_cl_bad = _check_src_t5(
        """
trait C1(def() -> None): pass
trait C2(def(Int) -> Int): pass
def bad[F: C1 & C2](f: F): pass
"""
    )
    assert_equal(r_cl_bad[0], 1)

    var r_cl_same_ok = _check_src_t5(
        """
trait C1(def() -> None): pass
trait C2(def() -> None): pass
def ok[F: C1 & C2](f: F): pass
"""
    )
    assert_equal(r_cl_same_ok[0], 0)

    var r_ts0_tuple_ok = _check_src_t5(
        """
trait TraitB:
    def b(self) -> Int: ...
def takes_b[T: TraitB](x: T) -> Int:
    return x.b()
def ok[*Ts: Movable](t: Tuple[*Ts]) -> Int where Ts.length > 0 and conforms_to(Ts[0], TraitB):
    return takes_b(t[0])
"""
    )
    assert_equal(r_ts0_tuple_ok[0], 0)

    var r_ts0_param_ok = _check_src_t5(
        """
trait TraitB:
    def b(self) -> Int: ...
def takes_b[T: TraitB](x: T) -> Int:
    return x.b()
def ok[*Ts: Movable](x: Ts[0]) -> Int where Ts.length > 0 and conforms_to(Ts[0], TraitB):
    return takes_b(x)
"""
    )
    assert_equal(r_ts0_param_ok[0], 0)

    var r_sibling_abs_ok = _check_src_t5(
        """
trait Abs1:
    def baz(self) -> Int: ...
trait Abs2:
    def baz(self) -> Int: ...
def ok[U: Abs1 & Abs2](x: U) -> Int:
    return x.baz()
"""
    )
    assert_equal(r_sibling_abs_ok[0], 0)

    var r_where_merge_ok = _check_src_t5(
        """
trait Base:
    def f(self, x: Int) -> Int: ...
trait Extra:
    def f(self, s: String) -> Int: ...
def ok[U: Base](x: U) -> Int where conforms_to(U, Extra):
    return x.f(1) + x.f("hi")
"""
    )
    assert_equal(r_where_merge_ok[0], 0)


def test_t5_w3_part_b_p1_8_movable_and_p1_9_recursive_structs() raises:
    """Verifies P1-8 (`Movable` struct containing `not Movable` field rejected
    unless explicit `deinit move: Self` ctor exists) and T4B-R1 #10 / P1-9
    (generic, direct, mutual, and Optional value-field recursion cycles)."""
    var r_immov_bad = _check_src_t5(
        """
struct Immov(not Movable):
    var x: Int
    def __init__(out self): self.x = 0
struct Bad(Movable):
    var f: Immov
    def __init__(out self): self.f = Immov()
"""
    )
    assert_equal(r_immov_bad[0], 1)

    var r_immov_take_bad = _check_src_t5(
        """
struct Immov(not Movable):
    var x: Int
    def __init__(out self): self.x = 0
struct BadTake(Movable):
    var f: Immov
    def __init__(out self): self.f = Immov()
    def __init__(out self, *, deinit take: Self):
        self.f = Immov()
"""
    )
    assert_equal(r_immov_take_bad[0], 1)

    var r_immov_move_ok = _check_src_t5(
        """
struct Immov(not Movable):
    var x: Int
    def __init__(out self): self.x = 0
struct Good(Movable):
    var f: Immov
    def __init__(out self): self.f = Immov()
    def __init__(out self, *, deinit move: Self):
        self.f = Immov()
"""
    )
    assert_equal(r_immov_move_ok[0], 0)

    var r_rec_gen = _check_src_t5(
        """
struct Rec[T: AnyType]:
    var next: Rec[Rec[Self.T]]
"""
    )
    assert_equal(r_rec_gen[0], 1)
    assert_true(_has_code_t5(r_rec_gen[2], "recursive-decl-cycle"))

    var r_rec_dir = _check_src_t5(
        """
struct Node:
    var x: Int
    var next: Node
"""
    )
    assert_equal(r_rec_dir[0], 1)
    assert_true(_has_code_t5(r_rec_dir[2], "recursive-decl-cycle"))

    var r_rec_mut = _check_src_t5(
        """
struct A:
    var b: B
struct B:
    var a: A
"""
    )
    assert_equal(r_rec_mut[0], 1)
    assert_true(_has_code_t5(r_rec_mut[2], "recursive-decl-cycle"))

    var r_rec_opt = _check_src_t5(
        """
struct OptNode:
    var next: Optional[OptNode]
"""
    )
    assert_equal(r_rec_opt[0], 1)
    assert_true(_has_code_t5(r_rec_opt[2], "recursive-decl-cycle"))

    var r_rec_list_ok = _check_src_t5(
        """
struct Tree(Movable):
    var kids: List[Tree]
    def __init__(out self): self.kids = List[Tree]()
    def __del__(deinit self): pass
"""
    )
    assert_equal(r_rec_list_ok[0], 0)


def test_t5_w3_part_c_p1_1_transfer_from_immutable_bindings() raises:
    """Verifies P1-1: transfer operator `^` rejected out of immutable params,
    `ImmOrigin` refs, immutable struct fields, and immutable linear params,
    while allowed for `TrivialRegisterPassable` and mutable/owned bindings."""
    var r_imm = _check_src_t5(
        """
struct MO(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def take(var a: MO): _ = a^
def bad(a: MO): take(a^)
"""
    )
    assert_equal(r_imm[0], 1)

    var r_ref = _check_src_t5(
        """
struct MO(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def take(var a: MO): _ = a^
def bad[o: ImmOrigin](ref[o] a: MO): take(a^)
"""
    )
    assert_equal(r_ref[0], 1)

    var r_field = _check_src_t5(
        """
struct MO(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
struct Wrap(Movable):
    var m: MO
    def __init__(out self, var m: MO): self.m = m^
def take(var a: MO): _ = a^
def bad(w: Wrap): take(w.m^)
"""
    )
    assert_equal(r_field[0], 1)

    var r_lin = _check_src_t5(
        """
struct Lin(Movable, not Deinitable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
    def close(deinit self): pass
def bad(a: Lin): a^.close()
"""
    )
    assert_equal(r_lin[0], 1)

    var r_trp_ok = _check_src_t5(
        """
struct RP(TrivialRegisterPassable):
    var x: Int
def take(var a: RP): _ = a^
def ok(a: RP): take(a^)
"""
    )
    assert_equal(r_trp_ok[0], 0)

    var r_var_ok = _check_src_t5(
        """
struct MO(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def take(var a: MO): _ = a^
def ok(var a: MO): take(a^)
"""
    )
    assert_equal(r_var_ok[0], 0)


def test_t5_w3_part_c_closure_deinit_and_deinitable_fields() raises:
    """Verifies T4B-R2 #4a/4b (closure traits implicitly Deinitable) and
    T4B-R1 #7 + generic addendum (non-Deinitable concrete & generic fields in
    Deinitable structs rejected unless opting out via `not Deinitable`)."""
    var r_cl_bare_ok = _check_src_t5(
        """
def ok[F: def() -> None](var f: F):
    f()
"""
    )
    assert_equal(r_cl_bare_ok[0], 0)

    var r_cl_copy_ok = _check_src_t5(
        """
def ok[F: Copyable & def() -> None](var f: F):
    f()
"""
    )
    assert_equal(r_cl_copy_ok[0], 0)

    var r_cl_sub_ok = _check_src_t5(
        """
trait MyFn(def() -> None): pass
def ok[F: MyFn](var f: F):
    f()
"""
    )
    assert_equal(r_cl_sub_ok[0], 0)

    var r_lin_field_bad = _check_src_t5(
        """
struct Lin(Movable, not Deinitable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
    def close(deinit self): pass
struct BadWrap(Movable):
    var inner: Lin
    def __init__(out self, var l: Lin): self.inner = l^
"""
    )
    assert_equal(r_lin_field_bad[0], 1)

    var r_gen_field_bad = _check_src_t5(
        """
struct BadGenWrap[T: Movable](Movable, Deinitable):
    var inner: Self.T
    def __init__(out self, var x: Self.T): self.inner = x^
"""
    )
    assert_equal(r_gen_field_bad[0], 1)

    var r_lin_optout_ok = _check_src_t5(
        """
struct Lin(Movable, not Deinitable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
    def close(deinit self): pass
struct GoodWrap(Movable, not Deinitable):
    var inner: Lin
    def __init__(out self, var l: Lin): self.inner = l^
    def close(deinit self): self.inner^.close()
"""
    )
    assert_equal(r_lin_optout_ok[0], 0)


def test_t5_w3_part_c_linear_abandon_and_match_ref() raises:
    """Verifies T4B-R3 #2a/2b (`Ts[0]` copy & `Self.Elem` var/discard
    abandonment) and M5c F4_36/F4_38 (`match s.x` / `match CM.x` `case ref y`).
    """
    var r_ts0_bad = _check_src_t5(
        """
def bad[*Ts: Copyable](x: Ts[0]) where Ts.length > 0:
    var y = x.copy()
"""
    )
    assert_equal(r_ts0_bad[0], 1)
    assert_true(_has_code_t5(r_ts0_bad[2], "E-LINEAR-ABANDONED"))

    var r_ts0_ok = _check_src_t5(
        """
def ok[*Ts: Copyable](x: Ts[0]) where Ts.length > 0 and conforms_to(Ts[0], Deinitable):
    var y = x.copy()
"""
    )
    assert_equal(r_ts0_ok[0], 0)

    var r_elem_var_bad = _check_src_t5(
        """
trait HasElem:
    comptime Elem: Movable
    def make(self) -> Self.Elem: ...
def bad[T: HasElem](x: T):
    var e = x.make()
"""
    )
    assert_equal(r_elem_var_bad[0], 1)
    assert_true(_has_code_t5(r_elem_var_bad[2], "E-LINEAR-ABANDONED"))

    var r_elem_disc_bad = _check_src_t5(
        """
trait HasElem:
    comptime Elem: Movable
    def make(self) -> Self.Elem: ...
def bad[T: HasElem](x: T):
    _ = x.make()
"""
    )
    assert_equal(r_elem_disc_bad[0], 1)
    assert_true(_has_code_t5(r_elem_disc_bad[2], "E-LINEAR-ABANDONED"))

    var r_elem_ok = _check_src_t5(
        """
trait HasElem:
    comptime Elem: Movable & Deinitable
    def make(self) -> Self.Elem: ...
def ok[T: HasElem](x: T):
    var e = x.make()
    _ = x.make()
"""
    )
    assert_equal(r_elem_ok[0], 0)

    # M5c F4_36 / F4_38
    var r_match_rp_param = _check_src_t5(
        """
struct S(TrivialRegisterPassable):
    var x: Int
def bad(s: S) -> Int:
    match s.x:
        case ref y:
            return y
"""
    )
    assert_equal(r_match_rp_param[0], 1)
    assert_true(_has_code_t5(r_match_rp_param[2], "ref-pattern-rp-rvalue"))

    var r_match_rp_ct = _check_src_t5(
        """
struct S(TrivialRegisterPassable):
    var x: Int
comptime CM = S(x=42)
def bad() -> Int:
    match CM.x:
        case ref y:
            return y
"""
    )
    assert_equal(r_match_rp_ct[0], 1)
    assert_true(_has_code_t5(r_match_rp_ct[2], "ref-pattern-rp-rvalue"))

    var r_match_ok = _check_src_t5(
        """
struct S(TrivialRegisterPassable):
    var x: Int
struct M(Movable):
    var x: Int
def ok_var(var s: S) -> Int:
    match s.x:
        case ref y:
            return y
def ok_non_rp(s: M) -> Int:
    match s.x:
        case ref y:
            return y
"""
    )
    assert_equal(r_match_ok[0], 0)


def test_t5_r2_aud_std_gating_v1_v2_v3_v4() raises:
    """Verifies R2 AUD-T5-V1..V4 and AUD-T5-A2: strict import-unwrapped
    `is_std_package_decl*` gating on `next_power_of_two`, `rebind`/`unsafe_cast`,
    `Deinitable`, `AnyType`, and `TypeList.of`.
    """
    # AUD-T5-V1: user-shadowed `next_power_of_two` must NOT fold as std
    var r_np_shadow = _check_src_t5(
        """
def next_power_of_two(x: Int) -> Int:
    return 999
struct S[N: Int](Copyable):
    def __init__(out self): pass
def f(x: S[next_power_of_two(3)]) -> S[4]:
    return x.copy()
"""
    )
    assert_equal(r_np_shadow[0], 1)

    # AUD-T5-V1: unimported `next_power_of_two` must reject
    var r_np_unimp = _check_src_t5(
        """
struct S[N: Int](Copyable):
    def __init__(out self): pass
def f(x: S[next_power_of_two(3)]):
    _ = x
"""
    )
    assert_equal(r_np_unimp[0], 1)

    # AUD-T5-V1: imported `std.bit.next_power_of_two` (direct & aliased) folds cleanly
    var r_np_std = _check_src_t5(
        """
from std.bit import next_power_of_two
struct S[N: Int](Copyable):
    def __init__(out self): pass
def f(x: S[next_power_of_two(3)]) -> S[4]:
    return x.copy()
"""
    )
    assert_equal(r_np_std[0], 0)

    # AUD-T5-V2: user-defined `unsafe_cast` / `rebind` must NOT bypass ref-return check
    var r_uc_bad = _check_src_t5(
        """
def unsafe_cast() -> Int:
    return 1
def bad() -> ref[MutAnyOrigin] Int:
    return unsafe_cast()
"""
    )
    assert_equal(r_uc_bad[0], 1)
    assert_true(_has_code_t5(r_uc_bad[2], "E-ORIGIN-MUTABILITY"))

    var r_rb_bad = _check_src_t5(
        """
def rebind(x: Int) -> Int:
    return x
def bad() -> ref[MutAnyOrigin] Int:
    return rebind(1)
"""
    )
    assert_equal(r_rb_bad[0], 1)
    assert_true(_has_code_t5(r_rb_bad[2], "E-ORIGIN-MUTABILITY"))

    # AUD-T5-V3: aliased std `Deinitable` rejects non-Deinitable field
    var r_d_alias = _check_src_t5(
        """
comptime MyD = Deinitable
struct S[T: AnyType](MyD):
    var x: Self.T
"""
    )
    assert_equal(r_d_alias[0], 1)

    var r_d_imp_alias = _check_src_t5(
        """
from std.traits.deinitable import Deinitable as MyD2
struct S[T: AnyType](MyD2):
    var x: Self.T
"""
    )
    assert_equal(r_d_imp_alias[0], 1)

    # AUD-T5-V3: user-shadowed `trait Deinitable` is NOT std `Deinitable`
    var r_d_shadow = _check_src_t5(
        """
trait Deinitable:
    pass
struct S[T: AnyType](Deinitable):
    var x: Self.T
"""
    )
    assert_equal(r_d_shadow[0], 0)

    # AUD-T5-V4 + AUD-T5-A2: user `FakeList.of[Int]()` in `where` stays inconclusive
    var r_fl_bad = _check_src_t5(
        """
struct FakeList:
    @staticmethod
    def of[T: AnyType]() -> Bool: return True
def f() where FakeList.of[Int](): pass
def main(): f()
"""
    )
    assert_equal(r_fl_bad[0], 1)
    assert_true(_has_code_t5(r_fl_bad[2], "where-inconclusive"))


def test_t5_r2_rev_b2_generic_raises_prop() raises:
    """Verifies R2 REV-T5-B2: generic error type propagation rejects concrete
    parameter mismatches (`GE[1]` vs `GE[2]`) unless `@implicit __init__` converts.
    """
    var r_bad = _check_src_t5(
        """
struct GE[N: Int](ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def f() raises GE[1] -> Int:
    raise GE[1](1)
def g() raises GE[2] -> Int:
    return f()
"""
    )
    assert_equal(r_bad[0], 1)
    assert_true(_has_code_t5(r_bad[2], "incompatible-error-type"))

    var r_ok_same = _check_src_t5(
        """
struct GE[N: Int](ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def f() raises GE[1] -> Int:
    raise GE[1](1)
def g() raises GE[1] -> Int:
    return f()
"""
    )
    assert_equal(r_ok_same[0], 0)

    var r_ok_imp = _check_src_t5(
        """
struct GE[N: Int](ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
    @implicit
    def __init__[M: Int](out self, other: GE[M]): self.x = other.x
def f() raises GE[1] -> Int:
    raise GE[1](1)
def g() raises GE[2] -> Int:
    return f()
"""
    )
    assert_equal(r_ok_imp[0], 0)


def test_t5_r2_gap1_gap2_gap3_fps_closed() raises:
    """Verifies R2 R1-GAP-1..3: parametric `comptime if case .Some(v) = opt`,
    runtime concrete-vs-generic `pick[5, Int](10)`, and constant int `2 ** 3 == 8`.
    """
    # R1-GAP-1: parametric `opt: Optional[Int]`
    var r_opt = _check_src_t5(
        """
struct Box[n: Int](ImplicitlyCopyable):
    def __init__(out self): pass
def ok[opt: Optional[Int]]():
    comptime if case .Some(v) = opt:
        var b = Box[v]()
        _ = b
def main():
    ok[Optional(3)]()
"""
    )
    assert_equal(r_opt[0], 0)

    # R1-GAP-2: runtime `var r = pick[5, Int](10)` selects `(x: Int)` over `(x: T)`
    var r_pick_rt = _check_src_t5(
        """
def pick[N: Int, T: Copyable](x: T) -> Int: return N
def pick[N: Int, T: Copyable](x: Int) -> Int: return N + 1
def main():
    var r = pick[5, Int](10)
    _ = r
"""
    )
    assert_equal(r_pick_rt[0], 0)

    # R1-GAP-3: constant integer literal `**` folds cleanly; symbolic stays inconclusive
    var r_pow_ok = _check_src_t5(
        """
def f() where 2 ** 3 == 8: pass
def main(): f()
"""
    )
    assert_equal(r_pow_ok[0], 0)

    var r_pow_sym = _check_src_t5(
        """
def f[n: Int]() where n ** 2 == 16: pass
def main(): f[4]()
"""
    )
    assert_equal(r_pow_sym[0], 1)
    assert_true(_has_code_t5(r_pow_sym[2], "where-inconclusive"))


def test_t5_r2_gap4_transfer_bypasses() raises:
    """Verifies R2 R1-GAP-4: transfer `^` rejects `Pointer` deref `p[]^`,
    `Span`/`List` index `s[0]^`/`xs[0]^`, and un-reinitialized `ref[o: MutOrigin]` `a^`.
    """
    var hdr = """
struct MO(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def take(var a: MO): _ = a^
"""
    var r_iptr = _check_src_t5(
        hdr + "def bad[o: ImmOrigin](p: Pointer[MO, o]): take(p[]^)\n"
    )
    assert_equal(r_iptr[0], 1)

    var r_mptr = _check_src_t5(
        hdr + "def bad[o: MutOrigin](p: Pointer[MO, o]): take(p[]^)\n"
    )
    assert_equal(r_mptr[0], 1)

    var r_span = _check_src_t5(
        hdr + "def bad[o: ImmOrigin](s: Span[MO, o]): take(s[0]^)\n"
    )
    assert_equal(r_span[0], 1)

    var r_list = _check_src_t5(
        hdr + "def bad(mut xs: List[MO]): take(xs[0]^)\n"
    )
    assert_equal(r_list[0], 1)

    var r_mref_bad = _check_src_t5(
        hdr + "def bad[o: MutOrigin](ref[o] a: MO): take(a^)\n"
    )
    assert_equal(r_mref_bad[0], 1)
    assert_true(_has_code_t5(r_mref_bad[2], "E-UNINIT-OUT-RETURN"))

    var r_mref_ok = _check_src_t5(
        hdr
        + """
def ok[o: MutOrigin](ref[o] a: MO):
    take(a^)
    a = MO(2)
"""
    )
    assert_equal(r_mref_ok[0], 0)


def test_t5_r2_gap5_cross_kind_redefinitions() raises:
    """Verifies R2 R1-GAP-5: all 10 same-scope cross-kind redefinitions reject
    while valid inner-block shadowing and mutually exclusive `comptime if` pass.
    """
    var bad_cases: List[String] = [
        "def bad(x: Int):\n    var x = 2\n    _ = x\n",
        "def bad[N: Int]():\n    var N = 2\n    _ = N\n",
        "def bad[x: Int](x: Int) -> Int: return x\n",
        "struct S[x: Int]:\n    var x: Int\n",
        "struct S:\n    var x: Int\n    comptime x = 1\n",
        "struct S:\n    var f: Int\n    def f(self) -> Int: return 1\n",
        "struct Foo: pass\ncomptime Foo = Int\n",
        "comptime Foo = Int\nstruct Foo: pass\n",
        "struct Foo: pass\ndef Foo() -> Int: return 1\n",
        "def bad():\n    var x = 1\n    comptime x = 2\n    _ = x\n",
    ]
    for ci in range(len(bad_cases)):
        var r = _check_src_t5(bad_cases[ci])
        assert_equal(r[0], 1)
        assert_true(_has_code_t5(r[2], "invalid-redefinition"))

    var r_shadow_ok = _check_src_t5(
        """
def ok(x: Int, c: Bool):
    if c:
        var x = 2
        _ = x
def ok_ct[B: Bool]():
    comptime if B:
        var y = 1
        _ = y
    else:
        var y = 2
        _ = y
def ov(x: Int) -> Int: return x
def ov(x: String) -> Int: return 0
"""
    )
    assert_equal(r_shadow_ok[0], 0)


def test_t5_r2_gap6_gap7_gap8_gap9_bypasses() raises:
    """Verifies R2 R1-GAP-6, R1-GAP-7a/b/c, R1-GAP-8, and R1-GAP-9a/b/c."""
    # R1-GAP-6: __extension DoesNotExist
    var r_ext_nf = _check_src_t5(
        """
__extension DoesNotExist:
    def f(self): pass
"""
    )
    assert_equal(r_ext_nf[0], 1)
    assert_true(_has_code_t5(r_ext_nf[2], "invalid-extension-target"))

    # R1-GAP-7a: local & struct-body raising `.mojoc` ctor in comptime
    var r_ct_loc = _check_src_t5(
        """
def main():
    comptime x = Int("bad")
    _ = x
"""
    )
    assert_equal(r_ct_loc[0], 1)
    assert_true(_has_code_t5(r_ct_loc[2], "comptime-raising-call"))

    var r_ct_st = _check_src_t5(
        """
struct S:
    comptime x = Int("bad")
"""
    )
    assert_equal(r_ct_st[0], 1)
    assert_true(_has_code_t5(r_ct_st[2], "comptime-raising-call"))

    # R1-GAP-7b: negated concrete `comptime assert not conforms_to(...)`
    var r_not_cf_bad = _check_src_t5(
        """
def main():
    comptime assert not conforms_to(Int, Copyable)
"""
    )
    assert_equal(r_not_cf_bad[0], 1)
    assert_true(_has_code_t5(r_not_cf_bad[2], "comptime-assert-failed"))

    var r_not_cf_ok = _check_src_t5(
        """
struct NoCopy(Movable):
    var x: Int
def main():
    comptime assert not conforms_to(NoCopy, Copyable)
"""
    )
    assert_equal(r_not_cf_ok[0], 0)

    # R1-GAP-7c: 0-param non-existent attribute call on TypeList
    var r_tl_0 = _check_src_t5(
        """
def main():
    comptime A = TypeList.of[Int]()
    comptime C = A.not_a_method()
    _ = C
"""
    )
    assert_equal(r_tl_0[0], 1)
    assert_true(_has_code_t5(r_tl_0[2], "undefined-member"))

    # R1-GAP-8: ternary `if_else` ref returns (both arms + valid positive)
    var r_tern_imm1 = _check_src_t5(
        """
def bad_imm(c: Bool, x: Int, mut y: Int) -> ref[MutAnyOrigin] Int:
    return x if c else y
"""
    )
    assert_equal(r_tern_imm1[0], 1)
    assert_true(_has_code_t5(r_tern_imm1[2], "E-ORIGIN-MUTABILITY"))

    var r_tern_imm2 = _check_src_t5(
        """
def bad_imm(c: Bool, x: Int, mut y: Int) -> ref[MutAnyOrigin] Int:
    return y if c else x
"""
    )
    assert_equal(r_tern_imm2[0], 1)
    assert_true(_has_code_t5(r_tern_imm2[2], "E-ORIGIN-MUTABILITY"))

    var r_tern_loc = _check_src_t5(
        """
def bad_local[o: MutOrigin](c: Bool, ref[o] x: Int) -> ref[o] Int:
    var z = 1
    return z if c else x
"""
    )
    assert_equal(r_tern_loc[0], 1)
    assert_true(_has_code_t5(r_tern_loc[2], "E-ORIGIN-MUTABILITY"))

    var r_tern_ok = _check_src_t5(
        """
def ok_mut[o: MutOrigin](c: Bool, ref[o] x: Int, ref[o] y: Int) -> ref[o] Int:
    return x if c else y
"""
    )
    assert_equal(r_tern_ok[0], 0)

    # R1-GAP-9a: generic `Movable` struct with non-`Movable` param field
    var r_mov_bad = _check_src_t5(
        """
struct Bad[T: Deinitable](Movable):
    var v: Self.T
"""
    )
    assert_equal(r_mov_bad[0], 1)
    assert_true(_has_code_t5(r_mov_bad[2], "missing-trait-requirement"))

    var r_mov_ok = _check_src_t5(
        """
struct Ok[T: Movable](Movable):
    var v: Self.T
"""
    )
    assert_equal(r_mov_ok[0], 0)

    # R1-GAP-9b: trait-bounded `T(1, 2)` wrong argument arity vs `T()`
    var r_def_bad = _check_src_t5(
        """
def bad[T: Defaultable]() -> T:
    return T(1, 2)
"""
    )
    assert_equal(r_def_bad[0], 1)
    assert_true(_has_code_t5(r_def_bad[2], "no-matching-overload"))

    var r_def_ok = _check_src_t5(
        """
def ok[T: Defaultable]() -> T:
    return T()
"""
    )
    assert_equal(r_def_ok[0], 0)

    # R1-GAP-9c: rvalue RP constructor field base `MyRP(1).x` in `match ... case ref y:`
    var r_rp_bad = _check_src_t5(
        """
struct MyRP(TrivialRegisterPassable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def bad() -> Int:
    match MyRP(1).x:
        case ref y:
            return y
"""
    )
    assert_equal(r_rp_bad[0], 1)
    assert_true(_has_code_t5(r_rp_bad[2], "ref-pattern-rp-rvalue"))

    var r_rp_ok = _check_src_t5(
        """
struct MyRP(TrivialRegisterPassable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
struct MyMem(Movable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def ok_whole() -> Int:
    match MyRP(1):
        case ref y:
            return y.x
def ok_mem() -> Int:
    match MyMem(1).x:
        case ref y:
            return y
"""
    )
    assert_equal(r_rp_ok[0], 0)


def test_t5_r3_rev_b1_nested_generic_raises_prop() raises:
    """Verifies R3 REV-T5-R2-B1: nested generic/symbolic error types propagate
    cleanly (`GE[List[U]]->GE[List[T]]`, `GE[Box[U]]->GE[Box[T]]`,
    `GE[Box[M]]->GE[Box[N]]`, `GE[SIMD[DType.float32, W]]->GE[SIMD[DType.float32, N]]`)
    while concrete inner parameter/type mismatches still reject with
    `incompatible-error-type`.
    """
    var ge_t = """
struct GE[T: Copyable](ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
"""
    var box_t = """
struct Box[T: Copyable](ImplicitlyCopyable):
    var v: Int
    def __init__(out self): self.v = 0
"""
    var box_n = """
struct Box[N: Int](ImplicitlyCopyable):
    var v: Int
    def __init__(out self): self.v = 0
"""

    # Positive nested/symbolic propagation cases (all must pass rc=0)
    var r_pos_list = _check_src_t5(
        ge_t
        + """
def f[U: Copyable]() raises GE[List[U]] -> Int:
    raise GE[List[U]](1)
def g[T: Copyable]() raises GE[List[T]] -> Int:
    return f[T]()
"""
    )
    assert_equal(r_pos_list[0], 0)

    var r_pos_box_t = _check_src_t5(
        box_t
        + ge_t
        + """
def f[U: Copyable]() raises GE[Box[U]] -> Int:
    raise GE[Box[U]](1)
def g[T: Copyable]() raises GE[Box[T]] -> Int:
    return f[T]()
"""
    )
    assert_equal(r_pos_box_t[0], 0)

    var r_pos_box_n = _check_src_t5(
        box_n
        + ge_t
        + """
def f[M: Int]() raises GE[Box[M]] -> Int:
    raise GE[Box[M]](1)
def g[N: Int]() raises GE[Box[N]] -> Int:
    return f[N]()
"""
    )
    assert_equal(r_pos_box_n[0], 0)

    var r_pos_simd_w = _check_src_t5(
        ge_t
        + """
def f[W: Int]() raises GE[SIMD[DType.float32, W]] -> Int:
    raise GE[SIMD[DType.float32, W]](1)
def g[N: Int]() raises GE[SIMD[DType.float32, N]] -> Int:
    return f[N]()
"""
    )
    assert_equal(r_pos_simd_w[0], 0)

    var r_pos_simd_dt = _check_src_t5(
        ge_t
        + """
def f[DT: DType]() raises GE[SIMD[DT, 4]] -> Int:
    raise GE[SIMD[DT, 4]](1)
def g[DT2: DType]() raises GE[SIMD[DT2, 4]] -> Int:
    return f[DT2]()
"""
    )
    assert_equal(r_pos_simd_dt[0], 0)

    var r_pos_tup = _check_src_t5(
        ge_t
        + """
def f[U: Copyable]() raises GE[Tuple[U, Int]] -> Int:
    raise GE[Tuple[U, Int]](1)
def g[T: Copyable]() raises GE[Tuple[T, Int]] -> Int:
    return f[T]()
"""
    )
    assert_equal(r_pos_tup[0], 0)

    var r_pos_f32_simd1 = _check_src_t5(
        ge_t
        + """
def f() raises GE[Float32] -> Int:
    raise GE[Float32](1)
def g() raises GE[SIMD[DType.float32, 1]] -> Int:
    return f()
"""
    )
    assert_equal(r_pos_f32_simd1[0], 0)

    var r_pos_nested2 = _check_src_t5(
        box_t
        + ge_t
        + """
def f[U: Copyable]() raises GE[Box[List[U]]] -> Int:
    raise GE[Box[List[U]]](1)
def g[T: Copyable]() raises GE[Box[List[T]]] -> Int:
    return f[T]()
"""
    )
    assert_equal(r_pos_nested2[0], 0)

    # Negative concrete mismatch cases (all must reject with incompatible-error-type)
    var r_neg_12 = _check_src_t5(
        """
struct GE[N: Int](ImplicitlyCopyable):
    var x: Int
    def __init__(out self, x: Int): self.x = x
def f() raises GE[1] -> Int:
    raise GE[1](1)
def g() raises GE[2] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_12[0], 1)
    assert_true(_has_code_t5(r_neg_12[2], "incompatible-error-type"))

    var r_neg_box_t = _check_src_t5(
        box_t
        + ge_t
        + """
def f() raises GE[Box[Int]] -> Int:
    raise GE[Box[Int]](1)
def g() raises GE[Box[String]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_box_t[0], 1)
    assert_true(_has_code_t5(r_neg_box_t[2], "incompatible-error-type"))

    var r_neg_box_n = _check_src_t5(
        box_n
        + ge_t
        + """
def f() raises GE[Box[1]] -> Int:
    raise GE[Box[1]](1)
def g() raises GE[Box[2]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_box_n[0], 1)
    assert_true(_has_code_t5(r_neg_box_n[2], "incompatible-error-type"))

    var r_neg_simd_dt = _check_src_t5(
        ge_t
        + """
def f() raises GE[SIMD[DType.float32, 4]] -> Int:
    raise GE[SIMD[DType.float32, 4]](1)
def g() raises GE[SIMD[DType.float64, 4]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_simd_dt[0], 1)
    assert_true(_has_code_t5(r_neg_simd_dt[2], "incompatible-error-type"))

    var r_neg_simd_w = _check_src_t5(
        ge_t
        + """
def f() raises GE[SIMD[DType.float32, 4]] -> Int:
    raise GE[SIMD[DType.float32, 4]](1)
def g() raises GE[SIMD[DType.float32, 8]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_simd_w[0], 1)
    assert_true(_has_code_t5(r_neg_simd_w[2], "incompatible-error-type"))

    var r_neg_int_str = _check_src_t5(
        ge_t
        + """
def f() raises GE[Int] -> Int:
    raise GE[Int](1)
def g() raises GE[String] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_int_str[0], 1)
    assert_true(_has_code_t5(r_neg_int_str[2], "incompatible-error-type"))

    var r_neg_f32_simd4 = _check_src_t5(
        ge_t
        + """
def f() raises GE[Float32] -> Int:
    raise GE[Float32](1)
def g() raises GE[SIMD[DType.float32, 4]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_f32_simd4[0], 1)
    assert_true(_has_code_t5(r_neg_f32_simd4[2], "incompatible-error-type"))

    var r_neg_nested2 = _check_src_t5(
        box_t
        + ge_t
        + """
def f() raises GE[Box[List[Int]]] -> Int:
    raise GE[Box[List[Int]]](1)
def g() raises GE[Box[List[String]]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_nested2[0], 1)
    assert_true(_has_code_t5(r_neg_nested2[2], "incompatible-error-type"))

    var r_neg_tup = _check_src_t5(
        ge_t
        + """
def f() raises GE[Tuple[Int, Int]] -> Int:
    raise GE[Tuple[Int, Int]](1)
def g() raises GE[Tuple[String, Int]] -> Int:
    return f()
"""
    )
    assert_equal(r_neg_tup[0], 1)
    assert_true(_has_code_t5(r_neg_tup[2], "incompatible-error-type"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_tier5_adversarial", filter)
    runner.run(
        "test_t5_p0_1_mojoc_kstring_num_strings_oom_and_neg",
        test_t5_p0_1_mojoc_kstring_num_strings_oom_and_neg,
    )
    runner.run(
        "test_t5_p0_2_mojoc_signed_overflow_bounds",
        test_t5_p0_2_mojoc_signed_overflow_bounds,
    )
    runner.run(
        "test_t5_p0_3_mojoc_kresource_negative_key_idx",
        test_t5_p0_3_mojoc_kresource_negative_key_idx,
    )
    runner.run(
        "test_t5_p0_4_mojoc_dialect_oob_and_zstd_stream_bomb",
        test_t5_p0_4_mojoc_dialect_oob_and_zstd_stream_bomb,
    )
    runner.run(
        "test_t5_p0_5_parser_and_bridge_nesting_limits",
        test_t5_p0_5_parser_and_bridge_nesting_limits,
    )
    runner.run(
        "test_t5_p0_6_flat_binary_op_chain_pos",
        test_t5_p0_6_flat_binary_op_chain_pos,
    )
    runner.run(
        "test_t5_c1_r16_frame_env_closure", test_t5_c1_r16_frame_env_closure
    )
    runner.run(
        "test_t5_c1_where_float_pow_and_nonstd_methods",
        test_t5_c1_where_float_pow_and_nonstd_methods,
    )
    runner.run(
        "test_t5_c1_where_typelist_contains_and_trait_pred",
        test_t5_c1_where_typelist_contains_and_trait_pred,
    )
    runner.run(
        "test_t5_c1_uint64_unsigned_ordering",
        test_t5_c1_uint64_unsigned_ordering,
    )
    runner.run(
        "test_t5_c2_local_comptime_call_validation",
        test_t5_c2_local_comptime_call_validation,
    )
    runner.run(
        "test_t5_c2_module_comptime_validation",
        test_t5_c2_module_comptime_validation,
    )
    runner.run(
        "test_t5_c2_fakebool_and_concrete_assert_conforms_to",
        test_t5_c2_fakebool_and_concrete_assert_conforms_to,
    )
    runner.run(
        "test_t5_c2_unqualified_struct_param_cf_and_bare_generic",
        test_t5_c2_unqualified_struct_param_cf_and_bare_generic,
    )
    runner.run(
        "test_t5_c2_ambig_comptime_overload_and_if_case_bind",
        test_t5_c2_ambig_comptime_overload_and_if_case_bind,
    )
    runner.run(
        "test_t5_p1_12_typelist_nonexistent_concat",
        test_t5_p1_12_typelist_nonexistent_concat,
    )
    runner.run(
        "test_t5_p1_4_duplicate_redefinitions_all_7_kinds",
        test_t5_p1_4_duplicate_redefinitions_all_7_kinds,
    )
    runner.run(
        "test_t5_c5_stdlib_shadowing_bool_origins_type_of",
        test_t5_c5_stdlib_shadowing_bool_origins_type_of,
    )
    runner.run(
        "test_t5_w2_c3_param_fn_bounds_and_errors",
        test_t5_w2_c3_param_fn_bounds_and_errors,
    )
    runner.run(
        "test_t5_w2_c3_arity_defaults_kwonly_variadic_mutref",
        test_t5_w2_c3_arity_defaults_kwonly_variadic_mutref,
    )
    runner.run(
        "test_t5_w2_c4_rigid_generic_coercion",
        test_t5_w2_c4_rigid_generic_coercion,
    )
    runner.run(
        "test_t5_w2_c4_trait_member_ctor_and_assoc_proj",
        test_t5_w2_c4_trait_member_ctor_and_assoc_proj,
    )
    runner.run(
        "test_t5_w2_c4_unsubscriptable_and_typelist_mlir",
        test_t5_w2_c4_unsubscriptable_and_typelist_mlir,
    )
    runner.run(
        "test_t5_w2_c4_sizeof_fold_and_uneval_apply",
        test_t5_w2_c4_sizeof_fold_and_uneval_apply,
    )
    runner.run(
        "test_t5_w2_c4_misc_phase3_parity", test_t5_w2_c4_misc_phase3_parity
    )
    runner.run(
        "test_t5_w2_p1_2_nested_tuple_destructure",
        test_t5_w2_p1_2_nested_tuple_destructure,
    )
    runner.run(
        "test_t5_w2_p1_5_array_literal_length",
        test_t5_w2_p1_5_array_literal_length,
    )
    runner.run(
        "test_t5_w2_p1_6_and_p1_7_ambig_merge_and_raises",
        test_t5_w2_p1_6_and_p1_7_ambig_merge_and_raises,
    )
    runner.run(
        "test_t5_w2_p1_10_eager_extension_validation",
        test_t5_w2_p1_10_eager_extension_validation,
    )
    runner.run(
        "test_t5_w3_part_a_origin_param_and_anyorigin_conversions",
        test_t5_w3_part_a_origin_param_and_anyorigin_conversions,
    )
    runner.run(
        "test_t5_w3_part_a_ref_mut_anyorigin_and_p1_3_local_rvalue_ref",
        test_t5_w3_part_a_ref_mut_anyorigin_and_p1_3_local_rvalue_ref,
    )
    runner.run(
        "test_t5_w3_part_a_wildcard_skolemization_and_origin_attr",
        test_t5_w3_part_a_wildcard_skolemization_and_origin_attr,
    )
    runner.run(
        "test_t5_w3_part_b_nested_and_specialized_copy_synthesis",
        test_t5_w3_part_b_nested_and_specialized_copy_synthesis,
    )
    runner.run(
        "test_t5_w3_part_b_closure_comp_typelist_and_trait_methods",
        test_t5_w3_part_b_closure_comp_typelist_and_trait_methods,
    )
    runner.run(
        "test_t5_w3_part_b_p1_8_movable_and_p1_9_recursive_structs",
        test_t5_w3_part_b_p1_8_movable_and_p1_9_recursive_structs,
    )
    runner.run(
        "test_t5_w3_part_c_p1_1_transfer_from_immutable_bindings",
        test_t5_w3_part_c_p1_1_transfer_from_immutable_bindings,
    )
    runner.run(
        "test_t5_w3_part_c_closure_deinit_and_deinitable_fields",
        test_t5_w3_part_c_closure_deinit_and_deinitable_fields,
    )
    runner.run(
        "test_t5_w3_part_c_linear_abandon_and_match_ref",
        test_t5_w3_part_c_linear_abandon_and_match_ref,
    )
    runner.run(
        "test_t5_r2_aud_std_gating_v1_v2_v3_v4",
        test_t5_r2_aud_std_gating_v1_v2_v3_v4,
    )
    runner.run(
        "test_t5_r2_rev_b2_generic_raises_prop",
        test_t5_r2_rev_b2_generic_raises_prop,
    )
    runner.run(
        "test_t5_r2_gap1_gap2_gap3_fps_closed",
        test_t5_r2_gap1_gap2_gap3_fps_closed,
    )
    runner.run(
        "test_t5_r2_gap4_transfer_bypasses", test_t5_r2_gap4_transfer_bypasses
    )
    runner.run(
        "test_t5_r2_gap5_cross_kind_redefinitions",
        test_t5_r2_gap5_cross_kind_redefinitions,
    )
    runner.run(
        "test_t5_r2_gap6_gap7_gap8_gap9_bypasses",
        test_t5_r2_gap6_gap7_gap8_gap9_bypasses,
    )
    runner.run(
        "test_t5_r3_rev_b1_nested_generic_raises_prop",
        test_t5_r3_rev_b1_nested_generic_raises_prop,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
