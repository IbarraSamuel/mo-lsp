"""Comprehensive unit tests for PARSE_STRUCTURED lossless Green/Red CST."""

from std.collections import List
from std.os import listdir
from std.sys import size_of

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import FileId, StringInterner
from mo_v4.syntax import (
    AliasDef,
    ArgList,
    AsPattern,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinaryExpr,
    BoolExpr,
    BreakStmt,
    CaseBinding,
    CasePattern,
    CaseStmt,
    CompClause,
    CompExpr,
    CompareExpr,
    ComptimeDef,
    ComptimeForStmt,
    ComptimeIfStmt,
    CondChain,
    ConformanceItem,
    ConformanceList,
    ContinueStmt,
    DelStmt,
    DictExpr,
    DictItem,
    DotEnumExpr,
    EffectClause,
    ElifStmt,
    ElseStmt,
    EnumDef,
    ExceptStmt,
    ExprStmt,
    ExtensionDef,
    FLAG_HAS_ERROR,
    FLAG_HAS_TAB,
    FinallyStmt,
    FnDef,
    FnTypeExpr,
    ForStmt,
    GlobalStmt,
    GreenArena,
    GreenHandle,
    GuardStmt,
    IfStmt,
    ImplicitStringConcat,
    ImportClause,
    ImportItem,
    ImportStmt,
    InlineSuite,
    IntrinsicExpr,
    KeywordArg,
    LambdaExpr,
    ListExpr,
    MatchStmt,
    MlirExpr,
    MlirRegionStmt,
    OrPattern,
    PARSE_FULL,
    PARSE_STRUCTURED,
    ParamItem,
    ParamList,
    ParenExpr,
    PassStmt,
    RaiseStmt,
    RaisesClause,
    RedNode,
    RefBindingPattern,
    RefTypeExpr,
    ReturnClause,
    ReturnStmt,
    SetExpr,
    SliceExpr,
    StarredExpr,
    StmtList,
    StructDef,
    SubscriptExpr,
    SyntaxKind,
    TernaryExpr,
    TraitComposition,
    TraitDef,
    TransferExpr,
    TryStmt,
    TupleExpr,
    TypeAnnotation,
    UnaryExpr,
    UnionDef,
    VarDef,
    WalrusExpr,
    WhereClause,
    WhereItem,
    WhileStmt,
    WithItem,
    WithStmt,
    YieldStmt,
    count_blank_lines_in_trivia,
    covering_node,
    dangling_comments,
    extract_item_tree_from_tree,
    is_comment_token,
    leading_comments,
    parse_source,
    reparse_edit,
    reparse_edit_in_place,
    token_at_offset,
    trailing_comment,
    trees_equal,
)


def _has_kind(
    arena: GreenArena, h: GreenHandle, target: SyntaxKind
) -> Bool:
    if arena.child_kind(h) == target:
        return True
    if not h.is_node():
        return False
    for i in range(arena.node_child_count(h)):
        if _has_kind(arena, arena.node_child_at(h, i), target):
            return True
    return False


def _count_kind(
    arena: GreenArena, h: GreenHandle, target: SyntaxKind
) -> Int:
    var count = 1 if arena.child_kind(h) == target else 0
    if not h.is_node():
        return count
    for i in range(arena.node_child_count(h)):
        count += _count_kind(arena, arena.node_child_at(h, i), target)
    return count


def _find_first(
    arena: GreenArena, h: GreenHandle, target: SyntaxKind
) -> Optional[GreenHandle]:
    if arena.child_kind(h) == target:
        return h
    if not h.is_node():
        return None
    for i in range(arena.node_child_count(h)):
        var found = _find_first(arena, arena.node_child_at(h, i), target)
        if found:
            return found
    return None


def _parse_rt(src: String) raises -> GreenTreeHolder:
    var tree = parse_source(src, PARSE_STRUCTURED)
    assert_true(
        tree.render_bytes_eq(src),
        "PARSE_STRUCTURED byte-exact roundtrip failed",
    )
    return GreenTreeHolder(tree^)


from mo_v4.syntax import GreenTree


struct GreenTreeHolder(Movable):
    var tree: GreenTree

    def __init__(out self, var tree: GreenTree):
        self.tree = tree^

    def has(self, k: SyntaxKind) -> Bool:
        return _has_kind(self.tree.arena[], self.tree.root, k)

    def count(self, k: SyntaxKind) -> Int:
        return _count_kind(self.tree.arena[], self.tree.root, k)

    def find(self, k: SyntaxKind) -> Optional[GreenHandle]:
        return _find_first(self.tree.arena[], self.tree.root, k)

    def has_diag_code(self, code: String) -> Bool:
        for i in range(len(self.tree.diagnostics[])):
            if self.tree.diagnostics[][i].code == code:
                return True
        return False


def _non_trivia_children(
    arena: GreenArena, h: GreenHandle
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    if not h.is_node():
        return out^
    for i in range(arena.node_child_count(h)):
        var ch = arena.node_child_at(h, i)
        if not arena.child_kind(ch).is_trivia():
            out.append(ch)
    return out^


def _apply_edit(
    src: String, start: Int, end: Int, replacement: String
) -> String:
    var bs = src.as_bytes()
    var rep = replacement.as_bytes()
    var out = List[UInt8](capacity=len(bs) - (end - start) + len(rep))
    for i in range(start):
        out.append(bs[i])
    for i in range(len(rep)):
        out.append(rep[i])
    for i in range(end, len(bs)):
        out.append(bs[i])
    return String(unsafe_from_utf8=out)


def _read_file_text(path: String) raises -> String:
    with open(path, "r") as fh:
        var raw = fh.read_bytes()
        return String(from_utf8=raw)


def _collect_mojo_files(dir_path: String, mut out: List[String]) raises:
    var entries = listdir(dir_path)
    for i in range(len(entries)):
        var name = entries[i]
        var full = dir_path + "/" + name
        if name.endswith(".mojo"):
            out.append(full)
        else:
            try:
                _ = listdir(full)
                _collect_mojo_files(full, out)
            except:
                continue


def test_compact_view_sizes_and_syntax_kind_names() raises:
    assert_equal(size_of[GreenHandle](), 4)
    assert_equal(size_of[ParamItem](), 4)
    assert_equal(size_of[ConformanceList](), 4)
    assert_equal(size_of[ConformanceItem](), 4)
    assert_equal(size_of[TraitComposition](), 4)
    assert_equal(size_of[ReturnClause](), 4)
    assert_equal(size_of[RaisesClause](), 4)
    assert_equal(size_of[WhereClause](), 4)
    assert_equal(size_of[WhereItem](), 4)
    assert_equal(size_of[EffectClause](), 4)
    assert_equal(size_of[ImportClause](), 4)
    assert_equal(size_of[ImportItem](), 4)
    assert_equal(size_of[TypeAnnotation](), 4)
    assert_equal(size_of[InlineSuite](), 4)
    assert_equal(size_of[StmtList](), 4)
    assert_equal(size_of[ExprStmt](), 4)
    assert_equal(size_of[AssignStmt](), 4)
    assert_equal(size_of[AugAssignStmt](), 4)
    assert_equal(size_of[ReturnStmt](), 4)
    assert_equal(size_of[YieldStmt](), 4)
    assert_equal(size_of[RaiseStmt](), 4)
    assert_equal(size_of[AssertStmt](), 4)
    assert_equal(size_of[DelStmt](), 4)
    assert_equal(size_of[PassStmt](), 4)
    assert_equal(size_of[BreakStmt](), 4)
    assert_equal(size_of[ContinueStmt](), 4)
    assert_equal(size_of[GlobalStmt](), 4)
    assert_equal(size_of[IfStmt](), 4)
    assert_equal(size_of[ElifStmt](), 4)
    assert_equal(size_of[ElseStmt](), 4)
    assert_equal(size_of[ForStmt](), 4)
    assert_equal(size_of[WhileStmt](), 4)
    assert_equal(size_of[WithStmt](), 4)
    assert_equal(size_of[WithItem](), 4)
    assert_equal(size_of[TryStmt](), 4)
    assert_equal(size_of[ExceptStmt](), 4)
    assert_equal(size_of[FinallyStmt](), 4)
    assert_equal(size_of[MatchStmt](), 4)
    assert_equal(size_of[CaseStmt](), 4)
    assert_equal(size_of[GuardStmt](), 4)
    assert_equal(size_of[ComptimeIfStmt](), 4)
    assert_equal(size_of[ComptimeForStmt](), 4)
    assert_equal(size_of[MlirRegionStmt](), 4)
    assert_equal(size_of[CondChain](), 4)
    assert_equal(size_of[CaseBinding](), 4)
    assert_equal(size_of[BinaryExpr](), 4)
    assert_equal(size_of[UnaryExpr](), 4)
    assert_equal(size_of[CompareExpr](), 4)
    assert_equal(size_of[BoolExpr](), 4)
    assert_equal(size_of[TernaryExpr](), 4)
    assert_equal(size_of[TransferExpr](), 4)
    assert_equal(size_of[WalrusExpr](), 4)
    assert_equal(size_of[ParenExpr](), 4)
    assert_equal(size_of[TupleExpr](), 4)
    assert_equal(size_of[ListExpr](), 4)
    assert_equal(size_of[DictExpr](), 4)
    assert_equal(size_of[DictItem](), 4)
    assert_equal(size_of[SetExpr](), 4)
    assert_equal(size_of[CompExpr](), 4)
    assert_equal(size_of[CompClause](), 4)
    assert_equal(size_of[SubscriptExpr](), 4)
    assert_equal(size_of[SliceExpr](), 4)
    assert_equal(size_of[StarredExpr](), 4)
    assert_equal(size_of[KeywordArg](), 4)
    assert_equal(size_of[LambdaExpr](), 4)
    assert_equal(size_of[FnTypeExpr](), 4)
    assert_equal(size_of[ImplicitStringConcat](), 4)
    assert_equal(size_of[IntrinsicExpr](), 4)
    assert_equal(size_of[MlirExpr](), 4)
    assert_equal(size_of[DotEnumExpr](), 4)
    assert_equal(size_of[RefTypeExpr](), 4)
    assert_equal(size_of[CasePattern](), 4)
    assert_equal(size_of[OrPattern](), 4)
    assert_equal(size_of[AsPattern](), 4)
    assert_equal(size_of[RefBindingPattern](), 4)

    # All punctuators 32..55 and 64..88 have explicit names.
    for v in range(32, 56):
        var nm = SyntaxKind(UInt16(v)).name()
        assert_false(nm.startswith("SyntaxKind("), String("missing punct name: ", v))
    for v in range(64, 89):
        var nm = SyntaxKind(UInt16(v)).name()
        assert_false(nm.startswith("SyntaxKind("), String("missing mpunct name: ", v))
    # All keywords 96..169 have explicit names.
    for v in range(96, 170):
        var nm = SyntaxKind(UInt16(v)).name()
        assert_false(nm.startswith("SyntaxKind("), String("missing kw name: ", v))
    # All structured node kinds 256+ classify as nodes, not decls/type decls.
    var structured = List[SyntaxKind]()
    structured.append(SyntaxKind.PARAM_ITEM)
    structured.append(SyntaxKind.CONFORMANCE_LIST)
    structured.append(SyntaxKind.RETURN_CLAUSE)
    structured.append(SyntaxKind.WHERE_CLAUSE)
    structured.append(SyntaxKind.BINARY_EXPR)
    structured.append(SyntaxKind.TRANSFER_EXPR)
    structured.append(SyntaxKind.CASE_BINDING)
    structured.append(SyntaxKind.MLIR_EXPR)
    structured.append(SyntaxKind.CASE_PATTERN)
    for i in range(len(structured)):
        var k = structured[i]
        assert_true(k.value >= 256)
        assert_true(k.is_node())
        assert_false(k.is_token())
        assert_false(k.is_decl_node())
        assert_false(k.is_type_decl_node())
        assert_false(k.name().startswith("SyntaxKind("))


def test_transfer_vs_xor_and_precedence() raises:
    # Postfix ownership transfer `x^`, `w^.take()`, `out[tok^] = 1`, `x^ + y`
    var t1 = _parse_rt(
        "def f():\n"
        "    return x^\n"
        "    return w^.take()\n"
        "    out[tok^] = 1\n"
        "    var z = x^ + y\n"
    )
    assert_equal(t1.count(SyntaxKind.TRANSFER_EXPR), 4, "4 transfer exprs")
    assert_equal(t1.count(SyntaxKind.BINARY_EXPR), 1, "only + is binary")

    # Binary XOR `a ^ b`, `a ^ (b + c)`, `a ^ -1`, `a^b`
    var t2 = _parse_rt(
        "var r1 = a ^ b\n"
        "var r2 = a ^ (b + c)\n"
        "var r3 = a ^ -1\n"
        "var r4 = a^b\n"
    )
    assert_equal(t2.count(SyntaxKind.TRANSFER_EXPR), 0, "no transfer in XOR")
    assert_equal(t2.count(SyntaxKind.BINARY_EXPR), 5, "4 XOR + 1 ADD")

    # Precedence: `1 + 2 * 3`
    var tp = _parse_rt("1 + 2 * 3\n")
    var b_opt = tp.find(SyntaxKind.BINARY_EXPR)
    assert_true(Bool(b_opt))
    var bv = BinaryExpr.cast(tp.tree.arena[], b_opt.value()).value()
    assert_equal(tp.tree.arena[].child_kind(bv.op(tp.tree.arena[]).value()), SyntaxKind.PLUS)
    assert_equal(tp.tree.arena[].child_kind(bv.rhs(tp.tree.arena[]).value()), SyntaxKind.BINARY_EXPR)

    # Unary vs right-assoc power: `-2 ** 3` -> `-(2 ** 3)` and `2 ** 3 ** 4` -> `2 ** (3 ** 4)`
    var tpow1 = _parse_rt("-2 ** 3\n")
    var u1 = UnaryExpr.cast(tpow1.tree.arena[], tpow1.find(SyntaxKind.UNARY_EXPR).value()).value()
    assert_equal(
        tpow1.tree.arena[].child_kind(u1.operand(tpow1.tree.arena[]).value()),
        SyntaxKind.BINARY_EXPR,
    )
    var tpow2 = _parse_rt("2 ** 3 ** 4\n")
    var p_outer = BinaryExpr.cast(tpow2.tree.arena[], tpow2.find(SyntaxKind.BINARY_EXPR).value()).value()
    assert_equal(
        tpow2.tree.arena[].child_kind(p_outer.rhs(tpow2.tree.arena[]).value()),
        SyntaxKind.BINARY_EXPR,
    )
    var tpow3 = _parse_rt("2 ** -3\n")
    assert_true(tpow3.has(SyntaxKind.BINARY_EXPR))
    assert_true(tpow3.has(SyntaxKind.UNARY_EXPR))

    # Bool, chained comparisons, `is not`, `not in`, ternary, walrus
    var tlogic = _parse_rt(
        "var ok = not a and b or c\n"
        "var ch = a < b < c\n"
        "var isn = x is not None\n"
        "var nin = k not in d\n"
        "var ter = a if c1 else b if c2 else c\n"
        "var wal = (n := len(xs))\n"
        "var aw = await fetch()\n"
    )
    assert_true(tlogic.has(SyntaxKind.BOOL_EXPR))
    assert_equal(tlogic.count(SyntaxKind.COMPARE_EXPR), 3)
    assert_equal(tlogic.count(SyntaxKind.TERNARY_EXPR), 2)
    assert_true(tlogic.has(SyntaxKind.WALRUS_EXPR))
    assert_true(tlogic.has(SyntaxKind.UNARY_EXPR))


def test_exprs_literals_comps_mojo_intrinsics() raises:
    var src = (
        "var call1 = (get_fn())(a, k=v, *args, **kwargs)\n"
        "var sub = mat[i, 1:10:2, :, 1:]\n"
        "var attr = foo.bar.baz\n"
        "var t0 = ()\n"
        "var t1 = (1,)\n"
        "var t2 = (1, 2)\n"
        "var lst = [1, 2, 3]\n"
        "var dct = {k: v, **other}\n"
        "var st = {1, 2, 3}\n"
        "var lc = [x * 2 for x in xs if x > 0]\n"
        "var dc = {k: v for k, v in pairs if k}\n"
        "var sc = {x for x in xs}\n"
        "var ge = (x for x in xs)\n"
        "var ge_arg = sum(x for x in xs)\n"
        "var lam = lambda x, y=1: x + y\n"
        "var fnt1 = fn(Int, String) -> Bool\n"
        "var fnt2 = def[T: Copyable](T) raises -> T\n"
        'var imp = ("a" "b"\n'
        '           "c")\n'
        "var ty = type_of(x)\n"
        "var orig = origin_of(x)\n"
        "var conf = conforms_to(T, Copyable)\n"
        "var bt = `in` + `def` + `pkg.name`\n"
        "var en = .some(x)\n"
        "var en2 = .null\n"
        'var op = __mlir_op.`kgen.unreachable`[_type=Int]()\n'
        "var mt = __mlir_type.index\n"
        'var ma = __mlir_attr[foo = "bar"]\n'
        'var fs = f"hello {name}"\n'
        'var ts = t"val {x + 1}"\n'
    )
    var t = _parse_rt(src)
    assert_true(t.has(SyntaxKind.CALL_EXPR))
    assert_true(t.has(SyntaxKind.PAREN_EXPR))
    assert_true(t.has(SyntaxKind.KEYWORD_ARG))
    assert_equal(t.count(SyntaxKind.STARRED_EXPR), 2)
    assert_true(t.has(SyntaxKind.SUBSCRIPT_EXPR))
    assert_equal(t.count(SyntaxKind.SLICE_EXPR), 3)
    assert_equal(t.count(SyntaxKind.ATTR_EXPR), 2)
    assert_equal(t.count(SyntaxKind.TUPLE_EXPR), 3)
    assert_true(t.has(SyntaxKind.LIST_EXPR))
    assert_true(t.has(SyntaxKind.DICT_EXPR))
    assert_true(t.has(SyntaxKind.DICT_ITEM))
    assert_true(t.has(SyntaxKind.SET_EXPR))
    assert_true(t.has(SyntaxKind.LIST_COMP))
    assert_true(t.has(SyntaxKind.DICT_COMP))
    assert_true(t.has(SyntaxKind.SET_COMP))
    assert_equal(t.count(SyntaxKind.GEN_EXPR), 2)
    assert_equal(t.count(SyntaxKind.COMP_CLAUSE), 5)
    assert_true(t.has(SyntaxKind.LAMBDA_EXPR))
    assert_equal(t.count(SyntaxKind.FN_TYPE_EXPR), 2)
    assert_true(t.has(SyntaxKind.IMPLICIT_STRING_CONCAT))
    assert_equal(t.count(SyntaxKind.INTRINSIC_EXPR), 3)
    assert_equal(t.count(SyntaxKind.TOK_BACKTICK), 4)
    assert_true(t.has(SyntaxKind.DOT_ENUM_EXPR))
    assert_equal(t.count(SyntaxKind.MLIR_EXPR), 3)
    assert_true(t.has(SyntaxKind.TOK_FSTRING))
    assert_true(t.has(SyntaxKind.TOK_TSTRING))


def test_statements_and_compound_constructs() raises:
    var src = (
        "def demo(opt: Optional[Int], flag: Bool, xs: List[Int]) raises:\n"
        "    x = y = 1\n"
        "    x += 2\n"
        "    ann: Int = 3\n"
        "    uninit: Int\n"
        "    var v: Int = 4\n"
        "    comptime C = 5\n"
        "    alias A = Int\n"
        "    a = 1; b = 2\n"
        "    if flag: return 1; b = 3\n"
        "    if case .some(ref val) = opt:\n"
        "        yield val\n"
        "    if flag; flag:\n"
        "        pass\n"
        "    elif not flag:\n"
        "        break\n"
        "    else:\n"
        "        continue\n"
        "    guard flag; flag else:\n"
        "        return\n"
        "    __guard case .some(w) = opt else:\n"
        "        raise err from cause\n"
        "    for i in xs:\n"
        "        assert i > 0, 'bad'\n"
        "        del i\n"
        "    else:\n"
        "        pass\n"
        "    while flag:\n"
        "        global g\n"
        "    else:\n"
        "        pass\n"
        "    with ctx1() as c1, ctx2() as c2:\n"
        "        pass\n"
        "    try:\n"
        "        pass\n"
        "    except __as ex:\n"
        "        _ = ex\n"
        "    else:\n"
        "        pass\n"
        "    finally:\n"
        "        pass\n"
        "    match opt:\n"
        "        case .some(ref z) | .other(z) as matched if z > 0:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    comptime if True:\n"
        "        pass\n"
        "    comptime for idx in range(3):\n"
        "        pass\n"
        "    __mlir_region foo:\n"
        "        pass\n"
        "    return\n"
        "        fn(Int) -> Int\n"
    )
    var t = _parse_rt(src)
    assert_true(t.has(SyntaxKind.ASSIGN_STMT))
    assert_true(t.has(SyntaxKind.AUG_ASSIGN_STMT))
    assert_true(t.has(SyntaxKind.TYPE_ANNOTATION))
    assert_true(t.has(SyntaxKind.DECL_VAR))
    assert_true(t.has(SyntaxKind.DECL_COMPTIME))
    assert_true(t.has(SyntaxKind.DECL_ALIAS))
    assert_true(t.has(SyntaxKind.STMT_LIST))
    assert_true(t.has(SyntaxKind.INLINE_SUITE))
    assert_true(t.has(SyntaxKind.CASE_BINDING))
    assert_true(t.has(SyntaxKind.REF_BINDING_PATTERN))
    assert_equal(t.count(SyntaxKind.COND_CHAIN), 2)
    assert_true(t.has(SyntaxKind.IF_STMT))
    assert_true(t.has(SyntaxKind.ELIF_STMT))
    assert_true(t.has(SyntaxKind.ELSE_STMT))
    assert_equal(t.count(SyntaxKind.GUARD_STMT), 2)
    assert_true(t.has(SyntaxKind.FOR_STMT))
    assert_true(t.has(SyntaxKind.WHILE_STMT))
    assert_true(t.has(SyntaxKind.WITH_STMT))
    assert_equal(t.count(SyntaxKind.WITH_ITEM), 2)
    assert_true(t.has(SyntaxKind.TRY_STMT))
    assert_true(t.has(SyntaxKind.EXCEPT_STMT))
    assert_true(t.has(SyntaxKind.FINALLY_STMT))
    assert_true(t.has(SyntaxKind.MATCH_STMT))
    assert_equal(t.count(SyntaxKind.CASE_STMT), 2)
    assert_true(t.has(SyntaxKind.CASE_PATTERN))
    assert_true(t.has(SyntaxKind.OR_PATTERN))
    assert_true(t.has(SyntaxKind.AS_PATTERN))
    assert_true(t.has(SyntaxKind.COMPTIME_IF_STMT))
    assert_true(t.has(SyntaxKind.COMPTIME_FOR_STMT))
    assert_true(t.has(SyntaxKind.MLIR_REGION_STMT))
    assert_true(t.has(SyntaxKind.YIELD_STMT))
    assert_true(t.has(SyntaxKind.RAISE_STMT))
    assert_true(t.has(SyntaxKind.ASSERT_STMT))
    assert_true(t.has(SyntaxKind.DEL_STMT))
    assert_true(t.has(SyntaxKind.PASS_STMT))
    assert_true(t.has(SyntaxKind.BREAK_STMT))
    assert_true(t.has(SyntaxKind.CONTINUE_STMT))
    assert_true(t.has(SyntaxKind.GLOBAL_STMT))
    assert_true(t.has(SyntaxKind.RETURN_STMT))
    assert_equal(t.count(SyntaxKind.DECL_FUNC), 1, "bare return fn(...) is not DECL_FUNC")


def test_rich_mojo_headers_and_imports() raises:
    var src = (
        "from .pkg.mod import (a, b as c, *)\n"
        "import os.path as p\n"
        "@always_inline\n"
        "@inline(.always)\n"
        "def rich[T: Copyable, //, N: Int = 4](\n"
        "    mut self,\n"
        "    read a: Int,\n"
        "    out b: Int,\n"
        "    var c: Int,\n"
        "    deinit d: Int,\n"
        "    owned e: Int,\n"
        "    borrowed f: Int,\n"
        "    inout g: Int,\n"
        "    imm h: Int,\n"
        "    ref[o] i: Int,\n"
        "    ref [o] j: Int,\n"
        "    /,\n"
        "    *args: Int,\n"
        "    *,\n"
        "    kw: Int = 1,\n"
        "    **kwargs: Int,\n"
        ") raises MyErr -> ref[o] T\n"
        "where N > 0, T.size > 0\n"
        "capturing\n"
        "__accesses(a)\n"
        'abi("C"):\n'
        "    pass\n"
        "struct Box[T: Copyable](Copyable & Movable where True, Writable):\n"
        "    var x: T\n"
        "trait Printable(Writable & Copyable):\n"
        "    def show(self) -> String: ...\n"
        "__enum Color:\n"
        "    case red\n"
        "__union Num:\n"
        "    case i(Int)\n"
        "__extension Box[T](Showable):\n"
        "    def ping(self):\n"
        "        pass\n"
    )
    var t = _parse_rt(src)
    assert_true(t.has(SyntaxKind.IMPORT_CLAUSE))
    assert_equal(t.count(SyntaxKind.IMPORT_ITEM), 3)
    assert_equal(t.count(SyntaxKind.DECORATOR), 2)
    assert_true(t.has(SyntaxKind.PARAM_LIST))
    assert_true(t.has(SyntaxKind.PARAM_ITEM))
    assert_true(t.has(SyntaxKind.RAISES_CLAUSE))
    assert_true(t.has(SyntaxKind.RETURN_CLAUSE))
    assert_true(t.has(SyntaxKind.WHERE_CLAUSE))
    assert_equal(t.count(SyntaxKind.WHERE_ITEM), 3, "N > 0, T.size > 0, and inline where True")
    assert_equal(t.count(SyntaxKind.EFFECT_CLAUSE), 3)
    assert_true(t.has(SyntaxKind.CONFORMANCE_LIST))
    assert_true(t.has(SyntaxKind.CONFORMANCE_ITEM))
    assert_true(t.has(SyntaxKind.TRAIT_COMPOSITION))
    assert_equal(t.count(SyntaxKind.REF_TYPE_EXPR), 3)

    # Existing ast_views work on PARSE_STRUCTURED trees!
    var fn_h = t.find(SyntaxKind.DECL_FUNC).value()
    var fn_v = FnDef.cast(t.tree.arena[], fn_h).value()
    assert_equal(fn_v.name(t.tree.arena[]), "rich")
    assert_true(fn_v.has_raises(t.tree.arena[]))
    assert_true(fn_v.has_where_clause(t.tree.arena[]))
    assert_equal(len(fn_v.decorators(t.tree.arena[])), 2)
    assert_equal(len(fn_v.param_lists(t.tree.arena[])), 2)

    # ReturnClause view checks ref return.
    var rc = ReturnClause.cast(t.tree.arena[], t.find(SyntaxKind.RETURN_CLAUSE).value()).value()
    assert_true(rc.is_ref_return(t.tree.arena[]))

    # ImportStmt view checks relative import.
    var imp_v = ImportStmt.cast(t.tree.arena[], t.find(SyntaxKind.IMPORT_STMT).value()).value()
    assert_true(imp_v.is_from_import(t.tree.arena[]))
    assert_true(imp_v.is_relative(t.tree.arena[]))

    # Raw/triple/f/t/backtick inside bare return continuation and header tail.
    var tricky = (
        "def f() -> String:\n"
        "    return\n"
        '        r"\\\\"\n'
        'def g(x: String = t"hi {1}") -> String:\n'
        '    return """multi\nline"""\n'
        "def `in`(a: Int) -> Int:\n"
        "    return a\n"
    )
    _ = _parse_rt(tricky)


def test_red_token_at_offset_and_covering_node() raises:
    var src = "def f():\r\n    var s = \"héllo\"\r\n    return s\r\n"
    var t = _parse_rt(src)
    var bs = src.as_bytes()
    var total = UInt32(len(bs))

    # Offset 0 -> `def`
    var tok0 = token_at_offset(t.tree.arena[], t.tree.root, 0)
    assert_true(tok0.is_valid())
    assert_true(tok0.is_token())
    assert_equal(tok0.kind(t.tree.arena[]), SyntaxKind.KW_DEF)
    assert_equal(tok0.line, UInt32(0))
    assert_equal(tok0.col, UInt32(0))

    # Inside UTF-8 string `"héllo"` on line 1 (after `\r\n`)
    var q_idx = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord('"')):
            q_idx = i
            break
    var tok_str = token_at_offset(t.tree.arena[], t.tree.root, UInt32(q_idx + 2))
    assert_true(tok_str.is_valid())
    assert_equal(tok_str.kind(t.tree.arena[]), SyntaxKind.TOK_STRING)
    assert_equal(tok_str.line, UInt32(1))

    # Out of bounds & empty
    assert_false(token_at_offset(t.tree.arena[], t.tree.root, total).is_valid())
    var empty_t = _parse_rt("")
    assert_false(token_at_offset(empty_t.tree.arena[], empty_t.tree.root, 0).is_valid())

    # covering_node on `return s`
    var ret_pos = src.find("return").value()
    var cov = covering_node(
        t.tree.arena[], t.tree.root, UInt32(ret_pos), UInt32(ret_pos + 8)
    )
    assert_true(cov.is_valid())
    assert_true(cov.is_node())
    assert_equal(cov.kind(t.tree.arena[]), SyntaxKind.RETURN_STMT)


def test_trivia_and_comment_helpers() raises:
    var src = (
        "# lead 1\n"
        "\n\n"
        "# lead 2\n"
        "x = 1  # inline\n"
        "# dangle\n"
    )
    var t = _parse_rt(src)
    var mod = t.tree.root
    var lead = leading_comments(t.tree.arena[], mod)
    assert_equal(len(lead), 2)
    assert_true(is_comment_token(t.tree.arena[], lead[0]))
    var first_tg = t.tree.arena[].node_child_at(mod, 0)
    assert_equal(count_blank_lines_in_trivia(t.tree.arena[], first_tg), 2)

    var stmt = t.find(SyntaxKind.STMT_LINE).value()
    var tc = trailing_comment(t.tree.arena[], stmt)
    assert_true(Bool(tc))
    assert_equal(t.tree.arena[].token_text(tc.value()), "# inline")

    var dng = dangling_comments(t.tree.arena[], mod)
    assert_equal(len(dng), 1)
    assert_equal(t.tree.arena[].token_text(dng[0]), "# dangle")


def test_item_tree_parity_full_vs_structured() raises:
    var src = (
        "from .mod import helper\n"
        "import os\n"
        "comptime SIZE = 8\n"
        "@always_inline\n"
        "def `def`(x: Int) raises Err -> Int:\n"
        "    return x\n"
        "struct Pair[T: Copyable](Copyable):\n"
        "    var a: T\n"
        "    def first(self) -> T:\n"
        "        return self.a\n"
        "enum E:\n"
        "    case empty\n"
        "    case val(Int)\n"
        "__extension Pair:\n"
        "    def id(self):\n"
        "        pass\n"
    )
    var fid = FileId(42)
    var i_full = StringInterner()
    var i_str = StringInterner()
    var it_full = extract_item_tree_from_tree(
        fid, parse_source(src, PARSE_FULL), i_full
    )
    var it_str = extract_item_tree_from_tree(
        fid, parse_source(src, PARSE_STRUCTURED), i_str
    )
    assert_equal(len(it_str), len(it_full), "ItemTree entry count")
    assert_equal(it_str.tree_hash, it_full.tree_hash, "ItemTree tree_hash parity")


def test_corpus_roundtrip_repo_files() raises:
    var files = List[String]()
    _collect_mojo_files("src/mo_v4", files)
    _collect_mojo_files("cmd", files)
    _collect_mojo_files("tests/v4/unit", files)
    assert_true(len(files) >= 150, "expected >= 150 repo .mojo files")

    var saw_check_body = False
    for i in range(len(files)):
        var path = files[i]
        if path.endswith("check_body.mojo"):
            saw_check_body = True
        var content = _read_file_text(path)
        var tree = parse_source(content, PARSE_STRUCTURED)
        assert_true(
            tree.render_bytes_eq(content),
            String("roundtrip mismatch in ", path),
        )
    assert_true(saw_check_body, "must include src/mo_v4/sema_expr/check_body.mojo")


def test_incremental_reparse_structured_parity() raises:
    var src = (
        "def alpha(x: Int) -> Int:\n"
        "    var y = x + 1\n"
        "    return y\n"
        "\n"
        "def beta(z: Int) -> Int:\n"
        "    return z * 2\n"
    )
    var old_tree = parse_source(src, PARSE_STRUCTURED)
    var old_snap = parse_source(src, PARSE_STRUCTURED)

    # Edit inside alpha body
    var p1 = src.find("x + 1").value()
    var s1 = _apply_edit(src, p1, p1 + 5, "x * 3 + 7")
    var r1 = reparse_edit(old_tree, src, p1, p1 + 5, "x * 3 + 7")
    var f1 = parse_source(s1, PARSE_STRUCTURED)
    assert_true(r1.tree.render_bytes_eq(s1), "reparse body roundtrip")
    assert_true(trees_equal(r1.tree, f1), "reparse body equals full")
    assert_true(trees_equal(old_tree, old_snap), "old_tree must be immutable")

    # Edit inside header
    var p2 = src.find("alpha").value()
    var s2 = _apply_edit(src, p2, p2 + 5, "gamma")
    var r2 = reparse_edit(old_tree, src, p2, p2 + 5, "gamma")
    var f2 = parse_source(s2, PARSE_STRUCTURED)
    assert_true(r2.tree.render_bytes_eq(s2), "reparse header roundtrip")
    assert_true(trees_equal(r2.tree, f2), "reparse header equals full")

    # Edit introducing unbalanced delimiter
    var p3 = src.find("x + 1").value()
    var s3 = _apply_edit(src, p3, p3 + 5, "(x + 1")
    var r3 = reparse_edit(old_tree, src, p3, p3 + 5, "(x + 1")
    var f3 = parse_source(s3, PARSE_STRUCTURED)
    assert_true(r3.tree.render_bytes_eq(s3), "reparse malformed roundtrip")
    assert_true(trees_equal(r3.tree, f3), "reparse malformed equals full")


def test_error_recovery_and_depth_limit() raises:
    var bad_cases = List[String]()
    bad_cases.append("def broken(\n")
    bad_cases.append("def f():\n    foo.\n    .\n    bar(1, 2\n    arr[0\n")
    bad_cases.append("def g()\n    pass\n")
    bad_cases.append('var s = "unterminated\n')
    bad_cases.append("var b = `unclosed\n")
    bad_cases.append("%\n")
    for i in range(len(bad_cases)):
        var t = _parse_rt(bad_cases[i])
        assert_true(t.tree.has_errors(), String("expected errors for case ", i))

    # Deeply nested parens (1010) must emit E_EXPR_TOO_DEEP and stay lossless.
    var deep = String("")
    for _ in range(1010):
        deep += "("
    deep += "1"
    for _ in range(1010):
        deep += ")"
    deep += "\n"
    var td = _parse_rt(deep)
    assert_true(td.tree.has_errors(), "deep expr must set has_errors()")
    assert_true(td.has_diag_code("E_EXPR_TOO_DEEP"), "must emit E_EXPR_TOO_DEEP")

    # Wide flat addition (1200) must NOT trip recursion depth guard.
    var wide = String("1")
    for _ in range(1200):
        wide += " + 1"
    wide += "\n"
    var tw = _parse_rt(wide)
    assert_false(tw.has_diag_code("E_EXPR_TOO_DEEP"), "wide flat expr must not trip depth cap")


def _diags_equal(a: GreenTree, b: GreenTree) -> Bool:
    if len(a.diagnostics[]) != len(b.diagnostics[]):
        return False
    for i in range(len(a.diagnostics[])):
        if (
            a.diagnostics[][i].code != b.diagnostics[][i].code
            or a.diagnostics[][i].message != b.diagnostics[][i].message
            or a.diagnostics[][i].start_byte != b.diagnostics[][i].start_byte
            or a.diagnostics[][i].end_byte != b.diagnostics[][i].end_byte
        ):
            return False
    return True


def _repeat(s: String, n: Int) -> String:
    var out = String("")
    for _ in range(n):
        out += s
    return out


def _has_direct_child_kind(
    arena: GreenArena, h: GreenHandle, target: SyntaxKind
) -> Bool:
    if not h.is_node():
        return False
    for i in range(arena.node_child_count(h)):
        if arena.child_kind(arena.node_child_at(h, i)) == target:
            return True
    return False


def _find_last_kind(
    arena: GreenArena, h: GreenHandle, target: SyntaxKind
) -> Optional[GreenHandle]:
    var found: Optional[GreenHandle] = None
    if arena.child_kind(h) == target:
        found = h
    if not h.is_node():
        return found
    for i in range(arena.node_child_count(h)):
        var sub = _find_last_kind(arena, arena.node_child_at(h, i), target)
        if sub:
            found = sub
    return found


def test_m1_r2_reparse_parent_hdr_trivia_and_oob() raises:
    # Fix 1: enum incremental reparse (immutable + in-place + ItemTree + variants)
    var enum_src = (
        "enum Color:\n"
        "    case red\n"
        "    case rgb(Int)\n"
        "\n"
        "def tag() -> Int:\n"
        "    return 1\n"
    )
    var enum_old = parse_source(enum_src, PARSE_STRUCTURED)
    var ep = enum_src.find("Int").value()
    var enum_new = _apply_edit(enum_src, ep, ep + 3, "Float64")
    var er = reparse_edit(enum_old, enum_src, ep, ep + 3, "Float64")
    var ef = parse_source(enum_new, PARSE_STRUCTURED)
    assert_false(er.did_fallback, "enum edit must use block splice")
    assert_true(er.tree.render_bytes_eq(enum_new), "enum reparse roundtrip")
    assert_true(trees_equal(er.tree, ef), "enum reparse trees_equal")
    assert_true(_diags_equal(er.tree, ef), "enum reparse diags equal")
    assert_false(er.tree.has_errors(), "enum reparse must not set has_errors")
    var ev_r = EnumDef.cast(er.tree.arena[], _find_first(er.tree.arena[], er.tree.root, SyntaxKind.DECL_ENUM).value()).value()
    assert_equal(len(ev_r.variants(er.tree.arena[])), 2, "enum variants preserved")
    var fi1 = FileId(10)
    var i_er = StringInterner()
    var i_ef = StringInterner()
    var it_er = extract_item_tree_from_tree(fi1, er.tree, i_er)
    var it_ef = extract_item_tree_from_tree(fi1, ef, i_ef)
    assert_equal(len(it_er), len(it_ef), "enum ItemTree len")
    assert_equal(it_er.tree_hash, it_ef.tree_hash, "enum ItemTree hash")

    var enum_arena = enum_old.arena[].copy()
    var eip = reparse_edit_in_place(
        enum_arena, enum_old.root, enum_src, ep, ep + 3, "Float64", PARSE_STRUCTURED
    )
    assert_false(eip.did_fallback, "enum in-place must use block splice")
    assert_equal(enum_arena.render(eip.root), enum_new, "enum in-place roundtrip")
    assert_equal(
        enum_arena.child_flags(eip.root) & FLAG_HAS_ERROR,
        UInt16(0),
        "enum in-place must not set FLAG_HAS_ERROR",
    )

    # Fix 1: __union incremental reparse + in-place
    var union_src = "__union Val:\n    case i(Int)\n    case s(String)\n"
    var union_old = parse_source(union_src, PARSE_STRUCTURED)
    var up = union_src.find("Int").value()
    var union_new = _apply_edit(union_src, up, up + 3, "Float64")
    var ur = reparse_edit(union_old, union_src, up, up + 3, "Float64")
    var uf = parse_source(union_new, PARSE_STRUCTURED)
    assert_false(ur.did_fallback, "union edit must use block splice")
    assert_true(trees_equal(ur.tree, uf), "union reparse trees_equal")
    assert_true(_diags_equal(ur.tree, uf), "union reparse diags equal")
    assert_false(ur.tree.has_errors(), "union reparse must not set has_errors")
    var uv_r = UnionDef.cast(ur.tree.arena[], _find_first(ur.tree.arena[], ur.tree.root, SyntaxKind.DECL_UNION).value()).value()
    assert_equal(len(uv_r.variants(ur.tree.arena[])), 2, "union variants preserved")

    var u_arena = union_old.arena[].copy()
    var uip = reparse_edit_in_place(
        u_arena, union_old.root, union_src, up, up + 3, "Float64", PARSE_STRUCTURED
    )
    assert_false(uip.did_fallback)
    assert_equal(u_arena.render(uip.root), union_new)
    assert_equal(
        u_arena.child_flags(uip.root) & FLAG_HAS_ERROR,
        UInt16(0),
        "union in-place must not set FLAG_HAS_ERROR",
    )

    # Fix 1: nested type diagnostics preserved in struct, trait, and def reparses
    var struct_src = "struct S:\n    var x: Int\n"
    var s_old = parse_source(struct_src, PARSE_STRUCTURED)
    var sp = struct_src.find("var x: Int").value()
    var s_rep = "enum E:\n        case a"
    var s_new = _apply_edit(struct_src, sp, sp + 10, s_rep)
    var sr = reparse_edit(s_old, struct_src, sp, sp + 10, s_rep)
    var sf = parse_source(s_new, PARSE_STRUCTURED)
    assert_true(trees_equal(sr.tree, sf), "struct nested enum trees_equal")
    assert_true(_diags_equal(sr.tree, sf), "struct nested enum diags equal")
    assert_equal(len(sr.tree.diagnostics[]), 1)
    assert_equal(sr.tree.diagnostics[][0].code, "E-PARSE-NESTED-TYPE")

    var trait_src = "trait T:\n    def m(self)\n"
    var t_old = parse_source(trait_src, PARSE_STRUCTURED)
    var tp = trait_src.find("def m(self)").value()
    var t_rep = "struct Inner:\n        var a: Int"
    var t_new = _apply_edit(trait_src, tp, tp + 11, t_rep)
    var tr = reparse_edit(t_old, trait_src, tp, tp + 11, t_rep)
    var tf = parse_source(t_new, PARSE_STRUCTURED)
    assert_true(trees_equal(tr.tree, tf), "trait nested struct trees_equal")
    assert_true(_diags_equal(tr.tree, tf), "trait nested struct diags equal")
    assert_equal(len(tr.tree.diagnostics[]), 1)
    assert_equal(tr.tree.diagnostics[][0].code, "E-PARSE-NESTED-IN-TRAIT")

    var fn_src = "def f():\n    var x = 1\n"
    var fn_old = parse_source(fn_src, PARSE_STRUCTURED)
    var fp = fn_src.find("var x = 1").value()
    var fn_rep = "enum E:\n        case a"
    var fn_new = _apply_edit(fn_src, fp, fp + 9, fn_rep)
    var fnr = reparse_edit(fn_old, fn_src, fp, fp + 9, fn_rep)
    var fnf = parse_source(fn_new, PARSE_STRUCTURED)
    assert_true(trees_equal(fnr.tree, fnf), "def nested enum trees_equal")
    assert_true(_diags_equal(fnr.tree, fnf), "def nested enum diags equal")
    assert_equal(len(fnr.tree.diagnostics[]), 1)
    assert_equal(fnr.tree.diagnostics[][0].code, "E-PARSE-NESTED-TYPE")

    # Fix 9: multi-line trailing trivia preserves FLAG_HAS_TAB on line 2+
    var tab_src = (
        "struct S:\n"
        "    def f1(self):\n"
        "        var x = (1\n"
        "        var y = 2\n"
        "    # c0\n"
        "\t# tab\n"
        "    def f2(self):\n"
        "        return 2\n"
    )
    var tab_old = parse_source(tab_src, PARSE_STRUCTURED)
    var tab_p = tab_src.find("var y = 2").value()
    var tab_new = _apply_edit(tab_src, tab_p, tab_p + 9, "var y = 2)")
    var tab_r = reparse_edit(tab_old, tab_src, tab_p, tab_p + 9, "var y = 2)")
    var tab_f = parse_source(tab_new, PARSE_STRUCTURED)
    assert_false(tab_r.did_fallback, "tab trailing trivia should region-splice")
    assert_true(tab_r.tree.render_bytes_eq(tab_new), "tab trailing trivia roundtrip")
    assert_true(trees_equal(tab_r.tree, tab_f), "tab trailing trivia trees_equal")
    var tg_opt = _find_first(tab_r.tree.arena[], tab_r.tree.root, SyntaxKind.TRIVIA_GROUP)
    assert_true(Bool(tg_opt), "must contain TRIVIA_GROUP")
    assert_true(
        (tab_r.tree.arena[].child_flags(tg_opt.value()) & FLAG_HAS_TAB) != 0,
        "TRIVIA_GROUP must preserve FLAG_HAS_TAB from line 2",
    )

    # Fix 11: OOB / negative / reversed reparse_edit and reparse_edit_in_place clamp safely
    var oob_src = "def f():\n    x = 1\n"
    var oob_old = parse_source(oob_src, PARSE_STRUCTURED)
    var r_past = reparse_edit(oob_old, oob_src, 100, 105, "a")
    assert_true(r_past.did_fallback)
    assert_equal(r_past.reason, "out_of_bounds")
    assert_equal(r_past.tree.render(), oob_src + "a")

    var r_neg = reparse_edit(oob_old, oob_src, -5, 2, "a")
    assert_true(r_neg.did_fallback)
    assert_equal(r_neg.reason, "out_of_bounds")
    assert_equal(r_neg.tree.render(), String("a", oob_src[byte=2:]))

    var r_rev = reparse_edit(oob_old, oob_src, 10, 2, "a")
    assert_true(r_rev.did_fallback)
    assert_equal(r_rev.reason, "out_of_bounds")
    assert_equal(
        r_rev.tree.render(), String(oob_src[byte=0:10], "a", oob_src[byte=10:])
    )

    var oob_arena = oob_old.arena[].copy()
    var ip_past = reparse_edit_in_place(
        oob_arena, oob_old.root, oob_src, 100, 105, "a", PARSE_STRUCTURED
    )
    assert_true(ip_past.did_fallback)
    assert_equal(oob_arena.render(ip_past.root), oob_src + "a")


def test_m1_r2_block_and_expr_depth_consistency() raises:
    # Fix 2: nested if and def blocks hit MAX_STRUCTURED_BLOCK_DEPTH=256 cleanly
    var if_blk = String("")
    for d in range(300):
        if_blk += _repeat(" ", d) + "if True:\n"
    if_blk += _repeat(" ", 300) + "pass\n"
    var t_if = _parse_rt(if_blk)
    assert_true(t_if.tree.has_errors())
    assert_true(t_if.has_diag_code("E_EXPR_TOO_DEEP"))

    var def_blk = String("")
    for d in range(300):
        def_blk += _repeat(" ", d) + "def f():\n"
    def_blk += _repeat(" ", 300) + "pass\n"
    var t_def = _parse_rt(def_blk)
    assert_true(t_def.tree.has_errors())
    assert_true(t_def.has_diag_code("E_EXPR_TOO_DEEP"))

    # Moderate nesting (20) parses cleanly without depth error
    var ok_blk = String("")
    for d in range(20):
        ok_blk += _repeat(" ", d) + "if True:\n"
    ok_blk += _repeat(" ", 20) + "pass\n"
    var t_ok = _parse_rt(ok_blk)
    assert_false(t_ok.tree.has_errors())

    # Fix 3: consistent d=998 -> False, d=999 -> True across expression/type constructs
    var constructs = List[Tuple[String, String, String, String]]()
    constructs.append(("paren", "(", "1", ")"))
    constructs.append(("list", "[", "1", "]"))
    constructs.append(("set", "{", "1", "}"))
    constructs.append(("dict", "{1: ", "1", "}"))
    constructs.append(("call", "f(", "1", ")"))
    constructs.append(("subscript", "a[", "1", "]"))
    constructs.append(("param_list", "fn(x: ", "Int", ")"))
    constructs.append(("conformance", "struct S(", "T", "):\n    pass\n"))
    constructs.append(("lambda", "lambda: ", "1", ""))
    constructs.append(("fn_type", "fn() -> ", "Int", ""))

    for ci in range(len(constructs)):
        var nm = constructs[ci][0]
        var pre = constructs[ci][1]
        var mid = constructs[ci][2]
        var suf = constructs[ci][3]
        if nm == "conformance":
            var s998 = "struct S(" + _repeat("A[", 998) + "T" + _repeat("]", 998) + "):\n    pass\n"
            var s999 = "struct S(" + _repeat("A[", 999) + "T" + _repeat("]", 999) + "):\n    pass\n"
            assert_false(
                _parse_rt(s998).has_diag_code("E_EXPR_TOO_DEEP"),
                "conformance d=998 must not trip",
            )
            assert_true(
                _parse_rt(s999).has_diag_code("E_EXPR_TOO_DEEP"),
                "conformance d=999 must trip",
            )
        else:
            var lead = "var t = " if (nm == "param_list" or nm == "fn_type") else ""
            var s998 = lead + _repeat(pre, 998) + mid + _repeat(suf, 998) + "\n"
            var s999 = lead + _repeat(pre, 999) + mid + _repeat(suf, 999) + "\n"
            var t998 = _parse_rt(s998)
            assert_false(
                t998.has_diag_code("E_EXPR_TOO_DEEP"),
                String(nm, " d=998 must not trip"),
            )
            assert_equal(
                len(t998.tree.diagnostics[]),
                0,
                String(nm, " d=998 must have 0 diagnostics"),
            )
            assert_true(
                _parse_rt(s999).has_diag_code("E_EXPR_TOO_DEEP"),
                String(nm, " d=999 must trip"),
            )


def test_m1_r2_grammar_and_views_regressions() raises:
    # Fix 4: lambda params stop before ':' and ',' (no TYPE_ANNOTATION; comps preserved)
    var tl = _parse_rt("x = lambda a: a + 1\n")
    assert_false(tl.tree.has_errors())
    assert_equal(tl.count(SyntaxKind.TYPE_ANNOTATION), 0, "lambda has no TYPE_ANNOTATION")
    var lam = tl.find(SyntaxKind.LAMBDA_EXPR).value()
    assert_true(_has_direct_child_kind(tl.tree.arena[], lam, SyntaxKind.COLON))
    assert_true(_has_direct_child_kind(tl.tree.arena[], lam, SyntaxKind.BINARY_EXPR))

    var tlc = _parse_rt("x = [lambda a: a for a in xs]\n")
    assert_false(tlc.tree.has_errors())
    var lcomp = tlc.find(SyntaxKind.LIST_COMP).value()
    assert_true(_has_direct_child_kind(tlc.tree.arena[], lcomp, SyntaxKind.COMP_CLAUSE))
    assert_equal(tlc.count(SyntaxKind.TYPE_ANNOTATION), 0)

    var tsc = _parse_rt("x = {lambda z: z for z in zs}\n")
    assert_false(tsc.tree.has_errors())
    var scomp = tsc.find(SyntaxKind.SET_COMP).value()
    assert_true(_has_direct_child_kind(tsc.tree.arena[], scomp, SyntaxKind.COMP_CLAUSE))
    assert_equal(tsc.count(SyntaxKind.DICT_EXPR), 0)

    var tsub = _parse_rt("x = a[lambda z: z]\n")
    assert_false(tsub.tree.has_errors())
    assert_equal(tsub.count(SyntaxKind.SLICE_EXPR), 0)
    assert_true(_has_direct_child_kind(tsub.tree.arena[], tsub.find(SyntaxKind.LAMBDA_EXPR).value(), SyntaxKind.COLON))

    var td = _parse_rt("x = {lambda z: z: 1}\n")
    assert_false(td.tree.has_errors())
    assert_equal(td.count(SyntaxKind.DICT_EXPR), 1)
    assert_equal(td.count(SyntaxKind.DICT_ITEM), 1)

    var ts2 = _parse_rt("x = {lambda a, b: a + b}\n")
    assert_false(ts2.tree.has_errors())
    assert_equal(ts2.count(SyntaxKind.SET_EXPR), 1)
    assert_equal(ts2.count(SyntaxKind.DICT_EXPR), 0)
    assert_true(_has_direct_child_kind(ts2.tree.arena[], ts2.find(SyntaxKind.LAMBDA_EXPR).value(), SyntaxKind.BINARY_EXPR))

    # Fix 5: starred expressions in for, comprehension, and ternary call arg
    var tfor = _parse_rt("for *rest in xs:\n    pass\n")
    assert_equal(len(tfor.tree.diagnostics[]), 0, "for *rest in xs: 0 diags")
    assert_true(_has_direct_child_kind(tfor.tree.arena[], tfor.find(SyntaxKind.FOR_STMT).value(), SyntaxKind.KW_IN))
    assert_equal(tfor.count(SyntaxKind.COMPARE_EXPR), 0)

    var tcomp = _parse_rt("var z = [x for head, *tail in xs]\n")
    assert_equal(len(tcomp.tree.diagnostics[]), 0, "[x for head, *tail in xs] 0 diags")
    assert_true(_has_direct_child_kind(tcomp.tree.arena[], tcomp.find(SyntaxKind.COMP_CLAUSE).value(), SyntaxKind.KW_IN))
    assert_equal(tcomp.count(SyntaxKind.COMPARE_EXPR), 0)

    var tst = _parse_rt("f(*a if c else b)\n")
    assert_false(tst.tree.has_errors())
    var st_node = tst.find(SyntaxKind.STARRED_EXPR).value()
    assert_true(_has_direct_child_kind(tst.tree.arena[], st_node, SyntaxKind.TERNARY_EXPR))

    # Fix 6: x^ not in s and x^not in s
    var tn1 = _parse_rt("var r = x^ not in s\n")
    assert_false(tn1.tree.has_errors())
    assert_equal(tn1.count(SyntaxKind.TRANSFER_EXPR), 1)
    assert_equal(tn1.count(SyntaxKind.COMPARE_EXPR), 1)
    assert_equal(tn1.count(SyntaxKind.BINARY_EXPR), 0)

    var tn2 = _parse_rt("var r = x^not in s\n")
    assert_false(tn2.tree.has_errors())
    assert_equal(tn2.count(SyntaxKind.TRANSFER_EXPR), 1)
    assert_equal(tn2.count(SyntaxKind.COMPARE_EXPR), 1)
    assert_equal(tn2.count(SyntaxKind.BINARY_EXPR), 0)

    # Fix 7: bare return followed by postfix x^ does not swallow next line y
    var tr = _parse_rt("def f():\n    return\n        x^\n        y\n")
    assert_false(tr.tree.has_errors())
    var blk = tr.find(SyntaxKind.BLOCK).value()
    var bkids = _non_trivia_children(tr.tree.arena[], blk)
    assert_equal(len(bkids), 2, "return x^ and y must be separate STMT_LINEs")
    assert_true(_has_direct_child_kind(tr.tree.arena[], bkids[0], SyntaxKind.RETURN_STMT))
    assert_true(_has_direct_child_kind(tr.tree.arena[], bkids[1], SyntaxKind.EXPR_STMT))

    var tr_xor = _parse_rt("def f():\n    return\n        a ^\n        b\n")
    assert_false(tr_xor.tree.has_errors())
    var bxkids = _non_trivia_children(tr_xor.tree.arena[], tr_xor.find(SyntaxKind.BLOCK).value())
    assert_equal(len(bxkids), 1, "binary XOR continuation stays single STMT_LINE")
    assert_equal(tr_xor.count(SyntaxKind.BINARY_EXPR), 1)

    # Fix 8: multiline where / raises headers and missing-colon abi = 1
    assert_false(_parse_rt("def f() where\n    True:\n    pass\n").tree.has_errors())
    assert_false(_parse_rt("def f() raises\n    MyErr:\n    pass\n").tree.has_errors())
    assert_false(_parse_rt("def f() where\n    A == B,\n    C == D:\n    pass\n").tree.has_errors())
    assert_false(_parse_rt("def f()\n    where A == B,\n    C == D:\n    pass\n").tree.has_errors())
    var tabi = _parse_rt("def f()\nabi = 1\n")
    assert_equal(tabi.count(SyntaxKind.ASSIGN_STMT), 1)
    assert_equal(tabi.count(SyntaxKind.EFFECT_CLAUSE), 0)

    # Fix 10: ;-inline var / comptime / alias reuse _parse_var_like_header
    var tic = _parse_rt("pass; comptime Foo[T: Copyable] where True = T\n")
    assert_false(tic.tree.has_errors())
    var ic_hdr = _find_first(tic.tree.arena[], tic.find(SyntaxKind.DECL_COMPTIME).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tic.tree.arena[], ic_hdr, SyntaxKind.PARAM_LIST))
    assert_true(_has_direct_child_kind(tic.tree.arena[], ic_hdr, SyntaxKind.WHERE_CLAUSE))
    assert_true(_has_direct_child_kind(tic.tree.arena[], ic_hdr, SyntaxKind.EQUAL))

    var tiv = _parse_rt("pass; var a, b = 1, 2\n")
    assert_false(tiv.tree.has_errors())
    var iv_hdr = _find_first(tiv.tree.arena[], tiv.find(SyntaxKind.DECL_VAR).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tiv.tree.arena[], iv_hdr, SyntaxKind.COMMA))
    assert_true(_has_direct_child_kind(tiv.tree.arena[], iv_hdr, SyntaxKind.TUPLE_EXPR))

    var tim = _parse_rt("pass; var x: = 1\n")
    assert_true(tim.has_diag_code("E-PARSE-EXPECTED-TYPE"))
    var im_hdr = _find_first(tim.tree.arena[], tim.find(SyntaxKind.DECL_VAR).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tim.tree.arena[], im_hdr, SyntaxKind.MISSING))

    # Fix 12: ParamItem.convention_node and CaseBinding.scrutinee
    var tmut = _parse_rt("def f(mut: Int):\n    pass\n")
    var pi = ParamItem.cast(tmut.tree.arena[], tmut.find(SyntaxKind.PARAM_ITEM).value()).value()
    assert_false(Bool(pi.convention_node(tmut.tree.arena[])), "mut: Int is param name, not convention")
    assert_equal(pi.name(tmut.tree.arena[]), "mut")

    var tcb1 = _parse_rt("def f():\n    if case .some(x) =:\n        pass\n")
    var cb1 = CaseBinding.cast(tcb1.tree.arena[], tcb1.find(SyntaxKind.CASE_BINDING).value()).value()
    assert_false(Bool(cb1.scrutinee(tcb1.tree.arena[])), "malformed if case =: has no scrutinee")

    var tcb2 = _parse_rt("def f():\n    if case .some(x):\n        pass\n")
    var cb2 = CaseBinding.cast(tcb2.tree.arena[], tcb2.find(SyntaxKind.CASE_BINDING).value()).value()
    assert_false(Bool(cb2.scrutinee(tcb2.tree.arena[])), "malformed if case without = has no scrutinee")

    # Exact parent->child nesting check: RETURN_STMT directly contains FN_TYPE_EXPR
    var trf = _parse_rt("def f():\n    return\n        fn(Int) -> Int\n")
    assert_false(trf.tree.has_errors())
    var ret_node = _find_last_kind(trf.tree.arena[], trf.tree.root, SyntaxKind.RETURN_STMT).value()
    assert_true(_has_direct_child_kind(trf.tree.arena[], ret_node, SyntaxKind.FN_TYPE_EXPR))


def test_m1_r3_regressions() raises:
    # C1: lambda_depth tracking in set/subscript/comprehensions
    var ts_lam = _parse_rt("x = {lambda a=lambda b: b: a}\n")
    assert_false(ts_lam.tree.has_errors())
    assert_equal(ts_lam.count(SyntaxKind.SET_EXPR), 1)
    assert_equal(ts_lam.count(SyntaxKind.DICT_EXPR), 0)
    assert_equal(ts_lam.count(SyntaxKind.DICT_ITEM), 0)

    var ts_lam3 = _parse_rt("x = {lambda a=lambda b=lambda c: c: b: a}\n")
    assert_false(ts_lam3.tree.has_errors())
    assert_equal(ts_lam3.count(SyntaxKind.SET_EXPR), 1)
    assert_equal(ts_lam3.count(SyntaxKind.DICT_EXPR), 0)

    var td_lam = _parse_rt("x = {lambda a=lambda b: b: a: 1}\n")
    assert_false(td_lam.tree.has_errors())
    assert_equal(td_lam.count(SyntaxKind.DICT_EXPR), 1)
    assert_equal(td_lam.count(SyntaxKind.DICT_ITEM), 1)

    var tsub_lam = _parse_rt("x = s[lambda a=lambda b: b: a]\n")
    assert_false(tsub_lam.tree.has_errors())
    assert_equal(tsub_lam.count(SyntaxKind.SLICE_EXPR), 0)
    assert_equal(tsub_lam.count(SyntaxKind.LAMBDA_EXPR), 2)

    var tlc_lam = _parse_rt("x = [lambda a, b: a + b for a in xs]\n")
    assert_false(tlc_lam.tree.has_errors())
    assert_equal(tlc_lam.count(SyntaxKind.LIST_COMP), 1)
    assert_equal(tlc_lam.count(SyntaxKind.LIST_EXPR), 0)
    assert_equal(tlc_lam.count(SyntaxKind.COMP_CLAUSE), 1)

    var tsc_lam = _parse_rt("x = {lambda a=lambda b: b: a for a in xs}\n")
    assert_false(tsc_lam.tree.has_errors())
    assert_equal(tsc_lam.count(SyntaxKind.SET_COMP), 1)
    assert_equal(tsc_lam.count(SyntaxKind.DICT_COMP), 0)

    # C2: multiline comptime / alias trailing `where\n`
    var tcw = _parse_rt("comptime X[T: Copyable] where\n    True = T\n")
    assert_false(tcw.tree.has_errors())
    assert_equal(tcw.count(SyntaxKind.DECL_COMPTIME), 1)
    assert_equal(tcw.count(SyntaxKind.ASSIGN_STMT), 0)
    var cw_hdr = _find_first(tcw.tree.arena[], tcw.find(SyntaxKind.DECL_COMPTIME).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tcw.tree.arena[], cw_hdr, SyntaxKind.WHERE_CLAUSE))
    assert_true(_has_direct_child_kind(tcw.tree.arena[], cw_hdr, SyntaxKind.EQUAL))

    var tcw2 = _parse_rt("comptime Z[T: Copyable] where\n    A == B,\n    C == D = T\n")
    assert_false(tcw2.tree.has_errors())
    assert_equal(tcw2.count(SyntaxKind.DECL_COMPTIME), 1)
    assert_equal(tcw2.count(SyntaxKind.ASSIGN_STMT), 0)
    assert_equal(tcw2.count(SyntaxKind.WHERE_ITEM), 2)

    var taw = _parse_rt("alias Y[T: Copyable] where\n    True = T\n")
    assert_false(taw.tree.has_errors())
    assert_equal(taw.count(SyntaxKind.DECL_ALIAS), 1)
    assert_equal(taw.count(SyntaxKind.ASSIGN_STMT), 0)
    var aw_hdr = _find_first(taw.tree.arena[], taw.find(SyntaxKind.DECL_ALIAS).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(taw.tree.arena[], aw_hdr, SyntaxKind.WHERE_CLAUSE))
    assert_true(_has_direct_child_kind(taw.tree.arena[], aw_hdr, SyntaxKind.EQUAL))

    # C3: missing-colon headers must not swallow indented decl/stmt starters
    var trd = _parse_rt("def f() raises\n    def g():\n        pass\n")
    assert_equal(trd.count(SyntaxKind.DECL_FUNC), 2)
    assert_equal(trd.count(SyntaxKind.RAISES_CLAUSE), 0)
    assert_true(trd.has_diag_code("E-PARSE-EXPECTED-COLON"))

    var twp = _parse_rt("def f() where\n    A == B,\n    pass\n")
    assert_equal(twp.count(SyntaxKind.DECL_FUNC), 1)
    assert_equal(twp.count(SyntaxKind.WHERE_ITEM), 1)
    assert_equal(twp.count(SyntaxKind.PASS_STMT), 1)
    assert_true(twp.has_diag_code("E-PARSE-EXPECTED-COLON"))

    var trr = _parse_rt("def f() raises\n    return 1\n")
    assert_equal(trr.count(SyntaxKind.RAISES_CLAUSE), 0)
    assert_equal(trr.count(SyntaxKind.RETURN_STMT), 1)
    assert_true(trr.has_diag_code("E-PARSE-EXPECTED-COLON"))

    var twd = _parse_rt("def f() where\n    A == B,\n    def g():\n        pass\n")
    assert_equal(twd.count(SyntaxKind.DECL_FUNC), 2)
    assert_equal(twd.count(SyntaxKind.WHERE_ITEM), 1)
    assert_true(twd.has_diag_code("E-PARSE-EXPECTED-COLON"))

    var tad = _parse_rt("def f() ->\n    def g():\n        pass\n")
    assert_equal(tad.count(SyntaxKind.DECL_FUNC), 2)
    assert_true(tad.has_diag_code("E-PARSE-EXPECTED-COLON"))

    # Valid multiline continuations must still work
    var tok_fn = _parse_rt("def f() ->\n    fn(Int) -> Int:\n    pass\n")
    assert_false(tok_fn.tree.has_errors(), "tok_fn no errors")
    assert_equal(tok_fn.count(SyntaxKind.RETURN_CLAUSE), 2, "tok_fn outer + inner RETURN_CLAUSE")
    assert_equal(tok_fn.count(SyntaxKind.FN_TYPE_EXPR), 1, "tok_fn FN_TYPE_EXPR")
    var fn_hdr = _find_first(tok_fn.tree.arena[], tok_fn.find(SyntaxKind.DECL_FUNC).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tok_fn.tree.arena[], fn_hdr, SyntaxKind.RETURN_CLAUSE), "tok_fn HEADER has RETURN_CLAUSE")
    var outer_ret = _find_first(tok_fn.tree.arena[], fn_hdr, SyntaxKind.RETURN_CLAUSE).value()
    assert_true(_has_direct_child_kind(tok_fn.tree.arena[], outer_ret, SyntaxKind.FN_TYPE_EXPR), "tok_fn RETURN_CLAUSE has FN_TYPE_EXPR")

    var tok_r = _parse_rt("def f() raises\n    MyErr:\n    pass\n")
    assert_false(tok_r.tree.has_errors(), "tok_r no errors")
    assert_equal(tok_r.count(SyntaxKind.RAISES_CLAUSE), 1, "tok_r RAISES_CLAUSE")

    var tok_w = _parse_rt("def f() where\n    A == B,\n    C == D:\n    pass\n")
    assert_false(tok_w.tree.has_errors(), "tok_w no errors")
    assert_equal(tok_w.count(SyntaxKind.WHERE_CLAUSE), 1, "tok_w WHERE_CLAUSE")
    assert_equal(tok_w.count(SyntaxKind.WHERE_ITEM), 2, "tok_w WHERE_ITEM")

    # C4: _p_where_clause stops at `->` and `raises`
    var tw_ret = _parse_rt("def f() where True -> Int:\n    pass\n")
    assert_false(tw_ret.tree.has_errors(), "tw_ret no errors")
    assert_equal(tw_ret.count(SyntaxKind.WHERE_CLAUSE), 1, "tw_ret WHERE_CLAUSE")
    assert_equal(tw_ret.count(SyntaxKind.WHERE_ITEM), 1, "tw_ret WHERE_ITEM")
    assert_equal(tw_ret.count(SyntaxKind.RETURN_CLAUSE), 1, "tw_ret RETURN_CLAUSE")
    var tw_ret_hdr = _find_first(tw_ret.tree.arena[], tw_ret.find(SyntaxKind.DECL_FUNC).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tw_ret.tree.arena[], tw_ret_hdr, SyntaxKind.WHERE_CLAUSE), "tw_ret HEADER has WHERE_CLAUSE")
    assert_true(_has_direct_child_kind(tw_ret.tree.arena[], tw_ret_hdr, SyntaxKind.RETURN_CLAUSE), "tw_ret HEADER has RETURN_CLAUSE")

    var tw_ml_ret = _parse_rt("def f() where\n    True,\n    False\n    -> Int:\n    pass\n")
    assert_false(tw_ml_ret.tree.has_errors(), "tw_ml_ret no errors")
    assert_equal(tw_ml_ret.count(SyntaxKind.WHERE_CLAUSE), 1, "tw_ml_ret WHERE_CLAUSE")
    assert_equal(tw_ml_ret.count(SyntaxKind.WHERE_ITEM), 2, "tw_ml_ret WHERE_ITEM")
    assert_equal(tw_ml_ret.count(SyntaxKind.RETURN_CLAUSE), 1, "tw_ml_ret RETURN_CLAUSE")

    var tw_rai = _parse_rt("def f() where True raises MyErr:\n    pass\n")
    assert_false(tw_rai.tree.has_errors(), "tw_rai no errors")
    assert_equal(tw_rai.count(SyntaxKind.WHERE_CLAUSE), 1, "tw_rai WHERE_CLAUSE")
    assert_equal(tw_rai.count(SyntaxKind.WHERE_ITEM), 1, "tw_rai WHERE_ITEM")
    assert_equal(tw_rai.count(SyntaxKind.RAISES_CLAUSE), 1, "tw_rai RAISES_CLAUSE")
    var tw_rai_hdr = _find_first(tw_rai.tree.arena[], tw_rai.find(SyntaxKind.DECL_FUNC).value(), SyntaxKind.HEADER).value()
    assert_true(_has_direct_child_kind(tw_rai.tree.arena[], tw_rai_hdr, SyntaxKind.WHERE_CLAUSE), "tw_rai HEADER has WHERE_CLAUSE")
    assert_true(_has_direct_child_kind(tw_rai.tree.arena[], tw_rai_hdr, SyntaxKind.RAISES_CLAUSE), "tw_rai HEADER has RAISES_CLAUSE")

    # Medium KW_REF: bare `ref` convention and `ref: Int` param name
    var tr1 = _parse_rt("def f(ref x: Int):\n    pass\n")
    assert_false(tr1.tree.has_errors(), "tr1 no errors")
    var pr1 = ParamItem.cast(tr1.tree.arena[], tr1.find(SyntaxKind.PARAM_ITEM).value()).value()
    var c1 = pr1.convention_node(tr1.tree.arena[])
    assert_true(Bool(c1), "ref x: Int must expose KW_REF convention")
    assert_equal(tr1.tree.arena[].child_kind(c1.value()), SyntaxKind.KW_REF, "tr1 conv is KW_REF")
    assert_equal(pr1.name(tr1.tree.arena[]), "x", "tr1 name is x")

    var tr2 = _parse_rt("def iter(ref self):\n    pass\n")
    assert_false(tr2.tree.has_errors(), "tr2 no errors")
    var pr2 = ParamItem.cast(tr2.tree.arena[], tr2.find(SyntaxKind.PARAM_ITEM).value()).value()
    var c2 = pr2.convention_node(tr2.tree.arena[])
    assert_true(Bool(c2), "ref self must expose KW_REF convention")
    assert_equal(tr2.tree.arena[].child_kind(c2.value()), SyntaxKind.KW_REF, "tr2 conv is KW_REF")
    assert_equal(pr2.name(tr2.tree.arena[]), "self", "tr2 name is self")

    var tr3 = _parse_rt("def f(ref x):\n    pass\n")
    assert_false(tr3.tree.has_errors(), "tr3 no errors")
    var pr3 = ParamItem.cast(tr3.tree.arena[], tr3.find(SyntaxKind.PARAM_ITEM).value()).value()
    var c3 = pr3.convention_node(tr3.tree.arena[])
    assert_true(Bool(c3), "ref x must expose KW_REF convention")
    assert_equal(tr3.tree.arena[].child_kind(c3.value()), SyntaxKind.KW_REF, "tr3 conv is KW_REF")
    assert_equal(pr3.name(tr3.tree.arena[]), "x", "tr3 name is x")

    var tr4 = _parse_rt("def f(ref: Int):\n    pass\n")
    assert_false(tr4.tree.has_errors(), "tr4 no errors")
    var pr4 = ParamItem.cast(tr4.tree.arena[], tr4.find(SyntaxKind.PARAM_ITEM).value()).value()
    assert_false(Bool(pr4.convention_node(tr4.tree.arena[])), "ref: Int is param name, not convention")
    assert_equal(pr4.name(tr4.tree.arena[]), "ref", "tr4 name is ref")

    # Low cleanup: ParamItem.default_value skips MISSING
    var tdef = _parse_rt("def f(x: Int =):\n    pass\n")
    var pdef = ParamItem.cast(tdef.tree.arena[], tdef.find(SyntaxKind.PARAM_ITEM).value()).value()
    assert_false(Bool(pdef.default_value(tdef.tree.arena[])), "missing default value must return None")

    # Low cleanup: stray `=` rejected as prefix expression
    var tceq = _parse_rt("def f():\n    if case .some(x) = = opt:\n        pass\n")
    assert_true(tceq.has_diag_code("E-PARSE-EXPECTED-EXPR"), "if case = = opt emits E-PARSE-EXPECTED-EXPR")
    var cbeq = CaseBinding.cast(tceq.tree.arena[], tceq.find(SyntaxKind.CASE_BINDING).value()).value()
    assert_false(Bool(cbeq.scrutinee(tceq.tree.arena[])), "if case = = opt must not treat '=' as scrutinee")

    var taeq = _parse_rt("x = = 1\n")
    assert_true(taeq.has_diag_code("E-PARSE-EXPECTED-EXPR"), "x = = 1 emits E-PARSE-EXPECTED-EXPR")


def _assert_no_dup_diag_offsets(
    h: GreenTreeHolder, label: String
) raises:
    var n = len(h.tree.diagnostics[])
    for i in range(n):
        for j in range(i + 1, n):
            assert_true(
                h.tree.diagnostics[][i].start_byte
                != h.tree.diagnostics[][j].start_byte,
                String(
                    label,
                    " duplicate diagnostic offset ",
                    h.tree.diagnostics[][i].start_byte,
                    ": ",
                    h.tree.diagnostics[][i].message,
                    " vs ",
                    h.tree.diagnostics[][j].message,
                ),
            )


def _assert_decl_where_eq(
    src: String,
    decl_kind: SyntaxKind,
    expected_where_items: Int,
    label: String,
) raises:
    var h = _parse_rt(src)
    assert_false(h.tree.has_errors(), String(label, " must have no errors"))
    assert_equal(len(h.tree.diagnostics[]), 0, String(label, " diags == 0"))
    assert_equal(h.count(decl_kind), 1, String(label, " decl count"))
    assert_equal(h.count(SyntaxKind.ASSIGN_STMT), 0, String(label, " no ASSIGN_STMT"))
    assert_equal(h.count(SyntaxKind.STMT_LINE), 0, String(label, " no STMT_LINE"))
    assert_equal(
        h.count(SyntaxKind.WHERE_ITEM),
        expected_where_items,
        String(label, " WHERE_ITEM count"),
    )
    var hdr = _find_first(
        h.tree.arena[], h.find(decl_kind).value(), SyntaxKind.HEADER
    ).value()
    assert_true(
        _has_direct_child_kind(h.tree.arena[], hdr, SyntaxKind.WHERE_CLAUSE),
        String(label, " HEADER has WHERE_CLAUSE"),
    )
    assert_true(
        _has_direct_child_kind(h.tree.arena[], hdr, SyntaxKind.EQUAL),
        String(label, " HEADER has direct EQUAL"),
    )


def test_m1_r4_regressions() raises:
    # 1. CRITICAL: malformed for / comptime for / async for with stray `=` must terminate cleanly
    var for_cases = List[String]()
    for_cases.append("for = in xs:\n    pass\n")
    for_cases.append("for a = b in xs:\n    pass\n")
    for_cases.append("for a = 1:\n    pass\n")
    for_cases.append("comptime for = in xs:\n    pass\n")
    for_cases.append("async for = in xs:\n    pass\n")
    for i in range(len(for_cases)):
        var fc = _parse_rt(for_cases[i])
        assert_true(fc.tree.has_errors(), String("for case ", i, " has_errors"))
        assert_true(
            fc.has_diag_code("E-PARSE-EXPECTED-EXPR"),
            String("for case ", i, " E-PARSE-EXPECTED-EXPR"),
        )
        _assert_no_dup_diag_offsets(fc, String("for case ", i))

    # 2. HIGH: subscript keyword args & keyword slices (Mojo 1.3.0)
    var kw_slice_cases = List[String]()
    kw_slice_cases.append("x = s[byte=0:5]\n")
    kw_slice_cases.append("x = s[byte = a : b]\n")
    kw_slice_cases.append("x = s[byte=:5]\n")
    kw_slice_cases.append("x = s[byte=0:]\n")
    kw_slice_cases.append("x = s[byte=0:10:2]\n")
    for i in range(len(kw_slice_cases)):
        var sc = _parse_rt(kw_slice_cases[i])
        assert_false(
            sc.tree.has_errors(), String("kw slice ", i, " has no errors")
        )
        assert_equal(
            len(sc.tree.diagnostics[]), 0, String("kw slice ", i, " diags == 0")
        )
        assert_equal(
            sc.count(SyntaxKind.KEYWORD_ARG),
            1,
            String("kw slice ", i, " KEYWORD_ARG"),
        )
        assert_equal(
            sc.count(SyntaxKind.SLICE_EXPR),
            1,
            String("kw slice ", i, " SLICE_EXPR"),
        )

    var kw_sub_cases = List[String]()
    kw_sub_cases.append("comptime T = Origin[mut=False]\n")
    kw_sub_cases.append(
        "struct RefBox[mut: Bool, //, origin: Origin[mut=mut]]:\n    pass\n"
    )
    kw_sub_cases.append(
        "def f[N: Int](x: SIMD[DType.float32, size=N]):\n    pass\n"
    )
    kw_sub_cases.append("ptr[unsafe_offset=i] = UInt8(0)\n")
    kw_sub_cases.append('x = external_call["open", c_int, num_fixed_args=2]()\n')
    for i in range(len(kw_sub_cases)):
        var kc = _parse_rt(kw_sub_cases[i])
        assert_false(
            kc.tree.has_errors(), String("kw sub ", i, " has no errors")
        )
        assert_equal(
            len(kc.tree.diagnostics[]), 0, String("kw sub ", i, " diags == 0")
        )
        assert_equal(
            kc.count(SyntaxKind.KEYWORD_ARG),
            1,
            String("kw sub ", i, " KEYWORD_ARG"),
        )

    # 3. Medium: single diagnostic & single MISSING per stray `=`
    var single_eq_cases = List[String]()
    single_eq_cases.append("x = ( = )\n")
    single_eq_cases.append("x = [ = ]\n")
    single_eq_cases.append("x = { = }\n")
    single_eq_cases.append("x = f( = )\n")
    single_eq_cases.append("x = s[ = ]\n")
    single_eq_cases.append("x = s[=]\n")
    single_eq_cases.append("x := = 1\n")
    single_eq_cases.append("y = (a := = 1)\n")
    for i in range(len(single_eq_cases)):
        var ec = _parse_rt(single_eq_cases[i])
        assert_equal(
            len(ec.tree.diagnostics[]),
            1,
            String("single eq ", i, " exactly 1 diag"),
        )
        assert_equal(
            ec.count(SyntaxKind.MISSING),
            1,
            String("single eq ", i, " exactly 1 MISSING"),
        )
        assert_true(
            ec.has_diag_code("E-PARSE-EXPECTED-EXPR"),
            String("single eq ", i, " E-PARSE-EXPECTED-EXPR"),
        )

    var multi_eq_cases = List[String]()
    multi_eq_cases.append("x = a[= : =]\n")
    multi_eq_cases.append("x = f(a = = 1)\n")
    multi_eq_cases.append("x = {a: =}\n")
    for i in range(len(multi_eq_cases)):
        var mc = _parse_rt(multi_eq_cases[i])
        assert_true(mc.tree.has_errors(), String("multi eq ", i, " has_errors"))
        _assert_no_dup_diag_offsets(mc, String("multi eq ", i))

    # Preserve case/guard/assign/param stray `=` behavior cleanly
    var tg = _parse_rt("def f():\n    guard case .some(x) = = opt else:\n        pass\n")
    assert_true(
        tg.has_diag_code("E-PARSE-EXPECTED-EXPR"),
        "guard case = = opt emits E-PARSE-EXPECTED-EXPR",
    )
    var gcb = CaseBinding.cast(
        tg.tree.arena[], tg.find(SyntaxKind.CASE_BINDING).value()
    ).value()
    assert_false(
        Bool(gcb.scrutinee(tg.tree.arena[])),
        "guard case = = opt scrutinee is None",
    )
    _assert_no_dup_diag_offsets(tg, "guard case = = opt")

    var tp = _parse_rt("def f(x = = 1):\n    pass\n")
    assert_true(
        tp.has_diag_code("E-PARSE-EXPECTED-EXPR"),
        "def f(x = = 1) emits E-PARSE-EXPECTED-EXPR",
    )
    var pp = ParamItem.cast(
        tp.tree.arena[], tp.find(SyntaxKind.PARAM_ITEM).value()
    ).value()
    assert_false(
        Bool(pp.default_value(tp.tree.arena[])),
        "def f(x = = 1) default_value is None",
    )
    _assert_no_dup_diag_offsets(tp, "def f(x = = 1)")

    # 4. C2a & C2b: multiline comptime/alias where continuations
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_nl_eq_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    and False = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_eq",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable]\n    where True\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_nl_where_nl_eq",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    A == B,\n    C == D\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        2,
        "ct_where_multi_eq_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    A == B\n    and C == D\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_multi_and_eq_nl",
    )
    _assert_decl_where_eq(
        "alias Y[T: Copyable] where\n    True\n    = T\n",
        SyntaxKind.DECL_ALIAS,
        1,
        "al_where_nl_eq_nl",
    )
    _assert_decl_where_eq(
        "alias Y[T: Copyable] where\n    True\n    and False = T\n",
        SyntaxKind.DECL_ALIAS,
        1,
        "al_where_and_eq",
    )
    _assert_decl_where_eq(
        "struct S:\n    comptime X[T: Copyable] where\n        True\n        = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "struct_nested_ct_where_nl_eq_nl",
    )

    var ct_neg_def = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    def f():\n        pass\n"
    )
    assert_equal(ct_neg_def.count(SyntaxKind.DECL_COMPTIME), 1, "ct_neg_def CT")
    assert_equal(ct_neg_def.count(SyntaxKind.DECL_FUNC), 1, "ct_neg_def FN")

    var ct_neg_assign = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    y = 2\n"
    )
    assert_equal(
        ct_neg_assign.count(SyntaxKind.DECL_COMPTIME), 1, "ct_neg_assign CT"
    )
    assert_equal(
        ct_neg_assign.count(SyntaxKind.ASSIGN_STMT), 1, "ct_neg_assign ASSIGN"
    )

    # 5. C3a (__mlir_region starter) & C3b (prev_ends_arrow assign/semi guard)
    var c3a_raises = _parse_rt(
        "def f() raises\n    __mlir_region foo:\n        pass\n"
    )
    assert_equal(
        c3a_raises.count(SyntaxKind.RAISES_CLAUSE),
        0,
        "c3a_raises no RAISES_CLAUSE",
    )
    assert_true(
        c3a_raises.has_diag_code("E-PARSE-EXPECTED-COLON"),
        "c3a_raises missing colon",
    )

    var c3a_where = _parse_rt(
        "def f() where\n    A == B,\n    __mlir_region foo:\n        pass\n"
    )
    assert_equal(
        c3a_where.count(SyntaxKind.WHERE_ITEM), 1, "c3a_where single WHERE_ITEM"
    )
    assert_true(
        c3a_where.has_diag_code("E-PARSE-EXPECTED-COLON"),
        "c3a_where missing colon",
    )

    var c3b_arrow = _parse_rt("def f() ->\n    x = 1\n")
    assert_equal(
        c3b_arrow.count(SyntaxKind.ASSIGN_STMT),
        1,
        "c3b_arrow x = 1 stays ASSIGN_STMT",
    )
    assert_true(
        c3b_arrow.has_diag_code("E-PARSE-EXPECTED-COLON"),
        "c3b_arrow missing colon",
    )


def test_m1_r5_regressions() raises:
    # 1. C2-ext1: trailing `and`/`or` inside multiline comptime/alias `where`
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    and\n    False\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_split_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    or\n    False\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_or_split_nl",
    )
    _assert_decl_where_eq(
        "alias Y[T: Copyable] where\n    True\n    and\n    False\n    = T\n",
        SyntaxKind.DECL_ALIAS,
        1,
        "al_where_and_split_nl",
    )
    _assert_decl_where_eq(
        "alias Y[T: Copyable] where\n    True\n    or\n    False\n    = T\n",
        SyntaxKind.DECL_ALIAS,
        1,
        "al_where_or_split_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    and  # trailing\n    False\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_comment_split_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where True and\n    False = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_inline_and_nl_eq",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    and\n    False\n    =\n    T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_split_and_eq_split",
    )

    var neg_and_def = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    and\n    def f():\n        pass\n"
    )
    assert_equal(neg_and_def.count(SyntaxKind.DECL_COMPTIME), 1, "neg_and_def CT")
    assert_equal(neg_and_def.count(SyntaxKind.DECL_FUNC), 1, "neg_and_def FN")
    assert_true(neg_and_def.tree.has_errors(), "neg_and_def has_errors")

    # 2. C2-ext2: trailing `=` onto indented RHS line for comptime/alias
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    =\n    T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_eq_nl_val",
    )
    _assert_decl_where_eq(
        "alias Y[T: Copyable] where\n    True\n    =\n    T\n",
        SyntaxKind.DECL_ALIAS,
        1,
        "al_where_eq_nl_val",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    =  # eq\n    # rhs comment\n    T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_eq_comment_nl_val",
    )

    var ct_eq_then_y = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    =\n    T\n    y = 2\n"
    )
    assert_equal(ct_eq_then_y.count(SyntaxKind.DECL_COMPTIME), 1, "ct_eq_then_y CT")
    assert_equal(ct_eq_then_y.count(SyntaxKind.ASSIGN_STMT), 1, "ct_eq_then_y ASSIGN")
    assert_equal(ct_eq_then_y.count(SyntaxKind.WHERE_CLAUSE), 1, "ct_eq_then_y WHERE")
    var ct_eq_hdr = _find_first(
        ct_eq_then_y.tree.arena[],
        ct_eq_then_y.find(SyntaxKind.DECL_COMPTIME).value(),
        SyntaxKind.HEADER,
    ).value()
    assert_true(
        _has_direct_child_kind(
            ct_eq_then_y.tree.arena[], ct_eq_hdr, SyntaxKind.EQUAL
        ),
        "ct_eq_then_y HEADER has direct EQUAL",
    )

    var struct_ct_eq_y = _parse_rt(
        "struct S:\n    comptime X[T: Copyable] where\n        True\n        =\n        T\n    y = 2\n"
    )
    assert_false(struct_ct_eq_y.tree.has_errors(), "struct_ct_eq_y no errors")
    assert_equal(struct_ct_eq_y.count(SyntaxKind.DECL_COMPTIME), 1, "struct_ct_eq_y CT")
    assert_equal(struct_ct_eq_y.count(SyntaxKind.ASSIGN_STMT), 1, "struct_ct_eq_y ASSIGN")

    var neg_eq_def = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    =\n    def f():\n        pass\n"
    )
    assert_equal(neg_eq_def.count(SyntaxKind.DECL_COMPTIME), 1, "neg_eq_def CT")
    assert_equal(neg_eq_def.count(SyntaxKind.DECL_FUNC), 1, "neg_eq_def FN")
    assert_true(neg_eq_def.tree.has_errors(), "neg_eq_def has_errors")

    var neg_eq_assign = _parse_rt("comptime X =\n    y = 2\n")
    assert_equal(neg_eq_assign.count(SyntaxKind.DECL_COMPTIME), 1, "neg_eq_assign CT")
    assert_equal(neg_eq_assign.count(SyntaxKind.ASSIGN_STMT), 1, "neg_eq_assign ASSIGN")
    assert_true(neg_eq_assign.tree.has_errors(), "neg_eq_assign has_errors")

    var ct_simple_eq_nl = _parse_rt("comptime X =\n    Int\n")
    assert_false(ct_simple_eq_nl.tree.has_errors(), "ct_simple_eq_nl no errors")
    assert_equal(ct_simple_eq_nl.count(SyntaxKind.DECL_COMPTIME), 1, "ct_simple_eq_nl CT")
    assert_equal(ct_simple_eq_nl.count(SyntaxKind.STMT_LINE), 0, "ct_simple_eq_nl no SL")

    var al_simple_eq_nl = _parse_rt("alias X =\n    Int\n")
    assert_false(al_simple_eq_nl.tree.has_errors(), "al_simple_eq_nl no errors")
    assert_equal(al_simple_eq_nl.count(SyntaxKind.DECL_ALIAS), 1, "al_simple_eq_nl AL")
    assert_equal(al_simple_eq_nl.count(SyntaxKind.STMT_LINE), 0, "al_simple_eq_nl no SL")

    var ct_col0_eq = _parse_rt("comptime X[T: Copyable] where True\n= T\n")
    assert_true(ct_col0_eq.tree.has_errors(), "col-0 '= T' stays rejected")

    # 3. EQ-silent-1: stray `=` in non-comptime/alias decl header emits diagnostic
    var eq_s1 = _parse_rt("def f() where = :\n    pass\n")
    assert_true(eq_s1.tree.has_errors(), "def f() where = : has_errors")
    assert_true(
        eq_s1.has_diag_code("E-PARSE-UNEXPECTED-TOKEN"),
        "def f() where = : E-PARSE-UNEXPECTED-TOKEN",
    )
    _assert_no_dup_diag_offsets(eq_s1, "def f() where = :")

    var eq_s2 = _parse_rt("def f() where = , = :\n    pass\n")
    assert_true(eq_s2.tree.has_errors(), "def f() where = , = : has_errors")
    assert_equal(
        len(eq_s2.tree.diagnostics[]), 2, "def f() where = , = : 2 diags"
    )
    assert_true(
        eq_s2.has_diag_code("E-PARSE-UNEXPECTED-TOKEN"),
        "def f() where = , = : E-PARSE-UNEXPECTED-TOKEN",
    )
    _assert_no_dup_diag_offsets(eq_s2, "def f() where = , = :")

    var eq_s3 = _parse_rt("def f() where A = B:\n    pass\n")
    assert_true(eq_s3.tree.has_errors(), "def f() where A = B: has_errors")
    assert_true(
        eq_s3.has_diag_code("E-PARSE-UNEXPECTED-TOKEN"),
        "def f() where A = B: E-PARSE-UNEXPECTED-TOKEN",
    )
    _assert_no_dup_diag_offsets(eq_s3, "def f() where A = B:")

    _assert_decl_where_eq(
        "comptime X[T: Copyable] where True = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_inline_ok",
    )


def test_m1_r6_regressions() raises:
    # 1. C2-ext2-annot: typed comptime/alias declarations wrapping after `=`
    var annot_cases = List[String]()
    annot_cases.append("comptime X: Int =\n    5\n")
    annot_cases.append("comptime X: Int = # c\n    5\n")
    annot_cases.append("comptime X[T: Copyable]: Int =\n    5\n")
    annot_cases.append("comptime X: Int =\r\n    5\r\n")
    annot_cases.append("comptime X: Int = # c\r\n    # rhs\r\n    5\r\n")
    for i in range(len(annot_cases)):
        var ah = _parse_rt(annot_cases[i])
        assert_false(
            ah.tree.has_errors(), String("annot_case ", i, " no errors")
        )
        assert_equal(
            len(ah.tree.diagnostics[]), 0, String("annot_case ", i, " diags")
        )
        assert_equal(
            ah.count(SyntaxKind.DECL_COMPTIME),
            1,
            String("annot_case ", i, " CT"),
        )
        assert_equal(
            ah.count(SyntaxKind.STMT_LINE), 0, String("annot_case ", i, " no SL")
        )
        var ahdr = _find_first(
            ah.tree.arena[],
            ah.find(SyntaxKind.DECL_COMPTIME).value(),
            SyntaxKind.HEADER,
        ).value()
        assert_true(
            _has_direct_child_kind(
                ah.tree.arena[], ahdr, SyntaxKind.EQUAL
            ),
            String("annot_case ", i, " direct EQUAL in HEADER"),
        )

    var al_annot = _parse_rt("alias X: Int =\n    5\n")
    assert_false(al_annot.tree.has_errors(), "al_annot no errors")
    assert_equal(len(al_annot.tree.diagnostics[]), 0, "al_annot diags == 0")
    assert_equal(al_annot.count(SyntaxKind.DECL_ALIAS), 1, "al_annot AL")
    assert_equal(al_annot.count(SyntaxKind.STMT_LINE), 0, "al_annot no SL")
    var al_hdr = _find_first(
        al_annot.tree.arena[],
        al_annot.find(SyntaxKind.DECL_ALIAS).value(),
        SyntaxKind.HEADER,
    ).value()
    assert_true(
        _has_direct_child_kind(
            al_annot.tree.arena[], al_hdr, SyntaxKind.EQUAL
        ),
        "al_annot direct EQUAL in HEADER",
    )

    var ct_annot_split = _parse_rt("comptime X: Int = 5\ny = 2\n")
    assert_false(ct_annot_split.tree.has_errors(), "ct_annot_split no errors")
    assert_equal(
        ct_annot_split.count(SyntaxKind.DECL_COMPTIME), 1, "ct_annot_split CT"
    )
    assert_equal(
        ct_annot_split.count(SyntaxKind.ASSIGN_STMT), 1, "ct_annot_split AS"
    )

    var ct_annot_nl_split = _parse_rt("comptime X: Int =\n    5\n    y = 2\n")
    assert_false(
        ct_annot_nl_split.tree.has_errors(), "ct_annot_nl_split no errors"
    )
    assert_equal(
        ct_annot_nl_split.count(SyntaxKind.DECL_COMPTIME),
        1,
        "ct_annot_nl_split CT",
    )
    assert_equal(
        ct_annot_nl_split.count(SyntaxKind.ASSIGN_STMT),
        1,
        "ct_annot_nl_split AS",
    )

    # 2. C2-ext1-not: trailing `not` inside multiline `where`
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    and\n    not\n    False\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_not_nl",
    )
    _assert_decl_where_eq(
        "alias Y[T: Copyable] where\n    True\n    and\n    not\n    False\n    = T\n",
        SyntaxKind.DECL_ALIAS,
        1,
        "al_where_and_not_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True\n    and\n    not  # c\n    False\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_not_comment_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\r\n    True\r\n    and\r\n    not\r\n    False\r\n    = T\r\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_and_not_crlf",
    )
    var def_not = _parse_rt(
        "def f[T: Copyable]() where True and\n    not\n    False:\n    pass\n"
    )
    assert_false(def_not.tree.has_errors(), "def_not no errors")
    assert_equal(def_not.count(SyntaxKind.DECL_FUNC), 1, "def_not FN")
    assert_equal(def_not.count(SyntaxKind.WHERE_CLAUSE), 1, "def_not WC")

    var neg_not_def = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    and\n    not\n    def f():\n        pass\n"
    )
    assert_true(neg_not_def.tree.has_errors(), "neg_not_def has_errors")
    assert_equal(neg_not_def.count(SyntaxKind.DECL_COMPTIME), 1, "neg_not_def CT")
    assert_equal(neg_not_def.count(SyntaxKind.DECL_FUNC), 1, "neg_not_def FN")

    var neg_not_eq = _parse_rt(
        "comptime X[T: Copyable] where\n    True\n    and\n    not\n    = T\n"
    )
    assert_true(neg_not_eq.tree.has_errors(), "neg_not_eq has_errors")
    assert_equal(len(neg_not_eq.tree.diagnostics[]), 1, "neg_not_eq 1 diag")

    var neg_bt_not = _parse_rt(
        "comptime X[T: Copyable] where True and `not`\n    y = 2\n"
    )
    assert_equal(neg_bt_not.count(SyntaxKind.DECL_COMPTIME), 1, "neg_bt_not CT")
    assert_equal(neg_bt_not.count(SyntaxKind.ASSIGN_STMT), 1, "neg_bt_not AS")

    var neg_str_not = _parse_rt(
        'comptime X[T: Copyable] where True and "not"\n    y = 2\n'
    )
    assert_equal(neg_str_not.count(SyntaxKind.DECL_COMPTIME), 1, "neg_str_not CT")
    assert_equal(neg_str_not.count(SyntaxKind.ASSIGN_STMT), 1, "neg_str_not AS")

    var neg_cmt_not = _parse_rt(
        "comptime X[T: Copyable] where True # not\n    y = 2\n"
    )
    assert_equal(neg_cmt_not.count(SyntaxKind.DECL_COMPTIME), 1, "neg_cmt_not CT")
    assert_equal(neg_cmt_not.count(SyntaxKind.ASSIGN_STMT), 1, "neg_cmt_not AS")

    # 3. C2-ext1-cmp: trailing comparison/binary ops inside multiline `where`
    var cmp_ops = List[String]()
    cmp_ops.append("==")
    cmp_ops.append("!=")
    cmp_ops.append("<")
    cmp_ops.append("<=")
    cmp_ops.append(">")
    cmp_ops.append(">=")
    cmp_ops.append("&")
    cmp_ops.append("|")
    cmp_ops.append("^")
    cmp_ops.append("+")
    cmp_ops.append("-")
    cmp_ops.append("*")
    cmp_ops.append("/")
    cmp_ops.append("//")
    cmp_ops.append("%")
    cmp_ops.append("<<")
    cmp_ops.append(">>")
    for i in range(len(cmp_ops)):
        var op = cmp_ops[i]
        _assert_decl_where_eq(
            String(
                "comptime X[T: Copyable] where\n    A ",
                op,
                "\n    B = T\n",
            ),
            SyntaxKind.DECL_COMPTIME,
            1,
            String("ct_where_op_", op),
        )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    True ==\n    True = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_true_eqeq_nl",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\r\n    A == # cmp\r\n    B = T\r\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_eqeq_crlf_comment",
    )

    var def_eqeq = _parse_rt(
        "def f[T: Copyable]() where\n    A ==\n    B:\n    pass\n"
    )
    assert_false(def_eqeq.tree.has_errors(), "def_eqeq no errors")
    assert_equal(len(def_eqeq.tree.diagnostics[]), 0, "def_eqeq diags == 0")
    assert_equal(def_eqeq.count(SyntaxKind.DECL_FUNC), 1, "def_eqeq FN")
    assert_equal(def_eqeq.count(SyntaxKind.WHERE_CLAUSE), 1, "def_eqeq WC")

    var def_eqeq_cmt = _parse_rt(
        "def f[T: Copyable]() where\n    A ==\n    # c\n    B:\n    pass\n"
    )
    assert_false(def_eqeq_cmt.tree.has_errors(), "def_eqeq_cmt no errors")
    assert_equal(def_eqeq_cmt.count(SyntaxKind.WHERE_CLAUSE), 1, "def_eqeq_cmt WC")

    var def_single_eq_ml = _parse_rt(
        "def f() where\n    A =\n    B:\n    pass\n"
    )
    assert_true(def_single_eq_ml.tree.has_errors(), "def_single_eq_ml errors")
    assert_true(
        def_single_eq_ml.has_diag_code("E-PARSE-EXPECTED-COLON"),
        "def_single_eq_ml E-PARSE-EXPECTED-COLON",
    )
    assert_equal(
        def_single_eq_ml.count(SyntaxKind.DECL_FUNC), 1, "def_single_eq_ml FN"
    )
    _assert_no_dup_diag_offsets(def_single_eq_ml, "def_single_eq_ml")

    var def_single_eq_inline = _parse_rt(
        "def f[T: Copyable]() where A =\n    B:\n    pass\n"
    )
    assert_true(
        def_single_eq_inline.tree.has_errors(), "def_single_eq_inline errors"
    )
    assert_true(
        def_single_eq_inline.has_diag_code("E-PARSE-UNEXPECTED-TOKEN"),
        "def_single_eq_inline E-PARSE-UNEXPECTED-TOKEN",
    )
    _assert_no_dup_diag_offsets(def_single_eq_inline, "def_single_eq_inline")

    var def_eqeq_y2 = _parse_rt(
        "def f[T: Copyable]() where\n    A ==\n    y = 2\n"
    )
    assert_true(def_eqeq_y2.tree.has_errors(), "def_eqeq_y2 errors")
    assert_equal(def_eqeq_y2.count(SyntaxKind.DECL_FUNC), 1, "def_eqeq_y2 FN")
    assert_equal(def_eqeq_y2.count(SyntaxKind.ASSIGN_STMT), 1, "def_eqeq_y2 AS")

    # In comptime, `where A ==\n    y = 2` parses `y` as operand then `= 2` as RHS.
    _assert_decl_where_eq(
        "comptime X[T: Copyable] where\n    A ==\n    y = 2\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "ct_where_eqeq_y_eq_2",
    )

    var neg_str_eqeq = _parse_rt(
        'comptime X[T: Copyable] where "=="\n    y = 2\n'
    )
    assert_equal(
        neg_str_eqeq.count(SyntaxKind.DECL_COMPTIME), 1, "neg_str_eqeq CT"
    )
    assert_equal(
        neg_str_eqeq.count(SyntaxKind.ASSIGN_STMT), 1, "neg_str_eqeq AS"
    )

    var neg_cmt_eqeq = _parse_rt(
        "comptime X[T: Copyable] where A == B # ==\n    y = 2\n"
    )
    assert_equal(
        neg_cmt_eqeq.count(SyntaxKind.DECL_COMPTIME), 1, "neg_cmt_eqeq CT"
    )
    assert_equal(
        neg_cmt_eqeq.count(SyntaxKind.ASSIGN_STMT), 1, "neg_cmt_eqeq AS"
    )

    var neg_postfix_caret = _parse_rt(
        "comptime X[T: Copyable] where A^\n    y = 2\n"
    )
    assert_equal(
        neg_postfix_caret.count(SyntaxKind.DECL_COMPTIME),
        1,
        "neg_postfix_caret CT",
    )
    assert_equal(
        neg_postfix_caret.count(SyntaxKind.ASSIGN_STMT),
        1,
        "neg_postfix_caret AS",
    )

    var non_cont_ops = List[String]()
    non_cont_ops.append(":=")
    non_cont_ops.append("+=")
    non_cont_ops.append("<<=")
    non_cont_ops.append("**=")
    for i in range(len(non_cont_ops)):
        var op = non_cont_ops[i]
        var ct_nc = _parse_rt(
            String(
                "comptime X[T: Copyable] where A ", op, "\n    y = 2\n"
            )
        )
        assert_equal(
            ct_nc.count(SyntaxKind.DECL_COMPTIME), 1, String("ct_nc_", op, " CT")
        )
        assert_equal(
            ct_nc.count(SyntaxKind.ASSIGN_STMT), 1, String("ct_nc_", op, " AS")
        )
        var df_nc = _parse_rt(
            String(
                "def f[T: Copyable]() where A ", op, "\n    y = 2\n"
            )
        )
        assert_true(df_nc.tree.has_errors(), String("df_nc_", op, " errors"))
        assert_equal(
            df_nc.count(SyntaxKind.ASSIGN_STMT), 1, String("df_nc_", op, " AS")
        )

    # 4. EQ-dup-1: no duplicate start_byte diag for `raises = :` / `-> = :`
    var eq_dup1 = _parse_rt("def f() raises = :\n    pass\n")
    assert_true(eq_dup1.tree.has_errors(), "raises = : has_errors")
    assert_equal(len(eq_dup1.tree.diagnostics[]), 1, "raises = : 1 diag")
    _assert_no_dup_diag_offsets(eq_dup1, "raises = :")

    var eq_dup2 = _parse_rt("def f() -> = :\n    pass\n")
    assert_true(eq_dup2.tree.has_errors(), "-> = : has_errors")
    assert_equal(len(eq_dup2.tree.diagnostics[]), 1, "-> = : 1 diag")
    _assert_no_dup_diag_offsets(eq_dup2, "-> = :")

    var eq_dup3 = _parse_rt("def f() raises = , = :\n    pass\n")
    assert_true(eq_dup3.tree.has_errors(), "raises = , = : has_errors")
    assert_equal(len(eq_dup3.tree.diagnostics[]), 2, "raises = , = : 2 diags")
    _assert_no_dup_diag_offsets(eq_dup3, "raises = , = :")

    var eq_dup4 = _parse_rt("def f() -> = , = :\n    pass\n")
    assert_true(eq_dup4.tree.has_errors(), "-> = , = : has_errors")
    assert_equal(len(eq_dup4.tree.diagnostics[]), 2, "-> = , = : 2 diags")
    _assert_no_dup_diag_offsets(eq_dup4, "-> = , = :")

    var eq_plain = _parse_rt("def f() = :\n    pass\n")
    assert_true(eq_plain.tree.has_errors(), "def f() = : has_errors")
    assert_equal(len(eq_plain.tree.diagnostics[]), 1, "def f() = : 1 diag")
    assert_true(
        eq_plain.has_diag_code("E-PARSE-UNEXPECTED-TOKEN"),
        "def f() = : E-PARSE-UNEXPECTED-TOKEN",
    )
    _assert_no_dup_diag_offsets(eq_plain, "def f() = :")


def test_m1_r7_regressions() raises:
    # 1. B1: def/struct/trait multiline `where` leading `and`/`or` + `in_where` retention
    var b1_defs = List[String]()
    b1_defs.append(
        "def f() where\n    True\n    and\n    not\n    False:\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\n    A == 1\n    and B == 2:\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\n    A == 1\n    or B == 2:\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\n    A ==\n    1\n    and\n    B ==\n    2:\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\n    A == 1\n    and\n    not\n    (B == 2):\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\n    A <\n    B\n    and\n    B >\n    0:\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\r\n    A == 1\r\n    # c\r\n    and B == 2:\r\n    pass\r\n"
    )
    b1_defs.append(
        "def f[A: Int]()\n    raises where\n    A == 1\n    and A > 0:\n    pass\n"
    )
    b1_defs.append(
        "def f[A: Int, B: Int]() where\n    A == 1\n    and\n    B == 2\n    ->\n    Int:\n    pass\n"
    )
    for i in range(len(b1_defs)):
        var r = _parse_rt(b1_defs[i])
        assert_false(r.tree.has_errors(), String("b1_def ", i, " no errors"))
        assert_equal(len(r.tree.diagnostics[]), 0, String("b1_def ", i, " diags"))
        assert_equal(r.count(SyntaxKind.DECL_FUNC), 1, String("b1_def ", i, " FN"))
        assert_equal(
            r.count(SyntaxKind.WHERE_CLAUSE), 1, String("b1_def ", i, " WC")
        )
        assert_equal(
            r.count(SyntaxKind.STMT_LINE),
            1,
            String("b1_def ", i, " body SL=1"),
        )

    var b1_s1 = _parse_rt(
        "struct S() where\n    True\n    and\n    not\n    False:\n    pass\n"
    )
    assert_false(b1_s1.tree.has_errors(), "b1_s1 no errors")
    assert_equal(b1_s1.count(SyntaxKind.DECL_STRUCT), 1, "b1_s1 ST")
    assert_equal(b1_s1.count(SyntaxKind.WHERE_CLAUSE), 1, "b1_s1 WC")
    assert_equal(b1_s1.count(SyntaxKind.STMT_LINE), 1, "b1_s1 body SL=1")

    var b1_s2 = _parse_rt(
        "struct S[A: Int, B: Int] where\n    A == 1\n    and B == 2:\n    pass\n"
    )
    assert_false(b1_s2.tree.has_errors(), "b1_s2 no errors")
    assert_equal(b1_s2.count(SyntaxKind.DECL_STRUCT), 1, "b1_s2 ST")
    assert_equal(b1_s2.count(SyntaxKind.WHERE_CLAUSE), 1, "b1_s2 WC")
    assert_equal(b1_s2.count(SyntaxKind.STMT_LINE), 1, "b1_s2 body SL=1")

    var b1_tr = _parse_rt(
        "trait Tr where\n    True\n    and\n    not\n    False:\n    pass\n"
    )
    assert_false(b1_tr.tree.has_errors(), "b1_tr no errors")
    assert_equal(b1_tr.count(SyntaxKind.DECL_TRAIT), 1, "b1_tr TR")
    assert_equal(b1_tr.count(SyntaxKind.WHERE_CLAUSE), 1, "b1_tr WC")
    assert_equal(b1_tr.count(SyntaxKind.STMT_LINE), 1, "b1_tr body SL=1")

    # B1 negative & non-where clause reset guards
    var b1_neg_eq = _parse_rt("def f() where\n    A =\n    B:\n    pass\n")
    assert_true(b1_neg_eq.tree.has_errors(), "b1_neg_eq errors")
    assert_true(
        b1_neg_eq.has_diag_code("E-PARSE-EXPECTED-COLON"),
        "b1_neg_eq missing colon",
    )
    _assert_no_dup_diag_offsets(b1_neg_eq, "b1_neg_eq")

    var b1_neg_y = _parse_rt("def f() where True\n    y = 2\n")
    assert_true(b1_neg_y.tree.has_errors(), "b1_neg_y errors")
    assert_equal(b1_neg_y.count(SyntaxKind.ASSIGN_STMT), 1, "b1_neg_y AS")
    _assert_no_dup_diag_offsets(b1_neg_y, "b1_neg_y")

    var b1_ok_inline = _parse_rt("def f() where True:\n    pass\n")
    assert_false(b1_ok_inline.tree.has_errors(), "b1_ok_inline no errors")
    assert_equal(b1_ok_inline.count(SyntaxKind.WHERE_CLAUSE), 1, "b1_ok_inline WC")

    var b1_neg_chain_y = _parse_rt(
        "def f[A: Int, B: Int]() where\n    A ==\n    B\n    y = 2\n"
    )
    assert_true(b1_neg_chain_y.tree.has_errors(), "b1_neg_chain_y errors")
    assert_equal(
        b1_neg_chain_y.count(SyntaxKind.ASSIGN_STMT), 1, "b1_neg_chain_y AS"
    )
    _assert_no_dup_diag_offsets(b1_neg_chain_y, "b1_neg_chain_y")

    var b1_neg_def = _parse_rt(
        "def f() where\n    True\n    def g():\n        pass\n"
    )
    assert_true(b1_neg_def.tree.has_errors(), "b1_neg_def errors")
    assert_equal(b1_neg_def.count(SyntaxKind.DECL_FUNC), 2, "b1_neg_def 2 FNs")
    _assert_no_dup_diag_offsets(b1_neg_def, "b1_neg_def")

    var b1_neg_word = _parse_rt("def f() where\n    True\n    android\n")
    assert_true(b1_neg_word.tree.has_errors(), "b1_neg_word errors")
    assert_equal(b1_neg_word.count(SyntaxKind.STMT_LINE), 1, "b1_neg_word SL=1")
    _assert_no_dup_diag_offsets(b1_neg_word, "b1_neg_word")

    var b1_reset_arrow = _parse_rt(
        "def f[A: Int]() where\n    A == 1\n    ->\n    Int\n    and B == 2\n"
    )
    assert_true(b1_reset_arrow.tree.has_errors(), "b1_reset_arrow errors")
    assert_equal(
        b1_reset_arrow.count(SyntaxKind.STMT_LINE), 1, "b1_reset_arrow SL=1"
    )
    _assert_no_dup_diag_offsets(b1_reset_arrow, "b1_reset_arrow")

    var b1_reset_raises = _parse_rt(
        "def f[A: Int]() where\n    A == 1\n    raises Error\n    and B == 2\n"
    )
    assert_true(b1_reset_raises.tree.has_errors(), "b1_reset_raises errors")
    assert_equal(
        b1_reset_raises.count(SyntaxKind.STMT_LINE), 1, "b1_reset_raises SL=1"
    )
    _assert_no_dup_diag_offsets(b1_reset_raises, "b1_reset_raises")

    # 2. B2: comptime/alias RHS continuation after trailing operator
    var b2_ct = List[String]()
    b2_ct.append("comptime X: Int =\n    1 +\n    2\n")
    b2_ct.append("comptime X[A: Int, B: Int]: Int =\n    A +\n    B\n")
    b2_ct.append("comptime X: Bool = 5 ==\n    5\n")
    b2_ct.append("comptime X: Bool = True and\n    False\n")
    b2_ct.append("comptime X =\n    1 +\n    2\n")
    b2_ct.append("comptime X: Bool = True and\n    not\n    False\n")
    b2_ct.append("comptime X: Int = 1 + # comment\r\n    2\r\n")
    for i in range(len(b2_ct)):
        var r = _parse_rt(b2_ct[i])
        assert_false(r.tree.has_errors(), String("b2_ct ", i, " no errors"))
        assert_equal(len(r.tree.diagnostics[]), 0, String("b2_ct ", i, " diags"))
        assert_equal(
            r.count(SyntaxKind.DECL_COMPTIME), 1, String("b2_ct ", i, " CT")
        )
        assert_equal(
            r.count(SyntaxKind.STMT_LINE), 0, String("b2_ct ", i, " no SL")
        )
        var hdr = _find_first(
            r.tree.arena[],
            r.find(SyntaxKind.DECL_COMPTIME).value(),
            SyntaxKind.HEADER,
        ).value()
        assert_true(
            _has_direct_child_kind(r.tree.arena[], hdr, SyntaxKind.EQUAL),
            String("b2_ct ", i, " direct EQUAL"),
        )

    var b2_al = _parse_rt("alias X: Int =\n    1 +\n    2\n")
    assert_false(b2_al.tree.has_errors(), "b2_al no errors")
    assert_equal(b2_al.count(SyntaxKind.DECL_ALIAS), 1, "b2_al AL")
    assert_equal(b2_al.count(SyntaxKind.STMT_LINE), 0, "b2_al no SL")

    var b2_neg_splits = List[String]()
    b2_neg_splits.append("comptime X: Int = 5\ny = 2\n")
    b2_neg_splits.append("comptime X: Int = 5\n    y = 2\n")
    b2_neg_splits.append("comptime X: Int =\n    1 +\n    2\n    y = 3\n")
    b2_neg_splits.append("comptime X: Int =\n    1 +\n    y = 2\n")
    b2_neg_splits.append("comptime X: Int = 5 +\n    y = 2\n")
    b2_neg_splits.append("comptime X: Int = 5 # +\n    y = 2\n")
    b2_neg_splits.append('comptime X: String = "+"\n    y = 2\n')
    b2_neg_splits.append("comptime X: Int = a^\n    y = 2\n")
    b2_neg_splits.append("comptime X: Int = 5 +=\n    y = 2\n")
    b2_neg_splits.append("comptime X: Int = 5 :=\n    y = 2\n")
    for i in range(len(b2_neg_splits)):
        var r = _parse_rt(b2_neg_splits[i])
        assert_equal(
            r.count(SyntaxKind.DECL_COMPTIME),
            1,
            String("b2_neg_split ", i, " CT"),
        )
        assert_equal(
            r.count(SyntaxKind.ASSIGN_STMT),
            1,
            String("b2_neg_split ", i, " AS"),
        )
        _assert_no_dup_diag_offsets(r, String("b2_neg_split_", i))

    var b2_neg_def = _parse_rt(
        "comptime X: Int = 5 +\n    def f():\n        pass\n"
    )
    assert_true(b2_neg_def.tree.has_errors(), "b2_neg_def errors")
    assert_equal(b2_neg_def.count(SyntaxKind.DECL_COMPTIME), 1, "b2_neg_def CT")
    assert_equal(b2_neg_def.count(SyntaxKind.DECL_FUNC), 1, "b2_neg_def FN")

    # 3. B3: leading comparison/binary ops and indented standalone `:` in multiline `where`
    _assert_decl_where_eq(
        "comptime X[T: Copyable, A: Int, B: Int] where\n    A\n    == B\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "b3_ct_lead_eq",
    )

    var b3_defs = List[String]()
    b3_defs.append(
        "def f[A: Int, B: Int]() where\n    A\n    == B:\n    pass\n"
    )
    b3_defs.append(
        "def f[A: Int, B: Int]() where\n    A\n    + B == 1:\n    pass\n"
    )
    b3_defs.append(
        "def f[A: Int, B: Int]() where\n    A\n    +B == 1:\n    pass\n"
    )
    b3_defs.append(
        "def f[A: Int, B: Int]() where\n    A\n    -1 == 0:\n    pass\n"
    )
    b3_defs.append(
        "def f[A: Int, B: Int]() where\n    A ==\n    B\n    :\n    pass\n"
    )
    b3_defs.append(
        "def f[A: Int, B: Int]() where\n    A ==\n    B\n    : pass\n"
    )
    for i in range(len(b3_defs)):
        var r = _parse_rt(b3_defs[i])
        assert_false(r.tree.has_errors(), String("b3_def ", i, " no errors"))
        assert_equal(len(r.tree.diagnostics[]), 0, String("b3_def ", i, " diags"))
        assert_equal(r.count(SyntaxKind.DECL_FUNC), 1, String("b3_def ", i, " FN"))
        assert_equal(
            r.count(SyntaxKind.WHERE_CLAUSE), 1, String("b3_def ", i, " WC")
        )
        var exp_sl = 0 if i == 5 else 1
        assert_equal(
            r.count(SyntaxKind.STMT_LINE),
            exp_sl,
            String("b3_def ", i, " SL"),
        )

    var lead_ops = List[String]()
    lead_ops.append("==")
    lead_ops.append("!=")
    lead_ops.append("<")
    lead_ops.append("<=")
    lead_ops.append(">")
    lead_ops.append(">=")
    lead_ops.append("&")
    lead_ops.append("|")
    lead_ops.append("^")
    lead_ops.append("+")
    lead_ops.append("-")
    lead_ops.append("*")
    lead_ops.append("**")
    lead_ops.append("/")
    lead_ops.append("//")
    lead_ops.append("%")
    lead_ops.append("<<")
    lead_ops.append(">>")
    for i in range(len(lead_ops)):
        var op = lead_ops[i]
        var r = _parse_rt(
            String(
                "def f[A: Int, B: Int]() where\n    A\n    ",
                op,
                " B:\n    pass\n",
            )
        )
        assert_false(r.tree.has_errors(), String("b3_lead_op ", op, " no err"))
        assert_equal(
            r.count(SyntaxKind.WHERE_CLAUSE),
            1,
            String("b3_lead_op ", op, " WC"),
        )
        _assert_decl_where_eq(
            String(
                "comptime X[T: Copyable, A: Int, B: Int] where\n    A\n    ",
                op,
                " B\n    = T\n",
            ),
            SyntaxKind.DECL_COMPTIME,
            1,
            String("b3_ct_lead_op_", op),
        )

    var b3_neg_ops = List[String]()
    b3_neg_ops.append("=")
    b3_neg_ops.append(":=")
    b3_neg_ops.append("+=")
    b3_neg_ops.append("===")
    b3_neg_ops.append("====")
    b3_neg_ops.append("!==")
    b3_neg_ops.append("<<=")
    b3_neg_ops.append("**=")
    b3_neg_ops.append("//=")
    b3_neg_ops.append("<<<")
    for i in range(len(b3_neg_ops)):
        var op = b3_neg_ops[i]
        var r = _parse_rt(
            String(
                "def f[A: Int, B: Int]() where\n    A\n    ",
                op,
                " B:\n    pass\n",
            )
        )
        assert_true(r.tree.has_errors(), String("b3_neg_op ", op, " errors"))
        assert_true(
            r.has_diag_code("E-PARSE-EXPECTED-COLON"),
            String("b3_neg_op ", op, " E-PARSE-EXPECTED-COLON"),
        )
        _assert_no_dup_diag_offsets(r, String("b3_neg_op_", op))

    var b3_neg_colon_assign = _parse_rt(
        "def f[A: Int, B: Int]() where\n    A ==\n    B\n    : Int = 5\n"
    )
    assert_true(b3_neg_colon_assign.tree.has_errors(), "b3_neg_colon_assign err")
    assert_true(
        b3_neg_colon_assign.has_diag_code("E-PARSE-EXPECTED-COLON"),
        "b3_neg_colon_assign missing colon",
    )
    _assert_no_dup_diag_offsets(b3_neg_colon_assign, "b3_neg_colon_assign")

    var b3_neg_cmt_y = _parse_rt(
        "def f[A: Int, B: Int]() where\n    A ==\n    B\n    # + B\n    y = 2\n"
    )
    assert_true(b3_neg_cmt_y.tree.has_errors(), "b3_neg_cmt_y errors")
    assert_equal(b3_neg_cmt_y.count(SyntaxKind.ASSIGN_STMT), 1, "b3_neg_cmt_y AS")
    _assert_no_dup_diag_offsets(b3_neg_cmt_y, "b3_neg_cmt_y")

    var b3_body_unary = _parse_rt("def f[A: Int]() where A == 1:\n    -A\n")
    assert_false(b3_body_unary.tree.has_errors(), "b3_body_unary no errors")
    assert_equal(
        b3_body_unary.count(SyntaxKind.WHERE_CLAUSE), 1, "b3_body_unary WC"
    )
    assert_equal(
        b3_body_unary.count(SyntaxKind.STMT_LINE), 1, "b3_body_unary body SL=1"
    )


def test_m1_r8_regressions() raises:
    # 1. R7-B2-LEAD: indented leading-operator continuations on comptime/alias RHS
    var lead_cases = List[String]()
    lead_cases.append("comptime X: Int = 1\n    + 2\n")
    lead_cases.append("comptime X: Int =\n    1\n    + 2\n")
    lead_cases.append("comptime X: Bool = True\n    and False\n")
    lead_cases.append("comptime X: Bool = 1\n    == 2\n")
    lead_cases.append("comptime X: Bool = False\n    or True\n")
    lead_cases.append("comptime X: Int = 1 +\n    2\n    + 3\n")
    lead_cases.append("comptime X: Int = 1 + (2 +\n    3)\n    + 4\n")
    lead_cases.append("comptime X: Int = 5\n    - 2\n")
    lead_cases.append("comptime X: Bool = True\n    and\n    not\n    False\n")
    lead_cases.append(
        "comptime X: Bool = 1 ==\n    1\n    and\n    2 ==\n    2\n"
    )
    lead_cases.append("comptime X: Bool = 1\n    in [1, 2]\n")
    lead_cases.append("comptime X: Bool = 1\n    is 1\n")
    lead_cases.append("comptime X: Bool = 1\n    not in [2, 3]\n")
    lead_cases.append("comptime X: Int = 1\n    if True else 2\n")
    lead_cases.append("comptime X: Int = 1 if True\n    else 2\n")
    lead_cases.append("comptime X: Int = 1\n    if True\n    else 2\n")
    lead_cases.append("comptime X: Int = 1\n    if True\n    else\n    2\n")
    lead_cases.append(
        "comptime X[T: Copyable, A: Int] where\n    A == 1\n    = T\n    == T\n"
    )
    for i in range(len(lead_cases)):
        var r = _parse_rt(lead_cases[i])
        assert_false(r.tree.has_errors(), String("r8_lead ", i, " no errors"))
        assert_equal(len(r.tree.diagnostics[]), 0, String("r8_lead ", i, " d0"))
        assert_equal(
            r.count(SyntaxKind.DECL_COMPTIME), 1, String("r8_lead ", i, " CT")
        )
        assert_equal(
            r.count(SyntaxKind.STMT_LINE), 0, String("r8_lead ", i, " SL=0")
        )
        _assert_no_dup_diag_offsets(r, String("r8_lead_", i))

    var r8_lead_alias = _parse_rt("alias X: Int = 1\n    + 2\n")
    assert_false(r8_lead_alias.tree.has_errors(), "r8_lead_alias no err")
    assert_equal(r8_lead_alias.count(SyntaxKind.DECL_ALIAS), 1, "r8_lead AL")
    assert_equal(r8_lead_alias.count(SyntaxKind.STMT_LINE), 0, "r8_lead AL SL")

    # R7-B2-LEAD negative split guards
    var r8_lead_neg_col0 = _parse_rt("comptime X: Int = 1\n+ 2\n")
    assert_equal(
        r8_lead_neg_col0.count(SyntaxKind.DECL_COMPTIME), 1, "lead col0 CT"
    )
    assert_equal(
        r8_lead_neg_col0.count(SyntaxKind.STMT_LINE), 1, "lead col0 SL=1"
    )
    _assert_no_dup_diag_offsets(r8_lead_neg_col0, "r8_lead_neg_col0")

    var r8_lead_neg_y = _parse_rt("comptime X: Int = 1\n    + 2\n    y = 3\n")
    assert_equal(r8_lead_neg_y.count(SyntaxKind.DECL_COMPTIME), 1, "lead y CT")
    assert_equal(r8_lead_neg_y.count(SyntaxKind.ASSIGN_STMT), 1, "lead y AS=1")
    _assert_no_dup_diag_offsets(r8_lead_neg_y, "r8_lead_neg_y")

    var r8_lead_neg_def = _parse_rt(
        "comptime X: Int = 5\n    def f():\n        pass\n"
    )
    assert_equal(
        r8_lead_neg_def.count(SyntaxKind.DECL_COMPTIME), 1, "lead def CT"
    )
    assert_equal(r8_lead_neg_def.count(SyntaxKind.DECL_FUNC), 1, "lead def FN")
    _assert_no_dup_diag_offsets(r8_lead_neg_def, "r8_lead_neg_def")

    var r8_lead_neg_if_stmt = _parse_rt(
        "comptime X: Int = 1\n    if cond:\n        pass\n"
    )
    assert_equal(
        r8_lead_neg_if_stmt.count(SyntaxKind.DECL_COMPTIME), 1, "lead if CT"
    )
    assert_equal(
        r8_lead_neg_if_stmt.count(SyntaxKind.COMPOUND_STMT), 1, "lead if CS"
    )
    _assert_no_dup_diag_offsets(r8_lead_neg_if_stmt, "r8_lead_neg_if_stmt")

    var r8_lead_neg_not_x = _parse_rt("comptime X: Bool = True\n    not x\n")
    assert_equal(
        r8_lead_neg_not_x.count(SyntaxKind.DECL_COMPTIME), 1, "lead not x CT"
    )
    assert_equal(
        r8_lead_neg_not_x.count(SyntaxKind.STMT_LINE), 1, "lead not x SL=1"
    )
    _assert_no_dup_diag_offsets(r8_lead_neg_not_x, "r8_lead_neg_not_x")

    var r8_lead_neg_else_alone = _parse_rt("comptime X: Int = 1\n    else 2\n")
    assert_true(r8_lead_neg_else_alone.tree.has_errors(), "else alone err")
    assert_equal(
        r8_lead_neg_else_alone.count(SyntaxKind.DECL_COMPTIME),
        1,
        "lead else alone CT",
    )
    assert_equal(
        r8_lead_neg_else_alone.count(SyntaxKind.COMPOUND_STMT),
        1,
        "lead else alone CS=1",
    )
    _assert_no_dup_diag_offsets(r8_lead_neg_else_alone, "r8_lead_neg_else_alone")

    var r8_lead_neg_extra_else = _parse_rt(
        "comptime X: Int = 1\n    if True else 2\n    else 3\n"
    )
    assert_true(r8_lead_neg_extra_else.tree.has_errors(), "extra else err")
    assert_equal(
        r8_lead_neg_extra_else.count(SyntaxKind.DECL_COMPTIME),
        1,
        "lead extra else CT",
    )
    assert_equal(
        r8_lead_neg_extra_else.count(SyntaxKind.COMPOUND_STMT),
        1,
        "lead extra else CS=1",
    )
    _assert_no_dup_diag_offsets(r8_lead_neg_extra_else, "r8_lead_neg_extra_else")

    # 2. R7-B2-KW: trailing in/is/if/else on comptime/alias RHS + no dup diag on incomplete if
    var kw_cases = List[String]()
    kw_cases.append("comptime X: Bool = 1 in\n    [1, 2]\n")
    kw_cases.append("comptime X: Bool = 1 is\n    1\n")
    kw_cases.append("comptime X: Bool = 1 not in\n    [2, 3]\n")
    kw_cases.append("comptime X: Bool = 1 is not\n    2\n")
    kw_cases.append("comptime X: Int = 1 if True else\n    2\n")
    kw_cases.append("comptime X = 1 if True else\n    2\n")
    kw_cases.append("comptime X: Int = 1 if\n    True else 2\n")
    for i in range(len(kw_cases)):
        var r = _parse_rt(kw_cases[i])
        assert_false(r.tree.has_errors(), String("r8_kw ", i, " no errors"))
        assert_equal(len(r.tree.diagnostics[]), 0, String("r8_kw ", i, " d0"))
        assert_equal(
            r.count(SyntaxKind.DECL_COMPTIME), 1, String("r8_kw ", i, " CT")
        )
        assert_equal(
            r.count(SyntaxKind.STMT_LINE), 0, String("r8_kw ", i, " SL=0")
        )

    var r8_kw_neg_else = _parse_rt("comptime X: Int = 1 if True else\n    y = 2\n")
    assert_equal(
        r8_kw_neg_else.count(SyntaxKind.DECL_COMPTIME), 1, "r8_kw neg else CT"
    )
    assert_equal(
        r8_kw_neg_else.count(SyntaxKind.ASSIGN_STMT), 1, "r8_kw neg else AS"
    )
    _assert_no_dup_diag_offsets(r8_kw_neg_else, "r8_kw_neg_else")

    var r8_kw_neg_if = _parse_rt("comptime X: Int = 1 if\n    y = 2\n")
    assert_true(r8_kw_neg_if.tree.has_errors(), "r8_kw neg if err")
    assert_equal(len(r8_kw_neg_if.tree.diagnostics[]), 1, "r8_kw neg if 1 diag")
    _assert_no_dup_diag_offsets(r8_kw_neg_if, "r8_kw_neg_if")

    var r8_kw_neg_bt = _parse_rt("comptime X: Int = `else`\n    y = 2\n")
    assert_equal(
        r8_kw_neg_bt.count(SyntaxKind.DECL_COMPTIME), 1, "r8_kw neg bt CT"
    )
    assert_equal(
        r8_kw_neg_bt.count(SyntaxKind.ASSIGN_STMT), 1, "r8_kw neg bt AS"
    )
    _assert_no_dup_diag_offsets(r8_kw_neg_bt, "r8_kw_neg_bt")

    var r8_kw_neg_str = _parse_rt('comptime X: String = "in"\n    y = 2\n')
    assert_equal(
        r8_kw_neg_str.count(SyntaxKind.DECL_COMPTIME), 1, "r8_kw neg str CT"
    )
    assert_equal(
        r8_kw_neg_str.count(SyntaxKind.ASSIGN_STMT), 1, "r8_kw neg str AS"
    )
    _assert_no_dup_diag_offsets(r8_kw_neg_str, "r8_kw_neg_str")

    # 3. R7-B3-COLON: valid inline suites after indented `:` and reject `::`, `:=`, `: Int = 5`
    var col_ok = List[String]()
    col_ok.append("def f[A: Int]() where\n    A == 1\n    : var x = 1\n")
    col_ok.append("def f[A: Int]() where\n    A == 1\n    : pass; pass\n")
    col_ok.append("def f[A: Int]() where\n    A == 1\n    : pass; var y = 2\n")
    for i in range(len(col_ok)):
        var r = _parse_rt(col_ok[i])
        assert_false(r.tree.has_errors(), String("r8_col_ok ", i, " no errors"))
        assert_equal(len(r.tree.diagnostics[]), 0, String("r8_col_ok ", i, " d0"))
        assert_equal(
            r.count(SyntaxKind.DECL_FUNC), 1, String("r8_col_ok ", i, " FN")
        )
        assert_equal(
            r.count(SyntaxKind.WHERE_CLAUSE), 1, String("r8_col_ok ", i, " WC")
        )
        assert_equal(
            r.count(SyntaxKind.STMT_LINE), 0, String("r8_col_ok ", i, " SL=0")
        )

    var col_neg = List[String]()
    col_neg.append("def f[A: Int]() where\n    A == 1\n    ::\n    pass\n")
    col_neg.append("def f[A: Int]() where\n    A == 1\n    :: pass\n")
    col_neg.append("def f[A: Int]() where\n    A == 1\n    := 2\n")
    col_neg.append("def f[A: Int]() where\n    A == 1\n    : Int = 5\n")
    col_neg.append("def f[A: Int]() where\n    A == 1\n    : x: Int = 5\n")
    col_neg.append("def f[A: Int]() where\n    A ==\n    ::\n    pass\n")
    for i in range(len(col_neg)):
        var r = _parse_rt(col_neg[i])
        assert_true(r.tree.has_errors(), String("r8_col_neg ", i, " errors"))
        assert_true(
            r.has_diag_code("E-PARSE-EXPECTED-COLON"),
            String("r8_col_neg ", i, " E-PARSE-EXPECTED-COLON"),
        )
        _assert_no_dup_diag_offsets(r, String("r8_col_neg_", i))

    # 4. R7-B1-ABI: `abi(1) == 1` is a call expression in `where`, not an effect clause
    var r8_abi_ok = _parse_rt(
        "def f[A: Int]() where\n    abi(1) == 1\n    and A == 1:\n    pass\n"
    )
    assert_false(r8_abi_ok.tree.has_errors(), "r8_abi_ok no errors")
    assert_equal(len(r8_abi_ok.tree.diagnostics[]), 0, "r8_abi_ok diags=0")
    assert_equal(r8_abi_ok.count(SyntaxKind.DECL_FUNC), 1, "r8_abi_ok FN")
    assert_equal(r8_abi_ok.count(SyntaxKind.WHERE_CLAUSE), 1, "r8_abi_ok WC")
    assert_equal(r8_abi_ok.count(SyntaxKind.EFFECT_CLAUSE), 0, "r8_abi_ok EC=0")
    assert_equal(r8_abi_ok.count(SyntaxKind.CALL_EXPR), 1, "r8_abi_ok CALL=1")
    assert_equal(r8_abi_ok.count(SyntaxKind.STMT_LINE), 1, "r8_abi_ok SL=1")

    var r8_abi_clause = _parse_rt(
        'def f[A: Int]() where\n    A == 1\n    abi("C"):\n    pass\n'
    )
    assert_false(r8_abi_clause.tree.has_errors(), "r8_abi_clause no errors")
    assert_equal(
        r8_abi_clause.count(SyntaxKind.EFFECT_CLAUSE), 1, "r8_abi_clause EC=1"
    )

    var r8_abi_str_paren = _parse_rt(
        'def f[A: Int]() where\n    abi(")") == 1\n    and A == 1:\n    pass\n'
    )
    assert_false(r8_abi_str_paren.tree.has_errors(), "r8_abi_str_paren no err")
    assert_equal(
        r8_abi_str_paren.count(SyntaxKind.EFFECT_CLAUSE),
        0,
        "r8_abi_str_paren EC=0",
    )
    assert_equal(
        r8_abi_str_paren.count(SyntaxKind.WHERE_CLAUSE),
        1,
        "r8_abi_str_paren WC=1",
    )

    # 5. R7-B1-RAISES: `raises` clears `in_where` and rejects leading `and`/`or`/`==`
    var r8_raises_neg = List[String]()
    r8_raises_neg.append(
        "def f[A: Int]() where\n    A == 1\n    raises\n    and A < 5:\n    pass\n"
    )
    r8_raises_neg.append(
        "def f[A: Int]() where\n    A == 1\n    raises # cmt α🔥\n    and A < 5:\n    pass\n"
    )
    r8_raises_neg.append(
        "def f[A: Int]() where\n    A == 1\n    raises\n    or A < 5:\n    pass\n"
    )
    r8_raises_neg.append(
        "def f[A: Int]() where\n    A == 1\n    raises\n    == 2:\n    pass\n"
    )
    for i in range(len(r8_raises_neg)):
        var r = _parse_rt(r8_raises_neg[i])
        assert_true(r.tree.has_errors(), String("r8_raises_neg ", i, " errors"))
        assert_true(
            r.has_diag_code("E-PARSE-EXPECTED-COLON"),
            String("r8_raises_neg ", i, " E-PARSE-EXPECTED-COLON"),
        )
        _assert_no_dup_diag_offsets(r, String("r8_raises_neg_", i))

    var r8_raises_err = _parse_rt(
        "def f[A: Int]() where\n    A == 1\n    raises\n    Error:\n    pass\n"
    )
    assert_false(r8_raises_err.tree.has_errors(), "r8_raises_err no errors")
    assert_equal(
        r8_raises_err.count(SyntaxKind.RAISES_CLAUSE), 1, "r8_raises_err RC=1"
    )

    var r8_raises_arrow = _parse_rt(
        "def f[A: Int]() where\n    A == 1\n    raises\n    -> Int:\n    return 1\n"
    )
    assert_false(r8_raises_arrow.tree.has_errors(), "r8_raises_arrow no errors")
    assert_equal(
        r8_raises_arrow.count(SyntaxKind.RETURN_CLAUSE), 1, "r8_raises_arrow RT"
    )

    # 6. R7-B3-SEMI: `;` guard on comptime/alias where leading-op branch while keeping `= T`
    var r8_semi_neg1 = _parse_rt(
        "comptime X[T: Copyable, A: Int] where\n    A\n    == 1; y = 2\n"
    )
    assert_equal(r8_semi_neg1.count(SyntaxKind.DECL_COMPTIME), 1, "semi1 CT")
    assert_equal(r8_semi_neg1.count(SyntaxKind.STMT_LINE), 1, "semi1 SL=1")
    _assert_no_dup_diag_offsets(r8_semi_neg1, "r8_semi_neg1")

    var r8_semi_neg2 = _parse_rt(
        "comptime X[T: Copyable, A: Int] where\n    A\n    + 1; def g(): pass\n"
    )
    assert_equal(r8_semi_neg2.count(SyntaxKind.DECL_COMPTIME), 1, "semi2 CT")
    assert_equal(r8_semi_neg2.count(SyntaxKind.STMT_LINE), 1, "semi2 SL=1")
    _assert_no_dup_diag_offsets(r8_semi_neg2, "r8_semi_neg2")

    var r8_semi_neg3 = _parse_rt(
        "comptime X[T: Copyable, A: Int] where\n    A == 1\n    and A > 0; y = 2\n"
    )
    assert_equal(r8_semi_neg3.count(SyntaxKind.DECL_COMPTIME), 1, "semi3 CT")
    assert_equal(r8_semi_neg3.count(SyntaxKind.STMT_LINE), 1, "semi3 SL=1")
    _assert_no_dup_diag_offsets(r8_semi_neg3, "r8_semi_neg3")

    _assert_decl_where_eq(
        "comptime X[T: Copyable, A: Int] where\n    A\n    == 1\n    = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "r8_semi_ok_eq_t",
    )
    _assert_decl_where_eq(
        "comptime X[T: Copyable, A: Int, B: Int] where\n    A\n    == B = T\n",
        SyntaxKind.DECL_COMPTIME,
        1,
        "r8_semi_ok_same_line_eq_t",
    )


def test_corpus_no_errors_repo_files() raises:
    var files = List[String]()
    _collect_mojo_files("src/mo_v4", files)
    _collect_mojo_files("cmd", files)
    _collect_mojo_files("tests/v4/unit", files)
    _collect_mojo_files("tests/v4/conformance", files)
    assert_true(len(files) >= 150, "expected >= 150 repo .mojo files")

    var err_files = 0
    for i in range(len(files)):
        var path = files[i]
        var content = _read_file_text(path)
        var tree = parse_source(content, PARSE_STRUCTURED)
        assert_true(
            tree.render_bytes_eq(content),
            String("roundtrip mismatch in ", path),
        )
        if tree.has_errors():
            err_files += 1
            var first_msg = String("")
            if len(tree.diagnostics[]) > 0:
                first_msg = String(
                    tree.diagnostics[][0].code,
                    "@",
                    tree.diagnostics[][0].start_byte,
                    ":",
                    tree.diagnostics[][0].message,
                )
            assert_false(
                tree.has_errors(),
                String(
                    "unexpected parse error in ",
                    path,
                    " (",
                    len(tree.diagnostics[]),
                    " diags): ",
                    first_msg,
                ),
            )
    assert_equal(err_files, 0, "expected 0 repo files with parse errors")


def main() raises:
    var runner = TestRunner("cst_structured")
    runner.run(
        "compact_view_sizes_and_syntax_kind_names",
        test_compact_view_sizes_and_syntax_kind_names,
    )
    runner.run(
        "transfer_vs_xor_and_precedence",
        test_transfer_vs_xor_and_precedence,
    )
    runner.run(
        "exprs_literals_comps_mojo_intrinsics",
        test_exprs_literals_comps_mojo_intrinsics,
    )
    runner.run(
        "statements_and_compound_constructs",
        test_statements_and_compound_constructs,
    )
    runner.run(
        "rich_mojo_headers_and_imports",
        test_rich_mojo_headers_and_imports,
    )
    runner.run(
        "red_token_at_offset_and_covering_node",
        test_red_token_at_offset_and_covering_node,
    )
    runner.run(
        "trivia_and_comment_helpers",
        test_trivia_and_comment_helpers,
    )
    runner.run(
        "item_tree_parity_full_vs_structured",
        test_item_tree_parity_full_vs_structured,
    )
    runner.run(
        "corpus_roundtrip_repo_files",
        test_corpus_roundtrip_repo_files,
    )
    runner.run(
        "corpus_no_errors_repo_files",
        test_corpus_no_errors_repo_files,
    )
    runner.run(
        "incremental_reparse_structured_parity",
        test_incremental_reparse_structured_parity,
    )
    runner.run(
        "error_recovery_and_depth_limit",
        test_error_recovery_and_depth_limit,
    )
    runner.run(
        "m1_r2_reparse_parent_hdr_trivia_and_oob",
        test_m1_r2_reparse_parent_hdr_trivia_and_oob,
    )
    runner.run(
        "m1_r2_block_and_expr_depth_consistency",
        test_m1_r2_block_and_expr_depth_consistency,
    )
    runner.run(
        "m1_r2_grammar_and_views_regressions",
        test_m1_r2_grammar_and_views_regressions,
    )
    runner.run(
        "m1_r3_regressions",
        test_m1_r3_regressions,
    )
    runner.run(
        "m1_r4_regressions",
        test_m1_r4_regressions,
    )
    runner.run(
        "m1_r5_regressions",
        test_m1_r5_regressions,
    )
    runner.run(
        "m1_r6_regressions",
        test_m1_r6_regressions,
    )
    runner.run(
        "m1_r7_regressions",
        test_m1_r7_regressions,
    )
    runner.run(
        "m1_r8_regressions",
        test_m1_r8_regressions,
    )
    runner.finish()
