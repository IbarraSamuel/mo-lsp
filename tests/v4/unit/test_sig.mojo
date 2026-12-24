"""Unit and real-stdlib integration tests for `mo_v4.sig`."""

from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from mo_v4.base import (
    CancelToken,
    DeclId,
    FileId,
    StringInterner,
)
from mo_v4.core_ir import (
    ArgConvention,
    CoreDeclKind,
    CoreTypeStore,
    ParamExprStore,
)
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
)
from mo_v4.resolve import (
    PRELUDE_MODULE_NAME,
    ResolverContext,
    module_scope,
    resolve_path,
)
from mo_v4.sig import (
    ArgSig,
    DeclSignature,
    FieldSig,
    ParamSig,
    PassingKind,
    SigMemoCache,
    StructConvention,
    StructLayout,
    SynthesizedMethodKind,
    VariadicKind,
    WhereClauseSig,
    build_decl_signature_from_base_image,
    build_decl_signature_from_cst,
    build_struct_layout_from_cst,
    decl_signature,
    decl_signature_cached,
    decl_signature_cached_idx,
    print_decl_signature,
    print_struct_summary,
    print_type_name,
    struct_layout,
    struct_layout_cached,
    struct_layout_cached_idx,
    synthesize_struct_methods,
)
from mo_v4.syntax import (
    ItemKind,
    PARSE_FULL,
    extract_item_tree_from_tree,
    parse_source,
)
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _contains(haystack: String, needle: StaticString) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(hb) < len(nb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _load_real_std_image() raises -> FrozenBaseImage:
    var std_path_opt = find_default_std_mojoc_path()
    assert_true(Bool(std_path_opt), "expected std.mojoc to be found")
    var core_mod = lower_mojoc_to_core_ir(std_path_opt.value())
    var img_path = String("/tmp/mo_v4_test_sig_std.moimg")
    _ = BaseImageBuilder.write_atomic(core_mod, img_path)
    return FrozenBaseImage.open(img_path, verify_checksum=False)


def _find_decl_by_fq(
    img: FrozenBaseImage, target_fq: StaticString
) -> DeclId:
    var decls = img.decls()
    var tb = target_fq.as_bytes()
    for i in range(len(decls)):
        var d = decls[i]
        var fq = img.get_str(d.qualified_name_sym)
        if fq.as_bytes() == tb:
            return DeclId(d.decl_id)
    return DeclId.INVALID


def _find_decls_by_fq(
    img: FrozenBaseImage, target_fq: StaticString
) -> List[DeclId]:
    var out = List[DeclId]()
    var decls = img.decls()
    var tb = target_fq.as_bytes()
    for i in range(len(decls)):
        var d = decls[i]
        var fq = img.get_str(d.qualified_name_sym)
        if fq.as_bytes() == tb:
            out.append(DeclId(d.decl_id))
    return out^


def test_alias_and_string_literal_preservation() raises:
    var strings = StringInterner()
    var types = CoreTypeStore()
    var exprs = ParamExprStore()

    var dtype_int = types.dtype_type(strings.intern("DType.int"))
    var one_expr = exprs.int_const(1)
    var simd_expanded = types.simd_type(dtype_int, one_expr)
    var int_alias = types.alias_ref(
        DeclId(UInt32(1)), strings.intern("Int"), simd_expanded
    )
    assert_equal(print_type_name(types, int_alias, strings), "Int")
    assert_true(print_type_name(types, int_alias, strings) != "SIMD[DType.int, 1]")

    # `StringLiteral["hi"]` via param_expr and via name_sym
    var sl_rec = types.get(types.string_literal_type())
    var hi_expr = exprs.string_const(strings.intern("hi"))
    sl_rec.param_expr = hi_expr.raw
    var sl_ty = types.intern(sl_rec)
    assert_equal(
        print_type_name(types, sl_ty, strings, exprs),
        'StringLiteral["hi"]',
    )

    var sl_rec2 = types.get(types.string_literal_type())
    sl_rec2.name_sym = strings.intern("hi").raw
    var sl_ty2 = types.intern(sl_rec2)
    assert_equal(print_type_name(types, sl_ty2, strings), 'StringLiteral["hi"]')


def test_fn_signature_formatting_rules() raises:
    # Full vectorize-like signature with //, /, *, defaults, and def[...](...) -> None
    var sig = DeclSignature("vectorize", CoreDeclKind.FN)
    sig.params.append(
        ParamSig(
            "func",
            "def[width: Int](idx: Int) -> None",
            passing_kind=PassingKind.INFERRED,
        )
    )
    sig.params.append(
        ParamSig("simd_width", "Int", passing_kind=PassingKind.POS_ONLY)
    )
    sig.params.append(ParamSig("size", "Int", passing_kind=PassingKind.KW_ONLY))
    sig.params.append(
        ParamSig(
            "unroll_factor",
            "Int",
            default_expr="Int(1)",
            passing_kind=PassingKind.KW_ONLY,
        )
    )
    sig.args.append(ArgSig("closure", "func", convention=ArgConvention.READ))
    assert_equal(
        print_decl_signature(sig),
        "def vectorize[func: def[width: Int](idx: Int) -> None, //, simd_width: Int, /, *, size: Int, unroll_factor: Int = Int(1)](closure: func)",
    )

    # Conventions, variadics, raises, where, and explicit -> None vs elided
    var f2 = DeclSignature("mutate_all", CoreDeclKind.FN)
    f2.params.append(ParamSig("T", "AnyType"))
    f2.args.append(ArgSig("a", "T", convention=ArgConvention.READ))
    f2.args.append(ArgSig("b", "T", convention=ArgConvention.MUT))
    f2.args.append(ArgSig("c", "T", convention=ArgConvention.VAR))
    f2.args.append(ArgSig("d", "T", convention=ArgConvention.OUT))
    f2.args.append(ArgSig("e", "T", convention=ArgConvention.DEINIT))
    f2.args.append(
        ArgSig(
            "f",
            "T",
            convention=ArgConvention.REF,
            ref_prefix="[origin] ",
        )
    )
    f2.args.append(
        ArgSig(
            "args",
            "Int",
            variadic_kind=VariadicKind.POS_VARARG,
        )
    )
    f2.args.append(
        ArgSig(
            "kwargs",
            "String",
            variadic_kind=VariadicKind.KW_VARARG,
        )
    )
    f2.raises = True
    f2.return_type = "None"
    f2.has_explicit_return = True
    f2.where_clauses.append(
        WhereClauseSig("conforms_to(T, Copyable & Movable)")
    )
    f2.where_clauses.append(WhereClauseSig("sizeof[T]() > 0"))

    assert_equal(
        print_decl_signature(f2),
        "def mutate_all[T: Copyable & Movable](a: T, mut b: T, var c: T, out d: T, deinit e: T, ref[origin] f: T, *args: Int, **kwargs: String) raises -> None where sizeof[T]() > 0",
    )
    var printed_f2 = print_decl_signature(f2, show_read=True)
    assert_equal(
        printed_f2,
        "def mutate_all[T: Copyable & Movable](read a: T, mut b: T, var c: T, out d: T, deinit e: T, ref[origin] f: T, read *args: Int, read **kwargs: String) raises -> None where sizeof[T]() > 0",
    )

    # Unquoted None default on Optional, quoted string default on StaticString
    var init_sig = DeclSignature("__init__", CoreDeclKind.FN)
    init_sig.is_method = True
    init_sig.is_init = True
    init_sig.args.append(
        ArgSig(
            "config",
            "Optional[BenchConfig]",
            default_expr='"None"',
        )
    )
    init_sig.args.append(
        ArgSig(
            "label",
            "StaticString",
            default_expr='""',
        )
    )
    init_sig.args.append(
        ArgSig(
            "self",
            "Self",
            convention=ArgConvention.OUT,
            passing_kind=PassingKind.IMPLICIT,
            is_self=True,
        )
    )
    init_sig.return_type = "Self"
    assert_equal(
        print_decl_signature(init_sig),
        'def __init__(out self, config: Optional[BenchConfig] = None, label: StaticString = "")',
    )


def test_hidden_param_and_abi_elision() raises:
    var sig = DeclSignature("call_it", CoreDeclKind.FN)
    sig.params.append(ParamSig("T", "AnyType"))
    sig.params.append(ParamSig("func.T", "AnyType"))
    sig.params.append(ParamSig("##__mojo_closure_mut__##", "origin"))
    sig.params.append(
        ParamSig("origin._mlir_origin", "origin", is_origin=True)
    )
    sig.args.append(ArgSig("x", "T"))
    sig.args.append(
        ArgSig("", "ref Error", convention=ArgConvention.REF)
    )
    sig.args.append(
        ArgSig("", "ref None", convention=ArgConvention.REF)
    )
    sig.raises = True
    sig.return_type = "Bool"
    # Stripped ABI promotes `None` (elided by default when elide_void_return=True)
    assert_equal(
        print_decl_signature(sig),
        "def call_it[T: AnyType](x: T) raises",
    )
    assert_equal(
        print_decl_signature(sig, elide_void_return=False),
        "def call_it[T: AnyType](x: T) raises -> None",
    )


def test_cst_struct_layout_and_synthesis() raises:
    var src = String(
        "@fieldwise_init\n"
        "struct Point(Copyable, Movable):\n"
        "    var x: Int\n"
        "    var y: Int = 0\n"
        "\n"
        "def greet(name: String, count: Int = 1) raises -> None:\n"
        "    pass\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(1)), tree, interner)

    var found_point = False
    var found_greet = False
    for i in range(len(it.items)):
        var nm = interner.resolve(it.items[i].name)
        if it.items[i].kind == ItemKind.STRUCT and nm == "Point":
            found_point = True
            var lay_res = build_struct_layout_from_cst(
                tree.arena[], it.items[i], interner
            )
            assert_true(lay_res.is_known())
            var lay = lay_res.unwrap()
            assert_equal(len(lay.fields), 2)
            assert_equal(lay.fields[0].name, "x")
            assert_equal(lay.fields[0].type_name, "Int")
            assert_false(lay.fields[0].has_default)
            assert_equal(lay.fields[1].name, "y")
            assert_true(lay.fields[1].has_default)
            assert_equal(lay.fields[1].default_expr, "0")
            assert_true(lay.has_fieldwise_init_decorator)
            assert_true(lay.has_synthesized(SynthesizedMethodKind.FIELDWISE_INIT))
            assert_true(lay.has_synthesized(SynthesizedMethodKind.COPYINIT))
            assert_true(lay.has_synthesized(SynthesizedMethodKind.MOVEINIT))
            assert_true(lay.has_synthesized(SynthesizedMethodKind.DEINIT))
            var summary = print_struct_summary(lay)
            assert_true(_contains(summary, "struct Point (memory_only)"))
            assert_true(_contains(summary, "def __init__(out self, var x: Int, var y: Int = 0)"))
        elif it.items[i].kind == ItemKind.FUNC and nm == "greet":
            found_greet = True
            var sig_res = build_decl_signature_from_cst(
                tree.arena[], it.items[i], interner
            )
            assert_true(sig_res.is_known())
            var sig = sig_res.unwrap()
            assert_equal(
                print_decl_signature(sig),
                "def greet(name: String, count: Int = 1) raises -> None",
            )
    assert_true(found_point, "expected struct Point in ItemTree")
    assert_true(found_greet, "expected def greet in ItemTree")

    # Trivial register passable layout
    var triv = StructLayout("Pair", CoreDeclKind.STRUCT)
    triv.convention = StructConvention.REGISTER_PASSABLE_TRIVIAL
    triv.has_fieldwise_init_decorator = True
    triv.fields.append(FieldSig("a", "Int", UInt32(0)))
    synthesize_struct_methods(triv)
    assert_true(triv.has_synthesized(SynthesizedMethodKind.FIELDWISE_INIT))
    assert_true(triv.has_synthesized(SynthesizedMethodKind.COPYINIT))
    assert_true(triv.has_synthesized(SynthesizedMethodKind.MOVEINIT))
    assert_true(_contains(print_struct_summary(triv), "register_passable_trivial"))


def test_real_std_mojoc_signatures_and_resolver_integration() raises:
    var img = _load_real_std_image()

    # 1. `Int` alias
    var int_id = _find_decl_by_fq(img, "std.simd.Int")
    if not int_id.is_valid():
        int_id = _find_decl_by_fq(img, "std.builtin.int.Int")
    assert_true(int_id.is_valid(), "expected Int decl in std.mojoc")
    var int_sig = build_decl_signature_from_base_image(img, int_id).unwrap()
    var int_printed = print_decl_signature(int_sig)
    assert_true(_contains(int_printed, "Int"))
    assert_false(_contains(int_printed, "SIMD[DType.int, 1]"))

    # 2. `List` struct
    var list_id = _find_decl_by_fq(img, "std.collections.list.List")
    assert_true(list_id.is_valid(), "expected List in std.mojoc")
    var list_sig = build_decl_signature_from_base_image(img, list_id).unwrap()
    assert_true(_contains(print_decl_signature(list_sig), "struct List["))

    # 3. `Atomic` struct
    var atomic_id = _find_decl_by_fq(img, "std.atomic.atomic.Atomic")
    assert_true(atomic_id.is_valid(), "expected Atomic in std.mojoc")
    var atomic_sig = build_decl_signature_from_base_image(img, atomic_id).unwrap()
    var atomic_printed = print_decl_signature(atomic_sig)
    assert_true(_contains(atomic_printed, "struct Atomic["))
    assert_true(_contains(atomic_printed, "Deinitable"))
    assert_true(_contains(atomic_printed, "Movable"))

    # 4. `vectorize`
    var vec_id = _find_decl_by_fq(img, "std.algorithm.backend.vectorize.vectorize")
    assert_true(vec_id.is_valid(), "expected vectorize in std.mojoc")
    var vec_sig = build_decl_signature_from_base_image(img, vec_id).unwrap()
    var vec_printed = print_decl_signature(vec_sig)
    assert_true(_contains(vec_printed, "def vectorize["))
    assert_true(_contains(vec_printed, "func:"))

    # 5. `SwitchedFunction`
    var sw_id = _find_decl_by_fq(img, "std.algorithm.backend.unswitch.SwitchedFunction")
    assert_true(sw_id.is_valid(), "expected SwitchedFunction in std.mojoc")
    var sw_sig = build_decl_signature_from_base_image(img, sw_id).unwrap()
    assert_equal(
        print_decl_signature(sw_sig),
        "comptime SwitchedFunction = def[sw: Bool]() raises -> None",
    )

    # 6. `Ordering.ACQUIRE`
    var ord_id = _find_decl_by_fq(img, "std.atomic.atomic.Ordering.ACQUIRE")
    assert_true(ord_id.is_valid(), "expected Ordering.ACQUIRE in std.mojoc")
    var ord_sig = build_decl_signature_from_base_image(img, ord_id).unwrap()
    assert_equal(
        print_decl_signature(ord_sig),
        "comptime ACQUIRE = Ordering.acquire",
    )

    # 7. `black_box`
    var bb_ids = _find_decls_by_fq(img, "std.benchmark.compiler.black_box")
    assert_true(len(bb_ids) > 0, "expected black_box in std.mojoc")
    var found_ref = False
    for i in range(len(bb_ids)):
        var bsig = build_decl_signature_from_base_image(img, bb_ids[i]).unwrap()
        var bp = print_decl_signature(bsig)
        if _contains(bp, "ref ") or _contains(bp, "ref["):
            found_ref = True
    assert_true(found_ref, "expected at least one black_box overload with ref")

    # 8. End-to-end demand-driven query via `mo_v4.resolve.ResolverContext`
    var vfs = VfsStore()
    var ctx = ResolverContext(vfs^, img)
    var prel = module_scope(ctx, String(PRELUDE_MODULE_NAME)).unwrap()
    var list_syms = resolve_path(ctx, prel, "List").unwrap()
    assert_true(len(list_syms) > 0, "expected List via prelude resolve_path")
    var q_sig = decl_signature(ctx, list_syms[0].decl_id)
    assert_true(q_sig.is_known())
    assert_true(_contains(print_decl_signature(q_sig.unwrap()), "struct List"))
    var q_lay = struct_layout(ctx, list_syms[0].decl_id)
    assert_true(q_lay.is_known())
    assert_true(_contains(print_struct_summary(q_lay.unwrap()), "struct List"))

    # Cancellation check returns INDETERMINATE(CANCELLED)
    var tok = CancelToken.new()
    tok.cancel()
    ctx.set_cancel_token(tok)
    var cancelled_res = decl_signature(ctx, list_syms[0].decl_id)
    assert_true(cancelled_res.is_indeterminate())


def test_sig_memo_cache_and_invalidation() raises:
    var mem = InMemoryFileSystem(working_dir="/sc")
    var src_v1 = (
        "struct Box:\n"
        "    var a: Int\n\n"
        "def compute(x: Int) -> Int:\n"
        "    return x\n"
    )
    var src_v2 = (
        "struct Box:\n"
        "    var b: Int\n\n"
        "def compute(x: Int, y: Int) -> Int:\n"
        "    return x + y\n"
    )
    mem.write_file("/sc/m.mojo", src_v1)
    var roots = List[String]()
    roots.append("/sc")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/sc",
    )
    var fid = ctx.open_overlay("/sc/m.mojo", src_v1)
    var sc1 = module_scope(ctx, "m").unwrap()
    var comp1 = resolve_path(ctx, sc1, "compute").unwrap()
    var box1 = resolve_path(ctx, sc1, "Box").unwrap()
    assert_equal(len(comp1), 1)
    assert_equal(len(box1), 1)

    var cache = SigMemoCache()
    var idx1 = decl_signature_cached_idx(ctx, cache, comp1[0].decl_id)
    assert_true(cache.sig_entries[idx1].is_known())
    assert_equal(
        print_decl_signature(cache.sig_entries[idx1].value.value()),
        "def compute(x: Int) -> Int",
    )
    # Warm hit returns the same slot without appending.
    var idx2 = decl_signature_cached_idx(ctx, cache, comp1[0].decl_id)
    assert_equal(idx2, idx1)
    assert_equal(len(cache.sig_entries), 1)
    assert_equal(
        print_decl_signature(
            decl_signature_cached(ctx, cache, comp1[0].decl_id).unwrap()
        ),
        "def compute(x: Int) -> Int",
    )

    var lidx1 = struct_layout_cached_idx(ctx, cache, box1[0].decl_id)
    assert_true(cache.layout_entries[lidx1].is_known())
    assert_equal(len(cache.layout_entries[lidx1].value.value().fields), 1)
    assert_equal(cache.layout_entries[lidx1].value.value().fields[0].name, "a")
    var lidx2 = struct_layout_cached_idx(ctx, cache, box1[0].decl_id)
    assert_equal(lidx2, lidx1)
    assert_equal(len(cache.layout_entries), 1)
    var lay_copy = struct_layout_cached(ctx, cache, box1[0].decl_id).unwrap()
    assert_equal(lay_copy.fields[0].name, "a")

    # debug_reverify bypasses SigMemoCache hit shortcut.
    ctx.db.debug_reverify = True
    var idx_rv = decl_signature_cached_idx(ctx, cache, comp1[0].decl_id)
    assert_equal(idx_rv, 1)
    assert_equal(len(cache.sig_entries), 2)
    ctx.db.debug_reverify = False

    # Revision bump via direct VFS mutation automatically clears SigMemoCache.
    var prev_rev = ctx.db.revision.value
    assert_true(ctx.state.vfs.update_overlay(fid, src_v2))
    var sc2 = module_scope(ctx, "m").unwrap()
    assert_true(ctx.db.revision.value > prev_rev)
    var comp2 = resolve_path(ctx, sc2, "compute").unwrap()
    var box2 = resolve_path(ctx, sc2, "Box").unwrap()
    assert_equal(len(comp2), 1)
    assert_equal(len(box2), 1)

    var idx3 = decl_signature_cached_idx(ctx, cache, comp2[0].decl_id)
    assert_equal(cache.synced_rev, ctx.db.revision.value)
    assert_equal(idx3, 0)
    assert_equal(len(cache.sig_entries), 1)
    assert_equal(
        print_decl_signature(cache.sig_entries[idx3].value.value()),
        "def compute(x: Int, y: Int) -> Int",
    )
    var lidx3 = struct_layout_cached_idx(ctx, cache, box2[0].decl_id)
    assert_equal(lidx3, 0)
    assert_equal(len(cache.layout_entries), 1)
    assert_equal(cache.layout_entries[lidx3].value.value().fields[0].name, "b")

    # Cancelled query must not poison SigMemoCache (test on cold cache).
    cache.clear()
    var tok = CancelToken.new()
    tok.cancel()
    ctx.set_cancel_token(tok)
    var cidx = decl_signature_cached_idx(ctx, cache, comp2[0].decl_id)
    assert_true(cache.sig_entries[cidx].is_indeterminate())
    assert_equal(len(cache.sig_idx), 0)
    ctx.set_cancel_token(CancelToken.none())
    ctx.db.reset_fuel()
    var ok_idx = decl_signature_cached_idx(ctx, cache, comp2[0].decl_id)
    assert_true(cache.sig_entries[ok_idx].is_known())
    assert_equal(len(cache.sig_idx), 1)


def main() raises:
    test_alias_and_string_literal_preservation()
    test_fn_signature_formatting_rules()
    test_hidden_param_and_abi_elision()
    test_cst_struct_layout_and_synthesis()
    test_real_std_mojoc_signatures_and_resolver_integration()
    test_sig_memo_cache_and_invalidation()
    print("test_sig.mojo: all 6 tests passed")
