"""Unit and real-stdlib integration tests for `mo_v4.sig`."""

from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from mo_v4.base import (
    CancelToken,
    DeclId,
    FileId,
    INVALID_RAW_ID,
    StringInterner,
)
from mo_v4.core_ir import (
    ArgConvention,
    CoreDecl,
    CoreDeclKind,
    CoreDeclMeta,
    CoreModule,
    CoreTypeKind,
    CoreTypeRecord,
    CoreTypeStore,
    ParamExprStore,
)
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
)
from mo_v4.mojoc_base.mmap import posix_getpid, posix_unlink
from mo_v4.resolve import (
    PRELUDE_MODULE_NAME,
    ResolverContext,
    module_scope,
    resolve_path,
)
from mo_v4.sig import (
    ACCESS_IMMUTABLE,
    ACCESS_MUTABLE,
    ACCESS_NONE_SPEC,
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
    parse_fn_type_sig,
    print_decl_signature,
    print_fn_type_sig,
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


def _find_decl_by_fq(img: FrozenBaseImage, target_fq: StaticString) -> DeclId:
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
    assert_true(
        print_type_name(types, int_alias, strings) != "SIMD[DType.int, 1]"
    )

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
        (
            "def vectorize[func: def[width: Int](idx: Int) -> None, //,"
            " simd_width: Int, /, *, size: Int, unroll_factor: Int ="
            " Int(1)](closure: func)"
        ),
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
        (
            "def mutate_all[T: Copyable & Movable](a: T, mut b: T, var c: T,"
            " out d: T, deinit e: T, ref[origin] f: T, *args: Int, **kwargs:"
            " String) raises -> None where sizeof[T]() > 0"
        ),
    )
    var printed_f2 = print_decl_signature(f2, show_read=True)
    assert_equal(
        printed_f2,
        (
            "def mutate_all[T: Copyable & Movable](read a: T, mut b: T, var c:"
            " T, out d: T, deinit e: T, ref[origin] f: T, read *args: Int, read"
            " **kwargs: String) raises -> None where sizeof[T]() > 0"
        ),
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
        (
            "def __init__(out self, config: Optional[BenchConfig] = None,"
            ' label: StaticString = "")'
        ),
    )


def test_hidden_param_and_abi_elision() raises:
    var sig = DeclSignature("call_it", CoreDeclKind.FN)
    sig.params.append(ParamSig("T", "AnyType"))
    sig.params.append(ParamSig("func.T", "AnyType"))
    sig.params.append(ParamSig("##__mojo_closure_mut__##", "origin"))
    sig.params.append(ParamSig("origin._mlir_origin", "origin", is_origin=True))
    sig.args.append(ArgSig("x", "T"))
    sig.args.append(ArgSig("", "ref Error", convention=ArgConvention.REF))
    sig.args.append(ArgSig("", "ref None", convention=ArgConvention.REF))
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
            assert_true(
                lay.has_synthesized(SynthesizedMethodKind.FIELDWISE_INIT)
            )
            assert_true(lay.has_synthesized(SynthesizedMethodKind.COPYINIT))
            assert_true(lay.has_synthesized(SynthesizedMethodKind.MOVEINIT))
            assert_true(lay.has_synthesized(SynthesizedMethodKind.DEINIT))
            var summary = print_struct_summary(lay)
            assert_true(_contains(summary, "struct Point (memory_only)"))
            assert_true(
                _contains(
                    summary,
                    "def __init__(out self, var x: Int, var y: Int = 0)",
                )
            )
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
    assert_true(
        _contains(print_struct_summary(triv), "register_passable_trivial")
    )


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
    var atomic_sig = build_decl_signature_from_base_image(
        img, atomic_id
    ).unwrap()
    var atomic_printed = print_decl_signature(atomic_sig)
    assert_true(_contains(atomic_printed, "struct Atomic["))
    assert_true(_contains(atomic_printed, "Deinitable"))
    assert_true(_contains(atomic_printed, "Movable"))

    # 4. `vectorize`
    var vec_id = _find_decl_by_fq(
        img, "std.algorithm.backend.vectorize.vectorize"
    )
    assert_true(vec_id.is_valid(), "expected vectorize in std.mojoc")
    var vec_sig = build_decl_signature_from_base_image(img, vec_id).unwrap()
    var vec_printed = print_decl_signature(vec_sig)
    assert_true(_contains(vec_printed, "def vectorize["))
    assert_true(_contains(vec_printed, "func:"))

    # 5. `SwitchedFunction`
    var sw_id = _find_decl_by_fq(
        img, "std.algorithm.backend.unswitch.SwitchedFunction"
    )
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


def test_where_clause_header_parsing() raises:
    var src = (
        "def f1[N: Int](x: Int) -> Int where is_prime_like(N):\n    return x +"
        " N\n\ndef f2[N: Int](x: Int) -> Int where p(N + 1): return x\n\ndef"
        " f3[A: Int, B: Int](x: Int) -> Int where p(A,B) where N==2: return x\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 3)
    var s1 = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_equal(s1.return_type, "Int")
    assert_equal(len(s1.where_clauses), 1)
    assert_equal(s1.where_clauses[0].text, "is_prime_like(N)")

    var s2 = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_equal(s2.return_type, "Int")
    assert_equal(len(s2.where_clauses), 1)
    assert_equal(s2.where_clauses[0].text, "p(N+1)")

    var s3 = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_equal(s3.return_type, "Int")
    assert_equal(len(s3.where_clauses), 2)
    assert_equal(s3.where_clauses[0].text, "p(A, B)")
    assert_equal(s3.where_clauses[1].text, "N == 2")


def test_fn_type_raising_return_effects() raises:
    var src = (
        "def returns_raising() -> fn(Int) raises -> Int:\n    pass\n\ndef"
        " returns_raising_outer() -> fn(Int) raises -> Int raises:\n   "
        " pass\n\ndef returns_raising_err() -> fn(Int) raises Error -> Int:\n  "
        "  pass\n\ndef returns_nested_raising() -> fn(Int) raises -> fn(Int)"
        " raises -> Int raises:\n    pass\n\ndef returns_raising_with_access()"
        " -> fn(Int) raises -> String __accesses(imm self.dialects):\n   "
        " pass\n\ndef returns_plain_access() -> String __accesses(imm"
        " self.dialects):\n    pass\n\ndef returns_with_arrow_default(s: String"
        ' = "->") -> Int:\n    return 0\n\ndef returns_fn_raises_outer_only()'
        " -> fn(Int) -> Int raises:\n    pass\n\n@inline(.always)\ndef"
        " dec_raises() raises -> Int:\n    return 0\n\n@inline(.always)\ndef"
        " dec_returns_raising() -> fn(Int) raises -> Int:\n    pass\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 10)

    var s0 = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_false(s0.raises, "returns_raising itself must not raise")
    assert_equal(s0.return_type, "fn(Int) raises -> Int")

    var s1 = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_true(s1.raises, "returns_raising_outer must raise")
    assert_equal(s1.return_type, "fn(Int) raises -> Int")

    var s2 = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_false(s2.raises, "returns_raising_err itself must not raise")
    assert_equal(s2.return_type, "fn(Int) raises Error -> Int")

    var s3 = build_decl_signature_from_cst(
        tree.arena[], it.items[3], interner
    ).unwrap()
    assert_true(s3.raises, "returns_nested_raising outer raises must be True")
    assert_equal(s3.return_type, "fn(Int) raises -> fn(Int) raises -> Int")

    var s4 = build_decl_signature_from_cst(
        tree.arena[], it.items[4], interner
    ).unwrap()
    assert_false(s4.raises, "returns_raising_with_access itself must not raise")
    assert_equal(s4.return_type, "fn(Int) raises -> String")
    assert_equal(len(s4.accesses), 1)

    var s5 = build_decl_signature_from_cst(
        tree.arena[], it.items[5], interner
    ).unwrap()
    assert_false(s5.raises, "returns_plain_access must not raise")
    assert_equal(s5.return_type, "String")
    assert_equal(len(s5.accesses), 1)

    var s6 = build_decl_signature_from_cst(
        tree.arena[], it.items[6], interner
    ).unwrap()
    assert_false(s6.raises, "returns_with_arrow_default must not raise")
    assert_equal(s6.return_type, "Int")

    var s7 = build_decl_signature_from_cst(
        tree.arena[], it.items[7], interner
    ).unwrap()
    assert_true(s7.raises, "returns_fn_raises_outer_only must raise")
    assert_equal(s7.return_type, "fn(Int) -> Int")

    var s8 = build_decl_signature_from_cst(
        tree.arena[], it.items[8], interner
    ).unwrap()
    assert_true(s8.raises, "dec_raises must raise")
    assert_equal(s8.return_type, "Int")

    var s9 = build_decl_signature_from_cst(
        tree.arena[], it.items[9], interner
    ).unwrap()
    assert_false(s9.raises, "dec_returns_raising itself must not raise")
    assert_equal(s9.return_type, "fn(Int) raises -> Int")


def test_triple_quotes_and_effects_word_boundary() raises:
    var src = (
        '@deprecated("""msg with " )\\nsecond line )""")\n'
        "def tq_dec_r() raises -> Int:\n"
        "    return 0\n\n"
        "@deprecated('''msg with ' )\\nsecond line''')\n"
        "def tq_sq_dec_r() raises -> Int:\n"
        "    return 0\n\n"
        'def tq_param_r[s: StaticString = """a " ) b"""]() raises -> Int:\n'
        "    return 0\n\n"
        'def tq_arg_nr(x: StaticString = """a " ) raises b""") -> Int:\n'
        "    return 1\n\n"
        'def tq_ret_nr() -> Box["""a " ] raises b"""]:\n'
        "    pass\n\n"
        'def tq_ret_r() -> Box["""a " -> b"""] raises:\n'
        "    pass\n\n"
        "def acc_raises_count(s: S) -> Int __accesses(imm s.raises_count):\n"
        "    return 0\n\n"
        "def acc_praises(s: S) -> Int __accesses(imm s.praises):\n"
        "    return 0\n\n"
        "def acc_is_raises_ok(s: S) -> Int __accesses(imm s.is_raises_ok):\n"
        "    return 0\n\n"
        "def bs_comment_nr(x: Int) \\\n"
        "    # raises\n"
        "    -> Int:\n"
        "    return x\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 10)

    var s0 = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_true(s0.raises, "tq_dec_r must raise")
    assert_equal(s0.return_type, "Int")

    var s1 = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_true(s1.raises, "tq_sq_dec_r must raise")
    assert_equal(s1.return_type, "Int")

    var s2 = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_true(s2.raises, "tq_param_r must raise")
    assert_equal(s2.return_type, "Int")

    var s3 = build_decl_signature_from_cst(
        tree.arena[], it.items[3], interner
    ).unwrap()
    assert_false(s3.raises, "tq_arg_nr must not raise")
    assert_equal(s3.return_type, "Int")

    var s4 = build_decl_signature_from_cst(
        tree.arena[], it.items[4], interner
    ).unwrap()
    assert_false(s4.raises, "tq_ret_nr must not raise")

    var s5 = build_decl_signature_from_cst(
        tree.arena[], it.items[5], interner
    ).unwrap()
    assert_true(s5.raises, "tq_ret_r must raise")

    var s6 = build_decl_signature_from_cst(
        tree.arena[], it.items[6], interner
    ).unwrap()
    assert_false(s6.raises, "acc_raises_count must not raise")
    assert_equal(len(s6.accesses), 1)

    var s7 = build_decl_signature_from_cst(
        tree.arena[], it.items[7], interner
    ).unwrap()
    assert_false(s7.raises, "acc_praises must not raise")
    assert_equal(len(s7.accesses), 1)

    var s8 = build_decl_signature_from_cst(
        tree.arena[], it.items[8], interner
    ).unwrap()
    assert_false(s8.raises, "acc_is_raises_ok must not raise")
    assert_equal(len(s8.accesses), 1)

    var s9 = build_decl_signature_from_cst(
        tree.arena[], it.items[9], interner
    ).unwrap()
    assert_false(s9.raises, "bs_comment_nr must not raise")
    assert_equal(s9.return_type, "Int")


def test_comment_before_arrow_and_param_decorator_and_tq_commas() raises:
    var src = (
        "def c_arrow(x: Int) # note\n"
        "    -> Int raises:\n"
        '    raise Error("boom")\n\n'
        "def c_arrow_fn(x: Int) \\\n"
        "    # note\n"
        "    -> fn(Int) raises -> Int raises:\n"
        '    raise Error("boom")\n\n'
        "def acc_comment_r(s: S) __accesses(imm s.raises_count) # note\n"
        "    -> Int raises:\n"
        '    raise Error("boom")\n\n'
        '@mydec["""\n'
        'line 1 "\n'
        "line 2\n"
        '"""]("ok")\n'
        "def dp_r() raises -> Int:\n"
        '    raise Error("boom")\n\n'
        'def f_single_arg(x: StaticString = """a " , b: Int = 1""") -> Int:\n'
        "    return 0\n\n"
        'def f_type_comma(x: Box["""a " , b: Int"""], y: Int = 2) -> Int:\n'
        "    return y\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 6)

    var s0 = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_true(
        s0.raises, "c_arrow must preserve raises after # comment before ->"
    )
    assert_equal(s0.return_type, "Int")

    var s1 = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_true(
        s1.raises, "c_arrow_fn must preserve outer raises after # comment"
    )
    assert_equal(s1.return_type, "fn(Int) raises -> Int")

    var s2 = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_true(
        s2.raises,
        "acc_comment_r must preserve raises after __accesses + # comment",
    )
    assert_equal(len(s2.accesses), 1)
    assert_equal(s2.return_type, "Int")

    var s3 = build_decl_signature_from_cst(
        tree.arena[], it.items[3], interner
    ).unwrap()
    assert_true(
        s3.raises,
        (
            "dp_r must preserve raises after parametric decorator with triple"
            " quotes"
        ),
    )
    assert_equal(s3.return_type, "Int")

    var s4 = build_decl_signature_from_cst(
        tree.arena[], it.items[4], interner
    ).unwrap()
    assert_equal(
        len(s4.args),
        1,
        "f_single_arg must keep triple-quoted comma in 1 parameter",
    )
    assert_equal(s4.args[0].name, "x")
    assert_equal(s4.args[0].default_expr, '"""a " , b: Int = 1"""')

    var s5 = build_decl_signature_from_cst(
        tree.arena[], it.items[5], interner
    ).unwrap()
    assert_equal(
        len(s5.args),
        2,
        "f_type_comma must not swallow y after triple-quoted type param",
    )
    assert_equal(s5.args[0].name, "x")
    assert_equal(s5.args[1].name, "y")
    assert_equal(s5.args[1].default_expr, "2")


def test_typed_alias_brackets_and_spaced_param_decorators() raises:
    var src = (
        "comptime F: def[T: Int]() -> Int = g\n"
        "comptime L: List[Int] = [1, 2]\n"
        "comptime S: SIMD[DType.int32, 4] = SIMD[DType.int32, 4](1)\n"
        "comptime O: Origin[mut=False] = ImmStaticOrigin\n"
        "comptime G[T: AnyType = Int] = List[T] # comment [X: Int]\n"
        "comptime W[T: AnyType]: List[T] = List[T]()\n"
        '@deprecated("old")\n'
        "comptime DL: List[Int] = [1, 2]\n"
        '@mydec ["""\n'
        'line 1 "\n'
        "line 2\n"
        '"""]("ok")\n'
        "def d_sp() raises -> Int:\n"
        '    raise Error("boom")\n\n'
        '@mydec["""\n'
        "line 1\n"
        '"""] (\n'
        '    """\n'
        "    ok\n"
        '    """\n'
        ")\n"
        "def d_sp2() raises -> Int:\n"
        '    raise Error("boom")\n\n'
        '@dec_only\t["""\n'
        "line 1\n"
        '"""]\n'
        "def d_tab() raises -> Int:\n"
        '    raise Error("boom")\n\n'
        '@dec_call ("""\n'
        "line 1\n"
        '""")\n'
        "def d_call() raises -> Int:\n"
        '    raise Error("boom")\n\n'
        "def acc_imm(s: S) __accesses(imm s.x) -> Int:\n"
        "    return 0\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 12)

    var s_f = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_equal(
        len(s_f.params),
        0,
        "typed alias F: def[T: Int]() -> Int must have 0 params",
    )
    assert_equal(s_f.alias_type, "def[T: Int]() -> Int")

    var s_l = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_equal(
        len(s_l.params), 0, "typed alias L: List[Int] must have 0 params"
    )
    assert_equal(s_l.alias_type, "List[Int]")

    var s_s = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_equal(
        len(s_s.params), 0, "typed alias S: SIMD[...] must have 0 params"
    )
    assert_equal(s_s.alias_type, "SIMD[DType.int32, 4]")

    var s_o = build_decl_signature_from_cst(
        tree.arena[], it.items[3], interner
    ).unwrap()
    assert_equal(
        len(s_o.params),
        0,
        "typed alias O: Origin[mut=False] must have 0 params",
    )
    assert_equal(s_o.alias_type, "Origin[mut=False]")

    var s_g = build_decl_signature_from_cst(
        tree.arena[], it.items[4], interner
    ).unwrap()
    assert_equal(len(s_g.params), 1, "parametric alias G must keep its 1 param")
    assert_equal(
        s_g.alias_value,
        "List[T]",
        "trailing # comment must not leak into AliasDef hover",
    )

    var s_w = build_decl_signature_from_cst(
        tree.arena[], it.items[5], interner
    ).unwrap()
    assert_equal(
        len(s_w.params), 1, "parametric typed alias W must keep its 1 param"
    )
    assert_equal(s_w.alias_type, "List[T]")

    var s_dl = build_decl_signature_from_cst(
        tree.arena[], it.items[6], interner
    ).unwrap()
    assert_equal(
        len(s_dl.params), 0, "decorated typed alias DL must have 0 params"
    )
    assert_equal(s_dl.alias_type, "List[Int]")

    for idx in range(7, 11):
        var sd = build_decl_signature_from_cst(
            tree.arena[], it.items[idx], interner
        ).unwrap()
        assert_true(
            sd.raises,
            String(t"spaced/tabbed decorator item {idx} must preserve raises"),
        )
        assert_equal(
            sd.return_type,
            "Int",
            String(t"spaced/tabbed decorator item {idx} must preserve -> Int"),
        )

    var s_acc = build_decl_signature_from_cst(
        tree.arena[], it.items[11], interner
    ).unwrap()
    assert_equal(len(s_acc.accesses), 1)
    assert_equal(s_acc.accesses[0].kind, ACCESS_IMMUTABLE)
    assert_equal(s_acc.accesses[0].origin_name, "s.x")


def test_iter7_sig_comments_tab_and_decorators() raises:
    var src = (
        "comptime G_CMT[T: AnyType = Int # cmt\n] = List[T]\n"
        "comptime L_CMT: List[Int] # type cmt\n = [1, 2]\n"
        "comptime W_CMT[T: AnyType]: List[T] # w cmt\n = List[T]()\n"
        "def f_def_cmt(x: Int = 1 # def cmt\n) -> Int:\n    return x\n"
        "def acc_tab(s: S) __accesses(imm\ts.x) -> Int:\n    return 0\n"
        '@mydec(1).wrap("""\nline1\nline2\n""")\n'
        'def d1() raises -> Int:\n    raise Error("boom")\n'
        '@mydec[Int].wrap("""\nline1\n""")\n'
        'def d2() raises -> Int:\n    raise Error("boom")\n'
        '@mydec . sub ["""\nl\n"""] ("ok")\n'
        'def d3() raises -> Int:\n    raise Error("boom")\n'
        '@mydec(1) if True else mydec("""\nl\n""")\n'
        'def d4() raises -> Int:\n    raise Error("boom")\n'
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 9)

    var s_g = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_equal(len(s_g.params), 1)
    assert_equal(s_g.params[0].default_expr, "Int")

    var s_l = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_equal(s_l.alias_type, "List[Int]")

    var s_w = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_equal(s_w.alias_type, "List[T]")

    var s_fd = build_decl_signature_from_cst(
        tree.arena[], it.items[3], interner
    ).unwrap()
    assert_equal(len(s_fd.args), 1)
    assert_equal(s_fd.args[0].default_expr, "1")

    var s_acc = build_decl_signature_from_cst(
        tree.arena[], it.items[4], interner
    ).unwrap()
    assert_equal(len(s_acc.accesses), 1)
    assert_equal(s_acc.accesses[0].kind, ACCESS_IMMUTABLE)
    assert_equal(s_acc.accesses[0].origin_name, "s.x")

    for idx in range(5, 9):
        var sd = build_decl_signature_from_cst(
            tree.arena[], it.items[idx], interner
        ).unwrap()
        assert_true(
            sd.raises,
            String(t"iter7 decorator item {idx} must preserve raises"),
        )
        assert_equal(
            sd.return_type,
            "Int",
            String(t"iter7 decorator item {idx} must preserve -> Int"),
        )


def test_iter8_sig_backticks_and_nested_comments() raises:
    var src = (
        "@mydec(__mlir_attr.`#kgen.simd<1> : !kgen.scalar<ui8>`,"
        ' """\nl1\nl2\n""")\ndef d1() raises -> Int:\n    raise'
        ' Error("boom")\n@mydec(__mlir_attr.`#kgen.simd<1> :'
        " !kgen.scalar<ui8>`)\ndef d2() raises -> Int:\n    raise"
        ' Error("boom")\n@`a#b`("""\nl1\n""")\ndef d3() raises -> Int:\n   '
        ' raise Error("boom")\n@`a(b`("""\nl1\n""")\ndef d4() raises -> Int:\n '
        '   raise Error("boom")\n@mydec.`a#b`("""\nl1\n""")\ndef d5() raises ->'
        ' Int:\n    raise Error("boom")\n@`a"b`\ndef d6() raises -> Int:\n   '
        ' raise Error("boom")\ncomptime _is_signed_mask ='
        " __mlir_attr.`#kgen.simd<1> : !kgen.scalar<ui8>`\ncomptime W_MLIR[X:"
        " Int = __mlir_attr.`#kgen.simd<1> : !kgen.scalar<ui8>` # cmt\n] ="
        " Int\ncomptime T_MLIR: __mlir_type.`#foo.bar<1>` # cmt\n = 1\ncomptime"
        " BT_DEF[X: Int = `a#b` # cmt\n] = Int\ncomptime BT_TY: `T#1` # cmt\n ="
        " 1\ncomptime AD = `a#b` # cmt\ncomptime C1: List[Int # [\n] # outer\n"
        " = [1]\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 13)

    for idx in range(0, 6):
        var sd = build_decl_signature_from_cst(
            tree.arena[], it.items[idx], interner
        ).unwrap()
        assert_true(
            sd.raises,
            String(t"iter8 backtick decorator item {idx} must preserve raises"),
        )
        assert_equal(
            sd.return_type,
            "Int",
            String(t"iter8 backtick decorator item {idx} must preserve -> Int"),
        )

    var s_mask = build_decl_signature_from_cst(
        tree.arena[], it.items[6], interner
    ).unwrap()
    assert_equal(
        s_mask.alias_value, "__mlir_attr.`#kgen.simd<1> : !kgen.scalar<ui8>`"
    )

    var s_w = build_decl_signature_from_cst(
        tree.arena[], it.items[7], interner
    ).unwrap()
    assert_equal(len(s_w.params), 1)
    assert_equal(
        s_w.params[0].default_expr,
        "__mlir_attr.`#kgen.simd<1> : !kgen.scalar<ui8>`",
    )

    var s_t = build_decl_signature_from_cst(
        tree.arena[], it.items[8], interner
    ).unwrap()
    assert_equal(s_t.alias_type, "__mlir_type.`#foo.bar<1>`")

    var s_bd = build_decl_signature_from_cst(
        tree.arena[], it.items[9], interner
    ).unwrap()
    assert_equal(len(s_bd.params), 1)
    assert_equal(s_bd.params[0].default_expr, "`a#b`")

    var s_bt = build_decl_signature_from_cst(
        tree.arena[], it.items[10], interner
    ).unwrap()
    assert_equal(s_bt.alias_type, "`T#1`")

    var s_ad = build_decl_signature_from_cst(
        tree.arena[], it.items[11], interner
    ).unwrap()
    assert_equal(s_ad.alias_value, "`a#b`")

    var s_c1 = build_decl_signature_from_cst(
        tree.arena[], it.items[12], interner
    ).unwrap()
    assert_equal(s_c1.alias_type, "List[Int # [\n]")


def test_iter9_sig_backtick_top_level_scanners() raises:
    var src = (
        "comptime PA_TY[X: Int = __mlir_attr.`#kgen.simd<1> :"
        " !kgen.scalar<ui8>`]: List[Int] = [1]\ncomptime PA_ORIG[O:"
        " Origin[mut=False] = __mlir_attr.`#lit.origin.imm<>`]:"
        " List[StringSpan[O]] = []\ncomptime PA_MLIR_TY[X:"
        " __mlir_type.`#kgen.foo<1>`]: List[Int] = [1]\ncomptime PA_BR[X: Int ="
        " `a[b`]: List[Int] = [1]\ncomptime PA_PAREN[X: Int = `a(b`]: List[Int]"
        ' = [1]\ncomptime PA_DQ[X: Int = `a"b`]: List[Int] = [1]\ncomptime'
        " PA_SQ[X: Int = `a'b`]: List[Int] = [1]\ndef f_cm(x: Int = `a,b`, y:"
        ' String = "ok") raises -> Int:\n    return x\nstruct S:\n    comptime'
        " MP[X: Int = `a#b`]: List[Int] = [1]\ntrait T:\n    comptime TM[X: Int"
        " = `a#b`]: List[Int] = [1]\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 12)

    var s_ty = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_equal(len(s_ty.params), 1)
    assert_equal(
        s_ty.params[0].default_expr,
        "__mlir_attr.`#kgen.simd<1> : !kgen.scalar<ui8>`",
    )
    assert_equal(s_ty.alias_type, "List[Int]")
    assert_equal(s_ty.alias_value, "[1]")

    var s_orig = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_equal(len(s_orig.params), 1)
    assert_equal(
        s_orig.params[0].default_expr, "__mlir_attr.`#lit.origin.imm<>`"
    )
    assert_equal(s_orig.alias_type, "List[StringSpan[O]]")

    var s_mty = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_equal(len(s_mty.params), 1)
    assert_equal(s_mty.alias_type, "List[Int]")

    for idx in range(3, 7):
        var sp = build_decl_signature_from_cst(
            tree.arena[], it.items[idx], interner
        ).unwrap()
        assert_equal(
            len(sp.params),
            1,
            String(t"iter9 param alias item {idx} must keep 1 param"),
        )
        assert_equal(
            sp.alias_type,
            "List[Int]",
            String(t"iter9 param alias item {idx} must keep alias_type"),
        )
        assert_equal(
            sp.alias_value,
            "[1]",
            String(t"iter9 param alias item {idx} must keep alias_value"),
        )

    var s_cm = build_decl_signature_from_cst(
        tree.arena[], it.items[7], interner
    ).unwrap()
    assert_equal(len(s_cm.args), 2)
    assert_equal(s_cm.args[0].name, "x")
    assert_equal(s_cm.args[1].name, "y")

    var found_mp = False
    var found_tm = False
    for ci in range(len(it.items)):
        var inm = interner.resolve(it.items[ci].name)
        if inm == "S" or inm == "T":
            var children = it.children_of(ci)
            for chi in range(len(children)):
                var cs = build_decl_signature_from_cst(
                    tree.arena[], it.items[children[chi]], interner
                ).unwrap()
                if cs.name == "MP":
                    assert_equal(len(cs.params), 1)
                    assert_equal(cs.alias_type, "List[Int]")
                    found_mp = True
                elif cs.name == "TM":
                    assert_equal(len(cs.params), 1)
                    assert_equal(cs.alias_type, "List[Int]")
                    found_tm = True
    assert_true(found_mp, "expected S.MP parametric alias signature")
    assert_true(found_tm, "expected T.TM parametric alias signature")


def test_m2_2_raises_type_extraction() raises:
    var src = (
        "def r_never() raises Never:\n    pass\ndef r_bare() raises:\n   "
        " pass\ndef r_gen[ErrorType: AnyType](fp: def () thin raises ErrorType)"
        " raises ErrorType:\n    pass\ndef r_param() raises MyError[Int]:\n   "
        " pass\ndef r_trail() -> Int raises Never:\n    return 0\ndef r_acc()"
        " raises Never __accesses(mut self):\n    pass\ndef r_none() -> Int:\n "
        "   return 1\ndef r_cmt() raises # comment\n    -> Int:\n    return 2\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 8)

    var s0 = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_true(s0.raises)
    assert_equal(s0.raises_type, "Never")

    var s1 = build_decl_signature_from_cst(
        tree.arena[], it.items[1], interner
    ).unwrap()
    assert_true(s1.raises)
    assert_equal(s1.raises_type, "Error")

    var s2 = build_decl_signature_from_cst(
        tree.arena[], it.items[2], interner
    ).unwrap()
    assert_true(s2.raises)
    assert_equal(s2.raises_type, "ErrorType")

    var s3 = build_decl_signature_from_cst(
        tree.arena[], it.items[3], interner
    ).unwrap()
    assert_true(s3.raises)
    assert_equal(s3.raises_type, "MyError[Int]")

    var s4 = build_decl_signature_from_cst(
        tree.arena[], it.items[4], interner
    ).unwrap()
    assert_true(s4.raises)
    assert_equal(s4.raises_type, "Never")
    assert_equal(s4.return_type, "Int")

    var s5 = build_decl_signature_from_cst(
        tree.arena[], it.items[5], interner
    ).unwrap()
    assert_true(s5.raises)
    assert_equal(s5.raises_type, "Never")
    assert_equal(len(s5.accesses), 1)

    var s6 = build_decl_signature_from_cst(
        tree.arena[], it.items[6], interner
    ).unwrap()
    assert_false(s6.raises)
    assert_equal(s6.raises_type, "")

    var s7 = build_decl_signature_from_cst(
        tree.arena[], it.items[7], interner
    ).unwrap()
    assert_true(s7.raises)
    assert_equal(s7.raises_type, "Error")
    assert_equal(s7.return_type, "Int")


def test_fn_type_colon_convention_and_mut_ref() raises:
    # 1. ArgConvention.MUT_REF prints as `ref` (with and without ref_prefix) in both decl and fn-type printers.
    var dsig = DeclSignature("take_ref", CoreDeclKind.FN)
    dsig.args.append(
        ArgSig(
            "a",
            "Int",
            convention=ArgConvention.MUT_REF,
            ref_prefix="[o] ",
        )
    )
    dsig.args.append(ArgSig("b", "Int", convention=ArgConvention.MUT_REF))
    assert_equal(
        print_decl_signature(dsig),
        "def take_ref(ref[o] a: Int, ref b: Int)",
    )

    var fts_opt = parse_fn_type_sig("def(x: Int) -> Int")
    assert_true(Bool(fts_opt))
    var fts = fts_opt.value().copy()
    fts.args[0].convention = ArgConvention.MUT_REF
    fts.args[0].ref_prefix = String("[o] ")
    assert_equal(
        print_fn_type_sig(fts),
        "def(ref[o] x: Int) -> Int",
    )
    fts.args[0].ref_prefix = String("")
    assert_equal(
        print_fn_type_sig(fts),
        "def(ref x: Int) -> Int",
    )

    # 2. Colon and `# ...` comments in fn-type tail, return type, and multiline __accesses.
    var ft_cmt = (
        parse_fn_type_sig(
            "def(x: Int) # comment: colon here\n"
            "    -> Int # comment: not a colon\n"
            "    __accesses(\n"
            "        mut\n"
            '        x # comment with , and ) and "ignored"\n'
            "        , read\n"
            "        y,\n"
            "        imm\tz,\n"
            "        none\n"
            "        w,\n"
            '        "#kept"\n'
            "    )"
        )
        .value()
        .copy()
    )
    assert_equal(ft_cmt.return_type, "Int")
    assert_equal(len(ft_cmt.accesses), 5)
    assert_equal(ft_cmt.accesses[0].kind, ACCESS_MUTABLE)
    assert_equal(ft_cmt.accesses[0].origin_name, "x")
    assert_equal(ft_cmt.accesses[1].kind, ACCESS_IMMUTABLE)
    assert_equal(ft_cmt.accesses[1].origin_name, "y")
    assert_equal(ft_cmt.accesses[2].kind, ACCESS_IMMUTABLE)
    assert_equal(ft_cmt.accesses[2].origin_name, "z")
    assert_equal(ft_cmt.accesses[3].kind, ACCESS_NONE_SPEC)
    assert_equal(ft_cmt.accesses[3].origin_name, "w")
    assert_equal(ft_cmt.accesses[4].origin_name, '"#kept"')

    # 3. `ref` followed by newline is recognized as ref result.
    var ft_ref_nl = parse_fn_type_sig("def() -> ref\n    Int").value().copy()
    assert_true(ft_ref_nl.is_ref_result)

    # 4. Decl CST header parser strips `# ...` comments inside multiline `__accesses(...)`.
    var src = (
        "def g(mut x: Int, y: Int)\n"
        "    __accesses(\n"
        "        mut\n"
        "        x  # comment with , and )\n"
        "        , read\n"
        "        y\n"
        "    ):\n"
        "    pass\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    assert_equal(len(it.items), 1)
    var gs = build_decl_signature_from_cst(
        tree.arena[], it.items[0], interner
    ).unwrap()
    assert_equal(len(gs.accesses), 2)
    assert_equal(gs.accesses[0].kind, ACCESS_MUTABLE)
    assert_equal(gs.accesses[0].origin_name, "x")
    assert_equal(gs.accesses[1].kind, ACCESS_IMMUTABLE)
    assert_equal(gs.accesses[1].origin_name, "y")


def test_decl_meta_hydration_synthetic_and_std() raises:
    # 1. Synthetic BaseImage with CoreDeclMeta + CoreTypeKind.REF origin_expr.
    var m = CoreModule()
    var s_mod = m.intern_str("demo")
    var s_mod_fq = m.intern_str("demo")
    var s_fn = m.intern_str("old_fn")
    var s_fn_fq = m.intern_str("demo.old_fn")
    var s_dep = m.intern_str("use new_fn instead")
    var s_rep = m.intern_str("new_fn")
    var s_since = m.intern_str("1.2.0")
    var s_orig = m.intern_str("orig")

    var mod_id = m.add_module(s_mod, s_mod_fq)
    var int_ty = m.types.int_type(UInt32(64))
    var orig_pe = m.param_exprs.unknown_symbolic(s_orig)
    var ref_rec = CoreTypeRecord()
    ref_rec.kind = CoreTypeKind.REF
    ref_rec.primary_type = int_ty.raw
    ref_rec.param_expr = orig_pe.raw
    var ref_with_orig = m.types.intern(ref_rec)
    var bare_ref_rec = CoreTypeRecord()
    bare_ref_rec.kind = CoreTypeKind.REF
    bare_ref_rec.primary_type = int_ty.raw
    bare_ref_rec.param_expr = INVALID_RAW_ID
    var bare_ref = m.types.intern(bare_ref_rec)

    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = s_fn
    d.qualified_name = s_fn_fq
    d.module_id = mod_id
    d.return_type = ref_with_orig
    d.type_id = bare_ref
    var did = m.add_decl(d)
    _ = m.add_decl_meta(CoreDeclMeta(did, s_dep, s_rep, s_since))

    var img_path = String("/tmp/mo_v4_test_sig_meta_", posix_getpid(), ".moimg")
    _ = BaseImageBuilder.write_atomic(m, img_path)
    var syn_img = FrozenBaseImage.open(img_path, verify_checksum=False)
    _ = posix_unlink(img_path)

    var syn_sig = build_decl_signature_from_base_image(syn_img, did).unwrap()
    assert_true(syn_sig.is_deprecated)
    assert_equal(syn_sig.deprecated_message, "use new_fn instead")
    assert_equal(syn_sig.deprecated_replacement, "new_fn")
    assert_equal(syn_sig.since_version, "1.2.0")
    assert_equal(syn_sig.return_type, "ref[orig] Int64")
    assert_equal(print_type_name(syn_img, bare_ref), "ref Int64")

    # 2. Real std.mojoc decl_meta hydration parity.
    var std_img = _load_real_std_image()
    var metas = std_img.decl_metas()
    var checked_any = False
    for i in range(len(metas)):
        var dm = metas[i]
        var s = build_decl_signature_from_base_image(
            std_img, DeclId(dm.decl_id)
        ).unwrap()
        if dm.deprecated_sym != INVALID_RAW_ID:
            assert_true(s.is_deprecated, "std decl_meta deprecated flag")
            assert_equal(
                s.deprecated_message,
                String(std_img.get_str(dm.deprecated_sym)),
            )
            checked_any = True
        if dm.replacement_sym != INVALID_RAW_ID:
            assert_equal(
                s.deprecated_replacement,
                String(std_img.get_str(dm.replacement_sym)),
            )
            checked_any = True
        if dm.since_version_sym != INVALID_RAW_ID:
            assert_equal(
                s.since_version,
                String(std_img.get_str(dm.since_version_sym)),
            )
            checked_any = True
        if checked_any and i >= 8:
            break
    if len(metas) > 0:
        assert_true(
            checked_any, "expected at least one hydrated std decl_meta field"
        )


def test_fn_type_backtick_colon_and_ref_comment() raises:
    var ft_colon = parse_fn_type_sig("def() -> `a:b`")
    assert_true(ft_colon.__bool__(), "expected backtick colon fn type to parse")
    assert_equal(ft_colon.value().return_type, "`a:b`")

    var ft_arrow = parse_fn_type_sig("def() -> `a->b`")
    assert_true(ft_arrow.__bool__(), "expected backtick arrow fn type to parse")
    assert_equal(ft_arrow.value().return_type, "`a->b`")

    var ft_ref_cmt = parse_fn_type_sig("def() -> ref#c\n    Int")
    assert_true(ft_ref_cmt.__bool__(), "expected ref#comment fn type to parse")
    assert_true(ft_ref_cmt.value().is_ref_result)
    assert_equal(ft_ref_cmt.value().return_type, "ref\n    Int")


def test_enum_and_union_case_signatures() raises:
    # 1. CST enum case renders as `case RED: Color`.
    var src = String("enum Color:\n    case RED\n    case BLUE\n")
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var found_red = False
    for i in range(len(it.items)):
        if interner.resolve(it.items[i].name) == "RED":
            var s = build_decl_signature_from_cst(
                tree.arena[],
                it.items[i],
                interner,
                DeclId(UInt32(i)),
                owner_name=String("Color"),
            ).unwrap()
            assert_true(s.is_enum_case)
            assert_equal(s.return_type, "Color")
            assert_equal(print_decl_signature(s), "case RED: Color")
            found_red = True
    assert_true(found_red, "expected CST enum case RED")

    # 2. BaseImage enum/union FIELD child with void_type (`None`) renders as `case <name>: <Owner>`.
    var m = CoreModule()
    var s_mod = m.intern_str("sched")
    var s_enum = m.intern_str("TaskPriority")
    var s_enum_fq = m.intern_str("sched.TaskPriority")
    var s_case = m.intern_str("LATENCY")
    var s_case_fq = m.intern_str("sched.TaskPriority.LATENCY")
    var s_union = m.intern_str("ResultVal")
    var s_union_fq = m.intern_str("sched.ResultVal")
    var s_ucase = m.intern_str("OK")
    var s_ucase_fq = m.intern_str("sched.ResultVal.OK")
    var mod_id = m.add_module(s_mod, s_mod)
    var void_ty = m.types.void_type()

    var ed = CoreDecl()
    ed.kind = CoreDeclKind.ENUM
    ed.name = s_enum
    ed.qualified_name = s_enum_fq
    ed.module_id = mod_id
    var eid = m.add_decl(ed)

    var cd = CoreDecl()
    cd.kind = CoreDeclKind.FIELD
    cd.name = s_case
    cd.qualified_name = s_case_fq
    cd.module_id = mod_id
    cd.parent_decl = eid
    cd.type_id = void_ty
    var cid = m.add_decl(cd)

    var ud = CoreDecl()
    ud.kind = CoreDeclKind.UNION
    ud.name = s_union
    ud.qualified_name = s_union_fq
    ud.module_id = mod_id
    var uid = m.add_decl(ud)

    var ucd = CoreDecl()
    ucd.kind = CoreDeclKind.FIELD
    ucd.name = s_ucase
    ucd.qualified_name = s_ucase_fq
    ucd.module_id = mod_id
    ucd.parent_decl = uid
    ucd.type_id = void_ty
    var ucid = m.add_decl(ucd)

    var img_path = String(
        "/tmp/mo_v4_test_sig_enum_", posix_getpid(), ".moimg"
    )
    _ = BaseImageBuilder.write_atomic(m, img_path)
    var syn_img = FrozenBaseImage.open(img_path, verify_checksum=False)
    _ = posix_unlink(img_path)

    var csig = build_decl_signature_from_base_image(syn_img, cid).unwrap()
    assert_true(csig.is_enum_case)
    assert_equal(csig.return_type, "TaskPriority")
    assert_equal(print_decl_signature(csig), "case LATENCY: TaskPriority")

    var usig = build_decl_signature_from_base_image(syn_img, ucid).unwrap()
    assert_true(usig.is_enum_case)
    assert_equal(usig.return_type, "ResultVal")
    assert_equal(print_decl_signature(usig), "case OK: ResultVal")


def main() raises:
    test_alias_and_string_literal_preservation()
    test_fn_signature_formatting_rules()
    test_hidden_param_and_abi_elision()
    test_cst_struct_layout_and_synthesis()
    test_real_std_mojoc_signatures_and_resolver_integration()
    test_sig_memo_cache_and_invalidation()
    test_where_clause_header_parsing()
    test_fn_type_raising_return_effects()
    test_triple_quotes_and_effects_word_boundary()
    test_comment_before_arrow_and_param_decorator_and_tq_commas()
    test_typed_alias_brackets_and_spaced_param_decorators()
    test_iter7_sig_comments_tab_and_decorators()
    test_iter8_sig_backticks_and_nested_comments()
    test_iter9_sig_backtick_top_level_scanners()
    test_m2_2_raises_type_extraction()
    test_fn_type_colon_convention_and_mut_ref()
    test_decl_meta_hydration_synthetic_and_std()
    test_fn_type_backtick_colon_and_ref_comment()
    test_enum_and_union_case_signatures()
    print("test_sig.mojo: all 19 tests passed")
