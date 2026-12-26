"""Unit and real-stdlib integration tests for `mo_v4.sema_traits`."""

from std.collections import List, Optional
from std.testing import assert_equal, assert_false, assert_true

from _harness import TestRunner
from mo_v4.base import (
    DeclId,
    IndeterminateReason,
    StringInterner,
    TypeId,
)
from mo_v4.core_ir import (
    CoreDeclKind,
    CoreTypeStore,
    ParamExprId,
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
from mo_v4.sema_infer import (
    InferenceState,
    ParamBindingKind,
    bind_param,
)
from mo_v4.sema_traits import (
    ConformanceResult,
    ConformanceStatus,
    DeinitabilityInfo,
    DeinitabilityKind,
    TraitBound,
    WhereClause,
    attr_conforms_to_trait_under_assumptions,
    build_branch_assumption,
    canonicalize_trait_composition,
    check_all_constraints,
    check_associated_type_requirements,
    check_where_clause,
    conforms,
    conforms_by_name,
    conforms_in_store,
    de_short_circuit_cond,
    emit_constraint_inconclusive_note,
    is_subtrait,
    is_subtrait_by_name,
    merge_meta_type_bounds,
    parse_where_clause,
    reduce_trait_composition,
    resolve_associated_type,
    resolve_deinitability,
    satisfies_trait_bound,
    satisfies_trait_bound_by_name,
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


def _load_std_base_image() raises -> FrozenBaseImage:
    var cached_paths = List[String]()
    cached_paths.append("/tmp/mo_v4_test_resolve_std.moimg")
    cached_paths.append("/tmp/mo_v4_test_sig_std.moimg")
    for i in range(len(cached_paths)):
        try:
            return FrozenBaseImage.open(cached_paths[i], verify_checksum=False)
        except:
            continue
    var std_path_opt = find_default_std_mojoc_path()
    assert_true(Bool(std_path_opt), "expected std.mojoc to be found")
    var core_mod = lower_mojoc_to_core_ir(std_path_opt.value())
    var img_path = String("/tmp/mo_v4_test_sema_traits_std.moimg")
    _ = BaseImageBuilder.write_atomic(core_mod, img_path)
    return FrozenBaseImage.open(img_path, verify_checksum=False)


def _find_base_type_for_decl_name(
    img: FrozenBaseImage, target_fq: StaticString
) -> TypeId:
    var decls = img.decls()
    var tb = target_fq.as_bytes()
    for i in range(len(decls)):
        var d = decls[i]
        if img.get_str(d.qualified_name_sym).as_bytes() == tb:
            if d.type_id != UInt32.max:
                return TypeId(d.type_id)
    return TypeId.INVALID


def _find_base_decl_raw(
    img: FrozenBaseImage, target_fq: StaticString
) -> UInt32:
    var decls = img.decls()
    var tb = target_fq.as_bytes()
    for i in range(len(decls)):
        var d = decls[i]
        if img.get_str(d.qualified_name_sym).as_bytes() == tb:
            return d.decl_id
    return UInt32.max


def test_real_std_conformances_and_memoization() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/app.mojo", "def main():\n    pass\n")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    var prel = module_scope(ctx, String(PRELUDE_MODULE_NAME)).unwrap()
    var int_d = resolve_path(ctx, prel, "Int").unwrap()[0].decl_id
    var bool_d = resolve_path(ctx, prel, "Bool").unwrap()[0].decl_id
    var copy_d = resolve_path(ctx, prel, "Copyable").unwrap()[0].decl_id
    var move_d = resolve_path(ctx, prel, "Movable").unwrap()[0].decl_id
    var cmp_d = resolve_path(ctx, prel, "Comparable").unwrap()[0].decl_id
    var hash_d = resolve_path(ctx, prel, "Hashable").unwrap()[0].decl_id
    var write_d = resolve_path(ctx, prel, "Writable").unwrap()[0].decl_id
    var boolable_d = resolve_path(ctx, prel, "Boolable").unwrap()[0].decl_id
    var any_d = resolve_path(ctx, prel, "AnyType").unwrap()[0].decl_id
    var eq_d = resolve_path(ctx, prel, "Equatable").unwrap()[0].decl_id

    # Int -> Copyable, Movable, Comparable, Hashable, Writable, AnyType.
    assert_true(conforms(ctx, int_d, copy_d).is_conforms(), "Int: Copyable")
    assert_true(conforms(ctx, int_d, move_d).is_conforms(), "Int: Movable")
    assert_true(conforms(ctx, int_d, cmp_d).is_conforms(), "Int: Comparable")
    assert_true(conforms(ctx, int_d, hash_d).is_conforms(), "Int: Hashable")
    assert_true(conforms(ctx, int_d, write_d).is_conforms(), "Int: Writable")
    assert_true(conforms(ctx, int_d, any_d).is_conforms(), "Int: AnyType")

    # Bool -> Boolable, Copyable, Movable, AnyType.
    assert_true(conforms(ctx, bool_d, boolable_d).is_conforms(), "Bool: Boolable")
    assert_true(conforms(ctx, bool_d, copy_d).is_conforms(), "Bool: Copyable")
    assert_true(conforms(ctx, bool_d, any_d).is_conforms(), "Bool: AnyType")

    # QueryDb memoization cache hit verification.
    var hits_before = ctx.db.stats.cache_hit_count
    var r_cached = conforms(ctx, int_d, copy_d)
    assert_true(r_cached.is_conforms())
    assert_true(
        ctx.db.stats.cache_hit_count > hits_before,
        "repeat conforms() should hit query_db memo cache",
    )

    # Real stdlib trait inheritance.
    assert_true(is_subtrait(ctx, copy_d, move_d), "Copyable <: Movable")
    assert_true(is_subtrait(ctx, copy_d, any_d), "Copyable <: AnyType")
    assert_true(is_subtrait(ctx, cmp_d, eq_d), "Comparable <: Equatable")
    assert_false(is_subtrait(ctx, move_d, copy_d), "Movable </: Copyable")

    # TypeId-based query over FrozenBaseImage `Int` type_id.
    var int_tid = _find_base_type_for_decl_name(img, "std.simd.Int")
    assert_true(int_tid.is_valid(), "expected Int type_id in std.moimg")
    # Build a synthetic trait type check using a base struct/trait id if present,
    # and also confirm conforms_by_name on Int / Bool.
    var empty_state = InferenceState()
    assert_true(
        conforms_by_name(ctx, prel, "Int", "Copyable", empty_state).is_conforms()
    )
    assert_true(
        conforms_by_name(ctx, prel, "Int", "Copyable & Movable & Hashable", empty_state).is_conforms()
    )
    assert_true(
        conforms_by_name(ctx, prel, "Bool", "Boolable", empty_state).is_conforms()
    )

    # Non-conformance rejection against a source-defined trait.
    var src_fid = ctx.open_overlay(
        "/ws/extra.mojo",
        "trait CustomOnly:\n    def custom(self):\n        pass\n",
    )
    _ = src_fid
    var extra_scope = module_scope(ctx, "extra").unwrap()
    var r_no = conforms_by_name(ctx, extra_scope, "Int", "CustomOnly", empty_state)
    assert_true(r_no.is_does_not_conform(), "Int should not conform to CustomOnly")

    # Direct `TypeId` self-identity and `conforms_in_store` alias preservation.
    assert_true(conforms(ctx, int_tid, int_tid).is_conforms())
    var strings = StringInterner()
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var int_sym = strings.intern("Int")
    var copy_sym = strings.intern("Copyable")
    var local_int = types.alias_ref(
        DeclId.INVALID, int_sym, types.int_type(64)
    )
    var local_copy = types.trait_type(DeclId.INVALID, copy_sym)
    assert_true(
        conforms_in_store(
            ctx, prel, types, exprs, strings, empty_state, local_int, local_copy
        ).is_conforms(),
        "conforms_in_store should preserve alias Int -> Copyable",
    )


def test_trait_composition_and_existential_some() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/comp.mojo",
        (
            "trait Base:\n"
            "    pass\n"
            "trait Alpha(Base):\n"
            "    pass\n"
            "trait Beta:\n"
            "    pass\n"
            "trait Gamma(Alpha & Beta):\n"
            "    pass\n"
            "struct Both(Alpha, Beta):\n"
            "    pass\n"
            "struct OnlyAlpha(Alpha):\n"
            "    pass\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^), include_roots=roots^, working_dir="/ws"
    )
    var sc = module_scope(ctx, "comp").unwrap()
    var st = InferenceState()

    # Composition A & B.
    assert_true(conforms_by_name(ctx, sc, "Both", "Alpha & Beta", st).is_conforms())
    assert_true(conforms_by_name(ctx, sc, "Both", "Base & Beta", st).is_conforms())
    assert_true(
        conforms_by_name(ctx, sc, "OnlyAlpha", "Alpha & Beta", st).is_does_not_conform()
    )
    assert_true(is_subtrait_by_name(ctx, sc, "Gamma", "Base"))
    assert_true(is_subtrait_by_name(ctx, sc, "Gamma", "Alpha & Beta"))
    assert_true(is_subtrait_by_name(ctx, sc, "Gamma", "AnyType"))

    # Existential Some[Trait].
    assert_true(
        conforms_by_name(ctx, sc, "Some[Gamma]", "Base", st).is_conforms(),
        "Some[Gamma] conforms to ancestor Base",
    )
    assert_true(
        conforms_by_name(ctx, sc, "Some[Alpha & Beta]", "Beta", st).is_conforms(),
        "Some[Alpha & Beta] conforms to Beta",
    )
    assert_true(
        conforms_by_name(ctx, sc, "Both", "Some[Alpha & Beta]", st).is_conforms(),
        "Both conforms to Some[Alpha & Beta]",
    )
    var some_indet = conforms_by_name(ctx, sc, "Some[Alpha]", "Beta", st)
    assert_true(
        some_indet.is_indeterminate(),
        "Some[Alpha] vs unrelated Beta must be INDETERMINATE",
    )
    assert_equal(some_indet.indeterminate_reason, IndeterminateReason.SYMBOLIC_PARAM)

    # Canonicalization, reduction, and meta-type bound merging.
    var raw = List[String]()
    raw.append("AnyType")
    raw.append("Alpha")
    raw.append("Base")
    raw.append("Alpha")
    var canon = canonicalize_trait_composition(raw)
    assert_equal(len(canon), 3)
    var reduced = reduce_trait_composition(ctx, sc, raw)
    assert_equal(len(reduced), 1)
    assert_equal(reduced[0], String("Alpha"))

    var ba = List[String]()
    ba.append("Alpha")
    ba.append("Beta")
    var bb = List[String]()
    bb.append("Base")
    bb.append("Beta")
    var merged = merge_meta_type_bounds(ctx, sc, ba, bb)
    assert_equal(len(merged), 2)


def test_conditional_conformance_and_extensions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/cond.mojo",
        (
            "trait MyCopy:\n"
            "    pass\n"
            "trait Extra:\n"
            "    pass\n"
            "struct YesCopy(MyCopy):\n"
            "    pass\n"
            "struct NoCopy:\n"
            "    pass\n"
            "struct Box[T: AnyType](MyCopy where conforms_to(T, MyCopy) else \"T must be MyCopy\"):\n"
            "    pass\n"
            "struct Plain:\n"
            "    pass\n"
            "__extension Plain(Extra):\n"
            "    pass\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var sc = module_scope(ctx, "cond").unwrap()
    var st = InferenceState()

    # Conditional conformance with concrete conforming arg.
    assert_true(
        conforms_by_name(ctx, sc, "Box[YesCopy]", "MyCopy", st).is_conforms(),
        "Box[YesCopy] should conform to MyCopy",
    )

    # Conditional conformance with non-conforming arg surfaces custom else message.
    var r_no = conforms_by_name(ctx, sc, "Box[NoCopy]", "MyCopy", st)
    assert_true(r_no.is_does_not_conform(), "Box[NoCopy] must not conform")
    assert_true(
        _contains(r_no.reason, "T must be MyCopy"),
        "expected custom else message in conditional conformance failure",
    )

    # Unbound symbolic param -> INDETERMINATE(SYMBOLIC_PARAM).
    var r_sym = conforms_by_name(ctx, sc, "Box[U]", "MyCopy", st)
    assert_true(r_sym.is_indeterminate(), "Box[U] must be INDETERMINATE")
    assert_equal(r_sym.indeterminate_reason, IndeterminateReason.SYMBOLIC_PARAM)

    # With scope assumption `conforms_to(U, MyCopy)` -> CONFORMS.
    var assumes = List[String]()
    assumes.append("conforms_to(U, MyCopy)")
    assert_true(
        conforms_by_name(ctx, sc, "Box[U]", "MyCopy", st, assumes).is_conforms(),
        "Box[U] under conforms_to(U, MyCopy) must conform",
    )

    # `__extension` block grants conformance.
    assert_true(
        conforms_by_name(ctx, sc, "Plain", "Extra", st).is_conforms(),
        "__extension Plain(Extra) should grant Extra conformance",
    )

    # Binding via `InferenceState` resolves `T` to `std.simd.Int` -> `Copyable`.
    var int_tid = _find_base_type_for_decl_name(img, "std.simd.Int")
    var t_sym = ctx.intern_sym("T")
    var l_types = CoreTypeStore()
    var l_strings = StringInterner()
    var bound_res = bind_param(
        st,
        UInt32(0),
        t_sym,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        int_tid,
        l_types,
        l_strings,
    )
    var st_bound = bound_res.state.copy()
    assert_true(
        check_where_clause(ctx, st_bound, "conforms_to(T, Copyable)", sc).is_conforms(),
        "bound T=Int in InferenceState should satisfy conforms_to(T, Copyable)",
    )


def test_negated_traits_and_associated_aliases() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/neg.mojo",
        (
            "trait Movable:\n"
            "    pass\n"
            "trait Deinitable:\n"
            "    pass\n"
            "trait TrivialRegisterPassable:\n"
            "    pass\n"
            "@register_passable(\"trivial\")\n"
            "struct Token(not Deinitable else \"Token must be consumed via close()\", Movable):\n"
            "    pass\n"
            "struct NormalStruct:\n"
            "    pass\n"
            "trait Container:\n"
            "    comptime Elem: AnyType\n"
            "    comptime Tag = Int\n"
            "struct GoodBox(Container):\n"
            "    comptime Elem = Int\n"
            "struct BadBox(Container):\n"
            "    pass\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^), include_roots=roots^, working_dir="/ws"
    )
    var sc = module_scope(ctx, "neg").unwrap()
    var st = InferenceState()

    # Negated trait rejection with exact custom `else` message.
    var r_deinit = conforms_by_name(ctx, sc, "Token", "Deinitable", st)
    assert_true(r_deinit.is_does_not_conform(), "Token must reject Deinitable")
    assert_equal(r_deinit.reason, String("Token must be consumed via close()"))
    # `not Deinitable` suppresses `TrivialRegisterPassable` (`DeclResolution.cpp:4118`).
    assert_true(
        conforms_by_name(ctx, sc, "Token", "TrivialRegisterPassable", st).is_does_not_conform(),
        "not Deinitable must suppress TrivialRegisterPassable",
    )
    assert_true(conforms_by_name(ctx, sc, "Token", "Movable", st).is_conforms())
    assert_true(conforms_by_name(ctx, sc, "Token", "AnyType", st).is_conforms())

    # Normal struct implicitly conforms to `Deinitable` and `AnyType`.
    assert_true(conforms_by_name(ctx, sc, "NormalStruct", "Deinitable", st).is_conforms())
    assert_true(conforms_by_name(ctx, sc, "NormalStruct", "AnyType", st).is_conforms())

    # Associated type/alias verification and resolution.
    assert_true(
        check_associated_type_requirements(ctx, sc, "GoodBox", "Container").is_conforms()
    )
    var bad_assoc = check_associated_type_requirements(ctx, sc, "BadBox", "Container")
    assert_true(bad_assoc.is_does_not_conform())
    assert_true(len(bad_assoc.notes) >= 1)
    assert_true(_contains(bad_assoc.notes[0], "required member 'Elem' is not specified"))

    var elem_val = resolve_associated_type(ctx, sc, "GoodBox", "Elem")
    assert_true(Bool(elem_val))
    assert_equal(elem_val.value(), String("Int"))
    var tag_val = resolve_associated_type(ctx, sc, "GoodBox", "Tag")
    assert_true(Bool(tag_val))
    assert_equal(tag_val.value(), String("Int"))


def test_where_clauses_constraints_and_symbolic_indeterminate() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/wc.mojo",
        "trait Foo:\n    pass\nstruct Impl(Foo):\n    pass\n",
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var sc = module_scope(ctx, "wc").unwrap()
    var prel = module_scope(ctx, String(PRELUDE_MODULE_NAME)).unwrap()
    var st = InferenceState()

    # Basic constant comparisons & boolean ops.
    assert_true(check_where_clause(ctx, st, "4 > 2", sc).is_conforms())
    var r_lt = check_where_clause(ctx, st, "2 > 4", sc, message="need > 4")
    assert_true(r_lt.is_does_not_conform())
    assert_equal(r_lt.reason, String("need > 4"))
    assert_true(check_where_clause(ctx, st, "4 > 2 and True", sc).is_conforms())
    assert_true(check_where_clause(ctx, st, "False or 3 == 3", sc).is_conforms())
    assert_true(check_where_clause(ctx, st, "not False", sc).is_conforms())

    # Conditional `cond(c, t, e)` & de_short_circuit_cond.
    assert_equal(de_short_circuit_cond("cond(A, B, A)"), String("(A and B)"))
    assert_equal(de_short_circuit_cond("cond(A, A, B)"), String("(A or B)"))
    assert_true(check_where_clause(ctx, st, "cond(True, 5 > 1, False)", sc).is_conforms())
    assert_true(
        check_where_clause(ctx, st, "cond(False, True, 1 > 5)", sc).is_does_not_conform()
    )

    # Symbolic param NEVER silently drops -> INDETERMINATE(SYMBOLIC_PARAM).
    var r_sym = check_where_clause(ctx, st, "N > 0", sc)
    assert_true(r_sym.is_indeterminate())
    assert_equal(r_sym.indeterminate_reason, IndeterminateReason.SYMBOLIC_PARAM)

    # Non-builtin function call -> INDETERMINATE(UNSUPPORTED_OP).
    var r_call = check_where_clause(ctx, st, "is_valid(T)", sc)
    assert_true(r_call.is_indeterminate())
    assert_equal(r_call.indeterminate_reason, IndeterminateReason.UNSUPPORTED_OP)
    assert_true(
        _contains(
            emit_constraint_inconclusive_note(parse_where_clause("is_valid(T)")),
            "constraint declared here needs evidence for 'is_valid(T)'",
        )
    )

    # Assumption proving & branch assumption.
    var assumes = List[WhereClause]()
    assumes.append(build_branch_assumption("N > 0", invert_condition=False))
    assert_true(check_where_clause(ctx, st, "N > 0", sc, "", assumes).is_conforms())
    assert_true(
        check_where_clause(ctx, st, "not (N > 0)", sc, "", assumes).is_does_not_conform()
    )

    var t_assumes = List[WhereClause]()
    t_assumes.append(WhereClause.conforms_to("T", "Foo"))
    assert_true(attr_conforms_to_trait_under_assumptions(ctx, sc, "T", "Foo", st, t_assumes))
    assert_true(
        satisfies_trait_bound_by_name(
            ctx, st, sc, "T", TraitBound("Foo"), t_assumes
        ).is_conforms()
    )
    assert_true(
        satisfies_trait_bound_by_name(
            ctx, st, prel, "Int", TraitBound("Copyable & Hashable")
        ).is_conforms()
    )
    var bad_bound = satisfies_trait_bound_by_name(
        ctx, st, prel, "Int", TraitBound("Copyable", is_negated=True, else_message="must not copy")
    )
    assert_true(bad_bound.is_does_not_conform())
    assert_equal(bad_bound.reason, String("must not copy"))

    # `check_all_constraints`: DEFINITE failure dominates INDETERMINATE.
    var clauses = List[WhereClause]()
    clauses.append(parse_where_clause("N > 0"))
    clauses.append(parse_where_clause("1 == 2", "math broke"))
    var all_r = check_all_constraints(ctx, st, clauses, sc)
    assert_true(all_r.is_does_not_conform())
    assert_true(_contains(all_r.reason, "math broke"))

    # TypeId-based `satisfies_trait_bound` check.
    var int_tid = _find_base_type_for_decl_name(img, "std.simd.Int")
    assert_true(
        satisfies_trait_bound(ctx, st, int_tid, TraitBound("Copyable"), prel).is_conforms()
    )


def test_cycle_safety() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/cyc.mojo",
        (
            "trait CycA(CycB):\n"
            "    pass\n"
            "trait CycB(CycA):\n"
            "    pass\n"
            "trait Target:\n"
            "    pass\n"
            "struct SelfLoop[T: AnyType](Target where conforms_to(SelfLoop[T], Target)):\n"
            "    pass\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^), include_roots=roots^, working_dir="/ws"
    )
    var sc = module_scope(ctx, "cyc").unwrap()
    var st = InferenceState()

    assert_true(is_subtrait_by_name(ctx, sc, "CycA", "CycB"))
    assert_true(is_subtrait_by_name(ctx, sc, "CycB", "CycA"))
    assert_false(is_subtrait_by_name(ctx, sc, "CycA", "Target"))

    var loop_r = conforms_by_name(ctx, sc, "SelfLoop[Int]", "Target", st)
    assert_true(loop_r.is_indeterminate(), "cyclic conditional conformance must terminate as INDETERMINATE")
    assert_equal(loop_r.indeterminate_reason, IndeterminateReason.CYCLE)


def test_m2_2_where_negative_int_comparisons() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/w.mojo", "")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^), include_roots=roots^, working_dir="/ws"
    )
    var sc = module_scope(ctx, "w").unwrap()
    var st = InferenceState()

    assert_true(check_where_clause(ctx, st, "1 > -1", sc).is_conforms())
    assert_true(check_where_clause(ctx, st, "1 < 0", sc).is_does_not_conform())
    assert_true(check_where_clause(ctx, st, "-1 > -1", sc).is_does_not_conform())
    assert_true(check_where_clause(ctx, st, "-1 < 0", sc).is_conforms())
    assert_true(check_where_clause(ctx, st, "N > -1", sc).is_indeterminate())
    assert_true(check_where_clause(ctx, st, "N < 0", sc).is_indeterminate())


def test_c1_deinitability_and_explicit_destroy_empty_msg() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/lin.mojo",
        (
            "struct WhereFalseLinear(Deinitable where False):\n"
            "    pass\n"
            "struct NotDeinitableLinear(not Deinitable):\n"
            "    pass\n"
            "struct CondDeinitableDefault[cond: Bool](Deinitable where cond):\n"
            "    pass\n"
            "struct ContradictedLinear[n: Int](Deinitable where not (n > 0)) where n > 0:\n"
            "    pass\n"
            "struct MultilineElse(not Deinitable else (\n"
            "    \"first \"\n"
            "    \"second\"\n"
            ")):\n"
            "    pass\n"
            "trait LinearNoMessage:\n"
            "    pass\n"
            "@explicit_destroy(\"Use custom_foo_destroy().\")\n"
            "trait LinearFoo:\n"
            "    pass\n"
            "@explicit_destroy(\"Use custom_bar_destroy().\")\n"
            "trait LinearBar:\n"
            "    pass\n"
            "@explicit_destroy(\"\")\n"
            "trait LinearWithEmptyMessage:\n"
            "    pass\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ws")
    var img_opt = Optional(_load_std_base_image())
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=img_opt,
        include_roots=roots^,
        working_dir="/ws",
    )
    var sc = module_scope(ctx, "lin").unwrap()

    var wf = resolve_deinitability(ctx, sc, "WhereFalseLinear")
    assert_equal(wf.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)
    assert_false(wf.has_custom_message)

    var nd = resolve_deinitability(ctx, sc, "NotDeinitableLinear")
    assert_equal(nd.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)
    assert_false(nd.has_custom_message)

    var ct = resolve_deinitability(ctx, sc, "CondDeinitableDefault[True]")
    assert_equal(ct.kind, DeinitabilityKind.CONDITIONAL_DEINITABLE)

    var cf = resolve_deinitability(ctx, sc, "CondDeinitableDefault[False]")
    assert_equal(cf.kind, DeinitabilityKind.LINEAR_CONDITIONAL)
    assert_true(cf.is_conditional)

    var cs = resolve_deinitability(ctx, sc, "CondDeinitableDefault[T]")
    assert_equal(cs.kind, DeinitabilityKind.INDETERMINATE)

    var cl = resolve_deinitability(ctx, sc, "ContradictedLinear[1]")
    assert_equal(cl.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)
    assert_false(cl.is_conditional)

    var ml = resolve_deinitability(ctx, sc, "MultilineElse")
    assert_equal(ml.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)
    assert_true(ml.has_custom_message)
    assert_equal(ml.custom_message, "first second")

    var em = resolve_deinitability(ctx, sc, "LinearWithEmptyMessage")
    assert_equal(em.kind, DeinitabilityKind.LINEAR_TRAIT)
    assert_true(em.has_custom_message)
    assert_equal(em.custom_message, "")

    var fb = resolve_deinitability(ctx, sc, "LinearFoo & LinearBar")
    assert_equal(fb.kind, DeinitabilityKind.LINEAR_TRAIT)
    assert_equal(fb.type_name, "LinearBar")
    assert_equal(fb.custom_message, "Use custom_bar_destroy().")

    var nb = resolve_deinitability(ctx, sc, "LinearNoMessage & LinearBar")
    assert_equal(nb.kind, DeinitabilityKind.LINEAR_TRAIT)
    assert_equal(nb.type_name, "LinearBar")
    assert_equal(nb.custom_message, "Use custom_bar_destroy().")

    if ctx.state.base_image:
        var coro_sc = module_scope(ctx, "std.builtin._coroutine")
        if coro_sc.is_known():
            var cr = resolve_deinitability(ctx, coro_sc.unwrap(), "Coroutine")
            assert_equal(cr.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)


def test_c1_fix1_explicit_destroy_neg_fallback_and_is_trait() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/b4a.mojo",
        (
            "@explicit_destroy(\"use consume()\")\n"
            "struct PNotDeinit[N: Int](not Deinitable):\n"
            "    pass\n"
            "@explicit_destroy(\"outer\")\n"
            "struct PNotDeinitElse[N: Int](not Deinitable else \"inner\"):\n"
            "    pass\n"
            "struct Dummy:\n"
            "    pass\n"
            "trait FooTrait:\n"
            "    pass\n"
            "trait BaseDeinit(Deinitable):\n"
            "    pass\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ws")
    var img_opt = Optional(_load_std_base_image())
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=img_opt,
        include_roots=roots^,
        working_dir="/ws",
    )
    var sc = module_scope(ctx, "b4a").unwrap()

    var pn = resolve_deinitability(ctx, sc, "PNotDeinit[1]")
    assert_equal(pn.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)
    assert_true(pn.has_custom_message)
    assert_equal(pn.custom_message, "use consume()")
    assert_false(pn.is_trait)

    var pne = resolve_deinitability(ctx, sc, "PNotDeinitElse[1]")
    assert_equal(pne.kind, DeinitabilityKind.LINEAR_UNCONDITIONAL)
    assert_true(pne.has_custom_message)
    assert_equal(pne.custom_message, "inner")
    assert_false(pne.is_trait)

    var dm = resolve_deinitability(ctx, sc, "Dummy")
    assert_equal(dm.kind, DeinitabilityKind.TRIVIAL_OR_IMPLICIT)
    assert_false(dm.is_trait)

    var ft = resolve_deinitability(ctx, sc, "FooTrait")
    assert_equal(ft.kind, DeinitabilityKind.LINEAR_TRAIT)
    assert_true(ft.is_trait)

    var bd = resolve_deinitability(ctx, sc, "BaseDeinit")
    assert_equal(bd.kind, DeinitabilityKind.TRIVIAL_OR_IMPLICIT)
    assert_true(bd.is_trait)


def main() raises:
    var runner = TestRunner("sema_traits")
    runner.run("real_std_conformances_and_memoization", test_real_std_conformances_and_memoization)
    runner.run("trait_composition_and_existential_some", test_trait_composition_and_existential_some)
    runner.run("conditional_conformance_and_extensions", test_conditional_conformance_and_extensions)
    runner.run("negated_traits_and_associated_aliases", test_negated_traits_and_associated_aliases)
    runner.run("where_clauses_constraints_and_symbolic_indeterminate", test_where_clauses_constraints_and_symbolic_indeterminate)
    runner.run("cycle_safety", test_cycle_safety)
    runner.run("m2_2_where_negative_int_comparisons", test_m2_2_where_negative_int_comparisons)
    runner.run("c1_deinitability_and_explicit_destroy_empty_msg", test_c1_deinitability_and_explicit_destroy_empty_msg)
    runner.run("c1_fix1_explicit_destroy_neg_fallback_and_is_trait", test_c1_fix1_explicit_destroy_neg_fallback_and_is_trait)
    runner.finish()
