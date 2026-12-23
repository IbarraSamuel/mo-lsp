"""Unit tests for M4b: 6-Stage ParamInf (MOCO-3300), ParamMatcher, Origins/Holes, 4-Tier OverloadResolution (MOCO-5244), @implicit (MOCO-2742), MOCO-4470, Operators, CtorBox, FnWitnessMatcher, and Rules E3-E4."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import (
    EvalContext,
    EvalOutcomeKind,
    WhereAssumptionSet,
)
from mo_check.eval.stage1_fold import (
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    specialize_generator_staged,
)
from mo_check.eval.variadics import (
    classify_variadic_param,
    variadic_pack_element_origin,
)
from mo_check.ir.decls import (
    DeclArena,
    DeclBody,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import PValue, ParamExprNode, ParamOpCode
from mo_check.ir.traits_ir import (
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    KGENStructDomain,
    PassingKind,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.mojoc.mpkg import (
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)
from mo_check.sema.fn_matching import (
    FnWitnessMatchVerdict,
    FnWitnessMatcher,
    resolve_conformance_member,
)
from mo_check.sema.overload import (
    CandidateEval,
    OverloadFitnessMetrics,
    OverloadImplicitConvertHook,
    OverloadResolver,
    OverloadValidity,
    match_function_types_overload,
    resolve_binary_op,
    resolve_implicit_conversion,
    resolve_in_op,
    resolve_reflected_comparison,
    resolve_type_call,
    select_best_candidates,
    validate_param_list_elements_moco2742,
)
from mo_check.sema.overload_bounds import (
    is_candidate_more_specific_antisymmetric,
)
from mo_check.sema.overload_helpers import _ov_aligned_struct_params_compatible
from mo_check.sema.param_matcher import _align_param_list_elem
from mo_check.sema.param_inf import (
    BodyEqualityEdge,
    NoOpImplicitConvertHook,
    ParamInfSlot,
    ParamMatcher,
    ParamMatcherEnv,
    ParamSlotState,
    UnifyOutcome,
    assign_operands_to_pogs,
    can_zero_cost_convert_fn_types,
    check_concrete_type_not_bare_struct,
    check_mojoc_generic_where,
    check_partial_member_alias_mismatch_sema,
    classify_param_spec_passing_mode,
    hoist_nested_wildcards_to_implicit,
    is_singleton_origin_struct,
    match_function_types,
    normalize_singleton_origin_pval,
    partition_param_values_b1,
    propagate_body_constraints,
    resolve_origin_param_and_alias,
    resolve_partial_member_alias_sema,
    resolve_self_member_or_origin_param,
    run_call_param_inf,
    run_param_inf_staged,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    CallSyntax,
    OverloadSet,
    SolverContext,
    ValueCategory,
)
from mo_check.sema.traits import (
    register_struct_and_injected_conformances,
)
from mo_check.syntax.ast import AstBinaryOp


def _setup_dm_from_src(
    mut diag: DiagnosticEngine,
    path: String,
    src: String,
    mut out_fid: FileId,
    mut out_fdecl: DeclId,
    mut out_mscope: ScopeId,
) -> DeclMaterializer:
    var dm = DeclMaterializer()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    out_fid = dm.files.register_file(
        path, src.copy(), mod_id, dm.arenas.interner
    )
    out_fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        out_fid,
        mod_id,
        dm.arenas.interner.intern("test_m4b"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    out_mscope = dm.arenas.decls.get_signature(out_fdecl).members_scope
    return dm^


def _find_decl_in_scope(
    dm: DeclMaterializer, scope: ScopeId, name: String
) -> Optional[DeclId]:
    var sym_opt = dm.arenas.interner.lookup(name)
    if not sym_opt:
        return None
    var hits = dm.arenas.scopes.lookup_local(scope, sym_opt.value())
    if len(hits) == 0:
        return None
    return hits[0]


def _find_all_decls_in_scope(
    dm: DeclMaterializer, scope: ScopeId, name: String
) -> List[DeclId]:
    var sym_opt = dm.arenas.interner.lookup(name)
    if not sym_opt:
        return List[DeclId]()
    return dm.arenas.scopes.lookup_local(scope, sym_opt.value())


def _committed_diag_count(diag: DiagnosticEngine, code: String) -> Int:
    var count = 0
    for i in range(len(diag.records)):
        if (
            diag.is_committed[i]
            and not diag.is_discarded[i]
            and diag.records[i].code == code
        ):
            count += 1
    return count


def _total_committed_errors(diag: DiagnosticEngine) -> Int:
    return diag.committed_error_count()


def _make_simple_fn_type(
    mut dm: DeclMaterializer,
    params: List[FnParamSpec],
    args: List[FnParamSpec],
    ret: TypeId,
    is_raising: Bool = False,
    error_type: TypeId = TypeId.INVALID,
    is_thin: Bool = True,
    is_static: Bool = False,
    is_implicit: Bool = False,
    is_async: Bool = False,
    arg_attrs_span: SliceSpan = SliceSpan.EMPTY,
) -> TypeId:
    var pspan = dm.arenas.types.intern_fn_param_slice(ImmSpan(params))
    var aspan = dm.arenas.types.intern_fn_param_slice(ImmSpan(args))
    var meta = FnMetadata(
        is_raising,
        error_type,
        False,
        is_static,
        is_implicit,
        False,
        is_thin,
        is_async,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        arg_attrs_span,
    )
    var midx = dm.arenas.types.intern_fn_metadata(meta)
    return dm.arenas.types.intern(TypeKind.fn_type(pspan, aspan, ret, midx))


def test_param_inf_moco_3300_fixpoint_before_defaults() raises:
    # 1. Staged 6-stage MOCO-3300 test:
    # `def store2[dt: DType, w: Int = 1, val: SIMD[dt, w] = SIMD[dt, w](0)]()`
    # called as `store2[val=SIMD[DType.float32, 4](1.0)]()` binds dt=float32, w=4 BEFORE w=1!
    var dm = DeclMaterializer()
    var dtype_t = dm.arenas.types.intern(TypeKind.dtype_type())
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var dt_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, dtype_t)
    )
    var w_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 1, int_t)
    )
    var simd_dt_w = dm.arenas.types.intern(TypeKind.simd_type(dt_pe, w_pe))

    var s_dt = dm.arenas.interner.intern("dt")
    var s_w = dm.arenas.interner.intern("w")
    var s_val = dm.arenas.interner.intern("val")

    var spec_dt = M3FnParamSpec(
        FnParamSpec(
            s_dt,
            dtype_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )
    var spec_w = M3FnParamSpec(
        FnParamSpec(
            s_w,
            int_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            True,
            dm.arenas.param_exprs.make_int(1, int_t),
        ),
        ParamPassingMode.pos_or_kw,
    )
    var spec_val = M3FnParamSpec(
        FnParamSpec(
            s_val,
            simd_dt_w,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            True,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )

    var dt_f32_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.dtype_val(UInt16(4)))
    )
    var w_4_pe = dm.arenas.param_exprs.make_int(4, int_t)
    var simd_f32_4 = dm.arenas.types.intern(
        TypeKind.simd_type(dt_f32_pe, w_4_pe)
    )

    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var f_span = FileSpan(FileId(0), 0, 10)
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var store2_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("store2"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var fn_tid = _make_simple_fn_type(
        dm,
        [spec_dt.base, spec_w.base, spec_val.base],
        List[FnParamSpec](),
        dm.arenas.types.intern(TypeKind.none_type()),
    )
    _ = dm.arenas.decls.set_signature(
        store2_decl,
        DeclSignature(
            store2_decl,
            fn_tid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var val_pv = PValue.simd_val(SliceSpan.EMPTY, simd_f32_4)
    var val_cv_idx = solver.m4.push_cvalue(
        CValue(simd_f32_4, OriginId.INVALID, ValueCategory.pvalue, True, val_pv)
    )
    var val_op = CallOperand(
        ExprId(1),
        AnyValuePayload.cvalue_idx(val_cv_idx),
        s_val,
        ArgUnpackStyle.keyword,
    )

    var empty_ops = List[CallOperand]()
    var hook = NoOpImplicitConvertHook()
    var res = run_call_param_inf[NoOpImplicitConvertHook](
        store2_decl,
        ImmSpan([val_op.copy()]),
        ImmSpan(empty_ops),
        ParamBindingMode.standard,
        hook,
        solver,
        dm,
        diag,
        f_span,
        is_speculative=False,
    )
    assert_true(res.success)
    assert_equal(len(res.resolved_params), 3)
    # w must be 4 (from deferred val), NOT default 1!
    var w_node = dm.arenas.param_exprs.nodes[Int(res.resolved_params[1].raw)]
    if case .value(.int_val(wv, _)) = w_node:
        assert_equal(wv, Int64(4))
    else:
        assert_true(False)

    # 2. Also verify direct staged Stage 3 -> Stage 4 -> Stage 5 ordering
    var slots: List[ParamInfSlot] = [
        ParamInfSlot.empty(spec_dt),
        ParamInfSlot.empty(spec_w),
        ParamInfSlot.empty(spec_val),
    ]
    var env = ParamMatcherEnv()
    env.type_param_deps[simd_dt_w] = [UInt32(0), UInt32(1)]
    env.defaults[UInt32(1)] = PValue.int_val(1, int_t)
    var inferred_map = Dict[UInt32, PValue]()
    inferred_map[UInt32(0)] = PValue.dtype_val(UInt16(4))
    inferred_map[UInt32(1)] = PValue.int_val(4, int_t)
    env.bound_slot_types[simd_f32_4.raw] = inferred_map^

    var assump = WhereAssumptionSet.empty()
    var exp_vals: List[Optional[PValue]] = [
        None,
        None,
        Optional[PValue](val_pv),
    ]
    var exp_exprs: List[ExprId] = [ExprId.INVALID, ExprId.INVALID, ExprId(1)]
    var exp_types: List[TypeId] = [TypeId.INVALID, TypeId.INVALID, simd_f32_4]
    var exp_holes: List[Bool] = [False, False, False]

    var staged = run_param_inf_staged(
        diag,
        slots,
        env,
        assump,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        store2_decl,
        ImmSpan(exp_vals),
        ImmSpan(exp_exprs),
        ImmSpan(exp_types),
        ImmSpan(exp_holes),
        ParamBindingMode.standard,
        False,
        False,
    )
    assert_true(staged.success)
    assert_true(slots[1].state == ParamSlotState.bound_inferred)
    if case .some(.int_val(w_res, _)) = slots[1].value:
        assert_equal(w_res, Int64(4))
    else:
        assert_true(False)


def test_param_inf_symbolic_where_default_eq4() raises:
    # Symbolic `where` default: `def g[N: Int, T: AnyType = Eq4[N]]()`
    # At declaration site (can_declare_implicit=True or with _): `T = Eq4[N]` stays symbolic
    # inside QuoteNode without imposing N == 4 on `g` itself.
    # At call site: N=4 passes `where`, N=5 fails `where`.
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var type_t = dm.arenas.types.type_type()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)

    var n_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, int_t)
    )
    var eq4_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Eq4"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var eq4_n_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            eq4_decl, dm.arenas.types.intern_param_slice([n_pe])
        )
    )
    var eq4_prop = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.eq,
            dm.arenas.param_exprs.push_args(
                [n_pe, dm.arenas.param_exprs.make_int(4, int_t)]
            ),
            dm.arenas.types.intern(TypeKind.mlir_int_type(1, False)),
        )
    )
    var eq4_cid = dm.arenas.constraints.intern(eq4_prop, 0, f_span)

    var spec_N = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("N"),
            int_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )
    var spec_T = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("T"),
            type_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            True,
            dm.arenas.param_exprs.make_type(eq4_n_tid),
        ),
        ParamPassingMode.pos_or_kw,
    )

    # 1. Partial hole `[_]` keeps `T = QuoteNode(Eq4[N])` without failing N == 4!
    var slots_partial: List[ParamInfSlot] = [
        ParamInfSlot.empty(spec_N),
        ParamInfSlot.empty(spec_T),
    ]
    var env_p = ParamMatcherEnv()
    env_p.default_param_deps[UInt32(1)] = [UInt32(0)]
    env_p.symbolic_defaults[UInt32(1)] = dm.arenas.param_exprs.make_type(
        eq4_n_tid
    )
    env_p.where_constraints.append(eq4_cid)
    var assump = WhereAssumptionSet.empty()

    var p_vals_none: List[Optional[PValue]] = [None, None]
    var p_exprs_none: List[ExprId] = [ExprId.INVALID, ExprId.INVALID]
    var p_types_none: List[TypeId] = [TypeId.INVALID, TypeId.INVALID]
    var p_holes_tf: List[Bool] = [True, False]
    var part_res = run_param_inf_staged(
        dm_diag,
        slots_partial,
        env_p,
        assump,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        eq4_decl,
        ImmSpan(p_vals_none),
        ImmSpan(p_exprs_none),
        ImmSpan(p_types_none),
        ImmSpan(p_holes_tf),
        ParamBindingMode.standard,
        False,
        False,
        dm.arenas.constraints,
    )
    assert_true(part_res.success)
    assert_true(slots_partial[1].has_symbolic_quote)
    assert_equal(len(part_res.deferred_constraints), 1)

    # 2. Call with N=4 passes `where`; N=5 fails `where`
    var slots_4: List[ParamInfSlot] = [
        ParamInfSlot.empty(spec_N),
        ParamInfSlot.empty(spec_T),
    ]
    var env_4 = ParamMatcherEnv()
    env_4.default_param_deps[UInt32(1)] = [UInt32(0)]
    env_4.symbolic_defaults[UInt32(1)] = dm.arenas.param_exprs.make_type(
        eq4_n_tid
    )
    env_4.where_constraints.append(eq4_cid)
    var res_4 = run_param_inf_staged(
        dm_diag,
        slots_4,
        env_4,
        assump,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        eq4_decl,
        ImmSpan(
            [Optional[PValue](PValue.int_val(4, int_t)), Optional[PValue](None)]
        ),
        ImmSpan([ExprId.INVALID, ExprId.INVALID]),
        ImmSpan([TypeId.INVALID, TypeId.INVALID]),
        ImmSpan([False, False]),
        ParamBindingMode.standard,
        False,
        False,
        dm.arenas.constraints,
    )
    assert_true(res_4.success)

    var slots_5: List[ParamInfSlot] = [
        ParamInfSlot.empty(spec_N),
        ParamInfSlot.empty(spec_T),
    ]
    var env_5 = ParamMatcherEnv()
    env_5.default_param_deps[UInt32(1)] = [UInt32(0)]
    env_5.symbolic_defaults[UInt32(1)] = dm.arenas.param_exprs.make_type(
        eq4_n_tid
    )
    env_5.where_constraints.append(eq4_cid)
    var res_5 = run_param_inf_staged(
        dm_diag,
        slots_5,
        env_5,
        assump,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        eq4_decl,
        ImmSpan(
            [Optional[PValue](PValue.int_val(5, int_t)), Optional[PValue](None)]
        ),
        ImmSpan([ExprId.INVALID, ExprId.INVALID]),
        ImmSpan([TypeId.INVALID, TypeId.INVALID]),
        ImmSpan([False, False]),
        ParamBindingMode.standard,
        False,
        False,
        dm.arenas.constraints,
    )
    assert_false(res_5.success)
    assert_equal(len(res_5.unprovable_constraints), 1)


def test_param_inf_holes_ellipsis_implicit_manager() raises:
    var dm = DeclMaterializer()
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var type_t = dm.arenas.types.type_type()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)

    # 1. Nested `_` hoisting via ImplicitParamManager (nominal vs comptime alias)
    var s_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Pointer"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var unbound_origin_spec = FnParamSpec(
        dm.arenas.interner.intern("origin"),
        dm.arenas.types.intern(TypeKind.origin_type(OriginMutability.imm())),
        ArgConvention.comptime_param,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var body_ptr = dm.arenas.types.intern(
        TypeKind.pointer_type(
            dm.arenas.types.intern(TypeKind.param_index_type(0, 0)),
            0,
            False,
        )
    )
    var gen_tid = dm.arenas.types.intern(
        TypeKind.generator_type(
            dm.arenas.types.intern_fn_param_slice([unbound_origin_spec]),
            body_ptr,
            SliceSpan.EMPTY,
        )
    )

    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var h_param = hoist_nested_wildcards_to_implicit(
        gen_tid,
        True,
        False,
        solver.deferred_ctx,
        dm,
        diag,
        f_span,
    )
    assert_equal(len(h_param[1]), 1)
    assert_equal(
        solver.deferred_ctx.implicit_manager.implicit_param_specs[
            Int(h_param[1][0])
        ].passing_mode,
        ParamPassingMode.infer_only,
    )

    var h_arg = hoist_nested_wildcards_to_implicit(
        gen_tid,
        False,
        False,
        solver.deferred_ctx,
        dm,
        diag,
        f_span,
    )
    assert_equal(len(h_arg[1]), 1)
    assert_equal(
        solver.deferred_ctx.implicit_manager.implicit_param_specs[
            Int(h_arg[1][0])
        ].passing_mode,
        ParamPassingMode.implicit_auto,
    )

    # Alias `ImmPtr[ImmPtr[T, _], _]` keeps inner `_` un-hoisted
    var h_alias = hoist_nested_wildcards_to_implicit(
        gen_tid,
        False,
        True,
        solver.deferred_ctx,
        dm,
        diag,
        f_span,
    )
    assert_equal(len(h_alias[1]), 0)
    assert_equal(h_alias[0], gen_tid)

    # 2. Trailing `...` (`with_ellipsis`) suppresses defaults, and `*_` / pos-after-... rejected
    var spec_a = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("a"),
            int_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )
    var spec_b = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("b"),
            int_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            True,
            dm.arenas.param_exprs.make_int(9, int_t),
        ),
        ParamPassingMode.pos_or_kw,
    )
    var slots_el: List[ParamInfSlot] = [
        ParamInfSlot.empty(spec_a),
        ParamInfSlot.empty(spec_b),
    ]
    var env_el = ParamMatcherEnv()
    env_el.defaults[UInt32(1)] = PValue.int_val(9, int_t)
    var assump = WhereAssumptionSet.empty()
    var el_res = run_param_inf_staged(
        diag,
        slots_el,
        env_el,
        assump,
        dm.arenas.param_exprs,
        dm.arenas.types,
        dm.arenas.origins,
        s_decl,
        ImmSpan(
            [Optional[PValue](PValue.int_val(5, int_t)), Optional[PValue](None)]
        ),
        ImmSpan([ExprId.INVALID, ExprId.INVALID]),
        ImmSpan([TypeId.INVALID, TypeId.INVALID]),
        ImmSpan([False, False]),
        ParamBindingMode.with_ellipsis,
        False,
        False,
    )
    assert_true(el_res.success)
    assert_true(el_res.generator_type.is_valid())
    assert_false(slots_el[1].value.__bool__())

    # `*_` rejection
    var star_wild = CallOperand(
        ExprId(1),
        AnyValuePayload.cvalue_idx(
            solver.m4.push_cvalue(
                CValue(
                    int_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
            )
        ),
        0,
        ArgUnpackStyle.star_args,
    )
    var bad_star = assign_operands_to_pogs(
        ImmSpan([spec_a]),
        ImmSpan([star_wild.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
        is_speculative=False,
        explicit_wildcard_indices=ImmSpan([0]),
    )
    assert_false(bad_star.success)
    assert_true(_committed_diag_count(diag, "invalid-variadic-wildcard") == 1)

    # 3. `propagate_body_constraints`
    var fn_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("outer_fn"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        fn_d,
        DeclSignature(
            fn_d,
            type_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var cid_prop = dm.arenas.constraints.intern(
        dm.arenas.param_exprs.make_bool(True), 0, f_span
    )
    propagate_body_constraints(fn_d, ImmSpan([cid_prop]), dm)
    assert_equal(
        Int(dm.arenas.decls.get_signature(fn_d).where_constraints.count), 1
    )


def test_param_inf_passing_kinds_and_variadic_t2_e8() raises:
    var dm = DeclMaterializer()
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)
    var solver = SolverContext()
    var diag = DiagnosticEngine()

    # 1. TraitAlias classification (`*Ts: Combo` -> `variadic_types`)
    var empty_trefs = List[TraitRefId]()
    var tr_a = dm.arenas.traits.intern_trait_ref(
        DeclId.INVALID,
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var tr_b = dm.arenas.traits.intern_trait_ref(
        DeclId.INVALID,
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var inter_tid = dm.arenas.types.intern(
        TypeKind.trait_intersection(
            dm.arenas.types.intern_trait_ref_slice([tr_a, tr_b])
        )
    )
    var pm_ts = classify_param_spec_passing_mode(
        inter_tid, True, ParamPassingMode.variadic_vals, dm.arenas.types
    )
    assert_equal(pm_ts, ParamPassingMode.variadic_types)
    var pm_vals = classify_param_spec_passing_mode(
        int_t, True, ParamPassingMode.variadic_types, dm.arenas.types
    )
    assert_equal(pm_vals, ParamPassingMode.variadic_vals)

    # 2. `//` (infer_only), `/` (pos_only), `*` (kw_only) enforcement
    var s_inf = dm.arenas.interner.intern("inf_p")
    var s_pos = dm.arenas.interner.intern("pos_p")
    var s_kw = dm.arenas.interner.intern("kw_p")
    var specs_ok: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                s_inf,
                int_t,
                ArgConvention.comptime_param,
                PassingKind.infer_only,
                True,
                dm.arenas.param_exprs.make_int(1, int_t),
            ),
            ParamPassingMode.infer_only,
        ),
        M3FnParamSpec(
            FnParamSpec(
                s_pos,
                int_t,
                ArgConvention.imm,
                PassingKind.pos_only,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_only,
        ),
        M3FnParamSpec(
            FnParamSpec(
                s_kw,
                int_t,
                ArgConvention.imm,
                PassingKind.kw_only,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.kw_only,
        ),
    ]
    var c1 = solver.m4.push_cvalue(
        CValue(int_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    var c2 = solver.m4.push_cvalue(
        CValue(int_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    var op_pos = CallOperand(
        ExprId(1), AnyValuePayload.cvalue_idx(c1), 0, ArgUnpackStyle.positional
    )
    var op_kw = CallOperand(
        ExprId(2), AnyValuePayload.cvalue_idx(c2), s_kw, ArgUnpackStyle.keyword
    )
    var ok_assign = assign_operands_to_pogs(
        ImmSpan(specs_ok),
        ImmSpan([op_pos.copy(), op_kw.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
    )
    assert_true(ok_assign.success)

    # Reject passing `pos_only` by keyword
    var op_bad_pos_kw = CallOperand(
        ExprId(3), AnyValuePayload.cvalue_idx(c1), s_pos, ArgUnpackStyle.keyword
    )
    var bad_assign = assign_operands_to_pogs(
        ImmSpan(specs_ok),
        ImmSpan([op_bad_pos_kw.copy(), op_kw.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
    )
    assert_false(bad_assign.success)
    assert_true(_committed_diag_count(diag, "invalid-keyword-argument") == 1)

    # 3. Two-`*` rejection & `**kwargs` rejection in `[...]`
    var specs_two_star: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                dm.arenas.interner.intern("Ts"),
                inter_tid,
                ArgConvention.comptime_param,
                PassingKind.variadic_types,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_types,
        ),
        M3FnParamSpec(
            FnParamSpec(
                dm.arenas.interner.intern("vals"),
                int_t,
                ArgConvention.comptime_param,
                PassingKind.variadic_vals,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_vals,
        ),
    ]
    var empty_ops = List[CallOperand]()
    var two_star_res = assign_operands_to_pogs(
        ImmSpan(specs_two_star),
        ImmSpan(empty_ops),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
    )
    assert_false(two_star_res.success)
    assert_true(_committed_diag_count(diag, "param-two-star-markers") == 1)

    var kw_res = assign_operands_to_pogs(
        ImmSpan(specs_ok),
        ImmSpan(empty_ops),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
        has_kwargs_param=True,
    )
    assert_false(kw_res.success)
    assert_true(_committed_diag_count(diag, "invalid-param-passing-kind") == 1)

    # 4. Bare `StructName` rejection (`"'<X>' is not concrete, use '[]' to bind missing parameters"`)
    var gen_struct = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("DefaultedBox"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var pd0 = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("T"),
            gen_struct,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        gen_struct,
        DeclSignature(
            gen_struct,
            dm.arenas.types.type_type(),
            dm.arenas.decls.push_decl_ids([pd0]),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var bare_d = check_concrete_type_not_bare_struct(
        gen_struct, False, dm, diag, f_span
    )
    assert_true(bare_d.__bool__())
    assert_true(_committed_diag_count(diag, "missing-type-params") == 1)

    # 5. MOCO-5418 VariadicPack element origin disjointness (`OriginNode.origin_element`)
    var pack_orig = dm.arenas.origins.intern_param_index_ref(
        0, 0, OriginMutability.mut()
    )
    var e0_orig = variadic_pack_element_origin(
        dm.arenas.origins,
        dm.arenas.param_exprs,
        dm.arenas.types,
        pack_orig,
        0,
        OriginMutability.mut(),
    )
    var e1_orig = variadic_pack_element_origin(
        dm.arenas.origins,
        dm.arenas.param_exprs,
        dm.arenas.types,
        pack_orig,
        1,
        OriginMutability.mut(),
    )
    assert_true(e0_orig != e1_orig)


def test_param_inf_origins_singleton_partial_alias_t2_e2_e6_e7() raises:
    var dm = DeclMaterializer()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)
    var solver = SolverContext()
    var diag = DiagnosticEngine()

    # 1. T2-E7 SingletonOriginNormalizer: `Origin` struct_val normalizes to SliceSpan.EMPTY
    var origin_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Origin"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var orig_struct_tid = dm.arenas.types.intern(
        TypeKind.struct_type(origin_decl, SliceSpan.EMPTY)
    )
    assert_true(
        is_singleton_origin_struct(
            orig_struct_tid,
            dm.arenas.types,
            dm.arenas.decls,
            dm.arenas.interner,
        )
    )
    var raw_pv = PValue.struct_val(
        orig_struct_tid,
        dm.arenas.param_exprs.push_args(
            [dm.arenas.param_exprs.make_bool(False)]
        ),
    )
    var norm_pv = normalize_singleton_origin_pval(
        raw_pv, dm.arenas.types, dm.arenas.decls, dm.arenas.interner
    )
    assert_true(norm_pv == PValue.struct_val(orig_struct_tid, SliceSpan.EMPTY))

    # 2. T2-E6 `self.origin` resolved as `DeclKind.param_decl`
    var view_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("View"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var orig_sym = dm.arenas.interner.intern("origin")
    var pd_orig = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            orig_sym,
            view_decl,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var imm_orig_t = dm.arenas.types.intern(
        TypeKind.origin_type(OriginMutability.imm())
    )
    _ = dm.arenas.decls.set_signature(
        pd_orig,
        DeclSignature(
            pd_orig,
            imm_orig_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    _ = dm.arenas.decls.set_signature(
        view_decl,
        DeclSignature(
            view_decl,
            dm.arenas.types.make_meta_type(
                dm.arenas.types.intern(
                    TypeKind.struct_type(view_decl, SliceSpan.EMPTY)
                )
            ),
            dm.arenas.decls.push_decl_ids([pd_orig]),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var concrete_orig = dm.arenas.origins.imm_static_origin()
    var view_inst_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            view_decl,
            dm.arenas.types.intern_param_slice(
                [
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.origin_val(concrete_orig))
                    )
                ]
            ),
        )
    )
    var self_orig_res = resolve_self_member_or_origin_param(
        view_inst_tid, orig_sym, dm, diag, solver, f_span
    )
    assert_true(self_orig_res.__bool__())
    assert_equal(self_orig_res.value()[1], DeclKind.param_decl)
    assert_equal(self_orig_res.value()[0], pd_orig)

    # 3. `resolve_origin_param_and_alias` (`make_span_2[A: Int, o: Origin]` / `Span[Int, _]`)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var span_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Span"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var bool_t = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var mut_sym = dm.arenas.interner.intern("mut")
    var t_sym = dm.arenas.interner.intern("T")
    var o_sym = dm.arenas.interner.intern("origin")
    var mut_orig_t = dm.arenas.types.intern(
        TypeKind.origin_type(OriginMutability.mut())
    )
    var pd_m = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            mut_sym,
            span_decl,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        pd_m,
        DeclSignature(
            pd_m,
            bool_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var pd_t = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            t_sym,
            span_decl,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        pd_t,
        DeclSignature(
            pd_t,
            dm.arenas.types.type_type(),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var pd_o = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            o_sym,
            span_decl,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        pd_o,
        DeclSignature(
            pd_o,
            mut_orig_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    dm.arenas.decls.set_param_specs(
        span_decl,
        dm.arenas.types.intern_fn_param_slice(
            [
                FnParamSpec(
                    mut_sym,
                    bool_t,
                    ArgConvention.comptime_param,
                    PassingKind.infer_only,
                    False,
                    ParamExprId.INVALID,
                ),
                FnParamSpec(
                    t_sym,
                    dm.arenas.types.type_type(),
                    ArgConvention.comptime_param,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                ),
                FnParamSpec(
                    o_sym,
                    mut_orig_t,
                    ArgConvention.comptime_param,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                ),
            ]
        ),
    )
    _ = dm.arenas.decls.set_signature(
        span_decl,
        DeclSignature(
            span_decl,
            dm.arenas.types.make_meta_type(
                dm.arenas.types.intern(
                    TypeKind.struct_type(span_decl, SliceSpan.EMPTY)
                )
            ),
            dm.arenas.decls.push_decl_ids([pd_m, pd_t, pd_o]),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var ref_mut_orig = dm.arenas.origins.intern_untracked_origin(
        OriginMutability.mut()
    )
    var o_res = resolve_origin_param_and_alias(
        span_decl,
        ImmSpan([dm.arenas.param_exprs.make_type(int_t), ParamExprId.INVALID]),
        ImmSpan([UInt32(0), UInt32(0)]),
        ImmSpan([ref_mut_orig]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(o_res.success)
    assert_true(o_res.bound_mut == OriginMutability.mut())

    # 4. T2-E2 `Outer2[Int].M` partial member alias mismatch note
    var string_t = dm.arenas.types.intern(TypeKind.string_type())
    var mm_d = check_partial_member_alias_mismatch_sema(
        int_t,
        string_t,
        "Outer2",
        "M",
        "T",
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(mm_d.__bool__())
    assert_true(_committed_diag_count(diag, "type-mismatch") == 1)
    var rec = diag.get_record(mm_d.value()).copy()
    assert_equal(len(rec.notes), 1)
    assert_true(
        Bool(
            rec.notes[0].message.find(
                "[compiler-limitation-partial-member-alias]"
            )
        )
    )

    # 5. `.mojoc` uninstantiated generic `where`: suppresses inconclusive, commits violated
    var mojoc_fn = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("mojoc_gen"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var sym_n = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, int_t)
    )
    var inc_prop = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.gt,
            dm.arenas.param_exprs.push_args(
                [sym_n, dm.arenas.param_exprs.make_int(0, int_t)]
            ),
            bool_t,
        )
    )
    var inc_cid = dm.arenas.constraints.intern(inc_prop, 0, f_span)
    var err_before = _total_committed_errors(diag)
    var m_inc = check_mojoc_generic_where(
        mojoc_fn, ImmSpan([inc_cid]), True, solver, dm, diag, f_span
    )
    assert_equal(m_inc.verdict, TriBool.unknown)
    assert_equal(_total_committed_errors(diag), err_before)

    var false_cid = dm.arenas.constraints.intern(
        dm.arenas.param_exprs.make_bool(False), 0, f_span
    )
    var m_viol = check_mojoc_generic_where(
        mojoc_fn, ImmSpan([false_cid]), True, solver, dm, diag, f_span
    )
    assert_equal(m_viol.verdict, TriBool.no)
    assert_equal(_committed_diag_count(diag, "where-violated"), 1)


def test_overload_fitness_4_tier_and_post_ties() raises:
    # Verify exact 4-tier lexicographic ranking + 2 order-independent post-ties
    var m_exact = OverloadFitnessMetrics(
        OverloadValidity.valid, 0, False, 0, 0, False, False
    )
    var m_imp = OverloadFitnessMetrics(
        OverloadValidity.valid, 2, False, 0, 0, False, False
    )
    assert_true(m_exact.is_better_than(m_imp))

    var m_vararg = OverloadFitnessMetrics(
        OverloadValidity.valid, 0, True, 0, 0, False, False
    )
    assert_true(m_exact.is_better_than(m_vararg))
    assert_true(m_vararg.is_better_than(m_imp))  # Tier 1 dominates Tier 2

    var m_conv = OverloadFitnessMetrics(
        OverloadValidity.valid, 0, False, 1, 0, False, False
    )
    assert_true(m_exact.is_better_than(m_conv))
    assert_true(m_conv.is_better_than(m_vararg))  # Tier 2 dominates Tier 3

    var m_pbind = OverloadFitnessMetrics(
        OverloadValidity.valid, 0, False, 0, 1, False, False
    )
    assert_true(m_exact.is_better_than(m_pbind))
    assert_true(m_pbind.is_better_than(m_conv))  # Tier 3 dominates Tier 4

    # Post-tie 1: `!is_static` (instance beats @staticmethod regardless of candidate order)
    def _mk_cand(d: UInt32, m: OverloadFitnessMetrics) -> CandidateEval:
        return CandidateEval(
            DeclId(d),
            m,
            TypeId.INVALID,
            OriginId.INVALID,
            ValueCategory.rvalue,
            List[ParamExprId](),
            List[ConstraintId](),
            DiagId.INVALID,
            String(""),
            False,
            ConstraintId.INVALID,
            False,
            False,
            String(""),
        )

    var c_static = _mk_cand(
        1,
        OverloadFitnessMetrics(
            OverloadValidity.valid, 0, False, 0, 1, True, False
        ),
    )
    var c_inst = _mk_cand(
        2,
        OverloadFitnessMetrics(
            OverloadValidity.valid, 0, False, 0, 1, False, False
        ),
    )
    var sel_s = select_best_candidates(
        ImmSpan([c_static.copy(), c_inst.copy()])
    )
    assert_equal(len(sel_s[0]), 1)
    assert_equal(sel_s[0][0], UInt32(1))

    # Post-tie 2: `!is_implicit_ctor` (explicit ctor beats @implicit ctor)
    var c_imp_ctor = _mk_cand(
        3,
        OverloadFitnessMetrics(
            OverloadValidity.valid, 0, False, 0, 1, False, True
        ),
    )
    var c_exp_ctor = _mk_cand(
        4,
        OverloadFitnessMetrics(
            OverloadValidity.valid, 0, False, 0, 1, False, False
        ),
    )
    var sel_c = select_best_candidates(
        ImmSpan([c_imp_ctor.copy(), c_exp_ctor.copy()])
    )
    assert_equal(len(sel_c[0]), 1)
    assert_equal(sel_c[0][0], UInt32(1))

    # Single inconclusive survivor retained; >= 2 survivors with inconclusive flagged
    var c_inc1 = _mk_cand(
        5,
        OverloadFitnessMetrics(
            OverloadValidity.fn_constraint_inconclusive,
            0,
            False,
            0,
            0,
            False,
            False,
        ),
    )
    var c_inc2 = _mk_cand(
        6,
        OverloadFitnessMetrics(
            OverloadValidity.fn_constraint_inconclusive,
            0,
            False,
            0,
            0,
            False,
            False,
        ),
    )
    var sel_one_inc = select_best_candidates(ImmSpan([c_inc1.copy()]))
    assert_equal(len(sel_one_inc[0]), 1)
    assert_true(sel_one_inc[1])
    var sel_two_inc = select_best_candidates(
        ImmSpan([c_inc1.copy(), c_inc2.copy()])
    )
    assert_equal(len(sel_two_inc[0]), 2)
    assert_true(sel_two_inc[1])


def test_overload_moco_5244_transactional_rollback_and_trait_safety() raises:
    # Two overloads: first requires TraitA (fails!), second accepts ConcreteB.
    # Verifies MOCO-5244 transactional rollback: rejected candidate 1 neither leaks
    # `trait-not-implemented` diagnostics nor mutates `m4.expr_types` / `deferred_ctx`!
    var dm = DeclMaterializer()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)
    var solver = SolverContext()
    var diag = DiagnosticEngine()

    var trait_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.trait_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("TraitA"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var empty_trefs = List[TraitRefId]()
    var tref_a = dm.arenas.traits.intern_trait_ref(
        trait_d,
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var trait_a_tid = dm.arenas.types.intern(TypeKind.trait_type(tref_a))
    _ = dm.arenas.decls.set_signature(
        trait_d,
        DeclSignature(
            trait_d,
            dm.arenas.types.make_meta_type(trait_a_tid),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var struct_b = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("ConcreteB"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var b_tid = dm.arenas.types.intern(
        TypeKind.struct_type(struct_b, SliceSpan.EMPTY)
    )
    _ = dm.arenas.decls.set_signature(
        struct_b,
        DeclSignature(
            struct_b,
            dm.arenas.types.make_meta_type(b_tid),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var fn1 = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("pick"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var fn1_t = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                dm.arenas.interner.intern("x"),
                trait_a_tid,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        int_t,
    )
    _ = dm.arenas.decls.set_signature(
        fn1,
        DeclSignature(
            fn1,
            fn1_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var fn2 = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("pick"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var fn2_t = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                dm.arenas.interner.intern("x"),
                b_tid,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        b_tid,
    )
    _ = dm.arenas.decls.set_signature(
        fn2,
        DeclSignature(
            fn2,
            fn2_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var arg_idx = solver.m4.push_cvalue(
        CValue(b_tid, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    var arg_op = CallOperand(
        ExprId(10),
        AnyValuePayload.cvalue_idx(arg_idx),
        0,
        ArgUnpackStyle.positional,
    )
    var os = OverloadSet(
        ScopeId.INVALID,
        ExprId(20),
        CallSyntax.direct_call,
        dm.arenas.interner.intern("pick"),
        TypeId.INVALID,
        TypeId.INVALID,
        solver.m4.push_decls([fn1, fn2]),
        False,
        DiagId.INVALID,
    )
    var empty_ops = List[CallOperand]()
    var resolver = OverloadResolver()
    var res = resolver.resolve_call(
        os,
        ImmSpan(empty_ops),
        ImmSpan([arg_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(res.success)
    assert_equal(res.selected_decl, fn2)
    assert_equal(res.value.type_id, b_tid)
    # Zero leaked diagnostics from rejected TraitA candidate!
    assert_equal(_total_committed_errors(diag), 0)
    assert_equal(solver.m4.expr_types[ExprId(20)], b_tid)


def test_overload_implicit_convert_moco_2742_and_fn_subtype_moco_4470() raises:
    var src = """
@fieldwise_init
struct A(Copyable, Deinitable):
    var x: Int

@fieldwise_init
struct B(Copyable, Deinitable):
    var x: Int
    @implicit
    def __init__(out self, a: A):
        self.x = a.x

@fieldwise_init
struct C(Copyable, Deinitable):
    var x: Int
    @implicit
    def __init__(out self, b: B):
        self.x = b.x

@fieldwise_init
struct ExplicitOnly(Copyable, Deinitable):
    var x: Int
    def __init__(out self, a: A):
        self.x = a.x

@fieldwise_init
struct DepB(Copyable, Deinitable):
    var x: Int
    @deprecated("use explicit")
    @implicit
    def __init__(out self, a: A):
        self.x = a.x
"""
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "test_imp.mojo", src, fid, fdecl, mscope
    )
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var f_span = FileSpan(fid, 0, 10)

    var dA = _find_decl_in_scope(dm, mscope, "A").value()
    var dB = _find_decl_in_scope(dm, mscope, "B").value()
    var dC = _find_decl_in_scope(dm, mscope, "C").value()
    var dExp = _find_decl_in_scope(dm, mscope, "ExplicitOnly").value()
    var dDep = _find_decl_in_scope(dm, mscope, "DepB").value()

    var tA = dm.arenas.types.intern(TypeKind.struct_type(dA, SliceSpan.EMPTY))
    var tB = dm.arenas.types.intern(TypeKind.struct_type(dB, SliceSpan.EMPTY))
    var tC = dm.arenas.types.intern(TypeKind.struct_type(dC, SliceSpan.EMPTY))
    var tExp = dm.arenas.types.intern(
        TypeKind.struct_type(dExp, SliceSpan.EMPTY)
    )
    var tDep = dm.arenas.types.intern(
        TypeKind.struct_type(dDep, SliceSpan.EMPTY)
    )

    var a_cv = CValue(tA, OriginId.INVALID, ValueCategory.rvalue, False, None)
    # 1. Single-step A -> B succeeds
    var ok_ab = resolve_implicit_conversion(a_cv, tB, solver, dm, diag, f_span)
    assert_true(ok_ab[0])
    assert_equal(ok_ab[1].type_id, tB)

    # 2. Chained A -> B -> C fails (`implicit-convert-disallowed`)
    var bad_ac = resolve_implicit_conversion(a_cv, tC, solver, dm, diag, f_span)
    assert_false(bad_ac[0])
    assert_equal(_committed_diag_count(diag, "implicit-convert-disallowed"), 1)

    # 3. Non-@implicit constructor fails upfront (`implicit-convert-disallowed`)
    var bad_exp = resolve_implicit_conversion(
        a_cv, tExp, solver, dm, diag, f_span
    )
    assert_false(bad_exp[0])
    assert_equal(_committed_diag_count(diag, "implicit-convert-disallowed"), 2)

    # 4. `@deprecated` `@implicit` succeeds with warning
    var warn_before = diag.committed_warning_count()
    var ok_dep = resolve_implicit_conversion(
        a_cv, tDep, solver, dm, diag, f_span
    )
    assert_true(ok_dep[0])
    assert_equal(diag.committed_warning_count(), warn_before + 1)

    # 5. MOCO-2742 uniform `param_list_val` validation
    var pl_a = PValue.param_list_val(tA, SliceSpan.EMPTY)
    var m2742_ok = validate_param_list_elements_moco2742(
        pl_a, tB, solver, dm, diag, f_span
    )
    assert_true(m2742_ok[0])
    assert_equal(m2742_ok[1], UInt32(2))

    # 6. MOCO-4470 `raises Never` <-> non-raising +0, `raises Error` +1, async mismatch
    var never_t = dm.arenas.types.intern(TypeKind.never_type())
    var none_t = dm.arenas.types.intern(TypeKind.none_type())
    var err_t = dm.arenas.types.intern(TypeKind.string_type())

    var fn_non = _make_simple_fn_type(
        dm, List[FnParamSpec](), List[FnParamSpec](), none_t, is_raising=False
    )
    var fn_never = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        List[FnParamSpec](),
        none_t,
        is_raising=True,
        error_type=never_t,
    )
    var fn_err = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        List[FnParamSpec](),
        none_t,
        is_raising=True,
        error_type=err_t,
    )

    assert_true(
        can_zero_cost_convert_fn_types(fn_never, fn_non, solver, dm, dm_diag)
    )
    assert_true(
        can_zero_cost_convert_fn_types(fn_non, fn_never, solver, dm, dm_diag)
    )
    assert_false(
        can_zero_cost_convert_fn_types(fn_err, fn_non, solver, dm, dm_diag)
    )

    var m_n_to_e = match_function_types_overload(
        fn_non, fn_err, solver, dm, diag, True, f_span
    )
    assert_true(m_n_to_e.matched)
    assert_equal(m_n_to_e.num_implicit_conversions, UInt32(1))

    var m_e_to_n = match_function_types_overload(
        fn_err, fn_non, solver, dm, diag, True, f_span
    )
    assert_false(m_e_to_n.matched)

    # FnAsyncSideTable async check
    var fn_async = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        List[FnParamSpec](),
        none_t,
        is_async=True,
    )
    var m_async_bad = match_function_types_overload(
        fn_async, fn_non, solver, dm, diag, True, f_span
    )
    assert_false(m_async_bad.matched)


def test_overload_operators_reflected_and_ctor_box() raises:
    var src = """
comptime Int = __mlir_type.index

struct Bool(Copyable, Deinitable):
    pass

struct Box(Copyable, Deinitable):
    var v: Int
    def __init__(out self, v: Int):
        self.v = v
    def __radd__(self, lhs: Int) -> Box:
        return Box(lhs + self.v)
    def __gt__(self, lhs: Int) -> Bool:
        return self.v > lhs
    def __contains__(self, x: Int) -> Bool:
        return self.v == x

@fieldwise_init
struct FW(Copyable, Deinitable):
    var a: Int
    var b: Int

struct CtorBox[N: Int](Copyable, Deinitable):
    def __init__(out self) where Self.N == 0:
        pass
    def __init__(out self, x: Int) where Self.N == 1:
        pass
"""
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "test_ops.mojo", src, fid, fdecl, mscope
    )
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var f_span = FileSpan(fid, 0, 10)

    var dBox = _find_decl_in_scope(dm, mscope, "Box").value()
    var dFW = _find_decl_in_scope(dm, mscope, "FW").value()
    var dCtor = _find_decl_in_scope(dm, mscope, "CtorBox").value()

    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var box_t = dm.arenas.types.intern(
        TypeKind.struct_type(dBox, SliceSpan.EMPTY)
    )
    var fw_t = dm.arenas.types.intern(
        TypeKind.struct_type(dFW, SliceSpan.EMPTY)
    )

    # Resolve Int parameter type inside Box methods to match `int_t` or parsed Int
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, dBox, f_span)
        _ = dm.materialize_decl_body(dm_diag, dBox, f_span)
    except:
        pass
    var box_sig = dm.arenas.decls.get_signature(dBox).copy()
    var radd_d = _find_decl_in_scope(
        dm, box_sig.members_scope, "__radd__"
    ).value()
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, radd_d, f_span)
    except:
        pass
    var radd_fn_t = dm.arenas.decls.get_signature(radd_d).type_id
    var parsed_int_t = int_t
    if case .fn_type(_, aspan, _, _) = dm.arenas.types.get(radd_fn_t).kind:
        var av = dm.arenas.types.fn_param_slice_view(aspan)
        if len(av) >= 2:
            parsed_int_t = av[1].type_id

    var lhs_int_idx = solver.m4.push_cvalue(
        CValue(
            parsed_int_t, OriginId.INVALID, ValueCategory.rvalue, False, None
        )
    )
    var rhs_box_idx = solver.m4.push_cvalue(
        CValue(box_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    var lhs_op = CallOperand(
        ExprId(1),
        AnyValuePayload.cvalue_idx(lhs_int_idx),
        0,
        ArgUnpackStyle.positional,
    )
    var rhs_op = CallOperand(
        ExprId(2),
        AnyValuePayload.cvalue_idx(rhs_box_idx),
        0,
        ArgUnpackStyle.positional,
    )

    # 1. `lhs + Box` -> `Box.__radd__(lhs)`
    var add_res = resolve_binary_op(
        dm.arenas.interner.intern("__add__"),
        dm.arenas.interner.intern("__radd__"),
        lhs_op,
        rhs_op,
        mscope,
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(add_res.success)
    assert_equal(add_res.selected_decl, radd_d)

    # 2. `0 < Box` -> `Box.__gt__(0)`
    var lt_res = resolve_reflected_comparison(
        AstBinaryOp.cmp_lt, lhs_op, rhs_op, mscope, solver, dm, diag, f_span
    )
    assert_true(lt_res.success)

    # 3. `0 in Box` -> `Box.__contains__(0)`
    var in_res = resolve_in_op(
        False, lhs_op, rhs_op, mscope, solver, dm, diag, f_span
    )
    assert_true(in_res.success)

    var empty_ops = List[CallOperand]()
    # 4. `@fieldwise_init` synthesized type_call on `FW(1, 2)`
    var fw_res = resolve_type_call(
        fw_t,
        ImmSpan(empty_ops),
        ImmSpan([lhs_op.copy(), lhs_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(fw_res.success)
    assert_true(fw_res.is_synthesized_fieldwise)
    assert_equal(fw_res.value.type_id, fw_t)

    # 5. `CtorBox[0]()` succeeds (0-arg ctor), `CtorBox[0](1)` fails, `CtorBox[1](1)` succeeds
    var c0_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dCtor,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_int(0, int_t)]
            ),
        )
    )
    var c1_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dCtor,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_int(1, int_t)]
            ),
        )
    )
    var ctor0_ok = resolve_type_call(
        c0_t,
        ImmSpan(empty_ops),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(ctor0_ok.success)

    var ctor1_bad = resolve_type_call(
        c1_t,
        ImmSpan(empty_ops),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_false(ctor1_bad.success)

    var ctor1_ok = resolve_type_call(
        c1_t,
        ImmSpan(empty_ops),
        ImmSpan([lhs_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(ctor1_ok.success)


def test_overload_rule_e3_e4_holder26b_and_witness_matcher() raises:
    var src = """
struct Int(Copyable, Deinitable):
    pass

trait SimpleTrait:
    def check(self, x: Int) -> Int:
        ...

struct Holder26b[T: AnyType](Movable):
    comptime Elem = Int

    def __init__(out self):
        pass

    def check_elem(self) where Self.T == Self.Elem else "elem must match":
        pass

struct GoodImpl(SimpleTrait):
    def __init__(out self):
        pass
    def check(self, x: Int) -> Int:
        return x

struct BadImpl(SimpleTrait):
    def __init__(out self):
        pass
    def check(self, mut x: Int) -> Int:
        return x
"""
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "test_e3_e4.mojo", src, fid, fdecl, mscope
    )
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var f_span = FileSpan(fid, 0, 10)

    var dHolder = _find_decl_in_scope(dm, mscope, "Holder26b").value()
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, dHolder, f_span)
        _ = dm.materialize_decl_body(dm_diag, dHolder, f_span)
    except:
        pass
    var h_sig = dm.arenas.decls.get_signature(dHolder).copy()
    var check_elem_d = _find_decl_in_scope(
        dm, h_sig.members_scope, "check_elem"
    ).value()

    var string_t = dm.arenas.types.intern(TypeKind.string_type())
    var holder_str_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dHolder,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(string_t)]
            ),
        )
    )

    # 1. Rule E4: `Holder26b[String]().check_elem()` -> exact 1 `"unsatisfied-where"`
    # with `custom_else_msg = "elem must match"` and 0 `undefined-member`/`no-matching-overload`!
    var os_e4 = OverloadSet(
        mscope,
        ExprId(100),
        CallSyntax.method_call,
        dm.arenas.interner.intern("check_elem"),
        holder_str_t,
        TypeId.INVALID,
        solver.m4.push_decls([check_elem_d]),
        False,
        DiagId.INVALID,
    )
    var empty_ops = List[CallOperand]()
    var resolver = OverloadResolver()
    var e4_res = resolver.resolve_call(
        os_e4,
        ImmSpan(empty_ops),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_false(e4_res.success)
    assert_true(os_e4.is_erroneous)
    assert_equal(_committed_diag_count(diag, "unsatisfied-where"), 1)
    assert_equal(_committed_diag_count(diag, "no-matching-overload"), 0)
    assert_equal(_committed_diag_count(diag, "undefined-member"), 0)
    assert_true(dm.arenas.types.is_error_type(e4_res.value.type_id))
    var e4_rec = diag.get_record(e4_res.primary_diag).copy()
    assert_true(e4_rec.custom_else_msg.__bool__())
    assert_equal(e4_rec.custom_else_msg.value(), "elem must match")

    # 2. Rule E3: Error receiver / operand suppresses all extra overload diagnostics
    var err_before = _total_committed_errors(diag)
    var prim_d = e4_res.primary_diag
    var err_t = dm.arenas.types.make_error_type(prim_d)
    var os_e3 = OverloadSet(
        mscope,
        ExprId(101),
        CallSyntax.method_call,
        dm.arenas.interner.intern("check_elem"),
        err_t,
        TypeId.INVALID,
        solver.m4.push_decls([check_elem_d]),
        False,
        DiagId.INVALID,
    )
    var e3_res = resolver.resolve_call(
        os_e3,
        ImmSpan(empty_ops),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_false(e3_res.success)
    assert_true(os_e3.is_erroneous)
    assert_equal(os_e3.primary_diag, prim_d)
    assert_equal(_total_committed_errors(diag), err_before)

    # 3. FnWitnessMatcher completing `fn_matching.resolve_conformance_member`
    var dTrait = _find_decl_in_scope(dm, mscope, "SimpleTrait").value()
    var dGood = _find_decl_in_scope(dm, mscope, "GoodImpl").value()
    var dBad = _find_decl_in_scope(dm, mscope, "BadImpl").value()
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, dTrait, f_span)
        _ = dm.materialize_decl_body(dm_diag, dTrait, f_span)
        _ = solver.materialize_decl_sig(dm, dm_diag, dGood, f_span)
        _ = dm.materialize_decl_body(dm_diag, dGood, f_span)
        _ = solver.materialize_decl_sig(dm, dm_diag, dBad, f_span)
        _ = dm.materialize_decl_body(dm_diag, dBad, f_span)
    except:
        pass
    var tr_mem = _find_decl_in_scope(
        dm, dm.arenas.decls.get_signature(dTrait).members_scope, "check"
    ).value()
    var good_mem = _find_decl_in_scope(
        dm, dm.arenas.decls.get_signature(dGood).members_scope, "check"
    ).value()
    var bad_mem = _find_decl_in_scope(
        dm, dm.arenas.decls.get_signature(dBad).members_scope, "check"
    ).value()
    var tref_simple = TraitRefId.INVALID
    if case .meta_type(mt) = dm.arenas.types.get(
        dm.arenas.decls.get_signature(dTrait).type_id
    ).kind:
        if case .trait_type(tr) = dm.arenas.types.get(mt).kind:
            tref_simple = tr
    var good_tid = dm.arenas.types.intern(
        TypeKind.struct_type(dGood, SliceSpan.EMPTY)
    )
    var bad_tid = dm.arenas.types.intern(
        TypeKind.struct_type(dBad, SliceSpan.EMPTY)
    )

    var w_matcher = FnWitnessMatcher()
    var good_verdict = w_matcher.match_fn_witness(
        good_mem,
        tr_mem,
        good_tid,
        tref_simple,
        solver.eval_ctx,
        dm,
        dm_diag,
        solver.m4,
        f_span,
    )
    assert_equal(good_verdict[0], FnWitnessMatchVerdict.matched)

    var bad_verdict = w_matcher.match_fn_witness(
        bad_mem,
        tr_mem,
        bad_tid,
        tref_simple,
        solver.eval_ctx,
        dm,
        dm_diag,
        solver.m4,
        f_span,
    )
    assert_equal(
        bad_verdict[0],
        FnWitnessMatchVerdict.mismatch_mutability_or_convention,
    )

    # Also exercise `resolve_conformance_member` with explicit `FnWitnessMatcher` directly
    _ = register_struct_and_injected_conformances(
        dm, dm_diag, solver.eval_ctx, solver.inliner, dGood, f_span
    )
    var cid_good = ConformanceId.INVALID
    for ci in range(Int(dm.arenas.conformances.count())):
        var rec = dm.arenas.conformances.get(ConformanceId(UInt32(ci))).copy()
        if rec.target_decl == dGood and rec.spec.trait_ref == tref_simple:
            cid_good = ConformanceId(UInt32(ci))
            break
    assert_true(cid_good.is_valid())
    var wit_opt = resolve_conformance_member(
        w_matcher,
        dm,
        dm_diag,
        solver.eval_ctx,
        solver.m4,
        cid_good,
        tr_mem,
        good_tid,
        f_span,
    )
    assert_true(wit_opt.__bool__())
    assert_equal(wit_opt.value().impl_decl, good_mem)


def test_r2_unbound_reject_moco3300_overload_and_debruijn() raises:
    # Probe 1 / Bug 1: OverloadResolver rejects unbound generic params when can_declare_implicit == False
    var src = """
comptime Int = __mlir_type.index

def need_t[T: AnyType]():
    pass

def unbound_fn[T: AnyType](x: Int):
    pass

struct OuterGen[T: AnyType](Movable):
    var val: Self.T
    def __init__(out self, var val: Self.T):
        self.val = val^
"""
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "test_r2_1.mojo", src, fid, fdecl, mscope
    )
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var f_span = FileSpan(fid, 0, 10)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_t = dm.arenas.types.intern(TypeKind.string_type())
    var dtype_t = dm.arenas.types.intern(TypeKind.dtype_type())

    var need_t_d = _find_decl_in_scope(dm, mscope, "need_t").value()
    var unbound_fn_d = _find_decl_in_scope(dm, mscope, "unbound_fn").value()

    solver.deferred_ctx.can_declare_implicit = False
    var empty_ops = List[CallOperand]()
    var resolver = OverloadResolver()

    var os_need = OverloadSet(
        mscope,
        ExprId(200),
        CallSyntax.direct_call,
        dm.arenas.interner.intern("need_t"),
        TypeId.INVALID,
        TypeId.INVALID,
        solver.m4.push_decls([need_t_d]),
        False,
        DiagId.INVALID,
    )
    var res_need = resolver.resolve_call(
        os_need,
        ImmSpan(empty_ops),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_false(res_need.success)

    var int_cv_idx = solver.m4.push_cvalue(
        CValue(
            int_t,
            OriginId.INVALID,
            ValueCategory.rvalue,
            True,
            PValue.int_val(1, int_t),
        )
    )
    var int_op = CallOperand(
        ExprId(201),
        AnyValuePayload.cvalue_idx(int_cv_idx),
        0,
        ArgUnpackStyle.positional,
    )
    var os_unbound = OverloadSet(
        mscope,
        ExprId(202),
        CallSyntax.direct_call,
        dm.arenas.interner.intern("unbound_fn"),
        TypeId.INVALID,
        TypeId.INVALID,
        solver.m4.push_decls([unbound_fn_d]),
        False,
        DiagId.INVALID,
    )
    var res_unbound = resolver.resolve_call(
        os_unbound,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_false(res_unbound.success)

    # Probe 5 / Bug 2: MOCO-3300 dependent explicit params end-to-end via OverloadResolver.resolve_call
    var dt_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, dtype_t)
    )
    var w_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 1, int_t)
    )
    var simd_dt_w = dm.arenas.types.intern(TypeKind.simd_type(dt_pe, w_pe))
    var s_dt = dm.arenas.interner.intern("dt")
    var s_w = dm.arenas.interner.intern("w")
    var s_val = dm.arenas.interner.intern("val")
    var store2_fn_tid = _make_simple_fn_type(
        dm,
        [
            FnParamSpec(
                s_dt,
                dtype_t,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                s_w,
                int_t,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                dm.arenas.param_exprs.make_int(1, int_t),
            ),
            FnParamSpec(
                s_val,
                simd_dt_w,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                ParamExprId.INVALID,
            ),
        ],
        List[FnParamSpec](),
        simd_dt_w,
    )
    var mod_id = dm.arenas.decls.get_entry(fdecl).owner_module
    var store2_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("store2_ov"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        store2_d,
        DeclSignature(
            store2_d,
            store2_fn_tid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var dt_f32_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.dtype_val(UInt16(4)))
    )
    var w_4_pe = dm.arenas.param_exprs.make_int(4, int_t)
    var simd_f32_4 = dm.arenas.types.intern(
        TypeKind.simd_type(dt_f32_pe, w_4_pe)
    )
    var val_cv = solver.m4.push_cvalue(
        CValue(
            simd_f32_4,
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            PValue.simd_val(SliceSpan.EMPTY, simd_f32_4),
        )
    )
    var val_op = CallOperand(
        ExprId(203),
        AnyValuePayload.cvalue_idx(val_cv),
        s_val,
        ArgUnpackStyle.keyword,
    )
    var os_store2 = OverloadSet(
        mscope,
        ExprId(204),
        CallSyntax.direct_call,
        dm.arenas.interner.intern("store2_ov"),
        TypeId.INVALID,
        TypeId.INVALID,
        solver.m4.push_decls([store2_d]),
        False,
        DiagId.INVALID,
    )
    var res_store2 = resolver.resolve_call(
        os_store2,
        ImmSpan([val_op.copy()]),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(res_store2.success)
    assert_equal(res_store2.value.type_id, simd_f32_4)

    # Probe 2 / Finding 3: De Bruijn depth-1 (struct) vs depth-0 (method) collision + ParamMatcher d==0
    var dOuterGen = _find_decl_in_scope(dm, mscope, "OuterGen").value()
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, dOuterGen, f_span)
    except:
        pass
    var type_t = dm.arenas.types.type_type()
    var struct_d1_t = dm.arenas.types.intern(TypeKind.param_index_type(1, 0))
    var fn_d0_t = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var pair_ret_t = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice([struct_d1_t, fn_d0_t])
        )
    )
    var method_tid = _make_simple_fn_type(
        dm,
        [
            FnParamSpec(
                dm.arenas.interner.intern("U"),
                type_t,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        [
            FnParamSpec(
                StringInterner.SYM_SELF,
                struct_d1_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("x"),
                struct_d1_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("y"),
                fn_d0_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
        ],
        pair_ret_t,
    )
    var pair_m_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("pair_ret"),
            dOuterGen,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        pair_m_d,
        DeclSignature(
            pair_m_d,
            method_tid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var outer_int_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dOuterGen,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    var str_cv = solver.m4.push_cvalue(
        CValue(str_t, OriginId.INVALID, ValueCategory.rvalue, False, None)
    )
    var str_op = CallOperand(
        ExprId(205),
        AnyValuePayload.cvalue_idx(str_cv),
        0,
        ArgUnpackStyle.positional,
    )
    var os_pair = OverloadSet(
        mscope,
        ExprId(206),
        CallSyntax.method_call,
        dm.arenas.interner.intern("pair_ret"),
        outer_int_t,
        TypeId.INVALID,
        solver.m4.push_decls([pair_m_d]),
        False,
        DiagId.INVALID,
    )
    var res_pair = resolver.resolve_call(
        os_pair,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy(), str_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(res_pair.success)
    var expected_pair_t = dm.arenas.types.intern(
        TypeKind.tuple_type(dm.arenas.types.intern_type_slice([int_t, str_t]))
    )
    assert_equal(res_pair.value.type_id, expected_pair_t)

    # Verify ParamMatcher rejects d==1 against active d==0 slots
    var matcher = ParamMatcher()
    var hook = NoOpImplicitConvertHook()
    var d1_slots: List[ParamInfSlot] = [
        ParamInfSlot.empty(
            M3FnParamSpec(
                FnParamSpec(
                    dm.arenas.interner.intern("U"),
                    type_t,
                    ArgConvention.comptime_param,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                ),
                ParamPassingMode.pos_or_kw,
            )
        )
    ]
    var d1_mres = matcher.match_types_with_slots(
        int_t,
        struct_d1_t,
        d1_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(d1_mres.outcome == UnifyOutcome.failed())


def test_r2_ctor_deduction_and_fieldwise_where() raises:
    # Probe 3 & Probe 4 / Bug 3 / Finding 4:
    # Box(1), DefaultBox(), BoxFW(1), and PositiveBox[0](1) @fieldwise_init `where`
    var src = """
comptime Int = __mlir_type.index

struct Box[T: AnyType](Movable):
    var val: Self.T
    def __init__(out self, var x: Self.T):
        self.val = x^

struct DefaultBox[T: AnyType = Int](Movable):
    def __init__(out self):
        pass

@fieldwise_init
struct PositiveBox[N: Int](Copyable, Deinitable) where N > 0:
    var x: Int

@fieldwise_init
struct BoxFW[T: AnyType](Copyable, Deinitable):
    var x: Self.T
"""
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "test_r2_2.mojo", src, fid, fdecl, mscope
    )
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var f_span = FileSpan(fid, 0, 10)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())

    var dBox = _find_decl_in_scope(dm, mscope, "Box").value()
    var dDefBox = _find_decl_in_scope(dm, mscope, "DefaultBox").value()
    var dPosBox = _find_decl_in_scope(dm, mscope, "PositiveBox").value()
    var dBoxFW = _find_decl_in_scope(dm, mscope, "BoxFW").value()
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, dBox, f_span)
        _ = solver.materialize_decl_sig(dm, dm_diag, dDefBox, f_span)
        _ = solver.materialize_decl_sig(dm, dm_diag, dPosBox, f_span)
        _ = solver.materialize_decl_sig(dm, dm_diag, dBoxFW, f_span)
    except:
        pass

    var empty_ops = List[CallOperand]()
    var int_cv = solver.m4.push_cvalue(
        CValue(
            int_t,
            OriginId.INVALID,
            ValueCategory.rvalue,
            True,
            PValue.int_val(1, int_t),
        )
    )
    var int_op = CallOperand(
        ExprId(300),
        AnyValuePayload.cvalue_idx(int_cv),
        0,
        ArgUnpackStyle.positional,
    )

    # 1. Box(1) -> Box[Int]
    var box_uninst = dm.arenas.types.intern(
        TypeKind.struct_type(dBox, SliceSpan.EMPTY)
    )
    var box_res = resolve_type_call(
        box_uninst,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(box_res.success)
    var box_int_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dBox,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    assert_equal(box_res.value.type_id, box_int_t)

    # 2. DefaultBox() -> DefaultBox[Int]
    var defbox_uninst = dm.arenas.types.intern(
        TypeKind.struct_type(dDefBox, SliceSpan.EMPTY)
    )
    var defbox_res = resolve_type_call(
        defbox_uninst,
        ImmSpan(empty_ops),
        ImmSpan(empty_ops),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(defbox_res.success)
    var defbox_int_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dDefBox,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    assert_equal(defbox_res.value.type_id, defbox_int_t)

    # 3. @fieldwise_init BoxFW(1) -> BoxFW[Int]
    var boxfw_uninst = dm.arenas.types.intern(
        TypeKind.struct_type(dBoxFW, SliceSpan.EMPTY)
    )
    var boxfw_res = resolve_type_call(
        boxfw_uninst,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(boxfw_res.success)
    assert_true(boxfw_res.is_synthesized_fieldwise)
    var boxfw_int_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dBoxFW,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    assert_equal(boxfw_res.value.type_id, boxfw_int_t)

    # 4. @fieldwise_init PositiveBox[0](1) -> rejected with `unsatisfied-where` (Rule E4); PositiveBox[1](1) -> ok
    var pos0_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dPosBox,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_int(0, int_t)]
            ),
        )
    )
    var pos0_res = resolve_type_call(
        pos0_t,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_false(pos0_res.success)
    assert_equal(_committed_diag_count(diag, "unsatisfied-where"), 1)

    var pos1_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            dPosBox,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_int(1, int_t)]
            ),
        )
    )
    var pos1_res = resolve_type_call(
        pos1_t,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy()]),
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(pos1_res.success)


def test_r2_ref_mutability_origin_and_copyable_import_decl() raises:
    # Challenger Bugs 4 & 5: ref[imm] -> ref[mut] rejected, unrelated TriBool.unknown rejected,
    # and Copyable import_decl unwrapping with real std.mojoc (plus synthetic import_decl)
    var dm = DeclMaterializer()
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    _ = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())

    var imm_static = dm.arenas.origins.intern_static_origin(
        OriginMutability.imm()
    )
    var mut_static = dm.arenas.origins.intern_static_origin(
        OriginMutability.mut()
    )
    var imm_untracked = dm.arenas.origins.intern_untracked_origin(
        OriginMutability.imm()
    )
    var mut_untracked = dm.arenas.origins.intern_untracked_origin(
        OriginMutability.mut()
    )
    var any_mut = dm.arenas.origins.intern_any_origin(OriginMutability.mut())

    var ref_imm_static = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, imm_static, 0)
    )
    var ref_mut_static = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, mut_static, 0)
    )
    var ref_imm_untracked = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, imm_untracked, 0)
    )
    var ref_mut_untracked = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, mut_untracked, 0)
    )
    var ref_any_mut = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, any_mut, 0)
    )

    var fn_ret_imm_st = _make_simple_fn_type(
        dm, List[FnParamSpec](), List[FnParamSpec](), ref_imm_static
    )
    var fn_ret_mut_st = _make_simple_fn_type(
        dm, List[FnParamSpec](), List[FnParamSpec](), ref_mut_static
    )
    var fn_ret_imm_ut = _make_simple_fn_type(
        dm, List[FnParamSpec](), List[FnParamSpec](), ref_imm_untracked
    )
    var fn_ret_mut_ut = _make_simple_fn_type(
        dm, List[FnParamSpec](), List[FnParamSpec](), ref_mut_untracked
    )
    var fn_ret_any_mut = _make_simple_fn_type(
        dm, List[FnParamSpec](), List[FnParamSpec](), ref_any_mut
    )

    # ref[imm_static] -> ref[mut_untracked] MUST fail
    assert_false(
        match_function_types_overload(
            fn_ret_imm_st, fn_ret_mut_ut, solver, dm, diag, True, f_span
        ).matched
    )
    # ref[imm_static] -> ref[imm_untracked] (unrelated concrete origins -> TriBool.unknown) MUST fail
    assert_false(
        match_function_types_overload(
            fn_ret_imm_st, fn_ret_imm_ut, solver, dm, diag, True, f_span
        ).matched
    )
    # ref[mut_static] -> ref[imm_static] (covariance mut -> imm) MUST pass
    assert_true(
        match_function_types_overload(
            fn_ret_mut_st, fn_ret_imm_st, solver, dm, diag, True, f_span
        ).matched
    )
    # ref[mut_static] -> ref[any_mut] (AnyOrigin covers mut_static + mut subtypes mut) MUST pass
    assert_true(
        match_function_types_overload(
            fn_ret_mut_st, fn_ret_any_mut, solver, dm, diag, True, f_span
        ).matched
    )

    # Synthetic prelude Copyable behind DeclKind.import_decl (always exercises unwrapping)
    var fid_syn = FileId.INVALID
    var fdecl_syn = DeclId.INVALID
    var mscope_syn = ScopeId.INVALID
    var dm_syn_diag = DiagnosticEngine()
    var dm_syn = _setup_dm_from_src(
        dm_syn_diag,
        "test_r2_syn_nc.mojo",
        "trait Copyable:\n    pass\nstruct NonCopy:\n    var x: Int\n",
        fid_syn,
        fdecl_syn,
        mscope_syn,
    )
    var syn_copy_decl = _find_decl_in_scope(
        dm_syn, mscope_syn, "Copyable"
    ).value()
    var syn_nc_decl = _find_decl_in_scope(dm_syn, mscope_syn, "NonCopy").value()
    var syn_copy_sym = dm_syn.arenas.interner.intern("Copyable")
    var syn_mod_id = dm_syn.pg.ensure_top_level(dm_syn.arenas)
    var syn_sp = FileSpan(fid_syn, 0, 10)
    var imp_copy_decl = dm_syn.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.import_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            syn_copy_sym,
            DeclId.INVALID,
            syn_mod_id,
            ScopeId.INVALID,
            syn_sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    dm_syn.import_resolved_target[imp_copy_decl] = syn_copy_decl
    var syn_prelude = dm_syn.arenas.scopes.create_scope(ScopeKind.module_scope)
    dm_syn.arenas.scopes.bind(syn_prelude, syn_copy_sym, imp_copy_decl)
    dm_syn._prelude_checked = True
    dm_syn._prelude_scope = syn_prelude

    var syn_nc_t = dm_syn.arenas.types.intern(
        TypeKind.struct_type(syn_nc_decl, SliceSpan.EMPTY)
    )
    var syn_st_o = dm_syn.arenas.origins.intern_static_origin(
        OriginMutability.imm()
    )
    var syn_ref_nc = dm_syn.arenas.types.intern(
        TypeKind.ref_type(syn_nc_t, syn_st_o, 0)
    )
    var syn_fn_ref = _make_simple_fn_type(
        dm_syn, List[FnParamSpec](), List[FnParamSpec](), syn_ref_nc
    )
    var syn_fn_val = _make_simple_fn_type(
        dm_syn, List[FnParamSpec](), List[FnParamSpec](), syn_nc_t
    )
    var solver_syn = SolverContext()
    var diag_syn = DiagnosticEngine()
    assert_false(
        match_function_types_overload(
            syn_fn_ref, syn_fn_val, solver_syn, dm_syn, diag_syn, True, syn_sp
        ).matched
    )

    # Live std.mojoc prelude Copyable import_decl test
    var std_path_opt = find_default_std_mojoc_path()
    var std_hdr_opt = detect_active_std_mojoc_header()
    if std_path_opt and std_hdr_opt:
        var std_path = std_path_opt.value()
        var std_hdr = std_hdr_opt.value().copy()
        var fid_s = FileId.INVALID
        var fdecl_s = DeclId.INVALID
        var mscope_s = ScopeId.INVALID
        var dm_s_diag = DiagnosticEngine()
        var dm_s = _setup_dm_from_src(
            dm_s_diag,
            "test_r2_std_nc.mojo",
            "struct NonCopyOnly(Movable):\n    var x: Int\n",
            fid_s,
            fdecl_s,
            mscope_s,
        )
        dm_s.pg.expected_mojo_version = std_hdr.mojo_version.copy()
        dm_s.pg.expected_mlir_checksum = std_hdr.mlir_checksum.copy()
        dm_s.pg.include_dirs.append(
            String(std_path[byte = 0 : std_path.byte_length() - 10])
        )
        var d_nc = _find_decl_in_scope(dm_s, mscope_s, "NonCopyOnly").value()
        var nc_s_t = dm_s.arenas.types.intern(
            TypeKind.struct_type(d_nc, SliceSpan.EMPTY)
        )
        var solver_s = SolverContext()
        var diag_s = DiagnosticEngine()
        var sp_s = FileSpan(fid_s, 0, 10)
        var st_o_s = dm_s.arenas.origins.imm_static_origin()
        var ref_nc_s = dm_s.arenas.types.intern(
            TypeKind.ref_type(nc_s_t, st_o_s, 0)
        )
        var fn_ref_nc = _make_simple_fn_type(
            dm_s, List[FnParamSpec](), List[FnParamSpec](), ref_nc_s
        )
        var fn_val_nc = _make_simple_fn_type(
            dm_s, List[FnParamSpec](), List[FnParamSpec](), nc_s_t
        )
        assert_false(
            match_function_types_overload(
                fn_ref_nc, fn_val_nc, solver_s, dm_s, diag_s, True, sp_s
            ).matched
        )


def test_r2_pogs_wildcards_same_struct_implicit_and_partial_alias() raises:
    # Challenger Bugs 6, 7, 8 + Reviewer Finding 6:
    # - speculative assign_operands_to_pogs leaks 0 committed diags
    # - has_kwargs_param=True accepts unknown kwargs
    # - seen_ellipsis enforces positional-after-ellipsis
    # - hoist_nested_wildcards_to_implicit handles Optional[Pointer[Int, _]]
    # - ParamMatcher falls back to @implicit on same-struct param mismatch (Span[Int, mut] -> Span[Int, imm])
    # - resolve_partial_member_alias_sema detects unbound Self.T inside TypeVal(StructType(...))
    var dm = DeclMaterializer()
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())

    var s_a = dm.arenas.interner.intern("a")
    var s_b = dm.arenas.interner.intern("b")
    var bad_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                s_a,
                int_t,
                ArgConvention.imm,
                PassingKind.variadic_vals,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_vals,
        ),
        M3FnParamSpec(
            FnParamSpec(
                s_b,
                int_t,
                ArgConvention.imm,
                PassingKind.variadic_vals,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_vals,
        ),
    ]
    var empty_ops = List[CallOperand]()
    var err_before = _total_committed_errors(diag)
    var bad_spec_res = assign_operands_to_pogs(
        ImmSpan(bad_specs),
        ImmSpan(empty_ops),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_speculative=True,
    )
    assert_false(bad_spec_res.success)
    assert_equal(_total_committed_errors(diag), err_before)

    # has_kwargs_param=True accepts unknown keyword `extra=1`
    var int_cv = solver.m4.push_cvalue(
        CValue(
            int_t,
            OriginId.INVALID,
            ValueCategory.rvalue,
            True,
            PValue.int_val(1, int_t),
        )
    )
    var kw_extra = CallOperand(
        ExprId(400),
        AnyValuePayload.cvalue_idx(int_cv),
        dm.arenas.interner.intern("extra"),
        ArgUnpackStyle.keyword,
    )
    var one_spec: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                s_a,
                int_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        )
    ]
    var pos_op = CallOperand(
        ExprId(401),
        AnyValuePayload.cvalue_idx(int_cv),
        0,
        ArgUnpackStyle.positional,
    )
    var kw_res = assign_operands_to_pogs(
        ImmSpan(one_spec),
        ImmSpan([pos_op.copy(), kw_extra.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=False,
        has_kwargs_param=True,
        is_speculative=False,
    )
    assert_true(kw_res.success)
    assert_true(kw_res.passes_var_arg)

    # seen_ellipsis rejects positional args after `...` (both has_trailing_ellipsis=True and PValue.ellipsis_val)
    var two_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                s_a,
                int_t,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                s_b,
                int_t,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var el_trail_bad = assign_operands_to_pogs(
        ImmSpan(two_specs),
        ImmSpan([pos_op.copy(), pos_op.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
        is_speculative=True,
        has_trailing_ellipsis=True,
    )
    assert_false(el_trail_bad.success)

    var el_cv = solver.m4.push_cvalue(
        CValue(
            dm.arenas.types.intern(TypeKind.ellipsis_type()),
            OriginId.INVALID,
            ValueCategory.pvalue,
            True,
            PValue.ellipsis_val(),
        )
    )
    var el_op = CallOperand(
        ExprId(402),
        AnyValuePayload.cvalue_idx(el_cv),
        0,
        ArgUnpackStyle.positional,
    )
    var kw_b = CallOperand(
        ExprId(403),
        AnyValuePayload.cvalue_idx(int_cv),
        s_b,
        ArgUnpackStyle.keyword,
    )
    var el_pos_bad = assign_operands_to_pogs(
        ImmSpan(two_specs),
        ImmSpan([pos_op.copy(), el_op.copy(), pos_op.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
        is_speculative=False,
    )
    assert_false(el_pos_bad.success)
    assert_equal(_committed_diag_count(diag, "param-pos-after-ellipsis"), 1)
    var el_kw_ok = assign_operands_to_pogs(
        ImmSpan(two_specs),
        ImmSpan([pos_op.copy(), el_op.copy(), kw_b.copy()]),
        solver.m4,
        solver.eval_ctx,
        diag,
        dm.arenas.interner,
        f_span,
        is_param_list=True,
        is_speculative=False,
    )
    assert_true(el_kw_ok.success)
    assert_equal(el_kw_ok.binding_mode, ParamBindingMode.with_ellipsis)

    # Recursive hoist_nested_wildcards_to_implicit on Optional[Pointer[Int, _]]
    var opt_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Optional"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var ptr_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Pointer"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var imm_o_t = dm.arenas.types.intern(
        TypeKind.origin_type(OriginMutability.imm())
    )
    var ptr_body = dm.arenas.types.intern(
        TypeKind.struct_type(
            ptr_d,
            dm.arenas.types.intern_param_slice(
                [
                    dm.arenas.param_exprs.make_type(int_t),
                    dm.arenas.param_exprs.intern(
                        ParamExprNode.param_index_ref(0, 0, imm_o_t)
                    ),
                ]
            ),
        )
    )
    var ptr_gen = dm.arenas.types.intern(
        TypeKind.generator_type(
            dm.arenas.types.intern_fn_param_slice(
                [
                    FnParamSpec(
                        dm.arenas.interner.intern("_o"),
                        imm_o_t,
                        ArgConvention.comptime_param,
                        PassingKind.pos_or_kw,
                        False,
                        ParamExprId.INVALID,
                    )
                ]
            ),
            ptr_body,
            SliceSpan.EMPTY,
        )
    )
    var opt_ptr_wild = dm.arenas.types.intern(
        TypeKind.struct_type(
            opt_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(ptr_gen)]
            ),
        )
    )
    solver.deferred_ctx.can_declare_implicit = True
    var hoist_res = hoist_nested_wildcards_to_implicit(
        opt_ptr_wild,
        True,
        False,
        solver.deferred_ctx,
        dm,
        diag,
        f_span,
    )
    assert_equal(len(hoist_res[1]), 1)
    assert_true(hoist_res[0] != opt_ptr_wild)
    if case .struct_type(od, ops) = dm.arenas.types.get(hoist_res[0]).kind:
        assert_equal(od, opt_d)
        var opv = dm.arenas.types.param_slice_view(ops)
        if case .value(.type_val(inner_ptr)) = dm.arenas.param_exprs.nodes[
            Int(opv[0].raw)
        ]:
            if case .struct_type(pd_out, _) = dm.arenas.types.get(
                inner_ptr
            ).kind:
                assert_equal(pd_out, ptr_d)
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Same-struct @implicit fallback: Span[Int, mut] -> Span[Int, imm]
    var src_span = """
comptime Bool = __mlir_type.i1
comptime Int = __mlir_type.index

struct MySpan[mut: Bool, T: AnyType](Movable):
    @implicit
    def __init__(out self, other: MySpan[True, Self.T]):
        pass
"""
    var fid_sp = FileId.INVALID
    var fdecl_sp = DeclId.INVALID
    var mscope_sp = ScopeId.INVALID
    var dm_sp_diag = DiagnosticEngine()
    var dm_sp = _setup_dm_from_src(
        dm_sp_diag, "test_r2_myspan.mojo", src_span, fid_sp, fdecl_sp, mscope_sp
    )
    var solver_sp = SolverContext()
    var diag_sp = DiagnosticEngine()
    var sp_span = FileSpan(fid_sp, 0, 10)
    var dMySpan = _find_decl_in_scope(dm_sp, mscope_sp, "MySpan").value()
    try:
        _ = solver_sp.materialize_decl_sig(dm_sp, dm_sp_diag, dMySpan, sp_span)
    except:
        pass
    var int_sp = dm_sp.arenas.types.intern(TypeKind.mlir_index_type())
    var span_mut = dm_sp.arenas.types.intern(
        TypeKind.struct_type(
            dMySpan,
            dm_sp.arenas.types.intern_param_slice(
                [
                    dm_sp.arenas.param_exprs.make_bool(True),
                    dm_sp.arenas.param_exprs.make_type(int_sp),
                ]
            ),
        )
    )
    var span_imm = dm_sp.arenas.types.intern(
        TypeKind.struct_type(
            dMySpan,
            dm_sp.arenas.types.intern_param_slice(
                [
                    dm_sp.arenas.param_exprs.make_bool(False),
                    dm_sp.arenas.param_exprs.make_type(int_sp),
                ]
            ),
        )
    )
    var pm_sp = ParamMatcher()
    var hook_sp = OverloadImplicitConvertHook(allow_chaining=False)
    var empty_sp_slots = List[ParamInfSlot]()
    var span_mres = pm_sp.match_types_with_slots(
        span_mut,
        span_imm,
        empty_sp_slots,
        ParamMatcherEnv(),
        hook_sp,
        solver_sp,
        dm_sp,
        diag_sp,
        sp_span,
        allow_implicit=True,
        is_speculative=True,
    )
    assert_true(span_mres.outcome == UnifyOutcome.unified())
    assert_equal(span_mres.num_implicit_conversions, UInt32(2))

    # Challenger Bug 8: resolve_partial_member_alias_sema inside TypeVal(StructType(...))
    var outer2_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Outer2Box"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var t_pd = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("T"),
            outer2_d,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        outer2_d,
        DeclSignature(
            outer2_d,
            dm.arenas.types.type_type(),
            dm.arenas.decls.push_decl_ids([t_pd]),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var pair_tval_expr = dm.arenas.param_exprs.make_type(
        dm.arenas.types.intern(
            TypeKind.struct_type(
                ptr_d,
                dm.arenas.types.intern_param_slice(
                    [
                        dm.arenas.param_exprs.make_type(
                            dm.arenas.types.intern(
                                TypeKind.param_decl_type(t_pd)
                            )
                        ),
                        dm.arenas.param_exprs.make_type(int_t),
                    ]
                ),
            )
        )
    )
    var empty_bound = List[ParamExprId]()
    var pma_res = resolve_partial_member_alias_sema(
        outer2_d,
        ImmSpan(empty_bound),
        dm.arenas.interner.intern("M"),
        pair_tval_expr,
        False,
        solver,
        dm,
        diag,
        f_span,
    )
    assert_equal(pma_res.kind, EvalOutcomeKind.error_poisoned)
    assert_equal(_committed_diag_count(diag, "param-unbound-member-alias"), 1)


def test_r2_df1_b1_partition_and_minor_fixes() raises:
    # Reviewer #5 / Item 8: DF1 used_bind & B1 conflict checking via sema/
    # Reviewer #7, #8, #9 / Item 9: @deprecated op, no double deferred push,
    # trait_intersection diag alignment, IntLiteral materialization, fn_type slot deduction
    var dm = DeclMaterializer()
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var f_span = FileSpan(FileId(0), 0, 10)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_t = dm.arenas.types.intern(TypeKind.string_type())
    var type_t = dm.arenas.types.type_type()

    # 1. DF1 partition_param_values_b1 with populated comp_bindings & decl_slots
    var t_pd = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("T"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            f_span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var t_spec = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("T"),
            type_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )
    var b1_slot = ParamInfSlot.empty(t_spec)
    b1_slot.value = PValue.type_val(int_t)
    b1_slot.state = ParamSlotState.bound_explicit
    var b1_env = ParamMatcherEnv()
    b1_env.implicit_param_decls[UInt32(0)] = t_pd
    var t_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_pd, type_t)
    )
    b1_env.slot_param_exprs[UInt32(0)] = t_pe

    var b1_slots: List[ParamInfSlot] = [b1_slot.copy()]
    var t_decl_t = dm.arenas.types.intern(TypeKind.param_decl_type(t_pd))
    var fn_t_int = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                0,
                t_decl_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        int_t,
    )
    var fn_str_int = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                0,
                str_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        int_t,
    )
    var fn_int_int = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                0,
                int_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        int_t,
    )
    var b1_res = partition_param_values_b1(
        [
            PValue.type_val(fn_t_int),
            PValue.type_val(fn_str_int),
        ],
        ImmSpan(b1_slots),
        b1_env,
        dm,
    )
    assert_equal(len(b1_res[1]), 1)
    var b1_ok = partition_param_values_b1(
        [
            PValue.type_val(fn_t_int),
            PValue.type_val(fn_int_int),
        ],
        ImmSpan(b1_slots),
        b1_env,
        dm,
    )
    assert_equal(len(b1_ok[1]), 0)
    _ = t_pe

    # 2. Minor #9d: IntLiteral materialization to Int + fn_type vs fn_type slot deduction
    var matcher = ParamMatcher()
    var hook = NoOpImplicitConvertHook()
    var lit_int_t = dm.arenas.types.intern(TypeKind.pop_int_literal_type())
    var foo_slots: List[ParamInfSlot] = [ParamInfSlot.empty(t_spec)]
    var foo_env = ParamMatcherEnv()
    var t_idx0 = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var m1 = matcher.match_types_with_slots(
        lit_int_t,
        t_idx0,
        foo_slots,
        foo_env,
        hook,
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(m1.outcome == UnifyOutcome.unified())
    assert_equal(m1.num_implicit_conversions, UInt32(1))
    var m2 = matcher.match_types_with_slots(
        int_t,
        t_idx0,
        foo_slots,
        foo_env,
        hook,
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(m2.outcome == UnifyOutcome.unified())

    # fn_type vs fn_type slot deduction: `def apply[T](f: def(T) -> Int)` called with `def(String) -> Int`
    var exp_fn = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                0,
                t_idx0,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        int_t,
    )
    var act_fn = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                0,
                str_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ],
        int_t,
    )
    var fn_slots: List[ParamInfSlot] = [ParamInfSlot.empty(t_spec)]
    var fm = matcher.match_types_with_slots(
        act_fn,
        exp_fn,
        fn_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        f_span,
    )
    assert_true(fm.outcome == UnifyOutcome.unified())
    assert_true(fn_slots[0].value.__bool__())
    assert_true(fn_slots[0].value.value() == PValue.type_val(str_t))

    # 3. Minor #9c: trait_intersection deferred constraint & non-speculative diag alignment
    var src_ti = """
comptime Int = __mlir_type.index

trait TrA:
    def m(self): ...

trait TrB:
    pass

struct Plain:
    var x: Int
"""
    var fid_ti = FileId.INVALID
    var fdecl_ti = DeclId.INVALID
    var mscope_ti = ScopeId.INVALID
    var dm_ti_diag = DiagnosticEngine()
    var dm_ti = _setup_dm_from_src(
        dm_ti_diag,
        "test_r2_trait_inter.mojo",
        src_ti,
        fid_ti,
        fdecl_ti,
        mscope_ti,
    )
    var solver_ti = SolverContext()
    var diag_ti = DiagnosticEngine()
    var sp_ti = FileSpan(fid_ti, 0, 10)
    var d_tra = _find_decl_in_scope(dm_ti, mscope_ti, "TrA").value()
    var d_trb = _find_decl_in_scope(dm_ti, mscope_ti, "TrB").value()
    var d_plain = _find_decl_in_scope(dm_ti, mscope_ti, "Plain").value()
    try:
        _ = solver_ti.materialize_decl_sig(dm_ti, dm_ti_diag, d_tra, sp_ti)
        _ = solver_ti.materialize_decl_sig(dm_ti, dm_ti_diag, d_trb, sp_ti)
        _ = solver_ti.materialize_decl_sig(dm_ti, dm_ti_diag, d_plain, sp_ti)
    except:
        pass
    var tr_a = dm_ti.arenas.traits.intern_simple(d_tra)
    var tr_b = dm_ti.arenas.traits.intern_simple(d_trb)
    var tr_inter = dm_ti.arenas.types.intern(
        TypeKind.trait_intersection(
            dm_ti.arenas.types.intern_trait_ref_slice([tr_a, tr_b])
        )
    )
    var plain_t = dm_ti.arenas.types.intern(
        TypeKind.struct_type(d_plain, SliceSpan.EMPTY)
    )
    var empty_slots = List[ParamInfSlot]()
    var no_conforms_res = matcher.match_types_with_slots(
        plain_t,
        tr_inter,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver_ti,
        dm_ti,
        diag_ti,
        sp_ti,
        allow_implicit=False,
        is_speculative=False,
    )
    if case .poisoned(_) = no_conforms_res.outcome:
        assert_equal(_committed_diag_count(diag_ti, "trait-not-implemented"), 1)
    else:
        assert_true(False)

    # 4. Minor #9a: @deprecated warning on binary operator
    var src_dep_op = """
comptime Int = __mlir_type.index

struct DepVec(Copyable, Deinitable):
    var v: Int
    def __init__(out self, v: Int):
        self.v = v
    @deprecated("use add_new")
    def __add__(self, rhs: Int) -> DepVec:
        return DepVec(self.v + rhs)
"""
    var fid_op = FileId.INVALID
    var fdecl_op = DeclId.INVALID
    var mscope_op = ScopeId.INVALID
    var dm_op_diag = DiagnosticEngine()
    var dm_op = _setup_dm_from_src(
        dm_op_diag,
        "test_r2_dep_op.mojo",
        src_dep_op,
        fid_op,
        fdecl_op,
        mscope_op,
    )
    var solver_op = SolverContext()
    var diag_op = DiagnosticEngine()
    var sp_op = FileSpan(fid_op, 0, 10)
    var dDepVec = _find_decl_in_scope(dm_op, mscope_op, "DepVec").value()
    try:
        _ = solver_op.materialize_decl_sig(dm_op, dm_op_diag, dDepVec, sp_op)
    except:
        pass
    var depvec_t = dm_op.arenas.types.intern(
        TypeKind.struct_type(dDepVec, SliceSpan.EMPTY)
    )
    var int_op_t = dm_op.arenas.types.intern(TypeKind.mlir_index_type())
    var lhs_op = CallOperand(
        ExprId(500),
        AnyValuePayload.cvalue_idx(
            solver_op.m4.push_cvalue(
                CValue(
                    depvec_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    False,
                    None,
                )
            )
        ),
        0,
        ArgUnpackStyle.positional,
    )
    var rhs_op = CallOperand(
        ExprId(501),
        AnyValuePayload.cvalue_idx(
            solver_op.m4.push_cvalue(
                CValue(
                    int_op_t,
                    OriginId.INVALID,
                    ValueCategory.rvalue,
                    False,
                    None,
                )
            )
        ),
        0,
        ArgUnpackStyle.positional,
    )
    var op_res = resolve_binary_op(
        dm_op.arenas.interner.intern("__add__"),
        dm_op.arenas.interner.intern("__radd__"),
        lhs_op,
        rhs_op,
        mscope_op,
        solver_op,
        dm_op,
        diag_op,
        sp_op,
    )
    assert_true(op_res.success)
    assert_equal(_committed_diag_count(diag_op, "deprecated"), 1)


def test_r3_symbolic_trait_deferral_and_empty_param_decls_debruijn() raises:
    # R2-1: ParamMatcher._match_types_rec enters #3 Trait / TraitIntersection / Some[Trait]
    # for symbolic ParamIndexType / ParamDeclType actuals when can_declare_implicit=True.
    var src_r3 = """
comptime Int = __mlir_type.index

trait TrA:
    def m(self): ...

trait TrB:
    pass
"""
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "test_r3_sym.mojo", src_r3, fid, fdecl, mscope
    )
    var solver = SolverContext()
    var diag = DiagnosticEngine()
    var sp = FileSpan(fid, 0, 10)
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_t = dm.arenas.types.intern(TypeKind.string_type())
    var type_t = dm.arenas.types.type_type()

    var d_tra = _find_decl_in_scope(dm, mscope, "TrA").value()
    var d_trb = _find_decl_in_scope(dm, mscope, "TrB").value()
    try:
        _ = solver.materialize_decl_sig(dm, dm_diag, d_tra, sp)
        _ = solver.materialize_decl_sig(dm, dm_diag, d_trb, sp)
    except:
        pass
    var tr_a = dm.arenas.traits.intern_simple(d_tra)
    var tr_b = dm.arenas.traits.intern_simple(d_trb)
    var tr_a_tid = dm.arenas.types.intern(TypeKind.trait_type(tr_a))
    var some_tr_a_tid = dm.arenas.types.intern(TypeKind.some_trait(tr_a_tid))
    var tr_inter_tid = dm.arenas.types.intern(
        TypeKind.trait_intersection(
            dm.arenas.types.intern_trait_ref_slice([tr_a, tr_b])
        )
    )

    var t_pd = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("T"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        t_pd,
        DeclSignature(
            t_pd,
            dm.arenas.types.make_meta_type(type_t),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var sym_idx_tid = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var sym_decl_tid = dm.arenas.types.intern(TypeKind.param_decl_type(t_pd))
    var matcher = ParamMatcher()
    var hook = NoOpImplicitConvertHook()
    var empty_slots = List[ParamInfSlot]()

    solver.deferred_ctx.can_declare_implicit = True

    # ParamIndexType(0, 0) against TrA & TrB -> deferred + 2 constraints
    var before_0 = len(solver.deferred_ctx.deferred_constraints)
    var res_idx_inter = matcher.match_types_with_slots(
        sym_idx_tid,
        tr_inter_tid,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_idx_inter.outcome == UnifyOutcome.deferred())
    assert_equal(len(solver.deferred_ctx.deferred_constraints) - before_0, 2)

    # ParamDeclType(T) against TrA & TrB -> deferred + 2 constraints
    var before_1 = len(solver.deferred_ctx.deferred_constraints)
    var res_decl_inter = matcher.match_types_with_slots(
        sym_decl_tid,
        tr_inter_tid,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_decl_inter.outcome == UnifyOutcome.deferred())
    assert_equal(len(solver.deferred_ctx.deferred_constraints) - before_1, 2)

    # ParamIndexType(0, 0) against TrA -> deferred + 1 constraint
    var before_2 = len(solver.deferred_ctx.deferred_constraints)
    var res_idx_single = matcher.match_types_with_slots(
        sym_idx_tid,
        tr_a_tid,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_idx_single.outcome == UnifyOutcome.deferred())
    assert_equal(len(solver.deferred_ctx.deferred_constraints) - before_2, 1)

    # ParamDeclType(T) against TrA -> deferred + 1 constraint
    var before_3 = len(solver.deferred_ctx.deferred_constraints)
    var res_decl_single = matcher.match_types_with_slots(
        sym_decl_tid,
        tr_a_tid,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_decl_single.outcome == UnifyOutcome.deferred())
    assert_equal(len(solver.deferred_ctx.deferred_constraints) - before_3, 1)

    # ParamIndexType(0, 0) against Some[TrA] -> deferred + 1 constraint
    var before_4 = len(solver.deferred_ctx.deferred_constraints)
    var res_idx_some = matcher.match_types_with_slots(
        sym_idx_tid,
        some_tr_a_tid,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_idx_some.outcome == UnifyOutcome.deferred())
    assert_equal(len(solver.deferred_ctx.deferred_constraints) - before_4, 1)

    # Non-trait target still fails cleanly for symbolic actuals
    var res_idx_int = matcher.match_types_with_slots(
        sym_idx_tid,
        int_t,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_idx_int.outcome == UnifyOutcome.failed())

    # With can_declare_implicit=False, unknown trait conformance fails and pushes 0 constraints
    solver.deferred_ctx.can_declare_implicit = False
    var before_5 = len(solver.deferred_ctx.deferred_constraints)
    var res_no_imp = matcher.match_types_with_slots(
        sym_idx_tid,
        tr_inter_tid,
        empty_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_no_imp.outcome == UnifyOutcome.failed())
    assert_equal(len(solver.deferred_ctx.deferred_constraints) - before_5, 0)
    solver.deferred_ctx.can_declare_implicit = True

    # Reviewer minor #1: _match_origin_into_slots ignores parametric mutability param_index_ref with depth != 0
    var bool_t = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var mut_spec = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("m"),
            bool_t,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )
    var orig_spec = M3FnParamSpec(
        FnParamSpec(
            dm.arenas.interner.intern("o"),
            dm.arenas.types.intern(
                TypeKind.origin_type(OriginMutability.imm())
            ),
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        ),
        ParamPassingMode.pos_or_kw,
    )
    var m_slots: List[ParamInfSlot] = [
        ParamInfSlot.empty(mut_spec),
        ParamInfSlot.empty(orig_spec),
    ]
    var outer_mut_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(1, 0, bool_t)
    )
    var outer_param_orig = dm.arenas.origins.intern_param_index_ref(
        0, 1, OriginMutability.parametric(outer_mut_pe)
    )
    var act_mut_orig = dm.arenas.origins.intern_static_origin(
        OriginMutability.mut()
    )
    var exp_ref_t = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, outer_param_orig, 0)
    )
    var act_ref_t = dm.arenas.types.intern(
        TypeKind.ref_type(int_t, act_mut_orig, 0)
    )
    var orig_mres = matcher.match_types_with_slots(
        act_ref_t,
        exp_ref_t,
        m_slots,
        ParamMatcherEnv(),
        hook,
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(orig_mres.outcome == UnifyOutcome.unified())
    assert_false(m_slots[0].value.__bool__())
    assert_true(m_slots[1].value.__bool__())

    # R2-2: De Bruijn constructor deduction with empty `DeclSignature.param_decls`
    # 1) `BoxDB(1)` -> `BoxDB[Int]` (struct has 1 param in type_signature, empty param_decls;
    #    `__init__(out self, x: ParamIndexType(1, 0))` has empty param_decls).
    var t_pspec = FnParamSpec(
        dm.arenas.interner.intern("T"),
        type_t,
        ArgConvention.comptime_param,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var boxdb_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("BoxDB"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var boxdb_mscope = dm.arenas.scopes.create_scope(ScopeKind.struct_scope)
    var boxdb_sig_t = dm.arenas.types.intern(
        TypeKind.type_signature(
            dm.arenas.types.intern_fn_param_slice([t_pspec])
        )
    )
    _ = dm.arenas.decls.set_signature(
        boxdb_d,
        DeclSignature(
            boxdb_d,
            boxdb_sig_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            boxdb_mscope,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var d1_0_t = dm.arenas.types.intern(TypeKind.param_index_type(1, 0))
    var d0_0_t = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var boxdb_self_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            boxdb_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(d1_0_t)]
            ),
        )
    )
    var boxdb_init_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            StringInterner.SYM_INIT,
            boxdb_d,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var boxdb_init_t = _make_simple_fn_type(
        dm,
        List[FnParamSpec](),
        [
            FnParamSpec(
                StringInterner.SYM_SELF,
                boxdb_self_t,
                ArgConvention.out,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("x"),
                d1_0_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
        ],
        dm.arenas.types.none_type(),
    )
    _ = dm.arenas.decls.set_signature(
        boxdb_init_d,
        DeclSignature(
            boxdb_init_d,
            boxdb_init_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    dm.arenas.scopes.bind(boxdb_mscope, StringInterner.SYM_INIT, boxdb_init_d)

    var uninst_boxdb = dm.arenas.types.intern(
        TypeKind.struct_type(boxdb_d, SliceSpan.EMPTY)
    )
    var exp_boxdb_int = dm.arenas.types.intern(
        TypeKind.struct_type(
            boxdb_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    var int_op = CallOperand(
        ExprId(900),
        AnyValuePayload.cvalue_idx(
            solver.m4.push_cvalue(
                CValue(
                    int_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
            )
        ),
        0,
        ArgUnpackStyle.positional,
    )
    var empty_ops = List[CallOperand]()
    var res_boxdb = resolve_type_call(
        uninst_boxdb,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy()]),
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_boxdb.success)
    assert_equal(res_boxdb.value.type_id, exp_boxdb_int)

    # 2) `Box2(1, "hi")` -> `Box2[Int]` with generic `__init__[U](out self, x: ParamIndexType(1, 0), u: ParamIndexType(0, 0))`
    #    where BOTH struct and `__init__` have empty `param_decls`!
    var u_pspec = FnParamSpec(
        dm.arenas.interner.intern("U"),
        type_t,
        ArgConvention.comptime_param,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var box2_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Box2"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var box2_mscope = dm.arenas.scopes.create_scope(ScopeKind.struct_scope)
    var box2_sig_t = dm.arenas.types.intern(
        TypeKind.type_signature(
            dm.arenas.types.intern_fn_param_slice([t_pspec])
        )
    )
    _ = dm.arenas.decls.set_signature(
        box2_d,
        DeclSignature(
            box2_d,
            box2_sig_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            box2_mscope,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var box2_self_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            box2_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(d1_0_t)]
            ),
        )
    )
    var box2_init_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            StringInterner.SYM_INIT,
            box2_d,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var box2_init_t = _make_simple_fn_type(
        dm,
        [u_pspec],
        [
            FnParamSpec(
                StringInterner.SYM_SELF,
                box2_self_t,
                ArgConvention.out,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("x"),
                d1_0_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("u"),
                d0_0_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
        ],
        dm.arenas.types.none_type(),
    )
    _ = dm.arenas.decls.set_signature(
        box2_init_d,
        DeclSignature(
            box2_init_d,
            box2_init_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    dm.arenas.scopes.bind(box2_mscope, StringInterner.SYM_INIT, box2_init_d)

    var uninst_box2 = dm.arenas.types.intern(
        TypeKind.struct_type(box2_d, SliceSpan.EMPTY)
    )
    var exp_box2_int = dm.arenas.types.intern(
        TypeKind.struct_type(
            box2_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    var str_op = CallOperand(
        ExprId(901),
        AnyValuePayload.cvalue_idx(
            solver.m4.push_cvalue(
                CValue(
                    str_t, OriginId.INVALID, ValueCategory.rvalue, False, None
                )
            )
        ),
        0,
        ArgUnpackStyle.positional,
    )
    var res_box2 = resolve_type_call(
        uninst_box2,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy(), str_op.copy()]),
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_box2.success)
    assert_equal(res_box2.value.type_id, exp_box2_int)

    # 3) Empty `param_decls` on `__init__[U]` with `where T == U` constraint (tests `_snapshot_struct_bindings` +
    #    `_substitute_constraints_with_struct_and_fn` with De Bruijn `(1, 0)` and `(0, 0)`)
    var box2_eq_prop = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.eq,
            dm.arenas.param_exprs.push_args(
                [
                    dm.arenas.param_exprs.make_type(d1_0_t),
                    dm.arenas.param_exprs.make_type(d0_0_t),
                ]
            ),
            bool_t,
        )
    )
    var box2_eq_cid = dm.arenas.constraints.intern(box2_eq_prop, 0, sp)
    var box2_eq_mscope = dm.arenas.scopes.create_scope(ScopeKind.struct_scope)
    var box2_eq_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("Box2Eq"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        box2_eq_d,
        DeclSignature(
            box2_eq_d,
            box2_sig_t,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            box2_eq_mscope,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var box2_eq_init_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            StringInterner.SYM_INIT,
            box2_eq_d,
            mod_id,
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    dm.arenas.scopes.bind(
        box2_eq_mscope, StringInterner.SYM_INIT, box2_eq_init_d
    )
    var box2_eq_d_self_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            box2_eq_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(d1_0_t)]
            ),
        )
    )
    var box2_eq_init_t = _make_simple_fn_type(
        dm,
        [u_pspec],
        [
            FnParamSpec(
                StringInterner.SYM_SELF,
                box2_eq_d_self_t,
                ArgConvention.out,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("x"),
                d1_0_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            FnParamSpec(
                dm.arenas.interner.intern("u"),
                d0_0_t,
                ArgConvention.imm,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
        ],
        dm.arenas.types.none_type(),
    )
    _ = dm.arenas.decls.set_signature(
        box2_eq_init_d,
        DeclSignature(
            box2_eq_init_d,
            box2_eq_init_t,
            SliceSpan.EMPTY,
            dm.arenas.decls.push_constraints([box2_eq_cid]),
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var uninst_box2_eq = dm.arenas.types.intern(
        TypeKind.struct_type(box2_eq_d, SliceSpan.EMPTY)
    )
    var exp_box2_eq_int = dm.arenas.types.intern(
        TypeKind.struct_type(
            box2_eq_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(int_t)]
            ),
        )
    )
    var res_box2_eq_ok = resolve_type_call(
        uninst_box2_eq,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy(), int_op.copy()]),
        solver,
        dm,
        diag,
        sp,
    )
    assert_true(res_box2_eq_ok.success)
    assert_equal(res_box2_eq_ok.value.type_id, exp_box2_eq_int)
    var res_box2_eq_bad = resolve_type_call(
        uninst_box2_eq,
        ImmSpan(empty_ops),
        ImmSpan([int_op.copy(), str_op.copy()]),
        solver,
        dm,
        diag,
        sp,
    )
    assert_false(res_box2_eq_bad.success)
    assert_equal(_committed_diag_count(diag, "unsatisfied-where"), 1)


def test_m8_kgen_struct_matching_depth_caps_and_ambiguous_inconclusive() raises:
    """M8 Wave 2A: structural kgen_struct_type matching in ParamMatcher, fail-closed
    depth caps, antisymmetric specificity, and multi-inconclusive ambiguous-overload.
    """
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var solver = SolverContext()
    var sp = FileSpan(FileId(0), 0, 5)
    var int_t = dm.arenas.types.intern(TypeKind.mlir_index_type())

    # 1. Structural kgen_struct_type arm in ParamMatcher
    var pe_a = dm.arenas.param_exprs.make_int(1, int_t)
    var pe_b = dm.arenas.param_exprs.make_int(2, int_t)
    var p_idx0 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, int_t)
    )
    var ks_a = dm.arenas.types.intern(
        TypeKind.kgen_struct_type(
            pe_a,
            ParamExprId.INVALID,
            ParamExprId.INVALID,
            KGENStructDomain.value,
        )
    )
    var ks_diff_packed = dm.arenas.types.intern(
        TypeKind.kgen_struct_type(
            pe_a,
            ParamExprId.INVALID,
            ParamExprId.INVALID,
            KGENStructDomain.layout,
        )
    )
    var ks_diff_elem = dm.arenas.types.intern(
        TypeKind.kgen_struct_type(
            pe_b,
            ParamExprId.INVALID,
            ParamExprId.INVALID,
            KGENStructDomain.value,
        )
    )
    var ks_pat = dm.arenas.types.intern(
        TypeKind.kgen_struct_type(
            p_idx0,
            ParamExprId.INVALID,
            ParamExprId.INVALID,
            KGENStructDomain.value,
        )
    )
    var matcher = ParamMatcher()
    var hook = NoOpImplicitConvertHook()
    var empty_slots = List[ParamInfSlot]()
    assert_true(
        matcher.match_types_with_slots(
            ks_a,
            ks_diff_packed,
            empty_slots,
            ParamMatcherEnv(),
            hook,
            solver,
            dm,
            diag,
            sp,
        ).outcome
        == UnifyOutcome.failed()
    )
    assert_true(
        matcher.match_types_with_slots(
            ks_a,
            ks_diff_elem,
            empty_slots,
            ParamMatcherEnv(),
            hook,
            solver,
            dm,
            diag,
            sp,
        ).outcome
        == UnifyOutcome.failed()
    )
    var slot0 = ParamInfSlot(
        M3FnParamSpec(
            FnParamSpec(
                dm.arenas.interner.intern("X"),
                int_t,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        ParamSlotState.unbound,
        Optional[PValue](None),
        ExprId.INVALID,
        TypeId.INVALID,
        False,
        False,
    )
    var ks_slots: List[ParamInfSlot] = [slot0^]
    var ks_res = matcher.match_types_with_slots(
        ks_a, ks_pat, ks_slots, ParamMatcherEnv(), hook, solver, dm, diag, sp
    )
    assert_true(ks_res.outcome == UnifyOutcome.unified())
    assert_true(ks_slots[0].state != ParamSlotState.unbound)

    # 2. Fail-closed depth caps (NEVER return True past cap)
    var slot_map = Dict[DeclId, Int]()
    assert_false(
        _align_param_list_elem[NoOpImplicitConvertHook](
            pe_a,
            pe_b,
            empty_slots,
            slot_map,
            matcher,
            hook,
            solver,
            dm,
            diag,
            sp,
            depth=17,
        )
    )
    var psp_a = dm.arenas.types.intern_param_slice(ImmSpan([pe_a]))
    var psp_b = dm.arenas.types.intern_param_slice(ImmSpan([pe_b]))
    assert_false(
        _ov_aligned_struct_params_compatible(
            DeclId.INVALID, psp_a, psp_b, solver, dm, diag, sp, depth=13
        )
    )

    # 3. Antisymmetric specificity: (Int, T) vs (T, Int) -> neither beats the other
    var src_spec = String(
        "def cross[T: AnyType](a: Int, b: T) -> Int: return 1\n"
        "def cross[T: AnyType](a: T, b: Int) -> Int: return 2\n"
        "def only_int(a: Int, b: Int) -> Int: return 3\n"
        "def amb[N: Int]() -> Int where N > 0: return 1\n"
        "def amb[N: Int]() -> Int where N < 10: return 2\n"
        "def caller[M: Int](): pass\n"
    )
    var fid_s = FileId.INVALID
    var fdecl_s = DeclId.INVALID
    var sc_s = ScopeId.INVALID
    var dm_s = _setup_dm_from_src(
        diag, "m8_ov_spec_amb.mojo", src_spec, fid_s, fdecl_s, sc_s
    )
    var cross_decls = _find_all_decls_in_scope(dm_s, sc_s, "cross")
    assert_equal(len(cross_decls), 2)
    _ = dm_s.resolve_decl_signature(diag, cross_decls[0], sp)
    _ = dm_s.resolve_decl_signature(diag, cross_decls[1], sp)
    assert_false(
        is_candidate_more_specific_antisymmetric(
            cross_decls[0], cross_decls[1], dm_s
        )
    )
    assert_false(
        is_candidate_more_specific_antisymmetric(
            cross_decls[1], cross_decls[0], dm_s
        )
    )
    var only_int_d = _find_all_decls_in_scope(dm_s, sc_s, "only_int")[0]
    _ = dm_s.resolve_decl_signature(diag, only_int_d, sp)
    assert_true(
        is_candidate_more_specific_antisymmetric(
            only_int_d, cross_decls[0], dm_s
        )
    )
    assert_false(
        is_candidate_more_specific_antisymmetric(
            cross_decls[0], only_int_d, dm_s
        )
    )

    # 4. Multi-inconclusive ties emit ambiguous-overload ("lacking evidence to select candidate")
    var amb_decls = _find_all_decls_in_scope(dm_s, sc_s, "amb")
    assert_equal(len(amb_decls), 2)
    _ = dm_s.resolve_decl_signature(diag, amb_decls[0], sp)
    _ = dm_s.resolve_decl_signature(diag, amb_decls[1], sp)
    var caller_d = _find_all_decls_in_scope(dm_s, sc_s, "caller")[0]
    _ = dm_s.resolve_decl_signature(diag, caller_d, sp)
    var int_t_s = dm_s.arenas.types.intern(TypeKind.mlir_index_type())
    var m_pd = dm_s.arenas.decls.decl_ids_view(
        dm_s.arenas.decls.get_signature(caller_d).param_decls
    )[0]
    var m_pe = dm_s.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(m_pd, int_t_s)
    )
    var s_amb = SolverContext()
    s_amb.deferred_ctx.can_declare_implicit = True
    var m_cvi = s_amb.m4.push_cvalue(
        CValue(
            int_t_s,
            OriginId.INVALID,
            ValueCategory.rvalue,
            True,
            Optional[PValue](PValue.symbolic_param_expr(m_pe)),
        )
    )
    var m_op = CallOperand(
        ExprId.INVALID,
        AnyValuePayload.cvalue_idx(m_cvi),
        0,
        ArgUnpackStyle.positional,
    )
    var os_amb = OverloadSet(
        sc_s,
        ExprId.INVALID,
        CallSyntax.direct_call,
        dm_s.arenas.interner.intern("amb"),
        TypeId.INVALID,
        TypeId.INVALID,
        s_amb.m4.push_decls(ImmSpan(amb_decls)),
        False,
        DiagId.INVALID,
    )
    var empty_ops = List[CallOperand]()
    var diag_amb = DiagnosticEngine()
    var resolver = OverloadResolver()
    var res_amb = resolver.resolve_call(
        os_amb,
        ImmSpan([m_op.copy()]),
        ImmSpan(empty_ops),
        s_amb,
        dm_s,
        diag_amb,
        sp,
    )
    assert_false(res_amb.success)
    assert_true(res_amb.is_ambiguous)
    assert_true(res_amb.has_inconclusive)
    assert_equal(_committed_diag_count(diag_amb, "ambiguous-overload"), 1)
    # Rejected/ambiguous candidates must leak zero deferred obligations (Barrier 3)
    assert_equal(len(s_amb.deferred_ctx.obligations), 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m4b_param_overload", filter)
    runner.run(
        "test_param_inf_moco_3300_fixpoint_before_defaults",
        test_param_inf_moco_3300_fixpoint_before_defaults,
    )
    runner.run(
        "test_param_inf_symbolic_where_default_eq4",
        test_param_inf_symbolic_where_default_eq4,
    )
    runner.run(
        "test_param_inf_holes_ellipsis_implicit_manager",
        test_param_inf_holes_ellipsis_implicit_manager,
    )
    runner.run(
        "test_param_inf_passing_kinds_and_variadic_t2_e8",
        test_param_inf_passing_kinds_and_variadic_t2_e8,
    )
    runner.run(
        "test_param_inf_origins_singleton_partial_alias_t2_e2_e6_e7",
        test_param_inf_origins_singleton_partial_alias_t2_e2_e6_e7,
    )
    runner.run(
        "test_overload_fitness_4_tier_and_post_ties",
        test_overload_fitness_4_tier_and_post_ties,
    )
    runner.run(
        "test_overload_moco_5244_transactional_rollback_and_trait_safety",
        test_overload_moco_5244_transactional_rollback_and_trait_safety,
    )
    runner.run(
        "test_overload_implicit_convert_moco_2742_and_fn_subtype_moco_4470",
        test_overload_implicit_convert_moco_2742_and_fn_subtype_moco_4470,
    )
    runner.run(
        "test_overload_operators_reflected_and_ctor_box",
        test_overload_operators_reflected_and_ctor_box,
    )
    runner.run(
        "test_overload_rule_e3_e4_holder26b_and_witness_matcher",
        test_overload_rule_e3_e4_holder26b_and_witness_matcher,
    )
    runner.run(
        "test_r2_unbound_reject_moco3300_overload_and_debruijn",
        test_r2_unbound_reject_moco3300_overload_and_debruijn,
    )
    runner.run(
        "test_r2_ctor_deduction_and_fieldwise_where",
        test_r2_ctor_deduction_and_fieldwise_where,
    )
    runner.run(
        "test_r2_ref_mutability_origin_and_copyable_import_decl",
        test_r2_ref_mutability_origin_and_copyable_import_decl,
    )
    runner.run(
        "test_r2_pogs_wildcards_same_struct_implicit_and_partial_alias",
        test_r2_pogs_wildcards_same_struct_implicit_and_partial_alias,
    )
    runner.run(
        "test_r2_df1_b1_partition_and_minor_fixes",
        test_r2_df1_b1_partition_and_minor_fixes,
    )
    runner.run(
        "test_r3_symbolic_trait_deferral_and_empty_param_decls_debruijn",
        test_r3_symbolic_trait_deferral_and_empty_param_decls_debruijn,
    )
    runner.run(
        "test_m8_kgen_struct_matching_depth_caps_and_ambiguous_inconclusive",
        test_m8_kgen_struct_matching_depth_caps_and_ambiguous_inconclusive,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
