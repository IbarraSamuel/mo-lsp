"""Exhaustive unit tests for `mo_check.ir.transform` (M4.5a unified IR DAG engine)."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.ir.decls import (
    DeclArena,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    OriginNode,
    OriginSetElem,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    ReflectOpKind,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.transform import (
    ContainsErrorPredHook,
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TYPE,
    DeclMapSubstHook,
    IndexToDeclHook,
    IrPredicateHook,
    SetTraitSelfMatcher,
    TraitSelfSubstHook,
    pe_contains_error,
    run_ir_predicate,
    run_ir_predicate_cached,
    run_ir_transform_origin,
    run_ir_transform_pe,
    run_ir_transform_type,
    subst_decl_refs_in_pe,
    subst_decl_refs_in_type,
    type_contains_error,
    type_contains_error_cached,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    KGENStructDomain,
    PassingKind,
    TypeArena,
    TypeKind,
)


def _make_empty_fn_meta(
    mut types: TypeArena,
    err_t: TypeId = TypeId.INVALID,
    cap_origins: SliceSpan = SliceSpan.EMPTY,
    arg_attrs: SliceSpan = SliceSpan.EMPTY,
) -> UInt32:
    return types.intern_fn_metadata(
        FnMetadata(
            err_t.is_valid(),
            err_t,
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            cap_origins,
            False,
            -1,
            False,
            arg_attrs,
        )
    )


def _make_fn_param(
    name: UInt32, tid: TypeId, def_e: ParamExprId = ParamExprId.INVALID
) -> FnParamSpec:
    return FnParamSpec(
        name,
        tid,
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        def_e.is_valid(),
        def_e,
    )


def test_all_nonleaf_type_kinds_subst_and_meta_cap() raises:
    """Exhaustively tests every non-leaf TypeKind variant including TraitRefNode.params,
    trait_intersection, FnMetadata, ConstraintNode, origin_type(parametric), and meta_type cap.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var decl_t = DeclId(10)
    var decl_b = DeclId(11)
    var decl_o = DeclId(12)
    var decl_s = DeclId(20)
    var decl_f = DeclId(21)
    var decl_tr1 = DeclId(30)
    var decl_tr2 = DeclId(31)
    var decl_m = DeclId(40)

    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var str_t = types.string_type()
    var pd_t = types.intern(TypeKind.param_decl_type(decl_t))
    var pe_t = exprs.intern(
        ParamExprNode.param_decl_ref(decl_t, types.type_type())
    )
    var pe_b = exprs.intern(
        ParamExprNode.param_decl_ref(
            decl_b, types.intern(TypeKind.mlir_int_type(1, False))
        )
    )
    var orig_param = origins.intern_param_decl_ref(
        decl_o, OriginMutability.parametric(pe_b)
    )
    var orig_static_mut = origins.intern_static_origin(OriginMutability.mut())

    var d_map = Dict[DeclId, ParamExprId]()
    d_map[decl_t] = exprs.make_type(int_t)
    d_map[decl_b] = exprs.make_bool(True)
    d_map[decl_o] = exprs.intern(
        ParamExprNode.value(PValue.origin_val(orig_static_mut))
    )

    # 1. struct_type & fn_literal
    var st_in = types.intern(
        TypeKind.struct_type(decl_s, types.intern_param_slice([pe_t]))
    )
    var st_out = subst_decl_refs_in_type(
        st_in, d_map, types, exprs, origins, traits, constraints
    )
    var st_exp = types.intern(
        TypeKind.struct_type(
            decl_s, types.intern_param_slice([exprs.make_type(int_t)])
        )
    )
    assert_equal(st_out, st_exp)

    var fl_in = types.intern(
        TypeKind.fn_literal(decl_f, types.intern_param_slice([pe_t]))
    )
    var fl_out = subst_decl_refs_in_type(
        fl_in, d_map, types, exprs, origins, traits, constraints
    )
    var fl_exp = types.intern(
        TypeKind.fn_literal(
            decl_f, types.intern_param_slice([exprs.make_type(int_t)])
        )
    )
    assert_equal(fl_out, fl_exp)

    # 2. trait_type (with parameterized TraitRefNode + immediate_parents + canonical_ancestors)
    var empty_trs = List[TraitRefId]()
    var parent_tr = traits.intern_trait_ref(
        decl_tr2,
        types.intern_param_slice([pe_t]),
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    var child_tr = traits.intern_trait_ref(
        decl_tr1,
        types.intern_param_slice([pe_t]),
        [parent_tr],
        [parent_tr],
    )
    var tt_in = types.intern(TypeKind.trait_type(child_tr))
    var tt_out = subst_decl_refs_in_type(
        tt_in, d_map, types, exprs, origins, traits, constraints
    )
    assert_true(tt_out != tt_in)
    if case .trait_type(new_tr) = types.get(tt_out).kind:
        var new_ps = types.param_slice_view(traits.get(new_tr).params)
        assert_equal(len(new_ps), 1)
        assert_equal(new_ps[0], exprs.make_type(int_t))
        var new_imm = traits.snapshot_immediate_parents(new_tr)
        assert_equal(len(new_imm), 1)
        var imm_ps = types.param_slice_view(traits.get(new_imm[0]).params)
        assert_equal(imm_ps[0], exprs.make_type(int_t))
    else:
        assert_true(False)

    # 3. trait_intersection (collapses when two parameterized traits become identical!)
    var tr_a = traits.intern_trait_ref(
        decl_tr1,
        types.intern_param_slice([pe_t]),
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    var tr_b = traits.intern_trait_ref(
        decl_tr1,
        types.intern_param_slice([exprs.make_type(int_t)]),
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    var ti_in = types.make_trait_intersection([tr_a, tr_b])
    var ti_out = subst_decl_refs_in_type(
        ti_in, d_map, types, exprs, origins, traits, constraints
    )
    # Canonical make_trait_intersection deduplicates [tr_b, tr_b] -> trait_type(tr_b)!
    assert_equal(ti_out, types.intern(TypeKind.trait_type(tr_b)))

    # 4. some_trait, pointer_type, param_list_type, tuple_type
    var some_in = types.intern(TypeKind.some_trait(tt_in))
    assert_equal(
        subst_decl_refs_in_type(
            some_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.some_trait(tt_out)),
    )
    var ptr_in = types.intern(TypeKind.pointer_type(pd_t, 0, True))
    assert_equal(
        subst_decl_refs_in_type(
            ptr_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.pointer_type(int_t, 0, True)),
    )
    var pl_in = types.intern(TypeKind.param_list_type(pd_t))
    assert_equal(
        subst_decl_refs_in_type(
            pl_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.param_list_type(int_t)),
    )
    var tup_in = types.intern(
        TypeKind.tuple_type(types.intern_type_slice([pd_t, str_t]))
    )
    assert_equal(
        subst_decl_refs_in_type(
            tup_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(
            TypeKind.tuple_type(types.intern_type_slice([int_t, str_t]))
        ),
    )

    # 5. fn_type (params_span, args_span, ret, FnMetadata.{error_type, capture_origins, arg_attrs_span})
    var fn_meta = _make_empty_fn_meta(
        types,
        pd_t,
        types.intern_param_slice([pe_b]),
        types.intern_param_slice([pe_t]),
    )
    var fn_in = types.intern(
        TypeKind.fn_type(
            types.intern_fn_param_slice([_make_fn_param(1, pd_t, pe_b)]),
            types.intern_fn_param_slice([_make_fn_param(2, pd_t, pe_t)]),
            pd_t,
            fn_meta,
        )
    )
    var fn_out = subst_decl_refs_in_type(
        fn_in, d_map, types, exprs, origins, traits, constraints
    )
    if case .fn_type(nps, nas, nret, nmid) = types.get(fn_out).kind:
        assert_equal(nret, int_t)
        var npv = types.fn_param_slice_view(nps)
        assert_equal(npv[0].type_id, int_t)
        assert_equal(npv[0].default_expr, exprs.make_bool(True))
        var nav = types.fn_param_slice_view(nas)
        assert_equal(nav[0].type_id, int_t)
        assert_equal(nav[0].default_expr, exprs.make_type(int_t))
        var nfm = types.fn_metadata(nmid)
        assert_equal(nfm.error_type, int_t)
        assert_equal(
            types.param_slice_view(nfm.capture_origins)[0],
            exprs.make_bool(True),
        )
        assert_equal(
            types.param_slice_view(nfm.arg_attrs_span)[0],
            exprs.make_type(int_t),
        )
    else:
        assert_true(False)

    # 6. generator_type (including ConstraintNode.proposition)
    var cid = constraints.intern(pe_b, 77, FileSpan(FileId(1), 0, 5))
    var gen_in = types.intern(
        TypeKind.generator_type(
            types.intern_fn_param_slice([_make_fn_param(1, pd_t)]),
            pd_t,
            types.intern_constraint_slice([cid]),
        )
    )
    var gen_out = subst_decl_refs_in_type(
        gen_in, d_map, types, exprs, origins, traits, constraints
    )
    if case .generator_type(gps, gbt, gcs) = types.get(gen_out).kind:
        assert_equal(types.fn_param_slice_view(gps)[0].type_id, int_t)
        assert_equal(gbt, int_t)
        var ncid = types.constraint_slice_view(gcs)[0]
        var cnode = constraints.get(ncid)
        assert_equal(cnode.proposition, exprs.make_bool(True))
        assert_equal(cnode.else_message_sym, UInt32(77))
    else:
        assert_true(False)

    # 7. func_gen_type_builder & type_signature
    var fgb_in = types.intern(
        TypeKind.func_gen_type_builder(pe_t, pe_b, pe_t, pe_b, pe_t, pe_b)
    )
    var fgb_out = subst_decl_refs_in_type(
        fgb_in, d_map, types, exprs, origins, traits, constraints
    )
    assert_equal(
        fgb_out,
        types.intern(
            TypeKind.func_gen_type_builder(
                exprs.make_type(int_t),
                exprs.make_bool(True),
                exprs.make_type(int_t),
                exprs.make_bool(True),
                exprs.make_type(int_t),
                exprs.make_bool(True),
            )
        ),
    )
    var tsig_in = types.intern(
        TypeKind.type_signature(
            types.intern_fn_param_slice([_make_fn_param(3, pd_t, pe_b)])
        )
    )
    var tsig_out = subst_decl_refs_in_type(
        tsig_in, d_map, types, exprs, origins, traits, constraints
    )
    assert_equal(
        tsig_out,
        types.intern(
            TypeKind.type_signature(
                types.intern_fn_param_slice(
                    [_make_fn_param(3, int_t, exprs.make_bool(True))]
                )
            )
        ),
    )

    # 8. ref_type, ref_pack, origin_type(parametric)
    var ref_in = types.intern(TypeKind.ref_type(pd_t, orig_param, 0))
    var ref_out = subst_decl_refs_in_type(
        ref_in, d_map, types, exprs, origins, traits, constraints
    )
    assert_equal(
        ref_out, types.intern(TypeKind.ref_type(int_t, orig_static_mut, 0))
    )

    var rpack_in = types.intern(TypeKind.ref_pack(pe_t, orig_param, 1))
    var rpack_out = subst_decl_refs_in_type(
        rpack_in, d_map, types, exprs, origins, traits, constraints
    )
    assert_equal(
        rpack_out,
        types.intern(
            TypeKind.ref_pack(exprs.make_type(int_t), orig_static_mut, 1)
        ),
    )

    var ot_in = types.intern(
        TypeKind.origin_type(OriginMutability.parametric(pe_b))
    )
    var ot_out = subst_decl_refs_in_type(
        ot_in, d_map, types, exprs, origins, traits, constraints
    )
    assert_equal(
        ot_out, types.intern(TypeKind.origin_type(OriginMutability.mut()))
    )

    # 9. meta_type depth-2 cap & type_type collapse!
    var meta_t = types.make_meta_type(pd_t)
    var meta_meta_t = types.make_meta_type(meta_t)
    var map_to_meta = Dict[DeclId, ParamExprId]()
    map_to_meta[decl_t] = exprs.make_type(types.make_meta_type(int_t))
    # meta_type(meta_type(meta_type(int))) -> type_type!
    var cap_out = subst_decl_refs_in_type(
        meta_meta_t, map_to_meta, types, exprs, origins, traits, constraints
    )
    assert_equal(cap_out, types.type_type())
    # meta_type(type_type) -> non_struct_type!
    var map_to_type_kind = Dict[DeclId, ParamExprId]()
    map_to_type_kind[decl_t] = exprs.make_type(types.type_type())
    var ns_out = subst_decl_refs_in_type(
        meta_t, map_to_type_kind, types, exprs, origins, traits, constraints
    )
    assert_equal(ns_out, types.non_struct_type())

    # 10. type_projection, kgen_struct_type, simd_type, variant_type, untagged_union_type,
    #     pop_array_type, pop_union_type
    var proj_in = types.intern(TypeKind.type_projection(pd_t, decl_m, pe_t))
    assert_equal(
        subst_decl_refs_in_type(
            proj_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(
            TypeKind.type_projection(int_t, decl_m, exprs.make_type(int_t))
        ),
    )
    var kst_in = types.intern(
        TypeKind.kgen_struct_type(
            pe_t, pe_b, ParamExprId.INVALID, KGENStructDomain.value
        )
    )
    assert_equal(
        subst_decl_refs_in_type(
            kst_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(
            TypeKind.kgen_struct_type(
                exprs.make_type(int_t),
                exprs.make_bool(True),
                ParamExprId.INVALID,
                KGENStructDomain.value,
            )
        ),
    )
    var simd_in = types.intern(TypeKind.simd_type(pe_t, pe_b))
    assert_equal(
        subst_decl_refs_in_type(
            simd_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(
            TypeKind.simd_type(exprs.make_type(int_t), exprs.make_bool(True))
        ),
    )
    var var_in = types.intern(TypeKind.variant_type(pe_t))
    assert_equal(
        subst_decl_refs_in_type(
            var_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.variant_type(exprs.make_type(int_t))),
    )
    var uu_in = types.intern(TypeKind.untagged_union_type(pe_t))
    assert_equal(
        subst_decl_refs_in_type(
            uu_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.untagged_union_type(exprs.make_type(int_t))),
    )
    var pu_in = types.intern(TypeKind.pop_union_type(pe_t))
    assert_equal(
        subst_decl_refs_in_type(
            pu_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.pop_union_type(exprs.make_type(int_t))),
    )
    var pa_in = types.intern(TypeKind.pop_array_type(pe_b, pd_t))
    assert_equal(
        subst_decl_refs_in_type(
            pa_in, d_map, types, exprs, origins, traits, constraints
        ),
        types.intern(TypeKind.pop_array_type(exprs.make_bool(True), int_t)),
    )


def test_all_param_expr_pvalue_and_origin_variants() raises:
    """Exhaustively tests ParamExprNode, PValue, OriginNode, and TraitRefNode rewriting.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var decl_t = DeclId(1)
    var decl_x = DeclId(2)
    var decl_b = DeclId(3)
    var decl_o = DeclId(4)
    var decl_tr = DeclId(5)
    var decl_gen = DeclId(6)
    var decl_w = DeclId(7)

    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var pd_t = types.intern(TypeKind.param_decl_type(decl_t))
    var pe_x = exprs.intern(ParamExprNode.param_decl_ref(decl_x, int_t))
    var pe_b = exprs.intern(
        ParamExprNode.param_decl_ref(
            decl_b, types.intern(TypeKind.mlir_int_type(1, False))
        )
    )
    var pe_t = exprs.intern(
        ParamExprNode.param_decl_ref(decl_t, types.type_type())
    )
    var o_decl = origins.intern_param_decl_ref(
        decl_o, OriginMutability.parametric(pe_b)
    )
    var o_static_imm = origins.intern_static_origin(OriginMutability.imm())

    var d_map = Dict[DeclId, ParamExprId]()
    d_map[decl_t] = exprs.make_type(int_t)
    d_map[decl_x] = exprs.make_int(7, int_t)
    d_map[decl_b] = exprs.make_bool(False)
    d_map[decl_o] = exprs.intern(
        ParamExprNode.value(PValue.origin_val(o_static_imm))
    )

    # PValues: int_val, bigint_val, float_val, simd_val, origin_val, origin_set_val,
    #          param_list_val, struct_val, enum_val, ref_pack_val, generator_val,
    #          mem_ref_val, symbolic_param_expr, singleton_val
    var iv_pe = exprs.make_int(9, pd_t)
    assert_equal(
        subst_decl_refs_in_pe(
            iv_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.make_int(9, int_t),
    )
    var bi_span = exprs.push_bigint_limbs([UInt32(42)])
    var bi_pe = exprs.intern(
        ParamExprNode.value(PValue.bigint_val(bi_span, False, pd_t))
    )
    assert_equal(
        subst_decl_refs_in_pe(
            bi_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(PValue.bigint_val(bi_span, False, int_t))
        ),
    )
    var fl_pe = exprs.make_float(0x3FF0_0000_0000_0000, pd_t)
    assert_equal(
        subst_decl_refs_in_pe(
            fl_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.make_float(0x3FF0_0000_0000_0000, int_t),
    )
    var simd_pe = exprs.intern(
        ParamExprNode.value(PValue.simd_val(exprs.push_args([pe_x]), pd_t))
    )
    assert_equal(
        subst_decl_refs_in_pe(
            simd_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(
                PValue.simd_val(
                    exprs.push_args([exprs.make_int(7, int_t)]), int_t
                )
            )
        ),
    )
    var oval_pe = exprs.intern(ParamExprNode.value(PValue.origin_val(o_decl)))
    assert_equal(
        subst_decl_refs_in_pe(
            oval_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.value(PValue.origin_val(o_static_imm))),
    )
    var os_span = origins.intern_origin_set_elems(
        [OriginSetElem(OriginMutability.parametric(pe_b), o_decl)]
    )
    var oset_pe = exprs.intern(
        ParamExprNode.value(PValue.origin_set_val(os_span))
    )
    var oset_out = subst_decl_refs_in_pe(
        oset_pe, d_map, types, exprs, origins, traits, constraints
    )
    var exp_os = origins.intern_origin_set_elems(
        [OriginSetElem(OriginMutability.imm(), o_static_imm)]
    )
    assert_equal(
        oset_out,
        exprs.intern(ParamExprNode.value(PValue.origin_set_val(exp_os))),
    )
    var rpv_pe = exprs.intern(
        ParamExprNode.value(PValue.ref_pack_val(os_span, o_decl))
    )
    assert_equal(
        subst_decl_refs_in_pe(
            rpv_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(PValue.ref_pack_val(exp_os, o_static_imm))
        ),
    )
    var plv_pe = exprs.intern(
        ParamExprNode.value(
            PValue.param_list_val(pd_t, exprs.push_args([pe_x]))
        )
    )
    assert_equal(
        subst_decl_refs_in_pe(
            plv_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    int_t, exprs.push_args([exprs.make_int(7, int_t)])
                )
            )
        ),
    )
    var sv_pe = exprs.intern(
        ParamExprNode.value(PValue.struct_val(pd_t, exprs.push_args([pe_x])))
    )
    assert_equal(
        subst_decl_refs_in_pe(
            sv_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(
                PValue.struct_val(
                    int_t, exprs.push_args([exprs.make_int(7, int_t)])
                )
            )
        ),
    )
    var ev_pe = exprs.intern(
        ParamExprNode.value(PValue.enum_val(pd_t, 2, exprs.push_args([pe_x])))
    )
    assert_equal(
        subst_decl_refs_in_pe(
            ev_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(
                PValue.enum_val(
                    int_t, 2, exprs.push_args([exprs.make_int(7, int_t)])
                )
            )
        ),
    )
    var gv_pe = exprs.intern(
        ParamExprNode.value(
            PValue.generator_val(decl_gen, exprs.push_args([pe_x]))
        )
    )
    assert_equal(
        subst_decl_refs_in_pe(
            gv_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(
                PValue.generator_val(
                    decl_gen, exprs.push_args([exprs.make_int(7, int_t)])
                )
            )
        ),
    )
    var mrv_pe = exprs.intern(ParamExprNode.value(PValue.mem_ref_val(3, pd_t)))
    assert_equal(
        subst_decl_refs_in_pe(
            mrv_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.value(PValue.mem_ref_val(3, int_t))),
    )
    var spe_pe = exprs.intern(
        ParamExprNode.value(PValue.symbolic_param_expr(pe_x))
    )
    assert_equal(
        subst_decl_refs_in_pe(
            spe_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.value(
                PValue.symbolic_param_expr(exprs.make_int(7, int_t))
            )
        ),
    )
    var sgl_pe = exprs.intern(ParamExprNode.value(PValue.singleton_val(pd_t)))
    assert_equal(
        subst_decl_refs_in_pe(
            sgl_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.value(PValue.singleton_val(int_t))),
    )

    # ParamExprNodes: param_op folding, param_identical folding, TraitRef-bearing nodes,
    #                 bind_params, origin_eq, origin_set_union, unpacked, apply,
    #                 struct_extract, struct_extract_named, reflect_query, param_list_*
    var add_pe = exprs.fold_param_op(
        ParamOpCode.add,
        exprs.push_args([pe_x, exprs.make_int(3, int_t)]),
        int_t,
    )
    assert_equal(
        subst_decl_refs_in_pe(
            add_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.make_int(10, int_t),
    )
    var ident_pe = exprs.intern(
        ParamExprNode.param_identical(
            exprs.push_args([pe_x, exprs.make_int(7, int_t)])
        )
    )
    assert_equal(
        subst_decl_refs_in_pe(
            ident_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.make_bool(True),
    )

    # TraitRefNode.params rewriting inside type_conforms_to_trait / upcast / downcast /
    # is_refined_type / get_witness
    var empty_trs = List[TraitRefId]()
    var tr_sym = traits.intern_trait_ref(
        decl_tr,
        types.intern_param_slice([pe_t]),
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    var tr_conc = traits.intern_trait_ref(
        decl_tr,
        types.intern_param_slice([exprs.make_type(int_t)]),
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    var conf_pe = exprs.intern(
        ParamExprNode.type_conforms_to_trait(pe_t, tr_sym)
    )
    assert_equal(
        subst_decl_refs_in_pe(
            conf_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.type_conforms_to_trait(
                exprs.make_type(int_t), tr_conc
            )
        ),
    )
    var up_pe = exprs.intern(ParamExprNode.upcast(pe_t, tr_sym))
    assert_equal(
        subst_decl_refs_in_pe(
            up_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.upcast(exprs.make_type(int_t), tr_conc)),
    )
    var dn_pe = exprs.intern(ParamExprNode.downcast(pe_t, tr_sym))
    assert_equal(
        subst_decl_refs_in_pe(
            dn_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.downcast(exprs.make_type(int_t), tr_conc)),
    )
    var ref_pe = exprs.intern(ParamExprNode.is_refined_type(pe_t, tr_sym))
    assert_equal(
        subst_decl_refs_in_pe(
            ref_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.is_refined_type(exprs.make_type(int_t), tr_conc)
        ),
    )
    var wit_pe = exprs.intern(
        ParamExprNode.get_witness(pe_t, tr_sym, decl_w, pd_t)
    )
    assert_equal(
        subst_decl_refs_in_pe(
            wit_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.get_witness(
                exprs.make_type(int_t), tr_conc, decl_w, int_t
            )
        ),
    )

    var bind_pe = exprs.intern(
        ParamExprNode.bind_params(
            gv_pe, exprs.push_args([pe_x]), exprs.push_args([pe_b])
        )
    )
    var bind_out = subst_decl_refs_in_pe(
        bind_pe, d_map, types, exprs, origins, traits, constraints
    )
    var bind_node = exprs.nodes[Int(bind_out.raw)]
    if case .bind_params(nfn, nas, nbs) = bind_node:
        var a0 = exprs.args_view(nas)[0]
        var b0 = exprs.args_view(nbs)[0]
        assert_true(nfn != gv_pe)
        assert_equal(a0, exprs.make_int(7, int_t))
        assert_equal(b0, exprs.make_bool(False))
    else:
        assert_true(False)

    var oeq_pe = exprs.intern(ParamExprNode.origin_eq(o_decl, o_static_imm))
    assert_equal(
        subst_decl_refs_in_pe(
            oeq_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.origin_eq(o_static_imm, o_static_imm)),
    )
    var osu_pe = exprs.intern(ParamExprNode.origin_set_union(oset_pe))
    assert_equal(
        subst_decl_refs_in_pe(
            osu_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.origin_set_union(oset_out)),
    )
    var unp_pe = exprs.intern(ParamExprNode.unpacked(pe_x))
    assert_equal(
        subst_decl_refs_in_pe(
            unp_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(ParamExprNode.unpacked(exprs.make_int(7, int_t))),
    )
    var rq_pe = exprs.intern(
        ParamExprNode.reflect_query(
            ReflectOpKind.type_name, pe_t, 5, ParamExprId.INVALID, pd_t
        )
    )
    assert_equal(
        subst_decl_refs_in_pe(
            rq_pe, d_map, types, exprs, origins, traits, constraints
        ),
        exprs.intern(
            ParamExprNode.reflect_query(
                ReflectOpKind.type_name,
                exprs.make_type(int_t),
                5,
                ParamExprId.INVALID,
                int_t,
            )
        ),
    )


def test_debruijn_depth_rules_quote_and_inline_generator() raises:
    """Tests depth increments in quote_node, fn_type, and conditional inline_generator_exprs.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var d0_decl = DeclId(100)
    var idx_d0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_t))
    var idx_d1 = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_t))

    # Track depth=True with target_depth=0:
    # - Inside quote_node (depth becomes 1), idx_d1 matches target_depth+1=1 -> d0_decl!
    # - idx_d0 inside quote_node stays idx_d0 (depth 0 != 1)!
    var q_d1 = exprs.intern(ParamExprNode.quote_node(idx_d1))
    var q_d0 = exprs.intern(ParamExprNode.quote_node(idx_d0))
    var hook_q = IndexToDeclHook([d0_decl], target_depth=0, track_depth=True)
    var q_d1_out = run_ir_transform_pe(
        q_d1, types, exprs, origins, traits, constraints, hook_q
    )
    var q_d0_out = run_ir_transform_pe(
        q_d0, types, exprs, origins, traits, constraints, hook_q
    )
    assert_equal(
        q_d1_out,
        exprs.intern(
            ParamExprNode.quote_node(
                exprs.intern(ParamExprNode.param_decl_ref(d0_decl, int_t))
            )
        ),
    )
    assert_equal(q_d0_out, q_d0)

    # Conditional d+1 on param_list_tabulate / param_list_reduce iff me in inline_generator_exprs
    var inline_me = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            exprs.push_args([idx_d1, exprs.make_int(1, int_t)]),
            int_t,
        )
    )
    exprs.inline_generator_exprs.add(inline_me)
    var tab_inline = exprs.intern(
        ParamExprNode.param_list_tabulate(
            exprs.make_int(4, int_t), inline_me, int_t
        )
    )
    var tab_non_inline = exprs.intern(
        ParamExprNode.param_list_tabulate(
            exprs.make_int(4, int_t), idx_d0, int_t
        )
    )
    var tab_in_out = run_ir_transform_pe(
        tab_inline, types, exprs, origins, traits, constraints, hook_q
    )
    var tab_ni_out = run_ir_transform_pe(
        tab_non_inline, types, exprs, origins, traits, constraints, hook_q
    )
    # In inline_me, depth was incremented to 1, so idx_d1 was rewritten to d0_decl!
    if case .param_list_tabulate(_, nm, _) = exprs.nodes[Int(tab_in_out.raw)]:
        assert_true(nm != inline_me)
        assert_true(nm in exprs.inline_generator_exprs)
    else:
        assert_true(False)
    # In non-inline tab, depth stayed 0, so idx_d0 was rewritten to d0_decl!
    var tab_ni_node = exprs.nodes[Int(tab_ni_out.raw)]
    if case .param_list_tabulate(_, nm2, _) = tab_ni_node:
        assert_equal(
            nm2, exprs.intern(ParamExprNode.param_decl_ref(d0_decl, int_t))
        )
    else:
        assert_true(False)

    # Reduce with inline_me too
    var red_inline = exprs.intern(
        ParamExprNode.param_list_reduce(
            idx_d0, exprs.make_int(0, int_t), inline_me, int_t
        )
    )
    var red_out = run_ir_transform_pe(
        red_inline, types, exprs, origins, traits, constraints, hook_q
    )
    var red_node = exprs.nodes[Int(red_out.raw)]
    if case .param_list_reduce(nl, _, nm3, _) = red_node:
        assert_equal(
            nl, exprs.intern(ParamExprNode.param_decl_ref(d0_decl, int_t))
        )
        assert_true(nm3 != inline_me)
        assert_true(nm3 in exprs.inline_generator_exprs)
    else:
        assert_true(False)


def test_cross_substitution_non_poisoning_and_noop_zero_alloc() raises:
    """Verifies distinct substitution maps ({T: Int} then {U: String}) NEVER poison
    each other on a shared DAG, and unchanged passes allocate 0 new arena entries.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var decl_pair = DeclId(1)
    var decl_t = DeclId(2)
    var decl_u = DeclId(3)
    var decl_z = DeclId(4)
    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var str_t = types.string_type()
    var pe_t = exprs.intern(
        ParamExprNode.param_decl_ref(decl_t, types.type_type())
    )
    var pe_u = exprs.intern(
        ParamExprNode.param_decl_ref(decl_u, types.type_type())
    )
    var shared_pair = types.intern(
        TypeKind.struct_type(decl_pair, types.intern_param_slice([pe_t, pe_u]))
    )

    # First: no-op map {Z: Int} must allocate ZERO new types/exprs/pool entries
    var map_z = Dict[DeclId, ParamExprId]()
    map_z[decl_z] = exprs.make_type(int_t)
    var tc_before = types.count()
    var pc_before = exprs.count()
    var pp_before = len(types._param_id_pool)
    var noop_out = subst_decl_refs_in_type(
        shared_pair, map_z, types, exprs, origins, traits, constraints
    )
    assert_equal(noop_out, shared_pair)
    assert_equal(types.count(), tc_before)
    assert_equal(exprs.count(), pc_before)
    assert_equal(len(types._param_id_pool), pp_before)

    # Second: substitute {T: Int}, then {U: String} on the exact same shared_pair
    var map_t = Dict[DeclId, ParamExprId]()
    map_t[decl_t] = exprs.make_type(int_t)
    var out_t = subst_decl_refs_in_type(
        shared_pair, map_t, types, exprs, origins, traits, constraints
    )
    assert_equal(
        out_t,
        types.intern(
            TypeKind.struct_type(
                decl_pair,
                types.intern_param_slice([exprs.make_type(int_t), pe_u]),
            )
        ),
    )

    var map_u = Dict[DeclId, ParamExprId]()
    map_u[decl_u] = exprs.make_type(str_t)
    var out_u = subst_decl_refs_in_type(
        shared_pair, map_u, types, exprs, origins, traits, constraints
    )
    assert_equal(
        out_u,
        types.intern(
            TypeKind.struct_type(
                decl_pair,
                types.intern_param_slice([pe_t, exprs.make_type(str_t)]),
            )
        ),
    )


def test_cycle_safety_and_diamond_dag_512() raises:
    """Verifies cycle safety (zero infinite loops) and O(|V|) sharing on a 512-node diamond.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    # 1. Synthetic cycle in ParamExprStore + TypeArena:
    #    Create node 0 = param_list_size(ParamExprId(0)) via direct arena mutation
    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var cyc_pe = exprs.intern(ParamExprNode.param_list_size(ParamExprId(0)))
    # Force a self-cycle on cyc_pe -> cyc_pe
    exprs.nodes[Int(cyc_pe.raw)] = ParamExprNode.param_list_size(cyc_pe)
    var cyc_t = types.intern(TypeKind.variant_type(cyc_pe))

    var d_map = Dict[DeclId, ParamExprId]()
    d_map[DeclId(99)] = exprs.make_type(int_t)
    var cyc_out = subst_decl_refs_in_type(
        cyc_t, d_map, types, exprs, origins, traits, constraints
    )
    assert_equal(cyc_out, cyc_t)

    # Also test cached predicate on cyclic graph + error node detection
    var clean_t = Set[TypeId]()
    var clean_p = Set[ParamExprId]()
    assert_false(
        type_contains_error_cached(
            cyc_t, types, exprs, origins, traits, constraints, clean_t, clean_p
        )
    )
    assert_true(cyc_t in clean_t)

    # 2. 512-node diamond Pair[U_511, U_511] (2^512 unfolded paths, 513 unique TypeIds!)
    var decl_pair = DeclId(50)
    var decl_t = DeclId(51)
    var cur_t = types.intern(TypeKind.param_decl_type(decl_t))
    for _ in range(512):
        var pe_cur = exprs.make_type(cur_t)
        cur_t = types.intern(
            TypeKind.struct_type(
                decl_pair, types.intern_param_slice([pe_cur, pe_cur])
            )
        )
    var map_512 = Dict[DeclId, ParamExprId]()
    map_512[decl_t] = exprs.make_type(int_t)
    var tc_before = types.count()
    var out_512 = subst_decl_refs_in_type(
        cur_t, map_512, types, exprs, origins, traits, constraints
    )
    assert_true(out_512 != cur_t)
    # Must create at most 512 new TypeIds (strict O(|V|), not O(2^512)!)
    assert_true(Int(types.count() - tc_before) <= 513)

    # ContainsErrorPredHook across the 512-node diamond with persistent clean cache
    var err_clean_t = Set[TypeId]()
    var err_clean_p = Set[ParamExprId]()
    assert_false(
        type_contains_error_cached(
            out_512,
            types,
            exprs,
            origins,
            traits,
            constraints,
            err_clean_t,
            err_clean_p,
        )
    )
    assert_true(out_512 in err_clean_t)
    assert_true(len(err_clean_t) >= 512)


def test_trait_self_subst_and_contains_error_deep() raises:
    """Tests TraitSelfSubstHook and ContainsErrorPredHook inside deep IR nodes.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var self_decl = DeclId(70)
    var tr_decl = DeclId(71)
    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var self_t = types.intern(TypeKind.param_decl_type(self_decl))
    var empty_trs = List[TraitRefId]()
    var tref = traits.intern_trait_ref(
        tr_decl, SliceSpan.EMPTY, ImmSpan(empty_trs), ImmSpan(empty_trs)
    )
    var trait_t = types.intern(TypeKind.trait_type(tref))
    var some_t = types.intern(TypeKind.some_trait(trait_t))
    var tup_in = types.intern(
        TypeKind.tuple_type(types.intern_type_slice([self_t, trait_t, some_t]))
    )

    var s_set = Set[DeclId]()
    s_set.add(self_decl)
    var t_set = Set[DeclId]()
    t_set.add(tr_decl)
    var hook = TraitSelfSubstHook(
        int_t,
        SetTraitSelfMatcher(s_set^, t_set^),
        preserve_some_trait_of_trait_type=True,
    )
    var tup_out = run_ir_transform_type(
        tup_in, types, exprs, origins, traits, constraints, hook
    )
    # self_t -> int_t, bare trait_t -> int_t, some_trait(trait_t) preserved!
    assert_equal(
        tup_out,
        types.intern(
            TypeKind.tuple_type(types.intern_type_slice([int_t, int_t, some_t]))
        ),
    )

    # Error hidden deep inside TraitRefNode.params and OriginMutability.parametric
    var err_pe = exprs.make_error_pval(DiagId(0))
    var tr_with_err = traits.intern_trait_ref(
        tr_decl,
        types.intern_param_slice([err_pe]),
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    var t_with_tr_err = types.intern(TypeKind.trait_type(tr_with_err))
    assert_true(
        type_contains_error(
            t_with_tr_err, types, exprs, origins, traits, constraints
        )
    )

    var orig_with_err = origins.intern_static_origin(
        OriginMutability.parametric(err_pe)
    )
    var ref_with_orig_err = types.intern(
        TypeKind.ref_type(int_t, orig_with_err, 0)
    )
    assert_true(
        type_contains_error(
            ref_with_orig_err, types, exprs, origins, traits, constraints
        )
    )

    var err_t = types.make_error_type(DiagId(0))
    var pe_enum_err = exprs.intern(
        ParamExprNode.value(PValue.enum_val(err_t, 1, SliceSpan.EMPTY))
    )
    assert_true(
        pe_contains_error(
            pe_enum_err, types, exprs, origins, traits, constraints
        )
    )


def test_all_12_origin_variants_and_index_to_decl_unwrap() raises:
    """Explicitly exercises all 12 OriginNode variants and IndexToDeclHook unwrapping.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var decl_b = DeclId(201)
    var decl_o = DeclId(202)
    var decl_f = DeclId(203)
    var decl_idx0 = DeclId(204)
    var decl_tr = DeclId(205)
    var bool_t = types.intern(TypeKind.mlir_int_type(1, False))
    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var pe_b = exprs.intern(ParamExprNode.param_decl_ref(decl_b, bool_t))
    var pm_b = OriginMutability.parametric(pe_b)

    var o_stat_p = origins.intern_static_origin(pm_b)
    var o_comp_p = origins.intern_comptime_origin(pm_b)
    var o_any_p = origins.intern_any_origin(pm_b)
    var o_untr_p = origins.intern_untracked_origin(pm_b)
    var o_pdr = origins.intern_param_decl_ref(decl_o, pm_b)
    var o_pir = origins.intern_param_index_ref(1, 0, pm_b)
    var o_imp = origins.intern_implicit_origin_ref(1, 0, pm_b)
    var o_cast = origins.intern_mut_cast(o_pdr, OriginMutability.imm())
    var o_sub = origins.intern_subtree(o_pdr)
    var o_fld = origins.intern_field(o_pdr, 10, decl_f)
    var o_int = origins.intern_interior(o_pdr, 11)
    var o_uni = origins.intern_union_typed([o_pdr, o_stat_p], pm_b)

    var o_target_mut = origins.intern_static_origin(OriginMutability.mut())
    var d_map = Dict[DeclId, ParamExprId]()
    d_map[decl_b] = exprs.make_bool(True)
    d_map[decl_o] = exprs.intern(
        ParamExprNode.value(PValue.origin_val(o_target_mut))
    )
    var hook_o = DeclMapSubstHook(d_map)

    assert_equal(
        run_ir_transform_origin(
            o_stat_p, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_static_origin(OriginMutability.mut()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_comp_p, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_comptime_origin(OriginMutability.mut()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_any_p, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_any_origin(OriginMutability.mut()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_untr_p, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_untracked_origin(OriginMutability.mut()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_pdr, types, exprs, origins, traits, constraints, hook_o
        ),
        o_target_mut,
    )
    assert_equal(
        run_ir_transform_origin(
            o_pir, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_param_index_ref(1, 0, OriginMutability.mut()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_imp, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_implicit_origin_ref(1, 0, OriginMutability.mut()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_cast, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_mut_cast(o_target_mut, OriginMutability.imm()),
    )
    assert_equal(
        run_ir_transform_origin(
            o_sub, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_subtree(o_target_mut),
    )
    assert_equal(
        run_ir_transform_origin(
            o_fld, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_field(o_target_mut, 10, decl_f),
    )
    assert_equal(
        run_ir_transform_origin(
            o_int, types, exprs, origins, traits, constraints, hook_o
        ),
        origins.intern_interior(o_target_mut, 11),
    )
    var uni_out = run_ir_transform_origin(
        o_uni, types, exprs, origins, traits, constraints, hook_o
    )
    assert_true(uni_out != o_uni)

    # IndexToDeclHook with unwrap_upcast_downcast=True
    var empty_trs = List[TraitRefId]()
    var tref = traits.intern_trait_ref(
        decl_tr, SliceSpan.EMPTY, ImmSpan(empty_trs), ImmSpan(empty_trs)
    )
    var idx_pe = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_t))
    var up_idx = exprs.intern(ParamExprNode.upcast(idx_pe, tref))
    var hook_u = IndexToDeclHook(
        [decl_idx0],
        target_depth=1,
        track_depth=False,
        unwrap_upcast_downcast=True,
    )
    var un_out = run_ir_transform_pe(
        up_idx, types, exprs, origins, traits, constraints, hook_u
    )
    assert_equal(
        un_out,
        exprs.intern(ParamExprNode.param_decl_ref(decl_idx0, int_t)),
    )


struct _TestStructValPredHook(IrPredicateHook):
    """Test predicate exercising `ignore_meta_type_slots` and `ignore_struct_val_type_slot`.
    """

    var skip_meta: Bool
    var skip_struct_val_tv: Bool

    def __init__(out self, skip_meta: Bool, skip_struct_val_tv: Bool):
        self.skip_meta = skip_meta
        self.skip_struct_val_tv = skip_struct_val_tv

    def ignore_meta_type_slots(self) -> Bool:
        return self.skip_meta

    def ignore_struct_val_type_slot(self) -> Bool:
        return self.skip_struct_val_tv

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if case .mlir_deferred_type(_) = types.get(tid).kind:
            return True
        if case .param_index_type(_, _) = types.get(tid).kind:
            return True
        return None

    def check_pe(
        self,
        pid: ParamExprId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        if case .param_index_ref(_, _, _) = exprs.nodes[Int(pid.raw)]:
            return True
        return None


def test_trait_self_subst_debruijn_depth_nested_fn_type() raises:
    """Reviewer B3: TraitSelfSubstHook must be depth_sensitive and match `sd + depth`.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var pi_1_0 = types.intern(TypeKind.param_index_type(1, 0))
    var pi_2_0 = types.intern(TypeKind.param_index_type(2, 0))
    var meta_id = _make_empty_fn_meta(types)
    var arg_spec = _make_fn_param(1, pi_1_0)
    var inner_fn = types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            types.intern_fn_param_slice([arg_spec]),
            pi_2_0,
            meta_id,
        )
    )
    var tup_in = types.intern(
        TypeKind.tuple_type(types.intern_type_slice([pi_1_0, inner_fn]))
    )

    var hook = TraitSelfSubstHook(
        int_t,
        SetTraitSelfMatcher(Set[DeclId](), Set[DeclId]()),
        self_index_depth=Optional[UInt16](1),
    )
    assert_true(hook.depth_sensitive())
    var tup_out = run_ir_transform_type(
        tup_in, types, exprs, origins, traits, constraints, hook
    )
    # Outer (1, 0) -> int_t; inner fn arg (1, 0) preserved; inner fn ret (2, 0) -> int_t.
    var expected_fn = types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            types.intern_fn_param_slice([arg_spec]),
            int_t,
            meta_id,
        )
    )
    var expected_tup = types.intern(
        TypeKind.tuple_type(types.intern_type_slice([int_t, expected_fn]))
    )
    assert_equal(tup_out, expected_tup)

    # Also verify ParamExprNode.param_index_ref shifting inside nested fn_type
    var sd = DeclId(310)
    var pe_1_0 = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_t))
    var pe_2_0 = exprs.intern(ParamExprNode.param_index_ref(2, 0, int_t))
    var st_in = types.intern(
        TypeKind.struct_type(sd, types.intern_param_slice([pe_1_0, pe_2_0]))
    )
    var fn_with_st = types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, st_in, meta_id)
    )
    var hook2 = TraitSelfSubstHook(
        int_t,
        SetTraitSelfMatcher(Set[DeclId](), Set[DeclId]()),
        self_index_depth=Optional[UInt16](1),
    )
    var fn_out2 = run_ir_transform_type(
        fn_with_st, types, exprs, origins, traits, constraints, hook2
    )
    var expected_st = types.intern(
        TypeKind.struct_type(
            sd, types.intern_param_slice([pe_1_0, exprs.make_type(int_t)])
        )
    )
    var expected_fn2 = types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, expected_st, meta_id)
    )
    assert_equal(fn_out2, expected_fn2)


def test_ignore_struct_val_type_slot_and_meta_predicate_options() raises:
    """Challenger B2: `ignore_struct_val_type_slot` and `ignore_meta_type_slots` parity.
    """
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var def_t = types.intern(TypeKind.mlir_deferred_type(99))
    var int_t = types.intern(TypeKind.mlir_int_type(64, True))
    var pi_pe = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_t))
    var int_pe = exprs.make_int(42, int_t)

    # struct_val(mlir_deferred_type, []) -> False when ignoring struct_val type slot, True otherwise
    var sv_empty = exprs.intern(
        ParamExprNode.value(PValue.struct_val(def_t, SliceSpan.EMPTY))
    )
    assert_false(
        run_ir_predicate(
            DAG_KIND_PE,
            sv_empty.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=True, skip_struct_val_tv=True),
        )
    )
    assert_true(
        run_ir_predicate(
            DAG_KIND_PE,
            sv_empty.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=True, skip_struct_val_tv=False),
        )
    )

    # struct_val(mlir_deferred_type, [pi_pe]) -> still True when ignoring struct_val type slot (walks fields!)
    var sv_sym_field = exprs.intern(
        ParamExprNode.value(PValue.struct_val(def_t, exprs.push_args([pi_pe])))
    )
    assert_true(
        run_ir_predicate(
            DAG_KIND_PE,
            sv_sym_field.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=True, skip_struct_val_tv=True),
        )
    )

    # param_op and struct_extract skip rtid when ignore_meta=True, still walk args/base
    var pop_concrete = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add, exprs.push_args([int_pe, int_pe]), def_t
        )
    )
    assert_false(
        run_ir_predicate(
            DAG_KIND_PE,
            pop_concrete.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=True, skip_struct_val_tv=True),
        )
    )
    assert_true(
        run_ir_predicate(
            DAG_KIND_PE,
            pop_concrete.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=False, skip_struct_val_tv=False),
        )
    )
    var sext_concrete = exprs.intern(
        ParamExprNode.struct_extract(int_pe, 0, def_t)
    )
    assert_false(
        run_ir_predicate(
            DAG_KIND_PE,
            sext_concrete.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=True, skip_struct_val_tv=True),
        )
    )
    var sext_sym = exprs.intern(ParamExprNode.struct_extract(pi_pe, 0, int_t))
    assert_true(
        run_ir_predicate(
            DAG_KIND_PE,
            sext_sym.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            _TestStructValPredHook(skip_meta=True, skip_struct_val_tv=True),
        )
    )


def test_decl_arena_erroneous_epoch_transitions() raises:
    """Reviewer B1: DeclArena.erroneous_epoch increments only on False -> True transitions.
    """
    var decls = DeclArena()
    assert_equal(decls.erroneous_epoch, 0)
    var d1 = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            1,
            DeclId.INVALID,
            ModuleId.INVALID,
            ScopeId.INVALID,
            FileSpan.INVALID,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var d2 = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            2,
            DeclId.INVALID,
            ModuleId.INVALID,
            ScopeId.INVALID,
            FileSpan.INVALID,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    assert_equal(decls.erroneous_epoch, 0)
    decls.mark_erroneous(d1, DiagId(0))
    assert_equal(decls.erroneous_epoch, 1)
    # Marking d1 again must not double-increment
    decls.mark_erroneous(d1, DiagId(1))
    assert_equal(decls.erroneous_epoch, 1)
    decls.mark_erroneous(d2, DiagId(2))
    assert_equal(decls.erroneous_epoch, 2)


def test_origin_element_substitution_base_and_index() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var idx_tid = types.intern(TypeKind.mlir_index_type())
    var d_base = DeclId(101)
    var d_idx = DeclId(102)
    var d_a = DeclId(103)
    var d_b = DeclId(104)

    var base_o = origins.intern_param_decl_ref(d_base, OriginMutability.imm())
    var a_o = origins.intern_param_decl_ref(d_a, OriginMutability.mut())
    var b_o = origins.intern_param_decl_ref(d_b, OriginMutability.imm())
    var u_ab = origins.intern_union_typed([a_o, b_o], OriginMutability.imm())

    var idx_decl_pe = exprs.intern(ParamExprNode.param_decl_ref(d_idx, idx_tid))
    var pe_2 = exprs.make_int(2, idx_tid)

    # 1. `DeclMapSubstHook` via `run_ir_transform_origin` substitutes BOTH base
    #    OriginId (distributing over union) AND index ParamExprId simultaneously!
    var elem_in = origins.intern_element(base_o, idx_decl_pe)
    var d_map = Dict[DeclId, ParamExprId]()
    d_map[d_base] = exprs.intern(ParamExprNode.value(PValue.origin_val(u_ab)))
    d_map[d_idx] = pe_2
    var hook_d = DeclMapSubstHook(d_map)
    var elem_out = run_ir_transform_origin(
        elem_in, types, exprs, origins, traits, constraints, hook_d
    )
    var exp_a2 = origins.intern_element(a_o, pe_2)
    var exp_b2 = origins.intern_element(b_o, pe_2)
    var exp_u = origins.intern_union_typed(
        [exp_a2, exp_b2], OriginMutability.imm()
    )
    assert_equal(elem_out, exp_u)

    # 2. `IndexToDeclHook` rewrites BOTH index-ref base and index-ref index!
    var base_iref = origins.intern_param_index_ref(0, 0, OriginMutability.mut())
    var idx_iref = exprs.intern(ParamExprNode.param_index_ref(0, 1, idx_tid))
    var elem_iref = origins.intern_element(base_iref, idx_iref)
    var hook_idx = IndexToDeclHook(
        [d_a, d_idx], target_depth=0, track_depth=False
    )
    var elem_iref_out = run_ir_transform_origin(
        elem_iref, types, exprs, origins, traits, constraints, hook_idx
    )
    assert_equal(elem_iref_out, origins.intern_element(a_o, idx_decl_pe))

    # 3. Error predicate traverses into `origin_element`'s index ParamExprId!
    var err_pe = exprs.make_error_pval(DiagId(0))
    var elem_err = origins.intern_element(a_o, err_pe)
    assert_true(
        run_ir_predicate(
            DAG_KIND_ORIGIN,
            elem_err.raw,
            types,
            exprs,
            origins,
            traits,
            constraints,
            ContainsErrorPredHook(),
        )
    )


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_ir_transform", filter)
    runner.run(
        "test_all_nonleaf_type_kinds_subst_and_meta_cap",
        test_all_nonleaf_type_kinds_subst_and_meta_cap,
    )
    runner.run(
        "test_all_param_expr_pvalue_and_origin_variants",
        test_all_param_expr_pvalue_and_origin_variants,
    )
    runner.run(
        "test_debruijn_depth_rules_quote_and_inline_generator",
        test_debruijn_depth_rules_quote_and_inline_generator,
    )
    runner.run(
        "test_cross_substitution_non_poisoning_and_noop_zero_alloc",
        test_cross_substitution_non_poisoning_and_noop_zero_alloc,
    )
    runner.run(
        "test_cycle_safety_and_diamond_dag_512",
        test_cycle_safety_and_diamond_dag_512,
    )
    runner.run(
        "test_trait_self_subst_and_contains_error_deep",
        test_trait_self_subst_and_contains_error_deep,
    )
    runner.run(
        "test_all_12_origin_variants_and_index_to_decl_unwrap",
        test_all_12_origin_variants_and_index_to_decl_unwrap,
    )
    runner.run(
        "test_trait_self_subst_debruijn_depth_nested_fn_type",
        test_trait_self_subst_debruijn_depth_nested_fn_type,
    )
    runner.run(
        "test_ignore_struct_val_type_slot_and_meta_predicate_options",
        test_ignore_struct_val_type_slot_and_meta_predicate_options,
    )
    runner.run(
        "test_decl_arena_erroneous_epoch_transitions",
        test_decl_arena_erroneous_epoch_transitions,
    )
    runner.run(
        "test_origin_element_substitution_base_and_index",
        test_origin_element_substitution_base_and_index,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
