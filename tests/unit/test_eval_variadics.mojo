"""Unit tests for M3b TypeList/ParameterList combinators, VariadicPack (MOCO-5418/2742/4635), reflect[T] 18 ops, and all 9 DF1 *_REV probes."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalContext,
    EvalOutcomeKind,
    ReflectQueryExtra,
)
from mo_check.eval.target_env import TargetDescriptor
from mo_check.eval.stage1_fold import ApplyInlinerMemo
from mo_check.eval.variadics import (
    B1Partitioner,
    _CompTypeBindIndex,
    check_b1_partition_conflicts,
    classify_variadic_param,
    eval_param_list_all,
    eval_param_list_all_conforms_to,
    eval_param_list_any,
    eval_param_list_concat,
    eval_param_list_contains,
    eval_param_list_empty_of,
    eval_param_list_filter_idx,
    eval_param_list_get,
    eval_param_list_map,
    eval_param_list_of,
    eval_param_list_reduce,
    eval_param_list_reverse,
    eval_param_list_size,
    eval_param_list_slice,
    eval_param_list_splat,
    eval_param_list_tabulate,
    eval_reflect_query,
    expand_unpacked_args,
    register_reflect_extra,
    resolve_reflect_extra,
    sizeof_alignof_type,
    sizeof_alignof_type_with_ctx,
    validate_variadic_pack_index,
    variadic_pack_element_origin,
    variadic_pack_getitem_param,
)
from mo_check.ir.decls import (
    DeclBody,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    TypeConvention,
)
from mo_check.ir.ids import (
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
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    ReflectOpKind,
)
from mo_check.ir.traits_ir import ConformanceArena, TraitRefArena
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder


def test_all_12_type_and_param_list_combinators() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var inliner = ApplyInlinerMemo()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()

    var int_tid = types.intern(TypeKind.mlir_index_type())
    var type_tid = types.type_type()

    # 1. empty_of
    var r_empty = eval_param_list_empty_of(int_tid, exprs)
    assert_equal(r_empty.kind, EvalOutcomeKind.folded)
    var empty_pe = exprs.intern(ParamExprNode.value(r_empty.value))
    assert_true(
        eval_param_list_size(
            empty_pe, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.int_val(0, int_tid)
    )

    # 2. of + 3. size + 4. get
    var items: List[ParamExprId] = [
        exprs.make_int(10, int_tid),
        exprs.make_int(20, int_tid),
        exprs.make_int(30, int_tid),
    ]
    var r_of = eval_param_list_of(
        int_tid,
        ImmSpan(items),
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var list_pe = exprs.intern(ParamExprNode.value(r_of.value))
    assert_true(
        eval_param_list_size(
            list_pe, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.int_val(3, int_tid)
    )
    assert_true(
        eval_param_list_get(
            list_pe,
            exprs.make_int(2, int_tid),
            int_tid,
            ctx,
            types,
            exprs,
            origins,
            traits,
            inliner,
            diag,
        ).value
        == PValue.int_val(30, int_tid)
    )
    var oob_diag = DiagnosticEngine()
    var r_oob = eval_param_list_get(
        list_pe,
        exprs.make_int(-1, int_tid),
        int_tid,
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        oob_diag,
    )
    assert_true(r_oob.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(oob_diag.committed_error_count(), 1)
    assert_equal(oob_diag.records[0].code, "param-list-oob")

    # 5. tabulate: fn(i) -> i + 1
    var fn_tab = DeclId(10)
    var i_idx = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var add1_args: List[ParamExprId] = [i_idx, exprs.make_int(1, int_tid)]
    inliner.body_templates[fn_tab] = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args(ImmSpan(add1_args)), int_tid
    )
    var tab_fn = exprs.intern(ParamExprNode.param_decl_ref(fn_tab, type_tid))
    var r_tab = eval_param_list_tabulate(
        exprs.make_int(3, int_tid),
        tab_fn,
        int_tid,
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var tab_pe = exprs.intern(ParamExprNode.value(r_tab.value))
    assert_true(
        eval_param_list_get(
            tab_pe,
            exprs.make_int(2, int_tid),
            int_tid,
            ctx,
            types,
            exprs,
            origins,
            traits,
            inliner,
            diag,
        ).value
        == PValue.int_val(3, int_tid)
    )

    # 6. splat
    var r_splat = eval_param_list_splat(
        exprs.make_int(2, int_tid),
        exprs.make_int(7, int_tid),
        int_tid,
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var splat_pe = exprs.intern(ParamExprNode.value(r_splat.value))
    assert_true(
        eval_param_list_size(
            splat_pe, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.int_val(2, int_tid)
    )

    # 7. concat
    var c_lists: List[ParamExprId] = [list_pe, splat_pe]
    var r_cat = eval_param_list_concat(
        ImmSpan(c_lists),
        int_tid,
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var cat_pe = exprs.intern(ParamExprNode.value(r_cat.value))
    assert_true(
        eval_param_list_size(
            cat_pe, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.int_val(5, int_tid)
    )

    # 8. map: fn(x) -> x * 2
    var fn_mul = DeclId(11)
    var mul2_args: List[ParamExprId] = [i_idx, exprs.make_int(2, int_tid)]
    inliner.body_templates[fn_mul] = exprs.fold_param_op(
        ParamOpCode.mul, exprs.push_args(ImmSpan(mul2_args)), int_tid
    )
    var mul_fn = exprs.intern(ParamExprNode.param_decl_ref(fn_mul, type_tid))
    var r_map = eval_param_list_map(
        list_pe,
        mul_fn,
        int_tid,
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var map_pe = exprs.intern(ParamExprNode.value(r_map.value))
    assert_true(
        eval_param_list_get(
            map_pe,
            exprs.make_int(1, int_tid),
            int_tid,
            ctx,
            types,
            exprs,
            origins,
            traits,
            inliner,
            diag,
        ).value
        == PValue.int_val(40, int_tid)
    )

    # 9. filter_idx: pred(elem, i) -> i >= 1
    var fn_pred = DeclId(12)
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var idx_param = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var ge1_args: List[ParamExprId] = [idx_param, exprs.make_int(1, int_tid)]
    inliner.body_templates[fn_pred] = exprs.fold_param_op(
        ParamOpCode.ge, exprs.push_args(ImmSpan(ge1_args)), bool_tid
    )
    var pred_fn = exprs.intern(ParamExprNode.param_decl_ref(fn_pred, type_tid))
    var r_flt = eval_param_list_filter_idx(
        list_pe, pred_fn, ctx, types, exprs, origins, traits, inliner, diag
    )
    var flt_pe = exprs.intern(ParamExprNode.value(r_flt.value))
    assert_true(
        eval_param_list_size(
            flt_pe, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.int_val(2, int_tid)
    )

    # 10. reduce: fn(acc, x) -> acc + x
    var fn_sum = DeclId(13)
    var acc_idx = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var elem_idx = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var sum_args: List[ParamExprId] = [acc_idx, elem_idx]
    inliner.body_templates[fn_sum] = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args(ImmSpan(sum_args)), int_tid
    )
    var sum_fn = exprs.intern(ParamExprNode.param_decl_ref(fn_sum, type_tid))
    var r_red = eval_param_list_reduce(
        exprs.make_int(0, int_tid),
        list_pe,
        sum_fn,
        int_tid,
        False,
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    assert_true(r_red.value == PValue.int_val(60, int_tid))

    # 11. reverse + 12. slice
    var r_rev = eval_param_list_reverse(
        list_pe, ctx, types, exprs, origins, traits, inliner, diag
    )
    var rev_pe = exprs.intern(ParamExprNode.value(r_rev.value))
    assert_true(
        eval_param_list_get(
            rev_pe,
            exprs.make_int(0, int_tid),
            int_tid,
            ctx,
            types,
            exprs,
            origins,
            traits,
            inliner,
            diag,
        ).value
        == PValue.int_val(30, int_tid)
    )
    var r_slc = eval_param_list_slice(
        list_pe,
        exprs.make_int(0, int_tid),
        exprs.make_int(2, int_tid),
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var slc_pe = exprs.intern(ParamExprNode.value(r_slc.value))
    assert_true(
        eval_param_list_size(
            slc_pe, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.int_val(2, int_tid)
    )

    # Extra predicates: any / all / contains / all_conforms_to
    var bool_items: List[ParamExprId] = [
        exprs.make_bool(False),
        exprs.make_bool(True),
    ]
    var r_bof = eval_param_list_of(
        bool_tid,
        ImmSpan(bool_items),
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    )
    var b_pe = exprs.intern(ParamExprNode.value(r_bof.value))
    var fn_id = DeclId(14)
    inliner.body_templates[fn_id] = exprs.intern(
        ParamExprNode.param_index_ref(0, 0, bool_tid)
    )
    var id_fn = exprs.intern(ParamExprNode.param_decl_ref(fn_id, type_tid))
    assert_true(
        eval_param_list_any(
            b_pe, id_fn, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.bool_val(True)
    )
    assert_true(
        eval_param_list_all(
            b_pe, id_fn, ctx, types, exprs, origins, traits, inliner, diag
        ).value
        == PValue.bool_val(False)
    )
    assert_true(
        eval_param_list_contains(
            list_pe,
            exprs.make_int(20, int_tid),
            ctx,
            types,
            exprs,
            origins,
            traits,
            inliner,
            diag,
        ).value
        == PValue.bool_val(True)
    )

    # TypeList all_conforms_to + classify_variadic_param + expand_unpacked_args
    assert_equal(
        classify_variadic_param(types.type_type(), types),
        PassingKind.variadic_types,
    )
    assert_equal(
        classify_variadic_param(int_tid, types), PassingKind.variadic_vals
    )
    var empty_trefs = List[TraitRefId]()
    var tr = traits.intern_trait_ref(
        DeclId(99),
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var tr_tid = types.intern(TypeKind.trait_type(tr))
    assert_equal(
        classify_variadic_param(tr_tid, types), PassingKind.variadic_types
    )

    var t_decl = DeclId(20)
    var t_tid = types.intern(TypeKind.struct_type(t_decl, SliceSpan.EMPTY))
    var t_items: List[ParamExprId] = [exprs.make_type(t_tid)]
    var tlist_pv = eval_param_list_of(
        type_tid,
        ImmSpan(t_items),
        ctx,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag,
    ).value
    var tlist_pe = exprs.intern(ParamExprNode.value(tlist_pv))

    var conf_arena = ConformanceArena()
    var conf_res = eval_param_list_all_conforms_to(
        tlist_pe,
        tr_tid,
        ctx,
        types,
        exprs,
        origins,
        traits,
        conf_arena,
        inliner,
        diag,
    )
    assert_true(conf_res.value == PValue.bool_val(False))

    var exp_in: List[ParamExprId] = [
        exprs.intern(ParamExprNode.unpacked(tlist_pe)),
        exprs.make_int(9, int_tid),
    ]
    var exp_res = expand_unpacked_args(
        ImmSpan(exp_in), ctx, types, exprs, origins, traits, inliner, diag
    )
    assert_equal(len(exp_res[0]), 2)
    assert_equal(diag.committed_error_count(), 0)


def test_variadic_pack_moco_5418_and_runtime_index_diag() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var diag = DiagnosticEngine()

    var bad = validate_variadic_pack_index(
        True, FileSpan(FileId(0), 5, 12), diag
    )
    assert_true(bad is not None)
    assert_equal(
        diag.records[Int(bad.value().raw)].code,
        "variadic-pack-runtime-index",
    )
    assert_true(
        validate_variadic_pack_index(False, FileSpan.INVALID, diag) is None
    )

    # MOCO-5418: per-index disjoint `OriginNode.origin_element` origins & Self.origin preservation
    var self_origin = origins.intern_param_decl_ref(
        DeclId(1), OriginMutability.mut()
    )
    var elem0 = variadic_pack_element_origin(
        origins, exprs, types, self_origin, 0, OriginMutability.mut()
    )
    var elem1 = variadic_pack_element_origin(
        origins, exprs, types, self_origin, 1, OriginMutability.mut()
    )
    assert_true(elem0 != elem1)
    if case .origin_element(b0, _, _) = origins.get(elem0):
        assert_equal(b0, self_origin)
    else:
        assert_true(False)
    if case .origin_element(b1, _, _) = origins.get(elem1):
        assert_equal(b1, self_origin)
    else:
        assert_true(False)

    var t0 = types.intern(TypeKind.mlir_index_type())
    var t1 = types.string_type()
    var pt_args: List[TypeId] = [t0, t1]
    var got_t = variadic_pack_getitem_param(
        ImmSpan(pt_args), self_origin, 0, 1, types, diag
    )
    if case .ref_type(inner_t, got_o, _) = types.get(got_t).kind:
        assert_equal(inner_t, t1)
        assert_equal(got_o, self_origin)
    else:
        assert_true(False)


def test_all_18_reflect_ops_and_annotations_no_unknown() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    var target_desc = TargetDescriptor.macos_arm64()

    var fid = FileId(0)
    var span = FileSpan(fid, 1, 1)
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_tid = dm.arenas.types.string_type()
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))

    var sdecl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.body,
            dm.arenas.interner.intern("MyPair"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var fa_sym = dm.arenas.interner.intern("a")
    var fb_sym = dm.arenas.interner.intern("b")
    var fa_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.field_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            fa_sym,
            sdecl,
            ModuleId(0),
            ScopeId.INVALID,
            span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var fb_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.field_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            fb_sym,
            sdecl,
            ModuleId(0),
            ScopeId.INVALID,
            span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        fa_decl,
        DeclSignature(
            fa_decl,
            idx_tid,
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
        fb_decl,
        DeclSignature(
            fb_decl,
            str_tid,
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
    var children: List[DeclId] = [fa_decl, fb_decl]
    _ = dm.arenas.decls.set_body(
        sdecl,
        DeclBody(
            sdecl,
            StmtId.INVALID,
            ExprId.INVALID,
            None,
            dm.arenas.decls.push_decl_ids(ImmSpan(children)),
            SliceSpan.EMPTY,
        ),
    )
    var ann_list: List[Tuple[TypeId, ParamExprId]] = [
        (idx_tid, dm.arenas.param_exprs.make_int(42, idx_tid))
    ]
    dm.decl_annotations[sdecl] = ann_list^

    var struct_tid = dm.arenas.types.intern(
        TypeKind.struct_type(sdecl, SliceSpan.EMPTY)
    )
    var struct_pe = dm.arenas.param_exprs.make_type(struct_tid)

    var fn_meta = FnMetadata(
        True,
        str_tid,
        False,
        False,
        False,
        True,
        False,
        False,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
    )
    var p_specs: List[FnParamSpec] = [
        FnParamSpec(
            dm.arenas.interner.intern("x"),
            idx_tid,
            ArgConvention.comptime_param,
            PassingKind.pos_or_kw,
            False,
            ParamExprId.INVALID,
        )
    ]
    var fn_tid = dm.arenas.types.intern(
        TypeKind.fn_type(
            dm.arenas.types.intern_fn_param_slice(ImmSpan(p_specs)),
            SliceSpan.EMPTY,
            idx_tid,
            dm.arenas.types.intern_fn_metadata(fn_meta),
        )
    )
    var fn_pe = dm.arenas.param_exprs.make_type(fn_tid)

    assert_true(
        eval_reflect_query(
            ReflectOpKind.is_struct_type,
            struct_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )

    var ex_qual = register_reflect_extra(
        ctx, ReflectQueryExtra(0xFFFF_FFFF, 0, ParamExprId.INVALID, True)
    )
    var r2 = eval_reflect_query(
        ReflectOpKind.type_name,
        struct_pe,
        ex_qual,
        str_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    var r3 = eval_reflect_query(
        ReflectOpKind.base_type_name,
        struct_pe,
        0,
        str_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    if case .string_val(sn) = r2.value:
        assert_false("<unknown>" in dm.arenas.interner.resolve_ref(sn))
    if case .string_val(bn) = r3.value:
        assert_equal(dm.arenas.interner.resolve_ref(bn), "MyPair")

    assert_equal(
        eval_reflect_query(
            ReflectOpKind.struct_field_types,
            struct_pe,
            0,
            dm.arenas.types.type_type(),
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).kind,
        EvalOutcomeKind.folded,
    )
    assert_equal(
        eval_reflect_query(
            ReflectOpKind.struct_field_names,
            struct_pe,
            0,
            str_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).kind,
        EvalOutcomeKind.folded,
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.struct_field_index_by_name,
            struct_pe,
            fb_sym,
            idx_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.int_val(1, idx_tid)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.struct_field_type_by_name,
            struct_pe,
            fb_sym,
            dm.arenas.types.type_type(),
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.type_val(str_tid)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.struct_field_offset_by_index,
            struct_pe,
            1,
            idx_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.int_val(8, idx_tid)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.struct_field_offset_by_name,
            struct_pe,
            fb_sym,
            idx_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.int_val(8, idx_tid)
    )

    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_is_c_abi,
            fn_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_param_count,
            fn_pe,
            0,
            idx_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.int_val(1, idx_tid)
    )
    assert_equal(
        eval_reflect_query(
            ReflectOpKind.fn_param_names,
            fn_pe,
            0,
            str_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).kind,
        EvalOutcomeKind.folded,
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_is_raising,
            fn_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )

    assert_true(
        eval_reflect_query(
            ReflectOpKind.num_annotations,
            struct_pe,
            0xFFFF_FFFF,
            idx_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.int_val(1, idx_tid)
    )
    var ex_ann = register_reflect_extra(
        ctx, ReflectQueryExtra(0xFFFF_FFFF, 0, ParamExprId.INVALID, False)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.annotation_value,
            struct_pe,
            ex_ann,
            idx_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.int_val(42, idx_tid)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.annotation_type,
            struct_pe,
            ex_ann,
            dm.arenas.types.type_type(),
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.type_val(idx_tid)
    )

    var r17 = eval_reflect_query(
        ReflectOpKind.linkage_name,
        struct_pe,
        0,
        str_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    if case .string_val(ln) = r17.value:
        assert_false("<unknown>" in dm.arenas.interner.resolve_ref(ln))
    var r18 = eval_reflect_query(
        ReflectOpKind.source_name,
        struct_pe,
        0,
        str_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    if case .string_val(sn2) = r18.value:
        assert_equal(dm.arenas.interner.resolve_ref(sn2), "MyPair")


def _run_df1_rev_probe(
    bound_pv: PValue,
    lit_a: PValue,
    lit_b: PValue,
    da_pv: PValue,
    db_pv: PValue,
    types: TypeArena,
    exprs: ParamExprStore,
    comp_bindings: Dict[ParamExprId, PValue],
    decl_slots: Dict[DeclId, PValue],
    bound_deps: Set[Int],
    da_decl_deps: Set[DeclId],
    db_decl_deps: Set[DeclId],
) raises:
    """Runs >8-element reversed-order B1 partition probe verifying HAS_LIT_LIT=True & da_c=False, db_c=False.
    """
    var pvs = List[PValue]()
    var pv_deps = List[Set[Int]]()
    var pv_decl_deps = List[Set[DeclId]]()

    for _ in range(7):
        pvs.append(bound_pv)
        pv_deps.append(bound_deps.copy())
        pv_decl_deps.append(Set[DeclId]())
    pvs.append(da_pv)
    pv_deps.append(Set[Int]())
    pv_decl_deps.append(da_decl_deps.copy())
    pvs.append(db_pv)
    pv_deps.append(Set[Int]())
    pv_decl_deps.append(db_decl_deps.copy())

    var idx_lit_a = len(pvs)
    pvs.append(lit_a)
    pv_deps.append(Set[Int]())
    pv_decl_deps.append(Set[DeclId]())
    var idx_lit_b = len(pvs)
    pvs.append(lit_b)
    pv_deps.append(Set[Int]())
    pv_decl_deps.append(Set[DeclId]())

    var res = check_b1_partition_conflicts(
        pvs, types, exprs, comp_bindings, decl_slots, pv_deps, pv_decl_deps
    )
    var cand = res[0].copy()
    var confl = res[1].copy()

    var has_lit_lit = False
    for i in range(len(confl)):
        var a = confl[i][0]
        var b = confl[i][1]
        if (a == idx_lit_a and b == idx_lit_b) or (
            a == idx_lit_b and b == idx_lit_a
        ):
            has_lit_lit = True
    assert_true(has_lit_lit)

    var da_c = False
    var db_c = False
    for i in range(len(cand)):
        var p = cand[i]
        if (p[0] == 7 and p[1] == 8) or (p[0] == 8 and p[1] == 7):
            da_c = True
            db_c = True
    assert_false(da_c)
    assert_false(db_c)


def test_all_9_deferred_finding_1_rev_probes() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var str_tid = types.string_type()
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var t_decl = DeclId(10)
    var da_decl = DeclId(11)
    var db_decl = DeclId(12)
    var box_decl = DeclId(20)
    var gen_decl = DeclId(21)

    var t_ref_pe = exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, types.type_type())
    )
    var t_param_tid = types.intern(TypeKind.param_decl_type(t_decl))
    var da_type = types.intern(TypeKind.param_decl_type(da_decl))
    var db_type = types.intern(TypeKind.param_decl_type(db_decl))
    var idx0_tid = types.intern(TypeKind.param_index_type(0, 0))
    var idx0_pe = exprs.intern(
        ParamExprNode.param_index_ref(0, 0, types.type_type())
    )

    var comp_bindings = Dict[ParamExprId, PValue]()
    comp_bindings[t_ref_pe] = PValue.type_val(int_tid)
    comp_bindings[idx0_pe] = PValue.type_val(int_tid)

    var decl_slots = Dict[DeclId, PValue]()
    decl_slots[da_decl] = PValue.type_val(int_tid)
    decl_slots[db_decl] = PValue.type_val(int_tid)

    var empty_meta = types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var bound_deps = Set[Int]()
    bound_deps.add(0)
    var da_deps = Set[DeclId]()
    da_deps.add(da_decl)
    var db_deps = Set[DeclId]()
    db_deps.add(db_decl)

    def mk_fn(
        mut types: TypeArena, arg_tid: TypeId, ret_tid: TypeId, meta_idx: UInt32
    ) -> TypeId:
        var ps: List[FnParamSpec] = [
            FnParamSpec(
                0,
                arg_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            )
        ]
        return types.intern(
            TypeKind.fn_type(
                SliceSpan.EMPTY,
                types.intern_fn_param_slice(ImmSpan(ps)),
                ret_tid,
                meta_idx,
            )
        )

    # 1. FN_INT_REV
    _run_df1_rev_probe(
        PValue.type_val(mk_fn(types, t_param_tid, int_tid, empty_meta)),
        PValue.type_val(mk_fn(types, int_tid, int_tid, empty_meta)),
        PValue.type_val(mk_fn(types, str_tid, int_tid, empty_meta)),
        PValue.type_val(mk_fn(types, da_type, int_tid, empty_meta)),
        PValue.type_val(mk_fn(types, db_type, int_tid, empty_meta)),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 2. FN_TV_REV
    _run_df1_rev_probe(
        PValue.type_val(mk_fn(types, idx0_tid, bool_tid, empty_meta)),
        PValue.type_val(mk_fn(types, int_tid, bool_tid, empty_meta)),
        PValue.type_val(mk_fn(types, str_tid, bool_tid, empty_meta)),
        PValue.type_val(mk_fn(types, da_type, bool_tid, empty_meta)),
        PValue.type_val(mk_fn(types, db_type, bool_tid, empty_meta)),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 3. FGB_INT_REV
    var empty_pe = exprs.intern(ParamExprNode.value(PValue.none_val()))
    var fgb_bound = types.intern(
        TypeKind.func_gen_type_builder(
            empty_pe, empty_pe, t_ref_pe, empty_pe, empty_pe, empty_pe
        )
    )
    var fgb_la = types.intern(
        TypeKind.func_gen_type_builder(
            empty_pe,
            empty_pe,
            exprs.make_type(int_tid),
            empty_pe,
            empty_pe,
            empty_pe,
        )
    )
    var fgb_lb = types.intern(
        TypeKind.func_gen_type_builder(
            empty_pe,
            empty_pe,
            exprs.make_type(str_tid),
            empty_pe,
            empty_pe,
            empty_pe,
        )
    )
    var da_pe = exprs.intern(
        ParamExprNode.param_decl_ref(da_decl, types.type_type())
    )
    var db_pe = exprs.intern(
        ParamExprNode.param_decl_ref(db_decl, types.type_type())
    )
    var fgb_da = types.intern(
        TypeKind.func_gen_type_builder(
            empty_pe, empty_pe, da_pe, empty_pe, empty_pe, empty_pe
        )
    )
    var fgb_db = types.intern(
        TypeKind.func_gen_type_builder(
            empty_pe, empty_pe, db_pe, empty_pe, empty_pe, empty_pe
        )
    )
    _run_df1_rev_probe(
        PValue.type_val(fgb_bound),
        PValue.type_val(fgb_la),
        PValue.type_val(fgb_lb),
        PValue.type_val(fgb_da),
        PValue.type_val(fgb_db),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 4. STRUCT_INT_REV
    def mk_box(
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        d: DeclId,
        pe: ParamExprId,
    ) -> TypeId:
        var ps: List[ParamExprId] = [pe]
        return types.intern(
            TypeKind.struct_type(d, types.intern_param_slice(ImmSpan(ps)))
        )

    _run_df1_rev_probe(
        PValue.type_val(mk_box(types, exprs, box_decl, t_ref_pe)),
        PValue.type_val(
            mk_box(types, exprs, box_decl, exprs.make_type(int_tid))
        ),
        PValue.type_val(
            mk_box(types, exprs, box_decl, exprs.make_type(str_tid))
        ),
        PValue.type_val(mk_box(types, exprs, box_decl, da_pe)),
        PValue.type_val(mk_box(types, exprs, box_decl, db_pe)),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 5. NESTED_BOX_REV
    _run_df1_rev_probe(
        PValue.type_val(
            mk_box(
                types,
                exprs,
                box_decl,
                exprs.make_type(mk_box(types, exprs, box_decl, t_ref_pe)),
            )
        ),
        PValue.type_val(
            mk_box(
                types,
                exprs,
                box_decl,
                exprs.make_type(
                    mk_box(types, exprs, box_decl, exprs.make_type(int_tid))
                ),
            )
        ),
        PValue.type_val(
            mk_box(
                types,
                exprs,
                box_decl,
                exprs.make_type(
                    mk_box(types, exprs, box_decl, exprs.make_type(str_tid))
                ),
            )
        ),
        PValue.type_val(
            mk_box(
                types,
                exprs,
                box_decl,
                exprs.make_type(mk_box(types, exprs, box_decl, da_pe)),
            )
        ),
        PValue.type_val(
            mk_box(
                types,
                exprs,
                box_decl,
                exprs.make_type(mk_box(types, exprs, box_decl, db_pe)),
            )
        ),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 6. GEN_DEF_REV
    def mk_gen(
        mut types: TypeArena, d: DeclId, pe: ParamExprId, ret: TypeId
    ) -> TypeId:
        var ps: List[FnParamSpec] = [
            FnParamSpec(
                0,
                ret,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                pe,
            )
        ]
        return types.intern(
            TypeKind.generator_type(
                types.intern_fn_param_slice(ImmSpan(ps)), ret, SliceSpan.EMPTY
            )
        )

    _run_df1_rev_probe(
        PValue.type_val(mk_gen(types, gen_decl, t_ref_pe, int_tid)),
        PValue.type_val(
            mk_gen(types, gen_decl, exprs.make_type(int_tid), int_tid)
        ),
        PValue.type_val(
            mk_gen(types, gen_decl, exprs.make_type(str_tid), int_tid)
        ),
        PValue.type_val(mk_gen(types, gen_decl, da_pe, int_tid)),
        PValue.type_val(mk_gen(types, gen_decl, db_pe, int_tid)),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 7. TYPESIG_DEF_REV
    def mk_tsig(mut types: TypeArena, pe: ParamExprId, pt: TypeId) -> TypeId:
        var ps: List[FnParamSpec] = [
            FnParamSpec(
                0,
                pt,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                pe,
            )
        ]
        return types.intern(
            TypeKind.type_signature(types.intern_fn_param_slice(ImmSpan(ps)))
        )

    _run_df1_rev_probe(
        PValue.type_val(mk_tsig(types, t_ref_pe, int_tid)),
        PValue.type_val(mk_tsig(types, exprs.make_type(int_tid), int_tid)),
        PValue.type_val(mk_tsig(types, exprs.make_type(str_tid), int_tid)),
        PValue.type_val(mk_tsig(types, da_pe, int_tid)),
        PValue.type_val(mk_tsig(types, db_pe, int_tid)),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 8. D1_FNTV_REV
    def mk_tup(mut types: TypeArena, el: TypeId) -> TypeId:
        var ts: List[TypeId] = [el]
        return types.intern(
            TypeKind.tuple_type(types.intern_type_slice(ImmSpan(ts)))
        )

    _run_df1_rev_probe(
        PValue.type_val(
            mk_fn(types, mk_tup(types, t_param_tid), int_tid, empty_meta)
        ),
        PValue.type_val(
            mk_fn(types, mk_tup(types, int_tid), int_tid, empty_meta)
        ),
        PValue.type_val(
            mk_fn(types, mk_tup(types, str_tid), int_tid, empty_meta)
        ),
        PValue.type_val(
            mk_fn(types, mk_tup(types, da_type), int_tid, empty_meta)
        ),
        PValue.type_val(
            mk_fn(types, mk_tup(types, db_type), int_tid, empty_meta)
        ),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )

    # 9. D1_NESTED_REV
    def mk_ref(mut types: TypeArena, inner: TypeId) -> TypeId:
        return types.intern(TypeKind.ref_type(inner, OriginId.INVALID, 0))

    _run_df1_rev_probe(
        PValue.type_val(
            mk_ref(types, mk_box(types, exprs, box_decl, t_ref_pe))
        ),
        PValue.type_val(
            mk_ref(
                types, mk_box(types, exprs, box_decl, exprs.make_type(int_tid))
            )
        ),
        PValue.type_val(
            mk_ref(
                types, mk_box(types, exprs, box_decl, exprs.make_type(str_tid))
            )
        ),
        PValue.type_val(mk_ref(types, mk_box(types, exprs, box_decl, da_pe))),
        PValue.type_val(mk_ref(types, mk_box(types, exprs, box_decl, db_pe))),
        types,
        exprs,
        comp_bindings,
        decl_slots,
        bound_deps,
        da_deps,
        db_deps,
    )


def test_reflect_symbolic_types_generator_fn_and_unmaterialized_annotations() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    var target_desc = TargetDescriptor.macos_arm64()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var src = "struct UnmatPair:\n    var first: Int\n    var second: Int\n"
    var fid = dm.files.register_file(
        "unmat_reflect.mojo", src, mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        dm_diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("unmat_mod"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var span = FileSpan(fid, 1, 1)
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var str_tid = dm.arenas.types.string_type()

    # 1. Symbolic TypeKinds stay symbolic in eval_reflect_query (no reflect-not-struct)
    var pdecl_tid = dm.arenas.types.intern(
        TypeKind.param_decl_type(DeclId(900))
    )
    var pidx_tid = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var tproj_tid = dm.arenas.types.intern(
        TypeKind.type_projection(pdecl_tid, DeclId(901), ParamExprId.INVALID)
    )
    var mdef_tid = dm.arenas.types.intern(
        TypeKind.mlir_deferred_type(dm.arenas.interner.intern("!kgen.deferred"))
    )
    var sym_tids: List[TypeId] = [pdecl_tid, pidx_tid, tproj_tid, mdef_tid]
    for si in range(len(sym_tids)):
        var sr = eval_reflect_query(
            ReflectOpKind.struct_field_names,
            dm.arenas.param_exprs.make_type(sym_tids[si]),
            0,
            str_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        )
        assert_equal(sr.kind, EvalOutcomeKind.symbolic)
    assert_equal(dm_diag.committed_error_count(), 0)

    # 2. fn_is_c_abi & fn_is_raising unwrap generator_type (direct & via fn_literal)
    var c_raise_meta = FnMetadata(
        True,
        str_tid,
        False,
        False,
        False,
        True,
        False,
        False,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
    )
    var body_fn_tid = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            idx_tid,
            dm.arenas.types.intern_fn_metadata(c_raise_meta),
        )
    )
    var gen_tid = dm.arenas.types.intern(
        TypeKind.generator_type(SliceSpan.EMPTY, body_fn_tid, SliceSpan.EMPTY)
    )
    var gen_pe = dm.arenas.param_exprs.make_type(gen_tid)
    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_is_c_abi,
            gen_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_is_raising,
            gen_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )

    var gen_fn_decl = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.fn_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            dm.arenas.interner.intern("gen_fn"),
            DeclId.INVALID,
            mod_id,
            ScopeId.INVALID,
            span,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    _ = dm.arenas.decls.set_signature(
        gen_fn_decl,
        DeclSignature(
            gen_fn_decl,
            gen_tid,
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
    var fn_lit_gen_tid = dm.arenas.types.intern(
        TypeKind.fn_literal(gen_fn_decl, SliceSpan.EMPTY)
    )
    var fn_lit_pe = dm.arenas.param_exprs.make_type(fn_lit_gen_tid)
    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_is_c_abi,
            fn_lit_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )
    assert_true(
        eval_reflect_query(
            ReflectOpKind.fn_is_raising,
            fn_lit_pe,
            0,
            bool_tid,
            ctx,
            dm,
            dm_diag,
            inliner,
            target_desc,
            span,
        ).value
        == PValue.bool_val(True)
    )

    # 3. Unmaterialized struct field annotation reflection auto-materializes body
    var sname = dm.arenas.interner.intern("UnmatPair")
    var hits = dm.arenas.scopes.lookup_local(mscope, sname)
    assert_equal(len(hits), 1)
    var sdecl = hits[0]
    _ = dm.resolve_decl_signature(dm_diag, sdecl, span)
    assert_false(
        dm.arenas.decls.get_entry(sdecl).resolvedness.at_least(
            DeclResolvedness.body
        )
    )
    var s_tid = dm.arenas.types.intern(
        TypeKind.struct_type(sdecl, SliceSpan.EMPTY)
    )
    var s_pe = dm.arenas.param_exprs.make_type(s_tid)
    var ann_res = eval_reflect_query(
        ReflectOpKind.num_annotations,
        s_pe,
        0,
        idx_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(ann_res.kind, EvalOutcomeKind.folded)
    assert_true(ann_res.value == PValue.int_val(0, idx_tid))
    assert_true(
        dm.arenas.decls.get_entry(sdecl).resolvedness.at_least(
            DeclResolvedness.body
        )
    )

    # 4. resolve_reflect_extra decoding for packed tags 79/80/81
    var e79_struct = resolve_reflect_extra(
        ReflectOpKind.num_annotations, 0xFFFF_FFFF, ctx
    )
    assert_equal(e79_struct.field_index, UInt32(0xFFFF_FFFF))
    var e79_field = resolve_reflect_extra(ReflectOpKind.num_annotations, 1, ctx)
    assert_equal(e79_field.field_index, UInt32(1))
    var e80_struct = resolve_reflect_extra(
        ReflectOpKind.annotation_value, 2, ctx
    )
    assert_equal(e80_struct.field_index, UInt32(0xFFFF_FFFF))
    assert_equal(e80_struct.annotation_index, UInt32(2))
    var e81_field = resolve_reflect_extra(
        ReflectOpKind.annotation_type,
        UInt32(0x4000_0000) | (UInt32(1) << 16) | UInt32(2),
        ctx,
    )
    assert_equal(e81_field.field_index, UInt32(1))
    assert_equal(e81_field.annotation_index, UInt32(2))


def test_reflect_unwraps_bound_param_decl_type() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    var target_desc = TargetDescriptor.macos_arm64()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var src = (
        "struct Pair:\n"
        "    var a: __mlir_type.index\n"
        "    var b: __mlir_type.i1\n"
    )
    var fid = dm.files.register_file(
        "bound_reflect.mojo", src, mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        dm_diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("bound_refl_mod"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var span = FileSpan(fid, 1, 1)
    var str_tid = dm.arenas.types.string_type()

    var pair_sym = dm.arenas.interner.intern("Pair")
    var pair_decl = dm.arenas.scopes.lookup_local(mscope, pair_sym)[0]
    var pair_tid = dm.arenas.types.intern(
        TypeKind.struct_type(pair_decl, SliceSpan.EMPTY)
    )

    var pd = DeclId(950)
    var pdecl_tid = dm.arenas.types.intern(TypeKind.param_decl_type(pd))
    var pdecl_pe = dm.arenas.param_exprs.make_type(pdecl_tid)

    # Unbound param_decl_type stays symbolic
    var sym_res = eval_reflect_query(
        ReflectOpKind.struct_field_types,
        pdecl_pe,
        0,
        dm.arenas.types.type_type(),
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(sym_res.kind, EvalOutcomeKind.symbolic)

    # Bound param_decl_type(pd) -> Pair evaluates concretely
    var fdepth = ctx.push_frame()
    ctx.bind_decl(pd, PValue.type_val(pair_tid))
    var ftypes_res = eval_reflect_query(
        ReflectOpKind.struct_field_types,
        pdecl_pe,
        0,
        dm.arenas.types.type_type(),
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(ftypes_res.kind, EvalOutcomeKind.folded)
    if case .param_list_val(_, espan) = ftypes_res.value:
        assert_equal(espan.count, UInt32(2))
        var felems = dm.arenas.param_exprs._snapshot_args(espan)
        var ok0 = False
        var ok1 = False
        if case .value(pv0) = dm.arenas.param_exprs.nodes[Int(felems[0].raw)]:
            if case .type_val(t0) = pv0:
                if case .mlir_index_type() = dm.arenas.types.get(
                    dm.arenas.types.resolve_canonical(t0)
                ).kind:
                    ok0 = True
        if case .value(pv1) = dm.arenas.param_exprs.nodes[Int(felems[1].raw)]:
            if case .type_val(t1) = pv1:
                if case .mlir_int_type(w1, s1) = dm.arenas.types.get(
                    dm.arenas.types.resolve_canonical(t1)
                ).kind:
                    if w1 == 1 and not s1:
                        ok1 = True
        assert_true(ok0)
        assert_true(ok1)
    else:
        assert_true(False)

    var fnames_res = eval_reflect_query(
        ReflectOpKind.struct_field_names,
        pdecl_pe,
        0,
        str_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(fnames_res.kind, EvalOutcomeKind.folded)
    if case .param_list_val(_, nspan) = fnames_res.value:
        assert_equal(nspan.count, UInt32(2))
    else:
        assert_true(False)
    ctx.pop_frame(fdepth)
    assert_equal(dm_diag.committed_error_count(), 0)


def test_reflect_box_self_t_field_types_substitution() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    var target_desc = TargetDescriptor.macos_arm64()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var src = (
        "struct MyInt:\n"
        "    var v: __mlir_type.index\n"
        "struct MyStr:\n"
        "    var s: __mlir_type.i1\n"
        "struct Box[T: AnyType]:\n"
        "    var val: Self.T\n"
    )
    var fid = dm.files.register_file(
        "box_self_t.mojo", src, mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        dm_diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("box_self_t_mod"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var span = FileSpan(fid, 1, 1)

    var myint_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("MyInt")
    )[0]
    var mystr_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("MyStr")
    )[0]
    var box_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Box")
    )[0]
    var myint_tid = dm.arenas.types.intern(
        TypeKind.struct_type(myint_decl, SliceSpan.EMPTY)
    )
    var mystr_tid = dm.arenas.types.intern(
        TypeKind.struct_type(mystr_decl, SliceSpan.EMPTY)
    )
    var box_args: List[ParamExprId] = [
        dm.arenas.param_exprs.make_type(myint_tid)
    ]
    var box_int_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            box_decl, dm.arenas.types.intern_param_slice(ImmSpan(box_args))
        )
    )
    var box_int_pe = dm.arenas.param_exprs.make_type(box_int_tid)

    var ft_res = eval_reflect_query(
        ReflectOpKind.struct_field_types,
        box_int_pe,
        0,
        dm.arenas.types.type_type(),
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(ft_res.kind, EvalOutcomeKind.folded)
    if case .param_list_val(_, espan) = ft_res.value:
        assert_equal(espan.count, UInt32(1))
        var elems = dm.arenas.param_exprs._snapshot_args(espan)
        var ft0_node = dm.arenas.param_exprs.nodes[Int(elems[0].raw)]
        if case .value(pv0) = ft0_node:
            if case .type_val(ft0_tid) = pv0:
                assert_equal(
                    dm.arenas.types.resolve_canonical(ft0_tid),
                    dm.arenas.types.resolve_canonical(myint_tid),
                )
                assert_true(
                    dm.arenas.types.resolve_canonical(ft0_tid)
                    != dm.arenas.types.resolve_canonical(mystr_tid)
                )
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)
    assert_equal(dm_diag.committed_error_count(), 0)


def test_m3b_r6_sizeof_and_field_offset_with_self_t_and_mlir_types() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    var target_desc = TargetDescriptor.macos_arm64()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var src = (
        "struct Box[T: AnyType]:\n"
        "    var a: __mlir_type.i64\n"
        "    var val: Self.T\n"
        "struct Inner[U: AnyType]:\n"
        "    var x: Self.U\n"
        "struct Outer[T: AnyType]:\n"
        "    var a: __mlir_type.i8\n"
        "    var b: Inner[Self.T]\n"
    )
    var fid = dm.files.register_file(
        "r6_sizeof_self_t.mojo", src, mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        dm_diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("r6_sizeof_self_t_mod"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var span = FileSpan(fid, 1, 1)
    var idx_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var i64_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(64, False))

    var box_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Box")
    )[0]
    var outer_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Outer")
    )[0]

    var i64_arg: List[ParamExprId] = [dm.arenas.param_exprs.make_type(i64_tid)]
    var box_i64_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            box_decl, dm.arenas.types.intern_param_slice(ImmSpan(i64_arg))
        )
    )
    var box_i64_pe = dm.arenas.param_exprs.make_type(box_i64_tid)

    var sa_box = sizeof_alignof_type(box_i64_tid, target_desc, dm, dm_diag)
    assert_true(Bool(sa_box))
    assert_equal(sa_box.value()[0], UInt64(16))
    assert_equal(sa_box.value()[1], UInt64(8))

    var off_val_extra = register_reflect_extra(
        ctx,
        ReflectQueryExtra(
            dm.arenas.interner.intern("val"),
            0,
            ParamExprId.INVALID,
            False,
        ),
    )
    var off_name_res = eval_reflect_query(
        ReflectOpKind.struct_field_offset_by_name,
        box_i64_pe,
        off_val_extra,
        idx_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(off_name_res.kind, EvalOutcomeKind.folded)
    assert_true(off_name_res.value == PValue.int_val(8, idx_tid))

    var off_idx_res = eval_reflect_query(
        ReflectOpKind.struct_field_offset_by_index,
        box_i64_pe,
        1,
        idx_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(off_idx_res.kind, EvalOutcomeKind.folded)
    assert_true(off_idx_res.value == PValue.int_val(8, idx_tid))

    var outer_i64_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            outer_decl, dm.arenas.types.intern_param_slice(ImmSpan(i64_arg))
        )
    )
    var outer_i64_pe = dm.arenas.param_exprs.make_type(outer_i64_tid)
    var sa_outer = sizeof_alignof_type(outer_i64_tid, target_desc, dm, dm_diag)
    assert_true(Bool(sa_outer))
    assert_equal(sa_outer.value()[0], UInt64(16))
    assert_equal(sa_outer.value()[1], UInt64(8))

    var off_b_extra = register_reflect_extra(
        ctx,
        ReflectQueryExtra(
            dm.arenas.interner.intern("b"),
            0,
            ParamExprId.INVALID,
            False,
        ),
    )
    var off_b_res = eval_reflect_query(
        ReflectOpKind.struct_field_offset_by_name,
        outer_i64_pe,
        off_b_extra,
        idx_tid,
        ctx,
        dm,
        dm_diag,
        inliner,
        target_desc,
        span,
    )
    assert_equal(off_b_res.kind, EvalOutcomeKind.folded)
    assert_true(off_b_res.value == PValue.int_val(8, idx_tid))

    # Bound Self.T (param_decl_type) directly in sizeof_alignof_type_with_ctx
    var pd = DeclId(951)
    var pd_tid = dm.arenas.types.intern(TypeKind.param_decl_type(pd))
    assert_false(
        Bool(
            sizeof_alignof_type_with_ctx(
                pd_tid, target_desc, dm, dm_diag, ctx, inliner
            )
        )
    )
    var fdepth = ctx.push_frame()
    ctx.bind_decl(pd, PValue.type_val(i64_tid))
    var sa_pd = sizeof_alignof_type_with_ctx(
        pd_tid, target_desc, dm, dm_diag, ctx, inliner
    )
    assert_true(Bool(sa_pd))
    assert_equal(sa_pd.value()[0], UInt64(8))
    assert_equal(sa_pd.value()[1], UInt64(8))
    ctx.pop_frame(fdepth)
    assert_equal(dm_diag.committed_error_count(), 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_variadics", filter)
    runner.run(
        "test_all_12_type_and_param_list_combinators",
        test_all_12_type_and_param_list_combinators,
    )
    runner.run(
        "test_variadic_pack_moco_5418_and_runtime_index_diag",
        test_variadic_pack_moco_5418_and_runtime_index_diag,
    )
    runner.run(
        "test_all_18_reflect_ops_and_annotations_no_unknown",
        test_all_18_reflect_ops_and_annotations_no_unknown,
    )
    runner.run(
        "test_all_9_deferred_finding_1_rev_probes",
        test_all_9_deferred_finding_1_rev_probes,
    )
    runner.run(
        "test_reflect_symbolic_types_generator_fn_and_unmaterialized_annotations",
        test_reflect_symbolic_types_generator_fn_and_unmaterialized_annotations,
    )
    runner.run(
        "test_reflect_unwraps_bound_param_decl_type",
        test_reflect_unwraps_bound_param_decl_type,
    )
    runner.run(
        "test_reflect_box_self_t_field_types_substitution",
        test_reflect_box_self_t_field_types_substitution,
    )
    runner.run(
        "test_m3b_r6_sizeof_and_field_offset_with_self_t_and_mlir_types",
        test_m3b_r6_sizeof_and_field_offset_with_self_t_and_mlir_types,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
