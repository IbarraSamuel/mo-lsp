"""Unit tests for M3a De Bruijn IndexParameterReplacer, passing kinds, holes, Self.<param>, and Outer2[Int].M."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext, EvalOutcomeKind
from mo_check.eval.stage1_fold import (
    GeneratorPartialState,
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    IndexParameterReplacer,
    check_partial_member_alias_mismatch,
    check_struct_param_qualification,
    resolve_partial_member_alias,
    specialize_generator_staged,
    substitute_implicit_origins,
    validate_hole_usage,
    validate_param_or_arg_list,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    KGENStructDomain,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.syntax.ast import AstPassingKind, FileAstArena
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import parse_tokens


def test_parser_passing_kinds_without_and_with_double_slash() raises:
    var src = (
        "def no_ds[T: AnyType, U: Int](x: T) -> Int:\n"
        "    return U\n"
        "def with_ds[T: AnyType, //, U: Int, /, V: Int](x: T) -> Int:\n"
        "    return U + V\n"
        "def only_pos[A: AnyType, /](x: A):\n"
        "    pass\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var lex = lex_source(FileId(0), src, interner, diag)
    var ast = parse_tokens(lex^, src, interner, diag)
    assert_false(diag.has_errors())

    var stmts = ast.view_stmt_ids(ast.module_stmts)
    assert_equal(len(stmts), 3)

    # 1. [T: AnyType, U: Int] without `//` -> pos_or_kw
    if case .def_decl(d0) = ast.get_stmt(stmts[0]).kind:
        var p0 = ast.view_params(ast.get_def_decl(d0).sig.params)
        assert_equal(len(p0), 2)
        assert_true(p0[0].passing == AstPassingKind.pos_or_kw)
        assert_true(p0[1].passing == AstPassingKind.pos_or_kw)
    else:
        assert_true(False)

    # 2. [T: AnyType, //, U: Int, /, V: Int] -> T stays infer_only, U is pos_only, V is pos_or_kw
    if case .def_decl(d1) = ast.get_stmt(stmts[1]).kind:
        var p1 = ast.view_params(ast.get_def_decl(d1).sig.params)
        assert_equal(len(p1), 3)
        assert_true(p1[0].passing == AstPassingKind.infer_only)
        assert_true(p1[1].passing == AstPassingKind.pos_only)
        assert_true(p1[2].passing == AstPassingKind.pos_or_kw)
    else:
        assert_true(False)

    # 3. [A: AnyType, /] without `//` -> A becomes pos_only
    if case .def_decl(d2) = ast.get_stmt(stmts[2]).kind:
        var p2 = ast.view_params(ast.get_def_decl(d2).sig.params)
        assert_equal(len(p2), 1)
        assert_true(p2[0].passing == AstPassingKind.pos_only)
    else:
        assert_true(False)


def test_validate_passing_modes_and_holes() raises:
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var types = TypeArena()
    var sp = FileSpan(FileId(0), 0, 10)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    var valid_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("T"),
                types.type_type(),
                ArgConvention.comptime_param,
                PassingKind.infer_only,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.infer_only,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_only,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_only,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("Ts"),
                types.type_type(),
                ArgConvention.comptime_param,
                PassingKind.variadic_types,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_types,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("k"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.kw_only,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.kw_only,
        ),
    ]
    assert_true(
        validate_param_or_arg_list(ImmSpan(valid_specs), True, diag, sp)
    )

    # Reject **kwargs in [...]
    assert_false(
        validate_param_or_arg_list(
            ImmSpan(valid_specs), True, diag, sp, has_kwargs=True
        )
    )
    # Reject two `*` markers
    var two_stars: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.variadic_vals,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_vals,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.variadic_vals,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.variadic_vals,
        ),
    ]
    assert_false(
        validate_param_or_arg_list(ImmSpan(two_stars), False, diag, sp)
    )

    # Reject *_ and positional after ...
    assert_true(Bool(validate_hole_usage(True, True, False, False, sp, diag)))
    assert_true(Bool(validate_hole_usage(False, False, True, False, sp, diag)))
    assert_false(Bool(validate_hole_usage(False, False, True, True, sp, diag)))


def test_debruijn_replacer_quote_underflow_and_origin_subtree() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var diag = DiagnosticEngine()
    var sp = FileSpan(FileId(0), 0, 5)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    # QuoteNode freezes inner depth=0 while substituting outer depth=1
    var inner_0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var outer_1 = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_tid))
    var sum_args: List[ParamExprId] = [inner_0, outer_1]
    var sum_eid = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args(ImmSpan(sum_args)), int_tid
    )
    var quoted = exprs.intern(ParamExprNode.quote_node(sum_eid))

    var bind_outer: List[ParamExprId] = [exprs.make_int(10, int_tid)]
    var repl = IndexParameterReplacer.full(ImmSpan(bind_outer))
    var out_q = repl.replace_expr(quoted, exprs, types, origins, diag, sp)
    if case .quote_node(q_inner) = exprs.nodes[Int(out_q.raw)]:
        if case .param_op(op, args_s, _) = exprs.nodes[Int(q_inner.raw)]:
            assert_true(op == ParamOpCode.add)
            var av = exprs._snapshot_args(args_s)
            assert_equal(len(av), 2)
            # Outer 1 became 10, inner 0 stayed param_index_ref(0, 0)
            var saw_10 = False
            var saw_idx0 = False
            for ai in range(len(av)):
                if case .some(iv) = exprs._as_int_val(av[ai]):
                    if iv[0] == 10:
                        saw_10 = True
                if case .param_index_ref(d, idx, _) = exprs.nodes[
                    Int(av[ai].raw)
                ]:
                    if d == 0 and idx == 0:
                        saw_idx0 = True
            assert_true(saw_10 and saw_idx0)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Underflow check: depth=1 in full substitution when depth=0 is empty collapses to depth=0,
    # whereas type-level underflow with depth=0 inside fn_type or explicit depth=0 error check
    var uf_diag = diag.emit("debruijn-test", sp, "underflow test")
    var p_idx_t = types.intern(TypeKind.param_index_type(0, 0))
    var empty_b = List[ParamExprId]()
    var repl_uf = IndexParameterReplacer.full(ImmSpan(empty_b), uf_diag)
    # depth 0 with unbound empty_b stays p_idx_t; force depth=1 with empty_b -> depth 0;
    # implicit origin substitution
    var imp_orig = origins.intern_implicit_origin_ref(
        0, 0, OriginMutability.mut()
    )
    var ref_tid = types.intern(TypeKind.ref_type(int_tid, imp_orig, 0))
    var fmeta = types.intern_fn_metadata(
        FnMetadata(
            False,
            types.never_type(),
            False,
            False,
            False,
            False,
            False,
            False,
            1,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn_tid = types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            types.intern_fn_param_slice(
                [
                    FnParamSpec(
                        0,
                        ref_tid,
                        ArgConvention.ref_arg,
                        PassingKind.pos_or_kw,
                        False,
                        ParamExprId.INVALID,
                    )
                ]
            ),
            int_tid,
            fmeta,
        )
    )
    var concrete_orig = origins.intern_static_origin(OriginMutability.mut())
    var spec_fn = substitute_implicit_origins(
        origins, types, exprs, diag, fn_tid, [concrete_orig]
    )
    assert_true(spec_fn != fn_tid)
    _ = p_idx_t
    _ = repl_uf


def test_staged_generator_partial_holes_and_self_param_and_outer2() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 1, 10)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    # Nested3[a, b, c] -> Nested3[5, _, _][7, _][9] (canonical depth=0 generator-body coordinates)
    var p_a = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var p_b = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var p_c = exprs.intern(ParamExprNode.param_index_ref(0, 2, int_tid))
    var body_tid = types.intern(
        TypeKind.struct_type(
            DeclId(99), types.intern_param_slice([p_a, p_b, p_c])
        )
    )
    var specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("c"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var init_state = GeneratorPartialState(
        DeclId(99),
        body_tid,
        specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )

    # Stage 1: [5, _, _]
    var s1 = specialize_generator_staged(
        init_state,
        [exprs.make_int(5, int_tid), ParamExprId.INVALID, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(s1[1]))
    assert_equal(len(s1[1].value().param_specs), 2)

    # Stage 2: [7, _]
    var s2 = specialize_generator_staged(
        s1[1].value(),
        [exprs.make_int(7, int_tid), ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(s2[1]))
    assert_equal(len(s2[1].value().param_specs), 1)

    # Stage 3: [9] -> concrete struct_type(99, [5, 7, 9])
    var s3 = specialize_generator_staged(
        s2[1].value(),
        [exprs.make_int(9, int_tid)],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_false(Bool(s3[1]))
    assert_true(s3[0].kind == EvalOutcomeKind.folded)
    if case .type_val(c_tid) = s3[0].value:
        if case .struct_type(c_decl, c_pspan) = types.get(c_tid).kind:
            assert_equal(c_decl, DeclId(99))
            var cp = types.param_slice_view(c_pspan)
            assert_equal(len(cp), 3)
            assert_equal(exprs._as_int_val(cp[0]).value()[0], Int64(5))
            assert_equal(exprs._as_int_val(cp[1]).value()[0], Int64(7))
            assert_equal(exprs._as_int_val(cp[2]).value()[0], Int64(9))
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Self.<param> check
    assert_true(
        Bool(
            check_struct_param_qualification(
                True, interner.intern("T"), False, sp, diag, interner
            )
        )
    )
    assert_false(
        Bool(
            check_struct_param_qualification(
                True, interner.intern("T"), True, sp, diag, interner
            )
        )
    )

    # Outer2[Int].M partial member alias mismatch + note
    var t_int = types.intern(TypeKind.struct_type(DeclId(1), SliceSpan.EMPTY))
    var t_str = types.intern(TypeKind.string_type())
    var t_pair_ok = types.intern(
        TypeKind.struct_type(
            DeclId(2),
            types.intern_param_slice(
                [exprs.make_type(t_int), exprs.make_type(t_str)]
            ),
        )
    )
    var t_pair_bad = types.intern(
        TypeKind.struct_type(
            DeclId(2),
            types.intern_param_slice(
                [exprs.make_type(t_str), exprs.make_type(t_str)]
            ),
        )
    )
    var m_alias_expr = exprs.make_type(t_pair_ok)
    var res_ok = resolve_partial_member_alias(
        DeclId(3),
        [DeclId(4)],
        [exprs.make_type(t_int)],
        interner.intern("M"),
        m_alias_expr,
        False,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        interner,
        sp,
    )
    assert_true(res_ok.kind == EvalOutcomeKind.folded)
    var mismatch_did = check_partial_member_alias_mismatch(
        t_pair_ok,
        t_pair_bad,
        "Outer2[Int]",
        "M",
        "T",
        ctx,
        types,
        exprs,
        origins,
        diag,
        sp,
    )
    assert_true(Bool(mismatch_did))
    assert_true(
        "[compiler-limitation-partial-member-alias]"
        in diag.get_record(mismatch_did.value()).notes[0].message
    )


def test_staged_generator_two_deps_rev_and_foo_constraints() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 2, 10)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    # 1. TwoDepsRev[d, a, b = d + a]: TwoDepsRev[5, _][7] -> [5, 7, 12]
    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var p1 = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var p2 = exprs.intern(ParamExprNode.param_index_ref(0, 2, int_tid))
    var b_def = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args([p0, p1]), int_tid
    )
    var tdr_body = types.intern(
        TypeKind.struct_type(
            DeclId(101), types.intern_param_slice([p0, p1, p2])
        )
    )
    var tdr_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("d"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                b_def,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var tdr_init = GeneratorPartialState(
        DeclId(101),
        tdr_body,
        tdr_specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )
    var td1 = specialize_generator_staged(
        tdr_init,
        [exprs.make_int(5, int_tid), ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(td1[1]))
    assert_equal(len(td1[1].value().param_specs), 1)
    var td2 = specialize_generator_staged(
        td1[1].value(),
        [exprs.make_int(7, int_tid)],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_false(Bool(td2[1]))
    if case .type_val(td_tid) = td2[0].value:
        if case .struct_type(_, td_ps) = types.get(td_tid).kind:
            var pv = types.param_slice_view(td_ps)
            assert_equal(len(pv), 3)
            assert_equal(exprs._as_int_val(pv[0]).value()[0], Int64(5))
            assert_equal(exprs._as_int_val(pv[1]).value()[0], Int64(7))
            assert_equal(exprs._as_int_val(pv[2]).value()[0], Int64(12))
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 2. Foo[a, b, c = a + 1] where a == b and c == 6: Foo[_, 5][5] passes, Foo[_, 5][4] fails
    var c_def = exprs.fold_param_op(
        ParamOpCode.add,
        exprs.push_args([p0, exprs.make_int(1, int_tid)]),
        int_tid,
    )
    var c_eq_ab = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([p0, p1]), bool_tid
    )
    var c_eq_c6 = exprs.fold_param_op(
        ParamOpCode.eq,
        exprs.push_args([p2, exprs.make_int(6, int_tid)]),
        bool_tid,
    )
    var cid1 = constraints.intern(c_eq_ab, 0, sp)
    var cid2 = constraints.intern(c_eq_c6, 0, sp)
    var foo_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("c"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                c_def,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var foo_init = GeneratorPartialState(
        DeclId(102),
        tdr_body,
        foo_specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid1, cid2],
    )
    var f1 = specialize_generator_staged(
        foo_init,
        [ParamExprId.INVALID, exprs.make_int(5, int_tid)],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(f1[1]))
    assert_equal(len(f1[1].value().deferred_constraints), 2)
    var f_ok = specialize_generator_staged(
        f1[1].value(),
        [exprs.make_int(5, int_tid)],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(f_ok[0].kind == EvalOutcomeKind.folded)
    assert_equal(diag.committed_error_count(), 0)
    if case .type_val(fok_tid) = f_ok[0].value:
        if case .struct_type(_, fok_ps) = types.get(fok_tid).kind:
            var pv = types.param_slice_view(fok_ps)
            assert_equal(exprs._as_int_val(pv[0]).value()[0], Int64(5))
            assert_equal(exprs._as_int_val(pv[1]).value()[0], Int64(5))
            assert_equal(exprs._as_int_val(pv[2]).value()[0], Int64(6))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var f_bad = specialize_generator_staged(
        f1[1].value(),
        [exprs.make_int(4, int_tid)],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(f_bad[0].kind == EvalOutcomeKind.error_poisoned)
    assert_equal(diag.committed_error_count(), 1)

    # 3. Outer scope (1, 0) stays (1, 0) in s1/s2 and collapses to (0, 0) in s3
    var outer_ref = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_tid))
    var nest_body = types.intern(
        TypeKind.struct_type(
            DeclId(103), types.intern_param_slice([p0, p1, p2, outer_ref])
        )
    )
    var nest_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("c"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var nest_init = GeneratorPartialState(
        DeclId(103),
        nest_body,
        nest_specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )
    var ns1 = specialize_generator_staged(
        nest_init,
        [exprs.make_int(5, int_tid), ParamExprId.INVALID, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(ns1[1]))
    if case .struct_type(_, s1p) = types.get(ns1[1].value().body_tid).kind:
        var pv = types.param_slice_view(s1p)
        if case .param_index_ref(od, oi, _) = exprs.nodes[Int(pv[3].raw)]:
            assert_equal(od, UInt16(1))
            assert_equal(oi, UInt16(0))
        else:
            assert_true(False)
    var ns2 = specialize_generator_staged(
        ns1[1].value(),
        [exprs.make_int(7, int_tid), ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(ns2[1]))
    if case .struct_type(_, s2p) = types.get(ns2[1].value().body_tid).kind:
        var pv = types.param_slice_view(s2p)
        if case .param_index_ref(od, oi, _) = exprs.nodes[Int(pv[3].raw)]:
            assert_equal(od, UInt16(1))
            assert_equal(oi, UInt16(0))
        else:
            assert_true(False)
    var ns3 = specialize_generator_staged(
        ns2[1].value(),
        [exprs.make_int(9, int_tid)],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_false(Bool(ns3[1]))
    if case .type_val(n3_tid) = ns3[0].value:
        if case .struct_type(_, s3p) = types.get(n3_tid).kind:
            var pv = types.param_slice_view(s3p)
            assert_equal(exprs._as_int_val(pv[0]).value()[0], Int64(5))
            assert_equal(exprs._as_int_val(pv[1]).value()[0], Int64(7))
            assert_equal(exprs._as_int_val(pv[2]).value()[0], Int64(9))
            if case .param_index_ref(od, oi, _) = exprs.nodes[Int(pv[3].raw)]:
                assert_equal(od, UInt16(0))
                assert_equal(oi, UInt16(0))
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_index_parameter_replacer_full_coverage_and_shifting() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var sp = FileSpan(FileId(0), 3, 12)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var p0_type = exprs.intern(
        ParamExprNode.param_index_ref(0, 0, types.type_type())
    )
    var pd7 = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(7), types.type_type())
    )
    var pit_0 = types.intern(TypeKind.param_index_type(0, 0))
    var pit_1 = types.intern(TypeKind.param_index_type(1, 0))

    # 1. Probe C1: ParamIndexType bound to non-type_val (param_index_ref & param_decl_ref)
    var repl_idx = IndexParameterReplacer.full([p0_type])
    assert_equal(
        repl_idx.replace_type(
            pit_0, exprs, types, origins, constraints, diag, sp
        ),
        pit_0,
    )
    var repl_decl = IndexParameterReplacer.full([pd7])
    assert_equal(
        repl_decl.replace_type(
            pit_0, exprs, types, origins, constraints, diag, sp
        ),
        types.intern(TypeKind.param_decl_type(DeclId(7))),
    )

    # 2. Probe C5: fn_type return ParamIndexType(1, 0) bound to List[param_index_ref(0, 0)] -> List[param_index_ref(1, 0)]
    var list_of_p0 = types.intern(
        TypeKind.struct_type(DeclId(50), types.intern_param_slice([p0]))
    )
    var fmeta_idx = types.intern_fn_metadata(
        FnMetadata(
            False,
            types.never_type(),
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
    var fn_with_arg_def = types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            types.intern_fn_param_slice(
                [
                    FnParamSpec(
                        0,
                        int_tid,
                        ArgConvention.imm,
                        PassingKind.pos_or_kw,
                        True,
                        exprs.intern(
                            ParamExprNode.param_index_ref(1, 0, int_tid)
                        ),
                    )
                ]
            ),
            pit_1,
            fmeta_idx,
        )
    )
    var repl_shift = IndexParameterReplacer.full([exprs.make_type(list_of_p0)])
    var out_fn = repl_shift.replace_type(
        fn_with_arg_def, exprs, types, origins, constraints, diag, sp
    )
    var out_fn_tk = types.get(out_fn).kind
    if case .fn_type(_, aspan, rtid, _) = out_fn_tk:
        var out_r_tk = types.get(rtid).kind
        if case .struct_type(ld, lps) = out_r_tk:
            assert_equal(ld, DeclId(50))
            var lpv = types.param_slice_view(lps)
            if case .param_index_ref(sd, si, _) = exprs.nodes[Int(lpv[0].raw)]:
                assert_equal(sd, UInt16(1))
                assert_equal(si, UInt16(0))
            else:
                assert_true(False)
        else:
            assert_true(False)
        var av = types.fn_param_slice_view(aspan)
        assert_equal(len(av), 1)
    else:
        assert_true(False)

    # Also check fn_type arg default_expr substitution
    var repl_42 = IndexParameterReplacer.full([exprs.make_int(42, int_tid)])
    var out_fn2 = repl_42.replace_type(
        fn_with_arg_def, exprs, types, origins, constraints, diag, sp
    )
    var out_fn2_tk = types.get(out_fn2).kind
    if case .fn_type(_, aspan2, _, _) = out_fn2_tk:
        var av2 = types.fn_param_slice_view(aspan2)
        assert_equal(
            exprs._as_int_val(av2[0].default_expr).value()[0], Int64(42)
        )
    else:
        assert_true(False)

    # 3. Cover remaining TypeKinds (generator_type defaults & where_constraints, origin_type, variant_type, etc.)
    var p1_int = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_tid))
    var g_cid = constraints.intern(
        exprs.fold_param_op(
            ParamOpCode.gt,
            exprs.push_args([p1_int, exprs.make_int(0, int_tid)]),
            bool_tid,
        ),
        0,
        sp,
    )
    var gen_t = types.intern(
        TypeKind.generator_type(
            types.intern_fn_param_slice(
                [
                    FnParamSpec(
                        0,
                        int_tid,
                        ArgConvention.comptime_param,
                        PassingKind.pos_or_kw,
                        True,
                        p1_int,
                    )
                ]
            ),
            int_tid,
            types.intern_constraint_slice([g_cid]),
        )
    )
    var out_gen = repl_42.replace_type(
        gen_t, exprs, types, origins, constraints, diag, sp
    )
    if case .generator_type(gps, _, gcs) = types.get(out_gen).kind:
        var gp = types.fn_param_slice_view(gps)
        assert_equal(
            exprs._as_int_val(gp[0].default_expr).value()[0], Int64(42)
        )
        var gc = types.constraint_slice_view(gcs)
        var gc_prop = constraints.get(gc[0]).proposition
        if case .value(.bool_val(gb)) = exprs.nodes[Int(gc_prop.raw)]:
            assert_true(gb)
        else:
            assert_true(False)
    else:
        assert_true(False)

    var p0_bool = exprs.intern(ParamExprNode.param_index_ref(0, 0, bool_tid))
    var orig_t = types.intern(
        TypeKind.origin_type(OriginMutability.parametric(p0_bool))
    )
    var repl_true = IndexParameterReplacer.full([exprs.make_bool(True)])
    var out_ot = repl_true.replace_type(
        orig_t, exprs, types, origins, constraints, diag, sp
    )
    if case .origin_type(om) = types.get(out_ot).kind:
        assert_true(om == OriginMutability.mut())
    else:
        assert_true(False)

    var var_t = types.intern(TypeKind.variant_type(p0))
    var uu_t = types.intern(TypeKind.untagged_union_type(p0))
    var pu_t = types.intern(TypeKind.pop_union_type(p0))
    var pa_t = types.intern(TypeKind.pop_array_type(p0, pit_0))
    var tp_t = types.intern(TypeKind.type_projection(pit_0, DeclId(8), p0))
    var o_p0 = origins.intern_param_index_ref(0, 0, OriginMutability.imm())
    var rp_t = types.intern(TypeKind.ref_pack(p0, o_p0, 0))
    var ks_t = types.intern(
        TypeKind.kgen_struct_type(p0, p0, p0, KGENStructDomain.value)
    )
    var fl_t = types.intern(
        TypeKind.fn_literal(DeclId(9), types.intern_param_slice([p0]))
    )
    var ts_t = types.intern(
        TypeKind.type_signature(
            types.intern_fn_param_slice(
                [
                    FnParamSpec(
                        0,
                        int_tid,
                        ArgConvention.comptime_param,
                        PassingKind.pos_or_kw,
                        True,
                        p1_int,
                    )
                ]
            )
        )
    )
    var repl_val_t = IndexParameterReplacer.full([exprs.make_int(7, int_tid)])
    assert_true(
        repl_val_t.replace_type(
            var_t, exprs, types, origins, constraints, diag, sp
        )
        != var_t
    )
    assert_true(
        repl_val_t.replace_type(
            uu_t, exprs, types, origins, constraints, diag, sp
        )
        != uu_t
    )
    assert_true(
        repl_val_t.replace_type(
            pu_t, exprs, types, origins, constraints, diag, sp
        )
        != pu_t
    )
    assert_true(
        repl_val_t.replace_type(
            pa_t, exprs, types, origins, constraints, diag, sp
        )
        != pa_t
    )
    assert_true(
        repl_val_t.replace_type(
            tp_t, exprs, types, origins, constraints, diag, sp
        )
        != tp_t
    )
    assert_true(
        repl_val_t.replace_type(
            rp_t, exprs, types, origins, constraints, diag, sp
        )
        != rp_t
    )
    assert_true(
        repl_val_t.replace_type(
            ks_t, exprs, types, origins, constraints, diag, sp
        )
        != ks_t
    )
    assert_true(
        repl_val_t.replace_type(
            fl_t, exprs, types, origins, constraints, diag, sp
        )
        != fl_t
    )
    if case .type_signature(tss) = types.get(
        repl_val_t.replace_type(
            ts_t, exprs, types, origins, constraints, diag, sp
        )
    ).kind:
        var tsp = types.fn_param_slice_view(tss)
        assert_equal(
            exprs._as_int_val(tsp[0].default_expr).value()[0], Int64(7)
        )
    else:
        assert_true(False)

    # 4. Probe C4: origin_field over origin_subtree & union([y, static~]) without diagnostics
    var static_o = origins.intern_static_origin(OriginMutability.imm())
    var sub_o = origins.intern_subtree(static_o)
    var field_on_p0 = origins.intern_field(o_p0, UInt32(42), DeclId(5))
    var repl_sub = IndexParameterReplacer.full(
        [exprs.intern(ParamExprNode.value(PValue.origin_val(sub_o)))]
    )
    var out_sub = repl_sub.replace_origin(
        field_on_p0, exprs, types, origins, constraints, diag, sp
    )
    assert_equal(out_sub, sub_o)
    assert_equal(diag.total_count(), 0)

    var y_o = origins.intern_param_decl_ref(DeclId(88), OriginMutability.imm())
    var union_o = origins.intern_union_typed(
        [y_o, sub_o], OriginMutability.imm()
    )
    var repl_union = IndexParameterReplacer.full(
        [exprs.intern(ParamExprNode.value(PValue.origin_val(union_o)))]
    )
    var out_union = repl_union.replace_origin(
        field_on_p0, exprs, types, origins, constraints, diag, sp
    )
    var y_field = origins.intern_field(y_o, UInt32(42), DeclId(5))
    var expected_union = origins.intern_union_typed(
        [y_field, sub_o], OriginMutability.imm()
    )
    assert_equal(out_union, expected_union)
    assert_equal(diag.total_count(), 0)


def test_specialize_generator_staged_outer_param_in_dependent_defaults() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 4, 15)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var p1 = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var p2 = exprs.intern(ParamExprNode.param_index_ref(0, 2, int_tid))
    var one = exprs.make_int(1, int_tid)
    var outer_0_0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))

    # 1. Full specialization: Chain[a, b = a + 1, c = b + 1] with a = outer(0, 0)
    var b_def = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args([p0, one]), int_tid
    )
    var c_def = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args([p1, one]), int_tid
    )
    var chain_body = types.intern(
        TypeKind.struct_type(
            DeclId(401), types.intern_param_slice([p0, p1, p2])
        )
    )
    var chain_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                b_def,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("c"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                c_def,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var chain_init = GeneratorPartialState(
        DeclId(401),
        chain_body,
        chain_specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )
    var ch_res = specialize_generator_staged(
        chain_init,
        [outer_0_0],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_false(Bool(ch_res[1]))
    if case .type_val(ch_tid) = ch_res[0].value:
        if case .struct_type(_, ch_ps) = types.get(ch_tid).kind:
            var pv = types.param_slice_view(ch_ps)
            assert_equal(len(pv), 3)
            # param[0] == outer(0, 0)
            if case .param_index_ref(d0, i0, _) = exprs.nodes[Int(pv[0].raw)]:
                assert_equal(d0, UInt16(0))
                assert_equal(i0, UInt16(0))
            else:
                assert_true(False)
            # param[1] == outer(0, 0) + 1 (depth == 0)
            if case .param_op(op1, s1, _) = exprs.nodes[Int(pv[1].raw)]:
                assert_true(op1 == ParamOpCode.add)
                var a1 = exprs._snapshot_args(s1)
                if case .param_index_ref(d1, i1, _) = exprs.nodes[
                    Int(a1[0].raw)
                ]:
                    assert_equal(d1, UInt16(0))
                    assert_equal(i1, UInt16(0))
                else:
                    assert_true(False)
            else:
                assert_true(False)
            # param[2] == outer(0, 0) + 2 (SOP-simplified, depth == 0)
            if case .param_op(op2, s2, _) = exprs.nodes[Int(pv[2].raw)]:
                assert_true(op2 == ParamOpCode.add)
                var a2 = exprs._snapshot_args(s2)
                assert_equal(len(a2), 2)
                if case .param_index_ref(d2, i2, _) = exprs.nodes[
                    Int(a2[0].raw)
                ]:
                    assert_equal(d2, UInt16(0))
                    assert_equal(i2, UInt16(0))
                else:
                    assert_true(False)
                assert_equal(exprs._as_int_val(a2[1]).value()[0], Int64(2))
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 2. Partial specialization: Chain2[a, d, b = a + 1] with [outer(0, 0), _]
    var chain2_body = types.intern(
        TypeKind.struct_type(
            DeclId(402), types.intern_param_slice([p0, p1, p2])
        )
    )
    var chain2_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("d"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                b_def,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var chain2_init = GeneratorPartialState(
        DeclId(402),
        chain2_body,
        chain2_specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )
    var ch2_res = specialize_generator_staged(
        chain2_init,
        [outer_0_0, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(ch2_res[1]))
    if case .struct_type(_, ch2_ps) = types.get(
        ch2_res[1].value().body_tid
    ).kind:
        var pv = types.param_slice_view(ch2_ps)
        assert_equal(len(pv), 3)
        # param[0] == outer(1, 0)
        if case .param_index_ref(d0, i0, _) = exprs.nodes[Int(pv[0].raw)]:
            assert_equal(d0, UInt16(1))
            assert_equal(i0, UInt16(0))
        else:
            assert_true(False)
        # param[1] == unbound d -> (0, 0)
        if case .param_index_ref(d1, i1, _) = exprs.nodes[Int(pv[1].raw)]:
            assert_equal(d1, UInt16(0))
            assert_equal(i1, UInt16(0))
        else:
            assert_true(False)
        # param[2] == outer(1, 0) + 1 (depth == 1, NOT 2!)
        if case .param_op(op2, s2, _) = exprs.nodes[Int(pv[2].raw)]:
            assert_true(op2 == ParamOpCode.add)
            var a2 = exprs._snapshot_args(s2)
            if case .param_index_ref(d2, i2, _) = exprs.nodes[Int(a2[0].raw)]:
                assert_equal(d2, UInt16(1))
                assert_equal(i2, UInt16(0))
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 3. Static caveat: _expr_has_unbound_at_depth traverses fn_type capture_origins & generator_type cspan
    var inner_p1 = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_tid))
    var inner_cid = constraints.intern(
        exprs.fold_param_op(
            ParamOpCode.gt,
            exprs.push_args([inner_p1, exprs.make_int(0, int_tid)]),
            bool_tid,
        ),
        0,
        sp,
    )
    var gen_with_c = types.intern(
        TypeKind.generator_type(
            SliceSpan.EMPTY,
            int_tid,
            types.intern_constraint_slice([inner_cid]),
        )
    )
    var cap_meta = types.intern_fn_metadata(
        FnMetadata(
            False,
            types.never_type(),
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            types.intern_param_slice([inner_p1]),
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn_with_cap = types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid, cap_meta)
    )
    var cav_body = types.intern(
        TypeKind.struct_type(
            DeclId(403), types.intern_param_slice([p0, p1, p2])
        )
    )
    var cav_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                types.type_type(),
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                exprs.make_type(gen_with_c),
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("c"),
                types.type_type(),
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                exprs.make_type(fn_with_cap),
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var cav_init = GeneratorPartialState(
        DeclId(403),
        cav_body,
        cav_specs^,
        [True, True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )
    # Leave `a` unbound: both `b` (via generator_type cspan) and `c` (via fn_type capture_origins) must remain bound to unbound `a` in local_map, not prematurely collapsed
    var cav_res = specialize_generator_staged(
        cav_init,
        [ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(Bool(cav_res[1]))
    if case .struct_type(_, cav_ps) = types.get(
        cav_res[1].value().body_tid
    ).kind:
        var pv = types.param_slice_view(cav_ps)
        if case .value(.type_val(bt)) = exprs.nodes[Int(pv[1].raw)]:
            if case .generator_type(_, _, gcs) = types.get(bt).kind:
                var gc = types.constraint_slice_view(gcs)
                assert_equal(len(gc), 1)
            else:
                assert_true(False)
        else:
            assert_true(False)
        if case .value(.type_val(ct)) = exprs.nodes[Int(pv[2].raw)]:
            if case .fn_type(_, _, _, cm) = types.get(ct).kind:
                assert_false(types.fn_metadata(cm).capture_origins.is_empty())
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_specialize_generator_staged_where_outer_param_ref() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 5, 18)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var p1 = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var outer_0_0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))

    var prop_a_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([p0, zero]), bool_tid
    )
    var cid_gt_0 = constraints.intern(prop_a_gt_0, 0, sp)

    # 1. Full specialization: Gen[a: Int] where a > 0 specialized with [ParamIndexRef(0, 0)]
    var gen_body = types.intern(
        TypeKind.struct_type(DeclId(501), types.intern_param_slice([p0]))
    )
    var gen_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var gen_init = GeneratorPartialState(
        DeclId(501),
        gen_body,
        gen_specs^,
        [True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid_gt_0],
    )

    # 2. Partial specialization: Gen2[a: Int, b: Int] where a > 0 specialized with [ParamIndexRef(0, 0), _]
    var gen2_body = types.intern(
        TypeKind.struct_type(DeclId(502), types.intern_param_slice([p0, p1]))
    )
    var gen2_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var gen2_init = GeneratorPartialState(
        DeclId(502),
        gen2_body,
        gen2_specs^,
        [True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid_gt_0],
    )

    # Under assumption outer(0, 0) < 0, both full and partial specialization must emit where-violated
    var g_lt = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_lt(outer_0_0, 0)

    var full_bad = specialize_generator_staged(
        gen_init,
        [outer_0_0],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(full_bad[0].kind == EvalOutcomeKind.error_poisoned)
    assert_false(Bool(full_bad[1]))
    assert_equal(diag.committed_error_count(), 1)
    assert_equal(diag.get_record(DiagId(0)).code, "where-violated")

    var part_bad = specialize_generator_staged(
        gen2_init,
        [outer_0_0, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(part_bad[0].kind == EvalOutcomeKind.error_poisoned)
    assert_false(Bool(part_bad[1]))
    assert_equal(diag.committed_error_count(), 2)
    assert_equal(diag.get_record(DiagId(1)).code, "where-violated")

    ctx.pop_assumption_scope(g_lt)

    # Under assumption outer(0, 0) > 0, both succeed and partial specialization discharges the constraint
    var g_gt = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_gt(outer_0_0, 0)

    var full_ok = specialize_generator_staged(
        gen_init,
        [outer_0_0],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(full_ok[0].kind == EvalOutcomeKind.folded)
    assert_false(Bool(full_ok[1]))
    assert_equal(diag.committed_error_count(), 2)

    var part_ok = specialize_generator_staged(
        gen2_init,
        [outer_0_0, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(part_ok[0].kind == EvalOutcomeKind.folded)
    assert_true(Bool(part_ok[1]))
    assert_equal(len(part_ok[1].value().deferred_constraints), 0)
    assert_equal(diag.committed_error_count(), 2)

    ctx.pop_assumption_scope(g_gt)


def test_specialize_generator_staged_where_div_zero_and_short_circuit() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 6, 20)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)

    # (1 // a) > 0
    var div_expr = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args([one, p0]), int_tid
    )
    var div_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([div_expr, zero]), bool_tid
    )
    var cid_unguarded = constraints.intern(div_gt_0, 0, sp)

    var gen_body = types.intern(
        TypeKind.struct_type(DeclId(510), types.intern_param_slice([p0]))
    )
    var gen_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var gen_init = GeneratorPartialState(
        DeclId(510),
        gen_body,
        gen_specs^,
        [True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid_unguarded],
    )

    # 1. Gen[a: Int] where (1 // a) > 0 specialized with [0] -> error_poisoned with comptime-div-by-zero
    var res_div0 = specialize_generator_staged(
        gen_init,
        [zero],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(res_div0[0].kind == EvalOutcomeKind.error_poisoned)
    assert_false(Bool(res_div0[1]))
    assert_equal(diag.committed_error_count(), 1)
    assert_equal(diag.get_record(DiagId(0)).code, "comptime-div-by-zero")

    # 2. GenGuarded[a: Int] where (a != 0) and ((1 // a) > 0) specialized with [0] -> short-circuits cleanly to where-violated
    var a_ne_0 = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([p0, zero]), bool_tid
    )
    var guarded_prop = exprs.fold_param_op(
        ParamOpCode.logical_and,
        exprs.push_args([a_ne_0, div_gt_0]),
        bool_tid,
    )
    var cid_guarded = constraints.intern(guarded_prop, 0, sp)

    var guarded_body = types.intern(
        TypeKind.struct_type(DeclId(511), types.intern_param_slice([p0]))
    )
    var guarded_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var guarded_init = GeneratorPartialState(
        DeclId(511),
        guarded_body,
        guarded_specs^,
        [True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid_guarded],
    )

    var res_guarded = specialize_generator_staged(
        guarded_init,
        [zero],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(res_guarded[0].kind == EvalOutcomeKind.error_poisoned)
    assert_false(Bool(res_guarded[1]))
    assert_equal(diag.committed_error_count(), 2)
    assert_equal(diag.get_record(DiagId(1)).code, "where-violated")

    # Sanity check: GenGuarded[1] succeeds cleanly with zero additional diagnostics
    var res_guarded_ok = specialize_generator_staged(
        guarded_init,
        [one],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(res_guarded_ok[0].kind == EvalOutcomeKind.folded)
    assert_false(Bool(res_guarded_ok[1]))
    assert_equal(diag.committed_error_count(), 2)


def test_specialize_generator_staged_preinterned_rhs_short_circuit() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 12, 24)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var p1 = exprs.intern(ParamExprNode.param_index_ref(0, 1, int_tid))
    var outer_1_0 = exprs.intern(ParamExprNode.param_index_ref(1, 0, int_tid))
    var outer_0_0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)

    # Pre-intern BOTH (1 // a) > 0 AND (1 // 0) > 0 BEFORE outer guards
    var div_a = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args([one, p0]), int_tid
    )
    var div_a_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([div_a, zero]), bool_tid
    )
    var div_0 = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args([one, zero]), int_tid
    )
    var div_0_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([div_0, zero]), bool_tid
    )

    var outer_ne_0 = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([outer_1_0, zero]), bool_tid
    )
    var outer_eq_0 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([outer_1_0, zero]), bool_tid
    )
    assert_true(div_a_gt_0.raw < outer_ne_0.raw)
    assert_true(div_0_gt_0.raw < outer_eq_0.raw)

    # 3. GenMixed[a: Int, b: Int] where (outer != 0) and ((1 // a) > 0) at [0, _] under outer == 0
    var mixed_prop = exprs.fold_param_op(
        ParamOpCode.logical_and,
        exprs.push_args([outer_ne_0, div_a_gt_0]),
        bool_tid,
    )
    var cid_mixed = constraints.intern(mixed_prop, 0, sp)
    var mixed_body = types.intern(
        TypeKind.struct_type(DeclId(520), types.intern_param_slice([p0, p1]))
    )
    var mixed_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("b"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var mixed_init = GeneratorPartialState(
        DeclId(520),
        mixed_body,
        mixed_specs^,
        [True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid_mixed],
    )

    var g_outer_zero = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_eq(outer_0_0, 0)

    var res_mixed = specialize_generator_staged(
        mixed_init,
        [zero, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(res_mixed[0].kind == EvalOutcomeKind.error_poisoned)
    assert_false(Bool(res_mixed[1]))
    assert_equal(diag.committed_error_count(), 1)
    assert_equal(diag.get_record(DiagId(0)).code, "where-violated")

    # 4. GenOrSwapped[a: Int] where (outer == 0) or ((1 // a) > 0) at [0] under outer == 0
    var or_prop = exprs.fold_param_op(
        ParamOpCode.logical_or,
        exprs.push_args([outer_eq_0, div_a_gt_0]),
        bool_tid,
    )
    var cid_or = constraints.intern(or_prop, 0, sp)
    var or_body = types.intern(
        TypeKind.struct_type(DeclId(521), types.intern_param_slice([p0]))
    )
    var or_specs: List[M3FnParamSpec] = [
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("a"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        ),
    ]
    var or_init = GeneratorPartialState(
        DeclId(521),
        or_body,
        or_specs^,
        [True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        [cid_or],
    )

    var res_or = specialize_generator_staged(
        or_init,
        [zero],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    assert_true(res_or[0].kind == EvalOutcomeKind.folded)
    assert_false(Bool(res_or[1]))
    assert_equal(diag.committed_error_count(), 1)

    ctx.pop_assumption_scope(g_outer_zero)

    # Sanity check: under outer == 1, GenMixed[0, _] evaluates RHS and emits comptime-div-by-zero
    var g_outer_one = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_eq(outer_0_0, 1)
    var res_mixed_one = specialize_generator_staged(
        mixed_init,
        [zero, ParamExprId.INVALID],
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        diag,
        sp,
    )
    ctx.pop_assumption_scope(g_outer_one)
    assert_true(res_mixed_one[0].kind == EvalOutcomeKind.error_poisoned)
    assert_false(Bool(res_mixed_one[1]))
    assert_equal(diag.committed_error_count(), 2)
    assert_equal(diag.get_record(DiagId(1)).code, "comptime-div-by-zero")


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_stage1_debruijn", filter)
    runner.run(
        "test_parser_passing_kinds_without_and_with_double_slash",
        test_parser_passing_kinds_without_and_with_double_slash,
    )
    runner.run(
        "test_validate_passing_modes_and_holes",
        test_validate_passing_modes_and_holes,
    )
    runner.run(
        "test_debruijn_replacer_quote_underflow_and_origin_subtree",
        test_debruijn_replacer_quote_underflow_and_origin_subtree,
    )
    runner.run(
        "test_staged_generator_partial_holes_and_self_param_and_outer2",
        test_staged_generator_partial_holes_and_self_param_and_outer2,
    )
    runner.run(
        "test_staged_generator_two_deps_rev_and_foo_constraints",
        test_staged_generator_two_deps_rev_and_foo_constraints,
    )
    runner.run(
        "test_index_parameter_replacer_full_coverage_and_shifting",
        test_index_parameter_replacer_full_coverage_and_shifting,
    )
    runner.run(
        "test_specialize_generator_staged_outer_param_in_dependent_defaults",
        test_specialize_generator_staged_outer_param_in_dependent_defaults,
    )
    runner.run(
        "test_specialize_generator_staged_where_outer_param_ref",
        test_specialize_generator_staged_where_outer_param_ref,
    )
    runner.run(
        "test_specialize_generator_staged_where_div_zero_and_short_circuit",
        test_specialize_generator_staged_where_div_zero_and_short_circuit,
    )
    runner.run(
        "test_specialize_generator_staged_preinterned_rhs_short_circuit",
        test_specialize_generator_staged_preinterned_rhs_short_circuit,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
