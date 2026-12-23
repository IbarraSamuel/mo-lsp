"""Unit tests for Phase 4 comptime control flow, AST evaluator, defines, targets, and budgets."""

from std.collections import List, Optional
from std.os.path import dirname
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    WhereAssumptionSet,
    eval_defined_string,
)
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    ComptimeCFOutcomeKind,
    _is_implicitly_copyable_struct,
    eval_comptime_ast_expr,
    eval_comptime_block,
    eval_comptime_for,
    eval_comptime_guard,
    process_comptime_cf_hooks,
    run_phase4_comptime_pass,
)
from mo_check.ir.ids import DeclId, FileId, FileSpan, ScopeId, SliceSpan, StmtId
from mo_check.ir.param_expr import PValue
from mo_check.ir.types import TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.mojoc.mpkg import (
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)
from mo_check.syntax.ast import StmtKind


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


def _setup_dm(
    mut diag: DiagnosticEngine,
    path: String,
    src: String,
    mut out_fid: FileId,
    mut out_ast: UInt32,
    mut out_fdecl: DeclId,
    mut out_mscope: ScopeId,
) -> DeclMaterializer:
    var dm = DeclMaterializer()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    out_fid = dm.files.register_file(
        path, src.copy(), mod_id, dm.arenas.interner
    )
    var mod_name = String("mod")
    out_fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        out_fid,
        mod_id,
        dm.arenas.interner.intern(mod_name),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    out_ast = dm.files.entries[Int(out_fid.raw)].ast_idx
    out_mscope = dm.arenas.decls.get_signature(out_fdecl).members_scope
    return dm^


def _has_diag_code(diag: DiagnosticEngine, code: String) -> Bool:
    for i in range(len(diag.records)):
        if diag.records[i].code == code:
            return True
    return False


def test_comptime_if_concrete_pruning_and_parametric_spec_token() raises:
    var src = (
        "comptime FLAG = True\n"
        "comptime if FLAG:\n"
        "    comptime CHOSEN = 77\n"
        "else:\n"
        "    comptime PRUNED = 99\n"
        "\n"
        "def param_branch[N: Int]():\n"
        "    comptime if N > 0:\n"
        "        comptime assert N >= 1\n"
        "    else:\n"
        "        comptime assert N <= 0\n"
    )
    var fid = FileId.INVALID
    var ast_idx: UInt32 = 0
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm(dm_diag, "ct_if.mojo", src, fid, ast_idx, fdecl, mscope)

    # Before hook processing, COND decls are NOT leaked into module scope
    assert_false(Bool(_find_decl_in_scope(dm, mscope, "CHOSEN")))
    assert_false(Bool(_find_decl_in_scope(dm, mscope, "PRUNED")))

    var srcs: List[DeclId] = [fdecl]
    run_phase4_comptime_pass(dm, dm_diag, srcs, List[String](), 128)
    assert_equal(dm_diag.committed_error_count(), 0)

    # Selective promotion: taken arm promoted, pruned arm NOT promoted
    assert_true(Bool(_find_decl_in_scope(dm, mscope, "CHOSEN")))
    assert_false(Bool(_find_decl_in_scope(dm, mscope, "PRUNED")))

    # Verify pruned_arms directly via process_comptime_cf_hooks on fresh module
    var fid2 = FileId.INVALID
    var ast2: UInt32 = 0
    var fdecl2 = DeclId.INVALID
    var mscope2 = ScopeId.INVALID
    var dm2_diag = DiagnosticEngine()
    var dm2 = _setup_dm(
        dm2_diag,
        "ct_if2.mojo",
        (
            "comptime FLAG = True\n"
            "comptime if FLAG:\n"
            "    comptime A = 1\n"
            "else:\n"
            "    comptime B = 2\n"
        ),
        fid2,
        ast2,
        fdecl2,
        mscope2,
    )
    var ctx2 = EvalContext()
    var cf2 = ComptimeCFContext(DefinesTable(), TargetDescriptor.macos_arm64())
    var hook_res = process_comptime_cf_hooks(
        dm2, dm2_diag, mscope2, ctx2, cf2, in_fn_body=False
    )
    assert_true(hook_res.outcome == ComptimeCFOutcomeKind.normal())
    assert_true(len(hook_res.promoted_decls) == 1)
    assert_true(len(hook_res.pruned_arms) == 1)
    assert_equal(hook_res.pruned_arms[0], 1)


def test_comptime_match_and_guard_refinement() raises:
    var src = (
        "comptime SEL = 2\n"
        "comptime match SEL:\n"
        "    case 1:\n"
        "        comptime PICK = 10\n"
        "    case 2:\n"
        "        comptime PICK = 20\n"
        "    case _:\n"
        "        comptime PICK = 30\n"
        "\n"
        "def ok_guard[N: Int]() -> Int:\n"
        "    comptime __guard N > 0 else:\n"
        "        return -1\n"
        "    comptime assert N >= 1\n"
        "    return N\n"
        "\n"
        "def bad_guard[N: Int]():\n"
        "    comptime __guard N > 0 else:\n"
        "        var x = 1\n"
    )
    var fid = FileId.INVALID
    var ast_idx: UInt32 = 0
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm(
        dm_diag, "ct_match_guard.mojo", src, fid, ast_idx, fdecl, mscope
    )

    var srcs: List[DeclId] = [fdecl]
    run_phase4_comptime_pass(dm, dm_diag, srcs, List[String](), 128)
    assert_true(_has_diag_code(dm_diag, "comptime-guard-not-diverging"))
    assert_equal(dm_diag.committed_error_count(), 1)
    assert_true(Bool(_find_decl_in_scope(dm, mscope, "PICK")))

    # Verify concrete failing guard returns early cleanly
    var fid2 = FileId.INVALID
    var ast2: UInt32 = 0
    var fdecl2 = DeclId.INVALID
    var mscope2 = ScopeId.INVALID
    var dm2_diag = DiagnosticEngine()
    var dm2 = _setup_dm(
        dm2_diag,
        "ct_guard_fail.mojo",
        (
            "def early_ret() -> Int:\n"
            "    comptime __guard False else:\n"
            "        return 42\n"
            "    return 0\n"
        ),
        fid2,
        ast2,
        fdecl2,
        mscope2,
    )
    var fn_d = _find_decl_in_scope(dm2, mscope2, "early_ret").value()
    _ = dm2.resolve_decl_signature(dm2_diag, fn_d)
    var fn_body = dm2.materialize_decl_body(dm2_diag, fn_d)
    var fn_scope = dm2.arenas.decls.get_signature(fn_d).members_scope
    var fn_ref = dm2.decl_ast_ref.get(fn_d).value()
    var fn_st = dm2.files.asts[Int(ast2)].get_stmt(fn_ref[1])
    _ = fn_body
    if case .def_decl(dd_idx) = fn_st.kind:
        var dd = dm2.files.asts[Int(ast2)]._def_decl_pool[Int(dd_idx)]
        var body_stmts = dm2.files.asts[Int(ast2)].view_stmt_ids(dd.body)
        var guard_sid = body_stmts[0]
        var guard_st = dm2.files.asts[Int(ast2)].get_stmt(guard_sid)
        if case .guard_stmt(cl_span, el_span, _) = guard_st.kind:
            var sc_opt = dm2.stmt_scope_map.get((fid2, guard_sid))
            var else_scope = sc_opt.value()[0] if (
                sc_opt and len(sc_opt.value()) > 0
            ) else fn_scope
            var ctx2 = EvalContext()
            var cf2 = ComptimeCFContext(
                DefinesTable(), TargetDescriptor.macos_arm64()
            )
            var gr = eval_comptime_guard(
                fid2,
                ast2,
                guard_sid,
                cl_span,
                el_span,
                fn_scope,
                else_scope,
                dm2,
                dm2_diag,
                ctx2,
                cf2,
                in_fn_body=True,
                interpret_runtime=True,
            )
            if case .returned(rv) = gr.outcome:
                if case .int_val(n, _) = rv:
                    assert_equal(n, 42)
                else:
                    assert_true(False)
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_comptime_for_unroll_warn_limit_immutability_and_moco_5088() raises:
    # 1. MOCO-5088 loop unroll capture bindings + fn evaluation
    var ok_src = (
        "def unroll_ok() -> Int:\n"
        "    var acc = 0\n"
        "    comptime for i in range(4):\n"
        "        comptime ci = i * 10\n"
        "        acc += ci\n"
        "    return acc\n"
    )
    var fid1 = FileId.INVALID
    var ast1: UInt32 = 0
    var fdecl1 = DeclId.INVALID
    var mscope1 = ScopeId.INVALID
    var dm1_diag = DiagnosticEngine()
    var dm1 = _setup_dm(
        dm1_diag, "ct_for_ok.mojo", ok_src, fid1, ast1, fdecl1, mscope1
    )
    var fn_d1 = _find_decl_in_scope(dm1, mscope1, "unroll_ok").value()
    _ = dm1.resolve_decl_signature(dm1_diag, fn_d1)
    var body1 = dm1.materialize_decl_body(dm1_diag, fn_d1)
    var fn_scope1 = dm1.arenas.decls.get_signature(fn_d1).members_scope
    var fn_ref1 = dm1.decl_ast_ref.get(fn_d1).value()
    var fn_st1 = dm1.files.asts[Int(ast1)].get_stmt(fn_ref1[1])
    _ = body1
    if case .def_decl(dd_idx1) = fn_st1.kind:
        var dd1 = dm1.files.asts[Int(ast1)]._def_decl_pool[Int(dd_idx1)]
        var stmts1 = dm1.files.asts[Int(ast1)].view_stmt_ids(dd1.body)
        var for_sid = stmts1[1]
        var for_st = dm1.files.asts[Int(ast1)].get_stmt(for_sid)
        var ctx1 = EvalContext()
        var cf1 = ComptimeCFContext(
            DefinesTable(), TargetDescriptor.macos_arm64()
        )
        var pre: List[StmtId] = [stmts1[0]]
        _ = eval_comptime_block(
            fid1, ast1, pre, fn_scope1, dm1, dm1_diag, ctx1, cf1, True
        )
        if case .for_stmt(tgt, it, bsp, esp, _) = for_st.kind:
            var sc1 = dm1.stmt_scope_map.get((fid1, for_sid))
            var lscope = sc1.value()[0] if (
                sc1 and len(sc1.value()) > 0
            ) else fn_scope1
            var fr = eval_comptime_for(
                fid1,
                ast1,
                for_sid,
                tgt,
                it,
                bsp,
                esp,
                fn_scope1,
                lscope,
                dm1,
                dm1_diag,
                ctx1,
                cf1,
            )
            assert_true(fr.outcome == ComptimeCFOutcomeKind.normal())
        else:
            assert_true(False)
        assert_equal(len(cf1.exec.loop_unroll_records), 4)
    else:
        assert_true(False)
    assert_equal(dm1_diag.committed_error_count(), 0)

    # 2. Mutating comptime loop variable emits [cannot-mutate-immutable]
    var mut_src = (
        "def bad_mut():\n    comptime for i in range(3):\n        i = 10\n"
    )
    var fid2 = FileId.INVALID
    var ast2: UInt32 = 0
    var fdecl2 = DeclId.INVALID
    var mscope2 = ScopeId.INVALID
    var dm2_diag = DiagnosticEngine()
    var dm2 = _setup_dm(
        dm2_diag, "ct_for_mut.mojo", mut_src, fid2, ast2, fdecl2, mscope2
    )
    var f2: List[DeclId] = [fdecl2]
    run_phase4_comptime_pass(dm2, dm2_diag, f2, List[String](), 128)
    assert_true(_has_diag_code(dm2_diag, "cannot-mutate-immutable"))

    # 3. Warn threshold triggers [comptime-unroll-warning] (warning only)
    var warn_src = (
        "def warn_loop():\n    comptime for i in range(5):\n        var k = i\n"
    )
    var fid3 = FileId.INVALID
    var ast3: UInt32 = 0
    var fdecl3 = DeclId.INVALID
    var mscope3 = ScopeId.INVALID
    var dm3_diag = DiagnosticEngine()
    var dm3 = _setup_dm(
        dm3_diag, "ct_for_warn.mojo", warn_src, fid3, ast3, fdecl3, mscope3
    )
    var f3: List[DeclId] = [fdecl3]
    run_phase4_comptime_pass(dm3, dm3_diag, f3, List[String](), 3)
    assert_true(_has_diag_code(dm3_diag, "comptime-unroll-warning"))
    assert_equal(dm3_diag.committed_error_count(), 0)

    # 4. Loop limit triggers [comptime-loop-limit]
    var fid4 = FileId.INVALID
    var ast4: UInt32 = 0
    var fdecl4 = DeclId.INVALID
    var mscope4 = ScopeId.INVALID
    var dm4_diag = DiagnosticEngine()
    var dm4 = _setup_dm(
        dm4_diag, "ct_for_lim.mojo", warn_src, fid4, ast4, fdecl4, mscope4
    )
    var fn_d4 = _find_decl_in_scope(dm4, mscope4, "warn_loop").value()
    _ = dm4.resolve_decl_signature(dm4_diag, fn_d4)
    var body4 = dm4.materialize_decl_body(dm4_diag, fn_d4)
    var fn_scope4 = dm4.arenas.decls.get_signature(fn_d4).members_scope
    var fn_ref4 = dm4.decl_ast_ref.get(fn_d4).value()
    var fn_st4 = dm4.files.asts[Int(ast4)].get_stmt(fn_ref4[1])
    _ = body4
    if case .def_decl(dd_idx4) = fn_st4.kind:
        var dd4 = dm4.files.asts[Int(ast4)]._def_decl_pool[Int(dd_idx4)]
        var stmts4 = dm4.files.asts[Int(ast4)].view_stmt_ids(dd4.body)
        var for4 = dm4.files.asts[Int(ast4)].get_stmt(stmts4[0])
        var b4 = EvalBudget.default_checker()
        b4.max_loop_iters = 2
        var ctx4 = EvalContext(b4^, WhereAssumptionSet.empty())
        var cf4 = ComptimeCFContext(
            DefinesTable(), TargetDescriptor.macos_arm64()
        )
        if case .for_stmt(tgt4, it4, bsp4, esp4, _) = for4.kind:
            var sc4 = dm4.stmt_scope_map.get((fid4, stmts4[0]))
            var lscope4 = sc4.value()[0] if (
                sc4 and len(sc4.value()) > 0
            ) else fn_scope4
            var fr4 = eval_comptime_for(
                fid4,
                ast4,
                stmts4[0],
                tgt4,
                it4,
                bsp4,
                esp4,
                fn_scope4,
                lscope4,
                dm4,
                dm4_diag,
                ctx4,
                cf4,
            )
            if case .error_poisoned(_) = fr4.outcome:
                pass
            else:
                assert_true(False)
    else:
        assert_true(False)
    assert_true(_has_diag_code(dm4_diag, "comptime-loop-limit"))

    # 5. Symbolic range bound skips unrolling cleanly
    var sym_src = (
        "def sym_loop[N: Int]():\n"
        "    comptime for i in range(N):\n"
        "        var k = i\n"
    )
    var fid5 = FileId.INVALID
    var ast5: UInt32 = 0
    var fdecl5 = DeclId.INVALID
    var mscope5 = ScopeId.INVALID
    var dm5_diag = DiagnosticEngine()
    var dm5 = _setup_dm(
        dm5_diag, "ct_for_sym.mojo", sym_src, fid5, ast5, fdecl5, mscope5
    )
    var f5: List[DeclId] = [fdecl5]
    run_phase4_comptime_pass(dm5, dm5_diag, f5, List[String](), 128)
    assert_equal(dm5_diag.committed_error_count(), 0)


def test_comptime_assert_moco_5221_defines_target_and_budgets() raises:
    # 1. Placement diagnostic + MOCO-5221 fact injection + assert fail
    var src = (
        'comptime assert True, "top"\n'
        "def check_assert[N: Int]():\n"
        '    comptime assert N > 0, "N must be positive"\n'
        "    comptime assert N >= 1\n"
        "def check_assert_fail():\n"
        '    comptime assert 2 + 2 == 5, "math broke"\n'
    )
    var fid1 = FileId.INVALID
    var ast1: UInt32 = 0
    var fdecl1 = DeclId.INVALID
    var mscope1 = ScopeId.INVALID
    var dm1_diag = DiagnosticEngine()
    var dm1 = _setup_dm(
        dm1_diag, "ct_assert.mojo", src, fid1, ast1, fdecl1, mscope1
    )
    var f1: List[DeclId] = [fdecl1]
    run_phase4_comptime_pass(dm1, dm1_diag, f1, List[String](), 128)
    assert_true(_has_diag_code(dm1_diag, "comptime-assert-placement"))
    assert_true(_has_diag_code(dm1_diag, "comptime-assert-failed"))

    var found_math_msg = False
    for i in range(len(dm1_diag.records)):
        if "math broke" in dm1_diag.records[i].message:
            found_math_msg = True
    assert_true(found_math_msg)

    # 2. DefinesTable (-D KEY=VAL / -D FLAG / undefined-env)
    var defs = DefinesTable()
    defs.parse_cli_define("MODE=fast")
    defs.parse_cli_define("ENABLED")
    assert_true(defs.is_defined("MODE"))
    assert_true(defs.is_defined("ENABLED"))
    assert_false(defs.is_defined("MISSING"))

    var ctx_d = EvalContext()
    var dm_d = DeclMaterializer()
    var dm_d_diag = DiagnosticEngine()
    var r_mode = eval_defined_string(
        defs,
        "MODE",
        None,
        ctx_d,
        dm_d_diag,
        FileSpan.INVALID,
        dm_d.arenas.interner,
    )
    if case .string_val(ms) = r_mode.value:
        assert_equal(dm_d.arenas.interner.resolve_ref(ms), "fast")
    else:
        assert_true(False)

    var r_miss = eval_defined_string(
        defs,
        "MISSING",
        None,
        ctx_d,
        dm_d_diag,
        FileSpan.INVALID,
        dm_d.arenas.interner,
    )
    assert_true(r_miss.kind == EvalOutcomeKind.error_poisoned)
    assert_true(_has_diag_code(dm_d_diag, "comptime-undefined-env"))

    # 3. TargetDescriptor queries
    var mac = TargetDescriptor.macos_arm64()
    assert_true(mac.is_macos())
    assert_true(mac.has_feature("neon"))
    var lin = TargetDescriptor.linux_x86_64(has_accel=True)
    assert_true(lin.is_linux())
    assert_true(lin.has_accelerator())
    assert_equal(lin.accel_arch, "sm_90")
    var wasm = TargetDescriptor.wasm32()
    assert_true(wasm.is_cross)
    assert_equal(Int(wasm.pointer_bitwidth), 32)

    # 4. Step budget & nested comptime guard
    var fid_e = FileId.INVALID
    var ast_e: UInt32 = 0
    var fdecl_e = DeclId.INVALID
    var mscope_e = ScopeId.INVALID
    var dm_e_diag = DiagnosticEngine()
    var dm_e = _setup_dm(
        dm_e_diag,
        "ct_expr.mojo",
        "comptime V = 1 + 2\n",
        fid_e,
        ast_e,
        fdecl_e,
        mscope_e,
    )
    var top_s = dm_e.files.asts[Int(ast_e)].view_stmt_ids(
        dm_e.files.asts[Int(ast_e)].module_stmts
    )
    var val_expr = dm_e.files.asts[Int(ast_e)].get_stmt(top_s[0])
    if case .comptime_decl(cd_idx) = val_expr.kind:
        var init_e = (
            dm_e.files.asts[Int(ast_e)]
            ._comptime_decl_pool[Int(cd_idx)]
            .init_expr
        )
        var b0 = EvalBudget.default_checker()
        b0.max_steps = 0
        var ctx0 = EvalContext(b0^, WhereAssumptionSet.empty())
        var cf0 = ComptimeCFContext(
            DefinesTable(), TargetDescriptor.macos_arm64()
        )
        var r0 = eval_comptime_ast_expr(
            fid_e, ast_e, init_e, mscope_e, dm_e, dm_e_diag, ctx0, cf0, True
        )
        assert_true(r0.kind == EvalOutcomeKind.error_poisoned)
        assert_true(_has_diag_code(dm_e_diag, "comptime-step-limit"))
    else:
        assert_true(False)

    var fid_n = FileId.INVALID
    var ast_n: UInt32 = 0
    var fdecl_n = DeclId.INVALID
    var mscope_n = ScopeId.INVALID
    var dm_n_diag = DiagnosticEngine()
    var dm_n = _setup_dm(
        dm_n_diag,
        "ct_nested.mojo",
        "def f():\n    var x = comptime(comptime(1 + 2))\n",
        fid_n,
        ast_n,
        fdecl_n,
        mscope_n,
    )
    var f_n: List[DeclId] = [fdecl_n]
    run_phase4_comptime_pass(dm_n, dm_n_diag, f_n, List[String](), 128)
    assert_true(_has_diag_code(dm_n_diag, "comptime-nested-comptime"))


def test_r2_generic_deferral_nested_sym_for_promoted_placement_moco5088_and_mut() raises:
    # 1. Uninstantiated generic deferral (comptime assert False + reflect[T]) vs concrete instantiation
    var gen_src = (
        "def dead_gen[id: Int]():\n"
        '    comptime assert False, "dead generic"\n'
        "def refl_gen[T: AnyType]():\n"
        "    _ = reflect[T].field_names()\n"
        "    _ = reflect[T].field_count()\n"
        "struct WrapArg[T: AnyType]:\n"
        "    pass\n"
        "def pred_type[U: AnyType]() -> Bool:\n"
        "    return True\n"
        "def sym_where_target[U: AnyType]() where pred_type[U]():\n"
        "    pass\n"
        "def sym_where_caller[T: AnyType]():\n"
        "    sym_where_target[WrapArg[T]]()\n"
    )
    var fid_g = FileId.INVALID
    var ast_g: UInt32 = 0
    var fdecl_g = DeclId.INVALID
    var mscope_g = ScopeId.INVALID
    var dm_g_diag = DiagnosticEngine()
    var dm_g = _setup_dm(
        dm_g_diag, "gen_defer.mojo", gen_src, fid_g, ast_g, fdecl_g, mscope_g
    )
    run_phase4_comptime_pass(dm_g, dm_g_diag, [fdecl_g], List[String](), 128)
    assert_equal(dm_g_diag.committed_error_count(), 0)

    var gen_called_src = (
        "def dead_gen[id: Int]():\n"
        '    comptime assert False, "dead generic"\n'
        "def main():\n"
        "    dead_gen[0]()\n"
    )
    var fid_gc = FileId.INVALID
    var ast_gc: UInt32 = 0
    var fdecl_gc = DeclId.INVALID
    var mscope_gc = ScopeId.INVALID
    var dm_gc_diag = DiagnosticEngine()
    var dm_gc = _setup_dm(
        dm_gc_diag,
        "gen_called.mojo",
        gen_called_src,
        fid_gc,
        ast_gc,
        fdecl_gc,
        mscope_gc,
    )
    run_phase4_comptime_pass(dm_gc, dm_gc_diag, [fdecl_gc], List[String](), 128)
    assert_true(_has_diag_code(dm_gc_diag, "comptime-assert-failed"))

    # 2. Nested symbolic comptime for loops must NOT alias i and j
    var nested_src = (
        "def nested_sym[N: Int, M: Int]():\n"
        "    comptime for i in range(N):\n"
        "        comptime for j in range(M):\n"
        "            comptime assert not (i < M)\n"
    )
    var fid_ns = FileId.INVALID
    var ast_ns: UInt32 = 0
    var fdecl_ns = DeclId.INVALID
    var mscope_ns = ScopeId.INVALID
    var dm_ns_diag = DiagnosticEngine()
    var dm_ns = _setup_dm(
        dm_ns_diag,
        "nested_sym_for.mojo",
        nested_src,
        fid_ns,
        ast_ns,
        fdecl_ns,
        mscope_ns,
    )
    run_phase4_comptime_pass(dm_ns, dm_ns_diag, [fdecl_ns], List[String](), 128)
    assert_equal(dm_ns_diag.committed_error_count(), 0)

    # 3. Promoted decls inside comptime if True + struct/trait comptime assert placement
    var prom_src = (
        "comptime FLAG = True\n"
        "comptime if FLAG:\n"
        "    def inside():\n"
        "        comptime assert False\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fdecl_p = DeclId.INVALID
    var mscope_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "promoted.mojo", prom_src, fid_p, ast_p, fdecl_p, mscope_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fdecl_p], List[String](), 128)
    assert_true(_has_diag_code(dm_p_diag, "comptime-assert-failed"))

    var struct_assert_src = "struct S:\n    comptime assert True\n"
    var fid_sa = FileId.INVALID
    var ast_sa: UInt32 = 0
    var fdecl_sa = DeclId.INVALID
    var mscope_sa = ScopeId.INVALID
    var dm_sa_diag = DiagnosticEngine()
    var dm_sa = _setup_dm(
        dm_sa_diag,
        "struct_assert.mojo",
        struct_assert_src,
        fid_sa,
        ast_sa,
        fdecl_sa,
        mscope_sa,
    )
    run_phase4_comptime_pass(dm_sa, dm_sa_diag, [fdecl_sa], List[String](), 128)
    assert_true(_has_diag_code(dm_sa_diag, "comptime-assert-placement"))

    var trait_assert_src = "trait T:\n    comptime assert True\n"
    var fid_ta = FileId.INVALID
    var ast_ta: UInt32 = 0
    var fdecl_ta = DeclId.INVALID
    var mscope_ta = ScopeId.INVALID
    var dm_ta_diag = DiagnosticEngine()
    var dm_ta = _setup_dm(
        dm_ta_diag,
        "trait_assert.mojo",
        trait_assert_src,
        fid_ta,
        ast_ta,
        fdecl_ta,
        mscope_ta,
    )
    run_phase4_comptime_pass(dm_ta, dm_ta_diag, [fdecl_ta], List[String](), 128)
    assert_true(_has_diag_code(dm_ta_diag, "comptime-assert-placement"))

    # 4. MOCO-5088 3-iteration lambda captures preserved
    var lam_src = (
        "def lam_loop():\n"
        "    comptime for i in range(3):\n"
        "        var f = lambda: i\n"
        "        _ = f\n"
    )
    var fid_l = FileId.INVALID
    var ast_l: UInt32 = 0
    var fdecl_l = DeclId.INVALID
    var mscope_l = ScopeId.INVALID
    var dm_l_diag = DiagnosticEngine()
    var dm_l = _setup_dm(
        dm_l_diag, "moco5088_lam.mojo", lam_src, fid_l, ast_l, fdecl_l, mscope_l
    )
    var fn_dl = _find_decl_in_scope(dm_l, mscope_l, "lam_loop").value()
    _ = dm_l.resolve_decl_signature(dm_l_diag, fn_dl)
    _ = dm_l.materialize_decl_body(dm_l_diag, fn_dl)
    var fn_scope_l = dm_l.arenas.decls.get_signature(fn_dl).members_scope
    var fn_ref_l = dm_l.decl_ast_ref.get(fn_dl).value()
    var fn_st_l = dm_l.files.asts[Int(ast_l)].get_stmt(fn_ref_l[1])
    if case .def_decl(dd_idx_l) = fn_st_l.kind:
        var dd_l = dm_l.files.asts[Int(ast_l)]._def_decl_pool[Int(dd_idx_l)]
        var stmts_l = dm_l.files.asts[Int(ast_l)].view_stmt_ids(dd_l.body)
        var for_sid_l = stmts_l[0]
        var for_st_l = dm_l.files.asts[Int(ast_l)].get_stmt(for_sid_l)
        if case .for_stmt(tgt_l, it_l, bsp_l, esp_l, _) = for_st_l.kind:
            var sc_l = dm_l.stmt_scope_map.get((fid_l, for_sid_l))
            var lscope_l = sc_l.value()[0] if (
                sc_l and len(sc_l.value()) > 0
            ) else fn_scope_l
            var ctx_l = EvalContext()
            var cf_l = ComptimeCFContext(
                DefinesTable(), TargetDescriptor.macos_arm64()
            )
            var fr_l = eval_comptime_for(
                fid_l,
                ast_l,
                for_sid_l,
                tgt_l,
                it_l,
                bsp_l,
                esp_l,
                fn_scope_l,
                lscope_l,
                dm_l,
                dm_l_diag,
                ctx_l,
                cf_l,
            )
            assert_true(fr_l.outcome == ComptimeCFOutcomeKind.normal())
            assert_equal(len(cf_l.exec.unrolled_captures), 3)
            assert_equal(len(cf_l.exec.loop_unroll_records), 3)
            var i_sym = dm_l.arenas.interner.intern("i")
            var seen_vals = List[Int64]()
            for entry in cf_l.exec.unrolled_captures.items():
                if case .some(pv) = entry.value.find(i_sym):
                    if case .int_val(iv, _) = pv:
                        seen_vals.append(iv)
            assert_equal(len(seen_vals), 3)
            assert_true(Int64(0) in seen_vals)
            assert_true(Int64(1) in seen_vals)
            assert_true(Int64(2) in seen_vals)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 5. Compound runtime statements (while / for / match) inside comptime for emit cannot-mutate-immutable
    var mut_while_src = (
        "def f(cond: Bool):\n"
        "    comptime for i in range(3):\n"
        "        while cond:\n"
        "            i = 99\n"
    )
    var fid_mw = FileId.INVALID
    var ast_mw: UInt32 = 0
    var fdecl_mw = DeclId.INVALID
    var mscope_mw = ScopeId.INVALID
    var dm_mw_diag = DiagnosticEngine()
    var dm_mw = _setup_dm(
        dm_mw_diag,
        "mut_while.mojo",
        mut_while_src,
        fid_mw,
        ast_mw,
        fdecl_mw,
        mscope_mw,
    )
    run_phase4_comptime_pass(dm_mw, dm_mw_diag, [fdecl_mw], List[String](), 128)
    assert_true(_has_diag_code(dm_mw_diag, "cannot-mutate-immutable"))

    var mut_for_src = (
        "def f(xs: List[Int]):\n"
        "    comptime for i in range(3):\n"
        "        for x in xs:\n"
        "            i = 99\n"
    )
    var fid_mf = FileId.INVALID
    var ast_mf: UInt32 = 0
    var fdecl_mf = DeclId.INVALID
    var mscope_mf = ScopeId.INVALID
    var dm_mf_diag = DiagnosticEngine()
    var dm_mf = _setup_dm(
        dm_mf_diag,
        "mut_for.mojo",
        mut_for_src,
        fid_mf,
        ast_mf,
        fdecl_mf,
        mscope_mf,
    )
    run_phase4_comptime_pass(dm_mf, dm_mf_diag, [fdecl_mf], List[String](), 128)
    assert_true(_has_diag_code(dm_mf_diag, "cannot-mutate-immutable"))

    var mut_match_src = (
        "def f(x: Int):\n"
        "    comptime for i in range(3):\n"
        "        match x:\n"
        "            case 1:\n"
        "                i = 99\n"
    )
    var fid_mm = FileId.INVALID
    var ast_mm: UInt32 = 0
    var fdecl_mm = DeclId.INVALID
    var mscope_mm = ScopeId.INVALID
    var dm_mm_diag = DiagnosticEngine()
    var dm_mm = _setup_dm(
        dm_mm_diag,
        "mut_match.mojo",
        mut_match_src,
        fid_mm,
        ast_mm,
        fdecl_mm,
        mscope_mm,
    )
    run_phase4_comptime_pass(dm_mm, dm_mm_diag, [fdecl_mm], List[String](), 128)
    assert_true(_has_diag_code(dm_mm_diag, "cannot-mutate-immutable"))


def test_r3_spec_key_reflect_default_where_nested_def_and_multi_expr_errors() raises:
    # 1. spec_key differentiates String / Type / Struct parameters
    var str_src = (
        "def check_s[S: String]():\n"
        '    comptime assert S == "ok"\n'
        "def main():\n"
        '    check_s["ok"]()\n'
        '    check_s["bad"]()\n'
    )
    var fid_s = FileId.INVALID
    var ast_s: UInt32 = 0
    var fdecl_s = DeclId.INVALID
    var mscope_s = ScopeId.INVALID
    var dm_s_diag = DiagnosticEngine()
    var dm_s = _setup_dm(
        dm_s_diag, "spec_str.mojo", str_src, fid_s, ast_s, fdecl_s, mscope_s
    )
    run_phase4_comptime_pass(dm_s, dm_s_diag, [fdecl_s], List[String](), 128)
    assert_true(_has_diag_code(dm_s_diag, "comptime-assert-failed"))

    # 2. reflect[T].field_count() specializes concretely inside check_fc[B]()
    var refl_src = (
        "struct A:\n"
        "    var x: Int\n"
        "struct B:\n"
        "    var x: Int\n"
        "def check_fc[T: AnyType]():\n"
        "    comptime assert reflect[T].field_count() == 2\n"
        "def main():\n"
        "    check_fc[B]()\n"
    )
    var fid_r = FileId.INVALID
    var ast_r: UInt32 = 0
    var fdecl_r = DeclId.INVALID
    var mscope_r = ScopeId.INVALID
    var dm_r_diag = DiagnosticEngine()
    var dm_r = _setup_dm(
        dm_r_diag, "refl_spec.mojo", refl_src, fid_r, ast_r, fdecl_r, mscope_r
    )
    run_phase4_comptime_pass(dm_r, dm_r_diag, [fdecl_r], List[String](), 128)
    assert_true(_has_diag_code(dm_r_diag, "comptime-assert-failed"))

    # 3. Default-parameterized generic call without [...] discharges where constraints
    var def_src = (
        "def f[N: Int = 0]() where N > 0:\n    pass\ndef main():\n    f()\n"
    )
    var fid_d = FileId.INVALID
    var ast_d: UInt32 = 0
    var fdecl_d = DeclId.INVALID
    var mscope_d = ScopeId.INVALID
    var dm_d_diag = DiagnosticEngine()
    var dm_d = _setup_dm(
        dm_d_diag, "def_where.mojo", def_src, fid_d, ast_d, fdecl_d, mscope_d
    )
    run_phase4_comptime_pass(dm_d, dm_d_diag, [fdecl_d], List[String](), 128)
    assert_true(_has_diag_code(dm_d_diag, "where-violated"))

    # Overloaded non-generic runtime call f(42) must NOT trigger 0-arg f[N=0]()
    var ovr_src = (
        "def f[N: Int = 0]() where N > 0:\n"
        "    pass\n"
        "def f(x: Int):\n"
        "    pass\n"
        "def main():\n"
        "    f(42)\n"
    )
    var fid_o = FileId.INVALID
    var ast_o: UInt32 = 0
    var fdecl_o = DeclId.INVALID
    var mscope_o = ScopeId.INVALID
    var dm_o_diag = DiagnosticEngine()
    var dm_o = _setup_dm(
        dm_o_diag, "ovr_ok.mojo", ovr_src, fid_o, ast_o, fdecl_o, mscope_o
    )
    run_phase4_comptime_pass(dm_o, dm_o_diag, [fdecl_o], List[String](), 128)
    assert_equal(dm_o_diag.committed_error_count(), 0)

    # 4. Nested def inside function body and taken comptime if arm
    var nd_if_src = (
        "def outer():\n"
        "    comptime if True:\n"
        "        def inner():\n"
        "            comptime assert False\n"
    )
    var fid_ni = FileId.INVALID
    var ast_ni: UInt32 = 0
    var fdecl_ni = DeclId.INVALID
    var mscope_ni = ScopeId.INVALID
    var dm_ni_diag = DiagnosticEngine()
    var dm_ni = _setup_dm(
        dm_ni_diag,
        "nested_if.mojo",
        nd_if_src,
        fid_ni,
        ast_ni,
        fdecl_ni,
        mscope_ni,
    )
    run_phase4_comptime_pass(dm_ni, dm_ni_diag, [fdecl_ni], List[String](), 128)
    assert_true(_has_diag_code(dm_ni_diag, "comptime-assert-failed"))

    var nd_plain_src = (
        "def outer():\n    def inner():\n        comptime assert False\n"
    )
    var fid_np = FileId.INVALID
    var ast_np: UInt32 = 0
    var fdecl_np = DeclId.INVALID
    var mscope_np = ScopeId.INVALID
    var dm_np_diag = DiagnosticEngine()
    var dm_np = _setup_dm(
        dm_np_diag,
        "nested_plain.mojo",
        nd_plain_src,
        fid_np,
        ast_np,
        fdecl_np,
        mscope_np,
    )
    run_phase4_comptime_pass(dm_np, dm_np_diag, [fdecl_np], List[String](), 128)
    assert_true(_has_diag_code(dm_np_diag, "comptime-assert-failed"))

    # Uninstantiated nested generic def stays deferred (0 errors)
    var nd_gen_src = (
        "def outer():\n"
        "    def inner[T: AnyType]():\n"
        "        comptime assert False\n"
    )
    var fid_ng = FileId.INVALID
    var ast_ng: UInt32 = 0
    var fdecl_ng = DeclId.INVALID
    var mscope_ng = ScopeId.INVALID
    var dm_ng_diag = DiagnosticEngine()
    var dm_ng = _setup_dm(
        dm_ng_diag,
        "nested_gen.mojo",
        nd_gen_src,
        fid_ng,
        ast_ng,
        fdecl_ng,
        mscope_ng,
    )
    run_phase4_comptime_pass(dm_ng, dm_ng_diag, [fdecl_ng], List[String](), 128)
    assert_equal(dm_ng_diag.committed_error_count(), 0)

    # 5. Multiple failing expr_stmt calls in same function emit diagnostics for both lines
    var multi_src = (
        "def needs_even[n: Int]() where n % 2 == 0:\n"
        "    pass\n"
        "def f1():\n"
        "    _ = needs_even[3]()\n"
        "    _ = needs_even[5]()\n"
    )
    var fid_m = FileId.INVALID
    var ast_m: UInt32 = 0
    var fdecl_m = DeclId.INVALID
    var mscope_m = ScopeId.INVALID
    var dm_m_diag = DiagnosticEngine()
    var dm_m = _setup_dm(
        dm_m_diag,
        "multi_where.mojo",
        multi_src,
        fid_m,
        ast_m,
        fdecl_m,
        mscope_m,
    )
    run_phase4_comptime_pass(dm_m, dm_m_diag, [fdecl_m], List[String](), 128)
    assert_equal(dm_m_diag.committed_error_count(), 2)


def test_r4_nested_generic_kw_params_bare_comptime_overload_and_subscript_plist() raises:
    # 1. Nested def inside instantiated generic outer[MyInt]() fails, uncalled outer[T] stays deferred
    var ng_inst_src = (
        "struct MyInt:\n"
        "    var v: Int\n"
        "def outer[T: AnyType]():\n"
        "    def inner():\n"
        "        comptime assert False\n"
        "    inner()\n"
        "def main():\n"
        "    outer[MyInt]()\n"
    )
    var fid_ni = FileId.INVALID
    var ast_ni: UInt32 = 0
    var fdecl_ni = DeclId.INVALID
    var mscope_ni = ScopeId.INVALID
    var dm_ni_diag = DiagnosticEngine()
    var dm_ni = _setup_dm(
        dm_ni_diag,
        "nested_inst_myint.mojo",
        ng_inst_src,
        fid_ni,
        ast_ni,
        fdecl_ni,
        mscope_ni,
    )
    run_phase4_comptime_pass(dm_ni, dm_ni_diag, [fdecl_ni], List[String](), 128)
    assert_true(_has_diag_code(dm_ni_diag, "comptime-assert-failed"))

    var ng_uninst_src = (
        "def outer[T: AnyType]():\n"
        "    def inner():\n"
        "        comptime assert False\n"
        "    inner()\n"
    )
    var fid_nu = FileId.INVALID
    var ast_nu: UInt32 = 0
    var fdecl_nu = DeclId.INVALID
    var mscope_nu = ScopeId.INVALID
    var dm_nu_diag = DiagnosticEngine()
    var dm_nu = _setup_dm(
        dm_nu_diag,
        "nested_uninst.mojo",
        ng_uninst_src,
        fid_nu,
        ast_nu,
        fdecl_nu,
        mscope_nu,
    )
    run_phase4_comptime_pass(dm_nu, dm_nu_diag, [fdecl_nu], List[String](), 128)
    assert_equal(dm_nu_diag.committed_error_count(), 0)

    # 2. Keyword parameter arguments [B=10] bind by name before filling defaults
    var kw_pass_src = (
        "def g[A: Int = 2, B: Int = 3]() where B > 5:\n"
        "    pass\n"
        "def main():\n"
        "    g[B=10]()\n"
    )
    var fid_kp = FileId.INVALID
    var ast_kp: UInt32 = 0
    var fdecl_kp = DeclId.INVALID
    var mscope_kp = ScopeId.INVALID
    var dm_kp_diag = DiagnosticEngine()
    var dm_kp = _setup_dm(
        dm_kp_diag,
        "kw_pass.mojo",
        kw_pass_src,
        fid_kp,
        ast_kp,
        fdecl_kp,
        mscope_kp,
    )
    run_phase4_comptime_pass(dm_kp, dm_kp_diag, [fdecl_kp], List[String](), 128)
    assert_equal(dm_kp_diag.committed_error_count(), 0)

    var kw_fail_src = (
        "def g[A: Int = 2, B: Int = 3]() where A > 5:\n"
        "    pass\n"
        "def main():\n"
        "    g[B=10]()\n"
    )
    var fid_kf = FileId.INVALID
    var ast_kf: UInt32 = 0
    var fdecl_kf = DeclId.INVALID
    var mscope_kf = ScopeId.INVALID
    var dm_kf_diag = DiagnosticEngine()
    var dm_kf = _setup_dm(
        dm_kf_diag,
        "kw_fail.mojo",
        kw_fail_src,
        fid_kf,
        ast_kf,
        fdecl_kf,
        mscope_kf,
    )
    run_phase4_comptime_pass(dm_kf, dm_kf_diag, [fdecl_kf], List[String](), 128)
    assert_true(_has_diag_code(dm_kf_diag, "where-violated"))

    # 3. Bare default-parameterized calls inside comptime expressions
    var bare_pass_src = (
        "def f[N: Int = 1]() -> Int where N > 0:\n"
        "    return N\n"
        "def main():\n"
        "    comptime X = f()\n"
        "    comptime assert X == 1\n"
    )
    var fid_bp = FileId.INVALID
    var ast_bp: UInt32 = 0
    var fdecl_bp = DeclId.INVALID
    var mscope_bp = ScopeId.INVALID
    var dm_bp_diag = DiagnosticEngine()
    var dm_bp = _setup_dm(
        dm_bp_diag,
        "bare_ct_pass.mojo",
        bare_pass_src,
        fid_bp,
        ast_bp,
        fdecl_bp,
        mscope_bp,
    )
    run_phase4_comptime_pass(dm_bp, dm_bp_diag, [fdecl_bp], List[String](), 128)
    assert_equal(dm_bp_diag.committed_error_count(), 0)

    var bare_fail_src = (
        "def f[N: Int = 0]() -> Int where N > 0:\n"
        "    return N\n"
        "def main():\n"
        "    comptime X = f()\n"
    )
    var fid_bf = FileId.INVALID
    var ast_bf: UInt32 = 0
    var fdecl_bf = DeclId.INVALID
    var mscope_bf = ScopeId.INVALID
    var dm_bf_diag = DiagnosticEngine()
    var dm_bf = _setup_dm(
        dm_bf_diag,
        "bare_ct_fail.mojo",
        bare_fail_src,
        fid_bf,
        ast_bf,
        fdecl_bf,
        mscope_bf,
    )
    run_phase4_comptime_pass(dm_bf, dm_bf_diag, [fdecl_bf], List[String](), 128)
    assert_true(_has_diag_code(dm_bf_diag, "where-violated"))

    # 4. Overload order: generic defaulted overload before same-arity non-generic overload
    var ovr_pass_src = (
        "def f[N: Int = 0](a: Int) where N > 0:\n"
        "    pass\n"
        "def f(a: Int):\n"
        "    pass\n"
        "def main():\n"
        "    f(42)\n"
    )
    var fid_op = FileId.INVALID
    var ast_op: UInt32 = 0
    var fdecl_op = DeclId.INVALID
    var mscope_op = ScopeId.INVALID
    var dm_op_diag = DiagnosticEngine()
    var dm_op = _setup_dm(
        dm_op_diag,
        "ovr_order_pass.mojo",
        ovr_pass_src,
        fid_op,
        ast_op,
        fdecl_op,
        mscope_op,
    )
    run_phase4_comptime_pass(dm_op, dm_op_diag, [fdecl_op], List[String](), 128)
    assert_equal(dm_op_diag.committed_error_count(), 0)

    var ovr_fail_src = (
        "def f[N: Int = 0]() where N > 0:\n"
        "    pass\n"
        "def f(a: Int):\n"
        "    pass\n"
        "def main():\n"
        "    f()\n"
    )
    var fid_of = FileId.INVALID
    var ast_of: UInt32 = 0
    var fdecl_of = DeclId.INVALID
    var mscope_of = ScopeId.INVALID
    var dm_of_diag = DiagnosticEngine()
    var dm_of = _setup_dm(
        dm_of_diag,
        "ovr_order_fail.mojo",
        ovr_fail_src,
        fid_of,
        ast_of,
        fdecl_of,
        mscope_of,
    )
    run_phase4_comptime_pass(dm_of, dm_of_diag, [fdecl_of], List[String](), 128)
    assert_true(_has_diag_code(dm_of_diag, "where-violated"))

    # 5. Subscript on param_list_val (reflect[T].field_names()[0], OOB) + Float64 ==
    var refl_sub_src = (
        "struct MyInt:\n"
        "    var v: Int\n"
        "struct B:\n"
        "    var alpha: MyInt\n"
        "def check_ok[T: AnyType]():\n"
        '    comptime assert reflect[T].field_names()[0] == "alpha"\n'
        "    comptime assert reflect[T].field_types()[0] == MyInt\n"
        "    comptime assert 2.0 == 2.0\n"
        "def check_bad[T: AnyType]():\n"
        '    comptime assert reflect[T].field_names()[0] == "beta"\n'
        "def main():\n"
        "    check_ok[B]()\n"
        "    check_bad[B]()\n"
    )
    var fid_rs = FileId.INVALID
    var ast_rs: UInt32 = 0
    var fdecl_rs = DeclId.INVALID
    var mscope_rs = ScopeId.INVALID
    var dm_rs_diag = DiagnosticEngine()
    var dm_rs = _setup_dm(
        dm_rs_diag,
        "refl_sub.mojo",
        refl_sub_src,
        fid_rs,
        ast_rs,
        fdecl_rs,
        mscope_rs,
    )
    run_phase4_comptime_pass(dm_rs, dm_rs_diag, [fdecl_rs], List[String](), 128)
    assert_equal(dm_rs_diag.committed_error_count(), 1)
    assert_true(_has_diag_code(dm_rs_diag, "comptime-assert-failed"))

    var refl_oob_src = (
        "struct B:\n"
        "    var alpha: Int\n"
        "def check_oob[T: AnyType]():\n"
        '    comptime assert reflect[T].field_names()[99] == "alpha"\n'
        "def main():\n"
        "    check_oob[B]()\n"
    )
    var fid_ro = FileId.INVALID
    var ast_ro: UInt32 = 0
    var fdecl_ro = DeclId.INVALID
    var mscope_ro = ScopeId.INVALID
    var dm_ro_diag = DiagnosticEngine()
    var dm_ro = _setup_dm(
        dm_ro_diag,
        "refl_oob.mojo",
        refl_oob_src,
        fid_ro,
        ast_ro,
        fdecl_ro,
        mscope_ro,
    )
    run_phase4_comptime_pass(dm_ro, dm_ro_diag, [fdecl_ro], List[String](), 128)
    assert_true(_has_diag_code(dm_ro_diag, "param-list-oob"))

    var flt_eq_src = "def main():\n    comptime assert 2.0 == 1.0\n"
    var fid_fe = FileId.INVALID
    var ast_fe: UInt32 = 0
    var fdecl_fe = DeclId.INVALID
    var mscope_fe = ScopeId.INVALID
    var dm_fe_diag = DiagnosticEngine()
    var dm_fe = _setup_dm(
        dm_fe_diag,
        "flt_eq.mojo",
        flt_eq_src,
        fid_fe,
        ast_fe,
        fdecl_fe,
        mscope_fe,
    )
    run_phase4_comptime_pass(dm_fe, dm_fe_diag, [fdecl_fe], List[String](), 128)
    assert_true(_has_diag_code(dm_fe_diag, "comptime-assert-failed"))


def test_m3b_r5_nested_generic_kw_validation_and_float_neg() raises:
    # 1a. Uncalled outer[T] with inner[B]() must defer body assertions and not poison checked_fn_specs
    var uncalled_src = (
        "struct A:\n"
        "    var x: Int\n"
        "struct B:\n"
        "    var y: Int\n"
        "def outer[T: AnyType]():\n"
        "    def inner[U: AnyType]():\n"
        "        comptime assert U == A\n"
        "    inner[B]()\n"
        "def main():\n"
        "    pass\n"
    )
    var fid_u = FileId.INVALID
    var ast_u: UInt32 = 0
    var fdecl_u = DeclId.INVALID
    var mscope_u = ScopeId.INVALID
    var dm_u_diag = DiagnosticEngine()
    var dm_u = _setup_dm(
        dm_u_diag,
        "r5_uncalled_outer.mojo",
        uncalled_src,
        fid_u,
        ast_u,
        fdecl_u,
        mscope_u,
    )
    run_phase4_comptime_pass(dm_u, dm_u_diag, [fdecl_u], List[String](), 128)
    assert_equal(dm_u_diag.committed_error_count(), 0)

    # 1b. outer[A]() -> inner[B]() -> comptime assert T == U must fail
    var nested_fail_src = (
        "struct A:\n"
        "    var x: Int\n"
        "struct B:\n"
        "    var y: Int\n"
        "def outer[T: AnyType]():\n"
        "    def inner[U: AnyType]():\n"
        "        comptime assert T == U\n"
        "    inner[B]()\n"
        "def main():\n"
        "    outer[A]()\n"
    )
    var fid_nf = FileId.INVALID
    var ast_nf: UInt32 = 0
    var fdecl_nf = DeclId.INVALID
    var mscope_nf = ScopeId.INVALID
    var dm_nf_diag = DiagnosticEngine()
    var dm_nf = _setup_dm(
        dm_nf_diag,
        "r5_nested_fail.mojo",
        nested_fail_src,
        fid_nf,
        ast_nf,
        fdecl_nf,
        mscope_nf,
    )
    run_phase4_comptime_pass(dm_nf, dm_nf_diag, [fdecl_nf], List[String](), 128)
    assert_true(_has_diag_code(dm_nf_diag, "comptime-assert-failed"))

    # 1c. outer[B]() followed by outer[A]() must not collide on inner[B]() spec_key
    var ba_src = (
        "struct A:\n"
        "    var x: Int\n"
        "struct B:\n"
        "    var y: Int\n"
        "def outer[T: AnyType]():\n"
        "    def inner[U: AnyType]():\n"
        "        comptime assert T == U\n"
        "    inner[B]()\n"
        "def main():\n"
        "    outer[B]()\n"
        "    outer[A]()\n"
    )
    var fid_ba = FileId.INVALID
    var ast_ba: UInt32 = 0
    var fdecl_ba = DeclId.INVALID
    var mscope_ba = ScopeId.INVALID
    var dm_ba_diag = DiagnosticEngine()
    var dm_ba = _setup_dm(
        dm_ba_diag,
        "r5_outer_ba.mojo",
        ba_src,
        fid_ba,
        ast_ba,
        fdecl_ba,
        mscope_ba,
    )
    run_phase4_comptime_pass(dm_ba, dm_ba_diag, [fdecl_ba], List[String](), 128)
    assert_equal(dm_ba_diag.committed_error_count(), 1)
    assert_true(_has_diag_code(dm_ba_diag, "comptime-assert-failed"))

    # 2. Invalid / duplicate / conflicting / missing-required keyword params
    var kw_unk_src = (
        "def g[A: Int = 2, B: Int = 3]():\n"
        "    comptime assert False\n"
        "def main():\n"
        "    g[BOGUS=10]()\n"
    )
    var fid_ku = FileId.INVALID
    var ast_ku: UInt32 = 0
    var fdecl_ku = DeclId.INVALID
    var mscope_ku = ScopeId.INVALID
    var dm_ku_diag = DiagnosticEngine()
    var dm_ku = _setup_dm(
        dm_ku_diag,
        "r5_kw_unk.mojo",
        kw_unk_src,
        fid_ku,
        ast_ku,
        fdecl_ku,
        mscope_ku,
    )
    run_phase4_comptime_pass(dm_ku, dm_ku_diag, [fdecl_ku], List[String](), 128)
    assert_true(_has_diag_code(dm_ku_diag, "unexpected-keyword-param"))

    var kw_dup_src = (
        "def g[A: Int = 2, B: Int = 3]():\n"
        "    pass\n"
        "def main():\n"
        "    g[A=1, A=2]()\n"
    )
    var fid_kd = FileId.INVALID
    var ast_kd: UInt32 = 0
    var fdecl_kd = DeclId.INVALID
    var mscope_kd = ScopeId.INVALID
    var dm_kd_diag = DiagnosticEngine()
    var dm_kd = _setup_dm(
        dm_kd_diag,
        "r5_kw_dup.mojo",
        kw_dup_src,
        fid_kd,
        ast_kd,
        fdecl_kd,
        mscope_kd,
    )
    run_phase4_comptime_pass(dm_kd, dm_kd_diag, [fdecl_kd], List[String](), 128)
    assert_true(_has_diag_code(dm_kd_diag, "duplicate-keyword-param"))

    var kw_conf_src = (
        "def g[A: Int = 2, B: Int = 3]():\n"
        "    pass\n"
        "def main():\n"
        "    g[1, A=2]()\n"
    )
    var fid_kc = FileId.INVALID
    var ast_kc: UInt32 = 0
    var fdecl_kc = DeclId.INVALID
    var mscope_kc = ScopeId.INVALID
    var dm_kc_diag = DiagnosticEngine()
    var dm_kc = _setup_dm(
        dm_kc_diag,
        "r5_kw_conf.mojo",
        kw_conf_src,
        fid_kc,
        ast_kc,
        fdecl_kc,
        mscope_kc,
    )
    run_phase4_comptime_pass(dm_kc, dm_kc_diag, [fdecl_kc], List[String](), 128)
    assert_true(_has_diag_code(dm_kc_diag, "duplicate-keyword-param"))

    var kw_miss_src = (
        "def g[A: Int, B: Int = 3]():\n    pass\ndef main():\n    g[B=10]()\n"
    )
    var fid_km = FileId.INVALID
    var ast_km: UInt32 = 0
    var fdecl_km = DeclId.INVALID
    var mscope_km = ScopeId.INVALID
    var dm_km_diag = DiagnosticEngine()
    var dm_km = _setup_dm(
        dm_km_diag,
        "r5_kw_miss.mojo",
        kw_miss_src,
        fid_km,
        ast_km,
        fdecl_km,
        mscope_km,
    )
    run_phase4_comptime_pass(dm_km, dm_km_diag, [fdecl_km], List[String](), 128)
    assert_true(_has_diag_code(dm_km_diag, "missing-required-param"))

    # 3. Unary minus on Float64
    var flt_neg_src = (
        "def f[X: Float64]():\n"
        "    comptime assert X > 0.0\n"
        "def chk_eq():\n"
        "    comptime assert -2.0 == -1.0\n"
        "def chk_gt():\n"
        "    comptime assert -1.0 > 0.0\n"
        "def main():\n"
        "    f[-1.0]()\n"
    )
    var fid_fn = FileId.INVALID
    var ast_fn: UInt32 = 0
    var fdecl_fn = DeclId.INVALID
    var mscope_fn = ScopeId.INVALID
    var dm_fn_diag = DiagnosticEngine()
    var dm_fn = _setup_dm(
        dm_fn_diag,
        "r5_flt_neg.mojo",
        flt_neg_src,
        fid_fn,
        ast_fn,
        fdecl_fn,
        mscope_fn,
    )
    run_phase4_comptime_pass(dm_fn, dm_fn_diag, [fdecl_fn], List[String](), 128)
    assert_equal(dm_fn_diag.committed_error_count(), 3)
    assert_true(_has_diag_code(dm_fn_diag, "comptime-assert-failed"))


def test_m3b_r6_passing_kinds_bare_calls_struct_sub_and_typelist() raises:
    # 1. Passing kinds + positional after keyword (t1_f08_01 style & g[B=10, 1]())
    var pk_pos_src = (
        "struct Sized[n: Int](Copyable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def calc[scale: Int, //, a: Int, /, b: Int = 2](\n"
        "    x: Sized[scale], /, y: Int, *, z: Int = 1\n"
        ") -> Int:\n"
        "    return scale * (a + b) + y + z\n"
        "def g[A: Int, B: Int = 3]() -> Int:\n"
        "    return A + B\n"
        "def main():\n"
        "    var s4 = Sized[4]()\n"
        "    var s2 = Sized[2]()\n"
        "    _ = calc[10, b=3](s4, 2, z=4)\n"
        "    _ = calc[scale=2, 10, 3](s2, y=2, z=4)\n"
        "    _ = g[B=10, 1]()\n"
    )
    var fid_pk = FileId.INVALID
    var ast_pk: UInt32 = 0
    var fdecl_pk = DeclId.INVALID
    var mscope_pk = ScopeId.INVALID
    var dm_pk_diag = DiagnosticEngine()
    var dm_pk = _setup_dm(
        dm_pk_diag,
        "r6_pk_pos.mojo",
        pk_pos_src,
        fid_pk,
        ast_pk,
        fdecl_pk,
        mscope_pk,
    )
    run_phase4_comptime_pass(dm_pk, dm_pk_diag, [fdecl_pk], List[String](), 128)
    assert_equal(dm_pk_diag.committed_error_count(), 0)

    # 2. g[A=1, 2]() -> duplicate-keyword-param
    var pk_dup_src = (
        "def g[A: Int, B: Int = 3]() -> Int:\n"
        "    return A + B\n"
        "def main():\n"
        "    _ = g[A=1, 2]()\n"
    )
    var fid_pd = FileId.INVALID
    var ast_pd: UInt32 = 0
    var fdecl_pd = DeclId.INVALID
    var mscope_pd = ScopeId.INVALID
    var dm_pd_diag = DiagnosticEngine()
    var dm_pd = _setup_dm(
        dm_pd_diag,
        "r6_pk_dup.mojo",
        pk_dup_src,
        fid_pd,
        ast_pd,
        fdecl_pd,
        mscope_pd,
    )
    run_phase4_comptime_pass(dm_pd, dm_pd_diag, [fdecl_pd], List[String](), 128)
    assert_true(_has_diag_code(dm_pd_diag, "duplicate-keyword-param"))

    # 3. f[a=1]() on pos_only parameter -> unexpected-keyword-param
    var po_src = (
        "def f[a: Int, /]() -> Int:\n"
        "    return a\n"
        "def main():\n"
        "    _ = f[a=1]()\n"
    )
    var fid_po = FileId.INVALID
    var ast_po: UInt32 = 0
    var fdecl_po = DeclId.INVALID
    var mscope_po = ScopeId.INVALID
    var dm_po_diag = DiagnosticEngine()
    var dm_po = _setup_dm(
        dm_po_diag,
        "r6_posonly.mojo",
        po_src,
        fid_po,
        ast_po,
        fdecl_po,
        mscope_po,
    )
    run_phase4_comptime_pass(dm_po, dm_po_diag, [fdecl_po], List[String](), 128)
    assert_true(_has_diag_code(dm_po_diag, "unexpected-keyword-param"))

    # 4. Bare g() & comptime X = g() -> missing-required-param; defaulted runtime arg f() -> 0 errors
    var bare_src = (
        "def g[A: Int, B: Int = 3]():\n    pass\ndef main():\n    g()\n"
    )
    var fid_br = FileId.INVALID
    var ast_br: UInt32 = 0
    var fdecl_br = DeclId.INVALID
    var mscope_br = ScopeId.INVALID
    var dm_br_diag = DiagnosticEngine()
    var dm_br = _setup_dm(
        dm_br_diag,
        "r6_bare.mojo",
        bare_src,
        fid_br,
        ast_br,
        fdecl_br,
        mscope_br,
    )
    run_phase4_comptime_pass(dm_br, dm_br_diag, [fdecl_br], List[String](), 128)
    assert_true(_has_diag_code(dm_br_diag, "missing-required-param"))

    var bare_ct_src = (
        "def g[A: Int, B: Int = 3]() -> Int:\n"
        "    return A + B\n"
        "comptime X = g()\n"
    )
    var fid_bc = FileId.INVALID
    var ast_bc: UInt32 = 0
    var fdecl_bc = DeclId.INVALID
    var mscope_bc = ScopeId.INVALID
    var dm_bc_diag = DiagnosticEngine()
    var dm_bc = _setup_dm(
        dm_bc_diag,
        "r6_bare_ct.mojo",
        bare_ct_src,
        fid_bc,
        ast_bc,
        fdecl_bc,
        mscope_bc,
    )
    run_phase4_comptime_pass(dm_bc, dm_bc_diag, [fdecl_bc], List[String](), 128)
    assert_true(_has_diag_code(dm_bc_diag, "missing-required-param"))

    var rt_def_src = (
        "struct S[N: Int](Copyable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def f[N: Int](x: S[N] = S[5]()) -> Int:\n"
        "    return N\n"
        "def main():\n"
        "    _ = f()\n"
    )
    var fid_rd = FileId.INVALID
    var ast_rd: UInt32 = 0
    var fdecl_rd = DeclId.INVALID
    var mscope_rd = ScopeId.INVALID
    var dm_rd_diag = DiagnosticEngine()
    var dm_rd = _setup_dm(
        dm_rd_diag,
        "r6_rt_def.mojo",
        rt_def_src,
        fid_rd,
        ast_rd,
        fdecl_rd,
        mscope_rd,
    )
    run_phase4_comptime_pass(dm_rd, dm_rd_diag, [fdecl_rd], List[String](), 128)
    assert_equal(dm_rd_diag.committed_error_count(), 0)

    # 5. Struct subscript validation (PairBox)
    var sb_bogus_src = (
        "struct PairBox[A: AnyType, B: AnyType = Int]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = PairBox[Int, BOGUS=Int]\n"
    )
    var fid_sb = FileId.INVALID
    var ast_sb: UInt32 = 0
    var fdecl_sb = DeclId.INVALID
    var mscope_sb = ScopeId.INVALID
    var dm_sb_diag = DiagnosticEngine()
    var dm_sb = _setup_dm(
        dm_sb_diag,
        "r6_sb_bogus.mojo",
        sb_bogus_src,
        fid_sb,
        ast_sb,
        fdecl_sb,
        mscope_sb,
    )
    run_phase4_comptime_pass(dm_sb, dm_sb_diag, [fdecl_sb], List[String](), 128)
    assert_true(_has_diag_code(dm_sb_diag, "unexpected-keyword-param"))

    var sb_miss_src = (
        "struct PairBox[A: AnyType, B: AnyType = Int]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = PairBox[B=Int]\n"
    )
    var fid_sm = FileId.INVALID
    var ast_sm: UInt32 = 0
    var fdecl_sm = DeclId.INVALID
    var mscope_sm = ScopeId.INVALID
    var dm_sm_diag = DiagnosticEngine()
    var dm_sm = _setup_dm(
        dm_sm_diag,
        "r6_sb_miss.mojo",
        sb_miss_src,
        fid_sm,
        ast_sm,
        fdecl_sm,
        mscope_sm,
    )
    run_phase4_comptime_pass(dm_sm, dm_sm_diag, [fdecl_sm], List[String](), 128)
    assert_true(_has_diag_code(dm_sm_diag, "missing-required-param"))

    var sb_ok_src = (
        "struct MyInt:\n"
        "    pass\n"
        "struct PairBox[A: AnyType, B: AnyType = MyInt]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = PairBox[MyInt]\n"
    )
    var fid_so = FileId.INVALID
    var ast_so: UInt32 = 0
    var fdecl_so = DeclId.INVALID
    var mscope_so = ScopeId.INVALID
    var dm_so_diag = DiagnosticEngine()
    var dm_so = _setup_dm(
        dm_so_diag,
        "r6_sb_ok.mojo",
        sb_ok_src,
        fid_so,
        ast_so,
        fdecl_so,
        mscope_so,
    )
    run_phase4_comptime_pass(dm_so, dm_so_diag, [fdecl_so], List[String](), 128)
    assert_equal(dm_so_diag.committed_error_count(), 0)

    # 6. TypeList / ParameterList + unique opaque fallback non-aliasing
    var tl_src = (
        "trait MyMov:\n"
        "    pass\n"
        "struct A(MyMov):\n"
        "    pass\n"
        "struct B(MyMov):\n"
        "    pass\n"
        "def count_types[*Ts: MyMov]() -> Int:\n"
        "    comptime assert Ts.all_conforms_to[MyMov]()\n"
        "    return Ts.length\n"
        "def main():\n"
        "    comptime Ts = TypeList.of[Trait=MyMov, A, B]()\n"
        "    comptime Ps = ParameterList.of[type=Int, 10, 20, 30]()\n"
        "    comptime assert Ts.length == 2\n"
        "    comptime assert Ps.length == 3\n"
        "    comptime assert Ps[1] == 20\n"
        "    comptime assert unknown1() == 2\n"
        "    comptime assert unknown2() == 3\n"
        "    _ = count_types[A, B]()\n"
    )
    var fid_tl = FileId.INVALID
    var ast_tl: UInt32 = 0
    var fdecl_tl = DeclId.INVALID
    var mscope_tl = ScopeId.INVALID
    var dm_tl_diag = DiagnosticEngine()
    var dm_tl = _setup_dm(
        dm_tl_diag,
        "r6_typelist.mojo",
        tl_src,
        fid_tl,
        ast_tl,
        fdecl_tl,
        mscope_tl,
    )
    run_phase4_comptime_pass(dm_tl, dm_tl_diag, [fdecl_tl], List[String](), 128)
    assert_equal(dm_tl_diag.committed_error_count(), 0)

    # 7. Staged struct subscript specialization with _ and ... holes
    var staged_src = (
        "def depends_on_a[a: Int]() -> Int:\n"
        "    return a\n"
        "struct NestedDeps[a: Int, b: Int = depends_on_a[a]()]:\n"
        "    pass\n"
        "struct Nested3[a: Int, b: Int, c: Int]:\n"
        "    pass\n"
        "struct Gen3[a: Int, b: Int, *, c: Int = 30]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime P1 = NestedDeps[_]\n"
        "    comptime P1Concrete = P1[3]\n"
        "    comptime P2 = Nested3[5, _, _]\n"
        "    comptime P2b = P2[7, _]\n"
        "    comptime P2c = P2b[9]\n"
        "    comptime P3 = Gen3[1, ..., c=30]\n"
        "    comptime P3c = P3[2]\n"
    )
    var fid_st = FileId.INVALID
    var ast_st: UInt32 = 0
    var fdecl_st = DeclId.INVALID
    var mscope_st = ScopeId.INVALID
    var dm_st_diag = DiagnosticEngine()
    var dm_st = _setup_dm(
        dm_st_diag,
        "r6_staged_holes.mojo",
        staged_src,
        fid_st,
        ast_st,
        fdecl_st,
        mscope_st,
    )
    run_phase4_comptime_pass(dm_st, dm_st_diag, [fdecl_st], List[String](), 128)
    assert_equal(dm_st_diag.committed_error_count(), 0)


def test_m3b_r7_nan_div_staged_ellipsis_extra_sub_default_infer_and_mlir_type() raises:
    # Bug 1: FloatLiteral 0.0 / 0.0 -> NaN (no comptime-div-by-zero), NaN != NaN
    var nan_ok_src = (
        "def main():\n    comptime N = 0.0 / 0.0\n    comptime assert N != N\n"
    )
    var fid_n1 = FileId.INVALID
    var ast_n1: UInt32 = 0
    var fd_n1 = DeclId.INVALID
    var ms_n1 = ScopeId.INVALID
    var dm_n1_diag = DiagnosticEngine()
    var dm_n1 = _setup_dm(
        dm_n1_diag, "r7_nan_ok.mojo", nan_ok_src, fid_n1, ast_n1, fd_n1, ms_n1
    )
    run_phase4_comptime_pass(dm_n1, dm_n1_diag, [fd_n1], List[String](), 128)
    assert_equal(dm_n1_diag.committed_error_count(), 0)

    var nan_fail_src = (
        "def main():\n    comptime N = 0.0 / 0.0\n    comptime assert N == N\n"
    )
    var fid_n2 = FileId.INVALID
    var ast_n2: UInt32 = 0
    var fd_n2 = DeclId.INVALID
    var ms_n2 = ScopeId.INVALID
    var dm_n2_diag = DiagnosticEngine()
    var dm_n2 = _setup_dm(
        dm_n2_diag,
        "r7_nan_fail.mojo",
        nan_fail_src,
        fid_n2,
        ast_n2,
        fd_n2,
        ms_n2,
    )
    run_phase4_comptime_pass(dm_n2, dm_n2_diag, [fd_n2], List[String](), 128)
    assert_false(_has_diag_code(dm_n2_diag, "comptime-div-by-zero"))
    assert_true(_has_diag_code(dm_n2_diag, "comptime-assert-failed"))

    var fl_where_src = (
        "struct FloatLiteral:\n"
        "    pass\n"
        "def f[x: FloatLiteral]() where x == x:\n"
        "    pass\n"
        "def main():\n"
        "    f[1.0]()\n"
        "    f[0.0 / 0.0]()\n"
    )
    var fid_fw = FileId.INVALID
    var ast_fw: UInt32 = 0
    var fd_fw = DeclId.INVALID
    var ms_fw = ScopeId.INVALID
    var dm_fw_diag = DiagnosticEngine()
    var dm_fw = _setup_dm(
        dm_fw_diag,
        "r7_fl_where.mojo",
        fl_where_src,
        fid_fw,
        ast_fw,
        fd_fw,
        ms_fw,
    )
    dm_fw.pg.module_mounts[
        dm_fw.arenas.decls.get_entry(fd_fw).owner_module
    ] = String("std")
    run_phase4_comptime_pass(dm_fw, dm_fw_diag, [fd_fw], List[String](), 128)
    assert_equal(dm_fw_diag.committed_error_count(), 1)
    assert_true(_has_diag_code(dm_fw_diag, "where-violated"))

    # Bug 2 & Reviewer r6 Finding 2: trailing ... vs single-slot _
    var ell_ok_src = (
        "struct Nested3[A: Int, B: Int, C: Int]:\n"
        "    pass\n"
        "struct NestedDef[A: Int, B: Int, C: Int = 3]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime assert Nested3[5, ...][7, 9] == Nested3[5, 7, 9]\n"
        "    comptime assert Nested3[C=9, ...][5, 7] == Nested3[5, 7, 9]\n"
        "    comptime assert NestedDef[5, ...][7] == NestedDef[5, 7, 3]\n"
    )
    var fid_e1 = FileId.INVALID
    var ast_e1: UInt32 = 0
    var fd_e1 = DeclId.INVALID
    var ms_e1 = ScopeId.INVALID
    var dm_e1_diag = DiagnosticEngine()
    var dm_e1 = _setup_dm(
        dm_e1_diag, "r7_ell_ok.mojo", ell_ok_src, fid_e1, ast_e1, fd_e1, ms_e1
    )
    run_phase4_comptime_pass(dm_e1, dm_e1_diag, [fd_e1], List[String](), 128)
    assert_equal(dm_e1_diag.committed_error_count(), 0)

    var disc_fail_src = (
        "struct Nested3[A: Int, B: Int, C: Int]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = Nested3[5, _][7, 9]\n"
    )
    var fid_e2 = FileId.INVALID
    var ast_e2: UInt32 = 0
    var fd_e2 = DeclId.INVALID
    var ms_e2 = ScopeId.INVALID
    var dm_e2_diag = DiagnosticEngine()
    var dm_e2 = _setup_dm(
        dm_e2_diag,
        "r7_disc_fail.mojo",
        disc_fail_src,
        fid_e2,
        ast_e2,
        fd_e2,
        ms_e2,
    )
    run_phase4_comptime_pass(dm_e2, dm_e2_diag, [fd_e2], List[String](), 128)
    assert_true(_has_diag_code(dm_e2_diag, "missing-required-param"))

    # Bug 3: Extra subscript after all holes filled
    var extra_sub_src = (
        "struct Nested3[A: Int, B: Int, C: Int]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = Nested3[5, _, _][7, 8][9]\n"
    )
    var fid_es = FileId.INVALID
    var ast_es: UInt32 = 0
    var fd_es = DeclId.INVALID
    var ms_es = ScopeId.INVALID
    var dm_es_diag = DiagnosticEngine()
    var dm_es = _setup_dm(
        dm_es_diag,
        "r7_extra_sub.mojo",
        extra_sub_src,
        fid_es,
        ast_es,
        fd_es,
        ms_es,
    )
    run_phase4_comptime_pass(dm_es, dm_es_diag, [fd_es], List[String](), 128)
    assert_true(_has_diag_code(dm_es_diag, "invalid-param-args"))

    # Bug 4: Per-parameter runtime default inference
    var def_part_src = (
        "struct S[N: Int](Copyable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def f[N: Int, M: Int](x: S[N] = S[5]()) -> Int:\n"
        "    return N + M\n"
        "def main():\n"
        "    _ = f()\n"
    )
    var fid_d1 = FileId.INVALID
    var ast_d1: UInt32 = 0
    var fd_d1 = DeclId.INVALID
    var ms_d1 = ScopeId.INVALID
    var dm_d1_diag = DiagnosticEngine()
    var dm_d1 = _setup_dm(
        dm_d1_diag,
        "r7_def_part.mojo",
        def_part_src,
        fid_d1,
        ast_d1,
        fd_d1,
        ms_d1,
    )
    run_phase4_comptime_pass(dm_d1, dm_d1_diag, [fd_d1], List[String](), 128)
    assert_true(_has_diag_code(dm_d1_diag, "missing-required-param"))

    var def_none_src = (
        "def f[A: Int, B: Int](x: Int = 5) -> Int:\n"
        "    return A + B\n"
        "def main():\n"
        "    _ = f()\n"
    )
    var fid_d2 = FileId.INVALID
    var ast_d2: UInt32 = 0
    var fd_d2 = DeclId.INVALID
    var ms_d2 = ScopeId.INVALID
    var dm_d2_diag = DiagnosticEngine()
    var dm_d2 = _setup_dm(
        dm_d2_diag,
        "r7_def_none.mojo",
        def_none_src,
        fid_d2,
        ast_d2,
        fd_d2,
        ms_d2,
    )
    run_phase4_comptime_pass(dm_d2, dm_d2_diag, [fd_d2], List[String](), 128)
    assert_true(_has_diag_code(dm_d2_diag, "missing-required-param"))

    # Bug 5: __mlir_type.<bogus> emits invalid-mlir-type; __mlir_type.f64 passes
    var mlir_bad_src = "def main():\n    comptime T = __mlir_type.bogus\n"
    var fid_mb = FileId.INVALID
    var ast_mb: UInt32 = 0
    var fd_mb = DeclId.INVALID
    var ms_mb = ScopeId.INVALID
    var dm_mb_diag = DiagnosticEngine()
    var dm_mb = _setup_dm(
        dm_mb_diag,
        "r7_mlir_bad.mojo",
        mlir_bad_src,
        fid_mb,
        ast_mb,
        fd_mb,
        ms_mb,
    )
    run_phase4_comptime_pass(dm_mb, dm_mb_diag, [fd_mb], List[String](), 128)
    assert_true(_has_diag_code(dm_mb_diag, "invalid-mlir-type"))

    var mlir_ok_src = (
        "def main():\n"
        "    comptime T = __mlir_type.f64\n"
        "    comptime U = __mlir_type.none\n"
    )
    var fid_mo = FileId.INVALID
    var ast_mo: UInt32 = 0
    var fd_mo = DeclId.INVALID
    var ms_mo = ScopeId.INVALID
    var dm_mo_diag = DiagnosticEngine()
    var dm_mo = _setup_dm(
        dm_mo_diag, "r7_mlir_ok.mojo", mlir_ok_src, fid_mo, ast_mo, fd_mo, ms_mo
    )
    run_phase4_comptime_pass(dm_mo, dm_mo_diag, [fd_mo], List[String](), 128)
    assert_equal(dm_mo_diag.committed_error_count(), 0)


def test_m3b_r8_provenance_nan_assumptions_deducible_ellipsis_and_mlir() raises:
    # 1. Provenance scoping: non-std FloatLiteral does NOT spoof std.FloatLiteral
    var spoof_fl_src = (
        "struct FloatLiteral:\n"
        "    pass\n"
        "def f[x: FloatLiteral]() where x == x:\n"
        "    pass\n"
        "def main():\n"
        "    f[0.0 / 0.0]()\n"
    )
    var fid_sp = FileId.INVALID
    var ast_sp: UInt32 = 0
    var fd_sp = DeclId.INVALID
    var ms_sp = ScopeId.INVALID
    var dm_sp_diag = DiagnosticEngine()
    var dm_sp = _setup_dm(
        dm_sp_diag,
        "r8_spoof_fl.mojo",
        spoof_fl_src,
        fid_sp,
        ast_sp,
        fd_sp,
        ms_sp,
    )
    run_phase4_comptime_pass(dm_sp, dm_sp_diag, [fd_sp], List[String](), 128)
    assert_false(_has_diag_code(dm_sp_diag, "where-violated"))

    # 2. NaN assumptions: not (X < 0.0) on std FloatLiteral must NOT prove X >= 0.0
    var nan_neg_lt_src = (
        "struct FloatLiteral:\n"
        "    pass\n"
        "def f[X: FloatLiteral]() where not (X < 0.0):\n"
        "    comptime assert X >= 0.0\n"
        "def main():\n"
        "    f[0.0 / 0.0]()\n"
    )
    var fid_nl = FileId.INVALID
    var ast_nl: UInt32 = 0
    var fd_nl = DeclId.INVALID
    var ms_nl = ScopeId.INVALID
    var dm_nl_diag = DiagnosticEngine()
    var dm_nl = _setup_dm(
        dm_nl_diag,
        "r8_nan_neg_lt.mojo",
        nan_neg_lt_src,
        fid_nl,
        ast_nl,
        fd_nl,
        ms_nl,
    )
    dm_nl.pg.module_mounts[
        dm_nl.arenas.decls.get_entry(fd_nl).owner_module
    ] = String("std")
    run_phase4_comptime_pass(dm_nl, dm_nl_diag, [fd_nl], List[String](), 128)
    assert_true(_has_diag_code(dm_nl_diag, "comptime-assert-failed"))

    # 3. FloatLiteral /, //, % by 0.0 and -0.0 -> NaN
    var fl_ops_src = (
        "def main():\n"
        "    comptime assert (1.0 / 0.0) != (1.0 / 0.0)\n"
        "    comptime assert (1.0 / -0.0) != (1.0 / -0.0)\n"
        "    comptime assert (1.0 // 0.0) != (1.0 // 0.0)\n"
        "    comptime assert (1.0 % 0.0) != (1.0 % 0.0)\n"
        "    comptime assert not ((1.0 / 0.0) == (2.0 / 0.0))\n"
    )
    var fid_fo = FileId.INVALID
    var ast_fo: UInt32 = 0
    var fd_fo = DeclId.INVALID
    var ms_fo = ScopeId.INVALID
    var dm_fo_diag = DiagnosticEngine()
    var dm_fo = _setup_dm(
        dm_fo_diag, "r8_fl_ops.mojo", fl_ops_src, fid_fo, ast_fo, fd_fo, ms_fo
    )
    run_phase4_comptime_pass(dm_fo, dm_fo_diag, [fd_fo], List[String](), 128)
    assert_equal(dm_fo_diag.committed_error_count(), 0)

    # 4. Per-slot deducible inference: out arg, self-ref default, N + 1, Alias, *args
    var infer_fail_srcs: List[String] = [
        (
            "struct Box[N: Int]:\n"
            "    pass\n"
            "def f[N: Int](x: Box[N + 1]):\n"
            "    pass\n"
            "def main():\n"
            "    f(Box[5]())\n"
        ),
        (
            "struct Box[N: Int](Copyable, Deinitable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def f[N: Int](x: Box[N] = Box[N]()):\n"
            "    pass\n"
            "def main():\n"
            "    f()\n"
        ),
        (
            "struct Box[N: Int](Copyable, Deinitable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def f[N: Int](out x: Box[N]):\n"
            "    x = Box[N]()\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        (
            "struct Box[N: Int]:\n"
            "    pass\n"
            "def f[N: Int](*args: Box[N]):\n"
            "    pass\n"
            "def main():\n"
            "    f()\n"
        ),
    ]
    for ii in range(len(infer_fail_srcs)):
        var fid_i = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd_i = DeclId.INVALID
        var ms_i = ScopeId.INVALID
        var dm_i_diag = DiagnosticEngine()
        var dm_i = _setup_dm(
            dm_i_diag,
            "r8_infer_fail_" + String(ii) + ".mojo",
            infer_fail_srcs[ii],
            fid_i,
            ast_i,
            fd_i,
            ms_i,
        )
        run_phase4_comptime_pass(dm_i, dm_i_diag, [fd_i], List[String](), 128)
        assert_true(_has_diag_code(dm_i_diag, "missing-required-param"))

    var infer_ok_src = (
        "struct Box[N: Int, M: Int](Copyable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "comptime Alias[N: Int] = Box[N, 2]\n"
        "def f[N: Int](x: Alias[N]):\n"
        "    pass\n"
        "def g[N: Int](*args: Alias[N]):\n"
        "    pass\n"
        "def main():\n"
        "    f(Box[5, 2]())\n"
        "    g(Box[5, 2]())\n"
    )
    var fid_io = FileId.INVALID
    var ast_io: UInt32 = 0
    var fd_io = DeclId.INVALID
    var ms_io = ScopeId.INVALID
    var dm_io_diag = DiagnosticEngine()
    var dm_io = _setup_dm(
        dm_io_diag,
        "r8_infer_ok.mojo",
        infer_ok_src,
        fid_io,
        ast_io,
        fd_io,
        ms_io,
    )
    run_phase4_comptime_pass(dm_io, dm_io_diag, [fd_io], List[String](), 128)
    assert_equal(dm_io_diag.committed_error_count(), 0)

    # 5. Ellipsis ordering + variadic auto-close suppression
    var ell_bad_srcs: List[String] = [
        (
            "struct Nested3[A: Int, B: Int, C: Int]:\n"
            "    pass\n"
            "def main():\n"
            "    comptime T = Nested3[5, ..., 9]\n"
        ),
        (
            "struct Nested3[A: Int, B: Int, C: Int]:\n"
            "    pass\n"
            "def main():\n"
            "    comptime T = Nested3[5, ..., ...]\n"
        ),
        (
            "struct Nested3[A: Int, B: Int, C: Int]:\n"
            "    pass\n"
            "def main():\n"
            "    comptime T = Nested3[..., C=9, 5]\n"
        ),
    ]
    for ei in range(len(ell_bad_srcs)):
        var fid_e = FileId.INVALID
        var ast_e: UInt32 = 0
        var fd_e = DeclId.INVALID
        var ms_e = ScopeId.INVALID
        var dm_e_diag = DiagnosticEngine()
        var dm_e = _setup_dm(
            dm_e_diag,
            "r8_ell_bad_" + String(ei) + ".mojo",
            ell_bad_srcs[ei],
            fid_e,
            ast_e,
            fd_e,
            ms_e,
        )
        run_phase4_comptime_pass(dm_e, dm_e_diag, [fd_e], List[String](), 128)
        assert_true(_has_diag_code(dm_e_diag, "param-pos-after-ellipsis"))

    var var_ell_ok_src = (
        "struct V[A: Int, *Ts: AnyType]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = V[5, ...][__mlir_type.i64, __mlir_type.f64]\n"
    )
    var fid_vo = FileId.INVALID
    var ast_vo: UInt32 = 0
    var fd_vo = DeclId.INVALID
    var ms_vo = ScopeId.INVALID
    var dm_vo_diag = DiagnosticEngine()
    var dm_vo = _setup_dm(
        dm_vo_diag,
        "r8_var_ell_ok.mojo",
        var_ell_ok_src,
        fid_vo,
        ast_vo,
        fd_vo,
        ms_vo,
    )
    run_phase4_comptime_pass(dm_vo, dm_vo_diag, [fd_vo], List[String](), 128)
    assert_equal(dm_vo_diag.committed_error_count(), 0)

    # 6. __mlir_type validation (widths & subscripted fragments)
    var mlir_fail_srcs: List[String] = [
        "def main():\n    comptime T = __mlir_type.i16777216\n",
        "def main():\n    comptime T = __mlir_type[]\n",
        "def main():\n    comptime T = __mlir_type[`!pop.scalar<si64>`]\n",
        (
            "def main():\n    comptime T = __mlir_type[`!kgen.bogus<`,"
            " __mlir_type.i64, `>`]\n"
        ),
    ]
    for mi in range(len(mlir_fail_srcs)):
        var fid_m = FileId.INVALID
        var ast_m: UInt32 = 0
        var fd_m = DeclId.INVALID
        var ms_m = ScopeId.INVALID
        var dm_m_diag = DiagnosticEngine()
        var dm_m = _setup_dm(
            dm_m_diag,
            "r8_mlir_fail_" + String(mi) + ".mojo",
            mlir_fail_srcs[mi],
            fid_m,
            ast_m,
            fd_m,
            ms_m,
        )
        run_phase4_comptime_pass(dm_m, dm_m_diag, [fd_m], List[String](), 128)
        assert_true(_has_diag_code(dm_m_diag, "invalid-mlir-type"))


def test_m3b_r9_list_comptime_for_float_literal_and_dynamic_mlir() raises:
    # 1. comptime for over [...] list literals & alias
    var list_ok_src = (
        "def main():\n"
        "    comptime dts = [10, 20, 30]\n"
        "    comptime for x in dts:\n"
        "        comptime assert x >= 10\n"
        "    comptime for p in [[1, 2], [3, 4]]:\n"
        "        comptime assert p[0] < p[1]\n"
        "    comptime for a, b in [[1, 2], [3, 4]]:\n"
        "        comptime assert a + 1 == b\n"
    )
    var fid_lo = FileId.INVALID
    var ast_lo: UInt32 = 0
    var fd_lo = DeclId.INVALID
    var ms_lo = ScopeId.INVALID
    var dm_lo_diag = DiagnosticEngine()
    var dm_lo = _setup_dm(
        dm_lo_diag, "r9_list_ok.mojo", list_ok_src, fid_lo, ast_lo, fd_lo, ms_lo
    )
    run_phase4_comptime_pass(dm_lo, dm_lo_diag, [fd_lo], List[String](), 128)
    assert_equal(dm_lo_diag.committed_error_count(), 0)

    var list_fail_src = (
        "def main():\n"
        "    comptime for x in [1, 2]:\n"
        "        comptime assert x == 999\n"
    )
    var fid_lf = FileId.INVALID
    var ast_lf: UInt32 = 0
    var fd_lf = DeclId.INVALID
    var ms_lf = ScopeId.INVALID
    var dm_lf_diag = DiagnosticEngine()
    var dm_lf = _setup_dm(
        dm_lf_diag,
        "r9_list_fail.mojo",
        list_fail_src,
        fid_lf,
        ast_lf,
        fd_lf,
        ms_lf,
    )
    run_phase4_comptime_pass(dm_lf, dm_lf_diag, [fd_lf], List[String](), 128)
    assert_true(_has_diag_code(dm_lf_diag, "comptime-assert-failed"))

    var tuple_fail_src = (
        "def main():\n    comptime for x in (1, 2):\n        pass\n"
    )
    var fid_tf = FileId.INVALID
    var ast_tf: UInt32 = 0
    var fd_tf = DeclId.INVALID
    var ms_tf = ScopeId.INVALID
    var dm_tf_diag = DiagnosticEngine()
    var dm_tf = _setup_dm(
        dm_tf_diag,
        "r9_tuple_fail.mojo",
        tuple_fail_src,
        fid_tf,
        ast_tf,
        fd_tf,
        ms_tf,
    )
    run_phase4_comptime_pass(dm_tf, dm_tf_diag, [fd_tf], List[String](), 128)
    assert_true(_has_diag_code(dm_tf_diag, "invalid-comptime-iter"))

    var empty_list_src = (
        "def main():\n    comptime for x in []:\n        pass\n"
    )
    var fid_ef = FileId.INVALID
    var ast_ef: UInt32 = 0
    var fd_ef = DeclId.INVALID
    var ms_ef = ScopeId.INVALID
    var dm_ef_diag = DiagnosticEngine()
    var dm_ef = _setup_dm(
        dm_ef_diag,
        "r9_empty_list.mojo",
        empty_list_src,
        fid_ef,
        ast_ef,
        fd_ef,
        ms_ef,
    )
    run_phase4_comptime_pass(dm_ef, dm_ef_diag, [fd_ef], List[String](), 128)
    assert_true(_has_diag_code(dm_ef_diag, "invalid-comptime-iter"))

    # 2. Dynamic __mlir_type validation & !kgen.none<1>
    var mlir_ok_src = (
        "def main():\n"
        "    comptime T0 = __mlir_type.`!kgen.none<1>`\n"
        "    comptime T1 = __mlir_type[`!kgen.none<1>`]\n"
        "    comptime T2 = __mlir_type[`vector<4 x `, __mlir_type.f32, `>`]\n"
    )
    var fid_mo = FileId.INVALID
    var ast_mo: UInt32 = 0
    var fd_mo = DeclId.INVALID
    var ms_mo = ScopeId.INVALID
    var dm_mo_diag = DiagnosticEngine()
    var dm_mo = _setup_dm(
        dm_mo_diag, "r9_mlir_ok.mojo", mlir_ok_src, fid_mo, ast_mo, fd_mo, ms_mo
    )
    run_phase4_comptime_pass(dm_mo, dm_mo_diag, [fd_mo], List[String](), 128)
    assert_equal(dm_mo_diag.committed_error_count(), 0)

    var mlir_bad_src = (
        "struct Dummy:\n    pass\n"
        "def main():\n"
        "    comptime T = __mlir_type[`vector<4 x `, Dummy, `>`]\n"
    )
    var fid_mb = FileId.INVALID
    var ast_mb: UInt32 = 0
    var fd_mb = DeclId.INVALID
    var ms_mb = ScopeId.INVALID
    var dm_mb_diag = DiagnosticEngine()
    var dm_mb = _setup_dm(
        dm_mb_diag,
        "r9_mlir_bad.mojo",
        mlir_bad_src,
        fid_mb,
        ast_mb,
        fd_mb,
        ms_mb,
    )
    run_phase4_comptime_pass(dm_mb, dm_mb_diag, [fd_mb], List[String](), 128)
    assert_true(_has_diag_code(dm_mb_diag, "invalid-mlir-type"))


def test_m3b_r10_concrete_where_tuple_arity_list_and_mlir() raises:
    # 1. Bug 2: FloatLiteral.is_nan() where constraint on concrete call
    var fl_pos_src = (
        "struct FloatLiteral:\n"
        "    pass\n"
        "def f[x: FloatLiteral]() where x.is_nan():\n"
        "    pass\n"
        "def main():\n"
        "    f[0.0 / 0.0]()\n"
    )
    var fid_fp = FileId.INVALID
    var ast_fp: UInt32 = 0
    var fd_fp = DeclId.INVALID
    var ms_fp = ScopeId.INVALID
    var dm_fp_diag = DiagnosticEngine()
    var dm_fp = _setup_dm(
        dm_fp_diag, "r10_fl_pos.mojo", fl_pos_src, fid_fp, ast_fp, fd_fp, ms_fp
    )
    dm_fp.pg.module_mounts[
        dm_fp.arenas.decls.get_entry(fd_fp).owner_module
    ] = String("std")
    run_phase4_comptime_pass(dm_fp, dm_fp_diag, [fd_fp], List[String](), 128)
    assert_equal(dm_fp_diag.committed_error_count(), 0)

    var fl_neg_src = (
        "struct FloatLiteral:\n"
        "    pass\n"
        "def f[x: FloatLiteral]() where x.is_nan():\n"
        "    pass\n"
        "def main():\n"
        "    f[1.0]()\n"
    )
    var fid_fn = FileId.INVALID
    var ast_fn: UInt32 = 0
    var fd_fn = DeclId.INVALID
    var ms_fn = ScopeId.INVALID
    var dm_fn_diag = DiagnosticEngine()
    var dm_fn = _setup_dm(
        dm_fn_diag, "r10_fl_neg.mojo", fl_neg_src, fid_fn, ast_fn, fd_fn, ms_fn
    )
    dm_fn.pg.module_mounts[
        dm_fn.arenas.decls.get_entry(fd_fn).owner_module
    ] = String("std")
    run_phase4_comptime_pass(dm_fn, dm_fn_diag, [fd_fn], List[String](), 128)
    assert_true(_has_diag_code(dm_fn_diag, "where-violated"))

    # 2. Bug 4: comptime for tuple arity mismatch, scalar unpack, List[Int]([...])
    var arity_src = (
        "def main():\n    comptime for x, y, z in [(1, 2)]:\n        pass\n"
    )
    var fid_ar = FileId.INVALID
    var ast_ar: UInt32 = 0
    var fd_ar = DeclId.INVALID
    var ms_ar = ScopeId.INVALID
    var dm_ar_diag = DiagnosticEngine()
    var dm_ar = _setup_dm(
        dm_ar_diag, "r10_arity.mojo", arity_src, fid_ar, ast_ar, fd_ar, ms_ar
    )
    run_phase4_comptime_pass(dm_ar, dm_ar_diag, [fd_ar], List[String](), 128)
    assert_true(_has_diag_code(dm_ar_diag, "comptime-unpack-arity"))

    var scalar_src = (
        "def main():\n    comptime for x, y in [1, 2]:\n        pass\n"
    )
    var fid_sc = FileId.INVALID
    var ast_sc: UInt32 = 0
    var fd_sc = DeclId.INVALID
    var ms_sc = ScopeId.INVALID
    var dm_sc_diag = DiagnosticEngine()
    var dm_sc = _setup_dm(
        dm_sc_diag, "r10_scalar.mojo", scalar_src, fid_sc, ast_sc, fd_sc, ms_sc
    )
    run_phase4_comptime_pass(dm_sc, dm_sc_diag, [fd_sc], List[String](), 128)
    assert_true(_has_diag_code(dm_sc_diag, "comptime-unpack-type"))

    var list_pos_src = (
        "def main():\n"
        "    comptime for x in List[Int]([1, 2]):\n"
        "        comptime assert x > 0\n"
    )
    var fid_lp = FileId.INVALID
    var ast_lp: UInt32 = 0
    var fd_lp = DeclId.INVALID
    var ms_lp = ScopeId.INVALID
    var dm_lp_diag = DiagnosticEngine()
    var dm_lp = _setup_dm(
        dm_lp_diag,
        "r10_list_pos.mojo",
        list_pos_src,
        fid_lp,
        ast_lp,
        fd_lp,
        ms_lp,
    )
    run_phase4_comptime_pass(dm_lp, dm_lp_diag, [fd_lp], List[String](), 128)
    assert_equal(dm_lp_diag.committed_error_count(), 0)

    var list_neg_src = (
        "def main():\n"
        "    comptime for x in List[Int]([1, 2]):\n"
        "        comptime assert x == 99\n"
    )
    var fid_ln = FileId.INVALID
    var ast_ln: UInt32 = 0
    var fd_ln = DeclId.INVALID
    var ms_ln = ScopeId.INVALID
    var dm_ln_diag = DiagnosticEngine()
    var dm_ln = _setup_dm(
        dm_ln_diag,
        "r10_list_neg.mojo",
        list_neg_src,
        fid_ln,
        ast_ln,
        fd_ln,
        ms_ln,
    )
    run_phase4_comptime_pass(dm_ln, dm_ln_diag, [fd_ln], List[String](), 128)
    assert_true(_has_diag_code(dm_ln_diag, "comptime-assert-failed"))

    # 3. Bug 5: comptime alias N = 42 rejected in !kgen.pointer<N> while comptime T = Int allowed
    var ptr_ok_src = (
        "struct Dummy:\n    pass\n"
        "comptime T = Dummy\n"
        "def f(x: __mlir_type[`!kgen.pointer<`, T, `>`]):\n"
        "    pass\n"
    )
    var fid_po = FileId.INVALID
    var ast_po: UInt32 = 0
    var fd_po = DeclId.INVALID
    var ms_po = ScopeId.INVALID
    var dm_po_diag = DiagnosticEngine()
    var dm_po = _setup_dm(
        dm_po_diag, "r10_ptr_ok.mojo", ptr_ok_src, fid_po, ast_po, fd_po, ms_po
    )
    run_phase4_comptime_pass(dm_po, dm_po_diag, [fd_po], List[String](), 128)
    assert_equal(dm_po_diag.committed_error_count(), 0)

    var ptr_bad_src = (
        "comptime N = 42\n"
        "def f(x: __mlir_type[`!kgen.pointer<`, N, `>`]):\n"
        "    pass\n"
    )
    var fid_pb = FileId.INVALID
    var ast_pb: UInt32 = 0
    var fd_pb = DeclId.INVALID
    var ms_pb = ScopeId.INVALID
    var dm_pb_diag = DiagnosticEngine()
    var dm_pb = _setup_dm(
        dm_pb_diag,
        "r10_ptr_bad.mojo",
        ptr_bad_src,
        fid_pb,
        ast_pb,
        fd_pb,
        ms_pb,
    )
    run_phase4_comptime_pass(dm_pb, dm_pb_diag, [fd_pb], List[String](), 128)
    assert_true(_has_diag_code(dm_pb_diag, "invalid-mlir-type"))

    var empty_sub_bad_src = (
        "struct Nested2[A: Int, B: Int]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime T = Nested2[1, 2][]\n"
    )
    var fid_es = FileId.INVALID
    var ast_es: UInt32 = 0
    var fd_es = DeclId.INVALID
    var ms_es = ScopeId.INVALID
    var dm_es_diag = DiagnosticEngine()
    var dm_es = _setup_dm(
        dm_es_diag,
        "r10_empty_sub_bad.mojo",
        empty_sub_bad_src,
        fid_es,
        ast_es,
        fd_es,
        ms_es,
    )
    run_phase4_comptime_pass(dm_es, dm_es_diag, [fd_es], List[String](), 128)
    assert_true(_has_diag_code(dm_es_diag, "invalid-param-args"))


def test_m3b_r11_diamond_dag30_wildcard_arity_mlir_and_list_shadow() raises:
    # 1. Bug 1: Untyped 30-level arithmetic diamond DAG (forward + reverse) & cycle detection
    var fwd_src = String("comptime L0 = 1\n")
    for i in range(1, 31):
        fwd_src += (
            "comptime L"
            + String(i)
            + " = L"
            + String(i - 1)
            + " + L"
            + String(i - 1)
            + "\n"
        )
    fwd_src += "def main():\n    comptime assert L30 == 1073741824\n"
    var fid_df = FileId.INVALID
    var ast_df: UInt32 = 0
    var fd_df = DeclId.INVALID
    var ms_df = ScopeId.INVALID
    var dm_df_diag = DiagnosticEngine()
    var dm_df = _setup_dm(
        dm_df_diag, "r11_dag30_fwd.mojo", fwd_src, fid_df, ast_df, fd_df, ms_df
    )
    run_phase4_comptime_pass(dm_df, dm_df_diag, [fd_df], List[String](), 128)
    assert_equal(dm_df_diag.committed_error_count(), 0)

    var rev_src = String("")
    var ri = 30
    while ri >= 1:
        rev_src += (
            "comptime L"
            + String(ri)
            + " = L"
            + String(ri - 1)
            + " + L"
            + String(ri - 1)
            + "\n"
        )
        ri -= 1
    rev_src += (
        "comptime L0 = 1\ndef main():\n    comptime assert L30 == 1073741824\n"
    )
    var fid_dr = FileId.INVALID
    var ast_dr: UInt32 = 0
    var fd_dr = DeclId.INVALID
    var ms_dr = ScopeId.INVALID
    var dm_dr_diag = DiagnosticEngine()
    var dm_dr = _setup_dm(
        dm_dr_diag, "r11_dag30_rev.mojo", rev_src, fid_dr, ast_dr, fd_dr, ms_dr
    )
    run_phase4_comptime_pass(dm_dr, dm_dr_diag, [fd_dr], List[String](), 128)
    assert_equal(dm_dr_diag.committed_error_count(), 0)

    var cyc_src = (
        "comptime CycA = CycB\ncomptime CycB = CycA\ndef main():\n    pass\n"
    )
    var fid_cy = FileId.INVALID
    var ast_cy: UInt32 = 0
    var fd_cy = DeclId.INVALID
    var ms_cy = ScopeId.INVALID
    var dm_cy_diag = DiagnosticEngine()
    var dm_cy = _setup_dm(
        dm_cy_diag, "r11_dag_cyc.mojo", cyc_src, fid_cy, ast_cy, fd_cy, ms_cy
    )
    run_phase4_comptime_pass(dm_cy, dm_cy_diag, [fd_cy], List[String](), 128)
    assert_true(dm_cy_diag.committed_error_count() > 0)

    # 2. Bug 4: comptime for wildcard _ unpacking arity and positive variants
    var wild_bad_cases: List[String] = [
        "def main():\n    comptime for _, _ in [(1, 2, 3)]:\n        pass\n",
        "def main():\n    comptime for x, _ in [(1, 2, 3)]:\n        pass\n",
    ]
    for i in range(len(wild_bad_cases)):
        var fid_wb = FileId.INVALID
        var ast_wb: UInt32 = 0
        var fd_wb = DeclId.INVALID
        var ms_wb = ScopeId.INVALID
        var dm_wb_diag = DiagnosticEngine()
        var dm_wb = _setup_dm(
            dm_wb_diag,
            "r11_wild_bad_" + String(i) + ".mojo",
            wild_bad_cases[i],
            fid_wb,
            ast_wb,
            fd_wb,
            ms_wb,
        )
        run_phase4_comptime_pass(
            dm_wb, dm_wb_diag, [fd_wb], List[String](), 128
        )
        assert_true(_has_diag_code(dm_wb_diag, "comptime-unpack-arity"))

    var wild_ok_src = (
        "comptime _, ALIAS_Y = (10, 20)\n"
        "def main():\n"
        "    comptime assert ALIAS_Y == 20\n"
        "    comptime for _, _ in [(1, 2)]:\n"
        "        pass\n"
        "    comptime for x, _ in [(1, 2)]:\n"
        "        comptime assert x == 1\n"
        "    comptime for _, y in [(1, 2)]:\n"
        "        comptime assert y == 2\n"
    )
    var fid_wo = FileId.INVALID
    var ast_wo: UInt32 = 0
    var fd_wo = DeclId.INVALID
    var ms_wo = ScopeId.INVALID
    var dm_wo_diag = DiagnosticEngine()
    var dm_wo = _setup_dm(
        dm_wo_diag,
        "r11_wild_ok.mojo",
        wild_ok_src,
        fid_wo,
        ast_wo,
        fd_wo,
        ms_wo,
    )
    run_phase4_comptime_pass(dm_wo, dm_wo_diag, [fd_wo], List[String](), 128)
    assert_equal(dm_wo_diag.committed_error_count(), 0)

    # 3. Bug 5: computed IntLiteral aliases in dynamic __mlir_type vs valid stdlib forms
    var mlir_bad_cases: List[String] = [
        (
            "comptime N = 40 + 2\n"
            "def f(x: __mlir_type[`!kgen.pointer<`, N, `>`]):\n"
            "    pass\n"
        ),
        (
            "comptime N = 2 + 2\n"
            "def f(x: __mlir_type[`vector<`, N, ` x f32>`]):\n"
            "    pass\n"
        ),
        (
            "comptime A = 40 + 2\n"
            "comptime B = A\n"
            "def f(x: __mlir_type[`!kgen.pointer<`, B, `>`]):\n"
            "    pass\n"
        ),
    ]
    for i in range(len(mlir_bad_cases)):
        var fid_mb = FileId.INVALID
        var ast_mb: UInt32 = 0
        var fd_mb = DeclId.INVALID
        var ms_mb = ScopeId.INVALID
        var dm_mb_diag = DiagnosticEngine()
        var dm_mb = _setup_dm(
            dm_mb_diag,
            "r11_mlir_bad_" + String(i) + ".mojo",
            mlir_bad_cases[i],
            fid_mb,
            ast_mb,
            fd_mb,
            ms_mb,
        )
        run_phase4_comptime_pass(
            dm_mb, dm_mb_diag, [fd_mb], List[String](), 128
        )
        assert_true(_has_diag_code(dm_mb_diag, "invalid-mlir-type"))

    var mlir_ok_src = (
        "struct Dummy:\n    pass\ncomptime T = Dummy\ndef f(x:"
        " __mlir_type[`!kgen.pointer<`, T, `>`]):\n    pass\nstruct S[length:"
        " Int, dtype: DType]:\n    var v: __mlir_type[`!kgen.simd<`,"
        " Self.length._mlir_value, `, `, Self.dtype._mlir_value, `>`]\nstruct"
        " A[Elem: AnyType, size: Int]:\n    var v: __mlir_type[`!pop.array<`,"
        " Self.size.__mlir_index__(), `, `, Self.Elem, `>`]\n"
    )
    var fid_mo = FileId.INVALID
    var ast_mo: UInt32 = 0
    var fd_mo = DeclId.INVALID
    var ms_mo = ScopeId.INVALID
    var dm_mo_diag = DiagnosticEngine()
    var dm_mo = _setup_dm(
        dm_mo_diag,
        "r11_mlir_ok.mojo",
        mlir_ok_src,
        fid_mo,
        ast_mo,
        fd_mo,
        ms_mo,
    )
    run_phase4_comptime_pass(dm_mo, dm_mo_diag, [fd_mo], List[String](), 128)
    assert_equal(dm_mo_diag.committed_error_count(), 0)

    # 4. Caveat #2: User-defined struct List does not hit std.List comptime shortcut
    var list_shadow_src = (
        "struct List[T: AnyType]:\n"
        "    pass\n"
        "def main():\n"
        "    comptime for x in List[Int]():\n"
        "        pass\n"
    )
    var fid_ls = FileId.INVALID
    var ast_ls: UInt32 = 0
    var fd_ls = DeclId.INVALID
    var ms_ls = ScopeId.INVALID
    var dm_ls_diag = DiagnosticEngine()
    var dm_ls = _setup_dm(
        dm_ls_diag,
        "r11_list_shadow.mojo",
        list_shadow_src,
        fid_ls,
        ast_ls,
        fd_ls,
        ms_ls,
    )
    run_phase4_comptime_pass(dm_ls, dm_ls_diag, [fd_ls], List[String](), 128)
    assert_equal(dm_ls_diag.committed_error_count(), 0)


def test_m3b_r12_nested_tuples_struct_methods_origin_type_and_comptime_if_where() raises:
    # 1. Bug 1: Nested tuple destructuring + empty List[Tuple[...]]() arity
    var b1_pos_srcs: List[String] = [
        (
            "def main():\n"
            "    comptime for x, (y, z) in [(1, (2, 3))]:\n"
            "        comptime assert x + y + z == 6\n"
            "    comptime for (a, b), c in [((4, 5), 6)]:\n"
            "        comptime assert a + b + c == 15\n"
            "    comptime for p, (_, q) in [(10, (20, 30))]:\n"
            "        comptime assert p + q == 40\n"
            "    comptime x2, (y2, z2) = (1, (2, 3))\n"
            "    comptime assert x2 == 1 and y2 == 2 and z2 == 3\n"
        ),
        (
            "comptime MX, (MY, MZ) = (7, (8, 9))\n"
            "def main():\n"
            "    comptime assert MX == 7 and MY == 8 and MZ == 9\n"
        ),
    ]
    for i in range(len(b1_pos_srcs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r12_b1_pos_" + String(i) + ".mojo",
            b1_pos_srcs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_equal(dm_diag.committed_error_count(), 0)

    var b1_arity_srcs: List[String] = [
        "def main():\n    comptime x, y, z = (1, 2)\n",
        (
            "def main():\n"
            "    comptime for x, (y, z) in [(1, (2, 3, 4))]:\n"
            "        pass\n"
        ),
        (
            "def main():\n"
            "    comptime for (a, b), c in [((1, 2, 3), 4)]:\n"
            "        pass\n"
        ),
    ]
    for i in range(len(b1_arity_srcs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r12_b1_arity_" + String(i) + ".mojo",
            b1_arity_srcs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-unpack-arity"))

    var b1_type_srcs: List[String] = [
        "def main():\n    comptime x, y = 1\n",
        "def main():\n    comptime for x, (y, z) in [(1, 2)]:\n        pass\n",
    ]
    for i in range(len(b1_type_srcs)):
        var fid_bt = FileId.INVALID
        var ast_bt: UInt32 = 0
        var fd_bt = DeclId.INVALID
        var ms_bt = ScopeId.INVALID
        var dm_bt_diag = DiagnosticEngine()
        var dm_bt = _setup_dm(
            dm_bt_diag,
            "r12_b1_type_" + String(i) + ".mojo",
            b1_type_srcs[i],
            fid_bt,
            ast_bt,
            fd_bt,
            ms_bt,
        )
        run_phase4_comptime_pass(
            dm_bt, dm_bt_diag, [fd_bt], List[String](), 128
        )
        assert_true(_has_diag_code(dm_bt_diag, "comptime-unpack-type"))

    var b1_bind_neg = (
        "comptime X, (Y, Z) = (1, (2, 3))\n"
        "def main():\n"
        "    comptime assert Z == 999\n"
    )
    var fid_bn = FileId.INVALID
    var ast_bn: UInt32 = 0
    var fd_bn = DeclId.INVALID
    var ms_bn = ScopeId.INVALID
    var dm_bn_diag = DiagnosticEngine()
    var dm_bn = _setup_dm(
        dm_bn_diag,
        "r12_b1_bind_neg.mojo",
        b1_bind_neg,
        fid_bn,
        ast_bn,
        fd_bn,
        ms_bn,
    )
    run_phase4_comptime_pass(dm_bn, dm_bn_diag, [fd_bn], List[String](), 128)
    assert_true(_has_diag_code(dm_bn_diag, "comptime-assert-failed"))

    # 2. Bug 2: .mojo parameterized struct methods & comptime evaluation
    var b2_struct_header = (
        "struct LocalBox[A: Int](Copyable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @staticmethod\n"
        "    def m_eq[B: Int]():\n"
        "        comptime assert Self.A > 0\n"
        "        comptime assert B > 0\n"
        "    @staticmethod\n"
        "    def m_lt():\n"
        "        comptime assert Self.A > 10\n"
        "    @staticmethod\n"
        "    def m_where[B: Int]() where Self.A > 0 and B > 0:\n"
        "        pass\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct MathBox[N: Int]:\n"
        "    @staticmethod\n"
        "    def val() -> Int:\n"
        "        return Self.N * 2\n"
    )
    var b2_assert_negs: List[String] = [
        b2_struct_header + "def main():\n    LocalBox[0].m_eq[1]()\n",
        b2_struct_header + "def main():\n    LocalBox[1].m_eq[0]()\n",
        b2_struct_header + "def main():\n    LocalBox[5].m_lt()\n",
        b2_struct_header + "def main():\n    LocalBox[0]().m_inst()\n",
        (
            b2_struct_header
            + "comptime V = MathBox[5].val()\ndef main():\n    comptime"
            " assert V"
            " == 999\n"
        ),
    ]
    for i in range(len(b2_assert_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r12_b2_neg_" + String(i) + ".mojo",
            b2_assert_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-assert-failed"))

    var b2_where_neg = (
        b2_struct_header + "def main():\n    LocalBox[0].m_where[1]()\n"
    )
    var fid_bw = FileId.INVALID
    var ast_bw: UInt32 = 0
    var fd_bw = DeclId.INVALID
    var ms_bw = ScopeId.INVALID
    var dm_bw_diag = DiagnosticEngine()
    var dm_bw = _setup_dm(
        dm_bw_diag,
        "r12_b2_where_neg.mojo",
        b2_where_neg,
        fid_bw,
        ast_bw,
        fd_bw,
        ms_bw,
    )
    run_phase4_comptime_pass(dm_bw, dm_bw_diag, [fd_bw], List[String](), 128)
    assert_true(_has_diag_code(dm_bw_diag, "where-violated"))

    var b2_pos = (
        b2_struct_header
        + "comptime V = MathBox[5].val()\n"
        "struct Vec[N: Int]:\n"
        "    pass\n"
        "struct GenM[N: Int](Copyable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def f(self, v: Vec[Self.N]):\n"
        "        pass\n"
        "def rt_ok[M: Int](s: GenM[M], v: Vec[M]):\n"
        "    s.f(v)\n"
        "def main():\n"
        "    LocalBox[2].m_eq[3]()\n"
        "    LocalBox[11].m_lt()\n"
        "    LocalBox[1].m_where[1]()\n"
        "    LocalBox[1]().m_inst()\n"
        "    comptime assert V == 10\n"
    )
    var fid_bp = FileId.INVALID
    var ast_bp: UInt32 = 0
    var fd_bp = DeclId.INVALID
    var ms_bp = ScopeId.INVALID
    var dm_bp_diag = DiagnosticEngine()
    var dm_bp = _setup_dm(
        dm_bp_diag, "r12_b2_pos.mojo", b2_pos, fid_bp, ast_bp, fd_bp, ms_bp
    )
    run_phase4_comptime_pass(dm_bp, dm_bp_diag, [fd_bp], List[String](), 128)
    assert_equal(dm_bp_diag.committed_error_count(), 0)

    # 3. Bug 4: Parametric comptime if committing refuted where-violated
    var b4_neg_srcs: List[String] = [
        (
            "def need_pos[K: Int]() where K > 0:\n"
            "    pass\n"
            "def f[n: Int]():\n"
            "    comptime if n > 0:\n"
            "        pass\n"
            "    else:\n"
            "        need_pos[n]()\n"
        ),
        (
            "def need_pos[K: Int]() where K > 0:\n"
            "    pass\n"
            "def f[n: Int]():\n"
            "    comptime if n > 0:\n"
            "        pass\n"
            "    else:\n"
            "        need_pos[n]()\n"
            "def main():\n"
            "    f[1]()\n"
        ),
        (
            "def need_neg[K: Int]() where K < 0:\n"
            "    pass\n"
            "def f[n: Int]():\n"
            "    comptime if n > 0:\n"
            "        need_neg[n]()\n"
        ),
        (
            "def need_pos[K: Int]() where K > 0:\n"
            "    pass\n"
            "def f[n: Int]():\n"
            "    comptime __guard n > 0 else:\n"
            "        need_pos[n]()\n"
            "        return\n"
        ),
    ]
    for i in range(len(b4_neg_srcs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r12_b4_neg_" + String(i) + ".mojo",
            b4_neg_srcs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "where-violated"))

    var b4_pos_src = (
        "def need_pos[K: Int]() where K > 0:\n"
        "    pass\n"
        "def f_ok[n: Int]():\n"
        "    comptime if n > 0:\n"
        "        need_pos[n]()\n"
        "def f_spec[n: Int]():\n"
        "    comptime if n > 0:\n"
        "        comptime assert n > 10\n"
        "def main():\n"
        "    f_ok[1]()\n"
        "    f_spec[20]()\n"
    )
    var fid_4p = FileId.INVALID
    var ast_4p: UInt32 = 0
    var fd_4p = DeclId.INVALID
    var ms_4p = ScopeId.INVALID
    var dm_4p_diag = DiagnosticEngine()
    var dm_4p = _setup_dm(
        dm_4p_diag, "r12_b4_pos.mojo", b4_pos_src, fid_4p, ast_4p, fd_4p, ms_4p
    )
    run_phase4_comptime_pass(dm_4p, dm_4p_diag, [fd_4p], List[String](), 128)
    assert_equal(dm_4p_diag.committed_error_count(), 0)


def test_m3b_r13_defaulted_struct_params_comptime_var_instances_field_rt_and_mod_wildcard() raises:
    # 1. Bug A: Defaulted struct parameters in _resolve_attr_callee
    var def_header = (
        "struct DefBox[A: Int = 0](ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @staticmethod\n"
        "    def m[B: Int]():\n"
        "        comptime assert Self.A > 0\n"
        "        comptime assert B > 0\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct DefBox2[A: Int, B: Int = 0](ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @staticmethod\n"
        "    def m():\n"
        "        comptime assert Self.B > 0\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.B > 0\n"
    )
    var bug_a_negs: List[String] = [
        def_header + "def main():\n    DefBox.m[1]()\n",
        def_header + "def main():\n    DefBox().m_inst()\n",
        def_header + "def main():\n    DefBox2[1].m()\n",
        def_header + "def main():\n    DefBox2[1]().m_inst()\n",
    ]
    for i in range(len(bug_a_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r13_bug_a_neg_" + String(i) + ".mojo",
            bug_a_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-assert-failed"))

    var bug_a_pos = (
        def_header
        + "struct ReqBox[A: Int](ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @staticmethod\n"
        "    def m():\n"
        "        comptime assert Self.A > 0\n"
        "def rt_unsub(x: ReqBox):\n"
        "    x.m()\n"
        "def main():\n"
        "    DefBox[1].m[1]()\n"
        "    DefBox[1]().m_inst()\n"
        "    DefBox2[1, 1].m()\n"
        "    DefBox2[1, 1]().m_inst()\n"
    )
    var fid_ap = FileId.INVALID
    var ast_ap: UInt32 = 0
    var fd_ap = DeclId.INVALID
    var ms_ap = ScopeId.INVALID
    var dm_ap_diag = DiagnosticEngine()
    var dm_ap = _setup_dm(
        dm_ap_diag,
        "r13_bug_a_pos.mojo",
        bug_a_pos,
        fid_ap,
        ast_ap,
        fd_ap,
        ms_ap,
    )
    run_phase4_comptime_pass(dm_ap, dm_ap_diag, [fd_ap], List[String](), 128)
    assert_equal(dm_ap_diag.committed_error_count(), 0)

    # 2. Bug B: comptime and explicitly type-annotated var struct instances
    var box_header = (
        "struct LocalBox[A: Int](ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
    )
    var bug_b_negs: List[String] = [
        (
            box_header
            + "def main():\n    comptime b = LocalBox[0]()\n    b.m_inst()\n"
        ),
        (
            box_header
            + "def main():\n"
            "    var b: LocalBox[0] = LocalBox[0]()\n"
            "    b.m_inst()\n"
        ),
        (
            def_header
            + "def main():\n    comptime b = DefBox()\n    b.m_inst()\n"
        ),
        (
            def_header
            + "def main():\n    var b: DefBox = DefBox()\n    b.m_inst()\n"
        ),
    ]
    for i in range(len(bug_b_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r13_bug_b_neg_" + String(i) + ".mojo",
            bug_b_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-assert-failed"))

    var bug_b_pos = (
        box_header
        + def_header
        + "def main(cond: Bool):\n"
        "    comptime b0 = LocalBox[1]()\n"
        "    b0.m_inst()\n"
        "    var b1: LocalBox[1] = LocalBox[1]()\n"
        "    if cond:\n"
        "        var b1: LocalBox[0] = LocalBox[0]()\n"
        "        _ = b1\n"
        "    b1.m_inst()\n"
        "    var b2: DefBox[1] = DefBox[1]()\n"
        "    b2.m_inst()\n"
    )
    var fid_bp = FileId.INVALID
    var ast_bp: UInt32 = 0
    var fd_bp = DeclId.INVALID
    var ms_bp = ScopeId.INVALID
    var dm_bp_diag = DiagnosticEngine()
    var dm_bp = _setup_dm(
        dm_bp_diag,
        "r13_bug_b_pos.mojo",
        bug_b_pos,
        fid_bp,
        ast_bp,
        fd_bp,
        ms_bp,
    )
    run_phase4_comptime_pass(dm_bp, dm_bp_diag, [fd_bp], List[String](), 128)
    assert_equal(dm_bp_diag.committed_error_count(), 0)

    # 3. Tightening: runtime field access in comptime & module-scope wildcard destructuring
    var obs_negs: List[Tuple[String, String]] = [
        (
            (
                "struct PairX(ImplicitlyCopyable):\n"
                "    var x: Int\n"
                "    def __init__(out self, x: Int):\n"
                "        self.x = x\n"
                "def bad(p: PairX):\n"
                "    comptime V = p.x\n"
            ),
            "non-comptime-value-in-comptime",
        ),
        (
            (
                "struct PairX(ImplicitlyCopyable):\n"
                "    var x: Int\n"
                "    def __init__(out self, x: Int):\n"
                "        self.x = x\n"
                "def main():\n"
                "    var s: PairX = PairX(1)\n"
                "    comptime assert s.x == 1\n"
            ),
            "non-comptime-value-in-comptime",
        ),
        (
            "comptime _, _ = (1, 2, 3)\ndef main():\n    pass\n",
            "comptime-unpack-arity",
        ),
    ]
    for i in range(len(obs_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r13_obs_neg_" + String(i) + ".mojo",
            obs_negs[i][0],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, obs_negs[i][1]))

    var obs_pos = (
        "comptime _, _ = (1, 2)\n"
        "struct PairX(ImplicitlyCopyable):\n"
        "    comptime K = 42\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "def ok(p: PairX):\n"
        "    comptime V = p.K\n"
        "    comptime assert V == 42\n"
        "def main():\n"
        "    var s: PairX = PairX(1)\n"
        "    comptime V = s.K\n"
        "    comptime assert V == 42\n"
    )
    var fid_op = FileId.INVALID
    var ast_op: UInt32 = 0
    var fd_op = DeclId.INVALID
    var ms_op = ScopeId.INVALID
    var dm_op_diag = DiagnosticEngine()
    var dm_op = _setup_dm(
        dm_op_diag, "r13_obs_pos.mojo", obs_pos, fid_op, ast_op, fd_op, ms_op
    )
    run_phase4_comptime_pass(dm_op, dm_op_diag, [fd_op], List[String](), 128)
    assert_equal(dm_op_diag.committed_error_count(), 0)


def test_m3b_r14_implicitly_copyable_comptime_scope_and_nested_field_provenance() raises:
    # 1. Bug 1: ImplicitlyCopyable / TrivialRegisterPassable / conditional / __enum / __union
    var trait_hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Copyable(AnyType):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "trait RegisterPassable(AnyType):\n"
        "    pass\n"
        "trait TrivialRegisterPassable(ImplicitlyCopyable, RegisterPassable):\n"
        "    pass\n"
        "struct Int(ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
    )
    var b1_pos_srcs: List[String] = [
        (
            trait_hdr
            + "struct BoxIC(ImplicitlyCopyable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = BoxIC()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct LocalBox[A: Int](ImplicitlyCopyable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "comptime MB = LocalBox[1]()\n"
            "def main():\n"
            "    comptime b = LocalBox[1]()\n"
            "    var x = b\n"
            "    var y = MB\n"
            "    _ = x\n"
            "    _ = y\n"
        ),
        (
            trait_hdr
            + "struct BoxTRP(TrivialRegisterPassable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    comptime bt = BoxTRP(1)\n"
            "    var x = bt\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "trait MyIC(ImplicitlyCopyable):\n"
            "    pass\n"
            "struct S(MyIC):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = S()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "comptime IC = ImplicitlyCopyable\n"
            "struct S(IC):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = S()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct CondBox[T: AnyType](ImplicitlyCopyable where"
            " conforms_to(T, ImplicitlyCopyable)):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = CondBox[Int]()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "__enum MyE:\n"
            "    case A\n"
            "def main():\n"
            "    comptime e = MyE.A\n"
            "    var x = e\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "__union MyU(ImplicitlyCopyable):\n"
            "    case A(Int)\n"
            "def main():\n"
            "    comptime u = MyU.A(1)\n"
            "    var x = u\n"
            "    _ = x\n"
        ),
    ]
    for i in range(len(b1_pos_srcs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r14_b1_pos_" + String(i) + ".mojo",
            b1_pos_srcs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_equal(dm_diag.committed_error_count(), 0)

    var b1_neg_srcs: List[String] = [
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = NonCopy()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct OnlyCopy(Copyable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = OnlyCopy()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct BoxRP(RegisterPassable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    comptime b = BoxRP(1)\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct CondBox[T: AnyType](ImplicitlyCopyable where"
            " conforms_to(T, ImplicitlyCopyable)):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = CondBox[NonCopy]()\n"
            "    var x = b\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "__enum MyE(not ImplicitlyCopyable):\n"
            "    case A\n"
            "def main():\n"
            "    comptime e = MyE.A\n"
            "    var x = e\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "__union MyU2:\n"
            "    case A(Int)\n"
            "    case B(Int)\n"
            "def main():\n"
            "    comptime u = MyU2.A(1)\n"
            "    var x = u\n"
            "    _ = x\n"
        ),
    ]
    for i in range(len(b1_neg_srcs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r14_b1_neg_" + String(i) + ".mojo",
            b1_neg_srcs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    # 2. Bug 2: comptime if/match/for runtime_arg_syms & runtime_arg_types scoping
    var b2_hdr = (
        "struct LocalBox[A: Int]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct PairX:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
    )
    var b2_pos = (
        b2_hdr
        + "def main():\n"
        "    var b1: LocalBox[1] = LocalBox[1]()\n"
        "    comptime if True:\n"
        "        var b1: LocalBox[0] = LocalBox[0]()\n"
        "        _ = b1\n"
        "    b1.m_inst()\n"
        "    comptime if False:\n"
        "        pass\n"
        "    else:\n"
        "        var b1: LocalBox[0] = LocalBox[0]()\n"
        "        _ = b1\n"
        "    b1.m_inst()\n"
        "    comptime for i in range(2):\n"
        "        comptime K = i\n"
        "        comptime if K >= 0:\n"
        "            var b1: LocalBox[0] = LocalBox[0]()\n"
        "            _ = b1\n"
        "    else:\n"
        "        var b1: LocalBox[0] = LocalBox[0]()\n"
        "        _ = b1\n"
        "    b1.m_inst()\n"
        "    comptime match 1:\n"
        "        case 1:\n"
        "            var b1: LocalBox[0] = LocalBox[0]()\n"
        "            _ = b1\n"
        "    b1.m_inst()\n"
    )
    var fid_2p = FileId.INVALID
    var ast_2p: UInt32 = 0
    var fd_2p = DeclId.INVALID
    var ms_2p = ScopeId.INVALID
    var dm_2p_diag = DiagnosticEngine()
    var dm_2p = _setup_dm(
        dm_2p_diag, "r14_b2_pos.mojo", b2_pos, fid_2p, ast_2p, fd_2p, ms_2p
    )
    run_phase4_comptime_pass(dm_2p, dm_2p_diag, [fd_2p], List[String](), 128)
    assert_equal(dm_2p_diag.committed_error_count(), 0)

    var b2_negs: List[Tuple[String, String]] = [
        (
            (
                b2_hdr
                + "def main():\n"
                "    var b: LocalBox[0] = LocalBox[0]()\n"
                "    comptime if True:\n"
                "        var b: LocalBox[1] = LocalBox[1]()\n"
                "        _ = b\n"
                "    b.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b2_hdr
                + "def main():\n"
                "    var b: LocalBox[0] = LocalBox[0]()\n"
                "    comptime if True:\n"
                "        var b = 5\n"
                "        _ = b\n"
                "    b.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b2_hdr
                + "def main():\n"
                "    var b: LocalBox[0] = LocalBox[0]()\n"
                "    comptime if True:\n"
                "        var b: Int = 5\n"
                "        _ = b\n"
                "    b.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b2_hdr
                + "def main():\n"
                "    var s: PairX = PairX(1)\n"
                "    comptime if True:\n"
                "        var s = 10\n"
                "        _ = s\n"
                "    comptime assert s.x == 1\n"
            ),
            "non-comptime-value-in-comptime",
        ),
        (
            (
                b2_hdr
                + "def main():\n"
                "    var b: LocalBox[0] = LocalBox[0]()\n"
                "    comptime match 1:\n"
                "        case 1:\n"
                "            var b: LocalBox[1] = LocalBox[1]()\n"
                "            _ = b\n"
                "    b.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b2_hdr
                + "def main():\n"
                "    var b: LocalBox[0] = LocalBox[0]()\n"
                "    comptime for i in range(2):\n"
                "        var b: LocalBox[1] = LocalBox[1]()\n"
                "        _ = b\n"
                "    b.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
    ]
    for i in range(len(b2_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r14_b2_neg_" + String(i) + ".mojo",
            b2_negs[i][0],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, b2_negs[i][1]))

    # 3. Bug 3: Nested runtime field access, chained methods, Tuple subscript, and non-regression
    var b3_hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Deinitable:\n"
        "    pass\n"
        "trait Movable:\n"
        "    pass\n"
        "trait Copyable(Movable):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "struct Inner:\n"
        "    var x: Int\n"
        "    comptime K = 42\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "struct Outer:\n"
        "    var inner: Inner\n"
        "    comptime K = 42\n"
        "    def __init__(out self, inner: Inner):\n"
        "        self.inner = inner\n"
        "struct Mid:\n"
        "    var a: Inner\n"
        "    def __init__(out self, a: Inner):\n"
        "        self.a = a\n"
        "struct Top:\n"
        "    var b: Mid\n"
        "    def __init__(out self, b: Mid):\n"
        "        self.b = b\n"
        "struct InnerB[A: Int](ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct OuterB(ImplicitlyCopyable):\n"
        "    var inner: InnerB[0]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[0]()\n"
        "struct OuterBPos(ImplicitlyCopyable):\n"
        "    var inner: InnerB[1]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[1]()\n"
        "struct OuterGen[A: Int]:\n"
        "    var inner: InnerB[Self.A]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[Self.A]()\n"
        "    def m_bad(self):\n"
        "        self.inner.m_inst()\n"
        "struct OuterDef[A: Int = 0]:\n"
        "    var inner: InnerB[Self.A]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[Self.A]()\n"
    )
    var b3_negs: List[Tuple[String, String]] = [
        (
            b3_hdr + "def bad(p: Outer):\n    comptime V = p.inner.x\n",
            "non-comptime-value-in-comptime",
        ),
        (
            (
                b3_hdr
                + "def main():\n"
                "    var s: Outer = Outer(Inner(1))\n"
                "    comptime assert s.inner.x == 1\n"
            ),
            "non-comptime-value-in-comptime",
        ),
        (
            b3_hdr + "def bad(c: Top):\n    comptime V = c.b.a.x\n",
            "non-comptime-value-in-comptime",
        ),
        (
            (
                b3_hdr
                + "def main():\n"
                "    var s: OuterB = OuterB()\n"
                "    s.inner.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b3_hdr
                + "def main():\n"
                "    var s: OuterGen[0] = OuterGen[0]()\n"
                "    s.inner.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b3_hdr
                + "def main():\n"
                "    var s: OuterGen[0] = OuterGen[0]()\n"
                "    s.m_bad()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b3_hdr
                + "def main():\n"
                "    var s: OuterDef = OuterDef()\n"
                "    s.inner.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
        (
            (
                b3_hdr
                + "def main():\n"
                "    comptime b = OuterB()\n"
                "    b.inner.m_inst()\n"
            ),
            "comptime-assert-failed",
        ),
    ]
    for i in range(len(b3_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r14_b3_neg_" + String(i) + ".mojo",
            b3_negs[i][0],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, b3_negs[i][1]))

    var b3_pos = (
        b3_hdr
        + "def ok_unparam(r: OuterGen):\n"
        "    r.inner.m_inst()\n"
        "def main():\n"
        "    var s: Outer = Outer(Inner(1))\n"
        "    comptime assert s.K == 42\n"
        "    var g1: OuterGen[1] = OuterGen[1]()\n"
        "    g1.inner.m_inst()\n"
        "    g1.m_bad()\n"
        "    var d1: OuterDef[1] = OuterDef[1]()\n"
        "    d1.inner.m_inst()\n"
        "    comptime b = OuterBPos()\n"
        "    b.inner.m_inst()\n"
    )
    var fid_3p = FileId.INVALID
    var ast_3p: UInt32 = 0
    var fd_3p = DeclId.INVALID
    var ms_3p = ScopeId.INVALID
    var dm_3p_diag = DiagnosticEngine()
    var dm_3p = _setup_dm(
        dm_3p_diag, "r14_b3_pos.mojo", b3_pos, fid_3p, ast_3p, fd_3p, ms_3p
    )
    run_phase4_comptime_pass(dm_3p, dm_3p_diag, [fd_3p], List[String](), 128)
    assert_equal(dm_3p_diag.committed_error_count(), 0)


def test_m3b_r15_member_alias_tuple_unparam_method_and_dyn_tuple_idx() raises:
    var trait_hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Deinitable:\n"
        "    pass\n"
        "trait Movable:\n"
        "    pass\n"
        "trait Copyable(Movable):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
    )

    # 1. Bug 1: Member aliases (Holder.B, Holder[0].B) and Tuples containing non-ImplicitlyCopyable elements
    var b1_negs: List[String] = [
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct Holder:\n"
            "    comptime B = NonCopy()\n"
            "def main():\n"
            "    var x = Holder.B\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct Holder[A: Int]:\n"
            "    comptime B = NonCopy()\n"
            "def main():\n"
            "    var x = Holder[0].B\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime t = (NonCopy(), 1)\n"
            "    var x = t\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime t = (NonCopy(), 1)\n"
            "    var x, y = t\n"
            "    _ = x\n"
            "    _ = y\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime t = ((NonCopy(), 2), 1)\n"
            "    var x = t\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime t = (NonCopy(), 1)\n"
            "    comptime t2 = t\n"
            "    var x = t2\n"
            "    _ = x\n"
        ),
        (
            trait_hdr
            + "struct NonCopy:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "def main():\n"
            "    comptime b = NonCopy()\n"
            "    var x = (b, 1)\n"
            "    _ = x\n"
        ),
    ]
    for i in range(len(b1_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r15_b1_neg_" + String(i) + ".mojo",
            b1_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    var b1_pos = (
        trait_hdr
        + "struct BoxIC(ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct NonCopy:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct Holder:\n"
        "    comptime C = BoxIC()\n"
        "def main():\n"
        "    comptime t = (BoxIC(), 1)\n"
        "    var x = t\n"
        "    var a, b = t\n"
        "    var c = Holder.C\n"
        "    var rt = (NonCopy(), 1)\n"
        "    _ = (x, a, b, c, rt)\n"
    )
    var fid_1p = FileId.INVALID
    var ast_1p: UInt32 = 0
    var fd_1p = DeclId.INVALID
    var ms_1p = ScopeId.INVALID
    var dm_1p_diag = DiagnosticEngine()
    var dm_1p = _setup_dm(
        dm_1p_diag, "r15_b1_pos.mojo", b1_pos, fid_1p, ast_1p, fd_1p, ms_1p
    )
    run_phase4_comptime_pass(dm_1p, dm_1p_diag, [fd_1p], List[String](), 128)
    assert_equal(dm_1p_diag.committed_error_count(), 0)

    # 2. Bug 2: Unparameterized outer struct method OuterB.m_bad()
    var b2_hdr = (
        "struct InnerB[A: Int]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct OuterB:\n"
        "    var inner: InnerB[0]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[0]()\n"
        "    def m_bad(self):\n"
        "        self.inner.m_inst()\n"
    )
    var b2_negs: List[String] = [
        (b2_hdr + "def main():\n    var s: OuterB = OuterB()\n    s.m_bad()\n"),
        b2_hdr + "def main():\n    OuterB().m_bad()\n",
        (
            b2_hdr
            + "def bad(s: OuterB):\n"
            "    s.m_bad()\n"
            "def main():\n"
            "    bad(OuterB())\n"
        ),
    ]
    for i in range(len(b2_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r15_b2_neg_" + String(i) + ".mojo",
            b2_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_equal(dm_diag.committed_error_count(), 1)
        assert_true(_has_diag_code(dm_diag, "comptime-assert-failed"))

    var b2_pos = (
        "struct InnerB[A: Int]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct OuterBPos:\n"
        "    var inner: InnerB[1]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[1]()\n"
        "    def m_ok(self):\n"
        "        self.inner.m_inst()\n"
        "struct OuterGen[A: Int]:\n"
        "    var inner: InnerB[Self.A]\n"
        "    def __init__(out self):\n"
        "        self.inner = InnerB[Self.A]()\n"
        "    def m_bad(self):\n"
        "        self.inner.m_inst()\n"
        "def main():\n"
        "    var s: OuterBPos = OuterBPos()\n"
        "    s.m_ok()\n"
        "    OuterBPos().m_ok()\n"
    )
    var fid_2p = FileId.INVALID
    var ast_2p: UInt32 = 0
    var fd_2p = DeclId.INVALID
    var ms_2p = ScopeId.INVALID
    var dm_2p_diag = DiagnosticEngine()
    var dm_2p = _setup_dm(
        dm_2p_diag, "r15_b2_pos.mojo", b2_pos, fid_2p, ast_2p, fd_2p, ms_2p
    )
    run_phase4_comptime_pass(dm_2p, dm_2p_diag, [fd_2p], List[String](), 128)
    assert_equal(dm_2p_diag.committed_error_count(), 0)

    # 3. Bug 3: TypeKind.tuple_type in _is_implicitly_copyable_struct + dynamic index into runtime Tuple field
    var tup_ty_src = (
        trait_hdr
        + "struct NonCopy:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct BoxIC(ImplicitlyCopyable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
    )
    var fid_tt = FileId.INVALID
    var ast_tt: UInt32 = 0
    var fd_tt = DeclId.INVALID
    var ms_tt = ScopeId.INVALID
    var dm_tt_diag = DiagnosticEngine()
    var dm_tt = _setup_dm(
        dm_tt_diag,
        "r15_tup_type.mojo",
        tup_ty_src,
        fid_tt,
        ast_tt,
        fd_tt,
        ms_tt,
    )
    var nc_d = _find_decl_in_scope(dm_tt, ms_tt, "NonCopy").value()
    var ic_d = _find_decl_in_scope(dm_tt, ms_tt, "BoxIC").value()
    var nc_tid = dm_tt.arenas.types.intern(
        TypeKind.struct_type(nc_d, SliceSpan.EMPTY)
    )
    var ic_tid = dm_tt.arenas.types.intern(
        TypeKind.struct_type(ic_d, SliceSpan.EMPTY)
    )
    var int_tid = dm_tt.arenas.types.intern(TypeKind.mlir_index_type())
    var tup_neg_tid = dm_tt.arenas.types.intern(
        TypeKind.tuple_type(
            dm_tt.arenas.types.intern_type_slice([nc_tid, int_tid])
        )
    )
    var tup_nested_neg_tid = dm_tt.arenas.types.intern(
        TypeKind.tuple_type(
            dm_tt.arenas.types.intern_type_slice([tup_neg_tid, int_tid])
        )
    )
    var tup_pos_tid = dm_tt.arenas.types.intern(
        TypeKind.tuple_type(
            dm_tt.arenas.types.intern_type_slice([ic_tid, int_tid])
        )
    )
    var ctx_tt = EvalContext(
        EvalBudget.default_checker(), WhereAssumptionSet.empty()
    )
    var cf_tt = ComptimeCFContext(
        DefinesTable(), TargetDescriptor.macos_arm64()
    )
    assert_false(
        _is_implicitly_copyable_struct(
            dm_tt, dm_tt_diag, tup_neg_tid, ctx_tt, cf_tt
        ).value()
    )
    assert_false(
        _is_implicitly_copyable_struct(
            dm_tt, dm_tt_diag, tup_nested_neg_tid, ctx_tt, cf_tt
        ).value()
    )
    assert_true(
        _is_implicitly_copyable_struct(
            dm_tt, dm_tt_diag, tup_pos_tid, ctx_tt, cf_tt
        ).value()
    )

    var b3_hdr = (
        "struct Inner:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "struct InnerB[A: Int]:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def m_inst(self):\n"
        "        comptime assert Self.A > 0\n"
        "struct Holder:\n"
        "    var tup: Int\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct HolderB:\n"
        "    var tup: Int\n"
        "    def __init__(out self):\n"
        "        pass\n"
    )
    var b3_negs: List[String] = [
        (
            b3_hdr
            + "def main():\n"
            "    var s: Holder = Holder()\n"
            "    var i: Int = 0\n"
            "    comptime V = s.tup[i].x\n"
        ),
        (
            b3_hdr
            + "def main():\n"
            "    var s: Holder = Holder()\n"
            "    var i: Int = 0\n"
            "    comptime assert s.tup[i].x == 1\n"
        ),
        (
            b3_hdr
            + "def main():\n"
            "    var s: HolderB = HolderB()\n"
            "    var i: Int = 0\n"
            "    s.tup[i].m_inst()\n"
        ),
    ]
    for i in range(len(b3_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r15_b3_neg_" + String(i) + ".mojo",
            b3_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        var tup_sym = dm.arenas.interner.intern("tup")
        if i < 2:
            var in_d = _find_decl_in_scope(dm, ms, "Inner").value()
            var h_d = _find_decl_in_scope(dm, ms, "Holder").value()
            _ = dm.resolve_decl_signature(dm_diag, h_d, FileSpan.INVALID)
            _ = dm.materialize_decl_body(dm_diag, h_d, FileSpan.INVALID)
            var h_ms = dm.arenas.decls.get_signature(h_d).members_scope
            var f_d = dm.arenas.scopes.lookup_local(h_ms, tup_sym)[0]
            _ = dm.resolve_decl_signature(dm_diag, f_d, FileSpan.INVALID)
            var in_tid = dm.arenas.types.intern(
                TypeKind.struct_type(in_d, SliceSpan.EMPTY)
            )
            var t2 = dm.arenas.types.intern(
                TypeKind.tuple_type(
                    dm.arenas.types.intern_type_slice([in_tid, in_tid])
                )
            )
            var fsig = dm.arenas.decls.get_signature(f_d).copy()
            fsig.type_id = t2
            _ = dm.arenas.decls.set_signature(f_d, fsig^)
        else:
            var ib_d = _find_decl_in_scope(dm, ms, "InnerB").value()
            var hb_d = _find_decl_in_scope(dm, ms, "HolderB").value()
            _ = dm.resolve_decl_signature(dm_diag, hb_d, FileSpan.INVALID)
            _ = dm.materialize_decl_body(dm_diag, hb_d, FileSpan.INVALID)
            var hb_ms = dm.arenas.decls.get_signature(hb_d).members_scope
            var f_d = dm.arenas.scopes.lookup_local(hb_ms, tup_sym)[0]
            _ = dm.resolve_decl_signature(dm_diag, f_d, FileSpan.INVALID)
            var one_pe = dm.arenas.param_exprs.make_int(
                1, dm.arenas.types.intern(TypeKind.mlir_index_type())
            )
            var ib1_tid = dm.arenas.types.intern(
                TypeKind.struct_type(
                    ib_d, dm.arenas.types.intern_param_slice([one_pe])
                )
            )
            var t2 = dm.arenas.types.intern(
                TypeKind.tuple_type(
                    dm.arenas.types.intern_type_slice([ib1_tid, ib1_tid])
                )
            )
            var fsig = dm.arenas.decls.get_signature(f_d).copy()
            fsig.type_id = t2
            _ = dm.arenas.decls.set_signature(f_d, fsig^)
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var b3_pos = (
        b3_hdr
        + "def main():\n"
        "    var s: HolderB = HolderB()\n"
        "    s.tup[0].m_inst()\n"
        "    _ = s.tup[0].x\n"
    )
    var fid_3p = FileId.INVALID
    var ast_3p: UInt32 = 0
    var fd_3p = DeclId.INVALID
    var ms_3p = ScopeId.INVALID
    var dm_3p_diag = DiagnosticEngine()
    var dm_3p = _setup_dm(
        dm_3p_diag, "r15_b3_pos.mojo", b3_pos, fid_3p, ast_3p, fd_3p, ms_3p
    )
    var ib_p = _find_decl_in_scope(dm_3p, ms_3p, "InnerB").value()
    var hb_p = _find_decl_in_scope(dm_3p, ms_3p, "HolderB").value()
    _ = dm_3p.resolve_decl_signature(dm_3p_diag, hb_p, FileSpan.INVALID)
    _ = dm_3p.materialize_decl_body(dm_3p_diag, hb_p, FileSpan.INVALID)
    var hb_ms_p = dm_3p.arenas.decls.get_signature(hb_p).members_scope
    var f_d_p = dm_3p.arenas.scopes.lookup_local(
        hb_ms_p, dm_3p.arenas.interner.intern("tup")
    )[0]
    _ = dm_3p.resolve_decl_signature(dm_3p_diag, f_d_p, FileSpan.INVALID)
    var one_pe_p = dm_3p.arenas.param_exprs.make_int(
        1, dm_3p.arenas.types.intern(TypeKind.mlir_index_type())
    )
    var ib1_tid_p = dm_3p.arenas.types.intern(
        TypeKind.struct_type(
            ib_p, dm_3p.arenas.types.intern_param_slice([one_pe_p])
        )
    )
    var t2_p = dm_3p.arenas.types.intern(
        TypeKind.tuple_type(
            dm_3p.arenas.types.intern_type_slice([ib1_tid_p, ib1_tid_p])
        )
    )
    var fsig_p = dm_3p.arenas.decls.get_signature(f_d_p).copy()
    fsig_p.type_id = t2_p
    _ = dm_3p.arenas.decls.set_signature(f_d_p, fsig_p^)
    run_phase4_comptime_pass(dm_3p, dm_3p_diag, [fd_3p], List[String](), 128)
    assert_equal(dm_3p_diag.committed_error_count(), 0)


def test_m3b_r16_bugs2_3_4_5_comptime_cf_regressions() raises:
    var trait_hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Deinitable:\n"
        "    pass\n"
        "trait Movable:\n"
        "    pass\n"
        "trait Copyable(Movable):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "struct NonCopy:\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 1\n"
        "    def get(self) -> Int:\n"
        "        return self.x\n"
        "struct OuterNC:\n"
        "    var i: NonCopy\n"
        "    def __init__(out self):\n"
        "        self.i = NonCopy()\n"
        "struct HolderNC:\n"
        "    comptime B = NonCopy()\n"
        "    comptime T = (NonCopy(), 1)\n"
        "def take(x: NonCopy):\n"
        "    pass\n"
        "def pass_comptime[v: NonCopy]():\n"
        "    pass\n"
    )

    # Bug 2: comptime if / __guard / match reject runtime vars
    var b2_negs: List[String] = [
        (
            "def main():\n    var i: Int = 0\n    comptime if i == 0:\n       "
            " pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime __guard i == 0"
            " else:\n        return\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime match i:\n       "
            " case 0:\n            pass\n        case _:\n            pass\n"
        ),
    ]
    for i in range(len(b2_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r16_b2_neg_" + String(i) + ".mojo",
            b2_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    # Bug 3: dynamic Tuple indexing on comptime tuples, unannotated tuples, and nested tuples
    var b3_negs: List[String] = [
        (
            "def main():\n    comptime t = (1, 2)\n    var i: Int = 0\n    var"
            " x = t[i]\n    _ = x\n"
        ),
        (
            "def main():\n    var t = (1, 2)\n    var i: Int = 0\n    var x ="
            " t[i]\n    _ = x\n"
        ),
        "def main():\n    var i: Int = 0\n    var x = (1, 2)[i]\n    _ = x\n",
        (
            "struct Inner:\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int): self.x = x\n"
            "def main():\n"
            "    var tup2 = ((Inner(1), Inner(2)), (Inner(3), Inner(4)))\n"
            "    var i: Int = 0\n"
            "    var x = tup2[0][i].x\n"
            "    _ = x\n"
        ),
    ]
    for i in range(len(b3_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r16_b3_neg_" + String(i) + ".mojo",
            b3_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    # Bug 4: non-ImplicitlyCopyable materialization via t[0], t[1], Holder.T[0], x=b, take(b), return b, b.get(), b.i
    var b4_negs: List[String] = [
        trait_hdr
        + "def main():\n    comptime t = (NonCopy(), 1)\n    var x = t[0]\n   "
        " _ = x\n",
        trait_hdr
        + "def main():\n    comptime t = (NonCopy(), 1)\n    var x = t[1]\n   "
        " _ = x\n",
        trait_hdr + "def main():\n    var x = HolderNC.T[0]\n    _ = x\n",
        trait_hdr + "def main():\n    var x = HolderNC.T[1]\n    _ = x\n",
        trait_hdr
        + "def main():\n    comptime t = (NonCopy(), 1)\n    var x = t[0].x\n  "
        "  _ = x\n",
        trait_hdr
        + "def main():\n    comptime b = NonCopy()\n    var x = NonCopy()\n   "
        " x = b\n    _ = x\n",
        trait_hdr + "def main():\n    comptime b = NonCopy()\n    take(b)\n",
        trait_hdr + "def main():\n    take(HolderNC.B)\n",
        trait_hdr
        + "def make() -> NonCopy:\n    comptime b = NonCopy()\n    return b\n",
        trait_hdr
        + "def main():\n    comptime b = NonCopy()\n    var v = b.get()\n    _"
        " = v\n",
        trait_hdr
        + "def main():\n    comptime b = OuterNC()\n    var v = b.i\n    _"
        " = v\n",
    ]
    for i in range(len(b4_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r16_b4_neg_" + String(i) + ".mojo",
            b4_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    var b4_pos = (
        trait_hdr
        + "def main():\n"
        "    comptime b = NonCopy()\n"
        "    _ = b\n"
        "    var vx = b.x\n"
        "    _ = vx\n"
        "    pass_comptime[b]()\n"
        "    take(materialize[b]())\n"
        "    comptime t = (NonCopy(), 1)\n"
        "    var cy = comptime(t[1])\n"
        "    _ = cy\n"
    )
    var fid_4p = FileId.INVALID
    var ast_4p: UInt32 = 0
    var fd_4p = DeclId.INVALID
    var ms_4p = ScopeId.INVALID
    var dm_4p_diag = DiagnosticEngine()
    var dm_4p = _setup_dm(
        dm_4p_diag, "r16_b4_pos.mojo", b4_pos, fid_4p, ast_4p, fd_4p, ms_4p
    )
    run_phase4_comptime_pass(dm_4p, dm_4p_diag, [fd_4p], List[String](), 128)
    assert_equal(dm_4p_diag.committed_error_count(), 0)

    # Bug 5: inner runtime var shadowing outer comptime local
    var b5_negs: List[String] = [
        (
            "def main():\n    comptime b = 0\n    comptime if True:\n       "
            " var b = 5\n        _ = b\n        comptime assert b == 0\n"
        ),
        (
            "def main():\n    comptime b = 0\n    comptime for i in range(1):\n"
            "        var b = 5\n        _ = b\n        comptime assert b == 0\n"
        ),
        (
            "def main(c: Bool):\n    comptime b = 0\n    if c:\n        var b ="
            " 5\n        _ = b\n        comptime assert b == 0\n"
        ),
    ]
    for i in range(len(b5_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r16_b5_neg_" + String(i) + ".mojo",
            b5_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var b5_pos = (
        "def f(i: Int):\n"
        "    comptime for i in range(3):\n"
        "        comptime K = i\n"
        "        comptime assert K == i\n"
        "def main():\n"
        "    comptime b = 0\n"
        "    comptime if True:\n"
        "        var b = b\n"
        "        _ = b\n"
        "    comptime assert b == 0\n"
        "    f(10)\n"
    )
    var fid_5p = FileId.INVALID
    var ast_5p: UInt32 = 0
    var fd_5p = DeclId.INVALID
    var ms_5p = ScopeId.INVALID
    var dm_5p_diag = DiagnosticEngine()
    var dm_5p = _setup_dm(
        dm_5p_diag, "r16_b5_pos.mojo", b5_pos, fid_5p, ast_5p, fd_5p, ms_5p
    )
    run_phase4_comptime_pass(dm_5p, dm_5p_diag, [fd_5p], List[String](), 128)
    assert_equal(dm_5p_diag.committed_error_count(), 0)


def test_m3b_r17_shortcircuit_tuple_copy_mat_subexpr_and_rt_shadowing() raises:
    var trait_hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Deinitable:\n"
        "    pass\n"
        "trait Movable:\n"
        "    pass\n"
        "trait Copyable(Movable):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "struct NonCopy(Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def take_list(xs: List[NonCopy]):\n"
        "    pass\n"
    )

    # Bug A negatives: short-circuited and/or RHS, semicolon clause, and untaken elif condition runtime-var rejection
    var a_negs: List[String] = [
        (
            "def main():\n    var i: Int = 0\n    comptime if False and i =="
            " 0:\n        pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime if True or i == 0:\n"
            "        pass\n"
        ),
        "def main():\n    var i: Int = 0\n    comptime assert True or i == 0\n",
        (
            "def rt(i: Int) -> Bool:\n    return i == 0\ndef main():\n    var"
            " i: Int = 0\n    comptime if False and rt(i):\n        pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime if True:\n       "
            " pass\n    elif i == 0:\n        pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime if False; i == 0:\n"
            "        pass\n"
        ),
        (
            "struct S:\n    var x: Int\n    def __init__(out self): self.x ="
            " 0\ndef main():\n    var s: S = S()\n    comptime if False and"
            " s.x == 1:\n        pass\n"
        ),
    ]
    for i in range(len(a_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r17_a_neg_" + String(i) + ".mojo",
            a_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    # Bug A positives: short-circuited division-by-zero / no-arg fn / type_of / comptime alias
    var a_pos = (
        "struct S:\n"
        "    comptime K: Int = 1\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 0\n"
        "def rt_noarg() -> Bool:\n"
        "    return True\n"
        "def f[N: Int]():\n"
        "    comptime if N == 0 or 1 // N > 0:\n"
        "        pass\n"
        "    comptime if N == 0:\n"
        "        pass\n"
        "    elif 1 // N > 0:\n"
        "        pass\n"
        "    comptime if False and (1 // N > 0):\n"
        "        pass\n"
        "def main():\n"
        "    f[0]()\n"
        "    var i: Int = 0\n"
        "    var s: S = S()\n"
        "    comptime if False and rt_noarg():\n"
        "        pass\n"
        "    comptime if False and (type_of(i) == Int):\n"
        "        pass\n"
        "    comptime if False and s.K == 1:\n"
        "        pass\n"
    )
    var fid_ap = FileId.INVALID
    var ast_ap: UInt32 = 0
    var fd_ap = DeclId.INVALID
    var ms_ap = ScopeId.INVALID
    var dm_ap_diag = DiagnosticEngine()
    var dm_ap = _setup_dm(
        dm_ap_diag, "r17_a_pos.mojo", a_pos, fid_ap, ast_ap, fd_ap, ms_ap
    )
    run_phase4_comptime_pass(dm_ap, dm_ap_diag, [fd_ap], List[String](), 128)
    assert_equal(dm_ap_diag.committed_error_count(), 0)

    # Bug B: alias copy propagation in _infer_safe_var_init_type / _infer_safe_expr_elem_type
    var b_negs: List[String] = [
        (
            "def main():\n    var t = (1, 2)\n    var t2 = t\n    var i: Int ="
            " 0\n    var x = t2[i]\n    _ = x\n"
        ),
        (
            "def main():\n    var t = (1, 2)\n    var t2 = (t)\n    var i:"
            " Int = 0\n    var x = t2[i]\n    _ = x\n"
        ),
        (
            "def main():\n    var t = (1, 2)\n    var t2 = (t, 3)\n    var i:"
            " Int = 0\n    var x = t2[0][i]\n    _ = x\n"
        ),
    ]
    for i in range(len(b_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r17_b_neg_" + String(i) + ".mojo",
            b_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var b_pos = (
        "def main():\n"
        "    var xs = [1, 2]\n"
        "    var xs2 = xs\n"
        "    var i: Int = 0\n"
        "    var x = xs2[i]\n"
        "    _ = x\n"
    )
    var fid_bp = FileId.INVALID
    var ast_bp: UInt32 = 0
    var fd_bp = DeclId.INVALID
    var ms_bp = ScopeId.INVALID
    var dm_bp_diag = DiagnosticEngine()
    var dm_bp = _setup_dm(
        dm_bp_diag, "r17_b_pos.mojo", b_pos, fid_bp, ast_bp, fd_bp, ms_bp
    )
    run_phase4_comptime_pass(dm_bp, dm_bp_diag, [fd_bp], List[String](), 128)
    assert_equal(dm_bp_diag.committed_error_count(), 0)

    # Bug C + Minor Finding 1: list_lit, if_else, binary_op, unary_op materialization
    var c_negs: List[String] = [
        trait_hdr
        + "def main():\n    comptime b = NonCopy()\n    var xs = [b]\n    _"
        " = xs\n",
        trait_hdr
        + "def main():\n    comptime b = NonCopy()\n    take_list([b])\n",
        trait_hdr
        + "def main():\n    comptime b = NonCopy()\n    var c = True\n    var"
        " x = b if c else NonCopy()\n    _ = x\n",
        trait_hdr
        + "def make(c: Bool) -> NonCopy:\n    comptime b = NonCopy()\n   "
        " return b if c else NonCopy()\n",
        trait_hdr
        + "def main():\n    comptime t = (NonCopy(), 1)\n    var x = t[1] +"
        " 1\n    _ = x\n",
        trait_hdr
        + "def main():\n    comptime t = (NonCopy(), 1)\n    var x = -t[1]\n "
        "   _ = x\n",
    ]
    for i in range(len(c_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r17_c_neg_" + String(i) + ".mojo",
            c_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    var c_pos = (
        trait_hdr
        + "def main():\n"
        "    comptime t = (NonCopy(), 1)\n"
        "    var x = comptime(t[1]) + 1\n"
        "    var y = comptime(t[1] + 1)\n"
        "    var z = -comptime(t[1])\n"
        "    _ = (x, y, z)\n"
    )
    var fid_cp = FileId.INVALID
    var ast_cp: UInt32 = 0
    var fd_cp = DeclId.INVALID
    var ms_cp = ScopeId.INVALID
    var dm_cp_diag = DiagnosticEngine()
    var dm_cp = _setup_dm(
        dm_cp_diag, "r17_c_pos.mojo", c_pos, fid_cp, ast_cp, fd_cp, ms_cp
    )
    run_phase4_comptime_pass(dm_cp, dm_cp_diag, [fd_cp], List[String](), 128)
    assert_equal(dm_cp_diag.committed_error_count(), 0)

    # Bug D: runtime for, with, if case, match, except shadowing outer comptime locals
    var d_negs: List[String] = [
        (
            "def main():\n    comptime k = 0\n    for k in range(2):\n        _"
            " = k\n        comptime assert k == 0\n"
        ),
        (
            "def main():\n    var xs = [1, 2]\n    comptime k = [1, 2]\n    for"
            " k in xs:\n        _ = k\n        comptime assert len(k) == 2\n"
        ),
        (
            "struct Ctx:\n    def __init__(out self): pass\n    def"
            " __enter__(self) -> Int: return 1\n    def __exit__(self):"
            " pass\ndef main():\n    comptime x = 0\n    with Ctx() as x:\n    "
            "    _ = x\n        comptime assert x == 0\n"
        ),
        (
            "def main():\n    comptime x = 0\n    var opt = Optional[Int](5)\n "
            "   if case .Some(x) = opt:\n        _ = x\n        comptime"
            " assert x == 0\n"
        ),
        (
            "def main():\n    comptime x = 0\n    var v: Int = 5\n    match"
            " v:\n        case x:\n            _ = x\n            comptime"
            " assert x == 0\n"
        ),
        (
            "def main():\n    comptime x = 0\n    var v: Int = 5\n    match"
            " v:\n        case x if comptime(x) == 0:\n            pass\n"
        ),
        (
            "def may_raise() raises: pass\ndef main():\n    comptime e ="
            " True\n    try:\n        may_raise()\n    except e:\n       "
            " comptime if e:\n            pass\n"
        ),
    ]
    for i in range(len(d_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r17_d_neg_" + String(i) + ".mojo",
            d_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var d_pos = (
        "__enum Color:\n"
        "    case Red\n"
        "    case Blue\n"
        "struct Ctx:\n"
        "    def __init__(out self): pass\n"
        "    def __enter__(self) -> Int: return 1\n"
        "    def __exit__(self): pass\n"
        "def may_raise() raises: pass\n"
        "def main():\n"
        "    comptime x = 0\n"
        "    for x in range(2): _ = x\n"
        "    comptime assert x == 0\n"
        "    with Ctx() as x: _ = x\n"
        "    comptime assert x == 0\n"
        "    var opt = Optional[Int](5)\n"
        "    if case .Some(x) = opt: _ = x\n"
        "    comptime assert x == 0\n"
        "    var v: Int = 5\n"
        "    match v:\n"
        "        case x: _ = x\n"
        "    comptime assert x == 0\n"
        "    try:\n"
        "        may_raise()\n"
        "    except x:\n"
        "        _ = x\n"
        "    comptime assert x == 0\n"
        "    comptime Red = 0\n"
        "    var c = Color.Red\n"
        "    match c:\n"
        "        case Color.Red:\n"
        "            comptime assert Red == 0\n"
        "        case _:\n"
        "            pass\n"
        "    comptime K = 5\n"
        "    match v:\n"
        "        case == K:\n"
        "            comptime assert K == 5\n"
        "        case _:\n"
        "            pass\n"
    )
    var fid_dp = FileId.INVALID
    var ast_dp: UInt32 = 0
    var fd_dp = DeclId.INVALID
    var ms_dp = ScopeId.INVALID
    var dm_dp_diag = DiagnosticEngine()
    var dm_dp = _setup_dm(
        dm_dp_diag, "r17_d_pos.mojo", d_pos, fid_dp, ast_dp, fd_dp, ms_dp
    )
    run_phase4_comptime_pass(dm_dp, dm_dp_diag, [fd_dp], List[String](), 128)
    assert_equal(dm_dp_diag.committed_error_count(), 0)


def test_m3b_r18_materialization_subexprs_ternary_dead_branch_and_where_rt() raises:
    var hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Copyable(AnyType):\n"
        "    pass\n"
        "trait Movable(AnyType):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "trait Hashable(AnyType):\n"
        "    pass\n"
        "trait Equatable(AnyType):\n"
        "    pass\n"
        "struct Int(ImplicitlyCopyable, Hashable, Equatable):\n"
        "    def __init__(out self): pass\n"
        "struct String(ImplicitlyCopyable, Hashable, Equatable):\n"
        "    def __init__(out self): pass\n"
        "struct NonImplic(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "struct NonImplicHash(Copyable, Movable, Hashable, Equatable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "struct NonCopy(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "    def __index__(self) -> Int: return self.x\n"
        "    def get(self) -> Int: return self.x\n"
        "struct Box[v: NonCopy]:\n"
        "    def __init__(out self): pass\n"
        "def take_dict(d: Dict[String, NonImplic]): pass\n"
        "def take_set(s: Set[NonImplicHash]): pass\n"
        "def take_ret(v: NonCopy) -> Int: return v.x\n"
        "def take_param[v: NonCopy]() -> Int: return 1\n"
    )

    # Bug 1 + reviewer_r17 Minor: dict_lit, set_init_lit, slice_lit, subscript sub_s, call subexprs
    var b1_negs: List[String] = [
        hdr
        + 'def main():\n    comptime b = NonImplic()\n    var d = {"k": b}\n   '
        " _ = d\n",
        hdr
        + "def main():\n    comptime b = NonImplic()\n    var d = {1: b}\n    _"
        " = d\n",
        hdr
        + "def main():\n    comptime b = NonImplicHash()\n    var d = {b: 1}\n "
        "   _ = d\n",
        hdr
        + 'def main():\n    comptime b = NonImplic()\n    take_dict({"k":'
        " b})\n",
        hdr
        + "def f() -> Dict[String, NonImplic]:\n    comptime b = NonImplic()\n "
        '   return {"k": b}\ndef main(): pass\n',
        hdr
        + "def main():\n    comptime b = NonImplicHash()\n    var s = {b}\n   "
        " _ = s\n",
        hdr
        + "def main():\n    comptime b = NonImplicHash()\n    take_set({b})\n",
        hdr
        + "def main():\n    comptime t = (1, NonCopy())\n    var xs = [1, 2,"
        " 3]\n    var ys = xs[t[1]:2]\n    _ = ys\n",
        hdr
        + "def main():\n    comptime t = (1, NonCopy())\n    var xs = [1, 2,"
        " 3]\n    var ys = xs[0:3:t[1]]\n    _ = ys\n",
        hdr
        + "def main():\n    comptime t = (1, NonCopy())\n    var xs = [1, 2,"
        " 3]\n    var v = xs[t[1]]\n    _ = v\n",
        hdr
        + "def main():\n    comptime b = NonCopy()\n    var ys ="
        " [take_ret(b)]\n    _ = ys\n",
        hdr
        + "def main():\n    comptime b = NonCopy()\n    var ys = (take_ret(b),"
        " 1)\n    _ = ys\n",
        hdr
        + "def main():\n    comptime b = NonCopy()\n    var ys = [b.get()]\n   "
        " _ = ys\n",
    ]
    for i in range(len(b1_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r18_b1_neg_" + String(i) + ".mojo",
            b1_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    var b1_pos = (
        hdr
        + "def main():\n"
        "    comptime b = NonCopy()\n"
        "    var ys1 = [Box[b]()]\n"
        "    var ys2 = [take_param[b]()]\n"
        "    var ys3 = [comptime(b.x)]\n"
        '    comptime k = "a"\n'
        "    comptime v = 42\n"
        "    var d = {k: v}\n"
        "    _ = (ys1, ys2, ys3, d)\n"
    )
    var fid_1p = FileId.INVALID
    var ast_1p: UInt32 = 0
    var fd_1p = DeclId.INVALID
    var ms_1p = ScopeId.INVALID
    var dm_1p_diag = DiagnosticEngine()
    var dm_1p = _setup_dm(
        dm_1p_diag, "r18_b1_pos.mojo", b1_pos, fid_1p, ast_1p, fd_1p, ms_1p
    )
    run_phase4_comptime_pass(dm_1p, dm_1p_diag, [fd_1p], List[String](), 128)
    assert_equal(dm_1p_diag.committed_error_count(), 0)

    # Bug 2: short-circuited ternary if_else dead branch runtime variable scan
    var b2_negs: List[String] = [
        (
            "def main():\n    var i: Int = 0\n    comptime if (False if True"
            " else i == 0):\n        pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime assert (True if True"
            " else i == 0)\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime if (i == 0 if False"
            " else True):\n        pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime assert (i == 0 if"
            " False else True)\n"
        ),
        (
            "def f[N: Int](i: Int):\n    comptime if (False if N == 0 else i =="
            " 0):\n        pass\ndef main():\n    pass\n"
        ),
    ]
    for i in range(len(b2_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r18_b2_neg_" + String(i) + ".mojo",
            b2_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var b2_pos = (
        "def f[N: Int]():\n"
        "    comptime if (True if N == 0 else (1 // N > 0)):\n"
        "        pass\n"
        "def main():\n"
        "    f[0]()\n"
    )
    var fid_2p = FileId.INVALID
    var ast_2p: UInt32 = 0
    var fd_2p = DeclId.INVALID
    var ms_2p = ScopeId.INVALID
    var dm_2p_diag = DiagnosticEngine()
    var dm_2p = _setup_dm(
        dm_2p_diag, "r18_b2_pos.mojo", b2_pos, fid_2p, ast_2p, fd_2p, ms_2p
    )
    run_phase4_comptime_pass(dm_2p, dm_2p_diag, [fd_2p], List[String](), 128)
    assert_equal(dm_2p_diag.committed_error_count(), 0)

    # Bug 3: function where clauses rejecting runtime parameters (instantiated & uninstantiated)
    var b3_negs: List[String] = [
        (
            "def f[N: Int](i: Int) where i == 0:\n    pass\ndef main():\n   "
            " f[1](0)\n"
        ),
        (
            "def f[N: Int](i: Int) where False and i == 0:\n    pass\ndef"
            " main():\n    f[1](0)\n"
        ),
        (
            "def f[N: Int](i: Int) where i == 0:\n    pass\ndef main():\n   "
            " pass\n"
        ),
        (
            "def f[N: Int](i: Int) where False and i == 0:\n    pass\ndef"
            " main():\n    pass\n"
        ),
        (
            "comptime i = 0\ndef f[N: Int](i: Int) where i == 0:\n    pass\ndef"
            " main():\n    f[1](0)\n"
        ),
        (
            "def outer():\n    var x = 1\n    def inner() where x == 1:\n      "
            "  pass\ndef main():\n    pass\n"
        ),
        (
            "struct S:\n    comptime K = 1\n    var x: Int\n    def"
            " __init__(out self): self.x = 1\ndef f(s: S) where s.x == 1:\n   "
            " pass\ndef main():\n    pass\n"
        ),
    ]
    for i in range(len(b3_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r18_b3_neg_" + String(i) + ".mojo",
            b3_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var b3_pos = (
        "struct S:\n"
        "    comptime K = 1\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "    def m(self) where self.K == 1:\n"
        "        pass\n"
        "def f_or[N: Int]() where N == 0 or (1 == 1 and 1 // N > 0):\n"
        "    pass\n"
        "def f_to[N: Int](i: Int) where type_of(i) == Int:\n"
        "    pass\n"
        "def f_sk(s: S) where s.K == 1:\n"
        "    pass\n"
        "def main():\n"
        "    f_or[0]()\n"
        "    f_to[1](0)\n"
    )
    var fid_3p = FileId.INVALID
    var ast_3p: UInt32 = 0
    var fd_3p = DeclId.INVALID
    var ms_3p = ScopeId.INVALID
    var dm_3p_diag = DiagnosticEngine()
    var dm_3p = _setup_dm(
        dm_3p_diag, "r18_b3_pos.mojo", b3_pos, fid_3p, ast_3p, fd_3p, ms_3p
    )
    run_phase4_comptime_pass(dm_3p, dm_3p_diag, [fd_3p], List[String](), 128)
    assert_equal(dm_3p_diag.committed_error_count(), 0)


def test_m3b_r19_challenger_r18_and_parity_gaps() raises:
    var hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Copyable(AnyType):\n"
        "    pass\n"
        "trait Movable(AnyType):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "trait Hashable(AnyType):\n"
        "    pass\n"
        "trait Equatable(AnyType):\n"
        "    pass\n"
        "struct Int(ImplicitlyCopyable, Hashable, Equatable):\n"
        "    def __init__(out self): pass\n"
        "struct String(ImplicitlyCopyable, Hashable, Equatable):\n"
        "    def __init__(out self): pass\n"
        "struct NonImplic(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "    def copy(self) -> Self: return Self()\n"
        "    def __iadd__(mut self, other: Self): self.x += other.x\n"
        "struct NonImplicHash(Copyable, Movable, Hashable, Equatable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "struct NonCopy(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "def external_call[name: String, T: AnyType](v: NonCopy) -> T: pass\n"
        "def take_ni(v: NonImplic) -> Bool: return True\n"
        "def items_ni(v: NonImplic) -> List[Int]: return [1]\n"
    )

    # 1. Bug 1: Nested comptime declarations inside functions where-clause runtime checks
    var r19_b1_negs: List[String] = [
        (
            "def outer(i: Int):\n    comptime X[N: Int] where i == 0 = N\ndef"
            " main(): pass\n"
        ),
        (
            "def outer(i: Int):\n    comptime X[N: Int] where i == 0 = N\ndef"
            " main(): outer(0)\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime X[N: Int] where i =="
            " 0 = N\n"
        ),
        (
            "def outer(i: Int):\n    comptime X where i == 0 = 1\ndef main():"
            " pass\n"
        ),
        (
            "struct S:\n    comptime K = 1\n    var x: Int\n    def"
            " __init__(out self): self.x = 0\ndef main():\n    var s: S = S()\n"
            "    comptime X[N: Int] where s.x == 1 = N\n"
        ),
    ]
    for i in range(len(r19_b1_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_b1_neg_" + String(i) + ".mojo",
            r19_b1_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var r19_b1_pos = (
        "struct S:\n"
        "    comptime K = 1\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 0\n"
        "def outer(N: Int):\n"
        "    comptime X[N: Int] where N == 0 = N\n"
        "def main():\n"
        "    var s: S = S()\n"
        "    comptime X[N: Int] where s.K == 1 = N\n"
        "    comptime Y[N: Int] where N == 0 or (1 == 1 and 1 // N > 0) = N\n"
        "    comptime Z[N: Int] where type_of(s) == S = N\n"
    )
    var fid_1p = FileId.INVALID
    var ast_1p: UInt32 = 0
    var fd_1p = DeclId.INVALID
    var ms_1p = ScopeId.INVALID
    var dm_1p_diag = DiagnosticEngine()
    var dm_1p = _setup_dm(
        dm_1p_diag, "r19_b1_pos.mojo", r19_b1_pos, fid_1p, ast_1p, fd_1p, ms_1p
    )
    run_phase4_comptime_pass(dm_1p, dm_1p_diag, [fd_1p], List[String](), 128)
    assert_equal(dm_1p_diag.committed_error_count(), 0)

    # 2. Bug 2: .list_comp, .set_comp, .dict_comp in materialization, comptime CF, and where
    var r19_b2_mat_negs: List[String] = [
        hdr
        + "def main():\n    comptime b = NonImplic()\n    var xs = [b for _ in"
        " range(1)]\n    _ = xs\n",
        hdr
        + "def main():\n    comptime b = NonImplic()\n    var xs = [b.copy()"
        " for _ in range(1)]\n    _ = xs\n",
        hdr
        + "def main():\n    comptime b = NonImplic()\n    var d = {k: b for k"
        " in range(1)}\n    _ = d\n",
        hdr
        + "def main():\n    comptime b = NonImplicHash()\n    var d = {b: 1 for"
        " _ in range(1)}\n    _ = d\n",
        hdr
        + "def main():\n    comptime b = NonImplicHash()\n    var s = {b for _"
        " in range(1)}\n    _ = s\n",
        hdr
        + "def main():\n    comptime b = NonImplic()\n    var xs = [1 for _ in"
        " range(1) if take_ni(b)]\n    _ = xs\n",
        hdr
        + "def main():\n    comptime b = NonImplic()\n    var xs = [k for k in"
        " items_ni(b)]\n    _ = xs\n",
    ]
    for i in range(len(r19_b2_mat_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_b2_mat_neg_" + String(i) + ".mojo",
            r19_b2_mat_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    var r19_b2_ct_negs: List[String] = [
        (
            "def main():\n    comptime if [x for x in range(1)][0] == 0:\n     "
            "   pass\n"
        ),
        (
            "def main():\n    comptime if (True if True else [x for x in"
            " range(1)][0] == 0):\n        pass\n"
        ),
        (
            "def main():\n    comptime if True or len({x for x in range(1)}) >"
            " 0:\n        pass\n"
        ),
        "def main():\n    comptime assert len({x: x for x in range(1)}) > 0\n",
        (
            "def f[N: Int]() where [x for x in range(1)][0] == 0:\n   "
            " pass\ndef main(): pass\n"
        ),
        (
            "def f[N: Int](i: Int) where [i for _ in range(1)][0] == 0:\n   "
            " pass\ndef main(): pass\n"
        ),
    ]
    for i in range(len(r19_b2_ct_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_b2_ct_neg_" + String(i) + ".mojo",
            r19_b2_ct_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var r19_b2_pos = (
        hdr
        + "def main():\n"
        "    comptime b = NonImplic()\n"
        "    var xs1 = [b.x for _ in range(1)]\n"
        "    var xs2 = [1 for _ in range(1) if b.x == 1]\n"
        "    var xs3 = [b for b in range(1)]\n"
        "    comptime if True:\n"
        "        var xs4 = [x for x in range(1)]\n"
        "        _ = xs4\n"
        "    _ = (xs1, xs2, xs3)\n"
    )
    var fid_2p = FileId.INVALID
    var ast_2p: UInt32 = 0
    var fd_2p = DeclId.INVALID
    var ms_2p = ScopeId.INVALID
    var dm_2p_diag = DiagnosticEngine()
    var dm_2p = _setup_dm(
        dm_2p_diag, "r19_b2_pos.mojo", r19_b2_pos, fid_2p, ast_2p, fd_2p, ms_2p
    )
    run_phase4_comptime_pass(dm_2p, dm_2p_diag, [fd_2p], List[String](), 128)
    assert_equal(dm_2p_diag.committed_error_count(), 0)

    # 3. Bug 3: external_call runtime arg check & >12 deep nested container
    var r19_b3_negs: List[String] = [
        hdr
        + "def main():\n    comptime b = NonCopy()\n    var x ="
        ' external_call["foo", Int](b)\n    _ = x\n',
        hdr
        + "def main():\n    comptime b = NonCopy()\n    var z ="
        " [[[[[[[[[[[[[[b]]]]]]]]]]]]]]\n    _ = z\n",
    ]
    for i in range(len(r19_b3_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_b3_neg_" + String(i) + ".mojo",
            r19_b3_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    # 4. Parity gap (a): @staticmethod on runtime receiver vs rt arg vs instance method
    var r19_a_pos = (
        "trait T:\n"
        "    @staticmethod\n"
        "    def ok() -> Bool: ...\n"
        "struct S(T):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "    @staticmethod\n"
        "    def ok() -> Bool: return True\n"
        "    @staticmethod\n"
        "    def ok_p[N: Int]() -> Bool: return N == 1\n"
        "def get_s() -> S: return S(1)\n"
        "def f_trait[U: T](u: U):\n"
        "    comptime if False and u.ok():\n"
        "        pass\n"
        "def f_where[N: Int](s: S) where False and s.ok():\n"
        "    pass\n"
        "def main():\n"
        "    var s: S = S(1)\n"
        "    comptime if False and s.ok():\n"
        "        pass\n"
        "    comptime if False and s.ok_p[1]():\n"
        "        pass\n"
        "    comptime if False and get_s().ok():\n"
        "        pass\n"
    )
    var fid_ap = FileId.INVALID
    var ast_ap: UInt32 = 0
    var fd_ap = DeclId.INVALID
    var ms_ap = ScopeId.INVALID
    var dm_ap_diag = DiagnosticEngine()
    var dm_ap = _setup_dm(
        dm_ap_diag, "r19_a_pos.mojo", r19_a_pos, fid_ap, ast_ap, fd_ap, ms_ap
    )
    run_phase4_comptime_pass(dm_ap, dm_ap_diag, [fd_ap], List[String](), 128)
    assert_equal(dm_ap_diag.committed_error_count(), 0)

    var r19_a_negs: List[String] = [
        (
            "struct S:\n    var x: Int\n    def __init__(out self, x: Int):"
            " self.x = x\n    @staticmethod\n    def ok(i: Int) -> Bool: return"
            " True\ndef main():\n    var i: Int = 0\n    var s: S = S(1)\n   "
            " comptime if False and s.ok(i):\n        pass\n"
        ),
        (
            "struct S:\n    var x: Int\n    def __init__(out self, x: Int):"
            " self.x = x\n    @staticmethod\n    def ok[N: Int]() -> Bool:"
            " return True\ndef main():\n    var i: Int = 0\n    var s: S ="
            " S(1)\n    comptime if False and s.ok[i]():\n        pass\n"
        ),
        (
            "struct S:\n    var x: Int\n    def __init__(out self, x: Int):"
            " self.x = x\n    def ok(self) -> Bool: return True\ndef main():\n "
            "   var s: S = S(1)\n    comptime if False and s.ok():\n       "
            " pass\n"
        ),
    ]
    for i in range(len(r19_a_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_a_neg_" + String(i) + ".mojo",
            r19_a_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    # 5. Parity gap (b): untaken comptime match guards (earlier & later) vs 1 // N > 0
    var r19_b_negs: List[String] = [
        (
            "def main():\n    var i: Int = 0\n    comptime match 1:\n       "
            " case 1:\n            pass\n        case 2 if i == 0:\n           "
            " pass\n"
        ),
        (
            "def main():\n    var i: Int = 0\n    comptime match 1:\n       "
            " case 0 if i == 0:\n            pass\n        case 1:\n           "
            " pass\n"
        ),
    ]
    for i in range(len(r19_b_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_gapb_neg_" + String(i) + ".mojo",
            r19_b_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var r19_b_pos = (
        "def f[N: Int]():\n"
        "    comptime match 1:\n"
        "        case 0 if 1 // N > 0:\n"
        "            pass\n"
        "        case 1:\n"
        "            pass\n"
        "        case 2 if 1 // N > 0:\n"
        "            pass\n"
        "def main():\n"
        "    f[0]()\n"
    )
    var fid_bp = FileId.INVALID
    var ast_bp: UInt32 = 0
    var fd_bp = DeclId.INVALID
    var ms_bp = ScopeId.INVALID
    var dm_bp_diag = DiagnosticEngine()
    var dm_bp = _setup_dm(
        dm_bp_diag, "r19_gapb_pos.mojo", r19_b_pos, fid_bp, ast_bp, fd_bp, ms_bp
    )
    run_phase4_comptime_pass(dm_bp, dm_bp_diag, [fd_bp], List[String](), 128)
    assert_equal(dm_bp_diag.committed_error_count(), 0)

    # 6. Parity gap (c): runtime __guard case shadowing
    var r19_c_neg = (
        "def main():\n"
        "    comptime k = 0\n"
        "    var opt = Optional[Int](1)\n"
        "    __guard case .Some(k) = opt else:\n"
        "        return\n"
        "    comptime assert k == 0\n"
    )
    var fid_cn = FileId.INVALID
    var ast_cn: UInt32 = 0
    var fd_cn = DeclId.INVALID
    var ms_cn = ScopeId.INVALID
    var dm_cn_diag = DiagnosticEngine()
    var dm_cn = _setup_dm(
        dm_cn_diag, "r19_gapc_neg.mojo", r19_c_neg, fid_cn, ast_cn, fd_cn, ms_cn
    )
    run_phase4_comptime_pass(dm_cn, dm_cn_diag, [fd_cn], List[String](), 128)
    assert_true(_has_diag_code(dm_cn_diag, "non-comptime-value-in-comptime"))

    var r19_c_pos = (
        "def main():\n"
        "    comptime k = 0\n"
        "    var opt = Optional[Int](1)\n"
        "    __guard case .Some(x) = opt; x > 0 else:\n"
        "        return\n"
        "    comptime assert k == 0\n"
    )
    var fid_cp = FileId.INVALID
    var ast_cp: UInt32 = 0
    var fd_cp = DeclId.INVALID
    var ms_cp = ScopeId.INVALID
    var dm_cp_diag = DiagnosticEngine()
    var dm_cp = _setup_dm(
        dm_cp_diag, "r19_gapc_pos.mojo", r19_c_pos, fid_cp, ast_cp, fd_cp, ms_cp
    )
    run_phase4_comptime_pass(dm_cp, dm_cp_diag, [fd_cp], List[String](), 128)
    assert_equal(dm_cp_diag.committed_error_count(), 0)

    # 7. Parity gap (d): augmented assignment RHS materialization
    var r19_d_neg = (
        hdr
        + "def main():\n"
        "    comptime t = (1, NonImplic())\n"
        "    var y = NonImplic()\n"
        "    y += t[1]\n"
    )
    var fid_dn = FileId.INVALID
    var ast_dn: UInt32 = 0
    var fd_dn = DeclId.INVALID
    var ms_dn = ScopeId.INVALID
    var dm_dn_diag = DiagnosticEngine()
    var dm_dn = _setup_dm(
        dm_dn_diag, "r19_gapd_neg.mojo", r19_d_neg, fid_dn, ast_dn, fd_dn, ms_dn
    )
    run_phase4_comptime_pass(dm_dn, dm_dn_diag, [fd_dn], List[String](), 128)
    assert_true(_has_diag_code(dm_dn_diag, "comptime-non-implicitly-copyable"))

    # 8. Parity gap (e): transfer_caret, if_else, and tuple destructuring propagation
    var r19_e_negs: List[String] = [
        (
            "def main():\n    var t = (1, 2)\n    var t2 = t^\n    var i: Int ="
            " 0\n    _ = t2[i]\n"
        ),
        (
            "def main():\n    var c: Bool = True\n    var t = (1, 2)\n    var"
            " t2 = t if c else (3, 4)\n    var i: Int = 0\n    _ = t2[i]\n"
        ),
        (
            "def main():\n    var (a, b) = ((1, 2), 3)\n    var i: Int = 0\n   "
            " _ = a[i]\n    _ = b\n"
        ),
    ]
    for i in range(len(r19_e_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r19_gape_neg_" + String(i) + ".mojo",
            r19_e_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))


def test_m3b_r20_challenger_r19_bugs1_to_4_regressions() raises:
    # Bug 1: direct non-@staticmethod instance-method calls on runtime receivers in comptime contexts
    var b1_hdr = (
        "trait T:\n"
        "    @staticmethod\n"
        "    def ok() -> Bool: ...\n"
        "    def inst_ok(self) -> Bool: ...\n"
        "struct S(T):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "    def inst_ok(self) -> Bool: return self.x == 1\n"
        "    def inst_ok_p[N: Int](self) -> Bool: return self.x == N\n"
        "    @staticmethod\n"
        "    def ok() -> Bool: return True\n"
        "    @staticmethod\n"
        "    def static_ok() -> Bool: return True\n"
    )
    var b1_negs: List[String] = [
        b1_hdr
        + "def main():\n    var s: S = S(1)\n    comptime if s.inst_ok():"
        " pass\n",
        b1_hdr
        + "def main():\n    var s: S = S(1)\n    comptime if s.inst_ok_p[1]():"
        " pass\n",
        b1_hdr
        + "def f[U: T](u: U):\n    comptime if u.inst_ok(): pass\ndef main():"
        " pass\n",
        b1_hdr
        + "def main():\n    var s: S = S(1)\n    comptime assert s.inst_ok()\n",
        b1_hdr
        + "def f(s: S):\n    comptime X = s.inst_ok()\ndef main(): pass\n",
    ]
    for i in range(len(b1_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r20_b1_neg_" + String(i) + ".mojo",
            b1_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "non-comptime-value-in-comptime"))

    var b1_pos = (
        b1_hdr
        + "def f_static[U: T](u: U):\n"
        "    comptime if u.ok(): pass\n"
        "def main():\n"
        "    var s: S = S(1)\n"
        "    comptime if s.ok(): pass\n"
        "    comptime if type_of(s.inst_ok()) == Bool: pass\n"
        "    comptime if S.static_ok(): pass\n"
        "    comptime c = S(1)\n"
        "    comptime if c.inst_ok(): pass\n"
        "    comptime if c.inst_ok_p[1](): pass\n"
    )
    var fid_1p = FileId.INVALID
    var ast_1p: UInt32 = 0
    var fd_1p = DeclId.INVALID
    var ms_1p = ScopeId.INVALID
    var dm_1p_diag = DiagnosticEngine()
    var dm_1p = _setup_dm(
        dm_1p_diag, "r20_b1_pos.mojo", b1_pos, fid_1p, ast_1p, fd_1p, ms_1p
    )
    run_phase4_comptime_pass(dm_1p, dm_1p_diag, [fd_1p], List[String](), 128)
    assert_equal(dm_1p_diag.committed_error_count(), 0)

    # Bug 2: _ = <container/comp/tuple> and bare <container/comp/tuple> materialization
    var b2_hdr = (
        "trait AnyType:\n    pass\n"
        "trait Deinitable:\n    pass\n"
        "trait Movable:\n    pass\n"
        "trait Copyable(Movable):\n    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n    pass\n"
        "struct NonImplic(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
    )
    var b2_negs: List[String] = [
        b2_hdr + "def main():\n    comptime b = NonImplic()\n    _ = [b]\n",
        b2_hdr
        + "def main():\n    comptime b = NonImplic()\n    _ = [b for _ in"
        " range(1)]\n",
        b2_hdr
        + "def main():\n    comptime b = NonImplic()\n    _ = {k: b for k in"
        " range(1)}\n",
        b2_hdr
        + "def main():\n    comptime b = NonImplic()\n    _ = {b for _ in"
        " range(1)}\n",
        b2_hdr
        + 'def main():\n    comptime b = NonImplic()\n    _ = {"a": b}\n',
        b2_hdr + "def main():\n    comptime b = NonImplic()\n    _ = (b, 1)\n",
        b2_hdr + "def main():\n    comptime b = NonImplic()\n    _ = (b,)\n",
        b2_hdr
        + "def main():\n    comptime b = NonImplic()\n    _ = (1, [b])\n",
        b2_hdr + "def main():\n    comptime b = NonImplic()\n    [b]\n",
        b2_hdr
        + "def main():\n    comptime b = NonImplic()\n    [b for _ in"
        " range(1)]\n",
        b2_hdr + "def main():\n    comptime b = NonImplic()\n    (b, 1)\n",
    ]
    for i in range(len(b2_negs)):
        var fid = FileId.INVALID
        var ast_i: UInt32 = 0
        var fd = DeclId.INVALID
        var ms = ScopeId.INVALID
        var dm_diag = DiagnosticEngine()
        var dm = _setup_dm(
            dm_diag,
            "r20_b2_neg_" + String(i) + ".mojo",
            b2_negs[i],
            fid,
            ast_i,
            fd,
            ms,
        )
        run_phase4_comptime_pass(dm, dm_diag, [fd], List[String](), 128)
        assert_true(_has_diag_code(dm_diag, "comptime-non-implicitly-copyable"))

    var b2_pos = (
        b2_hdr
        + "def main():\n"
        "    comptime b = NonImplic()\n"
        "    _ = b\n"
        "    _ = (b)\n"
        "    _ = b.x\n"
        "    b\n"
        "    (b)\n"
        "    b.x\n"
    )
    var fid_2p = FileId.INVALID
    var ast_2p: UInt32 = 0
    var fd_2p = DeclId.INVALID
    var ms_2p = ScopeId.INVALID
    var dm_2p_diag = DiagnosticEngine()
    var dm_2p = _setup_dm(
        dm_2p_diag, "r20_b2_pos.mojo", b2_pos, fid_2p, ast_2p, fd_2p, ms_2p
    )
    run_phase4_comptime_pass(dm_2p, dm_2p_diag, [fd_2p], List[String](), 128)
    assert_equal(dm_2p_diag.committed_error_count(), 0)

    # Bug 3: trait-bound @staticmethod receiver in where clauses
    var b3_pos = (
        b1_hdr
        + "def f_where1[U: T](u: U) where u.ok(): pass\n"
        "def f_where2[U: T](u: U) where True or u.ok(): pass\n"
        "def main():\n"
        "    var s: S = S(1)\n"
        "    f_where2(s)\n"
    )
    var fid_3p = FileId.INVALID
    var ast_3p: UInt32 = 0
    var fd_3p = DeclId.INVALID
    var ms_3p = ScopeId.INVALID
    var dm_3p_diag = DiagnosticEngine()
    var dm_3p = _setup_dm(
        dm_3p_diag, "r20_b3_pos.mojo", b3_pos, fid_3p, ast_3p, fd_3p, ms_3p
    )
    run_phase4_comptime_pass(dm_3p, dm_3p_diag, [fd_3p], List[String](), 128)
    assert_equal(dm_3p_diag.committed_error_count(), 0)

    var b3_neg = (
        b1_hdr
        + "def f_bad[U: T](u: U) where u.inst_ok(): pass\ndef main(): pass\n"
    )
    var fid_3n = FileId.INVALID
    var ast_3n: UInt32 = 0
    var fd_3n = DeclId.INVALID
    var ms_3n = ScopeId.INVALID
    var dm_3n_diag = DiagnosticEngine()
    var dm_3n = _setup_dm(
        dm_3n_diag, "r20_b3_neg.mojo", b3_neg, fid_3n, ast_3n, fd_3n, ms_3n
    )
    run_phase4_comptime_pass(dm_3n, dm_3n_diag, [fd_3n], List[String](), 128)
    assert_true(_has_diag_code(dm_3n_diag, "non-comptime-value-in-comptime"))

    # Bug 4: __guard else: scope isolation against outer module/enclosing comptime
    var b4_pos = (
        "comptime k = 0\n"
        "def f_guard_multi():\n"
        "    var opt = Optional[Int](1)\n"
        "    __guard opt.__bool__(); case .Some(k) = opt else:\n"
        "        comptime assert k == 0\n"
        "        return\n"
        "def main():\n"
        "    var opt = Optional[Int](1)\n"
        "    if True:\n"
        "        __guard case .Some(k) = opt else:\n"
        "            comptime assert k == 0\n"
        "            return\n"
        "    comptime assert k == 0\n"
        "    f_guard_multi()\n"
    )
    var fid_4p = FileId.INVALID
    var ast_4p: UInt32 = 0
    var fd_4p = DeclId.INVALID
    var ms_4p = ScopeId.INVALID
    var dm_4p_diag = DiagnosticEngine()
    var dm_4p = _setup_dm(
        dm_4p_diag, "r20_b4_pos.mojo", b4_pos, fid_4p, ast_4p, fd_4p, ms_4p
    )
    run_phase4_comptime_pass(dm_4p, dm_4p_diag, [fd_4p], List[String](), 128)
    assert_equal(dm_4p_diag.committed_error_count(), 0)

    var b4_neg = (
        "comptime k = 0\n"
        "def main():\n"
        "    var opt = Optional[Int](1)\n"
        "    __guard case .Some(k) = opt else:\n"
        "        comptime assert k == 0\n"
        "        return\n"
        "    comptime assert k == 0\n"
    )
    var fid_4n = FileId.INVALID
    var ast_4n: UInt32 = 0
    var fd_4n = DeclId.INVALID
    var ms_4n = ScopeId.INVALID
    var dm_4n_diag = DiagnosticEngine()
    var dm_4n = _setup_dm(
        dm_4n_diag, "r20_b4_neg.mojo", b4_neg, fid_4n, ast_4n, fd_4n, ms_4n
    )
    run_phase4_comptime_pass(dm_4n, dm_4n_diag, [fd_4n], List[String](), 128)
    assert_true(_has_diag_code(dm_4n_diag, "non-comptime-value-in-comptime"))


def test_m3b_r21_parity_fixes_all_9() raises:
    # 1. FP/FN#2a, 2b-overload, 2c, FP#3, FP#4, multi-clause __guard, FN#5, FN#6, FN#8, type_of(method())
    var pos_src = (
        "struct Bool:\n"
        "    pass\n"
        "struct MyStatic:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    @staticmethod\n"
        "    def ok() -> Bool:\n"
        "        return Bool()\n"
        "    @staticmethod\n"
        "    def ok[N: Int]() -> Bool:\n"
        "        return Bool()\n"
        "    def inst_ok(self) -> Bool:\n"
        "        return Bool()\n"
        "struct SO:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    @staticmethod\n"
        "    def ok() -> Int:\n"
        "        return 1\n"
        "    def ok(self, a: Int) -> Int:\n"
        "        return a\n"
        "def get_s() -> MyStatic:\n"
        "    return MyStatic(1)\n"
        "def f_over[N: Int](s: SO) where N == 1 or s.ok() == 1:\n"
        "    pass\n"
        "comptime k = 0\n"
        "def f_fp4():\n"
        "    comptime assert k == 0\n"
        "    var k = 1\n"
        "    _ = k\n"
        "def f_fp3(x: Int):\n"
        "    comptime match (1, 2):\n"
        "        case (x, y) if x == 0:\n"
        "            comptime assert False\n"
        "        case ((a, b), c) if a == 1:\n"
        "            comptime assert False\n"
        "        case (1, 2):\n"
        "            pass\n"
        "        case _:\n"
        "            comptime assert False\n"
        "def main():\n"
        "    comptime b = MyStatic(1)\n"
        "    var y1 = b.ok()\n"
        "    var y2 = b.ok[3]()\n"
        "    _ = y1\n"
        "    _ = y2\n"
        "    var s: MyStatic = MyStatic(2)\n"
        "    comptime if False and s.ok():\n"
        "        pass\n"
        "    comptime if False and get_s().ok():\n"
        "        pass\n"
        "    comptime assert type_of(s.inst_ok()) == Bool\n"
        "    comptime assert type_of(s.ok()) == Bool\n"
        "    f_over[1](SO(1))\n"
        "    f_fp4()\n"
        "    f_fp3(5)\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r21_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(dm_p_diag.committed_error_count(), 0)

    # 2. Negative unit assertions for 2a(arg), 2c(get_s(i)/h.field), post-guard, FN#5, FN#6, FN#8
    var neg_cases: List[Tuple[String, String]] = [
        (
            "r21_2a_arg.mojo",
            (
                "struct B:\n"
                "    var x: Int\n"
                "    @staticmethod\n"
                "    def take(v: B):\n"
                "        pass\n"
                "def main():\n"
                "    comptime b = B(1)\n"
                "    b.take(b)\n"
            ),
        ),
        (
            "r21_2c_call_arg.mojo",
            (
                "struct S:\n"
                "    @staticmethod\n"
                "    def ok() -> Bool:\n"
                "        return True\n"
                "def get_s(i: Int) -> S:\n"
                "    return S()\n"
                "def main():\n"
                "    var i = 1\n"
                "    comptime if False and get_s(i).ok():\n"
                "        pass\n"
            ),
        ),
        (
            "r21_2c_live_call_arg.mojo",
            (
                "struct S:\n"
                "    @staticmethod\n"
                "    def ok() -> Bool:\n"
                "        return True\n"
                "def get_s(i: Int) -> S:\n"
                "    return S()\n"
                "def main():\n"
                "    var i = 1\n"
                "    comptime if get_s(i).ok():\n"
                "        pass\n"
            ),
        ),
        (
            "r21_2c_field.mojo",
            (
                "struct S:\n"
                "    @staticmethod\n"
                "    def ok() -> Bool:\n"
                "        return True\n"
                "struct H:\n"
                "    var field: S\n"
                "def main(h: H):\n"
                "    comptime if False and h.field.ok():\n"
                "        pass\n"
            ),
        ),
        (
            "r21_fn5_if_comp.mojo",
            (
                "struct NonIC:\n"
                "    var x: Int\n"
                "def main():\n"
                "    comptime b = NonIC(1)\n"
                "    if [b for _ in range(1)]:\n"
                "        pass\n"
            ),
        ),
        (
            "r21_fn5_while_list.mojo",
            (
                "struct NonIC:\n"
                "    var x: Int\n"
                "def main():\n"
                "    comptime b = NonIC(1)\n"
                "    while [b]:\n"
                "        break\n"
            ),
        ),
        (
            "r21_fn5_nested_lhs.mojo",
            (
                "struct NonIC:\n"
                "    var x: Int\n"
                "def main(g: List[List[Int]]):\n"
                "    comptime b = NonIC(1)\n"
                "    g[b][0] += 1\n"
            ),
        ),
        (
            "r21_fn6_comp.mojo",
            (
                "def main():\n"
                "    comptime for x in [1 for _ in range(1)]:\n"
                "        _ = x\n"
            ),
        ),
        (
            "r21_fn6_rt_list.mojo",
            "def main(i: Int):\n    comptime for x in [i]:\n        _ = x\n",
        ),
        (
            "r21_fn8_local_mut.mojo",
            "def main():\n    comptime x = 1\n    x = 2\n",
        ),
        (
            "r21_fn8_mod_mut.mojo",
            "comptime X = 1\ndef main():\n    X += 1\n",
        ),
        (
            "r21_fn8_nested_comptime_def.mojo",
            "def outer(i: Int):\n    comptime X[N: Int = i] = N\n",
        ),
        (
            "r21_fn8_nested_fn_def.mojo",
            "def outer(i: Int):\n    def inner[N: Int = i]():\n        pass\n",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            dm_n_diag.committed_error_count() > 0,
            msg="Expected failure for " + neg_cases[ci][0],
        )


def test_m3b_r22_regression_fixes_items1_to_6() raises:
    var hdr = (
        "trait AnyType:\n    pass\ntrait Deinitable:\n    pass\ntrait"
        " Movable:\n    pass\ntrait Copyable(Movable):\n    pass\ntrait"
        " ImplicitlyCopyable(Copyable):\n    pass\nstruct"
        " Int(ImplicitlyCopyable):\n    pass\nstruct"
        " Bool(ImplicitlyCopyable):\n    pass\nstruct NonICStatic(Copyable,"
        " Movable):\n    var x: Int\n    comptime InnerAlias[v: NonICStatic] ="
        " Inner[v]\n    def __init__(out self, x: Int = 1): self.x = x\n   "
        " @staticmethod\n    def make[v: NonICStatic]() -> Int: return v.x\n   "
        " @staticmethod\n    def ok[v: NonICStatic]() -> Bool: return True\n   "
        " def inst_ok[v: NonICStatic](self) -> Bool: return True\nstruct"
        " Inner[v: NonICStatic](Copyable, Movable):\n    var x: Int\n    def"
        " __init__(out self): self.x = 1\nstruct Maker(Copyable, Movable):\n   "
        " def __init__(out self): pass\n    def make_other(self) ->"
        " NonICStatic: return NonICStatic(1)\nstruct G[T: AnyType](Copyable,"
        " Movable):\n    def __init__(out self): pass\n    def inst_ok[v:"
        " NonICStatic](self) -> Bool: return True\n    def caller(self) ->"
        " Bool:\n        comptime b = NonICStatic()\n        return"
        " self.inst_ok[b]()\nstruct Holder:\n    var fns: List[def() ->"
        " Int]\nstruct MyIdx:\n    def __init__(out self): pass\n    def"
        " __getitem__(self, i: Int) -> Int: return i\nstruct P0[N: Int = 1]:\n "
        "   def __init__(out self): pass\nstruct P2[N: Int = 1, M: Int = N +"
        " 1]:\n    def __init__(out self): pass\nstruct P3[T: AnyType = Int, N:"
        " Int = 4]:\n    def __init__(out self): pass\nstruct S:\n    def"
        " __init__(out self, x: Int): pass\nstruct PUninf[T: AnyType]:\n    def"
        " __init__(out self): pass\n"
    )
    var pos_src = (
        hdr
        + "comptime B = NonICStatic\n"
        "comptime k = 0\n"
        "def f_nested_where():\n"
        "    def inner() where k == 0: pass\n"
        "    var k = 1\n"
        "    _ = k\n"
        "    inner()\n"
        "def f_ternary_ok(c: Bool, i: Int):\n"
        "    _ = ((1, 2) if c else MyIdx())[i]\n"
        "def f_destruct_ok():\n"
        "    var a = 0\n"
        "    var b = 0\n"
        "    (a, b) = (1, 2)\n"
        "def f_shadow_mut():\n"
        "    comptime x = 1\n"
        "    def inner(mut x: Int):\n"
        "        x = 2\n"
        "    var v = 0\n"
        "    inner(v)\n"
        "def main():\n"
        "    comptime b = NonICStatic()\n"
        "    var s = NonICStatic(1)\n"
        "    var m = Maker()\n"
        "    _ = NonICStatic.make[b]()\n"
        "    _ = b.ok[b]()\n"
        "    _ = s.inst_ok[b]()\n"
        "    _ = B.ok[b]()\n"
        "    _ = b.InnerAlias[b]()\n"
        "    _ = m.make_other().inst_ok[b]()\n"
        "    _ = G[Int]().caller()\n"
        "    if b.ok[b]():\n        pass\n"
        "    if type_of(b) == NonICStatic:\n        pass\n"
        "    if type_of(s.inst_ok[b]()) == Bool:\n        pass\n"
        "    f_nested_where()\n"
        "    comptime assert type_of(P0()) == P0[1]\n"
        "    comptime assert type_of(P2()) == P2[1, 2]\n"
        "    comptime assert type_of(P3()) == P3[Int, 4]\n"
        "    comptime assert type_of(S(1)) == S\n"
        "    f_ternary_ok(True, 0)\n"
        "    f_destruct_ok()\n"
        "    f_shadow_mut()\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r22_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(dm_p_diag.committed_error_count(), 0)

    var neg_cases: List[Tuple[String, String, String]] = [
        (
            "r22_hfns_b.mojo",
            hdr
            + "def main(h: Holder):\n    comptime b = NonICStatic()\n    _"
            " = h.fns[b]()\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_fns_b.mojo",
            hdr
            + "def main(fns: List[def() -> Int]):\n    comptime b ="
            " NonICStatic()\n    _ = fns[b]()\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_dict_if.mojo",
            hdr
            + 'def main():\n    comptime b = NonICStatic()\n    if {"a": b}:\n'
            "        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_dict_for.mojo",
            hdr
            + 'def main():\n    comptime b = NonICStatic()\n    for k in {"a":'
            " b}:\n        _ = k\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_dict_guard.mojo",
            hdr
            + 'def main():\n    comptime b = NonICStatic()\n    __guard {"a":'
            " b} else:\n        return\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_dict_match.mojo",
            hdr
            + 'def main():\n    comptime b = NonICStatic()\n    match {"a":'
            " b}:\n        case _:\n            pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_if_sub_list.mojo",
            hdr
            + "def main():\n    comptime b = NonICStatic()\n    if [b][0]:\n   "
            "     pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_if_sub_comp.mojo",
            hdr
            + "def main():\n    comptime b = NonICStatic()\n    if [b for _ in"
            " range(1)][0]:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_if_sub_tup.mojo",
            hdr
            + "def main():\n    comptime b = NonICStatic()\n    if (b, 1)[0]:\n"
            "        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_for_sub_nested.mojo",
            hdr
            + "def main():\n    comptime b = NonICStatic()\n    for x in"
            " [[b]][0]:\n        _ = x.x\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_where_violated.mojo",
            (
                "comptime k = 0\ndef f():\n    def inner() where k == 1: pass\n"
                "    var k = 1\n    _ = k\n    inner()\ndef main(): f()\n"
            ),
            "where-violated",
        ),
        (
            "r22_where_after_var.mojo",
            (
                "comptime k = 0\ndef f():\n    var k = 1\n    def inner() where"
                " k == 0: pass\n    _ = k\n    inner()\ndef main(): f()\n"
            ),
            "non-comptime-value-in-comptime",
        ),
        (
            "r22_typeof_puninf.mojo",
            hdr
            + "def main():\n    comptime assert type_of(PUninf()) =="
            " PUninf[Int]\n",
            "comptime-assert-failed",
        ),
        (
            "r22_ternary_tup.mojo",
            "def f(c: Bool, i: Int):\n    _ = ((1, 2) if c else (3, 4))[i]\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r22_param_assign.mojo",
            "def f[X: Int]():\n    X = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r22_param_aug.mojo",
            "def f[X: Int]():\n    X += 1\n",
            "cannot-mutate-immutable",
        ),
        (
            "r22_param_spec.mojo",
            "def f[X: Int]():\n    X = 2\ndef main():\n    f[1]()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r22_destruct_imm.mojo",
            (
                "def main():\n    comptime x = 1\n    var y = 0\n    (x, y) ="
                " (2, 3)\n"
            ),
            "cannot-mutate-immutable",
        ),
        (
            "r22_typeof_list_b.mojo",
            hdr
            + "def main():\n    comptime b = NonICStatic()\n    if"
            " type_of([b]) == List[NonICStatic]:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r22_typeof_tup_b.mojo",
            hdr
            + "def main():\n    comptime b = NonICStatic()\n    if type_of((b,"
            " 1)) == Tuple[NonICStatic, Int]:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r23_challenger_r22_findings_1_to_5() raises:
    var hdr = (
        "trait AnyType:\n    pass\ntrait Deinitable:\n    pass\ntrait"
        " Movable:\n    pass\ntrait Copyable(Movable):\n    pass\ntrait"
        " ImplicitlyCopyable(Copyable):\n    pass\nstruct"
        " Int(ImplicitlyCopyable):\n    pass\nstruct"
        " Bool(ImplicitlyCopyable):\n    pass\nstruct"
        " MutAnyOrigin(ImplicitlyCopyable):\n    pass\nstruct List[T:"
        " AnyType](Movable):\n    def __init__(out self): pass\n    def"
        " __getitem__(self, i: Int) -> Int: return i\n    def"
        " __setitem__(mut self, i: Int, v: Int): pass\nstruct Array[T:"
        " AnyType, N: Int](Movable):\n    def __init__(out self): pass\nstruct"
        " MutSpan[T: AnyType, origin: AnyType](ImplicitlyCopyable):\n    def"
        " __setitem__(self, i: Int, v: Int): pass\nstruct NonIC(Copyable,"
        " Movable):\n    var x: Int\n    def __init__(out self, x: Int = 1):"
        " self.x = x\n    def inst_ok(self) -> Bool: return True\nstruct"
        " NonICBool(Movable):\n    var flag: Bool\n    def __init__(out"
        " self): self.flag = True\n    def __bool__(self) -> Bool: return"
        " self.flag\n    @staticmethod\n    def ok[v: Self]() -> Bool:"
        " return True\nstruct H(Movable):\n    var b: NonICBool\n    var x:"
        " Int\n    comptime B = NonICBool()\n    def __init__(out self):"
        " self.b = NonICBool(); self.x = 1\nstruct Inner[v: Int]:\n    def"
        " __init__(out self): pass\nstruct S:\n    comptime InnerAlias[v:"
        " Int] = Inner[v]\n    def __init__(out self): pass\nstruct"
        " S2:\n    var x: Int\n    def __init__(out self, x: Int): self.x ="
        " x\nstruct PtIC(Copyable, Movable, ImplicitlyCopyable):\n    var x:"
        " Int\n    def __init__(out self, x: Int): self.x = x\n"
    )
    var pos_src = (
        hdr
        + "comptime k = 0\n"
        "def f_nested_ct_after():\n"
        "    def inner() where k == 0:\n"
        "        pass\n"
        "    comptime k = 1\n"
        "    _ = k\n"
        "    inner()\n"
        "def f_span[s: MutSpan[Int, MutAnyOrigin]]():\n"
        "    s[0] = 3\n"
        "def main():\n"
        "    comptime b = NonIC()\n"
        "    comptime nb = NonICBool()\n"
        "    comptime h = H()\n"
        "    var s = NonIC()\n"
        "    var s_alias = S()\n"
        "    _ = s_alias\n"
        "    if type_of(b) == NonIC:\n        pass\n"
        "    comptime assert type_of(b) == NonIC\n"
        "    if type_of(s.inst_ok()) == Bool:\n        pass\n"
        "    if nb.flag:\n        pass\n"
        "    if nb.ok[nb]():\n        pass\n"
        "    if h.x > 0:\n        pass\n"
        "    var h_rt = H()\n"
        "    if h_rt.b:\n        pass\n"
        "    match nb:\n        case _:\n            pass\n"
        "    _ = S.InnerAlias[1]()\n"
        "    var s2 = S2(0)\n"
        "    s2.x = 2\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    xs[0] = 3\n"
        "    f_nested_ct_after()\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r23_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(dm_p_diag.committed_error_count(), 0)

    var neg_cases: List[Tuple[String, String, String]] = [
        (
            "r23_f1_var_typeof_list.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    var _t ="
            " type_of([b])\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f1_assert_typeof_list.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    comptime assert"
            " type_of([b]) == Array[NonIC, 1]\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f2_if_nb.mojo",
            hdr
            + "def main():\n    comptime nb = NonICBool()\n    if nb:\n       "
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f2_while_nb.mojo",
            hdr
            + "def main():\n    comptime nb = NonICBool()\n    while nb:\n    "
            "    break\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f2_guard_nb.mojo",
            hdr
            + "def main():\n    comptime nb = NonICBool()\n    __guard nb"
            " else:\n        return\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f2_if_HB.mojo",
            hdr + "def main():\n    if H.B:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f2_if_hb.mojo",
            hdr
            + "def main():\n    comptime h = H()\n    if h.b:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r23_f3_s_alias_rt.mojo",
            hdr
            + "def main():\n    var i = 1\n    var s = S()\n    _ ="
            " s.InnerAlias[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r23_f3_S_alias_rt.mojo",
            hdr + "def main():\n    var i = 1\n    _ = S.InnerAlias[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r23_f4_ct_field_ic.mojo",
            hdr + "def main():\n    comptime p = PtIC(1)\n    p.x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r23_f4_param_field_ic.mojo",
            hdr
            + "def f[p: PtIC]():\n    p.x = 2\ndef main():\n    f[PtIC(1)]()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r23_f4_ct_tup_sub.mojo",
            "def main():\n    comptime tup = (1, 2)\n    tup[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r23_f4_ct_arr_sub.mojo",
            "def main():\n    comptime arr = [1, 2]\n    arr[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r23_f4_param_list_sub.mojo",
            (
                "def f[arr: List[Int]]():\n    arr[0] = 3\ndef main():\n   "
                " f[[1, 2]]()\n"
            ),
            "cannot-mutate-immutable",
        ),
        (
            "r23_f4_self_param.mojo",
            (
                "struct SX[X: Int]:\n    def __init__(out self): pass\n    def"
                " m(self):\n        Self.X = 2\n"
            ),
            "cannot-mutate-immutable",
        ),
        (
            "r23_f5_where_after_ct.mojo",
            (
                "comptime k = 0\ndef f():\n    comptime k = 1\n    def inner()"
                " where k == 0:\n        pass\n    _ = k\n    inner()\ndef"
                " main():\n    f()\n"
            ),
            "where-violated",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r24_challenger_r23_and_reviewer_r23_fixes() raises:
    var hdr = (
        "trait AnyType:\n    pass\ntrait Deinitable:\n    pass\ntrait"
        " Movable:\n    pass\ntrait Copyable(Movable):\n    pass\ntrait"
        " ImplicitlyCopyable(Copyable):\n    pass\nstruct"
        " Int(ImplicitlyCopyable):\n    pass\nstruct"
        " Bool(ImplicitlyCopyable):\n    pass\nstruct"
        " MutAnyOrigin(ImplicitlyCopyable):\n    pass\nstruct"
        " ImmutAnyOrigin(ImplicitlyCopyable):\n    pass\nstruct"
        " MutOrigin(ImplicitlyCopyable):\n    pass\nstruct"
        " ImmOrigin(ImplicitlyCopyable):\n    pass\nstruct List[T:"
        " AnyType](Movable):\n    def __init__(out self): pass\n    def"
        " __getitem__(self, i: Int) -> Int: return i\n    def"
        " __setitem__(mut self, i: Int, v: Int): pass\nstruct Array[T:"
        " AnyType, N: Int](Movable):\n    def __init__(out self): pass\nstruct"
        " Span[T: AnyType, origin: AnyType](ImplicitlyCopyable):\n    def"
        " __setitem__(self, i: Int, v: Int): pass\nstruct MutSpan[T: AnyType,"
        " origin: AnyType](ImplicitlyCopyable):\n    def __setitem__(self, i:"
        " Int, v: Int): pass\nstruct ImmSpan[T: AnyType,"
        " origin: AnyType](ImplicitlyCopyable):\n    def __setitem__(self, i:"
        " Int, v: Int): pass\nstruct Pointer[T: AnyType,"
        " origin: AnyType](ImplicitlyCopyable):\n    def __getitem__(self) ->"
        " Int: return 0\nstruct MutPointer[T: AnyType,"
        " origin: AnyType](ImplicitlyCopyable):\n    def __getitem__(self) ->"
        " Int: return 0\nstruct ImmPointer[T: AnyType,"
        " origin: AnyType](ImplicitlyCopyable):\n    def __getitem__(self) ->"
        " Int: return 0\nstruct NonIC(Movable):\n    var flag: Bool\n    def"
        " __init__(out self, x: Int = 1): self.flag = True\n    def"
        " __bool__(self) -> Bool: return self.flag\nstruct Holder(Movable):\n "
        "   var b: NonIC\n    var x: Int\n    def __init__(out self, x: Int):"
        " self.b = NonIC(x); self.x = x\ndef make_h() -> Holder: return"
        " Holder(1)\nstruct Inner(Movable):\n    var b: NonIC\n    def"
        " __init__(out self): self.b = NonIC(1)\nstruct Outer(Movable):\n   "
        " var inner: Inner\n    def __init__(out self): self.inner ="
        " Inner()\nstruct SA:\n    comptime X = 1\n    var field: Int\n    def"
        " __init__(out self): self.field = 0\nstruct SX[X: Int]:\n    def"
        " __init__(out self): pass\n"
    )
    var pos_src = (
        hdr
        + "comptime b_mod = NonIC(1)\n"
        "comptime T_mod_ok = type_of(b_mod)\n"
        "def f_mutspan[s: MutSpan[Int, MutAnyOrigin]]():\n    s[0] = 3\n"
        "def f_span_mut[s: Span[Int, MutAnyOrigin]]():\n    s[0] = 3\n"
        "def f_ptr_mut[p: Pointer[Int, MutAnyOrigin]]():\n    p[] = 3\n"
        "def f_mutptr[p: MutPointer[Int, MutAnyOrigin]]():\n    p[] = 3\n"
        "def f_o_mut[o: MutOrigin, s: Span[Int, o]]():\n    s[0] = 3\n"
        "def main():\n"
        "    var h_rt = Holder(1)\n"
        "    if h_rt.b:\n        pass\n"
        "    comptime h_ct = Holder(1)\n"
        "    if h_ct.x > 0:\n        pass\n"
        "    if make_h().b:\n        pass\n"
        "    if type_of(b_mod) == NonIC:\n        pass\n"
        "    if type_of(h_ct.b) == NonIC:\n        pass\n"
        "    var sa = SA()\n"
        "    sa.field = 2\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r24_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(dm_p_diag.committed_error_count(), 0)

    var neg_cases: List[Tuple[String, String, String]] = [
        (
            "r24_f1_if_hb_arg.mojo",
            hdr
            + "def main():\n    comptime h = Holder(1)\n    if h.b:\n       "
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f1_while_hb_arg.mojo",
            hdr
            + "def main():\n    comptime h = Holder(1)\n    while h.b:\n       "
            " break\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f1_guard_hb_arg.mojo",
            hdr
            + "def main():\n    comptime h = Holder(1)\n    __guard h.b"
            " else:\n        return\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f1_if_hb_fn.mojo",
            hdr
            + "def main():\n    comptime h = make_h()\n    if h.b:\n       "
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f1_if_nested_o_inner_b.mojo",
            hdr
            + "def main():\n    comptime o = Outer()\n    if o.inner.b:\n      "
            "  pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_mod_alias_list.mojo",
            hdr
            + "comptime b = NonIC(1)\ncomptime T = type_of([b])\ndef main():"
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_fn_alias_list.mojo",
            hdr
            + "def main():\n    comptime b = NonIC(1)\n    comptime T ="
            " type_of([b])\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_fn_alias_tup.mojo",
            hdr
            + "def main():\n    comptime b = NonIC(1)\n    comptime T ="
            " type_of((b, 1))\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_comptime_for_list.mojo",
            hdr
            + "def main():\n    comptime b = NonIC(1)\n    comptime for _ in"
            " [type_of([b])]:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_if_typeof_ternary.mojo",
            hdr
            + "def main():\n    comptime b = NonIC(1)\n    if type_of(b if"
            " True else b) == NonIC:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_var_typeof_ternary.mojo",
            hdr
            + "def main():\n    comptime b = NonIC(1)\n    var _t = type_of(b"
            " if True else b)\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f2_if_typeof_cond_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC(1)\n    if type_of(1 if b"
            " else 2) == Int:\n        pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r24_f3_immspan.mojo",
            hdr + "def f[s: ImmSpan[Int, ImmutAnyOrigin]]():\n    s[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f3_span_immut.mojo",
            hdr + "def f[s: Span[Int, ImmutAnyOrigin]]():\n    s[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f3_ptr_immut.mojo",
            hdr + "def f[p: Pointer[Int, ImmutAnyOrigin]]():\n    p[] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f3_immptr.mojo",
            hdr + "def f[p: ImmPointer[Int, MutAnyOrigin]]():\n    p[] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f3_rt_immspan.mojo",
            hdr + "def f(s: ImmSpan[Int, ImmutAnyOrigin]):\n    s[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f3_o_imm.mojo",
            hdr + "def f[o: ImmOrigin, s: Span[Int, o]]():\n    s[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f4_sa_x.mojo",
            hdr + "def main():\n    SA.X = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f4_sx_1_x.mojo",
            hdr + "def main():\n    SX[1].X = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f4_inst_x.mojo",
            hdr + "def main():\n    var s = SA()\n    s.X = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r24_f4_inst_param_x.mojo",
            hdr + "def main():\n    var s = SX[1]()\n    s.X = 2\n",
            "cannot-mutate-immutable",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r25_clusters_1_to_6() raises:
    var hdr = (
        "trait AnyType:\n    pass\n"
        "trait Deinitable:\n    pass\n"
        "trait Movable:\n    pass\n"
        "trait Copyable(Movable):\n    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n    pass\n"
        "struct Int(ImplicitlyCopyable):\n    pass\n"
        "struct Bool(ImplicitlyCopyable):\n    pass\n"
        "struct MutAnyOrigin(ImplicitlyCopyable):\n    pass\n"
        "struct ImmutAnyOrigin(ImplicitlyCopyable):\n    pass\n"
        "struct MutOrigin(ImplicitlyCopyable):\n    pass\n"
        "struct ImmOrigin(ImplicitlyCopyable):\n    pass\n"
        "struct List[T: AnyType](Movable):\n"
        "    def __init__(out self): pass\n"
        "    def __getitem__(self, i: Int) -> Int: return i\n"
        "struct Array[T: AnyType, N: Int](Movable):\n"
        "    def __init__(out self): pass\n"
        "    def __getitem__(self, i: Int) -> Int: return i\n"
        "    def copy(self) -> Self: return Self()\n"
        "struct MutSpan[T: AnyType, origin: AnyType](ImplicitlyCopyable):\n"
        "    def __setitem__(self, i: Int, v: Int): pass\n"
        "struct Optional[T: Movable](Movable):\n"
        "    def __init__(out self, var v: Self.T): pass\n"
        "    comptime Some = Optional\n"
        "struct NonIC(Movable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, x: Int = 1): self.flag = True\n"
        "    def __bool__(self) -> Bool: return self.flag\n"
        "    def inst_bool(self) -> Bool: return self.flag\n"
        "    @staticmethod\n"
        "    def static_ok() -> Int: return 1\n"
        "    def __eq__(self, other: Self) -> Bool: return True\n"
        "struct PairNonIC(Movable):\n"
        "    var a: NonIC\n"
        "    var b: NonIC\n"
        "    def __init__(out self): self.a = NonIC(); self.b = NonIC()\n"
        "struct Holder(Movable):\n"
        "    var b: NonIC\n"
        "    def __init__(out self): self.b = NonIC()\n"
        "struct P0(ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "    def inst_ok[T: AnyType](self) -> Int: return 1\n"
        "    def inst_nonic(self) -> NonIC: return NonIC()\n"
        "struct W[T: AnyType](ImplicitlyCopyable):\n"
        "    comptime OK = 1\n"
        "    def __init__(out self): pass\n"
        "struct Inner[N: Int](ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "struct Inner2[A: Int, B: Int](ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "comptime TopGen = Inner\n"
        "struct SGen(ImplicitlyCopyable):\n"
        "    comptime C = 1\n"
        "    comptime AliasToStruct = Inner\n"
        "    comptime InnerAlias = Inner\n"
        "    def __init__(out self): pass\n"
        "struct GGen[T: AnyType](ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "    def make_s(self) -> SGen: return SGen()\n"
        "struct SA:\n"
        "    comptime ARR = [1, 2]\n"
        "struct SX[X: Int]:\n"
        "    comptime C = 1\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 0\n"
        "    def m_ok(mut self): self.x = 2\n"
        "struct PtIC(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "struct HolderP[P: PtIC]:\n"
        "    def __init__(out self): pass\n"
        "def take(v: NonIC) -> Int: return 1\n"
        "comptime k_mod = 0\n"
    )
    var pos_src = (
        hdr
        + "def c1_guard_ok():\n"
        "    comptime b = NonIC()\n"
        "    comptime h = Holder()\n"
        "    __guard case _ = b else: return\n"
        "    __guard case _ = h.b else: return\n"
        "def c2_shadow_ok():\n"
        "    comptime assert k_mod == 0\n"
        "    comptime m = k_mod\n"
        "    comptime assert m == 0\n"
        "    comptime if k_mod == 0:\n"
        "        pass\n"
        "    else:\n"
        "        comptime assert False\n"
        "    comptime k_mod = 1\n"
        "    comptime assert k_mod == 1\n"
        "    if True:\n"
        "        comptime k_mod = 2\n"
        "        comptime assert k_mod == 2\n"
        "    comptime assert k_mod == 1\n"
        "def c2_where_ok():\n"
        "    def inner() where k_mod == 0:\n"
        "        pass\n"
        "    def k_mod():\n"
        "        pass\n"
        "    inner()\n"
        "    k_mod()\n"
        "def c5_generic_ok[T: AnyType, N: Int](xs: List[T], ys: Array[Int,"
        " N]):\n"
        "    _ = xs\n"
        "    _ = ys\n"
        "def main():\n"
        "    comptime b = NonIC()\n"
        "    comptime h = Holder()\n"
        "    comptime p = PairNonIC()\n"
        "    comptime t = (NonIC(), NonIC())\n"
        "    if case _ = b: pass\n"
        "    if case (_) = b: pass\n"
        "    if case var _ = b: pass\n"
        "    if case ref _ = b: pass\n"
        "    if case _ | _ = b: pass\n"
        "    while case _ = b: break\n"
        "    match b:\n"
        "        case _:\n"
        "            pass\n"
        "    if case (_, _) = t: pass\n"
        "    match t:\n"
        "        case (_, _):\n"
        "            pass\n"
        "    if case PairNonIC(a=_, b=_) = p: pass\n"
        "    if case NonIC() = b: pass\n"
        "    if case _ = h.b: pass\n"
        "    comptime p0 = P0()\n"
        "    if type_of(b) == NonIC: pass\n"
        "    if type_of(h.b) == NonIC: pass\n"
        "    if type_of(comptime(b)) == NonIC: pass\n"
        "    if type_of(b.static_ok()) == Int: pass\n"
        "    if type_of(p0.inst_ok[NonIC]()) == Int: pass\n"
        "    if type_of(p0.inst_nonic()) == NonIC: pass\n"
        "    comptime xs = [1, 2]\n"
        "    comptime assert xs[0] == 1\n"
        "    comptime v = xs[0]\n"
        "    var y = v\n"
        "    _ = y\n"
        "    if comptime(xs[0]) > 0: pass\n"
        "    comptime for x in xs:\n"
        "        _ = x\n"
        "    var i = 1\n"
        "    _ = Inner[type_of(i)]()\n"
        "    _ = Inner[SGen.C]()\n"
        "    var sx = SX[1]()\n"
        "    sx.m_ok()\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r25_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(dm_p_diag.committed_error_count(), 0)

    var neg_cases: List[Tuple[String, String, String]] = [
        # Cluster 1
        (
            "r25_c1_if_as_y.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if case _ as y = b: _"
            " = y\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c1_guard_as_y.mojo",
            hdr
            + "def f():\n    comptime b = NonIC()\n    __guard case _ as y = b"
            " else: return\n    _ = y\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c1_match_opt_wild.mojo",
            hdr
            + "def main():\n    comptime opt = Optional[NonIC](NonIC())\n   "
            " match opt:\n        case .Some(_):\n            pass\n       "
            " case _:\n            pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c1_match_guard_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    match 1:\n       "
            " case _ if b:\n            pass\n        case _:\n           "
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c1_if_wild_list_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if case _ = [b]:"
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c1_if_wild_take_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if case _ = take(b):"
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        # Cluster 3
        (
            "r25_c3_where_typeof.mojo",
            hdr
            + "comptime b = NonIC()\ndef f() where type_of([b]) == Array[NonIC,"
            " 1]: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_fn_param_typeof.mojo",
            hdr + "comptime b = NonIC()\ndef f(x: type_of([b])): _ = x\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_fn_ret_typeof.mojo",
            hdr
            + "comptime b = NonIC()\ndef f() -> type_of([b]): return"
            " [NonIC()]\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_var_annot_typeof.mojo",
            hdr
            + "comptime b = NonIC()\ndef main():\n    var x: type_of([b]) ="
            " [NonIC()]\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_comptime_match_typeof.mojo",
            hdr
            + "comptime b = NonIC()\ndef main():\n    comptime match"
            " type_of([b]):\n        case _:\n            pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_origin_of_list.mojo",
            hdr + "comptime b = NonIC()\ncomptime O = origin_of([b])\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_typeof_take_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if type_of(take(b))"
            " == Int: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_typeof_inst_bool.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if"
            " type_of(b.inst_bool()) == Bool: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_typeof_not_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if type_of(not b) =="
            " Bool: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c3_typeof_eq_b.mojo",
            hdr
            + "def main():\n    comptime b = NonIC()\n    if type_of(b == b) =="
            " Bool: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        # Cluster 4
        (
            "r25_c4_arr_sub0.mojo",
            hdr
            + "def main():\n    comptime xs = [1, 2]\n    if xs[0] > 0: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c4_arr_for.mojo",
            hdr
            + "def main():\n    comptime xs = [1, 2]\n    for x in xs: _ = x\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c4_arr_var_sub0.mojo",
            hdr
            + "def main():\n    comptime xs = [1, 2]\n    var v = xs[0]\n    _"
            " = v\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c4_sa_arr_copy.mojo",
            hdr + "def main():\n    var a = SA.ARR.copy()\n    _ = a\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r25_c4_list_typed_if.mojo",
            hdr
            + "def main():\n    comptime xs: List[Int] = [1, 2]\n    if xs:"
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        # Cluster 5
        (
            "r25_c5_inner_i.mojo",
            hdr + "def main():\n    var i = 1\n    _ = Inner[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_topgen_i.mojo",
            hdr + "def main():\n    var i = 1\n    _ = TopGen[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_sgen_alias_i.mojo",
            hdr
            + "def main():\n    var i = 1\n    _ = SGen.AliasToStruct[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_inst_sgen_alias_i.mojo",
            hdr
            + "def main():\n    var i = 1\n    var s = SGen()\n    _ ="
            " s.AliasToStruct[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_chained_call_alias_i.mojo",
            hdr
            + "def main():\n    var i = 1\n    var g = GGen[Int]()\n    _ ="
            " g.make_s().InnerAlias[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_var_annot_i.mojo",
            hdr
            + "def main():\n    var i = 1\n    var x: Inner[i] = Inner[1]()\n  "
            "  _ = x\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_nested_def_param_i.mojo",
            hdr + "def f(i: Int):\n    def g(x: Inner[i]): _ = x\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r25_c5_nested_def_ret_i.mojo",
            hdr
            + "def f(i: Int):\n    def g() -> Inner[i]: return Inner[1]()\n",
            "non-comptime-value-in-comptime",
        ),
        # Cluster 6
        (
            "r25_c6_mut_self_X.mojo",
            hdr
            + "struct SX2[X: Int]:\n    def __init__(out self): pass\n    def"
            " m(mut self): self.X = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r25_c6_mut_self_C.mojo",
            hdr
            + "struct SX3[X: Int]:\n    comptime C = 1\n    def __init__(out"
            " self): pass\n    def m(mut self): self.C = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r25_c6_mut_self_P_x.mojo",
            hdr
            + "struct HP2[P: PtIC]:\n    def __init__(out self): pass\n    def"
            " m(mut self): self.P.x = 2\n",
            "cannot-mutate-immutable",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r26_challenges_1_to_4_and_if_else() raises:
    var hdr = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Copyable(AnyType):\n"
        "    pass\n"
        "trait Movable(AnyType):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "struct Int(ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "struct Bool(ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "struct String(ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "struct List[T: AnyType](Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct Dict[K: AnyType, V: AnyType](Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct Set[T: AnyType](Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "def len[T: AnyType](x: T) -> Int: return 0\n"
        "struct Inner[N: Int](ImplicitlyCopyable):\n"
        "    comptime V: Int = Self.N\n"
        "    def __init__(out self): pass\n"
        "struct SGen(ImplicitlyCopyable):\n"
        "    comptime C = 1\n"
        "    comptime InnerAlias = Inner\n"
        "    def __init__(out self): pass\n"
        "struct Box[T: AnyType](ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "    def check_box_eq[T2: AnyType](self) where Box[T2] == Box[Int]:"
        " pass\n"
        "    def check_self_eq[T2: AnyType](self) where Box[Self.T] =="
        " Box[Int]: pass\n"
        "def where_box_eq[T: AnyType]() where Box[T] == Box[Int]: pass\n"
        "def where_list_eq[T: AnyType]() where List[T] == List[Int]: pass\n"
        "comptime k_mod = 0\n"
    )

    var pos_src = (
        hdr
        + "def c1_ok(i: Int):\n"
        "    def g1(x: Int = 1): _ = x\n"
        "    def g2[X: Int](x: Int = Inner[X].V): _ = x\n"
        "    def g3[N: Int = 42](): comptime assert N == 42\n"
        "    comptime x1: Inner[1] = Inner[1]()\n"
        "    _ = x1\n"
        "    g1()\n"
        "    g2[2]()\n"
        "    g3()\n"
        "def c2_ok():\n"
        "    comptime d = {1: 2}\n"
        "    comptime d2 = d\n"
        "    comptime s = {1, 2}\n"
        "    comptime assert len(d) == 1\n"
        "    comptime assert len(d2) == 1\n"
        "    comptime n = len(s)\n"
        "    comptime assert n == 2\n"
        "def c3_ok():\n"
        "    where_box_eq[Int]()\n"
        "    Box[Int]().check_box_eq[Int]()\n"
        "    Box[Int]().check_self_eq[Int]()\n"
        "    where_list_eq[Int]()\n"
        "def c4_ok():\n"
        "    comptime m = k_mod\n"
        "    comptime assert m == 0\n"
        "    comptime k_mod = 1\n"
        "    comptime assert k_mod == 1\n"
        "def c4_ok2():\n"
        "    comptime m = k_mod + 1\n"
        "    comptime assert m == 1\n"
        "def main():\n"
        "    c1_ok(1)\n"
        "    c2_ok()\n"
        "    c3_ok()\n"
        "    c4_ok()\n"
        "    c4_ok2()\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r26_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(dm_p_diag.committed_error_count(), 0)

    var neg_cases: List[Tuple[String, String, String]] = [
        # Challenge 1
        (
            "r26_c1_def_arg_default_i.mojo",
            hdr + "def f(i: Int):\n    def g(x: Int = Inner[i].V): _ = x\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r26_c1_def_param_default_i.mojo",
            hdr + "def f(i: Int):\n    def g[N: Int = Inner[i].V](): pass\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r26_c1_local_ct_ann_i.mojo",
            hdr + "def f(i: Int):\n    comptime x: Inner[i] = Inner[1]()\n",
            "non-comptime-value-in-comptime",
        ),
        # Challenge 2
        (
            "r26_c2_dict_lit_rt.mojo",
            hdr + "comptime d = {1: 2}\ndef main():\n    if len(d) > 0: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r26_c2_dict_typed_rt.mojo",
            hdr
            + "comptime d: Dict[Int, Int] = {1: 2}\ndef main():\n    if"
            " len(d) > 0: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r26_c2_set_lit_rt.mojo",
            hdr + "comptime s = {1, 2}\ndef main():\n    if len(s) > 0: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r26_c2_set_for_rt.mojo",
            hdr + "comptime s = {1, 2}\ndef main():\n    for x in s: _ = x\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r26_c2_dict_ctor_rt.mojo",
            hdr
            + "comptime d = Dict[Int, Int]()\ndef main():\n    if len(d) > 0:"
            " pass\n",
            "comptime-non-implicitly-copyable",
        ),
        (
            "r26_c2_set_ctor_rt.mojo",
            hdr
            + "comptime s = Set[Int]()\ndef main():\n    if len(s) > 0: pass\n",
            "comptime-non-implicitly-copyable",
        ),
        # Challenge 3
        (
            "r26_c3_box_eq_neg.mojo",
            hdr + "def main():\n    where_box_eq[String]()\n",
            "where-violated",
        ),
        (
            "r26_c3_list_eq_neg.mojo",
            hdr + "def main():\n    where_list_eq[String]()\n",
            "where-violated",
        ),
        # Challenge 4
        (
            "r26_c4_self_shadow_k.mojo",
            hdr + "def f():\n    comptime k_mod = k_mod + 1\n",
            "recursive-decl-cycle",
        ),
        (
            "r26_c4_unshadowed_k.mojo",
            hdr + "def f():\n    comptime k_local = k_local + 1\n",
            "recursive-decl-cycle",
        ),
        (
            "r26_c4_nested_outer_k.mojo",
            hdr
            + "def outer():\n    comptime k_n = 0\n    def f():\n       "
            " comptime k_n = k_n + 1\n        comptime assert k_n == 1\n   "
            " f()\n",
            "recursive-decl-cycle",
        ),
        # Minor Finding 1
        (
            "r26_m1_ifelse_alias_i.mojo",
            hdr
            + "def f(c: Bool, i: Int):\n    _ = (SGen() if c else"
            " SGen()).InnerAlias[i]()\n",
            "non-comptime-value-in-comptime",
        ),
        (
            "r26_m1_ifelse_const_assign.mojo",
            hdr + "def f(c: Bool):\n    (SGen() if c else SGen()).C = 2\n",
            "cannot-mutate-immutable",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r27_holistic_fixes() raises:
    var hdr = (
        "struct ImmutAnyOrigin:\n"
        "    pass\n"
        "struct String:\n"
        "    def __init__(out self): pass\n"
        "struct OtherTy:\n"
        "    def __init__(out self): pass\n"
        "struct Pair[A: AnyType, B: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "struct BoxDef[T: AnyType, N: Int = 1]:\n"
        "    def __init__(out self): pass\n"
        "struct BoxDep[N: Int, M: Int = N + 1]:\n"
        "    def __init__(out self): pass\n"
        "def need_boxdef_eq[T: AnyType]() where BoxDef[T] == BoxDef[String, 1]:"
        " pass\n"
        "def need_boxdef_kw[T: AnyType]() where BoxDef[T] == BoxDef[String,"
        " N=1]: pass\n"
        "def need_boxdep[N: Int]() where BoxDep[N] == BoxDep[3, 4]: pass\n"
        "struct SWhere[T: AnyType] where T == String:\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 0\n"
        "struct Eq4[n: Int] where n == 4:\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 0\n"
        "struct EqDefBad[n: Int = 3] where n == 4:\n"
        "    def __init__(out self): pass\n"
        "struct EqDefOk[n: Int = 4] where n == 4:\n"
        "    def __init__(out self): pass\n"
        "struct Inner[N: Int]:\n"
        "    comptime V = Self.N + 1\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 1\n"
        "struct SGen:\n"
        "    var x: Int\n"
        "    var P: Inner[1]\n"
        "    def __init__(out self):\n"
        "        self.x = 1\n"
        "        self.P = Inner[1]()\n"
        "    def make_s(self) -> SGen: return SGen()\n"
        "    def make_self_imm_ref(self) -> ref[self] SGen: return self\n"
        "    def make_self_mut_ref(mut self) -> ref[self] SGen: return self\n"
        "    def make_imm_orig(self, ref[ImmutAnyOrigin] target: SGen) ->"
        " ref[ImmutAnyOrigin] SGen:\n"
        "        return target\n"
        "def get_pt(mut p: SGen) -> ref[p] SGen: return p\n"
    )

    var pos_src = (
        hdr
        + "struct WrapOk[U: AnyType] where U == String:\n"
        "    var a: SWhere[Self.U]\n"
        "def f_nested_ok[i: Int]():\n"
        "    def mid():\n"
        "        def g(x: Int = Inner[i].V):\n"
        "            comptime assert Inner[i].V == 2\n"
        "        g()\n"
        "    mid()\n"
        "def f_nested_shadow(i: Int):\n"
        "    def mid():\n"
        "        comptime i = 1\n"
        "        def g(x: Int = Inner[i].V): _ = x\n"
        "        g()\n"
        "    mid()\n"
        "def main():\n"
        "    need_boxdef_eq[String]()\n"
        "    need_boxdef_kw[String]()\n"
        "    need_boxdep[3]()\n"
        "    _ = SWhere[String]()\n"
        "    _ = Eq4[4]()\n"
        "    _ = EqDefOk()\n"
        "    comptime k = 0\n"
        "    def f_destr():\n"
        "        comptime (k, m) = (k + 1, 2)\n"
        "        comptime assert k == 1 and m == 2\n"
        "    f_destr()\n"
        "    var a = SGen()\n"
        "    var b = SGen()\n"
        "    var c = True\n"
        "    (a if c else b).P.x = 2\n"
        "    a.make_self_mut_ref().x = 2\n"
        "    get_pt(a).x = 2\n"
        "    f_nested_ok[1]()\n"
        "    f_nested_shadow(1)\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r27_holistic_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(
        dm_p_diag.committed_error_count(),
        0,
        msg="Expected zero errors on r27 holistic positive cases",
    )

    var neg_cases = [
        (
            "r27_boxdef_neg.mojo",
            hdr + "def main():\n    need_boxdef_eq[OtherTy]()\n",
            "where-violated",
        ),
        (
            "r27_boxdep_neg.mojo",
            hdr + "def main():\n    need_boxdep[2]()\n",
            "where-violated",
        ),
        (
            "r27_swhere_ctor_neg.mojo",
            hdr + "def main():\n    _ = SWhere[OtherTy]()\n",
            "where-violated",
        ),
        (
            "r27_swhere_alias_neg.mojo",
            hdr + "comptime U = SWhere[OtherTy]\n",
            "where-violated",
        ),
        (
            "r27_swhere_var_neg.mojo",
            hdr + "def main():\n    var x: SWhere[OtherTy]\n",
            "where-violated",
        ),
        (
            "r27_swhere_arg_neg.mojo",
            hdr + "def f(x: SWhere[OtherTy]): pass\n",
            "where-violated",
        ),
        (
            "r27_swhere_ret_neg.mojo",
            hdr + "def f() -> SWhere[OtherTy]:\n    return SWhere[OtherTy]()\n",
            "where-violated",
        ),
        (
            "r27_swhere_field_neg.mojo",
            hdr + "struct Holder:\n    var x: SWhere[OtherTy]\n",
            "where-violated",
        ),
        (
            "r27_eq4_neg.mojo",
            hdr + "def main():\n    _ = Eq4[3]()\n",
            "where-violated",
        ),
        (
            "r27_eqdef_neg.mojo",
            hdr + "def main():\n    _ = EqDefBad()\n",
            "where-violated",
        ),
        (
            "r27_self_ref_ann.mojo",
            hdr + "def main():\n    comptime k: Inner[k] = Inner[1]()\n",
            "recursive-decl-cycle",
        ),
        (
            "r27_redef_self.mojo",
            hdr + "def main():\n    comptime k = 0\n    comptime k = k + 1\n",
            "invalid-redefinition",
        ),
        (
            "r27_redef_const.mojo",
            hdr + "def main():\n    comptime k = 0\n    comptime k = 1\n",
            "invalid-redefinition",
        ),
        (
            "r27_destruct_dup.mojo",
            hdr + "def main():\n    comptime (k, k) = (1, 2)\n",
            "invalid-redefinition",
        ),
        (
            "r27_destruct_redef.mojo",
            hdr
            + "def main():\n    comptime a = 1\n    comptime (a, b) = (2, 3)\n",
            "invalid-redefinition",
        ),
        (
            "r27_mod_redef.mojo",
            hdr + "comptime M = 1\ncomptime M = 2\n",
            "invalid-redefinition",
        ),
        (
            "r27_ternary_chain_x.mojo",
            hdr
            + "def main():\n    var c = True\n    (SGen() if c else"
            " SGen()).make_s().x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r27_rvalue_x.mojo",
            hdr + "def main():\n    SGen().x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r27_rvalue_px.mojo",
            hdr + "def main():\n    SGen().P.x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r27_mixed_ternary.mojo",
            hdr
            + "def main():\n    var a = SGen()\n    var c = True\n    (a if"
            " c else SGen()).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r27_self_imm_ref.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    s.make_self_imm_ref().x ="
            " 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r27_imm_orig_ref.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    s.make_imm_orig(s).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r27_nested3_rt.mojo",
            hdr
            + "def f(i: Int):\n    def mid():\n        def g(x: Int ="
            " Inner[i].V): pass\n        g()\n    mid()\n",
            "non-comptime-value-in-comptime",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r28_challenge1_2_3_regressions() raises:
    # Challenge 1: U_511[T] DAGs across call sites, var annotations, aliases, nested U_511[U_511[Int]], speculative frames, and cycles
    var u_lines = List[String]()
    u_lines.append("struct Int:\n    pass\n")
    u_lines.append("struct Pair[A: AnyType, B: AnyType]:\n    pass\n")
    u_lines.append("struct Box[A: AnyType]:\n    pass\n")
    u_lines.append("comptime U_0[T: AnyType] = Pair[T, T]\n")
    for ui in range(1, 512):
        u_lines.append(
            "comptime U_"
            + String(ui)
            + "[T: AnyType] = Pair[U_"
            + String(ui - 1)
            + "[T], U_"
            + String(ui - 1)
            + "[T]]\n"
        )
    var u_hdr = "".join(u_lines)

    var c1_pos_cases = [
        (
            "r28_u511_take.mojo",
            u_hdr
            + "def take[T: AnyType]() where T == U_511[Int]: pass\n"
            + "def main(): take[U_511[Int]]()\n",
        ),
        (
            "r28_u511_var.mojo",
            u_hdr + "def main():\n    var x: U_511[Int]\n",
        ),
        (
            "r28_u511_alias.mojo",
            u_hdr + "comptime X = U_511[Int]\ndef main(): _ = X\n",
        ),
        (
            "r28_u511_pair_box.mojo",
            u_hdr
            + "def f_p[T: AnyType]() where T == Pair[U_511[Int], U_511[Int]]:"
            " pass\n"
            + "def f_b[T: AnyType]() where T == Box[U_511[Int]]: pass\n"
            + "def main():\n    f_p[Pair[U_511[Int], U_511[Int]]]()\n   "
            " f_b[Box[U_511[Int]]]()\n",
        ),
        (
            "r28_u511_nested.mojo",
            u_hdr + "comptime X = U_511[U_511[Int]]\ndef main(): _ = X\n",
        ),
        (
            "r28_u511_comptime_if.mojo",
            u_hdr
            + "def f[cond: Bool]():\n    comptime if cond:\n        var x:"
            " U_511[Int]\n"
            + "def main(): f[True]()\n",
        ),
        (
            "r28_spec_or_no_poison.mojo",
            "struct Eq4[n: Int] where n == 4:\n    def __init__(out self):"
            " pass\n"
            + "def f[N: Int]() where N == 4 or Eq4[N] == Eq4[4]: pass\n"
            + "def main(): f[4]()\n",
        ),
    ]
    for ci in range(len(c1_pos_cases)):
        var fid_p = FileId.INVALID
        var ast_p: UInt32 = 0
        var fd_p = DeclId.INVALID
        var ms_p = ScopeId.INVALID
        var dm_p_diag = DiagnosticEngine()
        var dm_p = _setup_dm(
            dm_p_diag,
            c1_pos_cases[ci][0],
            c1_pos_cases[ci][1],
            fid_p,
            ast_p,
            fd_p,
            ms_p,
        )
        run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
        assert_equal(
            dm_p_diag.committed_error_count(),
            0,
            msg="Expected 0 errors for " + c1_pos_cases[ci][0],
        )

    var c1_neg_cases = [
        (
            "r28_cyc_mod.mojo",
            "struct Box[T: AnyType]:\n    pass\ncomptime Cyc = Box[Cyc]\n",
            "recursive-decl-cycle",
        ),
        (
            "r28_cyc_gen_mod.mojo",
            (
                "struct Box[T: AnyType]:\n    pass\ncomptime Cyc[T: AnyType] ="
                " Box[Cyc[T]]\n"
            ),
            "recursive-decl-cycle",
        ),
        (
            "r28_cyc_local.mojo",
            (
                "struct Box[T: AnyType]:\n    pass\ndef main():\n    comptime"
                " Cyc[T: AnyType] = Box[Cyc[T]]\n    _ = Cyc[Int]\n"
            ),
            "recursive-decl-cycle",
        ),
    ]
    for ci in range(len(c1_neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            c1_neg_cases[ci][0],
            c1_neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, c1_neg_cases[ci][2]),
            msg="Expected "
            + c1_neg_cases[ci][2]
            + " for "
            + c1_neg_cases[ci][0],
        )

    # Challenge 2 & Challenge 3
    var hdr23 = (
        "struct ImmOrigin:\n    pass\nstruct"
        " MutOrigin:\n    pass\nstruct Box[T: AnyType]:\n    def __init__(out"
        " self): pass\nstruct"
        " Eq4[n: Int] where n == 4:\n    def __init__(out self): pass\nstruct"
        " Inner:\n    var x: Int\n    def __init__(out self): self.x ="
        " 1\nstruct SGen:\n    var x: Int\n    var P: Inner\n    def"
        " __init__(out self):\n        self.x = 1\n        self.P = Inner()\n  "
        "  def get_imm_p(self, p: SGen) -> ref[p] SGen: return p\n    def"
        " get_mut_p(self, mut p: SGen) -> ref[p] SGen: return p\ndef"
        " get_imm_pt(p: SGen) -> ref[p] SGen: return p\ndef get_mut_pt(mut p:"
        " SGen) -> ref[p] SGen: return p\ndef get_imm_orig(p: SGen) ->"
        " ref[origin_of(p)] SGen: return p\ndef get_mut_orig(mut p: SGen) ->"
        " ref[origin_of(p)] SGen: return p\ndef pick_mixed(mut a: SGen, b:"
        " SGen) -> ref[origin_of(a, b)] SGen: return a\ndef pick_both(mut a:"
        " SGen, mut b: SGen) -> ref[origin_of(a, b)] SGen: return a\ndef"
        " get_ref_imm[o: ImmOrigin](ref[o] p: SGen) -> ref[p] SGen: return"
        " p\ndef get_ref_mut[o: MutOrigin](ref[o] p: SGen) -> ref[p] SGen:"
        " return p\n"
    )
    var c23_pos = (
        hdr23
        + "def f_ok[T: AnyType = Eq4[4]](): pass\nstruct S_ok[T: AnyType ="
        " Eq4[4]]:\n    def __init__(out self): pass\ncomptime A_ok[T:"
        " AnyType = Eq4[4]] = Box[T]\ndef g[N: Int, T: AnyType = Eq4[N]]():"
        " pass\nstruct SG[N: Int, T: AnyType = Eq4[N]]:\n    def __init__(out"
        " self): pass\ncomptime AG[N: Int, T: AnyType = Eq4[N]] = Box[T]\ndef"
        " main():\n    f_ok()\n    _ = S_ok()\n    _ = A_ok()\n    g[4]()\n  "
        "  _ = SG[4]()\n    _ = AG[4]\n    var s = SGen()\n    var p ="
        " SGen()\n    get_mut_pt(s).x = 2\n    get_mut_orig(s).x = 2\n   "
        " pick_both(s, p).x = 2\n    s.get_mut_p(p).x = 2\n   "
        " get_ref_mut(s).x = 2\n"
    )
    var fid23 = FileId.INVALID
    var ast23: UInt32 = 0
    var fd23 = DeclId.INVALID
    var ms23 = ScopeId.INVALID
    var dm23_diag = DiagnosticEngine()
    var dm23 = _setup_dm(
        dm23_diag, "r28_c23_pos.mojo", c23_pos, fid23, ast23, fd23, ms23
    )
    run_phase4_comptime_pass(dm23, dm23_diag, [fd23], List[String](), 128)
    assert_equal(dm23_diag.committed_error_count(), 0)

    var c23_neg_cases = [
        (
            "r28_c2_def_unused.mojo",
            hdr23 + "def f[T: AnyType = Eq4[3]](): pass\n",
            "where-violated",
        ),
        (
            "r28_c2_struct_unused.mojo",
            hdr23
            + "struct S[T: AnyType = Eq4[3]]:\n    def __init__(out self):"
            " pass\n",
            "where-violated",
        ),
        (
            "r28_c2_alias_unused.mojo",
            hdr23 + "comptime A[T: AnyType = Eq4[3]] = Box[T]\n",
            "where-violated",
        ),
        (
            "r28_c2_alias_local.mojo",
            hdr23
            + "def main():\n    comptime A[T: AnyType = Eq4[3]] = Box[T]\n",
            "where-violated",
        ),
        (
            "r28_c2_struct_ptype.mojo",
            hdr23 + "struct S[x: Eq4[3]]:\n    def __init__(out self): pass\n",
            "where-violated",
        ),
        (
            "r28_c2_alias_ptype.mojo",
            hdr23 + "comptime A[x: Eq4[3]] = Int\n",
            "where-violated",
        ),
        (
            "r28_c2_sym_def_3.mojo",
            hdr23
            + "def g[N: Int, T: AnyType = Eq4[N]](): pass\ndef main():"
            " g[3]()\n",
            "where-violated",
        ),
        (
            "r28_c2_sym_struct_3.mojo",
            hdr23
            + "struct SG[N: Int, T: AnyType = Eq4[N]]:\n    def __init__(out"
            " self): pass\ndef main(): _ = SG[3]()\n",
            "where-violated",
        ),
        (
            "r28_c2_sym_alias_3.mojo",
            hdr23
            + "comptime AG[N: Int, T: AnyType = Eq4[N]] = Box[T]\ndef main(): _"
            " = AG[3]\n",
            "where-violated",
        ),
        (
            "r28_c3_imm_pt.mojo",
            hdr23
            + "def main():\n    var s = SGen()\n    get_imm_pt(s).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r28_c3_imm_orig.mojo",
            hdr23
            + "def main():\n    var s = SGen()\n    get_imm_orig(s).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r28_c3_pick_mixed.mojo",
            hdr23
            + "def main():\n    var a = SGen()\n    var b = SGen()\n   "
            " pick_mixed(a, b).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r28_c3_meth_imm_p.mojo",
            hdr23
            + "def main():\n    var s = SGen()\n    var p = SGen()\n   "
            " s.get_imm_p(p).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r28_c3_tern_imm.mojo",
            hdr23
            + "def main():\n    var s = SGen()\n    var c = True\n   "
            " (get_imm_pt(s) if c else s).x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r28_c3_px_imm.mojo",
            hdr23
            + "def main():\n    var s = SGen()\n    get_imm_pt(s).P.x = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r28_c3_ref_imm_o.mojo",
            hdr23
            + "def main():\n    var s = SGen()\n    get_ref_imm(s).x = 2\n",
            "cannot-mutate-immutable",
        ),
    ]
    for ci in range(len(c23_neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            c23_neg_cases[ci][0],
            c23_neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, c23_neg_cases[ci][2]),
            msg="Expected "
            + c23_neg_cases[ci][2]
            + " for "
            + c23_neg_cases[ci][0],
        )


def test_m3b_r29_unwind_and_lhs_immutability_regressions() raises:
    # Finding 1: .bin_bool_after_rhs error unwind must pop WhereAssumptionSet scope
    var f1_and_src = (
        "struct Box[B: Bool]:\n    pass\n"
        + "struct NotEq4[M: Int] where M != 4:\n    def __init__(out self):"
        " pass\n"
        + "struct S[N: Int]:\n"
        + "    var a: Box[N == 4 and (1 // 0 == 0)]\n"
        + "    var b: NotEq4[N]\n"
        + "    def foo(self):\n"
        + "        var c: NotEq4[N]\n"
    )
    var fid1 = FileId.INVALID
    var ast1: UInt32 = 0
    var fd1 = DeclId.INVALID
    var ms1 = ScopeId.INVALID
    var dm1_diag = DiagnosticEngine()
    var dm1 = _setup_dm(
        dm1_diag, "r29_f1_and.mojo", f1_and_src, fid1, ast1, fd1, ms1
    )
    run_phase4_comptime_pass(dm1, dm1_diag, [fd1], List[String](), 128)
    assert_equal(
        dm1_diag.committed_error_count(),
        0,
        msg="Expected 0 errors (no assumption leak) on r29_f1_and",
    )

    var f1_or_src = (
        "struct Box[B: Bool]:\n    pass\n"
        + "struct Eq4[M: Int] where M == 4:\n    def __init__(out self): pass\n"
        + "struct S[N: Int]:\n"
        + "    var a: Box[N == 4 or (1 // 0 == 0)]\n"
        + "    var b: Eq4[N]\n"
        + "    def foo(self):\n"
        + "        var c: Eq4[N]\n"
    )
    var fid2 = FileId.INVALID
    var ast2: UInt32 = 0
    var fd2 = DeclId.INVALID
    var ms2 = ScopeId.INVALID
    var dm2_diag = DiagnosticEngine()
    var dm2 = _setup_dm(
        dm2_diag, "r29_f1_or.mojo", f1_or_src, fid2, ast2, fd2, ms2
    )
    run_phase4_comptime_pass(dm2, dm2_diag, [fd2], List[String](), 128)
    assert_equal(
        dm2_diag.committed_error_count(),
        0,
        msg="Expected 0 errors (no assumption leak) on r29_f1_or",
    )

    # Finding 2 & Minor Note 1: direct/ternary LHS call immutability + comptime_decl default
    var hdr = (
        "struct MutAnyOrigin:\n    pass\n"
        + "struct MutOrigin:\n    pass\n"
        + "struct List[T: AnyType](Movable):\n    def __init__(out self):"
        " pass\n"
        + "struct MutPointer[T: AnyType, origin:"
        " AnyType](ImplicitlyCopyable):\n"
        + "    def __getitem__(self) -> Int: return 0\n"
        + "struct MutSpan[T: AnyType, origin: AnyType](ImplicitlyCopyable):\n"
        + "    def __setitem__(self, i: Int, v: Int): pass\n"
        + "struct Eq4[N: Int] where N == 4:\n    def __init__(out self): pass\n"
        + "comptime AliasDef[N: Int = 4] = Eq4[N]\n"
        + "struct SGen(ImplicitlyCopyable, Movable):\n"
        + "    var x: Int\n"
        + "    def __init__(out self): self.x = 1\n"
        + "    def get_imm_self(self) -> ref[self] SGen: return self\n"
        + "    def get_mut_self(mut self) -> ref[self] SGen: return self\n"
        + "struct Boxed:\n"
        + "    var val: Int\n"
        + "    def __init__(out self): self.val = 1\n"
        + "    def get_imm_subtree(self) -> ref[origin_of(self.val)._subtree]"
        " Int: return self.val\n"
        + "    def get_mut_subtree(mut self) ->"
        " ref[origin_of(self.val)._subtree] Int: return self.val\n"
        + "def get_imm_pt(p: SGen) -> ref[p] SGen: return p\n"
        + "def get_mut_pt(mut p: SGen) -> ref[p] SGen: return p\n"
        + "def get_field_imm(p: SGen) -> ref[origin_of(p.x)] Int: return p.x\n"
        + "def make_int() -> SGen: return SGen()\n"
        + "def make_s() -> SGen: return SGen()\n"
        + "def get_mut_ptr() -> MutPointer[Int, MutAnyOrigin]: pass\n"
        + "def make_mut_span() -> MutSpan[Int, MutAnyOrigin]: pass\n"
    )
    var pos_src = (
        hdr
        + "comptime AliasInstOk = AliasDef[]\n"
        + "def main():\n"
        + "    var s = SGen()\n"
        + "    var s2 = SGen()\n"
        + "    var b = Boxed()\n"
        + "    var c = True\n"
        + "    _ = AliasInstOk\n"
        + "    get_mut_pt(s) = SGen()\n"
        + "    get_mut_pt(s).x = 2\n"
        + "    s.get_mut_self() = SGen()\n"
        + "    b.get_mut_subtree() = 2\n"
        + "    get_mut_ptr()[] = 3\n"
        + "    make_mut_span()[0] = 3\n"
        + "    (s if c else s2) = SGen()\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r29_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(
        dm_p_diag.committed_error_count(),
        0,
        msg="Expected 0 errors on r29 positive cases",
    )

    var neg_cases = [
        (
            "r29_imm_pt.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    get_imm_pt(s) = SGen()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_imm_self.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    s.get_imm_self() ="
            " SGen()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_imm_subtree.mojo",
            hdr
            + "def main():\n    var b = Boxed()\n    b.get_imm_subtree() = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_field_imm.mojo",
            hdr + "def main():\n    var s = SGen()\n    get_field_imm(s) = 2\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_make_int.mojo",
            hdr + "def main():\n    make_int() = SGen()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_make_s.mojo",
            hdr + "def main():\n    make_s() = SGen()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_tern_imm_then.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    var c = True\n   "
            " (get_imm_pt(s) if c else s) = SGen()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_tern_imm_else.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    var c = True\n    (s if c"
            " else get_imm_pt(s)) = SGen()\n",
            "cannot-mutate-immutable",
        ),
        (
            "r29_alias_def_bad.mojo",
            hdr
            + "comptime AliasBad[N: Int = 3] = Eq4[N]\ncomptime Bad ="
            " AliasBad[]\n",
            "where-violated",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m3b_r30_spec_depth_tuple_subscript_span_regressions() raises:
    # Finding 1: Recursive generic specialization cap (no SIGSEGV)
    var spin_rt_src = (
        "def spin[n: Int]() -> Int:\n"
        + "    return spin[n + 1]()\n"
        + "def main():\n"
        + "    _ = spin[0]()\n"
    )
    var fid_rt = FileId.INVALID
    var ast_rt: UInt32 = 0
    var fd_rt = DeclId.INVALID
    var ms_rt = ScopeId.INVALID
    var dm_rt_diag = DiagnosticEngine()
    var dm_rt = _setup_dm(
        dm_rt_diag,
        "r30_spin_rt.mojo",
        spin_rt_src,
        fid_rt,
        ast_rt,
        fd_rt,
        ms_rt,
    )
    run_phase4_comptime_pass(dm_rt, dm_rt_diag, [fd_rt], List[String](), 128)
    assert_equal(
        dm_rt_diag.committed_error_count(),
        0,
        msg="Expected 0 errors on runtime spin[0]()",
    )

    var spin_ct_src = (
        "def spin[n: Int]() -> Int:\n"
        + "    return spin[n + 1]()\n"
        + "comptime X = spin[0]()\n"
        + "def main():\n"
        + "    _ = X\n"
    )
    var fid_ct = FileId.INVALID
    var ast_ct: UInt32 = 0
    var fd_ct = DeclId.INVALID
    var ms_ct = ScopeId.INVALID
    var dm_ct_diag = DiagnosticEngine()
    var dm_ct = _setup_dm(
        dm_ct_diag,
        "r30_spin_ct.mojo",
        spin_ct_src,
        fid_ct,
        ast_ct,
        fd_ct,
        ms_ct,
    )
    run_phase4_comptime_pass(dm_ct, dm_ct_diag, [fd_ct], List[String](), 128)
    assert_true(
        _has_diag_code(dm_ct_diag, "comptime-recursion-limit"),
        msg="Expected comptime-recursion-limit on comptime X = spin[0]()",
    )

    var spin_bounded_src = (
        "def spin[n: Int]() -> Int:\n"
        + "    comptime if n < 50:\n"
        + "        return spin[n + 1]()\n"
        + "    return n\n"
        + "comptime X = spin[0]()\n"
        + "def main():\n"
        + "    _ = X\n"
        + "    _ = spin[0]()\n"
    )
    var fid_bd = FileId.INVALID
    var ast_bd: UInt32 = 0
    var fd_bd = DeclId.INVALID
    var ms_bd = ScopeId.INVALID
    var dm_bd_diag = DiagnosticEngine()
    var dm_bd = _setup_dm(
        dm_bd_diag,
        "r30_spin_bounded.mojo",
        spin_bounded_src,
        fid_bd,
        ast_bd,
        fd_bd,
        ms_bd,
    )
    run_phase4_comptime_pass(dm_bd, dm_bd_diag, [fd_bd], List[String](), 128)
    assert_equal(
        dm_bd_diag.committed_error_count(),
        0,
        msg="Expected 0 errors on bounded comptime if n < 50 spin[0]()",
    )

    # Finding 2 & Finding 3: Tuple-element/subscript-base LHS & ImmSpan[Int, origin_of(lst)]
    var hdr = (
        "struct Int(ImplicitlyCopyable, Movable):\n    pass\n"
        + "struct Bool(ImplicitlyCopyable, Movable):\n    pass\n"
        + "struct Origin[mut: Bool]:\n    pass\n"
        + "comptime MutOrigin = Origin[True]\n"
        + "comptime ImmOrigin = Origin[False]\n"
        + "struct List[T: AnyType](ImplicitlyCopyable, Movable):\n"
        + "    def __init__(out self): pass\n"
        + "    def __getitem__(self, i: Int) -> Int: return 0\n"
        + "    def __setitem__(mut self, i: Int, v: Int): pass\n"
        + "struct Span[mut: Bool, //, T: AnyType, origin:"
        " Origin[mut]](ImplicitlyCopyable):\n"
        + "    def __init__(out self, lst: List[Self.T]): pass\n"
        + "    def __getitem__(self, i: Int) -> Int: return 0\n"
        + "    def __setitem__(self, i: Int, v: Int): pass\n"
        + "comptime ImmSpan[T: AnyType, origin: ImmOrigin] = Span[T, origin]\n"
        + "comptime MutSpan[T: AnyType, origin: MutOrigin] = Span[T, origin]\n"
        + "struct SGen(ImplicitlyCopyable, Movable):\n"
        + "    var x: Int\n"
        + "    def __init__(out self): self.x = 1\n"
        + "def get_imm_pt(p: SGen) -> ref[p] SGen: return p\n"
        + "def get_mut_pt(mut p: SGen) -> ref[p] SGen: return p\n"
        + "def make_int() -> Int: return 1\n"
        + "def get_imm_list(p: List[Int]) -> ref[p] List[Int]: return p\n"
        + "def get_mut_list(mut p: List[Int]) -> ref[p] List[Int]: return p\n"
        + "def make_list() -> List[Int]: return List[Int]()\n"
        + "def make_imm_span(lst: List[Int]) -> ImmSpan[Int, origin_of(lst)]:"
        " return Span(lst)\n"
        + "def make_imm_span_direct(lst: List[Int]) -> Span[Int,"
        " origin_of(lst)]: return Span(lst)\n"
        + "def make_mut_span(mut lst: List[Int]) -> Span[Int,"
        " origin_of(lst)]: return Span(lst)\n"
    )
    var pos_src = (
        hdr
        + "def main():\n"
        + "    var s = SGen()\n"
        + "    var a = SGen()\n"
        + "    var l = List[Int]()\n"
        + "    get_mut_list(l)[0] = 3\n"
        + "    make_mut_span(l)[0] = 3\n"
        + "    (a, get_mut_pt(s)) = (SGen(), SGen())\n"
    )
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var dm_p_diag = DiagnosticEngine()
    var dm_p = _setup_dm(
        dm_p_diag, "r30_pos.mojo", pos_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(dm_p, dm_p_diag, [fd_p], List[String](), 128)
    assert_equal(
        dm_p_diag.committed_error_count(),
        0,
        msg="Expected 0 errors on r30 positive cases",
    )

    var neg_cases = [
        (
            "r30_tup_imm_pt.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    var a = SGen()\n    (a,"
            " get_imm_pt(s)) = (SGen(), SGen())\n",
            "cannot-mutate-immutable",
        ),
        (
            "r30_tup_imm_tern.mojo",
            hdr
            + "def main():\n    var s = SGen()\n    var a = SGen()\n    var c"
            " = True\n    (a, (get_imm_pt(s) if c else a)) = (SGen(),"
            " SGen())\n",
            "cannot-mutate-immutable",
        ),
        (
            "r30_tup_make_int.mojo",
            hdr + "def main():\n    var a = 1\n    (a, make_int()) = (2, 3)\n",
            "cannot-mutate-immutable",
        ),
        (
            "r30_imm_list_sub.mojo",
            hdr
            + "def main():\n    var l = List[Int]()\n    get_imm_list(l)[0]"
            " = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r30_make_list_sub.mojo",
            hdr + "def main():\n    make_list()[0] = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r30_make_imm_span_sub.mojo",
            hdr
            + "def main():\n    var l = List[Int]()\n    make_imm_span(l)[0]"
            " = 3\n",
            "cannot-mutate-immutable",
        ),
        (
            "r30_make_imm_span_dir_sub.mojo",
            hdr
            + "def main():\n    var l = List[Int]()\n   "
            " make_imm_span_direct(l)[0] = 3\n",
            "cannot-mutate-immutable",
        ),
    ]
    for ci in range(len(neg_cases)):
        var fid_n = FileId.INVALID
        var ast_n: UInt32 = 0
        var fd_n = DeclId.INVALID
        var ms_n = ScopeId.INVALID
        var dm_n_diag = DiagnosticEngine()
        var dm_n = _setup_dm(
            dm_n_diag,
            neg_cases[ci][0],
            neg_cases[ci][1],
            fid_n,
            ast_n,
            fd_n,
            ms_n,
        )
        run_phase4_comptime_pass(dm_n, dm_n_diag, [fd_n], List[String](), 128)
        assert_true(
            _has_diag_code(dm_n_diag, neg_cases[ci][2]),
            msg="Expected " + neg_cases[ci][2] + " for " + neg_cases[ci][0],
        )


def test_m8_wave_a_target_from_triple_and_platform_guard_policy() raises:
    # 1. TargetDescriptor.from_triple parsing for all supported triples + defaults + errors
    var host_opt = TargetDescriptor.from_triple("")
    assert_true(host_opt is not None)
    var host = TargetDescriptor.host()
    if case .some(ht) = host_opt:
        assert_equal(ht.triple, host.triple)
        assert_equal(ht.is_macos(), host.is_macos())
        assert_equal(ht.is_linux(), host.is_linux())

    var mac_arm_triples: List[String] = [
        "arm64-apple-darwin",
        "aarch64-apple-darwin",
    ]
    for i in range(len(mac_arm_triples)):
        if case .some(t) = TargetDescriptor.from_triple(mac_arm_triples[i]):
            assert_true(t.is_macos())
            assert_false(t.is_linux())
            assert_true(t.is_arm())
            assert_false(t.is_x86())
            assert_true(t.is_apple_silicon())
            assert_true(t.is_64bit())
            assert_true(t.is_cpu())
            assert_false(t.is_gpu())
            assert_false(t.has_accelerator())
            assert_false(t.is_nvidia_gpu())
            assert_false(t.is_amd_gpu())
            assert_true(t.matches_triple("arm64-apple-darwin"))
            assert_true(t.matches_triple("aarch64-apple-darwin"))
        else:
            assert_true(False)

    if case .some(mac_x86) = TargetDescriptor.from_triple(
        "x86_64-apple-darwin"
    ):
        assert_true(mac_x86.is_macos())
        assert_false(mac_x86.is_linux())
        assert_true(mac_x86.is_x86())
        assert_false(mac_x86.is_arm())
        assert_false(mac_x86.is_apple_silicon())
        assert_true(mac_x86.is_64bit())
        assert_true(mac_x86.is_cpu())
        assert_false(mac_x86.has_accelerator())
    else:
        assert_true(False)

    var lin_x86_triples: List[String] = [
        "x86_64-unknown-linux-gnu",
        "x86_64-linux-gnu",
    ]
    for i in range(len(lin_x86_triples)):
        if case .some(t) = TargetDescriptor.from_triple(lin_x86_triples[i]):
            assert_true(t.is_linux())
            assert_false(t.is_macos())
            assert_true(t.is_x86())
            assert_false(t.is_arm())
            assert_true(t.is_64bit())
            assert_true(t.is_cpu())
            assert_false(t.has_accelerator())
            assert_false(t.is_nvidia_gpu())
            assert_false(t.is_amd_gpu())
            assert_true(t.matches_triple("x86_64-unknown-linux-gnu"))
            assert_true(t.matches_triple("x86_64-linux-gnu"))
        else:
            assert_true(False)

    var lin_arm_triples: List[String] = [
        "aarch64-unknown-linux-gnu",
        "arm64-linux-gnu",
    ]
    for i in range(len(lin_arm_triples)):
        if case .some(t) = TargetDescriptor.from_triple(lin_arm_triples[i]):
            assert_true(t.is_linux())
            assert_false(t.is_macos())
            assert_true(t.is_arm())
            assert_false(t.is_x86())
            assert_false(t.is_apple_silicon())
            assert_true(t.is_64bit())
            assert_true(t.is_cpu())
            assert_false(t.has_accelerator())
        else:
            assert_true(False)

    if case .some(cuda_t) = TargetDescriptor.from_triple("nvptx64-nvidia-cuda"):
        assert_true(cuda_t.is_nvidia_gpu())
        assert_false(cuda_t.is_amd_gpu())
        assert_true(cuda_t.is_gpu())
        assert_true(cuda_t.has_accelerator())
        assert_true(cuda_t.has_nvidia_gpu_accelerator())
        assert_false(cuda_t.has_amd_gpu_accelerator())
        assert_false(cuda_t.is_linux())
        assert_false(cuda_t.is_macos())
        assert_false(cuda_t.is_cpu())
        assert_true(cuda_t.is_cross)
        assert_true(cuda_t.matches_triple("nvptx64-nvidia-cuda"))
    else:
        assert_true(False)

    if case .some(hip_t) = TargetDescriptor.from_triple("amdgcn-amd-amdhsa"):
        assert_true(hip_t.is_amd_gpu())
        assert_false(hip_t.is_nvidia_gpu())
        assert_true(hip_t.is_gpu())
        assert_true(hip_t.has_accelerator())
        assert_true(hip_t.has_amd_gpu_accelerator())
        assert_false(hip_t.has_nvidia_gpu_accelerator())
        assert_false(hip_t.is_linux())
        assert_false(hip_t.is_macos())
        assert_false(hip_t.is_cpu())
        assert_true(hip_t.is_cross)
        assert_true(hip_t.matches_triple("amdgcn-amd-amdhsa"))
    else:
        assert_true(False)

    assert_true(TargetDescriptor.from_triple("unknown-triple") is None)
    assert_true(TargetDescriptor.from_triple("mips-unknown-elf") is None)
    assert_true(TargetDescriptor.from_triple("   ") is None)
    assert_true(TargetDescriptor.from_triple("arm64-apple-darwin-bad") is None)

    # 2. Linux / macOS / CUDA / HIP target evaluation under strict_target_asserts=True
    var eval_cases: List[Tuple[String, String, String]] = [
        (
            "m8_tgt_linux.mojo",
            "x86_64-unknown-linux-gnu",
            (
                "def check():\n"
                "    comptime assert CompilationTarget.is_linux()\n"
                "    comptime assert not CompilationTarget.is_macos()\n"
                "    comptime assert CompilationTarget.is_x86()\n"
                "    comptime assert os_is_linux()\n"
                "    comptime assert not CompilationTarget.has_accelerator()\n"
            ),
        ),
        (
            "m8_tgt_macos.mojo",
            "arm64-apple-darwin",
            (
                "def check():\n"
                "    comptime assert CompilationTarget.is_macos()\n"
                "    comptime assert not CompilationTarget.is_linux()\n"
                "    comptime assert CompilationTarget.is_apple_silicon()\n"
                "    comptime assert os_is_macos()\n"
                "    comptime assert not CompilationTarget.has_accelerator()\n"
            ),
        ),
        (
            "m8_tgt_cuda.mojo",
            "nvptx64-nvidia-cuda",
            (
                "def check():\n    comptime assert"
                " CompilationTarget.is_nvidia_gpu()\n    comptime assert not"
                " CompilationTarget.is_amd_gpu()\n    comptime assert"
                " CompilationTarget.is_gpu()\n    comptime assert"
                " CompilationTarget.has_accelerator()\n    comptime assert"
                " has_nvidia_gpu_accelerator()\n    comptime assert"
                ' CompilationTarget.is_triple["nvptx64-nvidia-cuda"]()\n'
            ),
        ),
        (
            "m8_tgt_hip.mojo",
            "amdgcn-amd-amdhsa",
            (
                "def check():\n    comptime assert"
                " CompilationTarget.is_amd_gpu()\n    comptime assert not"
                " CompilationTarget.is_nvidia_gpu()\n    comptime assert"
                " CompilationTarget.is_gpu()\n    comptime assert"
                " CompilationTarget.has_accelerator()\n    comptime assert"
                " has_amd_gpu_accelerator()\n    comptime assert"
                ' CompilationTarget.is_triple["amdgcn-amd-amdhsa"]()\n'
            ),
        ),
    ]
    for ci in range(len(eval_cases)):
        var fid_c = FileId.INVALID
        var ast_c: UInt32 = 0
        var fd_c = DeclId.INVALID
        var ms_c = ScopeId.INVALID
        var diag_c = DiagnosticEngine()
        var dm_c = _setup_dm(
            diag_c,
            eval_cases[ci][0],
            eval_cases[ci][2],
            fid_c,
            ast_c,
            fd_c,
            ms_c,
        )
        run_phase4_comptime_pass(
            dm_c,
            diag_c,
            [fd_c],
            List[String](),
            128,
            target_triple=eval_cases[ci][1],
            strict_target_asserts=True,
        )
        assert_equal(
            diag_c.committed_error_count(),
            0,
            msg="Expected 0 errors for " + eval_cases[ci][0],
        )

    # 3. Platform-guard pruning vs --strict-target-asserts vs active target body reachability
    var guarded_src = (
        "def linux_epoll_only():\n    comptime assert"
        ' CompilationTarget.is_linux(), "epoll is Linux-only"\n    comptime'
        ' assert False, "pruned body after platform guard"\ndef cuda_only():\n '
        '   comptime assert has_nvidia_gpu_accelerator(), "cuda only"\n   '
        ' comptime assert False, "pruned cuda body"\ndef os_guard_only():\n   '
        ' comptime assert os_is_linux(), "os_is_linux guard"\n    comptime'
        ' assert False, "pruned os body"\n'
    )
    # 3a. macOS default (strict_target_asserts=False): all 3 uncalled platform-gated bodies quietly prune
    var fid_p = FileId.INVALID
    var ast_p: UInt32 = 0
    var fd_p = DeclId.INVALID
    var ms_p = ScopeId.INVALID
    var diag_p = DiagnosticEngine()
    var dm_p = _setup_dm(
        diag_p, "m8_guard_prune.mojo", guarded_src, fid_p, ast_p, fd_p, ms_p
    )
    run_phase4_comptime_pass(
        dm_p,
        diag_p,
        [fd_p],
        List[String](),
        128,
        target_triple="arm64-apple-darwin",
        strict_target_asserts=False,
    )
    assert_equal(diag_p.committed_error_count(), 0)

    # 3b. macOS strict (strict_target_asserts=True): emits comptime-assert-failed
    var fid_s = FileId.INVALID
    var ast_s: UInt32 = 0
    var fd_s = DeclId.INVALID
    var ms_s = ScopeId.INVALID
    var diag_s = DiagnosticEngine()
    var dm_s = _setup_dm(
        diag_s, "m8_guard_strict.mojo", guarded_src, fid_s, ast_s, fd_s, ms_s
    )
    run_phase4_comptime_pass(
        dm_s,
        diag_s,
        [fd_s],
        List[String](),
        128,
        target_triple="arm64-apple-darwin",
        strict_target_asserts=True,
    )
    assert_true(_has_diag_code(diag_s, "comptime-assert-failed"))

    # 3c. Linux target (non-strict): is_linux() succeeds so subsequent `comptime assert False` fires!
    var fid_l = FileId.INVALID
    var ast_l: UInt32 = 0
    var fd_l = DeclId.INVALID
    var ms_l = ScopeId.INVALID
    var diag_l = DiagnosticEngine()
    var dm_l = _setup_dm(
        diag_l,
        "m8_guard_linux_reach.mojo",
        (
            "def linux_epoll_only():\n"
            '    comptime assert CompilationTarget.is_linux(), "epoll is'
            ' Linux-only"\n'
            '    comptime assert False, "reached body on linux"\n'
        ),
        fid_l,
        ast_l,
        fd_l,
        ms_l,
    )
    run_phase4_comptime_pass(
        dm_l,
        diag_l,
        [fd_l],
        List[String](),
        128,
        target_triple="x86_64-unknown-linux-gnu",
        strict_target_asserts=False,
    )
    assert_true(_has_diag_code(diag_l, "comptime-assert-failed"))
    var saw_reached_msg = False
    for ri in range(len(diag_l.records)):
        if "reached body on linux" in diag_l.records[ri].message:
            saw_reached_msg = True
    assert_true(saw_reached_msg)

    # 4. Soundness invariants: non-platform asserts, mixed asserts, shadowed fns, and comptime-called guards MUST still fail!
    var must_fail_cases: List[Tuple[String, String]] = [
        (
            "m8_non_platform_false.mojo",
            'def f():\n    comptime assert False, "always fails"\n',
        ),
        (
            "m8_non_platform_n_gt_0.mojo",
            (
                "comptime N = 0\n"
                "def f():\n"
                '    comptime assert N > 0, "N must be positive"\n'
            ),
        ),
        (
            "m8_mixed_platform_and_false.mojo",
            (
                "def f():\n"
                "    comptime assert CompilationTarget.is_linux() and False,"
                ' "mixed"\n'
            ),
        ),
        (
            "m8_shadowed_user_os_is_linux.mojo",
            (
                "def os_is_linux() -> Bool:\n"
                "    return False\n"
                "def f():\n"
                '    comptime assert os_is_linux(), "user fn"\n'
            ),
        ),
        (
            "m8_called_platform_guard.mojo",
            (
                "def linux_ct() -> Int:\n"
                '    comptime assert CompilationTarget.is_linux(), "called on'
                ' macOS"\n'
                "    return 1\n"
                "comptime X = linux_ct()\n"
            ),
        ),
    ]
    for mi in range(len(must_fail_cases)):
        var fid_m = FileId.INVALID
        var ast_m: UInt32 = 0
        var fd_m = DeclId.INVALID
        var ms_m = ScopeId.INVALID
        var diag_m = DiagnosticEngine()
        var dm_m = _setup_dm(
            diag_m,
            must_fail_cases[mi][0],
            must_fail_cases[mi][1],
            fid_m,
            ast_m,
            fd_m,
            ms_m,
        )
        run_phase4_comptime_pass(
            dm_m,
            diag_m,
            [fd_m],
            List[String](),
            128,
            target_triple="arm64-apple-darwin",
            strict_target_asserts=False,
        )
        assert_true(
            _has_diag_code(diag_m, "comptime-assert-failed"),
            msg="Expected comptime-assert-failed for " + must_fail_cases[mi][0],
        )


def test_m9_w4_origin_eq_comptime_if_phase4_single_enforcement() raises:
    """M9 Wave 4: `E-ORIGIN-EQ-COMPTIME-IF` is enforced cleanly once in Phase 4.

    Verifies Phase 4 (`comptime_cf.mojo` + `comptime_ast_dag.mojo` via
    `pe_contains_origin_eq`) catches `.equals`, `.contains`, `comptime guard`,
    and parameterized `comptime` aliases without Phase 5's deleted
    `check_origin_eq_in_cf`.
    """
    var neg_cases: List[Tuple[String, String]] = [
        (
            "m9_w4_origin_eq_if.mojo",
            (
                "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
                "    comptime if o1.equals[o2]:\n"
                "        return 1\n"
                "    return 0\n"
            ),
        ),
        (
            "m9_w4_origin_contains_if.mojo",
            (
                "def f[o1: MutOrigin, o2: MutOrigin]() -> Int:\n"
                "    comptime if o1.contains[o2]:\n"
                "        return 1\n"
                "    return 0\n"
            ),
        ),
        (
            "m9_w4_origin_eq_guard.mojo",
            (
                "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
                "    comptime guard o1.equals[o2] else:\n"
                "        return 0\n"
                "    return 1\n"
            ),
        ),
        (
            "m9_w4_origin_eq_alias.mojo",
            (
                "comptime SAME[a: ImmOrigin, b: ImmOrigin] = a.equals[b]\n"
                "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
                "    comptime if SAME[o1, o2]:\n"
                "        return 1\n"
                "    return 0\n"
            ),
        ),
    ]
    for i in range(len(neg_cases)):
        var diag = DiagnosticEngine()
        var dm = DeclMaterializer()
        if case .some(hdr) = detect_active_std_mojoc_header():
            dm.pg.native_mojo_version = hdr.mojo_version.copy()
            dm.pg.native_mlir_checksum = hdr.mlir_checksum.copy()
            dm.pg.expected_mojo_version = hdr.mojo_version.copy()
            dm.pg.expected_mlir_checksum = hdr.mlir_checksum.copy()
        if case .some(std_p) = find_default_std_mojoc_path():
            dm.pg.include_dirs.append(dirname(std_p))
        var mod_id = dm.pg.ensure_top_level(dm.arenas)
        var fid = dm.files.register_file(
            neg_cases[i][0], neg_cases[i][1].copy(), mod_id, dm.arenas.interner
        )
        var fd = ScopeBuilder.index_file_module(
            dm,
            diag,
            fid,
            mod_id,
            dm.arenas.interner.intern("mod"),
            dm.pg.top_level_decl,
            dm.pg.top_level_scope,
        )
        _ = dm.materialize_decl_body(diag, fd)
        run_phase4_comptime_pass(dm, diag, [fd], List[String](), 128)
        assert_true(
            _has_diag_code(diag, "E-ORIGIN-EQ-COMPTIME-IF"),
            msg="Expected E-ORIGIN-EQ-COMPTIME-IF for " + neg_cases[i][0],
        )

    # Positive control: `where o1.equals[o2]` is legal (not `comptime if` / `guard`)
    var diag_p = DiagnosticEngine()
    var dm_p = DeclMaterializer()
    if case .some(hdr_p) = detect_active_std_mojoc_header():
        dm_p.pg.native_mojo_version = hdr_p.mojo_version.copy()
        dm_p.pg.native_mlir_checksum = hdr_p.mlir_checksum.copy()
        dm_p.pg.expected_mojo_version = hdr_p.mojo_version.copy()
        dm_p.pg.expected_mlir_checksum = hdr_p.mlir_checksum.copy()
    if case .some(std_p2) = find_default_std_mojoc_path():
        dm_p.pg.include_dirs.append(dirname(std_p2))
    var mod_id_p = dm_p.pg.ensure_top_level(dm_p.arenas)
    var fid_p = dm_p.files.register_file(
        "m9_w4_origin_eq_where_ok.mojo",
        String(
            "def ok[o1: ImmOrigin, o2: ImmOrigin]() -> Int where"
            " o1.equals[o2]:\n"
            "    return 1\n"
        ),
        mod_id_p,
        dm_p.arenas.interner,
    )
    var fd_p = ScopeBuilder.index_file_module(
        dm_p,
        diag_p,
        fid_p,
        mod_id_p,
        dm_p.arenas.interner.intern("mod"),
        dm_p.pg.top_level_decl,
        dm_p.pg.top_level_scope,
    )
    _ = dm_p.materialize_decl_body(diag_p, fd_p)
    run_phase4_comptime_pass(dm_p, diag_p, [fd_p], List[String](), 128)
    assert_false(_has_diag_code(diag_p, "E-ORIGIN-EQ-COMPTIME-IF"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_comptime_cf", filter)
    runner.run(
        "test_comptime_if_concrete_pruning_and_parametric_spec_token",
        test_comptime_if_concrete_pruning_and_parametric_spec_token,
    )
    runner.run(
        "test_comptime_match_and_guard_refinement",
        test_comptime_match_and_guard_refinement,
    )
    runner.run(
        "test_comptime_for_unroll_warn_limit_immutability_and_moco_5088",
        test_comptime_for_unroll_warn_limit_immutability_and_moco_5088,
    )
    runner.run(
        "test_comptime_assert_moco_5221_defines_target_and_budgets",
        test_comptime_assert_moco_5221_defines_target_and_budgets,
    )
    runner.run(
        "test_r2_generic_deferral_nested_sym_for_promoted_placement_moco5088_and_mut",
        test_r2_generic_deferral_nested_sym_for_promoted_placement_moco5088_and_mut,
    )
    runner.run(
        "test_r3_spec_key_reflect_default_where_nested_def_and_multi_expr_errors",
        test_r3_spec_key_reflect_default_where_nested_def_and_multi_expr_errors,
    )
    runner.run(
        "test_r4_nested_generic_kw_params_bare_comptime_overload_and_subscript_plist",
        test_r4_nested_generic_kw_params_bare_comptime_overload_and_subscript_plist,
    )
    runner.run(
        "test_m3b_r5_nested_generic_kw_validation_and_float_neg",
        test_m3b_r5_nested_generic_kw_validation_and_float_neg,
    )
    runner.run(
        "test_m3b_r6_passing_kinds_bare_calls_struct_sub_and_typelist",
        test_m3b_r6_passing_kinds_bare_calls_struct_sub_and_typelist,
    )
    runner.run(
        "test_m3b_r7_nan_div_staged_ellipsis_extra_sub_default_infer_and_mlir_type",
        test_m3b_r7_nan_div_staged_ellipsis_extra_sub_default_infer_and_mlir_type,
    )
    runner.run(
        "test_m3b_r8_provenance_nan_assumptions_deducible_ellipsis_and_mlir",
        test_m3b_r8_provenance_nan_assumptions_deducible_ellipsis_and_mlir,
    )
    runner.run(
        "test_m3b_r9_list_comptime_for_float_literal_and_dynamic_mlir",
        test_m3b_r9_list_comptime_for_float_literal_and_dynamic_mlir,
    )
    runner.run(
        "test_m3b_r10_concrete_where_tuple_arity_list_and_mlir",
        test_m3b_r10_concrete_where_tuple_arity_list_and_mlir,
    )
    runner.run(
        "test_m3b_r11_diamond_dag30_wildcard_arity_mlir_and_list_shadow",
        test_m3b_r11_diamond_dag30_wildcard_arity_mlir_and_list_shadow,
    )
    runner.run(
        "test_m3b_r12_nested_tuples_struct_methods_origin_type_and_comptime_if_where",
        test_m3b_r12_nested_tuples_struct_methods_origin_type_and_comptime_if_where,
    )
    runner.run(
        "test_m3b_r13_defaulted_struct_params_comptime_var_instances_field_rt_and_mod_wildcard",
        test_m3b_r13_defaulted_struct_params_comptime_var_instances_field_rt_and_mod_wildcard,
    )
    runner.run(
        "test_m3b_r14_implicitly_copyable_comptime_scope_and_nested_field_provenance",
        test_m3b_r14_implicitly_copyable_comptime_scope_and_nested_field_provenance,
    )
    runner.run(
        "test_m3b_r15_member_alias_tuple_unparam_method_and_dyn_tuple_idx",
        test_m3b_r15_member_alias_tuple_unparam_method_and_dyn_tuple_idx,
    )
    runner.run(
        "test_m3b_r16_bugs2_3_4_5_comptime_cf_regressions",
        test_m3b_r16_bugs2_3_4_5_comptime_cf_regressions,
    )
    runner.run(
        "test_m3b_r17_shortcircuit_tuple_copy_mat_subexpr_and_rt_shadowing",
        test_m3b_r17_shortcircuit_tuple_copy_mat_subexpr_and_rt_shadowing,
    )
    runner.run(
        "test_m3b_r18_materialization_subexprs_ternary_dead_branch_and_where_rt",
        test_m3b_r18_materialization_subexprs_ternary_dead_branch_and_where_rt,
    )
    runner.run(
        "test_m3b_r19_challenger_r18_and_parity_gaps",
        test_m3b_r19_challenger_r18_and_parity_gaps,
    )
    runner.run(
        "test_m3b_r20_challenger_r19_bugs1_to_4_regressions",
        test_m3b_r20_challenger_r19_bugs1_to_4_regressions,
    )
    runner.run(
        "test_m3b_r21_parity_fixes_all_9", test_m3b_r21_parity_fixes_all_9
    )
    runner.run(
        "test_m3b_r22_regression_fixes_items1_to_6",
        test_m3b_r22_regression_fixes_items1_to_6,
    )
    runner.run(
        "test_m3b_r23_challenger_r22_findings_1_to_5",
        test_m3b_r23_challenger_r22_findings_1_to_5,
    )
    runner.run(
        "test_m3b_r24_challenger_r23_and_reviewer_r23_fixes",
        test_m3b_r24_challenger_r23_and_reviewer_r23_fixes,
    )
    runner.run("test_m3b_r25_clusters_1_to_6", test_m3b_r25_clusters_1_to_6)
    runner.run(
        "test_m3b_r26_challenges_1_to_4_and_if_else",
        test_m3b_r26_challenges_1_to_4_and_if_else,
    )
    runner.run("test_m3b_r27_holistic_fixes", test_m3b_r27_holistic_fixes)
    runner.run(
        "test_m3b_r28_challenge1_2_3_regressions",
        test_m3b_r28_challenge1_2_3_regressions,
    )
    runner.run(
        "test_m3b_r29_unwind_and_lhs_immutability_regressions",
        test_m3b_r29_unwind_and_lhs_immutability_regressions,
    )
    runner.run(
        "test_m3b_r30_spec_depth_tuple_subscript_span_regressions",
        test_m3b_r30_spec_depth_tuple_subscript_span_regressions,
    )
    runner.run(
        "test_m8_wave_a_target_from_triple_and_platform_guard_policy",
        test_m8_wave_a_target_from_triple_and_platform_guard_policy,
    )
    runner.run(
        "test_m9_w4_origin_eq_comptime_if_phase4_single_enforcement",
        test_m9_w4_origin_eq_comptime_if_phase4_single_enforcement,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
