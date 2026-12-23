"""Unit tests for M10 Wave 2 `ComptimeEvalBridge` trait inversion (`NoopComptimeEvalBridge`
vs `LayeredComptimeEvaluator`), Phase 2b `SignatureFinalizer`, and `DeclSignature`
immutability across Phase 3.
"""

from std.collections import Dict, ImmSpan, List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.eval.sig_finalize import LayeredComptimeEvaluator
from mo_check.ir.decls import DeclOriginSource
from mo_check.ir.ids import (
    DeclId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.param_expr import PValue, ParamExprNode
from mo_check.ir.types import TypeKind
from mo_check.loader.bridge_types import NoopComptimeEvalBridge
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer import run_phase3_sema
from mo_check.syntax.ast import AstBinaryOp


def _is_untracked_oid(dm: DeclMaterializer, oid: OriginId) -> Bool:
    if not oid.is_valid() or Int(oid.raw) >= Int(dm.arenas.origins.count()):
        return True
    var base = dm.arenas.origins.strip_mut_cast(oid)
    if not base.is_valid() or Int(base.raw) >= Int(dm.arenas.origins.count()):
        return True
    if case .untracked_origin(_) = dm.arenas.origins.get(base):
        return True
    return False


def test_noop_vs_layered_comptime_eval_bridge() raises:
    """Verifies `NoopComptimeEvalBridge` (L2 standalone) vs `LayeredComptimeEvaluator`
    (L3 concrete implementation): alias RHS evaluation, float NaN soundness,
    `TrivialRegisterPassable` `@always_inline("builtin")` struct comparison
    inlining, and `MetaType` unwrapping in `finalize_decl_signature`."""
    var src = (
        "comptime ANSWER = 42\n"
        "struct Mode(TrivialRegisterPassable, Equatable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "struct Box:\n"
        "    var f: Int\n"
    )
    var cfg = CheckerConfig()
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    CheckerDriver._configure_materializer(cfg, dm)
    var fid = dm.files.register_file(
        "build/bridge_cmp_unit.mojo",
        src.copy(),
        ModuleId.INVALID,
        dm.arenas.interner,
    )
    dm.pg.main_file_id = fid
    var reg = CheckerDriver._register_target_file(
        dm, diag, "build/bridge_cmp_unit.mojo", src.copy()
    )
    var root_decls: List[DeclId] = [reg[1]]
    var empty_dirs = List[String]()
    var body_checked = List[DeclId]()
    CheckerDriver._run_phase1_and_2(
        dm, diag, root_decls, empty_dirs, body_checked
    )
    if not dm._prelude_checked:
        _ = dm.lookup_prelude_symbol(diag, dm.arenas.interner.intern("Int"))

    var mscope = dm.arenas.decls.get_signature(reg[1]).members_scope
    var ans_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("ANSWER")
    )[0]
    var mode_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Mode")
    )[0]
    var box_decl = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Box")
    )[0]
    var box_mscope = dm.arenas.decls.get_signature(box_decl).members_scope
    var f_decl = dm.arenas.scopes.lookup_local(
        box_mscope, dm.arenas.interner.intern("f")
    )[0]

    var noop = NoopComptimeEvalBridge()
    var layered = LayeredComptimeEvaluator()

    # 1. `eval_alias_rhs`: Noop returns None; Layered evaluates `ANSWER` -> 42.
    var noop_alias = noop.eval_alias_rhs(
        dm.arenas,
        dm.pg,
        dm.files,
        dm.decl_ast_ref,
        dm.builtin_inline_fns,
        dm.import_resolved_target,
        dm._prelude_scope,
        diag,
        ans_decl,
        FileSpan.INVALID,
    )
    assert_false(Bool(noop_alias))
    var layered_alias = layered.eval_alias_rhs(
        dm.arenas,
        dm.pg,
        dm.files,
        dm.decl_ast_ref,
        dm.builtin_inline_fns,
        dm.import_resolved_target,
        dm._prelude_scope,
        diag,
        ans_decl,
        FileSpan.INVALID,
    )
    assert_true(Bool(layered_alias))
    assert_equal(
        dm.arenas.param_exprs._as_int_val(layered_alias.value()).value()[0], 42
    )

    # 2. `eval_sig_binary_op` on TRP `@always_inline("builtin")` struct `Mode`:
    #    Layered inlines `self._v == other._v` to `True`/`False`; Noop does not.
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var mode_tid = dm.arenas.types.intern(
        TypeKind.struct_type(mode_decl, SliceSpan.EMPTY)
    )
    var pe_1 = dm.arenas.param_exprs.make_int(1, int_tid)
    var pe_2 = dm.arenas.param_exprs.make_int(2, int_tid)
    var f1: List[ParamExprId] = [pe_1]
    var f2: List[ParamExprId] = [pe_2]
    var mode_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(
                mode_tid, dm.arenas.param_exprs.push_args(ImmSpan(f1))
            )
        )
    )
    var mode_2 = dm.arenas.param_exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(
                mode_tid, dm.arenas.param_exprs.push_args(ImmSpan(f2))
            )
        )
    )
    var noop_eq_opt = noop.eval_sig_binary_op(
        dm.arenas,
        dm.pg,
        dm.files,
        dm.decl_ast_ref,
        dm.builtin_inline_fns,
        dm.import_resolved_target,
        dm._prelude_scope,
        diag,
        AstBinaryOp.cmp_eq,
        mode_1,
        mode_2,
        int_tid,
    )
    assert_false(Bool(noop_eq_opt))
    var layered_eq_same = dm.eval_sig_binary_op_with_bridge(
        layered, diag, AstBinaryOp.cmp_eq, mode_1, mode_1, int_tid
    )
    assert_true(dm.arenas.param_exprs._as_bool_val(layered_eq_same).value())
    var layered_eq_diff = dm.eval_sig_binary_op_with_bridge(
        layered, diag, AstBinaryOp.cmp_eq, mode_1, mode_2, int_tid
    )
    assert_false(dm.arenas.param_exprs._as_bool_val(layered_eq_diff).value())

    # 3. `eval_sig_binary_op` on concrete float (`Float64`): Layered rejects
    #    reflexive `x == x` folding to preserve NaN soundness (`apply` node).
    var f64_tid = dm.arenas.types.intern(
        TypeKind.simd_type(
            dm.arenas.param_exprs.intern(
                ParamExprNode.value(PValue.dtype_val(0x43))
            ),
            dm.arenas.param_exprs.make_int(1, int_tid),
        )
    )
    var flt_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.float_val(UInt64(0), f64_tid))
    )
    var layered_flt_eq = dm.eval_sig_binary_op_with_bridge(
        layered, diag, AstBinaryOp.cmp_eq, flt_pe, flt_pe, int_tid
    )
    var is_apply_or_unfolded = not Bool(
        dm.arenas.param_exprs._as_bool_val(layered_flt_eq)
    )
    assert_true(is_apply_or_unfolded)

    # 4. `finalize_decl_signature`: synthetic `meta_type` on field `Box.f`:
    #    Noop returns False and leaves it untouched; Layered unwraps it and
    #    returns True.
    var orig_fsig = dm.arenas.decls.get_signature(f_decl).copy()
    var inner_ft = orig_fsig.type_id
    var meta_ft = dm.arenas.types.intern(TypeKind.meta_type(inner_ft))
    var mut_fsig = orig_fsig.copy()
    mut_fsig.type_id = meta_ft
    _ = dm.arenas.decls.set_signature(f_decl, mut_fsig^)
    assert_false(
        noop.finalize_decl_signature(
            dm.arenas,
            dm.pg,
            dm.files,
            dm.decl_ast_ref,
            dm.builtin_inline_fns,
            dm.import_resolved_target,
            dm._prelude_scope,
            diag,
            f_decl,
            FileSpan.INVALID,
        )
    )
    assert_true(dm.arenas.decls.get_signature(f_decl).type_id == meta_ft)
    assert_true(
        layered.finalize_decl_signature(
            dm.arenas,
            dm.pg,
            dm.files,
            dm.decl_ast_ref,
            dm.builtin_inline_fns,
            dm.import_resolved_target,
            dm._prelude_scope,
            diag,
            f_decl,
            FileSpan.INVALID,
        )
    )
    assert_true(dm.arenas.decls.get_signature(f_decl).type_id == inner_ft)


def test_phase2b_signature_finalizer_and_phase3_immutability() raises:
    """Verifies Phase 2b `SignatureFinalizer` finalizes `-> ref[...]`,
    `TypeList`/variadic subscripts, dependent parameter defaults,
    `MetaType`/`type_projection` field & method types, leading origin
    mutability, and `where` clauses BEFORE Phase 3, and asserts ZERO
    `DeclSignature` mutations occur during `run_phase3_sema`."""
    var src = (
        "comptime BASE_K = 4\n"
        "comptime LIMIT = 10\n"
        "comptime ElemAlias = Int\n"
        "struct Holder:\n"
        "    var data: List[String]\n"
        "    def __init__(out self):\n"
        "        self.data = List[String]()\n"
        '        self.data.append("ok")\n'
        "    def first(self) -> ref[self.data[0]] String:\n"
        "        return self.data[0]\n"
        "struct Box[T: Copyable]:\n"
        "    comptime Inner = Self.T\n"
        "    var val: Self.Inner\n"
        "    def __init__(out self, var v: Self.Inner):\n"
        "        self.val = v^\n"
        "    def get(self) -> ref[self.val] Self.Inner:\n"
        "        return self.val\n"
        "def take_first[*Args: Copyable](x: Args[0]) -> Args[0]:\n"
        "    return x.copy()\n"
        "def with_default[K: Int = BASE_K]() -> Int where K == BASE_K:\n"
        "    return K\n"
        "def bounded[N: Int]() -> Int where N < LIMIT:\n"
        "    return N\n"
        "def read_span(s: Span[Int, ImmutAnyOrigin]) -> ElemAlias:\n"
        "    return len(s)\n"
        "def main():\n"
        "    var h = Holder()\n"
        "    _ = h.first()\n"
        "    var b = Box[Int](7)\n"
        "    _ = b.get()\n"
        "    _ = take_first[Int, String](1)\n"
        "    _ = with_default()\n"
        "    _ = bounded[3]()\n"
    )
    var cfg = CheckerConfig()
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    CheckerDriver._configure_materializer(cfg, dm)
    var fid = dm.files.register_file(
        "build/phase2b_immut_test.mojo",
        src.copy(),
        ModuleId.INVALID,
        dm.arenas.interner,
    )
    dm.pg.main_file_id = fid
    var reg = CheckerDriver._register_target_file(
        dm, diag, "build/phase2b_immut_test.mojo", src.copy()
    )
    var root_decls: List[DeclId] = [reg[1]]
    var empty_dirs = List[String]()
    var body_checked = List[DeclId]()
    CheckerDriver._run_phase1_and_2(
        dm, diag, root_decls, empty_dirs, body_checked
    )

    # Run Phase 2b `SignatureFinalizer` BEFORE Phase 3
    CheckerDriver._run_phase2b_sig_finalize(cfg, dm, diag)

    # Assert signatures are already finalized BEFORE Phase 3 begins:
    var mscope = dm.arenas.decls.get_signature(reg[1]).members_scope

    # 1. `Holder.first`: `-> ref[self.data[0]] String` must have concrete
    #    non-untracked origin BEFORE Phase 3.
    var holder_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Holder")
    )[0]
    var holder_ms = dm.arenas.decls.get_signature(holder_d).members_scope
    var first_d = dm.arenas.scopes.lookup_local(
        holder_ms, dm.arenas.interner.intern("first")
    )[0]
    var first_ft = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(first_d).type_id
    )
    var first_ref_ok = False
    if case .fn_type(_, _, first_ret, _) = dm.arenas.types.get(first_ft).kind:
        var frc = dm.arenas.types.resolve_canonical(first_ret)
        if case .ref_type(_, f_oid, _) = dm.arenas.types.get(frc).kind:
            first_ref_ok = not _is_untracked_oid(dm, f_oid)
    assert_true(first_ref_ok, "Holder.first ref origin must be non-untracked")

    # 2. `Box.val`: field type must have `MetaType` / `type_projection` resolved
    #    BEFORE Phase 3.
    var box_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Box")
    )[0]
    var box_ms = dm.arenas.decls.get_signature(box_d).members_scope
    var val_d = dm.arenas.scopes.lookup_local(
        box_ms, dm.arenas.interner.intern("val")
    )[0]
    var val_tc = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(val_d).type_id
    )
    var val_is_unresolved = False
    match dm.arenas.types.get(val_tc).kind:
        case .meta_type(_) | .type_projection(_, _, _) | .error_type(_):
            val_is_unresolved = True
        case _:
            pass
    assert_false(val_is_unresolved)

    # 3. `with_default`: dependent default `K = BASE_K` must have a valid
    #    default expr and finalized `where` constraint BEFORE Phase 3.
    var wd_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("with_default")
    )[0]
    var wd_sig = dm.arenas.decls.get_signature(wd_d).copy()
    assert_false(wd_sig.where_constraints.is_empty())
    var wd_ft = dm.arenas.types.resolve_canonical(wd_sig.type_id)
    var wd_has_def = False
    if case .fn_type(wd_ps, _, _, _) = dm.arenas.types.get(wd_ft).kind:
        var wd_pv = dm.arenas.types.fn_param_slice_view(wd_ps)
        if len(wd_pv) == 1 and wd_pv[0].default_expr.is_valid():
            wd_has_def = True
    assert_true(wd_has_def, "with_default K default_expr must be valid")

    # 4. `read_span`: leading origin mutability on `Span[Int, ImmutAnyOrigin]`
    #    must be normalized to `bool_val(False)` BEFORE Phase 3.
    var rs_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("read_span")
    )[0]
    var rs_ft = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(rs_d).type_id
    )
    var span_mut_normalized = False
    if case .fn_type(_, rs_as, _, _) = dm.arenas.types.get(rs_ft).kind:
        var rs_av = dm.arenas.types.fn_param_slice_view(rs_as)
        if len(rs_av) == 1:
            var s_tc = dm.arenas.types.resolve_canonical(rs_av[0].type_id)
            if case .struct_type(_, s_psp) = dm.arenas.types.get(s_tc).kind:
                var s_pv = dm.arenas.types.param_slice_view(s_psp)
                if len(s_pv) >= 2:
                    if case .some(mb) = dm.arenas.param_exprs._as_bool_val(
                        s_pv[0]
                    ):
                        span_mut_normalized = not mb
    assert_true(
        span_mut_normalized,
        "read_span Span[Int, ImmutAnyOrigin] mut slot must be False",
    )

    # Snapshot EVERY `mojo_source` DeclSignature right after Phase 2b
    var snap_type = Dict[DeclId, TypeId]()
    var snap_wc_start = Dict[DeclId, UInt32]()
    var snap_wc_count = Dict[DeclId, UInt32]()
    var snap_pd_start = Dict[DeclId, UInt32]()
    var snap_pd_count = Dict[DeclId, UInt32]()
    var n_decls_pre = Int(dm.arenas.decls.count())
    for di in range(n_decls_pre):
        var d = DeclId(UInt32(di))
        var ent = dm.arenas.decls.get_entry(d).copy()
        if (
            ent.source_kind == DeclOriginSource.mojo_source
            and dm.arenas.decls.has_signature(d)
        ):
            var sig = dm.arenas.decls.get_signature(d).copy()
            snap_type[d] = sig.type_id
            snap_wc_start[d] = sig.where_constraints.start
            snap_wc_count[d] = sig.where_constraints.count
            snap_pd_start[d] = sig.param_decls.start
            snap_pd_count[d] = sig.param_decls.count
    assert_true(
        len(snap_type) >= 12, "expected >= 12 mojo_source decls before Phase 3"
    )

    # Run Phase 3 sema and verify ZERO errors AND ZERO `DeclSignature` mutations!
    _ = run_phase3_sema(dm, diag, body_checked, List[String]())
    var committed = diag.committed_records()
    assert_equal(len(committed), 0)

    var mutations = 0
    for item in snap_type.items():
        var d = item.key
        var sig_after = dm.arenas.decls.get_signature(d).copy()
        if (
            sig_after.type_id != item.value
            or sig_after.where_constraints.start != snap_wc_start[d]
            or sig_after.where_constraints.count != snap_wc_count[d]
            or sig_after.param_decls.start != snap_pd_start[d]
            or sig_after.param_decls.count != snap_pd_count[d]
        ):
            mutations += 1
    assert_equal(mutations, 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_sig_finalize", filter)
    runner.run(
        "test_noop_vs_layered_comptime_eval_bridge",
        test_noop_vs_layered_comptime_eval_bridge,
    )
    runner.run(
        "test_phase2b_signature_finalizer_and_phase3_immutability",
        test_phase2b_signature_finalizer_and_phase3_immutability,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
