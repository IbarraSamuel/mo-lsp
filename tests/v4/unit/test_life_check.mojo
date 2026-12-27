"""Unit tests for Wave 7 `mo_v4.lifetimes` checking passes.

Tests `access_contract`, `exclusivity`, `interior`, and `check_lifetimes_cfg`:
- Disjoint field `mut` borrows (OK)
- Overlapping `mut`+`mut` and `mut`+`read` conflicts (`E_EXCLUSIVITY_CONFLICT`)
- Dual immutable reads (OK)
- Strict generic witness overlap (`strict_generic_exclusivity=True`)
- Interior origin valid vs invalidated on reassignment/mutation/diamond join
- Field-sensitive interior invalidation & `__accesses` refinement
- `__accesses(...)` contract parsing & enforcement (`READ`/`MUT`/`TAKE`/`INIT`/`DEINIT`)
- Escaping local reference vs parameter ref vs value return
- `Indeterminate` suppression (no cascade, concrete errors still reported)
"""

from std.collections import Dict, List, Optional
from std.sys import argv

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import (
    DeclId,
    FileId,
    FileLineIndex,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    ArgSpec,
    CoreDecl,
    CoreDeclKind,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    CoreTypeRecord,
    ERROR_TYPE_ID,
    OpId,
    OriginMutability,
    OriginRecord,
    OriginRef,
    OriginTable,
    ParamExprId,
    RegionId,
    TYPE_FLAG_MUT,
    TYPE_FLAG_NONE,
    ValueId,
)
from mo_v4.lifetimes.access_contract import (
    AccessContract,
    AccessKind,
    check_access_contract,
    check_access_contract_origin,
    parse_accesses_contract,
)
from mo_v4.lifetimes.cfg import CfgTerminatorKind, build_semantic_cfg
from mo_v4.lifetimes.check_lifetimes import (
    check_lifetimes_cfg,
    check_lifetimes_cfg_with_contracts,
)
from mo_v4.lifetimes.exclusivity import ExclusivityChecker
from mo_v4.lifetimes.init_deinit import (
    DestroyMode,
    FieldLifeMeta,
    LIFE_FLAG_CONSUME,
    LIFE_FLAG_HAS_INIT,
    VarLifeMeta,
    check_init_deinit_and_asap,
)
from mo_v4.lifetimes.interior import InteriorOriginTracker
from mo_v4.lifetimes.match_space import (
    MatchCaseInput,
    PatternSpace,
    UnionVariantSpec,
    check_match_exhaustiveness,
)
from mo_v4.lifetimes.origins import BodyOriginArena, create_interior_origin
from mo_v4.sema_expr import LocalBinding, TypedBody


def _span(path: String, s: Int, e: Int, line: Int = 1, col: Int = 1) -> TextSpan:
    return TextSpan(path, UInt32(s), UInt32(e), UInt32(line), UInt32(col))


def _make_base_table() -> OriginTable:
    var t = OriginTable()
    t.freeze_base()
    return t^


def _intern_ref_type(
    mut body: TypedBody, is_mut: Bool, inner: TypeId
) -> TypeId:
    var rec = CoreTypeRecord()
    rec.kind = CoreTypeKind.REF
    rec.flags = TYPE_FLAG_MUT if is_mut else TYPE_FLAG_NONE
    rec.primary_type = inner.raw
    return body.ir.types.intern(rec)


def _intern_int_type(mut body: TypedBody) -> TypeId:
    var rec = CoreTypeRecord()
    rec.kind = CoreTypeKind.INT
    return body.ir.types.intern(rec)


def _add_fn_decl(
    mut body: TypedBody,
    name: String,
    conventions: List[ArgConvention],
    ret_type: TypeId = TypeId.INVALID,
) -> DeclId:
    var arg_start = UInt32(len(body.ir.args))
    for i in range(len(conventions)):
        var aname = body.ir.intern_str(String(t"a{i}"))
        _ = body.ir.add_arg(
            ArgSpec(
                name=aname,
                type_id=TypeId.INVALID,
                convention=conventions[i],
                flags=UInt8(0),
                reserved=UInt16(0),
                origin=OriginRef.INVALID,
                default_expr=ParamExprId.INVALID,
                index=UInt32(i),
            )
        )
    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = body.ir.intern_str(name)
    d.arg_start = arg_start
    d.arg_count = UInt32(len(conventions))
    d.return_type = ret_type
    return body.ir.add_decl(d)


# ===-----------------------------------------------------------------------===#
# 1. Exclusivity: disjoint fields, overlaps, dual imm reads, strict witnesses
# ===-----------------------------------------------------------------------===#


def test_disjoint_field_mut_borrows_ok() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)

    # Place-based disjoint sibling field mut borrows.
    var ex = ExclusivityChecker(callee_name="swap_fields")
    assert_true(ex.check_place_access(Optional(UInt32(0)), "pair.first", True, _span("t.mojo", 10, 20, 2, 5), "x"))
    assert_true(ex.check_place_access(Optional(UInt32(1)), "pair.second", True, _span("t.mojo", 22, 33, 2, 17), "y"))
    assert_equal(len(ex.violations), 0)

    # Two-tier OriginRef disjoint sibling interior/field mut borrows.
    var pair_sym = SymId(UInt32(1))
    var first_sym = SymId(UInt32(2))
    var second_sym = SymId(UInt32(3))
    var pair_o = arena.intern_binding(OriginMutability.MUT, pair_sym.raw, UInt32(0))
    var f_o = create_interior_origin(arena.table, pair_o, first_sym, UInt32(0), OriginMutability.MUT)
    var s_o = create_interior_origin(arena.table, pair_o, second_sym, UInt32(1), OriginMutability.MUT)

    var ex2 = ExclusivityChecker(callee_name="swap_fields_orig")
    assert_true(ex2.check_origin_access(arena.table, Optional(UInt32(0)), f_o, True, _span("t.mojo", 0, 10), "x", "pair.first"))
    assert_true(ex2.check_origin_access(arena.table, Optional(UInt32(1)), s_o, True, _span("t.mojo", 12, 22), "y", "pair.second"))
    assert_equal(len(ex2.violations), 0)

    # Also verify through SemanticCFG + check_lifetimes_cfg.
    var body = TypedBody(FileId(UInt32(0)), "t.mojo", UInt32(0), "f")
    var int_ty = _intern_int_type(body)
    var pair_sym_ir = body.ir.intern_str("pair")
    var first_sym_ir = body.ir.intern_str("first")
    var second_sym_ir = body.ir.intern_str("second")
    var p_alloca = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=pair_o, name_sym=pair_sym_ir, span_start=UInt32(0), span_end=UInt32(12)),
        List[ValueId](),
        [int_ty],
    )
    var p_val = body.ir.get_op_result(p_alloca, 0)
    var g1 = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=int_ty, origin=f_o, name_sym=first_sym_ir, span_start=UInt32(14), span_end=UInt32(24)),
        [p_val],
        [int_ty],
    )
    var g2 = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=int_ty, origin=s_o, name_sym=second_sym_ir, span_start=UInt32(26), span_end=UInt32(37)),
        [p_val],
        [int_ty],
    )
    var fn_d = _add_fn_decl(body, "swap", [ArgConvention.MUT, ArgConvention.MUT])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_d, name_sym=body.ir.intern_str("swap"), span_start=UInt32(40), span_end=UInt32(60)),
        [body.ir.get_op_result(g1, 0), body.ir.get_op_result(g2, 0)],
    )
    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    assert_equal(len(diags), 0, "disjoint field mut borrows must produce 0 diagnostics")


def test_overlapping_mut_mut_and_mut_read_error() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)

    # 1. Place-based mut + mut
    var ex = ExclusivityChecker(callee_name="foo")
    assert_true(ex.check_place_access(Optional(UInt32(0)), "x", True, _span("t.mojo", 1, 2, 1, 2), "a"))
    assert_false(ex.check_place_access(Optional(UInt32(1)), "x", True, _span("t.mojo", 4, 5, 1, 5), "b"))
    assert_equal(len(ex.violations), 1)
    var next_id: UInt32 = UInt32(0)
    var ds = ex.drain_diagnostics(next_id)
    assert_equal(ds[0].code, String("E_EXCLUSIVITY_CONFLICT"))
    assert_true("mutably" in ds[0].message)
    assert_equal(len(ds[0].notes), 1)

    # 2. Place-based mut + read (and read + mut)
    ex.reset_for_call("bar")
    assert_true(ex.check_place_access(Optional(UInt32(0)), "pair", True, _span("t.mojo", 0, 4), "a"))
    assert_false(ex.check_place_access(Optional(UInt32(1)), "pair.first", False, _span("t.mojo", 6, 16), "b"))
    assert_equal(len(ex.violations), 1)

    # 3. CFG-based mut + mut & mut + read via OriginTable
    var x_o = arena.intern_binding(OriginMutability.MUT, UInt32(10), UInt32(0))
    var body = TypedBody(FileId(UInt32(0)), "t.mojo", UInt32(0), "g")
    var int_ty = _intern_int_type(body)
    var x_sym = body.ir.intern_str("x")
    var xa = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=x_o, name_sym=x_sym, span_start=UInt32(0), span_end=UInt32(8)),
        List[ValueId](),
        [int_ty],
    )
    var xv = body.ir.get_op_result(xa, 0)
    var fn_mm = _add_fn_decl(body, "both_mut", [ArgConvention.MUT, ArgConvention.MUT])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_mm, name_sym=body.ir.intern_str("both_mut"), span_start=UInt32(10), span_end=UInt32(25)),
        [xv, xv],
    )
    var fn_mr = _add_fn_decl(body, "mut_read", [ArgConvention.MUT, ArgConvention.READ])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_mr, name_sym=body.ir.intern_str("mut_read"), span_start=UInt32(27), span_end=UInt32(42)),
        [xv, xv],
    )
    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    var excl_count = 0
    for i in range(len(diags)):
        if diags[i].code == "E_EXCLUSIVITY_CONFLICT":
            excl_count += 1
    assert_equal(excl_count, 2, "expected both mut+mut and mut+read exclusivity errors")

    # 4. Strict generic witness exclusivity
    var p_o = arena.intern_param(OriginMutability.MUT, UInt32(5), UInt32(50), UInt32(0), UInt32(0))
    var w_o = arena.table.intern_local(
        OriginRecord.witness_origin(OriginMutability.MUT, UInt32(9), p_o, UInt32(0))
    )
    var ex_lax = ExclusivityChecker(strict_generic_exclusivity=False, callee_name="gen")
    assert_true(ex_lax.check_origin_access(arena.table, Optional(UInt32(0)), p_o, True))
    assert_true(ex_lax.check_origin_access(arena.table, Optional(UInt32(1)), w_o, True))
    var ex_strict = ExclusivityChecker(strict_generic_exclusivity=True, callee_name="gen")
    assert_true(ex_strict.check_origin_access(arena.table, Optional(UInt32(0)), p_o, True))
    assert_false(ex_strict.check_origin_access(arena.table, Optional(UInt32(1)), w_o, True))


def test_dual_imm_reads_ok() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var x_o = arena.intern_binding(OriginMutability.IMM, UInt32(1), UInt32(0))

    var ex = ExclusivityChecker(callee_name="add_refs")
    assert_true(ex.check_origin_access(arena.table, Optional(UInt32(0)), x_o, False, _span("t.mojo", 0, 1), "a", "x"))
    assert_true(ex.check_origin_access(arena.table, Optional(UInt32(1)), x_o, False, _span("t.mojo", 3, 4), "b", "x"))
    assert_equal(len(ex.violations), 0)

    var body = TypedBody(FileId(UInt32(0)), "t.mojo", UInt32(0), "h")
    var int_ty = _intern_int_type(body)
    var xa = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=x_o, name_sym=body.ir.intern_str("x"), span_start=UInt32(0), span_end=UInt32(8)),
        List[ValueId](),
        [int_ty],
    )
    var xv = body.ir.get_op_result(xa, 0)
    var fn_rr = _add_fn_decl(body, "both_read", [ArgConvention.READ, ArgConvention.READ])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_rr, name_sym=body.ir.intern_str("both_read"), span_start=UInt32(10), span_end=UInt32(25)),
        [xv, xv],
    )
    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    assert_equal(len(diags), 0, "dual immutable reads must be permitted")


# ===-----------------------------------------------------------------------===#
# 2. Interior origins: valid, invalidated on reassignment, diamond, field-sens
# ===-----------------------------------------------------------------------===#


def test_interior_origin_valid_and_invalidated() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var list_o = arena.intern_binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    var elem_o = create_interior_origin(arena.table, list_o, SymId(UInt32(2)), UInt32(0), OriginMutability.MUT)

    # 1. Valid before reassignment, invalidated after reassignment.
    var body = TypedBody(FileId(UInt32(0)), "int.mojo", UInt32(0), "test_int")
    var int_ty = _intern_int_type(body)
    var list_sym = body.ir.intern_str("list")
    var ref_sym = body.ir.intern_str("elt_ref")

    var list_alloca = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=list_o, name_sym=list_sym, span_start=UInt32(0), span_end=UInt32(12)),
        List[ValueId](),
        [int_ty],
    )
    var list_v = body.ir.get_op_result(list_alloca, 0)

    var ref_alloca = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=elem_o, name_sym=ref_sym, span_start=UInt32(14), span_end=UInt32(30)),
        [list_v],
        [int_ty],
    )
    var ref_v = body.ir.get_op_result(ref_alloca, 0)

    # Valid read BEFORE mutation.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=int_ty, span_start=UInt32(32), span_end=UInt32(39)),
        [ref_v],
        [int_ty],
    )

    # Reassignment of `list` invalidates `elt_ref`.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_STORE, type_id=int_ty, origin=list_o, name_sym=list_sym, span_start=UInt32(41), span_end=UInt32(55)),
        [list_v],
    )

    # Read AFTER reassignment -> E_INTERIOR_INVALIDATED!
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=int_ty, span_start=UInt32(57), span_end=UInt32(64)),
        [ref_v],
        [int_ty],
    )

    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    assert_equal(len(diags), 1, "expected exactly 1 interior invalidation error")
    assert_equal(diags[0].code, String("E_INTERIOR_INVALIDATED"))
    assert_true("use of invalidated interior reference" in diags[0].message)
    assert_equal(len(diags[0].notes), 1)
    assert_equal(diags[0].notes[0].message, String("origin was invalidated here"))

    # 2. Field sensitivity + __accesses refinement in InteriorOriginTracker.
    var tracker = InteriorOriginTracker()
    var o1 = arena.intern_binding(OriginMutability.MUT, UInt32(10), UInt32(0))
    var i1 = create_interior_origin(arena.table, o1, SymId(UInt32(11)), UInt32(0), OriginMutability.MUT)
    var o2 = arena.intern_binding(OriginMutability.MUT, UInt32(12), UInt32(1))
    var i2 = create_interior_origin(arena.table, o2, SymId(UInt32(13)), UInt32(0), OriginMutability.MUT)

    var id1 = tracker.register_interior(i1, o1, 'lists.first["element"]', "lists.first")
    var id2 = tracker.register_interior(i2, o2, 'lists.second["element"]', "lists.second")
    tracker.bind_ref("r1", id1)
    tracker.bind_ref("r2", id2)

    var imm_contract = parse_accesses_contract("__accesses(imm lists.first)")
    tracker.invalidate_for_call_arg(imm_contract, "lists.first", True, OpId(UInt32(1)), _span("int.mojo", 1, 5))
    assert_true(tracker.is_binding_valid("r1"), "imm __accesses must preserve interior ref")
    assert_true(tracker.is_binding_valid("r2"))

    var mut_first = parse_accesses_contract("__accesses(mut lists.first)")
    tracker.invalidate_for_call_arg(mut_first, "lists", True, OpId(UInt32(2)), _span("int.mojo", 10, 20))
    assert_true(tracker.is_binding_invalidated("r1"), "mut lists.first must invalidate r1")
    assert_true(tracker.is_binding_valid("r2"), "mut lists.first must preserve r2")

    var d_r1 = tracker.check_use("r1", _span("int.mojo", 30, 32))
    assert_true(Bool(d_r1))
    assert_equal(d_r1.value().code, String("E_INTERIOR_INVALIDATED"))
    assert_false(Bool(tracker.check_use("r2", _span("int.mojo", 33, 35))))

    # Re-binding r1 restores validity.
    tracker.redefine_ref("r1")
    assert_true(tracker.is_binding_valid("r1"))


def test_interior_diamond_join_invalidation() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var list_o = arena.intern_binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    var elem_o = create_interior_origin(arena.table, list_o, SymId(UInt32(2)), UInt32(0), OriginMutability.MUT)

    var body = TypedBody(FileId(UInt32(0)), "d.mojo", UInt32(0), "diamond")
    var int_ty = _intern_int_type(body)
    var list_sym = body.ir.intern_str("list")
    var ref_sym = body.ir.intern_str("elt")

    # Allocate child regions/blocks first so each block's ops stay contiguous in CoreModule.
    var then_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var then_blk = body.ir.new_block(then_reg)
    var else_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    _ = body.ir.new_block(else_reg)

    var la = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=list_o, name_sym=list_sym, span_start=UInt32(0), span_end=UInt32(10)),
        List[ValueId](),
        [int_ty],
    )
    var lv = body.ir.get_op_result(la, 0)
    var ra = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=elem_o, name_sym=ref_sym, span_start=UInt32(11), span_end=UInt32(20)),
        [lv],
        [int_ty],
    )
    var rv = body.ir.get_op_result(ra, 0)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF, span_start=UInt32(21), span_end=UInt32(40)),
        List[ValueId](),
        List[TypeId](),
        [then_reg, else_reg],
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=int_ty, span_start=UInt32(42), span_end=UInt32(45)),
        [rv],
        [int_ty],
    )
    # Now emit then-branch ops contiguously in `then_blk`.
    _ = body.emit_op(
        then_blk,
        CoreOp.make(CoreOpKind.LIT_STORE, type_id=int_ty, origin=list_o, name_sym=list_sym, span_start=UInt32(25), span_end=UInt32(35)),
        [lv],
    )

    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    assert_equal(len(diags), 1, "conditional invalidation in if branch must error after join")
    assert_equal(diags[0].code, String("E_INTERIOR_INVALIDATED"))


# ===-----------------------------------------------------------------------===#
# 3. `__accesses(...)` contract parsing and enforcement
# ===-----------------------------------------------------------------------===#


def test_access_contract_violations() raises:
    var c_span = _span("a.mojo", 0, 30, 1, 1)

    # `none` forbids everything.
    var c_none = parse_accesses_contract("__accesses(none value)", c_span)
    assert_true(c_none.is_valid())
    assert_true(c_none.has_contract)
    var d1 = check_access_contract(c_none, "value", AccessKind.READ, _span("a.mojo", 40, 45, 2, 5))
    assert_true(Bool(d1))
    assert_equal(d1.value().code, String("E_ACCESS_CONTRACT_VIOLATION"))
    assert_true("reading origin 'value'" in d1.value().message)
    assert_equal(len(d1.value().notes), 1)

    # `imm` permits READ, forbids MUT/TAKE/DEINIT.
    var c_imm = parse_accesses_contract("__accesses(imm value)", c_span)
    assert_false(Bool(check_access_contract(c_imm, "value", AccessKind.READ, _span("a.mojo", 40, 45))))
    assert_true(Bool(check_access_contract(c_imm, "value", AccessKind.MUT, _span("a.mojo", 46, 51))))
    assert_true(Bool(check_access_contract(c_imm, "value", AccessKind.TAKE, _span("a.mojo", 52, 57))))
    assert_true(Bool(check_access_contract(c_imm, "value", AccessKind.DEINIT, _span("a.mojo", 58, 63))))

    # Field-sensitive `imm pair.first, mut pair.second`.
    var c_pair = parse_accesses_contract("__accesses(imm pair.first, mut pair.second)", c_span)
    assert_true(c_pair.is_valid())
    assert_false(Bool(check_access_contract(c_pair, "pair.first", AccessKind.READ, _span("a.mojo", 1, 5))))
    assert_false(Bool(check_access_contract(c_pair, "pair.second", AccessKind.MUT, _span("a.mojo", 6, 10))))
    assert_false(Bool(check_access_contract(c_pair, "pair.second", AccessKind.READ, _span("a.mojo", 11, 15))))
    assert_true(Bool(check_access_contract(c_pair, "pair.first", AccessKind.MUT, _span("a.mojo", 16, 20))))
    # Whole `pair` must NOT be covered by field permissions.
    assert_true(Bool(check_access_contract(c_pair, "pair", AccessKind.READ, _span("a.mojo", 21, 25))))
    # Unmentioned roots stay unrestricted.
    assert_false(Bool(check_access_contract(c_pair, "other", AccessKind.MUT, _span("a.mojo", 26, 30))))

    # `take`, `init`, `deinit` AccessKinds.
    var c_all = parse_accesses_contract("__accesses(take a, init b, deinit c)", c_span)
    assert_true(c_all.is_valid())
    assert_false(Bool(check_access_contract(c_all, "a", AccessKind.TAKE, _span("a.mojo", 1, 2))))
    assert_false(Bool(check_access_contract(c_all, "a", AccessKind.READ, _span("a.mojo", 1, 2))))
    assert_true(Bool(check_access_contract(c_all, "a", AccessKind.DEINIT, _span("a.mojo", 1, 2))))
    assert_false(Bool(check_access_contract(c_all, "b", AccessKind.INIT, _span("a.mojo", 1, 2))))
    assert_true(Bool(check_access_contract(c_all, "b", AccessKind.READ, _span("a.mojo", 1, 2))))
    assert_false(Bool(check_access_contract(c_all, "c", AccessKind.DEINIT, _span("a.mojo", 1, 2))))
    assert_true(Bool(check_access_contract(c_all, "c", AccessKind.MUT, _span("a.mojo", 1, 2))))

    # Legacy unsafe nested annotation + invalid clause.
    var c_ro = parse_accesses_contract('__accesses("__unsafe_nested_origins_read_only")', c_span)
    assert_true(c_ro.is_valid() and c_ro.nested_read_only and not c_ro.nested_read_none)
    var c_bad = parse_accesses_contract('__accesses("unknown")', c_span)
    assert_false(c_bad.is_valid())

    # CFG enforcement via check_lifetimes_cfg_with_contracts.
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var body = TypedBody(FileId(UInt32(0)), "c.mojo", UInt32(0), "enforce")
    var int_ty = _intern_int_type(body)
    var val_sym = body.ir.intern_str("value")
    var vr = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=int_ty, name_sym=val_sym, span_start=UInt32(0), span_end=UInt32(5)),
        List[ValueId](),
        [int_ty],
    )
    var vv = body.ir.get_op_result(vr, 0)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_STORE, type_id=int_ty, name_sym=val_sym, span_start=UInt32(10), span_end=UInt32(19)),
        [vv],
    )
    var cfg = build_semantic_cfg(body)
    var empty_calls = Dict[String, AccessContract]()
    var diags = check_lifetimes_cfg_with_contracts(cfg, body, arena, c_imm, empty_calls)
    assert_equal(len(diags), 1)
    assert_equal(diags[0].code, String("E_ACCESS_CONTRACT_VIOLATION"))

    # Origin-based contract check.
    var vo = arena.intern_binding(OriginMutability.MUT, UInt32(7), UInt32(0))
    var orig_contract = AccessContract(has_contract=True, clause_span=c_span)
    orig_contract.add_entry("v", AccessKind.READ, vo, c_span)
    var do_err = check_access_contract_origin(
        orig_contract, arena.table, vo, "v", AccessKind.MUT, _span("a.mojo", 10, 12)
    )
    assert_true(Bool(do_err))


# ===-----------------------------------------------------------------------===#
# 4. Escaping local reference vs param ref vs value return
# ===-----------------------------------------------------------------------===#


def test_escaping_local_ref() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var local_o = arena.intern_binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    var param_o = arena.intern_param(OriginMutability.IMM, UInt32(2), UInt32(2), UInt32(0), UInt32(0))

    # 1. Returning ref to local -> E_ESCAPING_LOCAL_REF.
    var body = TypedBody(FileId(UInt32(0)), "esc.mojo", UInt32(0), "bad_esc")
    var int_ty = _intern_int_type(body)
    var ref_ty = _intern_ref_type(body, True, int_ty)
    var x_sym = body.ir.intern_str("x")
    var xa = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=local_o, name_sym=x_sym, span_start=UInt32(0), span_end=UInt32(9)),
        List[ValueId](),
        [int_ty],
    )
    var xv = body.ir.get_op_result(xa, 0)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, type_id=ref_ty, origin=local_o, span_start=UInt32(11), span_end=UInt32(19)),
        [xv],
    )
    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    assert_equal(len(diags), 1)
    assert_equal(diags[0].code, String("E_ESCAPING_LOCAL_REF"))
    assert_true("escaping reference to local variable 'x'" in diags[0].message)
    assert_equal(len(diags[0].notes), 1)

    # 2. Returning ref to param -> OK.
    var body_ok = TypedBody(FileId(UInt32(0)), "esc.mojo", UInt32(0), "ok_param")
    var int_ty2 = _intern_int_type(body_ok)
    var ref_ty2 = _intern_ref_type(body_ok, False, int_ty2)
    var p_sym = body_ok.ir.intern_str("p")
    _ = body_ok.record_binding(LocalBinding(p_sym, "p", int_ty2, "Int", DeclId(UInt32(2)), False, True))
    var pr = body_ok.emit_op(
        body_ok.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=ref_ty2, origin=param_o, name_sym=p_sym, span_start=UInt32(0), span_end=UInt32(1)),
        List[ValueId](),
        [ref_ty2],
    )
    _ = body_ok.emit_op(
        body_ok.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, type_id=ref_ty2, origin=param_o, span_start=UInt32(3), span_end=UInt32(11)),
        [body_ok.ir.get_op_result(pr, 0)],
    )
    var cfg_ok = build_semantic_cfg(body_ok)
    assert_equal(len(check_lifetimes_cfg(cfg_ok, body_ok, arena)), 0)

    # 3. Returning plain value copy of local Int -> OK.
    var body_val = TypedBody(FileId(UInt32(0)), "esc.mojo", UInt32(0), "ok_val")
    var int_ty3 = _intern_int_type(body_val)
    var y_sym = body_val.ir.intern_str("y")
    var ya = body_val.emit_op(
        body_val.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty3, name_sym=y_sym, span_start=UInt32(0), span_end=UInt32(9)),
        List[ValueId](),
        [int_ty3],
    )
    _ = body_val.emit_op(
        body_val.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, type_id=int_ty3, span_start=UInt32(11), span_end=UInt32(19)),
        [body_val.ir.get_op_result(ya, 0)],
    )
    var cfg_val = build_semantic_cfg(body_val)
    assert_equal(len(check_lifetimes_cfg(cfg_val, body_val, arena)), 0)


# ===-----------------------------------------------------------------------===#
# 5. `Indeterminate` suppression (no cascades; concrete errors still fire)
# ===-----------------------------------------------------------------------===#


def test_indeterminate_suppression() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var local_o = arena.intern_binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    var ghost_o = OriginRef.from_local(UInt32(999))  # missing -> origin_covers returns INDETERMINATE

    # 1. Access contract error suppressed when depends_on_indeterminate=True.
    var c_none = parse_accesses_contract("__accesses(none x)")
    assert_false(Bool(check_access_contract(c_none, "x", AccessKind.MUT, _span("i.mojo", 0, 1), True)))

    # 2. Exclusivity suppressed on indeterminate place.
    var ex = ExclusivityChecker(callee_name="f")
    assert_true(ex.check_place_access(Optional(UInt32(0)), "x", True, _span("i.mojo", 0, 1), "a", OriginRef.INVALID, True))
    assert_true(ex.check_place_access(Optional(UInt32(1)), "x", True, _span("i.mojo", 2, 3), "b", OriginRef.INVALID, False))
    assert_equal(len(ex.violations), 0)

    # 3. CFG: indeterminate escaping local ref suppressed; missing origin suppressed;
    #    concrete escaping ref in same body is STILL reported.
    var body = TypedBody(FileId(UInt32(0)), "i.mojo", UInt32(0), "indet_mix")
    var int_ty = _intern_int_type(body)
    var ref_ty = _intern_ref_type(body, True, int_ty)
    var sym_u = body.ir.intern_str("u")
    var sym_c = body.ir.intern_str("concrete_local")
    _ = body.record_binding(
        LocalBinding(sym_u, "u", int_ty, "Int", DeclId.INVALID, True, False, False, False, UInt32(0), UInt32(1), UInt32(0), True)
    )
    var ua = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=ERROR_TYPE_ID, origin=ghost_o, name_sym=sym_u, span_start=UInt32(0), span_end=UInt32(5)),
        List[ValueId](),
        [ERROR_TYPE_ID],
    )
    var uv = body.ir.get_op_result(ua, 0)
    var fn_mm = _add_fn_decl(body, "both_mut", [ArgConvention.MUT, ArgConvention.MUT])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_mm, name_sym=body.ir.intern_str("both_mut"), span_start=UInt32(6), span_end=UInt32(18)),
        [uv, uv],
    )
    var ca = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, origin=local_o, name_sym=sym_c, span_start=UInt32(20), span_end=UInt32(34)),
        List[ValueId](),
        [int_ty],
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, type_id=ref_ty, origin=local_o, span_start=UInt32(36), span_end=UInt32(52)),
        [body.ir.get_op_result(ca, 0)],
    )
    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena)
    assert_equal(len(diags), 1, "only concrete escaping local ref should be reported")
    assert_equal(diags[0].code, String("E_ESCAPING_LOCAL_REF"))


def _intern_simd_type(mut body: TypedBody) -> TypeId:
    var rec = CoreTypeRecord()
    rec.kind = CoreTypeKind.SIMD
    return body.ir.types.intern(rec)


def _intern_never_type(mut body: TypedBody) -> TypeId:
    var rec = CoreTypeRecord()
    rec.kind = CoreTypeKind.NEVER
    return body.ir.types.intern(rec)


def _add_typed_fn_decl(
    mut body: TypedBody,
    name: String,
    conventions: List[ArgConvention],
    arg_types: List[TypeId],
    arg_names: List[String],
    ret_type: TypeId = TypeId.INVALID,
) -> DeclId:
    var arg_start = UInt32(len(body.ir.args))
    for i in range(len(conventions)):
        var aname = body.ir.intern_str(arg_names[i])
        _ = body.ir.add_arg(
            ArgSpec(
                name=aname,
                type_id=arg_types[i],
                convention=conventions[i],
                flags=UInt8(0),
                reserved=UInt16(0),
                origin=OriginRef.INVALID,
                default_expr=ParamExprId.INVALID,
                index=UInt32(i),
            )
        )
    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = body.ir.intern_str(name)
    d.arg_start = arg_start
    d.arg_count = UInt32(len(conventions))
    d.return_type = ret_type
    return body.ir.add_decl(d)


def test_call_diag_lparen_span_and_imm_reg_simd() raises:
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var src = String("def f():\n    take_two(v, v)\n    mma(d_reg, a, b, d_reg)\n")
    var li = FileLineIndex(src)
    var body = TypedBody(FileId(UInt32(0)), "ex.mojo", UInt32(0), "f")
    var int_ty = _intern_int_type(body)
    var simd_ty = _intern_simd_type(body)
    var v_sym = body.ir.intern_str("v")
    var d_sym = body.ir.intern_str("d_reg")
    var a_sym = body.ir.intern_str("a")
    var b_sym = body.ir.intern_str("b")

    var va = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, name_sym=v_sym, span_start=UInt32(13), span_end=UInt32(14)),
        List[ValueId](),
        [int_ty],
    )
    var vv = body.ir.get_op_result(va, 0)
    # "    take_two(v, v)" starts at byte 9; "take_two" starts at 13, '(' at 21 (line 2, col 13).
    var fn_two = _add_fn_decl(body, "take_two", [ArgConvention.MUT, ArgConvention.MUT])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_two, name_sym=body.ir.intern_str("take_two"), span_start=UInt32(13), span_end=UInt32(27)),
        [vv, vv],
    )

    # mma(mut d: SIMD, a: SIMD, b: SIMD, c: SIMD) -> c is ImmReg, must NOT alias mut d.
    var da = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=simd_ty, name_sym=d_sym, span_start=UInt32(32), span_end=UInt32(37)),
        List[ValueId](),
        [simd_ty],
    )
    var aa = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=simd_ty, name_sym=a_sym, span_start=UInt32(39), span_end=UInt32(40)),
        List[ValueId](),
        [simd_ty],
    )
    var ba = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=simd_ty, name_sym=b_sym, span_start=UInt32(42), span_end=UInt32(43)),
        List[ValueId](),
        [simd_ty],
    )
    var dv = body.ir.get_op_result(da, 0)
    var av = body.ir.get_op_result(aa, 0)
    var bv = body.ir.get_op_result(ba, 0)
    var mma_convs = List[ArgConvention]()
    mma_convs.append(ArgConvention.MUT)
    mma_convs.append(ArgConvention.READ)
    mma_convs.append(ArgConvention.READ)
    mma_convs.append(ArgConvention.READ)
    var mma_tys = List[TypeId]()
    mma_tys.append(simd_ty)
    mma_tys.append(simd_ty)
    mma_tys.append(simd_ty)
    mma_tys.append(simd_ty)
    var mma_names = List[String]()
    mma_names.append(String("d"))
    mma_names.append(String("a"))
    mma_names.append(String("b"))
    mma_names.append(String("c"))
    var fn_mma = _add_typed_fn_decl(body, "mma", mma_convs, mma_tys, mma_names)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fn_mma, name_sym=body.ir.intern_str("mma"), span_start=UInt32(32), span_end=UInt32(55)),
        [dv, av, bv, dv],
    )

    var cfg = build_semantic_cfg(body)
    var diags = check_lifetimes_cfg(cfg, body, arena, line_index=Optional(li^))
    assert_equal(len(diags), 1, "expected only take_two conflict, not ImmReg SIMD mma")
    assert_equal(diags[0].code, String("E_EXCLUSIVITY_CONFLICT"))
    assert_equal(diags[0].span.line, UInt32(2))
    assert_equal(diags[0].span.col, UInt32(13), "exclusivity diag must point at '(' token")


def test_subscript_overlap_and_contract_root_rewrite() raises:
    # Subscript element vs container overlaps; distinct indices remain disjoint.
    var ex = ExclusivityChecker(callee_name="mutate_two")
    assert_true(ex.check_place_access(Optional(UInt32(0)), "tuple[0]", True, _span("t.mojo", 0, 8), "a"))
    assert_true(ex.check_place_access(Optional(UInt32(1)), "tuple[1]", True, _span("t.mojo", 10, 18), "b"))
    assert_equal(len(ex.violations), 0)

    ex.reset_for_call("mutate_two")
    assert_true(ex.check_place_access(Optional(UInt32(0)), "tuple", True, _span("t.mojo", 0, 5), "a"))
    assert_false(ex.check_place_access(Optional(UInt32(1)), "tuple[0]", True, _span("t.mojo", 7, 15), "b"))
    assert_equal(len(ex.violations), 1)

    # Contract root rewriting: read_first_field(fields, fields.a) conflicts on fields.a,
    # whereas read_first_field(fields, fields.b) is disjoint.
    var contract = parse_accesses_contract("__accesses(imm value.a)")
    var ex_ok = ExclusivityChecker(callee_name="read_first_field")
    assert_true(ex_ok.check_contract_filtered_arg(contract, UInt32(0), "fields", AccessKind.MUT, _span("t.mojo", 0, 6), "value"))
    assert_true(ex_ok.check_contract_filtered_arg(contract, UInt32(1), "fields.b", AccessKind.MUT, _span("t.mojo", 8, 16), "other"))
    assert_equal(len(ex_ok.violations), 0)

    var ex_bad = ExclusivityChecker(callee_name="read_first_field")
    assert_true(ex_bad.check_contract_filtered_arg(contract, UInt32(0), "fields", AccessKind.MUT, _span("t.mojo", 0, 6), "value"))
    assert_false(ex_bad.check_contract_filtered_arg(contract, UInt32(1), "fields.a", AccessKind.MUT, _span("t.mojo", 8, 16), "other"))
    assert_equal(len(ex_bad.violations), 1)

    # Interior invalidation rewrites formal root (`x.first` -> `lists.first`).
    var base = _make_base_table()
    var arena = BodyOriginArena(base)
    var o1 = arena.intern_binding(OriginMutability.MUT, UInt32(20), UInt32(0))
    var i1 = create_interior_origin(arena.table, o1, SymId(UInt32(21)), UInt32(0), OriginMutability.MUT)
    var o2 = arena.intern_binding(OriginMutability.MUT, UInt32(22), UInt32(1))
    var i2 = create_interior_origin(arena.table, o2, SymId(UInt32(23)), UInt32(0), OriginMutability.MUT)
    var tracker = InteriorOriginTracker()
    tracker.bind_ref("r1", tracker.register_interior(i1, o1, 'lists.first["element"]', "lists.first"))
    tracker.bind_ref("r2", tracker.register_interior(i2, o2, 'lists.second["element"]', "lists.second"))
    var mut_x_first = parse_accesses_contract("__accesses(mut x.first)")
    tracker.invalidate_for_call_arg(mut_x_first, "lists", True, OpId(UInt32(1)), _span("t.mojo", 1, 10), "x")
    assert_true(tracker.is_binding_invalidated("r1"))
    assert_true(tracker.is_binding_valid("r2"))


def test_diverging_calls_and_partial_move_dtor() raises:
    # 1. abort() terminates the err branch so post-if take does not double-deinit.
    var body = TypedBody(FileId(UInt32(0)), "view.mojo", UInt32(0), "get")
    var int_ty = _intern_int_type(body)
    var never_ty = _intern_never_type(body)
    var res_sym = body.ir.intern_str("res")
    var abort_sym = body.ir.intern_str("abort")
    var tok_sym = body.ir.intern_str("tok")
    _ = body.record_binding(LocalBinding(res_sym, "res", int_ty, "Result", is_mut=True))
    _ = body.record_binding(LocalBinding(tok_sym, "tok", int_ty, "Token", is_mut=True))

    var metas = List[VarLifeMeta]()
    metas.append(VarLifeMeta(name=String("res"), type_name=String("Result"), destroy_mode=DestroyMode.EXPLICIT))
    metas.append(VarLifeMeta(name=String("tok"), type_name=String("Token"), destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE))

    var then_reg = body.ir.new_region()
    var then_blk = body.ir.new_block(then_reg)
    var else_reg = body.ir.new_region()
    _ = body.ir.new_block(else_reg)
    var regs = List[RegionId]()
    regs.append(then_reg)
    regs.append(else_reg)

    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, name_sym=res_sym, span_start=UInt32(0), span_end=UInt32(10), flags=LIFE_FLAG_HAS_INIT),
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=int_ty, name_sym=tok_sym, span_start=UInt32(11), span_end=UInt32(20), flags=LIFE_FLAG_HAS_INIT),
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF, span_start=UInt32(21), span_end=UInt32(40)),
        List[ValueId](),
        List[TypeId](),
        regs,
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=int_ty, name_sym=res_sym, span_start=UInt32(41), span_end=UInt32(45), flags=LIFE_FLAG_CONSUME),
    )
    # In then-branch: consume res, then call abort() (Never-returning).
    _ = body.emit_op(
        then_blk,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=int_ty, name_sym=res_sym, span_start=UInt32(25), span_end=UInt32(29), flags=LIFE_FLAG_CONSUME),
    )
    _ = body.emit_op(
        then_blk,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=never_ty, name_sym=abort_sym, span_start=UInt32(30), span_end=UInt32(37)),
    )
    var cfg = build_semantic_cfg(body)
    var saw_unreachable = False
    for bi in range(cfg.block_count()):
        if cfg.blocks[bi].terminator.kind == CfgTerminatorKind.UNREACHABLE:
            saw_unreachable = True
    assert_true(saw_unreachable, "abort() must emit UNREACHABLE CFG terminator")

    var ires = check_init_deinit_and_asap(cfg, body, metas)
    for di in range(len(ires.diagnostics)):
        assert_false(ires.diagnostics[di].code == "E_DOUBLE_DEINIT", "aborted branch must not cause E_DOUBLE_DEINIT")
        assert_false(ires.diagnostics[di].code == "E_USE_AFTER_MOVE", "aborted branch must not cause E_USE_AFTER_MOVE")

    # 2. Partial move out of whole-destructible struct emits E_PARTIAL_MOVE_DTOR.
    var pbody = TypedBody(FileId(UInt32(0)), "pm.mojo", UInt32(0), "main")
    var str_ty = _intern_int_type(pbody)
    var p_sym = pbody.ir.intern_str("p")
    var pa_sym = pbody.ir.intern_str("p.a")
    var p_fields = List[FieldLifeMeta]()
    p_fields.append(FieldLifeMeta(String("a"), DestroyMode.EXPLICIT))
    p_fields.append(FieldLifeMeta(String("b"), DestroyMode.EXPLICIT))
    var p_metas = List[VarLifeMeta]()
    p_metas.append(
        VarLifeMeta(
            name=String("p"),
            type_name=String("PairStr"),
            destroy_mode=DestroyMode.EXPLICIT,
            fields=p_fields,
            decl_span=_span("pm.mojo", 10, 20, 11, 20),
        )
    )
    _ = pbody.emit_op(
        pbody.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=str_ty, name_sym=p_sym, span_start=UInt32(0), span_end=UInt32(10), flags=LIFE_FLAG_HAS_INIT),
    )
    _ = pbody.emit_op(
        pbody.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=str_ty, name_sym=pa_sym, span_start=UInt32(12), span_end=UInt32(16), flags=LIFE_FLAG_CONSUME),
    )
    var pcfg = build_semantic_cfg(pbody)
    var pres = check_init_deinit_and_asap(pcfg, pbody, p_metas)
    assert_equal(len(pres.diagnostics), 1)
    assert_equal(pres.diagnostics[0].code, String("E_PARTIAL_MOVE_DTOR"))
    assert_equal(
        pres.diagnostics[0].message,
        String("field 'p.a' destroyed out of the middle of a value, preventing the overall value from being destroyed"),
    )


def test_match_union_and_unreachable_messages() raises:
    var sp = _span("match_union.mojo", 0, 10, 10, 5)
    var variants = List[UnionVariantSpec]()
    variants.append(UnionVariantSpec(String("eof"), 0))
    variants.append(UnionVariantSpec(String("word"), 1))
    variants.append(UnionVariantSpec(String("span"), 2))
    var tok_space = PatternSpace.union_space(String("Tok"), variants)

    # Qualified ctor Tok.span(a, _) and bare binding .word(w) cover all variants.
    var full_cases = List[MatchCaseInput]()
    full_cases.append(MatchCaseInput.from_text(String(".eof()")))
    full_cases.append(MatchCaseInput.from_text(String(".word(w)")))
    full_cases.append(MatchCaseInput.from_text(String(".span(0, b)")))
    full_cases.append(MatchCaseInput.from_text(String("Tok.span(a, _)")))
    var full_res = check_match_exhaustiveness(tok_space, full_cases, match_span=sp)
    assert_true(full_res.is_exhaustive)
    assert_equal(len(full_res.diagnostics), 0)

    # Duplicate ctor before full coverage emits specific message.
    var dup_cases = List[MatchCaseInput]()
    dup_cases.append(MatchCaseInput.from_text(String(".eof()")))
    dup_cases.append(MatchCaseInput.from_text(String(".eof()")))
    var dup_res = check_match_exhaustiveness(tok_space, dup_cases, match_span=sp)
    assert_equal(len(dup_res.unreachable_arm_indices), 1)
    assert_equal(
        dup_res.diagnostics[0].message,
        String("case is unreachable; 'eof' is already covered by a previous case"),
    )

    # Product witness omits leading dots and parens (matches ExprPatterns.cpp:2579-2591).
    var pair_elems = List[PatternSpace]()
    pair_elems.append(tok_space.copy())
    pair_elems.append(tok_space.copy())
    var pair_cases = List[MatchCaseInput]()
    pair_cases.append(MatchCaseInput.from_text(String(".eof(), .eof()")))
    var pair_res = check_match_exhaustiveness(
        PatternSpace.tuple_space(pair_elems), pair_cases, match_span=sp
    )
    assert_false(pair_res.is_exhaustive)
    assert_equal(
        pair_res.diagnostics[0].message,
        String(
            "'match' is not exhaustive; missing cases for 'eof, word', 'eof, span',"
            " 'word, eof', 'word, word', 'word, span', 'span, eof', 'span, word',"
            " and 'span, span'"
        ),
    )

    # Duplicate literal emits specific message.
    var lit_cases = List[MatchCaseInput]()
    lit_cases.append(MatchCaseInput.from_text(String("0")))
    lit_cases.append(MatchCaseInput.from_text(String("0")))
    var lit_res = check_match_exhaustiveness(
        PatternSpace.int_space(), lit_cases, match_span=sp
    )
    assert_equal(
        lit_res.diagnostics[0].message,
        String("case is unreachable; '0' is already covered by a previous case"),
    )


def main() raises:
    var filter = String("")
    var args = argv()
    if len(args) > 1:
        filter = String(args[1])
    var runner = TestRunner("life_check", filter)
    runner.run("disjoint_field_mut_borrows_ok", test_disjoint_field_mut_borrows_ok)
    runner.run("overlapping_mut_mut_and_mut_read_error", test_overlapping_mut_mut_and_mut_read_error)
    runner.run("dual_imm_reads_ok", test_dual_imm_reads_ok)
    runner.run("interior_origin_valid_and_invalidated", test_interior_origin_valid_and_invalidated)
    runner.run("interior_diamond_join_invalidation", test_interior_diamond_join_invalidation)
    runner.run("access_contract_violations", test_access_contract_violations)
    runner.run("escaping_local_ref", test_escaping_local_ref)
    runner.run("indeterminate_suppression", test_indeterminate_suppression)
    runner.run("call_diag_lparen_span_and_imm_reg_simd", test_call_diag_lparen_span_and_imm_reg_simd)
    runner.run("subscript_overlap_and_contract_root_rewrite", test_subscript_overlap_and_contract_root_rewrite)
    runner.run("diverging_calls_and_partial_move_dtor", test_diverging_calls_and_partial_move_dtor)
    runner.run("match_union_and_unreachable_messages", test_match_union_and_unreachable_messages)
    runner.finish()
