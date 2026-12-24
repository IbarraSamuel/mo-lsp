"""Unit tests for `mo_v4.lifetimes.cfg` and `mo_v4.lifetimes.origins`."""

from std.collections import List, Optional
from std.sys import argv

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import DeclId, SymId, TypeId
from mo_v4.core_ir import (
    CoreOp,
    CoreOpKind,
    OriginKind,
    OriginMutability,
    OriginRecord,
    OriginRef,
    OriginTable,
    RegionId,
    ValueId,
)
from mo_v4.lifetimes.cfg import (
    CfgBlockId,
    CfgEdgeKind,
    CfgTerminator,
    CfgTerminatorKind,
    SemanticCFG,
    build_semantic_cfg,
    build_semantic_cfg_for_region,
)
from mo_v4.lifetimes.origins import (
    BodyOriginArena,
    OriginSet,
    PlacePath,
    create_interior_origin,
    origin_covers,
    union_origins,
)
from mo_v4.sema_expr import TypedBody


def _make_body(name: String = "f") -> TypedBody:
    return TypedBody(
        file_path=String("test.mojo"),
        body_name=name,
        fn_decl_id=DeclId(UInt32(1)),
    )


def test_cfg_linear() raises:
    var body = _make_body("linear")
    var op0 = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, span_start=UInt32(10), span_end=UInt32(18)),
    )
    var op1 = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_STORE, span_start=UInt32(20), span_end=UInt32(28)),
    )
    var op2 = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, span_start=UInt32(30), span_end=UInt32(38)),
    )

    var cfg = build_semantic_cfg(body)
    assert_equal(cfg.block_count(), 2)  # entry + empty dead block after return
    assert_true(cfg.is_reachable(cfg.entry))
    assert_false(cfg.is_dead(cfg.entry))
    assert_equal(cfg.blocks[cfg.entry.index()].op_count(), 3)
    assert_equal(cfg.blocks[cfg.entry.index()].terminator.kind, CfgTerminatorKind.RETURN)
    assert_true(cfg.blocks[cfg.entry.index()].is_exit)
    assert_equal(cfg.find_block_for_op(op0), cfg.entry)
    assert_equal(cfg.find_block_for_op(op1), cfg.entry)
    assert_equal(cfg.find_block_for_op(op2), cfg.entry)
    assert_equal(len(cfg.dead_code_sites), 0)
    assert_false(cfg.has_back_edge)
    assert_equal(len(cfg.loop_headers), 0)
    assert_true(cfg.dominates(cfg.entry, cfg.entry))
    assert_false(cfg.strictly_dominates(cfg.entry, cfg.entry))


def test_cfg_diamond_dominators() raises:
    var body = _make_body("diamond")
    var then_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var then_blk = body.ir.new_block(then_reg)
    var else_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var else_blk = body.ir.new_block(else_reg)

    var then_op = body.emit_op(
        then_blk,
        CoreOp.make(CoreOpKind.LIT_CALL, span_start=UInt32(20), span_end=UInt32(25)),
    )
    var else_op = body.emit_op(
        else_blk,
        CoreOp.make(CoreOpKind.LIT_CALL, span_start=UInt32(30), span_end=UInt32(35)),
    )

    var regs = List[RegionId]()
    regs.append(then_reg)
    regs.append(else_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF, span_start=UInt32(10), span_end=UInt32(40)),
        List[ValueId](),
        List[TypeId](),
        regs,
    )
    var join_op = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, span_start=UInt32(45), span_end=UInt32(55)),
    )

    var cfg = build_semantic_cfg(body)
    var entry = cfg.entry
    var then_bb = cfg.find_block_for_op(then_op)
    var else_bb = cfg.find_block_for_op(else_op)
    var join_bb = cfg.find_block_for_op(join_op)

    assert_true(then_bb.is_valid())
    assert_true(else_bb.is_valid())
    assert_true(join_bb.is_valid())
    assert_true(cfg.is_reachable(then_bb))
    assert_true(cfg.is_reachable(else_bb))
    assert_true(cfg.is_reachable(join_bb))

    # Edges and pred/succ lists.
    assert_equal(len(cfg.successors(entry)), 2)
    assert_equal(len(cfg.predecessors(join_bb)), 2)

    # Dominators: entry dominates all; neither arm dominates join_bb.
    assert_true(cfg.dominates(entry, then_bb))
    assert_true(cfg.dominates(entry, else_bb))
    assert_true(cfg.dominates(entry, join_bb))
    assert_false(cfg.dominates(then_bb, else_bb))
    assert_false(cfg.dominates(else_bb, then_bb))
    assert_false(cfg.dominates(then_bb, join_bb))
    assert_false(cfg.dominates(else_bb, join_bb))
    assert_equal(cfg.immediate_dominator(then_bb), entry)
    assert_equal(cfg.immediate_dominator(else_bb), entry)
    assert_equal(cfg.immediate_dominator(join_bb), entry)
    assert_equal(cfg.common_dominator(then_bb, else_bb), entry)

    # Post-dominators: join_bb post-dominates entry, then_bb, and else_bb.
    assert_true(cfg.post_dominates(join_bb, entry))
    assert_true(cfg.post_dominates(join_bb, then_bb))
    assert_true(cfg.post_dominates(join_bb, else_bb))
    assert_false(cfg.has_back_edge)


def test_cfg_loop_header_and_break_continue() raises:
    var body = _make_body("loop_fn")
    var loop_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var loop_blk = body.ir.new_block(loop_reg)
    var brk_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var brk_blk = body.ir.new_block(brk_reg)
    var cont_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var cont_blk = body.ir.new_block(cont_reg)

    var brk_op = body.emit_op(
        brk_blk,
        CoreOp.make(CoreOpKind.HLCF_BREAK, span_start=UInt32(20), span_end=UInt32(25)),
    )
    var dead_after_brk = body.emit_op(
        brk_blk,
        CoreOp.make(CoreOpKind.LIT_CALL, span_start=UInt32(26), span_end=UInt32(30)),
    )
    var cont_op = body.emit_op(
        cont_blk,
        CoreOp.make(CoreOpKind.HLCF_CONTINUE, span_start=UInt32(35), span_end=UInt32(43)),
    )

    var if_regs = List[RegionId]()
    if_regs.append(brk_reg)
    if_regs.append(cont_reg)
    _ = body.emit_op(
        loop_blk,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF, span_start=UInt32(15), span_end=UInt32(45)),
        List[ValueId](),
        List[TypeId](),
        if_regs,
    )

    var loop_regs = List[RegionId]()
    loop_regs.append(loop_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_WHILE, span_start=UInt32(10), span_end=UInt32(50)),
        List[ValueId](),
        List[TypeId](),
        loop_regs,
    )
    var after_op = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, span_start=UInt32(55), span_end=UInt32(65)),
    )

    var cfg = build_semantic_cfg(body)
    var after_bb = cfg.find_block_for_op(after_op)
    var brk_bb = cfg.find_block_for_op(brk_op)
    var cont_bb = cfg.find_block_for_op(cont_op)
    var dead_bb = cfg.find_block_for_op(dead_after_brk)

    assert_true(cfg.has_back_edge)
    assert_equal(len(cfg.loop_headers), 1)
    var header = cfg.loop_headers[0]
    assert_true(cfg.is_loop_header(header))
    assert_true(cfg.dominates(cfg.entry, header))
    assert_true(cfg.dominates(header, brk_bb))
    assert_true(cfg.dominates(header, cont_bb))
    assert_equal(cfg.blocks[brk_bb.index()].terminator.kind, CfgTerminatorKind.BREAK)
    assert_equal(cfg.blocks[brk_bb.index()].terminator.true_target, after_bb)
    assert_equal(cfg.blocks[cont_bb.index()].terminator.kind, CfgTerminatorKind.CONTINUE)
    assert_equal(cfg.blocks[cont_bb.index()].terminator.true_target, header)
    assert_true(cfg.is_dead(dead_bb))
    assert_false(cfg.is_reachable(dead_bb))
    assert_equal(len(cfg.dead_code_sites), 1)
    assert_equal(cfg.dead_code_sites[0].reason, "break statement")
    assert_false(cfg.loops[0].is_infinite)


def test_cfg_unreachable_blocks_and_nested_fn() raises:
    var body = _make_body("dead_and_nested")
    # Allocate sibling block on body.region_id before creating nested regions so
    # CoreModule.region_blocks stays contiguous for `body.region_id`.
    var dead_core_blk = body.ir.new_block(body.region_id)
    var nested_reg = body.ir.new_region(parent_decl=DeclId(UInt32(99)))
    var nested_blk = body.ir.new_block(nested_reg)
    var nested_op = body.emit_op(
        nested_blk,
        CoreOp.make(CoreOpKind.LIT_RETURN, span_start=UInt32(10), span_end=UInt32(20)),
    )
    var nregs = List[RegionId]()
    nregs.append(nested_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_FN, span_start=UInt32(0), span_end=UInt32(25)),
        List[ValueId](),
        List[TypeId](),
        nregs,
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN, span_start=UInt32(30), span_end=UInt32(38)),
    )
    var dead_op = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, span_start=UInt32(40), span_end=UInt32(50)),
    )

    var orphan_op = body.emit_op(
        dead_core_blk,
        CoreOp.make(CoreOpKind.LIT_CALL, span_start=UInt32(60), span_end=UInt32(70)),
    )

    var cfg = build_semantic_cfg(body)
    # Nested fn region is NOT inlined into enclosing CFG.
    assert_false(cfg.find_block_for_op(nested_op).is_valid())
    var dead_bb = cfg.find_block_for_op(dead_op)
    var orphan_bb = cfg.find_block_for_op(orphan_op)
    assert_true(cfg.is_dead(dead_bb))
    assert_false(cfg.is_reachable(dead_bb))
    assert_true(cfg.is_dead(orphan_bb))
    assert_false(cfg.is_reachable(orphan_bb))
    assert_equal(len(cfg.unreachable_blocks()), 2)
    assert_equal(len(cfg.dead_code_sites), 2)
    assert_equal(cfg.dead_code_sites[0].reason, "return statement")
    assert_false(cfg.dead_code_sites[0].is_comptime_dead)

    # Dedicated CFG for nested function region works independently.
    var nested_cfg = build_semantic_cfg_for_region(body, nested_reg)
    assert_true(nested_cfg.find_block_for_op(nested_op).is_valid())


def test_cfg_diamond_both_return_dead_join() raises:
    var body = _make_body("both_return")
    var then_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var then_blk = body.ir.new_block(then_reg)
    var else_reg = body.ir.new_region(parent_decl=body.fn_decl_id)
    var else_blk = body.ir.new_block(else_reg)
    _ = body.emit_op(then_blk, CoreOp.make(CoreOpKind.LIT_RETURN))
    _ = body.emit_op(else_blk, CoreOp.make(CoreOpKind.LIT_RETURN))

    var regs = List[RegionId]()
    regs.append(then_reg)
    regs.append(else_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF),
        List[ValueId](),
        List[TypeId](),
        regs,
    )
    var after_op = body.emit_op(body.entry_block, CoreOp.make(CoreOpKind.LIT_CALL))

    var cfg = build_semantic_cfg(body)
    var after_bb = cfg.find_block_for_op(after_op)
    assert_true(cfg.is_dead(after_bb))
    assert_false(cfg.is_reachable(after_bb))
    assert_equal(len(cfg.dead_code_sites), 1)


def test_body_origin_arena_two_tier_no_base_mutation() raises:
    var base = OriginTable()
    var base_param_a = base.intern_base(
        OriginRecord.param(OriginMutability.MUT, UInt32(1), UInt32(10), UInt32(0))
    )
    var base_param_b = base.intern_base(
        OriginRecord.param(OriginMutability.IMM, UInt32(1), UInt32(11), UInt32(1))
    )
    var base_any = base.intern_base(OriginRecord.any_origin(OriginMutability.MUT))
    var base_static = base.intern_base(OriginRecord.static_origin(OriginMutability.IMM))
    var base_empty = base.intern_base(OriginRecord.empty(OriginMutability.IMM))
    base.freeze_base()

    var base_count_before = base.base_len()
    var base_local_before = base.local_len()

    var arena = BodyOriginArena(base)
    assert_equal(arena.base_len(), base_count_before)
    assert_equal(arena.local_len(), 0)
    assert_true(base_param_a.is_base())

    var local_x = arena.binding_origin_for(SymId(UInt32(100)), UInt32(0), True)
    var local_y = arena.binding_origin_for(SymId(UInt32(101)), UInt32(1), False)
    var field_a = SymId(UInt32(200))
    var field_b = SymId(UInt32(201))
    var int_x_a = create_interior_origin(arena.table, local_x, field_a, UInt32(0))
    var int_x_b = create_interior_origin(arena.table, local_x, field_b, UInt32(1))
    var u_ab = union_origins(arena.table, base_param_a, base_param_b)
    var u_xy = union_origins(arena.table, local_x, local_y)

    assert_true(local_x.is_local())
    assert_true(int_x_a.is_local())
    assert_true(u_ab.is_local())
    assert_true(arena.local_len() > 0)

    # Zero mutation of the shared base table!
    assert_equal(base.base_len(), base_count_before)
    assert_equal(base.local_len(), base_local_before)
    assert_equal(arena.base_len(), base_count_before)

    # Meet mutability: mut ∧ imm = imm.
    assert_true(arena.is_mutable(base_param_a))
    assert_false(arena.is_mutable(u_ab))
    assert_true(arena.is_mutable(int_x_a))  # inherited from local_x (MUT)

    # Subsumption (`origin_covers`).
    assert_true(origin_covers(arena.table, base_any, local_x).value.value())
    assert_true(origin_covers(arena.table, base_any, u_xy).value.value())
    assert_true(origin_covers(arena.table, local_x, base_empty).value.value())
    assert_false(origin_covers(arena.table, base_empty, local_x).value.value())
    assert_true(origin_covers(arena.table, local_x, int_x_a).value.value())
    assert_false(origin_covers(arena.table, int_x_a, local_x).value.value())
    assert_false(origin_covers(arena.table, int_x_a, int_x_b).value.value())
    assert_true(origin_covers(arena.table, int_x_a, int_x_a).value.value())
    assert_true(origin_covers(arena.table, u_ab, base_param_a).value.value())
    assert_true(origin_covers(arena.table, u_ab, base_param_b).value.value())
    assert_false(origin_covers(arena.table, base_param_a, u_ab).value.value())
    assert_false(origin_covers(arena.table, base_param_a, local_x).value.value())
    assert_false(origin_covers(arena.table, base_static, local_x).value.value())
    assert_true(origin_covers(arena.table, u_xy, int_x_a).value.value())

    # Indeterminate on invalid ref (never guess).
    assert_true(origin_covers(arena.table, OriginRef.INVALID, local_x).is_indeterminate())
    assert_true(origin_covers(arena.table, local_x, OriginRef.INVALID).is_indeterminate())

    # Resetting local arena does not touch base view.
    arena.reset_local()
    assert_equal(arena.local_len(), 0)
    assert_equal(arena.base_len(), base_count_before)
    assert_true(arena.get(base_param_a) is not None)


def test_place_path_and_origin_set() raises:
    var p_x = PlacePath.root(DeclId(UInt32(1)), SymId(UInt32(10)))
    var p_x_a = p_x.push_field(SymId(UInt32(20)), UInt32(0))
    var p_x_b = p_x.push_field(SymId(UInt32(21)), UInt32(1))
    var p_x_a_0 = p_x_a.push_element(UInt32(0))
    var p_x_a_1 = p_x_a.push_element(UInt32(1))
    var p_x_a_any = p_x_a.push_unknown_element()
    var p_sym = PlacePath.symbolic()

    assert_true(p_x.overlaps(p_x_a))
    assert_true(p_x.is_prefix_of(p_x_a_0))
    assert_false(p_x_a.overlaps(p_x_b))
    assert_false(p_x_a_0.overlaps(p_x_a_1))
    assert_true(p_x_a_0.overlaps(p_x_a_any))
    assert_true(p_x_a.overlaps_result(p_x_b).is_known())
    assert_false(p_x_a.overlaps_result(p_x_b).value.value())
    assert_true(p_x_a.overlaps_result(p_sym).is_indeterminate())

    var arena = BodyOriginArena()
    var r_x = arena.binding_origin_for(SymId(UInt32(10)), UInt32(0), True)
    var r_y = arena.binding_origin_for(SymId(UInt32(11)), UInt32(1), True)
    var r_x_a = arena.origin_for_place(p_x_a, r_x, True)
    var r_x_b = arena.origin_for_place(p_x_b, r_x, True)
    assert_true(arena.is_derived_from(r_x_a, r_x))
    assert_false(arena.is_derived_from(r_x_a, r_y))
    assert_equal(arena.root_origin(r_x_a), r_x)

    var s1 = OriginSet()
    _ = s1.add(r_x_a)
    _ = s1.add(r_x_a)
    assert_equal(s1.count(), 1)
    assert_true(s1.contains(r_x_a))

    var s2 = OriginSet.singleton(r_x_b)
    assert_false(s1.overlaps(arena.table, s2).value.value())
    var s3 = OriginSet.singleton(r_x)
    assert_true(s1.overlaps(arena.table, s3).value.value())
    assert_true(s3.covers_ref(arena.table, r_x_a).value.value())


def main() raises:
    var filter = String("")
    var args = argv()
    if len(args) > 1:
        filter = String(args[1])
    var runner = TestRunner("life_cfg", filter)
    runner.run("cfg_linear", test_cfg_linear)
    runner.run("cfg_diamond_dominators", test_cfg_diamond_dominators)
    runner.run("cfg_loop_header_and_break_continue", test_cfg_loop_header_and_break_continue)
    runner.run("cfg_unreachable_blocks_and_nested_fn", test_cfg_unreachable_blocks_and_nested_fn)
    runner.run("cfg_diamond_both_return_dead_join", test_cfg_diamond_both_return_dead_join)
    runner.run("body_origin_arena_two_tier_no_base_mutation", test_body_origin_arena_two_tier_no_base_mutation)
    runner.run("place_path_and_origin_set", test_place_path_and_origin_set)
    runner.finish()
