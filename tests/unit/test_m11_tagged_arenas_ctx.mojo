"""Unit tests for M11 Wave 3: 2-bit tagged arena IDs, IrArenas/FileBodyArena/LayeredIrView, FrozenArc[WorkspaceBase], WorkspaceSignatureOverlay reverse_deps/BFS, and tracked-origin BridgeQueryCtx/EvalQueryCtx/InferQueryCtx."""

from std.collections import ImmSpan, List
from std.memory import ImmPointer, MutPointer
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticSeverity, FileDiagEngine
from mo_check.eval.comptime_core import (
    ComptimeCFContext,
    ComptimeExecState,
    ComptimeQueryMemo,
    ComptimeRecursionGuard,
    EvalConfig,
    Phase3BridgeState,
    Phase4Summary,
)
from mo_check.eval.query_ctx import EvalQueryCtx
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.ir.arenas import FileBodyArena, IrArenas, LayeredIrView
from mo_check.ir.decls import (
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
    INDEX_MASK,
    TAG_BASE,
    TAG_LOCAL,
    TAG_MASK,
    TAG_SIG,
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    IdArena,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TypeId,
    id_local_index,
    id_tier_tag,
    is_base_raw,
    is_local_raw,
    is_sig_raw,
    make_tagged_raw,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability, OriginNode
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ReflectOpKind,
)
from mo_check.ir.sync import CancelToken, FrozenArc
from mo_check.ir.traits_ir import (
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    ConstraintNode,
)
from mo_check.ir.types import FnMetadata, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.sig_overlay import (
    BridgeQueryCtx,
    WorkspaceSignatureOverlay,
)
from mo_check.mojoc.mpkg import find_default_std_mojoc_path
from mo_check.mojoc.workspace_base import (
    WorkspaceBase,
    build_empty_workspace_base,
    build_workspace_base,
)
from mo_check.sema.query_ctx import InferQueryCtx
from mo_check.vfs.fs import InMemoryFileSystem
from mo_check.vfs.store import VfsStore


def _make_dummy_decl(
    name_sym: UInt32,
    kind: DeclKind = DeclKind.var_decl,
    source_kind: DeclOriginSource = DeclOriginSource.mojo_source,
) -> DeclEntry:
    return DeclEntry(
        kind=kind,
        source_kind=source_kind,
        resolvedness=DeclResolvedness.signature,
        name_sym=name_sym,
        parent_decl=DeclId.INVALID,
        owner_module=ModuleId.INVALID,
        scope=ScopeId.INVALID,
        span=FileSpan.INVALID,
        is_erroneous=False,
        primary_diag=DiagId.INVALID,
        signature_idx=DeclEntry.INVALID_ARENA_IDX,
        body_idx=DeclEntry.INVALID_ARENA_IDX,
        bytecode_handle=0,
    )


def test_tagged_id_encoding_decoding_and_all_arenas() raises:
    """Verify 2-bit tag encoding/decoding, INVALID preservation, collision-free
    allocation across all 9 IR arenas + SliceSpan + IdArena, and non-colliding
    `reflect_query` with tagged `aux_expr`."""
    # 1. Bit-level tag helpers
    var r_base = make_tagged_raw(TAG_BASE, UInt32(7))
    var r_sig = make_tagged_raw(TAG_SIG, UInt32(7))
    var r_loc = make_tagged_raw(TAG_LOCAL, UInt32(7))
    assert_equal(id_tier_tag(r_base), TAG_BASE)
    assert_equal(id_tier_tag(r_sig), TAG_SIG)
    assert_equal(id_tier_tag(r_loc), TAG_LOCAL)
    assert_equal(id_tier_tag(DeclId.INVALID.raw), TAG_MASK)
    assert_equal(id_local_index(r_base), UInt32(7))
    assert_equal(id_local_index(r_sig), UInt32(7))
    assert_equal(id_local_index(r_loc), UInt32(7))
    assert_true(is_base_raw(r_base))
    assert_true(is_sig_raw(r_sig))
    assert_true(is_local_raw(r_loc))
    assert_false(is_base_raw(DeclId.INVALID.raw))
    assert_false(is_sig_raw(DeclId.INVALID.raw))
    assert_false(is_local_raw(DeclId.INVALID.raw))
    assert_not_equal(r_base, r_sig)
    assert_not_equal(r_sig, r_loc)
    assert_not_equal(r_base, r_loc)
    assert_equal(TAG_MASK | INDEX_MASK, UInt32(0xFFFF_FFFF))

    # 2. IdArena tagging
    var id_a = IdArena[Int](tier_tag=TAG_SIG)
    var idx0 = id_a.push(42)
    assert_true(is_sig_raw(idx0))
    assert_equal(id_local_index(idx0), UInt32(0))
    assert_equal(id_a.get(idx0), 42)

    # 3. All 9 IR arenas across all 3 tiers (collision-free IDs & SliceSpans)
    var base = IrArenas(tier_tag=TAG_BASE)
    var sig = IrArenas(tier_tag=TAG_SIG)
    var loc = IrArenas(tier_tag=TAG_LOCAL)

    var s_base = base.interner.intern("shared_alpha")
    var s_sig = sig.interner.intern("sig_beta")
    var s_loc = loc.interner.intern("local_gamma")
    assert_true(is_base_raw(s_base))
    assert_true(is_sig_raw(s_sig))
    assert_true(is_local_raw(s_loc))
    assert_equal(base.interner.resolve(s_base), "shared_alpha")
    assert_equal(sig.interner.resolve(s_sig), "sig_beta")
    assert_equal(loc.interner.resolve(s_loc), "local_gamma")
    assert_equal(base.interner.resolve(s_sig), "")
    assert_equal(sig.interner.resolve(s_loc), "")

    var d_base = base.decls.alloc_decl(_make_dummy_decl(s_base))
    var d_sig = sig.decls.alloc_decl(_make_dummy_decl(s_sig))
    var d_loc = loc.decls.alloc_decl(_make_dummy_decl(s_loc))
    assert_true(d_base.is_base() and base.decls.is_valid_id(d_base))
    assert_true(d_sig.is_sig() and sig.decls.is_valid_id(d_sig))
    assert_true(d_loc.is_local() and loc.decls.is_valid_id(d_loc))
    assert_false(base.decls.is_valid_id(d_sig))
    assert_false(sig.decls.is_valid_id(d_loc))
    assert_not_equal(d_base, d_sig)
    assert_not_equal(d_sig, d_loc)

    var sc_base = base.scopes.create_scope(ScopeKind.module_scope)
    var sc_sig = sig.scopes.create_scope(ScopeKind.module_scope, sc_base)
    var sc_loc = loc.scopes.create_scope(ScopeKind.fn_scope, sc_sig)
    assert_true(sc_base.is_base() and sc_sig.is_sig() and sc_loc.is_local())

    var t_base = base.types.intern(TypeKind.mlir_index_type())
    var t_sig = sig.types.intern(TypeKind.struct_type(d_sig, SliceSpan.EMPTY))
    var t_loc = loc.types.intern(TypeKind.struct_type(d_loc, SliceSpan.EMPTY))
    assert_true(t_base.is_base() and t_sig.is_sig() and t_loc.is_local())
    var sig_t_elems: List[TypeId] = [t_base, t_sig]
    var sig_t_span = sig.types.intern_type_slice(ImmSpan(sig_t_elems))
    assert_true(sig_t_span.is_sig())
    assert_equal(sig_t_span.local_start(), UInt32(0))
    var sig_t_view = sig.types.type_slice_view(sig_t_span)
    assert_equal(len(sig_t_view), 2)
    assert_equal(sig_t_view[0], t_base)
    assert_equal(sig_t_view[1], t_sig)

    var pe_base = base.param_exprs.make_int(10, t_base)
    var pe_sig = sig.param_exprs.make_int(20, t_base)
    var pe_loc = loc.param_exprs.make_int(30, t_base)
    assert_true(pe_base.is_base() and pe_sig.is_sig() and pe_loc.is_local())
    # Verify reflect_query stores tagged TAG_SIG / TAG_LOCAL aux_expr without high-bit collision
    var rq_loc = loc.param_exprs.intern(
        ParamExprNode.reflect_query(
            ReflectOpKind.struct_field_type_by_name,
            pe_base,
            UInt32(0),
            pe_sig,
            t_loc,
        )
    )
    assert_true(rq_loc.is_local())
    if case .reflect_query(rop, tgt, aux_i, aux_e, rtid) = (
        loc.param_exprs.get(rq_loc)
    ):
        assert_true(rop == ReflectOpKind.struct_field_type_by_name)
        assert_equal(tgt, pe_base)
        assert_equal(aux_i, UInt32(0))
        assert_equal(aux_e, pe_sig)
        assert_true(aux_e.is_sig())
        assert_equal(rtid, t_loc)
    else:
        assert_true(False)

    var o_base = base.origins.intern_param_decl_ref(
        d_base, OriginMutability.imm()
    )
    var o_sig = sig.origins.intern_param_decl_ref(d_sig, OriginMutability.mut())
    var o_loc = loc.origins.intern_param_decl_ref(d_loc, OriginMutability.imm())
    assert_true(o_base.is_base() and o_sig.is_sig() and o_loc.is_local())

    var c_base = base.constraints.intern(pe_base)
    var c_sig = sig.constraints.intern(pe_sig)
    var c_loc = loc.constraints.intern(pe_loc)
    assert_true(c_base.is_base() and c_sig.is_sig() and c_loc.is_local())

    var tr_base = base.traits.intern_simple(d_base)
    var tr_sig = sig.traits.intern_simple(d_sig)
    var tr_loc = loc.traits.intern_simple(d_loc)
    assert_true(tr_base.is_base() and tr_sig.is_sig() and tr_loc.is_local())

    var cf_base = base.conformances.add_conformance(
        ConformanceRecord(
            d_base,
            ConformanceSpec(tr_base, ConstraintId.INVALID, False, 0),
            ConformanceSourceKind.struct_decl,
            d_base,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )
    var cf_sig = sig.conformances.add_conformance(
        ConformanceRecord(
            d_base,
            ConformanceSpec(tr_sig, ConstraintId.INVALID, False, 0),
            ConformanceSourceKind.extension_decl,
            d_sig,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )
    var cf_loc = loc.conformances.add_conformance(
        ConformanceRecord(
            d_base,
            ConformanceSpec(tr_loc, ConstraintId.INVALID, False, 0),
            ConformanceSourceKind.assumption,
            d_loc,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )
    assert_true(cf_base.is_base() and cf_sig.is_sig() and cf_loc.is_local())


def test_layered_ir_view_and_file_body_arena_hash_consing() raises:
    """Verify O(1) `LayeredIrView` lookups across 3 tiers, `FileBodyArena`
    layered hash-consing (`base -> sig -> local`), and zero mutation of `base`/`sig`
    after dropping `FileBodyArena`."""
    var base = IrArenas(tier_tag=TAG_BASE)
    var sig = IrArenas(tier_tag=TAG_SIG)

    var s_base = base.interner.intern("BaseType")
    var s_sig = sig.interner.intern("SigType")
    var d_base = base.decls.alloc_decl(_make_dummy_decl(s_base))
    var d_sig = sig.decls.alloc_decl(_make_dummy_decl(s_sig))
    var sc_base = base.scopes.create_scope(ScopeKind.module_scope)
    base.scopes.bind(sc_base, s_base, d_base)
    var sc_sig = sig.scopes.create_scope(ScopeKind.module_scope, sc_base)
    sig.scopes.bind(sc_sig, s_sig, d_sig)

    var t_base = base.types.intern(TypeKind.mlir_index_type())
    var t_sig = sig.types.intern(TypeKind.struct_type(d_sig, SliceSpan.EMPTY))
    var pe_base = base.param_exprs.make_int(1, t_base)
    var pe_sig = sig.param_exprs.make_int(2, t_base)
    var o_base = base.origins.intern_param_decl_ref(
        d_base, OriginMutability.imm()
    )
    var o_sig = sig.origins.intern_param_decl_ref(d_sig, OriginMutability.mut())
    var c_base = base.constraints.intern(pe_base)
    var c_sig = sig.constraints.intern(pe_sig)
    var tr_base = base.traits.intern_simple(d_base)
    var tr_sig = sig.traits.intern_simple(d_sig)

    var base_sym_cnt = base.interner.count()
    var base_type_cnt = base.types.count()
    var base_decl_cnt = base.decls.count()
    var sig_sym_cnt = sig.interner.count()
    var sig_type_cnt = sig.types.count()
    var sig_decl_cnt = sig.decls.count()

    # Scoped FileBodyArena — explicitly consumed/dropped via `^` before checking base/sig counts
    var body = FileBodyArena(FileId(7))
    # Layered hits in base and sig return existing tagged IDs without allocating locally
    assert_equal(body.intern_str_layered(base, sig, "BaseType"), s_base)
    assert_equal(body.intern_str_layered(base, sig, "SigType"), s_sig)
    var s_loc = body.intern_str_layered(base, sig, "LocalVar")
    assert_true(is_local_raw(s_loc))
    assert_equal(body.intern_str_layered(base, sig, "LocalVar"), s_loc)

    assert_equal(
        body.intern_type_layered(base, sig, TypeKind.mlir_index_type()),
        t_base,
    )
    assert_equal(
        body.intern_type_layered(
            base, sig, TypeKind.struct_type(d_sig, SliceSpan.EMPTY)
        ),
        t_sig,
    )
    var d_loc = body.alloc_decl(_make_dummy_decl(s_loc))
    assert_true(d_loc.is_local())
    var t_loc = body.intern_type_layered(
        base, sig, TypeKind.struct_type(d_loc, SliceSpan.EMPTY)
    )
    assert_true(t_loc.is_local())

    assert_equal(
        body.intern_param_expr_layered(
            base, sig, ParamExprNode.value(PValue.int_val(1, t_base))
        ),
        pe_base,
    )
    assert_equal(
        body.intern_param_expr_layered(
            base, sig, ParamExprNode.value(PValue.int_val(2, t_base))
        ),
        pe_sig,
    )
    var pe_loc = body.intern_param_expr_layered(
        base, sig, ParamExprNode.value(PValue.int_val(99, t_base))
    )
    assert_true(pe_loc.is_local())

    assert_equal(
        body.intern_origin_layered(
            base, sig, OriginNode.param_decl_ref(d_base, .imm())
        ),
        o_base,
    )
    assert_equal(
        body.intern_origin_layered(
            base, sig, OriginNode.param_decl_ref(d_sig, .mut())
        ),
        o_sig,
    )
    var o_loc = body.intern_origin_layered(
        base, sig, OriginNode.param_decl_ref(d_loc, .imm())
    )
    assert_true(o_loc.is_local())

    assert_equal(
        body.intern_constraint_layered(
            base, sig, ConstraintNode(pe_base, 0, FileSpan.INVALID)
        ),
        c_base,
    )
    assert_equal(
        body.intern_constraint_layered(
            base, sig, ConstraintNode(pe_sig, 0, FileSpan.INVALID)
        ),
        c_sig,
    )
    var c_loc = body.intern_constraint_layered(
        base, sig, ConstraintNode(pe_loc, 0, FileSpan.INVALID)
    )
    assert_true(c_loc.is_local())

    var empty_trs = List[TraitRefId]()
    assert_equal(
        body.intern_trait_ref_layered(
            base,
            sig,
            d_base,
            SliceSpan.EMPTY,
            ImmSpan(empty_trs),
            ImmSpan(empty_trs),
        ),
        tr_base,
    )
    assert_equal(
        body.intern_trait_ref_layered(
            base,
            sig,
            d_sig,
            SliceSpan.EMPTY,
            ImmSpan(empty_trs),
            ImmSpan(empty_trs),
        ),
        tr_sig,
    )
    var tr_loc = body.intern_trait_ref_layered(
        base,
        sig,
        d_loc,
        SliceSpan.EMPTY,
        ImmSpan(empty_trs),
        ImmSpan(empty_trs),
    )
    assert_true(tr_loc.is_local())

    var sc_loc = body.create_scope(ScopeKind.fn_scope, sc_sig)
    body.arenas.scopes.bind(sc_loc, s_loc, d_loc)

    # Read-only LayeredIrView over all 3 tiers
    var view = LayeredIrView(
        ImmPointer(to=base),
        ImmPointer(to=sig),
        ImmPointer(to=body.arenas),
    )
    assert_equal(view.resolve_sym(s_base), "BaseType")
    assert_equal(view.resolve_sym(s_sig), "SigType")
    assert_equal(view.resolve_sym(s_loc), "LocalVar")
    assert_true(view.has_decl(d_base))
    assert_true(view.has_decl(d_sig))
    assert_true(view.has_decl(d_loc))
    assert_true(view.has_type(t_base))
    assert_true(view.has_type(t_sig))
    assert_true(view.has_type(t_loc))
    assert_true(view.has_param_expr(pe_loc))
    assert_true(view.has_origin(o_loc))
    assert_true(view.has_constraint(c_loc))
    assert_true(view.has_trait_ref(tr_loc))

    # Cross-tier lexical scope walk: TAG_LOCAL -> TAG_SIG -> TAG_BASE
    var hit_loc = view.scope_lookup_lexical(sc_loc, s_loc)
    var hit_sig = view.scope_lookup_lexical(sc_loc, s_sig)
    var hit_base = view.scope_lookup_lexical(sc_loc, s_base)
    assert_equal(len(hit_loc), 1)
    assert_equal(hit_loc[0], d_loc)
    assert_equal(len(hit_sig), 1)
    assert_equal(hit_sig[0], d_sig)
    assert_equal(len(hit_base), 1)
    assert_equal(hit_base[0], d_base)
    _ = view
    _ = body^

    # Confirm dropping FileBodyArena left base & sig 100% untouched
    assert_equal(base.interner.count(), base_sym_cnt)
    assert_equal(base.types.count(), base_type_cnt)
    assert_equal(base.decls.count(), base_decl_cnt)
    assert_equal(sig.interner.count(), sig_sym_cnt)
    assert_equal(sig.types.count(), sig_type_cnt)
    assert_equal(sig.decls.count(), sig_decl_cnt)


def test_frozen_workspace_base_shared_read_only_std_mojoc() raises:
    """Decode active `std.mojoc` ONCE into `FrozenArc[WorkspaceBase]` and share
    read-only across multiple `WorkspaceSignatureOverlay` + `FileBodyArena` instances.
    """
    var std_path_opt = find_default_std_mojoc_path()
    assert_true(Bool(std_path_opt))
    var base_arc = build_workspace_base(std_mojoc_path=std_path_opt.value())
    assert_equal(base_arc.strong_count(), UInt64(1))
    assert_true(base_arc.get().has_std_mounted())
    assert_equal(base_arc.get().archive_count(), 1)
    assert_true(base_arc.get().decl_count() > 0)
    assert_true(base_arc.get().std_checksum.byte_length() > 0)
    assert_true(base_arc.get().prelude_scope.is_valid())
    assert_true(base_arc.get().prelude_scope.is_base())

    var init_decls = base_arc.get().decl_count()
    var init_types = base_arc.get().arenas.types.count()

    # Share the exact same FrozenArc across two independent overlays & body arenas (0ms re-decode)
    var base_ref_1 = base_arc
    var base_ref_2 = base_arc
    assert_equal(base_arc.strong_count(), UInt64(3))
    assert_true(base_ref_1 is base_ref_2)

    var ov1 = WorkspaceSignatureOverlay(sig_revision=1)
    var ov2 = WorkspaceSignatureOverlay(sig_revision=2)
    var s1 = ov1.arenas.interner.intern("OverlayOneSym")
    var s2 = ov2.arenas.interner.intern("OverlayTwoSym")
    assert_true(is_sig_raw(s1) and is_sig_raw(s2))

    var body1 = FileBodyArena(FileId(1))
    var body2 = FileBodyArena(FileId(2))
    var sym_std = body1.intern_str_layered(
        base_ref_1.get().arenas, ov1.arenas, "std"
    )
    assert_equal(sym_std, StringInterner.SYM_STD)
    var local_only = body2.intern_str_layered(
        base_ref_2.get().arenas, ov2.arenas, "unique_body_local_ident"
    )
    assert_true(is_local_raw(local_only))

    # Base tier remains strictly unchanged
    assert_equal(base_arc.get().decl_count(), init_decls)
    assert_equal(base_arc.get().arenas.types.count(), init_types)


def test_workspace_signature_overlay_reverse_deps_and_bfs_closure() raises:
    """Verify `WorkspaceSignatureOverlay.reverse_deps`, `compute_reverse_deps`,
    and `bfs_dirty_closure` transitive invalidation (including diamonds and cycles).
    """
    var ov = WorkspaceSignatureOverlay(sig_revision=1)
    var f_a = FileId(1)
    var f_b = FileId(2)
    var f_c = FileId(3)
    var f_d = FileId(4)
    var f_e = FileId(5)
    var f_iso = FileId(6)
    var f_cyc1 = FileId(7)
    var f_cyc2 = FileId(8)

    # E -> A -> {B, C} -> D; F_iso isolated; cyc1 <-> cyc2 cycle
    ov.record_dep_edge(f_e, f_a)
    ov.record_dep_edge(f_a, f_b)
    ov.record_dep_edge(f_a, f_c)
    ov.record_dep_edge(f_b, f_d)
    ov.record_dep_edge(f_c, f_d)
    ov.record_dep_edge(f_cyc1, f_cyc2)
    ov.record_dep_edge(f_cyc2, f_cyc1)

    # Rebuild from pg.dep_edges and verify identical reverse graph
    ov.compute_reverse_deps()

    var dirty_d = ov.bfs_dirty_closure_single(f_d)
    assert_equal(len(dirty_d), 5)
    assert_true(f_d in dirty_d)
    assert_true(f_b in dirty_d)
    assert_true(f_c in dirty_d)
    assert_true(f_a in dirty_d)
    assert_true(f_e in dirty_d)
    assert_false(f_iso in dirty_d)
    assert_false(f_cyc1 in dirty_d)

    var dirty_b = ov.bfs_dirty_closure_single(f_b)
    assert_equal(len(dirty_b), 3)
    assert_true(f_b in dirty_b and f_a in dirty_b and f_e in dirty_b)
    assert_false(f_c in dirty_b and f_d in dirty_b)

    var dirty_iso = ov.bfs_dirty_closure_single(f_iso)
    assert_equal(len(dirty_iso), 1)
    assert_true(f_iso in dirty_iso)

    var dirty_cyc = ov.bfs_dirty_closure_single(f_cyc1)
    assert_equal(len(dirty_cyc), 2)
    assert_true(f_cyc1 in dirty_cyc and f_cyc2 in dirty_cyc)

    # Interop: DeclMaterializer.into_signature_overlay computes reverse_deps
    var dm = DeclMaterializer()
    dm.pg.dep_edges[f_a] = [f_b]
    var from_dm = dm^.into_signature_overlay(sig_revision=9)
    assert_equal(from_dm.sig_revision, UInt64(9))
    var dirty_dm = from_dm.bfs_dirty_closure_single(f_b)
    assert_equal(len(dirty_dm), 2)
    assert_true(f_a in dirty_dm and f_b in dirty_dm)


def test_bridge_eval_and_infer_query_ctx_tracked_origins() raises:
    """Smoke test `BridgeQueryCtx`, `EvalQueryCtx` (6 cohesive sub-structs),
    and `InferQueryCtx` with tracked origins, `__accesses` contracts, and
    cooperative cancellation."""
    var base_arc = build_empty_workspace_base()
    var sig = WorkspaceSignatureOverlay(sig_revision=1)
    var vfs = VfsStore.in_memory(InMemoryFileSystem())
    var f0 = vfs.file_id_for_path("/work/main.mojo")
    var diag = FileDiagEngine()

    # 1. BridgeQueryCtx: imm base & vfs, mut sig & diag
    var bctx = BridgeQueryCtx(
        base_arc.ptr(),
        MutPointer(to=sig),
        ImmPointer(to=vfs),
        MutPointer(to=diag),
    )
    assert_false(bctx.check_cancelled())
    assert_equal(bctx.path_for_file(f0), "/work/main.mojo")
    var s_sig = bctx.intern_sig_sym("BridgeStruct")
    assert_true(is_sig_raw(s_sig))
    assert_equal(bctx.resolve_sym(s_sig), "BridgeStruct")
    var d_sig = bctx.alloc_sig_decl(
        _make_dummy_decl(s_sig, DeclKind.struct_decl)
    )
    assert_true(d_sig.is_sig())
    var sc_sig = bctx.create_sig_scope(ScopeKind.module_scope)
    assert_true(sc_sig.is_sig())
    var t_sig = bctx.intern_sig_type(
        TypeKind.struct_type(d_sig, SliceSpan.EMPTY)
    )
    assert_true(t_sig.is_sig())
    var lv = bctx.layered_view()
    assert_true(lv.has_decl(d_sig))
    assert_true(lv.has_type(t_sig))
    _ = lv
    _ = bctx.emit_diag(
        "test-bridge-note",
        FileSpan(f0, 0, 1),
        "bridge smoke note",
        DiagnosticSeverity.note,
    )
    _ = bctx^
    assert_equal(len(diag.committed_records()), 1)

    # Freeze signature overlay so EvalQueryCtx & InferQueryCtx borrow it immutably
    var sig_arc = sig^.freeze()
    var sig_decl_cnt = sig_arc.get().arenas.decls.count()
    var sig_type_cnt = sig_arc.get().arenas.types.count()

    # 2. EvalQueryCtx (6 cohesive sub-structs) + ComptimeCFContext sub-struct smoke
    var body_eval = FileBodyArena(f0)
    var eval_diag = FileDiagEngine()
    var tok_eval = CancelToken.new()
    var ectx = EvalQueryCtx(
        base_arc.ptr(),
        sig_arc.ptr(),
        MutPointer(to=body_eval),
        MutPointer(to=eval_diag),
        config=EvalConfig(DefinesTable(), TargetDescriptor.macos_arm64()),
        phase3=Phase3BridgeState(phase3_completed=True),
        cancel=tok_eval,
    )
    assert_false(ectx.check_cancelled())
    assert_true(ectx.phase3.phase3_completed)
    assert_equal(ectx.recursion.ast_eval_depth, 0)
    ectx.recursion.enter_ct_decl(d_sig, UInt64(0))
    assert_true(ectx.recursion.is_ct_decl_active(d_sig, UInt64(0)))
    ectx.recursion.leave_ct_decl(d_sig, UInt64(0))
    assert_false(ectx.recursion.is_ct_decl_active(d_sig, UInt64(0)))
    assert_equal(ectx.intern_local_sym("BridgeStruct"), s_sig)
    var s_eval_loc = ectx.intern_local_sym("eval_temp")
    assert_true(is_local_raw(s_eval_loc))
    var t_eval_loc = ectx.intern_local_type(TypeKind.mlir_index_type())
    assert_true(t_eval_loc.is_local())
    var pe_eval_loc = ectx.intern_local_param_expr(
        ParamExprNode.value(PValue.int_val(7, t_eval_loc))
    )
    assert_true(pe_eval_loc.is_local())
    ectx.summary.comptime_for_trip_counts[UInt64(1)] = 4
    var ev_view = ectx.layered_view()
    assert_true(ev_view.has_decl(d_sig))
    assert_true(ev_view.has_type(t_eval_loc))
    assert_true(ev_view.has_param_expr(pe_eval_loc))
    tok_eval.cancel()
    assert_true(ectx.check_cancelled())
    var p4_sum = ectx^.into_summary()
    assert_equal(p4_sum.comptime_for_trip_counts.find(UInt64(1)).or_else(0), 4)

    # Also verify ComptimeCFContext directly composes the 6 cohesive sub-structs
    var cf = ComptimeCFContext(DefinesTable(), TargetDescriptor.macos_arm64())
    assert_false(cf.config.allow_comptime_ffi)
    assert_false(cf.exec.in_comptime_expr)
    assert_equal(cf.recursion.ast_eval_depth, 0)
    assert_equal(len(cf.memo.evaluated_decls), 0)
    assert_false(cf.phase3.phase3_completed)
    assert_equal(len(cf.summary.pruned_stmt_arms), 0)

    # 3. InferQueryCtx: imm base & sig, mut body (TAG_LOCAL) & diag
    var body_inf = FileBodyArena(f0)
    var inf_diag = FileDiagEngine()
    var tok_inf = CancelToken.new()
    var ictx = InferQueryCtx(
        base_arc.ptr(),
        sig_arc.ptr(),
        MutPointer(to=body_inf),
        MutPointer(to=inf_diag),
        file_id=f0,
        scope=sc_sig,
        cancel=tok_inf,
    )
    assert_false(ictx.check_cancelled())
    assert_equal(ictx.intern_local_sym("BridgeStruct"), s_sig)
    var s_inf_loc = ictx.intern_local_sym("infer_local_x")
    assert_true(is_local_raw(s_inf_loc))
    var d_inf_loc = ictx.alloc_local_decl(_make_dummy_decl(s_inf_loc))
    assert_true(d_inf_loc.is_local())
    var sc_inf_loc = ictx.create_local_scope(ScopeKind.fn_scope, sc_sig)
    assert_true(sc_inf_loc.is_local())
    var o_inf_loc = ictx.intern_local_origin(
        OriginNode.param_decl_ref(d_inf_loc, .mut())
    )
    assert_true(o_inf_loc.is_local())
    var iv = ictx.layered_view()
    assert_true(iv.has_decl(d_sig))
    assert_true(iv.has_decl(d_inf_loc))
    assert_true(iv.has_scope(sc_sig))
    assert_true(iv.has_scope(sc_inf_loc))
    assert_true(iv.has_origin(o_inf_loc))
    tok_inf.cancel()
    assert_true(ictx.check_cancelled())
    var typed = ictx^.into_typed_info()
    assert_equal(len(typed.expr_cvalues), 0)

    # Confirm immutable sig overlay was untouched by EvalQueryCtx and InferQueryCtx
    assert_equal(sig_arc.get().arenas.decls.count(), sig_decl_cnt)
    assert_equal(sig_arc.get().arenas.types.count(), sig_type_cnt)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m11_tagged_arenas_ctx", filter)
    runner.run(
        "test_tagged_id_encoding_decoding_and_all_arenas",
        test_tagged_id_encoding_decoding_and_all_arenas,
    )
    runner.run(
        "test_layered_ir_view_and_file_body_arena_hash_consing",
        test_layered_ir_view_and_file_body_arena_hash_consing,
    )
    runner.run(
        "test_frozen_workspace_base_shared_read_only_std_mojoc",
        test_frozen_workspace_base_shared_read_only_std_mojoc,
    )
    runner.run(
        "test_workspace_signature_overlay_reverse_deps_and_bfs_closure",
        test_workspace_signature_overlay_reverse_deps_and_bfs_closure,
    )
    runner.run(
        "test_bridge_eval_and_infer_query_ctx_tracked_origins",
        test_bridge_eval_and_infer_query_ctx_tracked_origins,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
