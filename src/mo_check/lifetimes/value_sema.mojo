"""Phase 5 Layer 4b: Field-sensitive forward definite-init / use-after-move /
partial-move / `out` / `MaybeUninit` checking, reverse ASAP `__deinit__` +
borrow extension (consuming `extra_origin_uses`), `E-LINEAR-ABANDONED`,
sound `pattern_move_out` (`09` §3.1 `mark_range`, `MOCO-5454`), `__guard case`,
and `RaiseContext` (`try`/`except`/`finally`)
(`08-value-semantics-and-lifetimes.md` §3–§4, `09` §3.1).
"""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext
from mo_check.ir.decls import DeclKind, DeclOriginSource, TypeConvention
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.origins import OriginArena, OriginNode
from mo_check.ir.param_expr import ParamOpCode
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    ArgConvention,
    TypeKind,
)
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    Phase3Summary,
    ResolvedCallInfo,
    ResolvedTryInfo,
    ResolvedWithInfo,
    p3_expr_key,
    p3_stmt_key,
)
from mo_check.sema.phase5_seal import (
    Phase5SealedData,
    lookup_std_trait_type_const,
    query_trait_conformance_const,
)
from mo_check.sema.solver_ctx import ValueCategory
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstBinaryOp,
    AstExceptClause,
    AstMagicKind,
    AstUnaryOp,
    ExceptClauseKind,
    FileAstArena,
)
from .cfg import (
    CfgBlockId,
    CfgMatchArmMeta,
    CfgOp,
    CfgOpId,
    CfgOpKind,
    CfgTerminator,
    CfgTryMeta,
    CfgValueId,
    CfgWithMeta,
    SemanticCFG,
)
from .lifecycle import (
    DeinitabilityResult,
    attach_deinit_method_notes,
    evaluate_is_deinitable,
    is_std_decl_kind,
    is_std_fn_named,
    is_std_type_kind,
    is_trivially_deinitable,
    std_decl_kind,
    std_type_kind,
)
from .origin_utils import (
    collect_embedded_origins,
    format_origin_in,
    format_type_short,
    is_never_type_id,
    is_register_passable,
)
from .value_sema_layout import (
    DestroyMode,
    FieldBitEntry,
    FnLifetimeLayout,
    InitBitvectorState,
    PlaceBitRef,
    ValueSpanBits,
    build_fn_lifetime_layout,
)


comptime MAX_VALUE_SEMA_DATAFLOW_ITERS: Int = 32


struct ValueSemaResult(Copyable, Movable):
    """Per-CFG result exposing flattened `FnLifetimeLayout`, borrow-extended
    ASAP last-use points (`CfgValueId -> CfgOpId`), and loop-exit single-destruction
    tracking (`#7759` loop field-store back-edge liveness).
    """

    var layout: FnLifetimeLayout
    var asap_last_use: Dict[CfgValueId, CfgOpId]
    var loop_live_backedge_values: Set[CfgValueId]
    var loop_exit_destroy_blocks: Dict[CfgValueId, CfgBlockId]

    def __init__(out self):
        self.layout = FnLifetimeLayout()
        self.asap_last_use = Dict[CfgValueId, CfgOpId]()
        self.loop_live_backedge_values = Set[CfgValueId]()
        self.loop_exit_destroy_blocks = Dict[CfgValueId, CfgBlockId]()

    def __init__(out self, *, copy: Self):
        self.layout = copy.layout.copy()
        self.asap_last_use = copy.asap_last_use.copy()
        self.loop_live_backedge_values = copy.loop_live_backedge_values.copy()
        self.loop_exit_destroy_blocks = copy.loop_exit_destroy_blocks.copy()


def _canon_tid_vs(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var nt = Int(dm.arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def _is_false_concrete_deinitable_assert_vs(
    prop: ParamExprId,
    enc_decl: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    depth: Int = 0,
) -> Bool:
    """Returns True if `prop` falsely asserts `conforms_to(ConcreteType, Deinitable)`
    for a concrete non-Deinitable struct (e.g., `comptime assert conforms_to(Lin, Deinitable)`).
    """
    if (
        depth > 12
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    match dm.arenas.param_exprs.nodes[Int(prop.raw)]:
        case .param_op(op, asp, _):
            if op == ParamOpCode.logical_and:
                var av_raw = dm.arenas.param_exprs.args_view(asp)
                for i in range(len(av_raw)):
                    if _is_false_concrete_deinitable_assert_vs(
                        av_raw[i], enc_decl, dm, sealed, depth + 1
                    ):
                        return True
        case .type_conforms_to_trait(te, tr):
            var te_id = te
            var tr_id = tr
            if not te_id.is_valid() or Int(te_id.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                return False
            var sub_tid = TypeId.INVALID
            match dm.arenas.param_exprs.nodes[Int(te_id.raw)]:
                case .value(.type_val(tv)) | .type_param(tv, _):
                    sub_tid = _canon_tid_vs(dm, tv)
                case .param_decl_ref(pd_r, _):
                    var pdu = unwrap_import_decl_cached(
                        dm.arenas.decls, dm.import_resolved_target, pd_r
                    )
                    if dm.arenas.decls.is_valid_id(pdu):
                        var pdk = dm.arenas.decls.get_entry(pdu).kind
                        if (
                            pdk == DeclKind.struct_decl
                            or pdk == DeclKind.enum_decl
                            or pdk == DeclKind.union_decl
                        ):
                            sub_tid = dm.arenas.types.find_interned(
                                TypeKind.struct_type(pdu, SliceSpan.EMPTY)
                            )
                case _:
                    pass
            if sub_tid.is_valid():
                if case .meta_type(inner_mt) = dm.arenas.types.get(
                    sub_tid
                ).kind:
                    sub_tid = _canon_tid_vs(dm, inner_mt)
                if case .struct_type(_, psp_s) = dm.arenas.types.get(
                    sub_tid
                ).kind:
                    if psp_s.is_empty():
                        var tr_d = dm.arenas.traits.get(tr_id).decl
                        var tr_du = unwrap_import_decl_cached(
                            dm.arenas.decls, dm.import_resolved_target, tr_d
                        )
                        var is_deinit_tr = False
                        if dm.arenas.decls.is_valid_id(
                            tr_du
                        ) and dm.is_std_package_decl(tr_du):
                            if dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                                tr_du,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbols.TRAIT_BIT_DEINITABLE,
                            ):
                                is_deinit_tr = True
                        if not is_deinit_tr and Int(tr_id.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var tr_ancs = (
                                dm.arenas.traits.snapshot_canonical_ancestors(
                                    tr_id
                                )
                            )
                            for tai in range(len(tr_ancs)):
                                var a_d = dm.arenas.traits.get(
                                    tr_ancs[tai]
                                ).decl
                                var a_du = unwrap_import_decl_cached(
                                    dm.arenas.decls,
                                    dm.import_resolved_target,
                                    a_d,
                                )
                                if dm.arenas.decls.is_valid_id(
                                    a_du
                                ) and dm.is_std_package_decl(a_du):
                                    if dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                                        a_du,
                                        dm.arenas.decls,
                                        dm.arenas.interner,
                                        StdSymbols.TRAIT_BIT_DEINITABLE,
                                    ):
                                        is_deinit_tr = True
                                        break
                        if is_deinit_tr:
                            var empty_ctx = EvalContext()
                            var dres = evaluate_is_deinitable(
                                sub_tid, dm, sealed, empty_ctx, enc_decl
                            )
                            if dres.verdict == TriBool.no:
                                return True
        case _:
            pass
    return False


def _push_sealed_prop_assumption_vs(
    fn_decl: DeclId,
    prop: ParamExprId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
):
    """Pushes a pre-sealed `comptime assert` / `comptime if` proposition and its
    precomputed `sealed.prop_mirrors` into `eval_ctx.assumptions` (read-only `dm`).
    """
    if not prop.is_valid():
        return
    if _is_false_concrete_deinitable_assert_vs(prop, fn_decl, dm, sealed):
        return
    eval_ctx.assumptions.push_cond_assumptions(
        prop, dm.arenas.param_exprs, dm.arenas.traits, False
    )
    var mkey = (UInt64(fn_decl.raw) << 32) | UInt64(prop.raw)
    if case .some(mirrors) = sealed.prop_mirrors.find(mkey):
        for mi in range(len(mirrors)):
            eval_ctx.assumptions.push_cond_assumptions(
                mirrors[mi], dm.arenas.param_exprs, dm.arenas.traits, False
            )


def _install_entry_block_comptime_assert_assumptions(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
):
    """Installs unconditional entry-block `comptime assert` assumptions at
    function scope using pre-sealed `sealed.ast_param_exprs` + `sealed.prop_mirrors`.
    """
    if len(cfg.blocks) == 0 or not cfg.file_id.is_valid():
        return
    ref bops0 = cfg.blocks[0].ops
    for oi in range(len(bops0)):
        var op_idx0 = Int(bops0[oi].raw)
        if op_idx0 >= len(cfg.ops):
            continue
        var op = cfg.ops[op_idx0].copy()
        if op.kind == CfgOpKind.comptime_assert and op.expr_id.is_valid():
            if case .some(pe_ca) = sealed.ast_param_exprs.find(
                p3_expr_key(cfg.file_id, op.expr_id)
            ):
                if pe_ca.is_valid():
                    _push_sealed_prop_assumption_vs(
                        cfg.fn_decl, pe_ca, dm, sealed, eval_ctx
                    )


def _fn_scope_for_cfg(cfg: SemanticCFG, dm: DeclMaterializer) -> ScopeId:
    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
        if dm.arenas.decls.has_signature(cfg.fn_decl):
            var ms = dm.arenas.decls.get_signature(cfg.fn_decl).members_scope
            if ms.is_valid():
                return ms
        return dm.arenas.decls.get_entry(cfg.fn_decl).scope
    return dm.pg.top_level_scope


def _emit_linear_abandoned(
    var_name: String,
    deinit_res: DeinitabilityResult,
    span: FileSpan,
    on_throw_edge: Bool,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Emits `E-LINEAR-ABANDONED` with exact custom `else` message, `deinit self`
    method notes, and optional thrown-error note (`08` §1.2 #4, §5.1).
    """
    var label = "'" + var_name + "'" if var_name.byte_length() > 0 else String(
        "value"
    )
    var did: DiagId
    if deinit_res.else_message_sym != 0:
        var cstr = String(
            dm.arenas.interner.resolve_ref(deinit_res.else_message_sym)
        )
        var msg: String
        if deinit_res.is_direct_else_msg:
            msg = (
                label + " abandoned without being explicitly destroyed: " + cstr
            )
        else:
            msg = (
                label
                + " abandoned without being explicitly destroyed: type '"
                + deinit_res.type_name
                + "' does not conditionally conform to 'Deinitable' for these"
                " parameters ("
                + cstr
                + ")"
            )
        did = diag.emit("E-LINEAR-ABANDONED", span, msg)
        diag.set_custom_else_msg(did, cstr)
        if not deinit_res.is_direct_else_msg:
            attach_deinit_method_notes(
                did, deinit_res.owner_decl, deinit_res.type_name, dm, diag
            )
    else:
        var reason = (
            "type '"
            + deinit_res.type_name
            + "' does not conditionally conform to 'Deinitable' for these parameters" if deinit_res.is_conditional else (
                "type '"
                + deinit_res.type_name
                + "' does not conform to 'Deinitable'"
            )
        )
        did = diag.emit(
            "E-LINEAR-ABANDONED",
            span,
            label + " abandoned without being explicitly destroyed: " + reason,
        )
        attach_deinit_method_notes(
            did, deinit_res.owner_decl, deinit_res.type_name, dm, diag
        )
    if on_throw_edge:
        diag.add_note(
            did, span, "value was not consumed when an error is thrown"
        )


def _is_deinit_self_slot(slot: ValueSpanBits) -> Bool:
    return slot.is_param and slot.convention == ArgConvention.deinit_arg


def _is_zero_field_struct_decl(sd_raw: DeclId, dm: DeclMaterializer) -> Bool:
    var sd = unwrap_import_decl_cached(
        dm.arenas.decls, dm.import_resolved_target, sd_raw
    )
    if not dm.arenas.decls.is_valid_id(sd):
        return False
    var ent = dm.arenas.decls.get_entry(sd).copy()
    if (
        ent.kind != DeclKind.struct_decl
        or ent.source_kind != DeclOriginSource.mojo_source
        or not dm.arenas.decls.has_body(sd)
    ):
        return False
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(sd).child_decls
    )
    for i in range(len(chv)):
        if (
            dm.arenas.decls.is_valid_id(chv[i])
            and dm.arenas.decls.get_entry(chv[i]).kind == DeclKind.field_decl
        ):
            return False
    return True


def _is_zero_field_struct_type(
    tid: TypeId, fn_decl: DeclId, dm: DeclMaterializer
) -> Bool:
    """True when `tid` (or `fn_decl`'s parent struct) is a source `struct_decl`
    with zero stored `var` fields.
    """
    var ct = _canon_tid_vs(dm, tid)
    if ct.is_valid():
        if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
            if _is_zero_field_struct_decl(sd_raw, dm):
                return True
    if dm.arenas.decls.is_valid_id(fn_decl):
        var pdecl = dm.arenas.decls.get_entry(fn_decl).parent_decl
        if _is_zero_field_struct_decl(pdecl, dm):
            return True
    return False


def _is_union_type_vs(tid: TypeId, dm: DeclMaterializer) -> Bool:
    var ct = _canon_tid_vs(dm, tid)
    if not ct.is_valid():
        return False
    if case .struct_type(sd_raw, _) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, sd_raw
        )
        if dm.arenas.decls.is_valid_id(sd):
            return dm.arenas.decls.get_entry(sd).kind == DeclKind.union_decl
    return False


def _pattern_is_zero_arg_union_case(ast: FileAstArena, pat: ExprId) -> Bool:
    var u = ast.unwrap_parens(pat)
    if not u.is_valid():
        return False
    if case .call(_, asp) = ast.get_expr(u).kind:
        return len(ast.view_call_args(asp)) == 0
    return False


def _expr_is_explicit_transfer(ast: FileAstArena, expr_id: ExprId) -> Bool:
    var u = ast.unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    if case .unary_op(uop, _) = ast.get_expr(u).kind:
        return uop == AstUnaryOp.transfer_caret
    return False


def _deinit_arg_consumes_place(
    is_explicit_transfer: Bool,
    place_type: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId = DeclId.INVALID,
) -> Bool:
    """True if passing an expr to a `deinit` parameter actually destroys the place
    (explicit `x^`, non-`Deinitable`, or non-`ImplicitlyCopyable`). Calling a `deinit`
    method like `Optional[Int].or_else(...)` without `^` implicitly copies instead.
    """
    if is_explicit_transfer:
        return True
    var ct = _canon_tid_vs(dm, place_type)
    if not ct.is_valid():
        return True
    if case .some(ic_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.implicitly_copyable
    ):
        var q = query_trait_conformance_const(
            dm, eval_ctx, ct, ic_tid, sealed, enc_decl
        )
        if q.verdict == TriBool.yes:
            return False
    if (
        is_trivially_deinitable(ct, dm, sealed, eval_ctx, enc_decl)
        == TriBool.yes
    ):
        if is_register_passable(ct, dm) == TriBool.yes:
            return False
    return True


def _effective_must_for_call_subexpr(
    expr_id: ExprId,
    ast: FileAstArena,
    cur_must: InitBitvectorState,
    stmt_transfers: List[Tuple[UInt32, UInt32, UInt32]],
) -> InitBitvectorState:
    """Restores bits cleared by right-hand sibling `x^` transfers in the same
    statement so left-to-right call evaluation (`Ctor(x.f, x^)`) sees `x.f` live.
    """
    if len(stmt_transfers) == 0 or not expr_id.is_valid():
        return cur_must.copy()
    var e_pos = ast.get_expr(expr_id).span.start_byte
    var needs_restore = False
    for i in range(len(stmt_transfers)):
        if e_pos < stmt_transfers[i][0]:
            needs_restore = True
            break
    if not needs_restore:
        return cur_must.copy()
    var restored = cur_must.copy()
    for i in range(len(stmt_transfers)):
        if e_pos < stmt_transfers[i][0]:
            restored.mark_range_bits(
                stmt_transfers[i][1], stmt_transfers[i][2], True
            )
    return restored^


def _is_compound_assign_op(bop: AstBinaryOp) -> Bool:
    return (
        bop == AstBinaryOp.aug_add
        or bop == AstBinaryOp.aug_sub
        or bop == AstBinaryOp.aug_mul
        or bop == AstBinaryOp.aug_true_div
        or bop == AstBinaryOp.aug_floor_div
        or bop == AstBinaryOp.aug_mod
        or bop == AstBinaryOp.aug_pow
        or bop == AstBinaryOp.aug_matmul
        or bop == AstBinaryOp.aug_bit_and
        or bop == AstBinaryOp.aug_bit_or
        or bop == AstBinaryOp.aug_bit_xor
        or bop == AstBinaryOp.aug_lshift
        or bop == AstBinaryOp.aug_rshift
    )


def _expr_is_discard(ast: FileAstArena, e: ExprId) -> Bool:
    if not e.is_valid():
        return False
    var u = ast.unwrap_parens(e)
    if not u.is_valid():
        return False
    match ast.get_expr(u).kind:
        case .discard_lit():
            return True
        case .decl_ref(sym, _):
            return sym == StringInterner.SYM_WILDCARD
        case _:
            return False


def _peel_ownership_intrinsic_arg(ast: FileAstArena, arg_e: ExprId) -> ExprId:
    """Peels `__get_mvalue_as_litref(x)` / `x^` / `Pointer(to=x)` to target expr `x`.
    """
    var cur = ast.unwrap_parens(arg_e)
    for _ in range(4):
        if not cur.is_valid():
            break
        match ast.get_expr(cur).kind:
            case .unary_op(uop, inner):
                if uop == AstUnaryOp.transfer_caret:
                    cur = ast.unwrap_parens(inner)
                    continue
                break
            case .magic_call(mk, asp):
                if (
                    mk == AstMagicKind.get_mvalue_as_litref
                    or mk == AstMagicKind.get_litref_as_mvalue
                    or mk == AstMagicKind.get_address_as_uninit_lvalue
                    or mk == AstMagicKind.get_address_as_owned_value
                ):
                    var av = ast.view_call_args(asp)
                    if len(av) > 0:
                        cur = ast.unwrap_parens(av[0].value)
                        continue
                break
            case _:
                break
    return cur


def _classify_mlir_ownership_call(
    ast: FileAstArena, call_e: ExprId, dm: DeclMaterializer
) -> Tuple[UInt8, ExprId]:
    """Recognizes MLIR `lit.ownership.mark_initialized` (1) and
    `lit.ownership.mark_destroyed` (2) calls.
    """
    if not call_e.is_valid():
        return (0, ExprId.INVALID)
    var u = ast.unwrap_parens(call_e)
    if not u.is_valid():
        return (0, ExprId.INVALID)
    if case .call(callee, asp) = ast.get_expr(u).kind:
        var cu = ast.unwrap_parens(callee)
        if not cu.is_valid():
            return (0, ExprId.INVALID)
        var target_op = UInt8(0)
        if case .attr_ref(base, msym, _) = ast.get_expr(cu).kind:
            var bu = ast.unwrap_parens(base)
            if bu.is_valid():
                if case .decl_ref(bsym, _) = ast.get_expr(bu).kind:
                    if dm.arenas.interner.resolve_ref(bsym) == "__mlir_op":
                        var mnm = dm.arenas.interner.resolve_ref(msym)
                        if (
                            mnm == "lit.ownership.mark_initialized"
                            or mnm == "lit.materialize_into"
                        ):
                            target_op = 1
                        elif mnm == "lit.ownership.mark_destroyed":
                            target_op = 2
        elif case .subscript(sb, _) = ast.get_expr(cu).kind:
            var sbu = ast.unwrap_parens(sb)
            if sbu.is_valid():
                if case .attr_ref(base, msym, _) = ast.get_expr(sbu).kind:
                    var bu = ast.unwrap_parens(base)
                    if bu.is_valid():
                        if case .decl_ref(bsym, _) = ast.get_expr(bu).kind:
                            if (
                                dm.arenas.interner.resolve_ref(bsym)
                                == "__mlir_op"
                            ):
                                var mnm = dm.arenas.interner.resolve_ref(msym)
                                if (
                                    mnm == "lit.ownership.mark_initialized"
                                    or mnm == "lit.materialize_into"
                                ):
                                    target_op = 1
                                elif mnm == "lit.ownership.mark_destroyed":
                                    target_op = 2
        if target_op != 0:
            var av = ast.view_call_args(asp)
            if len(av) > 0:
                return (
                    target_op,
                    _peel_ownership_intrinsic_arg(ast, av[0].value),
                )
    return (0, ExprId.INVALID)


def _is_tuple_type_vs(tid: TypeId, dm: DeclMaterializer) -> Bool:
    var ct = _canon_tid_vs(dm, tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .tuple_type(_):
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            return dm.arenas.decls.is_valid_id(sd) and is_std_decl_kind(
                dm, sd, StdSymbolKind.tuple
            )
        case _:
            return False


def _is_std_wrapper_for_pattern_move_out(
    tid: TypeId, dm: DeclMaterializer
) -> Bool:
    """True for `Optional[T]`, `Tuple[*Ts]`, `tuple_type`, or `__union` (`09` §3.1, `MOCO-5454`).
    """
    var ct = _canon_tid_vs(dm, tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .tuple_type(_):
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return False
            if StdSymbols.is_tuple_or_optional_kind(std_decl_kind(dm, sd)):
                return True
            if dm.arenas.decls.get_entry(sd).kind == DeclKind.union_decl:
                return True
        case _:
            pass
    return False


def _collect_pattern_binding_modes(
    ast: FileAstArena, pat: ExprId
) -> List[Tuple[ExprId, UInt8]]:
    """Collects `(decl_ref_expr, mode)` inside `pat`:
    mode 0 = borrowing/imm, 1 = owned `var`, 2 = `ref`.
    """
    var out = List[Tuple[ExprId, UInt8]]()
    if not pat.is_valid():
        return out^
    var work: List[Tuple[ExprId, UInt8]] = [(pat, UInt8(0))]
    var steps = 0
    while len(work) > 0 and steps < 128:
        steps += 1
        var item = work.pop()
        var cur = ast.unwrap_parens(item[0])
        var mode = item[1]
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case .unary_op(uop, inner):
                if uop == AstUnaryOp.var_pat:
                    work.append((inner, UInt8(1)))
                elif uop == AstUnaryOp.ref_pat:
                    work.append((inner, UInt8(2)))
                else:
                    work.append((inner, mode))
            case .decl_ref(sym, _):
                if sym != 0 and sym != StringInterner.SYM_WILDCARD:
                    out.append((cur, mode))
            case .call(_, asp):
                var av = ast.view_call_args(asp)
                for i in range(len(av) - 1, -1, -1):
                    work.append((av[i].value, mode))
            case .tuple_lit(esp) | .list_lit(esp):
                var ev = ast.view_expr_ids(esp)
                for i in range(len(ev) - 1, -1, -1):
                    work.append((ev[i], mode))
            case .binary_op(bop, l, r):
                if bop == AstBinaryOp.bit_or:
                    work.append((r, mode))
                    work.append((l, mode))
                elif bop == AstBinaryOp.as_pat:
                    work.append((r, mode))
                    work.append((l, mode))
            case _:
                pass
    return out^


def _is_int_lit_or_raw_int_type_vs(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """True when canonical `tid` is `IntLiteral` or raw MLIR int/index."""
    var ct = _canon_tid_vs(dm, tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .pop_int_literal_type() | .mlir_int_type(_, _) | .mlir_index_type()
        ):
            return True
        case .struct_type(sd_raw, _):
            return is_std_decl_kind(dm, sd_raw, StdSymbolKind.int_literal)
        case _:
            return False


def _is_std_simd_or_int_type_vs(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """True when canonical `tid` is stdlib `SIMD` (which aliases `Int`/`UInt`/
    `Int32`/`Float64`/etc. in Mojo 1.3) or `Int`."""
    var ct = _canon_tid_vs(dm, tid)
    if not ct.is_valid():
        return False
    match dm.arenas.types.get(ct).kind:
        case .simd_type(_, _):
            return True
        case .struct_type(sd_raw, _):
            var sk = std_decl_kind(dm, sd_raw)
            return sk == StdSymbolKind.simd or sk == StdSymbolKind.int_type
        case _:
            return False


def _type_is_trivial_rp_readonly_vs(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """Read-only check whether canonical `tid` is `TrivialRegisterPassable`
    (raw MLIR/SIMD/index/int/pointer primitives or struct with
    `TypeConvention.register_passable_trivial` or unconditional TRP conformance).
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .simd_type(_, _)
            | .pointer_type(_, _, _)
            | .dtype_type()
            | .none_type()
            | .never_type()
            | .origin_type(_)
        ):
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return False
            if dm.arenas.decls.has_signature(sd):
                if (
                    dm.arenas.decls.get_signature(sd).type_convention
                    == TypeConvention.register_passable_trivial
                ):
                    return True
            var cids = dm.arenas.conformances.conformances_for_target(sd)
            for ci in range(len(cids)):
                var rec = dm.arenas.conformances.get(cids[ci]).copy()
                if (
                    rec.is_erroneous
                    or rec.spec.is_negated
                    or rec.spec.condition.is_valid()
                ):
                    continue
                var tr_id = rec.spec.trait_ref
                if tr_id.is_valid() and Int(tr_id.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var td = unwrap_import_decl_cached(
                        dm.arenas.decls,
                        dm.import_resolved_target,
                        dm.arenas.traits.get(tr_id).decl,
                    )
                    if is_std_decl_kind(
                        dm, td, StdSymbolKind.trivial_register_passable
                    ):
                        return True
        case _:
            pass
    return False


def _expr_is_rp_comptime_rvalue(
    ast: FileAstArena,
    expr_id: ExprId,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    depth: Int = 0,
) -> Bool:
    """True when `expr_id` is a compile-time/literal register-passable rvalue
    with no runtime memory slot (`42`, `1.5`, `True`, `comptime C = 42`,
    `param N: Int`, `-42`, `1 + 2`, `not True`, `Int()`, `Int(42)`, `Int(C)`).
    Runtime calls and runtime constructors (`mk()`, `MyRP(1)`, `Int(x)`,
    `Bool(True)`, `Float64(1.5)`, `x + 1`, `-x`) materialize a temporary slot
    and return `False`.
    """
    if depth > 12:
        return False
    var eu = ast.unwrap_parens(expr_id)
    if not eu.is_valid():
        return False
    match ast.get_expr(eu).kind:
        case .int_lit(_, _, _) | .float_lit(_) | .bool_lit(_):
            return True
        case .decl_ref(_, _):
            if cfg.file_id.is_valid():
                var ek = p3_expr_key(cfg.file_id, eu)
                if case .some(rd) = phase3.typed_info.expr_ref_decls.find(ek):
                    var rd_u = unwrap_import_decl_cached(
                        dm.arenas.decls, dm.import_resolved_target, rd
                    )
                    if dm.arenas.decls.is_valid_id(rd_u):
                        var rdk = dm.arenas.decls.get_entry(rd_u).kind
                        if (
                            rdk == DeclKind.alias_decl
                            or rdk == DeclKind.param_decl
                        ):
                            return True
                if case .some(cv) = phase3.typed_info.expr_cvalues.find(ek):
                    if cv.is_comptime:
                        if not layout.resolve_place_bits(
                            cfg, ast, eu, dm, phase3
                        ):
                            return True
            return False
        case .attr_ref(base_e, _, _):
            if cfg.file_id.is_valid():
                var ek = p3_expr_key(cfg.file_id, eu)
                if case .some(rd) = phase3.typed_info.expr_ref_decls.find(ek):
                    var rd_u = unwrap_import_decl_cached(
                        dm.arenas.decls, dm.import_resolved_target, rd
                    )
                    if dm.arenas.decls.is_valid_id(rd_u):
                        var rdk = dm.arenas.decls.get_entry(rd_u).kind
                        if (
                            rdk == DeclKind.alias_decl
                            or rdk == DeclKind.param_decl
                        ):
                            return True
                if case .some(cv) = phase3.typed_info.expr_cvalues.find(ek):
                    if cv.is_comptime:
                        return True
            # M5c F4_36 / F4_38: comptime RP alias field (`CM.x`) or field of
            # `imm` TrivialRegisterPassable parameter (`s.x` on `def f(s: MyRP)`)
            if _expr_is_rp_comptime_rvalue(
                ast, base_e, cfg, layout, dm, phase3, depth + 1
            ):
                return True
            var bu = ast.unwrap_parens(base_e)
            if bu.is_valid():
                var buk_rp = ast.get_expr(bu).kind
                if case .decl_ref(bsym, _) = buk_rp:
                    for vi in range(len(cfg.values)):
                        ref vm = cfg.values[vi]
                        if (
                            vm.is_param
                            and vm.is_immutable
                            and not vm.is_ref_binding
                            and vm.name_sym == bsym
                            and vm.type_id.is_valid()
                        ):
                            if _type_is_trivial_rp_readonly_vs(vm.type_id, dm):
                                return True
                elif case .call(_, _) = buk_rp:
                    # R1-GAP-9c: field extraction from a register-passable rvalue
                    # call/constructor (`MyRP(1).x`) yields a register rvalue with
                    # no memory origin (unless the call returns a `ref[...]`).
                    if cfg.file_id.is_valid():
                        if case .some(bcv_rp) = (
                            phase3.typed_info.expr_cvalues.find(
                                p3_expr_key(cfg.file_id, bu)
                            )
                        ):
                            var call_returns_ref = False
                            if bcv_rp.type_id.is_valid():
                                var bc_rp = _canon_tid_vs(dm, bcv_rp.type_id)
                                if bc_rp.is_valid():
                                    if case .ref_type(_, _, _) = (
                                        dm.arenas.types.get(bc_rp).kind
                                    ):
                                        call_returns_ref = True
                            if not call_returns_ref:
                                if case .some(ci_rp) = (
                                    phase3.typed_info.call_info.find(
                                        p3_expr_key(cfg.file_id, bu)
                                    )
                                ):
                                    var cft_rp = ci_rp.callee_fn_type
                                    if (
                                        not cft_rp.is_valid()
                                        and dm.arenas.decls.is_valid_id(
                                            ci_rp.callee_decl
                                        )
                                        and dm.arenas.decls.has_signature(
                                            ci_rp.callee_decl
                                        )
                                    ):
                                        cft_rp = dm.arenas.decls.get_signature(
                                            ci_rp.callee_decl
                                        ).type_id
                                    var cft_c = _canon_tid_vs(dm, cft_rp)
                                    if cft_c.is_valid():
                                        if case .generator_type(_, gb_rp, _) = (
                                            dm.arenas.types.get(cft_c).kind
                                        ):
                                            cft_c = _canon_tid_vs(dm, gb_rp)
                                    if cft_c.is_valid():
                                        if case .fn_type(_, _, frt_rp, _) = (
                                            dm.arenas.types.get(cft_c).kind
                                        ):
                                            var frt_c = _canon_tid_vs(
                                                dm, frt_rp
                                            )
                                            if frt_c.is_valid():
                                                if case .ref_type(_, _, _) = (
                                                    dm.arenas.types.get(
                                                        frt_c
                                                    ).kind
                                                ):
                                                    call_returns_ref = True
                            if (
                                not call_returns_ref
                                and bcv_rp.type_id.is_valid()
                                and _type_is_trivial_rp_readonly_vs(
                                    bcv_rp.type_id, dm
                                )
                            ):
                                return True
            return False
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.comptime_expr:
                return True
            if (
                uop == AstUnaryOp.neg
                or uop == AstUnaryOp.pos
                or uop == AstUnaryOp.invert
                or uop == AstUnaryOp.bool_not
            ):
                return _expr_is_rp_comptime_rvalue(
                    ast, inner, cfg, layout, dm, phase3, depth + 1
                )
            return False
        case .binary_op(_, lhs, rhs):
            return _expr_is_rp_comptime_rvalue(
                ast, lhs, cfg, layout, dm, phase3, depth + 1
            ) and _expr_is_rp_comptime_rvalue(
                ast, rhs, cfg, layout, dm, phase3, depth + 1
            )
        case .chained_cmp(ops_span, _):
            var ov = ast.view_expr_ids(ops_span)
            if len(ov) == 0:
                return False
            for oi in range(len(ov)):
                if not _expr_is_rp_comptime_rvalue(
                    ast, ov[oi], cfg, layout, dm, phase3, depth + 1
                ):
                    return False
            return True
        case .call(cal_e, arg_span):
            var is_ctor_call = False
            var ctor_tid = TypeId.INVALID
            var cal_u = ast.unwrap_parens(cal_e)
            if cal_u.is_valid() and cfg.file_id.is_valid():
                if case .some(ccv) = phase3.typed_info.expr_cvalues.find(
                    p3_expr_key(cfg.file_id, cal_u)
                ):
                    var cct = _canon_tid_vs(dm, ccv.type_id)
                    if cct.is_valid():
                        if case .meta_type(inner_t) = (
                            dm.arenas.types.get(cct).kind
                        ):
                            is_ctor_call = True
                            ctor_tid = inner_t
                if not is_ctor_call:
                    if case .some(ci) = phase3.typed_info.call_info.find(
                        p3_expr_key(cfg.file_id, eu)
                    ):
                        if dm.arenas.decls.is_valid_id(ci.callee_decl):
                            var cent = dm.arenas.decls.get_entry(
                                ci.callee_decl
                            ).copy()
                            var cnm = dm.arenas.interner.resolve_ref(
                                cent.name_sym
                            )
                            if cnm == "__init__":
                                is_ctor_call = True
                if is_ctor_call and not ctor_tid.is_valid():
                    if case .some(ecv) = phase3.typed_info.expr_cvalues.find(
                        p3_expr_key(cfg.file_id, eu)
                    ):
                        ctor_tid = ecv.type_id
            if is_ctor_call and _is_std_simd_or_int_type_vs(dm, ctor_tid):
                var av = ast.view_call_args(arg_span)
                if len(av) == 0:
                    return True
                if (
                    len(av) == 1
                    and av[0].unpack_style != AstArgUnpackStyle.star
                    and av[0].unpack_style != AstArgUnpackStyle.star_star
                ):
                    var a0 = ast.unwrap_parens(av[0].value)
                    if _expr_is_rp_comptime_rvalue(
                        ast, a0, cfg, layout, dm, phase3, depth + 1
                    ):
                        if a0.is_valid():
                            if case .int_lit(_, _, _) = ast.get_expr(a0).kind:
                                return True
                        if cfg.file_id.is_valid():
                            if case .some(acv) = (
                                phase3.typed_info.expr_cvalues.find(
                                    p3_expr_key(cfg.file_id, a0)
                                )
                            ):
                                if _is_int_lit_or_raw_int_type_vs(
                                    dm, acv.type_id
                                ):
                                    return True
                                var ca = _canon_tid_vs(dm, acv.type_id)
                                var cc = _canon_tid_vs(dm, ctor_tid)
                                if ca.is_valid() and cc.is_valid() and ca == cc:
                                    return True
            return False
        case _:
            return False


def _pattern_has_payload_move_out(ast: FileAstArena, pat: ExprId) -> Bool:
    """True when `pat` binds at least one `var` payload variable (`.Some(var x)`,
    `.Case(var x)`, `(var x, ...)`).
    """
    var binds = _collect_pattern_binding_modes(ast, pat)
    for i in range(len(binds)):
        if binds[i][1] == 1:
            return True
    return False


def _expr_is_rvalue_scrutinee(
    cfg: SemanticCFG,
    ast: FileAstArena,
    scrut: ExprId,
    phase3: Phase3Summary,
) -> Tuple[Bool, ExprId]:
    """Returns `(is_mrvalue, underlying_place_if_transfer)` for `scrut`."""
    if not scrut.is_valid():
        return (False, ExprId.INVALID)
    var su = ast.unwrap_parens(scrut)
    if not su.is_valid():
        return (False, ExprId.INVALID)
    if case .unary_op(uop, inner) = ast.get_expr(su).kind:
        if uop == AstUnaryOp.transfer_caret:
            return (True, inner)
    if cfg.file_id.is_valid():
        if case .some(cv) = phase3.typed_info.expr_cvalues.find(
            p3_expr_key(cfg.file_id, su)
        ):
            if cv.category == ValueCategory.rvalue:
                return (True, ExprId.INVALID)
    match ast.get_expr(su).kind:
        case .call(_, _) | .tuple_lit(_) | .int_lit(_, _, _) | .bool_lit(
            _
        ) | .float_lit(_):
            return (True, ExprId.INVALID)
        case _:
            return (False, ExprId.INVALID)


def _check_reads_in_expr(
    expr_e: ExprId,
    cfg: SemanticCFG,
    ast: FileAstArena,
    layout: FnLifetimeLayout,
    must_init: InitBitvectorState,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    emit: Bool,
    mut reported_uninit: Set[UInt64],
    mut out_diags: List[Tuple[FileSpan, String]],
):
    """Checks all lvalue reads inside `expr_e` against `must_init`, skipping
    transfers `x^` (checked by `CfgOpKind.transfer`), unevaluated magic/comptime
    forms, and nested lambda bodies.
    """
    if not expr_e.is_valid():
        return
    var work: List[ExprId] = [expr_e]
    var steps = 0
    while len(work) > 0 and steps < 256:
        steps += 1
        var cur = ast.unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        if cfg.file_id.is_valid() and (
            p3_expr_key(cfg.file_id, cur) in phase3.poisoned_exprs
        ):
            continue
        if cur in cfg.comptime_shadow_exprs:
            continue
        var en = ast.get_expr(cur)
        if cfg.file_id.is_valid():
            if case .some(cv_r) = phase3.typed_info.expr_cvalues.find(
                p3_expr_key(cfg.file_id, cur)
            ):
                if cv_r.is_comptime:
                    continue
        match en.kind:
            case .lambda_expr(_, _) | .magic_call(_, _):
                continue
            case .unary_op(uop, inner):
                if (
                    uop == AstUnaryOp.transfer_caret
                    or uop == AstUnaryOp.comptime_expr
                ):
                    continue
                work.append(inner)
            case .decl_ref(_, _):
                if case .some(pr) = layout.resolve_place_bits(
                    cfg, ast, cur, dm, phase3
                ):
                    if not must_init.is_all_present_range(
                        pr.start_bit, pr.end_bit
                    ):
                        if emit:
                            var rk = (
                                UInt64(en.span.start_byte) << 16
                            ) | UInt64(pr.slot_idx)
                            if rk not in reported_uninit:
                                reported_uninit.add(rk)
                                out_diags.append(
                                    (
                                        en.span,
                                        "use of uninitialized value '"
                                        + pr.place_name
                                        + "'",
                                    )
                                )
            case .attr_ref(base, _, _):
                if case .some(pr) = layout.resolve_place_bits(
                    cfg, ast, cur, dm, phase3
                ):
                    if not must_init.is_all_present_range(
                        pr.start_bit, pr.end_bit
                    ):
                        if emit:
                            var rk = (
                                UInt64(en.span.start_byte) << 16
                            ) | UInt64(pr.slot_idx)
                            if rk not in reported_uninit:
                                reported_uninit.add(rk)
                                out_diags.append(
                                    (
                                        en.span,
                                        "use of uninitialized value '"
                                        + pr.place_name
                                        + "'",
                                    )
                                )
                else:
                    work.append(base)
            case .call(callee, _):
                var cu = ast.unwrap_parens(callee)
                if cu.is_valid():
                    if case .decl_ref(csym, _) = ast.get_expr(cu).kind:
                        var cnm = dm.arenas.interner.resolve_ref(csym)
                        var vs_sc = _fn_scope_for_cfg(cfg, dm)
                        if (
                            cnm == "origin_of"
                            or cnm == "__origin_of"
                            or is_builtin_type_of_callee(
                                dm.arenas,
                                dm.pg,
                                dm.import_resolved_target,
                                vs_sc,
                                csym,
                            )
                            or cnm == "conforms_to"
                        ):
                            continue
                # Sub-calls are already checked by their own `CfgOpKind.call` ops;
                # stop recursion at nested calls so we don't duplicate checks or bypass `out` args!
                continue
            case .subscript(base, asp):
                work.append(base)
                var av = ast.view_call_args(asp)
                for i in range(len(av)):
                    work.append(av[i].value)
            case .binary_op(bop, l, r):
                if bop == AstBinaryOp.assign or bop == AstBinaryOp.walrus:
                    work.append(r)
                else:
                    work.append(l)
                    work.append(r)
            case .chained_cmp(ops_sp, _):
                var ev = ast.view_expr_ids(ops_sp)
                for i in range(len(ev)):
                    work.append(ev[i])
            case .if_else(te, ce, ee):
                work.append(ce)
                work.append(te)
                work.append(ee)
            case .tuple_lit(esp) | .list_lit(esp):
                var ev = ast.view_expr_ids(esp)
                for i in range(len(ev)):
                    work.append(ev[i])
            case .dict_lit(dsp):
                var dv = ast.view_dict_entries(dsp)
                for i in range(len(dv)):
                    if dv[i].key.is_valid():
                        work.append(dv[i].key)
                    if dv[i].value.is_valid():
                        work.append(dv[i].value)
            case .set_init_lit(dsp):
                var dv = ast.view_dict_entries(dsp)
                for i in range(len(dv)):
                    if dv[i].value.is_valid():
                        work.append(dv[i].value)
            case .slice_lit(a, b, c):
                if a.is_valid():
                    work.append(a)
                if b.is_valid():
                    work.append(b)
                if c.is_valid():
                    work.append(c)
            case .tstring_lit(isp, _):
                var iv = ast.view_interp_parts(isp)
                for i in range(len(iv)):
                    if iv[i].is_expr and iv[i].expr.is_valid():
                        work.append(iv[i].expr)
            case _:
                pass


def _mark_target_expr_assigned(
    target_e: ExprId,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    mut must_init: InitBitvectorState,
    mut may_live: InitBitvectorState,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    stmt_span: FileSpan,
    emit: Bool,
    is_overwrite: Bool,
    mut emitted_abandoned: Set[UInt64],
    hint_decl: DeclId = DeclId.INVALID,
):
    """Marks `x`, `x.f`, or `(a, b)` assigned/initialized; emits `E-LINEAR-ABANDONED`
    when overwriting a still-live linear slot/field.
    """
    if not target_e.is_valid() and not hint_decl.is_valid():
        return
    var ast_i = Int(cfg.ast_idx)
    if not target_e.is_valid():
        if case .some(pr) = layout.resolve_place_bits(
            cfg, dm.files.asts[ast_i], target_e, dm, phase3, hint_decl
        ):
            must_init.mark_range_bits(pr.start_bit, pr.end_bit, True)
            may_live.mark_range_bits(pr.start_bit, pr.end_bit, True)
        return
    var u = dm.files.asts[ast_i].unwrap_parens(target_e)
    if not u.is_valid():
        return
    var ek = dm.files.asts[ast_i].get_expr(u).kind
    match ek:
        case .discard_lit():
            return
        case .unary_op(uop, inner):
            if (
                uop == AstUnaryOp.var_pat
                or uop == AstUnaryOp.ref_pat
                or uop == AstUnaryOp.unpack_star
            ):
                _mark_target_expr_assigned(
                    inner,
                    cfg,
                    layout,
                    must_init,
                    may_live,
                    dm,
                    sealed,
                    diag,
                    eval_ctx,
                    phase3,
                    stmt_span,
                    emit,
                    False if (
                        uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat
                    ) else is_overwrite,
                    emitted_abandoned,
                    hint_decl,
                )
            return
        case .tuple_lit(esp) | .list_lit(esp):
            var ev = dm.files.asts[ast_i].view_expr_ids(esp)
            var elts = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elts.append(ev[i])
            for i in range(len(elts)):
                _mark_target_expr_assigned(
                    elts[i],
                    cfg,
                    layout,
                    must_init,
                    may_live,
                    dm,
                    sealed,
                    diag,
                    eval_ctx,
                    phase3,
                    stmt_span,
                    emit,
                    is_overwrite,
                    emitted_abandoned,
                )
            return
        case .decl_ref(_, _) | .attr_ref(_, _, _):
            if case .some(pr) = layout.resolve_place_bits(
                cfg, dm.files.asts[ast_i], u, dm, phase3, hint_decl
            ):
                var slot = layout.slots[pr.slot_idx].copy()
                var is_mut_param = (
                    slot.is_param and slot.convention == ArgConvention.mut
                )
                if (
                    is_overwrite
                    and emit
                    and (
                        slot.is_owned_obligation
                        or is_mut_param
                        or (slot.is_ref_binding and not slot.is_capture)
                    )
                    and may_live.is_any_present_range(pr.start_bit, pr.end_bit)
                ):
                    var check_tid = (
                        pr.place_type if pr.place_type.is_valid() else (
                            slot.type_id
                        )
                    )
                    var dres = evaluate_is_deinitable(
                        check_tid, dm, sealed, eval_ctx, cfg.fn_decl
                    )
                    if dres.verdict == TriBool.no:
                        var akey = (
                            UInt64(stmt_span.start_byte) << 16
                        ) | UInt64(pr.slot_idx)
                        if akey not in emitted_abandoned:
                            emitted_abandoned.add(akey)
                            _emit_linear_abandoned(
                                pr.place_name, dres, stmt_span, False, dm, diag
                            )
                must_init.mark_range_bits(pr.start_bit, pr.end_bit, True)
                may_live.mark_range_bits(pr.start_bit, pr.end_bit, True)
                if pr.is_field:
                    must_init.promote_whole_obj_if_all_leaves_present(slot)
                    may_live.promote_whole_obj_if_all_leaves_present(slot)
        case .subscript(base_e, _):
            # Indirect overwrite through stdlib `Pointer` / `Span` (`p[] = linear`,
            # `s[0] = linear`) abandons the live pointee (`08` §1.2 #4).
            # Deliberately excluded for `UnsafePointer` (may point to uninit storage).
            if is_overwrite and emit and cfg.file_id.is_valid():
                var bu = dm.files.asts[ast_i].unwrap_parens(base_e)
                if (
                    bu.is_valid()
                    and p3_expr_key(cfg.file_id, u) not in phase3.poisoned_exprs
                ):
                    var base_tid = TypeId.INVALID
                    if case .some(bcv) = phase3.typed_info.expr_cvalues.find(
                        p3_expr_key(cfg.file_id, bu)
                    ):
                        base_tid = _canon_tid_vs(dm, bcv.type_id)
                    var bk = std_type_kind(
                        dm, base_tid
                    ) if base_tid.is_valid() else StdSymbolKind.none
                    if bk == StdSymbolKind.pointer or bk == StdSymbolKind.span:
                        var elem_tid = TypeId.INVALID
                        if case .some(
                            ucv
                        ) = phase3.typed_info.expr_cvalues.find(
                            p3_expr_key(cfg.file_id, u)
                        ):
                            elem_tid = _canon_tid_vs(dm, ucv.type_id)
                        if not elem_tid.is_valid():
                            if case .struct_type(_, pspan) = (
                                dm.arenas.types.get(base_tid).kind
                            ):
                                var pv = dm.arenas.types.param_slice_view(pspan)
                                for pvi in range(len(pv)):
                                    var pe = pv[pvi]
                                    if pe.is_valid() and Int(pe.raw) < len(
                                        dm.arenas.param_exprs.nodes
                                    ):
                                        match dm.arenas.param_exprs.nodes[
                                            Int(pe.raw)
                                        ]:
                                            case (
                                                .type_param(t0, _)
                                                | .value(.type_val(t0))
                                                | .value(.singleton_val(t0))
                                            ):
                                                elem_tid = t0
                                                break
                                            case _:
                                                pass
                        if elem_tid.is_valid():
                            var dres = evaluate_is_deinitable(
                                elem_tid, dm, sealed, eval_ctx, cfg.fn_decl
                            )
                            if dres.verdict == TriBool.no:
                                var akey = (
                                    UInt64(stmt_span.start_byte) << 16
                                ) | UInt64(0xFFFC)
                                if akey not in emitted_abandoned:
                                    emitted_abandoned.add(akey)
                                    _emit_linear_abandoned(
                                        "", dres, stmt_span, False, dm, diag
                                    )
        case _:
            pass


def _simulate_finally_stmts_on_unwind(
    fin_stmts: List[StmtId],
    cfg: SemanticCFG,
    ast: FileAstArena,
    layout: FnLifetimeLayout,
    mut must_init: InitBitvectorState,
    mut may_live: InitBitvectorState,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
):
    """Lightweight simulation of enclosing `finally:` statements along an
    unwinding raising-call edge so linear variables consumed in `finally:` are
    NOT falsely diagnosed as abandoned (`08` §4.3 #2).
    """
    var work = List[StmtId]()
    for i in range(len(fin_stmts) - 1, -1, -1):
        work.append(fin_stmts[i])
    var steps = 0
    while len(work) > 0 and steps < 128:
        steps += 1
        var sid = work.pop()
        if not sid.is_valid():
            continue
        match ast.get_stmt(sid).kind:
            case .expr_stmt(e):
                _simulate_finally_expr(
                    e, cfg, ast, layout, must_init, may_live, dm, phase3
                )
            case .var_decl(_, _, _, init_e, _):
                if init_e.is_valid():
                    _simulate_finally_expr(
                        init_e,
                        cfg,
                        ast,
                        layout,
                        must_init,
                        may_live,
                        dm,
                        phase3,
                    )
            case .return_stmt(ret_e):
                if ret_e.is_valid():
                    _simulate_finally_expr(
                        ret_e, cfg, ast, layout, must_init, may_live, dm, phase3
                    )
            case _:
                pass


def _simulate_finally_expr(
    root_e: ExprId,
    cfg: SemanticCFG,
    ast: FileAstArena,
    layout: FnLifetimeLayout,
    mut must_init: InitBitvectorState,
    mut may_live: InitBitvectorState,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
):
    var work: List[ExprId] = [root_e]
    var steps = 0
    while len(work) > 0 and steps < 128:
        steps += 1
        var cur = ast.unwrap_parens(work.pop())
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case .unary_op(uop, inner):
                if uop == AstUnaryOp.transfer_caret:
                    if case .some(pr) = layout.resolve_place_bits(
                        cfg, ast, inner, dm, phase3
                    ):
                        must_init.mark_range_bits(
                            pr.start_bit, pr.end_bit, False
                        )
                        may_live.mark_range_bits(
                            pr.start_bit, pr.end_bit, False
                        )
                else:
                    work.append(inner)
            case .call(callee, asp):
                work.append(callee)
                var av = ast.view_call_args(asp)
                for i in range(len(av)):
                    work.append(av[i].value)
                var mlir_op = _classify_mlir_ownership_call(ast, cur, dm)
                if mlir_op[0] == 2 and mlir_op[1].is_valid():
                    if case .some(pr) = layout.resolve_place_bits(
                        cfg, ast, mlir_op[1], dm, phase3
                    ):
                        var dmode = DestroyMode.whole_obj_only if (
                            not pr.is_field
                            and _is_deinit_self_slot(layout.slots[pr.slot_idx])
                        ) else DestroyMode.full_range
                        must_init.mark_place_destroyed(
                            pr.start_bit, pr.end_bit, dmode
                        )
                        may_live.mark_place_destroyed(
                            pr.start_bit, pr.end_bit, dmode
                        )
            case .attr_ref(base, _, _):
                work.append(base)
            case .binary_op(_, l, r):
                work.append(l)
                work.append(r)
            case _:
                pass


def _check_exit_state(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    must_init: InitBitvectorState,
    may_live: InitBitvectorState,
    field_moved_slots: Set[Int],
    is_throw_exit: Bool,
    returned_slot: Int,
    exit_span: FileSpan,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut emitted_abandoned: Set[UInt64],
    mut emitted_out_uninit: Set[UInt64],
    mut emitted_partial_move: Set[UInt64],
    proven_deinit_slots: ImmSpan[Bool, _],
):
    """Checks `out` initialization, linear abandonment, and partial-move-out
    destructors at a function return, fallthrough, or unwinding throw exit.
    """
    if not must_init.is_reachable() and not may_live.is_reachable():
        return
    var eff_span = exit_span if exit_span.file.is_valid() else cfg.span

    for si in range(len(layout.slots)):
        var slot = layout.slots[si].copy()
        var sname = String(dm.arenas.interner.resolve_ref(slot.name_sym)) if (
            slot.name_sym != 0
        ) else String("")

        # 1. `ArgConvention.out` parameters (`out self` / named `out res`)
        if slot.is_param and slot.convention == ArgConvention.out:
            if not is_throw_exit:
                var tmp_must = must_init.copy()
                tmp_must.promote_whole_obj_if_all_leaves_present(slot)
                if not tmp_must.is_all_present(slot):
                    var okey = (UInt64(eff_span.start_byte) << 16) | UInt64(si)
                    if okey not in emitted_out_uninit:
                        emitted_out_uninit.add(okey)
                        if (
                            not slot.fields_span.is_empty()
                            and slot.name_sym == StringInterner.SYM_SELF
                        ):
                            var fds = layout.direct_fields(slot.fields_span)
                            var missing_f = String("")
                            for fi in range(len(fds)):
                                if not tmp_must.is_all_present_range(
                                    fds[fi].start_bit, fds[fi].end_bit
                                ):
                                    missing_f = String(
                                        dm.arenas.interner.resolve_ref(
                                            fds[fi].field_sym
                                        )
                                    )
                                    break
                            if missing_f.byte_length() > 0:
                                _ = diag.emit(
                                    "E-UNINIT-OUT-RETURN",
                                    eff_span,
                                    "field '"
                                    + missing_f
                                    + "' of 'self' is uninitialized at return",
                                )
                            else:
                                _ = diag.emit(
                                    "E-UNINIT-OUT-RETURN",
                                    eff_span,
                                    (
                                        "uninitialized 'out' argument 'self' at"
                                        " return"
                                    ),
                                )
                        else:
                            _ = diag.emit(
                                "E-UNINIT-OUT-RETURN",
                                eff_span,
                                "uninitialized 'out' argument '"
                                + sname
                                + "' at return",
                            )
            else:
                # Raising out of `__init__(out self)` (`08` §3.1 #2):
                # If `self` is ALREADY fully initialized and `Deinitable`, `Self.__del__`
                # runs on throw (e.g. `List.__init__` after `self = Self(capacity=length)`).
                # Otherwise, partially initialized `Deinitable` fields clean up fieldwise,
                # while already-initialized LINEAR fields MUST be consumed before `raise`!
                var self_whole_deinit_ok = False
                var tmp_must_t = must_init.copy()
                tmp_must_t.promote_whole_obj_if_all_leaves_present(slot)
                if tmp_must_t.is_all_present(slot):
                    var whole_dres = evaluate_is_deinitable(
                        slot.type_id, dm, sealed, eval_ctx, cfg.fn_decl
                    )
                    if whole_dres.verdict == TriBool.yes:
                        self_whole_deinit_ok = True
                if not self_whole_deinit_ok and not slot.fields_span.is_empty():
                    var fds = layout.direct_fields(slot.fields_span)
                    for fi in range(len(fds)):
                        if may_live.is_any_present_range(
                            fds[fi].start_bit, fds[fi].end_bit
                        ):
                            var fdres = evaluate_is_deinitable(
                                fds[fi].field_type,
                                dm,
                                sealed,
                                eval_ctx,
                                cfg.fn_decl,
                            )
                            if fdres.verdict == TriBool.no:
                                var fnm = String(
                                    dm.arenas.interner.resolve_ref(
                                        fds[fi].field_sym
                                    )
                                )
                                var akey = (
                                    UInt64(eff_span.start_byte) << 16
                                ) | UInt64(si * 64 + fi)
                                if akey not in emitted_abandoned:
                                    emitted_abandoned.add(akey)
                                    _emit_linear_abandoned(
                                        sname + "." + fnm,
                                        fdres,
                                        eff_span,
                                        True,
                                        dm,
                                        diag,
                                    )
            continue

        # 1b. `ArgConvention.mut` and mutable `ref[o]` parameters MUST remain
        # initialized on all exits (`08` §2, `R1-GAP-4c`).
        var is_mut_ref_param = (
            slot.is_param
            and slot.convention == ArgConvention.ref_arg
            and Int(slot.value_id) < len(cfg.values)
            and not cfg.values[Int(slot.value_id)].is_immutable
        )
        if (
            slot.is_param and slot.convention == ArgConvention.mut
        ) or is_mut_ref_param:
            var tmp_must = must_init.copy()
            tmp_must.promote_whole_obj_if_all_leaves_present(slot)
            if not tmp_must.is_all_present(slot):
                var okey = (UInt64(eff_span.start_byte) << 16) | UInt64(si)
                if okey not in emitted_out_uninit:
                    emitted_out_uninit.add(okey)
                    _ = diag.emit(
                        "E-UNINIT-OUT-RETURN",
                        eff_span,
                        "'" + sname + "' is uninitialized at return",
                    )
            continue

        if not slot.is_owned_obligation or si == returned_slot:
            continue

        # 2. `deinit self` method parameter: outer whole-object bit is consumed by
        #    convention; only unconsumed linear fields remain an error (`08` §2).
        if _is_deinit_self_slot(slot):
            if not slot.fields_span.is_empty():
                var fds = layout.direct_fields(slot.fields_span)
                for fi in range(len(fds)):
                    if may_live.is_any_present_range(
                        fds[fi].start_bit, fds[fi].end_bit
                    ):
                        var fdres = evaluate_is_deinitable(
                            fds[fi].field_type,
                            dm,
                            sealed,
                            eval_ctx,
                            cfg.fn_decl,
                        )
                        if fdres.verdict == TriBool.no:
                            var fnm = String(
                                dm.arenas.interner.resolve_ref(
                                    fds[fi].field_sym
                                )
                            )
                            var akey = (
                                UInt64(eff_span.start_byte) << 16
                            ) | UInt64(si * 64 + fi)
                            if akey not in emitted_abandoned:
                                emitted_abandoned.add(akey)
                                _emit_linear_abandoned(
                                    "self." + fnm,
                                    fdres,
                                    eff_span,
                                    is_throw_exit,
                                    dm,
                                    diag,
                                )
            continue

        if not may_live.is_any_present(slot):
            continue

        # 3. Owned linear value abandoned (`E-LINEAR-ABANDONED`):
        #    Emit strictly on `verdict == TriBool.no` (sound Rule E3: `unknown`
        #    / poisoned / unexpanded variadic never false-positives!).
        if si < len(proven_deinit_slots) and proven_deinit_slots[si]:
            continue
        var dres = evaluate_is_deinitable(
            slot.type_id, dm, sealed, eval_ctx, cfg.fn_decl
        )
        if dres.verdict == TriBool.no:
            var akey = (UInt64(eff_span.start_byte) << 16) | UInt64(si)
            if akey not in emitted_abandoned:
                emitted_abandoned.add(akey)
                _emit_linear_abandoned(
                    sname, dres, eff_span, is_throw_exit, dm, diag
                )
            continue

        # 4. Partial move-out destructor failure (`E-PARTIAL-MOVE-DTOR`, `08` §3.1 #2)
        if (
            si in field_moved_slots
            and not slot.fields_span.is_empty()
            and slot.end_bit > slot.start_bit + 1
            and may_live.is_whole_obj_present(slot)
            and not must_init.is_all_present(slot)
            and not is_std_type_kind(dm, slot.type_id, StdSymbolKind.optional)
        ):
            var triv = is_trivially_deinitable(
                slot.type_id, dm, sealed, eval_ctx, cfg.fn_decl
            )
            if triv == TriBool.no:
                var fds = layout.direct_fields(slot.fields_span)
                for fi in range(len(fds)):
                    if not must_init.is_all_present_range(
                        fds[fi].start_bit, fds[fi].end_bit
                    ):
                        var fnm = String(
                            dm.arenas.interner.resolve_ref(fds[fi].field_sym)
                        )
                        var pkey = (UInt64(eff_span.start_byte) << 16) | UInt64(
                            si
                        )
                        if pkey not in emitted_partial_move:
                            emitted_partial_move.add(pkey)
                            _ = diag.emit(
                                "E-PARTIAL-MOVE-DTOR",
                                eff_span,
                                "field '"
                                + fnm
                                + "' destroyed out of the middle of a value,"
                                " preventing the overall value from being"
                                " destroyed",
                            )
                        break


def _origin_root_decls(oid: OriginId, origins: OriginArena) -> List[DeclId]:
    """Collects leaf `param_decl_ref` `DeclId`s rooted inside `oid`."""
    var out = List[DeclId]()
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return out^
    var work: List[OriginId] = [oid]
    var seen = Set[OriginId]()
    while len(work) > 0:
        var cur = work.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= Int(origins.count())
            or cur in seen
        ):
            continue
        seen.add(cur)
        match origins.get(cur):
            case .param_decl_ref(d, _):
                if d.is_valid():
                    out.append(d)
            case .origin_mut_cast(_, inner):
                work.append(inner)
            case .origin_field(base, _, _, _):
                work.append(base)
            case .origin_element(base, _, _):
                work.append(base)
            case .interior_origin(base, _, _):
                work.append(base)
            case .origin_subtree(base, _):
                work.append(base)
            case .origin_union(span, _):
                var ops = origins.snapshot_union_ids(span)
                for i in range(len(ops)):
                    work.append(ops[i])
            case _:
                pass
    return out^


def _collect_op_referenced_borrow_slots(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    borrow_owners: List[Set[Int]],
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Set[Int]:
    """Collects borrow-carrying slot indices directly referenced in `op`."""
    var ast_i = Int(cfg.ast_idx)
    var bslots = Set[Int]()
    var seeds = List[ExprId]()
    if op.kind == CfgOpKind.var_decl or op.kind == CfgOpKind.rebind:
        if op.rhs_expr.is_valid():
            seeds.append(op.rhs_expr)
    else:
        if op.expr_id.is_valid():
            seeds.append(op.expr_id)
        if op.target_expr.is_valid() and op.target_expr != op.expr_id:
            seeds.append(op.target_expr)
        if op.rhs_expr.is_valid() and op.rhs_expr != op.expr_id:
            seeds.append(op.rhs_expr)

    var ework = List[ExprId]()
    for i in range(len(seeds)):
        ework.append(seeds[i])
    var steps = 0
    while len(ework) > 0 and steps < 128:
        steps += 1
        var cur = dm.files.asts[ast_i].unwrap_parens(ework.pop())
        if not cur.is_valid():
            continue
        var en = dm.files.asts[ast_i].get_expr(cur)
        match en.kind:
            case .decl_ref(sym, _):
                var rd = DeclId.INVALID
                if cfg.file_id.is_valid():
                    rd = phase3.typed_info.expr_ref_decls.find(
                        p3_expr_key(cfg.file_id, cur)
                    ).or_else(DeclId.INVALID)
                if case .some(si) = layout.find_slot_for_decl_or_sym(
                    rd, sym, en.span
                ):
                    if (
                        si >= 0
                        and si < len(borrow_owners)
                        and len(borrow_owners[si]) > 0
                    ):
                        bslots.add(si)
            case .call(callee, asp):
                ework.append(callee)
                var av = dm.files.asts[ast_i].view_call_args(asp)
                for i in range(len(av)):
                    ework.append(av[i].value)
            case .subscript(base, asp):
                ework.append(base)
                var av = dm.files.asts[ast_i].view_call_args(asp)
                for i in range(len(av)):
                    ework.append(av[i].value)
            case .attr_ref(base, _, _):
                ework.append(base)
            case .binary_op(_, l, r):
                ework.append(l)
                ework.append(r)
            case .unary_op(uop, inner):
                if uop != AstUnaryOp.comptime_expr:
                    ework.append(inner)
            case _:
                pass
    return bslots^


def _collect_op_read_value_slots(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Set[Int]:
    """Collects all variable slot indices read by `op` (for backward liveness & `#7759`).
    """
    var ast_i = Int(cfg.ast_idx)
    var rslots = Set[Int]()
    var seeds = List[ExprId]()
    if op.kind == CfgOpKind.var_decl or op.kind == CfgOpKind.rebind:
        if op.rhs_expr.is_valid():
            seeds.append(op.rhs_expr)
    elif op.kind == CfgOpKind.assign:
        if op.rhs_expr.is_valid():
            seeds.append(op.rhs_expr)
        # Compound assignments (`a.x += 1`, `a += 1`) also read their target.
        var eu = dm.files.asts[ast_i].unwrap_parens(op.expr_id)
        if eu.is_valid():
            if case .binary_op(bop, _, _) = (
                dm.files.asts[ast_i].get_expr(eu).kind
            ):
                if _is_compound_assign_op(bop) and op.target_expr.is_valid():
                    seeds.append(op.target_expr)
    else:
        if op.expr_id.is_valid():
            seeds.append(op.expr_id)
        if op.target_expr.is_valid() and op.target_expr != op.expr_id:
            seeds.append(op.target_expr)
        if op.rhs_expr.is_valid() and op.rhs_expr != op.expr_id:
            seeds.append(op.rhs_expr)

    var ework = List[ExprId]()
    for i in range(len(seeds)):
        ework.append(seeds[i])
    var steps = 0
    while len(ework) > 0 and steps < 128:
        steps += 1
        var cur = dm.files.asts[ast_i].unwrap_parens(ework.pop())
        if not cur.is_valid():
            continue
        var en = dm.files.asts[ast_i].get_expr(cur)
        match en.kind:
            case .decl_ref(sym, _):
                var rd = DeclId.INVALID
                if cfg.file_id.is_valid():
                    rd = phase3.typed_info.expr_ref_decls.find(
                        p3_expr_key(cfg.file_id, cur)
                    ).or_else(DeclId.INVALID)
                if case .some(si) = layout.find_slot_for_decl_or_sym(
                    rd, sym, en.span
                ):
                    if si >= 0 and si < len(layout.slots):
                        rslots.add(si)
            case .call(callee, asp):
                ework.append(callee)
                var av = dm.files.asts[ast_i].view_call_args(asp)
                for i in range(len(av)):
                    ework.append(av[i].value)
            case .subscript(base, asp):
                ework.append(base)
                var av = dm.files.asts[ast_i].view_call_args(asp)
                for i in range(len(av)):
                    ework.append(av[i].value)
            case .attr_ref(base, _, _):
                ework.append(base)
            case .binary_op(_, l, r):
                ework.append(l)
                ework.append(r)
            case .unary_op(uop, inner):
                if uop != AstUnaryOp.comptime_expr:
                    ework.append(inner)
            case .tuple_lit(esp) | .list_lit(esp):
                var ev = dm.files.asts[ast_i].view_expr_ids(esp)
                for i in range(len(ev)):
                    ework.append(ev[i])
            case _:
                pass
    return rslots^


def _collect_expr_read_slots_term(
    expr_id: ExprId,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    mut out: Set[Int],
):
    if not expr_id.is_valid():
        return
    var ast_i = Int(cfg.ast_idx)
    var ework: List[ExprId] = [expr_id]
    var steps = 0
    while len(ework) > 0 and steps < 128:
        steps += 1
        var cur = dm.files.asts[ast_i].unwrap_parens(ework.pop())
        if not cur.is_valid():
            continue
        var en = dm.files.asts[ast_i].get_expr(cur)
        match en.kind:
            case .decl_ref(sym, _):
                var rd = DeclId.INVALID
                if cfg.file_id.is_valid():
                    rd = phase3.typed_info.expr_ref_decls.find(
                        p3_expr_key(cfg.file_id, cur)
                    ).or_else(DeclId.INVALID)
                if case .some(si) = layout.find_slot_for_decl_or_sym(
                    rd, sym, en.span
                ):
                    if si >= 0 and si < len(layout.slots):
                        out.add(si)
            case .call(callee, asp):
                ework.append(callee)
                var av = dm.files.asts[ast_i].view_call_args(asp)
                for i in range(len(av)):
                    ework.append(av[i].value)
            case .subscript(base, asp):
                ework.append(base)
                var av = dm.files.asts[ast_i].view_call_args(asp)
                for i in range(len(av)):
                    ework.append(av[i].value)
            case .attr_ref(base, _, _):
                ework.append(base)
            case .binary_op(_, l, r):
                ework.append(l)
                ework.append(r)
            case .unary_op(uop, inner):
                if uop != AstUnaryOp.comptime_expr:
                    ework.append(inner)
            case .tuple_lit(esp) | .list_lit(esp):
                var ev = dm.files.asts[ast_i].view_expr_ids(esp)
                for i in range(len(ev)):
                    ework.append(ev[i])
            case .chained_cmp(ops_sp, _):
                var ov = dm.files.asts[ast_i].view_expr_ids(ops_sp)
                for i in range(len(ov)):
                    ework.append(ov[i])
            case .if_else(cond_e, then_e, else_e):
                ework.append(cond_e)
                ework.append(then_e)
                ework.append(else_e)
            case _:
                pass


struct _ReverseAsapTables(Movable):
    var borrow_owners: List[Set[Int]]
    var op_used_borrows: List[Set[Int]]
    var op_read_slots: List[Set[Int]]
    var op_extra_owners: List[Set[Int]]
    var op_direct_slot: List[Int]
    var op_is_field_store: List[Bool]
    var op_transfer_slot: List[Int]
    var slot_def_stmt: List[StmtId]
    var slot_def_block: List[CfgBlockId]

    def __init__(out self, n_slots: Int, n_ops: Int):
        self.borrow_owners = List[Set[Int]](capacity=n_slots)
        self.op_used_borrows = List[Set[Int]](capacity=n_ops)
        self.op_read_slots = List[Set[Int]](capacity=n_ops)
        self.op_extra_owners = List[Set[Int]](capacity=n_ops)
        self.op_direct_slot = List[Int](capacity=n_ops)
        self.op_is_field_store = List[Bool](capacity=n_ops)
        self.op_transfer_slot = List[Int](capacity=n_ops)
        self.slot_def_stmt = List[StmtId](length=n_slots, fill=StmtId.INVALID)
        self.slot_def_block = List[CfgBlockId](
            length=n_slots, fill=CfgBlockId.INVALID
        )


struct _ReverseAsapFixpoint(Movable):
    var b_in: List[List[Bool]]
    var b_out: List[List[Bool]]
    var v_in: List[List[Bool]]
    var v_out: List[List[Bool]]
    var block_term_used_borrows: List[Set[Int]]

    def __init__(out self, n_blocks: Int):
        self.b_in = List[List[Bool]](capacity=n_blocks)
        self.b_out = List[List[Bool]](capacity=n_blocks)
        self.v_in = List[List[Bool]](capacity=n_blocks)
        self.v_out = List[List[Bool]](capacity=n_blocks)
        self.block_term_used_borrows = List[Set[Int]](capacity=n_blocks)


@inline(.never)
def _build_reverse_asap_tables(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    extra_origin_uses: Dict[CfgOpId, List[CfgValueId]],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
) -> _ReverseAsapTables:
    var ast_i = Int(cfg.ast_idx)
    var n_slots = len(layout.slots)
    var n_ops = len(cfg.ops)
    var tbl = _ReverseAsapTables(n_slots, n_ops)

    # 1. Precompute `borrow_owners[b]` = owner slots strictly borrowed by slot `b`
    for si in range(n_slots):
        var owners = Set[Int]()
        var sl = layout.slots[si].copy()
        if sl.is_ref_binding and Int(sl.value_id) < len(cfg.values):
            var ro = cfg.values[Int(sl.value_id)].origin_id
            if ro.is_valid():
                var rds = _origin_root_decls(ro, origins)
                for ri in range(len(rds)):
                    if case .some(osi) = layout.decl_to_slot.find(rds[ri]):
                        if osi != si:
                            owners.add(osi)
        if sl.type_id.is_valid():
            var embs = collect_embedded_origins(sl.type_id, dm, origins)
            for ei in range(len(embs)):
                var rds = _origin_root_decls(embs[ei], origins)
                for ri in range(len(rds)):
                    if case .some(osi) = layout.decl_to_slot.find(rds[ri]):
                        if osi != si:
                            owners.add(osi)
        tbl.borrow_owners.append(owners^)

    # 2. Precompute per-op borrow uses, read slots, field-store flags, definitions, and transfers
    for oi in range(n_ops):
        ref op = cfg.ops[oi]
        tbl.op_used_borrows.append(
            _collect_op_referenced_borrow_slots(
                op, cfg, layout, tbl.borrow_owners, dm, phase3
            )
        )
        tbl.op_read_slots.append(
            _collect_op_read_value_slots(op, cfg, layout, dm, phase3)
        )
        var ex_o = Set[Int]()
        if case .some(vids) = extra_origin_uses.find(op.id):
            for i in range(len(vids)):
                var vi = Int(vids[i].raw)
                if vi >= 0 and vi < n_slots:
                    ex_o.add(vi)
        tbl.op_extra_owners.append(ex_o^)
        var dslot = -1
        var is_fstore = False
        if op.kind == CfgOpKind.assign and op.target_expr.is_valid():
            if case .some(pr) = layout.resolve_place_bits(
                cfg, dm.files.asts[ast_i], op.target_expr, dm, phase3
            ):
                dslot = pr.slot_idx
                if pr.is_field:
                    is_fstore = True
        if dslot < 0 and op.target_decl.is_valid():
            if case .some(si) = layout.decl_to_slot.find(op.target_decl):
                dslot = si
        elif dslot < 0 and op.target_expr.is_valid():
            if case .some(pr) = layout.resolve_place_bits(
                cfg, dm.files.asts[ast_i], op.target_expr, dm, phase3
            ):
                dslot = pr.slot_idx
        tbl.op_direct_slot.append(dslot)
        tbl.op_is_field_store.append(is_fstore)
        if (
            (op.kind == CfgOpKind.var_decl or op.kind == CfgOpKind.rebind)
            and dslot >= 0
            and dslot < n_slots
        ):
            if op.stmt_id.is_valid():
                tbl.slot_def_stmt[dslot] = op.stmt_id
            if op.block.is_valid() and not tbl.slot_def_block[dslot].is_valid():
                tbl.slot_def_block[dslot] = op.block
        var tslot = -1
        if op.kind == CfgOpKind.transfer and op.target_expr.is_valid():
            var tu = dm.files.asts[ast_i].unwrap_parens(op.expr_id)
            if not (tu.is_valid() and tu in cfg.match_scrutinee_transfers):
                if case .some(pr) = layout.resolve_place_bits(
                    cfg, dm.files.asts[ast_i], op.target_expr, dm, phase3
                ):
                    if not pr.is_field:
                        tslot = pr.slot_idx
        tbl.op_transfer_slot.append(tslot)

    return tbl^


@inline(.never)
def _run_reverse_asap_fixpoint(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    tbl: _ReverseAsapTables,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> _ReverseAsapFixpoint:
    # 3. Backward fixpoint over borrow slots `b` AND whole-value liveness (`#7759`)
    var n_blocks = len(cfg.blocks)
    var n_slots = len(layout.slots)
    var fp = _ReverseAsapFixpoint(n_blocks)
    var term_reads = List[Set[Int]](capacity=n_blocks)
    for bi in range(n_blocks):
        fp.b_in.append(List[Bool](length=n_slots, fill=False))
        fp.b_out.append(List[Bool](length=n_slots, fill=False))
        fp.v_in.append(List[Bool](length=n_slots, fill=False))
        fp.v_out.append(List[Bool](length=n_slots, fill=False))
        var tr = Set[Int]()
        match cfg.blocks[bi].term:
            case .cond_branch(ce, _, _):
                _collect_expr_read_slots_term(ce, cfg, layout, dm, phase3, tr)
            case .switch_branch(se, _):
                _collect_expr_read_slots_term(se, cfg, layout, dm, phase3, tr)
            case .ret(re, _):
                _collect_expr_read_slots_term(re, cfg, layout, dm, phase3, tr)
            case .raise_exc(ee, _, _):
                _collect_expr_read_slots_term(ee, cfg, layout, dm, phase3, tr)
            case _:
                pass
        var t_borrows = Set[Int]()
        for trs in tr:
            if (
                trs >= 0
                and trs < len(tbl.borrow_owners)
                and len(tbl.borrow_owners[trs]) > 0
            ):
                t_borrows.add(trs)
        term_reads.append(tr^)
        fp.block_term_used_borrows.append(t_borrows^)

    var rpo_len = len(cfg.dom.rpo_order)
    var changed = True
    var iter = 0
    while changed and iter < MAX_VALUE_SEMA_DATAFLOW_ITERS:
        changed = False
        iter += 1
        for ri in range(rpo_len - 1, -1, -1):
            var bb = cfg.dom.rpo_order[ri]
            var bi = Int(bb.raw)
            var out_v = List[Bool](length=n_slots, fill=False)
            var out_val = List[Bool](length=n_slots, fill=False)
            ref succs = cfg.blocks[bi].succs
            for si in range(len(succs)):
                var sbi = Int(succs[si].raw)
                if sbi < n_blocks and cfg.blocks[sbi].is_reachable:
                    for k in range(n_slots):
                        if fp.b_in[sbi][k]:
                            out_v[k] = True
                        if fp.v_in[sbi][k]:
                            out_val[k] = True
            var cur_v = out_v.copy()
            var cur_val = out_val.copy()
            for trs in term_reads[bi]:
                if trs >= 0 and trs < n_slots:
                    cur_val[trs] = True
            for tb in fp.block_term_used_borrows[bi]:
                if tb >= 0 and tb < n_slots:
                    cur_v[tb] = True
                    cur_val[tb] = True
                    for o in tbl.borrow_owners[tb]:
                        if o >= 0 and o < n_slots:
                            cur_val[o] = True
            ref bops = cfg.blocks[bi].ops
            for oi in range(len(bops) - 1, -1, -1):
                var op_i = Int(bops[oi].raw)
                var ds = tbl.op_direct_slot[op_i]
                var kind = cfg.ops[op_i].kind
                if kind == CfgOpKind.var_decl or kind == CfgOpKind.rebind:
                    if ds >= 0 and ds < n_slots:
                        cur_v[ds] = False
                        cur_val[ds] = False
                elif kind == CfgOpKind.assign:
                    if ds >= 0 and ds < n_slots:
                        if tbl.op_is_field_store[op_i]:
                            # `#7759` (`CheckLifetimes.cpp:6028-6034`):
                            # A field store (`v.field = x`) uses the containing
                            # value `v` (like `computeAccessPathForMaxUnconsumedField`),
                            # keeping `v` live across loop back-edges rather than
                            # killing `v` and destroying it every iteration.
                            cur_val[ds] = True
                        else:
                            # Whole-variable assignment (`v = new_val`) redefines `v`
                            # unless it is a compound assignment (handled via op_read_slots).
                            cur_val[ds] = False
                for b in tbl.op_used_borrows[op_i]:
                    if b >= 0 and b < n_slots:
                        cur_v[b] = True
                        cur_val[b] = True
                        for o in tbl.borrow_owners[b]:
                            if o >= 0 and o < n_slots:
                                cur_val[o] = True
                for rs in tbl.op_read_slots[op_i]:
                    if rs >= 0 and rs < n_slots:
                        cur_val[rs] = True
                for eo in tbl.op_extra_owners[op_i]:
                    if eo >= 0 and eo < n_slots:
                        cur_val[eo] = True
                var ts_l = tbl.op_transfer_slot[op_i]
                if ts_l >= 0 and ts_l < n_slots:
                    cur_val[ts_l] = True
            var diff = False
            for k in range(n_slots):
                if (
                    cur_v[k] != fp.b_in[bi][k]
                    or out_v[k] != fp.b_out[bi][k]
                    or cur_val[k] != fp.v_in[bi][k]
                    or out_val[k] != fp.v_out[bi][k]
                ):
                    diff = True
                    break
            if diff:
                fp.b_in[bi] = cur_v^
                fp.b_out[bi] = out_v^
                fp.v_in[bi] = cur_val^
                fp.v_out[bi] = out_val^
                changed = True
    return fp^


@inline(.never)
def _collect_loop_live_backedge_values(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    tbl: _ReverseAsapTables,
    fp: _ReverseAsapFixpoint,
    mut loop_live_backedge_values: Set[CfgValueId],
    mut loop_exit_destroy_blocks: Dict[CfgValueId, CfgBlockId],
):
    # 3b. `#7759`: Identify natural loops from back-edges (`hdr` dominates `src`),
    #     record values kept live across the back-edge, and schedule single
    #     destruction on loop-exit blocks where the value is dead after exit.
    var n_blocks = len(cfg.blocks)
    var n_slots = len(layout.slots)
    var loop_headers = List[List[Int]](capacity=n_blocks)
    for _ in range(n_blocks):
        loop_headers.append(List[Int]())
    for bi in range(n_blocks):
        if not cfg.blocks[bi].is_reachable:
            continue
        ref succs = cfg.blocks[bi].succs
        for si in range(len(succs)):
            var sbi = Int(succs[si].raw)
            if sbi < n_blocks and cfg.dom.dominates_block(
                CfgBlockId(UInt32(sbi)), CfgBlockId(UInt32(bi))
            ):
                loop_headers[sbi].append(bi)

    for hdr_i in range(n_blocks):
        if len(loop_headers[hdr_i]) == 0:
            continue
        var loop_blocks = Set[Int]()
        loop_blocks.add(hdr_i)
        var lwork = List[Int]()
        for bi_idx in range(len(loop_headers[hdr_i])):
            var src_i = loop_headers[hdr_i][bi_idx]
            if src_i not in loop_blocks:
                loop_blocks.add(src_i)
                lwork.append(src_i)
        while len(lwork) > 0:
            var cur_b = lwork.pop()
            ref preds = cfg.blocks[cur_b].preds
            for pi in range(len(preds)):
                var pbi = Int(preds[pi].raw)
                if pbi < n_blocks and pbi not in loop_blocks:
                    loop_blocks.add(pbi)
                    lwork.append(pbi)

        var exit_blocks = List[Int]()
        var seen_exit = Set[Int]()
        for lb in loop_blocks:
            ref succs = cfg.blocks[lb].succs
            for si in range(len(succs)):
                var sbi = Int(succs[si].raw)
                if (
                    sbi < n_blocks
                    and cfg.blocks[sbi].is_reachable
                    and sbi not in loop_blocks
                    and sbi not in seen_exit
                ):
                    seen_exit.add(sbi)
                    exit_blocks.append(sbi)

        for sl_i in range(n_slots):
            if not fp.v_in[hdr_i][sl_i]:
                continue
            var def_b = tbl.slot_def_block[sl_i]
            var defined_in_loop = (
                def_b.is_valid() and Int(def_b.raw) in loop_blocks
            )
            if defined_in_loop:
                continue
            var vid = CfgValueId(layout.slots[sl_i].value_id)
            loop_live_backedge_values.add(vid)
            for ei in range(len(exit_blocks)):
                var ex_i = exit_blocks[ei]
                if not fp.v_in[ex_i][sl_i]:
                    if vid not in loop_exit_destroy_blocks:
                        loop_exit_destroy_blocks[vid] = CfgBlockId(UInt32(ex_i))
                    break


@inline(.never)
def _emit_reverse_asap_results(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    tbl: _ReverseAsapTables,
    fp: _ReverseAsapFixpoint,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    emit_diags: Bool,
    mut asap_last_use: Dict[CfgValueId, CfgOpId],
):
    # 4. Final pass: record borrow-extended ASAP last-use points & diagnose transfer-while-borrowed
    var n_slots = len(layout.slots)
    var rpo_len = len(cfg.dom.rpo_order)
    var reported_move_borrow = Set[UInt64]()
    for ri in range(rpo_len - 1, -1, -1):
        var bb = cfg.dom.rpo_order[ri]
        var bi = Int(bb.raw)
        var live_b = fp.b_out[bi].copy()
        ref bops = cfg.blocks[bi].ops
        var term_anchor_op = (
            bops[len(bops) - 1] if len(bops) > 0 else CfgOpId.INVALID
        )
        for tb in fp.block_term_used_borrows[bi]:
            if tb >= 0 and tb < n_slots:
                live_b[tb] = True
                if term_anchor_op.is_valid():
                    var b_vid = CfgValueId(layout.slots[tb].value_id)
                    if b_vid not in asap_last_use:
                        asap_last_use[b_vid] = term_anchor_op
                    for o in tbl.borrow_owners[tb]:
                        if o >= 0 and o < n_slots:
                            var o_vid = CfgValueId(layout.slots[o].value_id)
                            if o_vid not in asap_last_use:
                                asap_last_use[o_vid] = term_anchor_op
        for oi in range(len(bops) - 1, -1, -1):
            var op_id = bops[oi]
            var op_i = Int(op_id.raw)
            ref op = cfg.ops[op_i]
            var ts = tbl.op_transfer_slot[op_i]
            # Check explicit `x^` while any pre-existing borrow slot `b` borrowing `x` is still live!
            if (
                emit_diags
                and ts >= 0
                and ts < n_slots
                and op.expr_id.is_valid()
                and not (
                    cfg.file_id.is_valid()
                    and p3_expr_key(cfg.file_id, op.expr_id)
                    in phase3.poisoned_exprs
                )
            ):
                var borrowed_after = False
                for b in range(n_slots):
                    if (
                        live_b[b]
                        and b != ts
                        and ts in tbl.borrow_owners[b]
                        and (
                            not op.stmt_id.is_valid()
                            or tbl.slot_def_stmt[b] != op.stmt_id
                        )
                    ):
                        borrowed_after = True
                        break
                if borrowed_after:
                    var sl = layout.slots[ts].copy()
                    if not sl.is_ref_binding and sl.is_owned_obligation:
                        var mkey = (UInt64(op.span.start_byte) << 16) | UInt64(
                            ts
                        )
                        if mkey not in reported_move_borrow:
                            reported_move_borrow.add(mkey)
                            var snm = String(
                                dm.arenas.interner.resolve_ref(sl.name_sym)
                            )
                            _ = diag.emit(
                                "E-UNINIT-READ",
                                op.span,
                                "cannot transfer '"
                                + snm
                                + "' while it is still borrowed",
                            )

            # Record borrow-extended ASAP last-use op (first encounter going bottom-up!)
            for o in tbl.op_extra_owners[op_i]:
                if o >= 0 and o < n_slots:
                    var vid = CfgValueId(layout.slots[o].value_id)
                    if vid not in asap_last_use:
                        asap_last_use[vid] = op_id
            for b in tbl.op_used_borrows[op_i]:
                if b >= 0 and b < n_slots:
                    for o in tbl.borrow_owners[b]:
                        if o >= 0 and o < n_slots:
                            var vid = CfgValueId(layout.slots[o].value_id)
                            if vid not in asap_last_use:
                                asap_last_use[vid] = op_id
            var ds = tbl.op_direct_slot[op_i]
            if ds >= 0 and ds < n_slots:
                var vid = CfgValueId(layout.slots[ds].value_id)
                if vid not in asap_last_use:
                    asap_last_use[vid] = op_id
                if op.kind == CfgOpKind.var_decl or op.kind == CfgOpKind.rebind:
                    live_b[ds] = False
            for b in tbl.op_used_borrows[op_i]:
                if b >= 0 and b < n_slots:
                    live_b[b] = True
            if ts >= 0 and ts < n_slots:
                var vid = CfgValueId(layout.slots[ts].value_id)
                if vid not in asap_last_use:
                    asap_last_use[vid] = op_id


def _run_reverse_asap_and_borrow_check(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    extra_origin_uses: Dict[CfgOpId, List[CfgValueId]],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    emit_diags: Bool,
) -> Tuple[
    Dict[CfgValueId, CfgOpId], Set[CfgValueId], Dict[CfgValueId, CfgBlockId]
]:
    """Reverse-walk ASAP `__deinit__`, borrow-extension pass (`08` §3.3), and
    `#7759` loop field-store single-destruction liveness (`CheckLifetimes.cpp:6028-6034`).
    """
    var asap_last_use = Dict[CfgValueId, CfgOpId]()
    var loop_live_backedge_values = Set[CfgValueId]()
    var loop_exit_destroy_blocks = Dict[CfgValueId, CfgBlockId]()
    if len(cfg.blocks) == 0 or len(layout.slots) == 0:
        return (
            asap_last_use^,
            loop_live_backedge_values^,
            loop_exit_destroy_blocks^,
        )
    var tbl = _build_reverse_asap_tables(
        cfg, layout, extra_origin_uses, dm, origins, phase3
    )
    var fp = _run_reverse_asap_fixpoint(cfg, layout, tbl, dm, phase3)
    _collect_loop_live_backedge_values(
        cfg,
        layout,
        tbl,
        fp,
        loop_live_backedge_values,
        loop_exit_destroy_blocks,
    )
    _emit_reverse_asap_results(
        cfg, layout, tbl, fp, dm, diag, phase3, emit_diags, asap_last_use
    )
    return (
        asap_last_use^,
        loop_live_backedge_values^,
        loop_exit_destroy_blocks^,
    )


def _type_converts_to_std_error(
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    enc_decl: DeclId = DeclId.INVALID,
) -> Bool:
    """True if `tid` is stdlib `Error` or implicitly convertible to `Error` (`08` §4.3 #1).
    """
    var ct = _canon_tid_vs(dm, tid)
    if not ct.is_valid() or dm.arenas.types.is_error_type(ct):
        return True
    match dm.arenas.types.get(ct).kind:
        case (
            .none_type()
            | .never_type()
            | .type_type()
            | .non_struct_type()
            | .mlir_opaque_type(_)
            | .mlir_deferred_type(_)
            | .string_type()
        ):
            return True
        case _:
            pass
    var ck = std_type_kind(dm, ct)
    if ck == StdSymbolKind.error or StdSymbols.is_string_kind(ck):
        return True
    if case .some(wr_tid) = lookup_std_trait_type_const(
        dm, sealed, StdSymbolKind.writable
    ):
        var q = query_trait_conformance_const(
            dm, eval_ctx, ct, wr_tid, sealed, enc_decl
        )
        if q.verdict == TriBool.yes:
            return True
    return False


def _collect_try_body_local_decls(
    body_span: SliceSpan,
    cfg: SemanticCFG,
    ast: FileAstArena,
    phase3: Phase3Summary,
) -> Tuple[Set[DeclId], Set[UInt32]]:
    """Collects `(decl_ids, name_syms)` of variables declared inside a `try:` body.
    """
    var decls = Set[DeclId]()
    var syms = Set[UInt32]()
    var swork = List[StmtId]()
    var bsv = ast.view_stmt_ids(body_span)
    for i in range(len(bsv)):
        swork.append(bsv[i])
    var steps = 0
    while len(swork) > 0 and steps < 512:
        steps += 1
        var sid = swork.pop()
        if not sid.is_valid():
            continue
        var snode = ast.get_stmt(sid)
        match snode.kind:
            case .var_decl(_, target_e, _, _, _):
                if target_e.is_valid():
                    var tu = ast.unwrap_parens(target_e)
                    if tu.is_valid():
                        if case .decl_ref(tsym, _) = ast.get_expr(tu).kind:
                            syms.add(tsym)
                            if cfg.file_id.is_valid():
                                if case .some(rd) = (
                                    phase3.typed_info.expr_ref_decls.find(
                                        p3_expr_key(cfg.file_id, tu)
                                    )
                                ):
                                    decls.add(rd)
                # Also match against `cfg.values` by exact span
                for vi in range(len(cfg.values)):
                    ref vm = cfg.values[vi]
                    if (
                        not vm.is_param
                        and not vm.is_capture
                        and vm.span.file == snode.span.file
                        and vm.span.start_byte == snode.span.start_byte
                    ):
                        if vm.decl_id.is_valid():
                            decls.add(vm.decl_id)
                        if vm.name_sym != 0:
                            syms.add(vm.name_sym)
            case .if_stmt(arms_sp, else_sp, _):
                var av = ast.view_if_arms(arms_sp)
                for i in range(len(av)):
                    var ab = ast.view_stmt_ids(av[i].body)
                    for j in range(len(ab)):
                        swork.append(ab[j])
                var eb = ast.view_stmt_ids(else_sp)
                for j in range(len(eb)):
                    swork.append(eb[j])
            case .while_stmt(_, bsp, esp) | .for_stmt(_, _, bsp, esp, _):
                var bb = ast.view_stmt_ids(bsp)
                for j in range(len(bb)):
                    swork.append(bb[j])
                var eb = ast.view_stmt_ids(esp)
                for j in range(len(eb)):
                    swork.append(eb[j])
            case .match_stmt(_, csp, _):
                var cv = ast.view_match_cases(csp)
                for i in range(len(cv)):
                    var cb = ast.view_stmt_ids(cv[i].body)
                    for j in range(len(cb)):
                        swork.append(cb[j])
            case .with_stmt(_, bsp):
                var wb = ast.view_stmt_ids(bsp)
                for j in range(len(wb)):
                    swork.append(wb[j])
            case _:
                pass
    return (decls^, syms^)


def _region_is_descendant_of(
    cfg: SemanticCFG, region: UInt32, ancestor: UInt32
) -> Bool:
    var cur = region
    var steps = 0
    while steps < 64:
        if cur == ancestor:
            return True
        if cur == 0 or Int(cur) >= len(cfg.region_parent_region):
            return False
        var p = cfg.region_parent_region[Int(cur)]
        if p == cur:
            return False
        cur = p
        steps += 1
    return False


def _simulate_enclosing_with_exits_on_unwind(
    cfg: SemanticCFG,
    br: UInt32,
    stop_try_region: Optional[UInt32],
    layout: FnLifetimeLayout,
    mut must_init: InitBitvectorState,
    mut may_live: InitBitvectorState,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
):
    """Simulates consuming `__exit__(var/deinit self, ...)` for enclosing `with`
    statements along an unwinding raising-call edge so linear context managers
    are not falsely reported as abandoned (`E-LINEAR-ABANDONED`).
    """
    if len(cfg.with_metas) == 0 or not cfg.file_id.is_valid():
        return
    if Int(cfg.ast_idx) >= len(dm.files.asts):
        return
    for wmi in range(len(cfg.with_metas) - 1, -1, -1):
        ref wm = cfg.with_metas[wmi]
        if not _region_is_descendant_of(cfg, br, wm.with_region):
            continue
        if case .some(stop_r) = stop_try_region:
            if not _region_is_descendant_of(cfg, wm.with_region, stop_r):
                continue
        if case .some(rwi) = phase3.typed_info.resolved_with_info.find(
            p3_stmt_key(cfg.file_id, wm.with_stmt)
        ):
            for wi in range(len(rwi.items) - 1, -1, -1):
                ref it = rwi.items[wi]
                if not it.has_exit or not it.context_is_lvalue:
                    continue
                if not it.context_expr.is_valid():
                    continue
                var unwind_conv = (
                    it.exit_err_self_conv if it.exit_err_decl.is_valid() else (
                        it.exit_self_conv
                    )
                )
                if (
                    unwind_conv != ArgConvention.owned_var
                    and unwind_conv != ArgConvention.deinit_arg
                ):
                    continue
                var pr_opt = layout.resolve_place_bits(
                    cfg,
                    dm.files.asts[Int(cfg.ast_idx)],
                    it.context_expr,
                    dm,
                    phase3,
                )
                if case .some(pr) = pr_opt:
                    if _deinit_arg_consumes_place(
                        False,
                        pr.place_type,
                        dm,
                        sealed,
                        eval_ctx,
                        cfg.fn_decl,
                    ):
                        must_init.mark_range_bits(
                            pr.start_bit, pr.end_bit, False
                        )
                        may_live.mark_range_bits(
                            pr.start_bit, pr.end_bit, False
                        )


def _check_cfg_raise_contexts(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
):
    """Checks `RaiseContext` error-type unification (`E-TRY-ERROR-UNIFY`) and
    `verify_except_type_lifetime_validity` (`E-TRY-ERROR-ORIGIN-ESCAPE`) across
    ALL typed and untyped `except` clauses (`08` §4.3 #1, `typed-raises-heterogenous.md`).
    """
    if len(cfg.try_metas) == 0:
        return
    var ast_i = Int(cfg.ast_idx)

    for ti in range(len(cfg.try_metas)):
        var tm = cfg.try_metas[ti].copy()
        if tm.except_span.is_empty():
            continue
        var exv = dm.files.asts[ast_i].view_excepts(tm.except_span)
        var rti_opt = Optional[ResolvedTryInfo](None)
        if cfg.file_id.is_valid():
            if case .some(rti_f) = phase3.typed_info.resolved_try_info.find(
                p3_stmt_key(cfg.file_id, tm.try_stmt)
            ):
                rti_opt = rti_f.copy()
        var has_untyped_except = False
        var exc_span = exv[0].span if len(exv) > 0 else tm.span
        for xi in range(len(exv)):
            var is_typed = exv[xi].kind == ExceptClauseKind.typed
            if case .some(rti) = rti_opt:
                if xi < len(rti.handler_is_typed):
                    is_typed = rti.handler_is_typed[xi]
            elif exv[xi].target_expr.is_valid():
                var tu = dm.files.asts[ast_i].unwrap_parens(exv[xi].target_expr)
                if tu.is_valid():
                    if case .binary_op(bop, _, _) = (
                        dm.files.asts[ast_i].get_expr(tu).kind
                    ):
                        if bop == AstBinaryOp.type_pat:
                            is_typed = True
            if not is_typed:
                has_untyped_except = True
                exc_span = exv[xi].span
                break

        # Collect all thrown error types & raise exprs belonging directly to `tm.try_region`
        # (excluding inner nested `try` blocks that have their own `except` handlers)
        var inner_catching_regions = Set[UInt32]()
        for tj in range(len(cfg.try_metas)):
            if tj == ti:
                continue
            if not cfg.try_metas[
                tj
            ].except_span.is_empty() and _region_is_descendant_of(
                cfg, cfg.try_metas[tj].try_region, tm.try_region
            ):
                inner_catching_regions.add(cfg.try_metas[tj].try_region)

        var thrown_types = List[TypeId]()
        var thrown_spans = List[FileSpan]()
        var thrown_exprs = List[ExprId]()
        for bi in range(len(cfg.blocks)):
            if not cfg.blocks[bi].is_reachable:
                continue
            var br = cfg.blocks[bi].region_id
            if not _region_is_descendant_of(cfg, br, tm.try_region):
                continue
            var in_inner = False
            for ir in inner_catching_regions:
                if _region_is_descendant_of(cfg, br, ir):
                    in_inner = True
                    break
            if in_inner:
                continue
            # Check raising ops inside this block
            ref bops = cfg.blocks[bi].ops
            for oi in range(len(bops)):
                ref op = cfg.ops[Int(bops[oi].raw)]
                if (
                    op.is_raising
                    and op.expr_id.is_valid()
                    and cfg.file_id.is_valid()
                ):
                    if case .some(ci) = phase3.typed_info.call_info.find(
                        p3_expr_key(cfg.file_id, op.expr_id)
                    ):
                        if (
                            ci.error_type.is_valid()
                            and not is_never_type_id(ci.error_type, dm)
                            and not dm.arenas.types.is_error_type(ci.error_type)
                        ):
                            thrown_types.append(ci.error_type)
                            thrown_spans.append(op.span)
                            thrown_exprs.append(op.expr_id)
            # Check explicit `raise exc_e` terminators
            if case .raise_exc(exc_e, _, rspan) = cfg.blocks[bi].term:
                if exc_e.is_valid() and cfg.file_id.is_valid():
                    var eu = dm.files.asts[ast_i].unwrap_parens(exc_e)
                    if (
                        eu.is_valid()
                        and p3_expr_key(cfg.file_id, eu)
                        not in phase3.poisoned_exprs
                    ):
                        if case .some(cv) = phase3.typed_info.expr_cvalues.find(
                            p3_expr_key(cfg.file_id, eu)
                        ):
                            if (
                                cv.type_id.is_valid()
                                and not dm.arenas.types.is_error_type(
                                    cv.type_id
                                )
                            ):
                                thrown_types.append(cv.type_id)
                                thrown_spans.append(rspan)
                                thrown_exprs.append(eu)

        # Also incorporate any matched/bound error types from Phase 3 `ResolvedTryInfo`
        # so typed `except` handlers (and implicit `for`-loop `__next__` raises) are checked
        # for `E-TRY-ERROR-ORIGIN-ESCAPE` even when no direct CFG call op carried `error_type`.
        var escape_check_types = thrown_types.copy()
        var escape_check_spans = thrown_spans.copy()
        if case .some(rti) = rti_opt:
            for xi in range(len(rti.handler_matched_types)):
                var h_sp = exv[xi].span if xi < len(exv) else exc_span
                for mi in range(len(rti.handler_matched_types[xi])):
                    var mt = rti.handler_matched_types[xi][mi]
                    if mt.is_valid() and not dm.arenas.types.is_error_type(mt):
                        escape_check_types.append(mt)
                        escape_check_spans.append(h_sp)
            for xi in range(len(rti.handler_bound_types)):
                var h_sp = exv[xi].span if xi < len(exv) else exc_span
                var bt = rti.handler_bound_types[xi]
                if bt.is_valid() and not dm.arenas.types.is_error_type(bt):
                    escape_check_types.append(bt)
                    escape_check_spans.append(h_sp)

        if len(escape_check_types) == 0:
            continue

        # 1. Error-type unification (`E-TRY-ERROR-UNIFY`) — fallback only when Phase 3
        #    did not already run ordered `TryRaiseSet` subtraction (`rti_opt` is `None`).
        if has_untyped_except and not rti_opt and len(thrown_types) >= 2:
            var unified_tid = _canon_tid_vs(dm, thrown_types[0])
            var distinct_tids = List[TypeId]()
            distinct_tids.append(unified_tid)
            for k in range(1, len(thrown_types)):
                var tk = _canon_tid_vs(dm, thrown_types[k])
                if not tk.is_valid():
                    continue
                var found_same = False
                for dj in range(len(distinct_tids)):
                    if distinct_tids[dj] == tk:
                        found_same = True
                        break
                if not found_same:
                    distinct_tids.append(tk)

            if len(distinct_tids) >= 2:
                var all_to_err = True
                for dj in range(len(distinct_tids)):
                    if not _type_converts_to_std_error(
                        distinct_tids[dj],
                        dm,
                        sealed,
                        eval_ctx,
                        cfg.fn_decl,
                    ):
                        all_to_err = False
                        break
                if not all_to_err:
                    _ = diag.emit(
                        "E-TRY-ERROR-UNIFY",
                        exc_span,
                        "cannot find a unified error type",
                    )
                    continue

        # 2. `verify_except_type_lifetime_validity` (`E-TRY-ERROR-ORIGIN-ESCAPE`)
        #    Applies to BOTH typed and untyped `except` clauses!
        var locals = _collect_try_body_local_decls(
            tm.body_span, cfg, dm.files.asts[ast_i], phase3
        )
        var try_decls = locals[0].copy()
        var try_syms = locals[1].copy()
        if len(try_decls) == 0 and len(try_syms) == 0:
            continue

        var emitted_escape = False
        for k in range(len(escape_check_types)):
            if emitted_escape:
                break
            var err_tid = _canon_tid_vs(dm, escape_check_types[k])
            if not err_tid.is_valid():
                continue
            var embs = collect_embedded_origins(err_tid, dm, origins)
            for ei in range(len(embs)):
                var oid = embs[ei]
                var rds = _origin_root_decls(oid, origins)
                for ri in range(len(rds)):
                    var d = rds[ri]
                    var escapes = d in try_decls
                    if not escapes and dm.arenas.decls.is_valid_id(d):
                        var dsym = dm.arenas.decls.get_entry(d).name_sym
                        if dsym != 0 and dsym in try_syms:
                            escapes = True
                    if escapes:
                        _ = diag.emit(
                            "E-TRY-ERROR-ORIGIN-ESCAPE",
                            escape_check_spans[k] if escape_check_spans[
                                k
                            ].file.is_valid() else exc_span,
                            "inferred error type '"
                            + format_type_short(err_tid, dm)
                            + "' captures origin '"
                            + format_origin_in(oid, origins, dm)
                            + "' from within try body; it is not in scope in"
                            " except body",
                        )
                        emitted_escape = True
                        break
                if emitted_escape:
                    break


struct _ValueSemaFlowState(Movable):
    var arm_meta_by_bb: Dict[CfgBlockId, List[Int]]
    var except_target_by_bb: Dict[CfgBlockId, ExprId]
    var entry_must: InitBitvectorState
    var entry_may: InitBitvectorState
    var out_must: List[InitBitvectorState]
    var out_may: List[InitBitvectorState]
    var exc_must: List[InitBitvectorState]
    var exc_may: List[InitBitvectorState]
    var out_deinit_ok: List[List[Bool]]
    var reported_uninit: Set[UInt64]
    var emitted_abandoned: Set[UInt64]
    var emitted_out_uninit: Set[UInt64]
    var emitted_partial_move: Set[UInt64]
    var emitted_guard_diags: Set[UInt64]
    var field_moved_slots: Set[Int]

    def __init__(out self, n_blocks: Int, total_bits: Int):
        self.arm_meta_by_bb = Dict[CfgBlockId, List[Int]]()
        self.except_target_by_bb = Dict[CfgBlockId, ExprId]()
        self.entry_must = InitBitvectorState(total_bits, reachable=True)
        self.entry_may = InitBitvectorState(total_bits, reachable=True)
        self.out_must = List[InitBitvectorState](capacity=n_blocks)
        self.out_may = List[InitBitvectorState](capacity=n_blocks)
        self.exc_must = List[InitBitvectorState](capacity=n_blocks)
        self.exc_may = List[InitBitvectorState](capacity=n_blocks)
        self.out_deinit_ok = List[List[Bool]](capacity=n_blocks)
        self.reported_uninit = Set[UInt64]()
        self.emitted_abandoned = Set[UInt64]()
        self.emitted_out_uninit = Set[UInt64]()
        self.emitted_partial_move = Set[UInt64]()
        self.emitted_guard_diags = Set[UInt64]()
        self.field_moved_slots = Set[Int]()


struct _ValueSemaBlockState(Movable):
    var bi: Int
    var emit: Bool
    var is_reachable: Bool
    var cur_must: InitBitvectorState
    var cur_may: InitBitvectorState
    var cur_deinit_ok: List[Bool]
    var block_had_assump: Bool
    var pending_uninit_diags: List[Tuple[FileSpan, String]]
    var term_uninit: List[Tuple[FileSpan, String]]
    var stmt_transfers: List[Tuple[UInt32, UInt32, UInt32]]
    var any_changed: Bool

    def __init__(
        out self,
        bi: Int,
        emit: Bool,
        total_bits: Int,
        n_slots: Int,
        is_reachable: Bool,
    ):
        self.bi = bi
        self.emit = emit
        self.is_reachable = is_reachable
        self.cur_must = InitBitvectorState(total_bits, reachable=False)
        self.cur_may = InitBitvectorState(total_bits, reachable=False)
        self.cur_deinit_ok = List[Bool](capacity=n_slots)
        self.block_had_assump = False
        self.pending_uninit_diags = List[Tuple[FileSpan, String]]()
        self.term_uninit = List[Tuple[FileSpan, String]]()
        self.stmt_transfers = List[Tuple[UInt32, UInt32, UInt32]]()
        self.any_changed = False


@inline(.never)
def _init_value_sema_flow_state(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> _ValueSemaFlowState:
    var n_blocks = len(cfg.blocks)
    var total_bits = layout.total_bits
    var flow = _ValueSemaFlowState(n_blocks, total_bits)

    # Index `match_arm_metas` by `arm_bb` and `try_metas` by `dispatch_bb` / `try_region`
    for mi in range(len(cfg.match_arm_metas)):
        var abb = cfg.match_arm_metas[mi].arm_bb
        var existing_a = flow.arm_meta_by_bb.find(abb).or_else(List[Int]())
        existing_a.append(mi)
        flow.arm_meta_by_bb[abb] = existing_a^

    # Map each `except` clause entry block -> target variable `ExprId` (for `except e:` / `except E as e:`)
    for ti in range(len(cfg.try_metas)):
        var tm = cfg.try_metas[ti].copy()
        if tm.dispatch_bb.is_valid() and not tm.except_span.is_empty():
            var dbi = Int(tm.dispatch_bb.raw)
            if dbi < n_blocks:
                var exv = dm.files.asts[Int(cfg.ast_idx)].view_excepts(
                    tm.except_span
                )
                var rti_opt_m = Optional[ResolvedTryInfo](None)
                if cfg.file_id.is_valid():
                    if case .some(rti_f) = (
                        phase3.typed_info.resolved_try_info.find(
                            p3_stmt_key(cfg.file_id, tm.try_stmt)
                        )
                    ):
                        rti_opt_m = rti_f.copy()
                var hbbs = (
                    tm.handler_blocks.copy() if len(tm.handler_blocks)
                    > 0 else cfg.blocks[dbi].succs.copy()
                )
                for xi in range(min(len(exv), len(hbbs))):
                    var is_typed_xi = exv[xi].kind == ExceptClauseKind.typed
                    if case .some(rti_m) = rti_opt_m:
                        if xi < len(rti_m.handler_is_typed):
                            is_typed_xi = rti_m.handler_is_typed[xi]
                    var binds_var = exv[xi].target_expr.is_valid() and (
                        exv[xi].kind == ExceptClauseKind.catch_all_bind
                        or exv[xi].kind == ExceptClauseKind.typed
                        or (
                            exv[xi].kind == ExceptClauseKind.legacy_ident
                            and not is_typed_xi
                        )
                    )
                    if binds_var:
                        flow.except_target_by_bb[hbbs[xi]] = exv[xi].target_expr

    # Build initial entry state
    for si in range(len(layout.slots)):
        ref sl = layout.slots[si]
        if sl.is_param:
            if sl.convention != ArgConvention.out or (
                sl.name_sym == StringInterner.SYM_SELF
                and sl.fields_span.is_empty()
                and _is_zero_field_struct_type(sl.type_id, cfg.fn_decl, dm)
            ):
                flow.entry_must.mark_range(sl, True)
                flow.entry_may.mark_range(sl, True)
        elif sl.is_capture:
            flow.entry_must.mark_range(sl, True)
            flow.entry_may.mark_range(sl, True)

    var n_slots_vs = len(layout.slots)
    for _ in range(n_blocks):
        flow.out_must.append(InitBitvectorState(total_bits, reachable=False))
        flow.out_may.append(InitBitvectorState(total_bits, reachable=False))
        flow.exc_must.append(InitBitvectorState(total_bits, reachable=False))
        flow.exc_may.append(InitBitvectorState(total_bits, reachable=False))
        var d_row = List[Bool](capacity=n_slots_vs)
        for _ in range(n_slots_vs):
            d_row.append(False)
        flow.out_deinit_ok.append(d_row^)
    return flow^


@inline(.never)
def _enter_value_sema_block(
    bb: CfgBlockId,
    bi: Int,
    entry_idx: Int,
    emit: Bool,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
) -> _ValueSemaBlockState:
    var n_blocks = len(cfg.blocks)
    var n_slots_vs = len(layout.slots)
    var blk = _ValueSemaBlockState(
        bi, emit, layout.total_bits, n_slots_vs, is_reachable=False
    )
    if bi == entry_idx:
        blk.cur_must = flow.entry_must.copy()
        blk.cur_may = flow.entry_may.copy()
    else:
        ref preds = cfg.blocks[bi].preds
        for pi in range(len(preds)):
            var pbi = Int(preds[pi].raw)
            if pbi < n_blocks and cfg.blocks[pbi].is_reachable:
                if flow.out_must[pbi].is_reachable():
                    blk.cur_must.merge_join(flow.out_must[pbi])
                if flow.out_may[pbi].is_reachable():
                    blk.cur_may.merge_may_be_live(flow.out_may[pbi])
        if flow.exc_must[bi].is_reachable():
            blk.cur_must.merge_join(flow.exc_must[bi])
        if flow.exc_may[bi].is_reachable():
            blk.cur_may.merge_may_be_live(flow.exc_may[bi])
    if not blk.cur_must.is_reachable() and not blk.cur_may.is_reachable():
        return blk^
    blk.is_reachable = True

    for si_d in range(n_slots_vs):
        if bi == entry_idx:
            blk.cur_deinit_ok.append(False)
        else:
            var any_live_pred = False
            var all_live_preds_ok = True
            ref preds_d = cfg.blocks[bi].preds
            for pi_d in range(len(preds_d)):
                var pbi_d = Int(preds_d[pi_d].raw)
                if (
                    pbi_d < n_blocks
                    and cfg.blocks[pbi_d].is_reachable
                    and flow.out_may[pbi_d].is_reachable()
                ):
                    if flow.out_may[pbi_d].is_any_present(layout.slots[si_d]):
                        any_live_pred = True
                        if not flow.out_deinit_ok[pbi_d][si_d]:
                            all_live_preds_ok = False
                            break
            blk.cur_deinit_ok.append(any_live_pred and all_live_preds_ok)
    blk.block_had_assump = len(cfg.blocks[bi].active_assumptions) > 0

    # Mark `except e:` target binding initialized on entry to `except` block
    var ex_target_opt = flow.except_target_by_bb.find(bb)
    if case .some(ex_target) = ex_target_opt:
        var ex_u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(ex_target)
        if ex_u.is_valid():
            var ex_var_e = ex_u
            if case .binary_op(bop, el, _) = (
                dm.files.asts[Int(cfg.ast_idx)].get_expr(ex_u).kind
            ):
                if bop == AstBinaryOp.type_pat:
                    ex_var_e = el
            _mark_target_expr_assigned(
                ex_var_e,
                cfg,
                layout,
                blk.cur_must,
                blk.cur_may,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                cfg.span,
                False,
                False,
                flow.emitted_abandoned,
            )
    return blk^


@inline(.never)
def _check_match_arm_pattern_bindings(
    am: CfgMatchArmMeta,
    transfer_inner: ExprId,
    su: ExprId,
    mut scrut_tid: TypeId,
    pat_binds: List[Tuple[ExprId, UInt8]],
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
):
    # Check `ref` pattern binding on RP subject without memory origin (`08` §4.2 #2):
    # - `imm` RP param scrutinee (`def f(x: Int): match x: case ref y:`)
    # - comptime/literal RP rvalue (`42`, `1.5`, `True`, `comptime C = 42`,
    #   `param N: Int`, `-42`, `1 + 2`, `not True`, `Int()`, `Int(42)`, `Int(C)`)
    # Allowed: `var`/`mut` params, local `var`, runtime ops (`x + 1`, `-x`),
    # and runtime calls/ctors (`mk()`, `MyRP(1)`, `Int(x)`, `Bool(True)`, `Float64(1.5)`).
    if not transfer_inner.is_valid() and su.is_valid():
        var scrut_lacks_mem = False
        var su_kind = dm.files.asts[Int(cfg.ast_idx)].get_expr(su).kind
        if case .decl_ref(_, _) = su_kind:
            if case .some(spr) = layout.resolve_place_bits(
                cfg, dm.files.asts[Int(cfg.ast_idx)], su, dm, phase3
            ):
                if not scrut_tid.is_valid():
                    scrut_tid = spr.place_type
                ref sslot = layout.slots[spr.slot_idx]
                if sslot.is_param and sslot.convention == ArgConvention.imm:
                    scrut_lacks_mem = True
            elif _expr_is_rp_comptime_rvalue(
                dm.files.asts[Int(cfg.ast_idx)], su, cfg, layout, dm, phase3
            ):
                scrut_lacks_mem = True
        else:
            scrut_lacks_mem = _expr_is_rp_comptime_rvalue(
                dm.files.asts[Int(cfg.ast_idx)], su, cfg, layout, dm, phase3
            )
        var scrut_is_rp = False
        if scrut_lacks_mem and scrut_tid.is_valid():
            var c_st = _canon_tid_vs(dm, scrut_tid)
            if c_st.is_valid():
                match dm.arenas.types.get(c_st).kind:
                    case .pop_int_literal_type() | .pop_float_literal_type():
                        scrut_is_rp = True
                    case _:
                        scrut_is_rp = (
                            not is_std_type_kind(
                                dm, c_st, StdSymbolKind.string_literal
                            )
                            and is_register_passable(c_st, dm) == TriBool.yes
                        )
        if scrut_lacks_mem and scrut_is_rp:
            for pbi in range(len(pat_binds)):
                if pat_binds[pbi][1] == 2:
                    var psp = (
                        dm.files.asts[Int(cfg.ast_idx)]
                        .get_expr(pat_binds[pbi][0])
                        .span
                    )
                    var gkey = UInt64(psp.start_byte) | (UInt64(1) << 40)
                    if gkey not in flow.emitted_guard_diags:
                        flow.emitted_guard_diags.add(gkey)
                        _ = diag.emit(
                            "ref-pattern-rp-rvalue",
                            psp,
                            (
                                "cannot bind 'ref' pattern to"
                                " register-passable rvalue"
                                " without memory origin"
                            ),
                        )
    # Check `guard case` owned `var` continuation bindings require `Movable` (`08` §4.2 #2);
    # borrowing `ref x` and `x` bindings do NOT move and do NOT require `Movable`.
    if am.is_guard_stmt:
        if case .some(mov_tid) = lookup_std_trait_type_const(
            dm, sealed, StdSymbolKind.movable
        ):
            for pbi in range(len(pat_binds)):
                if pat_binds[pbi][1] != 1:
                    continue
                var be = pat_binds[pbi][0]
                var b_tid = TypeId.INVALID
                if cfg.file_id.is_valid():
                    if case .some(bcv) = phase3.typed_info.expr_cvalues.find(
                        p3_expr_key(cfg.file_id, be)
                    ):
                        b_tid = bcv.type_id
                if not b_tid.is_valid():
                    if case .some(bpr) = layout.resolve_place_bits(
                        cfg, dm.files.asts[Int(cfg.ast_idx)], be, dm, phase3
                    ):
                        b_tid = bpr.place_type
                if b_tid.is_valid():
                    var mq = query_trait_conformance_const(
                        dm, eval_ctx, b_tid, mov_tid, sealed, cfg.fn_decl
                    )
                    if mq.verdict == TriBool.no:
                        var bsp = (
                            dm.files.asts[Int(cfg.ast_idx)].get_expr(be).span
                        )
                        var gkey = UInt64(bsp.start_byte) | (UInt64(2) << 40)
                        if gkey not in flow.emitted_guard_diags:
                            flow.emitted_guard_diags.add(gkey)
                            _ = diag.emit(
                                "guard-non-movable-binding",
                                bsp,
                                "cannot bind non-'Movable' value of type '"
                                + format_type_short(b_tid, dm)
                                + "' in 'guard case'",
                            )


@inline(.never)
def _apply_value_sema_match_arm_entry(
    bb: CfgBlockId,
    emit: Bool,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    # Sound `pattern_move_out` (`09` §3.1 `mark_range`) & `__guard case` checks on arm entry
    var arm_idxs = List[Int]()
    if case .some(found_arms) = flow.arm_meta_by_bb.find(bb):
        arm_idxs = found_arms.copy()
    if len(arm_idxs) == 0:
        return
    for ai in range(len(arm_idxs)):
        var am = cfg.match_arm_metas[arm_idxs[ai]].copy()
        var rval_info = _expr_is_rvalue_scrutinee(
            cfg, dm.files.asts[Int(cfg.ast_idx)], am.scrutinee_expr, phase3
        )
        var is_mrval = rval_info[0]
        var transfer_inner = rval_info[1]
        var scrut_tid = TypeId.INVALID
        var su = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(
            am.scrutinee_expr
        )
        if transfer_inner.is_valid():
            var tu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(
                transfer_inner
            )
            if tu.is_valid() and cfg.file_id.is_valid():
                if case .some(tcv) = phase3.typed_info.expr_cvalues.find(
                    p3_expr_key(cfg.file_id, tu)
                ):
                    scrut_tid = tcv.type_id
            if not scrut_tid.is_valid():
                if case .some(pr) = layout.resolve_place_bits(
                    cfg,
                    dm.files.asts[Int(cfg.ast_idx)],
                    transfer_inner,
                    dm,
                    phase3,
                ):
                    scrut_tid = pr.place_type
        elif su.is_valid() and cfg.file_id.is_valid():
            if case .some(scv) = phase3.typed_info.expr_cvalues.find(
                p3_expr_key(cfg.file_id, su)
            ):
                scrut_tid = scv.type_id

        var pat_binds = _collect_pattern_binding_modes(
            dm.files.asts[Int(cfg.ast_idx)], am.pattern_expr
        )
        if emit:
            _check_match_arm_pattern_bindings(
                am,
                transfer_inner,
                su,
                scrut_tid,
                pat_binds,
                cfg,
                layout,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                flow,
            )

        # Execute sound `pattern_move_out` (`DestroyMode.full_range` over full `[start_bit, end_bit)`)
        # on committing arms moving payload(s) out of `MRValue` wrapper (`opt^`, `u^`, `t^`),
        # or 0-arg cases of a moved `union` (`case .Empty():`).
        # `#7767`: For a `Tuple` scrutinee with mixed `ref`/borrow and `var` bindings
        # (or a guard expression), the temporary tuple storage stays alive for the
        # borrowing elements, so skip `pattern_move_out`.
        var skip_tuple_move_out = False
        if _is_tuple_type_vs(scrut_tid, dm):
            if am.guard_expr.is_valid():
                skip_tuple_move_out = True
            else:
                for pbi in range(len(pat_binds)):
                    if pat_binds[pbi][1] != 1:
                        skip_tuple_move_out = True
                        break
        var arm_consumes_scrut = (
            not skip_tuple_move_out
            and _pattern_has_payload_move_out(
                dm.files.asts[Int(cfg.ast_idx)], am.pattern_expr
            )
        ) or (
            _is_union_type_vs(scrut_tid, dm)
            and _pattern_is_zero_arg_union_case(
                dm.files.asts[Int(cfg.ast_idx)], am.pattern_expr
            )
        )
        if (
            is_mrval
            and transfer_inner.is_valid()
            and _is_std_wrapper_for_pattern_move_out(scrut_tid, dm)
            and arm_consumes_scrut
        ):
            if case .some(wpr) = layout.resolve_place_bits(
                cfg,
                dm.files.asts[Int(cfg.ast_idx)],
                transfer_inner,
                dm,
                phase3,
            ):
                blk.cur_must.mark_place_destroyed(
                    wpr.start_bit, wpr.end_bit, DestroyMode.full_range
                )
                blk.cur_may.mark_place_destroyed(
                    wpr.start_bit, wpr.end_bit, DestroyMode.full_range
                )


@inline(.never)
def _mark_with_stmt_targets(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    if not op.stmt_id.is_valid():
        return
    if case .with_stmt(wsp, _) = (
        dm.files.asts[Int(cfg.ast_idx)].get_stmt(op.stmt_id).kind
    ):
        var wiv = dm.files.asts[Int(cfg.ast_idx)].view_with_items(wsp)
        var wtargets = List[ExprId]()
        for wi in range(len(wiv)):
            if wiv[wi].target_expr.is_valid():
                wtargets.append(wiv[wi].target_expr)
        for wi in range(len(wtargets)):
            _mark_target_expr_assigned(
                wtargets[wi],
                cfg,
                layout,
                blk.cur_must,
                blk.cur_may,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                op.span,
                False,
                False,
                flow.emitted_abandoned,
            )


@inline(.never)
def _transfer_vs_op_var_decl(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    if op.rhs_expr.is_valid():
        _check_reads_in_expr(
            op.rhs_expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            blk.cur_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
        _mark_target_expr_assigned(
            op.target_expr,
            cfg,
            layout,
            blk.cur_must,
            blk.cur_may,
            dm,
            sealed,
            diag,
            eval_ctx,
            phase3,
            op.span,
            blk.emit,
            is_overwrite=True,
            emitted_abandoned=flow.emitted_abandoned,
            hint_decl=op.target_decl,
        )
    else:
        # Uninitialized `var x: T`: check linear abandonment on loop re-entry
        # if `may_live` is still live from a prior iteration (`continue`), then mark uninit.
        if op.target_expr.is_valid() or op.target_decl.is_valid():
            if case .some(pr) = layout.resolve_place_bits(
                cfg,
                dm.files.asts[Int(cfg.ast_idx)],
                op.target_expr,
                dm,
                phase3,
                op.target_decl,
            ):
                var slot = layout.slots[pr.slot_idx].copy()
                if (
                    blk.emit
                    and slot.is_owned_obligation
                    and blk.cur_may.is_any_present_range(
                        pr.start_bit, pr.end_bit
                    )
                ):
                    var check_tid = (
                        pr.place_type if pr.place_type.is_valid() else slot.type_id
                    )
                    var dres = evaluate_is_deinitable(
                        check_tid, dm, sealed, eval_ctx, cfg.fn_decl
                    )
                    if dres.verdict == TriBool.no:
                        var akey = (UInt64(op.span.start_byte) << 16) | UInt64(
                            pr.slot_idx
                        )
                        if akey not in flow.emitted_abandoned:
                            flow.emitted_abandoned.add(akey)
                            _emit_linear_abandoned(
                                pr.place_name, dres, op.span, False, dm, diag
                            )
                blk.cur_must.mark_range_bits(pr.start_bit, pr.end_bit, False)
                blk.cur_may.mark_range_bits(pr.start_bit, pr.end_bit, False)


@inline(.never)
def _transfer_vs_op_assign(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    var is_compound = False
    var eu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(op.expr_id)
    if eu.is_valid():
        if case .binary_op(bop, _, _) = (
            dm.files.asts[Int(cfg.ast_idx)].get_expr(eu).kind
        ):
            is_compound = _is_compound_assign_op(bop)
    if is_compound and op.target_expr.is_valid():
        _check_reads_in_expr(
            op.target_expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            blk.cur_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
    if op.rhs_expr.is_valid():
        _check_reads_in_expr(
            op.rhs_expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            blk.cur_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
    if _expr_is_discard(dm.files.asts[Int(cfg.ast_idx)], op.target_expr):
        # `_ = linear_rvalue` abandons linear value!
        if blk.emit and op.rhs_expr.is_valid() and cfg.file_id.is_valid():
            var ru = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(op.rhs_expr)
            if (
                ru.is_valid()
                and p3_expr_key(cfg.file_id, ru) not in phase3.poisoned_exprs
            ):
                var is_rval_or_xfer = False
                if case .unary_op(uop, _) = (
                    dm.files.asts[Int(cfg.ast_idx)].get_expr(ru).kind
                ):
                    if uop == AstUnaryOp.transfer_caret:
                        is_rval_or_xfer = True
                elif case .call(_, _) = (
                    dm.files.asts[Int(cfg.ast_idx)].get_expr(ru).kind
                ):
                    is_rval_or_xfer = True
                if is_rval_or_xfer:
                    if case .some(rcv) = phase3.typed_info.expr_cvalues.find(
                        p3_expr_key(cfg.file_id, ru)
                    ):
                        var dres = evaluate_is_deinitable(
                            rcv.type_id, dm, sealed, eval_ctx, cfg.fn_decl
                        )
                        if dres.verdict == TriBool.no:
                            var akey = (
                                UInt64(op.span.start_byte) << 16
                            ) | UInt64(0xFFFE)
                            if akey not in flow.emitted_abandoned:
                                flow.emitted_abandoned.add(akey)
                                _emit_linear_abandoned(
                                    "", dres, op.span, False, dm, diag
                                )
    elif not is_compound:
        _mark_target_expr_assigned(
            op.target_expr,
            cfg,
            layout,
            blk.cur_must,
            blk.cur_may,
            dm,
            sealed,
            diag,
            eval_ctx,
            phase3,
            op.span,
            blk.emit,
            is_overwrite=True,
            emitted_abandoned=flow.emitted_abandoned,
        )


@inline(.never)
def _transfer_vs_op_transfer(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    var tu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(op.expr_id)
    var is_match_scrut = tu.is_valid() and tu in cfg.match_scrutinee_transfers
    if not op.target_expr.is_valid():
        return
    if case .some(pr) = layout.resolve_place_bits(
        cfg, dm.files.asts[Int(cfg.ast_idx)], op.target_expr, dm, phase3
    ):
        if not blk.cur_must.is_all_present_range(pr.start_bit, pr.end_bit):
            if blk.emit:
                var rk = (UInt64(op.span.start_byte) << 16) | UInt64(
                    pr.slot_idx
                )
                if rk not in flow.reported_uninit:
                    flow.reported_uninit.add(rk)
                    blk.pending_uninit_diags.append(
                        (
                            op.span,
                            "use of uninitialized value '"
                            + pr.place_name
                            + "'",
                        )
                    )
        # Defer consumption on `match opt^:` / `if case` / `__guard case`
        # scrutinees to per-arm `pattern_move_out`!
        if not is_match_scrut:
            if pr.is_field:
                flow.field_moved_slots.add(pr.slot_idx)
            if blk.cur_must.is_all_present_range(pr.start_bit, pr.end_bit):
                blk.stmt_transfers.append(
                    (op.span.start_byte, pr.start_bit, pr.end_bit)
                )
            blk.cur_must.mark_range_bits(pr.start_bit, pr.end_bit, False)
            blk.cur_may.mark_range_bits(pr.start_bit, pr.end_bit, False)


@inline(.never)
def _transfer_vs_call_mlir_ownership(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
) -> Bool:
    # 1. MLIR ownership intrinsics (`lit.ownership.mark_initialized` / `mark_destroyed`)
    var mlir_ow = _classify_mlir_ownership_call(
        dm.files.asts[Int(cfg.ast_idx)], op.expr_id, dm
    )
    if mlir_ow[0] == 1 and mlir_ow[1].is_valid():
        if case .some(pr) = layout.resolve_place_bits(
            cfg, dm.files.asts[Int(cfg.ast_idx)], mlir_ow[1], dm, phase3
        ):
            blk.cur_must.mark_range_bits(pr.start_bit, pr.end_bit, True)
            blk.cur_may.mark_range_bits(pr.start_bit, pr.end_bit, True)
            blk.cur_must.promote_whole_obj_if_all_leaves_present(
                layout.slots[pr.slot_idx]
            )
            blk.cur_may.promote_whole_obj_if_all_leaves_present(
                layout.slots[pr.slot_idx]
            )
        return True
    if mlir_ow[0] == 2 and mlir_ow[1].is_valid():
        if case .some(pr) = layout.resolve_place_bits(
            cfg, dm.files.asts[Int(cfg.ast_idx)], mlir_ow[1], dm, phase3
        ):
            var dmode_ml = DestroyMode.whole_obj_only if (
                not pr.is_field
                and _is_deinit_self_slot(layout.slots[pr.slot_idx])
            ) else DestroyMode.full_range
            if pr.is_field:
                flow.field_moved_slots.add(pr.slot_idx)
            blk.cur_must.mark_place_destroyed(
                pr.start_bit, pr.end_bit, dmode_ml
            )
            blk.cur_may.mark_place_destroyed(pr.start_bit, pr.end_bit, dmode_ml)
        return True
    return False


@inline(.never)
def _transfer_vs_call_resolved_receiver(
    ci: ResolvedCallInfo,
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    # Receiver check + `deinit self` / `MaybeUninit.write` handling
    var callee_is_static_fn = False
    if dm.arenas.decls.is_valid_id(
        ci.callee_decl
    ) and dm.arenas.decls.has_signature(ci.callee_decl):
        var cft = _canon_tid_vs(
            dm, dm.arenas.decls.get_signature(ci.callee_decl).type_id
        )
        if cft.is_valid():
            if case .generator_type(_, cgb, _) = dm.arenas.types.get(cft).kind:
                cft = _canon_tid_vs(dm, cgb)
        if cft.is_valid():
            if case .fn_type(_, _, _, cm_idx) = dm.arenas.types.get(cft).kind:
                if (
                    dm.arenas.types.has_fn_metadata(cm_idx)
                    and dm.arenas.types.fn_metadata(cm_idx).is_static
                ):
                    callee_is_static_fn = True
    if not ci.receiver_expr.is_valid() or callee_is_static_fn:
        return
    var rec_is_mu_write = False
    var rec_is_mu_unsafe_forget = False
    if dm.arenas.decls.is_valid_id(ci.callee_decl) and dm.is_std_package_decl(
        ci.callee_decl
    ):
        var c_nm = dm.arenas.interner.resolve_ref(
            dm.arenas.decls.get_entry(ci.callee_decl).name_sym
        )
        if c_nm == "write" or c_nm == "unsafe_write" or c_nm == "unsafe_forget":
            var p_mu = dm.arenas.decls.get_entry(ci.callee_decl).parent_decl
            if is_std_decl_kind(dm, p_mu, StdSymbolKind.maybe_uninit):
                if c_nm == "unsafe_forget":
                    rec_is_mu_unsafe_forget = True
                else:
                    rec_is_mu_write = True
    if rec_is_mu_write:
        _mark_target_expr_assigned(
            ci.receiver_expr,
            cfg,
            layout,
            blk.cur_must,
            blk.cur_may,
            dm,
            sealed,
            diag,
            eval_ctx,
            phase3,
            op.span,
            False,
            False,
            flow.emitted_abandoned,
        )
    elif rec_is_mu_unsafe_forget:
        var recv_must_uf = _effective_must_for_call_subexpr(
            ci.receiver_expr,
            dm.files.asts[Int(cfg.ast_idx)],
            blk.cur_must,
            blk.stmt_transfers,
        )
        _check_reads_in_expr(
            ci.receiver_expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            recv_must_uf,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
        var uf_recv = _peel_ownership_intrinsic_arg(
            dm.files.asts[Int(cfg.ast_idx)], ci.receiver_expr
        )
        if case .some(rpr) = layout.resolve_place_bits(
            cfg, dm.files.asts[Int(cfg.ast_idx)], uf_recv, dm, phase3
        ):
            if rpr.is_field:
                flow.field_moved_slots.add(rpr.slot_idx)
            blk.cur_must.mark_place_destroyed(
                rpr.start_bit, rpr.end_bit, DestroyMode.full_range
            )
            blk.cur_may.mark_place_destroyed(
                rpr.start_bit, rpr.end_bit, DestroyMode.full_range
            )
    else:
        var recv_must = _effective_must_for_call_subexpr(
            ci.receiver_expr,
            dm.files.asts[Int(cfg.ast_idx)],
            blk.cur_must,
            blk.stmt_transfers,
        )
        _check_reads_in_expr(
            ci.receiver_expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            recv_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
        if ci.receiver_convention == ArgConvention.deinit_arg:
            var rx_xfer = _expr_is_explicit_transfer(
                dm.files.asts[Int(cfg.ast_idx)], ci.receiver_expr
            )
            if case .some(rpr) = layout.resolve_place_bits(
                cfg,
                dm.files.asts[Int(cfg.ast_idx)],
                ci.receiver_expr,
                dm,
                phase3,
            ):
                if _deinit_arg_consumes_place(
                    rx_xfer,
                    rpr.place_type,
                    dm,
                    sealed,
                    eval_ctx,
                    cfg.fn_decl,
                ):
                    if rpr.is_field:
                        flow.field_moved_slots.add(rpr.slot_idx)
                    blk.cur_must.mark_place_destroyed(
                        rpr.start_bit, rpr.end_bit, DestroyMode.full_range
                    )
                    blk.cur_may.mark_place_destroyed(
                        rpr.start_bit, rpr.end_bit, DestroyMode.full_range
                    )


@inline(.never)
def _transfer_vs_call_resolved_args(
    ci: ResolvedCallInfo,
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    var is_std_forget = is_std_fn_named(dm, ci.callee_decl, "forget_deinit")
    var is_std_deinit_fn = is_std_fn_named(dm, ci.callee_decl, "deinit")
    for ai in range(len(ci.args)):
        var ca = ci.args[ai].copy()
        if not ca.expr.is_valid():
            continue
        if ca.convention == ArgConvention.out:
            _mark_target_expr_assigned(
                ca.expr,
                cfg,
                layout,
                blk.cur_must,
                blk.cur_may,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                op.span,
                False,
                False,
                flow.emitted_abandoned,
            )
            continue
        var arg_must = _effective_must_for_call_subexpr(
            ca.expr,
            dm.files.asts[Int(cfg.ast_idx)],
            blk.cur_must,
            blk.stmt_transfers,
        )
        _check_reads_in_expr(
            ca.expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            arg_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
        if is_std_forget:
            var farg = _peel_ownership_intrinsic_arg(
                dm.files.asts[Int(cfg.ast_idx)], ca.expr
            )
            if case .some(fpr) = layout.resolve_place_bits(
                cfg, dm.files.asts[Int(cfg.ast_idx)], farg, dm, phase3
            ):
                if fpr.is_field:
                    flow.field_moved_slots.add(fpr.slot_idx)
                blk.cur_must.mark_place_destroyed(
                    fpr.start_bit, fpr.end_bit, DestroyMode.full_range
                )
                blk.cur_may.mark_place_destroyed(
                    fpr.start_bit, fpr.end_bit, DestroyMode.full_range
                )
        elif is_std_deinit_fn and blk.emit:
            var darg = _peel_ownership_intrinsic_arg(
                dm.files.asts[Int(cfg.ast_idx)], ca.expr
            )
            if case .some(dpr) = layout.resolve_place_bits(
                cfg, dm.files.asts[Int(cfg.ast_idx)], darg, dm, phase3
            ):
                var ddres = evaluate_is_deinitable(
                    dpr.place_type, dm, sealed, eval_ctx, cfg.fn_decl
                )
                if ddres.verdict == TriBool.no:
                    _emit_linear_abandoned(
                        dpr.place_name, ddres, op.span, False, dm, diag
                    )
        elif ca.convention == ArgConvention.deinit_arg:
            var ax_xfer = _expr_is_explicit_transfer(
                dm.files.asts[Int(cfg.ast_idx)], ca.expr
            )
            if case .some(apr) = layout.resolve_place_bits(
                cfg, dm.files.asts[Int(cfg.ast_idx)], ca.expr, dm, phase3
            ):
                if _deinit_arg_consumes_place(
                    ax_xfer,
                    apr.place_type,
                    dm,
                    sealed,
                    eval_ctx,
                    cfg.fn_decl,
                ):
                    if apr.is_field:
                        flow.field_moved_slots.add(apr.slot_idx)
                    blk.cur_must.mark_place_destroyed(
                        apr.start_bit, apr.end_bit, DestroyMode.full_range
                    )
                    blk.cur_may.mark_place_destroyed(
                        apr.start_bit, apr.end_bit, DestroyMode.full_range
                    )


@inline(.never)
def _transfer_vs_call_fallback_and_rvalue(
    handled_call_in: Bool,
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    var handled_call = handled_call_in
    if (
        not handled_call
        and not op.expr_id.is_valid()
        and op.target_expr.is_valid()
        and op.target_decl.is_valid()
    ):
        # Synthetic consuming `with` `__exit__` / `__enter__` call on lvalue context manager
        handled_call = True
        _check_reads_in_expr(
            op.target_expr,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            blk.cur_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.pending_uninit_diags,
        )
        if case .some(wpr) = layout.resolve_place_bits(
            cfg, dm.files.asts[Int(cfg.ast_idx)], op.target_expr, dm, phase3
        ):
            if _deinit_arg_consumes_place(
                False, wpr.place_type, dm, sealed, eval_ctx, cfg.fn_decl
            ):
                if wpr.is_field:
                    flow.field_moved_slots.add(wpr.slot_idx)
                blk.cur_must.mark_place_destroyed(
                    wpr.start_bit, wpr.end_bit, DestroyMode.full_range
                )
                blk.cur_may.mark_place_destroyed(
                    wpr.start_bit, wpr.end_bit, DestroyMode.full_range
                )

    if not handled_call and op.expr_id.is_valid():
        var cu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(op.expr_id)
        if cu.is_valid():
            var cu_kind = dm.files.asts[Int(cfg.ast_idx)].get_expr(cu).kind
            if case .call(cal, asp) = cu_kind:
                var cal_u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(cal)
                var cal_kind = (
                    dm.files.asts[Int(cfg.ast_idx)].get_expr(cal_u).kind
                )
                if case .attr_ref(rb, _, _) = cal_kind:
                    _check_reads_in_expr(
                        rb,
                        cfg,
                        dm.files.asts[Int(cfg.ast_idx)],
                        layout,
                        blk.cur_must,
                        dm,
                        phase3,
                        blk.emit,
                        flow.reported_uninit,
                        blk.pending_uninit_diags,
                    )
                var av = dm.files.asts[Int(cfg.ast_idx)].view_call_args(asp)
                var arg_exprs = List[ExprId]()
                for ai in range(len(av)):
                    arg_exprs.append(av[ai].value)
                for ai in range(len(arg_exprs)):
                    _check_reads_in_expr(
                        arg_exprs[ai],
                        cfg,
                        dm.files.asts[Int(cfg.ast_idx)],
                        layout,
                        blk.cur_must,
                        dm,
                        phase3,
                        blk.emit,
                        flow.reported_uninit,
                        blk.pending_uninit_diags,
                    )

    # 3. Unconsumed linear rvalue `ExprStmt` (`make_linear()`)
    if (
        blk.emit
        and op.stmt_id.is_valid()
        and op.type_id.is_valid()
        and not dm.arenas.types.is_error_type(op.type_id)
    ):
        if case .expr_stmt(top_e) = (
            dm.files.asts[Int(cfg.ast_idx)].get_stmt(op.stmt_id).kind
        ):
            var top_u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(top_e)
            var op_u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(op.expr_id)
            if top_u == op_u:
                var dres = evaluate_is_deinitable(
                    op.type_id, dm, sealed, eval_ctx, cfg.fn_decl
                )
                if dres.verdict == TriBool.no:
                    var akey = (UInt64(op.span.start_byte) << 16) | UInt64(
                        0xFFFD
                    )
                    if akey not in flow.emitted_abandoned:
                        flow.emitted_abandoned.add(akey)
                        _emit_linear_abandoned(
                            "", dres, op.span, False, dm, diag
                        )


@inline(.never)
def _transfer_vs_call_raising_unwind(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    # 4. Raising call unwind propagation / linear check
    var n_blocks = len(cfg.blocks)
    var br = cfg.blocks[blk.bi].region_id
    if op.in_try_catch:
        # Propagate `(cur_must, cur_may)` to innermost catching `try`'s `dispatch_bb`,
        # simulating any intermediate enclosing `try..finally` and `with` blocks along the unwind path.
        var uw_must = blk.cur_must.copy()
        var uw_may = blk.cur_may.copy()
        for tmi in range(len(cfg.try_metas) - 1, -1, -1):
            ref tm = cfg.try_metas[tmi]
            if not _region_is_descendant_of(cfg, br, tm.try_region):
                continue
            if tm.dispatch_bb.is_valid():
                _simulate_enclosing_with_exits_on_unwind(
                    cfg,
                    br,
                    Optional[UInt32](tm.try_region),
                    layout,
                    uw_must,
                    uw_may,
                    dm,
                    sealed,
                    eval_ctx,
                    phase3,
                )
                var dbi = Int(tm.dispatch_bb.raw)
                if dbi < n_blocks:
                    var prev_em = flow.exc_must[dbi].copy()
                    var prev_ey = flow.exc_may[dbi].copy()
                    flow.exc_must[dbi].merge_join(uw_must)
                    flow.exc_may[dbi].merge_may_be_live(uw_may)
                    if (
                        flow.exc_must[dbi] != prev_em
                        or flow.exc_may[dbi] != prev_ey
                    ):
                        blk.any_changed = True
                break
            elif len(tm.finally_stmts) > 0:
                _simulate_finally_stmts_on_unwind(
                    tm.finally_stmts,
                    cfg,
                    dm.files.asts[Int(cfg.ast_idx)],
                    layout,
                    uw_must,
                    uw_may,
                    dm,
                    phase3,
                )
    elif blk.emit:
        var uw_must = blk.cur_must.copy()
        var uw_may = blk.cur_may.copy()
        _simulate_enclosing_with_exits_on_unwind(
            cfg,
            br,
            None,
            layout,
            uw_must,
            uw_may,
            dm,
            sealed,
            eval_ctx,
            phase3,
        )
        for tmi in range(len(cfg.try_metas) - 1, -1, -1):
            ref tm = cfg.try_metas[tmi]
            if len(tm.finally_stmts) > 0 and _region_is_descendant_of(
                cfg, br, tm.try_region
            ):
                _simulate_finally_stmts_on_unwind(
                    tm.finally_stmts,
                    cfg,
                    dm.files.asts[Int(cfg.ast_idx)],
                    layout,
                    uw_must,
                    uw_may,
                    dm,
                    phase3,
                )
        _check_exit_state(
            cfg,
            layout,
            uw_must,
            uw_may,
            flow.field_moved_slots,
            is_throw_exit=True,
            returned_slot=-1,
            exit_span=op.span,
            dm=dm,
            sealed=sealed,
            diag=diag,
            eval_ctx=eval_ctx,
            emitted_abandoned=flow.emitted_abandoned,
            emitted_out_uninit=flow.emitted_out_uninit,
            emitted_partial_move=flow.emitted_partial_move,
            proven_deinit_slots=ImmSpan(blk.cur_deinit_ok),
        )


@inline(.never)
def _transfer_vs_op_call(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    if not _transfer_vs_call_mlir_ownership(
        op, cfg, layout, dm, phase3, flow, blk
    ):
        var handled_call = False
        if (
            op.expr_id.is_valid()
            and cfg.file_id.is_valid()
            and p3_expr_key(cfg.file_id, op.expr_id)
            not in phase3.poisoned_exprs
        ):
            if case .some(ci) = phase3.typed_info.call_info.find(
                p3_expr_key(cfg.file_id, op.expr_id)
            ):
                handled_call = True
                _transfer_vs_call_resolved_receiver(
                    ci,
                    op,
                    cfg,
                    layout,
                    dm,
                    sealed,
                    diag,
                    eval_ctx,
                    phase3,
                    flow,
                    blk,
                )
                _transfer_vs_call_resolved_args(
                    ci,
                    op,
                    cfg,
                    layout,
                    dm,
                    sealed,
                    diag,
                    eval_ctx,
                    phase3,
                    flow,
                    blk,
                )
        _transfer_vs_call_fallback_and_rvalue(
            handled_call,
            op,
            cfg,
            layout,
            dm,
            sealed,
            diag,
            eval_ctx,
            phase3,
            flow,
            blk,
        )
    # Skip when `op.has_unwind_edge` is True: per-op invoke splits already wire the
    # exact CFG unwind edge through cloned `with`/`finally` blocks into the handler.
    if op.is_raising and not op.has_unwind_edge:
        _transfer_vs_call_raising_unwind(
            op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
        )


@inline(.never)
def _transfer_vs_op_misc(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    match op.kind:
        case .rebind:
            _mark_target_expr_assigned(
                op.target_expr,
                cfg,
                layout,
                blk.cur_must,
                blk.cur_may,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                op.span,
                False,
                is_overwrite=False,
                emitted_abandoned=flow.emitted_abandoned,
                hint_decl=op.target_decl,
            )
        case .read_place:
            _check_reads_in_expr(
                op.target_expr,
                cfg,
                dm.files.asts[Int(cfg.ast_idx)],
                layout,
                blk.cur_must,
                dm,
                phase3,
                blk.emit,
                flow.reported_uninit,
                blk.pending_uninit_diags,
            )
        case .comptime_assert:
            if op.expr_id.is_valid() and cfg.file_id.is_valid():
                if case .some(pe_ca) = sealed.ast_param_exprs.find(
                    p3_expr_key(cfg.file_id, op.expr_id)
                ):
                    if pe_ca.is_valid():
                        _push_sealed_prop_assumption_vs(
                            cfg.fn_decl, pe_ca, dm, sealed, eval_ctx
                        )
                        blk.block_had_assump = True
        case _:
            pass


@inline(.never)
def _transfer_value_sema_op(
    op: CfgOp,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    _mark_with_stmt_targets(
        op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
    )
    match op.kind:
        case .var_decl:
            _transfer_vs_op_var_decl(
                op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
            )
        case .assign:
            _transfer_vs_op_assign(
                op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
            )
        case .transfer:
            _transfer_vs_op_transfer(op, cfg, layout, dm, phase3, flow, blk)
        case .call:
            _transfer_vs_op_call(
                op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
            )
        case _:
            _transfer_vs_op_misc(
                op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
            )


@inline(.never)
def _handle_vs_term_ret(
    ret_e: ExprId,
    rspan: FileSpan,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    var ret_slot = -1
    if ret_e.is_valid():
        _check_reads_in_expr(
            ret_e,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            blk.cur_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.term_uninit,
        )
        var ru = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(ret_e)
        if ru.is_valid():
            if case .decl_ref(_, _) = (
                dm.files.asts[Int(cfg.ast_idx)].get_expr(ru).kind
            ):
                if case .some(rpr) = layout.resolve_place_bits(
                    cfg, dm.files.asts[Int(cfg.ast_idx)], ru, dm, phase3
                ):
                    ret_slot = rpr.slot_idx
        if cfg.has_named_out:
            var out_si = -1
            for osi in range(len(layout.slots)):
                if (
                    layout.slots[osi].is_param
                    and layout.slots[osi].convention == ArgConvention.out
                ):
                    out_si = osi
                    break
            var out_already_init = False
            if out_si >= 0:
                ref oslot = layout.slots[out_si]
                if blk.cur_may.is_any_present_range(
                    oslot.start_bit, oslot.end_bit
                ):
                    out_already_init = True
            var ret_is_named_out_ref = out_si >= 0 and ret_slot == out_si
            if out_already_init or ret_is_named_out_ref:
                if blk.emit:
                    var oname = String(
                        dm.arenas.interner.resolve_ref(cfg.named_out_sym)
                    ) if cfg.named_out_sym != 0 else String("out")
                    _ = diag.emit(
                        "E-OUT-RETURN-BY-NAME",
                        rspan,
                        "cannot return a value from a function with a named"
                        " 'out' argument '"
                        + oname
                        + "'; assign to '"
                        + oname
                        + "' instead",
                    )
            elif out_si >= 0:
                # Mojo 1.3: `return expr` in a function with an uninitialized
                # named `out` parameter initializes that `out` parameter directly.
                ref oslot2 = layout.slots[out_si]
                blk.cur_must.mark_range_bits(
                    oslot2.start_bit, oslot2.end_bit, True
                )
                blk.cur_may.mark_range_bits(
                    oslot2.start_bit, oslot2.end_bit, True
                )
    if blk.emit:
        _check_exit_state(
            cfg,
            layout,
            blk.cur_must,
            blk.cur_may,
            flow.field_moved_slots,
            is_throw_exit=False,
            returned_slot=ret_slot,
            exit_span=rspan,
            dm=dm,
            sealed=sealed,
            diag=diag,
            eval_ctx=eval_ctx,
            emitted_abandoned=flow.emitted_abandoned,
            emitted_out_uninit=flow.emitted_out_uninit,
            emitted_partial_move=flow.emitted_partial_move,
            proven_deinit_slots=ImmSpan(blk.cur_deinit_ok),
        )


@inline(.never)
def _handle_vs_term_raise(
    exc_e: ExprId,
    catch_bb: CfgBlockId,
    rspan: FileSpan,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    var n_blocks = len(cfg.blocks)
    var exc_slot = -1
    if exc_e.is_valid():
        _check_reads_in_expr(
            exc_e,
            cfg,
            dm.files.asts[Int(cfg.ast_idx)],
            layout,
            blk.cur_must,
            dm,
            phase3,
            blk.emit,
            flow.reported_uninit,
            blk.term_uninit,
        )
        var eu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(exc_e)
        if eu.is_valid():
            if case .decl_ref(_, _) = (
                dm.files.asts[Int(cfg.ast_idx)].get_expr(eu).kind
            ):
                if case .some(epr) = layout.resolve_place_bits(
                    cfg, dm.files.asts[Int(cfg.ast_idx)], eu, dm, phase3
                ):
                    exc_slot = epr.slot_idx
    if catch_bb.is_valid():
        var cbi = Int(catch_bb.raw)
        if cbi < n_blocks:
            var old_em = flow.exc_must[cbi].copy()
            var old_el = flow.exc_may[cbi].copy()
            flow.exc_must[cbi].merge_join(blk.cur_must)
            flow.exc_may[cbi].merge_may_be_live(blk.cur_may)
            if flow.exc_must[cbi] != old_em or flow.exc_may[cbi] != old_el:
                blk.any_changed = True
    elif blk.emit:
        _check_exit_state(
            cfg,
            layout,
            blk.cur_must,
            blk.cur_may,
            flow.field_moved_slots,
            is_throw_exit=True,
            returned_slot=exc_slot,
            exit_span=rspan,
            dm=dm,
            sealed=sealed,
            diag=diag,
            eval_ctx=eval_ctx,
            emitted_abandoned=flow.emitted_abandoned,
            emitted_out_uninit=flow.emitted_out_uninit,
            emitted_partial_move=flow.emitted_partial_move,
            proven_deinit_slots=ImmSpan(blk.cur_deinit_ok),
        )


@inline(.never)
def _finish_value_sema_block_term(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut blk: _ValueSemaBlockState,
):
    match cfg.blocks[blk.bi].term:
        case .cond_branch(ce, _, _) | .switch_branch(ce, _):
            _check_reads_in_expr(
                ce,
                cfg,
                dm.files.asts[Int(cfg.ast_idx)],
                layout,
                blk.cur_must,
                dm,
                phase3,
                blk.emit,
                flow.reported_uninit,
                blk.term_uninit,
            )
        case .ret(ret_e, rspan):
            _handle_vs_term_ret(
                ret_e,
                rspan,
                cfg,
                layout,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                flow,
                blk,
            )
        case .raise_exc(exc_e, catch_bb, rspan):
            _handle_vs_term_raise(
                exc_e,
                catch_bb,
                rspan,
                cfg,
                layout,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                flow,
                blk,
            )
        case .incomplete():
            if blk.emit:
                _check_exit_state(
                    cfg,
                    layout,
                    blk.cur_must,
                    blk.cur_may,
                    flow.field_moved_slots,
                    is_throw_exit=False,
                    returned_slot=-1,
                    exit_span=cfg.span,
                    dm=dm,
                    sealed=sealed,
                    diag=diag,
                    eval_ctx=eval_ctx,
                    emitted_abandoned=flow.emitted_abandoned,
                    emitted_out_uninit=flow.emitted_out_uninit,
                    emitted_partial_move=flow.emitted_partial_move,
                    proven_deinit_slots=ImmSpan(blk.cur_deinit_ok),
                )
        case _:
            pass


@inline(.never)
def _finalize_value_sema_block(
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    var blk: _ValueSemaBlockState,
) -> Bool:
    # Emit collected `E-UNINIT-READ` diagnostics from this block (final pass only)
    if blk.emit:
        for di in range(len(blk.pending_uninit_diags)):
            _ = diag.emit(
                "E-UNINIT-READ",
                blk.pending_uninit_diags[di][0],
                blk.pending_uninit_diags[di][1],
            )
    var n_slots_vs = len(layout.slots)
    if blk.block_had_assump:
        for si_d in range(n_slots_vs):
            if (
                not blk.cur_deinit_ok[si_d]
                and layout.slots[si_d].is_owned_obligation
                and blk.cur_may.is_any_present(layout.slots[si_d])
            ):
                var dchk = evaluate_is_deinitable(
                    layout.slots[si_d].type_id,
                    dm,
                    sealed,
                    eval_ctx,
                    cfg.fn_decl,
                )
                if dchk.verdict == TriBool.yes:
                    blk.cur_deinit_ok[si_d] = True
    _finish_value_sema_block_term(
        cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
    )
    if blk.emit:
        for di in range(len(blk.term_uninit)):
            _ = diag.emit(
                "E-UNINIT-READ", blk.term_uninit[di][0], blk.term_uninit[di][1]
            )
    var deinit_changed = False
    for si_d in range(n_slots_vs):
        if blk.cur_deinit_ok[si_d] != flow.out_deinit_ok[blk.bi][si_d]:
            deinit_changed = True
            break
    var changed = blk.any_changed
    if (
        blk.cur_must != flow.out_must[blk.bi]
        or blk.cur_may != flow.out_may[blk.bi]
        or deinit_changed
    ):
        flow.out_must[blk.bi] = blk.cur_must.copy()
        flow.out_may[blk.bi] = blk.cur_may.copy()
        flow.out_deinit_ok[blk.bi] = blk.cur_deinit_ok.copy()
        changed = True
    return changed


@inline(.never)
def _process_value_sema_block(
    bb: CfgBlockId,
    entry_idx: Int,
    emit: Bool,
    cfg: SemanticCFG,
    layout: FnLifetimeLayout,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    mut flow: _ValueSemaFlowState,
    mut any_changed: Bool,
):
    var bi = Int(bb.raw)
    var blk = _enter_value_sema_block(
        bb,
        bi,
        entry_idx,
        emit,
        cfg,
        layout,
        dm,
        sealed,
        diag,
        eval_ctx,
        phase3,
        flow,
    )
    if not blk.is_reachable:
        return
    _apply_value_sema_match_arm_entry(
        bb, emit, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
    )
    # Push block-level parametric `comptime if` assumptions for this block
    var block_assump_guard = eval_ctx.assumptions.push_assumption_scope()
    ref blk_assumps = cfg.blocks[bi].active_assumptions
    for bai in range(len(blk_assumps)):
        if blk_assumps[bai].is_valid():
            _push_sealed_prop_assumption_vs(
                cfg.fn_decl, blk_assumps[bai], dm, sealed, eval_ctx
            )
    # Process every op in `bb`
    ref bops = cfg.blocks[bi].ops
    var cur_stmt_id = StmtId.INVALID
    for oi in range(len(bops)):
        var op = cfg.ops[Int(bops[oi].raw)].copy()
        if op.stmt_id != cur_stmt_id:
            cur_stmt_id = op.stmt_id
            blk.stmt_transfers.clear()
        _transfer_value_sema_op(
            op, cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk
        )
    if _finalize_value_sema_block(
        cfg, layout, dm, sealed, diag, eval_ctx, phase3, flow, blk^
    ):
        any_changed = True
    eval_ctx.assumptions.pop_assumption_scope(block_assump_guard)


def check_cfg_value_sema(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    extra_origin_uses: Dict[CfgOpId, List[CfgValueId]],
    emit_diags: Bool = True,
) -> ValueSemaResult:
    """Runs complete Phase 5 value-semantics & lifetime analysis on one `SemanticCFG`.
    """
    var res = ValueSemaResult()
    if cfg.is_skipped or len(cfg.blocks) == 0 or not cfg.entry.is_valid():
        return res^
    if not cfg.file_id.is_valid() or Int(cfg.ast_idx) >= len(dm.files.asts):
        return res^
    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
        var fn_ent = dm.arenas.decls.get_entry(cfg.fn_decl).copy()
        if (
            fn_ent.is_erroneous
            or cfg.fn_decl in phase3.typed_info.poisoned_decls
        ):
            return res^

    var layout = build_fn_lifetime_layout(cfg, dm, sealed)
    res.layout = layout.copy()
    var eval_ctx = EvalContext()
    _ = sealed.apply_fn_assumptions(cfg.fn_decl, dm, eval_ctx)
    _install_entry_block_comptime_assert_assumptions(cfg, dm, sealed, eval_ctx)
    var flow = _init_value_sema_flow_state(cfg, layout, dm, phase3)
    var entry_idx = Int(cfg.entry.raw)

    # Forward RPO fixpoint followed by 1 final diagnostic-emitting pass
    var rpo_len = len(cfg.dom.rpo_order)
    var converged = False
    var iter = 0
    while True:
        var is_final_pass = converged or iter >= MAX_VALUE_SEMA_DATAFLOW_ITERS
        var emit = is_final_pass and emit_diags
        var any_changed = False
        iter += 1
        for ri in range(rpo_len):
            _process_value_sema_block(
                cfg.dom.rpo_order[ri],
                entry_idx,
                emit,
                cfg,
                layout,
                dm,
                sealed,
                diag,
                eval_ctx,
                phase3,
                flow,
                any_changed,
            )
        if is_final_pass:
            break
        if not any_changed:
            converged = True

    # Reverse ASAP `__deinit__`, borrow-extension & `#7759` loop field-store check
    var asap_res = _run_reverse_asap_and_borrow_check(
        cfg, layout, extra_origin_uses, dm, origins, diag, phase3, emit_diags
    )
    res.asap_last_use = asap_res[0].copy()
    res.loop_live_backedge_values = asap_res[1].copy()
    res.loop_exit_destroy_blocks = asap_res[2].copy()

    # `RaiseContext` error-type unification & origin-escape checks
    if emit_diags:
        _check_cfg_raise_contexts(
            cfg, dm, sealed, origins, diag, eval_ctx, phase3
        )
    return res^


def check_cfgs_value_sema(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    extra_origin_uses_list: List[Dict[CfgOpId, List[CfgValueId]]],
    emit_diags: Bool = True,
    cancel: CancelToken = CancelToken.none(),
) -> List[ValueSemaResult]:
    """Runs Phase 5 value-semantics & lifetime checking across all lowered CFGs.
    """
    var results = List[ValueSemaResult](capacity=len(cfgs))
    var empty_extra = Dict[CfgOpId, List[CfgValueId]]()
    for i in range(len(cfgs)):
        if cancel.is_cancelled():
            break
        if i < len(extra_origin_uses_list):
            results.append(
                check_cfg_value_sema(
                    cfgs[i],
                    dm,
                    sealed,
                    origins,
                    diag,
                    phase3,
                    extra_origin_uses_list[i],
                    emit_diags,
                )
            )
        else:
            results.append(
                check_cfg_value_sema(
                    cfgs[i],
                    dm,
                    sealed,
                    origins,
                    diag,
                    phase3,
                    empty_extra,
                    emit_diags,
                )
            )
    return results^
