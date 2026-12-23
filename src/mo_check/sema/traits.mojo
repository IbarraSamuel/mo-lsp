"""Phase 3 Nominal Trait System: &, Some[Trait], conditional/negated conformances, __extension (MOCO-522), lazy CALROC, and upcast/downcast."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.memory import Pointer
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.assumptions import (
    AssumptionGuard,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    WhereAssumptionSet,
)
from mo_check.eval.sig_finalize import materialize_and_finalize_decl_sig
from mo_check.eval.comptime_cf import (
    eval_comptime_ast_expr,
    is_floating_dtype_code,
    resolve_mojo_source_alias_refs_in_pe,
)
from mo_check.eval.propositions import (
    ConstraintCheckOutcome,
    _check_struct_conforms_via_assumptions,
    check_conformance_with_assumptions,
    check_trait_type_conformance,
    discharge_constraint_list,
    eval_conformance_condition_expr,
    fold_proposition,
    normalize_conformance_param_args,
    refine_type_with_assumptions,
)
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    IndexParameterReplacer,
    eval_param_expr_with_inliner,
)
from mo_check.ir.decls import (
    DeclArena,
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
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConformanceCacheKey,
    ConformanceQueryResult,
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    ConstraintArena,
    ConstraintNode,
    TraitRefArena,
    TraitRefNode,
    WitnessKind,
    WitnessRecord,
)
from mo_check.ir.transform import (
    IndexToDeclHook,
    TraitSelfMatcher,
    TraitSelfSubstHook,
    run_ir_transform_pe,
    run_ir_transform_type,
    subst_decl_refs_in_pe,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.bridge_origins import extract_origin_from_pvalue
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.module_loader import ModuleSpecKind
from mo_check.sema.solver_ctx import (
    DeferredTypingContext,
    M4InferenceState,
    _is_never_type,
    are_fn_access_contracts_compatible,
    canonicalize_simd_type_for_unify,
    unify_types,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstConformanceSpec,
    AstMagicKind,
    ExprKind,
    StmtKind,
)
from .traits_cond import (
    _collect_cond_param_struct_tids,
    _tr_simd_fails_indexer,
    _tr_unwrap_dtype_pe,
)


# ==============================================================================
# 1. Data Structures & M4a -> M4b Fn Witness Hook
# ==============================================================================


@fieldwise_init
struct TraitMemberLookupResult(Copyable, Deinitable):
    """Result of resolving a member on a trait, intersection, or Some[Trait]."""

    var found: Bool
    var trait_ref: TraitRefId
    var member_decl: DeclId
    var member_kind: DeclKind
    var substituted_type: TypeId
    var is_default_impl: Bool


enum MetatypeConversionKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case upcast
    case downcast
    case rejected


@fieldwise_init
struct MetatypeConversionResult(Copyable, Deinitable):
    var kind: MetatypeConversionKind
    var param_expr: ParamExprId
    var diag_id: DiagId


# ==============================================================================
# 2. Internal Helpers (Interner Lookups, AST Helpers, Self Substitution)
# ==============================================================================


def _unwrap_meta_tid(type_arena: TypeArena, tid: TypeId) -> TypeId:
    var c = type_arena.resolve_canonical(tid)
    if not c.is_valid() or Int(c.raw) >= Int(type_arena.count()):
        return c
    if case .meta_type(inner) = type_arena.get(c).kind:
        return type_arena.resolve_canonical(inner)
    return c


def _unwrap_import_decl_safe(mut dm: DeclMaterializer, d_in: DeclId) -> DeclId:
    var cur = d_in
    var steps = 0
    while (
        steps < 8
        and dm.arenas.decls.is_valid_id(cur)
        and dm.arenas.decls.get_entry(cur).kind == DeclKind.import_decl
    ):
        if case .some(nxt) = dm.import_resolved_target.get(cur):
            cur = nxt
            steps += 1
        else:
            break
    return cur


def _lookup_stdlib_trait_ref(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    name: StaticString,
    use_site: FileSpan,
) -> Optional[TraitRefId]:
    var sym = dm.arenas.interner.intern(name)
    var hits: List[DeclId]
    try:
        hits = dm.lookup_in_scope_with_wildcards(diag, scope, sym, use_site)
    except:
        hits = List[DeclId]()
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym)
    for i in range(len(hits)):
        var d = _unwrap_import_decl_safe(dm, hits[i])
        if (
            dm.arenas.decls.is_valid_id(d)
            and dm.arenas.decls.get_entry(d).kind == DeclKind.import_decl
            and not dm.active_decls.contains(d)
        ):
            var _sp_imp = diag.begin_spec_scope()
            try:
                d = dm._unwrap_import_resolving(diag, d, use_site)
            except:
                pass
            diag.end_spec_scope_rollback(_sp_imp)
        if not dm.arenas.decls.is_valid_id(d):
            continue
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.is_erroneous or e.kind != DeclKind.trait_decl:
            continue
        if not dm.arenas.decls.has_signature(
            d
        ) and not dm.active_decls.contains(d):
            try:
                _ = dm.resolve_decl_signature(diag, d, use_site)
            except:
                continue
        if not dm.arenas.decls.has_signature(d):
            continue
        var sig = dm.arenas.decls.get_signature(d).copy()
        if sig.type_id.is_valid():
            var inner = _unwrap_meta_tid(dm.arenas.types, sig.type_id)
            if case .trait_type(tref) = dm.arenas.types.get(inner).kind:
                return tref
    var sk = StdSymbols.classify_name(name)[0]
    var pd = dm.arenas.std_symbols.primary_decl_for_kind(sk)
    if (
        dm.arenas.decls.is_valid_id(pd)
        and dm.arenas.decls.get_entry(pd).kind == DeclKind.trait_decl
        and not dm.arenas.decls.get_entry(pd).is_erroneous
    ):
        if not dm.arenas.decls.has_signature(
            pd
        ) and not dm.active_decls.contains(pd):
            try:
                _ = dm.resolve_decl_signature(diag, pd, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(pd):
            var psig = dm.arenas.decls.get_signature(pd).copy()
            if psig.type_id.is_valid():
                var pinner = _unwrap_meta_tid(dm.arenas.types, psig.type_id)
                if case .trait_type(ptref) = dm.arenas.types.get(pinner).kind:
                    return ptref
    return None


def _lookup_stdlib_struct_decl(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    name: StaticString,
    use_site: FileSpan,
) -> Optional[DeclId]:
    var sym = dm.arenas.interner.intern(name)
    var hits: List[DeclId]
    try:
        hits = dm.lookup_in_scope_with_wildcards(diag, scope, sym, use_site)
    except:
        hits = List[DeclId]()
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym)
    for i in range(len(hits)):
        var d = _unwrap_import_decl_safe(dm, hits[i])
        if (
            dm.arenas.decls.is_valid_id(d)
            and dm.arenas.decls.get_entry(d).kind == DeclKind.import_decl
            and not dm.active_decls.contains(d)
        ):
            var _sp_imp = diag.begin_spec_scope()
            try:
                d = dm._unwrap_import_resolving(diag, d, use_site)
            except:
                pass
            diag.end_spec_scope_rollback(_sp_imp)
        if not dm.arenas.decls.is_valid_id(d):
            continue
        var e = dm.arenas.decls.get_entry(d).copy()
        if e.is_erroneous:
            continue
        if (
            e.kind == DeclKind.struct_decl
            or e.kind == DeclKind.enum_decl
            or e.kind == DeclKind.union_decl
        ):
            return d
    return None


def _trait_name(
    trait_arena: TraitRefArena,
    decl_arena: DeclArena,
    interner: StringInterner,
    tref: TraitRefId,
) -> String:
    if not tref.is_valid() or Int(tref.raw) >= Int(trait_arena.count()):
        return String("<trait>")
    ref node = trait_arena.get(tref)
    if node.is_closure_trait:
        return String("<closure-trait>")
    if decl_arena.is_valid_id(node.decl):
        return String(
            interner.resolve_ref(decl_arena.get_entry(node.decl).name_sym)
        )
    return String("<trait>")


def _type_name_for_diag(
    type_arena: TypeArena,
    decl_arena: DeclArena,
    trait_arena: TraitRefArena,
    interner: StringInterner,
    tid: TypeId,
) -> String:
    var c = type_arena.resolve_canonical(tid)
    if not c.is_valid() or Int(c.raw) >= Int(type_arena.count()):
        return String("<invalid-type>")
    match type_arena.get(c).kind:
        case .struct_type(d, _):
            if decl_arena.is_valid_id(d):
                return String(
                    interner.resolve_ref(decl_arena.get_entry(d).name_sym)
                )
            return String("<struct>")
        case .trait_type(tr):
            return _trait_name(trait_arena, decl_arena, interner, tr)
        case .trait_intersection(tspan):
            var tv = type_arena.trait_ref_slice_view(tspan)
            var out = String("")
            for i in range(len(tv)):
                if i > 0:
                    out += " & "
                out += _trait_name(trait_arena, decl_arena, interner, tv[i])
            return out
        case .some_trait(inner):
            return String(
                "Some[",
                _type_name_for_diag(
                    type_arena, decl_arena, trait_arena, interner, inner
                ),
                "]",
            )
        case .param_decl_type(pd):
            if decl_arena.is_valid_id(pd):
                return String(
                    interner.resolve_ref(decl_arena.get_entry(pd).name_sym)
                )
            return String("<param>")
        case .meta_type(inner):
            return _type_name_for_diag(
                type_arena, decl_arena, trait_arena, interner, inner
            )
        case .type_type():
            return String("AnyType")
        case .never_type():
            return String("Never")
        case .none_type():
            return String("None")
        case _:
            return String("<type>")


def _is_raw_mlir_type_kind(kind: TypeKind) -> Bool:
    match kind:
        case (
            .non_struct_type()
            | .mlir_index_type()
            | .mlir_int_type(_, _)
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .pop_array_type(_, _)
            | .pop_union_type(_)
            | .mlir_deferred_type(_)
            | .mlir_opaque_type(_)
            | .pointer_type(_, _, _)
            | .simd_type(_, _)
            | .kgen_struct_type(_, _, _, _)
            | .variant_type(_)
            | .untagged_union_type(_)
            | .origin_type(_)
            | .origin_set_type()
            | .dtype_type()
        ):
            return True
        case _:
            return False


struct DmTraitSelfMatcher[decls_o: ImmOrigin, imp_o: ImmOrigin](
    Movable, TraitSelfMatcher
):
    """DeclMaterializer-backed matcher for `ir/transform.mojo:TraitSelfSubstHook`.
    """

    var decls: Pointer[DeclArena, Self.decls_o]
    var import_map: Pointer[Dict[DeclId, DeclId], Self.imp_o]
    var uself_sym: UInt32
    var trait_decl_1: DeclId
    var trait_decl_2: DeclId
    var match_uself_in_type: Bool
    var require_parent_for_uself: Bool
    var unwrap_imports: Bool

    def __init__(
        out self,
        decls: Pointer[DeclArena, Self.decls_o],
        import_map: Pointer[Dict[DeclId, DeclId], Self.imp_o],
        uself_sym: UInt32,
        trait_decl_1: DeclId,
        trait_decl_2: DeclId = DeclId.INVALID,
        match_uself_in_type: Bool = True,
        require_parent_for_uself: Bool = True,
        unwrap_imports: Bool = False,
    ):
        self.decls = decls
        self.import_map = import_map
        self.uself_sym = uself_sym
        self.trait_decl_1 = trait_decl_1
        self.trait_decl_2 = trait_decl_2
        self.match_uself_in_type = match_uself_in_type
        self.require_parent_for_uself = require_parent_for_uself
        self.unwrap_imports = unwrap_imports

    def is_self_param_decl(
        self, pd: DeclId, is_pe: Bool
    ) -> Bool __accesses(none Self.imp_o):
        if not self.decls[].is_valid_id(pd):
            return False
        var pe = self.decls[].get_entry(pd).copy()
        if pe.name_sym == StringInterner.SYM_SELF_TYPE:
            return True
        if pe.name_sym == self.uself_sym:
            if is_pe:
                return True
            if not self.match_uself_in_type:
                return False
            if self.require_parent_for_uself:
                return (
                    not self.trait_decl_1.is_valid()
                    or pe.parent_decl == self.trait_decl_1
                )
            return True
        return False

    def is_matching_trait_decl(self, td_in: DeclId) -> Bool:
        if not self.decls[].is_valid_id(td_in):
            return False
        var td = td_in
        if self.unwrap_imports:
            for _ in range(16):
                if (
                    self.decls[].is_valid_id(td)
                    and self.decls[].get_entry(td).kind == DeclKind.import_decl
                ):
                    if case .some(ntd) = self.import_map[].get(td):
                        td = ntd
                        continue
                break
        return (self.trait_decl_1.is_valid() and td == self.trait_decl_1) or (
            self.trait_decl_2.is_valid() and td == self.trait_decl_2
        )


def _substitute_self_in_type(
    tid: TypeId,
    target_type: TypeId,
    trait_decl: DeclId,
    mut dm: DeclMaterializer,
    depth: Int = 0,
    self_param_depth: UInt16 = 0,
) -> TypeId:
    """Replaces Self / _Self references from trait_decl with target_type in O(|V|).
    """
    _ = depth
    if not tid.is_valid() or not target_type.is_valid():
        return tid
    var uself_sym = dm.arenas.interner.intern("_Self")
    var idx_depth = Optional[UInt16](None)
    if (
        dm.arenas.decls.is_valid_id(trait_decl)
        and dm.arenas.decls.get_entry(trait_decl).kind == DeclKind.trait_decl
    ):
        idx_depth = self_param_depth
    var matcher = DmTraitSelfMatcher(
        Pointer(to=dm.arenas.decls),
        Pointer(to=dm.import_resolved_target),
        uself_sym,
        trait_decl,
        DeclId.INVALID,
        match_uself_in_type=True,
        require_parent_for_uself=True,
        unwrap_imports=False,
    )
    var hook = TraitSelfSubstHook(
        target_type,
        matcher^,
        self_index_depth=idx_depth,
        replace_struct_matching_trait=True,
        preserve_some_trait_of_trait_type=True,
    )
    return run_ir_transform_type(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        hook,
    )


def _extract_string_lit_from_expr(
    mut dm: DeclMaterializer, ast_idx: UInt32, expr_id: ExprId
) -> Optional[String]:
    if not expr_id.is_valid():
        return None
    var u = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return None
    var ekind = dm.files.asts[Int(ast_idx)].get_expr(u).kind
    if case .string_lit(sym_span, _) = ekind:
        var sv = dm.files.asts[Int(ast_idx)].view_syms(sym_span)
        var out = String("")
        for i in range(len(sv)):
            out += String(dm.arenas.interner.resolve_ref(sv[i]))
        return out
    return None


def _is_trait_method_default_impl(
    dm: DeclMaterializer, fn_decl: DeclId
) -> Bool:
    """Returns True if trait method has concrete body/`pass`, False if body is `...` / abstract.
    """
    if not dm.arenas.decls.is_valid_id(fn_decl):
        return False
    if case .some(aref) = dm.decl_ast_ref.find(fn_decl):
        var fid = aref[0]
        var sid = aref[1]
        if Int(fid.raw) < len(dm.files.entries):
            var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
            var st_kind = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
            if case .def_decl(dd_idx) = st_kind:
                var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
                var bview = dm.files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
                var n_stmts = len(bview)
                if n_stmts == 0:
                    return False
                var idx = 0
                if idx < n_stmts:
                    var sk0 = (
                        dm.files.asts[Int(ast_idx)].get_stmt(bview[idx]).kind
                    )
                    if case .expr_stmt(e0) = sk0:
                        var u0 = dm.files.asts[Int(ast_idx)].unwrap_parens(e0)
                        if u0.is_valid():
                            var u0_kind = (
                                dm.files.asts[Int(ast_idx)].get_expr(u0).kind
                            )
                            if case .string_lit(_, _) = u0_kind:
                                idx += 1
                if idx >= n_stmts:
                    return False
                if idx + 1 == n_stmts:
                    var sk_rem = (
                        dm.files.asts[Int(ast_idx)].get_stmt(bview[idx]).kind
                    )
                    if case .ellipsis_stmt() = sk_rem:
                        return False
                    if case .expr_stmt(er) = sk_rem:
                        var ur = dm.files.asts[Int(ast_idx)].unwrap_parens(er)
                        if ur.is_valid():
                            var ur_kind = (
                                dm.files.asts[Int(ast_idx)].get_expr(ur).kind
                            )
                            if case .ellipsis_lit() = ur_kind:
                                return False
                return True
    if dm.arenas.decls.has_body(fn_decl):
        var body = dm.arenas.decls.get_body(fn_decl).copy()
        if body.comptime_value:
            return True
    return False


def _is_defaulted_associated_alias(
    dm: DeclMaterializer, alias_decl: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(alias_decl):
        return False
    if case .some(aref) = dm.decl_ast_ref.find(alias_decl):
        var fid = aref[0]
        var sid = aref[1]
        if Int(fid.raw) < len(dm.files.entries):
            var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
            var st_kind = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
            if case .comptime_decl(cd_idx) = st_kind:
                var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
                return cd.init_expr.is_valid()
    if dm.arenas.decls.has_body(alias_decl):
        var body = dm.arenas.decls.get_body(alias_decl).copy()
        return body.init_expr.is_valid() or Bool(body.comptime_value)
    return False


# ==============================================================================
# 3. Trait Intersection & `&` Composition (MOCO-4627, T2-E9, T2-E12)
# ==============================================================================


def canonicalize_trait_intersection(
    mut trait_arena: TraitRefArena,
    mut type_arena: TypeArena,
    decl_arena: DeclArena,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    members: ImmSpan[TraitRefId, _],
    span: FileSpan,
) -> Tuple[TypeId, List[TraitRefId]]:
    """Canonicalizes trait composition (06 §2.1, MOCO-4627, T2-E9).

    - Propagates Rule E2 silently for erroneous members.
    - Enforces at most 1 closure trait (MOCO-4627 -> `"closure-trait-composition"`).
    - Strips implied ancestors (including implicit `AnyType`).
    - Insertion-sorts by raw `TraitRefId`, deduplicates, and checks associated `comptime` compatibility.
    - Collapses length-1 result to `TypeKind.trait_type`.
    """
    if len(members) == 0:
        var empty_id = type_arena.type_type()
        return (empty_id, List[TraitRefId]())

    var seen_closures = Set[TraitRefId]()
    for i in range(len(members)):
        var tid = members[i]
        if not tid.is_valid() or Int(tid.raw) >= Int(trait_arena.count()):
            continue
        ref node = trait_arena.get(tid)
        if node.is_erroneous and node.primary_diag.is_valid():
            return (
                type_arena.make_error_type(node.primary_diag),
                List[TraitRefId](),
            )
        if node.is_closure_trait:
            seen_closures.add(tid)
        var ancs_cl = trait_arena.snapshot_canonical_ancestors(tid)
        for ci_cl in range(len(ancs_cl)):
            var anc_cl = ancs_cl[ci_cl]
            if (
                anc_cl.is_valid()
                and Int(anc_cl.raw) < Int(trait_arena.count())
                and trait_arena.get(anc_cl).is_closure_trait
            ):
                seen_closures.add(anc_cl)

    if len(seen_closures) > 1:
        var did = diag.emit(
            "closure-trait-composition",
            span,
            "cannot compose more than one function/closure trait",
        )
        return (type_arena.make_error_type(did), List[TraitRefId]())

    var implied = Set[TraitRefId]()
    for i in range(len(members)):
        var tid = members[i]
        if not tid.is_valid() or Int(tid.raw) >= Int(trait_arena.count()):
            continue
        var ancs = trait_arena.snapshot_canonical_ancestors(tid)
        for j in range(len(ancs)):
            if ancs[j] != tid:
                implied.add(ancs[j])

    var reduced = List[TraitRefId]()
    for i in range(len(members)):
        var tid = members[i]
        if tid not in implied:
            reduced.append(tid)
    if len(reduced) == 0:
        for i in range(len(members)):
            reduced.append(members[i])

    for i in range(1, len(reduced)):
        var key = reduced[i]
        var j = i - 1
        while j >= 0 and reduced[j].raw > key.raw:
            reduced[j + 1] = reduced[j]
            j -= 1
        reduced[j + 1] = key

    var dedup = List[TraitRefId]()
    for i in range(len(reduced)):
        if len(dedup) == 0 or dedup[len(dedup) - 1] != reduced[i]:
            dedup.append(reduced[i])

    # Associated comptime compatibility check across surviving members (06 §2.1 #4)
    if len(dedup) > 1:
        var seen_aliases = Dict[UInt32, Tuple[TraitRefId, TypeId]]()
        for i in range(len(dedup)):
            var tr = dedup[i]
            if not tr.is_valid() or Int(tr.raw) >= Int(trait_arena.count()):
                continue
            var tdecl = trait_arena.get(tr).decl
            if not decl_arena.is_valid_id(tdecl) or not decl_arena.has_body(
                tdecl
            ):
                continue
            var cview = decl_arena.decl_ids_view(
                decl_arena.get_body(tdecl).child_decls
            )
            for ci in range(len(cview)):
                var cd = cview[ci]
                if not decl_arena.is_valid_id(cd):
                    continue
                var ce = decl_arena.get_entry(cd).copy()
                if (
                    ce.kind != DeclKind.alias_decl
                    or not decl_arena.has_signature(cd)
                ):
                    continue
                var ctid = type_arena.resolve_canonical(
                    decl_arena.get_signature(cd).type_id
                )
                if case .some(prev) = seen_aliases.find(ce.name_sym):
                    var prev_tid = type_arena.resolve_canonical(prev[1])
                    if (
                        ctid.is_valid()
                        and prev_tid.is_valid()
                        and ctid != prev_tid
                    ):
                        var mname = String(interner.resolve_ref(ce.name_sym))
                        var did = diag.emit(
                            "trait-composition-alias-conflict",
                            span,
                            String(
                                "associated comptime '",
                                mname,
                                (
                                    "' has incompatible annotations across"
                                    " composed traits"
                                ),
                            ),
                        )
                        return (
                            type_arena.make_error_type(did),
                            List[TraitRefId](),
                        )
                else:
                    seen_aliases[ce.name_sym] = (tr, ctid)

    if len(dedup) == 1:
        var tid = type_arena.intern(TypeKind.trait_type(dedup[0]))
        return (tid, dedup^)
    var itid = type_arena.make_trait_intersection(ImmSpan(dedup))
    return (itid, dedup^)


def _collect_amp_operand_traits(
    tid_in: TypeId,
    mut trait_arena: TraitRefArena,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
) -> Optional[List[TraitRefId]]:
    var tid = _unwrap_meta_tid(type_arena, tid_in)
    if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
        return None
    var out = List[TraitRefId]()
    match type_arena.get(tid).kind:
        case .trait_type(tref):
            out.append(tref)
            return out^
        case .trait_intersection(tspan):
            var tv = type_arena.trait_ref_slice_view(tspan)
            for i in range(len(tv)):
                out.append(tv[i])
            return out^
        case .fn_type(_, _, _, meta_idx):
            # Non-thin fn_type is a closure trait; encode fn_tid into params so distinct closure types never collide
            var is_thin = False
            if type_arena.has_fn_metadata(meta_idx):
                is_thin = type_arena.fn_metadata(meta_idx).is_thin
            if is_thin:
                return None
            var p_list: List[ParamExprId] = [expr_store.make_type(tid)]
            var pspan = type_arena.intern_param_slice(ImmSpan(p_list))
            var empty_tr = List[TraitRefId]()
            var ctref = trait_arena.intern_trait_ref(
                DeclId.INVALID,
                pspan,
                ImmSpan(empty_tr),
                ImmSpan(empty_tr),
                is_closure_trait=True,
            )
            out.append(ctref)
            return out^
        case _:
            return None


def disambiguate_amp_expr(
    lhs_tid: TypeId,
    rhs_tid: TypeId,
    mut trait_arena: TraitRefArena,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    decl_arena: DeclArena,
    interner: StringInterner,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[Tuple[TypeId, List[TraitRefId]]]:
    """Disambiguates `lhs & rhs`: returns trait intersection if both are traits/closure-traits, else None (bitwise `__and__`).
    """
    var lt_opt = _collect_amp_operand_traits(
        lhs_tid, trait_arena, type_arena, expr_store
    )
    var rt_opt = _collect_amp_operand_traits(
        rhs_tid, trait_arena, type_arena, expr_store
    )
    if not lt_opt or not rt_opt:
        return None
    var members = lt_opt.value().copy()
    var r_list = rt_opt.value().copy()
    for i in range(len(r_list)):
        members.append(r_list[i])
    return canonicalize_trait_intersection(
        trait_arena,
        type_arena,
        decl_arena,
        interner,
        diag,
        ImmSpan(members),
        span,
    )


# ==============================================================================
# 4. Conditional & Negated Conformances + MOCO-4250 Propagation
# ==============================================================================


def canonicalize_trait_constraints_moco4250[
    F: def(ConstraintId, ConstraintId) -> ConstraintId
](
    mut trait_arena: TraitRefArena,
    canonical_symbols: ImmSpan[TraitRefId, _],
    explicit_map: Dict[TraitRefId, ConstraintId],
    any_type_trait_id: TraitRefId,
    unconditional_id: ConstraintId,
    or_fn: F,
) -> List[ConstraintId]:
    """MOCO-4250 fix: unmapped ancestor traits inherit the disjunction of derived
    conditions from traits in `canonical_symbols` that refine them, EXCEPT `AnyType`,
    which stays unconditional (`unconditional_id`).
    """
    var result = List[ConstraintId]()
    for i in range(len(canonical_symbols)):
        var sym = canonical_symbols[i]
        if case .some(explicit_c) = explicit_map.find(sym):
            result.append(explicit_c)
            continue
        if any_type_trait_id.is_valid() and sym == any_type_trait_id:
            result.append(unconditional_id)
            continue

        var inherited = ConstraintId.INVALID
        for j in range(len(canonical_symbols)):
            var derived = canonical_symbols[j]
            if derived == sym:
                continue
            if case .some(derived_c) = explicit_map.find(derived):
                if not derived.is_valid() or Int(derived.raw) >= Int(
                    trait_arena.count()
                ):
                    continue
                var anc = trait_arena.snapshot_canonical_ancestors(derived)
                var refines_sym = False
                for k in range(len(anc)):
                    if anc[k] == sym:
                        refines_sym = True
                        break
                if refines_sym:
                    if derived_c == unconditional_id:
                        inherited = unconditional_id
                        break
                    if not inherited.is_valid():
                        inherited = derived_c
                    else:
                        inherited = or_fn(inherited, derived_c)

        result.append(inherited if inherited.is_valid() else unconditional_id)
    return result^


def canonicalize_struct_conformance_constraints(
    mut dm: DeclMaterializer,
    canonical_symbols: ImmSpan[TraitRefId, _],
    explicit_map: Dict[TraitRefId, ConstraintId],
    any_type_trait_id: TraitRefId,
    unconditional_id: ConstraintId,
) -> List[ConstraintId]:
    """Concrete wrapper around `canonicalize_trait_constraints_moco4250` using ParamExprStore logical_or.
    """
    var result = List[ConstraintId]()
    for i in range(len(canonical_symbols)):
        var sym = canonical_symbols[i]
        if case .some(explicit_c) = explicit_map.find(sym):
            result.append(explicit_c)
            continue
        if any_type_trait_id.is_valid() and sym == any_type_trait_id:
            result.append(unconditional_id)
            continue

        var inherited = ConstraintId.INVALID
        for j in range(len(canonical_symbols)):
            var derived = canonical_symbols[j]
            if derived == sym:
                continue
            if case .some(derived_c) = explicit_map.find(derived):
                if not derived.is_valid() or Int(derived.raw) >= Int(
                    dm.arenas.traits.count()
                ):
                    continue
                var anc = dm.arenas.traits.snapshot_canonical_ancestors(derived)
                var refines_sym = False
                for k in range(len(anc)):
                    if anc[k] == sym:
                        refines_sym = True
                        break
                if refines_sym:
                    if derived_c == unconditional_id:
                        inherited = unconditional_id
                        break
                    if not inherited.is_valid():
                        inherited = derived_c
                    else:
                        var p1 = dm.arenas.constraints.get(
                            inherited
                        ).proposition if dm.arenas.constraints.is_valid_id(
                            inherited
                        ) else ParamExprId.INVALID
                        var p2 = dm.arenas.constraints.get(
                            derived_c
                        ).proposition if dm.arenas.constraints.is_valid_id(
                            derived_c
                        ) else ParamExprId.INVALID
                        if p1.is_valid() and p2.is_valid():
                            var args: List[ParamExprId] = [p1, p2]
                            var bool_tid = dm.arenas.types.intern(
                                TypeKind.mlir_int_type(1, False)
                            )
                            var or_prop = dm.arenas.param_exprs.fold_param_op(
                                ParamOpCode.logical_or,
                                dm.arenas.param_exprs.push_args(ImmSpan(args)),
                                bool_tid,
                            )
                            inherited = dm.arenas.constraints.intern(or_prop)
        result.append(inherited if inherited.is_valid() else unconditional_id)
    return result^


def _normalize_nary_bool_prop(
    mut dm: DeclMaterializer,
    prop: ParamExprId,
    depth: Int = 0,
) -> ParamExprId:
    """Normalizes n-ary `.mojoc` `logical_and`/`logical_or` (`len(args) != 2`)
    and boolean `select` idioms into binary ops so `eval_conformance_condition_expr`
    evaluates 3+ clause conformances (e.g. `Dict.Copyable`, `Dict.Deinitable`) soundly.
    """
    if (
        depth > 16
        or not prop.is_valid()
        or Int(prop.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return prop
    var node = dm.arenas.param_exprs.nodes[Int(prop.raw)]
    match node:
        case .value(.symbolic_param_expr(inner)):
            var ni = _normalize_nary_bool_prop(dm, inner, depth + 1)
            return ni if ni != inner else prop
        case .param_op(op, args_sp, rtid):
            var av = dm.arenas.param_exprs._snapshot_args(args_sp)
            if op == ParamOpCode.logical_not and len(av) == 1:
                var na = _normalize_nary_bool_prop(dm, av[0], depth + 1)
                if na == av[0]:
                    return prop
                var n_list: List[ParamExprId] = [na]
                return dm.arenas.param_exprs.fold_param_op(
                    op,
                    dm.arenas.param_exprs.push_args(ImmSpan(n_list)),
                    rtid,
                )
            if op == ParamOpCode.logical_and or op == ParamOpCode.logical_or:
                if len(av) == 0:
                    return dm.arenas.param_exprs.make_bool(
                        op == ParamOpCode.logical_and
                    )
                if len(av) == 1:
                    return _normalize_nary_bool_prop(dm, av[0], depth + 1)
                var changed = len(av) > 2
                var norm = List[ParamExprId](capacity=len(av))
                for i in range(len(av)):
                    var ni = _normalize_nary_bool_prop(dm, av[i], depth + 1)
                    if ni != av[i]:
                        changed = True
                    norm.append(ni)
                if not changed:
                    return prop
                var acc = norm[0]
                for i in range(1, len(norm)):
                    var pair: List[ParamExprId] = [acc, norm[i]]
                    acc = dm.arenas.param_exprs.fold_param_op(
                        op,
                        dm.arenas.param_exprs.push_args(ImmSpan(pair)),
                        rtid,
                    )
                return acc
            if op == ParamOpCode.select and len(av) == 3:
                var c = _normalize_nary_bool_prop(dm, av[0], depth + 1)
                var t = _normalize_nary_bool_prop(dm, av[1], depth + 1)
                var f = _normalize_nary_bool_prop(dm, av[2], depth + 1)
                var t_bool = Optional[Bool](None)
                var f_bool = Optional[Bool](None)
                if t.is_valid() and Int(t.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.bool_val(tb)) = dm.arenas.param_exprs.nodes[
                        Int(t.raw)
                    ]:
                        t_bool = tb
                if f.is_valid() and Int(f.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.bool_val(fb)) = dm.arenas.param_exprs.nodes[
                        Int(f.raw)
                    ]:
                        f_bool = fb
                if f_bool and not f_bool.value():
                    var pair_and: List[ParamExprId] = [c, t]
                    return dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.logical_and,
                        dm.arenas.param_exprs.push_args(ImmSpan(pair_and)),
                        rtid,
                    )
                if t_bool and t_bool.value():
                    var pair_or: List[ParamExprId] = [c, f]
                    return dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.logical_or,
                        dm.arenas.param_exprs.push_args(ImmSpan(pair_or)),
                        rtid,
                    )
                if t_bool and f_bool and not t_bool.value() and f_bool.value():
                    var one_not: List[ParamExprId] = [c]
                    return dm.arenas.param_exprs.fold_param_op(
                        ParamOpCode.logical_not,
                        dm.arenas.param_exprs.push_args(ImmSpan(one_not)),
                        rtid,
                    )
            return prop
        case _:
            return prop


def verify_derived_ancestor_implication(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
    struct_decl: DeclId,
    specs: ImmSpan[ConformanceSpec, _],
    struct_span: FileSpan,
) -> Optional[DiagId]:
    """Verifies derived-implies-ancestor constraint invariant and rejects negated ancestor contradictions (06 §4.1 #2).
    """
    var pos_map = Dict[TraitRefId, ConformanceSpec]()
    var neg_map = Dict[TraitRefId, ConformanceSpec]()
    var spec_list = List[ConformanceSpec](capacity=len(specs))
    for i in range(len(specs)):
        var sp = specs[i]
        spec_list.append(sp)
        if sp.is_negated:
            if sp.trait_ref not in neg_map:
                neg_map[sp.trait_ref] = sp
        else:
            if sp.trait_ref not in pos_map:
                pos_map[sp.trait_ref] = sp

    for i in range(len(spec_list)):
        var d_spec = spec_list[i]
        if d_spec.is_negated:
            continue
        if not d_spec.trait_ref.is_valid() or Int(d_spec.trait_ref.raw) >= Int(
            dm.arenas.traits.count()
        ):
            continue
        var d_name = _trait_name(
            dm.arenas.traits,
            dm.arenas.decls,
            dm.arenas.interner,
            d_spec.trait_ref,
        )
        if case .some(neg_spec) = neg_map.find(d_spec.trait_ref):
            var did = diag.emit(
                "negated-trait-contradiction",
                struct_span,
                String(
                    "trait '",
                    d_name,
                    (
                        "' cannot be both conformed to and opted out with"
                        " 'not'; remove one of the entries"
                    ),
                ),
            )
            var opt_span = dm.arenas.constraints.get(
                neg_spec.condition
            ).loc if dm.arenas.constraints.is_valid_id(
                neg_spec.condition
            ) else struct_span
            diag.add_note(
                did,
                opt_span if opt_span.file.is_valid() else struct_span,
                "opted out here",
            )
            dm.arenas.decls.mark_erroneous(struct_decl, did)
            return did

        var ancs = dm.arenas.traits.snapshot_canonical_ancestors(
            d_spec.trait_ref
        )
        for ai in range(len(ancs)):
            var anc_id = ancs[ai]
            if anc_id == d_spec.trait_ref:
                continue
            var a_name = _trait_name(
                dm.arenas.traits,
                dm.arenas.decls,
                dm.arenas.interner,
                anc_id,
            )
            if case .some(neg_anc_spec) = neg_map.find(anc_id):
                var did = diag.emit(
                    "negated-trait-contradiction",
                    struct_span,
                    String(
                        "trait '",
                        d_name,
                        "' requires ancestor trait '",
                        a_name,
                        (
                            "', which is opted out with 'not'; remove one"
                            " of the entries"
                        ),
                    ),
                )
                var opt_span = dm.arenas.constraints.get(
                    neg_anc_spec.condition
                ).loc if dm.arenas.constraints.is_valid_id(
                    neg_anc_spec.condition
                ) else struct_span
                diag.add_note(
                    did,
                    opt_span if opt_span.file.is_valid() else struct_span,
                    "opted out here",
                )
                dm.arenas.decls.mark_erroneous(struct_decl, did)
                return did

            if case .some(anc_spec) = pos_map.find(anc_id):
                if (
                    anc_spec.condition.is_valid()
                    and dm.arenas.constraints.is_valid_id(anc_spec.condition)
                ):
                    var anc_prop = dm.arenas.constraints.get(
                        anc_spec.condition
                    ).proposition
                    var scope_guard = eval_ctx.push_assumption_scope()
                    if (
                        d_spec.condition.is_valid()
                        and dm.arenas.constraints.is_valid_id(d_spec.condition)
                    ):
                        var d_prop = dm.arenas.constraints.get(
                            d_spec.condition
                        ).proposition
                        eval_ctx.assumptions.push_cond_assumptions(
                            d_prop,
                            dm.arenas.param_exprs,
                            dm.arenas.traits,
                            False,
                        )
                    var norm_anc_prop = _normalize_nary_bool_prop(dm, anc_prop)
                    var implied_v = eval_conformance_condition_expr(
                        norm_anc_prop,
                        eval_ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.conformances,
                        dm.arenas.constraints,
                        dm.arenas.decls,
                        inliner,
                        diag,
                        struct_span,
                    )
                    eval_ctx.pop_assumption_scope(scope_guard)
                    if implied_v != TriBool.yes:
                        var did = diag.emit(
                            "derived-ancestor-implication",
                            struct_span,
                            String(
                                "constraint for '",
                                d_name,
                                (
                                    "' does not imply constraint for ancestor"
                                    " trait '"
                                ),
                                a_name,
                                (
                                    "'; strengthen the derived constraint by"
                                    " adding the ancestor's constraint with"
                                    " 'and'"
                                ),
                            ),
                        )
                        dm.arenas.decls.mark_erroneous(struct_decl, did)
                        return did
    return None


def resolve_propagated_constraints(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    struct_decl: DeclId,
    specs: ImmSpan[ConformanceSpec, _],
    any_type_trait_id: TraitRefId,
    struct_span: FileSpan,
    allow_disjunction: Bool = False,
) -> Tuple[List[ConformanceSpec], Optional[DiagId]]:
    """Propagates conditions to unlisted ancestor traits (06 §4.1 #3, MOCO-4250).

    For `.mojoc` / canonical lookups (`allow_disjunction=True` or `mojoc_bytecode`
    struct decls), unlisted ancestors (exempting `AnyType`) inherit the `POC::Or`
    disjunction of all reaching derived conditions via
    `canonicalize_struct_conformance_constraints`.
    For `.mojo_source` structs, disagreeing diamond paths retain
    `diamond-constraint-disagree`.
    """
    var explicit_map = Dict[TraitRefId, ConformanceSpec]()
    var positive_specs = List[ConformanceSpec]()
    var result_specs = List[ConformanceSpec]()
    for i in range(len(specs)):
        var sp = specs[i]
        explicit_map[sp.trait_ref] = sp
        result_specs.append(sp)
        if not sp.is_negated:
            positive_specs.append(sp)

    var unlisted_ancs = List[TraitRefId]()
    var seen_anc = Set[TraitRefId]()
    for i in range(len(positive_specs)):
        var tr = positive_specs[i].trait_ref
        if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
            continue
        var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr)
        for ai in range(len(ancs)):
            var anc = ancs[ai]
            if anc in explicit_map or anc in seen_anc:
                continue
            seen_anc.add(anc)
            unlisted_ancs.append(anc)

    var use_disjunction = allow_disjunction or (
        dm.arenas.decls.is_valid_id(struct_decl)
        and dm.arenas.decls.get_entry(struct_decl).source_kind
        == DeclOriginSource.mojoc_bytecode
    )
    if use_disjunction:
        var canon_syms = List[TraitRefId](
            capacity=len(positive_specs) + len(unlisted_ancs)
        )
        var exp_cond_map = Dict[TraitRefId, ConstraintId]()
        for pi in range(len(positive_specs)):
            var ptr = positive_specs[pi].trait_ref
            canon_syms.append(ptr)
            exp_cond_map[ptr] = positive_specs[pi].condition
        var anc_offset = len(canon_syms)
        for ai in range(len(unlisted_ancs)):
            canon_syms.append(unlisted_ancs[ai])
        var canon_conds = canonicalize_struct_conformance_constraints(
            dm,
            ImmSpan(canon_syms),
            exp_cond_map,
            any_type_trait_id,
            ConstraintId.INVALID,
        )
        for ai in range(len(unlisted_ancs)):
            result_specs.append(
                ConformanceSpec(
                    unlisted_ancs[ai],
                    canon_conds[anc_offset + ai],
                    False,
                    0,
                )
            )
        return (result_specs^, None)

    for ai in range(len(unlisted_ancs)):
        var anc = unlisted_ancs[ai]
        if any_type_trait_id.is_valid() and anc == any_type_trait_id:
            result_specs.append(
                ConformanceSpec(anc, ConstraintId.INVALID, False, 0)
            )
            continue

        var reaching = List[ConformanceSpec]()
        for pi in range(len(positive_specs)):
            var ds = positive_specs[pi]
            if not ds.trait_ref.is_valid() or Int(ds.trait_ref.raw) >= Int(
                dm.arenas.traits.count()
            ):
                continue
            var d_ancs = dm.arenas.traits.snapshot_canonical_ancestors(
                ds.trait_ref
            )
            if anc in d_ancs:
                reaching.append(ds)

        if len(reaching) == 0:
            continue

        var has_unconditional = False
        for ri in range(len(reaching)):
            if not reaching[ri].condition.is_valid():
                has_unconditional = True
                break
        if has_unconditional:
            result_specs.append(
                ConformanceSpec(anc, ConstraintId.INVALID, False, 0)
            )
            continue

        var first_cond = reaching[0].condition
        var first_prop = dm.arenas.constraints.get(
            first_cond
        ).proposition if dm.arenas.constraints.is_valid_id(
            first_cond
        ) else ParamExprId.INVALID
        var first_msg = reaching[0].else_message_sym
        var all_agree = True
        var msgs_agree = True
        for ri in range(1, len(reaching)):
            var cur_cond = reaching[ri].condition
            var cur_prop = dm.arenas.constraints.get(
                cur_cond
            ).proposition if dm.arenas.constraints.is_valid_id(
                cur_cond
            ) else ParamExprId.INVALID
            if cur_prop != first_prop:
                all_agree = False
                break
            if reaching[ri].else_message_sym != first_msg:
                msgs_agree = False

        if not all_agree:
            var a_name = _trait_name(
                dm.arenas.traits,
                dm.arenas.decls,
                dm.arenas.interner,
                anc,
            )
            var did = diag.emit(
                "diamond-constraint-disagree",
                struct_span,
                String(
                    "ancestor trait '",
                    a_name,
                    (
                        "' is reached via multiple inheritance paths with"
                        " different constraints; it must be explicitly listed"
                        " in the conformance list with the desired constraint"
                    ),
                ),
            )
            dm.arenas.decls.mark_erroneous(struct_decl, did)
            return (List[ConformanceSpec](), did)

        result_specs.append(
            ConformanceSpec(
                anc, first_cond, False, first_msg if msgs_agree else 0
            )
        )

    return (result_specs^, None)


def _expand_ast_conformances_for_struct(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    decl: DeclId,
    use_site: FileSpan,
) -> Tuple[List[ConformanceSpec], UInt32, Optional[DiagId]]:
    """Recovers `trait_intersection` conformances (`T2-E12`) from AST that `decl_bridge.mojo` skipped.
    """
    var sig = dm.arenas.decls.get_signature(decl).copy()
    var out = List[ConformanceSpec]()
    var seen_keys = Set[ConformanceSpec]()
    var cur_specs = dm.arenas.decls.conformance_specs_view(sig.conformances)
    for i in range(len(cur_specs)):
        out.append(cur_specs[i])
        seen_keys.add(cur_specs[i])

    var lin_msg_sym = sig.linear_error_msg_sym
    var entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.source_kind != DeclOriginSource.mojo_source:
        return (out^, lin_msg_sym, None)

    if case .some(aref) = dm.decl_ast_ref.find(decl):
        var fid = aref[0]
        var sid = aref[1]
        if Int(fid.raw) < len(dm.files.entries):
            var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
            var st_kind = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
            if case .type_decl(td_idx) = st_kind:
                var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_idx)
                var cview = dm.files.asts[Int(ast_idx)].view_conformances(
                    td.conformances
                )
                var ast_confs = List[AstConformanceSpec](capacity=len(cview))
                for i in range(len(cview)):
                    ast_confs.append(cview[i])
                var sv_hdr_c1 = dm.active_struct_header_decl
                dm.active_struct_header_decl = decl
                for i in range(len(ast_confs)):
                    var ac = ast_confs[i]
                    var tres: Tuple[Optional[TypeId], Optional[DiagId]]
                    try:
                        tres = dm._resolve_expr_for_cycles_and_type(
                            diag,
                            fid,
                            ast_idx,
                            ac.trait_expr,
                            sig.members_scope,
                            ac.span,
                        )
                    except:
                        tres = (None, None)
                    if tres[1]:
                        dm.active_struct_header_decl = sv_hdr_c1
                        return (List[ConformanceSpec](), lin_msg_sym, tres[1])
                    if not tres[0]:
                        continue
                    var raw_tid = _unwrap_meta_tid(
                        dm.arenas.types, tres[0].value()
                    )
                    if not raw_tid.is_valid():
                        continue
                    var tkind = dm.arenas.types.get(raw_tid).kind
                    var conf_trefs = List[TraitRefId]()
                    if case .trait_intersection(tspan) = tkind:
                        var tv = dm.arenas.types.trait_ref_slice_view(tspan)
                        for ti in range(len(tv)):
                            conf_trefs.append(tv[ti])
                    elif case .fn_type(_, _, _, fn_mi) = tkind:
                        var fn_is_thin = False
                        if dm.arenas.types.has_fn_metadata(fn_mi):
                            fn_is_thin = dm.arenas.types.fn_metadata(
                                fn_mi
                            ).is_thin
                        if not fn_is_thin:
                            var ct_plist: List[ParamExprId] = [
                                dm.arenas.param_exprs.make_type(raw_tid)
                            ]
                            var ct_pspan = dm.arenas.types.intern_param_slice(
                                ImmSpan(ct_plist)
                            )
                            var empty_ct_tr = List[TraitRefId]()
                            var ct_ref = dm.arenas.traits.intern_trait_ref(
                                DeclId.INVALID,
                                ct_pspan,
                                ImmSpan(empty_ct_tr),
                                ImmSpan(empty_ct_tr),
                                is_closure_trait=True,
                            )
                            conf_trefs.append(ct_ref)
                    if len(conf_trefs) > 0:
                        var emsg_sym = UInt32(0)
                        if ac.else_msg_expr.is_valid():
                            if case .some(s) = _extract_string_lit_from_expr(
                                dm, ast_idx, ac.else_msg_expr
                            ):
                                emsg_sym = dm.arenas.interner.intern(s)
                                if ac.is_negated:
                                    lin_msg_sym = emsg_sym
                        var conf_cond_id = ConstraintId.INVALID
                        if ac.where_cond.is_valid():
                            var wres: Tuple[ParamExprId, Optional[DiagId]]
                            try:
                                wres = dm._lower_ast_to_param_expr(
                                    diag,
                                    fid,
                                    ast_idx,
                                    ac.where_cond,
                                    sig.members_scope,
                                    ac.span,
                                )
                            except:
                                wres = (ParamExprId.INVALID, None)
                            if wres[1]:
                                dm.active_struct_header_decl = sv_hdr_c1
                                return (
                                    List[ConformanceSpec](),
                                    lin_msg_sym,
                                    wres[1],
                                )
                            if wres[0].is_valid():
                                conf_cond_id = dm.arenas.constraints.intern(
                                    wres[0], emsg_sym, ac.span
                                )
                        for ti in range(len(conf_trefs)):
                            var sp = ConformanceSpec(
                                conf_trefs[ti],
                                conf_cond_id,
                                ac.is_negated,
                                emsg_sym,
                            )
                            if sp not in seen_keys:
                                out.append(sp)
                                seen_keys.add(sp)
                dm.active_struct_header_decl = sv_hdr_c1
    return (out^, lin_msg_sym, None)


def register_struct_and_injected_conformances(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
    decl: DeclId,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[DiagId]:
    """Validates trait/extension/struct conformances, injects __enum/__union/AnyType/Deinitable rules,
    expands trait intersections (T2-E12), checks derived->ancestor implications, propagates diamond
    constraints (MOCO-4250), and updates ConformanceArena.
    """
    if not dm.arenas.decls.is_valid_id(decl):
        return None
    var entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.is_erroneous:
        return entry.primary_diag

    if not dm.arenas.decls.has_signature(decl) and not dm.active_decls.contains(
        decl
    ):
        try:
            _ = materialize_and_finalize_decl_sig(
                dm, diag, decl, use_site, eval_ctx
            )
        except:
            pass
    entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.is_erroneous:
        return entry.primary_diag
    if not dm.arenas.decls.has_signature(decl):
        return None

    var eff_span = entry.span if entry.span.file.is_valid() else use_site
    var sig = dm.arenas.decls.get_signature(decl).copy()

    if entry.kind == DeclKind.trait_decl:
        if not sig.param_decls.is_empty():
            var did = diag.emit(
                "param-on-trait",
                eff_span,
                "trait declarations cannot declare generic parameters",
            )
            dm.arenas.decls.mark_erroneous(decl, did)
            return did
        var cspecs = dm.arenas.decls.conformance_specs_view(sig.conformances)
        for i in range(len(cspecs)):
            if cspecs[i].is_negated or cspecs[i].condition.is_valid():
                var did = diag.emit(
                    "invalid-trait-conformance",
                    eff_span,
                    (
                        "'where' clauses in conformance lists are only"
                        " supported on structs"
                    ),
                )
                dm.arenas.decls.mark_erroneous(decl, did)
                return did
        return None

    if entry.kind == DeclKind.extension_decl:
        return validate_extension_decl(dm, diag, decl, eff_span)

    if (
        entry.kind != DeclKind.struct_decl
        and entry.kind != DeclKind.enum_decl
        and entry.kind != DeclKind.union_decl
    ):
        return None

    # Fast-path: skip already-registered struct/enum/union declarations even when
    # no compiler_injected conformances were added (e.g., structs with explicit
    # AnyType/Deinitable or `not Deinitable` clauses).
    if decl in dm.arenas.conformances.injected_registered_decls:
        return None
    var existing_cids = dm.arenas.conformances.conformances_for_target(decl)
    var has_injected = False
    for ci in range(len(existing_cids)):
        if (
            dm.arenas.conformances.get(existing_cids[ci]).source_kind
            == ConformanceSourceKind.compiler_injected
        ):
            has_injected = True
            break
    if has_injected:
        dm.arenas.conformances.injected_registered_decls.add(decl)
        return None

    # Expand any trait_intersection conformances (T2-E12)
    var exp_res = _expand_ast_conformances_for_struct(
        dm, diag, eval_ctx, decl, eff_span
    )
    if exp_res[2]:
        dm.arenas.decls.mark_erroneous(decl, exp_res[2].value())
        return exp_res[2]
    var base_specs = exp_res[0].copy()
    var lin_msg_sym = exp_res[1]

    var scope = (
        sig.members_scope if sig.members_scope.is_valid() else entry.scope
    )
    var any_tref_opt = _lookup_stdlib_trait_ref(
        dm, diag, scope, "AnyType", eff_span
    )
    var any_tref = any_tref_opt.or_else(TraitRefId.INVALID)

    var explicit_by_trait = Dict[TraitRefId, ConformanceSpec]()
    var explicit_by_name = Dict[UInt32, ConformanceSpec]()
    var explicit_trait_bits: UInt64 = 0
    var opt_out_trait_bits: UInt64 = 0
    for i in range(len(base_specs)):
        var sp = base_specs[i]
        explicit_by_trait[sp.trait_ref] = sp
        if sp.trait_ref.is_valid() and Int(sp.trait_ref.raw) < Int(
            dm.arenas.traits.count()
        ):
            var td = _unwrap_import_decl_safe(
                dm, dm.arenas.traits.get(sp.trait_ref).decl
            )
            if dm.arenas.decls.is_valid_id(td):
                var t_nsym = dm.arenas.decls.get_entry(td).name_sym
                explicit_by_name[t_nsym] = sp
                var tbit = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                    td, dm.arenas.decls, dm.arenas.interner
                )
                explicit_trait_bits |= tbit
                if sp.is_negated:
                    opt_out_trait_bits |= tbit
                if (
                    entry.source_kind == DeclOriginSource.mojo_source
                    and not sp.is_negated
                    and sp.condition.is_valid()
                    and (
                        dm.arenas.std_symbols.trait_bit(td)
                        & StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
                    )
                    != 0
                ):
                    var trp_span = (
                        entry.span if entry.span.file.is_valid() else eff_span
                    )
                    var did_trp = diag.emit(
                        "E-CONDITIONAL-TRP",
                        trp_span,
                        (
                            "conditional conformance to"
                            " 'TrivialRegisterPassable' is not supported"
                        ),
                    )
                    dm.arenas.decls.mark_erroneous(decl, did_trp)
                    return did_trp
                if sp.is_negated and sp.else_message_sym != 0:
                    if (tbit & StdSymbols.TRAIT_BIT_DEINITABLE) != 0:
                        lin_msg_sym = sp.else_message_sym

    # Check negated lifecycle opt-outs
    var opt_out_deinit = (
        opt_out_trait_bits & StdSymbols.TRAIT_BIT_DEINITABLE
    ) != 0
    var opt_out_movable = (
        opt_out_trait_bits & StdSymbols.TRAIT_BIT_MOVABLE
    ) != 0
    var opt_out_copyable = (
        opt_out_trait_bits & StdSymbols.TRAIT_BIT_COPYABLE
    ) != 0
    var opt_out_imp_copyable = (
        opt_out_trait_bits & StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
    ) != 0
    var opt_out_reg = (
        opt_out_trait_bits & StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
    ) != 0
    var opt_out_triv_reg = (
        opt_out_trait_bits & StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
    ) != 0

    # Verify derived -> ancestor implications & negated contradictions on explicit specs
    # (precompiled .mojoc declarations were already validated at compile time)
    if entry.source_kind == DeclOriginSource.mojo_source:
        if case .some(imp_err) = verify_derived_ancestor_implication(
            dm, diag, eval_ctx, inliner, decl, ImmSpan(base_specs), eff_span
        ):
            return imp_err

    # Propagate conditions to unlisted ancestors (MOCO-4250)
    var prop_res = resolve_propagated_constraints(
        dm, diag, decl, ImmSpan(base_specs), any_tref, eff_span
    )
    if prop_res[1]:
        return prop_res[1]
    var all_specs = prop_res[0].copy()

    var present_traits = Set[TraitRefId]()
    var negated_traits = Set[TraitRefId]()
    for i in range(len(all_specs)):
        present_traits.add(all_specs[i].trait_ref)
        if all_specs[i].is_negated:
            negated_traits.add(all_specs[i].trait_ref)

    # Build compiler-injected trait list per nominal kind (06 §1.2 #3-4, 08 §1.1).
    # Precompiled `.mojoc` decls already encode their finalized compiler-injected
    # conformances (including `not Deinitable` / `not Movable` opt-outs omitted from
    # `canonical_trait`); never re-inject opted-out traits onto `.mojoc` decls.
    var injected_names = List[StaticString]()
    injected_names.append("AnyType")
    var mojoc_has_confs = (
        entry.source_kind == DeclOriginSource.mojoc_bytecode
        and (len(base_specs) > 0 or len(existing_cids) > 0)
    )
    if not mojoc_has_confs:
        if (
            not opt_out_deinit
            and (explicit_trait_bits & StdSymbols.TRAIT_BIT_DEINITABLE) == 0
        ):
            injected_names.append("Deinitable")
        if entry.kind == DeclKind.struct_decl:
            if not opt_out_movable:
                injected_names.append("Movable")
        elif entry.kind == DeclKind.enum_decl:
            if not opt_out_movable:
                injected_names.append("Movable")
                if not opt_out_copyable:
                    injected_names.append("Copyable")
                    if not opt_out_imp_copyable:
                        injected_names.append("ImplicitlyCopyable")
                if not opt_out_reg:
                    injected_names.append("RegisterPassable")
                    if (
                        not opt_out_deinit
                        and not opt_out_copyable
                        and not opt_out_imp_copyable
                        and not opt_out_triv_reg
                    ):
                        injected_names.append("TrivialRegisterPassable")
            injected_names.append("Equatable")
            injected_names.append("Hashable")
            injected_names.append("__Enum")
        elif entry.kind == DeclKind.union_decl:
            if not opt_out_movable:
                injected_names.append("Movable")
            injected_names.append("__Union")

    var injected_specs = List[ConformanceSpec]()
    for ni in range(len(injected_names)):
        var tname = injected_names[ni]
        var tsym = dm.arenas.interner.intern(tname)
        if tsym in explicit_by_name:
            continue
        if case .some(tref) = _lookup_stdlib_trait_ref(
            dm, diag, scope, tname, eff_span
        ):
            var conflicts_negated = tref in negated_traits
            if (
                not conflicts_negated
                and tref.is_valid()
                and Int(tref.raw) < Int(dm.arenas.traits.count())
            ):
                var t_ancs = dm.arenas.traits.snapshot_canonical_ancestors(tref)
                for ai in range(len(t_ancs)):
                    if t_ancs[ai] in negated_traits:
                        conflicts_negated = True
                        break
            if not conflicts_negated and tref not in present_traits:
                present_traits.add(tref)
                injected_specs.append(
                    ConformanceSpec(tref, ConstraintId.INVALID, False, 0)
                )

    # Propagate RegisterPassable / TrivialRegisterPassable onto DeclSignature.type_convention
    var conv = sig.type_convention
    var has_uncond_triv = False
    var has_uncond_reg = False
    var combined_for_conv = all_specs.copy()
    for i in range(len(injected_specs)):
        combined_for_conv.append(injected_specs[i])
    for i in range(len(combined_for_conv)):
        var sp = combined_for_conv[i]
        if sp.is_negated or sp.condition.is_valid():
            continue
        if sp.trait_ref.is_valid() and Int(sp.trait_ref.raw) < Int(
            dm.arenas.traits.count()
        ):
            var td = _unwrap_import_decl_safe(
                dm, dm.arenas.traits.get(sp.trait_ref).decl
            )
            var tbit = dm.arenas.std_symbols.trait_bit_or_unmounted_mock(
                td, dm.arenas.decls, dm.arenas.interner
            )
            if (tbit & StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE) != 0:
                has_uncond_triv = True
            elif (tbit & StdSymbols.TRAIT_BIT_REGISTER_PASSABLE) != 0:
                has_uncond_reg = True
    if has_uncond_triv:
        conv = TypeConvention.register_passable_trivial
    elif has_uncond_reg and conv != TypeConvention.register_passable_trivial:
        conv = TypeConvention.register_passable

    var sig_idx = dm.arenas.decls.get_entry(decl).signature_idx
    if Int(sig_idx) < len(dm.arenas.decls._signatures):
        dm.arenas.decls._signatures[Int(sig_idx)].type_convention = conv
        dm.arenas.decls._signatures[
            Int(sig_idx)
        ].linear_error_msg_sym = lin_msg_sym

    # Sync ConformanceArena records for target_decl without duplicates
    var existing_specs = Set[ConformanceSpec]()
    for ci in range(len(existing_cids)):
        existing_specs.add(dm.arenas.conformances.get(existing_cids[ci]).spec)

    var added_any = False
    for i in range(len(all_specs)):
        if all_specs[i] not in existing_specs:
            _ = dm.arenas.conformances.add_conformance(
                ConformanceRecord(
                    decl,
                    all_specs[i],
                    ConformanceSourceKind.struct_decl,
                    decl,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    False,
                    DiagId.INVALID,
                )
            )
            existing_specs.add(all_specs[i])
            added_any = True
    for i in range(len(injected_specs)):
        if injected_specs[i] not in existing_specs:
            _ = dm.arenas.conformances.add_conformance(
                ConformanceRecord(
                    decl,
                    injected_specs[i],
                    ConformanceSourceKind.compiler_injected,
                    decl,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    False,
                    DiagId.INVALID,
                )
            )
            existing_specs.add(injected_specs[i])
            added_any = True

    dm.arenas.conformances.injected_registered_decls.add(decl)
    if added_any:
        dm.arenas.conformances.invalidate_cache()
    return None


# ==============================================================================
# 5. `__extension` Validation & MOCO-522 Orphan Rule
# ==============================================================================


def validate_extension_decl(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ext_decl: DeclId,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[DiagId]:
    """Validates __extension signature restrictions, symmetric member collisions,
    and registers extension-only conformances (06 §5.1, MOCO-522).
    """
    if not dm.arenas.decls.is_valid_id(ext_decl):
        return None
    var entry = dm.arenas.decls.get_entry(ext_decl).copy()
    if entry.is_erroneous:
        return entry.primary_diag
    var eff_span = entry.span if entry.span.file.is_valid() else use_site

    if not dm.arenas.decls.has_signature(
        ext_decl
    ) and not dm.active_decls.contains(ext_decl):
        try:
            _ = dm.resolve_decl_signature(diag, ext_decl, eff_span)
        except:
            pass
    entry = dm.arenas.decls.get_entry(ext_decl).copy()
    if entry.is_erroneous:
        return entry.primary_diag
    if not dm.arenas.decls.has_signature(ext_decl):
        return None

    var sig = dm.arenas.decls.get_signature(ext_decl).copy()

    # 1. Reject explicit [...] params on __extension
    var has_ast_params = False
    if case .some(aref) = dm.decl_ast_ref.find(ext_decl):
        var ast_idx = dm.files.entries[Int(aref[0].raw)].ast_idx
        var st_kind = dm.files.asts[Int(ast_idx)].get_stmt(aref[1]).kind
        if case .type_decl(td_idx) = st_kind:
            var td = dm.files.asts[Int(ast_idx)].get_type_decl(td_idx)
            if not td.params.is_empty():
                has_ast_params = True
    if not sig.param_decls.is_empty() or has_ast_params:
        var did = diag.emit(
            "extension-invalid-clause",
            eff_span,
            "__extension declarations cannot specify explicit type parameters",
        )
        dm.arenas.decls.mark_erroneous(ext_decl, did)
        return did

    # 2. Reject `where` or `not Trait` on __extension
    var cspecs_v = dm.arenas.decls.conformance_specs_view(sig.conformances)
    var cspecs = List[ConformanceSpec](capacity=len(cspecs_v))
    for i in range(len(cspecs_v)):
        cspecs.append(cspecs_v[i])
    if not sig.where_constraints.is_empty():
        var did = diag.emit(
            "extension-invalid-clause",
            eff_span,
            (
                "'where' clauses in conformance lists are only supported on"
                " structs"
            ),
        )
        dm.arenas.decls.mark_erroneous(ext_decl, did)
        return did
    for i in range(len(cspecs)):
        if cspecs[i].is_negated or cspecs[i].condition.is_valid():
            var did = diag.emit(
                "extension-invalid-clause",
                eff_span,
                (
                    "'where' clauses in conformance lists are only supported on"
                    " structs"
                ),
            )
            dm.arenas.decls.mark_erroneous(ext_decl, did)
            return did

    # 3. Resolve target struct DeclId
    var tgt_tid: TypeId
    if case .some(t) = dm.extension_target_type.find(ext_decl):
        tgt_tid = t
    else:
        tgt_tid = sig.type_id
    tgt_tid = _unwrap_meta_tid(dm.arenas.types, tgt_tid)
    var target_decl = DeclId.INVALID
    if tgt_tid.is_valid() and Int(tgt_tid.raw) < Int(dm.arenas.types.count()):
        var tgt_kind = dm.arenas.types.get(tgt_tid).kind
        match tgt_kind:
            case .struct_type(sd, _):
                target_decl = _unwrap_import_decl_safe(dm, sd)
            case _:
                pass
    if not dm.arenas.decls.is_valid_id(target_decl):
        return None

    # Materialize bodies of both target_decl and ext_decl
    if not dm.arenas.decls.has_body(
        target_decl
    ) and not dm.active_decls.contains(target_decl):
        try:
            _ = dm.materialize_decl_body(diag, target_decl, eff_span)
        except:
            pass
    if not dm.arenas.decls.has_body(ext_decl) and not dm.active_decls.contains(
        ext_decl
    ):
        try:
            _ = dm.materialize_decl_body(diag, ext_decl, eff_span)
        except:
            pass

    if not dm.arenas.decls.has_signature(target_decl):
        return None
    var target_sig = dm.arenas.decls.get_signature(target_decl).copy()

    # 4. Symmetric member collision check (06 §5.1 #2)
    if (
        dm.arenas.decls.has_body(ext_decl)
        and target_sig.members_scope.is_valid()
    ):
        var ch_view = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(ext_decl).child_decls
        )
        var children = List[DeclId](capacity=len(ch_view))
        for i in range(len(ch_view)):
            children.append(ch_view[i])
        for i in range(len(children)):
            var cd = children[i]
            if not dm.arenas.decls.is_valid_id(cd):
                continue
            var ce = dm.arenas.decls.get_entry(cd).copy()
            if ce.name_sym == 0:
                continue
            var hits = dm.arenas.scopes.lookup_local(
                target_sig.members_scope, ce.name_sym
            )
            if len(hits) == 0:
                continue
            var is_ext_method = ce.kind == DeclKind.fn_decl
            var conflict_decl = DeclId.INVALID
            var conflict_is_method = False
            for hi in range(len(hits)):
                var hd = hits[hi]
                if not dm.arenas.decls.is_valid_id(hd):
                    continue
                var hk = dm.arenas.decls.get_entry(hd).kind
                var is_struct_method = hk == DeclKind.fn_decl
                if not (is_ext_method and is_struct_method):
                    conflict_decl = hd
                    conflict_is_method = is_struct_method
                    break
            if conflict_decl.is_valid():
                var mname = String(dm.arenas.interner.resolve_ref(ce.name_sym))
                var cspan = ce.span if ce.span.file.is_valid() else eff_span
                var did = diag.emit(
                    "extension-member-conflict",
                    cspan,
                    String("invalid redefinition of '", mname, "'"),
                )
                var hspan = dm.arenas.decls.get_entry(conflict_decl).span
                var ext_desc = "method" if is_ext_method else "declaration"
                var st_desc = "method" if conflict_is_method else "declaration"
                diag.add_note(
                    did,
                    hspan if hspan.file.is_valid() else cspan,
                    String(
                        "extension ",
                        ext_desc,
                        " conflicts with struct ",
                        st_desc,
                    ),
                )
                dm.arenas.decls.mark_erroneous(cd, did)
                dm.arenas.decls.mark_erroneous(ext_decl, did)
                return did

    # 5. Compute extension_only_traits and register ConformanceRecords on target_decl
    var struct_canon_traits = Set[TraitRefId]()
    var t_cids = dm.arenas.conformances.conformances_for_target(target_decl)
    for ci in range(len(t_cids)):
        var rec = dm.arenas.conformances.get(t_cids[ci]).copy()
        if (
            rec.is_erroneous
            or rec.spec.is_negated
            or rec.spec.condition.is_valid()
        ):
            continue
        struct_canon_traits.add(rec.spec.trait_ref)
        if rec.spec.trait_ref.is_valid() and Int(rec.spec.trait_ref.raw) < Int(
            dm.arenas.traits.count()
        ):
            var ancs = dm.arenas.traits.snapshot_canonical_ancestors(
                rec.spec.trait_ref
            )
            for ai in range(len(ancs)):
                struct_canon_traits.add(ancs[ai])

    var existing_ext_traits = Set[TraitRefId]()
    for ci in range(len(t_cids)):
        var rec = dm.arenas.conformances.get(t_cids[ci]).copy()
        if (
            rec.source_kind == ConformanceSourceKind.extension_decl
            and rec.source_decl == ext_decl
        ):
            existing_ext_traits.add(rec.spec.trait_ref)

    var added_any = False
    for i in range(len(cspecs)):
        var sp = cspecs[i]
        if sp.trait_ref in struct_canon_traits:
            continue
        if sp.trait_ref in existing_ext_traits:
            continue
        _ = dm.arenas.conformances.add_conformance(
            ConformanceRecord(
                target_decl,
                sp,
                ConformanceSourceKind.extension_decl,
                ext_decl,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                False,
                DiagId.INVALID,
            )
        )
        existing_ext_traits.add(sp.trait_ref)
        added_any = True

    if added_any:
        dm.arenas.conformances.invalidate_cache()
    return None


def _extension_matches_target(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ext_decl: DeclId,
    target_decl: DeclId,
) -> Bool:
    if not dm.arenas.decls.is_valid_id(ext_decl):
        return False
    if dm.arenas.decls.get_entry(ext_decl).kind != DeclKind.extension_decl:
        return False
    if not dm.arenas.decls.has_signature(
        ext_decl
    ) and not dm.active_decls.contains(ext_decl):
        try:
            _ = dm.resolve_decl_signature(diag, ext_decl, FileSpan.INVALID)
        except:
            pass
    var tgt_tid = TypeId.INVALID
    if case .some(t) = dm.extension_target_type.find(ext_decl):
        tgt_tid = t
    elif dm.arenas.decls.has_signature(ext_decl):
        tgt_tid = dm.arenas.decls.get_signature(ext_decl).type_id
    tgt_tid = _unwrap_meta_tid(dm.arenas.types, tgt_tid)
    if tgt_tid.is_valid() and Int(tgt_tid.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(sd, _) = dm.arenas.types.get(tgt_tid).kind:
            return _unwrap_import_decl_safe(dm, sd) == target_decl
    return False


def collect_lexical_extensions(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    scope: ScopeId,
    target_decl: DeclId,
    target_name_sym: UInt32,
) -> List[DeclId]:
    """Collects extensions visible in lexical scope or imported modules for method lookup (06 §5.2).
    """
    var out = List[DeclId]()
    var seen = Set[DeclId]()
    if target_name_sym != 0:
        var tname = String(dm.arenas.interner.resolve_ref(target_name_sym))
        var ext_sym = dm.arenas.interner.intern(String("extension:", tname))
        if scope.is_valid():
            var lex_hits = dm.arenas.scopes.lookup_lexical(scope, ext_sym)
            for i in range(len(lex_hits)):
                var ed = _unwrap_import_decl_safe(dm, lex_hits[i])
                if ed not in seen and _extension_matches_target(
                    dm, diag, ed, target_decl
                ):
                    seen.add(ed)
                    out.append(ed)
    var cur_scope = scope
    var steps = 0
    while cur_scope.is_valid() and steps < 64:
        if case .some(imp_list) = dm.imported_extensions.find(cur_scope):
            var copy_list = imp_list.copy()
            for i in range(len(copy_list)):
                var ed = _unwrap_import_decl_safe(dm, copy_list[i])
                if ed not in seen and _extension_matches_target(
                    dm, diag, ed, target_decl
                ):
                    seen.add(ed)
                    out.append(ed)
        cur_scope = dm.arenas.scopes.parent_of(cur_scope)
        steps += 1
    return out^


def _collect_extensions_from_decl_module(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    decl: DeclId,
    target_decl: DeclId,
    target_name_sym: UInt32,
    mut seen: Set[DeclId],
    mut out: List[DeclId],
):
    if not dm.arenas.decls.is_valid_id(decl):
        return
    var entry = dm.arenas.decls.get_entry(decl).copy()
    var mods = List[ModuleId]()
    if entry.owner_module.is_valid():
        mods.append(entry.owner_module)
        if dm.pg.has_module(entry.owner_module):
            var h = dm.pg.get_handle(entry.owner_module)
            if h.alias_of.is_valid():
                mods.append(h.alias_of)
    for mi in range(len(mods)):
        var key = (mods[mi], target_name_sym)
        if case .some(lst) = dm.source_extension_table.find(key):
            var copy_l = lst.copy()
            for i in range(len(copy_l)):
                var ed = copy_l[i]
                if ed not in seen and _extension_matches_target(
                    dm, diag, ed, target_decl
                ):
                    seen.add(ed)
                    out.append(ed)
    var parent_decls = List[DeclId]()
    if entry.parent_decl.is_valid():
        parent_decls.append(entry.parent_decl)
    for mi in range(len(mods)):
        if dm.pg.has_module(mods[mi]):
            var h = dm.pg.get_handle(mods[mi])
            if h.root_decl.is_valid():
                parent_decls.append(h.root_decl)
            if case .some(init_d) = dm.pg.init_decl_of_package.find(mods[mi]):
                if init_d.is_valid():
                    parent_decls.append(init_d)
    for pi in range(len(parent_decls)):
        var pd = parent_decls[pi]
        var mkey = (pd, target_name_sym)
        if case .some(lst) = dm.mojoc.extension_table.find(mkey):
            var copy_l = lst.copy()
            for i in range(len(copy_l)):
                var ed = copy_l[i]
                if ed not in seen and _extension_matches_target(
                    dm, diag, ed, target_decl
                ):
                    seen.add(ed)
                    out.append(ed)
        if dm.arenas.decls.has_body(pd):
            var ch_span = dm.arenas.decls.get_body(pd).child_decls
            if not ch_span.is_empty():
                var need_scan = True
                if case .some(cached) = dm.container_ext_children_cache.find(
                    pd
                ):
                    if (
                        cached[0] == ch_span.start
                        and cached[1] == ch_span.count
                    ):
                        need_scan = False
                if need_scan:
                    var chv = dm.arenas.decls.decl_ids_view(ch_span)
                    var exts = List[DeclId]()
                    for ci in range(len(chv)):
                        var cd = chv[ci]
                        if (
                            dm.arenas.decls.is_valid_id(cd)
                            and dm.arenas.decls.get_entry(cd).kind
                            == DeclKind.extension_decl
                        ):
                            exts.append(cd)
                    dm.container_ext_children_cache[pd] = (
                        ch_span.start,
                        ch_span.count,
                        exts^,
                    )
                if case .some(cached) = dm.container_ext_children_cache.find(
                    pd
                ):
                    if len(cached[2]) > 0:
                        var exts_copy = cached[2].copy()
                        for ci in range(len(exts_copy)):
                            var cd = exts_copy[ci]
                            if cd not in seen and _extension_matches_target(
                                dm, diag, cd, target_decl
                            ):
                                seen.add(cd)
                                out.append(cd)


def _collect_decl_module_ids(
    dm: DeclMaterializer, decl: DeclId
) -> List[ModuleId]:
    var mods = List[ModuleId]()
    if not dm.arenas.decls.is_valid_id(decl):
        return mods^
    var entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.owner_module.is_valid():
        mods.append(entry.owner_module)
        if dm.pg.has_module(entry.owner_module):
            var h = dm.pg.get_handle(entry.owner_module)
            if h.alias_of.is_valid() and h.alias_of not in mods:
                mods.append(h.alias_of)
    return mods^


def _decl_shares_module(
    dm: DeclMaterializer, decl_a: DeclId, decl_b: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(
        decl_a
    ) or not dm.arenas.decls.is_valid_id(decl_b):
        return False
    if decl_a == decl_b:
        return True
    var mods_a = _collect_decl_module_ids(dm, decl_a)
    var mods_b = _collect_decl_module_ids(dm, decl_b)
    if len(mods_a) > 0 and len(mods_b) > 0:
        for ai in range(len(mods_a)):
            if mods_a[ai] in mods_b:
                return True
        return False
    var ea = dm.arenas.decls.get_entry(decl_a).copy()
    var eb = dm.arenas.decls.get_entry(decl_b).copy()
    if ea.parent_decl.is_valid() and ea.parent_decl == eb.parent_decl:
        return True
    return False


def _is_extension_orphan_eligible(
    dm: DeclMaterializer,
    target_decl: DeclId,
    ext_trait_ref: TraitRefId,
    ext_decl: DeclId,
) -> Bool:
    if not dm.arenas.decls.is_valid_id(ext_decl):
        return False
    if _decl_shares_module(dm, ext_decl, target_decl):
        return True
    if ext_trait_ref.is_valid() and Int(ext_trait_ref.raw) < Int(
        dm.arenas.traits.count()
    ):
        var trait_decl = dm.arenas.traits.get(ext_trait_ref).decl
        if dm.arenas.decls.is_valid_id(trait_decl) and _decl_shares_module(
            dm, ext_decl, trait_decl
        ):
            return True
    return False


def collect_orphan_extensions(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    target_decl: DeclId,
    trait_ref: TraitRefId,
) -> List[DeclId]:
    """Enforces MOCO-522 orphan rule for trait conformance: collects __extension blocks ONLY
    from target_decl's module or trait_ref's module (excluding unrelated third-party modules).
    """
    var out = List[DeclId]()
    var seen = Set[DeclId]()
    if not dm.arenas.decls.is_valid_id(target_decl):
        return out^
    var target_name_sym = dm.arenas.decls.get_entry(target_decl).name_sym
    _collect_extensions_from_decl_module(
        dm, diag, target_decl, target_decl, target_name_sym, seen, out
    )
    if trait_ref.is_valid() and Int(trait_ref.raw) < Int(
        dm.arenas.traits.count()
    ):
        var trait_decl = dm.arenas.traits.get(trait_ref).decl
        if dm.arenas.decls.is_valid_id(trait_decl):
            _collect_extensions_from_decl_module(
                dm, diag, trait_decl, target_decl, target_name_sym, seen, out
            )
    return out^


# ==============================================================================
# 6. Lazy CALROC Witness Resolution & Diamond Default Conflict Detection
# ==============================================================================


def _classify_param_decl_is_type(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    pd: DeclId,
    use_site: FileSpan,
) -> Int:
    """Classifies a `DeclKind.param_decl`: returns `1` for a type-kinded param
    (`T: AnyType`, `T: Copyable`, etc.), `-1` for a concrete value-kinded param
    (`N: Int`, `S: String`, etc.), or `0` if indeterminate."""
    if not dm.arenas.decls.is_valid_id(pd):
        return 0
    if not dm.arenas.decls.has_signature(pd) and not dm.active_decls.contains(
        pd
    ):
        try:
            _ = dm.resolve_decl_signature(diag, pd, use_site)
        except:
            pass
    if not dm.arenas.decls.has_signature(pd):
        return 0
    var ptid = dm.arenas.types.resolve_canonical(
        dm.arenas.decls.get_signature(pd).type_id
    )
    if not ptid.is_valid() or Int(ptid.raw) >= Int(dm.arenas.types.count()):
        return 0
    var p_inner = _unwrap_meta_tid(dm.arenas.types, ptid)
    if not p_inner.is_valid() or Int(p_inner.raw) >= Int(
        dm.arenas.types.count()
    ):
        return 0
    match dm.arenas.types.get(p_inner).kind:
        case .trait_type(_) | .trait_intersection(_) | .some_trait(_):
            return 1
        case (
            .struct_type(_, _)
            | .simd_type(_, _)
            | .fn_type(_, _, _, _)
            | .mlir_int_type(_, _)
            | .mlir_index_type()
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .string_type()
            | .dtype_type()
            | .origin_type(_)
        ):
            return -1
        case _:
            return 0


def _resolve_attr_ref_for_alias_chase(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cur_alias: DeclId,
    ast_idx: UInt32,
    ab_e: ExprId,
    a_sym: UInt32,
    use_site: FileSpan,
) -> Tuple[Int, DeclId]:
    """Resolves `Other.X` / `Other[T].X` / `Self.X` during trait associated
    `comptime` alias chasing. Returns `(kind_cls, next_alias_decl)` where
    `kind_cls == 1` means known type val, `-1` means known non-type val, `0`
    means follow `next_alias_decl` or indeterminate."""
    var im_sc_a = dm.arenas.decls.get_entry(cur_alias).scope
    var ab_u = dm.files.asts[Int(ast_idx)].unwrap_parens(ab_e)
    var base_decl = DeclId.INVALID
    if ab_u.is_valid():
        var ab_k = dm.files.asts[Int(ast_idx)].get_expr(ab_u).kind
        match ab_k:
            case .self_type_lit():
                base_decl = dm.arenas.decls.get_entry(cur_alias).parent_decl
            case .decl_ref(bsym, _):
                var bsym_c = bsym
                if bsym_c == StringInterner.SYM_SELF_TYPE:
                    base_decl = dm.arenas.decls.get_entry(cur_alias).parent_decl
                elif im_sc_a.is_valid():
                    var bhits = dm.arenas.scopes.lookup_lexical(im_sc_a, bsym_c)
                    if len(bhits) == 0:
                        bhits = dm.lookup_prelude_symbol(diag, bsym_c)
                    if len(bhits) > 0:
                        base_decl = _unwrap_import_decl_safe(dm, bhits[0])
            case .subscript(sb_be, _):
                var sb_bu = dm.files.asts[Int(ast_idx)].unwrap_parens(sb_be)
                if sb_bu.is_valid():
                    var sb_k = dm.files.asts[Int(ast_idx)].get_expr(sb_bu).kind
                    if case .decl_ref(bsym_s, _) = sb_k:
                        var bsym_sc = bsym_s
                        if im_sc_a.is_valid():
                            var bhits_s = dm.arenas.scopes.lookup_lexical(
                                im_sc_a, bsym_sc
                            )
                            if len(bhits_s) == 0:
                                bhits_s = dm.lookup_prelude_symbol(
                                    diag, bsym_sc
                                )
                            if len(bhits_s) > 0:
                                base_decl = _unwrap_import_decl_safe(
                                    dm, bhits_s[0]
                                )
            case _:
                pass
    if dm.arenas.decls.is_valid_id(base_decl):
        if not dm.arenas.decls.has_signature(
            base_decl
        ) and not dm.active_decls.contains(base_decl):
            try:
                _ = dm.resolve_decl_signature(diag, base_decl, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(base_decl):
            var m_sc = dm.arenas.decls.get_signature(base_decl).members_scope
            if m_sc.is_valid():
                var mhits = dm.arenas.scopes.lookup_local(m_sc, a_sym)
                if len(mhits) > 0:
                    var md_a = _unwrap_import_decl_safe(dm, mhits[0])
                    if dm.arenas.decls.is_valid_id(md_a):
                        var mk_a = dm.arenas.decls.get_entry(md_a).kind
                        if (
                            mk_a == DeclKind.struct_decl
                            or mk_a == DeclKind.enum_decl
                            or mk_a == DeclKind.union_decl
                            or mk_a == DeclKind.trait_decl
                        ):
                            return (1, DeclId.INVALID)
                        elif mk_a == DeclKind.alias_decl:
                            return (0, md_a)
                        elif mk_a == DeclKind.param_decl:
                            return (
                                _classify_param_decl_is_type(
                                    dm, diag, md_a, use_site
                                ),
                                DeclId.INVALID,
                            )
    return (0, DeclId.INVALID)


def _copy_ctor_param_matches_target_decl(
    mut dm: DeclMaterializer, target_decl: DeclId, param_tid: TypeId
) -> Bool:
    var ct = dm.arenas.types.resolve_canonical(param_tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if dm.arenas.types.is_error_type(ct):
        return True
    var hops = 0
    while (
        hops < 4
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        hops += 1
        var k = dm.arenas.types.get(ct).kind
        if case .ref_type(in_t, _, _) = k:
            ct = dm.arenas.types.resolve_canonical(in_t)
        elif case .generator_type(_, gb_t, _) = k:
            ct = dm.arenas.types.resolve_canonical(gb_t)
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if dm.arenas.types.is_error_type(ct):
        return True
    if case .struct_type(sd_r, psp) = dm.arenas.types.get(ct).kind:
        var sd_rc = sd_r
        var psp_c = psp
        if _unwrap_import_decl_safe(dm, sd_rc) != target_decl:
            return False
        if psp_c.is_empty() or not dm.arenas.decls.has_signature(target_decl):
            return True
        var pds_span = dm.arenas.decls.get_signature(target_decl).param_decls
        if pds_span.is_empty():
            return True
        var pds_l = List[DeclId](capacity=Int(pds_span.count))
        for pi in range(Int(pds_span.count)):
            var pd_raw = dm.arenas.decls.decl_ids_view(pds_span)[pi]
            pds_l.append(_unwrap_import_decl_safe(dm, pd_raw))
        var pv_v = dm.arenas.types.param_slice_view(psp_c)
        var pv_l = List[ParamExprId](capacity=len(pv_v))
        for pi in range(len(pv_v)):
            pv_l.append(pv_v[pi])
        normalize_conformance_param_args(
            target_decl,
            pv_l,
            dm.arenas.decls,
            dm.arenas.types,
            dm.arenas.param_exprs,
        )
        var n_chk = min(len(pds_l), len(pv_l))
        for pi in range(n_chk):
            var pe = pv_l[pi]
            var pe_hops = 0
            while (
                pe_hops < 6
                and pe.is_valid()
                and Int(pe.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                pe_hops += 1
                var pn = dm.arenas.param_exprs.nodes[Int(pe.raw)]
                if case .upcast(in_pe, _) = pn:
                    pe = in_pe
                elif case .downcast(in_pe, _) = pn:
                    pe = in_pe
                elif case .value(.symbolic_param_expr(in_pe)) = pn:
                    pe = in_pe
                elif case .unpacked(in_pe) = pn:
                    pe = in_pe
                elif case .value(.param_list_val(_, pl_sp)) = pn:
                    var pl_v = dm.arenas.param_exprs._snapshot_args(pl_sp)
                    if len(pl_v) == 1:
                        pe = pl_v[0]
                    else:
                        break
                else:
                    break
            if not pe.is_valid() or Int(pe.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var expected_pd = pds_l[pi]
            var matched_p = False
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .value(.ellipsis_val()):
                    matched_p = True
                case .param_decl_ref(pd_a, _):
                    matched_p = (
                        _unwrap_import_decl_safe(dm, pd_a) == expected_pd
                    )
                case .param_index_ref(d_a, idx_a, _):
                    matched_p = d_a <= 1 and Int(idx_a) == pi
                case .value(.type_val(tv_a)) | .value(
                    .singleton_val(tv_a)
                ) | .type_param(tv_a, _):
                    var tc_a = dm.arenas.types.resolve_canonical(tv_a)
                    if tc_a.is_valid() and Int(tc_a.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(tc_a).kind:
                            case .param_decl_type(pd_t):
                                matched_p = (
                                    _unwrap_import_decl_safe(dm, pd_t)
                                    == expected_pd
                                )
                            case .param_index_type(d_t, idx_t):
                                matched_p = d_t <= 1 and Int(idx_t) == pi
                            case .type_projection(_, md_tp, _):
                                matched_p = (
                                    dm.arenas.decls.is_valid_id(md_tp)
                                    and _unwrap_import_decl_safe(dm, md_tp)
                                    == expected_pd
                                )
                            case _:
                                pass
                case .value(.origin_val(oid_a)):
                    if oid_a.is_valid() and Int(oid_a.raw) < Int(
                        dm.arenas.origins.count()
                    ):
                        var oc_a = dm.arenas.origins.strip_mut_cast(oid_a)
                        match dm.arenas.origins.get(oc_a):
                            case .param_decl_ref(pd_o, _):
                                matched_p = (
                                    _unwrap_import_decl_safe(dm, pd_o)
                                    == expected_pd
                                )
                            case .param_index_ref(d_o, idx_o, _):
                                matched_p = d_o <= 1 and Int(idx_o) == pi
                            case .untracked_origin(_):
                                matched_p = True
                            case _:
                                pass
                case _:
                    pass
            if not matched_p:
                return False
        return True
    return False


def _classify_explicit_copy_ctor_tr(
    mut dm: DeclMaterializer, mut diag: DiagnosticEngine, target_decl: DeclId
) -> Tuple[Bool, DeclId, Bool]:
    """Classifies `__init__` overloads of `target_decl` for `Copyable`:
    returns `(has_valid_explicit_copy_ctor, bogus_single_copy_ctor_decl, is_raising_copy)`.
    A valid explicit copy constructor must have `out self`, exactly one
    non-`out` runtime parameter (`*, copy: Self` with `imm` convention), must
    not declare `raises` (including `raises Never`), and zero extra runtime
    parameters."""
    if not dm.arenas.decls.is_valid_id(
        target_decl
    ) or not dm.arenas.decls.has_signature(target_decl):
        return (False, DeclId.INVALID, False)
    var ms = dm.arenas.decls.get_signature(target_decl).members_scope
    if not ms.is_valid():
        return (False, DeclId.INVALID, False)
    var init_sym = dm.arenas.interner.intern("__init__")
    var err_sym = dm.arenas.interner.intern("__error__")
    var res_sym = dm.arenas.interner.intern("__result__")
    var hits = dm.arenas.scopes.lookup_local(ms, init_sym)
    var bogus_fd = DeclId.INVALID
    var bogus_is_raising = False
    for hi in range(len(hits)):
        var fd = hits[hi]
        if (
            not dm.arenas.decls.is_valid_id(fd)
            or dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl
        ):
            continue
        if not dm.arenas.decls.has_signature(
            fd
        ) and not dm.active_decls.contains(fd):
            try:
                _ = dm.resolve_decl_signature(
                    diag, fd, dm.arenas.decls.get_entry(fd).span
                )
            except:
                pass
        if not dm.arenas.decls.has_signature(fd):
            continue
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fd).type_id
        )
        if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
            continue
        var args_sp = SliceSpan.EMPTY
        var fn_midx = UInt32(0xFFFF_FFFF)
        var ftk = dm.arenas.types.get(ft).kind
        if case .fn_type(_, asp, _, midx) = ftk:
            args_sp = asp
            fn_midx = midx
        elif case .generator_type(_, gb, _) = ftk:
            var gbc = dm.arenas.types.resolve_canonical(gb)
            if gbc.is_valid() and Int(gbc.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, asp, _, midx) = dm.arenas.types.get(
                    gbc
                ).kind:
                    args_sp = asp
                    fn_midx = midx
        var av_v = dm.arenas.types.fn_param_slice_view(args_sp)
        var av = List[FnParamSpec](capacity=len(av_v))
        for ai in range(len(av_v)):
            av.append(av_v[ai])
        var has_out_self = False
        var non_out_count = 0
        var copy_idx = -1
        for ai in range(len(av)):
            if av[ai].name_sym == err_sym or av[ai].name_sym == res_sym:
                continue
            if av[ai].convention == ArgConvention.out:
                has_out_self = True
                continue
            non_out_count += 1
            if (
                av[ai].passing == PassingKind.kw_only
                and dm.arenas.interner.resolve_ref(av[ai].name_sym) == "copy"
            ):
                copy_idx = ai
        if has_out_self and non_out_count == 1 and copy_idx >= 0:
            var copy_raises = False
            if dm.arenas.types.has_fn_metadata(fn_midx):
                var fm = dm.arenas.types.fn_metadata(fn_midx)
                if fm.is_raising:
                    copy_raises = True
            if (
                not copy_raises
                and av[copy_idx].convention == ArgConvention.imm
                and _copy_ctor_param_matches_target_decl(
                    dm, target_decl, av[copy_idx].type_id
                )
            ):
                return (True, DeclId.INVALID, False)
            if not bogus_fd.is_valid():
                bogus_fd = fd
                bogus_is_raising = copy_raises
    return (False, bogus_fd, bogus_is_raising)


def _decl_has_explicit_copy_ctor_tr(
    mut dm: DeclMaterializer, mut diag: DiagnosticEngine, target_decl: DeclId
) -> Bool:
    return _classify_explicit_copy_ctor_tr(dm, diag, target_decl)[0]


def _decl_has_explicit_move_ctor_tr(
    mut dm: DeclMaterializer, mut diag: DiagnosticEngine, target_decl: DeclId
) -> Bool:
    """Returns True when `target_decl` defines an explicit move constructor
    (`def __init__(out self, *, deinit move: Self)`; legacy `deinit take: Self`
    is rejected).
    """
    if not dm.arenas.decls.is_valid_id(
        target_decl
    ) or not dm.arenas.decls.has_signature(target_decl):
        return False
    var ms = dm.arenas.decls.get_signature(target_decl).members_scope
    if not ms.is_valid():
        return False
    var init_sym = dm.arenas.interner.intern("__init__")
    var err_sym = dm.arenas.interner.intern("__error__")
    var res_sym = dm.arenas.interner.intern("__result__")
    var hits = dm.arenas.scopes.lookup_local(ms, init_sym)
    for hi in range(len(hits)):
        var fd = hits[hi]
        if (
            not dm.arenas.decls.is_valid_id(fd)
            or dm.arenas.decls.get_entry(fd).kind != DeclKind.fn_decl
        ):
            continue
        if not dm.arenas.decls.has_signature(
            fd
        ) and not dm.active_decls.contains(fd):
            try:
                _ = dm.resolve_decl_signature(
                    diag, fd, dm.arenas.decls.get_entry(fd).span
                )
            except:
                pass
        if not dm.arenas.decls.has_signature(fd):
            continue
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fd).type_id
        )
        if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
            continue
        var args_sp = SliceSpan.EMPTY
        var ftk = dm.arenas.types.get(ft).kind
        if case .fn_type(_, asp, _, _) = ftk:
            args_sp = asp
        elif case .generator_type(_, gb, _) = ftk:
            var gbc = dm.arenas.types.resolve_canonical(gb)
            if gbc.is_valid() and Int(gbc.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, asp, _, _) = dm.arenas.types.get(gbc).kind:
                    args_sp = asp
        var av_v = dm.arenas.types.fn_param_slice_view(args_sp)
        var av = List[FnParamSpec](capacity=len(av_v))
        for ai in range(len(av_v)):
            av.append(av_v[ai])
        var has_out_self = False
        var non_out_count = 0
        var move_idx = -1
        for ai in range(len(av)):
            if av[ai].name_sym == err_sym or av[ai].name_sym == res_sym:
                continue
            if av[ai].convention == ArgConvention.out:
                has_out_self = True
                continue
            non_out_count += 1
            if av[ai].passing == PassingKind.kw_only:
                var anm = dm.arenas.interner.resolve_ref(av[ai].name_sym)
                if anm == "move":
                    move_idx = ai
        if has_out_self and non_out_count == 1 and move_idx >= 0:
            if (
                av[move_idx].convention == ArgConvention.deinit_arg
                or av[move_idx].convention == ArgConvention.owned_var
            ) and _copy_ctor_param_matches_target_decl(
                dm, target_decl, av[move_idx].type_id
            ):
                return True
    return False


def _is_pure_conforms_to_conj_leaves_tr(
    prop: ParamExprId,
    expr_store: ParamExprStore,
    mut out_leaves: List[Tuple[ParamExprId, TraitRefId]],
) -> Bool:
    """Returns True iff `prop` is a pure conjunction of `type_conforms_to_trait`
    atoms (no unlowered `.apply` or non-trait boolean predicates), collecting
    `(subject_pe, trait_ref)` leaves into `out_leaves`."""
    if not prop.is_valid() or Int(prop.raw) >= len(expr_store.nodes):
        return False
    var stack: List[ParamExprId] = [prop]
    var saw_atom = False
    var steps = 0
    while len(stack) > 0 and steps < 64:
        steps += 1
        var cur = stack.pop()
        if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
            return False
        var nd = expr_store.nodes[Int(cur.raw)]
        if case .type_conforms_to_trait(subj_e, tr_e) = nd:
            saw_atom = True
            out_leaves.append((subj_e, tr_e))
        elif case .value(.symbolic_param_expr(inner)) = nd:
            stack.append(inner)
        elif case .param_op(op, args_sp, _) = nd:
            if op != ParamOpCode.logical_and:
                return False
            var av = expr_store._snapshot_args(args_sp)
            if len(av) == 0:
                return False
            for ai in range(len(av)):
                stack.append(av[ai])
        else:
            return False
    return saw_atom


def _struct_cond_copy_fails_on_unproven_param_tr(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    wtid: TypeId,
    req_trait_tid: TypeId,
    target_decl: DeclId,
    use_site: FileSpan,
    depth: Int = 0,
) -> Bool:
    """Returns True when `wtid` is a generic struct (`Optional[Self.U]`,
    `Optional[Optional[Self.U]]`, `List[Optional[Self.U]]`, `Wrap[Wrap[Self.U]]`,
    etc.) whose matching `Copyable`/`ImplicitlyCopyable` conformance(s) are
    gated by pure `conforms_to(...)` conjunctions and every matching conformance
    has at least one unproven `DeclKind.param_decl` leaf (directly or through
    nested conditional generic wrappers / tuples, bounded `depth < 6`)."""
    if (
        depth >= 6
        or not wtid.is_valid()
        or Int(wtid.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    var sd_raw: DeclId
    var psp: SliceSpan
    if case .struct_type(sdr, ps) = dm.arenas.types.get(wtid).kind:
        sd_raw = sdr
        psp = ps
    else:
        return False
    if psp.is_empty():
        return False
    var sd_u = _unwrap_import_decl_safe(dm, sd_raw)
    if not dm.arenas.decls.is_valid_id(sd_u):
        return False
    var pv_v = dm.arenas.types.param_slice_view(psp)
    var param_args = List[ParamExprId](capacity=len(pv_v))
    for pi in range(len(pv_v)):
        param_args.append(pv_v[pi])
    normalize_conformance_param_args(
        sd_u,
        param_args,
        dm.arenas.decls,
        dm.arenas.types,
        dm.arenas.param_exprs,
    )
    var req_tr = TraitRefId.INVALID
    var req_c = _unwrap_meta_tid(dm.arenas.types, req_trait_tid)
    if req_c.is_valid() and Int(req_c.raw) < Int(dm.arenas.types.count()):
        if case .trait_type(tr_r) = dm.arenas.types.get(req_c).kind:
            req_tr = tr_r
    if not req_tr.is_valid():
        return False
    var cids = dm.arenas.conformances.conformances_for_target(sd_u)
    var saw_matching = False
    for ci in range(len(cids)):
        var rec = dm.arenas.conformances.get(cids[ci]).copy()
        if rec.is_erroneous or rec.spec.is_negated:
            continue
        var matches_t = rec.spec.trait_ref == req_tr or (
            rec.spec.trait_ref.is_valid()
            and _trait_ref_implies_target(
                dm, diag, rec.spec.trait_ref, req_tr, use_site
            )
        )
        if not matches_t:
            continue
        saw_matching = True
        if (
            not rec.spec.condition.is_valid()
            or not dm.arenas.constraints.is_valid_id(rec.spec.condition)
        ):
            return False
        var cprop = dm.arenas.constraints.get(rec.spec.condition).proposition
        if len(param_args) > 0:
            var repl = IndexParameterReplacer.full(ImmSpan(param_args))
            cprop = repl.replace_expr(
                cprop,
                dm.arenas.param_exprs,
                dm.arenas.types,
                dm.arenas.origins,
                dm.arenas.constraints,
                diag,
                use_site,
            )
            if dm.arenas.decls.has_signature(sd_u):
                var sd_pds_v = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(sd_u).param_decls
                )
                if len(sd_pds_v) > 0:
                    var dmap = Dict[DeclId, ParamExprId]()
                    var n_map = min(len(sd_pds_v), len(param_args))
                    for mi in range(n_map):
                        dmap[sd_pds_v[mi]] = param_args[mi]
                    cprop = subst_decl_refs_in_pe(
                        cprop,
                        dmap,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                    )
        var leaves = List[Tuple[ParamExprId, TraitRefId]]()
        if not _is_pure_conforms_to_conj_leaves_tr(
            cprop, dm.arenas.param_exprs, leaves
        ):
            return False
        var rec_has_unproven_param = False
        for li in range(len(leaves)):
            var subj_e = leaves[li][0]
            var leaf_tr = leaves[li][1]
            if not subj_e.is_valid() or Int(subj_e.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            var subj_pd = DeclId.INVALID
            var subj_tid_raw = TypeId.INVALID
            var sn = dm.arenas.param_exprs.nodes[Int(subj_e.raw)]
            if case .param_decl_ref(pd_s, _) = sn:
                subj_pd = pd_s
            elif case .value(.type_val(tv_s)) = sn:
                subj_tid_raw = dm.arenas.types.resolve_canonical(tv_s)
            elif case .value(.singleton_val(tv_s)) = sn:
                subj_tid_raw = dm.arenas.types.resolve_canonical(tv_s)
            elif case .type_param(tv_s, _) = sn:
                subj_tid_raw = dm.arenas.types.resolve_canonical(tv_s)
            if (
                not subj_pd.is_valid()
                and subj_tid_raw.is_valid()
                and Int(subj_tid_raw.raw) < Int(dm.arenas.types.count())
            ):
                if case .param_decl_type(pd_s2) = dm.arenas.types.get(
                    subj_tid_raw
                ).kind:
                    subj_pd = pd_s2
            var leaf_tr_tid = dm.arenas.types.intern(
                TypeKind.trait_type(leaf_tr)
            )
            if (
                dm.arenas.decls.is_valid_id(subj_pd)
                and dm.arenas.decls.get_entry(subj_pd).kind
                == DeclKind.param_decl
                and dm.arenas.decls.get_entry(subj_pd).parent_decl
                == target_decl
            ):
                var subj_tid = dm.arenas.types.intern(
                    TypeKind.param_decl_type(subj_pd)
                )
                var lq = check_trait_conformance_sema(
                    dm,
                    diag,
                    eval_ctx,
                    subj_tid,
                    leaf_tr_tid,
                    use_site,
                    collect_details=False,
                    enc_decl=target_decl,
                )
                if lq.verdict != TriBool.yes:
                    rec_has_unproven_param = True
                    break
            elif subj_tid_raw.is_valid() and Int(subj_tid_raw.raw) < Int(
                dm.arenas.types.count()
            ):
                # T4B-R3 #3b: iteratively/boundedly traverse nested conditional
                # generic wrappers (`Optional[Optional[Self.U]]`, `List[Optional[Self.U]]`,
                # `Wrap[Wrap[Self.U]]`, nested `Tuple[...]`).
                var sub_work: List[TypeId] = [subj_tid_raw]
                var swi = 0
                while (
                    swi < len(sub_work)
                    and swi < 32
                    and not rec_has_unproven_param
                ):
                    var st_cur = dm.arenas.types.resolve_canonical(
                        sub_work[swi]
                    )
                    swi += 1
                    if not st_cur.is_valid() or Int(st_cur.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        continue
                    if len(sub_work) < 32:
                        if case .tuple_type(st_tsp) = dm.arenas.types.get(
                            st_cur
                        ).kind:
                            var st_tv = dm.arenas.types.type_slice_view(st_tsp)
                            for sti in range(len(st_tv)):
                                sub_work.append(st_tv[sti])
                            continue
                        elif case .some(st_te) = (
                            _try_unpack_std_tuple_field_elems_tr(dm, st_cur)
                        ):
                            for sti in range(len(st_te)):
                                sub_work.append(st_te[sti])
                            continue
                    if case .param_decl_type(st_pd) = dm.arenas.types.get(
                        st_cur
                    ).kind:
                        if (
                            dm.arenas.decls.is_valid_id(st_pd)
                            and dm.arenas.decls.get_entry(st_pd).kind
                            == DeclKind.param_decl
                            and dm.arenas.decls.get_entry(st_pd).parent_decl
                            == target_decl
                        ):
                            var lq_p = check_trait_conformance_sema(
                                dm,
                                diag,
                                eval_ctx,
                                st_cur,
                                leaf_tr_tid,
                                use_site,
                                collect_details=False,
                                enc_decl=target_decl,
                            )
                            if lq_p.verdict != TriBool.yes:
                                rec_has_unproven_param = True
                                break
                        continue
                    if case .struct_type(_, _) = dm.arenas.types.get(
                        st_cur
                    ).kind:
                        var lq_s = check_trait_conformance_sema(
                            dm,
                            diag,
                            eval_ctx,
                            st_cur,
                            leaf_tr_tid,
                            use_site,
                            collect_details=False,
                            enc_decl=target_decl,
                        )
                        if lq_s.verdict == TriBool.yes:
                            continue
                        if lq_s.verdict == TriBool.no:
                            rec_has_unproven_param = True
                            break
                        if _struct_cond_copy_fails_on_unproven_param_tr(
                            dm,
                            diag,
                            eval_ctx,
                            st_cur,
                            leaf_tr_tid,
                            target_decl,
                            use_site,
                            depth + 1,
                        ):
                            rec_has_unproven_param = True
                            break
                if rec_has_unproven_param:
                    break
        if not rec_has_unproven_param:
            return False
    return saw_matching


def _mirror_param_trait_assumptions_tr(
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    pds: List[DeclId],
):
    """Mirrors pushed `conforms_to(T, Trait)` assumptions across canonical
    `param_decl_ref`, `make_type(param_decl_type)`, `param_index_ref`, and
    `make_type(param_index_type)` keys for `target_decl`'s parameters."""
    if len(pds) == 0 or not eval_ctx.assumptions.has_assumptions():
        return
    var tt = dm.arenas.types.type_type()
    var pairs = List[Tuple[DeclId, TraitRefId]]()
    for ent in eval_ctx.assumptions.trait_bounds.items():
        var kpe = ent.key
        if not kpe.is_valid() or Int(kpe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        var kpd = DeclId.INVALID
        var kn = dm.arenas.param_exprs.nodes[Int(kpe.raw)]
        if case .param_decl_ref(pd_k, _) = kn:
            kpd = pd_k
        elif case .param_index_ref(d_k, idx_k, _) = kn:
            if d_k == 0 and Int(idx_k) < len(pds):
                kpd = pds[Int(idx_k)]
        elif case .value(.type_val(tv_k)) = kn:
            var tc_k = dm.arenas.types.resolve_canonical(tv_k)
            if tc_k.is_valid() and Int(tc_k.raw) < Int(dm.arenas.types.count()):
                var tk_k = dm.arenas.types.get(tc_k).kind
                if case .param_decl_type(pd_k2) = tk_k:
                    kpd = pd_k2
                elif case .param_index_type(d_k2, idx_k2) = tk_k:
                    if d_k2 == 0 and Int(idx_k2) < len(pds):
                        kpd = pds[Int(idx_k2)]
        if dm.arenas.decls.is_valid_id(kpd):
            for tr_v in ent.value:
                pairs.append((kpd, tr_v))
    for pi in range(len(pairs)):
        var kpd = pairs[pi][0]
        var tr_v = pairs[pi][1]
        var pdr_tt = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(kpd, tt)
        )
        eval_ctx.assumptions.add_trait_bound(pdr_tt, tr_v)
        var pdt_tid = dm.arenas.types.intern(TypeKind.param_decl_type(kpd))
        eval_ctx.assumptions.add_trait_bound(
            dm.arenas.param_exprs.make_type(pdt_tid), tr_v
        )
        for idx_i in range(len(pds)):
            if pds[idx_i] == kpd:
                var pir_tt = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(UInt16(0), UInt16(idx_i), tt)
                )
                eval_ctx.assumptions.add_trait_bound(pir_tt, tr_v)
                var pit_tid = dm.arenas.types.intern(
                    TypeKind.param_index_type(UInt16(0), UInt16(idx_i))
                )
                eval_ctx.assumptions.add_trait_bound(
                    dm.arenas.param_exprs.make_type(pit_tid), tr_v
                )
                break


def _try_unpack_std_tuple_field_elems_tr(
    mut dm: DeclMaterializer, ft: TypeId
) -> Optional[List[TypeId]]:
    """Unpacks explicit non-variadic element types of `std.Tuple[A, B, ...]`
    so field copy-conformance checks verify every element."""
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return None
    var sd_raw: DeclId
    var psp: SliceSpan
    if case .struct_type(sdr, ps) = dm.arenas.types.get(ft).kind:
        sd_raw = sdr
        psp = ps
    else:
        return None
    if psp.is_empty():
        return None
    var sd_u = _unwrap_import_decl_safe(dm, sd_raw)
    if not dm.arenas.std_symbols.is_kind(sd_u, StdSymbolKind.tuple):
        return None
    var pv_v = dm.arenas.types.param_slice_view(psp)
    var pe_elems = List[ParamExprId]()
    var found_pack = False
    for pi in range(len(pv_v)):
        if not pv_v[pi].is_valid() or Int(pv_v[pi].raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            continue
        var p_cur = pv_v[pi]
        var hops = 0
        while (
            hops < 4
            and p_cur.is_valid()
            and Int(p_cur.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            hops += 1
            var p_n = dm.arenas.param_exprs.nodes[Int(p_cur.raw)]
            if case .upcast(in_pe, _) = p_n:
                p_cur = in_pe
            elif case .downcast(in_pe, _) = p_n:
                p_cur = in_pe
            elif case .value(.symbolic_param_expr(in_pe)) = p_n:
                p_cur = in_pe
            elif case .value(.struct_val(_, sv_sp)) = p_n:
                var sv_v = dm.arenas.param_exprs.args_view(sv_sp)
                if len(sv_v) == 1:
                    p_cur = sv_v[0]
                else:
                    break
            else:
                break
        if p_cur.is_valid() and Int(p_cur.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                Int(p_cur.raw)
            ]:
                continue
            if case .value(.param_list_val(_, elem_sp)) = (
                dm.arenas.param_exprs.nodes[Int(p_cur.raw)]
            ):
                var ev = dm.arenas.param_exprs._snapshot_args(elem_sp)
                for ei in range(len(ev)):
                    pe_elems.append(ev[ei])
                found_pack = True
                break
    if not found_pack:
        for pi in range(len(pv_v)):
            if pv_v[pi].is_valid() and Int(pv_v[pi].raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.ellipsis_val()) = dm.arenas.param_exprs.nodes[
                    Int(pv_v[pi].raw)
                ]:
                    continue
                pe_elems.append(pv_v[pi])
    if len(pe_elems) == 0:
        return None
    var out = List[TypeId](capacity=len(pe_elems))
    for ei in range(len(pe_elems)):
        var epe = pe_elems[ei]
        if not epe.is_valid() or Int(epe.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return None
        var etid: TypeId
        var en = dm.arenas.param_exprs.nodes[Int(epe.raw)]
        if case .value(.type_val(tv)) = en:
            etid = tv
        elif case .value(.singleton_val(tv)) = en:
            etid = tv
        elif case .type_param(tv, _) = en:
            etid = tv
        elif case .param_decl_ref(pd_e, pt_e) = en:
            if pd_e in dm.variadic_param_decls:
                return None
            if pt_e.is_valid() and Int(pt_e.raw) < Int(dm.arenas.types.count()):
                var pt_c = dm.arenas.types.resolve_canonical(pt_e)
                if pt_c.is_valid() and Int(pt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var pt_k = dm.arenas.types.get(pt_c).kind
                    if case .param_list_type(_) = pt_k:
                        return None
                    elif case .struct_type(tl_sd_r, _) = pt_k:
                        var tl_sd = _unwrap_import_decl_safe(dm, tl_sd_r)
                        if dm.arenas.std_symbols.is_kind(
                            tl_sd, StdSymbolKind.type_list
                        ):
                            return None
            etid = dm.arenas.types.intern(TypeKind.param_decl_type(pd_e))
        else:
            return None
        var ec = dm.arenas.types.resolve_canonical(etid)
        if ec.is_valid() and Int(ec.raw) < Int(dm.arenas.types.count()):
            if case .param_decl_type(pd_v) = dm.arenas.types.get(ec).kind:
                if pd_v in dm.variadic_param_decls:
                    return None
                if dm.arenas.decls.is_valid_id(
                    pd_v
                ) and dm.arenas.decls.has_signature(pd_v):
                    var ps_t = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(pd_v).type_id
                    )
                    if ps_t.is_valid() and Int(ps_t.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var ps_k = dm.arenas.types.get(ps_t).kind
                        if case .param_list_type(_) = ps_k:
                            return None
                        elif case .struct_type(tl_sd_r2, _) = ps_k:
                            var tl_sd2 = _unwrap_import_decl_safe(dm, tl_sd_r2)
                            if dm.arenas.std_symbols.is_kind(
                                tl_sd2, StdSymbolKind.type_list
                            ):
                                return None
        out.append(ec)
    return Optional[List[TypeId]](out^)


def check_synthesized_move_fields_conform(
    target_decl: DeclId,
    conformance_cond: ConstraintId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    use_site: FileSpan,
) -> Optional[Tuple[DeclId, String]]:
    """Verifies concrete/known non-`Movable` fields of `target_decl` before
    synthesizing a move constructor (`P1-8`). Rejects structs claiming `Movable`
    without a custom move constructor when a field is provably non-`Movable`
    and non-`ImplicitlyCopyable` (e.g., `struct Immov(not Movable)`)."""
    if not dm.arenas.decls.is_valid_id(target_decl):
        return None
    var ent = dm.arenas.decls.get_entry(target_decl).copy()
    if (
        ent.is_erroneous
        or ent.source_kind != DeclOriginSource.mojo_source
        or ent.kind != DeclKind.struct_decl
    ):
        return None
    if not dm.arenas.decls.has_signature(target_decl):
        return None
    if _decl_has_explicit_move_ctor_tr(dm, diag, target_decl):
        return None
    var sig = dm.arenas.decls.get_signature(target_decl).copy()
    var scope = sig.members_scope if sig.members_scope.is_valid() else ent.scope
    var mov_tref_opt = _lookup_stdlib_trait_ref(
        dm, diag, scope, "Movable", use_site
    )
    if not mov_tref_opt:
        return None
    var mov_tid = dm.arenas.types.intern(
        TypeKind.trait_type(mov_tref_opt.value())
    )
    var ic_tid = TypeId.INVALID
    if case .some(ic_tr) = _lookup_stdlib_trait_ref(
        dm, diag, scope, "ImplicitlyCopyable", use_site
    ):
        ic_tid = dm.arenas.types.intern(TypeKind.trait_type(ic_tr))
    if not dm.arenas.decls.has_body(
        target_decl
    ) and not dm.active_decls.contains(target_decl):
        try:
            _ = dm.materialize_decl_body(diag, target_decl, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(target_decl):
        return None
    var pds_v = dm.arenas.decls.decl_ids_view(sig.param_decls)
    var pds = List[DeclId](capacity=len(pds_v))
    for pi in range(len(pds_v)):
        pds.append(pds_v[pi])
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(target_decl).child_decls
    )
    var fds = List[DeclId]()
    for ci in range(len(chv)):
        if (
            dm.arenas.decls.is_valid_id(chv[ci])
            and dm.arenas.decls.get_entry(chv[ci]).kind == DeclKind.field_decl
        ):
            fds.append(chv[ci])
    if len(fds) == 0:
        return None
    var scope_guard = eval_ctx.push_assumption_scope()
    if conformance_cond.is_valid() and dm.arenas.constraints.is_valid_id(
        conformance_cond
    ):
        var cond_prop = dm.arenas.constraints.get(conformance_cond).proposition
        eval_ctx.assumptions.push_cond_assumptions(
            cond_prop, dm.arenas.param_exprs, dm.arenas.traits, False
        )
        if len(pds) > 0:
            var mc_hook0 = IndexToDeclHook(ImmSpan(pds), target_depth=0)
            var cond_prop_md = run_ir_transform_pe(
                cond_prop,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                mc_hook0,
            )
            if cond_prop_md.is_valid() and cond_prop_md != cond_prop:
                eval_ctx.assumptions.push_cond_assumptions(
                    cond_prop_md,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    False,
                )
    if not sig.where_constraints.is_empty():
        var wcv = dm.arenas.decls.constraints_view(sig.where_constraints)
        var wcs = List[ConstraintId](capacity=len(wcv))
        for wi in range(len(wcv)):
            wcs.append(wcv[wi])
        for wi in range(len(wcs)):
            if dm.arenas.constraints.is_valid_id(wcs[wi]):
                var mwp = dm.arenas.constraints.get(wcs[wi]).proposition
                eval_ctx.assumptions.push_cond_assumptions(
                    mwp,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    False,
                )
                if len(pds) > 0:
                    var mw_hook0 = IndexToDeclHook(ImmSpan(pds), target_depth=0)
                    var mwp_d = run_ir_transform_pe(
                        mwp,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        mw_hook0,
                    )
                    if mwp_d.is_valid() and mwp_d != mwp:
                        eval_ctx.assumptions.push_cond_assumptions(
                            mwp_d,
                            dm.arenas.param_exprs,
                            dm.arenas.traits,
                            False,
                        )
    _mirror_param_trait_assumptions_tr(dm, eval_ctx, pds)
    var fail_res: Optional[Tuple[DeclId, String]] = None
    var fi = 0
    while fi < len(fds) and not fail_res:
        var fd = fds[fi]
        fi += 1
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.is_erroneous:
            continue
        if not dm.arenas.decls.has_signature(
            fd
        ) and not dm.active_decls.contains(fd):
            try:
                _ = dm.resolve_decl_signature(diag, fd, fe.span)
            except:
                pass
        if not dm.arenas.decls.has_signature(fd):
            continue
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fd).type_id
        )
        if not ft.is_valid() or _is_builtin_trivially_copyable_kind_tr(dm, ft):
            continue
        if len(pds) > 0:
            var mhook0 = IndexToDeclHook(ImmSpan(pds), target_depth=0)
            ft = dm.arenas.types.resolve_canonical(
                run_ir_transform_type(
                    ft,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    mhook0,
                )
            )
            var mhook1 = IndexToDeclHook(ImmSpan(pds), target_depth=1)
            ft = dm.arenas.types.resolve_canonical(
                run_ir_transform_type(
                    ft,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    mhook1,
                )
            )
            if not ft.is_valid() or _is_builtin_trivially_copyable_kind_tr(
                dm, ft
            ):
                continue
        var work: List[TypeId] = [ft]
        var wi = 0
        while wi < len(work) and not fail_res:
            var wtid = work[wi]
            wi += 1
            if not wtid.is_valid() or _is_builtin_trivially_copyable_kind_tr(
                dm, wtid
            ):
                continue
            if len(work) < 64:
                if case .tuple_type(tsp) = dm.arenas.types.get(wtid).kind:
                    var tv = dm.arenas.types.type_slice_view(tsp)
                    for ti in range(len(tv)):
                        work.append(dm.arenas.types.resolve_canonical(tv[ti]))
                    continue
                elif case .some(tup_elems) = (
                    _try_unpack_std_tuple_field_elems_tr(dm, wtid)
                ):
                    for ti in range(len(tup_elems)):
                        work.append(tup_elems[ti])
                    continue
            var fq_m = check_trait_conformance_sema(
                dm,
                diag,
                eval_ctx,
                wtid,
                mov_tid,
                fe.span if fe.span.file.is_valid() else use_site,
                collect_details=False,
                enc_decl=target_decl,
            )
            var field_fails_move = fq_m.verdict == TriBool.no
            if not field_fails_move and fq_m.verdict != TriBool.yes:
                var wtk_m = dm.arenas.types.get(wtid).kind
                var mf_pd_chk = DeclId.INVALID
                var is_mparam_sym_field = False
                if case .param_decl_type(mf_pd) = wtk_m:
                    mf_pd_chk = mf_pd
                    is_mparam_sym_field = True
                elif case .param_index_type(mf_d, mf_i) = wtk_m:
                    is_mparam_sym_field = True
                    if mf_d == 0 and Int(mf_i) < len(pds):
                        mf_pd_chk = pds[Int(mf_i)]
                if is_mparam_sym_field:
                    var mf_pd_is_mlir_non_struct = False
                    if dm.arenas.decls.is_valid_id(
                        mf_pd_chk
                    ) and dm.arenas.decls.has_signature(mf_pd_chk):
                        var mf_pdt = _unwrap_meta_tid(
                            dm.arenas.types,
                            dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(mf_pd_chk).type_id
                            ),
                        )
                        if mf_pdt.is_valid() and Int(mf_pdt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if (
                                _is_builtin_trivially_copyable_kind_tr(
                                    dm, mf_pdt
                                )
                                and mf_pdt != dm.arenas.types.type_type()
                            ):
                                mf_pd_is_mlir_non_struct = True
                    if not mf_pd_is_mlir_non_struct:
                        field_fails_move = True
            if field_fails_move:
                var is_ic = False
                if ic_tid.is_valid():
                    var fq_ic = check_trait_conformance_sema(
                        dm,
                        diag,
                        eval_ctx,
                        wtid,
                        ic_tid,
                        fe.span if fe.span.file.is_valid() else use_site,
                        collect_details=False,
                        enc_decl=target_decl,
                    )
                    if fq_ic.verdict == TriBool.yes:
                        is_ic = True
                if not is_ic:
                    var fname = String(
                        dm.arenas.interner.resolve_ref(fe.name_sym)
                    )
                    var ftnm = _type_name_for_diag(
                        dm.arenas.types,
                        dm.arenas.decls,
                        dm.arenas.traits,
                        dm.arenas.interner,
                        wtid,
                    )
                    fail_res = (
                        fd,
                        String(
                            (
                                "cannot synthesize move constructor because"
                                " field '"
                            ),
                            fname,
                            (
                                "' has non-movable and non-implicitly-copyable"
                                " type '"
                            ),
                            ftnm,
                            "'",
                        ),
                    )
    eval_ctx.pop_assumption_scope(scope_guard)
    return fail_res^


def _extract_const_int_from_pe_tr(
    mut dm: DeclMaterializer, pe_in: ParamExprId
) -> Optional[Int64]:
    """Extracts a constant integer from `int_val` or 1-field std `Int`/`SIMD` `struct_val`.
    """
    var cur = pe_in
    var hops = 0
    while (
        hops < 6
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        hops += 1
        var nd = dm.arenas.param_exprs.nodes[Int(cur.raw)]
        match nd:
            case .value(.int_val(iv, _)):
                return iv
            case .value(.symbolic_param_expr(inn)):
                cur = inn
            case .upcast(inn, _) | .downcast(inn, _):
                cur = inn
            case .value(.struct_val(sv_tid, sv_fsp)):
                var fv = dm.arenas.param_exprs.args_view(sv_fsp)
                if len(fv) == 1:
                    var fv0 = fv[0]
                    var stc = dm.arenas.types.resolve_canonical(sv_tid)
                    var is_ok = False
                    if stc.is_valid() and Int(stc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(stc).kind:
                            case (
                                .mlir_int_type(_, _)
                                | .mlir_index_type()
                                | .simd_type(_, _)
                            ):
                                is_ok = True
                            case .struct_type(sd_r, _):
                                var sd = _unwrap_import_decl_safe(dm, sd_r)
                                var sk = dm.arenas.std_symbols.kind_of_decl(sd)
                                if (
                                    sk == StdSymbolKind.int_type
                                    or sk == StdSymbolKind.uint_type
                                    or sk == StdSymbolKind.simd
                                ):
                                    is_ok = True
                            case _:
                                pass
                    if is_ok:
                        cur = fv0
                        continue
                break
            case _:
                break
    return None


def _normalize_pl_get_key_tr(
    mut dm: DeclMaterializer, pe_in: ParamExprId, enc_decl: DeclId
) -> Tuple[DeclId, Optional[Int64], ParamExprId]:
    """Normalizes a `param_list_get(base, idx)` key across `param_decl_ref` /
    `param_index_ref` and `Int(0)` / `int_val(0)` / `SIMDLength(Int(0))` (`T4B-R2 #6a/6b`).
    """
    var cur = pe_in
    var hops = 0
    while (
        hops < 6
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        hops += 1
        var nd = dm.arenas.param_exprs.nodes[Int(cur.raw)]
        match nd:
            case .value(.symbolic_param_expr(inn)):
                cur = inn
            case .upcast(inn, _) | .downcast(inn, _):
                cur = inn
            case .value(.type_val(tv)) | .value(
                .singleton_val(tv)
            ) | .type_param(tv, _):
                var tc = dm.arenas.types.resolve_canonical(tv)
                if tc.is_valid() and Int(tc.raw) < Int(dm.arenas.types.count()):
                    if case .type_projection(_, _, inner_pe) = (
                        dm.arenas.types.get(tc).kind
                    ):
                        if inner_pe.is_valid():
                            cur = inner_pe
                            continue
                break
            case _:
                break
    if not cur.is_valid() or Int(cur.raw) >= len(dm.arenas.param_exprs.nodes):
        return (DeclId.INVALID, None, ParamExprId.INVALID)
    if case .param_list_get(b_pe, i_pe, _) = dm.arenas.param_exprs.nodes[
        Int(cur.raw)
    ]:
        var bcur = b_pe
        var i_pe_c = i_pe
        var bhops = 0
        while (
            bhops < 8
            and bcur.is_valid()
            and Int(bcur.raw) < len(dm.arenas.param_exprs.nodes)
        ):
            bhops += 1
            var bn = dm.arenas.param_exprs.nodes[Int(bcur.raw)]
            if case .struct_extract_named(inn, _, _) = bn:
                bcur = inn
            elif case .struct_extract(inn, _, _) = bn:
                bcur = inn
            elif case .upcast(inn, _) = bn:
                bcur = inn
            elif case .downcast(inn, _) = bn:
                bcur = inn
            elif case .unpacked(inn) = bn:
                bcur = inn
            elif case .value(.symbolic_param_expr(inn)) = bn:
                bcur = inn
            elif case .value(.struct_val(_, sv_fsp)) = bn:
                var fv = dm.arenas.param_exprs.args_view(sv_fsp)
                if len(fv) == 1:
                    bcur = fv[0]
                else:
                    break
            elif case .value(.param_list_val(_, pl_fsp)) = bn:
                var pv_pl = dm.arenas.param_exprs.args_view(pl_fsp)
                if len(pv_pl) == 1:
                    bcur = pv_pl[0]
                else:
                    break
            elif case .param_list_concat(pl_csp, _) = bn:
                var cv_pl = dm.arenas.param_exprs.args_view(pl_csp)
                if len(cv_pl) == 1:
                    bcur = cv_pl[0]
                else:
                    break
            elif case .value(.type_val(tv_b)) = bn:
                var tcb = dm.arenas.types.resolve_canonical(tv_b)
                if tcb.is_valid() and Int(tcb.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_decl_type(pd_tvb) = dm.arenas.types.get(
                        tcb
                    ).kind:
                        var pd_tvb_c = pd_tvb
                        var tt_b = dm.arenas.types.type_type()
                        bcur = dm.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(pd_tvb_c, tt_b)
                        )
                        continue
                    elif case .struct_type(tl_sdb, tl_pspb) = (
                        dm.arenas.types.get(tcb).kind
                    ):
                        var tl_sdb_c = tl_sdb
                        var tl_pspb_c = tl_pspb
                        var tl_sdu = _unwrap_import_decl_safe(dm, tl_sdb_c)
                        if (
                            dm.arenas.std_symbols.is_kind(
                                tl_sdu, StdSymbolKind.type_list
                            )
                            and not tl_pspb_c.is_empty()
                        ):
                            var tlv_b = dm.arenas.types.param_slice_view(
                                tl_pspb_c
                            )
                            if len(tlv_b) >= 2:
                                bcur = tlv_b[1]
                                continue
                break
            else:
                break
        var base_d = DeclId.INVALID
        var base_pi = -1
        if bcur.is_valid() and Int(bcur.raw) < len(dm.arenas.param_exprs.nodes):
            match dm.arenas.param_exprs.nodes[Int(bcur.raw)]:
                case .param_decl_ref(pd_b, _):
                    base_d = _unwrap_import_decl_safe(dm, pd_b)
                case .param_index_ref(dep_b, idx_b, _):
                    if dep_b == 0:
                        base_pi = Int(idx_b)
                        if dm.arenas.decls.is_valid_id(
                            enc_decl
                        ) and dm.arenas.decls.has_signature(enc_decl):
                            var pds_e = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(
                                    enc_decl
                                ).param_decls
                            )
                            if Int(idx_b) < len(pds_e):
                                base_d = _unwrap_import_decl_safe(
                                    dm, pds_e[Int(idx_b)]
                                )
                case _:
                    pass
        if not base_d.is_valid() and base_pi >= 0:
            # Encode unresolved depth-0 param index as a synthetic sentinel negative offset
            # matched against assumption `param_decl_ref` parents below.
            pass
        var cidx = _extract_const_int_from_pe_tr(dm, i_pe_c)
        return (base_d, cidx, i_pe_c)
    return (DeclId.INVALID, None, ParamExprId.INVALID)


def _pl_get_matches_base_tr(
    mut dm: DeclMaterializer,
    target_d: DeclId,
    target_pe: ParamExprId,
    cand_d: DeclId,
    cand_pe: ParamExprId,
) -> Bool:
    if target_d.is_valid() and cand_d.is_valid():
        return target_d == cand_d
    if target_d.is_valid() or cand_d.is_valid():
        var known_d = target_d if target_d.is_valid() else cand_d
        var other_pe = cand_pe if target_d.is_valid() else target_pe
        if dm.arenas.decls.is_valid_id(known_d):
            var kpar = _unwrap_import_decl_safe(
                dm, dm.arenas.decls.get_entry(known_d).parent_decl
            )
            if dm.arenas.decls.is_valid_id(kpar):
                var alt_k = _normalize_pl_get_key_tr(dm, other_pe, kpar)
                if alt_k[0] == known_d:
                    return True
    return False


def _extract_pack_base_decl_tr(
    mut dm: DeclMaterializer, pe: ParamExprId, enc_decl: DeclId
) -> DeclId:
    """Peels wrappers (`symbolic_param_expr`, `upcast`/`downcast`, `TypeList[_, Ts]`,
    `struct_extract_named` e.g. `Self.Ts`) from a whole-pack `ParamExprId` to recover
    its canonical parameter `DeclId` (for `Ts.all_conforms_to[Trait]()`)."""
    var cur = pe
    var hops = 0
    while (
        hops < 6
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        hops += 1
        var nk = dm.arenas.param_exprs.nodes[Int(cur.raw)]
        match nk:
            case .value(.symbolic_param_expr(inner)) | .upcast(
                inner, _
            ) | .downcast(inner, _):
                cur = inner
                continue
            case .param_decl_ref(pd, _):
                return _unwrap_import_decl_safe(dm, pd)
            case .param_index_ref(dep, idx, _):
                if (
                    dep == 0
                    and dm.arenas.decls.is_valid_id(enc_decl)
                    and dm.arenas.decls.has_signature(enc_decl)
                ):
                    var pds = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(enc_decl).param_decls
                    )
                    if Int(idx) < len(pds):
                        return _unwrap_import_decl_safe(dm, pds[Int(idx)])
                return DeclId.INVALID
            case .struct_extract_named(se_in, se_msym, _):
                # e.g. `Self.Ts` on `Tuple` -> resolve member param `Ts` on enclosing struct
                var se_base_d = DeclId.INVALID
                if se_in.is_valid() and Int(se_in.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(se_in.raw)]:
                        case .value(.type_val(sbt)) | .type_param(
                            sbt, _
                        ) | .param_decl_ref(_, sbt) | .param_index_ref(
                            _, _, sbt
                        ):
                            var sbc = dm.arenas.types.resolve_canonical(sbt)
                            if sbc.is_valid() and Int(sbc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(sd_r, _) = (
                                    dm.arenas.types.get(sbc).kind
                                ):
                                    se_base_d = _unwrap_import_decl_safe(
                                        dm, sd_r
                                    )
                        case _:
                            pass
                if dm.arenas.decls.is_valid_id(
                    se_base_d
                ) and dm.arenas.decls.has_signature(se_base_d):
                    var spds = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(se_base_d).param_decls
                    )
                    for si in range(len(spds)):
                        if (
                            dm.arenas.decls.is_valid_id(spds[si])
                            and dm.arenas.decls.get_entry(spds[si]).name_sym
                            == se_msym
                        ):
                            return _unwrap_import_decl_safe(dm, spds[si])
                cur = se_in
                continue
            case .value(.type_val(tv)) | .type_param(tv, _):
                var tcb = dm.arenas.types.resolve_canonical(tv)
                if tcb.is_valid() and Int(tcb.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_decl_type(pd_tv) = dm.arenas.types.get(
                        tcb
                    ).kind:
                        return _unwrap_import_decl_safe(dm, pd_tv)
                    elif case .struct_type(tl_sd_r, tl_psp) = (
                        dm.arenas.types.get(tcb).kind
                    ):
                        var tl_psp_c = tl_psp
                        var tl_sdu = _unwrap_import_decl_safe(dm, tl_sd_r)
                        if (
                            dm.arenas.std_symbols.is_kind(
                                tl_sdu, StdSymbolKind.type_list
                            )
                            and not tl_psp_c.is_empty()
                        ):
                            var tlv = dm.arenas.types.param_slice_view(tl_psp_c)
                            if len(tlv) >= 2:
                                cur = tlv[1]
                                continue
                return DeclId.INVALID
            case _:
                return DeclId.INVALID
    return DeclId.INVALID


def _check_pl_get_trait_assumptions_tr(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    eval_ctx: EvalContext,
    pl_pe: ParamExprId,
    trait_ref: TraitRefId,
    enc_decl: DeclId,
    use_site: FileSpan,
) -> TriBool:
    """Checks `WhereAssumptionSet` for `where [not] conforms_to(Ts[0], TraitB)`
    and `where Ts.all_conforms_to[TraitB]()` normalized across `param_decl_ref`/
    `param_index_ref` and `Int(0)`/`int_val(0)`.
    """
    if not eval_ctx.assumptions.has_assumptions():
        return TriBool.unknown
    var target_k = _normalize_pl_get_key_tr(dm, pl_pe, enc_decl)
    if not target_k[0].is_valid() and not target_k[2].is_valid():
        return TriBool.unknown
    var matched_pos = List[ParamExprId]()
    for ent in eval_ctx.assumptions.trait_bounds.items():
        var kk = _normalize_pl_get_key_tr(dm, ent.key, enc_decl)
        if not kk[0].is_valid() and not kk[2].is_valid():
            # Whole-pack assumption (`where Ts.all_conforms_to[Movable]()`)
            var pack_d = _extract_pack_base_decl_tr(dm, ent.key, enc_decl)
            if pack_d.is_valid() and (
                (target_k[0].is_valid() and pack_d == target_k[0])
                or _pl_get_matches_base_tr(
                    dm, target_k[0], pl_pe, pack_d, ent.key
                )
            ):
                matched_pos.append(ent.key)
            continue
        if _pl_get_matches_base_tr(dm, target_k[0], pl_pe, kk[0], ent.key):
            var idx_match = False
            if target_k[1] and kk[1]:
                idx_match = target_k[1].value() == kk[1].value()
            elif not target_k[1] and not kk[1]:
                idx_match = kk[2] == target_k[2]
            if idx_match:
                matched_pos.append(ent.key)
    for mi in range(len(matched_pos)):
        var m_trs = eval_ctx.assumptions.effective_trait_bounds(
            matched_pos[mi], dm.arenas.traits
        )
        for m_tr in m_trs:
            if _trait_ref_implies_target(dm, diag, m_tr, trait_ref, use_site):
                return TriBool.yes
    for nent in eval_ctx.assumptions.negated_trait_bounds.items():
        var nk = _normalize_pl_get_key_tr(dm, nent.key, enc_decl)
        if _pl_get_matches_base_tr(dm, target_k[0], pl_pe, nk[0], nent.key):
            var idx_match_n = False
            if target_k[1] and nk[1]:
                idx_match_n = target_k[1].value() == nk[1].value()
            elif not target_k[1] and not nk[1]:
                idx_match_n = nk[2] == target_k[2]
            if idx_match_n:
                var nlist = nent.value.copy()
                for ni in range(len(nlist)):
                    if _trait_ref_implies_target(
                        dm, diag, trait_ref, nlist[ni], use_site
                    ):
                        return TriBool.no
    return TriBool.unknown


def _is_builtin_trivially_copyable_kind_tr(
    dm: DeclMaterializer, tid: TypeId
) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return True
    if dm.arenas.types.is_error_type(tid):
        return True
    match dm.arenas.types.get(tid).kind:
        case (
            .mlir_int_type(_, _)
            | .mlir_index_type()
            | .mlir_opaque_type(_)
            | .mlir_deferred_type(_)
            | .simd_type(_, _)
            | .pop_array_type(_, _)
            | .pointer_type(_, _, _)
            | .ref_type(_, _, _)
            | .origin_type(_)
            | .origin_set_type()
            | .dtype_type()
            | .none_type()
            | .never_type()
            | .fn_type(_, _, _, _)
            | .fn_literal(_, _)
            | .pop_int_literal_type()
            | .pop_float_literal_type()
            | .string_type()
            | .meta_type(_)
            | .type_type()
            | .param_list_type(_)
            | .non_struct_type()
        ):
            return True
        case _:
            return False


def check_synthesized_copy_fields_conform(
    target_decl: DeclId,
    req_trait_name: StaticString,
    conformance_cond: ConstraintId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    use_site: FileSpan,
) -> Optional[Tuple[DeclId, String]]:
    """Verifies every concrete/unconstrained field of `target_decl` conforms to
    `Copyable` or `ImplicitlyCopyable` before synthesizing a copy constructor
    (`T4B-GAP-2`). Respects explicit copy constructors and conditional `where`
    conformance assumptions."""
    if not dm.arenas.decls.is_valid_id(target_decl):
        return None
    var ent = dm.arenas.decls.get_entry(target_decl).copy()
    if (
        ent.is_erroneous
        or ent.source_kind != DeclOriginSource.mojo_source
        or ent.kind != DeclKind.struct_decl
    ):
        return None
    if not dm.arenas.decls.has_signature(target_decl):
        return None
    var req_k = StdSymbols.classify_name(req_trait_name)[0]
    if req_k != StdSymbolKind.defaultable:
        var copy_cls = _classify_explicit_copy_ctor_tr(dm, diag, target_decl)
        if copy_cls[0]:
            return None
        if copy_cls[1].is_valid():
            if copy_cls[2]:
                return (
                    copy_cls[1],
                    String(
                        "copy constructor must not declare 'raises'; remove the"
                        " 'raises' keyword"
                    ),
                )
            var tnm_b = String(dm.arenas.interner.resolve_ref(ent.name_sym))
            return (
                copy_cls[1],
                String(
                    "'",
                    tnm_b,
                    "' does not implement all requirements for '",
                    req_trait_name,
                    "'",
                ),
            )
    var sig = dm.arenas.decls.get_signature(target_decl).copy()
    var scope = sig.members_scope if sig.members_scope.is_valid() else ent.scope
    var req_tref_opt = _lookup_stdlib_trait_ref(
        dm, diag, scope, req_trait_name, use_site
    )
    if not req_tref_opt:
        return None
    var req_trait_tid = dm.arenas.types.intern(
        TypeKind.trait_type(req_tref_opt.value())
    )
    if not dm.arenas.decls.has_body(
        target_decl
    ) and not dm.active_decls.contains(target_decl):
        try:
            _ = dm.materialize_decl_body(diag, target_decl, use_site)
        except:
            pass
    if not dm.arenas.decls.has_body(target_decl):
        return None
    var pds_v = dm.arenas.decls.decl_ids_view(sig.param_decls)
    var pds = List[DeclId](capacity=len(pds_v))
    for pi in range(len(pds_v)):
        pds.append(pds_v[pi])
    var chv = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(target_decl).child_decls
    )
    var fds = List[DeclId]()
    for ci in range(len(chv)):
        if (
            dm.arenas.decls.is_valid_id(chv[ci])
            and dm.arenas.decls.get_entry(chv[ci]).kind == DeclKind.field_decl
        ):
            fds.append(chv[ci])
    if len(fds) == 0:
        return None
    var scope_guard = eval_ctx.push_assumption_scope()
    if conformance_cond.is_valid() and dm.arenas.constraints.is_valid_id(
        conformance_cond
    ):
        var cond_prop = dm.arenas.constraints.get(conformance_cond).proposition
        eval_ctx.assumptions.push_cond_assumptions(
            cond_prop,
            dm.arenas.param_exprs,
            dm.arenas.traits,
            False,
        )
        if len(pds) > 0:
            var c_hook0 = IndexToDeclHook(ImmSpan(pds), target_depth=0)
            var cond_prop_d = run_ir_transform_pe(
                cond_prop,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.constraints,
                c_hook0,
            )
            if cond_prop_d.is_valid() and cond_prop_d != cond_prop:
                eval_ctx.assumptions.push_cond_assumptions(
                    cond_prop_d,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    False,
                )
    if not sig.where_constraints.is_empty():
        var wcv = dm.arenas.decls.constraints_view(sig.where_constraints)
        var wcs = List[ConstraintId](capacity=len(wcv))
        for wi in range(len(wcv)):
            wcs.append(wcv[wi])
        for wi in range(len(wcs)):
            if dm.arenas.constraints.is_valid_id(wcs[wi]):
                var wp = dm.arenas.constraints.get(wcs[wi]).proposition
                eval_ctx.assumptions.push_cond_assumptions(
                    wp,
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    False,
                )
                if len(pds) > 0:
                    var w_hook0 = IndexToDeclHook(ImmSpan(pds), target_depth=0)
                    var wp_d = run_ir_transform_pe(
                        wp,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        dm.arenas.constraints,
                        w_hook0,
                    )
                    if wp_d.is_valid() and wp_d != wp:
                        eval_ctx.assumptions.push_cond_assumptions(
                            wp_d,
                            dm.arenas.param_exprs,
                            dm.arenas.traits,
                            False,
                        )
    _mirror_param_trait_assumptions_tr(dm, eval_ctx, pds)
    var is_imp_copy = req_k == StdSymbolKind.implicitly_copyable
    var fail_res: Optional[Tuple[DeclId, String]] = None
    var fi = 0
    while fi < len(fds) and not fail_res:
        var fd = fds[fi]
        fi += 1
        var fe = dm.arenas.decls.get_entry(fd).copy()
        if fe.is_erroneous:
            continue
        if not dm.arenas.decls.has_signature(
            fd
        ) and not dm.active_decls.contains(fd):
            try:
                _ = dm.resolve_decl_signature(diag, fd, fe.span)
            except:
                pass
        if not dm.arenas.decls.has_signature(fd):
            continue
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fd).type_id
        )
        if not ft.is_valid() or _is_builtin_trivially_copyable_kind_tr(dm, ft):
            continue
        if len(pds) > 0:
            var hook0 = IndexToDeclHook(ImmSpan(pds), target_depth=0)
            ft = dm.arenas.types.resolve_canonical(
                run_ir_transform_type(
                    ft,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    hook0,
                )
            )
            var hook1 = IndexToDeclHook(ImmSpan(pds), target_depth=1)
            ft = dm.arenas.types.resolve_canonical(
                run_ir_transform_type(
                    ft,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.constraints,
                    hook1,
                )
            )
            if not ft.is_valid() or _is_builtin_trivially_copyable_kind_tr(
                dm, ft
            ):
                continue
        var work: List[TypeId] = [ft]
        var wi = 0
        while wi < len(work) and not fail_res:
            var wtid = work[wi]
            wi += 1
            if not wtid.is_valid() or _is_builtin_trivially_copyable_kind_tr(
                dm, wtid
            ):
                continue
            # T4B-R3 #3a: recursively unpack nested tuples (`Tuple[Self.T, Tuple[Int, Self.U]]`)
            if len(work) < 64:
                if case .tuple_type(tsp) = dm.arenas.types.get(wtid).kind:
                    var tv = dm.arenas.types.type_slice_view(tsp)
                    for ti in range(len(tv)):
                        work.append(dm.arenas.types.resolve_canonical(tv[ti]))
                    continue
                elif case .some(tup_elems) = (
                    _try_unpack_std_tuple_field_elems_tr(dm, wtid)
                ):
                    for ti in range(len(tup_elems)):
                        work.append(tup_elems[ti])
                    continue
            var fq = check_trait_conformance_sema(
                dm,
                diag,
                eval_ctx,
                wtid,
                req_trait_tid,
                fe.span if fe.span.file.is_valid() else use_site,
                collect_details=False,
                enc_decl=target_decl,
            )
            var field_fails_copy = fq.verdict == TriBool.no
            if not field_fails_copy and fq.verdict != TriBool.yes:
                var wtk = dm.arenas.types.get(wtid).kind
                var f_pd_chk = DeclId.INVALID
                var is_param_sym_field = False
                if case .param_decl_type(f_pd) = wtk:
                    f_pd_chk = f_pd
                    is_param_sym_field = True
                elif case .param_index_type(f_d, f_i) = wtk:
                    is_param_sym_field = True
                    if f_d == 0 and Int(f_i) < len(pds):
                        f_pd_chk = pds[Int(f_i)]
                if is_param_sym_field:
                    var f_pd_is_mlir_non_struct = False
                    if dm.arenas.decls.is_valid_id(
                        f_pd_chk
                    ) and dm.arenas.decls.has_signature(f_pd_chk):
                        var f_pdt = _unwrap_meta_tid(
                            dm.arenas.types,
                            dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(f_pd_chk).type_id
                            ),
                        )
                        if f_pdt.is_valid() and Int(f_pdt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if (
                                _is_builtin_trivially_copyable_kind_tr(
                                    dm, f_pdt
                                )
                                and f_pdt != dm.arenas.types.type_type()
                            ):
                                f_pd_is_mlir_non_struct = True
                    if not f_pd_is_mlir_non_struct:
                        field_fails_copy = True
                elif fq.verdict == TriBool.unknown:
                    if _struct_cond_copy_fails_on_unproven_param_tr(
                        dm,
                        diag,
                        eval_ctx,
                        wtid,
                        req_trait_tid,
                        target_decl,
                        fe.span if fe.span.file.is_valid() else use_site,
                    ):
                        field_fails_copy = True
            if field_fails_copy:
                var fname = String(dm.arenas.interner.resolve_ref(fe.name_sym))
                var ftnm = _type_name_for_diag(
                    dm.arenas.types,
                    dm.arenas.decls,
                    dm.arenas.traits,
                    dm.arenas.interner,
                    wtid,
                )
                var ctor_lbl = "implicit copy" if is_imp_copy else "copy"
                var req_lbl = (
                    "non-implicitly-copyable" if is_imp_copy else "non-copyable"
                )
                fail_res = (
                    fd,
                    String(
                        "cannot synthesize ",
                        ctor_lbl,
                        " constructor because field '",
                        fname,
                        "' has ",
                        req_lbl,
                        " type '",
                        ftnm,
                        "'",
                    ),
                )
    eval_ctx.pop_assumption_scope(scope_guard)
    return fail_res


def _is_origin_req_type_for_coverage(
    mut dm: DeclMaterializer, tid_in: TypeId
) -> Bool:
    if not tid_in.is_valid() or Int(tid_in.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = tid_in
    for _ in range(8):
        ct = _unwrap_meta_tid(dm.arenas.types, ct)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            return False
        if case .generator_type(_, gb, _) = dm.arenas.types.get(ct).kind:
            ct = gb
        else:
            break
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .origin_type(_):
            return True
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl_safe(dm, sd_raw)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            return (
                sk == StdSymbolKind.origin
                or sk == StdSymbolKind.mut_origin
                or sk == StdSymbolKind.imm_origin
            )
        case _:
            pass
    return False


def _extract_assoc_origin_for_coverage(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    impl_alias: DeclId,
    use_site: FileSpan,
) -> Optional[OriginId]:
    """Extracts the `OriginId` bound to an associated `Origin` member on a
    conforming type (`exclusivity-trait-abstraction.md` §Relating witness-rooted
    origins to nested-origin collections).
    """
    if not dm.arenas.decls.is_valid_id(impl_alias):
        return None
    var ent = dm.arenas.decls.get_entry(impl_alias).copy()
    if ent.kind == DeclKind.param_decl:
        var m = OriginMutability.mut()
        if dm.arenas.decls.has_signature(impl_alias):
            var pt = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(impl_alias).type_id
            )
            if pt.is_valid() and Int(pt.raw) < Int(dm.arenas.types.count()):
                if case .origin_type(om) = dm.arenas.types.get(pt).kind:
                    m = om
        return dm.arenas.origins.intern_param_decl_ref(impl_alias, m)
    if dm.arenas.decls.has_body(impl_alias):
        if case .some(cv) = dm.arenas.decls.get_body(impl_alias).comptime_value:
            if case .some(ov) = extract_origin_from_pvalue(
                dm.arenas, dm.pg, dm.import_resolved_target, cv
            ):
                return ov
    if case .some(aref) = dm.decl_ast_ref.find(impl_alias):
        if dm.files.has_file(aref[0]):
            var ai = dm.files.entries[Int(aref[0].raw)].ast_idx
            if ai != 0xFFFF_FFFF and Int(ai) < len(dm.files.asts):
                if case .comptime_decl(cd_idx) = (
                    dm.files.asts[Int(ai)].get_stmt(aref[1]).kind
                ):
                    var init_e = (
                        dm.files.asts[Int(ai)]
                        .get_comptime_decl(cd_idx)
                        .init_expr
                    )
                    if init_e.is_valid():
                        return dm._lower_ast_to_origin_id(
                            diag,
                            aref[0],
                            ai,
                            init_e,
                            ent.scope,
                            use_site,
                            emit_invalid_diag=False,
                        )
    return None


def _check_strict_assoc_origin_coverage(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    target_decl: DeclId,
    target_type: TypeId,
    trait_member: DeclId,
    impl_alias: DeclId,
    m_name: String,
    use_site: FileSpan,
) -> Optional[String]:
    """Under `--strict-generic-exclusivity`, verifies that a trait's associated
    `Origin` member (`comptime pointee_origin: MutOrigin`) is covered by the
    conforming type's nested origins (`exclusivity-trait-abstraction.md:805-822`).
    """
    if not dm.strict_generic_exclusivity:
        return None
    if not dm.arenas.decls.is_valid_id(
        trait_member
    ) or not dm.arenas.decls.has_signature(trait_member):
        return None
    var tr_tid = dm.arenas.decls.get_signature(trait_member).type_id
    if not _is_origin_req_type_for_coverage(dm, tr_tid):
        return None
    var impl_oid_opt = _extract_assoc_origin_for_coverage(
        dm, diag, impl_alias, use_site
    )
    if not impl_oid_opt:
        return None
    var impl_oid = impl_oid_opt.value()
    if not impl_oid.is_valid() or Int(impl_oid.raw) >= Int(
        dm.arenas.origins.count()
    ):
        return None
    var impl_st = dm.arenas.origins.strip_mut_cast(impl_oid)
    var impl_mut = dm.arenas.origins.mutability_of(impl_oid)
    # Untracked/static immutable origins do not introduce mutable capabilities
    match dm.arenas.origins.get(impl_st):
        case .untracked_origin(_):
            return None
        case .static_origin(_) | .comptime_origin(_):
            if impl_mut == OriginMutability.imm():
                return None
        case _:
            pass

    # Collect nested origins declared/carried by `target_decl` & `target_type`
    var nested_oids = List[OriginId]()
    if dm.arenas.decls.is_valid_id(
        target_decl
    ) and dm.arenas.decls.has_signature(target_decl):
        var tsig = dm.arenas.decls.get_signature(target_decl).copy()
        var pds = dm.arenas.decls.decl_ids_view(tsig.param_decls)
        var pd_list = List[DeclId](capacity=len(pds))
        for i in range(len(pds)):
            pd_list.append(pds[i])
        for i in range(len(pd_list)):
            var pd = pd_list[i]
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                var pd_tid = dm.arenas.decls.get_signature(pd).type_id
                if _is_origin_req_type_for_coverage(dm, pd_tid):
                    var om = OriginMutability.mut()
                    var pc = dm.arenas.types.resolve_canonical(pd_tid)
                    if pc.is_valid() and Int(pc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .origin_type(m_o) = dm.arenas.types.get(
                            pc
                        ).kind:
                            om = m_o
                        elif case .struct_type(osd_r, _) = dm.arenas.types.get(
                            pc
                        ).kind:
                            var osd = _unwrap_import_decl_safe(dm, osd_r)
                            if dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                osd,
                                dm.arenas.decls,
                                dm.arenas.interner,
                                StdSymbolKind.imm_origin,
                            ):
                                om = OriginMutability.imm()
                    nested_oids.append(
                        dm.arenas.origins.intern_param_decl_ref(pd, om)
                    )
    var tt_c = dm.arenas.types.resolve_canonical(target_type)
    if tt_c.is_valid() and Int(tt_c.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(_, pspan) = dm.arenas.types.get(tt_c).kind:
            var pv = dm.arenas.types.param_slice_view(pspan)
            for i in range(len(pv)):
                var pe = pv[i]
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.origin_val(ov)) = (
                        dm.arenas.param_exprs.nodes[Int(pe.raw)]
                    ):
                        nested_oids.append(ov)

    for ni in range(len(nested_oids)):
        var noid = nested_oids[ni]
        if dm.arenas.origins.covers_readonly(noid, impl_oid):
            var nmut = dm.arenas.origins.mutability_of(noid)
            if (
                impl_mut != OriginMutability.mut()
                or nmut != OriginMutability.imm()
            ):
                return None

    var tname = String(
        dm.arenas.interner.resolve_ref(
            dm.arenas.decls.get_entry(target_decl).name_sym
        )
    )
    return Optional[String](
        String(
            "associated origin '",
            m_name,
            "' is not covered by nested origins of '",
            tname,
            "'",
        )
    )


# ==============================================================================
# 7. Sound Caching, `check_trait_conformance_sema`, Existentials & Metatype Bounds
# ==============================================================================


def _type_depends_on_eval_frames_tr(
    dm: DeclMaterializer, eval_ctx: EvalContext, root_tid: TypeId
) -> Bool:
    """Returns True conservatively if `root_tid` contains any `param_decl` bound
    in `eval_ctx.frames`, any unresolved `param_index`, or exceeds a tiny node
    walk budget; returns False when `root_tid` is provably independent of
    `eval_ctx.frames` and therefore safe for `ConformanceArena.cache`."""
    if len(eval_ctx.frames) == 0:
        return False
    var t_work = List[TypeId](capacity=16)
    var pe_work = List[ParamExprId](capacity=16)
    var seen_t = Set[UInt32]()
    var seen_pe = Set[UInt32]()
    t_work.append(root_tid)
    var visits = 0
    comptime MAX_VISITS = 2048
    while len(t_work) > 0 or len(pe_work) > 0:
        visits += 1
        if visits > MAX_VISITS:
            return True
        if len(t_work) > 0:
            var t = t_work.pop()
            if not t.is_valid() or Int(t.raw) >= Int(dm.arenas.types.count()):
                continue
            var tc = dm.arenas.types.resolve_canonical(t)
            if (
                not tc.is_valid()
                or Int(tc.raw) >= Int(dm.arenas.types.count())
                or tc.raw in seen_t
            ):
                continue
            seen_t.add(tc.raw)
            match dm.arenas.types.get(tc).kind:
                case .param_index_type(_, _):
                    return True
                case .param_decl_type(pd):
                    if eval_ctx.lookup_decl(pd):
                        return True
                case .struct_type(_, psp) | .fn_literal(_, psp):
                    var pv = dm.arenas.types.param_slice_view(psp)
                    for i in range(len(pv)):
                        pe_work.append(pv[i])
                case .simd_type(dt, sz):
                    pe_work.append(dt)
                    pe_work.append(sz)
                case .meta_type(inn) | .param_list_type(inn) | .some_trait(inn):
                    t_work.append(inn)
                case .ref_type(inn, _, _) | .pointer_type(inn, _, _):
                    t_work.append(inn)
                case .tuple_type(esp):
                    var tv = dm.arenas.types.type_slice_view(esp)
                    for i in range(len(tv)):
                        t_work.append(tv[i])
                case .pop_union_type(upe) | .untagged_union_type(
                    upe
                ) | .variant_type(upe):
                    pe_work.append(upe)
                case .pop_array_type(sz, et):
                    pe_work.append(sz)
                    t_work.append(et)
                case .type_projection(bt, md, app):
                    t_work.append(bt)
                    if eval_ctx.lookup_decl(md):
                        return True
                    if app.is_valid():
                        pe_work.append(app)
                case .trait_type(tr):
                    if tr.is_valid() and Int(tr.raw) < Int(
                        dm.arenas.traits.count()
                    ):
                        var tpv = dm.arenas.types.param_slice_view(
                            dm.arenas.traits.get(tr).params
                        )
                        for i in range(len(tpv)):
                            pe_work.append(tpv[i])
                case .trait_intersection(tsp):
                    var trv = dm.arenas.types.trait_ref_slice_view(tsp)
                    for ti in range(len(trv)):
                        var tr = trv[ti]
                        if tr.is_valid() and Int(tr.raw) < Int(
                            dm.arenas.traits.count()
                        ):
                            var tpv = dm.arenas.types.param_slice_view(
                                dm.arenas.traits.get(tr).params
                            )
                            for i in range(len(tpv)):
                                pe_work.append(tpv[i])
                case .fn_type(_, _, rt, _):
                    t_work.append(rt)
                case .generator_type(_, gb, _):
                    t_work.append(gb)
                case _:
                    pass
        else:
            var pe = pe_work.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or pe.raw in seen_pe
            ):
                continue
            seen_pe.add(pe.raw)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case .param_index_ref(_, _, _):
                    return True
                case .param_decl_ref(pd, _):
                    if eval_ctx.lookup_decl(pd):
                        return True
                case .value(.type_val(tv)) | .value(
                    .singleton_val(tv)
                ) | .type_param(tv, _):
                    t_work.append(tv)
                case .value(.symbolic_param_expr(sp)) | .quote_node(
                    sp
                ) | .unpacked(sp) | .param_list_size(sp):
                    pe_work.append(sp)
                case .value(.param_list_val(_, sp)) | .value(
                    .struct_val(_, sp)
                ) | .value(.generator_val(_, sp)):
                    var av = dm.arenas.param_exprs.args_view(sp)
                    for i in range(len(av)):
                        pe_work.append(av[i])
                case .param_op(_, sp, _) | .param_identical(
                    sp
                ) | .param_list_concat(sp, _):
                    var av = dm.arenas.param_exprs.args_view(sp)
                    for i in range(len(av)):
                        pe_work.append(av[i])
                case .struct_extract(b, _, _) | .struct_extract_named(b, _, _):
                    pe_work.append(b)
                case .apply(f, sp, _):
                    pe_work.append(f)
                    var av = dm.arenas.param_exprs.args_view(sp)
                    for i in range(len(av)):
                        pe_work.append(av[i])
                case .param_list_get(l, idx, _):
                    pe_work.append(l)
                    pe_work.append(idx)
                case .type_conforms_to_trait(te, _) | .upcast(
                    te, _
                ) | .downcast(te, _):
                    pe_work.append(te)
                case _:
                    pass
    return False


def should_use_conformance_cache(
    has_caller_assumptions: Bool,
    target_is_erroneous: Bool,
    saw_erroneous_extension: Bool,
    verdict: TriBool,
) -> Bool:
    """ConformanceArena.cache safety gate (06 §6.1)."""
    if has_caller_assumptions:
        return False
    if target_is_erroneous or saw_erroneous_extension:
        return False
    if verdict == TriBool.unknown:
        return False
    return True


def check_trait_conformance_sema(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    target_tid: TypeId,
    trait_tid: TypeId,
    use_site: FileSpan = FileSpan.INVALID,
    collect_details: Bool = False,
    enc_decl: DeclId = DeclId.INVALID,
    alias_depth: Int = 0,
) -> ConformanceQueryResult:
    """Sema-level trait conformance query supporting `&` intersections, `MOCO-4308`/`4355` assumptions,
    `__MLIRType`, `MOCO-522` orphan rules, negated `not Trait`, custom `else` constraints, and safe caching.
    """
    var c_trait = _unwrap_meta_tid(dm.arenas.types, trait_tid)
    if not c_trait.is_valid() or Int(c_trait.raw) >= Int(
        dm.arenas.types.count()
    ):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    match dm.arenas.types.get(c_trait).kind:
        case .trait_type(tref):
            var tref_c = tref
            if (
                alias_depth < 16
                and tref_c.is_valid()
                and Int(tref_c.raw) < Int(dm.arenas.traits.count())
            ):
                var tr_d = _unwrap_import_decl_safe(
                    dm, dm.arenas.traits.get(tref_c).decl
                )
                if (
                    dm.arenas.decls.is_valid_id(tr_d)
                    and dm.arenas.decls.get_entry(tr_d).kind
                    == DeclKind.alias_decl
                    and not dm.arenas.decls.get_entry(tr_d).is_erroneous
                ):
                    if not dm.arenas.decls.has_body(
                        tr_d
                    ) and not dm.active_decls.contains(tr_d):
                        try:
                            _ = dm.materialize_decl_body(diag, tr_d, use_site)
                        except:
                            pass
                    if dm.arenas.decls.has_body(tr_d):
                        if case .some(cv_tr) = dm.arenas.decls.get_body(
                            tr_d
                        ).comptime_value:
                            match cv_tr:
                                case .type_val(tv_tr) | .singleton_val(tv_tr):
                                    var exp_tr = _unwrap_meta_tid(
                                        dm.arenas.types, tv_tr
                                    )
                                    if exp_tr.is_valid() and exp_tr != c_trait:
                                        return check_trait_conformance_sema(
                                            dm,
                                            diag,
                                            eval_ctx,
                                            target_tid,
                                            exp_tr,
                                            use_site,
                                            collect_details,
                                            enc_decl,
                                            alias_depth + 1,
                                        )
                                case _:
                                    pass
            return _check_single_trait_conformance_sema(
                dm,
                diag,
                eval_ctx,
                target_tid,
                tref_c,
                use_site,
                collect_details,
                enc_decl,
            )
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            var tlist = List[TraitRefId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            var acc = TriBool.yes
            var failed_cids = List[ConstraintId]()
            for i in range(len(tlist)):
                var sub: ConformanceQueryResult
                var is_alias_member = False
                if (
                    alias_depth < 16
                    and tlist[i].is_valid()
                    and Int(tlist[i].raw) < Int(dm.arenas.traits.count())
                ):
                    var m_tr_d = _unwrap_import_decl_safe(
                        dm, dm.arenas.traits.get(tlist[i]).decl
                    )
                    if (
                        dm.arenas.decls.is_valid_id(m_tr_d)
                        and dm.arenas.decls.get_entry(m_tr_d).kind
                        == DeclKind.alias_decl
                        and not dm.arenas.decls.get_entry(m_tr_d).is_erroneous
                    ):
                        is_alias_member = True
                if is_alias_member:
                    var m_tid = dm.arenas.types.intern(
                        TypeKind.trait_type(tlist[i])
                    )
                    sub = check_trait_conformance_sema(
                        dm,
                        diag,
                        eval_ctx,
                        target_tid,
                        m_tid,
                        use_site,
                        collect_details,
                        enc_decl,
                        alias_depth + 1,
                    )
                else:
                    sub = _check_single_trait_conformance_sema(
                        dm,
                        diag,
                        eval_ctx,
                        target_tid,
                        tlist[i],
                        use_site,
                        collect_details,
                        enc_decl,
                    )
                acc = acc.logical_and(sub.verdict)
                if collect_details and not sub.failing_constraints.is_empty():
                    var fc_v = sub.failing_constraints.view(
                        ImmSpan(dm.arenas.conformances.constraint_pool)
                    )
                    for fi in range(len(fc_v)):
                        failed_cids.append(fc_v[fi])
                if acc == TriBool.no and not collect_details:
                    return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
            var fspan = (
                dm.arenas.conformances.push_constraints(
                    ImmSpan(failed_cids)
                ) if len(failed_cids)
                > 0 else SliceSpan.EMPTY
            )
            return ConformanceQueryResult(acc, fspan)
        case _:
            return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)


def _type_implies_target_rec(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    target_tr: TraitRefId,
    td: DeclId,
    use_site: FileSpan,
    mut visited_trs: Set[TraitRefId],
    mut visited_decls: Set[DeclId],
) -> Bool:
    var c_tid = _unwrap_meta_tid(dm.arenas.types, tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(c_tid).kind:
        case .trait_type(tr2):
            var tr2_c = tr2
            return _trait_ref_implies_target_rec(
                dm,
                diag,
                tr2_c,
                target_tr,
                td,
                use_site,
                visited_trs,
                visited_decls,
            )
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            var tlist = List[TraitRefId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            for i in range(len(tlist)):
                if _trait_ref_implies_target_rec(
                    dm,
                    diag,
                    tlist[i],
                    target_tr,
                    td,
                    use_site,
                    visited_trs,
                    visited_decls,
                ):
                    return True
            return False
        case .some_trait(inner_t):
            var inner_t_c = inner_t
            return _type_implies_target_rec(
                dm,
                diag,
                inner_t_c,
                target_tr,
                td,
                use_site,
                visited_trs,
                visited_decls,
            )
        case _:
            return False


def _trait_ref_implies_target_rec(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cur_tr: TraitRefId,
    target_tr: TraitRefId,
    td: DeclId,
    use_site: FileSpan,
    mut visited_trs: Set[TraitRefId],
    mut visited_decls: Set[DeclId],
) -> Bool:
    if not cur_tr.is_valid() or Int(cur_tr.raw) >= Int(
        dm.arenas.traits.count()
    ):
        return False
    if cur_tr == target_tr:
        return True
    if cur_tr in visited_trs:
        return False
    visited_trs.add(cur_tr)
    var sd = _unwrap_import_decl_safe(dm, dm.arenas.traits.get(cur_tr).decl)
    if (
        dm.arenas.decls.is_valid_id(sd)
        and dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl
        and not dm.active_decls.contains(sd)
    ):
        try:
            _ = dm.resolve_decl_signature(diag, sd, use_site)
        except:
            pass
        sd = _unwrap_import_decl_safe(dm, sd)
    if sd.is_valid() and td.is_valid() and sd == td:
        return True
    var imm_snap = dm.arenas.traits.snapshot_immediate_parents(cur_tr)
    for ii in range(len(imm_snap)):
        if _trait_ref_implies_target_rec(
            dm,
            diag,
            imm_snap[ii],
            target_tr,
            td,
            use_site,
            visited_trs,
            visited_decls,
        ):
            return True
    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(cur_tr)
    for ai in range(len(ancs)):
        if _trait_ref_implies_target_rec(
            dm,
            diag,
            ancs[ai],
            target_tr,
            td,
            use_site,
            visited_trs,
            visited_decls,
        ):
            return True
    if dm.arenas.decls.is_valid_id(sd) and sd not in visited_decls:
        visited_decls.add(sd)
        if not dm.arenas.decls.has_signature(
            sd
        ) and not dm.active_decls.contains(sd):
            try:
                _ = dm.resolve_decl_signature(diag, sd, use_site)
            except:
                pass
        if dm.arenas.decls.has_signature(sd):
            var ssig = dm.arenas.decls.get_signature(sd).copy()
            if ssig.type_id.is_valid():
                if _type_implies_target_rec(
                    dm,
                    diag,
                    ssig.type_id,
                    target_tr,
                    td,
                    use_site,
                    visited_trs,
                    visited_decls,
                ):
                    return True
            var cs_v = dm.arenas.decls.conformance_specs_view(ssig.conformances)
            var cs_trs = List[TraitRefId](capacity=len(cs_v))
            for ci in range(len(cs_v)):
                if (
                    not cs_v[ci].is_negated
                    and not cs_v[ci].condition.is_valid()
                ):
                    cs_trs.append(cs_v[ci].trait_ref)
            for ci in range(len(cs_trs)):
                if _trait_ref_implies_target_rec(
                    dm,
                    diag,
                    cs_trs[ci],
                    target_tr,
                    td,
                    use_site,
                    visited_trs,
                    visited_decls,
                ):
                    return True
        var s_ent = dm.arenas.decls.get_entry(sd).copy()
        if s_ent.kind == DeclKind.alias_decl and not s_ent.is_erroneous:
            if not dm.arenas.decls.has_body(
                sd
            ) and not dm.active_decls.contains(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, use_site)
                except:
                    pass
            if dm.arenas.decls.has_body(sd):
                if case .some(cv) = dm.arenas.decls.get_body(sd).comptime_value:
                    match cv:
                        case .type_val(tv) | .singleton_val(tv):
                            if _type_implies_target_rec(
                                dm,
                                diag,
                                tv,
                                target_tr,
                                td,
                                use_site,
                                visited_trs,
                                visited_decls,
                            ):
                                return True
                        case _:
                            pass
            if s_ent.source_kind == DeclOriginSource.mojo_source:
                if case .some(aref_a) = dm.decl_ast_ref.find(sd):
                    var afid = aref_a[0]
                    var asid = aref_a[1]
                    if Int(afid.raw) < len(dm.files.entries):
                        var a_ai = dm.files.entries[Int(afid.raw)].ast_idx
                        if a_ai != 0xFFFF_FFFF and Int(a_ai) < len(
                            dm.files.asts
                        ):
                            if case .comptime_decl(cd_i) = (
                                dm.files.asts[Int(a_ai)].get_stmt(asid).kind
                            ):
                                var cd = dm.files.asts[
                                    Int(a_ai)
                                ].get_comptime_decl(cd_i)
                                if (
                                    cd.params.is_empty()
                                    and cd.init_expr.is_valid()
                                ):
                                    var a_res: Tuple[
                                        Optional[TypeId], Optional[DiagId]
                                    ]
                                    try:
                                        a_res = dm._resolve_expr_for_cycles_and_type(
                                            diag,
                                            afid,
                                            a_ai,
                                            cd.init_expr,
                                            s_ent.scope,
                                            use_site,
                                        )
                                    except:
                                        a_res = (None, None)
                                    if a_res[0]:
                                        if _type_implies_target_rec(
                                            dm,
                                            diag,
                                            a_res[0].value(),
                                            target_tr,
                                            td,
                                            use_site,
                                            visited_trs,
                                            visited_decls,
                                        ):
                                            return True
        if (
            s_ent.source_kind == DeclOriginSource.mojo_source
            and s_ent.kind == DeclKind.trait_decl
            and not s_ent.is_erroneous
            and dm.arenas.decls.has_signature(sd)
        ):
            # Recover parent trait intersections / trait aliases skipped by
            # Phase-2 `decl_bridge.mojo` (`trait MySubKey(KeyElement)` /
            # `comptime AB = A & B; trait SubAB(AB)`).
            if case .some(aref_t) = dm.decl_ast_ref.find(sd):
                var tfid = aref_t[0]
                var tsid = aref_t[1]
                if Int(tfid.raw) < len(dm.files.entries):
                    var t_ai = dm.files.entries[Int(tfid.raw)].ast_idx
                    if t_ai != 0xFFFF_FFFF and Int(t_ai) < len(dm.files.asts):
                        if case .type_decl(td_i) = (
                            dm.files.asts[Int(t_ai)].get_stmt(tsid).kind
                        ):
                            var td_ast = dm.files.asts[Int(t_ai)].get_type_decl(
                                td_i
                            )
                            var cview = dm.files.asts[
                                Int(t_ai)
                            ].view_conformances(td_ast.conformances)
                            var acs = List[AstConformanceSpec](
                                capacity=len(cview)
                            )
                            for ci in range(len(cview)):
                                acs.append(cview[ci])
                            var mscope = dm.arenas.decls.get_signature(
                                sd
                            ).members_scope
                            var lookup_sc = (
                                mscope if mscope.is_valid() else s_ent.scope
                            )
                            var sv_hdr_c2 = dm.active_struct_header_decl
                            dm.active_struct_header_decl = sd
                            for ci in range(len(acs)):
                                var ac = acs[ci]
                                if ac.is_negated or ac.where_cond.is_valid():
                                    continue
                                var tres: Tuple[
                                    Optional[TypeId], Optional[DiagId]
                                ]
                                try:
                                    tres = dm._resolve_expr_for_cycles_and_type(
                                        diag,
                                        tfid,
                                        t_ai,
                                        ac.trait_expr,
                                        lookup_sc,
                                        ac.span,
                                    )
                                except:
                                    tres = (None, None)
                                if tres[0]:
                                    if _type_implies_target_rec(
                                        dm,
                                        diag,
                                        tres[0].value(),
                                        target_tr,
                                        td,
                                        use_site,
                                        visited_trs,
                                        visited_decls,
                                    ):
                                        dm.active_struct_header_decl = sv_hdr_c2
                                        return True
                            dm.active_struct_header_decl = sv_hdr_c2
    return False


def _extract_closure_trait_fn_tid_tr(
    dm: DeclMaterializer, tref: TraitRefId
) -> TypeId:
    """Extracts the underlying `fn_type` / `generator_type` from a closure-trait
    `TraitRefId` (`is_closure_trait == True`)."""
    if not tref.is_valid() or Int(tref.raw) >= Int(dm.arenas.traits.count()):
        return TypeId.INVALID
    var tnode = dm.arenas.traits.get(tref).copy()
    if not tnode.is_closure_trait or tnode.params.is_empty():
        return TypeId.INVALID
    var pvs = dm.arenas.types.param_slice_view(tnode.params)
    if len(pvs) == 0:
        return TypeId.INVALID
    var p0 = pvs[0]
    if p0.is_valid() and Int(p0.raw) < len(dm.arenas.param_exprs.nodes):
        match dm.arenas.param_exprs.nodes[Int(p0.raw)]:
            case .value(.type_val(ft)) | .value(
                .singleton_val(ft)
            ) | .type_param(ft, _):
                return ft
            case _:
                pass
    return TypeId.INVALID


def _unpack_fn_sig_tr(
    dm: DeclMaterializer, tid: TypeId
) -> Optional[Tuple[SliceSpan, SliceSpan, TypeId, UInt32]]:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return None
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .fn_type(ps, as_, rt, mi):
            return (ps, as_, rt, mi)
        case .generator_type(gp, gb, _):
            var gbc = dm.arenas.types.resolve_canonical(gb)
            if gbc.is_valid() and Int(gbc.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, as_, rt, mi) = dm.arenas.types.get(
                    gbc
                ).kind:
                    return (gp, as_, rt, mi)
        case _:
            pass
    return None


def _is_fn_pe_alpha_compat_tr(
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    a_pe: ParamExprId,
    e_pe: ParamExprId,
    has_ct_params: Bool,
    depth: Int = 0,
) -> Bool:
    if depth > 8:
        return True
    if not a_pe.is_valid() or not e_pe.is_valid():
        return True
    if a_pe == e_pe:
        return True
    if Int(a_pe.raw) >= len(dm.arenas.param_exprs.nodes) or Int(
        e_pe.raw
    ) >= len(dm.arenas.param_exprs.nodes):
        return False
    var an = dm.arenas.param_exprs.nodes[Int(a_pe.raw)]
    var en = dm.arenas.param_exprs.nodes[Int(e_pe.raw)]
    match (an, en):
        case (.value(.dtype_val(ad)), .value(.dtype_val(ed))):
            return ad == ed
        case (.value(.int_val(ai, _)), .value(.int_val(ei, _))):
            return ai == ei
        case (.value(.bool_val(ab)), .value(.bool_val(eb))):
            return ab == eb
        case (.value(.type_val(at)), .value(.type_val(et))):
            return _is_fn_type_param_compat_tr(
                dm, eval_ctx, at, et, has_ct_params, depth + 1
            )
        case (.type_param(at, _), .type_param(et, _)):
            return _is_fn_type_param_compat_tr(
                dm, eval_ctx, at, et, has_ct_params, depth + 1
            )
        case (.value(.type_val(at)), .type_param(et, _)):
            return _is_fn_type_param_compat_tr(
                dm, eval_ctx, at, et, has_ct_params, depth + 1
            )
        case (.type_param(at, _), .value(.type_val(et))):
            return _is_fn_type_param_compat_tr(
                dm, eval_ctx, at, et, has_ct_params, depth + 1
            )
        case (.value(.origin_val(ao)), .value(.origin_val(eo))):
            if ao == eo:
                return True
            if has_ct_params:
                return True
            return dm.arenas.origins.mutability_of(
                ao
            ) == dm.arenas.origins.mutability_of(eo)
        case (
            .param_decl_ref(_, _) | .param_index_ref(_, _, _),
            .param_decl_ref(_, _) | .param_index_ref(_, _, _),
        ):
            return has_ct_params
        case (.param_list_get(al, ai, _), .param_list_get(el, ei, _)):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, al, el, has_ct_params, depth + 1
            ) and _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, ai, ei, has_ct_params, depth + 1
            )
        case (.upcast(a_in, _), _):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, a_in, e_pe, has_ct_params, depth + 1
            )
        case (_, .upcast(e_in, _)):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, a_pe, e_in, has_ct_params, depth + 1
            )
        case (.downcast(a_in, _), _):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, a_in, e_pe, has_ct_params, depth + 1
            )
        case (_, .downcast(e_in, _)):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, a_pe, e_in, has_ct_params, depth + 1
            )
        case (.value(.symbolic_param_expr(a_in)), _):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, a_in, e_pe, has_ct_params, depth + 1
            )
        case (_, .value(.symbolic_param_expr(e_in))):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, a_pe, e_in, has_ct_params, depth + 1
            )
        case (.value(.ellipsis_val()), _) | (_, .value(.ellipsis_val())):
            return True
        case _:
            if has_ct_params:
                # Parametric fn types may embed bound fn params inside apply / param_op / struct_val.
                return True
            return False


def _is_fn_type_param_compat_tr(
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    a_tid: TypeId,
    e_tid: TypeId,
    has_ct_params: Bool = False,
    depth: Int = 0,
) -> Bool:
    if depth > 8:
        return True
    if not a_tid.is_valid() or not e_tid.is_valid():
        return True
    var ac = dm.arenas.types.resolve_canonical(a_tid)
    var ec = dm.arenas.types.resolve_canonical(e_tid)
    if ac == ec:
        return True
    var m4_tmp = M4InferenceState()
    if unify_types(
        m4_tmp,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        ac,
        ec,
    ):
        return True
    var ca = canonicalize_simd_type_for_unify(dm, ac)
    var ce = canonicalize_simd_type_for_unify(dm, ec)
    if (ca != ac or ce != ec) and unify_types(
        m4_tmp,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        ca,
        ce,
    ):
        return True
    var ak = dm.arenas.types.get(ac).kind
    var ek = dm.arenas.types.get(ec).kind
    # `NoneType` <-> `none_type()`
    var a_none = False
    var e_none = False
    if case .none_type() = ak:
        a_none = True
    elif case .struct_type(sd_a, _) = ak:
        var sdu = _unwrap_import_decl_safe(dm, sd_a)
        if dm.arenas.std_symbols.is_kind(sdu, StdSymbolKind.none_type):
            a_none = True
    if case .none_type() = ek:
        e_none = True
    elif case .struct_type(sd_e, _) = ek:
        var sdu = _unwrap_import_decl_safe(dm, sd_e)
        if dm.arenas.std_symbols.is_kind(sdu, StdSymbolKind.none_type):
            e_none = True
    if a_none and e_none:
        return True
    # Structural alpha-equivalence for parametric fn types (`def[simd_width: Int](SIMD[.int64, simd_width])`,
    # `def[idx: Int]() -> Pointer[Args[idx], MutUnsafeAnyOrigin]`).
    var cak = dm.arenas.types.get(dm.arenas.types.resolve_canonical(ca)).kind
    var cek = dm.arenas.types.get(dm.arenas.types.resolve_canonical(ce)).kind
    match (cak, cek):
        case (.simd_type(adt, aw), .simd_type(edt, ew)):
            return _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, adt, edt, has_ct_params, depth + 1
            ) and _is_fn_pe_alpha_compat_tr(
                dm, eval_ctx, aw, ew, has_ct_params, depth + 1
            )
        case (.struct_type(asd, apsp), .struct_type(esd, epsp)):
            if _unwrap_import_decl_safe(dm, asd) == _unwrap_import_decl_safe(
                dm, esd
            ):
                var apv = dm.arenas.types.param_slice_view(apsp)
                var epv = dm.arenas.types.param_slice_view(epsp)
                if len(apv) == len(epv):
                    var a_snap = List[ParamExprId](capacity=len(apv))
                    var e_snap = List[ParamExprId](capacity=len(epv))
                    for pi in range(len(apv)):
                        a_snap.append(apv[pi])
                        e_snap.append(epv[pi])
                    var all_p_ok = True
                    for pi in range(len(a_snap)):
                        if not _is_fn_pe_alpha_compat_tr(
                            dm,
                            eval_ctx,
                            a_snap[pi],
                            e_snap[pi],
                            has_ct_params,
                            depth + 1,
                        ):
                            all_p_ok = False
                            break
                    if all_p_ok:
                        return True
                elif has_ct_params:
                    return True
        case (.pointer_type(ap, _, _), .pointer_type(ep, _, _)):
            return _is_fn_type_param_compat_tr(
                dm, eval_ctx, ap, ep, has_ct_params, depth + 1
            )
        case (.ref_type(ar, _, _), .ref_type(er, _, _)):
            return _is_fn_type_param_compat_tr(
                dm, eval_ctx, ar, er, has_ct_params, depth + 1
            )
        case _:
            pass
    # Symbolic / generic / existential (`Some[Writer]` <-> `T: Writer` or param ref)
    match ak:
        case (
            .param_decl_type(_)
            | .param_index_type(_, _)
            | .type_projection(_, _, _)
            | .some_trait(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .type_type()
            | .mlir_deferred_type(_)
        ):
            return True
        case _:
            pass
    match ek:
        case (
            .param_decl_type(_)
            | .param_index_type(_, _)
            | .type_projection(_, _, _)
            | .some_trait(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .type_type()
            | .mlir_deferred_type(_)
        ):
            return True
        case _:
            pass
    return False


def _fn_type_satisfies_closure_trait_tr(
    mut dm: DeclMaterializer,
    mut eval_ctx: EvalContext,
    actual_tid: TypeId,
    expected_tid: TypeId,
) -> Bool:
    """Structural compatibility check for a `fn_type` / closure-trait against
    a target closure-trait `fn_type` during trait conformance queries."""
    var a_opt = _unpack_fn_sig_tr(dm, actual_tid)
    var e_opt = _unpack_fn_sig_tr(dm, expected_tid)
    if not a_opt or not e_opt:
        return False
    var a_sig = a_opt.value()
    var e_sig = e_opt.value()
    var a_is_async = False
    var a_is_thin = False
    var a_raises = False
    if dm.arenas.types.has_fn_metadata(a_sig[3]):
        var a_meta = dm.arenas.types.fn_metadata(a_sig[3])
        a_is_async = a_meta.is_async
        a_is_thin = a_meta.is_thin
        a_raises = a_meta.is_raising and not (
            a_meta.error_type.is_valid()
            and _is_never_type(dm.arenas.types, a_meta.error_type)
        )
    var e_is_async = False
    var e_is_thin = False
    var e_raises = False
    if dm.arenas.types.has_fn_metadata(e_sig[3]):
        var e_meta = dm.arenas.types.fn_metadata(e_sig[3])
        e_is_async = e_meta.is_async
        e_is_thin = e_meta.is_thin
        e_raises = e_meta.is_raising and not (
            e_meta.error_type.is_valid()
            and _is_never_type(dm.arenas.types, e_meta.error_type)
        )
    if a_is_async != e_is_async:
        return False
    if e_is_thin and not a_is_thin:
        return False
    if a_raises and not e_raises:
        return False
    var a_pv = dm.arenas.types.fn_param_slice_view(a_sig[0])
    var e_pv = dm.arenas.types.fn_param_slice_view(e_sig[0])
    var has_ct_params = len(a_pv) > 0 or len(e_pv) > 0
    var a_av = dm.arenas.types.fn_param_slice_view(a_sig[1])
    var e_av = dm.arenas.types.fn_param_slice_view(e_sig[1])
    if len(a_av) != len(e_av):
        return False
    var a_args = List[FnParamSpec](capacity=len(a_av))
    var e_args = List[FnParamSpec](capacity=len(e_av))
    for i in range(len(a_av)):
        a_args.append(a_av[i])
        e_args.append(e_av[i])
    for i in range(len(a_args)):
        var ac = a_args[i].convention
        var ec = e_args[i].convention
        if ac != ec:
            # Allow `imm` <-> `ref_arg` mismatch only if neither requires `mut`/`var`/`out`
            if (
                ac == ArgConvention.mut
                or ec == ArgConvention.mut
                or ac == ArgConvention.out
                or ec == ArgConvention.out
            ):
                return False
        if not _is_fn_type_param_compat_tr(
            dm, eval_ctx, a_args[i].type_id, e_args[i].type_id, has_ct_params
        ):
            return False
    if not _is_fn_type_param_compat_tr(
        dm, eval_ctx, a_sig[2], e_sig[2], has_ct_params
    ):
        return False
    return True


def _trait_ref_implies_target(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    self_tr: TraitRefId,
    target_tr: TraitRefId,
    use_site: FileSpan,
) -> Bool:
    if not self_tr.is_valid() or not target_tr.is_valid():
        return False
    if self_tr == target_tr:
        return True
    if Int(self_tr.raw) >= Int(dm.arenas.traits.count()) or Int(
        target_tr.raw
    ) >= Int(dm.arenas.traits.count()):
        return False
    if (
        dm.arenas.traits.get(self_tr).is_closure_trait
        and dm.arenas.traits.get(target_tr).is_closure_trait
    ):
        var s_ft = _extract_closure_trait_fn_tid_tr(dm, self_tr)
        var t_ft = _extract_closure_trait_fn_tid_tr(dm, target_tr)
        if s_ft.is_valid() and t_ft.is_valid():
            var tmp_ec = EvalContext()
            if _fn_type_satisfies_closure_trait_tr(dm, tmp_ec, s_ft, t_ft):
                return True
    var td = _unwrap_import_decl_safe(dm, dm.arenas.traits.get(target_tr).decl)
    if (
        dm.arenas.decls.is_valid_id(td)
        and dm.arenas.decls.get_entry(td).kind == DeclKind.import_decl
        and not dm.active_decls.contains(td)
    ):
        try:
            _ = dm.resolve_decl_signature(diag, td, use_site)
        except:
            pass
        td = _unwrap_import_decl_safe(dm, td)
    # Language-level universal top trait (`AnyType`) and closure trait implicit
    # `Deinitable` / `ImplicitlyDestructible` (`T4B-R2 #4a/4b`).
    var td_bit = dm.arenas.std_symbols.trait_bit(td)
    if (td_bit & StdSymbols.TRAIT_BIT_ANY_TYPE) != 0:
        return True
    if (td_bit & StdSymbols.TRAIT_BIT_DEINITABLE) != 0:
        if dm.arenas.traits.get(self_tr).is_closure_trait:
            return True
        var self_ancs = dm.arenas.traits.snapshot_canonical_ancestors(self_tr)
        for sai in range(len(self_ancs)):
            if Int(self_ancs[sai].raw) < Int(dm.arenas.traits.count()):
                if dm.arenas.traits.get(self_ancs[sai]).is_closure_trait:
                    return True
    var visited_trs = Set[TraitRefId]()
    var visited_decls = Set[DeclId]()
    return _trait_ref_implies_target_rec(
        dm, diag, self_tr, target_tr, td, use_site, visited_trs, visited_decls
    )


def _resolve_trait_expr_in_scope_tr(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
) -> TypeId:
    """Resolves a simple trait identifier AST expression (e.g. `CoordLike`,
    `Iterator`) in `scope` (falling back to prelude) into `TypeKind.trait_type`.
    """
    if not expr_id.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return TypeId.INVALID
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
    if not eu.is_valid():
        return TypeId.INVALID
    if case .decl_ref(sym, _) = dm.files.asts[Int(ast_idx)].get_expr(eu).kind:
        var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
        if len(hits) == 0:
            hits = dm.lookup_prelude_symbol(diag, sym)
        for hi in range(len(hits)):
            var hd = _unwrap_import_decl_safe(dm, hits[hi])
            if not dm.arenas.decls.is_valid_id(hd):
                continue
            var hdk = dm.arenas.decls.get_entry(hd).kind
            if hdk == DeclKind.trait_decl:
                var tref = dm.arenas.traits.intern_simple(hd)
                return dm.arenas.types.intern(TypeKind.trait_type(tref))
            if hdk == DeclKind.alias_decl:
                if not dm.arenas.decls.has_body(
                    hd
                ) and not dm.active_decls.contains(hd):
                    try:
                        _ = dm.materialize_decl_body(diag, hd)
                    except:
                        pass
                if dm.arenas.decls.has_body(hd):
                    if case .some(hd_cv) = dm.arenas.decls.get_body(
                        hd
                    ).comptime_value:
                        if case .type_val(hdt) = hd_cv:
                            return hdt
                        if case .singleton_val(hdt) = hd_cv:
                            return hdt
                if dm.arenas.decls.has_signature(hd):
                    var hd_st = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(hd).type_id
                    )
                    if hd_st.is_valid() and Int(hd_st.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .meta_type(hd_mt) = dm.arenas.types.get(
                            hd_st
                        ).kind:
                            return hd_mt
                        return hd_st
    return TypeId.INVALID


def _extract_typelist_alias_elem_bound_from_ast_tr(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    alias_d: DeclId,
    depth: Int = 0,
) -> TypeId:
    """Extracts the element trait bound of a `mojo_source` `TypeList`-producing
    alias (`TypeList.Tabulate[Trait=CoordLike, ...]()`,
    `TypeList[...].Map[_MapIterableOwnedIterator]()`, or `TypeList[Trait=X, ...]`).
    """
    if depth > 4 or not dm.arenas.decls.is_valid_id(alias_d):
        return TypeId.INVALID
    var ent = dm.arenas.decls.get_entry(alias_d).copy()
    if (
        ent.kind != DeclKind.alias_decl
        or ent.source_kind != DeclOriginSource.mojo_source
    ):
        return TypeId.INVALID
    var ref_opt = dm.decl_ast_ref.find(alias_d)
    if not ref_opt:
        return TypeId.INVALID
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return TypeId.INVALID
    var ai = dm.files.entries[Int(fid.raw)].ast_idx
    if ai == 0xFFFF_FFFF or Int(ai) >= len(dm.files.asts):
        return TypeId.INVALID
    var sk = dm.files.asts[Int(ai)].get_stmt(sid).kind
    var init_e = ExprId.INVALID
    if case .comptime_decl(cdi) = sk:
        var cd_tl = dm.files.asts[Int(ai)].get_comptime_decl(cdi)
        init_e = cd_tl.init_expr
        if not init_e.is_valid():
            init_e = cd_tl.type_ann
    if not init_e.is_valid():
        return TypeId.INVALID
    var cur = dm.files.asts[Int(ai)].unwrap_parens(init_e)
    if not cur.is_valid():
        return TypeId.INVALID
    var ck = dm.files.asts[Int(ai)].get_expr(cur).kind
    # Unwrap outer `()` call on `TypeList.Tabulate[...]()`, `...Map[...]()`, `TypeList[...]`
    if case .call(cal_e, _) = ck:
        cur = dm.files.asts[Int(ai)].unwrap_parens(cal_e)
        if not cur.is_valid():
            return TypeId.INVALID
        ck = dm.files.asts[Int(ai)].get_expr(cur).kind
    if case .subscript(sub_base, sub_args_sp) = ck:
        var sbu = dm.files.asts[Int(ai)].unwrap_parens(sub_base)
        if not sbu.is_valid():
            return TypeId.INVALID
        var sbk = dm.files.asts[Int(ai)].get_expr(sbu).kind
        var sav = dm.files.asts[Int(ai)].view_call_args(sub_args_sp)
        var s_args = List[Tuple[UInt32, ExprId]](capacity=len(sav))
        for si in range(len(sav)):
            s_args.append((sav[si].keyword_sym, sav[si].value))
        # Case 1: `TypeList.Tabulate[Trait=CoordLike, ...]()` or `TypeList[Trait=X, ...]`
        var is_tabulate = False
        var is_map = False
        var is_concat = False
        if case .attr_ref(_, msym, _) = sbk:
            var mname = dm.arenas.interner.resolve_ref(msym)
            if mname == "Tabulate":
                is_tabulate = True
            elif mname == "Map":
                is_map = True
            elif mname == "_Concat" or mname == "Concat":
                is_concat = True
        elif case .decl_ref(bsym, _) = sbk:
            if (
                StdSymbols.classify_sym(bsym, dm.arenas.interner)[0]
                == StdSymbolKind.type_list
            ):
                is_tabulate = True
            else:
                # Chained alias call (`ResultTypes = _Idx2CrdResultTypes[...]`)
                var bhits = dm.arenas.scopes.lookup_lexical(ent.scope, bsym)
                for bhi in range(len(bhits)):
                    var bhd = _unwrap_import_decl_safe(dm, bhits[bhi])
                    if bhd != alias_d and dm.arenas.decls.is_valid_id(bhd):
                        var rec = (
                            _extract_typelist_alias_elem_bound_from_ast_tr(
                                dm, diag, bhd, depth + 1
                            )
                        )
                        if rec.is_valid():
                            return rec
        if is_concat:
            if case .comptime_decl(cdi_c) = sk:
                var c_ps = dm.files.asts[Int(ai)].view_params(
                    dm.files.asts[Int(ai)].get_comptime_decl(cdi_c).params
                )
                var concat_tr_exprs = List[ExprId]()
                for cpi in range(len(c_ps)):
                    var pte_c = dm.files.asts[Int(ai)].unwrap_parens(
                        c_ps[cpi].type_expr
                    )
                    if not pte_c.is_valid():
                        continue
                    if case .subscript(pt_sb, pt_sa) = (
                        dm.files.asts[Int(ai)].get_expr(pte_c).kind
                    ):
                        var pt_sbu = dm.files.asts[Int(ai)].unwrap_parens(pt_sb)
                        if pt_sbu.is_valid():
                            if case .decl_ref(pt_sym, _) = (
                                dm.files.asts[Int(ai)].get_expr(pt_sbu).kind
                            ):
                                if (
                                    StdSymbols.classify_sym(
                                        pt_sym, dm.arenas.interner
                                    )[0]
                                    == StdSymbolKind.type_list
                                ):
                                    var pt_av = dm.files.asts[
                                        Int(ai)
                                    ].view_call_args(pt_sa)
                                    var found_kw = False
                                    for pti in range(len(pt_av)):
                                        if (
                                            pt_av[pti].keyword_sym != 0
                                            and dm.arenas.interner.resolve_ref(
                                                pt_av[pti].keyword_sym
                                            )
                                            == "Trait"
                                        ):
                                            concat_tr_exprs.append(
                                                pt_av[pti].value
                                            )
                                            found_kw = True
                                            break
                                    if (
                                        not found_kw
                                        and len(pt_av) > 0
                                        and pt_av[0].keyword_sym == 0
                                    ):
                                        concat_tr_exprs.append(pt_av[0].value)
                for cti in range(len(concat_tr_exprs)):
                    var tr_c = _resolve_trait_expr_in_scope_tr(
                        dm, diag, ai, concat_tr_exprs[cti], ent.scope
                    )
                    if tr_c.is_valid():
                        return tr_c
        if is_tabulate:
            for si in range(len(s_args)):
                if (
                    s_args[si][0] != 0
                    and dm.arenas.interner.resolve_ref(s_args[si][0]) == "Trait"
                ):
                    return _resolve_trait_expr_in_scope_tr(
                        dm, diag, ai, s_args[si][1], ent.scope
                    )
            if len(s_args) > 0 and s_args[0][0] == 0:
                return _resolve_trait_expr_in_scope_tr(
                    dm, diag, ai, s_args[0][1], ent.scope
                )
        if is_map and len(s_args) > 0:
            # Resolve mapper alias (e.g. `_MapIterableOwnedIterator[T: IterableOwned] = T.IteratorOwnedType`)
            var mp_e = dm.files.asts[Int(ai)].unwrap_parens(s_args[0][1])
            if mp_e.is_valid():
                var mpk = dm.files.asts[Int(ai)].get_expr(mp_e).kind
                if case .subscript(mp_sb, _) = mpk:
                    mp_e = dm.files.asts[Int(ai)].unwrap_parens(mp_sb)
                    if mp_e.is_valid():
                        mpk = dm.files.asts[Int(ai)].get_expr(mp_e).kind
                var mp_d = DeclId.INVALID
                if case .decl_ref(mp_sym, _) = mpk:
                    var mphits = dm.arenas.scopes.lookup_lexical(
                        ent.scope, mp_sym
                    )
                    if len(mphits) > 0:
                        mp_d = _unwrap_import_decl_safe(dm, mphits[0])
                if dm.arenas.decls.is_valid_id(mp_d):
                    var mp_ent = dm.arenas.decls.get_entry(mp_d).copy()
                    if (
                        mp_ent.kind == DeclKind.alias_decl
                        and mp_ent.source_kind == DeclOriginSource.mojo_source
                    ):
                        if not dm.arenas.decls.has_signature(
                            mp_d
                        ) and not dm.active_decls.contains(mp_d):
                            try:
                                _ = dm.materialize_decl_body(diag, mp_d)
                            except:
                                pass
                    if (
                        mp_ent.kind == DeclKind.alias_decl
                        and mp_ent.source_kind == DeclOriginSource.mojo_source
                        and dm.arenas.decls.has_signature(mp_d)
                    ):
                        if case .some(mp_ref) = dm.decl_ast_ref.find(mp_d):
                            var mfid = mp_ref[0]
                            var msid = mp_ref[1]
                            if dm.files.has_file(mfid):
                                var mai = dm.files.entries[
                                    Int(mfid.raw)
                                ].ast_idx
                                if mai != 0xFFFF_FFFF and Int(mai) < len(
                                    dm.files.asts
                                ):
                                    if case .comptime_decl(mcdi) = (
                                        dm.files.asts[Int(mai)]
                                        .get_stmt(msid)
                                        .kind
                                    ):
                                        var mie = dm.files.asts[
                                            Int(mai)
                                        ].unwrap_parens(
                                            dm.files.asts[Int(mai)]
                                            .get_comptime_decl(mcdi)
                                            .init_expr
                                        )
                                        if mie.is_valid():
                                            var miek = (
                                                dm.files.asts[Int(mai)]
                                                .get_expr(mie)
                                                .kind
                                            )
                                            if case .subscript(m_sb, _) = miek:
                                                mie = dm.files.asts[
                                                    Int(mai)
                                                ].unwrap_parens(m_sb)
                                                if mie.is_valid():
                                                    miek = (
                                                        dm.files.asts[Int(mai)]
                                                        .get_expr(mie)
                                                        .kind
                                                    )
                                            if case .attr_ref(
                                                m_base, m_asym, _
                                            ) = miek:
                                                var mbu = dm.files.asts[
                                                    Int(mai)
                                                ].unwrap_parens(m_base)
                                                if mbu.is_valid():
                                                    if case .decl_ref(
                                                        mb_sym, _
                                                    ) = (
                                                        dm.files.asts[Int(mai)]
                                                        .get_expr(mbu)
                                                        .kind
                                                    ):
                                                        var mp_pds = dm.arenas.decls.decl_ids_view(
                                                            dm.arenas.decls.get_signature(
                                                                mp_d
                                                            ).param_decls
                                                        )
                                                        var mb_pd = (
                                                            DeclId.INVALID
                                                        )
                                                        for mpi in range(
                                                            len(mp_pds)
                                                        ):
                                                            if (
                                                                dm.arenas.decls.is_valid_id(
                                                                    mp_pds[mpi]
                                                                )
                                                                and dm.arenas.decls.get_entry(
                                                                    mp_pds[mpi]
                                                                ).name_sym
                                                                == mb_sym
                                                            ):
                                                                mb_pd = mp_pds[
                                                                    mpi
                                                                ]
                                                                break
                                                        if dm.arenas.decls.is_valid_id(
                                                            mb_pd
                                                        ) and dm.arenas.decls.has_signature(
                                                            mb_pd
                                                        ):
                                                            var mb_t = dm.arenas.types.resolve_canonical(
                                                                dm.arenas.decls.get_signature(
                                                                    mb_pd
                                                                ).type_id
                                                            )
                                                            if mb_t.is_valid() and Int(
                                                                mb_t.raw
                                                            ) < Int(
                                                                dm.arenas.types.count()
                                                            ):
                                                                if case .meta_type(
                                                                    mb_in
                                                                ) = dm.arenas.types.get(
                                                                    mb_t
                                                                ).kind:
                                                                    mb_t = dm.arenas.types.resolve_canonical(
                                                                        mb_in
                                                                    )
                                                            if mb_t.is_valid() and Int(
                                                                mb_t.raw
                                                            ) < Int(
                                                                dm.arenas.types.count()
                                                            ):
                                                                var mb_tref = (
                                                                    TraitRefId.INVALID
                                                                )
                                                                match dm.arenas.types.get(
                                                                    mb_t
                                                                ).kind:
                                                                    case .trait_type(
                                                                        mt_r
                                                                    ):
                                                                        mb_tref = (
                                                                            mt_r
                                                                        )
                                                                    case .some_trait(
                                                                        st_in
                                                                    ):
                                                                        var st_c = dm.arenas.types.resolve_canonical(
                                                                            st_in
                                                                        )
                                                                        if st_c.is_valid() and Int(
                                                                            st_c.raw
                                                                        ) < Int(
                                                                            dm.arenas.types.count()
                                                                        ):
                                                                            if case .trait_type(
                                                                                st_r
                                                                            ) = dm.arenas.types.get(
                                                                                st_c
                                                                            ).kind:
                                                                                mb_tref = st_r
                                                                    case _:
                                                                        pass
                                                                if (
                                                                    mb_tref.is_valid()
                                                                ):
                                                                    var mb_td = _unwrap_import_decl_safe(
                                                                        dm,
                                                                        dm.arenas.traits.get(
                                                                            mb_tref
                                                                        ).decl,
                                                                    )
                                                                    if (
                                                                        dm.arenas.decls.is_valid_id(
                                                                            mb_td
                                                                        )
                                                                        and not dm.arenas.decls.has_body(
                                                                            mb_td
                                                                        )
                                                                        and not dm.active_decls.contains(
                                                                            mb_td
                                                                        )
                                                                    ):
                                                                        try:
                                                                            _ = dm.materialize_decl_body(
                                                                                diag,
                                                                                mb_td,
                                                                            )
                                                                        except:
                                                                            pass
                                                                    if dm.arenas.decls.is_valid_id(
                                                                        mb_td
                                                                    ) and dm.arenas.decls.has_signature(
                                                                        mb_td
                                                                    ):
                                                                        var mb_ms = dm.arenas.decls.get_signature(
                                                                            mb_td
                                                                        ).members_scope
                                                                        if (
                                                                            mb_ms.is_valid()
                                                                        ):
                                                                            var ahits = dm.arenas.scopes.lookup_local(
                                                                                mb_ms,
                                                                                m_asym,
                                                                            )
                                                                            for ahi in range(
                                                                                len(
                                                                                    ahits
                                                                                )
                                                                            ):
                                                                                var ahd = _unwrap_import_decl_safe(
                                                                                    dm,
                                                                                    ahits[
                                                                                        ahi
                                                                                    ],
                                                                                )
                                                                                if (
                                                                                    dm.arenas.decls.is_valid_id(
                                                                                        ahd
                                                                                    )
                                                                                    and not dm.arenas.decls.has_signature(
                                                                                        ahd
                                                                                    )
                                                                                    and not dm.active_decls.contains(
                                                                                        ahd
                                                                                    )
                                                                                ):
                                                                                    try:
                                                                                        _ = dm.resolve_decl_signature(
                                                                                            diag,
                                                                                            ahd,
                                                                                        )
                                                                                    except:
                                                                                        pass
                                                                                if dm.arenas.decls.is_valid_id(
                                                                                    ahd
                                                                                ) and dm.arenas.decls.has_signature(
                                                                                    ahd
                                                                                ):
                                                                                    var at_r = dm.arenas.types.resolve_canonical(
                                                                                        dm.arenas.decls.get_signature(
                                                                                            ahd
                                                                                        ).type_id
                                                                                    )
                                                                                    for _ in range(
                                                                                        4
                                                                                    ):
                                                                                        if not at_r.is_valid() or Int(
                                                                                            at_r.raw
                                                                                        ) >= Int(
                                                                                            dm.arenas.types.count()
                                                                                        ):
                                                                                            break
                                                                                        var at_k = dm.arenas.types.get(
                                                                                            at_r
                                                                                        ).kind
                                                                                        if case .meta_type(
                                                                                            at_in
                                                                                        ) = at_k:
                                                                                            at_r = dm.arenas.types.resolve_canonical(
                                                                                                at_in
                                                                                            )
                                                                                        elif case .generator_type(
                                                                                            _,
                                                                                            at_gb,
                                                                                            _,
                                                                                        ) = at_k:
                                                                                            at_r = dm.arenas.types.resolve_canonical(
                                                                                                at_gb
                                                                                            )
                                                                                        else:
                                                                                            break
                                                                                    if (
                                                                                        at_r.is_valid()
                                                                                    ):
                                                                                        return at_r
    return TypeId.INVALID


def _check_pl_base_elem_conforms_tr(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    pl_base_in: ParamExprId,
    trait_ref: TraitRefId,
    c_tid: TypeId,
    use_site: FileSpan,
    collect_details: Bool,
    enc_decl: DeclId,
    depth: Int,
) -> Optional[ConformanceQueryResult]:
    """Checks whether every element of variadic pack expression `pl_base_in`
    is guaranteed to conform to `trait_ref` (via declared pack element trait,
    `TypeList[Trait=...]`, `param_list_val`/`param_list_concat` elements, or
    `mojo_source` `TypeList.Tabulate`/`TypeList.Map` alias bounds)."""
    if depth > 6:
        return None
    var pl_el_t = TypeId.INVALID
    var pl_cur = pl_base_in
    var pl_hops = 0
    while (
        pl_hops < 6
        and pl_cur.is_valid()
        and Int(pl_cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        pl_hops += 1
        var plnk = dm.arenas.param_exprs.nodes[Int(pl_cur.raw)]
        if case .struct_extract_named(se_in, se_msym, se_rt) = plnk:
            if se_rt.is_valid() and Int(se_rt.raw) < Int(
                dm.arenas.types.count()
            ):
                var se_rtc = dm.arenas.types.resolve_canonical(se_rt)
                if se_rtc.is_valid() and Int(se_rtc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .param_list_type(se_el) = (
                        dm.arenas.types.get(se_rtc).kind
                    ):
                        var se_el_c = se_el
                        if (
                            se_el_c.is_valid()
                            and se_el_c != dm.arenas.types.type_type()
                        ):
                            pl_el_t = se_el_c
                            break
                    elif case .struct_type(se_tl_sd_r, se_tl_psp) = (
                        dm.arenas.types.get(se_rtc).kind
                    ):
                        var se_tl_psp_c = se_tl_psp
                        var se_tl_sd = _unwrap_import_decl_safe(dm, se_tl_sd_r)
                        if (
                            dm.arenas.std_symbols.is_kind(
                                se_tl_sd, StdSymbolKind.type_list
                            )
                            and not se_tl_psp_c.is_empty()
                        ):
                            var se_tl_pv = dm.arenas.types.param_slice_view(
                                se_tl_psp_c
                            )
                            if (
                                len(se_tl_pv) > 0
                                and se_tl_pv[0].is_valid()
                                and Int(se_tl_pv[0].raw)
                                < len(dm.arenas.param_exprs.nodes)
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(se_tl_pv[0].raw)
                                ]:
                                    case .value(.type_val(tr_el_s)) | .value(
                                        .singleton_val(tr_el_s)
                                    ) | .type_param(tr_el_s, _):
                                        pl_el_t = tr_el_s
                                        break
                                    case _:
                                        pass
            var se_base_tid = TypeId.INVALID
            if se_in.is_valid() and Int(se_in.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(se_in.raw)]:
                    case .param_decl_ref(sbp, sbt):
                        se_base_tid = sbt
                        if (
                            not se_base_tid.is_valid()
                            and dm.arenas.decls.is_valid_id(sbp)
                            and dm.arenas.decls.has_signature(sbp)
                        ):
                            se_base_tid = dm.arenas.decls.get_signature(
                                sbp
                            ).type_id
                    case .param_index_ref(_, _, sbt):
                        se_base_tid = sbt
                    case .value(.type_val(sbt)) | .value(
                        .singleton_val(sbt)
                    ) | .type_param(sbt, _):
                        se_base_tid = sbt
                    case .struct_extract_named(_, _, sbt):
                        se_base_tid = sbt
                    case _:
                        pass
            if se_base_tid.is_valid():
                var se_bc = dm.arenas.types.resolve_canonical(se_base_tid)
                if se_bc.is_valid() and Int(se_bc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(se_rin, _, _) = dm.arenas.types.get(
                        se_bc
                    ).kind:
                        se_bc = dm.arenas.types.resolve_canonical(se_rin)
                if se_bc.is_valid() and Int(se_bc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_pack(rp_pe_s, _, _) = (
                        dm.arenas.types.get(se_bc).kind
                    ):
                        var rp_pe_sc = rp_pe_s
                        pl_cur = rp_pe_sc
                        continue
                    if case .struct_type(se_sd_r, se_psp) = (
                        dm.arenas.types.get(se_bc).kind
                    ):
                        var se_psp_c = se_psp
                        var se_sd = _unwrap_import_decl_safe(dm, se_sd_r)
                        if (
                            dm.arenas.decls.is_valid_id(se_sd)
                            and dm.arenas.decls.has_signature(se_sd)
                            and not se_psp_c.is_empty()
                        ):
                            var se_pds = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(se_sd).param_decls
                            )
                            var se_pv = dm.arenas.types.param_slice_view(
                                se_psp_c
                            )
                            var found_se_p = False
                            for spi in range(min(len(se_pds), len(se_pv))):
                                if (
                                    dm.arenas.decls.is_valid_id(se_pds[spi])
                                    and dm.arenas.decls.get_entry(
                                        se_pds[spi]
                                    ).name_sym
                                    == se_msym
                                ):
                                    pl_cur = se_pv[spi]
                                    found_se_p = True
                                    break
                            if found_se_p:
                                continue
                    var se_trait_q = List[DeclId]()
                    var se_tr_src = se_bc
                    if case .param_decl_type(se_pdt_r) = dm.arenas.types.get(
                        se_tr_src
                    ).kind:
                        var se_pdt_u = _unwrap_import_decl_safe(dm, se_pdt_r)
                        if dm.arenas.decls.is_valid_id(
                            se_pdt_u
                        ) and dm.arenas.decls.has_signature(se_pdt_u):
                            se_tr_src = dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(se_pdt_u).type_id
                            )
                    elif case .type_projection(_, se_tp_md_r, _) = (
                        dm.arenas.types.get(se_tr_src).kind
                    ):
                        var se_tp_md_u = _unwrap_import_decl_safe(
                            dm, se_tp_md_r
                        )
                        if dm.arenas.decls.is_valid_id(
                            se_tp_md_u
                        ) and dm.arenas.decls.has_signature(se_tp_md_u):
                            se_tr_src = dm.arenas.types.resolve_canonical(
                                dm.arenas.decls.get_signature(
                                    se_tp_md_u
                                ).type_id
                            )
                    if se_tr_src.is_valid() and Int(se_tr_src.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .some_trait(se_st_in) = dm.arenas.types.get(
                            se_tr_src
                        ).kind:
                            se_tr_src = dm.arenas.types.resolve_canonical(
                                se_st_in
                            )
                    if se_tr_src.is_valid() and Int(se_tr_src.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(se_tr_src).kind:
                            case .trait_type(se_tr_id):
                                if dm.arenas.traits.is_valid_id(se_tr_id):
                                    se_trait_q.append(
                                        dm.arenas.traits.get(se_tr_id).decl
                                    )
                            case .trait_intersection(se_tr_sp):
                                var se_tr_v = (
                                    dm.arenas.types.trait_ref_slice_view(
                                        se_tr_sp
                                    )
                                )
                                for sti in range(len(se_tr_v)):
                                    if dm.arenas.traits.is_valid_id(
                                        se_tr_v[sti]
                                    ):
                                        se_trait_q.append(
                                            dm.arenas.traits.get(
                                                se_tr_v[sti]
                                            ).decl
                                        )
                            case _:
                                pass
                    if len(se_trait_q) > 0:
                        var se_seen_tr = Set[DeclId]()
                        var se_qi = 0
                        var found_se_tr = False
                        while se_qi < len(se_trait_q) and se_qi < 24:
                            var td_q = _unwrap_import_decl_safe(
                                dm, se_trait_q[se_qi]
                            )
                            se_qi += 1
                            if (
                                not dm.arenas.decls.is_valid_id(td_q)
                                or td_q in se_seen_tr
                            ):
                                continue
                            se_seen_tr.add(td_q)
                            if not dm.arenas.decls.has_signature(td_q):
                                continue
                            var td_sig = dm.arenas.decls.get_signature(
                                td_q
                            ).copy()
                            if td_sig.members_scope.is_valid():
                                var m_hits = dm.arenas.scopes.lookup_local(
                                    td_sig.members_scope, se_msym
                                )
                                for mhi in range(len(m_hits)):
                                    var md_q = _unwrap_import_decl_safe(
                                        dm, m_hits[mhi]
                                    )
                                    var ast_el_q = _extract_typelist_alias_elem_bound_from_ast_tr(
                                        dm, diag, md_q
                                    )
                                    if ast_el_q.is_valid():
                                        pl_el_t = ast_el_q
                                        found_se_tr = True
                                        break
                                    if dm.arenas.decls.is_valid_id(
                                        md_q
                                    ) and dm.arenas.decls.has_signature(md_q):
                                        var md_sig_t = (
                                            dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    md_q
                                                ).type_id
                                            )
                                        )
                                        if md_sig_t.is_valid() and Int(
                                            md_sig_t.raw
                                        ) < Int(dm.arenas.types.count()):
                                            pl_cur = (
                                                dm.arenas.param_exprs.make_type(
                                                    md_sig_t
                                                )
                                            )
                                            found_se_tr = True
                                            break
                            if found_se_tr:
                                break
                            var p_confs = (
                                dm.arenas.decls.conformance_specs_view(
                                    td_sig.conformances
                                )
                            )
                            for pti in range(len(p_confs)):
                                var ctr_q = p_confs[pti].trait_ref
                                if dm.arenas.traits.is_valid_id(ctr_q):
                                    se_trait_q.append(
                                        dm.arenas.traits.get(ctr_q).decl
                                    )
                        if found_se_tr:
                            break
            pl_cur = se_in
        elif case .unpacked(se_in) = plnk:
            pl_cur = se_in
        elif case .upcast(se_in, _) = plnk:
            pl_cur = se_in
        elif case .downcast(se_in, _) = plnk:
            pl_cur = se_in
        elif case .value(.symbolic_param_expr(se_in)) = plnk:
            pl_cur = se_in
        elif case .value(.param_list_val(pl_el_chk, pl_sp_chk)) = plnk:
            if (
                not pl_el_chk.is_valid()
                or pl_el_chk == dm.arenas.types.type_type()
            ):
                var pl_av_chk = dm.arenas.param_exprs.args_view(pl_sp_chk)
                if len(pl_av_chk) == 1:
                    pl_cur = pl_av_chk[0]
                    continue
            break
        else:
            break
    if not pl_cur.is_valid() or Int(pl_cur.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return None
    var pl_tid = TypeId.INVALID
    var pl_pd = DeclId.INVALID
    var pl_slice_check = SliceSpan.EMPTY
    var pl_is_concat = False
    match dm.arenas.param_exprs.nodes[Int(pl_cur.raw)]:
        case .param_decl_ref(pd_p, pt_p):
            pl_pd = pd_p
            pl_tid = pt_p
        case .param_index_ref(_, _, pt_p):
            pl_tid = pt_p
        case .value(.param_list_val(el_p, pl_sp_v)):
            pl_el_t = el_p
            pl_slice_check = pl_sp_v
        case .apply(app_c_p, _, app_rt_p):
            pl_tid = app_rt_p
            if app_c_p.is_valid() and Int(app_c_p.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var apd_raw = DeclId.INVALID
                match dm.arenas.param_exprs.nodes[Int(app_c_p.raw)]:
                    case .param_decl_ref(apd_p, _) | .value(
                        .generator_val(apd_p, _)
                    ):
                        apd_raw = apd_p
                    case _:
                        pass
                var apd_u = _unwrap_import_decl_safe(dm, apd_raw)
                if dm.arenas.decls.is_valid_id(apd_u):
                    if (
                        not pl_tid.is_valid()
                        or pl_tid == dm.arenas.types.type_type()
                    ) and dm.arenas.decls.has_signature(apd_u):
                        var asig_t = dm.arenas.types.resolve_canonical(
                            dm.arenas.decls.get_signature(apd_u).type_id
                        )
                        if asig_t.is_valid() and Int(asig_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(asig_t).kind:
                                case .fn_type(_, _, frt, _):
                                    pl_tid = frt
                                case .generator_type(_, gbt, _):
                                    pl_tid = gbt
                                case _:
                                    pl_tid = asig_t
                    if not pl_el_t.is_valid():
                        var ast_el_a = (
                            _extract_typelist_alias_elem_bound_from_ast_tr(
                                dm, diag, apd_u
                            )
                        )
                        if ast_el_a.is_valid():
                            pl_el_t = ast_el_a
        case .param_list_concat(parts_sp_c, pt_p):
            pl_tid = pt_p
            pl_slice_check = parts_sp_c
            pl_is_concat = True
        case .param_list_tabulate(_, _, pt_p) | .param_list_reduce(
            _, _, _, pt_p
        ):
            pl_tid = pt_p
        case .type_param(tv_p, _) | .value(.type_val(tv_p)) | .value(
            .singleton_val(tv_p)
        ):
            var tv_c = dm.arenas.types.resolve_canonical(tv_p)
            if tv_c.is_valid() and Int(tv_c.raw) < Int(dm.arenas.types.count()):
                if case .type_projection(_, tp_md_v, tp_pe_v) = (
                    dm.arenas.types.get(tv_c).kind
                ):
                    var tp_md_vc = tp_md_v
                    var tp_pe_vc = tp_pe_v
                    if dm.arenas.decls.is_valid_id(tp_md_vc):
                        var tp_md_u = _unwrap_import_decl_safe(dm, tp_md_vc)
                        var ast_el_tp = (
                            _extract_typelist_alias_elem_bound_from_ast_tr(
                                dm, diag, tp_md_u
                            )
                        )
                        if ast_el_tp.is_valid():
                            pl_el_t = ast_el_tp
                        elif dm.arenas.decls.is_valid_id(
                            tp_md_u
                        ) and dm.arenas.decls.has_signature(tp_md_u):
                            pl_tid = dm.arenas.decls.get_signature(
                                tp_md_u
                            ).type_id
                    if not pl_el_t.is_valid() and tp_pe_vc.is_valid():
                        if case .some(sub_tp_r) = (
                            _check_pl_base_elem_conforms_tr(
                                dm,
                                diag,
                                eval_ctx,
                                tp_pe_vc,
                                trait_ref,
                                c_tid,
                                use_site,
                                collect_details,
                                enc_decl,
                                depth + 1,
                            )
                        ):
                            if sub_tp_r.verdict == TriBool.yes:
                                return sub_tp_r.copy()
                else:
                    pl_tid = tv_c
        case _:
            pass
    if dm.arenas.decls.is_valid_id(pl_pd):
        var pl_pd_u = _unwrap_import_decl_safe(dm, pl_pd)
        if not pl_el_t.is_valid():
            var ast_el_p = _extract_typelist_alias_elem_bound_from_ast_tr(
                dm, diag, pl_pd_u
            )
            if ast_el_p.is_valid():
                pl_el_t = ast_el_p
        if (
            not pl_el_t.is_valid()
            and (not pl_tid.is_valid() or pl_tid == dm.arenas.types.type_type())
            and dm.arenas.decls.has_signature(pl_pd_u)
        ):
            pl_tid = dm.arenas.decls.get_signature(pl_pd_u).type_id
    if not pl_el_t.is_valid() and pl_tid.is_valid():
        var pl_tc = dm.arenas.types.resolve_canonical(pl_tid)
        if pl_tc.is_valid() and Int(pl_tc.raw) < Int(dm.arenas.types.count()):
            if case .meta_type(pl_mt_in) = dm.arenas.types.get(pl_tc).kind:
                pl_tc = dm.arenas.types.resolve_canonical(pl_mt_in)
        if pl_tc.is_valid() and Int(pl_tc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(pl_tc).kind:
                case .param_list_type(el_p2):
                    pl_el_t = el_p2
                case (.trait_type(_) | .trait_intersection(_) | .some_trait(_)):
                    pl_el_t = pl_tc
                case .param_decl_type(pd_pl):
                    var pd_pl_u = _unwrap_import_decl_safe(dm, pd_pl)
                    if dm.arenas.decls.is_valid_id(
                        pd_pl_u
                    ) and dm.arenas.decls.has_signature(pd_pl_u):
                        var pd_pl_t = dm.arenas.types.resolve_canonical(
                            dm.arenas.decls.get_signature(pd_pl_u).type_id
                        )
                        if pd_pl_t.is_valid() and Int(pd_pl_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(pd_pl_t).kind:
                                case .param_list_type(el_p3):
                                    pl_el_t = el_p3
                                case (
                                    .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                ):
                                    pl_el_t = pd_pl_t
                                case _:
                                    pass
                case .ref_pack(rp_pe_t, _, _):
                    var rp_pe_tc = rp_pe_t
                    if case .some(rp_res) = _check_pl_base_elem_conforms_tr(
                        dm,
                        diag,
                        eval_ctx,
                        rp_pe_tc,
                        trait_ref,
                        c_tid,
                        use_site,
                        collect_details,
                        enc_decl,
                        depth + 1,
                    ):
                        if rp_res.verdict == TriBool.yes:
                            return rp_res.copy()
                case .struct_type(_, tl_psp):
                    if not tl_psp.is_empty():
                        var tl_pv = dm.arenas.types.param_slice_view(tl_psp)
                        if (
                            len(tl_pv) > 0
                            and tl_pv[0].is_valid()
                            and Int(tl_pv[0].raw)
                            < len(dm.arenas.param_exprs.nodes)
                        ):
                            match dm.arenas.param_exprs.nodes[
                                Int(tl_pv[0].raw)
                            ]:
                                case .value(.type_val(tr_el)) | .value(
                                    .singleton_val(tr_el)
                                ) | .type_param(tr_el, _):
                                    pl_el_t = tr_el
                                case .param_decl_ref(tr_pd_r, _):
                                    var tr_pd_u = _unwrap_import_decl_safe(
                                        dm, tr_pd_r
                                    )
                                    if dm.arenas.decls.is_valid_id(tr_pd_u):
                                        var tr_pd_k = dm.arenas.decls.get_entry(
                                            tr_pd_u
                                        ).kind
                                        if tr_pd_k == DeclKind.trait_decl:
                                            var tr_ref_u = (
                                                dm.arenas.traits.intern_simple(
                                                    tr_pd_u
                                                )
                                            )
                                            pl_el_t = dm.arenas.types.intern(
                                                TypeKind.trait_type(tr_ref_u)
                                            )
                                        elif tr_pd_k == DeclKind.alias_decl:
                                            if not dm.arenas.decls.has_body(
                                                tr_pd_u
                                            ) and not dm.active_decls.contains(
                                                tr_pd_u
                                            ):
                                                try:
                                                    _ = dm.materialize_decl_body(
                                                        diag, tr_pd_u, use_site
                                                    )
                                                except:
                                                    pass
                                            if dm.arenas.decls.has_body(
                                                tr_pd_u
                                            ):
                                                if case .some(al_cv) = (
                                                    dm.arenas.decls.get_body(
                                                        tr_pd_u
                                                    ).comptime_value
                                                ):
                                                    if case .type_val(
                                                        al_t
                                                    ) = al_cv:
                                                        pl_el_t = al_t
                                                    elif case .singleton_val(
                                                        al_t
                                                    ) = al_cv:
                                                        pl_el_t = al_t
                                            if not pl_el_t.is_valid() and dm.arenas.decls.has_signature(
                                                tr_pd_u
                                            ):
                                                var al_st = dm.arenas.types.resolve_canonical(
                                                    dm.arenas.decls.get_signature(
                                                        tr_pd_u
                                                    ).type_id
                                                )
                                                if al_st.is_valid() and Int(
                                                    al_st.raw
                                                ) < Int(
                                                    dm.arenas.types.count()
                                                ):
                                                    if case .meta_type(
                                                        al_mt
                                                    ) = dm.arenas.types.get(
                                                        al_st
                                                    ).kind:
                                                        pl_el_t = al_mt
                                                    else:
                                                        pl_el_t = al_st
                                case _:
                                    pass
                case _:
                    pass
    if pl_el_t.is_valid():
        var pl_el_c = dm.arenas.types.resolve_canonical(pl_el_t)
        if pl_el_c.is_valid() and Int(pl_el_c.raw) < Int(
            dm.arenas.types.count()
        ):
            if case .meta_type(pl_el_mt) = dm.arenas.types.get(pl_el_c).kind:
                pl_el_c = dm.arenas.types.resolve_canonical(pl_el_mt)
        if (
            pl_el_c.is_valid()
            and pl_el_c != c_tid
            and pl_el_c != dm.arenas.types.type_type()
        ):
            var pl_res = _check_single_trait_conformance_sema(
                dm,
                diag,
                eval_ctx,
                pl_el_c,
                trait_ref,
                use_site,
                collect_details,
                enc_decl,
                depth + 1,
            )
            if pl_res.verdict == TriBool.yes:
                return pl_res^
    # Fallback for `param_list_val(AnyType, [*Ts, ...])` / `param_list_concat([*Ts, ...])`
    if not pl_slice_check.is_empty():
        var sl_els = dm.arenas.param_exprs._snapshot_args(pl_slice_check)
        if len(sl_els) > 0:
            var all_ok = True
            for si in range(len(sl_els)):
                var e_pe = sl_els[si]
                var e_ok = False
                if (
                    not pl_is_concat
                    and e_pe.is_valid()
                    and Int(e_pe.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    var e_tid = TypeId.INVALID
                    match dm.arenas.param_exprs.nodes[Int(e_pe.raw)]:
                        case .value(.type_val(etv)) | .value(
                            .singleton_val(etv)
                        ) | .type_param(etv, _):
                            e_tid = etv
                        case _:
                            pass
                    if e_tid.is_valid() and e_tid != c_tid:
                        var eq = _check_single_trait_conformance_sema(
                            dm,
                            diag,
                            eval_ctx,
                            e_tid,
                            trait_ref,
                            use_site,
                            collect_details,
                            enc_decl,
                            depth + 1,
                        )
                        if eq.verdict == TriBool.yes:
                            e_ok = True
                if not e_ok:
                    if case .some(sub_r) = _check_pl_base_elem_conforms_tr(
                        dm,
                        diag,
                        eval_ctx,
                        e_pe,
                        trait_ref,
                        c_tid,
                        use_site,
                        collect_details,
                        enc_decl,
                        depth + 1,
                    ):
                        if sub_r.verdict == TriBool.yes:
                            e_ok = True
                if not e_ok:
                    all_ok = False
                    break
            if all_ok:
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
    return None


def _check_single_trait_conformance_sema(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    target_tid: TypeId,
    trait_ref: TraitRefId,
    use_site: FileSpan,
    collect_details: Bool,
    enc_decl: DeclId = DeclId.INVALID,
    depth: Int = 0,
) -> ConformanceQueryResult:
    if depth > 16:
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    var c_tid = _unwrap_meta_tid(dm.arenas.types, target_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(dm.arenas.types.count()):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if dm.arenas.types.is_error_type(c_tid):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if not trait_ref.is_valid() or Int(trait_ref.raw) >= Int(
        dm.arenas.traits.count()
    ):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if _tr_simd_fails_indexer(dm, c_tid, trait_ref):
        return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
    # 0. Universal top trait (`AnyType`): every valid non-error type conforms.
    if not dm.arenas.traits.get(trait_ref).is_closure_trait:
        var top_td = _unwrap_import_decl_safe(
            dm, dm.arenas.traits.get(trait_ref).decl
        )
        if dm.arenas.std_symbols.has_trait_bit(
            top_td, StdSymbols.TRAIT_BIT_ANY_TYPE
        ):
            return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)

    # 1. Check WhereAssumptionSet bounds + eq-class refinement (MOCO-4308, MOCO-4355, MOCO-3531)
    var inliner = ApplyInlinerMemo()
    var t_val_expr = dm.arenas.param_exprs.make_type(c_tid)
    var direct_assump = eval_ctx.assumptions.conforms_under_assumptions(
        t_val_expr, trait_ref, dm.arenas.traits
    )
    if direct_assump != TriBool.unknown:
        return ConformanceQueryResult(direct_assump, SliceSpan.EMPTY)
    if eval_ctx.assumptions.has_assumptions():
        var struct_assump = _check_struct_conforms_via_assumptions(
            c_tid,
            trait_ref,
            eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.traits,
            dm.arenas.decls,
        )
        if struct_assump != TriBool.unknown:
            return ConformanceQueryResult(struct_assump, SliceSpan.EMPTY)
    var c_kind_0 = dm.arenas.types.get(c_tid).kind
    if case .param_decl_type(pd_a) = c_kind_0:
        var pd_expr = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(pd_a, dm.arenas.types.type_type())
        )
        var pd_assump = eval_ctx.assumptions.conforms_under_assumptions(
            pd_expr, trait_ref, dm.arenas.traits
        )
        if pd_assump != TriBool.unknown:
            return ConformanceQueryResult(pd_assump, SliceSpan.EMPTY)
        if dm.arenas.decls.is_valid_id(pd_a) and dm.arenas.decls.has_signature(
            pd_a
        ):
            var pd_sig_t = dm.arenas.decls.get_signature(pd_a).type_id
            if pd_sig_t.is_valid():
                var pd_expr_sig = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd_a, pd_sig_t)
                )
                var pd_sig_assump = (
                    eval_ctx.assumptions.conforms_under_assumptions(
                        pd_expr_sig, trait_ref, dm.arenas.traits
                    )
                )
                if pd_sig_assump != TriBool.unknown:
                    return ConformanceQueryResult(
                        pd_sig_assump, SliceSpan.EMPTY
                    )
        if eval_ctx.assumptions.has_assumptions():
            var pd_parent = dm.arenas.decls.get_entry(pd_a).parent_decl if (
                dm.arenas.decls.is_valid_id(pd_a)
            ) else DeclId.INVALID
            var pd_parent_kind = dm.arenas.decls.get_entry(pd_parent).kind if (
                dm.arenas.decls.is_valid_id(pd_parent)
            ) else DeclKind.var_decl
            var pd_parent_is_type = (
                pd_parent_kind == DeclKind.struct_decl
                or pd_parent_kind == DeclKind.enum_decl
                or pd_parent_kind == DeclKind.union_decl
                or pd_parent_kind == DeclKind.trait_decl
            )
            var expected_depth = -1
            if dm.arenas.decls.is_valid_id(enc_decl):
                if pd_parent == enc_decl:
                    expected_depth = 0
                elif (
                    pd_parent_is_type
                    and dm.arenas.decls.get_entry(enc_decl).kind
                    == DeclKind.fn_decl
                    and _unwrap_import_decl_safe(
                        dm, dm.arenas.decls.get_entry(enc_decl).parent_decl
                    )
                    == pd_parent
                ):
                    expected_depth = 1
            else:
                if pd_parent_kind == DeclKind.fn_decl:
                    expected_depth = 0
                elif pd_parent_is_type:
                    expected_depth = 1
            var pd_idx_in_parent = -1
            if dm.arenas.decls.is_valid_id(
                pd_parent
            ) and dm.arenas.decls.has_signature(pd_parent):
                var pp_v = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(pd_parent).param_decls
                )
                for ppi in range(len(pp_v)):
                    if pp_v[ppi] == pd_a:
                        pd_idx_in_parent = ppi
                        break
            var alias_to_pd = Set[DeclId]()
            var alias_syms_to_pd = Set[UInt32]()
            if (
                pd_parent_is_type
                and dm.arenas.decls.is_valid_id(pd_parent)
                and dm.arenas.decls.has_signature(pd_parent)
            ):
                var pm_sc = dm.arenas.decls.get_signature(
                    pd_parent
                ).members_scope
                if pm_sc.is_valid() and Int(pm_sc.raw) < Int(
                    dm.arenas.scopes.count()
                ):
                    var pm_decls = List[DeclId]()
                    for b_ent in dm.arenas.scopes._scopes[
                        Int(pm_sc.raw)
                    ].bindings.items():
                        for pmi in range(len(b_ent.value)):
                            pm_decls.append(b_ent.value[pmi])
                    for pmi in range(len(pm_decls)):
                        var ad = pm_decls[pmi]
                        if (
                            not dm.arenas.decls.is_valid_id(ad)
                            or dm.arenas.decls.get_entry(ad).kind
                            != DeclKind.alias_decl
                        ):
                            continue
                        var ad_sym = dm.arenas.decls.get_entry(ad).name_sym
                        if not dm.arenas.decls.has_body(
                            ad
                        ) and not dm.active_decls.contains(ad):
                            try:
                                _ = dm.materialize_decl_body(diag, ad, use_site)
                            except:
                                pass
                        var ad_maps_pd = False
                        if dm.arenas.decls.has_body(ad):
                            if case .some(acv_b) = dm.arenas.decls.get_body(
                                ad
                            ).comptime_value:
                                match acv_b:
                                    case .type_val(atv_b) | .singleton_val(
                                        atv_b
                                    ):
                                        var atc_b = (
                                            dm.arenas.types.resolve_canonical(
                                                atv_b
                                            )
                                        )
                                        if atc_b.is_valid() and Int(
                                            atc_b.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                atc_b
                                            ).kind:
                                                case .param_decl_type(ap_b):
                                                    if ap_b == pd_a:
                                                        ad_maps_pd = True
                                                case .type_projection(
                                                    _, ap_md, _
                                                ):
                                                    if ap_md == pd_a:
                                                        ad_maps_pd = True
                                                case _:
                                                    pass
                                    case _:
                                        pass
                        if not ad_maps_pd and dm.arenas.decls.has_signature(ad):
                            var ast_b = _unwrap_meta_tid(
                                dm.arenas.types,
                                dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(ad).type_id
                                ),
                            )
                            if ast_b.is_valid() and Int(ast_b.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(ast_b).kind:
                                    case .param_decl_type(ap_b2):
                                        if ap_b2 == pd_a:
                                            ad_maps_pd = True
                                    case .type_projection(_, ap_md2, _):
                                        if ap_md2 == pd_a:
                                            ad_maps_pd = True
                                    case _:
                                        pass
                        if ad_maps_pd:
                            alias_to_pd.add(ad)
                            if ad_sym != 0:
                                alias_syms_to_pd.add(ad_sym)
            var matched_keys = List[ParamExprId]()
            for tb_ent in eval_ctx.assumptions.trait_bounds.items():
                var kpe = tb_ent.key
                if kpe.is_valid() and Int(kpe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(kpe.raw)]:
                        case .param_decl_ref(k_pd, _):
                            if k_pd == pd_a or k_pd in alias_to_pd:
                                matched_keys.append(kpe)
                        case .struct_extract_named(_, k_msym, _):
                            if k_msym in alias_syms_to_pd:
                                matched_keys.append(kpe)
                        case .param_index_ref(k_d, k_idx, _):
                            if (
                                expected_depth >= 0
                                and Int(k_d) == expected_depth
                                and pd_idx_in_parent >= 0
                                and Int(k_idx) == pd_idx_in_parent
                            ):
                                matched_keys.append(kpe)
                        case .value(.type_val(k_tv)) | .type_param(k_tv, _):
                            var k_tc = dm.arenas.types.resolve_canonical(k_tv)
                            if k_tc.is_valid() and Int(k_tc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(k_tc).kind:
                                    case .param_decl_type(k_pd2):
                                        if (
                                            k_pd2 == pd_a
                                            or k_pd2 in alias_to_pd
                                        ):
                                            matched_keys.append(kpe)
                                    case .type_projection(_, k_md2, _):
                                        if (
                                            k_md2 == pd_a
                                            or k_md2 in alias_to_pd
                                        ):
                                            matched_keys.append(kpe)
                                    case .param_index_type(k_d2, k_idx2):
                                        if (
                                            expected_depth >= 0
                                            and Int(k_d2) == expected_depth
                                            and pd_idx_in_parent >= 0
                                            and Int(k_idx2) == pd_idx_in_parent
                                        ):
                                            matched_keys.append(kpe)
                                    case _:
                                        pass
                        case _:
                            pass
            for mki in range(len(matched_keys)):
                var m_tr_set = eval_ctx.assumptions.effective_trait_bounds(
                    matched_keys[mki], dm.arenas.traits
                )
                for m_tr in m_tr_set:
                    if _trait_ref_implies_target(
                        dm, diag, m_tr, trait_ref, use_site
                    ):
                        return ConformanceQueryResult(
                            TriBool.yes, SliceSpan.EMPTY
                        )
    elif case .param_index_type(d_a, i_a) = c_kind_0:
        var pi_expr = dm.arenas.param_exprs.intern(
            ParamExprNode.param_index_ref(d_a, i_a, dm.arenas.types.type_type())
        )
        var pi_assump = eval_ctx.assumptions.conforms_under_assumptions(
            pi_expr, trait_ref, dm.arenas.traits
        )
        if pi_assump != TriBool.unknown:
            return ConformanceQueryResult(pi_assump, SliceSpan.EMPTY)

    var ref_res = refine_type_with_assumptions(
        c_tid,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.traits,
    )
    var eff_bounds = ref_res[1].copy()
    for bi in range(len(eff_bounds)):
        var btr = eff_bounds[bi]
        if _trait_ref_implies_target(dm, diag, btr, trait_ref, use_site):
            return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)

    var refined_tid = dm.arenas.types.resolve_canonical(ref_res[0])
    if refined_tid != c_tid:
        return _check_single_trait_conformance_sema(
            dm,
            diag,
            eval_ctx,
            refined_tid,
            trait_ref,
            use_site,
            collect_details,
            enc_decl,
            depth + 1,
        )

    var tkind = dm.arenas.types.get(c_tid).kind

    # 2. Declared trait bound on param_decl_type (MOCO-4308)
    if case .param_decl_type(pd) = tkind:
        if dm.arenas.decls.is_valid_id(pd) and dm.arenas.decls.has_signature(
            pd
        ):
            var ptid = _unwrap_meta_tid(
                dm.arenas.types, dm.arenas.decls.get_signature(pd).type_id
            )
            if ptid.is_valid() and ptid != c_tid:
                var p_res = _check_single_trait_conformance_sema(
                    dm,
                    diag,
                    eval_ctx,
                    ptid,
                    trait_ref,
                    use_site,
                    collect_details,
                    enc_decl,
                    depth + 1,
                )
                if p_res.verdict == TriBool.yes:
                    return p_res^
        # Still check WhereAssumptionSet directly via propositions
        var a_only = check_conformance_with_assumptions(
            c_tid,
            trait_ref,
            eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            dm.arenas.conformances,
            dm.arenas.constraints,
            dm.arenas.decls,
            inliner,
            diag,
            use_site,
        )
        return ConformanceQueryResult(a_only, SliceSpan.EMPTY)

    # 3. Trait / intersection / Some[Trait] target
    if case .trait_type(self_tr) = tkind:
        if _trait_ref_implies_target(dm, diag, self_tr, trait_ref, use_site):
            return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
        if (
            depth < 8
            and self_tr.is_valid()
            and Int(self_tr.raw) < Int(dm.arenas.traits.count())
        ):
            var self_tr_d = _unwrap_import_decl_safe(
                dm, dm.arenas.traits.get(self_tr).decl
            )
            if (
                dm.arenas.decls.is_valid_id(self_tr_d)
                and dm.arenas.decls.get_entry(self_tr_d).kind
                == DeclKind.alias_decl
            ):
                if not dm.arenas.decls.has_body(
                    self_tr_d
                ) and not dm.active_decls.contains(self_tr_d):
                    try:
                        _ = dm.materialize_decl_body(diag, self_tr_d, use_site)
                    except:
                        pass
                var exp_tr_t = TypeId.INVALID
                if dm.arenas.decls.has_body(self_tr_d):
                    if case .some(tr_al_cv) = dm.arenas.decls.get_body(
                        self_tr_d
                    ).comptime_value:
                        if case .type_val(al_t2) = tr_al_cv:
                            exp_tr_t = al_t2
                        elif case .singleton_val(al_t2) = tr_al_cv:
                            exp_tr_t = al_t2
                if not exp_tr_t.is_valid() and dm.arenas.decls.has_signature(
                    self_tr_d
                ):
                    var al_st2 = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(self_tr_d).type_id
                    )
                    if al_st2.is_valid() and Int(al_st2.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .meta_type(al_mt2) = dm.arenas.types.get(
                            al_st2
                        ).kind:
                            exp_tr_t = al_mt2
                if exp_tr_t.is_valid() and exp_tr_t != c_tid:
                    return _check_single_trait_conformance_sema(
                        dm,
                        diag,
                        eval_ctx,
                        exp_tr_t,
                        trait_ref,
                        use_site,
                        collect_details,
                        enc_decl,
                        depth + 1,
                    )
        return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
    if case .trait_intersection(tspan) = tkind:
        var tv = dm.arenas.types.trait_ref_slice_view(tspan)
        var tlist_i = List[TraitRefId](capacity=len(tv))
        for i in range(len(tv)):
            tlist_i.append(tv[i])
        for i in range(len(tlist_i)):
            if _trait_ref_implies_target(
                dm, diag, tlist_i[i], trait_ref, use_site
            ):
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
        return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
    if case .some_trait(inner_t) = tkind:
        return _check_single_trait_conformance_sema(
            dm,
            diag,
            eval_ctx,
            inner_t,
            trait_ref,
            use_site,
            collect_details,
            enc_decl,
            depth + 1,
        )
    if case .fn_type(_, _, _, f_midx) = tkind:
        if dm.arenas.traits.get(trait_ref).is_closure_trait:
            var ct_exp_ft = _extract_closure_trait_fn_tid_tr(dm, trait_ref)
            if ct_exp_ft.is_valid():
                if _fn_type_satisfies_closure_trait_tr(
                    dm, eval_ctx, c_tid, ct_exp_ft
                ):
                    return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
                return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
        var is_thin_fn = False
        if dm.arenas.types.has_fn_metadata(f_midx):
            is_thin_fn = dm.arenas.types.fn_metadata(f_midx).is_thin
        if not dm.arenas.traits.get(trait_ref).is_closure_trait:
            var td_fn = _unwrap_import_decl_safe(
                dm, dm.arenas.traits.get(trait_ref).decl
            )
            var t_bit_fn = dm.arenas.std_symbols.trait_bit(td_fn)
            comptime FN_BASE_BITS: UInt64 = (
                StdSymbols.TRAIT_BIT_ANY_TYPE | StdSymbols.TRAIT_BIT_DEINITABLE
            )
            comptime THIN_FN_BITS: UInt64 = (
                StdSymbols.TRAIT_BIT_MOVABLE
                | StdSymbols.TRAIT_BIT_COPYABLE
                | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
                | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
            )
            if (t_bit_fn & FN_BASE_BITS) != 0 or (
                is_thin_fn and (t_bit_fn & THIN_FN_BITS) != 0
            ):
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
    if case .generator_type(_, _, _) = tkind:
        if dm.arenas.traits.get(trait_ref).is_closure_trait:
            var ct_exp_ft = _extract_closure_trait_fn_tid_tr(dm, trait_ref)
            if ct_exp_ft.is_valid() and _unpack_fn_sig_tr(dm, c_tid):
                if _fn_type_satisfies_closure_trait_tr(
                    dm, eval_ctx, c_tid, ct_exp_ft
                ):
                    return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
                return ConformanceQueryResult(TriBool.no, SliceSpan.EMPTY)
    if case .type_projection(tp_base, tp_md, tp_pe) = tkind:
        if dm.arenas.decls.is_valid_id(tp_md) and dm.arenas.decls.has_signature(
            tp_md
        ):
            var tp_tid = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(tp_md).type_id
            )
            var tp_hops = 0
            while (
                tp_hops < 4
                and tp_tid.is_valid()
                and Int(tp_tid.raw) < Int(dm.arenas.types.count())
            ):
                tp_hops += 1
                var tptk = dm.arenas.types.get(tp_tid).kind
                if case .generator_type(_, gb_tp, _) = tptk:
                    tp_tid = dm.arenas.types.resolve_canonical(gb_tp)
                elif case .meta_type(mi_tp) = tptk:
                    tp_tid = dm.arenas.types.resolve_canonical(mi_tp)
                elif case .param_list_type(pl_tp) = tptk:
                    tp_tid = dm.arenas.types.resolve_canonical(pl_tp)
                else:
                    break
            # Substitute enclosing struct parameter bindings from `tp_base`
            # (e.g. `VariadicPack[_, _, element_trait=IterableOwned, *Ts].Ts[idx]`
            # where `Ts` has element bound `element_trait`).
            if tp_base.is_valid() and Int(tp_base.raw) < Int(
                dm.arenas.types.count()
            ):
                var tpb_c = dm.arenas.types.resolve_canonical(tp_base)
                if tpb_c.is_valid() and Int(tpb_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .ref_type(tpb_rin, _, _) = dm.arenas.types.get(
                        tpb_c
                    ).kind:
                        tpb_c = dm.arenas.types.resolve_canonical(tpb_rin)
                if tpb_c.is_valid() and Int(tpb_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if (
                        not tp_tid.is_valid()
                        or tp_tid == dm.arenas.types.type_type()
                    ):
                        if case .param_decl_type(
                            tpb_pd_v
                        ) = dm.arenas.types.get(tpb_c).kind:
                            var tpb_pd_u = _unwrap_import_decl_safe(
                                dm, tpb_pd_v
                            )
                            if dm.arenas.decls.is_valid_id(
                                tpb_pd_u
                            ) and dm.arenas.decls.has_signature(tpb_pd_u):
                                var tpb_pt = dm.arenas.types.resolve_canonical(
                                    dm.arenas.decls.get_signature(
                                        tpb_pd_u
                                    ).type_id
                                )
                                if tpb_pt.is_valid() and Int(tpb_pt.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .param_list_type(tpb_pel) = (
                                        dm.arenas.types.get(tpb_pt).kind
                                    ):
                                        tp_tid = (
                                            dm.arenas.types.resolve_canonical(
                                                tpb_pel
                                            )
                                        )
                    if case .struct_type(
                        tpb_sd_r, tpb_psp
                    ) = dm.arenas.types.get(tpb_c).kind:
                        var tpb_psp_c = tpb_psp
                        var tpb_sd = _unwrap_import_decl_safe(dm, tpb_sd_r)
                        if (
                            dm.arenas.decls.is_valid_id(tpb_sd)
                            and dm.arenas.decls.has_signature(tpb_sd)
                            and not tpb_psp_c.is_empty()
                        ):
                            var tpb_pds = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(
                                    tpb_sd
                                ).param_decls
                            )
                            var tpb_pv = dm.arenas.types.param_slice_view(
                                tpb_psp_c
                            )
                            var sub_tp_tid = TypeId.INVALID
                            if tp_tid.is_valid() and Int(tp_tid.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(tp_tid).kind:
                                    case .param_decl_type(epd_b):
                                        for pi_b in range(
                                            min(len(tpb_pds), len(tpb_pv))
                                        ):
                                            if tpb_pds[pi_b] == epd_b:
                                                var bp_u = tpb_pv[pi_b]
                                                if bp_u.is_valid() and Int(
                                                    bp_u.raw
                                                ) < len(
                                                    dm.arenas.param_exprs.nodes
                                                ):
                                                    match dm.arenas.param_exprs.nodes[
                                                        Int(bp_u.raw)
                                                    ]:
                                                        case .value(
                                                            .type_val(btv)
                                                        ) | .value(
                                                            .singleton_val(btv)
                                                        ) | .type_param(
                                                            btv, _
                                                        ):
                                                            sub_tp_tid = btv
                                                        case _:
                                                            pass
                                                break
                                    case .param_index_type(_, epi_b):
                                        if Int(epi_b) < len(tpb_pv):
                                            var bp_u2 = tpb_pv[Int(epi_b)]
                                            if bp_u2.is_valid() and Int(
                                                bp_u2.raw
                                            ) < len(
                                                dm.arenas.param_exprs.nodes
                                            ):
                                                match dm.arenas.param_exprs.nodes[
                                                    Int(bp_u2.raw)
                                                ]:
                                                    case .value(
                                                        .type_val(btv2)
                                                    ) | .value(
                                                        .singleton_val(btv2)
                                                    ) | .type_param(
                                                        btv2, _
                                                    ):
                                                        sub_tp_tid = btv2
                                                    case _:
                                                        pass
                                    case _:
                                        pass
                            if not sub_tp_tid.is_valid():
                                for pi_b2 in range(
                                    min(len(tpb_pds), len(tpb_pv))
                                ):
                                    if tpb_pds[pi_b2] == tp_md:
                                        var mp_u = tpb_pv[pi_b2]
                                        if mp_u.is_valid() and Int(
                                            mp_u.raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            var mpt_c = TypeId.INVALID
                                            match dm.arenas.param_exprs.nodes[
                                                Int(mp_u.raw)
                                            ]:
                                                case .param_decl_ref(
                                                    mpd_b, mpt_b
                                                ):
                                                    mpt_c = mpt_b
                                                    if (
                                                        (
                                                            not mpt_c.is_valid()
                                                            or mpt_c
                                                            == dm.arenas.types.type_type()
                                                        )
                                                        and dm.arenas.decls.is_valid_id(
                                                            mpd_b
                                                        )
                                                        and dm.arenas.decls.has_signature(
                                                            mpd_b
                                                        )
                                                    ):
                                                        mpt_c = dm.arenas.decls.get_signature(
                                                            mpd_b
                                                        ).type_id
                                                case .param_index_ref(
                                                    _, _, mpt_b
                                                ):
                                                    mpt_c = mpt_b
                                                case .value(
                                                    .param_list_val(mel_b, _)
                                                ):
                                                    sub_tp_tid = mel_b
                                                case _:
                                                    pass
                                            if (
                                                not sub_tp_tid.is_valid()
                                                and mpt_c.is_valid()
                                            ):
                                                var mpt_can = dm.arenas.types.resolve_canonical(
                                                    mpt_c
                                                )
                                                if mpt_can.is_valid() and Int(
                                                    mpt_can.raw
                                                ) < Int(
                                                    dm.arenas.types.count()
                                                ):
                                                    match dm.arenas.types.get(
                                                        mpt_can
                                                    ).kind:
                                                        case .param_list_type(
                                                            mel_b2
                                                        ):
                                                            sub_tp_tid = mel_b2
                                                        case (
                                                            .trait_type(_)
                                                            | .trait_intersection(
                                                                _
                                                            )
                                                            | .some_trait(_)
                                                        ):
                                                            sub_tp_tid = mpt_can
                                                        case _:
                                                            pass
                                        break
                            if sub_tp_tid.is_valid():
                                tp_tid = dm.arenas.types.resolve_canonical(
                                    sub_tp_tid
                                )
            if (
                tp_tid.is_valid()
                and tp_tid != c_tid
                and tp_tid != dm.arenas.types.type_type()
            ):
                var tp_res = _check_single_trait_conformance_sema(
                    dm,
                    diag,
                    eval_ctx,
                    tp_tid,
                    trait_ref,
                    use_site,
                    collect_details,
                    enc_decl,
                    depth + 1,
                )
                if tp_res.verdict == TriBool.yes:
                    return tp_res^
        if tp_pe.is_valid() and Int(tp_pe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            var pl_pe = tp_pe
            if case .value(.symbolic_param_expr(spe_tp)) = (
                dm.arenas.param_exprs.nodes[Int(pl_pe.raw)]
            ):
                if spe_tp.is_valid() and Int(spe_tp.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    pl_pe = spe_tp
            if case .param_list_get(pl_base_p, _, pl_rt_p) = (
                dm.arenas.param_exprs.nodes[Int(pl_pe.raw)]
            ):
                var pl_base_c = pl_base_p
                var pl_rt_c = pl_rt_p
                var pl_assump = _check_pl_get_trait_assumptions_tr(
                    dm, diag, eval_ctx, pl_pe, trait_ref, enc_decl, use_site
                )
                if pl_assump != TriBool.unknown:
                    return ConformanceQueryResult(pl_assump, SliceSpan.EMPTY)
                if pl_rt_c.is_valid():
                    var pl_rtc = dm.arenas.types.resolve_canonical(pl_rt_c)
                    if (
                        pl_rtc.is_valid()
                        and pl_rtc != c_tid
                        and pl_rtc != dm.arenas.types.type_type()
                    ):
                        var pr_res = _check_single_trait_conformance_sema(
                            dm,
                            diag,
                            eval_ctx,
                            pl_rtc,
                            trait_ref,
                            use_site,
                            collect_details,
                            enc_decl,
                            depth + 1,
                        )
                        if pr_res.verdict == TriBool.yes:
                            return pr_res^
                if case .some(pl_res_h) = _check_pl_base_elem_conforms_tr(
                    dm,
                    diag,
                    eval_ctx,
                    pl_base_c,
                    trait_ref,
                    c_tid,
                    use_site,
                    collect_details,
                    enc_decl,
                    depth + 1,
                ):
                    return pl_res_h.copy()
                if dm.arenas.decls.is_valid_id(tp_md):
                    var tp_md_el = (
                        _extract_typelist_alias_elem_bound_from_ast_tr(
                            dm, diag, _unwrap_import_decl_safe(dm, tp_md)
                        )
                    )
                    if (
                        tp_md_el.is_valid()
                        and tp_md_el != c_tid
                        and tp_md_el != dm.arenas.types.type_type()
                    ):
                        var md_el_res = _check_single_trait_conformance_sema(
                            dm,
                            diag,
                            eval_ctx,
                            tp_md_el,
                            trait_ref,
                            use_site,
                            collect_details,
                            enc_decl,
                            depth + 1,
                        )
                        if md_el_res.verdict == TriBool.yes:
                            return md_el_res^
    if case .type_type() = tkind:
        var req_td = _unwrap_import_decl_safe(
            dm, dm.arenas.traits.get(trait_ref).decl
        )
        if dm.arenas.decls.is_valid_id(req_td):
            if dm.arenas.decls.get_entry(
                req_td
            ).source_kind != DeclOriginSource.mojo_source and dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                req_td,
                dm.arenas.decls,
                dm.arenas.interner,
                StdSymbols.TRAIT_BIT_ANY_TYPE,
            ):
                return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)

    # 4. Raw MLIR / non-struct types -> delegate to __MLIRType (06 §1.2 #4)
    if _is_raw_mlir_type_kind(tkind):
        var t_scope = dm.pg.top_level_scope
        var mlir_decl_opt = _lookup_stdlib_struct_decl(
            dm, diag, t_scope, "__MLIRType", use_site
        )
        if case .some(md) = mlir_decl_opt:
            var mlir_tid = dm.arenas.types.intern(
                TypeKind.struct_type(md, SliceSpan.EMPTY)
            )
            return _check_single_trait_conformance_sema(
                dm,
                diag,
                eval_ctx,
                mlir_tid,
                trait_ref,
                use_site,
                collect_details,
                enc_decl,
                depth + 1,
            )
        var any_opt = _lookup_stdlib_trait_ref(
            dm, diag, t_scope, "AnyType", use_site
        )
        if any_opt and any_opt.value() == trait_ref:
            return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
        if trait_ref.is_valid() and Int(trait_ref.raw) < Int(
            dm.arenas.traits.count()
        ):
            var tr_d_m = dm.arenas.traits.get(trait_ref).decl
            if dm.arenas.decls.is_valid_id(tr_d_m):
                var tr_bits_m = (
                    StdSymbols.TRAIT_BIT_ANY_TYPE
                    | StdSymbols.TRAIT_BIT_MOVABLE
                    | StdSymbols.TRAIT_BIT_COPYABLE
                    | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                    | StdSymbols.TRAIT_BIT_DEINITABLE
                    | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
                    | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
                )
                if dm.arenas.std_symbols.has_trait_bit_or_unmounted_mock(
                    tr_d_m,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    tr_bits_m,
                ):
                    return ConformanceQueryResult(TriBool.yes, SliceSpan.EMPTY)
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    # 5. Nominal struct / fn_literal
    var target_decl: DeclId
    var param_args = List[ParamExprId]()
    if case .struct_type(sd_raw, pspan) = tkind:
        target_decl = _unwrap_import_decl_safe(dm, sd_raw)
        var pv = dm.arenas.types.param_slice_view(pspan)
        for i in range(len(pv)):
            param_args.append(pv[i])
        normalize_conformance_param_args(
            target_decl,
            param_args,
            dm.arenas.decls,
            dm.arenas.types,
            dm.arenas.param_exprs,
        )
    elif case .fn_literal(fd_raw, pspan) = tkind:
        target_decl = _unwrap_import_decl_safe(dm, fd_raw)
        var pv = dm.arenas.types.param_slice_view(pspan)
        for i in range(len(pv)):
            param_args.append(pv[i])
    else:
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    if not dm.arenas.decls.is_valid_id(target_decl):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    var target_is_erroneous = dm.arenas.decls.get_entry(
        target_decl
    ).is_erroneous
    var has_caller_assumptions = eval_ctx.assumptions.has_assumptions() or (
        len(eval_ctx.frames) > 0
        and _type_depends_on_eval_frames_tr(dm, eval_ctx, c_tid)
    )
    var cache_key = ConformanceCacheKey(target_decl, trait_ref, c_tid)
    if not collect_details and not target_is_erroneous:
        if not has_caller_assumptions:
            if case .some(cached) = dm.arenas.conformances.cache.find(
                cache_key
            ):
                return ConformanceQueryResult(cached, SliceSpan.EMPTY)
        else:
            if case .some(local_cached) = eval_ctx.lookup_local_conf(
                target_decl, trait_ref, c_tid
            ):
                return ConformanceQueryResult(local_cached, SliceSpan.EMPTY)

    _ = register_struct_and_injected_conformances(
        dm, diag, eval_ctx, inliner, target_decl, use_site
    )
    if dm.arenas.decls.get_entry(target_decl).is_erroneous:
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)
    if not dm.arenas.decls.has_signature(target_decl):
        return ConformanceQueryResult(TriBool.unknown, SliceSpan.EMPTY)

    # Enforce MOCO-522 orphan rule on extensions (direct + inherited via derived trait module)
    var orphan_exts_list = collect_orphan_extensions(
        dm, diag, target_decl, trait_ref
    )
    var seen_orphan_cands = Set[DeclId]()
    var saw_erroneous_extension = False
    for ei in range(len(orphan_exts_list)):
        var ed = orphan_exts_list[ei]
        seen_orphan_cands.add(ed)
        if case .some(_) = validate_extension_decl(dm, diag, ed, use_site):
            saw_erroneous_extension = True
        if dm.arenas.decls.get_entry(ed).is_erroneous:
            saw_erroneous_extension = True

    var target_name_sym = dm.arenas.decls.get_entry(target_decl).name_sym
    var extra_ext_cands = List[DeclId]()
    for kv in dm.source_extension_table.items():
        if kv.key[1] != target_name_sym:
            continue
        var ext_list = kv.value.copy()
        for ei in range(len(ext_list)):
            var ed = ext_list[ei]
            if ed not in seen_orphan_cands and _extension_matches_target(
                dm, diag, ed, target_decl
            ):
                seen_orphan_cands.add(ed)
                extra_ext_cands.append(ed)
    for ei in range(len(extra_ext_cands)):
        var ed = extra_ext_cands[ei]
        if not dm.arenas.decls.has_signature(
            ed
        ) and not dm.active_decls.contains(ed):
            try:
                _ = dm.resolve_decl_signature(diag, ed, use_site)
            except:
                pass
        if not dm.arenas.decls.has_signature(ed):
            continue
        var esig = dm.arenas.decls.get_signature(ed).copy()
        var ecs_v = dm.arenas.decls.conformance_specs_view(esig.conformances)
        var ecs = List[ConformanceSpec](capacity=len(ecs_v))
        for si in range(len(ecs_v)):
            ecs.append(ecs_v[si])
        var eligible_for_query = False
        for si in range(len(ecs)):
            var sp = ecs[si]
            if sp.is_negated:
                continue
            var matches_q = sp.trait_ref == trait_ref
            if (
                not matches_q
                and sp.trait_ref.is_valid()
                and Int(sp.trait_ref.raw) < Int(dm.arenas.traits.count())
            ):
                if _trait_ref_implies_target(
                    dm, diag, sp.trait_ref, trait_ref, use_site
                ):
                    matches_q = True
            if matches_q and _is_extension_orphan_eligible(
                dm, target_decl, sp.trait_ref, ed
            ):
                eligible_for_query = True
                break
        if eligible_for_query:
            if case .some(_) = validate_extension_decl(dm, diag, ed, use_site):
                saw_erroneous_extension = True
            if dm.arenas.decls.get_entry(ed).is_erroneous:
                saw_erroneous_extension = True

    target_is_erroneous = dm.arenas.decls.get_entry(target_decl).is_erroneous

    var conf_ids = dm.arenas.conformances.conformances_for_target(target_decl)
    var verdict = TriBool.no
    var saw_unknown = False
    var failing_cids = List[ConstraintId]()

    for ci in range(len(conf_ids)):
        var rec = dm.arenas.conformances.get(conf_ids[ci]).copy()
        if rec.is_erroneous:
            continue
        if rec.source_kind == ConformanceSourceKind.extension_decl:
            if not _is_extension_orphan_eligible(
                dm, target_decl, rec.spec.trait_ref, rec.source_decl
            ):
                continue
            if (
                dm.arenas.decls.is_valid_id(rec.source_decl)
                and dm.arenas.decls.get_entry(rec.source_decl).is_erroneous
            ):
                saw_erroneous_extension = True
                continue

        var matches_trait = rec.spec.trait_ref == trait_ref
        if not matches_trait and not rec.spec.is_negated:
            if rec.spec.trait_ref.is_valid() and Int(
                rec.spec.trait_ref.raw
            ) < Int(dm.arenas.traits.count()):
                if _trait_ref_implies_target(
                    dm, diag, rec.spec.trait_ref, trait_ref, use_site
                ):
                    matches_trait = True
        if not matches_trait:
            continue

        var cond_verdict = TriBool.yes
        if rec.spec.condition.is_valid() and dm.arenas.constraints.is_valid_id(
            rec.spec.condition
        ):
            var cond_prop = dm.arenas.constraints.get(
                rec.spec.condition
            ).proposition
            var eff_param_args = param_args.copy()
            if len(eff_param_args) > 0 and dm.arenas.decls.has_signature(
                target_decl
            ):
                var tsig_cc = dm.arenas.decls.get_signature(target_decl).copy()
                var tp_decls_cc = dm.arenas.decls.decl_ids_view(
                    tsig_cc.param_decls
                )
                var tp_sp_cc = dm.arenas.decls.get_param_specs(target_decl)
                var tp_specs_cc = List[FnParamSpec]()
                if not tp_sp_cc.is_empty():
                    var tpv_cc = dm.arenas.types.fn_param_slice_view(tp_sp_cc)
                    for tpi in range(len(tpv_cc)):
                        tp_specs_cc.append(tpv_cc[tpi])
                var n_cc = max(
                    max(len(tp_decls_cc), len(eff_param_args)), len(tp_specs_cc)
                )
                if len(tp_specs_cc) > 0 and len(eff_param_args) < n_cc:
                    var aligned_cc = List[ParamExprId](capacity=n_cc)
                    for _ in range(n_cc):
                        aligned_cc.append(ParamExprId.INVALID)
                    var use_exp_cc = False
                    var exp_idxs_cc = List[Int]()
                    if tp_specs_cc[0].passing == PassingKind.infer_only:
                        for si_cc in range(len(tp_specs_cc)):
                            if (
                                tp_specs_cc[si_cc].passing
                                != PassingKind.infer_only
                            ):
                                exp_idxs_cc.append(si_cc)
                        if len(exp_idxs_cc) > 0 and len(eff_param_args) <= len(
                            exp_idxs_cc
                        ):
                            var s0_t = dm.arenas.types.resolve_canonical(
                                tp_specs_cc[0].type_id
                            )
                            var s0_is_ty = False
                            if s0_t.is_valid() and Int(s0_t.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(s0_t).kind:
                                    case (
                                        .type_type()
                                        | .trait_type(_)
                                        | .trait_intersection(_)
                                        | .meta_type(_)
                                        | .some_trait(_)
                                    ):
                                        s0_is_ty = True
                                    case _:
                                        pass
                            var e0_t = dm.arenas.types.resolve_canonical(
                                tp_specs_cc[exp_idxs_cc[0]].type_id
                            )
                            var e0_is_ty = False
                            if e0_t.is_valid() and Int(e0_t.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(e0_t).kind:
                                    case (
                                        .type_type()
                                        | .trait_type(_)
                                        | .trait_intersection(_)
                                        | .meta_type(_)
                                        | .some_trait(_)
                                    ):
                                        e0_is_ty = True
                                    case _:
                                        pass
                            var a0_is_ty = False
                            var a0_pe = eff_param_args[0]
                            if a0_pe.is_valid() and Int(a0_pe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(a0_pe.raw)
                                ]:
                                    case (
                                        .value(.type_val(_))
                                        | .value(.singleton_val(_))
                                        | .type_param(_, _)
                                    ):
                                        a0_is_ty = True
                                    case _:
                                        pass
                            if not s0_is_ty and e0_is_ty and a0_is_ty:
                                use_exp_cc = True
                    for j_cc in range(len(eff_param_args)):
                        var ti_cc = exp_idxs_cc[j_cc] if use_exp_cc else j_cc
                        if (
                            ti_cc < len(aligned_cc)
                            and eff_param_args[j_cc].is_valid()
                        ):
                            aligned_cc[ti_cc] = eff_param_args[j_cc]
                    for si_d in range(min(len(tp_specs_cc), len(aligned_cc))):
                        if (
                            not aligned_cc[si_d].is_valid()
                            and tp_specs_cc[si_d].has_default
                            and tp_specs_cc[si_d].default_expr.is_valid()
                        ):
                            aligned_cc[si_d] = tp_specs_cc[si_d].default_expr
                    eff_param_args = aligned_cc^
            if len(eff_param_args) == 0 and dm.arenas.decls.has_signature(
                target_decl
            ):
                var tp_span0 = dm.arenas.decls.get_signature(
                    target_decl
                ).param_decls
                if tp_span0.count == 1:
                    var tp0 = dm.arenas.decls.decl_ids_view(tp_span0)[0]
                    var is_var_tp0 = tp0 in dm.variadic_param_decls
                    var tp0_el = dm.arenas.types.type_type()
                    if dm.arenas.decls.has_signature(tp0):
                        var tp0_t = dm.arenas.types.resolve_canonical(
                            dm.arenas.decls.get_signature(tp0).type_id
                        )
                        if tp0_t.is_valid() and Int(tp0_t.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .param_list_type(elt0) = (
                                dm.arenas.types.get(tp0_t).kind
                            ):
                                is_var_tp0 = True
                                tp0_el = elt0
                    if is_var_tp0:
                        eff_param_args.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.param_list_val(
                                        tp0_el, SliceSpan.EMPTY
                                    )
                                )
                            )
                        )
            if len(eff_param_args) > 0:
                var all_cc_valid = True
                for cc_i in range(len(eff_param_args)):
                    if not eff_param_args[cc_i].is_valid():
                        all_cc_valid = False
                        break
                var repl = IndexParameterReplacer.full(
                    ImmSpan(eff_param_args)
                ) if all_cc_valid else IndexParameterReplacer.partial(
                    ImmSpan(eff_param_args)
                )
                cond_prop = repl.replace_expr(
                    cond_prop,
                    dm.arenas.param_exprs,
                    dm.arenas.types,
                    dm.arenas.origins,
                    dm.arenas.constraints,
                    diag,
                    use_site,
                )
                cond_prop = resolve_mojo_source_alias_refs_in_pe(
                    dm, diag, cond_prop
                )
            var pushed_frame = False
            var frame_idx = 0
            if len(eff_param_args) > 0 and dm.arenas.decls.has_signature(
                target_decl
            ):
                var pdecls_span = dm.arenas.decls.get_signature(
                    target_decl
                ).param_decls
                if not pdecls_span.is_empty():
                    frame_idx = eval_ctx.push_frame()
                    pushed_frame = True
                    for pi in range(
                        min(Int(pdecls_span.count), len(eff_param_args))
                    ):
                        if not eff_param_args[pi].is_valid():
                            continue
                        var pd_i = dm.arenas.decls.decl_ids_view(pdecls_span)[
                            pi
                        ]
                        var pi_pe_res = resolve_mojo_source_alias_refs_in_pe(
                            dm, diag, eff_param_args[pi]
                        )
                        var pev = eval_param_expr_with_inliner(
                            pi_pe_res,
                            eval_ctx,
                            dm.arenas.types,
                            dm.arenas.param_exprs,
                            dm.arenas.origins,
                            dm.arenas.traits,
                            inliner,
                            diag,
                            use_site,
                            emit_div_zero_error=False,
                        )
                        if pev.kind != EvalOutcomeKind.error_poisoned:
                            eval_ctx.bind_decl(pd_i, pev.value)
                            var reg_tids = _collect_cond_param_struct_tids(
                                dm, pev.value
                            )
                            for rti in range(len(reg_tids)):
                                var sub_ct = dm.arenas.types.resolve_canonical(
                                    reg_tids[rti]
                                )
                                if sub_ct.is_valid() and Int(sub_ct.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(
                                        sub_sd_raw, _
                                    ) = dm.arenas.types.get(sub_ct).kind:
                                        var sub_sd = _unwrap_import_decl_safe(
                                            dm, sub_sd_raw
                                        )
                                        if (
                                            dm.arenas.decls.is_valid_id(sub_sd)
                                            and sub_sd != target_decl
                                        ):
                                            _ = register_struct_and_injected_conformances(
                                                dm,
                                                diag,
                                                eval_ctx,
                                                inliner,
                                                sub_sd,
                                                use_site,
                                            )
            var norm_cond_prop = _normalize_nary_bool_prop(dm, cond_prop)
            cond_verdict = eval_conformance_condition_expr(
                norm_cond_prop,
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                dm.arenas.traits,
                dm.arenas.conformances,
                dm.arenas.constraints,
                dm.arenas.decls,
                inliner,
                diag,
                use_site,
            )
            if (
                cond_verdict != TriBool.yes
                and norm_cond_prop.is_valid()
                and Int(norm_cond_prop.raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .type_conforms_to_trait(ct_te, ct_tr) = (
                    dm.arenas.param_exprs.nodes[Int(norm_cond_prop.raw)]
                ):
                    var ct_te_c = ct_te
                    var ct_tr_c = ct_tr
                    if case .some(pl_fb_res) = _check_pl_base_elem_conforms_tr(
                        dm,
                        diag,
                        eval_ctx,
                        ct_te_c,
                        ct_tr_c,
                        c_tid,
                        use_site,
                        collect_details,
                        enc_decl,
                        depth + 1,
                    ):
                        if pl_fb_res.verdict == TriBool.yes:
                            cond_verdict = TriBool.yes
            if (
                cond_verdict != TriBool.yes
                and not rec.spec.is_negated
                and len(eff_param_args) > 0
                and rec.spec.trait_ref.is_valid()
                and Int(rec.spec.trait_ref.raw) < Int(dm.arenas.traits.count())
            ):
                var t_std_k = dm.arenas.std_symbols.kind_of_decl(target_decl)
                if (
                    t_std_k == StdSymbolKind.tuple
                    or t_std_k == StdSymbolKind.variant
                ):
                    var rec_tr_d = _unwrap_import_decl_safe(
                        dm, dm.arenas.traits.get(rec.spec.trait_ref).decl
                    )
                    comptime TUP_VAR_ELEM_BITS: UInt64 = (
                        StdSymbols.TRAIT_BIT_MOVABLE
                        | StdSymbols.TRAIT_BIT_COPYABLE
                        | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                        | StdSymbols.TRAIT_BIT_DEINITABLE
                        | StdSymbols.TRAIT_BIT_EQUATABLE
                        | StdSymbols.TRAIT_BIT_WRITABLE
                        | StdSymbols.TRAIT_BIT_ANY_TYPE
                    )
                    var is_el_tr = dm.arenas.std_symbols.has_trait_bit(
                        rec_tr_d, TUP_VAR_ELEM_BITS
                    )
                    if is_el_tr:
                        var last_pl_pe = eff_param_args[len(eff_param_args) - 1]
                        if case .some(pl_fb2) = _check_pl_base_elem_conforms_tr(
                            dm,
                            diag,
                            eval_ctx,
                            last_pl_pe,
                            rec.spec.trait_ref,
                            c_tid,
                            use_site,
                            collect_details,
                            enc_decl,
                            depth + 1,
                        ):
                            if pl_fb2.verdict == TriBool.yes:
                                cond_verdict = TriBool.yes
            if pushed_frame:
                eval_ctx.pop_frame(frame_idx)

        if rec.spec.is_negated:
            if cond_verdict == TriBool.yes:
                verdict = TriBool.no
                saw_unknown = False
                if collect_details:
                    var neg_cid = rec.spec.condition if rec.spec.condition.is_valid() else dm.arenas.constraints.intern(
                        dm.arenas.param_exprs.make_bool(False),
                        rec.spec.else_message_sym,
                        dm.arenas.decls.get_entry(target_decl).span,
                    )
                    failing_cids.append(neg_cid)
                break
            elif cond_verdict == TriBool.unknown:
                saw_unknown = True
        else:
            if cond_verdict == TriBool.yes:
                verdict = TriBool.yes
                saw_unknown = False
                break
            elif cond_verdict == TriBool.unknown:
                saw_unknown = True
                if collect_details and rec.spec.condition.is_valid():
                    failing_cids.append(rec.spec.condition)
            else:
                if collect_details:
                    if rec.spec.condition.is_valid():
                        failing_cids.append(rec.spec.condition)
                    elif rec.spec.else_message_sym != 0:
                        var msg_cid = dm.arenas.constraints.intern(
                            dm.arenas.param_exprs.make_bool(False),
                            rec.spec.else_message_sym,
                            dm.arenas.decls.get_entry(target_decl).span,
                        )
                        failing_cids.append(msg_cid)

    if verdict == TriBool.no and saw_unknown:
        verdict = TriBool.unknown

    if not dm.active_decls.contains(
        target_decl
    ) and dm.arenas.decls.has_signature(target_decl):
        if should_use_conformance_cache(
            has_caller_assumptions,
            target_is_erroneous,
            saw_erroneous_extension,
            verdict,
        ):
            dm.arenas.conformances.cache[cache_key] = verdict
        elif (
            has_caller_assumptions
            and not target_is_erroneous
            and not saw_erroneous_extension
            and verdict != TriBool.unknown
        ):
            eval_ctx.store_local_conf(target_decl, trait_ref, c_tid, verdict)

    var fspan = dm.arenas.conformances.push_constraints(
        ImmSpan(failing_cids)
    ) if (collect_details and len(failing_cids) > 0) else SliceSpan.EMPTY
    return ConformanceQueryResult(verdict, fspan)


def emit_metatype_to_trait_conversion(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut deferred_ctx: DeferredTypingContext,
    type_expr: ParamExprId,
    type_id: TypeId,
    target_trait: TraitRefId,
    is_runtime_ssa: Bool = False,
    has_active_deferred_ctx: Bool = True,
    use_site: FileSpan = FileSpan.INVALID,
) -> MetatypeConversionResult:
    """Emits `upcast` (`TriBool.yes`), `downcast` + deferred obligation (`TriBool.unknown` + active deferred ctx),
    or `"trait-not-implemented"` / `"existential-not-supported"` (06 §3.3).
    """
    if is_runtime_ssa:
        var did = diag.emit(
            "existential-not-supported",
            use_site,
            "existentials are not supported yet!",
        )
        return MetatypeConversionResult(
            MetatypeConversionKind.rejected,
            dm.arenas.param_exprs.make_error_pval(did),
            did,
        )

    var trait_tid = dm.arenas.types.intern(TypeKind.trait_type(target_trait))
    var qres = check_trait_conformance_sema(
        dm,
        diag,
        eval_ctx,
        type_id,
        trait_tid,
        use_site,
        collect_details=True,
    )

    if qres.verdict == TriBool.yes:
        var pe = dm.arenas.param_exprs.intern(
            ParamExprNode.upcast(type_expr, target_trait)
        )
        return MetatypeConversionResult(
            MetatypeConversionKind.upcast, pe, DiagId.INVALID
        )

    if qres.verdict == TriBool.unknown and has_active_deferred_ctx:
        var t_pe = type_expr if type_expr.is_valid() else dm.arenas.param_exprs.make_type(
            type_id
        )
        var prop = dm.arenas.param_exprs.intern(
            ParamExprNode.type_conforms_to_trait(t_pe, target_trait)
        )
        var cid = dm.arenas.constraints.intern(prop, 0, use_site)
        deferred_ctx.push_constraint(cid, use_site)
        var pe = dm.arenas.param_exprs.intern(
            ParamExprNode.downcast(t_pe, target_trait)
        )
        return MetatypeConversionResult(
            MetatypeConversionKind.downcast, pe, DiagId.INVALID
        )

    var tname = _type_name_for_diag(
        dm.arenas.types,
        dm.arenas.decls,
        dm.arenas.traits,
        dm.arenas.interner,
        type_id,
    )
    var tr_name = _trait_name(
        dm.arenas.traits, dm.arenas.decls, dm.arenas.interner, target_trait
    )
    var custom_msg: Optional[String] = None
    var note_list = List[Tuple[FileSpan, String]]()
    var seen_note_keys = Set[Tuple[FileSpan, ParamExprId]]()
    if not qres.failing_constraints.is_empty():
        var fc_v = qres.failing_constraints.view(
            ImmSpan(dm.arenas.conformances.constraint_pool)
        )
        for i in range(len(fc_v)):
            var cid = fc_v[i]
            if not dm.arenas.constraints.is_valid_id(cid):
                continue
            var cnode = dm.arenas.constraints.get(cid)
            var nkey = (cnode.loc, cnode.proposition)
            if nkey in seen_note_keys:
                continue
            seen_note_keys.add(nkey)
            if cnode.else_message_sym != 0:
                var msg = String(
                    dm.arenas.interner.resolve_ref(cnode.else_message_sym)
                )
                if not custom_msg:
                    custom_msg = msg
                note_list.append((cnode.loc, msg))
            else:
                note_list.append(
                    (cnode.loc, "conformance requirement failed here")
                )

    var did = diag.emit(
        "trait-not-implemented",
        use_site,
        String("cannot bind type '", tname, "' to trait '", tr_name, "'"),
        DiagnosticSeverity.error,
        custom_msg,
    )
    for ni in range(len(note_list)):
        var nspan = note_list[ni][0] if note_list[ni][
            0
        ].file.is_valid() else use_site
        diag.add_note(did, nspan, note_list[ni][1])
    return MetatypeConversionResult(
        MetatypeConversionKind.rejected,
        dm.arenas.param_exprs.make_error_pval(did),
        did,
    )


def _merge_bound_condition(
    mut out: Dict[TraitRefId, ParamExprId],
    tr: TraitRefId,
    cond_pe: ParamExprId,
    mut dm: DeclMaterializer,
):
    if case .some(prev_cond) = out.find(tr):
        if not prev_cond.is_valid() or not cond_pe.is_valid():
            out[tr] = ParamExprId.INVALID
            return
        if prev_cond != cond_pe:
            var args: List[ParamExprId] = [prev_cond, cond_pe]
            var bool_tid = dm.arenas.types.intern(
                TypeKind.mlir_int_type(1, False)
            )
            out[tr] = dm.arenas.param_exprs.fold_param_op(
                ParamOpCode.logical_or,
                dm.arenas.param_exprs.push_args(ImmSpan(args)),
                bool_tid,
            )
    else:
        out[tr] = cond_pe


def _collect_metatype_bounds(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut inliner: ApplyInlinerMemo,
    tid_in: TypeId,
    use_site: FileSpan,
) -> Dict[TraitRefId, ParamExprId]:
    """Maps each TraitRefId in tid_in's canonical conformance closure to its substituted condition
    ParamExprId (`ParamExprId.INVALID` represents unconditional True).
    """
    var out = Dict[TraitRefId, ParamExprId]()
    var tid = _unwrap_meta_tid(dm.arenas.types, tid_in)
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return out^

    var tid_kind = dm.arenas.types.get(tid).kind
    match tid_kind:
        case .trait_type(tr):
            _merge_bound_condition(out, tr, ParamExprId.INVALID, dm)
            if tr.is_valid() and Int(tr.raw) < Int(dm.arenas.traits.count()):
                var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr)
                for ai in range(len(ancs)):
                    _merge_bound_condition(
                        out, ancs[ai], ParamExprId.INVALID, dm
                    )
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            var tlist = List[TraitRefId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            for i in range(len(tlist)):
                var tr = tlist[i]
                _merge_bound_condition(out, tr, ParamExprId.INVALID, dm)
                if tr.is_valid() and Int(tr.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr)
                    for ai in range(len(ancs)):
                        _merge_bound_condition(
                            out, ancs[ai], ParamExprId.INVALID, dm
                        )
        case .some_trait(inner):
            var st_sub = _collect_metatype_bounds(
                dm, diag, eval_ctx, inliner, inner, use_site
            )
            for e in st_sub.items():
                _merge_bound_condition(out, e.key, e.value, dm)
            var st_ref_res = refine_type_with_assumptions(
                tid,
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.traits,
            )
            var st_ref_tid = _unwrap_meta_tid(dm.arenas.types, st_ref_res[0])
            if st_ref_tid.is_valid() and st_ref_tid != tid:
                var st_ref_sub = _collect_metatype_bounds(
                    dm, diag, eval_ctx, inliner, st_ref_tid, use_site
                )
                for e in st_ref_sub.items():
                    _merge_bound_condition(out, e.key, e.value, dm)
            var st_ebounds = st_ref_res[1].copy()
            for bi in range(len(st_ebounds)):
                var eb = st_ebounds[bi]
                _merge_bound_condition(out, eb, ParamExprId.INVALID, dm)
                if eb.is_valid() and Int(eb.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(eb)
                    for ai in range(len(ancs)):
                        _merge_bound_condition(
                            out, ancs[ai], ParamExprId.INVALID, dm
                        )
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                var ptid = _unwrap_meta_tid(
                    dm.arenas.types, dm.arenas.decls.get_signature(pd).type_id
                )
                if ptid.is_valid() and ptid != tid:
                    var sub = _collect_metatype_bounds(
                        dm, diag, eval_ctx, inliner, ptid, use_site
                    )
                    for e in sub.items():
                        _merge_bound_condition(out, e.key, e.value, dm)
            var ref_res = refine_type_with_assumptions(
                tid,
                eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.traits,
            )
            var ref_tid = _unwrap_meta_tid(dm.arenas.types, ref_res[0])
            if ref_tid.is_valid() and ref_tid != tid:
                var ref_sub = _collect_metatype_bounds(
                    dm, diag, eval_ctx, inliner, ref_tid, use_site
                )
                for e in ref_sub.items():
                    _merge_bound_condition(out, e.key, e.value, dm)
            var ebounds = ref_res[1].copy()
            for bi in range(len(ebounds)):
                var eb = ebounds[bi]
                _merge_bound_condition(out, eb, ParamExprId.INVALID, dm)
                if eb.is_valid() and Int(eb.raw) < Int(
                    dm.arenas.traits.count()
                ):
                    var ancs = dm.arenas.traits.snapshot_canonical_ancestors(eb)
                    for ai in range(len(ancs)):
                        _merge_bound_condition(
                            out, ancs[ai], ParamExprId.INVALID, dm
                        )
        case .struct_type(sd_raw, pspan):
            var sd = _unwrap_import_decl_safe(dm, sd_raw)
            if dm.arenas.decls.is_valid_id(sd):
                _ = register_struct_and_injected_conformances(
                    dm, diag, eval_ctx, inliner, sd, use_site
                )
                var pv = dm.arenas.types.param_slice_view(pspan)
                var param_args = List[ParamExprId](capacity=len(pv))
                for i in range(len(pv)):
                    param_args.append(pv[i])
                var decl_map = Dict[DeclId, ParamExprId]()
                if len(param_args) > 0 and dm.arenas.decls.has_signature(sd):
                    var pdecls = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(sd).param_decls
                    )
                    for pi in range(min(len(pdecls), len(param_args))):
                        decl_map[pdecls[pi]] = param_args[pi]
                var any_tr_opt = _lookup_stdlib_trait_ref(
                    dm, diag, dm.pg.top_level_scope, "AnyType", use_site
                )
                var any_tr_id = any_tr_opt.or_else(TraitRefId.INVALID)
                var cids = dm.arenas.conformances.conformances_for_target(sd)
                for ci in range(len(cids)):
                    var rec = dm.arenas.conformances.get(cids[ci]).copy()
                    if rec.is_erroneous or rec.spec.is_negated:
                        continue
                    if rec.source_kind == ConformanceSourceKind.extension_decl:
                        if not _is_extension_orphan_eligible(
                            dm, sd, rec.spec.trait_ref, rec.source_decl
                        ):
                            continue
                    var cond_pe = ParamExprId.INVALID
                    if (
                        rec.spec.condition.is_valid()
                        and dm.arenas.constraints.is_valid_id(
                            rec.spec.condition
                        )
                    ):
                        cond_pe = dm.arenas.constraints.get(
                            rec.spec.condition
                        ).proposition
                        if len(param_args) > 0:
                            var repl = IndexParameterReplacer.full(
                                ImmSpan(param_args)
                            )
                            cond_pe = repl.replace_expr(
                                cond_pe,
                                dm.arenas.param_exprs,
                                dm.arenas.types,
                                dm.arenas.origins,
                                dm.arenas.constraints,
                                diag,
                                use_site,
                            )
                            cond_pe = subst_decl_refs_in_pe(
                                cond_pe,
                                decl_map,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                dm.arenas.constraints,
                                fold_ops=True,
                            )
                    var traits_for_rec = List[TraitRefId]()
                    traits_for_rec.append(rec.spec.trait_ref)
                    if rec.spec.trait_ref.is_valid() and Int(
                        rec.spec.trait_ref.raw
                    ) < Int(dm.arenas.traits.count()):
                        var ancs = (
                            dm.arenas.traits.snapshot_canonical_ancestors(
                                rec.spec.trait_ref
                            )
                        )
                        for ai in range(len(ancs)):
                            traits_for_rec.append(ancs[ai])
                    for ti in range(len(traits_for_rec)):
                        var tr_k = traits_for_rec[ti]
                        var eff_cond_pe = ParamExprId.INVALID if (
                            any_tr_id.is_valid() and tr_k == any_tr_id
                        ) else cond_pe
                        _merge_bound_condition(out, tr_k, eff_cond_pe, dm)
        case _:
            pass
    return out^


def merge_two_metatype_bounds_with_conditions(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    t1: TypeId,
    t2: TypeId,
    use_site: FileSpan = FileSpan.INVALID,
) -> Tuple[TypeId, List[Tuple[TraitRefId, ParamExprId]]]:
    """Intersects trait bounds of two metatypes, collapsing proven-True/unconditional traits
    into a canonical TraitIntersection/TraitType and returning residual TriBool.unknown conditions.
    """
    var inliner = ApplyInlinerMemo()
    var b1 = _collect_metatype_bounds(dm, diag, eval_ctx, inliner, t1, use_site)
    var b2 = _collect_metatype_bounds(dm, diag, eval_ctx, inliner, t2, use_site)

    var surviving = List[TraitRefId]()
    var residual_conds = List[Tuple[TraitRefId, ParamExprId]]()
    for e1 in b1.items():
        var tr = e1.key
        if case .some(c2) = b2.find(tr):
            var c1 = e1.value
            var fused: ParamExprId
            if not c1.is_valid():
                fused = c2
            elif not c2.is_valid():
                fused = c1
            else:
                var args: List[ParamExprId] = [c1, c2]
                var bool_tid = dm.arenas.types.intern(
                    TypeKind.mlir_int_type(1, False)
                )
                fused = dm.arenas.param_exprs.fold_param_op(
                    ParamOpCode.logical_and,
                    dm.arenas.param_exprs.push_args(ImmSpan(args)),
                    bool_tid,
                )
            var keep = True
            if fused.is_valid():
                var norm_fused = _normalize_nary_bool_prop(dm, fused)
                var cond_v = eval_conformance_condition_expr(
                    norm_fused,
                    eval_ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    dm.arenas.conformances,
                    dm.arenas.constraints,
                    dm.arenas.decls,
                    inliner,
                    diag,
                    use_site,
                )
                if cond_v != TriBool.yes:
                    keep = False
                    if cond_v == TriBool.unknown:
                        residual_conds.append((tr, fused))
            if keep:
                surviving.append(tr)

    if len(surviving) == 0:
        var fallback_tid: TypeId
        if case .some(any_tr) = _lookup_stdlib_trait_ref(
            dm, diag, dm.pg.top_level_scope, "AnyType", use_site
        ):
            fallback_tid = dm.arenas.types.intern(TypeKind.trait_type(any_tr))
        else:
            fallback_tid = dm.arenas.types.type_type()
        m4.record_merged_metatype_residual_conds(fallback_tid, residual_conds)
        return (fallback_tid, residual_conds^)

    var canon_res = canonicalize_trait_intersection(
        dm.arenas.traits,
        dm.arenas.types,
        dm.arenas.decls,
        dm.arenas.interner,
        diag,
        ImmSpan(surviving),
        use_site,
    )
    m4.record_merged_metatype_residual_conds(canon_res[0], residual_conds)
    return (canon_res[0], residual_conds^)


def merge_two_metatype_bounds(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    t1: TypeId,
    t2: TypeId,
    use_site: FileSpan = FileSpan.INVALID,
) -> TypeId:
    """Intersects trait bounds of two metatypes, keeping only unconditional/proven-True traits (06 §3.3).
    """
    return merge_two_metatype_bounds_with_conditions(
        dm, diag, eval_ctx, m4, t1, t2, use_site
    )[0]


def lookup_trait_member(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    receiver_tid: TypeId,
    member_sym: UInt32,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[TraitMemberLookupResult]:
    """Resolves a member on `trait_type`, `trait_intersection`, `some_trait`, or parameter/projection
    refined under `WhereAssumptionSet` (MOCO-4308, MOCO-4355, MOCO-3531, MOCO-4153).
    """
    var c_tid = _unwrap_meta_tid(dm.arenas.types, receiver_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(dm.arenas.types.count()):
        return None
    if dm.arenas.types.is_error_type(c_tid):
        return None

    var ref_res = refine_type_with_assumptions(
        c_tid,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.traits,
    )
    var refined = dm.arenas.types.resolve_canonical(ref_res[0])
    var eff_bounds = ref_res[1].copy()

    # MOCO-4153: if refined to concrete struct_type, check direct struct params / members
    if case .struct_type(sd_raw, _) = dm.arenas.types.get(refined).kind:
        var sd = _unwrap_import_decl_safe(dm, sd_raw)
        if dm.arenas.decls.is_valid_id(sd) and dm.arenas.decls.has_signature(
            sd
        ):
            var ssig = dm.arenas.decls.get_signature(sd).copy()
            var pdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
            for pi in range(len(pdecls)):
                var pd = pdecls[pi]
                if (
                    dm.arenas.decls.is_valid_id(pd)
                    and dm.arenas.decls.get_entry(pd).name_sym == member_sym
                ):
                    var proj_tid = dm.arenas.types.intern(
                        TypeKind.type_projection(
                            refined, pd, ParamExprId.INVALID
                        )
                    )
                    return TraitMemberLookupResult(
                        True,
                        TraitRefId.INVALID,
                        pd,
                        DeclKind.param_decl,
                        proj_tid,
                        False,
                    )
            if ssig.members_scope.is_valid():
                var hits = dm.arenas.scopes.lookup_local(
                    ssig.members_scope, member_sym
                )
                for hi in range(len(hits)):
                    var hd = hits[hi]
                    var he = dm.arenas.decls.get_entry(hd).copy()
                    var htid = dm.arenas.decls.get_signature(
                        hd
                    ).type_id if dm.arenas.decls.has_signature(
                        hd
                    ) else TypeId.INVALID
                    return TraitMemberLookupResult(
                        True,
                        TraitRefId.INVALID,
                        hd,
                        he.kind,
                        htid,
                        True,
                    )

    var search_traits = List[TraitRefId]()
    match dm.arenas.types.get(c_tid).kind:
        case .trait_type(tr):
            search_traits.append(tr)
        case .trait_intersection(tspan):
            var tv = dm.arenas.types.trait_ref_slice_view(tspan)
            for i in range(len(tv)):
                search_traits.append(tv[i])
        case .some_trait(inner):
            return lookup_trait_member(
                dm, diag, eval_ctx, m4, inner, member_sym, use_site
            )
        case .param_decl_type(pd):
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                var ptid = _unwrap_meta_tid(
                    dm.arenas.types, dm.arenas.decls.get_signature(pd).type_id
                )
                if ptid.is_valid() and ptid != c_tid:
                    if case .some(sub_res) = lookup_trait_member(
                        dm, diag, eval_ctx, m4, ptid, member_sym, use_site
                    ):
                        return sub_res.copy()
        case _:
            pass

    for bi in range(len(eff_bounds)):
        if eff_bounds[bi] not in search_traits:
            search_traits.append(eff_bounds[bi])

    # Expand canonical ancestors
    var all_traits = List[TraitRefId]()
    var seen_tr = Set[TraitRefId]()
    for i in range(len(search_traits)):
        var tr = search_traits[i]
        if tr not in seen_tr:
            seen_tr.add(tr)
            all_traits.append(tr)
        if tr.is_valid() and Int(tr.raw) < Int(dm.arenas.traits.count()):
            var ancs = dm.arenas.traits.snapshot_canonical_ancestors(tr)
            for ai in range(len(ancs)):
                if ancs[ai] not in seen_tr:
                    seen_tr.add(ancs[ai])
                    all_traits.append(ancs[ai])

    for i in range(len(all_traits)):
        var tr = all_traits[i]
        if not tr.is_valid() or Int(tr.raw) >= Int(dm.arenas.traits.count()):
            continue
        var td = _unwrap_import_decl_safe(dm, dm.arenas.traits.get(tr).decl)
        if not dm.arenas.decls.is_valid_id(td):
            continue
        if not dm.arenas.decls.has_signature(
            td
        ) and not dm.active_decls.contains(td):
            try:
                _ = dm.resolve_decl_signature(diag, td, use_site)
            except:
                pass
        if not dm.arenas.decls.has_body(td) and not dm.active_decls.contains(
            td
        ):
            try:
                _ = dm.materialize_decl_body(diag, td, use_site)
            except:
                pass
        if not dm.arenas.decls.has_signature(td):
            continue
        var tsig = dm.arenas.decls.get_signature(td).copy()
        if not tsig.members_scope.is_valid():
            continue
        var hits = dm.arenas.scopes.lookup_local(tsig.members_scope, member_sym)
        if len(hits) == 0:
            continue
        var md = hits[0]
        var me = dm.arenas.decls.get_entry(md).copy()
        var sub_tid = TypeId.INVALID
        if dm.arenas.decls.has_signature(md):
            sub_tid = _substitute_self_in_type(
                dm.arenas.decls.get_signature(md).type_id,
                c_tid,
                td,
                dm,
            )
        var is_def = _is_trait_method_default_impl(
            dm, md
        ) if me.kind == DeclKind.fn_decl else (
            _is_defaulted_associated_alias(dm, md) if me.kind
            == DeclKind.alias_decl else False
        )
        return TraitMemberLookupResult(True, tr, md, me.kind, sub_tid, is_def)

    return None


def resolve_some_trait_member(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    mut m4: M4InferenceState,
    some_trait_tid: TypeId,
    member_sym: UInt32,
    use_site: FileSpan = FileSpan.INVALID,
) -> Optional[TraitMemberLookupResult]:
    """Convenience wrapper for `Some[Trait]` member resolution (T2-E11)."""
    return lookup_trait_member(
        dm, diag, eval_ctx, m4, some_trait_tid, member_sym, use_site
    )


def check_existential_usage(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    context_desc: String,
    span: FileSpan,
) -> Optional[DiagId]:
    """Rejects `Some[Trait]` or bare traits in runtime var / struct field / non-parameterized
    return positions (06 §3.1, T2-E11 -> `"existential-not-supported"`).
    """
    var c = dm.arenas.types.resolve_canonical(tid)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return None
    if dm.arenas.types.is_error_type(c):
        return None
    match dm.arenas.types.get(c).kind:
        case .some_trait(inner):
            var iname = _type_name_for_diag(
                dm.arenas.types,
                dm.arenas.decls,
                dm.arenas.traits,
                dm.arenas.interner,
                inner,
            )
            var did = diag.emit(
                "existential-not-supported",
                span,
                String(
                    "existentials are not supported yet! ('Some[",
                    iname,
                    "]' cannot be used as ",
                    context_desc,
                    ")",
                ),
            )
            return did
        case .trait_type(tr):
            var tname = _trait_name(
                dm.arenas.traits, dm.arenas.decls, dm.arenas.interner, tr
            )
            var did = diag.emit(
                "existential-not-supported",
                span,
                String(
                    "existentials are not supported yet! (trait '",
                    tname,
                    "' cannot be used as ",
                    context_desc,
                    ")",
                ),
            )
            diag.add_note(
                did,
                span,
                String(
                    "consider using 'Some[", tname, "]' in parameter position"
                ),
            )
            return did
        case .trait_intersection(_):
            var tname = _type_name_for_diag(
                dm.arenas.types,
                dm.arenas.decls,
                dm.arenas.traits,
                dm.arenas.interner,
                c,
            )
            var did = diag.emit(
                "existential-not-supported",
                span,
                String(
                    "existentials are not supported yet! (trait composition '",
                    tname,
                    "' cannot be used as ",
                    context_desc,
                    ")",
                ),
            )
            return did
        case _:
            return None
