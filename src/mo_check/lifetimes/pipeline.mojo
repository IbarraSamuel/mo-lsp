"""Layer 5: Phase 5 lifetimes & CFG driver pipeline (`M5a` + `M5b`).

Orchestrates declaration-/type-level origin checks (`origin_utils.mojo`),
semantic CFG lowering + Cooper-Harvey-Kennedy `DomTree` + CF parity checks
(`cfg.mojo`), closure origin promotion & aliasing (`interior.mojo`),
call-site `ExclusivityChecker` (`exclusivity.mojo`), flow-sensitive
`InteriorOriginTracker` & conservative `AnyOrigin` extension (`interior.mojo`),
and returns `Phase5Summary` for downstream M5c passes and unit tests.
"""

from std.collections import Dict, List, Set

from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.ir.decls import DeclKind, DeclOriginSource
from mo_check.ir.ids import DeclId
from mo_check.ir.sync import CancelToken
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import Phase3Summary, UnsafeRefConvSite
from mo_check.sema.phase5_seal import Phase5SealedData

from .access_check import check_cfgs_access_contracts
from .cfg import (
    CfgOpId,
    CfgValueId,
    SemanticCFG,
    build_stmt_fn_map,
    collect_cfg_unsafe_ref_conversions,
    lower_fn_and_nested_cfgs,
)
from .exclusivity import check_cfgs_exclusivity
from .interior import (
    ClosurePromotionResult,
    InteriorCheckResult,
    analyze_closure_origin_promotion_and_aliasing,
    check_cfgs_interior_origins,
)
from .lifecycle import check_lifecycle_decls
from .origin_utils import (
    check_any_origin_captures,
    check_any_origin_fields,
    check_interior_origin_fields,
    check_reg_passable_origin_returns,
    check_unsafe_ref_conversions,
)
from .scratch import Phase5Scratch
from .sum_types import check_sum_types
from .value_sema import (
    ValueSemaResult,
    check_cfgs_value_sema,
)


struct Phase5Summary(Copyable, Movable):
    """Completed Phase 5 summary carrying lowered `SemanticCFG`s, `DomTree`s,
    `InteriorCheckResult`s, conservative `AnyOrigin` `extra_origin_uses`, and
    `ValueSemaResult`s (`M5a` + `M5b` + `M5c`).
    """

    var cfgs: List[SemanticCFG]
    var interior_results: List[InteriorCheckResult]
    var extra_origin_uses: List[Dict[CfgOpId, List[CfgValueId]]]
    var closure_promotion: ClosurePromotionResult
    var value_sema_results: List[ValueSemaResult]
    var completed: Bool
    var cancelled: Bool

    def __init__(out self):
        self.cfgs = List[SemanticCFG]()
        self.interior_results = List[InteriorCheckResult]()
        self.extra_origin_uses = List[Dict[CfgOpId, List[CfgValueId]]]()
        self.closure_promotion = ClosurePromotionResult()
        self.value_sema_results = List[ValueSemaResult]()
        self.completed = False
        self.cancelled = False


def _collect_root_source_fns(
    dm: DeclMaterializer,
    source_file_decls: List[DeclId],
) -> List[DeclId]:
    """Iteratively collects top-level & type-member `.mojo_source` `fn_decl`s.

    Does NOT recurse into `fn_decl.child_decls`, because `lower_fn_and_nested_cfgs`
    discovers and lowers reachable nested `def` closures & `lambda`s (respecting
    Phase 4 dead-arm pruning, `R8`).
    """
    var result = List[DeclId]()
    var work = List[DeclId]()
    for i in range(len(source_file_decls) - 1, -1, -1):
        work.append(source_file_decls[i])
    var seen = Set[DeclId]()
    while len(work) > 0:
        var d = work.pop()
        if not dm.arenas.decls.is_valid_id(d) or d in seen:
            continue
        seen.add(d)
        var ent = dm.arenas.decls.get_entry(d).copy()
        if ent.source_kind != DeclOriginSource.mojo_source:
            continue
        if ent.kind == DeclKind.fn_decl:
            result.append(d)
            continue
        if (
            ent.kind == DeclKind.file_module_decl
            or ent.kind == DeclKind.module_decl
            or ent.kind == DeclKind.package_decl
            or ent.kind == DeclKind.struct_decl
            or ent.kind == DeclKind.enum_decl
            or ent.kind == DeclKind.union_decl
            or ent.kind == DeclKind.trait_decl
            or ent.kind == DeclKind.extension_decl
        ):
            if dm.arenas.decls.has_body(d):
                var ch = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_body(d).child_decls
                )
                for ci in range(len(ch) - 1, -1, -1):
                    work.append(ch[ci])
    return result^


def _run_phase5_cfg_batch(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    emit_cf_diags: Bool,
    strict_generic_exclusivity: Bool,
    cancel: CancelToken,
    mut all_cfg_unsafe_sites: List[UnsafeRefConvSite],
) -> Bool:
    """Runs Phase 5 CFG-level analyses on one streaming batch (one root fn +
    nested closures) without retaining CFGs across the whole corpus."""
    if len(cfgs) == 0:
        return False
    var cfg_unsafe_sites = collect_cfg_unsafe_ref_conversions(
        cfgs, dm, sealed, scratch.origins, phase3
    )
    for ui in range(len(cfg_unsafe_sites)):
        all_cfg_unsafe_sites.append(cfg_unsafe_sites[ui].copy())
    if cancel.is_cancelled():
        return True
    if emit_cf_diags:
        var cp = analyze_closure_origin_promotion_and_aliasing(
            cfgs, dm, scratch, diag, phase3
        )
        if cancel.is_cancelled():
            return True
        _ = check_cfgs_exclusivity(
            cfgs,
            dm,
            sealed,
            scratch,
            diag,
            phase3,
            cp.promoted_fn_captures,
            cp.promoted_lambda_captures,
            strict_generic_exclusivity,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            return True
        _ = check_cfgs_access_contracts(
            cfgs,
            dm,
            scratch,
            diag,
            phase3,
            cp.promoted_fn_captures,
            cp.promoted_lambda_captures,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            return True
        var interior_results = check_cfgs_interior_origins(
            cfgs,
            dm,
            sealed,
            scratch,
            diag,
            phase3,
            cp.promoted_fn_captures,
            cp.promoted_lambda_captures,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            return True
        var extra_uses = List[Dict[CfgOpId, List[CfgValueId]]](
            capacity=len(interior_results)
        )
        for ri in range(len(interior_results)):
            extra_uses.append(interior_results[ri].extra_origin_uses.copy())
        _ = check_cfgs_value_sema(
            cfgs,
            dm,
            sealed,
            scratch.origins,
            diag,
            phase3,
            extra_uses,
            emit_cf_diags,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            return True
    return False


def run_phase5_lifetimes(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    phase3: Phase3Summary,
    phase4: Phase4Summary,
    strict_origins: Bool = False,
    emit_cf_diags: Bool = True,
    strict_generic_exclusivity: Bool = False,
    cancel: CancelToken = CancelToken.none(),
    retain_summary: Bool = True,
) -> Phase5Summary:
    """Runs Phase 5 origin checks, `LowerSemanticCF`, `DomTree`, CF parity checks,
    closure origin promotion/aliasing, call-site `ExclusivityChecker`,
    flow-sensitive `InteriorOriginTracker` + conservative `AnyOrigin` extension,
    and value-semantics/lifetime checking under strictly read-only `imm dm`.
    """
    var summary = Phase5Summary()
    if cancel.is_cancelled():
        summary.cancelled = True
        return summary^
    var scratch = Phase5Scratch(dm)

    # 1. Declaration-, type-, and closure-level origin & lifecycle/sum-type checks
    check_any_origin_fields(dm, diag, source_file_decls, phase3)
    check_interior_origin_fields(dm, diag, source_file_decls, phase3, scratch)
    check_any_origin_captures(dm, diag, phase3)
    check_reg_passable_origin_returns(
        dm, diag, source_file_decls, phase3, scratch
    )
    if cancel.is_cancelled():
        summary.cancelled = True
        return summary^
    if emit_cf_diags:
        check_lifecycle_decls(dm, sealed, diag, source_file_decls, phase3)
        check_sum_types(dm, sealed, diag, source_file_decls, phase3)

    if cancel.is_cancelled():
        summary.cancelled = True
        return summary^

    # 2. Lower all root `.mojo_source` functions (and reachable nested `def`s / `lambda`s)
    var stmt_fn_map = build_stmt_fn_map(dm)
    var root_fns = _collect_root_source_fns(dm, source_file_decls)
    if not retain_summary:
        # Streaming CLI mode: process one root fn + its nested closures at a time
        # so multi-hundred-file corpora never hold thousands of SemanticCFGs in RAM.
        var all_cfg_unsafe_sites = List[UnsafeRefConvSite]()
        for fi in range(len(root_fns)):
            if cancel.is_cancelled():
                summary.cancelled = True
                return summary^
            if root_fns[fi] in phase3.pruned_fn_decls:
                continue
            var batch_cfgs = List[SemanticCFG]()
            lower_fn_and_nested_cfgs(
                root_fns[fi],
                dm,
                sealed,
                scratch.origins,
                diag,
                phase3,
                phase4,
                stmt_fn_map,
                batch_cfgs,
                emit_cf_diags,
                cancel=cancel,
            )
            if cancel.is_cancelled():
                summary.cancelled = True
                return summary^
            if _run_phase5_cfg_batch(
                batch_cfgs,
                dm,
                sealed,
                scratch,
                diag,
                phase3,
                emit_cf_diags,
                strict_generic_exclusivity,
                cancel,
                all_cfg_unsafe_sites,
            ):
                summary.cancelled = True
                return summary^
        check_unsafe_ref_conversions(
            dm,
            scratch.origins,
            diag,
            phase3,
            strict_origins,
            all_cfg_unsafe_sites,
        )
        summary.completed = True
        return summary^
    for fi in range(len(root_fns)):
        if cancel.is_cancelled():
            summary.cancelled = True
            return summary^
        if root_fns[fi] in phase3.pruned_fn_decls:
            continue
        lower_fn_and_nested_cfgs(
            root_fns[fi],
            dm,
            sealed,
            scratch.origins,
            diag,
            phase3,
            phase4,
            stmt_fn_map,
            summary.cfgs,
            emit_cf_diags,
            cancel=cancel,
        )

    if cancel.is_cancelled():
        summary.cancelled = True
        return summary^

    # 3. Raw `!lit.ref` unsafe origin conversions (Phase 3 sites + Phase 5 CFG return/call sites)
    var cfg_unsafe_sites = collect_cfg_unsafe_ref_conversions(
        summary.cfgs, dm, sealed, scratch.origins, phase3
    )
    check_unsafe_ref_conversions(
        dm, scratch.origins, diag, phase3, strict_origins, cfg_unsafe_sites
    )

    if cancel.is_cancelled():
        summary.cancelled = True
        return summary^

    # 4. M5b: Closure origin promotion/aliasing, call-site ExclusivityChecker,
    #    flow-sensitive InteriorOriginTracker, and conservative AnyOrigin extension.
    if emit_cf_diags:
        summary.closure_promotion = (
            analyze_closure_origin_promotion_and_aliasing(
                summary.cfgs, dm, scratch, diag, phase3
            )
        )
        if cancel.is_cancelled():
            summary.cancelled = True
            return summary^
        _ = check_cfgs_exclusivity(
            summary.cfgs,
            dm,
            sealed,
            scratch,
            diag,
            phase3,
            summary.closure_promotion.promoted_fn_captures,
            summary.closure_promotion.promoted_lambda_captures,
            strict_generic_exclusivity,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            summary.cancelled = True
            return summary^
        _ = check_cfgs_access_contracts(
            summary.cfgs,
            dm,
            scratch,
            diag,
            phase3,
            summary.closure_promotion.promoted_fn_captures,
            summary.closure_promotion.promoted_lambda_captures,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            summary.cancelled = True
            return summary^
        summary.interior_results = check_cfgs_interior_origins(
            summary.cfgs,
            dm,
            sealed,
            scratch,
            diag,
            phase3,
            summary.closure_promotion.promoted_fn_captures,
            summary.closure_promotion.promoted_lambda_captures,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            summary.cancelled = True
            return summary^
        for ri in range(len(summary.interior_results)):
            summary.extra_origin_uses.append(
                summary.interior_results[ri].extra_origin_uses.copy()
            )
        # 5. M5c: Field-sensitive definite-init, partial-move, linear abandonment,
        #    ASAP `__deinit__` + borrow extension, `pattern_move_out`, `RaiseContext`.
        summary.value_sema_results = check_cfgs_value_sema(
            summary.cfgs,
            dm,
            sealed,
            scratch.origins,
            diag,
            phase3,
            summary.extra_origin_uses,
            emit_cf_diags,
            cancel=cancel,
        )
        if cancel.is_cancelled():
            summary.cancelled = True
            return summary^

    summary.completed = True
    return summary^
