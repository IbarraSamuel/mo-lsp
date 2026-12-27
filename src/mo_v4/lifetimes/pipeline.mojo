"""End-to-end `mo_v4.lifetimes` orchestration pipeline on `TypedBody` CoreIR.

Layer: `mo_v4.lifetimes` (depends on `base`, `core_ir`, `sema_expr`, and
sibling `lifetimes` modules).

Architectural invariants (`docs/v4/wave7_contracts.md`):
- Builds ONE `SemanticCFG` per body directly from `TypedBody` CoreIR.
- Forks a query-local `BodyOriginArena` from `base_origins` (`fork_local()`) —
  zero cloning or mutation of the frozen/mmap base origin table.
- Honors cooperative `CancelToken` checkpoints between passes and bodies.
- Suppresses errors depending on `Indeterminate` results.

# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisResult,
    CancelToken,
    Diagnostic,
    DiagnosticEngine,
    FileLineIndex,
    IndeterminateReason,
)
from mo_v4.core_ir import OriginTable
from mo_v4.lifetimes.access_contract import AccessContract
from mo_v4.lifetimes.cfg import SemanticCFG, build_semantic_cfg
from mo_v4.lifetimes.check_lifetimes import (
    check_lifetimes_cfg,
    check_lifetimes_cfg_with_contracts,
)
from mo_v4.lifetimes.init_deinit import (
    AsapDeinitPoint,
    VarLifeMeta,
    check_init_deinit_and_asap,
)
from mo_v4.lifetimes.match_space import MatchExhaustivenessResult
from mo_v4.lifetimes.origins import BodyOriginArena
from mo_v4.sema_expr import TypedBody


struct LifetimeOptions(Copyable, Equatable, Movable):
    """Configuration flags for `mo_v4.lifetimes` checking."""

    var strict_origins: Bool
    var strict_generic_exclusivity: Bool

    def __init__(
        out self,
        strict_origins: Bool = False,
        strict_generic_exclusivity: Bool = False,
    ):
        self.strict_origins = strict_origins
        self.strict_generic_exclusivity = strict_generic_exclusivity


struct LifetimeResult(Copyable, Movable):
    """Completed per-body lifetime analysis output."""

    var cfg: SemanticCFG
    var diagnostics: List[Diagnostic]
    var asap_deinit_points: List[AsapDeinitPoint]
    var match_diagnostics: List[Diagnostic]
    var suppressed_diag_count: Int

    def __init__(out self):
        self.cfg = SemanticCFG()
        self.diagnostics = List[Diagnostic]()
        self.asap_deinit_points = List[AsapDeinitPoint]()
        self.match_diagnostics = List[Diagnostic]()
        self.suppressed_diag_count = 0


def check_body_lifetimes(
    body: TypedBody,
    base_origins: OriginTable,
    opts: LifetimeOptions = LifetimeOptions(),
    cancel: CancelToken = CancelToken.none(),
    var_metas: List[VarLifeMeta] = List[VarLifeMeta](),
    match_results: List[MatchExhaustivenessResult] = List[
        MatchExhaustivenessResult
    ](),
    line_index: Optional[FileLineIndex] = None,
    fn_contract: AccessContract = AccessContract(),
    callee_contracts: Dict[String, AccessContract] = Dict[
        String, AccessContract
    ](),
) -> AnalysisResult[LifetimeResult]:
    """Run the full Wave 7 lifetime pipeline on one `TypedBody` CoreIR region.

    1. Fork a query-local `BodyOriginArena` over read-only `base_origins`.
    2. Build `SemanticCFG` once directly from `body` CoreIR.
    3. Run `check_lifetimes_cfg` (or `check_lifetimes_cfg_with_contracts` when
       `fn_contract` or `callee_contracts` is non-empty) for exclusivity,
       access contracts, interior invalidation, and escaping-reference checks.
    4. Run `check_init_deinit_and_asap` (field-sensitive init/uninit/move/deinit,
       linear abandonment with `not Deinitable [else "..."]`, ASAP `__deinit__`
       schedule).
    5. Attach any match-exhaustiveness diagnostics.
    """
    if cancel.is_cancelled():
        return AnalysisResult[LifetimeResult].indeterminate(
            IndeterminateReason.CANCELLED
        )

    var result = LifetimeResult()
    if body.has_indeterminate and body.op_count() == 0:
        return AnalysisResult[LifetimeResult].indeterminate(
            body.indeterminate_reason
        )

    # Preserve body-local origins emitted during `check_body` when available;
    # otherwise fork a fresh two-tier arena over `base_origins`.
    var local_origins = (
        BodyOriginArena.from_table(body.ir.origins.copy())
        if body.ir.origins.is_base_frozen() and body.ir.origins.local_len() > 0
        else BodyOriginArena(base_origins)
    )

    # Build a single SemanticCFG directly from TypedBody CoreIR.
    result.cfg = build_semantic_cfg(body)
    if cancel.is_cancelled():
        return AnalysisResult[LifetimeResult].indeterminate(
            IndeterminateReason.CANCELLED
        )

    var check_diags: List[Diagnostic]
    if not fn_contract.is_empty() or len(callee_contracts) > 0:
        check_diags = check_lifetimes_cfg_with_contracts(
            result.cfg,
            body,
            local_origins,
            fn_contract,
            callee_contracts,
            strict_origins=opts.strict_origins,
            strict_generic_exclusivity=opts.strict_generic_exclusivity,
            line_index=line_index,
        )
    else:
        check_diags = check_lifetimes_cfg(
            result.cfg,
            body,
            local_origins,
            strict_origins=opts.strict_origins,
            strict_generic_exclusivity=opts.strict_generic_exclusivity,
            line_index=line_index,
        )
    if cancel.is_cancelled():
        return AnalysisResult[LifetimeResult].indeterminate(
            IndeterminateReason.CANCELLED
        )

    var init_res = check_init_deinit_and_asap(
        result.cfg, body, var_metas, line_index
    )
    if cancel.is_cancelled():
        return AnalysisResult[LifetimeResult].indeterminate(
            IndeterminateReason.CANCELLED
        )

    result.asap_deinit_points = init_res.asap_deinit_points.copy()
    result.suppressed_diag_count = init_res.suppressed_diag_count

    for i in range(len(check_diags)):
        if not check_diags[i].depends_on_indeterminate:
            result.diagnostics.append(check_diags[i].copy())
        else:
            result.suppressed_diag_count += 1

    for i in range(len(init_res.diagnostics)):
        if not init_res.diagnostics[i].depends_on_indeterminate:
            result.diagnostics.append(init_res.diagnostics[i].copy())
        else:
            result.suppressed_diag_count += 1

    for mi in range(len(match_results)):
        ref mres = match_results[mi]
        for di in range(len(mres.diagnostics)):
            if not mres.diagnostics[di].depends_on_indeterminate:
                result.match_diagnostics.append(mres.diagnostics[di].copy())
                result.diagnostics.append(mres.diagnostics[di].copy())
            else:
                result.suppressed_diag_count += 1

    return AnalysisResult[LifetimeResult].known(result^)


def check_file_lifetimes(
    bodies: List[TypedBody],
    base_origins: OriginTable,
    opts: LifetimeOptions = LifetimeOptions(),
    cancel: CancelToken = CancelToken.none(),
) -> List[Diagnostic]:
    """Run lifetime checking across all checked bodies in a file.

    Returns deterministically sorted, deduplicated diagnostics.
    """
    var engine = DiagnosticEngine()
    for i in range(len(bodies)):
        if cancel.is_cancelled():
            break
        var res = check_body_lifetimes(bodies[i], base_origins, opts, cancel)
        if res.is_known():
            if case .some(ref lr) = res.value:
                for di in range(len(lr.diagnostics)):
                    _ = engine.emit(lr.diagnostics[di].copy())
    return engine.ordered_deduplicated()
