"""Public surface of `mo_v4.lifetimes` (Wave 7: CFG, Origins, Exclusivity, Init/Deinit & Match Space)."""

from mo_v4.lifetimes.access_contract import (
    AccessContract,
    AccessEntry,
    AccessKind,
    check_access_contract,
    check_access_contract_origin,
    parse_accesses_contract,
    resolve_contract_origins,
)
from mo_v4.lifetimes.cfg import (
    CfgBlock,
    CfgBlockId,
    CfgEdge,
    CfgEdgeKind,
    CfgOpRef,
    CfgTerminator,
    CfgTerminatorKind,
    DeadCodeSite,
    LoopInfo,
    SemanticCFG,
    build_semantic_cfg,
    build_semantic_cfg_for_region,
)
from mo_v4.lifetimes.check_lifetimes import (
    check_lifetimes_cfg,
    check_lifetimes_cfg_with_contracts,
)
from mo_v4.lifetimes.exclusivity import (
    ActiveBorrow,
    ExclusivityChecker,
    ExclusivityState,
    ExclusivityViolation,
)
from mo_v4.lifetimes.init_deinit import (
    AsapDeinitPoint,
    DestroyMode,
    FieldLifeMeta,
    InitBitvectorState,
    InitDeinitResult,
    LIFE_FLAG_CONSUME,
    LIFE_FLAG_DEPENDS_INDET,
    LIFE_FLAG_EXPLICIT_DEINIT,
    LIFE_FLAG_HAS_INIT,
    LIFE_FLAG_IMPLICIT_DROP,
    LIFE_FLAG_NO_INIT,
    SlotLifeState,
    VarLifeMeta,
    check_init_deinit_and_asap,
)
from mo_v4.lifetimes.interior import (
    InteriorBinding,
    InteriorOriginEntry,
    InteriorOriginTracker,
    InteriorState,
)
from mo_v4.lifetimes.match_space import (
    MATCH_CODE_ACTION_KIND,
    MATCH_CODE_ACTION_TITLE,
    MAX_MATCH_PRODUCT_ARITY,
    MAX_MATCH_PRODUCT_CELLS,
    MAX_SUGGESTED_CASES,
    MatchCaseInput,
    MatchCoveringSpace,
    MatchCoveringSpaceKind,
    MatchDim,
    MatchExhaustivenessResult,
    MatchPattern,
    MatchPatternKind,
    MatchPatternNode,
    PatternSpace,
    PatternSpaceKind,
    PatternSpaceNode,
    UnionVariantSpec,
    check_match_exhaustiveness,
    format_case_arms,
)
from mo_v4.lifetimes.origins import (
    BodyOriginArena,
    OriginSet,
    PlacePath,
    PlaceStep,
    PlaceStepKind,
    create_interior_origin,
    origin_covers,
    union_origin_list,
    union_origins,
)
from mo_v4.lifetimes.pipeline import (
    LifetimeOptions,
    LifetimeResult,
    check_body_lifetimes,
    check_file_lifetimes,
)
