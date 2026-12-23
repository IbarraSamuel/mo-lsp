"""Phase 5 transient per-run scratch state (`Phase5Scratch`).

Holds transient allocations previously mutated onto `dm.arenas.origins` during
Phase 5 (projected/casted/promoted `OriginId`s and `OriginSet` slices), keeping
`dm: DeclMaterializer` and `dm.arenas` strictly read-only (`imm`) across every
file in `src/mo_check/lifetimes/`.
"""

from std.collections import List

from mo_check.ir.origins import OriginArena, OriginSetElem
from mo_check.loader.decl_bridge import DeclMaterializer


struct Phase5Scratch(Movable):
    """Per-run transient scratch state for Read-Only Phase 5."""

    var origins: OriginArena
    var promoted_sets: List[List[OriginSetElem]]

    def __init__(out self, dm: DeclMaterializer):
        self.origins = dm.arenas.origins.clone()
        self.promoted_sets = List[List[OriginSetElem]]()
