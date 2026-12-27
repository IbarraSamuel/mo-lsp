# Wave 7 Contracts: `mo_v4.lifetimes` (Origins, Exclusivity, Init/Deinit & Match Space on TypedBody CoreIR)

> **Historical Milestone Snapshot (Wave 7 Contract, 2026-12-23):** Point-in-time interface contract drafted during Wave 7 bring-up. Legacy `src/mo_check/lifetimes/` (referenced below as a spec source) has since been deleted; current implementation lives in `src/mo_v4/lifetimes/`. See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current state.

Layer DAG (strictly acyclic):
`base`, `syntax`, `query_db`, `core_ir`, `mojoc_base`, `resolve`, `sig`, `interp`, `sema_infer`, `sema_traits`, `sema_overload`, `sema_expr`
-> **`lifetimes`**
-> `engine`, `lsp`, `cli`.

## Architectural Rules (Opus v4 §3.7)
1. **Single CFG built once from `TypedBody` CoreIR** (zero AST re-walk, zero `phase5_seal` re-lowering!).
2. **Two-tier origins**: read-only `FrozenBaseImage` origin view + query-local `BodyOriginArena` (`OriginTable.fork_local()`) — **ZERO global `OriginArena` cloning!**
3. **Upstream traceability**: Cite `# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp` and `# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp`.
4. **Never guess**: Unresolved/symbolic places or origins produce `Indeterminate` (suppressing dependent errors).
5. **Re-use v3 domain knowledge as specs/tests** (e.g. `src/mo_check/lifetimes/` `__accesses`, `DestroyMode`, `MatchCoveringSpace`, interior origins), NOT as default code divergence from `mojo 1.3.0`.
6. **Compile lock & opt level**: Always use `flock /tmp/mo_v4_compile.lock` (or `tools/v4_test.py`). NEVER use `-O0`.

## `mo_v4.lifetimes` Public Surface (`src/mo_v4/lifetimes/__init__.mojo`)
- `cfg.mojo` (`LowerSemanticCF.cpp`): `CfgBlockId`, `CfgEdge`, `CfgTerminator`, `CfgOpRef`, `CfgBlock`, `SemanticCFG`, `build_semantic_cfg(body: TypedBody) -> SemanticCFG` (dominators/post-dominators, loops, reachability, dead-code blocks).
- `origins.mojo`: `BodyOriginArena` (wraps `OriginTable.fork_local()`), `PlacePath`, `OriginSet`, `origin_covers(table, sup, sub) -> AnalysisResult[Bool]`, `create_interior_origin`, `union_origins`.
- `access_contract.mojo`: `AccessKind` (`READ`, `MUT`, `TAKE`, `INIT`, `DEINIT`), `AccessContract`, `parse_accesses_contract`, `check_access_contract`.
- `exclusivity.mojo`: `ActiveBorrow`, `ExclusivityState`, `ExclusivityChecker` (call-site overlapping mutable/immutable borrow conflict detection, `E_EXCLUSIVITY_CONFLICT`).
- `interior.mojo`: `InteriorOriginTracker` (flow-sensitive interior origin tracking & invalidation on container mutation/reassignment, `E_INTERIOR_INVALIDATED`).
- `check_lifetimes.mojo` (`CheckLifetimes.cpp`): `check_lifetimes_cfg(cfg, body, table, opts) -> List[Diagnostic]` running exclusivity, access contracts, interior invalidation, and escaping-reference checks.
- `init_deinit.mojo`: `DestroyMode` (`TRIVIAL`, `EXPLICIT`, `CONDITIONAL`, `LINEAR_NON_DEINITABLE`), `InitBitvectorState` (field-sensitive init/uninit/moved tracking across CFG join points), `check_init_deinit_and_asap` (`E_USE_UNINIT`, `E_USE_AFTER_MOVE`, `E_LINEAR_ABANDONED`, `E_DOUBLE_DEINIT`, ASAP `__deinit__` insertion schedule, `not Deinitable [else "..."]` custom message).
- `match_space.mojo`: `PatternSpace`, `MatchCoveringSpace`, `MatchExhaustivenessResult`, `check_match_exhaustiveness` (supports `Bool`, `enum`, `union`, `Int`/wildcards, computes exact missing case patterns and quick-fix scaffold text for LSP `code-action-match*.test`!).
- `pipeline.mojo`: `LifetimeOptions(strict_origins: Bool, strict_generic_exclusivity: Bool)`, `LifetimeResult(cfg, diagnostics, asap_deinit_points, match_diagnostics)`, `check_body_lifetimes(body, base_origins, opts, cancel) -> AnalysisResult[LifetimeResult]`, `check_file_lifetimes(bodies, base_origins, opts, cancel) -> List[Diagnostic]`.
