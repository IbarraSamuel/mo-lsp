# Wave 5 Contracts: S5 Body Checking (1:1 `MojoParser` Port) & L2 Semantic LSP

> **Historical Milestone Snapshot (Wave 5 Contract, 2026-12-23):** Point-in-time interface contract drafted during Wave 5 bring-up. Legacy `src/mo_check/` has since been deleted, and `/home/antigravity/deps/modular` below denotes the local `MO_V4_MODULAR_DIR` sparse-checkout oracle path. See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current state.

Layer DAG (strictly acyclic, shallow per-layer `.mojoc` precompiles):
`base`, `syntax`, `vfs`, `query_db`, `core_ir`, `mojoc_base`, `resolve`, `sig`
-> `sema_infer`
-> `sema_traits`
-> `sema_overload`
-> `sema_expr`
-> `engine` (adds `indices.mojo` + body checking driver)
-> `lsp` (adds L2 `completion.mojo`, `semantic_features.mojo`)
-> `cli` (independent of `lsp`).

## Core Rules (Opus v4 §2 & §4)
- **Every semantic routine cites upstream C++**: `# upstream: Mojo/lib/MojoParser/<File>.cpp:<Function>` pointing to `/home/antigravity/deps/modular/Mojo/lib/MojoParser/`.
- **Zero `mojo_source` vs `mojoc_bytecode` branches** outside `mojoc_base/`!
- **Never silently give up**: Every undecided value returns `AnalysisResult` / `Indeterminate(reason)` and **suppresses dependent errors** (`Diagnostic.depends_on_indeterminate = True`). NO silent `depth > N` caps — use `query_db` cycle detection and fuel limits (`E_FUEL_EXHAUSTED`).
- **Never cheat "0 FP" with blanket `Indeterminate`**: Every S5 gate enforces BOTH **0 FP on positive corpora (`stdlib`, `max`)** AND **≥ 95% pass rate on the 367 runnable upstream `mojo-parser` lit tests**!
- **Speculation without global mutation**: Overload trials take an immutable `InferenceState` (backed by `mo_v4.base.PersistentMap`) and return `TrialResult(new_state, diags, outcome)`. Winners commit; losers are dropped. Zero undo logs!
- **Single canonical `ErrorType` + upstream-faithful poisoning**: `var x: Int = "hi"; print(x.nope)` keeps declared type `Int` on `x` and emits BOTH:
  - `cannot implicitly convert 'StringLiteral["hi"]' value to 'Int'`
  - `'Int' value has no attribute 'nope'`
- **Keep `src/mo_check/` untouched** and follow Mojo 1.3.0 `--Werror` + ASAP rules.

## Layer Contracts

### 1. `mo_v4.sema_infer` (`src/mo_v4/sema_infer/__init__.mojo`)
Upstream: `InferenceState.cpp`, `ParamBindings.cpp`, `ParamMatcher.cpp`, `ParamInf.cpp`, `SpecializeInf.cpp`, `DeferredTypingContext.cpp`.
- `InferenceState`: immutable persistent state (`PersistentMap[SymId, ParamBinding]`, `PersistentMap[UInt32, TypeId]` metavariables, `PersistentVec[DeferredObligation]`, `FuelCounter`, `DiagId` list). Methods return a NEW `InferenceState` (never mutate shared state across trials!).
- `ParamBinding`: `(param_idx, name: SymId, kind, value_expr: ParamExprId, type_id: TypeId, is_bound: Bool, is_indeterminate: Bool)`.
- `MatchOutcome`: `MATCHED`, `MISMATCH(DiagId)`, `INDETERMINATE(IndeterminateReason)`.
- Functions: `bind_param`, `lookup_param`, `match_param_type`, `match_param_expr`, `infer_call_params`, `specialize_type`, `solve_deferred_obligations`, `apply_substitutions`.

### 2. `mo_v4.sema_traits` (`src/mo_v4/sema_traits/__init__.mojo`)
Upstream: `Traits.cpp`, `Constraints.cpp`.
- `ConformanceResult`: `CONFORMS`, `DOES_NOT_CONFORM(reason: String)`, `INDETERMINATE(IndeterminateReason)`.
- Functions (memoized via `query_db` when `ResolverContext` is provided):
  - `conforms(ctx, type_id, trait_id) -> ConformanceResult` (nominal, structural/base conformances from `FrozenBaseImage`, trait composition `A & B`, `Some[Trait]`, conditional conformances, `__extension`, negated `not Deinitable`, associated types).
  - `check_where_clause(ctx, state, clause) -> ConformanceResult`
  - `is_subtrait(ctx, sub_trait, super_trait) -> Bool`
  - `satisfies_trait_bound(ctx, state, type_id, bound) -> ConformanceResult`

### 3. `mo_v4.sema_overload` (`src/mo_v4/sema_overload/__init__.mojo`)
Upstream: `OverloadFitness.cpp`, `CallOperands.cpp`, `OverloadSet.cpp`.
- `OverloadFitness`: exact upstream fitness tiers & comparison (`BETTER`, `EQUAL`, `WORSE`) mirroring `OverloadFitness.cpp` verbatim!
- `CallOperand`: `(expr_node, name: Optional[SymId], type_id, convention, is_variadic, is_starred)`.
- `CandidateResult`: `(decl_id, fitness, state: InferenceState, diags: List[Diagnostic], status: AnalysisStatus)`.
- `OverloadResolution`: `SELECTED(CandidateResult)`, `AMBIGUOUS(List[CandidateResult])`, `NO_VIABLE(List[CandidateResult])`, `INDETERMINATE(IndeterminateReason)`.
- Functions: `match_call_operands`, `evaluate_candidate`, `resolve_overload_set`.

### 4. `mo_v4.sema_expr` (`src/mo_v4/sema_expr/__init__.mojo`)
Upstream: `ExprDest.cpp`, `ExprConversions.cpp`, `ExprNodes.cpp`, `ExprPatterns.cpp`, `IREmitter.cpp`, `StructEmitter.cpp`, `ClosureEmitter.cpp`, `StabilityMarkers.cpp`, `DocString.cpp`.
- `TypedExprInfo`: `(node_offset: UInt32, node_len: UInt32, type_id: TypeId, resolved_decl: DeclId, is_mut: Bool)`.
- `TypedBody`: owns per-body `CoreRegion` (CoreIR), body-relative `TypedExprInfo` table, local variable bindings, and `Diagnostic` list (all spans relative to item anchor!).
- `check_body(ctx, file_id, fn_node_handle, anchor_offset, base_types, base_origins, cancel) -> AnalysisResult[TypedBody]`:
  - Bidirectional checking (`ExprDest`), implicit conversions (matching upstream `ExprConversions.cpp` exact wording: `cannot implicitly convert '<src>' value to '<dst>'`, `'<type>' value has no attribute '<attr>'`!), local variable scoping, `var x: T = bad_expr` keeps `T`, control flow (`if`/`elif`/`else`/`for`/`while`/`match`/`try`/`with`/`return`/`raise`/`yield`/`break`/`continue`), closures, decorators, `comptime` annotations/assertions, struct/enum/union emitters, and `lint/` (`@deprecated`, docstring checks — opt-in).
- `check_file_bodies(ctx, file_id, text, cancel) -> Tuple[List[TypedBody], List[Diagnostic]]`.

### 5. `mo_v4.engine.indices` (`src/mo_v4/engine/indices.mojo`)
- `SpatialSpanIndex`: laminar O(log N + depth) lookup `(byte_offset) -> innermost TypedExprInfo / symbol` (partial `foo.` aware).
- `FileSymbolIndex`: symbols & references extracted from `ItemTree` + `TypedBody`.
- `WorkspaceMentionIndex`: persisted name -> `List[FileId]` index for workspace-wide references & rename across unopened files!

### 6. L2 LSP (`src/mo_v4/lsp/completion.mojo`, `src/mo_v4/lsp/semantic_features.mojo`)
- Fast completion path: incremental block reparse + prefix `check_body` up to cursor completion-point marker -> scope, member (`foo.`), contextual (`.Variant`), kwarg (`arg=`), import candidates + `completionItem/resolve` (target **p99 ≤ 10 ms**).
- L2 features: type-aware hover, signatureHelp (activeParameter), inlay hints (inferred var types + param names), workspace-wide references, rename + prepareRename, documentHighlight, typeDefinition, implementation, codeAction (fix-its mirroring upstream `--experimental-fixit`).
