# `mo-check` Semantic Checker Design Blueprint

Architectural and semantic specification for `mo-check` (`src/mo_check/`, **15-package** acyclic DAG / **135 modules**, incl. the M11 incremental `WorkspaceDb` + `LspQueryApi` engine and M12 `bin/mo-lsp` stdio JSON-RPC 2.0 server), targeting stable **Mojo `1.3.0`** (`421b1046`, pinned in [`pixi.toml`](../../pixi.toml)).

- **Ground Truth**: `/Users/samuel/coding/mojo/modular` (Mojo compiler C++ sources, `LIT`/`KGEN` dialects, stdlib, proposals, and `mojo-lsp-server`) and live `.mojoc` packages compiled by the active Mojo `1.3.*` toolchain.
- **Historical Context**: The prior v1 prototype is archived on branch `v1` (`53c259b`); design decisions that eliminate v1's structural defects are summarized in [`00-overview.md`](00-overview.md) and [`docs/PLAN.md`](../PLAN.md#4-consolidated-compiler-gap--parity-ledger).
- **External Validation Targets**: `/Users/samuel/coding/mojo/motoml`, `/Users/samuel/coding/mojo/mostra` (formerly `strata`), `/Users/samuel/coding/mojo/mnist_mojo`, and `/Users/samuel/coding/mojo/modular` are referenced read-only by path/snippet and never copied into this repository.
- **Source-of-Truth Rule**: Concrete Mojo data structures and algorithms live in `src/mo_check/`; these documents specify contracts, wire layouts, semantic invariants, diagnostic catalogs, and divergences.

## Blueprint Index

| File | Subsystem / Purpose |
|---|---|
| [`00-overview.md`](00-overview.md) | Design philosophy, non-goals, v1 anti-patterns eliminated, `mojo-lsp-server` comparison, and 6-phase checking model |
| [`01-architecture-and-ir.md`](01-architecture-and-ir.md) | 15-layer acyclic DAG (incl. L10 `lsp/`), 13 canonical 2-bit tagged `UInt32` IDs, `FrozenArc`/`CancelToken`, `IrArenas`/`FileBodyArena`/`LayeredIrView`, `WellKnownSyms`/`StdSymbols`, zero-`Unknown` `TypeKind`/`TypeArena`, `PValue`/`ParamExprNode`, 5-layer `OriginNode` algebra, De Bruijn parameterization, `.mojo`/`.mojoc` + `ComptimeEvalBridge`, 6-phase contracts, and `DiagnosticEngine` (AST-scoped cascades) |
| [`02-mojoc-and-package-resolution.md`](02-mojoc-and-package-resolution.md) | `MPKG` v1/v2 binary layout, `libzstd` decompression, `MLIR24.0.0git` bytecode reader, `LIT`/`KGEN` dialect tags & ODS properties, lazy decl materialization, and `ModuleLoader` precedence/namespace rules |
| [`03-comptime-evaluation.md`](03-comptime-evaluation.md) | Two-domain `PValue` vs runtime SSA model, 3-stage evaluation (and current AST evaluator reality), `comptime if`/`match`/`for`/`guard`/`assert`, `reflect[T]`, and `materialize[v]()` |
| [`04-parameters-generics-and-variadics.md`](04-parameters-generics-and-variadics.md) | De Bruijn scoping, passing kinds (`//`, `/`, `*`, `*Ts`, `*vals`), `_`/`...` auto-parameterization, `ParamInf`/`ParamMatcher`, `PropositionFold` (`where` solver), `TypeList`, `ParameterList`, `VariadicPack`, and `VariadicList` |
| [`05-type-inference-and-overloads.md`](05-type-inference-and-overloads.md) | Zero-`Unknown` bidirectional `synthesize`/`check`, `UValue` contextual `.member`/`{...}`/`IF_EXPR`, literals, partially untyped lambdas, 4-tier `OverloadFitness`, function subtyping, and DAG unification |
| [`06-trait-system.md`](06-trait-system.md) | Nominal traits, `&` composition, `Some[Trait]`, associated `comptime` members, conditional `where`/`not` conformances, `__extension`, orphan rules, and `downcast`/`upcast` |
| [`07-origins-and-interior-origins.md`](07-origins-and-interior-origins.md) | 5-layer origin algebra (incl. `OriginElement`), `__accesses(...)`, parametric `ref` defaults, `OriginType::covers`, `OriginSet`, `ExclusivityChecker`, `InteriorOriginTracker`, and `OriginSubtree` invalidation |
| [`08-value-semantics-and-lifetimes.md`](08-value-semantics-and-lifetimes.md) | Read-only Phase 5 (`imm dm`), lifecycle traits (`AnyType`–`TrivialRegisterPassable`), `not Deinitable` linear types, argument conventions, `enum`/`union`, `MaybeUninit`, field-sensitive init bitvectors & `DestroyMode`, ASAP `__deinit__`, `match`, `with`/`__exit__`, and heterogeneous typed `try`/`except` |
| [`../PLAN.md`](../PLAN.md) | Master v3 architecture plan, phased M7–M12 roadmap, `MOCO-*` catalog, preserved Mojo safety rules, and v1 corner-case map (`T2-E1`–`T2-E18`) |
| [`10-worked-traces-and-validation.md`](10-worked-traces-and-validation.md) | End-to-end 6-phase worked traces across `motoml`, `mostra`, `mnist_mojo`, `modular`, and corner-case regressions |

*Note: The former `09` compiler-gaps document and `FUTURE_TODO.md` were consolidated into [`docs/PLAN.md`](../PLAN.md).*
