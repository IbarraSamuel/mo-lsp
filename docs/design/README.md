# `mo-lsp` v4 Design Blueprint

Architectural and Mojo `1.3.0` semantic specification for `mo-lsp` (`src/mo_v4/`, strictly acyclic **17-layer DAG / 114 `.mojo` files / 193,666 LOC**, promoted as the sole `bin/mo-check` and `bin/mo-lsp`), targeting stable **Mojo `1.3.0`** (`421b1046`, pinned in [`pixi.toml`](../../pixi.toml)).

- **Legacy v3 Removed**: Legacy `src/mo_check/` and its build/test tooling have been completely removed and replaced by `src/mo_v4/`. See [`../../README.md`](../../README.md) and [`../v4/README.md`](../v4/README.md) for active v4 delivery reports, CI, and benchmarks.
- **Ground Truth**: Modular compiler sources (`$MO_V4_MODULAR_DIR` at tag `mojo/v1.3.0`: `LIT`/`KGEN`/`POP`/`CO`/`HLCF` dialects, `MojoParser`, `ModuleLoader`, `LowerSemanticCF`, `CheckLifetimes`, `mojo-lsp-server`) and live `.mojoc` packages compiled by the pinned Mojo `1.3.0` toolchain.
- **External Validation Targets**: `modular` (`Mojo/stdlib`, `max/mojo`, `max/kernels/src`, `Mojo/test/mojo-parser`, `Mojo/test/mojo-lsp-server`) and optional sibling projects (`motoml`, `mostra`, `mnist_mojo`) are referenced read-only via environment paths (`MO_V4_MODULAR_DIR`, `MO_V4_DEPS_DIR`) and never copied into this repository.
- **How to Read `02`–`08` & `10`**: Documents `00` and `01` describe the live **17-layer `src/mo_v4/`** architecture directly. Documents `02`–`08` and `10` document **Mojo `1.3.0` language semantics, wire layouts, and invariants** that still apply to v4, annotated with v4 package mapping notes (`src/mo_v4/`).
- **Source-of-Truth Rule**: Concrete Mojo data structures and algorithms live in `src/mo_v4/`; these documents specify contracts, wire layouts, semantic invariants, and language rules.

## Blueprint Index

| File | Subsystem / Purpose | v4 Primary Package(s) |
|---|---|---|
| [`00-overview.md`](00-overview.md) | Architectural overview: Green/Red CST, CoreIR, `FrozenBaseImage` mmap (`mov4-base-v10`), `perno` concurrent LSP, single CoreIR interpreter, `TypedBody` lifetimes | `src/mo_v4/` |
| [`01-architecture-and-ir.md`](01-architecture-and-ir.md) | Live 17-layer `src/mo_v4/` acyclic DAG (114 files, 193,666 LOC, 76 edges), typed `UInt32` IDs, 31-section `MOV4BASE` v1 `flat_format.mojo` (incl. `SEC_DECL_META = 31`), `base/diag.mojo` JSON v1 & Modular NDJSON | `base`, `core_ir`, `mojoc_base`, `engine`, `lsp`, `cli` |
| [`02-mojoc-and-package-resolution.md`](02-mojoc-and-package-resolution.md) | `MPKG` v1/v2 layout, `libzstd` decompression, `MLIR24.0.0git` bytecode, dialect tags/ODS properties, package precedence & namespace resolution | `mojoc_base`, `resolve`, `vfs` |
| [`03-comptime-evaluation.md`](03-comptime-evaluation.md) | Two-domain `PValue` vs runtime SSA evaluation, `comptime if`/`match`/`for`/`guard`/`assert`, `reflect[T]`, `materialize[v]()` | `interp` (single CoreIR interpreter) |
| [`04-parameters-generics-and-variadics.md`](04-parameters-generics-and-variadics.md) | De Bruijn scoping, passing kinds (`//`, `/`, `*`, `*Ts`, `*vals`), auto-parameterization, `param_inf.mojo`/`param_matcher.mojo` (upstream `ParamInf`/`ParamMatcher` semantics), `where` solving, variadics | `core_ir`, `sig`, `sema_infer`, `sema_traits` |
| [`05-type-inference-and-overloads.md`](05-type-inference-and-overloads.md) | Zero-`Unknown` bidirectional inference, contextual typing, literals, lambdas, 4-tier `OverloadFitness`, function subtyping | `sema_expr`, `sema_overload`, `sema_infer` |
| [`06-trait-system.md`](06-trait-system.md) | Nominal traits, `&` composition, `Some[Trait]`, associated `comptime` members, conditional `where`/`not` conformances, `__extension`, `downcast`/`upcast` | `sema_traits`, `sig` |
| [`07-origins-and-interior-origins.md`](07-origins-and-interior-origins.md) | 5-layer origin algebra (incl. `OriginElement`), `__accesses(...)`, parametric `ref` defaults, exclusivity, interior origins, subtree views | `core_ir/origins.mojo`, `sema_expr`, `lifetimes` |
| [`08-value-semantics-and-lifetimes.md`](08-value-semantics-and-lifetimes.md) | Lifecycle traits, linear `not Deinitable` types, argument conventions, `enum`/`union`, init bitvectors, ASAP `__deinit__`, `match`, `with`, typed `try`/`except` | `lifetimes`, `sema_expr/linear_checks.mojo` |
| [`10-worked-traces-and-validation.md`](10-worked-traces-and-validation.md) | Worked Mojo `1.3.0` end-to-end semantic traces and v4 oracle/conformance validation mapping | `tests/v4/`, `tools/v4_oracles/` |
| [`../PLAN.md`](../PLAN.md) | Master plan status (v4 completion + historical v3 M7–M12 reference & `MOCO-*` ledger) | — |
| [`../v4/README.md`](../v4/README.md) | Index of all v4 delivery reports, `-O3` benchmarks, stage/wave snapshots, and S0 spikes | — |

*Note: The former `09` compiler-gaps document was consolidated into [`docs/PLAN.md`](../PLAN.md).*
