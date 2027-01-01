# 00 — Architectural Overview & Design Philosophy

## 1. Design Philosophy & Scope

`mo-lsp` (`src/mo_v4/`, promoted as the sole **`bin/mo-check`** and **`bin/mo-lsp`**) is a standalone, compiler-grade semantic checker and concurrent stdio JSON-RPC 2.0 Language Server for Mojo packages and programs, written in stable **Mojo `1.3.0`** (`421b1046`, pinned in [`pixi.toml`](../../pixi.toml)). Every IR structure, semantic rule, and dialect decoder is derived directly from the Mojo compiler ground truth (`$MO_V4_MODULAR_DIR` at tag `mojo/v1.3.0`: `.td` dialect definitions, `MojoParser`, `ModuleLoader`, `LowerSemanticCF`, `CheckLifetimes`, `mojo-lsp-server`, and real `.mojoc` archives).

Legacy v3 (`src/mo_check/`) has been completely removed; v4 (`src/mo_v4/`) supersedes it across both batch checking (`bin/mo-check`) and concurrent LSP serving (`bin/mo-lsp`). See [`../../README.md`](../../README.md) and [`../v4/README.md`](../v4/README.md) for current metrics, CLI contracts, and benchmarks.

### Core Architectural Pillars

1. **Lossless Green/Red CST (`src/mo_v4/syntax/`)**: Indentation-aware lexer, lossless Green/Red syntax tree supporting incremental range splicing, col-0 unclosed-delimiter recovery, and compact `ItemTree` summaries for fast workspace indexing and early-cutoff invalidation.
2. **CoreIR & Zero-Copy `mmap` `FrozenBaseImage` (`src/mo_v4/core_ir/`, `src/mo_v4/mojoc_base/`)**: Decodes precompiled `.mojoc` archives (`MPKG` v1/v2 + `libzstd` + `MLIR24.0.0git` bytecode) through 6 `.td`-generated dialect decoders (9 generated files total under `generated/`) (`tools/gen_mojoc_decoders.py`) into the 31-section `MOV4BASE` v1 flat format (`base_1.3.0_<sha>.moimg`, schema salt **`mov4-base-v10`**, including `SEC_DECL_META = 31` for deprecation and `since_version` metadata). Cold builds serialize atomically; warm starts `mmap` read-only in microseconds with zero hardcoded stdlib stub tables.
3. **Single CoreIR Comptime Interpreter (`src/mo_v4/interp/`)**: One unified CoreIR interpreter (with zero dependency on `sema_*`) handles symbolic parameter folding, `comptime if`/`match`/`for`/`guard`/`assert`, `reflect[T]`, instantiation, and builtins — with fail-closed `ComptimeFFIPolicy.DISABLED_CLI` and `DISABLED_LSP` defaults (no `dlopen`/`dlsym` unless explicitly opted in on CLI).
4. **Bidirectional Body Checking & `TypedBody` Lifetimes (`src/mo_v4/sema_*`, `src/mo_v4/lifetimes/`)**: Separates `sema_infer`, `sema_traits`, `sema_overload`, and `sema_expr` (`check_body` emitting `TypedBody` IR with zero `"Unknown"` wildcards), feeding a standalone `lifetimes/` layer covering semantic CFGs, `__accesses(...)` contracts, call-site exclusivity, init/deinit bitvectors, interior origins, and match-exhaustiveness space.
5. **Concurrent `perno` LSP Runtime (`src/mo_v4/lsp/`, `third_party/perno`)**: Built on `third_party/perno` (`v1.3.2`, `be7a4b2d9bcbca756ac83ba7f237149200341c99`) providing non-blocking framed stdio transport, prioritized scheduling, bounded caches, `$/sync` and `$/cancelRequest`, deterministic replay (`--record-transcript`/`--replay`), and `sim_run` DST testing.
6. **Clean CLI / LSP Separation**: `src/mo_v4/cli/` depends solely on `engine` (zero dependency on `lsp`). Codegen / LLVM / GPU lowering is permanently out of scope.

---

## 2. Structural Defects Eliminated from Earlier Generations

| Legacy Anti-Pattern | Failure Mode | Architectural Elimination in `src/mo_v4/` |
|---|---|---|
| **`TYPE_UNKNOWN` wildcards** | Unresolved projections silently unified as wildcards, hiding real errors. | Explicit symbolic, bottom (`never`), transient contextual, and post-diagnostic error states with mandatory `DiagId` attribution. |
| **Hardcoded stdlib stubs** | Stub packs drifted from real `std.mojoc` and missed third-party packages. | Direct `.mojoc` binary decoding via `.td`-generated decoders into `MOV4BASE` v1 (`FrozenBaseImage`), enforced by `lint_v4.py` (`no_hardcoded_stdlib_tables`). |
| **Dual evaluators / duplicated lowering** | Divergent AST vs bytecode comptime evaluation and repeated cold `.mojoc` decoding. | Single `interp/` CoreIR interpreter + persistent mmap `.moimg` (`mov4-base-v10`) shared across CLI and LSP processes. |
| **Un-tracked byte-reparse & HOL blocking** | Full-file re-checks stalled interactive completion/hover during typing bursts. | Lossless Green/Red CST incremental edits, COW delta `GreenArena`, `VfsStore` overlays, `query_db` caching, bounded `CompletionCache` imported-member cache, and concurrent `perno` scheduling with live in-flight `$/cancelRequest` dispatch thread. |
| **Silent depth caps / silent `except:` handlers** | Hidden false negatives and swallowed LSP errors. | Enforced statically by `lint_v4.py --strict-warnings` (`no_silent_depth_caps`, `no_lsp_silent_except`, `upstream_citations` across all 46 semantic modules). |
| **Coupled monolithic package** | Long rebuilds and circular imports across semantic subsystems. | Strictly acyclic 17-layer DAG (`114` files, `193,666` LOC, `76` edges, `0` cycles) with content-addressed per-layer `.mojoc` precompilation (`tools/v4_layer_cache.py`). |

---

## 3. Comparison: Full Compiler vs. `mojo-lsp-server` vs. `mo-lsp` v4

| Stage / Capability | `modular` Compiler (`Pipeline.cpp`) | Official `mojo-lsp-server` | `mo-lsp` v4 (`bin/mo-check` / `bin/mo-lsp`) |
|---|---|---|---|
| **Package & `.mojoc` Loading** | `ModuleLoader` + lazy `BytecodeReader` | `resolveForLSP`: main-file bodies only | Full `vfs/` + `resolve/` + `.td`-generated `mojoc_base/` into mmap `FrozenBaseImage` (`.moimg`, `mov4-base-v10`) |
| **Syntax & Editing** | Fresh parser per edit | Fresh parse on edit | Lossless Green/Red CST (`syntax/`) + incremental reparse (COW delta `GreenArena`) + `ItemTree` + method/col-0 delimiter recovery |
| **Inference, Traits & Overloads** | `MojoParser` + `VerifyParameters` | Main file `MojoParser` only | `sema_infer/`, `sema_traits/`, `sema_overload/`, `sema_expr/` (`TypedBody`) |
| **Comptime Evaluation** | `ElaborateGenerators` + `BytecodeInterpreter` | Omitted (`runCheckLITPipeline` only) | Single CoreIR interpreter (`interp/`) with fail-closed FFI policies (`DISABLED_CLI` / `DISABLED_LSP`) |
| **Origins, Exclusivity & Lifetimes** | `LowerSemanticCF` + `CheckLifetimes` | Runs only when `!hasParserErrors` | `lifetimes/` over `TypedBody` (`cfg`, `access_contract`, `exclusivity`, `init_deinit`, `interior`, `match_space`) |
| **LSP Protocol & Runtime** | N/A | Subset of LSP methods (no `documentSymbol`, `implementation`, `prepareRename`, cross-file `rename` on top-level/params) | Concurrent `perno` server (`0.4.0`): 18 default capability keys (`20` with `--extended-capabilities`), `mo-lsp/virtualDocument`, `$/sync`, live `$/cancelRequest`, full `notebookDocument/*` cell translation, closed-file `workspace/symbol` (`--max-workspace-files 2048`), `lsp_diff` `DIVERGE=0, V4_FAIL=0` |
| **Codegen / LLVM** | `LowerLIT` + LLVM | Omitted | Omitted |

---

## 4. End-to-End Checking & LSP Flow

```text
  [.mojo sources / VFS overlays] + [.mojoc MPKG/zstd/MLIR24 archives]
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. Lossless Syntax & Base Image (syntax/, mojoc_base/, vfs/)            │
  │  • Lexer & Green/Red CST (incremental edit splice) + ItemTree           │
  │  • Cold: .td-generated decoders -> CoreIR -> atomic MOV4BASE v1 .moimg  │
  │  • Warm: POSIX mmap FrozenBaseImage (mov4-base-v10, 31 sections)         │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 2. Resolution, Signatures & Query Caching (resolve/, sig/, query_db/)   │
  │  • Package precedence, scopes, imports, re-exports, SEC_DECL_META       │
  │  • Memoized DeclSignature & where-clause parsing                        │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 3. CoreIR Comptime Interpreter (interp/)                                │
  │  • Symbolic folding, instantiation, builtins, reflect[T]                │
  │  • Fail-closed ComptimeFFIPolicy (DISABLED_LSP / DISABLED_CLI default)  │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 4. Bidirectional Body Checking (sema_infer/traits/overload/expr/)       │
  │  • param_inf, trait conformances, 4-tier OverloadFitness                │
  │  • check_body -> TypedBody (closures, decorators, linear, match, where) │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 5. Lifetimes, Origins, Exclusivity & Match Space (lifetimes/)           │
  │  • Semantic CFG over TypedBody, __accesses contracts, interior origins  │
  │  • Call-site exclusivity, init/deinit bitvectors, MatchCoveringSpace    │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 6. Frontends (engine/ -> cli/ | lsp/)                                   │
  │  • bin/mo-check: human, JSON Schema v1 (incl. summary.files), NDJSON    │
  │  • bin/mo-lsp: concurrent perno stdio JSON-RPC 2.0 server (v0.4.0)      │
  └─────────────────────────────────────────────────────────────────────────┘
```
