# 00 — Architectural Overview & Design Philosophy

## 1. Design Philosophy & Scope

`mo-check` (`src/mo_check/`) is a standalone, compiler-grade semantic checker for Mojo packages and programs, written in stable **Mojo `1.3.0`** (`421b1046`, pinned in `pixi.toml`). Every IR structure, semantic rule, and phase contract is derived directly from the Mojo compiler ground truth in `/Users/samuel/coding/mojo/modular` (`tag: mojo/v1.3.0`: `LIT`/`KGEN` dialects, `MojoParser`, `ModuleLoader`, `LowerSemanticCF`, `CheckLifetimes`, and real `.mojoc` archives).

### Core Goals
1. **Compiler-Grade Semantic Fidelity**: Model Mojo's static and compile-time semantics — two-domain `PValue` vs runtime SSA evaluation, De Bruijn parameter scoping, nominal and conditional traits, variadic `TypeList`/`ParameterList`, 5-layer canonical origins, `__accesses(...)` access refinement, linear (`not Deinitable`) value semantics, and ASAP `__deinit__` lifetimes — while remediating verified compiler bugs (`MOCO-*`, see [`docs/PLAN.md`](../PLAN.md#42-moco--remediation-catalog-23-verified-ids)).
2. **Zero Stubs via Direct `.mojoc` Binary Ingestion**: Decode `.mojoc` archives (`MPKG` v1/v2 + zstd + `MLIR24.0.0git` bytecode) directly into the same `DeclArena` used for `.mojo` sources. Zero source/interface stub packs exist.
3. **Zero `"Unknown"` Type Fallbacks**: Valid expressions never degrade to an `"unknown"` wildcard. Pre-resolution slots (`DeclResolvedness.unresolved_slot`), pre-contextual expressions (`UValue`), symbolic parameters (`ParamIndexType`/`ParamDeclType`), unevaluated projections (`TypeProjectionType`), bottom (`NeverType`), and post-diagnostic poison (`ErrorType(DiagId)`) each have an exact, non-permissive role.
4. **Value-Oriented Arena IR & Tracked Origins**: Represent IR entities as 32-bit `UInt32` newtype IDs indexing contiguous `List[T]` arenas, hash-consed for `O(1)` identity and `O(|V|)` DAG traversal, using tracked parametric origins and `__accesses(...)` rather than `Untracked`/`AnyOrigin` escapes.

### Explicit Non-Goals & Scope Boundary
- **Live Stdio JSON-RPC 2.0 LSP Server (`bin/mo-lsp`, Landed in M12)**: Built atop the M11 incremental VFS/snapshot engine (`vfs/`, `workspace/`), semantic indices (`index/`), and `LspQueryApi` (`query/`), Milestone M12 added the L10 stdio JSON-RPC 2.0 transport (`src/mo_check/lsp/`, `cmd/mo_lsp_cli.mojo` -> `bin/mo-lsp`, **15-package DAG / 135 modules**), converged `modular/max` (`146/146` `0/0`), and gated `modular/max/kernels/src` (`611/611`, `< 250 MiB` peak RSS; see [`docs/PLAN.md`](../PLAN.md#m12--external-scale-corpus-max--kernels--lsp-json-rpc-transport-done-8dcb2cf670bdf0)).
- **No Codegen / LLVM / GPU Lowering**: Checking stops after Phase 5 (semantic CFG, origins/exclusivity, lifetimes) and Phase 6 (diagnostic rendering).
- **No Source Stubs or External Repo Embedding**: External corpora (`motoml`, `mostra`, `mnist_mojo`, `modular`) remain strictly external read-only validation targets.

---

## 2. Structural Defects Eliminated from v1 (`53c259b`)

The archived v1 prototype (`branch v1`, `53c259b`) suffered from seven recurring structural defects eliminated by construction in the current architecture:

| v1 Anti-Pattern (`53c259b`) | Failure Mode in v1 | Architectural Elimination in `mo-check` |
|---|---|---|
| **1. `TYPE_UNKNOWN = 0` wildcard** | Unresolved projections silently unified as wildcards, hiding real type errors. | Zero `Unknown` variant in `TypeKind`; post-diagnostic poison uses `ErrorType(DiagId)` (Rule E1), which never unifies or wins overloads. |
| **2. `std_stubs` / `MOPACK02` text stubs** | Stubs drifted from real stdlib (e.g., `Float64` missing `Hashable`) and could not inspect third-party `.mojoc` packages. | Direct `.mojoc` binary decoding ([`02`](02-mojoc-and-package-resolution.md)) into `DeclArena` via `PackageProvider`/`DeclMaterializer`. |
| **3. String-serialized types + parallel `OriginTree`s** | Alias unwrapping dropped/mis-rebased origins and collided local vs imported same-named structs. | Nominal `DeclId` baked into `TypeKind.struct_type(DeclId, SliceSpan)` + intrinsic 5-layer `OriginArena` DAG. |
| **4. Un-interned alias expansion & truncation epochs** | `depth > 80` / `16384`-byte cutoffs caused `O(2^N)` timeouts on `Pair[U_511, U_511]` and silent false negatives. | Hash-consed `TypeArena` + `ActiveDeclStack` cycle detection: `Pair[U_511, U_511]` stays `O(|V|)` (`512` nodes) with zero truncation epochs. |
| **5. Split guided vs unguided passes** | Ad-hoc skip tables (`checked_assign_rhs`, `eff_opt_tuple`) caused duplicate `IF_EXPR` errors and unsound tuple widening. | Single bidirectional `synthesize`/`check` pass ([`05`](05-type-inference-and-overloads.md)) threading `ExprDest` downward and `UValue` upward. |
| **6. `PARAMETER` / `<dynamic>` / `DType.*` wildcards** | Accepted invalid `DType.float64` in `where T == Int`, invalid `Some[Trait]` calls, and `List[T]`/`List[Int]` mismatches. | Typed `PValue.dtype_val`, rigid `ParamIndexType`/`ParamDeclType`, and `SomeTraitType`/`TraitIntersectionType` solved via `PropositionFold`. |
| **7. Global mutable solver flags & cascading diags** | Early returns leaked recursion state; flat scopes leaked shadowing; single `where` errors cascaded into duplicate diagnostics. | Stack-scoped `SolverContext`, lexical `ScopeKind.block` scopes, AST `ParenExpr` spans, Rules E1–E4 + AST-scoped cascade suppression (`StmtErrorRange`), and v3 layered snapshots (`FrozenArc[WorkspaceBase]`, `WorkspaceSignatureOverlay`, `FileBodyArena`, `BridgeQueryCtx`/`EvalQueryCtx`/`InferQueryCtx`, `VfsStore`, `WorkspaceDb`; landed in M11). |

---

## 3. Comparison: Full Compiler vs. `mojo-lsp-server` vs. `mo-check`

| Stage / Capability | `modular` Compiler (`Pipeline.cpp`) | Official `mojo-lsp-server` (`MojoServer.cpp:964-990`) | `mo-check` Standalone Checker |
|---|---|---|---|
| **Package & `.mojoc` Loading** | `ModuleLoader` + lazy `BytecodeReader` | `resolveForLSP`: main-file bodies only; external decls stopped at signature depth | Full `ModuleLoader` decoupled via `FileSystemProvider` (`vfs/`), `MPKG`/zstd/MLIR24 `.mojoc` decoder into decode-once `FrozenArc[WorkspaceBase]`, lazy signature-first + incremental `WorkspaceDb` / `LspQueryApi` / `bin/mo-lsp` stdio JSON-RPC 2.0 server (`index/`, `workspace/`, `query/`, `lsp/`) |
| **Inference, Traits & Constraints** | `MojoParser` (`ParamInf`, `OverloadSet`, `PropositionFold`) + `VerifyParameters` | Main file `MojoParser` only; skips `mlir::verify` & `eraseUnreachableDecls` | Bidirectional `synthesize`/`check`, `ParamInf`, 4-tier `OverloadFitness`, `PropositionFold` + `MOCO-*` remediations |
| **Comptime & Elaboration** | `ElaborateGenerators` + `BytecodeInterpreter` + `kgen.param.assert` | **Omitted** (`runCheckLITPipeline` only) — non-builtin `comptime assert`, non-builtin comptime folds, and delayed `downcast`/`get_witness` errors go undiagnosed | **Included (Bounded)**: symbolic folding, `O(|V|)` DAG normalization, bounded AST/comptime evaluation, `comptime if`/`match`/`for`/`guard`/`assert` refinement |
| **Origins, Exclusivity & Lifetimes** | `LowerSemanticCF` + `CheckLifetimes` | Runs only when `!hasParserErrors` | **Read-Only Phase 5 (`imm dm`)**: `O(1)` semantic CFG + dead-arm pruning, 5-layer origins (`OriginElement`), end-to-end `__accesses` (`access_contract`/`access_check`), `ExclusivityChecker`, `InteriorOriginTracker`, field init bitvectors & `DestroyMode`, ASAP `__deinit__`, linear `not Deinitable` |
| **Codegen / LLVM** | `LowerLIT` + `LowerArgConventions` + LLVM | Omitted | Omitted |

---

## 4. End-to-End 6-Phase Checking Model

**Phases 2, 3, and 4 are demand-driven and interleaved**, while **Phase 5 runs strictly post-pruning and pre-erasure** (after types/comptime values finalize and dead concrete `comptime if`/`match` arms are pruned, while parametric arms remain under their `WhereAssumptionSet` refinements and all `OriginId`s remain intact):

```text
  [.mojo sources] + [.mojoc MPKG/zstd/MLIR24 archives]
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 1: Package Discovery & .mojoc/Source Parsing (syntax/, mojoc/)    │
  │  • ModuleLoader precedence & -I root / namespace merging                │
  │  • MPKG v1/v2 + zstd + MLIR24 decoder -> DeclEntry(unparsed)            │
  │  • .mojo lexer/parser -> FileAstArena + DeclEntry(unparsed)             │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼  (Demand-Driven Interleaved Loop across Phases 2 ↔ 3 ↔ 4)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 2: Scope & Signature Resolution (loader/, eval/sig_finalize.mojo) │
  │  • ScopeId tree (file, package, struct, fn, block) & imports            │
  │  • DeclSignature extraction, De Bruijn ParamIndexRef, ComptimeEvalBridge│
  │  • Phase 2b SignatureFinalizer (immutable DeclSignature) & cycle check  │
  └──────────────────────────┬──────────────────────────▲───────────────────┘
                             │ requires types/traits    │ triggers lazy decls
                             ▼                          │
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 3: Bidirectional Inference, ParamInf & Traits (sema/)             │
  │  • synthesize(ExprId) / check(ExprId, ExprDest) with UValue & zero      │
  │    Unknown types (ErrorType(DiagId) only post-diagnostic)               │
  │  • ParamInf / ParamMatcher (//, _, ..., TypeList, ParameterList)        │
  │  • 4-tier OverloadFitness, nominal/&/Some[Trait]/where/not conformances │
  └──────────────────────────┬──────────────────────────▲───────────────────┘
                             │ requires comptime vals   │ folds PValues/types
                             ▼                          │
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 4: Comptime Symbolic Folding & Bounded Evaluation (eval/)         │
  │  • Two-domain PValue vs runtime SSA; SOP & O(|V|) DAG normalization     │
  │  • Bounded comptime evaluator (step/depth/memory budgets)               │
  │  • comptime if/match/for/guard/assert refinement, reflect, materialize  │
  └─────────────────────────────────────────────────────────────────────────┘
         │  (All types resolved, origins intact, concrete dead arms pruned)
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 5: Read-Only Origin, Exclusivity & Lifetime Checking (lifetimes/) │
  │  • seal_for_phase5 + imm dm + Phase5Scratch; O(1)-indexed SemanticCFG   │
  │  • 5-layer OriginNode (OriginElement/witness_origin), __accesses engine │
  │  • Call-site ExclusivityChecker, callee access_check, InteriorTracker   │
  │  • Field-sensitive init bitvectors, DestroyMode, ASAP __deinit__, linear│
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 6: Diagnostic Rendering (diag/, cli/)                             │
  │  • Primary DiagId + FileSpan + notes + custom `else "..."` messages     │
  │  • Human & JSON v1 rendering + Rules E1–E4 cascade suppression          │
  └─────────────────────────────────────────────────────────────────────────┘
```
