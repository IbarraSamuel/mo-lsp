# 03 — Compile-Time Evaluation, `comptime` Control Flow, Reflection & Materialization

> **v4 Package Mapping Note:** In `mo-lsp` v4 (legacy `src/mo_check/` removed), compile-time evaluation is implemented as a **single CoreIR interpreter** in **`src/mo_v4/interp/`** (`value.mojo`, `memory.mojo`, `eval.mojo`, `builtins.mojo`, `symbolic.mojo`, `ffi.mojo`, `queries.mojo`, `instantiate.mojo`) with zero dependency on `sema_*` and zero `mojo_source`/`mojoc_bytecode` branches outside `mojoc_base/`. Symbolic DAG canonicalization lives in `src/mo_v4/core_ir/param_expr.mojo` and `src/mo_v4/interp/symbolic.mojo`, memoized through `src/mo_v4/query_db/engine.mojo`. Unmarked short module paths in the body prose (e.g., `eval/...`, `ir/...`) refer to the historical v3 layout superseded by the v4 modules listed above.

This document specifies **Phase 4 (Compile-Time Evaluation, Symbolic Folding, Bounded Evaluation, `comptime` Control Flow, Reflection, and Materialization)** of `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). All IR IDs, `PValue`, `ParamExprNode`, `OriginNode`, and error-recovery rules conform to [`01-architecture-and-ir.md`](01-architecture-and-ir.md). Implementations live in `src/mo_v4/interp/` (plus `src/mo_v4/core_ir/param_expr.mojo`).

---

## 1. Two-Domain Model (`PValue` vs. Runtime `SSA`) & `EvalContext`

1. **Parameter / Comptime Domain (`PValue` / `ParamExprNode`)**: Compile-time constants, first-class types/origins, aggregates (`param_list_val`, `struct_val`, `enum_val`, `ref_pack_val`), callables (`generator_val`), memory handles (`mem_ref_val`), symbolic DAGs (`symbolic_param_expr`), and post-diagnostic poison (`error_pval(DiagId)`).
2. **Runtime SSA Domain (`CValue` / `ExprDest`)**: Checked in Phase 3 and lifetime-verified in Phase 5. Comptime -> Runtime requires **materialization** (§5.2); Runtime -> Comptime is forbidden except inside unevaluated metadata probes (`type_of(x)`, `origin_of(x)`).

### Comptime Call Eligibility Gate (`UncheckedCallEmission.cpp:1291-1377`)

| Callee / Argument Property | Rule & Diagnostic |
|---|---|
| Raising function (`fn_meta.is_raising`, non-`Never`) | Emit `[comptime-raising-call]` (`"cannot call raising function '<name>' in comptime context"`); return `ErrorPVal(diag_id)`. |
| Async function (`__async def`) | Emit `[comptime-async-call]` (`"cannot call async function '<name>' in comptime context"`); return `ErrorPVal(diag_id)`. |
| Unbound implicit origin arg | Bind `OriginNode.comptime_origin(mut)` matching the parameter's declared mutability (`imm`/`mut`). |
| Runtime variable operand | Emit `[non-comptime-value-in-comptime]`; return `ErrorPVal(diag_id)`. |
| Error-poisoned operand | Propagate `ErrorPVal(existing_diag)` silently (**Rule E3**). |

**Stack-Scoped `EvalContext`, 6-Sub-Struct `ComptimeCFContext` & `EvalQueryCtx`** (historical v3 `comptime_core`/`query_ctx` design; v4 `src/mo_v4/interp/{eval,queries}.mojo`):
- Threads lexical `ComptimeEnvFrame` bindings (keyed by `DeclId`, solving chained `comptime A = 16; comptime B = A * 2` and `0xFF & 0x0F` vs `TrA & TrB` disambiguation), `WhereAssumptionSet`, `EvalBudget`, and arena-backed `SpecToken` diagnostic buffers cleanly down the stack.
- `ComptimeCFContext` organizes its state into 6 cohesive sub-structs (`EvalConfig`, `ComptimeExecState`, `ComptimeRecursionGuard`, `ComptimeQueryMemo`, `Phase3BridgeState`, `Phase4Summary`), and stack-scoped `EvalQueryCtx[base_o, sig_o, body_o, diag_o]` (`eval/query_ctx.mojo`, M11) borrows `WorkspaceBase` & `WorkspaceSignatureOverlay` **immutably** with `__accesses` contracts while allocating per-file body IR in `FileBodyArena` (`TAG_LOCAL`).

---

## 2. The 3-Stage Comptime Evaluation Pipeline

```text
  AST / ParamExpr / .mojoc body
        │
        ▼
  Stage 1: Parse-Time Symbolic Folding & SOP Canonicalization (eval/stage1_fold.mojo)
        │   • BuiltinFunctionFolder (@always_inline("builtin"), MOCO-2839 assert check)
        │   • SOP math (+, *, //, %, ceildiv), boolean & POC::Cond short-circuit (MOCO-4110)
        │   • ParserEvaluationContext (conforms_to, downcast under WhereAssumptionSet)
        ▼
  Stage 2: Pre-Elaboration O(|V|) Hash-Consed DAG Normalization (ir/transform.mojo, eval/stage1_fold.mojo)
        │   • ApplyInliner + Tarjan SCC recursion guard
        │   • LiftAndFoldApply (guarding scopes, select arms, comptime if)
        │   • ReorderParamOps & MOCO-4635 param_list_get(tabulate(N, M), i) -> apply(M, i)
        ▼
  Stage 3: Bounded Concrete Comptime Evaluation (eval/comptime_*.mojo, eval/{target_env,comptime_mem,comptime_ffi,sig_finalize}.mojo)
        │   • Explicit EvalBudget (max_steps, max_call_depth, max_loop_iters, vmem bytes)
        │   • Non-builtin comptime calls, comptime if/match/for/guard/assert, materialize[v](), Phase 2b SignatureFinalizer
```

### 2.1 Stage 1: Symbolic Folding, SOP & `MOCO-2839` / `MOCO-4110`
Implemented in v4 [`src/mo_v4/interp/symbolic.mojo`](../../src/mo_v4/interp/symbolic.mojo) and [`src/mo_v4/core_ir/param_expr.mojo`](../../src/mo_v4/core_ir/param_expr.mojo) (replacing historical v3 `stage1_fold.mojo`):
- **`BuiltinFunctionFolder` (`MOCO-2839` fix)**: Folds `@always_inline("builtin")` functions with `PValue` args. Unlike `modular` (`SharedState.cpp:2897`), `kgen.param.assert` is **never** dropped: `True` continues, `False` emits `[comptime-assert-failed]` + `ErrorPVal`, symbolic bails out so Stage 3 checks it on specialization.
- **Sum-of-Products (SOP) Canonicalization**: Flattens/sorts linear terms (`(a+b)*2 == 2*b + 2*a`), folds concrete `%`, `//`, `ceildiv` (closing Mojo's `Int.__mod__` opacity gap), cancels identities (`(n*x) % x -> 0` when `x != 0` proven), and guards division by `0` (`[comptime-div-by-zero]`).
- **Short-Circuit `select` (`POC::Cond`) & `MOCO-4110` Fix**: Evaluates `cond` first; if concrete, touches only the live arm (preventing dead-arm error latching). If symbolic, evaluates arms in child `WhereAssumptionSet` scopes (`cond` / `not cond`) inside arena-backed `SpecToken` buffers; single-arm errors are deferred (`DeferredBranchError`) rather than poisoning generic definitions.

### 2.2 Stage 2: `O(|V|)` DAG Normalization
- **Tarjan SCC + `ApplyInliner`**: Inlines acyclic generators; tags recursive SCCs (`is_recursive_inlined`) and bounds them via `EvalBudget` *(historical v3; v4: `FuelConfig` / `FuelCounter`)* (`.max_call_depth`).
- **Zero-Truncation-Epoch DAG Sharing**: Hash-consed `TypeArena` + `ParamExprStore` keeps `Pair[U_511, U_511]` at 512 nodes with saturating `UInt64` unfolded-tree-size checks; `PValue.dtype_val` preserves canonical `DType` codes without string unwrapping.
- **`MOCO-4635` `tabulate` Indexing**: Canonicalizes `param_list_get(tabulate(N, Mapper), i)` to `apply(Mapper, i)` whenever `0 <= i < N` is provable.

### 2.3 Stage 3: Bounded Concrete Evaluation, Virtual Memory & Typed C-FFI
- **Bounded Evaluator (v4 `src/mo_v4/interp/`)**: Historical v3 split Stage-3 evaluation across `comptime_ast_dag.mojo` / `comptime_mojoc_eval.mojo` / `comptime_cf.mojo` / `sig_finalize.mojo`; v4 unifies both `.mojoc` and `.mojo` CoreIR execution in `src/mo_v4/interp/` (`eval.mojo`, `builtins.mojo`, `memory.mojo`, `ffi.mojo`, `queries.mojo`, `instantiate.mojo`) governed by `FuelConfig` (`max_steps`, `max_depth`, `max_bytes`, defaults `100_000`, `128`, `64 MiB` at `src/mo_v4/query_db/engine.mojo:263-276`), `InterpConfig.loop_unroll_warn_threshold` (default `DEFAULT_LOOP_UNROLL_WARN_THRESHOLD = 1024` at `src/mo_v4/interp/eval.mojo:112,266-273,286,309,332`; `CheckerConfig.to_interp_config()` at `src/mo_v4/engine/driver.mojo:94,224,307` overrides `InterpConfig`'s `1024` default to `65536` for both CLI at `src/mo_v4/cli/main.mojo:16,65,98,159` and LSP at `src/mo_v4/lsp/server.mojo:1419`), and `FuelCounter.consume` polling `CancelToken` every 256 fuel steps via `(prev // CANCEL_CHECK_INTERVAL) != (next_steps // CANCEL_CHECK_INTERVAL)` (`CANCEL_CHECK_INTERVAL = 256` at `src/mo_v4/query_db/engine.mojo:62,365-368`), exiting cleanly without emitting false `comptime-step-limit` diagnostics (fuel exhaustion emits `E_FUEL_EXHAUSTED` at `src/mo_v4/interp/eval.mojo:998`).
- **Pure Target Env, Virtual Memory & Isolated Typed FFI** *(retired dead `bytecode_vm.mojo` in M10; see [`docs/PLAN.md`](../PLAN.md#22-core-pipeline-stdsymbols-decomposition--namespace-builds))*:
  - **`eval/target_env.mojo`**: Pure `DefinesTable` (`lookup_defined_{string,int,bool,dtype}`) and `TargetDescriptor` (`from_triple`, OS/arch/accelerator predicates) importing only `std.*` and `ir.*`.
  - **`eval/comptime_mem.mojo`**: 4-segment `InterpreterState` memory model (`Heap` `1e9`, `Stack` `2e9`, `ConstGlobal` `3e9`, `Persistent` `4e9`), `MemoryBlob` byte-level relocation provenance, `check_comptime_call_eligibility`, and `materialize_pvalue` / `externalize_mem_ref`.
  - **`eval/comptime_ffi.mojo`**: Isolated `FFILibCache`, **`enum ComptimeFFIPolicy { disabled_lsp, cli_opt_in_typed }`**, typed **`enum FFIArgKind { i64, u64, i32, f64, ptr_raw, void_ret }`**, `FFIArgValue`, and ABI-validated `invoke_ffi_from_libs`.
- **Disallowed Runtime Operations & FFI Policy**:
  - Allowed builtins (`malloc`, `free`, `write`, `KGEN_CompilerRT_GetStackTrace`) are modeled in `InterpreterState`.
  - Arbitrary file/OS I/O (`open`, `fopen`, `socket`, `getenv`), un-bridged `external_call`, and any FFI attempt under `ComptimeFFIPolicy.disabled_lsp` emit `[comptime-external-call]` without ever calling `dlopen`.
  - `asyncrt`/GPU/threading runtime calls (`TaskGroup`) emit `[comptime-asyncrt-unsupported]`.
  - `--allow-comptime-ffi` + `--interpreter-libs` runs under `ComptimeFFIPolicy.cli_opt_in_typed` (CLI opt-in only; LSP enforces `disabled_lsp`); unsupported/void-arg/mixed C-ABI signatures are rejected cleanly with `[comptime-ffi-unsupported-abi]` instead of untyped C-ABI UB.

---

## 3. `comptime` Declarations, Probes, `-D` Defines & `CompilationTarget`

1. **Scoped `comptime` (`DeclKind.alias_decl`)**: Valid at module, struct/enum/union, trait, and function/block scopes.
   - Destructuring (`comptime (a, b) = pair`) is valid in module/function scopes and **rejected** in structs and traits (`[comptime-struct-destructure]`).
   - Omitting `= expr` is permitted **only** inside a `trait` with an explicit `: Type` annotation (`comptime Element: Movable`).
   - Recursive cycles use `ActiveDeclStack` (historical pre-v4 `01` §7).
2. **`comptime(expr)`, `type_of(x)`, `origin_of(x)`**:
   - `comptime(expr)` forces comptime evaluation inside a runtime expression; nesting inside an already-comptime context is rejected (`ExprNodes.cpp:4496`). Referencing runtime vars fails unless inside unevaluated `type_of(x)` / `origin_of(x)` (checked in a discarded scratch scope with no runtime move/call side effects).
3. **`-D` Defines & `CompilationTarget` (`eval/target_env.mojo`)**:
   - CLI `-D KEY[=VAL]` populates `DefinesTable` (`SolverContext.defines`) for `is_defined`, `get_defined_{string,int,bool,dtype}` (`ParamOpCode.get_env`).
   - `TargetDescriptor` / `CompilationTarget` (`PValue.target_val`) models host/target OS, arch, SIMD width, and `has_accelerator()`.
   - **`MOCO-5023` fix**: Never elide calls containing `kgen.param.assert` or tracked side effects even when returning an empty struct (while accepting stdlib's `_dummy: Int`).

---

## 4. `comptime` Control Flow & Assertions (`src/mo_v4/interp/eval.mojo`)

1. **`comptime if`, `comptime match`, `comptime guard` (stabilized in Mojo `1.3.0`, deprecating `__guard` and `;` clauses)**:
   - **All arms are type-checked in Phase 3** (unlike C `#ifdef`), except dead concrete arms are pruned by `LowerSemanticCF` before elaboration and Phase 5 (so `comptime if False: comptime assert False` passes).
   - **Branch refinement**: `de_short_circuit_cond` pushes conjunction atoms into a child `WhereAssumptionSet` (and negations into `elif`/`else`); `comptime guard cond else: <diverge>` requires a diverging `else` and assumes `cond` (and pattern bindings) for all subsequent statements.
   - **Parametric `comptime if` & `Origin.equals`**: Unpruned in generic bodies; Phase 5 checks all arms under their refined `WhereAssumptionSet`. Using `Origin.equals` / `Origin.contains` in `comptime if` is rejected once cleanly in Phase 4 (`pe_contains_origin_eq` -> `E-ORIGIN-EQ-COMPTIME-IF`).
   - **`MOCO-4355` fix**: `WhereAssumptionSet` `ParamIdentical` equivalence classes (`comptime if T == Int:`) refine unification, implicit conversions, and member lookup without requiring `rebind`.
2. **`comptime for` & `comptime assert`**:
   - Loop variables are immutable `PValue`s (`[cannot-mutate-immutable]` on assignment). Unrolling warns above `loop_unroll_warn_threshold` (`65536` CLI/driver default; `InterpConfig` library default `1024`) and halts at `max_loop_iters` *(historical v3; v4 bounds via `FuelConfig` / `FuelCounter`)* (`[comptime-loop-limit]`).
   - **`MOCO-4635` & `MOCO-5088` fixes**: Unrolled `tabulate` indexing folds structurally without `rebind`; loop-local `comptime` decls bind as immutable De Bruijn captures for nested lambdas.
   - **`comptime assert`** (`MOCO-5221` fix): Valid only inside function bodies; evaluated sequentially **before** subsequent `comptime(...)` expressions and injects `de_short_circuit_cond(cond)` into `WhereAssumptionSet`.

---

## 5. `reflect[T]` & `materialize[v]()`

### 5.1 `Reflected[T]` / `reflect[T]` (`src/mo_v4/interp/builtins.mojo`)
Multi-argument reflection ops (`field_index`, `annotation_index`, `target_expr`, `qualified_builtins`) encode directly in the 5-tuple `ParamExprNode.reflect_query(ReflectOpKind, target: ParamExprId, aux_sym: UInt32, aux_expr: ParamExprId, aux_type: TypeId)` (updated in M11 `61c2e88` to remain cleanly compatible with 2-bit `TAG_SIG`/`TAG_LOCAL` IDs):

| API | `ReflectOpKind` / IR | Semantics |
|---|---|---|
| `reflect[T].is_struct()` | `is_struct_type` | `True` for `struct_type` (incl. `enum`/`union`); `False` for raw MLIR/fn/trait/tuple types. |
| `reflect[T].name[qualified_builtins=...]()` / `.base_name()` | `type_name` / `base_type_name` | Canonical spelling; maps `__MLIRType` to `"__MLIRType"` and raw primitives to canonical descriptors (never `IREvaluator`'s `"<unknown>"`). |
| `.field_count()` / `.field_types()` / `.field_names()` | `struct_field_types`, `struct_field_names` | Returns `TypeList` / `Array[StaticString, N]`; `[reflect-not-struct]` on non-structs. |
| `.field_index[name]` / `.Field[name]` / `.FieldAt[idx]` | `struct_field_{index,type}_by_name` | Bounds-checked (`[reflect-missing-field]`); Mojo `1.3.0` capitalized type generators (`.Field`, `.FieldAt`). |
| `.field_ref[idx](s)` | `lit.ref.struct.ger` | Returns `ref[origin_of(s.field)] FieldType` (`OriginField`). |
| `.field_offset[...]` / `.annotations()` / `.field_annotations[idx]()` | `struct_field_offset_*`, `num_annotations`, `annotation_{value,type}` | Target-dependent byte offsets and `@__annotation` introspection via `ReflectQueryExtra`. |
| `E._enum_case_names` / `_enum_case_types` | Synthesized `alias_decl` | From `std.builtin._enum.EnumLike` (moved out of prelude in Mojo `1.3.0`). |
| `reflect_fn[f]` / `get_linkage_name` / `get_function_name` | `linkage_name`, `source_name`, `fn_is_c_abi`, `fn_param_{count,names}`, `fn_is_raising` | Function/closure introspection. |

### 5.2 `materialize[v]()` & `MemRefVal` Externalization
- **Implicit materialization**: Requires `T: ImplicitlyCopyable`; otherwise emits `[comptime-non-implicitly-copyable]` suggesting `materialize[v]()` (and `global_constant()` in Mojo `1.3.0` for types with trivial copy and destroy).
- **Explicit `materialize[v]()`**: Moves a single owned snapshot into runtime memory even for non-`ImplicitlyCopyable` `Movable` types.
- **Origin & Memory Safety**: Rejects any value whose type or payload carries `OriginNode.comptime_origin(_)` (`[comptime-unmaterializable-origin]`), or any `MemRefVal` pointing into freed `Heap` or non-return `Stack` blobs (`[comptime-dangling-memref]`; `ConstGlobal`, live `Heap`, and by-value return slot at `self_storage_offset == 0` externalize cleanly).

---

## 6. Phase 4 Diagnostic Catalog

| Code | Trigger | Recovery (**Rules E1–E4**) |
|---|---|---|
| `comptime-raising-call` | Calling `raises` fn in comptime context | `ErrorPVal(diag_id)` / `ErrorType(diag_id)` |
| `comptime-async-call` | Calling `__async def` in comptime context | `ErrorPVal(diag_id)` |
| `comptime-external-call` | Un-bridged C FFI, file/OS I/O, or FFI under `ComptimeFFIPolicy.disabled_lsp` | `ErrorPVal(diag_id)` |
| `comptime-ffi-unsupported-abi` | Unsupported, void-arg, or mixed C-ABI signature in typed comptime FFI | `ErrorPVal(diag_id)` |
| `comptime-asyncrt-unsupported` | `asyncrt`/GPU/threading call at comptime | `ErrorPVal(diag_id)` |
| `comptime-step-limit` | `EvalBudget` *(historical v3; v4: `FuelConfig` / `FuelCounter`)* (`.steps_used >= max_steps`) | Halts cleanly; `ErrorPVal(diag_id)` |
| `comptime-memory-limit` | Virtual memory budget exceeded | `ErrorPVal(diag_id)` |
| `comptime-recursion-limit` | Generator/call depth exceeded | `ErrorPVal(diag_id)` |
| `comptime-loop-limit` | `comptime for` exceeds `max_loop_iters` | `ErrorPVal(diag_id)` |
| `comptime-assert-failed` | `kgen.param.assert` evaluates to `False` | Custom msg + `ErrorPVal(diag_id)` |
| `comptime-div-by-zero` | Concrete division/mod by `0` at comptime | `ErrorPVal(diag_id)` |
| `comptime-struct-destructure` | Destructuring `comptime` in `struct` or `trait` | Rejects & poisons bound names |
| `comptime-non-implicitly-copyable` | Implicit materialization of `!ImplicitlyCopyable` | Suggests `materialize[v]()` / `global_constant()`; `ErrorType(diag_id)` |
| `comptime-unmaterializable-origin` | Materializing `ComptimeOrigin` | `ErrorType(diag_id)` |
| `comptime-dangling-memref` | Materializing freed/stack `MemRefVal` | `ErrorType(diag_id)` |
| `comptime-unroll-warning` (warn) | `comptime for` exceeds `loop_unroll_warn_threshold` | Warning only |
