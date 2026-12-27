# Wave 6 Contracts: `mo_v4.interp` (Single CoreIR Interpreter), Purity Cleanup & Kernels 0 FP

> **Historical Milestone Snapshot (Wave 6 Contract, 2026-12-23):** Point-in-time interface contract drafted during Wave 6 bring-up. Current implementation lives in `src/mo_v4/interp/`; see [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current state.

Layer DAG (strictly acyclic):
`base`, `syntax`, `vfs`, `query_db`, `core_ir`, `mojoc_base`, `resolve`, `sig`
-> **`interp`** (depends ONLY on `base`, `query_db`, `core_ir`, `mojoc_base`, `resolve`, `sig` — ZERO dependency on `sema_*`!)
-> `sema_infer`, `sema_traits`, `sema_overload`, `sema_expr`
-> `engine`, `lsp`, `cli`.

## Architectural Rules (Opus v4 §2, §3.5, §4)
1. **ONE CoreIR interpreter**: Evaluates `CoreRegion`/`CoreBlock`/`CoreOp` from BOTH `.mojoc` (`FrozenBaseImage`) and `.mojo` (`CoreModule`) identically. **ZERO `mojo_source` vs `mojoc_bytecode` branches** outside `mojoc_base/`!
2. **ZERO name-based stdlib method/alias special-casing**:
   - `DType.is_integral`, `DType.is_floating_point`, `size_of`, etc. evaluate directly from real `FrozenBaseImage` CoreIR bodies!
   - Remove `_unwrap_known_stdlib_alias_base` and `_unwrap_c_numeric_alias` from `src/mo_v4/sema_expr/check_body.mojo` and replace with generic transitive alias-chain resolution over `CoreTypeKind.ALIAS_REF` / `decl_signature(ctx, decl_id)`.
3. **Never silently give up**: Fuel exhaustion emits `E_FUEL_EXHAUSTED` (`evaluation limit exceeded`) + `Indeterminate(FUEL_EXHAUSTED)`. Undecided symbolic ops return `Indeterminate(SYMBOLIC_PARAM)`.
4. **Upstream traceability**: Cite `# upstream: Mojo/lib/Interpreter/...` and `# upstream: Mojo/docs/compiler/overviews/Interpreter.md`.
5. **FFI isolation**: `ComptimeFFIPolicy.DISABLED_LSP` forced in LSP; CLI opt-in via `--allow-comptime-ffi`.
6. **Compile lock & opt level**: Always use `flock /tmp/mo_v4_compile.lock` (or `tools/v4_test.py` / `tools/v4_build.py`). NEVER use `-O0`.

## `mo_v4.interp` Public Surface (`src/mo_v4/interp/__init__.mojo`)
- `value.mojo`: `ComptimeValueKind` (`UNIT`, `BOOL`, `INT`, `UINT`, `FLOAT`, `DTYPE`, `STRING`, `TUPLE`, `STRUCT`, `ARRAY`, `TYPE`, `ORIGIN`, `REF`, `SYMBOLIC`, `INDETERMINATE`), `ComptimeValue`, `ComptimeStructVal`, `ComptimeValueStore`.
- `memory.mojo`: `SlotId`, `ComptimeSlot`, `ComptimeMemory` (stack frames, aggregate field slots, pointer/ref read-write, byte-budget accounting against `FuelCounter`).
- `builtins.mojo`: Minimal genuine `kgen`/`pop` primitive op evaluator (integer/float/bitwise arithmetic, comparisons, casts, `sizeof`/`alignof`/`bitwidthof`, target triple / `-D` define queries, SIMD/DType low-level ops — each citing its upstream op).
- `symbolic.mojo`: First-class symbolic `ParamExpr` partial evaluation (`eval_param_expr`, `fold_binary_symbolic`, `param_expr_to_value`), using `ParamExprStore` (SOP, De Bruijn).
- `ffi.mojo`: `ComptimeFFIPolicy` (`DISABLED_LSP`, `DISABLED_CLI`, `ALLOW_CLI`), `ComptimeFFIAllowlist`, guarded call dispatcher (zero external calls when disabled).
- `eval.mojo`: `InterpConfig(fuel: FuelConfig, target_triple: String, defines: Dict[String, String], ffi_policy: ComptimeFFIPolicy, loop_unroll_warn_threshold: UInt64)`, `InterpResult`, `CoreInterpreter` evaluating `CoreRegion`/`CoreBlock`/`CoreOp` (`hlcf.comptime.if`/`for`/`while`/`match`, `lit.return`/`yield`/`call`/`load`/`store`/`getattr`/`setattr`, `kgen.param.constant`/`decl_ref`/`apply`/`assert`), loop-unroll warning check, `CancelToken` polling every 256 steps.
- `queries.mojo`: `QUERY_KIND_COMPTIME_VALUE`, `QUERY_KIND_COMPTIME_APPLY`, `eval_comptime_decl(ctx, decl_id, cfg)`, `eval_apply(ctx, decl_id, canonical_param_values, cfg)` (memoized by `(DeclId, canonical_params_hash)` in `query_db`!).
- `instantiate.mojo`: `InstantiationResult`, `instantiate_fn(ctx, decl_id, param_values, cfg)` checking `where` constraints & `comptime assert` in instantiated declarations (on in CLI, optional/background in LSP).
