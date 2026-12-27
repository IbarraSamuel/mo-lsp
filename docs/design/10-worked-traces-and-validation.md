# 10 — End-to-End Worked Traces & External Validation

> **v4 Package & Oracle Mapping Note:** §§2–6 preserve Mojo `1.3.0` real-world worked language traces across the 6 logical phases. Legacy v3 (`src/mo_check/`, 15 packages / 135 modules, and v3 `tests/{unit,integration,e2e}/` harnesses) has been removed. In **`mo-lsp` v4** (**17 layers**, **113 `.mojo` files**, **180,679 LOC** under `src/mo_v4/`, sole `bin/mo-check` & `bin/mo-lsp`), validation lives under **`tests/v4/`** (`unit/` — **39/39** suites, `integration/test_cst_corpus.mojo`, `invariants/lint_v4.py`, `conformance/{test_lsp_parity.py,test_kernels_corpus.py,test_lifetimes_suite.py}`, migrated lifetime fixtures `t1_f15..t1_f18` in `conformance/fixtures/lifetimes/`, `fuzz/{run_grammar_fuzz.py,run_inc_batch_fuzz.py}`) and **`tools/v4_oracles/`** (`run_lit.py`, `mojodoc_golden.py`, `lsp_replayer.py`, `lsp_diff.py`, `diff_runner.py`). See [`../v4/correctness_delivery.md`](../v4/correctness_delivery.md) and [`../v4/benchmarks.md`](../v4/benchmarks.md) for current v4 `-O3` results.

This document traces challenging real-world Mojo constructs from external read-only targets (`motoml`, `mostra` [formerly `strata`], `mnist_mojo`, and `modular`, configured via `MO_V4_DEPS_DIR` / `MO_V4_MODULAR_DIR`) and key corner cases through all six logical phases of `mo-check` ([`00-overview.md`](00-overview.md#4-end-to-end-checking--lsp-flow) §4), targeting stable **Mojo `1.3.0`** (`421b1046`). External repos are referenced strictly by name/path suffix and short signatures and are never embedded in this repository. Current v4 verification passes all **39/39** unit suites (`tests/v4/unit/`), `lint_v4.py --strict-warnings` (**8/8** hard checks), `bin/mo-check -I src -I third_party/perno src/mo_v4` (**113/113** files, `0` errors / `0` warnings), `test_lsp_parity.py` (**5/5**), `lsp_diff.py` (**13 MATCH, 0 DIVERGE, 0 V4_FAIL**), `lsp_replayer.py` (**12/12**), and `test_kernels_corpus.py --corpora stdlib,max,kernels --strict-zero` (`0` errors, `0` crashes).

---

## 1. `.mojoc` Artifact Validation Matrix

Read-only validation targets `MPKG` v2 headers, `libzstd` payloads, and `MLIR24.0.0git` bytecode streams (`02` §1–2). In v4 this is covered by `tests/v4/unit/test_mojoc_lower.mojo`, `tests/v4/unit/test_td_codegen.mojo`, and `tests/v4/unit/test_base_image.mojo` (replacing the retired legacy v3 `run_mojoc_decode.py` harness and `synthetic_mojoc.py` helper):

| Artifact Category | Source | Header / Compatibility Characteristics | Expected Outcome |
|---|---|---|---|
| **Active toolchain `std.mojoc`** | `.pixi/envs/default/lib/mojo/std.mojoc` | `MPKG` v2, unstamped `1.3.0.dev0` / `26.8.0.dev0`, `raw=101` → **`hdr=104`** (3B pad), `MOJOC_CHECKSUM_1_3_0_RELEASE = 2ef41474...` (`types=119452`, `attrs=377361`, `ops=114027`, `sig_props=33623`) | Exact checksum match (**Phase 1** pass + lazy std decl resolution) |
| **User `1.3.0` `.mojoc` (`mojo precompile`)** | Per-layer `mo_v4` `.mojoc` (`$MO_V4_CACHE_DIR` / `/tmp/mo_v4_cache/`), `mostra/package/mostra.mojoc`, cached `motoml.mojoc` | `MPKG` v2, empty release label `1.3.0` / `26.8.0`, `raw=91` → **`hdr=96`** (5B pad), same `2ef41474...` checksum | Checksum-first match with `std.mojoc` (**Phase 1** pass) |
| **Third-party `.dev0` `.mojoc` packages** | `mnist_mojo/.pixi/envs/default/lib/mojo/{layout,max}.mojoc` | `MPKG` v2, `1.3.0.dev0` / `26.8.0.dev0`, `raw=101` → **`hdr=104`** (3B pad), `2ef41474...` checksum | Checksum-first short-circuit **passes** despite `.dev0` label skew (`02` §1.2) |
| **Historical `v2026_11` schema test** | Retired legacy v3 test (`test_mojoc_dialects.mojo`); superseded in v4 by `tests/v4/unit/test_td_codegen.mojo` & `tests/v4/unit/test_mojoc_lower.mojo` | `MPKG` v2, historical `20261121` profile & `v2026_11` ODS layout (v4 uses deterministic `.td` codegen from `modular mojo/v1.3.0`) | Historical v3 schema check; v4 verifies TableGen-generated decoders and live `1.3.0` `std.mojoc` |
| **Version/checksum-skewed `.mojoc`** | Retired legacy v3 helper `synthetic_mojoc.py`; superseded in v4 by `tests/v4/unit/test_base_image.mojo` (17 negative corruption checks) | `MPKG` v2, skewed version + checksum + zstd MLIR24 payload | Strict gate **rejects** with version-skew diagnostic; `--ignore-incompatible-precompiled-file-errors` bypasses `MPKG` gate cleanly |

---

## 2. `motoml` Worked Traces (`T4-MOTOML-1` .. `T4-MOTOML-3`)

### 2.1 `T4-MOTOML-1` — `OneOf[*Ts]`: `TypeList`, Conditional Conformances & Interior Origins
- **Locations**: `motoml/src/types/one_of.mojo:8-68`; `motoml/src/types/reflection.mojo:28-77`
- **Construct**: `struct OneOf[*Ts: Movable & Deinitable](Copyable where Ts.all_conforms_to[Copyable](), ...)` with `@__unsafe_nested_origins_read_only def __getitem_param__[T: AnyType](ref self) -> ref[origin_of(self.value)._get_owned_interior["value"]] T`.
- **6-Phase Trace**:
  - **P1–P2**: Loads `one_of.mojo`; binds `*Ts` (`variadic_types`), conditional `ConformanceSpec`s (`type_conforms_to_trait`), and `FnMetadata.nested_origin_access = ReadOnly`.
  - **P3**: `OneOf[Int, String]` proves all conditional traits (`TriBool.yes`); `one_of[Int]` resolves `__getitem_param__[Int]`. `OneOf[Int, NonCopyable].copy()` fails `Copyable` -> single `unsatisfied-where` / `trait-not-implemented` + `ErrorType(DiagId)`.
  - **P4**: `Self.Ts.values` folds to `param_list_val([Int, String])`, instantiating `Variant[*Self._variant_types]`.
  - **P5–P6**: `InteriorOriginTracker` tracks `one_of.value["value"]`: read-only views stay valid (`ReadOnly`); mutating `one_of` invalidates stale `ref r = one_of[Int]` (`E-INTERIOR-INVALIDATED` + invalidation note).

### 2.2 `T4-MOTOML-2` — Linear `union Result[T, E](not Deinitable)`
- **Locations**: `motoml/src/result.mojo:44-159`
- **Construct**: `union Result[T: Movable, E: Movable & Writable & Deinitable = Error](not Deinitable)` with `case Err(Self.E)`, `case Ok(Self.T)`, `def forget(deinit self) where conforms_to(Self.T, Deinitable)`, and `def unsafe_take_value(deinit self, out o: Self.T)`.
- **6-Phase Trace**:
  - **P1–P2**: Registers `DeclKind.union_decl`, negated `Deinitable` `ConformanceSpec`, `enum_case_decl`s, and `FnMetadata.named_out_arg_idx = 1`.
  - **P3–P4**: `return .Err(...)` / `return .Ok(...)` resolve via `InferredBaseAttrRefUValue` from `ExprDest`. Calling `res^.forget()` with linear `T` fails `where conforms_to(Self.T, Deinitable)` -> `unsatisfied-where`.
  - **P5–P6**: `unsafe_take_value` initializes `out o` and calls `forget_deinit(self^)` (`DestroyMode.full_range`). Dropping unconsumed `Result` emits `E-LINEAR-ABANDONED` with `deinit self` notes (`forget()`, `unsafe_take_value()`) or thrown-error note.

### 2.3 `T4-MOTOML-3` — `try_parse_toml[Mode.Eager]`, `reflect[T]`, `KindPayload` & `motoml.mojoc`
- **Locations**: `motoml/tests/test_comptime.mojo:3,43-46`; `motoml/src/types/view.mojo:73-1660`; `motoml/src/types/kind.mojo`; cached Mojo `1.3.0` `motoml.mojoc` (historical v3 precompiled via retired `synthetic_mojoc.py`)
- **Construct**: `comptime PARSED_RES = try_parse_toml[Mode.Eager](TOML_TYPES)`, `var res = materialize[PARSED_RES]()`, `def _node(self) -> ref[self.origin] Node`, `def __getitem_param__[id: Int, //, k: _Kind[id]](self) -> KindPayload[id, Self.origin, Self.mode]`.
- **6-Phase Trace**:
  - **P1–P2**: Decodes `motoml.mojoc` lazily (`DeclOriginSource.mojoc_bytecode`); binds `id: Int` as `infer_only` (`//`); resolves `self.origin` as `DeclKind.param_decl` (`Self.origin`, never `OriginField`).
  - **P3**: `doc["string"][Kind.String]` unifies `id = 0` -> `KindPayload` -> `String`; `comptime if case .Eager = Self.mode:` refines `Self.mode`.
  - **P4**: Evaluates `PARSED_RES` under `EvalBudget` *(historical v3; v4: `FuelConfig` / `FuelCounter`)*. Implicit `var bad = PARSED_RES` emits `comptime-non-implicitly-copyable`; explicit `materialize[PARSED_RES]()` succeeds. `reflect[T].base_name()` / `.field_names()` / `.field_types()` lower via `ParamExprNode.reflect_query`.
  - **P5–P6**: `nodes_ptr[unsafe_offset=...]` matches `ref[Self.origin] Node` via `OriginArena.covers_readonly`; `MaybeUninit` + `unsafe_forget()` (`DestroyMode.full_range`) tracks unwind bitvectors cleanly.

---

## 3. `mostra` Worked Traces (formerly `strata`; E2E IDs `T4-STRATA-1` .. `T4-STRATA-3`)

### 3.1 `T4-STRATA-1` — `FnTrait` Pipelines & Higher-Order `TypeList` Combinators
- **Locations**: `mostra/src/pipeline/compt.mojo:19-1463`; `mostra/src/_internal/runtime.mojo:17-27`; `mostra/tests/test_pipeline_compt.mojo:6-103`
- **Construct**: `AllPipeable[fns]` via `TypeList.tabulate[...].reduce_idx[True, FnsArePipeable[fns, ...]]`, `Parallel`/`Sequence` `&`/`|` operators returning `{}`, and `comptime_run[4]`.
- **6-Phase Trace**:
  - **P1–P2**: Preserves `_` holes (`TypeList[Trait=FnTrait, _]`) and `...` partial binding (`GeneratorType`).
  - **P3–P4**: Valid `(F[add_k[1]] & F[mul_k[2]]) & ... | F[sum_four]` flattens via `_concat_many`, checks `AllPipeable` (`TriBool.yes`), checks `return {}` via `InitializerUValue.set_init_lit`, and folds `comptime_run[4]` under `EvalBudget` *(historical v3; v4: `FuelConfig` / `FuelCounter`)*. Invalid `F[int_to_float] | F[string_to_int]` fails `where Self.Out == Other.I` -> single `unsatisfied-where`.
  - **P5–P6**: Validates `TrivialRegisterPassable` pipelines and `mark_initialized` tuple writes.

### 3.2 `T4-STRATA-2` — `MutStage`, Origin Propagation, `OverloadFitness` & Aliasing
- **Locations**: `mostra/src/stateful/__init__.mojo:10-421`; `mostra/tests/test_stateful.mojo:30-101`
- **Construct**: `comptime _MovableMut = _MutCall & Movable & Deinitable`, `trait MutStage(_MutCall)` with `def __or__[s: MutOrigin, o: MutOrigin, //](ref[s] self, ref[o] other: Some[_MutCall])`, and `Parallel[*Ts: _MovableMut]` (`Tuple[*Self.Ts]`, `Pointer(to=self.tasks[i])`).
- **6-Phase Trace**:
  - **P1–P2**: Interns `TraitIntersectionType([_MutCall, Movable, Deinitable])`; binds `origin: MutOrigin` (`infer_only`) and `*Ts: _MovableMut`.
  - **P3–P4**: `Tuple.__getitem_param__` preserves `ref[self] Self.Ts[i]` during `comptime for` unrolling; 4-tier `OverloadFitness` selects borrowed `ref[s] self` + owned `var other` vs owned `var self` + borrowed `ref[o] other` cleanly.
  - **P5–P6**: `ExclusivityChecker` accepts disjoint mutable stages and rejects aliasing `p1 & p1` with `E-EXCLUSIVITY-ALIAS`.

### 3.3 `T4-STRATA-3` — `__async def`, Nested `_` Holes & Skewed `.mojoc` Handling
- **Locations**: `mostra/src/pipeline/async_fn.mojo:5-889`; `mostra/tests/test_pipeline_async.mojo:39-91`; retired legacy v3 `synthetic_mojoc.py`
- **Construct**: `struct AsyncFn[i: TrivialRegisterPassable, o: Movable & Deinitable, //, F: __async def(i) thin -> o]` and `AllSameAsyncInput[fns: TypeList[Trait=AsyncFnTrait, _]] = fns.all[AsyncFnInputMatch[fns[0].I, _]]()`.
- **6-Phase Trace**:
  - **P1**: Live `mostra` sources (`23/23` `0/0`) and `mostra/package/mostra.mojoc` (`hdr=96`, `2ef41474...`) parse/decode cleanly; synthetic skewed `.mojoc` (retired legacy v3 `synthetic_mojoc.py`) triggers strict version-skew error, and `--ignore-incompatible-precompiled-file-errors` bypasses the `MPKG` header gate only and cleanly diagnoses MLIR schema mismatch.
  - **P2–P4**: `FnMetadata(is_thin=True, is_async=True)` checks async/sync compatibility; `ImplicitParamManager` lifts nested `_` holes; `AsyncFn.__and__` / `__or__` verify `Self.O == Other.I` (mismatched pipe emits `unsatisfied-where` / `type-mismatch`); calling `__async def` in comptime emits `comptime-async-call`.
  - **P5–P6**: Enforces `TrivialRegisterPassable` with zero non-trivial destructors.

---

## 4. `mnist_mojo` Worked Traces (`T4-MNIST-1` .. `T4-MNIST-2`)

### 4.1 `T4-MNIST-1` — `.mojoc`-Only `max` & `layout` (`104`B), `AddressSpace` & Closures
- **Locations**: `mnist_mojo/src/gpu_ops.mojo:3-156`; `mnist_mojo/.pixi/envs/default/lib/mojo/{max,layout,std}.mojoc`
- **6-Phase Trace**:
  - **P1–P2**: Resolves Mojo `1.3.0.dev0` `max.mojoc`, `layout.mojoc`, and `std.mojoc` (all `104`B, `2ef41474...` checksum short-circuit) and local `gpu_mem.mojo` lazily; binds dependent defaults `A_ROWS: Int = M`, `BIAS_LEN: Int = M`.
  - **P3–P4**: `address_space=.shared` (legacy `.SHARED` in pre-1.3 `mnist_mojo`) resolves via `InferredBaseAttrRefUValue` (invalid `.BAD_SPACE` -> `undefined-member`); `type_of(row_major[A_ROWS, K]())` evaluates in unevaluated scratch scope; capturing closure `{imm row, imm col, imm c}` creates a non-`thin` closure struct with `OriginSet` captures.
  - **P5–P6**: `ImmUnsafeUntrackedOrigin` / `MutUnsafeUntrackedOrigin` map to `untracked_origin`; mutating `imm`-captured `c` emits `E-MUTATE-IMMUTABLE`.

### 4.2 `T4-MNIST-2` — `MatrixView[mut, //, origin] where Self.mut`, `Loadable` & `-D USE_GPU`
- **Locations**: `mnist_mojo/src/{cpu_ops,gpu_mem,data_traits,train}.mojo`
- **6-Phase Trace**:
  - **P1–P2**: Binds `mut: Bool` (`infer_only`), `where Self.mut:`, `Loadable = HasData & HasLabel`, and implicit origin `_` in `Span[Scalar[Self.dtype], _]`.
  - **P3**: `self.mut_view().store(...)` proves `Self.mut == True`; `self.view().store(...)` fails `where Self.mut:` -> single `unsatisfied-where`.
  - **P4**: `USE_GPU = has_accelerator() and get_defined_bool["USE_GPU", not CompilationTarget.is_macos()]()` folds deterministically and prunes dead `comptime if USE_GPU:` arms before Phase 5.
  - **P5–P6**: `MatrixView` (`TrivialRegisterPassable`) still contributes its embedded `OriginId` (`origin_of(self.data)`) to `ExclusivityChecker`.

---

## 5. `modular` Worked Traces (`T4-MODULAR-1` .. `T4-MODULAR-2`)

### 5.1 `T4-MODULAR-1` — `TileTensor`, `_TileTensorLike` (`MOCO-4153`), `_SlicedLayout` & `Coord`
- **Locations**: `modular/max/kernels/src/layout/tile_tensor.mojo`; `modular/Mojo/stdlib/std/utils/coord.mojo`
- **6-Phase Trace**:
  - **P1–P3**: `TileTensor` binds `mut: Bool` (`//`), `dtype`, `LayoutType`, `origin: Origin[mut=mut]`. `_TileTensorLike` resolves associated `comptime`s via `get_witness`, and direct refined parameter projection `val.LayoutType` succeeds (`MOCO-4153`). `MutOrigin -> ImmOrigin` narrows cleanly; `ImmOrigin -> MutOrigin` (`MutTileTensor[..., o_imm]`) and mutating `ImmTileTensor` (`t_imm[0, 0] = 1.0`, `where Self.mut:`) fail with `type-mismatch` / `unsatisfied-where`.
  - **P4–P6**: `_SlicedLayout` unfolds `ParameterList.tabulate` + `*` splicing in `O(|V|)` DAG time; Phase 5 enforces kernel arg exclusivity.

### 5.2 `T4-MODULAR-2` — Stdlib `Tuple[*Ts]`: Conditional `Deinitable`, `deinit_with` & Niches
- **Locations**: `modular/Mojo/stdlib/std/builtin/tuple.mojo`
- **6-Phase Trace**:
  - **P1–P3**: Loads `Tuple` identically from `std.mojoc` or `tuple.mojo`; evaluates `Ts.all_conforms_to[...]` across `Tuple[Int, String]` and `Tuple[Int, NonCopyable]`; short-circuits `Ts.length == 1 and conforms_to(Ts[0], UnsafeCustomNicheStorage)`; rejects `t^.deinit_with(deinit_func=cb)` (`pos_only` `/`).
  - **P4–P6**: Checks parametric callback `F: def[idx: Int](var elt: Self.Ts[idx])`. Dropping `Tuple[Result[Int]]` without `deinit_with` emits `E-LINEAR-ABANDONED` carrying `Tuple`'s exact custom `else` message.

---

## 6. Key Compiler-Gap & Corner-Case Traces

| Case | Phases 1–4 | Phases 5–6 |
|---|---|---|
| **1. `Pair[U_511, U_511]` (`T2-E1`)** | Hash-consed into **512** `TypeId` nodes (`O(\|V\|)`); `var s: String = x` rejects in linear time without hang. | Skips poisoned assignment; single `type-mismatch`. |
| **2. `conforms_to` + Declared Bound (`MOCO-4308`)** | `caller[T: A]() where conforms_to(T, B)` unions `{A, B}` in `WhereAssumptionSet`; proves `A & B`. | Zero false `"lacking evidence"` errors. |
| **3. `where n % 2 == 0`** | Lowers `%` to `ParamOpCode.mod`; `[4]()` -> `TriBool.yes`, `[3]()` -> `TriBool.no`. | Passes `[4]()`; single `unsatisfied-where` on `[3]()`. |
| **4. `Outer2[Int].M` & `xmod.PC` (`T2-E2`)** | Preserves `xmod` `ModuleId` and `Self.T = Int`, `U = String` without Mojo's silent override. | `type-mismatch` + portability note. |
| **5. `return [(1, 2)]` vs `[(1, 1 if c else None)]` (`T2-E3`)** | Rejects `Tuple[Int, Int]` widening; accepts guided `IF_EXPR` element. | Rejects `[(1, 2)]`; accepts guided form. |
| **6. `Optional[Linear]` & `Optional[Deinitable]` Move-Out** | Unifies `.some(var x)` / `.none` against `Optional[T]` (`EnumLike`). | `pattern_move_out` `mark_range` disarms `opt._value: Variant`: prevents `Deinitable` UAF and avoids false `'Variant'` error on `Optional[Linear]`. |
| **7. `Holder26b[String]().check_elem()` (`T2-E16`)** | `where Self.T == Self.Elem` fails -> single `unsatisfied-where` (**Rule E4**). | Zero `[undefined-member]` / `[no-matching-overload]` cascades. |
| **8. `(a[0], b[0]) = (1, "ok", 3)` (`T2-E4`)** | Exact arity check `3 != 2` emits `type-mismatch` / `tuple-unpack-mismatch` and poisons slots. | Single primary arity error, zero cascades. |
