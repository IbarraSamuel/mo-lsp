# `mo-lsp` v4: S6 CoreIR Interpreter, Purity Audit & 0-FP Corpora (+ S7 `lifetimes` Foundation)

> **Historical Milestone Snapshot (S6, 2026-12-23):** Point-in-time snapshot. `bin/mo-check-v4` has since been promoted to `bin/mo-check`, legacy `src/mo_check/` has been deleted, and the `lower.mojo` body-op fidelity gap below was superseded by S7 (`148,023` ops lowered) and M6a (`13b9a7c`). See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Build**: `-O2 --Werror`, **0 warnings**, **0 crashes** across all corpora and self-host (`src/mo_check`, `src/mo_v4`)
- **Unit Suites**: **27/27 passed** (`python3 tools/v4_test.py`)

## Modules Landed
- `mo_v4.interp` (`value`, `memory`, `eval`, `builtins`, `symbolic`, `ffi`, `queries`, `instantiate`, `__init__`):
  - Single CoreIR interpreter operating over `CoreIrSource` (`BaseImageIrView` and `CoreModuleIrView`) with **0** `mojo_source`/`mojoc_bytecode` branches outside `mojoc_base/` and **0** hardcoded stdlib method tables.
  - Evaluates `3,113` real `std.mojoc` `value_expr` declarations to `KNOWN`; at this S6 snapshot, body-backed `std.mojoc` helpers returned `INDETERMINATE(UNSUPPORTED_OP)` *(superseded in S7 and M6a `13b9a7c` `lower.mojo` body-op lowering)*.
  - `ComptimeFFIPolicy.DISABLED_CLI` default unless `--allow-comptime-ffi` is passed (`CheckerConfig.to_interp_config`).
  - Tests: `test_interp_core` (6/6), `test_interp_builtins` (7/7), `test_instantiate` (5/5).
- `mo_v4.lifetimes` (foundation, ready for Wave 7 wiring into `engine`/`lsp`):
  - `cfg`, `origins`, `access_contract`, `exclusivity`, `interior`, `check_lifetimes`, `init_deinit`, `match_space`, `pipeline`.
  - Tests: `test_life_cfg` (7/7), `test_life_check` (8/8), `test_life_init` (8/8), `test_life_v3_scenarios` (9/9).
- Purity & S5/S6 tail fixes (`syntax/parser.mojo`, `resolve/std_reexports.mojo`, `sema_overload/`, `sema_expr/check_body.mojo`, `engine/driver.mojo`):
  - Deleted `_unwrap_known_stdlib_alias_base` and `_unwrap_c_numeric_alias`; replaced with generic transitive `FrozenBaseImage` + `decl_signature` alias-chain walking.
  - Fixed trailing `where` headers and `__mlir_region` parsing (`parser.mojo`).
  - Fixed `conv.mojo` and `src/mo_check/eval/comptime_mut_scan.mojo` stack-overflow SIGSEGVs (`InferenceState` per-call fuel cap `min(fuel_limit, 512)`).
  - Added cross-file `__extension` resolution, trait-owner member lookup (`Some[T]`), `TypeList[Trait=T, ...][i]` unwrapping, `__TupleLike` re-export in `std.builtin.tuple`, and eliminated foreign `FrozenBaseImage` `TypeId` leakage into `self.body.ir.types`.

## Corpus & Oracle Scorecard (`bin/mo-check-v4`, `-O2 --Werror`, 0 Warnings, 0 Crashes)
| Corpus | Files | W6 Start | S6 Final | Wall (s) | Peak RSS (MiB) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `stdlib` | 293 | 121 | **0** | 2.40 | 52.34 | Clean (exit 0) |
| `max` | 146 | 149 | **0** | 9.65 | 56.96 | Clean (exit 0) |
| `mnist` | 10 | 64 | **0** | 1.01 | 48.16 | Clean w/ `-I` sibling deps (exit 0) |
| `motoml` | 25 | 29 | **0** | 0.51 | 41.02 | Clean (exit 0) |
| `src/mo_v4` (self-host) | 103 | 21 | **0** | — | — | Clean w/ `-I src -I third_party/perno` (exit 0) |
| `kernels` | 611 | 2,886 | **1** | 59.23 | 139.51 | `mha_utils.mojo:546` forward `var p_smem_tile` ref |
| `mostra` | 23 | 61 | **14** | 0.41 | 44.50 | Genuine Mojo 1.3.0 errors (`TypeList._concat` -> `_Concat`, confirmed via `mojo build --emit llvm`) |
| `src/mo_check` (self-host) | 135 | crash | **17** | — | — | 0 crashes; 4 generic patterns queued for Wave 7 |
| **`mojo-parser` lit** | 367 | 183 (49.9%) | **197 (53.7%)** | 7.79 | 22.53 | `parse_ok_rejected`: 32 -> **18** (`runnable_parse_ok`: 168/186) |

*(v3 `bin/mo-check` baseline: `lit` 139/367 = 37.9%, `kernels` 1,553 errors / >10 min.)*

## Next (Wave 7)
- Wire `mo_v4.lifetimes` into `sema_expr/typed_body.mojo`, `sema_expr/check_body.mojo`, and `engine/driver.mojo` (plus eliminate double `parse_source`).
- Wire `MatchCoveringSpace` + `initialize`/`diagnostics` parity into `src/mo_v4/lsp/` for `lsp_replayer.py` **12/12**.
- Close the 4 remaining `src/mo_check` self-host patterns (`ref[...] T`, `__accesses(...)`, `MojocArenas -> IrArenas`, tuple-unpack LHS) and push `test_lifetimes_suite.py` & `run_lit.py` toward ≥ 95%.
