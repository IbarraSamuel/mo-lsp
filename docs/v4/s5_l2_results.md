# `mo-lsp` v4: S5 `MojoParser` Body Checking, Workspace Indices & L2 Semantic LSP

> **Historical Milestone Snapshot (S5 / L2, 2026-12-23):** Point-in-time L2 milestone snapshot. Legacy `src/mo_check/` has since been deleted and the Wave 6 items queued below are complete. See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Zero warnings (`--Werror -O2`), ZERO `mo_check` imports, ZERO actual `except: pass` handlers in `src/mo_v4/lsp/`**

## Modules Landed
- `mo_v4.sema_infer` (`2.96s`, `326 KB`, **8/8**): Persistent `InferenceState` (zero undo logs), `ParamMatcher`, `ParamInf`, `DeferredObligation`, cycle & fuel tracking.
- `mo_v4.sema_traits` (`4.32s`, `381 KB`, **6/6**): `QueryDb`-memoized `conforms`/`is_subtrait`, `A & B` composition, `Some[Trait]`, conditional conformances, `__extension`, negated traits, `where` clauses.
- `mo_v4.sema_overload` (`4.26s`, `316 KB`, **9/9**): Exact `OverloadFitness.cpp` ranking, `CallOperands.cpp`, persistent trial isolation, `INDETERMINATE` suppression, duplicate candidate dedup, omitted comptime-param ties.
- `mo_v4.sema_expr` (`6.72s`, `659 KB`, **12/12**): Bidirectional checking, CoreIR emission, body-relative spans, upstream-faithful `var x: Int = "hi"; print(x.nope)` (keeps `x: Int`, emits BOTH verbatim messages!), `expr_depth` stack safety, opt-in `lint.mojo` (`@deprecated`, docstrings).
- `mo_v4.engine.indices` (**8/8**): Laminar `SpatialSpanIndex`, `FileSymbolIndex`, thread-safe `WorkspaceMentionIndex` (`MOV4IDX1` mmap persistence).
- `mo_v4.lsp` L2 (**12/12**): 5-way fast completion (**1,018-line file: p50 `0.311 ms`, p95 `0.488 ms`, p99 `0.718 ms`** vs `≤ 10 ms` target!), `completionItem/resolve`, `signatureHelp`, `inlayHint`, workspace `references`, `prepareRename`/`rename`, `documentHighlight`, `typeDefinition`, `implementation`, `codeAction` (fix-its).

## Oracle Progression (v3 Baseline → S5 Start → Sub-Wave 1 → Sub-Wave 2)
| Corpus / Metric | v3 Baseline | S5 Start | Sub-Wave 1 | Sub-Wave 2 |
|---|---:|---:|---:|---:|
| **`mojo-parser` lit (`367` runnable)** | `139/367` (37.9%, `29.5s`) | `122/367` (33.2%, 1 crash) | `173/367` (47.1%, 0 crashes) | **`183/367` (`49.9%`, `2.15s`, `21 MiB` RSS, 0 crashes)** |
| **`parse_ok_rejected`** | 77 | 87 | 42 | **32** |
| **`stdlib` (293 files)** | — | `7,878` | `1,090` (-86.2%) | **`121` (-98.5%)** (`E_UNKNOWN_DECL=4`, `E_NOT_SUBSCRIPTABLE=0`, `E_UNHANDLED_RAISE=0`) |
| **`max` (146 files)** | — | `3,086` | `534` (-82.7%) | **`149` (-95.2%)** (`E_UNKNOWN_DECL=0`, `E_UNKNOWN_IMPORT_MEMBER=0`, `E_IMPORT_CYCLE=0`) |
| **`kernels` (611 files, baseline)** | `1,553` budget (>10m) | — | — | **`2,886` (`48.15s`, `E_NO_ATTRIBUTE=2,540`, `E_UNKNOWN_DECL=43`)** |
| `trivial.mojo` messages | 0/2 exact (`SIMD`, dropped 2nd) | 2/2 exact (`2:18`, `3:11`) | 2/2 exact | **2/2 exact** |
| L2 `completion` (1,018 lines) | blocked | — | — | **p99 `0.718 ms`** |

## Queued for Wave 6 (Purity & S6)
- Replace temporary `_unwrap_known_stdlib_alias_base` / `_unwrap_c_numeric_alias` in `check_body.mojo` with generic transitive alias-chain lookup via `FrozenBaseImage` + `decl_signature` (zero hardcoded stdlib alias lists!).
- Fix `parser.mojo` trailing `where` headers (`fn_def_decls.mojo`, `struct_trailing_where.mojo`, etc.).
- Add single CoreIR interpreter (`mo_v4.interp`) and drive `stdlib`, `max`, and `kernels` to **0 errors**!
