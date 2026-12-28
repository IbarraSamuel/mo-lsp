# `mo-lsp` v4: S7 Lifetimes, Origins, Match Space & Upstream LSP Parity

> **Historical Milestone Snapshot (S7, 2026-12-23):** Point-in-time S7 snapshot. `bin/mo-check-v4` has since been promoted to `bin/mo-check`, legacy `src/mo_check/` has been deleted, and schema salt `mov4-base-v2` below has evolved to `mov4-base-v9` (`SEC_DECL_META = 31`). See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Build**: `-O2 --Werror`, **0 warnings**, **0 crashes** across all corpora, lit tests, lifetimes suite, and self-host checks
- **Schema**: `_BASE_IMAGE_SCHEMA_SALT = "mov4-base-v2"` (`std.mojoc` body ops lowered: `148,023` ops, `132,198` valid operands, `31,753/32,154` `callee_decl`, `13,109/13,184` `param_expr`, `19,380` regions, `.moimg` `17.78 MiB`, `mmap_open = 57 us`)

## Key Changes Landed in Wave 7
- **`mo_v4.mojoc_base/lower.mojo`**: pre-reserved MLIR bytecode v6 SSA value stack, mapped `op_hdr.operands` → `CoreModule.operands` (`invalid=0`), populated `callee_decl` (`98.75%`), `param_expr` (`99.43%`), `name_sym`, `LIFE_FLAG_*`, and lowered non-isolated + multi-region isolated sub-regions contiguously up to depth 8.
- **`mo_v4.sema_expr` → `mo_v4.lifetimes` → `mo_v4.engine`**:
  - Preserved acyclic DAG (`sema_expr` emits plain `BodyVarMeta`/`BodyFieldMeta`/`BodyMatchInfo`/`BodyMatchCaseInfo` + `access_contract_text` on `TypedBody`; `engine/driver.mojo` calls `mo_v4.lifetimes.check_body_lifetimes` with zero-copy `FrozenBaseImage.as_origin_table_view()`).
  - Eliminated double `parse_source` per file via `check_file_bodies_from_tree`.
  - Fixed `E_EXCLUSIVITY_CONFLICT` diagnostic spans (exact `(` token), `TrivialRegisterPassable`/`RegisterPassable` `READ` copy rule (`mma` + `src/mo_check`), `LIT_GETATTR` same-name local collision (`syntax_features.mojo:576`), `LIFE_FLAG_INFINITE_LOOP` (`while True:` in `kernels`), `LIFE_FLAG_TRY_HAS_FINALLY` (`unix.mojo:673,709`), `E_PARTIAL_MOVE_DTOR` (explicit whole-dtor vs memberwise), `LIT_DROP` in `_compute_op_used_bits`, `deinit move: Self` field-sensitive tracking, cross-body stale `TypeId` re-interning, conditional `Copyable` whitespace around `where`, and `__getattr__` lookup.
  - Added `tier1_f15` origin rules (`ImmOrigin→MutOrigin`, origin eq outside `where`, `AnyOrigin` fields w/ `@__allow_legacy_any_origin_fields`, `RegisterPassable` origin return), `__accesses(...)` contract forwarding, `enum`/`union`/`@explicit_destroy` validation, and `typo_suggestion` edit-distance hints.
- **`mo_v4.lsp`**: wired `MatchCoveringSpace` (`check_match_exhaustiveness`, `"Add missing cases"`, `"refactor"`) + upstream `initialize`/`publishDiagnostics`/`codeAction` JSON key ordering & `notebookDocumentSync`, **0 `except: pass`**, offloaded `handle_message` onto `spawn_blocking`.

## Wave 7 Gate Results (`-O2 --Werror`, 0 Warnings, 0 Crashes)

### 1. Positive Corpora (`bin/mo-check-v4`, 7/7 valid corpora at 0 errors!)
| Corpus | Files | Errors | Warns | Wall (s) | Peak RSS (MiB) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `stdlib` | 293 | **0** | 0 | 1.06 | 79.12 | Clean (exit 0) |
| `max` | 146 | **0** | 0 | 5.10 | 66.46 | Clean (exit 0) |
| `kernels` | 611 | **0** | 0 | 70.27 | 152.71 | Clean (exit 0; v3 baseline: 1,553 errors / >10m) |
| `motoml` | 25 | **0** | 0 | 1.43 | 51.15 | Clean (exit 0) |
| `mnist` | 10 | **0** | 0 | 1.32 | 48.47 | Clean w/ `--with-sibling-deps` (exit 0) |
| `src/mo_v4` (self-host) | 103 | **0** | 0 | — | — | Clean w/ `-I src -I third_party/perno` (exit 0) |
| `src/mo_check` (self-host) | 135 | **0** | 0 | — | — | Clean w/ `-I src` (exit 0) |
| `mostra` | 23 | 18 | 0 | 1.17 | 54.96 | 14 genuine Mojo 1.3.0 errors (`TypeList._concat` → `_Concat`); 4 `CStringSpan[Origin]→Optional[CStringSpan]` in `_py_abi.mojo` |

### 2. Upstream LSP Transcript Replayer (`tools/v4_oracles/lsp_replayer.py`)
- **`12/12 PASS`, `0 fail`, `1 skip`** (`definition.test` `REQUIRES: disabled`), wall **`0.53s`**.
- `initialize p50=21.97 ms`, `didOpen->notify p50=4.23 ms`, `codeAction p50=0.48 ms`, `shutdown p50=0.36 ms`.

### 3. Upstream `mojo-parser` Lit Suite (`367` runnable tests)
- **`200/367` passed (`54.50%`)** (vs v3 `139/367 = 37.87%`, S5 `183`, S6 `197`), `wall = 5.26s`, `peak_rss = 23.98 MiB`, `message_mismatch = 0`, `unexpected_error = 1`.
- `runnable_parse_ok`: **`169/186` (`90.9%`)**, `parse_ok_rejected = 17` (down from 87 → 42 → 32 → 21 → 18 → 17).
- `runnable_verify_diagnostics`: `21/146` (`missing_expected_error = 106`, `missing_expected_warning = 18`).

### 4. Lifetimes Conformance Suite (`tests/v4/conformance/test_lifetimes_suite.py`, 65 fixtures)
- **Positive false positives: `0/27`** (down from `2/27 → 1/27 → 0/27`), **0 crashes**.
- **File-level negative detection: `25/47` (`53.2%`)** (up from `15/47 = 31.9%`).
- `ALL oracle diags` (380): `Exact L:C:S` **`74/380 (19.5%)`**, `Line+Sev` **`115/380 (30.3%)`**, `AnyLine±1` **`129/380 (33.9%)`**.
- `LIFETIME oracle diags` (249): `Exact L:C:S` **`53/249 (21.3%)`**, `Line+Sev` **`72/249 (28.9%)`**, `AnyLine±1` **`83/249 (33.3%)`**.
  - By suite (`Line+Sev`): `tier1_f15` **`4/4`**, `tier1_f17` **`3/5`**, `tier1_f18` **`1/2`**, `tier1_f16` `1/3`, `mojo_parser_core` `60/164`, `mojo_parser_extended` `3/71`.
  - By category (`Line+Sev`): `exclusivity` **`17/37` (`15/37` Exact)**, `match` **`46/100` (`36/100` Exact)**, `access-contract` `2/8`, `init-deinit` `1/4`, `origin` `5/52`, `linear` `1/46`, `interior` `0/2`.

## Honest Recall Backlog (Post-S7 Frontend Parity Roadmap)
Achieving ≥ 95% negative recall on all 367 upstream `mojo-parser` lit tests and 249 lifetime oracle diagnostics requires additional compiler-frontend passes beyond S7 scope:
- Closure origin/capture checking (`unified_closures_diags.mojo`, `any_origin_captures.mojo`, `closure_*`).
- Full `AnyOrigin`/interior-origin propagation across `List.__getitem__`/subscript chains (`interior_origin_cldiags.mojo`, `t1_f16_05/06`).
- Linear `@explicit_destroy` / `not Deinitable` full trait-conformance & abandonment checking (`explicit_destroy_parse_diags.mojo`, 46 diags).
- Docstring validator (`parser_doc_diags.mojo`, 41 diags), `@align`/ABI calling-convention checks, full constraint-deferral elaboration (`decls_diags.mojo` 346, `constraint_overload_diags.mojo` 56, `body_constraint_deferral.mojo` 51), and constant-condition dead-code warnings (`dead_code_warning.mojo`, 20 diags).

## Next (Wave 8 — GA Hardening)
- `v4-fuzz`: git-history incremental ≡ batch fuzzer + `query_db` `debug_reverify` + CST mutation fuzzer.
- `v4-invariants`: `tests/v4/invariants/lint_v4.py` + `tools/v4_ci.py`.
- `v4-bench`: `-O3 --Werror` release build & all §5 performance budgets (`docs/v4/benchmarks.md`), plus `v4-perf-polish` if any budget misses.
