# `mo-lsp` v4: Correctness Effort & M7 Release Summary

- **Date**: 2026-12-27
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Commit Range**: `a08f090..2afbc9a` (20 verified milestone commits across M1–M6c) + pending `<M7_COMMIT>` (M7 Fix 1 in `src/mo_v4/lsp/` + `docs/v4/`)
- **Schema Salt**: `"mov4-base-v2"` (`a08f090`) → `"mov4-base-v7"` (`src/mo_v4/engine/driver.mojo:96`)
- **Release Binaries (`-O3 --Werror`, 0 warnings)**:
  - `bin/mo-check-v4`: `10,353,896` B (`10.35 MB` / `9.87 MiB`), sha256 `b1335b44b5f6c6cb04c1662901fe78e42458a123122a7e21295fef46cb0de17d`
  - `bin/mo-lsp-v4`: `12,422,648` B (`12.42 MB` / `11.85 MiB`), sha256 `25affe140a1daa60c053cfb3ed9834f989403c7527995801af366dfdd048001d`
- **Benchmarks**: See [`benchmarks.md`](./benchmarks.md#final-m7--o3-release-benchmarks-2026-12-27) (**6/6 Opus §5 guard budgets PASS** uncontended).

---

## Before (`a08f090`) vs After (`M7`, `-O3 --Werror`)

| Gate / Metric | Before (`a08f090`) | After (`M7`, `2afbc9a + Fix 1`) | Notes |
|---|---|---|---|
| `lint_v4.py` | `7 PASS, 2 WARN, 0 HARD FAIL` | **`9 PASS, 0 WARN, 0 HARD FAIL`** | `layer_dag` 17 layers / 76 deps / 0 cycles; `no_hardcoded_stdlib_tables` 0; `no_silent_depth_caps` 0 silent (12 sound / 35 allowlisted); `no_lsp_silent_except` 34 except blocks / 0 violations; `upstream_citations` `46/46` (730 refs) |
| `gen_mojoc_decoders.py --check` | `OK (9 files)` | **`OK (9 files)`** | Byte-for-byte match |
| `git diff b929c71 --stat src/mo_check/` | empty | **empty** | `0` bytes; untouched v3 tree |
| Valid corpora (7 corpora) | `0e` (`1,323` files) | **`0e / 0w` (`1,333` files)** | `stdlib` 293, `max` 146, `kernels` 611, `motoml` 25, `mnist` 10, `src/mo_v4` 113 (+10 vs `103` at `a08f090`), `src/mo_check` 135 |
| `mostra` (with `-I`) | `18e` (`14` + `4` FP) | **`14e / 0w` (`0` FP)** | `23` files; all 14 errors are Mojo 1.3.0 `TypeList._concat` |
| `mostra` (without `-I`) | `27e` (`14` + `13` FP) | **`14e / 0w` (`0` FP)** | Same 14 `TypeList._concat` errors |
| `run_lit.py` (baseline `367`) | `200/367` (`54.50%`) | **`315/367` (`85.83%`)** | `pass=315 fail=52 skip=336`, `wall=10.509s`, `rss=30.04 MiB` (`runnable_expect_fail` `8/8`, `runnable_check_diagnostics` `26/27`, `runnable_verify_diagnostics` `109/146`, `runnable_parse_ok` `172/186`) |
| `runnable_parse_ok` | `169/186` (`17` rej) | **`172/186` (`14` rej)** | M2.2 reached `175/186` (0 genuine frontend FPs); M3–M4 tightened parser/lifetime checks exposing 3 `CheckLifetimes`-skewed files (`slice_literal`, `generic_calls`, `type_refinement_ir`) |
| `run_lit.py --split-input-file` | disabled (skipped) | **`20/53` files (`205/419` segs, `48.93%`)** | `2` files / `16` segs skipped (`skip_non_parser_tool`); tracked separately from `367` baseline |
| `run_lit.py --multi-file-temp-dir` | disabled (skipped) | **`6/6` files (`7/7` runs, `100.00%`)** | Tracked separately from `367` baseline |
| `test_lifetimes_suite.py` (`LIFETIME` raw) | `72/249` (`28.9%`) `Line+Sev`, `53/249` Exact | **`220/249` (`88.4%`) `Line+Sev`, `125/249` Exact** | `38/47` (`80.9%`) neg files, **`0/27` pos FPs**, `0` crashes (`ALL` oracle diags: `311/380` `81.8%` `Line+Sev`, `167/380` `43.9%` Exact, `313/380` `82.4%` `AnyLine±1`) |
| `mojodoc_golden.py` CI (`--ignore-meta --ignore-signature-text`) | `814/3,498` (`23.27%`), `extra=104`, `param_pk_mism=144`* | **`1,828/3,498` (`52.26%`), `missing=0`, `extra=0`, `param_pk_mism=4`** | `mismatched=1,670`, `raises_mismatches=0`, `arg_pk_mism=14`, `arg_conv_mism=10`; remaining 4 `param_pk_mism` are 2 symmetric swaps (`debug_assert`, `assert_equal`). *(Pre-M5 `b3e2a8d` was `816/3,498` / `23.33%`, `extra=104`, `param_pk_mism=225`.)* |
| `mojodoc_golden.py` strict | `726/3,498` (`20.75%`) at `b3e2a8d` | **`798/3,498` (`22.81%`), `missing=0`, `extra=0`** | `mismatched=2,700`, `signature_mismatches=2,273` (`structs 90/157`, `traits 42/47`, `functions 207/2,449`, `aliases 93/468`, `fields 113/124`) |
| CoreIR `interp/` coverage (M6a `13b9a7c`) | partial ops; `param_inf` unwired | **`mov4-base-v7`, `116/116` probes** | `test_mojoc_lower` (`-O3` in M7): `ops=148,023`, `ops_with_param_expr=15,054`, `param_expr_nodes=6,781`, `imports=2,769`, `warnings=0`, `MOIMG=19,232,256 B`; `ComptimeFFIPolicy.DISABLED_CLI` / `DISABLED_LSP` default |
| `lsp_replayer.py` | `12/12 PASS` (`skip=1`) | **`12/12 PASS` (`fail=0`, `skip=1`)** | `definition.test` skipped (`REQUIRES: disabled`); `wall=0.67s` post-Fix-1 |
| `lsp_diff.py` vs upstream `mojo-lsp-server` | — | **`MATCH=13, UNSUPPORTED_UPSTREAM=8, DIVERGE=0, V4_FAIL=0`** | Live dual-server stdio JSON-RPC over 5-file `lsp_workspace` fixture |
| `test_lsp_parity.py` | — | **`5/5 PASS`** | Post-Fix-1 (`-O3` binary; script hardcodes `-O2` display label): `comp p50=2.32ms p99=4.79ms \| dot p50=0.81ms p99=3.63ms \| sig p50=0.49ms p99=3.01ms \| ih60L p50=0.73ms p99=0.86ms` |
| Unit tests (`tests/v4/unit/test_*.mojo`) | `27/27 PASS` | **M4 full: `39/39` (`377` cases); M7 targeted: `4/4` PASS** | See Unit Test Scope note below (`tools/v4_ci.py:133` hardcodes `timeout=900.0`) |
| `run_inc_batch_fuzz.py --smoke` | `0` mismatches | **`0` mismatches (`inc_drift=0, lsp_vs_batch=0`), `0` crashes** | `commits=8 opens=5 edits=16`, `query_db debug_reverify PASS`, `wall=7.04s` |
| `run_inc_batch_fuzz.py --steps 50 --skip-unit` | `0` mismatches | **`0` mismatches (`inc_drift=0, lsp_vs_batch=0`), `0` crashes** | Post-Fix-1: `seed=42`, `commits=25 opens=14 edits=50`, `wall=28.04s` |
| `run_grammar_fuzz.py --smoke` | `40/40`, `0` crashes | **`40/40`, `0` crashes / timeouts / JSON errors** | `wall=1.08s` |

### `test_lifetimes_suite.py` Breakdown (`220/249` Raw `Line+Sev`)

- **By suite (`Line+Sev`)**: `mojo_parser_core` `156/164` (`106` exact), `mojo_parser_extended` `50/71` (`13` exact), `tier1_f15` `4/4`, `tier1_f16` `3/3`, `tier1_f17` `5/5`, `tier1_f18` `2/2`.
- **By category (`Line+Sev`)**: `access-contract` `8/8`, `exclusivity` `37/37` (`36` exact), `init-deinit` `4/4`, `interior` `2/2`, `linear` `45/46`, `match` `100/100` (`67` exact), `origin` `24/52`.
- **Skew-adjusted recall**: Of the `29` missed `LIFETIME` oracle diagnostics, `27` are Mojo 1.3.0 `Origin.subtree` missing-attribute errors (`13`) and their direct cascades (`14`) across `exclusivity_diags.mojo` (4), `interior_origin_cldiags.mojo` (2), `ownership_cldiags.mojo` (17), and `ownership_refs.mojo` (4); the remaining `2` are upstream HEAD `runnable_parse_ok` cases rejected by Mojo 1.3.0 (`indirect_conversion_needing_origin.mojo:65`, `closure_capture_trait_alias_origin.mojo:49`). Meanwhile, `6` matched semicolon-deprecation warnings (`interior_origin_cldiags.mojo` L667/673/679/685/691 and `ownership_cf.mojo` L1032) are misclassified as `match` / `is_lifetime_diag=True` by `test_lifetimes_suite.py`. Excluding those `6` misclassified warnings and the `29` skew items leaves **`214/214` (`100.0%`)** on genuine non-skew Mojo 1.3.0 lifetime diagnostics.

### `mojodoc_golden.py` CI Category Breakdown (`1,828/3,498`, `missing=0`, `extra=0`)

`packages 50/50`, `modules 203/203`, `traits 47/47`, `fields 113/124`, `structs 94/157`, `functions 1,183/2,449`, `aliases 138/468`. Exact mismatch buckets: `arg_mismatches=788`, `constraint_mismatches=532`, `param_mismatches=516`, `return_type_mismatches=455`, `alias_mismatches=384`, `conformance_mismatches=81`, `field_mismatches=19`, `other_mismatches=4`, `raises_mismatches=0`.

### Unit Test Scope Note (Transparent)

`tools/v4_ci.py:133` runs `tools/v4_test.py` with no `--filter` flag and a hardcoded `timeout=900.0 if not skip_slow else 600.0`. Because compiling and running all 39 `tests/v4/unit/test_*.mojo` files serially at `-O2 --Werror` exceeded 900s (`5,296.63s` cumulative at M4 `b3e2a8d`, where all **`39/39` suites / `377` cases passed, `0` fail, `0` skip**), M7 executed the non-unit CI stages individually against `-O3` binaries and ran the affected unit suites directly:
- `test_mojoc_lower.mojo`: `PASS` (`7.57s`, pre-Fix-1; untouched by Fix 1)
- `test_lsp_proto.mojo`: `PASS` (`9/9`, `5.13s`, post-Fix-1)
- `test_lsp_l1.mojo`: `PASS` (`11/11`, `374.50s`, post-Fix-1)
- `test_lsp_l2.mojo`: `PASS` (`20/20`, `23.80s`, post-Fix-1; completion bench `p50=0.244ms p99=0.426ms`)

The remaining `35/39` unit suites were not re-run in M7 post-Fix-1 (Fix 1 modified only `src/mo_v4/lsp/`).

### M7 Fix 1 Summary (`src/mo_v4/lsp/`, 4 files)

M7 benchmarking initially caught a real M6b regression on Opus §5 `#5` (`p99 = 21.767 ms` vs `≤ 10.0 ms`, compounded by external orphan PID `2817199`): synchronous `module_scope(rcp[], mname)` re-evaluation on cross-file `cursor.` completion immediately after `didChange`, plus per-request `doc.sem_snapshot.copy()`. M7 Fix 1 resolved both cleanly (`+705 / -210` across `completion.mojo`, `semantic_features.mojo`, `syntax_features.mojo`, `server.mojo`):
- Bounded (`MAX_IMPORTED_MEMBER_CACHE = 128`), version- and import-signature-keyed cross-file imported-member cache on `CompletionCache` with unfiltered entries and sound invalidation on body-only vs header/import/file edits.
- Zero-copy borrowed `LspSemanticSnapshot` entrypoints (`compute_completions_with_ctx_snap`, `compute_hover_l1_snap`, `compute_definition_l1_snap`, `compute_signature_help_with_ctx_snap`) and cached `OpenDocV4.cached_extra_locals`.
- Two real VFS bugs fixed during invalidation testing: `_handle_did_close` now calls `self.rctx.state.vfs.close_overlay(cfid)`, and `_handle_watched_files` now calls `reload_from_disk(wfid)` for non-open watched files.
- Verified on real `infer_stmt.mojo` (`cursor.`, 49 stable members, load `comp 2.46–4.16ms` vs `8.39–17.43ms` pre-Fix-1) and 8/8 temp-workspace invalidation assertions; Opus §5 `#5` improved from `p50=11.322ms / p99=21.767ms` (`MISS`) to **`p50=2.664ms / p99=7.003ms` (`PASS`)**.

---

## Milestone Commit Table (`a08f090..2afbc9a` + Pending M7)

All 20 commits verified directly from `git log --reverse a08f090..2afbc9a`:

| Milestone | Commit | Date | Title (`git log`) | Key Metric / Note |
|---|---|---|---|---|
| M1 (WS A) | `ba6eeac` | 2026-12-24 | `feat(v4): lower std.mojoc imports, retire hardcoded stdlib tables, remove expr_depth 128 cap` | `lint_v4` `7/2/0 → 9/0/0`, `SEC_IMPORTS=2,769`, `mov4-base-v3`, `std_reexports.mojo` deleted |
| M2.1 (WS B) | `11cfc0d` | 2026-12-25 | `fix(v4): M2.1 eliminate mostra FPs, core B2 Group A & fail-closed origin checks` | `mostra` `14e/0w` (0 FP, `-I` & no-`-I`), `run_lit 204/367`, `mojodoc 816/3,498` |
| M2.2 (WS B) | `6670a1c` | 2026-12-25 | `fix(v4): M2.2 eliminate remaining genuine runnable_parse_ok frontend FPs` | `runnable_parse_ok 175/186` (0 genuine frontend FPs), `run_lit 207/367` |
| M3 C1 | `9ff3ef8` | 2026-12-25 | `feat(v4): M3 C1 linear @explicit_destroy, Deinitable & nested field tracking` | `lifetimes 72 → 114/249` |
| M3 C2 | `2fe5f5d` | 2026-12-25 | `feat(v4): M3 C2 origin wiring, subscript __getitem__, interior & exclusivity` | `lifetimes 114 → 137/249` (`exclusivity 37/37`, `interior 2/2`, `init-deinit 4/4`) |
| M3 C3 | `1ade898` | 2026-12-25 | `v4(m3-c3): __accesses contracts, AnyOrigin captures, origin checks & C2 follow-ups` | `lifetimes 137 → 161/249` (`access-contract 8/8`, `origin 23/52`) |
| M3 C4 | `e5e210e` | 2026-12-25 | `v4(m3-c4): generic/parametric/nested match exhaustiveness & pattern legality` | `lifetimes 161 → 214/249` (`match 94/100`, `linear 45/46`, `origin 24/52`), `run_lit 210/367`, `30/30` units |
| M4 D1 | `23a895c` | 2026-12-25 | `v4(m4-d1): opt-in lint/diag CLI flags, stability markers, docstrings & cross-file note offsets` | `run_lit 228/367` (opt-in flags default OFF) |
| M4 D2 | `ee01f83` | 2026-12-25 | `v4(m4-d2): decorators, align, annotation, transparent_wrapper, export/name/doc_inline, deinit deprecation, dead-code warnings, abi & var AS` | `run_lit 239/367` |
| M4 D3 | `1ced213` | 2026-12-25 | `feat(v4): D3 closures, capture lists, lambda inference & fn types (run_lit 252/367)` | `run_lit 252/367` |
| M4 D4a | `9933f30` | 2026-12-26 | `feat(v4): D4a where clauses, messages, prover, return/AS & D3 fixes (run_lit 264/367)` | `run_lit 264/367` |
| M4 D4b | `b314a44` | 2026-12-26 | `feat(v4): M4 D4b traits, conditional conformances, defaults & type-differ` | `run_lit 274/367` |
| M4 D4c | `d6500d8` | 2026-12-26 | `feat(v4): M4 D4c body deferral, lazy members, overloads & fn-type where` | `run_lit 281/367` |
| M4 D5 | `2021ef8` | 2026-12-26 | `feat(v4): M4 D5 comptime refinement, deferred MLIR, imports & fixes` | `run_lit 298/367` |
| M4 D6a | `7ff409e` | 2026-12-26 | `feat(v4): M4 D6a lit harnesses, --disable-builtins, diags & Fix 1` | `run_lit 310/367`, `split_input_file` & `multi_file_temp_dir` enabled |
| M4 D6b | `b3e2a8d` | 2026-12-26 | `feat(v4): M4 D6b decl/t-string/raise/module diags & final M4 closeout` | `run_lit 315/367`, `split 20/53`, `multifile 6/6`, `lifetimes 220/249`, `39/39` units (`377` cases) |
| M5 (WS E) | `9602424` | 2026-12-26 | `feat(v4): M5 WS-E mojo doc golden parity (23.33% -> 52.26%) & v4_ci exact_match_pct` | `mojodoc` CI `816 → 1,828/3,498`, `missing=0`, `extra=0`, `v4_ci.py:205` fixed, `mov4-base-v6` |
| M6a (WS F1–F2) | `13b9a7c` | 2026-12-26 | `feat(v4): M6a CoreIR interp coverage, metadata lowering & param_inf wiring` | `mov4-base-v7`, `116/116` probes, `DISABLED_CLI`/`DISABLED_LSP` default |
| M6b (WS F3–F7) | `f2886d8` | 2026-12-26 | `feat(v4): M6b deep LSP semantic parity, $/sync, transport logging & diff harness` | `LspSemanticSnapshot`, `lsp_diff 13/8/0/0`, `test_lsp_parity` |
| M6c | `2afbc9a` | 2026-12-26 | `fix(v4): M6c inc/batch diag parity, W3-B1 rename scoping & trivia/col shift` | `lsp_vs_batch 5 → 0`, `W3-B1`, F3/F3-H trivia & col-shift parity |
| M7 (Fix 1 + docs) | `<M7_COMMIT>` | 2026-12-27 | *(pending)* M7 `#5` cross-file completion cache, zero-copy snapshot borrow, VFS close/reload fixes & `docs/v4/` | All 6 Opus §5 `-O3` guard budgets `PASS` (`#5 p99=7.003ms`) |

---

## Opus §5 `-O3` Benchmark Summary

Full tables, pre-fix contended comparison, and `#7` RSS trace are in [`benchmarks.md`](./benchmarks.md#final-m7--o3-release-benchmarks-2026-12-27):

- **Guard `#1` Cold start** (`p50 ≤ 50 ms`): **`29.237 ms` / `29.179 ms`** (`15/15`, `rss_p50=22.957 MiB`) — **PASS**
- **Non-guard `#2` Open 10K-line** (`vis ≤ 100 ms, full ≤ 300 ms`): `vis=405.333 ms`, `full=979.346 ms` (`diags=0`, `unch=0.320 ms`) — `MISS` (non-guard)
- **Guard `#3` Body keystroke** (`p50 ≤ 15, p99 ≤ 50 ms`): **`p50=13.358 ms / p99=14.655 ms`** (`max=14.763 ms`) — **PASS**
- **Guard `#4` Transient syntax error** (`p50 ≤ 15, p99 ≤ 50 ms`): **`p50=14.099 ms / p99=17.947 ms`** (`err=[2,2,2,2,2]`) — **PASS**
- **Guard `#5` Interactive under load** (`p99 ≤ 10 ms, errs=0`): **`p50=2.664 ms / p99=7.003 ms`** (`errs=0`) — **PASS**
- **Non-guard `#6` Batch throughput** (`≥ 40K LOC/s/core`): `-j1: 16.792 s (21,571/core)`, `-j4: 6.009 s (60,282/s)`, `def(4): 6.078 s (14,899/core)`, `2.79×` scaling — `MISS` (non-guard)
- **Guard `#7` Long edit session RSS** (`drift, spread ≤ 10%`): **`218.22 → 219.33 MiB` (`+0.51%` drift, `0.51%` spread, `+5.68 KiB/edit`)** — **PASS**
- **Guard `#8` Kernels corpus** (`0e, ≤ 250 MiB, ≤ 15 s`): **`9.464 s`, `223.96 MiB`, `0e/0w`** — **PASS**

---

## Remaining Skew & Deferred Notes

- **Sparse-checkout missing `Mojo/test/test-packages/`**: Affects `decls/decorators/max_license/decorators.mojo`, `docs/parser_doc.mojo`, `exprs/target_param.mojo`, and partial `decls/union_synthesis_diags.mojo`. Intentionally not stubbed.
- **Mojo 1.3.0 vs Modular HEAD stdlib/parser skew**:
  - `mostra` `14e/0w` (`TypeList._concat`).
  - `test_lifetimes_suite.py`: `13` `Origin.subtree` errors + `14` cascades (`27`), plus `2` HEAD `runnable_parse_ok` cases rejected by Mojo 1.3.0 (`indirect_conversion_needing_origin.mojo:65`, `closure_capture_trait_alias_origin.mojo:49`), and `6` matched semicolon-deprecation warnings misclassified as `match` / `is_lifetime_diag=True` (`interior_origin_cldiags.mojo` L667/673/679/685/691, `ownership_cf.mojo` L1032).
  - `run_lit.py` remaining `14` `parse_ok_rejected` and `5` `unexpected_error` tests include `Mojo 1.3.0` stdlib/stub drift (`Pointer.store` / `parametric_alias_unbound_reference`, `list_exprs`, `tuple_exprs`, `decls`, `packs`, `unified_closure_advanced`, `parameters`, `closure_interior_origin_diags`) and `CheckLifetimes` phase-skew (`structs`, `unified_closures_diags`, `slice_literal`, `generic_calls`, `type_refinement_ir`, `control_flow`, `match_diags`, `call_emission`). *(Note: the M4 D6b closeout handoff estimated a `346/367` strict Mojo 1.3.0 ceiling, putting `315/367` at `91.04%` of that estimate; individual tests beyond the `52` failures listed in `/tmp/m7_lit.json` were not re-probed against `mojo` during M7 docs.)*
- **Policy defaults preserved**: `check_deprecated=False` (explaining `warning_policy.mojo` and `deprecated_diags.mojo`); opt-in lint flags (`--warn-on-unstable-apis`, `--diagnose-missing-doc-strings`, `--ignore-deprecated=`, `--diagnostic-format`) default OFF; `ComptimeFFIPolicy.DISABLED_CLI` / `DISABLED_LSP` default fail-closed (no `dlopen`/`dlsym`).
- **Deferred D6c wording tails (baseline `run_lit`)**: Large wording-parity tails intentionally deferred per pacing directive (`inline_mlir_op_fstring_diags`, `mlir_features_diags`, `implicit_var_decl`, `parametric_alias_diags`, `pack_diags`, `fn_def_decls_diags`, `type_conversion_diags`, `call_emission_diags`, `exclusivity_diags`, `parameters_diags`, `expressions`, `expressions_diags`, `decls_diags`, `moco2698`).
- **Deferred `mojodoc_golden` Batch 3 / remaining CI buckets**: Strict-mode metadata (`SEC_DECL_META` for `deprecated`, `since_version`, full `signature` text: `2,273` diffs), docstring `Constraints:` prose (`532`), and `4` `param_pk_mism` entries (2 symmetric overload swaps: `debug_assert`, `assert_equal`).
- **Tooling / runtime follow-ups**:
  - `tools/v4_ci.py:133` hardcoded `timeout=900.0` on full `tools/v4_test.py` (39 files serial at `-O2`).
  - Non-guard `#2` (`405.333 / 979.346 ms`) and `#6` (`-j 1: 16.792 s / 21,571 LOC/s/core`) deltas vs Post-P4 (`235.04 / 642.17 ms`, `8.946 s / 40,492 LOC/s/core`), reflecting feature/binary growth (`5.2M/6.8M` → `10.35M/12.42M` decimal MB).
  - Cold first cross-file dot-completion (`cursor.`) latency (`161.877 ms` p99 / `168.595 ms` max idle on first session call; warm idle `0.582 ms` p50).
  - `tests/v4/conformance/test_lsp_parity.py` hardcodes `"-O2"` in its printed latency summary label even when run against `-O3` binaries.
