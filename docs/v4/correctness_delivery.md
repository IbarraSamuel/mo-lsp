# `mo-lsp` v4: Correctness Effort & Final Merge-Readiness Delivery Summary

- **Date**: 2026-12-27 · [Index](README.md)
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`, `pixi 0.87.0`, `third_party/perno` `be7a4b2d9bcbca756ac83ba7f237149200341c99` / `v1.3.2`)
- **Commit Baseline**: `a08f090..12cd44b` (21 commits across M1–M7, incl. M7 commit **`12cd44b`** `perf(lsp),docs(v4): M7 fix #5 imported-member cache, -O3 release verification & delivery summary`) + **WS1–WS5 merge-readiness pass** (current uncommitted working tree on top of `HEAD = 12cd44b56c79c15d566ca3d15bf67a9c3f6e7f07`, pre-commit; `origin/main` = `b929c710f3b023945f16eb2847d114a12b02296b`, `ANCESTOR_OK`)
- **Architecture**: 17-layer `src/mo_v4/` acyclic DAG (**113 `.mojo` files, 180,679 LOC, 76 edges, 0 cycles**); legacy v3 (`src/mo_check/`, v3 `tests/`, v3 `tools/`) completely removed and v4 promoted to sole `bin/mo-check` & `bin/mo-lsp`
- **Schema Salt & Flat Format**: `"mov4-base-v8"` (`src/mo_v4/engine/driver.mojo:96`), `MOV4BASE` v1 with **`31` sections** incl. `SEC_DECL_META = 31` (`src/mo_v4/core_ir/flat_format.mojo:61`) and `BASE_IMAGE_SECTION_COUNT = 31` (`src/mo_v4/mojoc_base/base_image.mojo:125`)
- **LSP Version & Identity**: `MO_LSP_V4_VERSION = "0.4.0"` (`src/mo_v4/lsp/server.mojo:216`), `serverInfo.name = "mojo-lsp-server"`
- **Release Binaries (`-O3 --Werror`, `0` warnings, `exact_O3=True` in `.opt` stamps)**:
  - `bin/mo-check`: **`10,459,696` B**, sha256 `a4245a2f97accdb3e22f849ad72f9ee101bffaa1cf6dd255de56c624c67d2926` (build wall `281.556s`)
  - `bin/mo-lsp`: **`12,576,480` B**, sha256 `4938fc878992f400711a09190ddba2c0a34954c90ab60c0b1460f523e15d1161` (build wall `344.770s`)
- **Benchmarks**: See [`benchmarks.md`](benchmarks.md) for the fresh `-O3 --Werror` benchmark suite (**`3 PASS, 5 MISS, 0 SKIP`** on `src/mo_v4` / `check_body.mojo` `34,822` LOC).

---

## Final Verified Scorecard (WS1–WS5 Merge-Readiness, `-O3 --Werror` Binaries)

| Gate / Suite | Baseline (`a08f090`) | M7 (`12cd44b`) | Final (Post-WS1–WS4, `-O3`) | Notes |
|---|---|---|---|---|
| `lint_v4.py --strict-warnings` | `7 PASS, 2 WARN, 0 HARD FAIL` | `9 PASS, 0 WARN, 0 HARD FAIL` | **`8 PASS, 0 WARN, 0 HARD FAIL`** | Check #9 (`v3_untouched`) retired after v3 deletion; check #2 asserts `0` legacy `mo_check` refs in `src/`, `cmd/`, `tests/`; `46/46` `# upstream:` (`730` refs); `36/36` LSP `except` non-silent |
| `gen_mojoc_decoders.py --check` | `OK (9 files)` | `OK (9 files)` | **`OK (9 files match byte-for-byte)`** | Zero `generated/*` edits |
| Self-host `src/mo_v4` (JSON v1) | `0e` (`103` files) | `0e/0w` (`113` files) | **`files=113, errors=0, warnings=0`** | Added `summary.files` to `render_json_v1` |
| `test_kernels_corpus.py --strict-zero` | `0e` (`950`+ files) | `0e/0w` (`1,050` files) | **`1,050` files `0e/0w`** (`EXIT 0`, `15.157s`) | `stdlib` `293` (`1.41s`, `88.67 MiB`), `max` `146` (`0.76s`, `94.55 MiB`), `kernels` `611` (`12.84s`, `188.57 MiB`) |
| Unit tests (`tools/v4_test.py -j 4`, `-O2 --Werror`) | `27/27 PASS` | M4 `39/39`; M7 `4/4` targeted | **`39/39 PASS` (`39 HIT, 0 MISS, build=0.00s, run=9.31s, wall=3.85s`)** | Content-addressed binary cache, weighted LPT `--shard K/N`, `--build-jobs 2`, `test_lsp_l1` single `load_or_build_base_image()` call |
| `tools/v4_ci.py --self-contained --skip-build --skip-unit --release` | — | — | **`8 PASS, 0 FAIL, 5 SKIP` (`35.84s`, `EXIT 0`)** | Hardened JSON/warning/exit-code gates, `--unit-timeout` default `1800.0`, `--self-contained`, `lsp_parity`, `lsp_diff` |
| `lsp_replayer.py --bin bin/mo-lsp` | `12/12 PASS` (`skip=1`) | `12/12 PASS` (`0.67s`) | **`12/12 pass, 0 fail, 1 skip` (`wall=0.54s`)** | `definition.test` skipped (`REQUIRES: disabled`); `--extended-capabilities` opt-in preserves `initialize-params.test` `CHECK-NEXT:` |
| `lsp_diff.py --v4 bin/mo-lsp --json` | — | `13/8/0/0` | **`MATCH=13, UNSUPPORTED_UPSTREAM=8, DIVERGE=0, V4_FAIL=0`** | `v4_diags_app=0`, `upstream_diags_app=0`, `workspaceSymbolProvider` added to `cap_keys` |
| `test_lsp_parity.py` | — | `5/5 PASS` | **`5/5 PASS`** (`-O3` display label fixed) | `comp p50=7.54ms p99=21.54ms \| dot p50=4.03ms p99=19.58ms \| hov+edit p50=202.57ms p99=338.57ms \| sig p50=2.29ms p99=16.29ms \| ih60L p50=4.81ms p99=19.74ms \| queries p50=5.43ms p99=21.54ms` (`check_body.mojo`, `34,822` LOC) |
| `run_lit.py` baseline (`367` exec, `336` skip) | `200/367` (`54.50%`) | `315/367` (`85.83%`) | **`315/367` (`85.8311%`, `fail=52`, `wall=6.688s`, `rss=30.75 MiB`)** | `0` crashes, `0` invalid JSON, `0` timeouts; `implicit_var_decl` & `call_emission_diags` improved in WS3C |
| `run_lit.py --split-input-file` | disabled | `20/53` files (`205/419` segs) | **`23/53` files (`43.3962%`), `224/419` segs (`53.4606%`)** | **+3 files / +19 segs**; `wall=2.994s`, `rss=26.68 MiB`, `2` files / `16` segs skipped (`skip_non_parser_tool`) |
| `run_lit.py --multi-file-temp-dir` | disabled | `6/6` files (`7/7` runs) | **`6/6` files (`100.0%`), `7/7` runs** | `wall=0.078s`, `rss=26.77 MiB`, `0` failures |
| `test_lifetimes_suite.py` (6 suites, 65 fixtures) | `72/249` (`28.9%`) | `220/249` (`88.4%`), `6` misclassified | **`match=94/94`, `other=97/137`, `0` misclassified `"are deprecated"`, `pos_fp=0/27`, `crashes=0`** | `all_oracle=311/380` (`81.84%`), `lifetime_oracle=214/243` (`88.07%`), `neg_files=38/47` (`80.85%`), `cache_hits=65, cache_misses=0` |
| `mojodoc_golden.py` FULL (no ignores) | `726/3498` (`20.75%`) | `798/3498` (`22.81%`) | **`1840/3498` (`52.6015%`, `missing=0, extra=0`)** | **`+1,042` decls / `+29.79 pp`** vs M7; `SEC_DECL_META=31` zeroed meta diffs (`0` leaf hits for `deprecated`/`since_version`/`passing_kind`/`convention`/`raises`/`stability`/`is_meta`) |
| `mojodoc_golden.py --ignore-meta` | — | `852/3498` (`24.36%`) | **`1840/3498` (`52.6015%`, `missing=0, extra=0`)** | Identical to FULL (`mismatched=1658`) |
| `mojodoc_golden.py --ignore-meta --ignore-signature-text` | `814/3498` (`23.27%`) | `1828/3498` (`52.26%`) | **`1863/3498` (`53.259%`, `missing=0, extra=0`)** | `mismatched=1635`; `packages 50/50`, `modules 203/203`, `traits 47/47` |
| `test_mojoc_lower.mojo` (`mov4-base-v8`) | — | `mov4-base-v7`, `19,232,256 B` | **`MOIMG=19,313,984 B`, `mmap_open_us=55.78`, `warnings=0`** | `ops=148,023`, `regions=19,380`, `blocks=19,380`, `ops_with_param_expr=15,054`, `param_expr_nodes=7,704`, `imports=2,769` |
| `run_inc_batch_fuzz.py --smoke --skip-unit` | `0` mismatches | `0` mismatches | **`0` mismatches (`inc_drift=0, lsp_vs_batch=0`), `0` crashes** | Via `v4_ci.py`: `commits_replayed=8 opens=5 edits_replayed=16`, `wall=3.536s` |
| `run_grammar_fuzz.py --smoke` | `40/40`, `0` crashes | `40/40`, `0` crashes | **`40/40`, `0` crashes / timeouts / JSON errors** | Via `v4_ci.py`: `wall=1.095s` |

---

## Detailed Phase 1 `-O3` Breakdown

### `test_lifetimes_suite.py` (6 Suites, 65 Fixtures, `Mojo 1.3.0 (421b1046)`)

All `6` semicolon-deprecation warnings (`interior_origin_cldiags.mojo` L667/673/679/685/691 and `ownership_cf.mojo` L1032) are now properly classified as `category="other"`, `is_lifetime_diag=False` (**`0` misclassified**).

- **Overall**: `total_fixtures=65`, `negative_fixtures=47`, `oracle_error_free_fixtures=27`, `file_level_detected=38` (`0.8085`), `positive_false_positives=0`, `crashes=0`.
  - `all_oracle`: `total=380`, `exact_line_col_sev=167` (`0.4395`), `line_sev=311` (`0.8184`), `line_tol1_sev=311` (`0.8184`), `msg_match=311` (`0.8184`), `any_sev_line=313` (`0.8237`).
  - `lifetime_oracle`: `total=243`, `exact_line_col_sev=119` (`0.4897`), `line_sev=214` (`0.8807`), `line_tol1_sev=214` (`0.8807`), `msg_match=214` (`0.8807`), `any_sev_line=214` (`0.8807`).
- **By suite (`line_sev / total`, `exact`)**:
  - `mojo_parser_core`: `all=217/250` (`131` exact), `lifetime=151/159` (`101` exact)
  - `mojo_parser_extended`: `all=75/108` (`25` exact), `lifetime=49/70` (`12` exact)
  - `tier1_f15`: `all=4/4` (`2` exact), `lifetime=4/4` (`2` exact)
  - `tier1_f16`: `all=3/3` (`2` exact), `lifetime=3/3` (`2` exact)
  - `tier1_f17`: `all=9/11` (`5` exact), `lifetime=5/5` (`1` exact)
  - `tier1_f18`: `all=3/4` (`2` exact), `lifetime=2/2` (`1` exact)
- **By category (`all_oracle` `line_sev / total`, `exact`)**:
  - `access-contract`: `8/8` (`0` exact)
  - `exclusivity`: `37/37` (`36` exact)
  - `init-deinit`: `4/4` (`1` exact)
  - `interior`: `2/2` (`0` exact)
  - `linear`: `45/46` (`15` exact)
  - `match`: `94/94` (`61` exact)
  - `origin`: `24/52` (`6` exact)
  - `other`: `97/137` (`48` exact; `lifetime_oracle.total=0`)
- **Self-contained subset (via `v4_ci.py --self-contained`, `tier1_f15..f18`, `23` migrated fixtures)**: `neg_files=15/15`, `all_oracle=19/22`, `lifetime_oracle=14/14` (`1.000`), `pos_fp=0`, `crashes=0`, `wall=0.822s`.

### `run_lit.py` (All 3 Modes; `checker_crash=0`, `invalid_json=0`, `checker_timeout=0`)

- **Baseline** (`total_manifest_tests=703`, `executed=367`, `pass=315`, `fail=52`, `skip=336`, `pass_rate=0.858311`, `wall_time_s=6.688`, `peak_rss_mib=30.75`):
  - By classification: `runnable_check_diagnostics` `26/27`, `runnable_expect_fail` `8/8`, `runnable_parse_ok` `172/186`, `runnable_verify_diagnostics` `109/146`.
  - Failure categories: `missing_expected_error=26`, `parse_ok_rejected=14`, `missing_expected_warning=6`, `unexpected_error=5`, `check_diag_mismatch=1`.
  - Skip reasons: `helper_no_run=202`, `split_input_file=55`, `precompile_package_test=26`, `kgen_opt_verify_diagnostics=24`, `mojo_doc_test=23`, `multi_file_temp_dir=6`.
- **`--split-input-file`** (`total_split_files=55`, `files_executed=53`, `files_pass=23`, `files_fail=30`, `files_skip=2`, `file_pass_rate=0.433962`, `segments_total=435`, `segments_executed=419`, `segments_pass=224`, `segments_fail=195`, `segments_skip=16`, `segment_pass_rate=0.534606`, `wall_time_s=2.994`, `peak_rss_mib=26.68`):
  - By mode: `check_diagnostics` `1/4` files (`4/8` segs), `parse_ok_only` `10/14` files (`119/127` segs), `verify_diagnostics` `12/35` files (`101/284` segs).
  - Failure categories: `missing_expected_error=20`, `parse_ok_rejected=4`, `message_mismatch=3`, `expected_fail_accepted=3`.
- **`--multi-file-temp-dir`** (`total_multi_file_tests=6`, `files_executed=6`, `files_pass=6`, `files_fail=0`, `files_skip=0`, `file_pass_rate=1.0`, `runs_executed=7`, `runs_pass=7`, `runs_fail=0`, `wall_time_s=0.078`, `peak_rss_mib=26.77`).

*Note on `CheckLifetimes` phase-skew:* All 3 M3–M4 `runnable_parse_ok` cases (`exprs/slice_literal.mojo:21`, `generic_calls.mojo:30`, `type_refinement_ir.mojo:300`) were verified against live `mojo 1.3.0` and genuinely fail `CheckLifetimes` (`%parse-mojo-isolated` runs pre-`CheckLifetimes`). `E_LINEAR_ABANDONED`, `CheckLifetimes`, and `check_deprecated=False` were intentionally not weakened.

### `mojodoc_golden.py` (`3,498` Decls, `missing=0, extra=0`, `SEC_DECL_META=31`)

| Mode | Exit | Golden | Candidate | Matched | Mismatched | Missing | Extra | Exact % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL (no ignores) | 1 | 3498 | 3498 | 1840 | 1658 | 0 | 0 | `52.6015%` |
| `--ignore-meta` | 1 | 3498 | 3498 | 1840 | 1658 | 0 | 0 | `52.6015%` |
| `--ignore-meta --ignore-signature-text` | 1 | 3498 | 3498 | 1863 | 1635 | 0 | 0 | `53.259%` |

- **FULL per-category**: `packages 50/50`, `modules 203/203`, `traits 47/47`, `fields 116/124`, `structs 102/157`, `functions 1184/2449`, `aliases 138/468`. (`--ignore-meta --ignore-signature-text`: `functions 1207/2449`, all other categories identical.)
- **FULL mismatch breakdown**: `signature_mismatches=1131`, `arg_mismatches=602`, `constraint_mismatches=532`, `param_mismatches=458`, `return_type_mismatches=443`, `alias_mismatches=415`, `conformance_mismatches=55`, `field_mismatches=16`, `raises_mismatches=0`, `other_mismatches=0`.
- **Leaf-level diff count (`3,652` total diffs)**: `signature=1139`, `type=910`, `constraints=532`, `return_type=443`, `value=319`, `default=159`, `__len__=81`, `condition=55`, `path=10`, `name=4`. Exact leaf count of `deprecated`/`since_version`/`since`/`passing_kind`/`convention`/`raises`/`stability`/`is_meta` = **`0`**.

### Unit Test Runner Upgrade (`tools/v4_test.py`) & `39/39` Verification

- WS2 replaced the slow serial uncached runner (and removed `tools/v4_ci.py`'s stale hardcoded 900s unit timeout, raising default `--unit-timeout` to `1800.0` and adding `--self-contained`, `--unit-shard`, `--skip-unit`, `lsp_parity`, `lsp_diff`).
- `tools/v4_test.py` now uses a content-addressed binary cache under `$MO_V4_CACHE_DIR/tests` (excluding runtime env vars like `MO_V4_DUMP_GOLDEN_OUT` so cache HITs still dump golden JSON), coordinated compile locking for `--build-jobs > 1` (`~1.57×` true wall-time speedup on heavy pairs, peak RSS `5,826.9 MiB / 5.69 GiB`), and empirical/dependency-weighted LPT `--shard K/N` (`4`-shard ratio `1.007×` vs old `1.914×`; `8`-shard ratio `1.014×`, used in `.github/workflows/ci.yml`).
- `tests/v4/unit/test_lsp_l1.mojo` (and `test_lsp_l2.mojo` in WS3A) replaced unkeyed `base_*.moimg` scans with a single `load_or_build_base_image().image` call shared across subtests (`test_lsp_l1.mojo` cold `build=372.20s run=0.04s`, warm `run=0.02–0.04s`, `11/11 PASS`).
- **Full cold run (WS2, `-O2 --Werror`, `0` warnings)**: `39/39 PASS` (`sum cold build_s = 6,684.16s`, `sum cold run_s = 12.01s`).
- **Phase 1 warm run (`tools/v4_test.py -j 4`, `-O2 --Werror`, `0` warnings)**: **`39/39 passed (39 HIT, 0 MISS, build=0.00s, run=9.31s, wall=3.85s)`** (outer `WALL_TIME_S=4.155`).

### `--extended-capabilities` vs `initialize-params.test` `CHECK-NEXT:`

Upstream `Mojo/test/mojo-lsp-server/initialize-params.test:19-24` asserts `CHECK-NEXT:` immediately after `"textDocumentSync": { "change": 2, "openClose": true, "save": true }` expecting `},`. Because `tools/v4_oracles/lsp_replayer.py` serializes responses with `json.dumps(msg, indent=2, sort_keys=True)`, emitting `"typeDefinitionProvider"` or `"workspaceSymbolProvider"` unconditionally places them alphabetically after `"textDocumentSync"` and drops `lsp_replayer.py` from `12/12` to `11/12`. Both request handlers are always enabled in `src/mo_v4/lsp/server.mojo`; `encode_initialize_result` (`src/mo_v4/lsp/protocol.mojo:1818-1861`) defaults `include_extended_caps=False` (**18** keys, `lsp_replayer.py` **`12/12`**), and `bin/mo-lsp --extended-capabilities` advertises both (**20** keys).

---

## Milestone Commit Table (`a08f090..12cd44b` + WS1–WS5 Merge-Readiness)

| Milestone | Commit | Date | Summary | Key Metric / Note |
|---|---|---|---|---|
| M1 (WS A) | `ba6eeac` | 2026-12-24 | `feat(v4): lower std.mojoc imports, retire hardcoded stdlib tables, remove expr_depth 128 cap` | `lint_v4` `7/2/0 → 9/0/0`, `SEC_IMPORTS=2,769`, `mov4-base-v3` |
| M2.1 (WS B) | `11cfc0d` | 2026-12-25 | `fix(v4): M2.1 eliminate mostra FPs, core B2 Group A & fail-closed origin checks` | `mostra` `14e/0w` (0 FP), `run_lit 204/367`, `mojodoc 816/3,498` |
| M2.2 (WS B) | `6670a1c` | 2026-12-25 | `fix(v4): M2.2 eliminate remaining genuine runnable_parse_ok frontend FPs` | `runnable_parse_ok 175/186`, `run_lit 207/367` |
| M3 C1 | `9ff3ef8` | 2026-12-25 | `feat(v4): M3 C1 linear @explicit_destroy, Deinitable & nested field tracking` | `lifetimes 72 → 114/249` |
| M3 C2 | `2fe5f5d` | 2026-12-25 | `feat(v4): M3 C2 origin wiring, subscript __getitem__, interior & exclusivity` | `lifetimes 114 → 137/249` |
| M3 C3 | `1ade898` | 2026-12-25 | `v4(m3-c3): __accesses contracts, AnyOrigin captures, origin checks & C2 follow-ups` | `lifetimes 137 → 161/249` |
| M3 C4 | `e5e210e` | 2026-12-25 | `v4(m3-c4): generic/parametric/nested match exhaustiveness & pattern legality` | `lifetimes 161 → 214/249`, `run_lit 210/367`, `30/30` units |
| M4 D1 | `23a895c` | 2026-12-25 | `v4(m4-d1): opt-in lint/diag CLI flags, stability markers, docstrings & cross-file note offsets` | `run_lit 228/367` |
| M4 D2 | `ee01f83` | 2026-12-25 | `v4(m4-d2): decorators, align, annotation, transparent_wrapper, export/name/doc_inline, deinit deprecation, dead-code warnings, abi & var AS` | `run_lit 239/367` |
| M4 D3 | `1ced213` | 2026-12-25 | `feat(v4): D3 closures, capture lists, lambda inference & fn types (run_lit 252/367)` | `run_lit 252/367` |
| M4 D4a | `9933f30` | 2026-12-26 | `feat(v4): D4a where clauses, messages, prover, return/AS & D3 fixes (run_lit 264/367)` | `run_lit 264/367` |
| M4 D4b | `b314a44` | 2026-12-26 | `feat(v4): M4 D4b traits, conditional conformances, defaults & type-differ` | `run_lit 274/367` |
| M4 D4c | `d6500d8` | 2026-12-26 | `feat(v4): M4 D4c body deferral, lazy members, overloads & fn-type where` | `run_lit 281/367` |
| M4 D5 | `2021ef8` | 2026-12-26 | `feat(v4): M4 D5 comptime refinement, deferred MLIR, imports & fixes` | `run_lit 298/367` |
| M4 D6a | `7ff409e` | 2026-12-26 | `feat(v4): M4 D6a lit harnesses, --disable-builtins, diags & Fix 1` | `run_lit 310/367`, `split` & `multi_file` enabled |
| M4 D6b | `b3e2a8d` | 2026-12-26 | `feat(v4): M4 D6b decl/t-string/raise/module diags & final M4 closeout` | `run_lit 315/367`, `39/39` units (`377` cases) |
| M5 (WS E) | `9602424` | 2026-12-26 | `feat(v4): M5 WS-E mojo doc golden parity (23.33% -> 52.26%) & v4_ci exact_match_pct` | `mojodoc` CI `816 → 1,828/3,498`, `mov4-base-v6` |
| M6a (WS F1–F2) | `13b9a7c` | 2026-12-26 | `feat(v4): M6a CoreIR interp coverage, metadata lowering & param_inf wiring` | `mov4-base-v7`, `116/116` probes |
| M6b (WS F3–F7) | `f2886d8` | 2026-12-26 | `feat(v4): M6b deep LSP semantic parity, $/sync, transport logging & diff harness` | `lsp_diff 13/8/0/0`, `test_lsp_parity` |
| M6c | `2afbc9a` | 2026-12-26 | `fix(v4): M6c inc/batch diag parity, W3-B1 rename scoping & trivia/col shift` | `lsp_vs_batch 5 → 0`, F3/F3-H parity |
| M7 | `12cd44b` | 2026-12-27 | `perf(lsp),docs(v4): M7 fix #5 imported-member cache, -O3 release verification & delivery summary` | `6/6` guard budgets PASS on `infer_stmt.mojo` / `src/mo_check` |
| **WS1–WS5** | *(uncommitted tree on `12cd44b`)* | 2026-12-27 | Replace v3 (`src/mo_check/` removed, promoted `bin/mo-check` & `bin/mo-lsp`), `v4_test.py` caching/LPT sharding & `v4_ci.py --self-contained`, WS3A–D fixes (`SEC_DECL_META=31`, `mov4-base-v8`, `--extended-capabilities`, `test_lifetimes_suite` 0 misclassified, `split` `23/53`), GitHub Actions CI (`ci.yml`, `oracles-nightly.yml`), docs & fresh `-O3` benchmarks | **`39/39` units, `lint_v4 8/8`, `mojodoc` FULL `22.81% → 52.60%`, `kernels 1,050 0e/0w`, `bench 3 PASS / 5 MISS`** |

---

## Pre-Existing & Non-Blocking Deferred Follow-Ups

### Accepted Post-PR-1 Follow-Ups (`B-IT5-1..4`, Option A)

Raised during WS3 It5 adversarial testing as **pre-existing** bugs (not WS3 regressions) and transparently deferred post-PR-1 to avoid an unrelated layer-1 `item_tree.mojo` full rebuild:

1. **`B-IT5-1` (`src/mo_v4/syntax/item_tree.mojo:369`)**: Backtick-quoted member *declarations* (e.g., ``struct S: def `copy`(self)``; backtick *call sites* like ``s.`copy`()`` work) retain backticks in `ItemTree.name` and anchor on the opening `` ` ``, inverting `documentHighlight` member matching.
2. **`B-IT5-2` (`src/mo_v4/lsp/completion.mojo` `scan_block_locals`)**: Nested `def inner()` inside a function/method is not tracked as a local, so `documentHighlight` leaks same-named `inner` across functions.
3. **`B-IT5-3` (`byte_offset_from_utf16` at `src/mo_v4/base/line_index.mojo:169` / cursor clamp)**: Out-of-range cursor `(999, 999)` / `(last_line, 999)` clamps to the last line when a file ends with 0–1 `\n`, returning highlights instead of `[]`.
4. **`B-IT5-4` (`_extract_ident_span_at_byte` single-line check)**: Cursor inside a multiline triple-quoted string (`"""\ncopy\n"""`) returns highlights instead of `[]`.

### Other Non-Blocking Deferred Items

- **LSP architectural**: `run_stdio` live in-flight `$/cancelRequest` decoupling; closed-file `workspace/symbol` & 256-file cap in `_collect_workspace_file_docs`; full notebook cell translation (currently clean no-op acknowledgements); rendering `deprecated_message`/`since_version` in LSP hover (`completion.mojo` already renders `deprecated_message`); `extract_enclosing_block_slice` col-0 triple-quote quirk; `_find_token_occurrences_in_slice` skipping numeric literals (`1e5`/`1.e5`/`1.j`); `data_json` `"ver"` on cached `_ImportedMemberEntry`.
- **Track 3C/3D follow-ups**: `# comment` inside multiline `__accesses(...)`; `_d3_resolve_fn_type_from_str` unknown/duplicate kwarg rejection; `_wc_expand_self_aliases` output-size cap; `first_missing_module_segment` backtick-first segment wording; `lower.mojo` `_unwrap_ref_type` for `ref[...]` return prefix; `sig/printer.mojo` `MUT_REF`; remaining `poc_16/25/26/27` & `pop.const` formatting; `TRAIT_TYPE` transitive supertrait pruning; `test_sig.mojo` direct unit tests for `def(mut: M)` & `decl_meta`.
- **Track 3B**: `test_lifetimes_suite.py` adverb/future deprecation forms (`"is now deprecated"` — none present in current 65 fixtures).
- **External oracle skew**: `27` `Origin.subtree`/cascade errors + `2` HEAD-only `runnable_parse_ok` cases in `test_lifetimes_suite.py`; `Mojo/test/test-packages/` absent from sparse checkout; `run_lit.py` multi-run (`>= 3` runs per split segment) category-overwrite issue noted in WS4 (dormant on current `lit_manifest.json`).
- **Performance follow-ups**: See [`benchmarks.md`](benchmarks.md) for the honest `-O3` results (`#2–#5` and `#6` `MISS` on `check_body.mojo` `34,822` LOC and `src/mo_v4` `180,679` LOC).
