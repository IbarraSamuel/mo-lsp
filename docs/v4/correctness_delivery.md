# `mo-lsp` v4: Wave 5 `-O3` Verification & Gap-Remediation Delivery Report

- **Date**: 2026-12-28 · [Index](README.md)
- **Branch**: `feat/close-remaining-gaps` off `main` (`4d38903`, PR #1 merged; `Mojo 1.3.0 (421b1046)`, `pixi 0.87.0`, `third_party/perno` `be7a4b2d9bcbca756ac83ba7f237149200341c99` / `v1.3.2`, CI `MO_V4_TARGET_CPU=x86-64-v2`)
- **Commit History (`main..HEAD`)**: `dcbd1b8` (Wave 1) → `b4c33c7` (Wave 2) → `1ab37fc` (Wave 3) → `12767d4` (Wave 4) → `138a5ff` (Wave 4 R2–R5), plus uncommitted Wave 5 targeted `mojo format` (34 files), surgical Fixes 1–4, targeted unit tests, and refreshed docs pending final audit.
- **Architecture**: 17-layer `src/mo_v4/` acyclic DAG (**114 `.mojo` files, 193,666 LOC, 76 edges, 0 cycles**; `check_body.mojo`: **`37,333` LOC**). Legacy v3 (`src/mo_check/`, v3 `tests/`, v3 `tools/`) removed in PR #1 (`cd9d561`).
- **Schema Salt & Flat Format**: **`"mov4-base-v9"`** (`src/mo_v4/engine/driver.mojo:92`), `MOV4BASE` v1 with **`31` sections** incl. `SEC_DECL_META = 31` (`src/mo_v4/core_ir/flat_format.mojo:61`) and `BASE_IMAGE_SECTION_COUNT = 31` (`src/mo_v4/mojoc_base/base_image.mojo:125`).
- **LSP Version & Identity**: `MO_LSP_V4_VERSION = "0.4.0"` (`src/mo_v4/lsp/server.mojo:240`), `serverInfo.name = "mojo-lsp-server"`, `39` dispatched methods (13 notifications + 26 requests).
- **Release Binaries (`-O3 --Werror`, `0` warnings, `bin/.mo-check.opt = -O3`, `bin/.mo-lsp.opt = -O3`)**:
  - `bin/mo-check`: **`11,098,664` B** (`Dec 28 03:35`), sha256 `8c69a318998df643c868511c72579d467c6d3f901088eec7be946aaa9d296837`
  - `bin/mo-lsp`: **`13,614,640` B** (`Dec 28 03:39`), sha256 `3a83308ce0dacb959d081a8866bf2a786334a4db1b42965c0ebcc073c4f0e2d8`
- **Benchmarks**: See [`benchmarks.md`](benchmarks.md) (**`3 PASS, 5 MISS, 0 SKIP`**; `#1` PASS, `#7` PASS, `#8` PASS; `#5` load p99 cut `33.569ms → 17.338ms` (`1.57×` faster than PR #1 `27.262ms`); `#2 visPub` `89.557ms` PASS; `#3` `41.9×` faster, `#4` `29.3×` faster, `#6` `3.05×` scaling `0e/0w`).

---

## Wave 5 Surgical Regressions Fixed (All 3 Resolved + `#5` Scanner Cache)

1. **Regression #1 — Self-host `src/mo_v4` (`1e/0w → 0e/0w`) — FIXED**:
   - Replaced the `mojo format`-wrapped ternary at `src/mo_v4/lsp/server.mojo:2703-2706` with an explicit `if len(only_method_map) > 0: opt_methods = Optional(only_method_map^)`.
   - Verified: `bin/mo-check -Werror -I src -I third_party/perno --output-format json src/mo_v4` returns **`files=114, errors=0, warnings=0`**, and `v4_ci.py --self-contained` returns **`9 PASS, 0 FAIL, 5 SKIP`**.
2. **Regression #2 — `argv()[0]` `'ImmStaticOrigin'` (`assert_aborts.mojo:251`, `_utils.mojo:245`, Bench `#8`) — FIXED**:
   - Extended `is_raw5_head` in `parse_ptr_or_span_type_args` (`src/mo_v4/sema_expr/origin_emit.mojo:785-795`) to include `"Span"`, `"MutSpan"`, and `"ImmSpan"` (no `lower.mojo` change and no `.moimg` schema bump required).
   - Verified: `test_kernels_corpus.py --corpora stdlib,max,kernels --strict-zero` returns **`1,050/1,050` files `0e/0w`**; Bench `#8` **PASS** (`5.804s`, `197.19 MiB`, `0e/0w`).
3. **Regression #3 — `run_lit.py` baseline (`313/367 → 315/367`, `-2` tests) — FIXED**:
   - Added `or hk == SyntaxKind.DECORATOR` in `_peek_type_decl_name` (`src/mo_v4/sema_expr/check_body.mojo:4453-4457`), restoring `deferred_d4b_diags` replay on decorated types (`moco_4400_no_crash_on_bind_parameter.mojo` AND `default_trait_method_diags.mojo`).
   - Verified: `run_lit.py` baseline **`315/367` (`85.83%`, `fail=52`)**, `--split-input-file` **`23/53` (`224/419`)**, `--multi-file-temp-dir` **`6/6` (`7/7`)**, `0` crashes/invalid JSON/timeouts.
4. **Surgical `#5` Idle & Load Latency Fix (Layer 15 `lsp`) — LANDED**:
   - Added quote-first `MlSpansIndex` / `_fill_ml_spans` / `_sf_match_str_prefix_at_quote` in `src/mo_v4/lsp/syntax_features.mojo` (harmonized CRLF/CR EOL handling, shared by `completion.mojo` and `semantic_features.mojo`), and lazily cached `FrozenArc[MlSpansIndex]` on `OpenDocV4` (invalidated on `refresh_text`/`refresh_text_tracked_arc`, evicted on `didClose`).
   - Verified: `#5` idle p50 cut to **`1.694–2.893ms`** (`hover 1.694ms`, `sigHelp 2.752ms`, `completion 2.893ms`), load p99 cut **`33.569ms → 17.338ms`** (`1.57×` faster than PR #1 baseline `27.262ms`), `test_lsp_parity.py` `comp` `9.70 → 3.14ms`, `dot` `11.69 → 3.13ms`, `sig` `7.47 → 2.17ms`.
5. **Unit tests added**: `test_wave5_fix_span5_and_decorated_d4b` (`tests/v4/unit/test_sema_expr.mojo`, `36/36` PASS) and `test_ml_spans_cache_parity_and_invalidation` (`tests/v4/unit/test_lsp_l1.mojo`, `16/16` PASS).

---

## Final Verified Scorecard (PR #1 `4d38903` vs Final Wave 5 `-O3`)

| Gate / Suite | Baseline (`a08f090`) | PR #1 (`4d38903`, `mov4-base-v8`) | Final Wave 5 (`-O3`, `mov4-base-v9`) | Notes |
|---|---|---|---|---|
| `lint_v4.py --strict-warnings` | `7/2/0` | `8 PASS, 0 WARN, 0 HARD FAIL` | **`8 PASS, 0 WARN, 0 HARD FAIL`** | `46/46` `# upstream:` (`730` refs); `57` LSP `except` blocks / `0` silent; `17` layers, `76` edges, `0` cycles |
| `gen_mojoc_decoders.py --check` | `OK (9 files)` | `OK (9 files match byte-for-byte)` | **`OK (9 files match byte-for-byte)`** | Zero `generated/*` edits |
| Python `test_oracles_unit.py` | — | — | **`11/11 PASS` (`0.007s`)** | Wave 1 deprecation & `run_lit` `_CAT_PRIORITY` tests |
| Self-host `src/mo_v4` (JSON v1) | `0e` (`103` files) | `files=113, 0e/0w` | **`files=114, errors=0, warnings=0`** (`2.09s` CI) | Regression #1 fixed (`server.mojo:2703-2706`) |
| `test_kernels_corpus.py --strict-zero` | `0e` (`950`+ files) | `1,050` files `0e/0w` (`15.157s`) | **`1,050` files `0e/0w`** (`stdlib 293 0.65s`, `max 146 0.35s`, `kernels 611 4.32s`) | Regression #2 fixed (`origin_emit.mojo:785-795`); `2.94×` faster on `kernels` |
| Mojo unit tests (`tools/v4_test.py`) | `27/27 PASS` | `39/39 PASS` (warm `3.85s`) | **`39/39 PASS`** (`39 HIT, 0 MISS`, `run=7.38s, wall=3.94s`) | Full 6-shard build + run (incl. new `test_sema_expr` `36/36`, `test_lsp_l1` `16/16`, `test_lsp_l2` `30/30`) |
| `tools/v4_ci.py --self-contained --skip-build --skip-unit --release --strict-warnings` | — | `8 PASS, 0 FAIL, 5 SKIP` (`35.84s`) | **`9 PASS, 0 FAIL, 5 SKIP`** (`20.34s`) | Includes `oracles_unit` (`11/11`), `mojodoc_golden` (`54.23%`), `selfhost_mo_v4` (`0e/0w`) |
| `lsp_replayer.py --bin bin/mo-lsp` | `12/12` (`skip=1`) | `12/12 pass, 0 fail, 1 skip` (`0.54s`) | **`12/12 pass, 0 fail, 1 skip`** (`0.33s`) | `definition.test` skipped (`REQUIRES: disabled`); `initialize-params.test` intact |
| `lsp_diff.py --v4 bin/mo-lsp --json` | — | `MATCH=13, UNSUP=8, DIVERGE=0, V4_FAIL=0` | **`MATCH=13, UNSUPPORTED_UPSTREAM=8, DIVERGE=0, V4_FAIL=0`** | `v4_diags_app=0`, `upstream_diags_app=0` |
| `test_lsp_parity.py` (`-O3` idle) | — | `5/5 PASS` | **`8/8 PASS`** | `comp p50=3.14ms p99=22.27ms \| dot p50=3.13ms p99=18.38ms \| hov+edit p50=68.08ms p99=90.26ms \| sig p50=2.17ms p99=17.67ms \| ih60L p50=4.06ms p99=18.73ms \| queries p50=3.67ms p99=22.27ms` (`check_body.mojo`, `37,333` LOC) |
| `run_lit.py` baseline (`367` exec, `336` skip) | `200/367` (`54.50%`) | `315/367` (`85.83%`, `fail=52`) | **`315/367` (`85.83%`, `fail=52`, `wall=2.292s`, `rss=30.52 MiB`)** | Regression #3 fixed (`check_diag` `26/27`, `verify_diag` `109/146`); `0` crashes/invalid JSON/timeouts |
| `run_lit.py --split-input-file` | disabled | `23/53` files, `224/419` segs | **`23/53` files (`43.40%`), `224/419` segs (`53.46%`, `1.696s`, `26.73 MiB`)** | `0` crashes/invalid JSON/timeouts |
| `run_lit.py --multi-file-temp-dir` | disabled | `6/6` files, `7/7` runs | **`6/6` files (`100.0%`), `7/7` runs (`0.044s`, `26.57 MiB`)** | `0` failures |
| `test_lifetimes_suite.py` (6 suites, 65 fixtures) | `72/249` (`28.9%`) | `pos_fp=0/27`, `crashes=0`, `0` misclassified | **`pos_fp=0/27`, `crashes=0`, `0` misclassified, `match=94/94`, `other=97/137`** | `all_oracle=311/380` (`81.8%`), `lifetime_oracle=214/243` (`88.1%`), `neg_files=38/47` (`80.9%`), `cache=65h/0m` |
| `mojodoc_golden.py` FULL (no ignores) | `726/3498` (`20.75%`) | `1840/3498` (`52.6015%`) | **`1874/3498` (`53.5735%`, `missing=0, extra=0`)** | **`+34` decls** vs PR #1; `packages 50/50`, `modules 203/203`, `traits 47/47` |
| `mojodoc_golden.py --ignore-meta` | — | `1840/3498` (`52.6015%`) | **`1874/3498` (`53.5735%`, `missing=0, extra=0`)** | Identical to FULL (`mismatched=1624`) |
| `mojodoc_golden.py --ignore-meta --ignore-signature-text` | `814/3498` (`23.27%`) | `1863/3498` (`53.259%`) | **`1897/3498` (`54.2310%`, `missing=0, extra=0`)** | `mismatched=1601`, `functions 1229/2449` |
| `test_mojoc_lower.mojo` (`mov4-base-v9`) | — | `mov4-base-v8`, `19,313,984 B` | **`MOIMG=20,270,400 B`, `mmap_open_us=48.661–68.976`, `warnings=0`** | `ops=148,023`, `regions=19,380`, `blocks=19,380`, `param_expr_nodes=12,550`, `ref_result_fns=154`, `parametric_aliases=372`, `pop_const_defaults=0` |
| `run_inc_batch_fuzz.py --smoke --skip-unit` | `0` mismatches | `0` mismatches | **`0` mismatches (`inc_drift=0, lsp_vs_batch=0`), `0` crashes** | `commits_replayed=8 opens=6 edits_replayed=16 wall=1.98s` |
| `run_grammar_fuzz.py --smoke` | `40/40`, `0` crashes | `40/40`, `0` crashes | **`40/40`, `0` crashes / timeouts / JSON errors** | `wall=0.64s` |

---

## Detailed Final Wave 5 Breakdown

### `test_lifetimes_suite.py` (6 Suites, 65 Fixtures, `Mojo 1.3.0 (421b1046)`)
- **Overall**: `total_fixtures=65`, `negative_fixtures=47`, `oracle_error_free_fixtures=27`, `file_level_detected=38` (`0.8085`), `positive_false_positives=0`, `crashes=0`, `misclassified deprecated=0`.
  - `all_oracle`: `exact_line_col_sev=167/380` (`43.9%`), `line_sev=311/380` (`81.8%`), `line_tol1_sev=311/380`, `msg_match=311/380`, `any_sev_line=313/380` (`82.4%`).
  - `lifetime_oracle`: `exact_line_col_sev=119/243` (`49.0%`), `line_sev=214/243` (`88.1%`), `line_tol1_sev=214/243`, `msg_match=214/243`, `any_sev_line=214/243`.
- **By suite (`lifetime_oracle` `line_sev / total`, `exact`)**: `mojo_parser_core` `151/159` (`101`), `mojo_parser_extended` `49/70` (`12`), `tier1_f15` `4/4` (`2`), `tier1_f16` `3/3` (`2`), `tier1_f17` `5/5` (`1`), `tier1_f18` `2/2` (`1`). *(Note: `tier1_f18` `any_sev_line=1/2` while `Msg+Line±1=2/2` — minor harness artifact.)*
- **By category (`line_sev / total`, `exact`)**: `access-contract` `8/8` (`0`), `exclusivity` `37/37` (`36`), `init-deinit` `4/4` (`1`), `interior` `2/2` (`0`), `linear` `45/46` (`15`), `match` `94/94` (`61`), `origin` `24/52` (`6`), `other` `97/137` (`48`).
- **Self-contained subset (via `v4_ci.py`)**: `neg_files=15/15`, `life_line_sev=1.000`, `pos_fp=0`, `crashes=0` (`0.49s`).

### `run_lit.py` (All 3 Modes; `checker_crash=0`, `invalid_json=0`, `checker_timeout=0`)
- **Baseline** (`total_manifest_tests=703`, `executed=367`, `pass=315`, `fail=52`, `skip=336`, `pass_rate=0.8583`, `wall=2.292s`, `peak_rss=30.52 MiB`):
  - `runnable_check_diagnostics` `26/27`, `runnable_expect_fail` `8/8`, `runnable_parse_ok` `172/186`, `runnable_verify_diagnostics` `109/146`.
  - Failures: `missing_expected_error=26`, `parse_ok_rejected=14`, `missing_expected_warning=6`, `unexpected_error=5`, `check_diag_mismatch=1` (pre-existing `warning_policy.mojo` under `check_deprecated=False`).
  - Skips: `helper_no_run=202`, `split_input_file=55`, `precompile_package_test=26`, `kgen_opt_verify_diagnostics=24`, `mojo_doc_test=23`, `multi_file_temp_dir=6`.
- **`--split-input-file`**: `files=23/53` (`43.40%`), `segs=224/419` (`53.46%`), `wall=1.696s`, `peak_rss=26.73 MiB`, `2` files / `16` segs skipped (`skip_non_parser_tool`). By mode: `check_diagnostics` `1/4` (`4/8`), `parse_ok_only` `10/14` (`119/127`), `verify_diagnostics` `12/35` (`101/284`). Failures: `missing_expected_error=20`, `parse_ok_rejected=4`, `message_mismatch=3`, `expected_fail_accepted=3`.
- **`--multi-file-temp-dir`**: `files=6/6` (`100.0%`), `runs=7/7`, `wall=0.044s`, `peak_rss=26.57 MiB`, `0` failures.

### `mojodoc_golden.py` (`3,498` Decls, `missing=0, extra=0`, `SEC_DECL_META=31`, `mov4-base-v9`)
- **FULL per-category**: `packages 50/50`, `modules 203/203`, `traits 47/47`, `fields 116/124`, `structs 112/157`, `functions 1206/2449`, `aliases 140/468`. (`--ignore-meta --ignore-signature-text`: `functions 1229/2449`, all other categories identical.)
- **FULL mismatch breakdown**: `signature_mismatches=1056`, `arg_mismatches=594`, `alias_mismatches=539`, `constraint_mismatches=532`, `return_type_mismatches=437`, `param_mismatches=286`, `conformance_mismatches=42`, `field_mismatches=16`, `raises_mismatches=0`, `other_mismatches=0`. (`IGNORE_META` equals `FULL` exactly.)

---

## Commit Table (PR #1 + `feat/close-remaining-gaps`)

| Milestone | Commit | Date | Summary |
|---|---|---|---|
| M1–M7 | `a08f090..12cd44b` | 2026-12-24..27 | 21 commits: `std.mojoc` imports, `mostra` 0-FP, lifetimes, decorators/closures/`where`/traits/comptime, `mojodoc_golden`, LSP semantic parity, M7 `#5` cache |
| PR #1 | `cd9d561`, `e98e3d8`, `4d38903` | 2026-12-27 | Legacy v3 removed, v4 promoted to `bin/mo-check` & `bin/mo-lsp`, GHA CI + `MO_V4_TARGET_CPU=x86-64-v2`, `mov4-base-v8` |
| **Wave 1** | `dcbd1b8` | 2026-12-27 | `is_deprecation_message` (20+/16-), `run_lit.py` `_CAT_PRIORITY` multi-run tracking, `test_oracles_unit.py` (`11/11`) wired into `v4_ci.py` & `ci.yml` |
| **Wave 2** | `b4c33c7` | 2026-12-27 | `try_byte_offset_from_utf16`, `Ordering.acquire`, `B-IT5-1` `_normalize_header_name`, method-level delimiter recovery, single-pass `_parse_block_contents`, COW delta `GreenArena`, `ref_type`/`REF_RESULT`/`POW`/supertrait pruning, `mojodoc` fixes, iterative walker, `sig` comments & `MUT_REF` |
| **Wave 3** | `1ab37fc` | 2026-12-27 | `ref[...]` guards, `__accesses` comments, `_d3_resolve_fn_type_from_str_diag` kwargs, `_wc_expand_self_aliases` cap, `mov4-base-v9`, batch/body-edit cache persistence, method-level incremental checking, `UInt64` bitsets |
| **Wave 4** | `12767d4`, `138a5ff` | 2026-12-28 | `B-IT5-1..4`, col-0 triple-quote & nested-fn isolation, hover metadata, dynamic `_ImportedMemberEntry` `"ver"`, Phase A `visPub`, `FrozenArc[String]`, `_LspDispatchWorker` live `$/cancelRequest`, closed-file `workspace/symbol` (`--max-workspace-files 2048`), full `notebookDocument/*` cell translation, Phase-B reset fixes |
| **Wave 5** | *(uncommitted)* | 2026-12-28 | Targeted `mojo format` (34 files), Fixes 1–4 (`server.mojo:2703`, `origin_emit.mojo:785`, `check_body.mojo:4453`, `MlSpansIndex` cache), full `39/39` Mojo + `11/11` Python tests, `-O3 --Werror` release verification, all external oracles 0-regression, fresh `-O3` benchmarks `#1..#8` (`3 PASS, 5 MISS`), doc refresh (`mov4-base-v8` → `mov4-base-v9`, 0 stale doc hits) |

---

## Closed Gaps (`gap_remediation_plan.md`)

- **Wave 1**: Track 3B adverb/modal/future deprecation classifier; `run_lit.py` multi-run category-overwrite fixes; `test_oracles_unit.py`.
- **Wave 2**: `B-IT5-1` backtick decl normalization (`item_tree.mojo`); `B-IT5-3` `try_byte_offset_from_utf16` (`line_index.mojo`); `Ordering.acquire` (`sync.mojo`); method-level delimiter recovery, single-pass `_parse_block_contents`, COW delta `GreenArena`; `ref_type`/`REF_RESULT`/`POW`/cycle-safe supertrait pruning/parametric aliases; `first_missing_module_segment` & iterative filtered workspace walker; `sig` comment stripping & `MUT_REF`.
- **Wave 3**: `ref[...]` return guards; `__accesses` comment stripping; `_d3_resolve_fn_type_from_str_diag` kwargs; `_wc_expand_self_aliases` output cap; `mov4-base-v9`; batch/body-edit cache persistence; dead `_validate_signatures_from_item_tree` cleanup; method-level incremental checking; `UInt64` bitsets in `lifetimes/`.
- **Wave 4**: `B-IT5-1..4` (incl. `p_var_between` fixed in R4, `scan_block_locals` R5 fix); hover `deprecated_message`/`unavailable_reason`/`since_version`; `_ImportedMemberEntry` dynamic `"ver"`; live in-flight `$/cancelRequest` decoupling; closed-file `workspace/symbol` (`2048` cap + `WorkspaceSymbolCache`); full `notebookDocument/*` cell translation (`src/mo_v4/lsp/notebook.mojo`); Phase A visible-range publish (`89.56ms` p50, **PASS**); Phase-B reset correctness (`test_lsp_parity` `8/8`).
- **Wave 5**: Regression #1 (`server.mojo:2703-2706` ternary wrap), Regression #2 (`origin_emit.mojo:785-795` 5-arg `Span`/`MutSpan`/`ImmSpan`), Regression #3 (`check_body.mojo:4453` `_peek_type_decl_name` decorator skip), and `#5` quote-first `MlSpansIndex` + lazy `OpenDocV4` cache (`33.57ms → 17.34ms` load p99, `1.69–2.89ms` idle p50).

---

## Still-Open, Pre-Existing & Deferred Items (Honest Ledger)

### Performance Budget Ledger (Option A — No Wave 6 Architectural Refactor)
- `#2 full` (`1684.098ms` vs `300ms`, `5.61×`; `visPub` PASSES at `89.557ms`), `#3` (`p50=76.973ms / p99=87.691ms` vs `15/50ms`; `41.9×` faster than PR #1), `#4` (`p50=91.238ms / p99=112.227ms` vs `15/50ms`; `29.3×` faster than PR #1), `#5` (`p99=17.338ms` vs `10ms`, `1.73×`, `1.57×` faster than PR #1), `#6` (`-j1 36,895/c`, `-j4 28,106/c`, `3.05×` scaling, `0e/0w`).
- **Wave 3 §3.3 stretch parallelism deferred**: shared Pass-0 `ItemTree`/scope cache across batch workers (`driver.mojo:1701`) and intra-file parallel Pass-2/lifetimes (`check_body.mojo`).

### Wave 2/3 Plan Notes & Pre-Existing Compiler Gaps
- **Intentional / plan notes**: `ConstraintAttr` conditional `message` (`gap_remediation_plan.md:166`); `lex_source` `\`+EOL (`lexer.mojo:1840,2003`); `INFERRED`-by-keyword vs Mojo 1.3.0 oracle mismatch (`gap_remediation_plan.md:204`); `QueryDb.evict_lru` O(N³) bypassed via O(1) bounded reset; `ResolverContext`/`VfsStore` non-`Movable`/non-`Copyable`; `CONDA_PREFIX` `.moimg` hash (`77b8d986b601650b` vs `945d13b8bef23421`); `tier1_f18` `AnyLine±1` harness artifact (`Msg+Line±1` is `14/14`); `sig/builder.mojo:3881`; `Thread.spawn_opt` `attr=NULL` OS default stack; `GreenArena.fork_overlay` delta-copy compaction cap; `check_deprecated=False` CLI default (`driver.mojo:236`, matching `main`; explains pre-existing `warning_policy.mojo` `check_diag_mismatch=1`); `/tmp/mo_v4_test_cli_*` unit-test dirs left on disk by `test_cli_v4`.
- **Pre-existing `argv()` annotation conversion**: `var s: Span[StaticString, ImmStaticOrigin] = argv()` still hits `E_IMPLICIT_CONVERT` because `lower.mojo` preserves the raw 5-arg MLIR `Span` representation (`Span[False, ImmStaticOrigin, StringSpan[ImmStaticOrigin], Origin[False, ImmStaticOrigin], 0]`, matching raw 5-arg `Pointer`, pre-existing from `4d38903`).
- **Pre-existing compiler gaps discovered during Wave 3 R5–R10 adversarial testing** *(not claimed fixed)*: reverted imported `from m import take_mut; take_mut(literal)` (`0` errs; R7 reverted per binding decision); `imm.mutate()` / `List` field subscript; `WrapParam[Self.O]` (`S1e`); standalone `ModSelfT = ModSelfT` (`S3b`) & cyclic fn-alias `indet_val`; `LocalMut` reassignment `E_IMPLICIT_CONVERT`; `raw_bs_ora` `r"a\\"`; `__accesses` `"mutx"` spacing; `sl_dir` slice subscript; `ret_imm` return-ref alias; `UnsafePointer` removal in Mojo 1.3.0; `ms_imm` without write; `um_use` non-const conditional origin cycle; backtick-quoted aliases (`bt_xfile`/`bt_same`); `nest3_chain_mid_shadow_*` dynamic alias scoping; `-=`/`*=`/`/=`/`:=` in `_has_stray_top_level_assign`; `ctor_chain_clean` beyond `13231/13884`; `decl_ty_chain` superlinear scaling; residual linear `~12–13ms/level` tuple-diamond floor outside `_ACF_TUPLE`; `src_mi[0]` / `info_p_im_imm_inner` (`R9-REV2-04`) / `w.s_imm.unsafe_ptr()` / `tup_dyn` FNs; `origin_emit.mojo:1170/1380` & `check_body.mojo` `L18497/19147`, `L19661`/`L20253`/`L17769` notes; parenthesized-callee `E_IMPLICIT_CONVERT` with dest annotation (`(helper)(1)`); two-`Span` / `def inner() {imm p_m}:` closure `E_EXCLUSIVITY_CONFLICT` (`origin_emit.mojo:727-760`); ternary `_EF_IF_ELSE` (`check_body.mojo:23010-23022`, previously exposed by `mojo format` on `server.mojo:2704`); `walrus`/same-scope redef/ptr-incompat diffs; `bin/mo-check` miss on `String + IntLiteral` (`s + 123` accepted with `0e` while Mojo 1.3.0 rejects).

### Wave 4 LSP Non-Blocking Notes (R1–R5)
- **Completion / block-scan limits**:
  - `steps < 128` cap in `_match_multiline_fn_header_closing_line` (`completion.mojo`) counts skipped multiline-string and comment lines (`ml_hdr_127/128/135` & `ml_hdr_130_comments` corrupt matching-name sibling on rename).
  - Missing `paren_depth` tracking in `scan_block_locals` and `extract_enclosing_block_slice` (col-0 closing `)` or continuation lines at `indent <= line_ind` not starting with a string prefix break out early, even with no multiline string).
  - Missing post-colon `_advance_line_triple_state` in `scan_block_locals` (one-line `def helper() -> String: return """a\nb"""` leaves `n_tq = 0`).
  - `scan_block_locals` outer-loop skips the entire closing line of `"""a\nb"""; var outer_after = 1` (misses `outer_after`).
  - `scan_block_locals` string-blind paren scan / `def\t`; `nested_one_line_body_opens_trip` (`def helper(): var s = """a\nb"""`) hits `E_UNKNOWN_DECL: s` while Mojo 1.3.0 accepts.
- **Scope / highlight / hover / diagnostics**:
  - `hooks.local_types` leaks nested-fn `var` bindings into enclosing `outer()` (`leaked_fn` and `leaked_box.` member access are cleanly isolated after R5).
  - Top-level `documentHighlight` highlights `var myfn = 1` in sibling `def other()`; shadowed nested `def` `documentHighlight` matches across both inner & outer scopes (`references`/`rename` exact); `outer_param_a_fixed_sib` reports `kind=2` (read) instead of `kind=3` (write) on parameter decl.
  - `compute_document_highlight` backtick keywords; `DOC_SHADOW` & `DBL_NEST outer x hl`; `P1a/P1b` top-level hl/rename vs method params; `P8` workspace module-member completion (`import mod_a; mod_a.`).
  - CST `@deprecated(..., use=...)` omits `(use ...)`; BaseImage `StringSpan.__len__`/`String.__getitem__` `@unavailable`.
  - `publishDiagnostics` omits `"code"` (`include_code: Bool = False` at `protocol.mojo:2516`) while pull `textDocument/diagnostic` includes `"code"`.
- **Lifecycle / notebook / runtime / CLI**:
  - Cold-open `$/cancelRequest` + *unannounced* on-disk dependency mutation (without `workspace/didChangeWatchedFiles` or overlay `didChange`) leaves `imports_warm=False` until a settled reopen/save/watch notification (pre-existing Wave 3; `0/20` with `didChangeWatchedFiles`, `0/15` with overlay `didChange`).
  - Synthetic `mo-notebook://` virtual URI `publishDiagnostics` emitted when 0 Mojo cells remain / on `didClose`; `notebookDocument/didClose` ordering window; `semanticTokens/full` on notebook cells omits `resultId`.
  - `run_stdio` `exit` drains active request without cancelling; `stale old_cu` pop owner check note (`server.mojo`); `server.mojo` trivia-only check inside multiline triple-quote; latent `last_other_diags` eviction gap; `scheduler.mojo:queue` unlocked (inert while `scheduler.start()` skipped); `Thread.spawn_opt` passes `attr=NULL` (OS default stack); `explicit_include_roots` unused; `resolve/resolver.mojo:list_module_files` walks `third_party/` before `max_workspace_files`; Layer 2 `VfsStore` remains `String`-based (`FrozenArc[String]` covers Layer 15).
  - `textDocument/formatting` unimplemented; `r"a\"` before `\n` lexer-mirror note; `_last_line_utf16_len` truncated UTF-8 note; `bin/mo-lsp --help` indents `--disable-prebuilt-packages` by 1 space instead of 2.
  - Cold full semantic check of `check_body.mojo` (`37,333` LOC, `-I src -I third_party/perno`) takes `~90.2s` (mitigated interactively by `89.56ms` Phase-A `visPub`, `76.97ms` body edit, `91.24ms` syntax-error recovery, `~26.7ms` live cancel).

### External Oracle Skew
- `27` `Origin.subtree`/cascade errors + `2` HEAD-only `runnable_parse_ok` cases in `test_lifetimes_suite.py`; `Mojo/test/test-packages/` absent from sparse checkout; `CheckLifetimes` phase-skew on 3 `runnable_parse_ok` files (`slice_literal.mojo:21`, `generic_calls.mojo:30`, `type_refinement_ir.mojo:300`).
