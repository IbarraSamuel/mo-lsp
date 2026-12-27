# `mo-lsp` v4: S0 Spikes, S1 Oracle Baseline & S2 Foundations

> **Historical Milestone Snapshot (S0–S2, 2026-12-23):** Point-in-time baseline captured before legacy v3 (`src/mo_check/`) was removed and v4 was promoted to `bin/mo-check` and `bin/mo-lsp`. The `task-163` corpus rows below were superseded in S6/S7 (`max` and `kernels` both reached 0 errors). See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Branch**: `v4` (from `main` `b929c71`)
- **Toolchain**: `Mojo 1.3.0 (421b1046)` via `pixi 0.87.0` on Linux `6.18.65 x86_64` (4 vCPUs, 15 GiB RAM)
- **Runtime**: `third_party/perno` `v1.3.2` (`be7a4b2d`), precompiled `--Werror` (`4.7 MiB` `perno.mojoc`)
- **Upstream Spec**: `modular/modular` tag `mojo/v1.3.0` (`10bc34d0`)

---

## S0 Spikes

| Spike | Build (`--Werror`) | Key Results | Status |
|---|---|---|---|
| `spikes/s0_perno_runtime/` | `-O2` (32.35s, 920K) & `-O3` (31.21s, 904K) | Native `IO_URING`; `FrozenArc` clone+read **19.52 ns/op** (`-O3`); 16-shard `SpinLock` interner **2.55 Mops/s**; fiber-parked `OneshotReceiver` query dedup **2.29 us/pair** (4 fibers → 1 compute, 0 OS threads blocked); 50-seed `SimProactor` debounce coalescing **200/200 conserved**, `zero_leaks=True`, `open_fds=0` | PASS |
| `spikes/s0_mmap_base/` | `-O2` (142K) & `-O3` (139K) | 8.00 MiB `MOJOCIR\0` image: warm open+validate **13.7 us** (p99 `51.8 us`, target ≤ 5 ms); cold `POSIX_FADV_DONTNEED` (`majflt`) **4.34 ms** (`-O3`); full 8 MiB checksum **1.38 ms** (`6.07 GB/s`); random reads **29–38 ns/op**; 12/12 negative rejection tests passed | PASS |
| `spikes/s0_incremental_reparse/` | `-O2` (228K) & `-O3` (223K) | **754/754 (100.0%)** stdlib lossless round-trip (212,486 lines, 7.21 MB) across `FULL`/`LAZY_DECL`/`TOP_SKIP`; `std/math/math.mojo` (7,556 lines): full **10.24 ms** vs incremental body edit **42.65 us** (**240×–269×** speedup), lazy incremental **14.96 us** (**685×–761×**) | PASS |

---

## S1 Oracles & Honest v3 Baseline (`bin/mo-check` at `b929c71`)

### Oracle Infrastructure (`tools/v4_oracles/`)
- `lit_importer.py` + `tests/v4/conformance/lit_manifest.json`: covers all **703** `Mojo/test/mojo-parser/*.mojo` lit tests (`367` runnable, `336` skipped w/ explicit reasons, `3,266` `expected-*` assertions, `0` bad regexes).
- `diff_runner.py`: full diagnostic NDJSON diff vs `mojo build --diagnostic-format json --emit llvm` with atomic `.cache/oracle_cache.json`.
- `mojodoc_golden.py` + `.cache/std_golden.json` (3.31 MB): **3,498** normalized stdlib entries (`50` pkgs, `203` modules, `157` structs, `47` traits, `2,449` fns, `468` aliases, `124` fields, `1,178` conformances, `85` trait parents), 100% self-compare & mutation-checked.
- `lsp_replayer.py`: replays LLVM-lit `Mojo/test/mojo-lsp-server/*.test` transcripts — **12/12 runnable pass** (`1` skipped `REQUIRES: disabled`) against upstream `mojo-lsp-server` (`didOpen->notify` p50 `1,217 ms`, `codeAction` p95 `1,431 ms`).

### v3 Baseline Measurements (`bin/mo-check`, 18M, cold build > 10 min on 4 cores)

| Metric | v3 `bin/mo-check` | v4 Target |
|---|---|---|
| `mojo-parser` lit suite (`367` runnable) | **139 / 367 (37.87%)** (`parse_ok_rejected=77`, `missing_expected_error=96`, `missing_expected_warning=14`, `message_mismatch=11`, `check_diag_mismatch=18`) | **≥ 95%** |
| Trivial `var x: Int = "hi"; print(x.nope)` | `precision=0.0`, `recall=0.0`, `exact_loc_msg_matches=0` (prints `'StringLiteral' value to 'SIMD'`, drops `x.nope` error) | Exact 2/2 match |
| Hello-world cold start | **207.6 ms** median (206.5–227.9 ms) | **≤ 50 ms** |
| `mostra` 10-file diff vs `mojo 1.3.0` | `oracle_ok=6`, `oracle_err=4`, `checker_ok=10`, `diag_fn=167`, `recall=0.0` | 0 FP, ≥ 95% recall |
| `max` (146 files, single-invoc w/ `-I`) | *not measured at S1 snapshot (`task-163` superseded; later 0 errors)* | **0 errors** |
| `kernels` (611 files, single-invoc w/ `-I`) | *not measured at S1 snapshot (`task-163` superseded; later 0 errors)* | **0 errors** |

---

## S2 Foundations (`src/mo_v4/`, `src/mo_check/` untouched)

All 4 layers precompile cleanly with `--Werror` (`14.1s` total cold layer precompile vs >10 min v3 cold build) and pass `python3 tools/v4_test.py --layers base,syntax,vfs,query_db` (**5/5 suites, 42/42 tests**):
- `mo_v4.base` (`2.88s`, `287 KB`): **11/11** passed (`ids`, `hash`, `sync`, `interner` 4T MT, `result`, `diag` JSON v1 & indeterminate suppression, `line_index` UTF-16, `persistent_map`, `arena`).
- `mo_v4.vfs` (`2.31s`, `179 KB`): **9/9** passed (overlay shadowing, content-hash dedup, durability transitions, 4T MT race-free reads/writes).
- `mo_v4.query_db` (`4.93s`, `253 KB`): **10/10** passed (early cutoff, `LOW` skips `HIGH` with 0 checks, diamond, cycle error & fixed-point, fuel exhaustion, `CancelToken`, fiber-parked `InFlightDedup` under `sim_run`, LRU eviction, `debug_reverify`, `disk_cache`).
- `mo_v4.syntax` (`4.02s`, `409 KB`): **9/9** CST + **3/3** ItemTree passed; **`test_cst_corpus.mojo` 1,764/1,764 files (100.0%, 48.7 MB, 1,298,483 lines)** across `stdlib` (754), `max` (264), `kernels` (611), and `src/mo_check` (135 — full-parses 362K LOC in **1.85s** single-threaded!) lossless across `FULL`/`LAZY_DECL`/`TOP_SKIP`; **1,500** randomized incremental edits across 60 files: **0 failures, 0 crashes, 0 hangs**.
