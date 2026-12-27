# `mo-lsp` v4: `-O3` Release Benchmarks (Opus §5 Budgets)

- **Date**: 2026-12-24
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Hardware**: Linux `x86_64`, **`nproc = 4`** vCPUs (Intel Xeon @ 2.30 GHz), 15 GiB RAM
- **Binaries**: built via `python3 tools/v4_build.py --all --release` (`-O3 --Werror`, exit 0, 0 warnings)
  - `bin/mo-check-v4`: **5.2M** (vs v3 `bin/mo-check`: **18M**, 3.5× smaller)
  - `bin/mo-lsp-v4`: **6.8M**
- **Harness**: [`bench/v4/run_benchmarks.py`](../../bench/v4/run_benchmarks.py) (`os.wait4` `ru_maxrss`, `/proc/<pid>/status` `VmRSS`/`VmHWM`)
- **Overall Result (Post-P4 Perf Follow-Up `-O3`, uncontended)**: **6 PASS, 2 MISS, 0 SKIP** (up from 1 PASS / 7 MISS pre-polish and 3 PASS / 5 MISS after Wave 8).
  - **Now passing**: `#1` cold start, `#3` body keystroke, `#4` transient syntax-error keystroke, `#5` interactive requests under load, `#7` long-session RSS, and `#8` kernels corpus (`6.52 s`, `172.60 MiB`, `0` errors on 4 cores).
  - **Single-threaded `#6` also clears ≥ 40K LOC/s/core**: **`-j 1` hits `40,492 LOC/s/core` (`8.95 s`, `117.6 MiB`)**; `-j default (4)` hits **`3.48 s` (`104,243 LOC/s`, `26,061 LOC/s/core`, `10c~1.39 s`)**, so the combined `-j 1` + `default` per-core check in `run_benchmarks.py` reports `MISS`.

> **Update (2026-12-27 — M7 Final `-O3` Delivery):** The sections immediately below preserve the historical `2026-12-24` Post-P4 (`a08f090`) baseline. See [Final M7 `-O3` Release Benchmarks (2026-12-27)](#final-m7--o3-release-benchmarks-2026-12-27) at the bottom of this file for the final `2afbc9a + M7 Fix 1` measurements (**6/6 guard budgets PASS** uncontended).

---

## Executive Summary Table — Pre-Polish → Wave 8 → Perf Follow-Up (`-O3`, `nproc=4`)

| # | Budget Metric | §5 Target | Pre-Polish `-O3` | Wave 8 `-O3` | Post-P4 `-O3` | Peak RSS (Post-P4) | Status |
|---:|---|---|---|---|---|---|---|
| 1 | Cold start to first diag (`hello.mojo`, warm `.moimg`, n=15) | **≤ 50 ms** | p50 18.31 ms | p50 18.20 ms | **p50 17.81 ms** (p95 18.70, p99 19.88, max 20.18; `hello_diag` p50 **18.00 ms**, 15/15) | 18.57 MiB | **PASS** |
| 2 | Open 10K-line file (`infer_stmt.mojo`, 13,504 LOC, n=5) | full **≤ 300 ms**, visible **≤ 100 ms** | p50 2,474.32 ms (`diags=[7,7,7]`) | `didOpen→pub` p50 2,248.23 ms (`diags=[0,0,0,0,0]`) | `didOpen→visPub` p50 **235.04 ms** (p99 263.41, max 263.56); `didOpen→full` p50 **642.17 ms** (p99 692.18, max 692.24); **`diags=[0,0,0,0,0]`**; `semTokens/range` p50 **14.85 ms**; pull unchanged **0.31 ms** | 77.48 MiB (max 78.28) | **MISS** (9.6× faster visPub, 3.5× faster full) |
| 3 | Body keystroke → diags (`infer_stmt.mojo`, n=24) | **p50 ≤ 15 ms, p99 ≤ 50 ms** | p50 724.51 ms / p99 1,608.84 ms | p50 46.58 ms / p99 65.26 ms | **p50 11.40 ms**, p95 12.29 ms, **p99 12.47 ms**, max 12.52 ms (`ws` 11.28, `stmt` 11.50, `barrier_rtt` 0.22 ms; **63.6× p50 / 129× p99 faster**) | 80.23 MiB | **PASS** |
| 4 | Transient syntax-error keystroke (`infer_stmt.mojo`, n=24) | **p50 ≤ 15 ms, p99 ≤ 50 ms** | p50 732.52 ms / p99 1,571.82 ms (`err_diags=[9,22,34,34,34]`) | p50 95.80 ms / p99 103.94 ms (`err_diags=[2,2,2,2,2]`) | **p50 11.19 ms**, p95 13.02 ms, **p99 17.04 ms**, max 18.21 ms (`intro` 11.25, `fix` 11.15, **`err_diags=[2,2,2,2,2]`**; **65.5× p50 / 92.3× p99 faster, 0 leak**) | — | **PASS** |
| 5 | Completion / hover / signatureHelp under concurrent `didChange` load (n=45) | **p99 ≤ 10 ms** | Load p50 611.39 ms / p99 1,705.07 ms (HOL stall) | Load p50 3.76 ms / p99 4.28 ms | Load **p50 2.08 ms**, p95 3.16 ms, **p99 3.27 ms**, max 3.32 ms, `errs=0` (**294× p50 / 522× p99 faster**; idle comp **0.18 ms**, hover **0.29 ms**, sigHelp **0.17 ms**) | — | **PASS** |
| 6 | Batch throughput (`src/mo_check`, 135 files, 362,226 LOC) | **≥ 40K LOC/s/core** (≤ 10s @ 10c) | `-j 1`: 98.95 s, 4,271 MiB, 1,772 err; `-j 4`: 16.48 s | `-j 1`: 36.46 s (9,935/core, 133.9 MiB); `-j 4`: 11.84 s (7,651/core, 253.0 MiB) | **`-j 1`**: **8.95 s**, **40,492 LOC/s/core** (`10c~0.90 s`), **117.6 MiB**, **0 err**. **`-j 4`**: **3.39 s**, **106,943 LOC/s** (26,736/core, `10c~1.35 s`), **2.64× scaling**, **0 err**. `default(4)`: **3.48 s**, 104,243 LOC/s (26,061/core, `10c~1.39 s`) | 117.6 (`-j 1`) / 245.8 (`-j 4`) MiB | **MISS** (`-j 1` **PASS**, `default(4)` per-core **MISS**) |
| 7 | Long edit session memory (220 sequential `didChange` edits, 3 files) | **flat steady-state RSS ±10%** | Edits 0–180 (600s timeout): +89.05% drift, `VmHWM=805.90 MiB` | Edits 20→220 (14.31 s): 134.27 → 140.20 MiB (+4.42% drift) | Edits 20→220 (35.52 s): **135.62 → 142.77 MiB** (**`+5.27%` drift**, `5.27%` spread, `+36.61 KiB/edit`) | **142.77 MiB** | **PASS** |
| 8 | Kernels corpus (611 files, 642,587 LOC, `nproc=4`) | **0 err, ≤ 250 MiB, ≤ 15 s parallel** | 0 err, 152.49 MiB, 53.71 s | 0 err, 177.80 MiB, 32.26 s | **0 err, 0 warn**, **172.60 MiB RSS**, **6.52 s** (**98,512 LOC/s**, 24,628/core; **4.95× faster** than Wave 8, **8.23× faster** than pre-polish) | **172.60 MiB** | **PASS** (`err:PASS rss:PASS time:PASS`) |

---

## Comparison vs S1 v3 Baseline & Upstream `mojo-lsp-server`

| Metric | v3 `bin/mo-check` | Upstream `mojo-lsp-server` | v4 `-O3` (Post-P4) | Speedup / Delta |
|---|---:|---:|---:|---|
| Binary size | 18M | — | **5.2M** (`mo-check-v4`) / **6.8M** (`mo-lsp-v4`) | **3.5× smaller** |
| Hello-world cold start (p50) | 207.6 ms | — | **17.81 ms** | **11.66× faster** than v3 |
| `infer_stmt.mojo` `didOpen → diags` (p50) | — | 2,535 ms | **235.04 ms (vis) / 642.17 ms (full)** (`0` diags) | **10.79× (vis) / 3.95× (full) faster** |
| `infer_stmt.mojo` body edit → diags (p50) | — | 2,588 ms | **11.40 ms** | **227.0× faster** than upstream |
| `completion` under load (p50 / p99) | — | 31–35 ms | **2.04 ms / 3.16 ms** (idle **0.18 ms**) | **15.2×–17.1× under load / 177×–200× idle** |
| `hover` under load (p50 / p99) | — | 1,954 ms spike | **2.10 ms / 3.28 ms** (idle **0.29 ms**) | **929× under load / 6,761× idle** |
| `kernels` (611 files) | ≤ 1,553 err (>10m) | — | **0 errors, 0 warnings** (`6.52 s`, `172.6 MiB`) | **>92× faster**, 0 errors |
| `src/mo_check` self-host (362K LOC) | 151 s (1 core) | — | **8.95 s (`-j 1`) / 3.39 s (`-j 4`)**, **0 errors** | **16.9× (1c) / 44.6× (4c) faster** |

---

## What Moved the Needle (Waves P1–P4)

1. **Wave P1 — Core incremental syntax, VFS epoch, `SigMemoCache`, and `FileSemaTables`**:
   - `syntax/parser.mojo`: O(block) incremental reparse for `FLAG_UNCLOSED_DELIM | FLAG_COL0_RECOVERY` inside indented `DECL_FUNC` blocks (and fixed non-block diagnostic drops on normal splices).
   - `vfs/fs.mojo`, `resolve/resolver.mojo`, `sig/builder.mojo`: `VfsStore.change_epoch`, O(1) `_sync_all_tracked_files`, zero-alloc dot-free `_split_segments`, revision-validated fast warm-hit sets, `ref` borrows in `sig/builder.mojo`, and exported `SigMemoCache`.
   - `sema_expr/check_body.mojo`: `FileSemaTables`, `prepare_file_sema_tables`, `check_file_bodies_with_tables(..., min_byte, max_byte, only_child_indices)`, non-owning pointers (`_pin_alive`), shared `StringInterner`, and `SigMemoCache` wiring across all `decl_signature`/`struct_layout` call sites.
2. **Wave P2 — Driver work-stealing & LSP 2-phase incrementalization**:
   - `engine/driver.mojo`: fixed `compute_pool_config(num_threads=eff_threads)`, replaced static buckets with LPT + path-contiguous chunk-4 `Atomic[Int64]` work-stealing, wired persistent `SigMemoCache` and `FileSemaTables`, and preserved Pass-1 resolver diagnostics per `FileId` (`_pass1_resolve_diags`). (Intra-file parallel Pass 2 was prototyped and reverted after regressing 1.55–1.62× and 2.8× RSS from 4× import loading.)
   - `lsp/server.mojo`: removed `_StubRemap`/`_build_stubbed_source`, cached `FileSemaTables` on `_FileDiagSession`, added in-place `ItemTree` handle and `FileLineIndex` patching, eliminated 29 `.copy()` calls, and added visible-range-first 2-phase `didOpen` for files > 2,000 LOC. (Wave P2 brought `#3` and `#4` to PASS: `12.80/14.44 ms` and `12.38/13.59 ms`.)
3. **Wave P4 — Syscall elimination, zero-copy resolve lookups, and relative-path isolation fix**:
   - `strace -c -f` identified **425,736 syscalls** on a single kernels file (`nn/kv_cache_ragged.mojo`: 343,775 `readlink`, 75,511 `stat`, 1,956 `getdents64`) and **66,134** on `infer_stmt.mojo` (50,087 `readlink`, 13,757 `stat`, 564 `getdents64`).
   - `vfs/fs.mojo` + `resolve/module_loader.mojo`: added `dir_realpath_cache`, `path_norm_cache`, `overlay_indices`, 1-syscall `_posix_readlink_is_symlink`, `VfsStore.stat_kind`, and direct candidate probing (no `list_dir` scans in `resolve_child_in_dir` or `collect_namespace_portions`).
     - **`infer_stmt.mojo` syscalls**: `66,134` → **`2,692` (24.6× fewer)**; `readlink` `50,087` → **`272`**, `getdents64` `564` → **`4`**.
     - **`nn/kv_cache_ragged.mojo` syscalls**: `425,736` → **`10,045` (42.4× fewer)**; `readlink` `343,775` → **`1,268`**, `getdents64` `1,956` → **`36`**.
   - `resolve/{resolver,__init__}.mojo` + `sema_expr/check_body.mojo`: exported zero-copy `resolve_export_in_module`, `lookup_in_module_scope`, and `lookup_module_wildcard_exports` (removing `ModuleScope` deep copies identified by `gdb` sampling at 27.3%+ inclusive CPU), replaced all 8 single-symbol `module_scope` calls in `check_body.mojo`, added `owner_type_decl_cache`, and removed hot copies in `_check_attr_on_type`. (`conformance.mojo:2672,2802` were kept unchanged because both pass full `ModuleScope`s to helper routines.)
   - `engine/driver.mojo`: fixed `_has_sibling_import_conflict` to compare canonicalized `fdir` (instead of unnormalized `file_path`) against `resolved_roots`, eliminating spurious `iso_ctx` fallback on relative paths (relative `src/mo_check` dropped from `12.36 s` / `sys=7.12 s` to **`3.59 s` / `sys=0.24 s`**).

### Intermediate Progression (`-O3`, `nproc=4`)

| Checkpoint | #1 Cold | #2 Open (`vis` / `full`) | #3 Body (p50/p99) | #4 Err (p50/p99) | #5 Load (p50/p99) | #6 `-j 1` / `-j 4` | #7 RSS Drift | #8 Kernels | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Pre-Polish | 18.31 ms | 2,474 ms | 724.5 / 1,608.8 ms | 732.5 / 1,571.8 ms | 611.4 / 1,705.1 ms | 98.95 s / 16.48 s | +89.05% (timeout) | 53.71 s | 1 PASS / 7 MISS |
| Wave 8 | 18.20 ms | 2,248 ms | 46.58 / 65.26 ms | 95.80 / 103.94 ms | 3.76 / 4.28 ms | 36.46 s / 11.84 s | +4.42% | 32.26 s | 3 PASS / 5 MISS |
| Post-P2 | 17.92 ms | 603.0 / 1,269.2 ms | 12.80 / 14.44 ms | 12.38 / 13.59 ms | 2.58 / 3.90 ms | 15.90 s / 6.52 s | +5.82% | 20.45 s | 5 PASS / 3 MISS |
| **Post-P4** | **17.81 ms** | **235.0 / 642.2 ms** | **11.40 / 12.47 ms** | **11.19 / 17.04 ms** | **2.08 / 3.27 ms** | **8.95 s / 3.39 s** | **+5.27%** | **6.52 s** | **6 PASS / 2 MISS** |

---

## Detailed Post-P4 Measurements

### #1 Cold start (`hello.mojo`) — **PASS**
- `hello.mojo` (n=15): `p50=17.809 ms`, `p95=18.696 ms`, `p99=19.882 ms`, `max=20.178 ms`, `rss_p50=18.570 MiB`.
- `hello_diag.mojo` (n=15, `diags_ok=15/15`): `p50=18.004 ms`, `p95=20.563 ms`, `p99=20.700 ms`, `max=20.735 ms`, `rss_p50=17.785 MiB`.

### #2 Open 10K-line file (`infer_stmt.mojo`, 13,504 LOC, n=5) — **MISS**
- `init_ms`: `p50=19.798 ms` (`max=33.247 ms`).
- `didOpen → visPub` (Phase A, target ≤ 100 ms): `p50=235.036 ms`, `p95=262.805 ms`, `p99=263.406 ms`, `max=263.556 ms`, `vis_diags=[0,0,0,0,0]`.
- `didOpen → full` (Phase B barrier, target ≤ 300 ms): `p50=642.171 ms`, `p95=691.914 ms`, `p99=692.175 ms`, `max=692.240 ms`, `full_diags=[0,0,0,0,0]`, `pubs=[1,1,1,1,1]`.
- `semTokens/range`: `p50=14.850 ms`; `semTokens/full`: `p50=43.499 ms`; `pull_diag_first`: `p50=407.073 ms`; `pull_diag_unchanged`: `p50=0.305 ms`.
- `peak_rss_mib`: `p50=77.477 MiB` (`max=78.281 MiB`).

### #5 Interactive requests under load (n=45) — **PASS**
| Method | Load p50 | Load p99 | Load max | Idle p50 | Idle p99 | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `completion` | 2.043 ms | 3.161 ms | 3.190 ms | 0.175 ms | 3.948 ms | 0 |
| `hover` | 2.104 ms | 3.278 ms | 3.322 ms | 0.289 ms | 1.812 ms | 0 |
| `signatureHelp` | 2.079 ms | 3.169 ms | 3.193 ms | 0.171 ms | 0.317 ms | 0 |

### #6 Batch throughput (`src/mo_check`, 135 files, 362,226 LOC, reps=3) — **MISS**
| Config | Median | Runs | LOC/s (total) | LOC/s/core | 10c Linear Est. | Peak RSS | Errors / Warnings |
|---|---:|---|---:|---:|---:|---:|---:|
| `-j 1` | **8.946 s** | `8.85 / 9.31 / 8.95 s` | 40,492 | **40,492** (`PASS`) | 0.90 s | 117.57 MiB | 0 / 0 |
| `-j 4` | **3.387 s** | `2.72 / 3.72 / 3.39 s` | 106,943 | 26,736 | 1.36 s | 245.77 MiB | 0 / 0 |
| `default (4)` | **3.475 s** | `3.47 / 2.83 / 3.72 s` | 104,243 | 26,061 (`MISS`) | 1.39 s | 245.00 MiB | 0 / 0 |

- Scaling `4c/1c`: **2.64×** (note: `-j 4` runs include 4× cold per-worker transitive import parsing & `ResolverContext` duplication; `2.72 s` fastest rep is `133,127 LOC/s` / `33,282 LOC/s/core`).

### #7 Memory trace (`infer_stmt.mojo`, `check_body.mojo`, `server.mojo`, 220 edits, `35.52 s`) — **PASS**
| Edit | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VmRSS` (MiB) | 125.42 | 135.62 | 136.91 | 139.28 | 139.71 | 140.17 | 140.60 | 140.60 | 142.53 | 142.66 | 142.69 | 142.77 |

---

## Verification & Zero-Regression Gates (Post-P4 `-O3`)
- **Unified CI (`tools/v4_ci.py --skip-build --release`)**: **11 PASS, 0 FAIL, 1 SKIP (`401.69 s`)**
  - `lint_v4`: `pass=7 warn=2 hard_fail=0`
  - `unit_tests`: **27/27 passed**
  - `mojodoc_golden`: `matched=814/3498 missing=0`
  - `corpora` (**`8.56 s`**, down from `21.77 s`): `stdlib:0e/0w max:0e/0w kernels:0e/0w motoml:0e/0w mnist:0e/0w mostra:18e(info)`
  - `selfhost_mo_v4` (**`1.33 s`**, down from `5.32 s`): `0e/0w`
  - `selfhost_mo_check` (**`3.49 s`**, down from `10.72 s`): `0e/0w`
  - `lifetimes_suite`: `neg_files=25/47 life_line_sev=0.289 pos_fp=0 crashes=0`
  - `lit_suite`: **`200/367 (54.50%)`** `crashes=0 invalid_json=0`
  - `lsp_replayer`: **`12/12 PASS`**, `fail=0 skip=1`
  - `fuzz_inc_batch` (**`8.32 s`**, down from `13.37 s`): `mismatches=0 (inc_drift=0, lsp_vs_batch=0) crashes=0`
  - `fuzz_grammar`: `inputs_fuzzed=40 crashes=0 timeouts=0 json_errors=0`
- **Extended inc/batch fuzz (`run_inc_batch_fuzz.py --steps 50 --skip-unit`)**: `commits_replayed=25 opens=24 edits_replayed=50 mismatches=0 crashes=0 timeouts=0 wall=20.86 s` (down from `39.48 s`).

---

## Remaining Headroom (Honest Accounting for `#2` and `#6`)
- **`#2` (`didOpen→visPub 235 ms` vs `≤ 100 ms`, `didOpen→full 642 ms` vs `≤ 300 ms`)**: Phase A (`235 ms`) is dominated by cold transitive parsing/loading of `mo_check` imports on disk on a fresh server (`50 ms` `parse_source` + cold import graph; warm `prepare_file_tables + L0..120` is `~10 ms`), and Phase B (`642 ms`) is single-core `check_body.mojo` across 13,504 LOC. Closing both gaps further requires either persistent on-disk module/AST caching (`.moimg`-style workspace cache) or lazy Pass-1 import resolution + further `check_body.mojo` inner-loop tightening (and shared read-only `FileSemaTables` if parallelizing Pass 2 across cores).
- **`#6` (`-j 1` `40,492 LOC/s/core` PASS, `default(4)` `26,061 LOC/s/core` MISS, `2.64×` scaling)**: Per-worker `ResolverContext` isolation duplicates transitive import parsing/module scopes across 4 threads (also raising `-j 4` RSS from `117.6 MiB` to `245.8 MiB`), keeping parallel per-core efficiency at `66%` (`2.64× / 4`). Sharing an immutable parsed/resolved module cache across workers would lift `default(4)` toward the `-j 1` per-core rate (`> 40K LOC/s/core`) while cutting parallel RSS below `180 MiB`.

---

## Final M7 `-O3` Release Benchmarks (2026-12-27)

- **Date (UTC)**: `2026-12-27T00:41:08Z` (final uncontended run `/tmp/m7_fix1_bench.json`); pre-fix contended run `2026-12-27T00:02:33Z` (`/tmp/m7_bench.json`)
- **Commit / State**: `2afbc9a` + M7 Fix 1 (`src/mo_v4/lsp/{completion,semantic_features,syntax_features,server}.mojo`; pending M7 commit)
- **Toolchain & Hardware**: `Mojo 1.3.0 (421b1046)`, Linux `x86_64`, `nproc = 4`
- **Binaries (`-O3 --Werror`, serialized via `tools/v4_build.py --release`, 0 warnings)**:
  - `bin/mo-check-v4`: **`10,353,896` B** (`10.35 MB` / `9.87 MiB`), sha256 `b1335b44b5f6c6cb04c1662901fe78e42458a123122a7e21295fef46cb0de17d` *(unchanged by M7 Fix 1; grew from Post-P4 `5.2M` across M1–M6c)*
  - `bin/mo-lsp-v4`: **`12,422,648` B** (`12.42 MB` / `11.85 MiB`), sha256 `25affe140a1daa60c053cfb3ed9834f989403c7527995801af366dfdd048001d` *(pre-Fix-1 M7 build was `12,378,208` B; grew from Post-P4 `6.8M` across M1–M6c)*
- **Contention Context**:
  - The initial M7 pre-fix benchmark (`2afbc9a`, `/tmp/m7_bench.json`) ran while an orphaned external process (PID `2817199`, `python3 -`, `91.7%` CPU) occupied ~1 of 4 vCPUs (`loadavg 2.70`) **and** hit a real M6b regression on cross-file `cursor.` completion after `didChange`, failing guard budget `#5` (`p99 = 21.767 ms`).
  - After PID `2817199` was terminated externally and **M7 Fix 1** landed (bounded `CompletionCache` cross-file imported-member cache, zero-copy borrowed `LspSemanticSnapshot`, cached `extra_locals`, and VFS `close_overlay`/`reload_from_disk` fixes), the final benchmark ran completely alone (`PRE_LOAD: 0.91 1.56 1.80`, `POST_LOAD: 1.88 1.68 1.80`).
- **Overall Result (Final M7 `-O3`, uncontended)**: **`6 PASS, 2 MISS, 0 SKIP` — ALL 6 guard budgets (`#1, #3, #4, #5, #7, #8`) `PASS`**.
- **Correctness Summary**: See [`correctness_delivery.md`](./correctness_delivery.md) for the full M1–M7 before/after table, milestone commit log, and remaining skew notes.

### Opus §5 Comparison: Post-P4 (`a08f090`) → M7 Pre-Fix Contended (`2afbc9a`) → M7 Final Uncontended (`2afbc9a + M7 Fix 1`)

| # | Budget Metric | §5 Target / Guard | Post-P4 `-O3` (`a08f090`) | M7 Pre-Fix `-O3` (`2afbc9a`, contended) | M7 Final `-O3` (`+ Fix 1`, uncontended) | Final Status |
|---:|---|---|---|---|---|---|
| **1** | Cold start (`hello.mojo` / `hello_diag.mojo`, n=15) | **Guard:** `p50 ≤ 50 ms` | `17.81 ms` / `18.00 ms` (`15/15`, `18.57 MiB`) | `29.132 ms` / `28.912 ms` (`15/15`, `22.965 MiB`) | **`29.237 ms` / `29.179 ms`** (`p95=33.913`, `p99=34.029`, `max=34.058`, `15/15`, `rss_p50=22.957 MiB`) | **PASS** |
| 2 | Open 10K-line (`infer_stmt.mojo`, 13,504 LOC, n=5) | Non-guard: `vis ≤ 100 ms, full ≤ 300 ms` | `vis=235.04 ms`, `full=642.17 ms` (`77.48 MiB`) | `vis=427.579 ms`, `full=1,180.568 ms` (`90.223 MiB`) | `vis=405.333 ms` (`p99=450.786`), `full=979.346 ms` (`p99=1,084.885`), `diags=0`, `semTok/r=14.672 ms`, `semTok/f=43.280 ms`, `pull=562.392 ms`, `unch=0.320 ms`, `rss_p50=90.473 MiB` | `MISS` (non-guard) |
| **3** | Body keystroke (`infer_stmt.mojo`, n=24) | **Guard:** `p50 ≤ 15 ms, p99 ≤ 50 ms` | `p50=11.40 ms / p99=12.47 ms` (`80.23 MiB`) | `p50=13.206 ms / p99=16.578 ms` (`92.65 MiB`) | **`p50=13.358 ms / p99=14.655 ms`** (`p95=14.260`, `max=14.763`, `ws=13.252`, `stmt=13.358`, `rtt=0.184`, `pub=24`, `peak_rss=90.20 MiB`) | **PASS** |
| **4** | Transient syntax-error keystroke (`infer_stmt.mojo`, n=24) | **Guard:** `p50 ≤ 15 ms, p99 ≤ 50 ms` | `p50=11.19 ms / p99=17.04 ms` (`err=[2,2,2,2,2]`) | `p50=12.695 ms / p99=14.779 ms` (`err=[2,2,2,2,2]`) | **`p50=14.099 ms / p99=17.947 ms`** (`p95=15.408`, `max=18.688`, `intro=13.937`, `fix=14.222`, `pub=24/24`, `err=[2,2,2,2,2]`) | **PASS** |
| **5** | Completion / hover / sigHelp under load (n=45) | **Guard:** `p99 ≤ 10.0 ms, errs=0` | `p50=2.08 ms / p99=3.27 ms` (`errs=0`) | `p50=11.322 ms / p99=21.767 ms` (`max=21.934`, `errs=0`) **[MISS]** | **`p50=2.664 ms / p95=6.416 ms / p99=7.003 ms`** (`max=7.003`, `mean=3.049`, `errs=0`) | **PASS** |
| 6 | Batch throughput (`src/mo_check`, 135 files, 362,226 LOC, reps=3) | Non-guard: `≥ 40K LOC/s/core` | `-j1: 8.946 s (40,492/c)`, `-j4: 3.387 s`, `def: 3.475 s (26,061/c)` | `-j1: 17.259 s (20,988/c)`, `-j4: 6.170 s`, `def: 5.202 s (17,407/c)` | `-j1: 16.792 s (21,571/c, 10c~1.679 s, 140.88 MiB)`, `-j4: 6.009 s (60,282/s, 15,071/c, 294.40 MiB)`, `def(4): 6.078 s (59,595/s, 14,899/c, 293.18 MiB)`, `2.79×` scaling, `0e/0w` | `MISS` (non-guard) |
| **7** | Long edit session memory (220 edits, 3 files) | **Guard:** `abs(drift) ≤ 10%, spread ≤ 10%` | `135.62→142.77 MiB (+5.27%, spread=5.27%)` | `215.55→217.21 MiB (+0.77%, spread=0.77%)` | **`218.22→219.33 MiB`** (`drift=+0.51%`, `spread=0.51%`, `slope=+5.68 KiB/edit`, `wall=64.825 s`, `wait4_peak=239.45 MiB`) | **PASS** |
| **8** | Kernels corpus (611 files, 642,587 LOC, `nproc=4`) | **Guard:** `0e, ≤ 250 MiB, ≤ 15 s` | `6.52 s`, `172.60 MiB`, `0e/0w` | `11.084 s`, `221.40 MiB`, `0e/0w` | **`9.464 s`**, **`223.96 MiB`**, **`0e/0w`**, `67,897 LOC/s` (`16,974/core`) | **PASS** |

### Final M7 `#5` Per-Method Breakdown (`/tmp/m7_fix1_bench.json`)

| Method | Load min | Load p50 | Load p95 | Load p99 | Load max | Load mean | Idle p50 | Idle p99 | Idle max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `completion` | 2.343 ms | 2.680 ms | 4.874 ms | **6.565 ms** | 6.988 ms | 3.179 ms | 0.582 ms | 161.877 ms* | 168.595 ms* |
| `hover` | 2.025 ms | 2.632 ms | 4.993 ms | **6.601 ms** | 7.003 ms | 3.046 ms | 0.366 ms | 0.475 ms | 0.478 ms |
| `signatureHelp` | 2.037 ms | 2.622 ms | 4.595 ms | **6.520 ms** | 7.002 ms | 2.922 ms | 0.290 ms | 0.339 ms | 0.341 ms |

*\*Cold first cross-file `cursor.` completion in a fresh LSP session runs `module_scope(infer_stmt)` once on the main thread (`168.595 ms` max / `161.877 ms` p99 across `n=5`), after which warm idle `completion` drops to `0.522–0.582 ms` and load `completion` hits `p50=2.680 ms / p99=6.565 ms` (down from `12.008 / 21.288 ms` pre-Fix-1). Eager full-workspace indexing in `didOpen` was intentionally avoided so `#2` is not penalized.*

### Final M7 `#7` Memory Trace (`220` edits, `64.825 s`, `wait4_peak=239.45 MiB`)

| Edit | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VmRSS` (MiB) | 216.06 | 218.22 | 218.54 | 218.75 | 218.76 | 218.81 | 218.88 | 218.88 | 219.05 | 219.27 | 219.30 | 219.33 |

### Honest Assessment of Non-Guard `#2` and `#6` Deltas vs Post-P4
- **`#2` (`vis=405.333 ms`, `full=979.346 ms` vs Post-P4 `235.04 / 642.17 ms`)**: Non-guard `MISS`. Reflects substantially expanded semantic checking added across M1–M6c (linear/origin/exclusivity/match/decorators/closures/`where`/body deferral/`interp`/LSP semantic snapshots) plus larger binaries (`10.35M/12.42M` vs `5.2M/6.8M`), while still returning `0` diagnostics and fast incremental pulls (`unch=0.320 ms`, `semTok/r=14.672 ms`).
- **`#6` (`-j 1: 16.792 s / 21,571 LOC/s/core`, `-j 4: 6.009 s / 60,282 LOC/s`, `default(4): 6.078 s / 14,899 LOC/s/core` vs Post-P4 `-j 1: 8.946 s / 40,492 LOC/s/core`)**: Non-guard `MISS`. Because `bin/mo-check-v4` was untouched by M7 Fix 1 and the uncontended `-j 1` run (`16.792 s`, reps `16.7922 / 17.649 / 16.4514 s`) closely matched the contended `-j 1` run (`17.259 s`), this delta reflects genuine frontend feature and binary growth (`5.2M/6.8M` → `10.35M/12.42M` decimal MB) across M1–M6c rather than just host contention. Parallel scaling improved slightly (`2.64×` → `2.79×`), and `#8` `kernels` remains comfortably inside all 3 guard limits (`9.464 s ≤ 15 s`, `223.96 MiB ≤ 250 MiB`, `0e/0w`).
- **Note on `bench/v4/run_benchmarks.py` metadata**: `check_opt`/`lsp_opt` report `"unknown"` in JSON metadata because the harness does not inspect custom build flags from the binary; both binaries were built with `-O3 --Werror` via `tools/v4_build.py --release`.
