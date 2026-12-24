# `mo-lsp` v4: `-O3` Release Benchmarks (Opus §5 Budgets)

- **Date**: 2026-12-24
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Hardware**: Linux `x86_64`, **`nproc = 4`** vCPUs, 15 GiB RAM
- **Binaries**: built via `python3 tools/v4_build.py --all --release` (`-O3 --Werror`, exit 0)
  - `bin/mo-check-v4`: **~5.1M** (vs v3 `bin/mo-check`: **18M**, 3.5× smaller)
  - `bin/mo-lsp-v4`: **~6.4M**
- **Harness**: [`bench/v4/run_benchmarks.py`](../../bench/v4/run_benchmarks.py) (`os.wait4` `ru_maxrss`, `/proc/<pid>/status` `VmRSS`/`VmHWM`)
- **Overall Result (Post-Polish `-O3`, uncontended)**: **3 PASS, 5 MISS** (down from 1 PASS / 7 MISS pre-polish; **10c linear estimates pass #6 and #8**).

---

## Executive Summary Table — Before vs After Wave 8 Perf Polish (`-O3`, `nproc=4`)

| # | Budget Metric | §5 Target | Pre-Polish `-O3` | Post-Polish `-O3` | Peak RSS (Post) | Status |
|---:|---|---|---|---|---|---|
| 1 | Cold start to first diag (`hello.mojo`, warm `.moimg`, n=15) | **≤ 50 ms** | p50 **18.305 ms** | p50 **18.203 ms** (p95 27.64, p99 37.43, max 39.88; `hello_diag` p50 18.30 ms, 15/15) | 19.00 MiB | **PASS** |
| 2 | Open 10K-line file (`infer_stmt.mojo`, 13,504 LOC, n=3) | full **≤ 300 ms**, visible **≤ 100 ms** | p50 2,474.32 ms (`diags=[7,7,7]`) | `didOpen→pub` p50 **2,248.23 ms** (p95 2,340.08, max 2,361.43; **`diags=[0,0,0,0,0]`**); `semTokens/range` p50 **14.98 ms**; pull diag first **0.46 ms**, unchanged **0.40 ms** | 79.29 MiB (max 80.17) | **MISS** (no partial visible-range diag split; bounded by cold `check_body` on 13.5K LOC) |
| 3 | Body keystroke → diags (`infer_stmt.mojo`, n=24) | **p50 ≤ 15 ms, p99 ≤ 50 ms** | p50 724.51 ms / p99 1,608.84 ms | p50 **46.58 ms**, p95 57.73 ms, p99 **65.26 ms**, max 67.21 ms (`ws` 46.58, `stmt` 46.77, `barrier_rtt` 0.14 ms; **15.6× p50 / 24.7× p99 faster**) | — | **MISS** |
| 4 | Transient syntax-error keystroke (`infer_stmt.mojo`, n=24) | **p50 ≤ 15 ms, p99 ≤ 50 ms** | p50 732.52 ms / p99 1,571.82 ms (`err_diags=[9,22,34,34,34]`) | p50 **95.80 ms**, p95 102.98 ms, p99 **103.94 ms**, max 104.19 ms (`intro` 95.86, `fix` 95.74, **`err_diags=[2,2,2,2,2]`**; **7.6× faster, 0 leak**) | — | **MISS** |
| 5 | Completion / hover / signatureHelp under concurrent `didChange` load (n=45) | **p99 ≤ 10 ms** | Load p50 611.39 ms / p99 1,705.07 ms (HOL stall) | Load **p50 3.76 ms**, p95 4.19 ms, **p99 4.28 ms**, max 4.31 ms, `errs=0` (**163× p50 / 399× p99 faster**; idle comp **0.26 ms**, hover **0.44 ms**, sigHelp **0.24 ms**) | — | **PASS** |
| 6 | Batch throughput (`src/mo_check`, 135 files, 362,226 LOC) | **≥ 40K LOC/s/core** (≤ 10s @ 10c) | `-j 1`: 98.95 s, **4,271 MiB**, **1,772 err**; `-j 4`: 16.48 s, 5,495/core | **`-j 1`**: **36.46 s**, 9,935/core, **133.9 MiB**, **0 err** (**31.9× less RSS**). **`-j 4`**: **11.84 s**, **30,604 LOC/s** (7,651/core, `10c~4.73 s`), **3.08× scaling**, **0 err**. `default(4)`: 17.72 s, 20,448 LOC/s | 133.9 (`-j 1`) / 253.0 (`-j 4`) MiB | **MISS** (throughput/core; `10c~4.73 s ≤ 10 s`) |
| 7 | Long edit session memory (220 sequential `didChange` edits, 3 files) | **flat steady-state RSS ±10%** | Edits 0–180 (600s timeout): +89.05% drift, `VmHWM=805.90 MiB` | Edits 20→220 (`14.31 s`): **`134.27 → 140.20 MiB`** (**`+4.42%` drift**, `4.42%` spread, `+30.36 KiB/edit`) | **140.20 MiB** | **PASS** |
| 8 | Kernels corpus (611 files, 642,587 LOC, `nproc=4`) | **0 err, ≤ 250 MiB, ≤ 15 s parallel** | 0 err, 152.49 MiB, 53.71 s | **0 err, 0 warn**, **177.80 MiB RSS**, **32.26 s** (`19,920 LOC/s`, 4,980/core, `10c~12.90 s`; **1.67× faster** than pre-polish, **2.18×** vs `-O2`) | **177.80 MiB** | **MISS** (err: **PASS**, rss: **PASS**, time: **MISS** @ 4 cores; `10c~12.9 s ≤ 15 s`) |

---

## Comparison vs S1 v3 Baseline & Upstream `mojo-lsp-server`

| Metric | v3 `bin/mo-check` | Upstream `mojo-lsp-server` | v4 `-O3` (Post-Polish) | Speedup / Delta |
|---|---:|---:|---:|---|
| Binary size | 18M | — | **~5.1M** (`mo-check-v4`) / ~6.4M (`mo-lsp-v4`) | **3.5× smaller** |
| Hello-world cold start (p50) | 207.6 ms | — | **18.203 ms** | **11.40× faster** than v3 |
| `infer_stmt.mojo` `didOpen → diags` (p50) | — | 2,535 ms | 2,248.231 ms (`0` diags) | **1.13× faster** |
| `infer_stmt.mojo` body edit → diags (p50) | — | 2,588 ms | **46.581 ms** | **55.56× faster** than upstream |
| `completion` under load (p50 / p99) | — | 31–35 ms | **3.571 ms / 4.135 ms** (idle **0.256 ms**) | **8.7×–9.8× under load / 121×–137× idle** |
| `hover` under load (p50 / p99) | — | 1,954 ms spike | **3.759 ms / 4.299 ms** (idle **0.441 ms**) | **519.8× under load / 4,430.8× idle** |
| `kernels` (611 files) errors | ≤ 1,553 (budget, >10m) | — | **0 errors, 0 warnings** (`32.26 s`, `177.8 MiB`) | **>18× faster**, 0 errors |
| `src/mo_check` self-host (362K LOC) | 151 s (1 core) | — | **36.46 s (`-j 1`) / 11.84 s (`-j 4`)**, **0 errors** | **4.14× (1c) / 12.76× (4c) faster** |

---

## Detailed Post-Polish Wave 8 Measurements

### #1 Cold start (`hello.mojo`) — **PASS**
- `hello.mojo` (n=15): `p50=18.203 ms`, `p95=27.64 ms`, `p99=37.432 ms`, `max=39.88 ms`, `rss_p50=18.996 MiB`.
- `hello_diag.mojo` (n=15, `diags_ok=15/15`): `p50=18.300 ms`, `p95=25.136 ms`, `p99=26.004 ms`, `max=26.221 ms`.

### #5 Interactive requests under load (n=45) — **PASS**
| Method | Load p50 | Load p99 | Load max | Idle p50 | Idle p99 | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `completion` | 3.571 ms | 4.135 ms | 4.149 ms | 0.256 ms | 4.011 ms | 0 |
| `hover` | 3.759 ms | 4.299 ms | 4.310 ms | 0.441 ms | 1.828 ms | 0 |
| `signatureHelp` | 3.756 ms | 4.168 ms | 4.186 ms | 0.235 ms | 0.427 ms | 0 |

### #7 Memory trace (`infer_stmt.mojo`, `check_body.mojo`, `server.mojo`, 220 edits) — **PASS**
| Edit | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VmRSS` (MiB) | 125.55 | 134.27 | 134.84 | 136.70 | 137.27 | 137.87 | 138.16 | 138.21 | 138.29 | 138.34 | 139.51 | 140.20 |

### Remaining Performance Headroom (for future optimization)
- **`check_file_bodies_from_tree`** (`sema_expr/check_body.mojo`) accounts for ~85% of reused single-threaded batch time (`~12.4K LOC/s/core` ceiling) and dominates cold `infer_stmt.mojo` `didOpen` (`2,248 ms`), stubbed body-keystroke rechecks (`46.6 ms`), and transient syntax-error rechecks (`95.8 ms`). Reaching ≤ 15 ms p50 on body keystrokes, ≤ 300 ms cold `didOpen` (plus visible-range-only checking), and ≥ 40K LOC/s/core requires optimizing `check_body.mojo` inner loops and adding sibling-decl pre-registration for visible-range body checking.
