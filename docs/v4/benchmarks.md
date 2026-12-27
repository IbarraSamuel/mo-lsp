# `mo-lsp` v4: `-O3` Release Benchmarks

- **Generated (UTC)**: `2026-12-27T09:05:19Z` · [Index](README.md)
- **Branch / State**: `v4` — uncommitted WS1–WS4 working tree on top of `HEAD = 12cd44b56c79c15d566ca3d15bf67a9c3f6e7f07` (`Mojo 1.3.0 (421b1046)`, `pixi 0.87.0`, `third_party/perno` `be7a4b2d` / `v1.3.2`)
- **Hardware**: Linux `x86_64`, **`nproc = 4`**
- **Binaries (`-O3 --Werror`, `0` warnings, `bin/.mo-check.opt = -O3`, `bin/.mo-lsp.opt = -O3`)**:
  - `bin/mo-check`: **`10,459,696` B**, sha256 `a4245a2f97accdb3e22f849ad72f9ee101bffaa1cf6dd255de56c624c67d2926` (build wall `281.556s`)
  - `bin/mo-lsp`: **`12,576,480` B**, sha256 `4938fc878992f400711a09190ddba2c0a34954c90ab60c0b1460f523e15d1161` (build wall `344.770s`)
- **Harness**: [`bench/v4/run_benchmarks.py`](../../bench/v4/run_benchmarks.py) (`check_opt = "-O3"`, `lsp_opt = "-O3"`, `cache_dir = "/home/antigravity/.cache/mo-lsp"`, total wall `351.015s`, exit `0`)
- **Overall Result**: **`3 PASS, 5 MISS, 0 SKIP`**
  - **PASS**: `#1` cold start, `#7` long edit session RSS, `#8` kernels corpus (`14.683s`, `192.36 MiB`, `0e/0w`).
  - **MISS**: `#2` open `check_body.mojo` (`34,822` LOC), `#3` body keystroke (`check_body.mojo`), `#4` transient syntax-error keystroke (`check_body.mojo`), `#5` completion/hover/signatureHelp under load, `#6` batch throughput (`src/mo_v4`, `113` files, `180,679` LOC).

> **Important Benchmark Target Change After Legacy v3 Removal:** Following WS1 removal of `src/mo_check/`, benchmarks `#2–#4` moved from `src/mo_check/sema/infer_stmt.mojo` (`13,504` LOC) to **`src/mo_v4/sema_expr/check_body.mojo` (`34,822` LOC — 2.58× larger!)**, and `#6` moved from `src/mo_check/` (`135` files, `362,226` LOC) to **`src/mo_v4/` (`113` files, `180,679` LOC)**. Numbers are NOT directly apples-to-apples with pre-WS1 `infer_stmt.mojo` runs. See [Historical M7 (`12cd44b`) Comparison](#historical-comparison-m7-12cd44b-vs-current-ws1ws4) below.

---

## Executive Summary (`#1..#8`, `-O3 --Werror`, `nproc=4`)

| # | Benchmark | Budget | Status | Verbatim Result |
|---:|---|---|---|---|
| #1 | Cold start to first diagnostic (hello world) | `<= 50 ms` | **PASS** | `hello p50=26.634ms p95=28.76ms p99=28.807ms max=28.819ms (rss_p50=23.902MiB); hello_diag p50=26.743ms p95=29.83ms p99=31.031ms max=31.332ms (rss_p50=22.578MiB) diags_ok=15/15` |
| #2 | Open 10K-line file (`src/mo_v4/sema_expr/check_body.mojo`, `34822` LOC) | `full <= 300 ms, visible-range <= 100 ms` | **MISS** | `visPub p50=463.433ms p95=472.266ms p99=473.276ms max=473.529ms [MISS]; full p50=3371.414ms p95=3525.457ms p99=3540.741ms max=3544.561ms [MISS]; semTokens/range p50=47.938ms; pull_barrier p50=2925.716ms; unchanged p50=0.397ms; rss p50=203.898MiB max=204.137MiB; vis_diags=[0, 0, 0, 0, 0] full_diags=[0, 0, 0, 0, 0]` |
| #3 | Body keystroke → diagnostics (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** | `all(24) p50=3223.285ms p95=3490.337ms p99=3589.837ms max=3618.213ms; ws p50=3210.737ms; stmt p50=3229.358ms; barrier_rtt p50=0.2ms; pub=24` |
| #4 | Transient syntax-error keystroke (`check_body.mojo`) | `within body-edit budget (p50 <= 15 ms, p99 <= 50 ms)` | **MISS** | `all(24) p50=2669.794ms p95=3560.743ms p99=4674.846ms max=5007.158ms; intro p50=1289.417ms; fix p50=3389.963ms; pub=24/24; err_diags=[10, 10, 10, 10, 10]` |
| #5 | Completion / hover / signatureHelp under load | `p99 <= 10 ms` | **MISS** | `all_load(45) p50=20.622ms p95=25.092ms p99=27.262ms max=28.321ms errs=0; comp load p50=20.329ms/p99=23.231ms max=23.28ms idle p50=2.142ms/p99=3.969ms; hov load p50=20.099ms/p99=25.606ms max=25.915ms idle p50=2.679ms/p99=2.705ms; sig load p50=21.014ms/p99=27.917ms max=28.321ms idle p50=1.909ms/p99=2.305ms` |
| #6 | Batch throughput (`src/mo_v4`, `113` files, `180,679` LOC) | `>= 40K LOC/s/core (<= 10s scaled to 10 cores)` | **MISS** | `-j 1: med=10.644s 16,974 LOC/s (16,974/core) 10c~1.06s rss=235.9MiB err=0 warn=0; -j 4: med=4.006s 45,103 LOC/s (11,276/core) 10c~1.60s rss=372.6MiB err=0 warn=0; -j default (4): med=4.043s 44,692 LOC/s (11,173/core) 10c~1.62s rss=333.5MiB err=0 warn=0; scaling_4c_over_1c=2.66x` |
| #7 | Long edit session memory (`220` sequential `didChange` edits, `3` files) | `flat steady-state RSS +-10% (edit 20 -> end)` | **PASS** | `edit 20->end: 195.18->196.72 MiB (min=195.18, max=196.72, drift=+0.79%, spread=0.79%, slope=+7.88 KiB/edit, wall=97.60s)` |
| #8 | Kernels corpus (`611` files, `642,587` LOC) | `0 errors, <= 250 MiB RSS, <= 15 s parallel` | **PASS** | `wall=14.683s (nproc=4) rss=192.36MiB err=0 warn=0 43,765 LOC/s (10,941/core) [err:PASS rss:PASS time:PASS]` |

---

## Detailed Breakdown

### `#1` Cold Start (`hello.mojo` & `hello_diag.mojo`, `n=15`) — **PASS**
- `hello_ok`: `min=26.308ms`, `p50=26.634ms`, `p95=28.76ms`, `p99=28.807ms`, `max=28.819ms`, `mean=26.982ms`, `peak_rss_mib p50=23.902` (`max=24.215`), `exit_codes=[0]`.
- `hello_first_diag`: `min=26.535ms`, `p50=26.743ms`, `p95=29.83ms`, `p99=31.031ms`, `max=31.332ms`, `mean=27.691ms`, `peak_rss_mib p50=22.578` (`max=23.027`), `runs_with_diag=15`.

### `#2` Open `src/mo_v4/sema_expr/check_body.mojo` (`34,822` LOC, `n=5`) — **MISS**
- `init_ms`: `p50=38.389ms` (`min=18.716`, `max=55.377`).
- `visible_first_pub_ms`: `p50=463.433ms`, `p95=472.266ms`, `p99=473.276ms`, `max=473.529ms` (`vis_diags=[0, 0, 0, 0, 0]`).
- `did_open_full_diag_ms`: `p50=3371.414ms`, `p95=3525.457ms`, `p99=3540.741ms`, `max=3544.561ms` (`full_diags=[0, 0, 0, 0, 0]`, `publish_counts=[1, 1, 1, 1, 1]`).
- `semantic_tokens_range_ms`: `p50=47.938ms` (`max=48.502`); `semantic_tokens_full_ms`: `p50=122.935ms` (`max=137.709`).
- `pull_diag_first_ms`: `p50=2925.716ms`; `pull_diag_unchanged_ms`: `p50=0.397ms` (`max=0.441`).
- `peak_rss_mib`: `p50=203.898` (`min=203.359`, `max=204.137`).

### `#3` & `#4` Body & Transient Syntax-Error Keystrokes (`check_body.mojo`, `n=24` each) — **MISS**
- **`#3` (incremental ranged `didChange` inside `_check_attr_on_type`)**: `all(24)` `min=29.295ms`, `p50=3223.285ms`, `p95=3490.337ms`, `p99=3589.837ms`, `max=3618.213ms`, `mean=3115.389ms`; `whitespace_ms` `p50=3210.737ms`; `statement_ms` `p50=3229.358ms`; `barrier_rtt_baseline_ms` `p50=0.2ms`; `publish_notifications_received=24`; `peak_rss_mib=264.26`.
- **`#4` (transient syntax-error intro + fix)**: `all(24)` `min=1223.246ms`, `p50=2669.794ms`, `p95=3560.743ms`, `p99=4674.846ms`, `max=5007.158ms`, `mean=2448.111ms`; `introduce_err_ms` `p50=1289.417ms` (`max=2070.017`); `fix_err_ms` `p50=3389.963ms` (`max=5007.158`); `publish_notifications_received=24`; `diag_count_on_error_sample=[10, 10, 10, 10, 10]`.

*(Why `#3`/`#4` jumped vs prior `infer_stmt.mojo` runs: `check_body.mojo` is `34,822` LOC and `_check_attr_on_type` sits inside a monolithic function, so re-checking the edited body takes `~3.2s` rather than `~13ms`. Breaking up `check_body.mojo` or scoping incremental body re-checks tighter is the primary future perf lever.)*

### `#5` Interactive Requests Under Load (`15` cycles, `n=45`, `errs=0`) — **MISS**

| Method | Load min | Load p50 | Load p95 | Load p99 | Load max | Load mean | Idle p50 | Idle p99 | Idle max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_load (45)` | 17.330 ms | 20.622 ms | 25.092 ms | **27.262 ms** | 28.321 ms | 20.814 ms | — | — | — |
| `completion (15)` | 17.330 ms | 20.329 ms | 23.037 ms | **23.231 ms** | 23.280 ms | 20.550 ms | 2.142 ms | 3.969 ms | 4.045 ms |
| `hover (15)` | 18.494 ms | 20.099 ms | 24.369 ms | **25.606 ms** | 25.915 ms | 21.079 ms | 2.679 ms | 2.705 ms | 2.706 ms |
| `signatureHelp (15)` | 17.398 ms | 21.014 ms | 26.303 ms | **27.917 ms** | 28.321 ms | 20.812 ms | 1.909 ms | 2.305 ms | 2.319 ms |

*(Note: unlike prior `infer_stmt.mojo` runs where cold first cross-file `cursor.` completion spiked to `161.877 ms` idle p99, idle `completion` on `check_body.mojo` measured `p50=2.142ms / p99=3.969ms`; however, under concurrent `didChange` load on the `34,822`-LOC file, all three methods rose to `p99=23.231–27.917ms`, missing the `<= 10 ms` budget.)*

### `#6` Batch Throughput (`src/mo_v4`, `113` files, `180,679` LOC, `reps=3`) — **MISS**

| Config | Runs (s) | Median (s) | LOC/s (total) | LOC/s/core | 10c Linear Est. | Peak RSS (MiB) | Errors / Warnings |
|---|---|---:|---:|---:|---:|---:|---:|
| `-j 1` | `10.8476 / 10.6442 / 10.6209` | **10.6442** | 16,974.4 | 16,974.4 | 1.064 s | 235.88 | 0 / 0 |
| `-j 4` | `3.6374 / 4.0059 / 4.0421` | **4.0059** | 45,103.3 | 11,275.8 | 1.602 s | 372.59 | 0 / 0 |
| `default (4)` | `4.0973 / 4.0327 / 4.0428` | **4.0428** | 44,692.0 | 11,173.0 | 1.617 s | 333.49 | 0 / 0 |

- Scaling `4c/1c`: **`2.66x`**.

### `#7` Long Edit Session Memory (`220` edits, `3` files, `97.604s`, `wait4_peak_rss_mib=217.32`) — **PASS**

Files: `src/mo_v4/mojoc_base/lower.mojo`, `src/mo_v4/sema_expr/check_body.mojo`, `src/mo_v4/lsp/server.mojo`. Steady-state (`edit 20 → 220`): `195.18 → 196.72 MiB` (`drift=+0.79%`, `spread=0.79%`, `slope=+7.88 KiB/edit`).

| Edit | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VmRSS` (MiB) | 191.05 | 195.18 | 196.02 | 196.10 | 196.11 | 196.40 | 196.41 | 196.41 | 196.48 | 196.48 | 196.63 | 196.72 |

### `#8` Kernels Corpus (`max/kernels/src`, `611` files, `642,587` LOC, `nproc=4`) — **PASS**
- `exit_code=0`, `errors=0`, `warnings=0`, `json_parse_failures=0`.
- `wall_s=14.683` (`<= 15 s`: **PASS**), `peak_rss_mib=192.36` (`<= 250 MiB`: **PASS**), `loc_per_s=43,765.3` (`10,941.3/core`).

---

## Historical Comparison: M7 (`12cd44b`) vs Current (WS1–WS4)

> *Historical reference only:* M7 (`12cd44b`, `2026-12-27T00:41:08Z`) ran **before** legacy v3 removal, so `#2–#4` targeted the smaller `infer_stmt.mojo` (`13,504` LOC) and `#6` targeted removed `src/mo_check/` (`135` files, `362,226` LOC). The Post-P4 (`a08f090`) baseline is archived in git history.

| # | Metric | M7 (`12cd44b`, old targets) | Current (WS1–WS4, `src/mo_v4` targets) |
|---:|---|---|---|
| #1 | Cold start (`hello` / `hello_diag`) | `29.237ms` / `29.179ms` (`PASS`) | **`26.634ms` / `26.743ms` (`PASS`)** |
| #2 | Open large file | `infer_stmt.mojo` (`13.5K` LOC): `vis=405.333ms`, `full=979.346ms` (`MISS`) | `check_body.mojo` (`34.8K` LOC): `vis=463.433ms`, `full=3371.414ms` (`MISS`) |
| #3 | Body keystroke | `infer_stmt.mojo`: `p50=13.358ms / p99=14.655ms` (`PASS`) | `check_body.mojo`: `p50=3223.285ms / p99=3589.837ms` (`MISS`) |
| #4 | Transient syntax error | `infer_stmt.mojo`: `p50=14.099ms / p99=17.947ms` (`PASS`) | `check_body.mojo`: `p50=2669.794ms / p99=4674.846ms` (`MISS`) |
| #5 | Interactive under load | `infer_stmt.mojo`: `p50=2.664ms / p99=7.003ms` (`PASS`) | `check_body.mojo`: `p50=20.622ms / p99=27.262ms` (`MISS`) |
| #6 | Batch throughput | `src/mo_check` (`362K` LOC): `-j1 16.792s (21,571/c)`, `-j4 6.009s` (`MISS`) | `src/mo_v4` (`181K` LOC): `-j1 10.644s (16,974/c)`, `-j4 4.006s` (`MISS`) |
| #7 | Long edit session RSS | `218.22→219.33 MiB (+0.51%)` (`PASS`) | **`195.18→196.72 MiB (+0.79%)` (`PASS`)** |
| #8 | Kernels corpus (`611` files) | `9.464s`, `223.96 MiB`, `0e/0w` (`PASS`) | **`14.683s`, `192.36 MiB`, `0e/0w` (`PASS`)** |
| Score | Overall | `6 PASS, 2 MISS, 0 SKIP` | **`3 PASS, 5 MISS, 0 SKIP`** |
