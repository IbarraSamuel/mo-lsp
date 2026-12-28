# `mo-lsp` v4: `-O3` Release Benchmarks

- **Generated (UTC)**: `2026-12-28T03:40:50Z` · [Index](README.md)
- **Branch / State**: `feat/close-remaining-gaps` (`138a5ff` + uncommitted Wave 5 targeted `mojo format`, surgical Fixes 1–4, unit tests & docs; `Mojo 1.3.0 (421b1046)`, `pixi 0.87.0`, `third_party/perno` `be7a4b2d` / `v1.3.2`, CI `MO_V4_TARGET_CPU=x86-64-v2`)
- **Hardware**: Linux `x86_64`, **`nproc = 4`**
- **Binaries (`-O3 --Werror`, `0` warnings, `bin/.mo-check.opt = -O3`, `bin/.mo-lsp.opt = -O3`)**:
  - `bin/mo-check`: **`11,098,664` B** (`Dec 28 03:35`), sha256 `8c69a318998df643c868511c72579d467c6d3f901088eec7be946aaa9d296837`
  - `bin/mo-lsp`: **`13,614,640` B** (`Dec 28 03:39`), sha256 `3a83308ce0dacb959d081a8866bf2a786334a4db1b42965c0ebcc073c4f0e2d8`
- **Harness**: [`bench/v4/run_benchmarks.py`](../../bench/v4/run_benchmarks.py) (`check_opt = "-O3"`, `lsp_opt = "-O3"`, `modular_dir = "/tmp/modular"`, exit `0`, uncontended)
- **Overall Final Wave 5 Result**: **`3 PASS, 5 MISS, 0 SKIP`** *(Option A decision — no Wave 6 architectural refactor)*
  - **PASS**: `#1` cold start (`17.165ms` / `15.44ms`), `#7` long edit session RSS (`+0.27%`, `2.33s`), **`#8` kernels corpus (`5.804s <= 15s`, `197.19 <= 250 MiB`, `err=0, warn=0`)**.
  - **MISS (`<= 2×` over budget)**:
    - **`#5` completion / hover / signatureHelp under load**: **`p99 = 17.338ms`** vs `<= 10ms` (**`1.73×`**, **`1.94×` faster** than prior Wave 5 `33.569ms` and **`1.57×` faster** than PR #1 baseline `27.262ms`! Idle p50: `completion 2.893ms`, `hover 1.694ms`, `sigHelp 2.752ms`).
    - **`#6` batch throughput**: `-j 1` **`36,895 LOC/s/core`** vs `40K` (`1.08×`), `-j 4` **`28,106 LOC/s/core`** (`1.42×`, **`3.05×` scaling**, **`err=0, warn=0`**).
  - **MISS (`>2×` over budget, honest Option A ledger)**:
    - **`#2 full`**: `1684.098ms` vs `300ms` (**`5.61×`**; **`visPub` PASSES at `89.557ms <= 100ms`!**).
    - **`#3 p50`**: `76.973ms` vs `15ms` (**`5.13×`**; `p99=87.691ms` vs `50ms`, `1.75×`; **`41.9×` faster** than PR #1 baseline `3223.285ms`).
    - **`#4 p50/p99`**: `91.238ms / 112.227ms` vs `15ms / 50ms` (**`6.08× / 2.24×`**; **`29.3× / 41.7×` faster** than PR #1 baseline).

---

## Executive Summary (`#1..#8`, Final Wave 5 `-O3 --Werror`, `nproc=4`)

| # | Benchmark | Budget | Status | `>2×` Miss? | Verbatim Final Wave 5 Result |
|---:|---|---|---|---|---|
| #1 | Cold start to first diagnostic (hello world) | `<= 50 ms` | **PASS** | No | `hello p50=17.165ms p95=17.515ms p99=17.528ms max=17.532ms rss_p50=23.41MiB; hello_diag p50=15.44ms p95=17.62ms p99=17.656ms max=17.665ms diags_ok=15/15` |
| #2 | Open 10K-line file (`src/mo_v4/sema_expr/check_body.mojo`, `37333` LOC) | `full <= 300 ms, vis <= 100 ms` | **MISS** | **Yes (`full 5.61×`)** | `visPub p50=89.557ms p95=91.45ms p99=91.571ms max=91.602ms [PASS]; full p50=1684.098ms p95=1750.375ms p99=1755.273ms max=1756.497ms [MISS]; semTokens/range p50=24.744ms p95=27.024ms p99=27.064ms max=27.074ms; pull barrier p50=1592.438ms unchanged p50=0.279ms pubs=[1,1,1,1,1]; peak RSS p50=211.273MiB max=211.473MiB vis_diags=[0,0,0,0,0] full_diags=[0,0,0,0,0]` |
| #3 | Body keystroke → diagnostics (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** | **Yes (`p50 5.13×`)** | `all edits (24): p50=76.973ms p95=85.856ms p99=87.691ms max=88.153ms; ws p50=75.166ms stmt p50=77.888ms barrier_rtt_p50=0.236ms pub=24` |
| #4 | Transient syntax-error keystroke (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** | **Yes (`p50 6.08×, p99 2.24×`)** | `all (24): p50=91.238ms p95=111.414ms p99=112.227ms max=112.42ms; intro p50=107.56ms fix p50=81.773ms pub=24/24 err_diags=[2,2,2,2,2]` |
| #5 | Completion / hover / signatureHelp under load | `p99 <= 10 ms` | **MISS** | No (`1.73×`) | `all load (45): p50=13.267ms p95=16.844ms p99=17.338ms max=17.506ms errs=0; completion load p50=13.713ms p99=17.344ms max=17.506ms | idle p50=2.893ms p99=5.771ms; hover load p50=13.267ms p99=16.192ms max=16.228ms | idle p50=1.694ms p99=1.77ms; sigHelp load p50=13.072ms p99=17.103ms max=17.125ms | idle p50=2.752ms p99=2.845ms; pubDiag bg p50=15.994ms p99=15.994ms max=15.994ms (n=1)` |
| #6 | Batch throughput (`src/mo_v4`, `114` files, `193,666` LOC) | `>= 40K LOC/s/core (<= 10s @ 10c)` | **MISS** | No (`1.08× / 1.42×`) | `-j 1: med=5.249s 36,895 LOC/s (36,895/core) 10c~0.53s rss=249.3MiB err=0 warn=0; -j 4: med=1.723s 112,422 LOC/s (28,106/core) 10c~0.69s rss=402.3MiB err=0 warn=0; -j default (4): med=1.742s 111,197 LOC/s (27,799/core) 10c~0.70s rss=390.2MiB err=0 warn=0; scaling 4c/1c: 3.05x` |
| #7 | Long edit session memory (`220` edits, `3` files) | `flat +-10% (edit 20 -> end)` | **PASS** | No | `edit 20->end: 192.91 -> 193.43 MiB (min=192.91, max=193.43, drift=+0.27%, spread=0.27%, slope=+2.66 KiB/edit, wall=2.33s)` |
| #8 | Kernels corpus (`611` files, `642,587` LOC) | `0 errors, <= 250 MiB, <= 15 s` | **PASS** | No | `wall=5.804s (nproc=4) rss=197.19MiB err=0 warn=0 110,714 LOC/s (27,678/core) [err:PASS rss:PASS time:PASS]` |

---

## `#5` Surgical Scanner & `MlSpansIndex` Cache Impact (Prior Wave 5 → Final Wave 5)

Fix 4 replaced per-byte `_cm_match_str_prefix` scanning in `_is_byte_in_string_or_comment` (`src/mo_v4/lsp/syntax_features.mojo`) and `_collect_multiline_string_spans` with quote-first fast skipping (`_sf_match_str_prefix_at_quote`), harmonized CRLF/CR EOL handling, and lazily cached `FrozenArc[MlSpansIndex]` on `OpenDocV4` (evicted on `didClose`, cleared on `refresh_text`/`refresh_text_tracked_arc`), threading it into `hover`, `completion`, and `signatureHelp` (`O(log M + line_len)` per query):

| Metric | PR #1 (`4d38903`) | Prior Wave 5 (pre-Fix 4) | Final Wave 5 (post-Fix 4) | Delta vs Prior W5 |
|---|---:|---:|---:|---:|
| `#5` Load `p50` (`n=45`) | `20.622 ms` | `20.345 ms` | **`13.267 ms`** | **`1.53×` faster** |
| `#5` Load `p99` (`n=45`) | `27.262 ms` | `33.569 ms` | **`17.338 ms`** | **`1.94×` faster** (`1.57×` vs PR #1) |
| `#5` Idle `completion` `p50 / p99` | — | `8.505 / 9.815 ms` | **`2.893 / 5.771 ms`** | **`2.94×` faster p50** |
| `#5` Idle `hover` `p50 / p99` | — | `4.342 / 4.512 ms` | **`1.694 / 1.770 ms`** | **`2.56×` faster p50** |
| `#5` Idle `sigHelp` `p50 / p99` | — | `8.137 / 8.496 ms` | **`2.752 / 2.845 ms`** | **`2.96×` faster p50** |
| `lsp_parity` `comp` `p50 / p99` | — | `9.70 / 24.50 ms` | **`3.14 / 22.27 ms`** | **`3.09×` faster p50** |
| `lsp_parity` `dot` `p50 / p99` | — | `11.69 / 27.89 ms` | **`3.13 / 18.38 ms`** | **`3.74×` faster p50** |
| `lsp_parity` `sig` `p50 / p99` | — | `7.47 / 25.28 ms` | **`2.17 / 17.67 ms`** | **`3.44×` faster p50** |
| `lsp_parity` `ih60L` `p50 / p99` | — | `7.38 / 22.92 ms` | **`4.06 / 18.73 ms`** | **`1.82×` faster p50** |
| `lsp_parity` `queries` `p50 / p99` | — | `9.17 / 27.89 ms` | **`3.67 / 22.27 ms`** | **`2.50×` faster p50** |

---

## `#7` Memory Samples (`220` edits, `3` files, `wall=2.33s`, `VmHWM=222.73 MiB`) — **PASS**

Steady-state (`edit 20 → 220`): `192.91 → 193.43 MiB` (`drift=+0.27%`, `spread=0.27%`, `slope=+2.66 KiB/edit`, **`41.9×` faster wall** than `4d38903` `97.604s`).

| Edit | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VmRSS` (MiB) | 192.45 | 192.91 | 193.05 | 193.15 | 193.19 | 193.23 | 193.26 | 193.29 | 193.31 | 193.38 | 193.43 | 193.43 |

---

## Historical Comparison: M7 (`12cd44b`) vs PR #1 (`4d38903`) vs Prior W5 vs Final Wave 5

> *Historical note:* M7 (`12cd44b`, `2026-12-27T00:41:08Z`) ran **before** legacy v3 removal (`#2–#4` targeted `infer_stmt.mojo` `13,504` LOC; `#6` targeted `src/mo_check/` `362,226` LOC). PR #1 (`4d38903`, `2026-12-27T09:05:19Z`) and Wave 5 target `src/mo_v4/` (`check_body.mojo` `34,822 → 37,333` LOC; `src/mo_v4` `180,679 → 193,666` LOC).

| # | Metric | M7 (`12cd44b`, old v3 targets) | PR #1 (`4d38903`, `mov4-base-v8`) | Prior Wave 5 (pre-Fix 1–4) | Final Wave 5 (`mov4-base-v9`, post-Fix 1–4) |
|---:|---|---|---|---|---|
| #1 | Cold start (`hello` / `hello_diag`) | `29.237ms` / `29.179ms` (`PASS`) | `26.634ms` / `26.743ms` (`PASS`) | `17.428ms` / `15.551ms` (`PASS`) | **`17.165ms` / `15.44ms` (`PASS`)** |
| #2 | Open large file | `infer_stmt.mojo`: `vis=405.3ms`, `full=979.3ms` (`MISS`) | `vis=463.433ms`, `full=3371.414ms` (`MISS`) | `vis=83.233ms [PASS]`, `full=1627.341ms` (`MISS`) | **`vis=89.557ms [PASS]`**, `full=1684.098ms` (`MISS`) |
| #3 | Body keystroke | `infer_stmt.mojo`: `p50=13.4ms / p99=14.7ms` (`PASS`) | `p50=3223.285ms / p99=3589.837ms` (`MISS`) | `p50=76.540ms / p99=83.626ms` (`MISS`) | **`p50=76.973ms / p99=87.691ms`** (`MISS`, **`41.9×`** faster) |
| #4 | Transient syntax error | `infer_stmt.mojo`: `p50=14.1ms / p99=17.9ms` (`PASS`) | `p50=2669.794ms / p99=4674.846ms` (`MISS`) | `p50=89.193ms / p99=111.409ms` (`MISS`) | **`p50=91.238ms / p99=112.227ms`** (`MISS`, **`29.3×`** faster) |
| #5 | Interactive under load | `infer_stmt.mojo`: `p50=2.7ms / p99=7.0ms` (`PASS`) | `p50=20.622ms / p99=27.262ms` (`MISS`) | `p50=20.345ms / p99=33.569ms` (`MISS`) | **`p50=13.267ms / p99=17.338ms`** (`MISS`, **`1.57×`** vs PR #1) |
| #6 | Batch throughput | `src/mo_check`: `-j1 16.79s (21,571/c)`, `-j4 6.01s` (`MISS`) | `-j1 10.644s (16,974/c)`, `-j4 4.006s` (`MISS`) | `-j1 5.313s (36,412/c)`, `-j4 1.841s` (`err=1`, `MISS`) | **`-j1 5.249s (36,895/c)`, `-j4 1.723s (28,106/c, 3.05×, err=0)`** (`MISS`) |
| #7 | Long edit session RSS | `218.22→219.33 MiB (+0.51%)` (`PASS`) | `195.18→196.72 MiB (+0.79%, 97.60s)` (`PASS`) | `192.59→193.01 MiB (+0.22%, 2.47s)` (`PASS`) | **`192.91→193.43 MiB (+0.27%, 2.33s)` (`PASS`)** |
| #8 | Kernels corpus (`611` files) | `9.464s`, `223.96 MiB`, `0e/0w` (`PASS`) | `14.683s`, `192.36 MiB`, `0e/0w` (`PASS`) | `4.516s`, `223.66 MiB`, `err=1/0w` (`MISS`) | **`5.804s`, `197.19 MiB`, `0e/0w` (`PASS`)** |
| Score | Overall | `6 PASS, 2 MISS, 0 SKIP` | `3 PASS, 5 MISS, 0 SKIP` | `2 PASS, 6 MISS, 0 SKIP` | **`3 PASS, 5 MISS, 0 SKIP`** |
