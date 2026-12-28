# `mo-lsp` v4 Documentation & Spike Index

Index of all v4 delivery reports, `-O3` benchmark results, historical stage/wave snapshots, and S0 architecture spikes.

- **Back to Project Root**: [`../../README.md`](../../README.md)
- **Master Plan & Historical v3 Reference**: [`../PLAN.md`](../PLAN.md)
- **Language Semantics & Design Blueprint**: [`../design/README.md`](../design/README.md)

---

## Active Final Reports (Authoritative)

| Document | Purpose |
|---|---|
| [`correctness_delivery.md`](correctness_delivery.md) | Final Wave 5 verification report on `feat/close-remaining-gaps` (`138a5ff` + Wave 5 Fixes 1–4, `mov4-base-v9`, `-O3 --Werror` binaries, `lint_v4` `8/8`, `39/39` Mojo + `11/11` Python unit tests, `v4_ci` `9/0/5`, self-host `0e/0w`, `1,050` corpus `0e/0w`, `mojodoc_golden` `53.57%`/`54.23%`, `run_lit` `315/367`, `lifetimes` 6 suites, `lsp_replayer` `12/12`, `lsp_diff` `0/0`, `test_lsp_parity` `8/8`, closed gaps & honest open-items ledger). |
| [`benchmarks.md`](benchmarks.md) | Final Wave 5 `-O3 --Werror` benchmark report (`#1..#8` via `bench/v4/run_benchmarks.py` on `src/mo_v4` `114` files / `193,666` LOC and `check_body.mojo` `37,333` LOC, `3 PASS / 5 MISS / 0 SKIP`, `#5` `MlSpansIndex` speedup, verbatim latencies/RSS, preserved `4d38903` & M7 `12cd44b` baselines). |

---

## Historical Stage Results (S0–S7 Point-in-Time Snapshots)

> These files record point-in-time measurements from the initial S0–S7 v4 buildout (prior to v3 removal and promotion to `bin/mo-check` / `bin/mo-lsp`).

| Document | Title |
|---|---|
| [`s0_s1_baseline.md`](s0_s1_baseline.md) | `mo-lsp` v4: S0 Spikes, S1 Oracle Baseline & S2 Foundations |
| [`s3_base_image.md`](s3_base_image.md) | `mo-lsp` v4: S3 CoreIR, `.td`-Generated `.mojoc` Decoders & Mmap BaseImage |
| [`s4_l1_results.md`](s4_l1_results.md) | `mo-lsp` v4: S4 Resolve / Signatures / CLI & L1 Concurrent `perno` LSP |
| [`s5_l2_results.md`](s5_l2_results.md) | `mo-lsp` v4: S5 `MojoParser` Body Checking, Workspace Indices & L2 Semantic LSP |
| [`s6_interp_results.md`](s6_interp_results.md) | `mo-lsp` v4: S6 CoreIR Interpreter, Purity Audit & 0-FP Corpora (+ S7 `lifetimes` Foundation) |
| [`s7_lifetimes_results.md`](s7_lifetimes_results.md) | `mo-lsp` v4: S7 Lifetimes, Origins, Match Space & Upstream LSP Parity |

---

## Historical Wave Contracts (Wave 2–7 Point-in-Time Snapshots)

> These documents record the module interface contracts established during Waves 2–7 of the initial v4 buildout.

| Document | Title |
|---|---|
| [`wave2_contracts.md`](wave2_contracts.md) | Wave 2 Foundation Module Contracts (`src/mo_v4/`) |
| [`wave3_contracts.md`](wave3_contracts.md) | Wave 3 Contracts: `mo_v4.core_ir` & `mo_v4.mojoc_base` |
| [`wave4_contracts.md`](wave4_contracts.md) | Wave 4 Contracts: `mo_v4.resolve`, `mo_v4.sig`, `mo_v4.engine`, `mo_v4.lsp`, `mo_v4.cli` |
| [`wave5_contracts.md`](wave5_contracts.md) | Wave 5 Contracts: S5 Body Checking (1:1 `MojoParser` Port) & L2 Semantic LSP |
| [`wave6_contracts.md`](wave6_contracts.md) | Wave 6 Contracts: `mo_v4.interp` (Single CoreIR Interpreter), Purity Cleanup & Kernels 0 FP |
| [`wave7_contracts.md`](wave7_contracts.md) | Wave 7 Contracts: `mo_v4.lifetimes` (Origins, Exclusivity, Init/Deinit & Match Space on TypedBody CoreIR) |

*(Total `docs/v4/`: 14 sibling docs + this `README.md` = 15 files.)*

---

## Historical S0 Architecture Spikes

| Report | Topic |
|---|---|
| [`../../spikes/s0_incremental_reparse/RESULTS.md`](../../spikes/s0_incremental_reparse/RESULTS.md) | S0 Incremental Reparse & Lossless Green/Red CST Spike — Results |
| [`../../spikes/s0_mmap_base/RESULTS.md`](../../spikes/s0_mmap_base/RESULTS.md) | S0 Spike Results: POSIX `mmap` / `munmap` Zero-Copy Base Image |
| [`../../spikes/s0_perno_runtime/RESULTS.md`](../../spikes/s0_perno_runtime/RESULTS.md) | S0 `perno` Runtime Spike — Results |
