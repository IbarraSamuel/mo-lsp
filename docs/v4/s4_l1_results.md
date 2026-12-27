# `mo-lsp` v4: S4 Resolve / Signatures / CLI & L1 Concurrent `perno` LSP

> **Historical Milestone Snapshot (S4 / L1, 2026-12-23):** Point-in-time L1 milestone snapshot. Binaries named `bin/mo-check-v4` and `bin/mo-lsp-v4` below have since been promoted to `bin/mo-check` and `bin/mo-lsp` (`cmd/mo_{check,lsp}_cli.mojo`) after deleting legacy v3. See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Zero warnings (`--Werror -O2`), ZERO `except: pass` in `src/mo_v4/lsp/`**

## Builds & Unit/DST Suites (5/5 suites, 34/34 tests PASS)
- `bin/mo-check-v4`: **`1.9 MB`** (vs v3 `18 MB`, **9.5× smaller**)
- `bin/mo-lsp-v4`: **`2.75 MB`**
- `mo_v4.resolve` (`3.54s`, `330 KB`, **5/5**): 1:1 `DeclResolver.cpp`/`DeclResolution.cpp`/`ModuleLoader.cpp`, prelude from `FrozenBaseImage`, relative imports, `__init__.mojo` re-exports, cycle detection.
- `mo_v4.sig` (`4.33s`, `387 KB`, **5/5**): 1:1 `Signatures.cpp`/`SignatureModel.cpp`/`DeclSignaturePrinter.cpp`, alias-preserving display (`Int`, `StringLiteral["hi"]`), synthetic/ABI elision, `@fieldwise_init` synthesis.
- `mo_v4.engine` (`5.12s`, `196 KB`) + `mo_v4.cli` (`5.28s`, `161 KB`, **6/6**): parallel `ComputePool` checker, auto-cached `MOV4BASE` mmap image, full `mo-check` flags & JSON schema v1.
- `mo_v4.lsp` (`9.69s`, `754 KB`): `test_lsp_proto` **9/9** (zero-abort buffered JSON, native Linux 6.18 `io_uring` `AsyncPipe` + SIMD `find_crlf_crlf`, LSP 3.17 push+pull diagnostics, semantic tokens delta) + `test_lsp_l1` **9/9** (`SimProactor` DST debounce coalescing, priority latency dispatch, `StopToken` cancellation `-32800`/`-32801`, hover/goto_def `.mojo`+`mojoc://`/symbols/semanticTokens/folding/selectionRange, `--record-transcript`/`--replay`).

## Latency Benchmarks vs Upstream & v3
| Scenario | Baseline | `mo-lsp` v4 (L1, `-O2`) | Speedup |
|---|---|---|---|
| `mo-check` hello-world cold start | v3: `207.6 ms` | **`14.29 ms`** (`13.99–14.61 ms`) | **14.5×** |
| `lsp` `didOpen -> publishDiagnostics` p50 | upstream: `1,217.22 ms` | **`0.502 ms`** | **2,424×** |
| `lsp` `codeAction` p99 | upstream: `1,440.58 ms` | **`0.459 ms`** | **3,138×** |
| `lsp` `shutdown` p50 | upstream: `108.78 ms` | **`0.194 ms`** | **560×** |
| All 13 upstream `.test` transcripts wall | upstream: `12.73 s` | **`0.51 s`** (`3/12` L1 lifecycle pass; remaining need S5/S7 code actions, `notebookDocumentSync`, `Transport error:`) | **25×** |
