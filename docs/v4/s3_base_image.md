# `mo-lsp` v4: S3 CoreIR, `.td`-Generated `.mojoc` Decoders & Mmap BaseImage

> **Historical Milestone Snapshot (S3, 2026-12-23):** Point-in-time bring-up snapshot. Schema salt has since evolved to `mov4-base-v9` (`SEC_DECL_META = 31`) and `mojodoc_golden` parity progressed further in M5–M7 and Waves 2–5. See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Branch**: `v4` (`Mojo 1.3.0 (421b1046)`)
- **Zero hand-written `MojocSchemaProfile` heuristics**: all 6 dialect decoders + 11 custom C++ hooks are generated deterministically from `modular mojo/v1.3.0` `.td` and `*Dialect.cpp` sources.

## Components
- **`mo_v4.core_ir`** (`3.96s`, `421 KB`, `--Werror`, `6/6` tests): two-tier `OriginRef`/`OriginTable`, canonical `ParamExprStore` (folding, SOP, De Bruijn, `PropositionFold`), alias-preserving `CoreTypeStore` (`ALIAS_REF` keeps `Int` distinct from `SIMD`), single canonical `ERROR_TYPE_ID = TypeId(0)` with out-of-band `ErrorProvenanceTable`, flat `CoreModule`, `MOV4BASE` v1 POD records (`flat_format.mojo`).
- **`tools/gen_mojoc_decoders.py`** (`--check` verified, 9 generated files under `src/mo_v4/mojoc_base/generated/`, `5/5` tests): **44 wire types, 165 wire attrs, 197 ops, 30 enums, 11 custom C++ hooks** (with upstream `file:line`).
- **`mo_v4.mojoc_base`** (`14.30s`, `1.30 MB`, `--Werror`): MPKG v1/v2 + `libzstd` reader, MLIR24 bytecode reader, TableGen-driven `lower.mojo` (`1/1` real `std.mojoc` test, `0 warnings`), RAII `MmapRegion` + `BaseImageBuilder` + `FrozenBaseImage` + `dump_golden.mojo` (`4/4` tests, 17 negative corruption rejections).

## Real `std.mojoc` E2E & Performance
| Metric | Value | Target |
|---|---|---|
| `std.mojoc` -> `CoreIR` lowering | `639 ms` (`355` mods, `13,466` decls, `86,950` ops, `0` warnings) | decode once per toolchain checksum |
| `MOV4BASE` image build (`12.93 MB`) | `140 ms` atomic write-fsync-rename | once per checksum |
| **`FrozenBaseImage.open()` (mmap)** | **`61 us` (`0.061 ms`)** (`fadvise` cold 1.49 MB bench: `1.70 ms`) | **≤ 5 ms** |
| Golden dump | `40 ms` | — |

## `mojodoc_golden.py compare` Progression (3,498 stdlib entries)
| Pass | Strict Exact | Ignore-Meta/Sig | Missing | Extra | Notes |
|---|---:|---:|---:|---:|---|
| Initial | 173 (4.95%) | — | 3 | 10,018 | Private/internal included; `SIMD[struct, struct]` |
| Fix-pass-1 | 474 (13.55%) | 479 (13.69%) | 0 | 871 | `Int`, `T`, `BinaryTile1DTileUnitFunc` exact; public filtering |
| Fix-pass-2 | 740 (21.15%) | 838 (23.96%) | 4 | 100 | Raises ABI strip, `Ordering.ACQUIRE` exact, `SYNTHETIC`/`TRIVIAL` flags |
| **Fix-pass-3** | **724 (20.70%)** | **814 (23.27%)** | **0** | **104** | **`arg_conv_mism`: 154→1, `arg_pk_mism`: 68→0, `param_pk_mism`: 235→144, `Atomic.T` exact (`Deinitable & Movable`), `missing=0`!** |

Per-category (`--ignore-meta --ignore-signature-text`): `packages` **50/50 (100%)**, `traits` **47/47 (100%)**, `modules` **202/203 (99.5%)**, `fields` **112/124 (90.3%)**, `aliases` `137/468` (0 miss, 0 extra), `structs` `71/157` (0 miss, 0 extra), `functions` `195/2449` (0 miss, 104 extra). Remaining mismatches are sugar/display formatting (`Scalar[dtype]` vs `SIMD[dtype, 1]`, `Self` vs `Bool`, docstring prose constraints, `"None"` quoting, `poc_26`/48 remaining defaults) which S4's `DeclSignaturePrinter.cpp` owns cleanly.
