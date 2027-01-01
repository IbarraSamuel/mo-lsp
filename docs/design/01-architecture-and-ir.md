# 01 — Implementation Architecture, Canonical IR & Flat Format

This document is the **authoritative structural contract** for `mo-lsp` v4 (`src/mo_v4/`), targeting stable **Mojo `1.3.0`** (`421b1046`, pinned in [`pixi.toml`](../../pixi.toml)). Concrete definitions live under `src/mo_v4/`; this document specifies the live **17-layer acyclic DAG**, typed IDs, **31-section `MOV4BASE` v1 flat format**, diagnostic JSON schemas, and enforced static invariants.

Legacy v3 (`src/mo_check/` and v3 `tests/`/`tools/`) has been completely removed and replaced by `src/mo_v4/` (`bin/mo-check` & `bin/mo-lsp`).

---

## 1. Live 17-Layer `src/mo_v4/` Acyclic DAG

Verified via `tests/v4/invariants/lint_v4.py --strict-warnings` and `tools/v4_layer_cache.py`: **`17` layers, `113` `.mojo` files, `180,679` LOC (`\n`), `76` cross-layer edges, `0` cycles, `0` order violations**. Every cross-layer import targets a strictly lower-ranked layer in `PREFERRED_LAYER_ORDER`. `cli` has zero dependency on `lsp`, and `interp` has zero dependency on `sema_*`.

| Rank | Layer | `.mojo` Files | LOC | Outgoing Edges | Direct Cross-Layer Deps | Modules |
|---:|---|---:|---:|---:|---|---|
| 0 | `base` | 10 | 3,196 | 0 | — | `__init__`, `arena`, `diag`, `hash`, `ids`, `interner`, `line_index`, `persistent_map`, `result`, `sync` |
| 1 | `syntax` | 8 | 7,991 | 1 | `base` | `__init__`, `ast_views`, `green`, `item_tree`, `lexer`, `parser`, `red`, `syntax_kind` |
| 2 | `vfs` | 2 | 1,533 | 1 | `base` | `__init__`, `fs` |
| 3 | `query_db` | 3 | 2,492 | 1 | `base` | `__init__`, `disk_cache`, `engine` |
| 4 | `core_ir` | 6 | 5,782 | 1 | `base` | `__init__`, `flat_format`, `ir_ops`, `origins`, `param_expr`, `types` |
| 5 | `mojoc_base` | 16 | 22,205 | 2 | `base`, `core_ir` | `__init__`, `base_image`, `dump_golden`, `lower`, `mlir_bytecode`, `mmap`, `mpkg`, `generated/{__init__,co_decoder,dialect_ids,hlcf_decoder,interp_decoder,kgen_decoder,lit_decoder,op_props,pop_decoder}` |
| 6 | `resolve` | 4 | 4,880 | 6 | `base`, `core_ir`, `mojoc_base`, `query_db`, `syntax`, `vfs` | `__init__`, `module_loader`, `resolver`, `scope` |
| 7 | `sig` | 5 | 6,915 | 6 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve`, `syntax` | `__init__`, `builder`, `model`, `printer`, `where_parse` |
| 8 | `interp` | 9 | 10,052 | 5 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve` | `__init__`, `builtins`, `eval`, `ffi`, `instantiate`, `memory`, `queries`, `symbolic`, `value` |
| 9 | `sema_infer` | 4 | 4,687 | 3 | `base`, `core_ir`, `interp` | `__init__`, `param_inf`, `param_matcher`, `state` |
| 10 | `sema_traits` | 5 | 9,496 | 8 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve`, `sema_infer`, `sig`, `syntax` | `__init__`, `conformance`, `constraint_checks`, `constraints`, `deferral` |
| 11 | `sema_overload` | 4 | 4,314 | 6 | `base`, `core_ir`, `resolve`, `sema_infer`, `sema_traits`, `sig` | `__init__`, `fitness`, `operands`, `overload_set` |
| 12 | `sema_expr` | 13 | 55,457 | 9 | `base`, `core_ir`, `interp`, `resolve`, `sema_infer`, `sema_overload`, `sema_traits`, `sig`, `syntax` | `__init__`, `check_body`, `closure_checks`, `conversions`, `decorator_checks`, `docstring_checks`, `linear_checks`, `lint`, `match_checks`, `origin_checks`, `origin_emit`, `typed_body`, `where_checks` |
| 13 | `lifetimes` | 10 | 11,329 | 3 | `base`, `core_ir`, `sema_expr` | `__init__`, `access_contract`, `cfg`, `check_lifetimes`, `exclusivity`, `init_deinit`, `interior`, `match_space`, `origins`, `pipeline` |
| 14 | `engine` | 3 | 5,945 | 10 | `base`, `core_ir`, `interp`, `lifetimes`, `mojoc_base`, `resolve`, `sema_expr`, `sig`, `syntax`, `vfs` | `__init__`, `driver`, `indices` |
| 15 | `lsp` | 9 | 23,478 | 13 | `base`, `core_ir`, `engine`, `lifetimes`, `mojoc_base`, `resolve`, `sema_expr`, `sema_infer`, `sema_overload`, `sema_traits`, `sig`, `syntax`, `vfs` | `__init__`, `completion`, `json`, `protocol`, `scheduler`, `semantic_features`, `server`, `syntax_features`, `transport` |
| 16 | `cli` | 2 | 927 | 1 | `engine` | `__init__`, `main` |
| **Total** | **17 layers** | **113** | **180,679** | **76** | **0 cycles, 0 order violations** | Plus entrypoints `cmd/mo_check_cli.mojo` & `cmd/mo_lsp_cli.mojo` |

---

## 2. Typed IDs (`src/mo_v4/base/ids.mojo`)

All cross-structure references use compact 32-bit `UInt32` `TrivialRegisterPassable` newtypes (plus `INVALID_RAW_ID` sentinel and `DeclKey`):

`FileId`, `SymId`, `DeclId`, `TypeId`, `TraitId`, `OriginId`, `NodeId`, `DiagId`, `ModuleId`, `ScopeId`, `BodyId`, `ExprId`, and `DeclKey`.

UTF-16 line/column conversions live in [`src/mo_v4/base/line_index.mojo`](../../src/mo_v4/base/line_index.mojo), hash-consed arenas and interning in [`arena.mojo`](../../src/mo_v4/base/arena.mojo) / [`interner.mojo`](../../src/mo_v4/base/interner.mojo), persistent maps in [`persistent_map.mojo`](../../src/mo_v4/base/persistent_map.mojo), and synchronization/cancellation primitives in [`sync.mojo`](../../src/mo_v4/base/sync.mojo).

---

## 3. CoreIR & 31-Section `MOV4BASE` v1 Flat Format (`src/mo_v4/core_ir/flat_format.mojo`)

Precompiled `.mojoc` packages are decoded via the 9 `.td`-generated files under `src/mo_v4/mojoc_base/generated/` (verified by `tools/gen_mojoc_decoders.py --check`) and lowered by `src/mo_v4/mojoc_base/lower.mojo` into CoreIR, then serialized into the **64-byte-aligned `MOV4BASE` v1** binary image and POSIX-`mmap`'d read-only as `FrozenBaseImage` (`src/mo_v4/mojoc_base/base_image.mojo`).

### 3.1 Header & Cache Constants

- `FLAT_MAGIC = 0x4553414234564F4D` (`"MOV4BASE"` little-endian)
- `FLAT_FORMAT_VERSION = 1`
- `FLAT_ALIGN = 64` (all section payloads 64-byte aligned)
- `FLAT_HEADER_SIZE = 256` (`BaseImageHeader`)
- `FLAT_SECTION_DESC_SIZE = 32` (`FlatSectionDesc`)
- `FLAT_MAX_SECTION_COUNT = 64`
- `BASE_IMAGE_SECTION_COUNT = 31` (`src/mo_v4/mojoc_base/base_image.mojo:125`)
- `BASE_IMAGE_SCHEMA_SALT = "mov4-base-v10"` (`src/mo_v4/mojoc_base/base_image.mojo:2462`; aliased as `_BASE_IMAGE_SCHEMA_SALT` in `src/mo_v4/engine/driver.mojo:93` and `src/mo_v4/lsp/workspace_config.mojo:68`)
- `FLAT_CHECKSUM_SEED = 0x4D4F4A4F_00000001` (4-lane stripe checksum covering `[0..32]` + `[40..total_bytes]`)
- Default cache directory: `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp` (`base_<ver>_<sha>.moimg`; fallback `/tmp/mo-lsp-cache`), overridable via `--cache-dir <dir>`

### 3.2 Complete 31-Section Directory (`SEC_STRINGS = 1` .. `SEC_DECL_META = 31`)

| # | Constant | Purpose / Record Struct |
|---:|---|---|
| 1 | `SEC_STRINGS` | Raw UTF-8 string byte blob |
| 2 | `SEC_STRING_ENTRIES` | `FlatStringEntry` offsets/lengths |
| 3 | `SEC_MODULES` | `FlatModuleRecord` |
| 4 | `SEC_DECLS` | `FlatDeclRecord` |
| 5 | `SEC_PARAMS` | `FlatParamRecord` |
| 6 | `SEC_ARGS` | `FlatArgRecord` |
| 7 | `SEC_FIELDS` | `FlatFieldRecord` |
| 8 | `SEC_CONSTRAINTS` | `FlatConstraintRecord` |
| 9 | `SEC_CONFORMANCES` | `FlatConformanceRecord` |
| 10 | `SEC_TYPES` | `FlatTypeRecord` |
| 11 | `SEC_TYPE_CHILDREN` | Flat child `TypeId` pool |
| 12 | `SEC_TYPE_PARAM_ARGS` | Flat type parameter-arg pool |
| 13 | `SEC_ORIGINS` | `FlatOriginRecord` |
| 14 | `SEC_ORIGIN_MEMBERS` | Flat origin union/member pool |
| 15 | `SEC_PARAM_EXPRS` | `FlatParamExprRecord` (1:1 with `ParamExprNode`) |
| 16 | `SEC_PARAM_EXPR_ARGS` | Flat `ParamExprId` (`UInt32`) arg pool (`ParamExprStore.args`) |
| 17 | `SEC_OPS` | `FlatOpRecord` |
| 18 | `SEC_NAME_INDEX` | `FlatNameIndexEntry` (sorted lookup) |
| 19 | `SEC_CONFORMANCE_INDEX` | `FlatConformanceIndexEntry` (sorted lookup) |
| 20 | `SEC_REGIONS` | `FlatRegionRecord` |
| 21 | `SEC_BLOCKS` | `FlatBlockRecord` |
| 22 | `SEC_OPERANDS` | Flat op operand pool |
| 23 | `SEC_RESULT_VALUES` | Flat op result value pool |
| 24 | `SEC_VALUE_TYPES` | Value `TypeId` pool |
| 25 | `SEC_VALUE_ORIGINS` | Value `OriginId` pool |
| 26 | `SEC_BLOCK_ARGS` | Flat block-argument pool |
| 27 | `SEC_BLOCK_OPS` | Flat block-op index pool |
| 28 | `SEC_REGION_BLOCKS` | Flat region-block index pool |
| 29 | `SEC_OP_REGIONS` | Flat op-subregion index pool |
| 30 | `SEC_IMPORTS` | `FlatImportRecord` |
| 31 | `SEC_DECL_META` | `FlatDeclMetaRecord` (16-byte sparse sorted table: `deprecated_sym`, `replacement_sym`, & `since_version_sym` metadata queried by binary search via `decl_meta(decl_id)`) |

*(Verified in `test_mojoc_lower.mojo`: `packages=62, modules=293, structs=559, enums=4, unions=7, traits=69, extensions=4, functions=7632, aliases=3607, fields=1169, imports=2769, ops=148023, regions=19380, blocks=19380, warnings=0, MOIMG=19,313,984 B, mmap_open_us=55.78`.)*

---

## 4. Key Subsystem Contracts

- **Lossless Green/Red CST (`src/mo_v4/syntax/`)**: `lexer.mojo`, `green.mojo`, `red.mojo`, `parser.mojo` (incremental `reparse_edit` and col-0 unclosed-delimiter recovery), `item_tree.mojo`, `ast_views.mojo`, `syntax_kind.mojo`.
- **Single CoreIR Comptime Interpreter (`src/mo_v4/interp/`)**: `eval.mojo`, `symbolic.mojo`, `builtins.mojo`, `instantiate.mojo`, `memory.mojo`, `queries.mojo`, `value.mojo`, `ffi.mojo`. `ComptimeFFIPolicy.DISABLED_LSP` and `DISABLED_CLI` fail closed by default (no `dlopen`/`dlsym` unless `--allow-comptime-ffi` is passed on CLI).
- **Bidirectional Checking & `TypedBody` (`src/mo_v4/sema_*`)**: `sema_infer` (`param_inf`, `param_matcher`, `state`), `sema_traits` (`conformance`, `constraint_checks`, `constraints`, `deferral`), `sema_overload` (`fitness`, `operands`, `overload_set`), and `sema_expr` (`check_body` emitting `TypedBody`, `closure_checks`, `conversions`, `decorator_checks`, `docstring_checks`, `linear_checks`, `lint`, `match_checks`, `origin_checks`, `origin_emit`, `where_checks`).
- **`TypedBody` Lifetimes (`src/mo_v4/lifetimes/`)**: `cfg.mojo`, `origins.mojo`, `access_contract.mojo`, `exclusivity.mojo`, `interior.mojo`, `init_deinit.mojo`, `match_space.mojo`, `check_lifetimes.mojo`, `pipeline.mojo`.
- **Concurrent `perno` LSP (`src/mo_v4/lsp/`)**: `server.mojo` (`MO_LSP_V4_VERSION = "0.4.0"`, `serverInfo.name = "mojo-lsp-server"`), `protocol.mojo` (`encode_initialize_result` with `include_extended_caps: Bool = False` behind `--extended-capabilities` for upstream `initialize-params.test` `CHECK-NEXT:` compatibility), `transport.mojo`, `scheduler.mojo`, `json.mojo`, `completion.mojo` (bounded cross-file imported-member cache), `syntax_features.mojo`, `semantic_features.mojo` (real `lex_source`-backed dot-prefix analysis).
- **Diagnostics (`src/mo_v4/base/diag.mojo`)**:
  - `render_json_v1` (`--output-format json`): emits `schema_version: 1`, `tool: "mo-check"`, `exit_code`, `summary: {errors, warnings, files}` (`files` emitted when `files_checked >= 0`), and `diagnostics[]` with `id`, `severity`, `code`, `message`, `custom_else_message`, `span`, and `notes`.
  - `render_modular_json` (`--diagnostic-format json`): emits NDJSON `{"diagnostic":{"file":...,"fixIts":[...],"location":{"column":...,"line":...,"text":...},"kind":...,"message":...}}`.

---

## 5. Enforced Architectural Invariants (`tests/v4/invariants/lint_v4.py`)

All 8 hard checks pass with `0 WARN, 0 HARD FAIL` under `--strict-warnings`:

1. `layer_dag` — 17 layers, 76 cross-layer deps, 0 cycles, 0 order violations.
2. `no_mo_check_imports` — 0 legacy v3 (`mo_check`) references in `src/`, `cmd/`, `tests/`.
3. `no_format_branches` — 0 `mojo_source`/`mojoc_bytecode` branch hits outside `mojoc_base/` (4 allowlisted filename-helper refs).
4. `no_hardcoded_stdlib_tables` — 0 banned legacy helpers, 0 large `std.*`/dunder tables, 0 suspicious literal `Dict` tables.
5. `no_silent_depth_caps` — 0 silent/unwhitelisted depth caps (12 explicit-diag/`Indeterminate` guards, 35 allowlisted safety/display guards).
6. `no_lsp_silent_except` — 36 `except` blocks in `src/mo_v4/lsp/`: 0 bare/`pass`, 0 silent `_ = err`, 0 transport loop-break handlers.
7. `upstream_citations` — 46/46 semantic modules carry `# upstream:` citations (`730` total across `resolve`, `sig`, `interp`, `sema_infer`, `sema_traits`, `sema_overload`, `sema_expr`, `lifetimes`).
8. `codegen_drift` — `tools/gen_mojoc_decoders.py --check` matches all 9 generated files byte-for-byte (skipped via `--skip-codegen` in self-contained PR CI; enforced strictly in nightly oracle CI).
