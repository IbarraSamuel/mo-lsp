# mo-lsp (`mo-check`, `mo-lsp` & `mo-fmt`)

A standalone, compiler-grade semantic checker, native pure-Mojo formatter, and concurrent stdio JSON-RPC 2.0 Language Server for Mojo packages and programs, written in **Mojo `1.3.0`** (pinned to **`==1.3.0`** / build `421b1046` via `https://prefix.dev/max` in [`pixi.toml`](pixi.toml) and [`pixi.lock`](pixi.lock)).

**v4 (`src/mo_v4/`) is the sole `mo-lsp` implementation.** Legacy v3 (`src/mo_check/`, v3 `tests/{unit,integration,differential,invariants,e2e}/`, and v3 `tools/{build.sh,layer_cache.py,run_tests.py}`) has been completely removed; v4 is promoted directly to `bin/mo-check` ([`cmd/mo_check_cli.mojo`](cmd/mo_check_cli.mojo)), `bin/mo-lsp` ([`cmd/mo_lsp_cli.mojo`](cmd/mo_lsp_cli.mojo)), and `bin/mo-fmt` ([`cmd/mo_fmt_cli.mojo`](cmd/mo_fmt_cli.mojo)).

- **Lossless Green/Red CST & Incremental Reparse**: Indentation-aware lexer and lossless CST (`src/mo_v4/syntax/`) with COW delta `GreenArena` incremental edit splicing, `PARSE_STRUCTURED` lossless grammar mode for formatting, method- and col-0 unclosed-delimiter recovery, and `ItemTree` summaries.
- **Native Wadler-Lindig Formatter (`mo_v4.fmt`)**: Pure-Mojo Rank-2 formatter (`src/mo_v4/fmt/`) targeting `mojo format` (`mblack`) parity by default, with Unicode display-width measurement, `# fmt: off/on/skip`, CST-scoped range formatting, token/comment equivalence safety verification, and standalone `bin/mo-fmt` CLI.
- **CoreIR & Zero-Copy `mmap` Base Image (`.moimg`)**: Decodes precompiled `.mojoc` archives (`MPKG` v1/v2 + `libzstd` + `MLIR24.0.0git` bytecode) via `.td`-generated decoders (`tools/gen_mojoc_decoders.py`) into the 31-section `MOV4BASE` v1 flat format (schema salt `mov4-base-v10`, incl. `SEC_DECL_META = 31` for deprecation/`since_version` metadata), mmap'd into `FrozenBaseImage` in microseconds. Zero hardcoded stdlib stub tables.
- **Single CoreIR Comptime Interpreter & TypedBody Lifetimes**: One CoreIR comptime interpreter (`src/mo_v4/interp/`, fail-closed `ComptimeFFIPolicy.DISABLED_CLI` / `DISABLED_LSP` defaults) and one `TypedBody` lifetime/origin/exclusivity/match-space engine (`src/mo_v4/lifetimes/`).
- **Concurrent `perno` LSP Runtime**: Built on the [`third_party/perno`](third_party/perno) submodule (`v1.3.2`, commit `be7a4b2d9bcbca756ac83ba7f237149200341c99`) for non-blocking stdio framing, request scheduling, bounded queues, and deterministic simulation testing.
- **Scope Boundary**: Checking and language-server features stop after semantic checking, origins/exclusivity/lifetimes, and diagnostic/LSP rendering. Codegen / LLVM / GPU lowering is out of scope.

---

## Quickstart

Requires `pixi` (`0.87.0` verified locally, or `prefix-dev/setup-pixi@v0.8.1` in CI) and git submodules initialized.

```bash
# 1. Initialize the perno submodule and install pinned Mojo 1.3.0 (421b1046)
git submodule update --init --recursive
pixi install

# 2. Build bin/mo-check, bin/mo-lsp, and bin/mo-fmt (-O2 --Werror default; release = -O3 --Werror)
pixi run build          # python3 tools/v4_build.py --all
pixi run build-release  # python3 tools/v4_build.py --all --release
pixi run build-check    # python3 tools/v4_build.py
pixi run build-lsp      # python3 tools/v4_build.py --lsp
pixi run build-fmt      # python3 tools/v4_build.py --fmt

# 3. Verify architecture invariants, formatting, unit tests, and self-contained CI
pixi run lint           # python3 tests/v4/invariants/lint_v4.py --strict-warnings
pixi run format-check   # python3 tests/v4/invariants/lint_v4.py --format-check
pixi run format         # mojo format src/mo_v4 cmd tests/v4/unit tests/v4/integration
pixi run test           # python3 tools/v4_test.py (all 45 unit suites, content-addressed cache)
pixi run ci             # python3 tools/v4_ci.py --self-contained

# 4. Run bin/mo-check (incl. self-hosting), bin/mo-lsp, and bin/mo-fmt directly
./bin/mo-check -I src -I third_party/perno src/mo_v4
./bin/mo-check -I src -I third_party/perno --output-format json src/mo_v4
./bin/mo-check --diagnostic-format json path/to/file.mojo
./bin/mo-fmt --help
./bin/mo-fmt --check src/mo_v4
./bin/mo-fmt --diff path/to/file.mojo
./bin/mo-lsp --version
./bin/mo-lsp --help
./bin/mo-lsp --extended-capabilities
./bin/mo-lsp --doctor   # see docs/editors.md
```

### Key Tooling Commands

- **`tools/v4_build.py`**: `[--lsp] [--fmt] [--all] [--release] [--force] [--force-layers]`. Always compiles with `-O2 --Werror` or `-O3 --Werror` (never `-O0`) and writes `bin/.mo-check.opt` / `bin/.mo-lsp.opt` / `bin/.mo-fmt.opt` stamps. Supports `MO_V4_TARGET_CPU` (pinned to **`MO_V4_TARGET_CPU=x86-64-v2`** in `.github/workflows/ci.yml` and `.github/workflows/oracles-nightly.yml` for cross-runner portability).
- **`tools/v4_layer_cache.py`**: Content-addressed per-layer `.mojoc` precompilation cache across the 18 layers (`MO_V4_CACHE_DIR` env override, default `/tmp/mo_v4_cache`).
- **`tools/v4_test.py`**: `[--layers ...] [--filter SUBSTR] [--release] [--force-layers] [--shard K/N] [-j N] [--build-jobs M]`. Features content-addressed test binary caching under `$MO_V4_CACHE_DIR/tests` (keyed independently of runtime env vars like `MO_V4_DUMP_GOLDEN_OUT`), empirical/dependency-weighted LPT `--shard K/N` balancing, `MO_V4_TARGET_CPU` validation/keying, and coordinated compile locking for `--build-jobs > 1`.
- **`tools/v4_ci.py`**: `[--self-contained] [--modular-dir DIR] [--skip-build] [--skip-slow] [--skip-unit] [--unit-timeout S] [--unit-shard K/N] [--release] [--bin-check PATH] [--bin-lsp PATH] [--golden PATH] [--golden-candidate PATH] [-j N] [--corpus-jobs N] [--strict-warnings] [--format-check] [--json-out PATH]`. Auto-generates `.cache/std_golden.json` from `mojo doc` if missing in self-contained mode, runs `lint_v4`, `oracles_unit` (`tests/v4/conformance/test_oracles_unit.py`), `unit_tests`, `mojodoc_golden`, `selfhost_mo_v4`, `lifetimes_suite`, `lsp_parity`, `lsp_diff`, `fuzz_inc_batch`, and `fuzz_grammar`, and adds `corpora`, `lit_suite`, `lsp_replayer`, and full `mojo_parser_*` lifetimes when `MO_V4_MODULAR_DIR` is present without `--self-contained`.
- **`tools/gen_mojoc_decoders.py`**: Generates and drift-checks (`--check`) the 9 dialect/property decoder files under `src/mo_v4/mojoc_base/generated/` from a `modular` checkout containing `Mojo/include/Mojo` and `Mojo/lib`.

---

## Architecture — 18-Layer `src/mo_v4/` Acyclic DAG

Verified via `lint_v4.py --strict-warnings --skip-codegen` (`tests/v4/invariants/lint_v4.py`) and `tools/v4_layer_cache.py`: **`18` layers, `127` `.mojo` files, `240,940` LOC (`\n`), `79` cross-layer edges, `0` cycles, `0` order violations**. `fmt` depends only on `base` and `syntax`; `cli` has zero dependency on `lsp`; and `interp` has zero dependency on `sema_*`.

| Rank | Layer | `.mojo` Files | LOC | Direct Cross-Layer Deps | Responsibility |
|---:|---|---:|---:|---|---|
| 0 | `base` | 10 | 3,287 | — | Typed `UInt32` IDs, arena/interner, `FileLineIndex` (incl. `try_byte_offset_from_utf16`), persistent map, sync primitives (`Ordering.acquire`), human/JSON v1/Modular NDJSON diagnostics |
| 1 | `syntax` | 9 | 17,197 | `base` | Mojo 1.3.0 lexer, lossless Green/Red CST (COW delta `GreenArena`, `PARSE_STRUCTURED` mode), incremental reparser, `ItemTree` (`_normalize_header_name`), AST views |
| 2 | `fmt` | 8 | 12,278 | `base`, `syntax` | Native Wadler-Lindig Doc IR formatter (`mo_v4.fmt`), Unicode display width, `# fmt: off/on/skip`, CST-scoped range formatting, safety verifier, standalone `bin/mo-fmt` CLI |
| 3 | `vfs` | 2 | 1,555 | `base` | `FileSystem` / `OsFileSystem` / `VfsStore` overlays & path-canonicalization caches |
| 4 | `query_db` | 3 | 2,492 | `base` | Incremental query engine & disk cache |
| 5 | `core_ir` | 6 | 5,787 | `base` | CoreIR types/ops/origins/`ParamExprId`/`ParamExprNode`/`ParamExprStore`, `MOV4BASE` v1 31-section flat format (incl. `SEC_DECL_META = 31`) |
| 6 | `mojoc_base` | 16 | 25,310 | `base`, `core_ir` | `MPKG` v1/v2 + `libzstd` + `MLIR24.0.0git` reader, 6 `.td`-generated dialect decoders (9 generated files total under `generated/`), CoreIR lowering, POSIX `mmap` `FrozenBaseImage`, golden dumper |
| 7 | `resolve` | 4 | 5,172 | `base`, `core_ir`, `mojoc_base`, `query_db`, `syntax`, `vfs` | Package precedence, iterative filtered module walker, lexical scopes, import/re-export resolution |
| 8 | `sig` | 5 | 7,170 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve`, `syntax` | Signature model, builder (incl. `img.decl_meta` (`SEC_DECL_META`) metadata), `where` parsing, signature printer (`MUT_REF`, `CoreTypeKind.REF`) |
| 9 | `interp` | 9 | 10,052 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve` | Single CoreIR comptime interpreter, symbolic folding, builtins, instantiation, fail-closed `ComptimeFFIPolicy` |
| 10 | `sema_infer` | 4 | 4,687 | `base`, `core_ir`, `interp` | `InferenceState`, `ParamBinding`, `MetaVar`, `DeferredObligation`, `InferCallResult` |
| 11 | `sema_traits` | 5 | 9,496 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve`, `sema_infer`, `sig`, `syntax` | Nominal/`&`/`Some[Trait]`/conditional conformances, constraints, deferral |
| 12 | `sema_overload` | 4 | 4,351 | `base`, `core_ir`, `resolve`, `sema_infer`, `sema_traits`, `sig` | Overload sets, operand matching, 4-tier fitness scoring |
| 13 | `sema_expr` | 13 | 59,344 | `base`, `core_ir`, `interp`, `resolve`, `sema_infer`, `sema_overload`, `sema_traits`, `sig`, `syntax` | `check_body` (`37,333` LOC), `TypedBody`, method-level incremental checking, closures, conversions, decorators, docstrings, linear/origin/match/`where` checks, opt-in lints |
| 14 | `lifetimes` | 10 | 11,930 | `base`, `core_ir`, `sema_expr` | `TypedBody` CFG, `__accesses` contracts, exclusivity, `UInt64` bitset init/deinit, interior origins, match space |
| 15 | `engine` | 3 | 5,968 | `base`, `core_ir`, `interp`, `lifetimes`, `mojoc_base`, `resolve`, `sema_expr`, `sig`, `syntax`, `vfs` | `CheckerEngine` (schema salt `mov4-base-v10`), parallel work-stealing driver, workspace indices |
| 16 | `lsp` | 14 | 53,937 | `base`, `core_ir`, `engine`, `fmt`, `lifetimes`, `mojoc_base`, `resolve`, `sema_expr`, `sema_infer`, `sema_overload`, `sema_traits`, `sig`, `syntax`, `vfs` | Concurrent `perno` LSP server (`0.4.0`), JSON-RPC transport, protocol codec, `_LspDispatchWorker` cancel decoupling, `MlSpansIndex` & lazy `PARSE_STRUCTURED` caches, `notebook.mojo` cell translation, `workspace_config`, `hierarchy`, `code_lens`, `formatting`, completion, syntax & semantic features |
| 17 | `cli` | 2 | 927 | `engine` | `bin/mo-check` argument parser, path discovery, rendering frontend |
| **Total** | **18 layers** | **127** | **240,940** | **79 edges** | **`0` cycles, `0` order violations** |

---

## LSP Server (`bin/mo-lsp`)

See **[`docs/editors.md`](docs/editors.md)** for drop-in configurations (**VS Code**, **Neovim** `vim.lsp.config` / `nvim-lspconfig`, **Helix**, **Zed**, **Emacs** `eglot`), project config schemas (`mo-lsp.json`, `.mo-lsp.json`, `[tool.mo-lsp]` in `pixi.toml` / `mojoproject.toml` / `pyproject.toml`), precedence order, and troubleshooting.

- **Version & Identity**: `MO_LSP_V4_VERSION = "0.4.0"` (`src/mo_v4/lsp/server.mojo`); `serverInfo.name = "mojo-lsp-server"` (matching upstream `initialize-params.test`).
- **CLI Flags** (`./bin/mo-lsp --help`):
  - `--stdio` — standard no-op transport flag accepted for editor compatibility
  - `-I <dir>` — add module search root (repeatable; optional for standard layouts with O(1) auto-discovery)
  - `--cache-dir <dir>` — override `BaseImage` mmap cache directory (default: `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp`)
  - `--record-transcript <path>` — record framed stdio requests for replay
  - `--replay <path>` — replay recorded transcript deterministically
  - `--max-workspace-files <N>` — maximum closed workspace files scanned (runtime default: `2048`)
  - `--disable-prebuilt-packages` — disable precompiled `.mojoc`/`.moimg` loading
  - `--extended-capabilities` — enable the full 29-key modern LSP 3.17 capability profile even for bare `initialize` params (unless `--compat-upstream` is set)
  - `--compat-upstream` — force legacy 18-key `initialize` response and omit `"code"` in push diagnostics
  - `--log-level <error|warn|info|debug>` — filter structured stderr logging by severity (default: `warn`)
  - `--doctor [workspace_dir] [--json]` — inspect workspace, `std.mojoc`, `.moimg` cache state & mmap time, `mojo` formatter path, auto include roots, config file, and capability profile
  - `-V`, `--version` — print `mo-lsp 0.4.0` and exit
  - `-h`, `--help` — print help and exit

### Zero-Config Startup & Capability Negotiation

- **Zero-Config Discovery** (`src/mo_v4/lsp/workspace_config.mojo`, `src/mo_v4/mojoc_base/mpkg.mojo`): deferred `initialize`-aware `std.mojoc`/`.moimg` lookup (`.pixi/envs/{default,*}`, `.magic/envs/*`, configured `mojoPath`/`stdMojocPath`, `CONDA_PREFIX`, or `mojo` on `PATH`), O(1) auto include roots (`<root>`, `<root>/src`, `<root>/packages`, direct `<root>/third_party/*` packages), and optional project config files (`mo-lsp.json`, `.mo-lsp.json`, or `[tool.mo-lsp]` in `pixi.toml` / `mojoproject.toml` / `pyproject.toml`). Precedence: `CLI flags > workspace/didChangeConfiguration > initializationOptions > project config file > auto-detected defaults`.
- **Automatic Capability Negotiation** (`src/mo_v4/lsp/protocol.mojo:2307-2474, 3231-3334`):
  - **Modern editors** (non-empty `clientInfo.name`, any declared modern LSP 3.17 capability, or `--extended-capabilities`) receive all **29 LSP 3.17 capability keys** automatically.
  - **Bare legacy `initialize` params** (`{}` / `{"capabilities":{}}`) and **`--compat-upstream`** receive the exact **18 legacy capability keys** and omit `"code"` in `publishDiagnostics` to preserve byte-order compatibility with Modular's `Mojo/test/mojo-lsp-server/initialize-params.test` (`CHECK-NEXT:` directly after `"textDocumentSync"` under `sort_keys=True`).
  - Codec `encode_initialize_result(..., include_extended_caps=True, modern_caps=False)` also preserves the 20-key mode (legacy 18 + `typeDefinitionProvider` + `workspaceSymbolProvider`).

### Capabilities & Handled Methods Matrix

| Family | Method(s) | Advertised (Modern / Legacy) | Notes |
|---|---|---|---|
| **Lifecycle** | `initialize`, `initialized`, `shutdown`, `exit`, `$/cancelRequest`, `$/sync` | Core / custom barrier | Live `$/cancelRequest` dispatch thread; `$/sync` flushes pending diagnostics; immediate active-request `exit` cancellation |
| **Document Sync** | `textDocument/{didOpen,didChange,didSave,didClose}` | `textDocumentSync`: `change: 2`, `openClose: true`, `save: true` | Incremental UTF-16 edits; `positionEncoding: "utf-16"` |
| **Notebooks** | `notebookDocument/{didOpen,didChange,didSave,didClose}` | `notebookDocumentSync` (`jupyter-notebook` / `mojo` cells) | Full cell translation (`src/mo_v4/lsp/notebook.mojo`, `mo-notebook://` virtual URI; 0-cell/`didClose` push suppressed) |
| **Workspace Watch, Config & Progress** | `workspace/{didChangeWatchedFiles,didChangeConfiguration,didChangeWorkspaceFolders}`, `window/workDoneProgress` (`$/progress`), `client/registerCapability`, `workspace/*/refresh` | `workspace.workspaceFolders` (`supported: true`, `changeNotifications: true`) in modern mode | Dynamic 6-glob watchers, live `LspRuntimeSettings` + refresh requests, live cold `.moimg` build progress |
| **Navigation** | `textDocument/{hover,definition,implementation,references,documentHighlight}` | `hoverProvider`, `definitionProvider`, `implementationProvider`, `referencesProvider`, `documentHighlightProvider` | Cross-file & `mojoc://` targets; enriched hover Markdown + CST `@deprecated`/`@unavailable` `(use ...)` extraction |
| **Extended Navigation** | `textDocument/typeDefinition`, `workspace/symbol` | Modern / `--extended-capabilities`: `true`; Legacy: omitted | Handlers always enabled; opt-in advertisement preserves `initialize-params.test` |
| **Call & Type Hierarchy** | `textDocument/{prepareCallHierarchy,prepareTypeHierarchy}`, `callHierarchy/{incomingCalls,outgoingCalls}`, `typeHierarchy/{supertypes,subtypes}` | Modern: `true`; Legacy: omitted | `hierarchy.mojo` with `CancelToken`, `mojoc://`, and cross-cell notebook translation |
| **Symbols, Links & Lenses** | `textDocument/{documentSymbol,foldingRange,selectionRange,documentLink,codeLens}`, `codeLens/resolve` | `documentSymbol/foldingRange/selectionRange`; modern adds `documentLinkProvider`, `codeLensProvider` (`resolveProvider: true`) | `code_lens.mojo`: sub-ms `ItemTree` lenses (`refs`/`impls`/`main`/`test_*`) + lazy resolve; clickable `file://`, `mojoc://`, `http(s)://` links |
| **Formatting & Linked Editing** | `textDocument/{formatting,rangeFormatting,onTypeFormatting,linkedEditingRange}` | Modern: `documentFormattingProvider`, `documentRangeFormattingProvider`, `documentOnTypeFormattingProvider` (`"\n"`, `":"`), `linkedEditingRangeProvider`; Legacy: omitted | `formatting.mojo`: in-process `mo_v4.fmt` default (with cached `PARSE_STRUCTURED` CST & CST-scoped range formatting), patience-anchor minimal line diff, opt-in `mblack`/`mojo format` escape hatch (`formatting.backend`); `< 0.5 ms` in-process on-type indent/dedent & linked editing |
| **Semantic Tokens** | `textDocument/semanticTokens/{full,full/delta,range}` | `semanticTokensProvider` (`full.delta: true`, `range: true`) | Incremental delta and viewport range |
| **Diagnostics** | `textDocument/diagnostic`, `workspace/diagnostic` (plus `publishDiagnostics`) | `diagnosticProvider` (`identifier: "mo-lsp"`, `interFileDependencies: true`, `workspaceDiagnostics: true`) | Pull & push with digest dedup; LSP diagnostic `tags` (`1` Unnecessary, `2` Deprecated) & `"code"` field in modern mode |
| **Completion & Signature Help** | `textDocument/completion`, `completionItem/resolve`, `textDocument/signatureHelp` | `completionProvider` (`resolveProvider: true`, triggers `[".", "("]`), `signatureHelpProvider` (modern adds `retriggerCharacters: [",", ")"]`) | LSP 3.17 `insertTextFormat`, `labelDetails`, `additionalTextEdits`, `tags:[1]`, `commitCharacters`; callable & keyword snippets, lazy bounded auto-import, postfix (`.var/.print/.return/.not/.if/.len`), fuzzy ranking, `P8` module-member completion; UTF-16 `[start, end]` parameter label offsets |
| **Editing & Hints** | `textDocument/{prepareRename,rename,codeAction,inlayHint}`, `inlayHint/resolve` | `renameProvider` (`prepareProvider: true`), `codeActionProvider` (modern lists `codeActionKinds`), `inlayHintProvider` (modern adds `resolveProvider: true`) | 6 new code actions (`source.organizeImports`, auto-import quickfix, implement missing trait methods, `refactor.rewrite` type annotation, `refactor.extract` variable, `source.fixAll`) + exhaustive `match` scaffold; `InlayHintLabelPart[]`, multi-line call params, chained return types & configurable `ownershipHints` |
| **Custom Virtual Docs** | `mo-lsp/virtualDocument` | N/A (custom request) | Serves synthesized `mojoc://` source views |

*(`src/mo_v4/lsp/server.mojo` dispatches 14 notifications + 40 requests = 54 handlers.)*

---

## CLI Contract (`bin/mo-check`)

**Usage**: `mo-check [options] <paths...>`

| Flag | Description |
|---|---|
| `-I <root>` | Add module search root (repeatable) |
| `-D KEY[=VAL]` | Define comptime symbol for `std.sys.defines` (repeatable) |
| `--strict-origins` | Treat unsafe origin erasure / static coercion warnings as errors |
| `--strict-generic-exclusivity` | Enforce strict generic exclusivity (opaque nested origins & assoc origin coverage) |
| `--ignore-incompatible-precompiled-file-errors` | Bypass MPKG version/checksum compatibility checks |
| `--expected-mlir-checksum <hex>` | Override expected MLIR checksum for precompiled files |
| `--disable-prebuilt-packages` | Disable precompiled `.mojoc`/`.mojopkg` package lookup |
| `--disable-builtins` | Disable implicit prelude/builtin imports |
| `--loop-unrolling-warn-threshold <N>` | Comptime loop unrolling warning threshold (default: `65536`) |
| `--max-expr-nesting-depth <N>` | Maximum expression nesting depth in parser (default: `1000`) |
| `--allow-comptime-ffi` | Allow C FFI calls inside the comptime interpreter |
| `--interpreter-libs <path>` | Additional shared library path for comptime FFI (repeatable) |
| `--output-format <human\|json>` | Diagnostic output format (default: `human`) |
| `--target <triple>` | Compilation target triple (e.g., `x86_64-unknown-linux-gnu`, `arm64-apple-darwin`, `nvptx64-nvidia-cuda`, `amdgcn-amd-amdhsa`) |
| `--strict-target-asserts` | Emit errors for failed platform-guard comptime asserts in uncalled bodies |
| `--warnings-as-errors`, `-Werror` | Promote warnings to errors (exit code `1`) |
| `-Wno-error` | Do not promote warnings to errors (last flag wins) |
| `--disable-warnings` | Suppress all warning diagnostics |
| `--enable-lints` | Enable opt-in lint checks |
| `--warn-on-unstable-apis` | Warn on cross-package use of unstable APIs |
| `--diagnose-missing-doc-strings` | Warn on missing or malformed doc strings |
| `--ignore-deprecated=<name>` | Suppress deprecation warning for symbol or `Owner.member` (repeatable) |
| `--max-notes-per-diagnostic=<N>` | Maximum notes shown per diagnostic (default: `10`) |
| `--diagnostic-format <text\|json>` | Diagnostic format (Modular NDJSON when set to `json`) |
| `--use-mlir-diagnostics=<true\|false>` | Toggle MLIR-style diagnostics compatibility flag |
| `--cache-dir <dir>` | BaseImage mmap cache directory (default: `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp`) |
| `-j`, `--jobs <N>` | Parallel worker count (default: `0` = auto) |
| `-h`, `--help`, `--` | Show usage / end of options |

- **Exit Codes**: `0` (clean / help), `1` (check errors, warnings with `-Werror`, or incompatible `--diagnostic-format=json` + `--use-mlir-diagnostics=true`), `2` (CLI parse error or missing/invalid target path / directory scan error).

### JSON Schema v1 (`--output-format json`)

Rendered by `render_json_v1` (`src/mo_v4/base/diag.mojo:631-711`). `summary.files` is included when `files_checked >= 0` (emitted by `bin/mo-check`):

```json
{
  "schema_version": 1,
  "tool": "mo-check",
  "exit_code": 0,
  "summary": { "errors": 0, "warnings": 0, "files": 127 },
  "diagnostics": [
    {
      "id": 0,
      "severity": "error|warning|note",
      "code": "type-mismatch",
      "message": "...",
      "custom_else_message": null,
      "span": { "file": "...", "start_byte": 0, "end_byte": 0, "line": 1, "col": 1 },
      "notes": [{ "span": { "file": "...", "start_byte": 0, "end_byte": 0, "line": 1, "col": 1 }, "message": "..." }]
    }
  ]
}
```

### Modular NDJSON Format (`--diagnostic-format json`)

Rendered by `render_modular_json` (`src/mo_v4/base/diag.mojo:713-850`), one JSON object per line:

```json
{"diagnostic":{"file":"...","fixIts":[{"end":{"column":1,"line":1},"start":{"column":1,"line":1},"text":"..."}],"location":{"column":1,"line":1,"text":"..."},"kind":"error|warning|note","message":"..."}}
```

---

## GitHub Actions CI Workflows

- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml)** (self-contained PR CI — pins `MO_V4_TARGET_CPU: "x86-64-v2"`, triggers on `pull_request` to `main`, `push` to `main`/`v4`, `workflow_dispatch`; zero external git clones):
  - **`lint`** — verifies `pixi.toml` pins `mojo = "==1.3.0"`, runs `lint_v4.py --strict-warnings --skip-codegen` (`7/7` hard checks) and `test_oracles_unit.py`.
  - **`build-and-selfhost`** — builds `bin/mo-check`, `bin/mo-lsp` & `bin/mo-fmt` at `-O3 --Werror`, verifies exact `.opt` stamps, self-hosts `bin/mo-check -Werror -I src -I third_party/perno --output-format json src/mo_v4`, uploads `mo-v4-binaries`.
  - **`unit-tests`** — **8-shard** matrix (`shard: [1, 2, 3, 4, 5, 6, 7, 8]`) running `tools/v4_test.py --shard K/8 --build-jobs 2` with `actions/cache@v4` on `MO_V4_CACHE_DIR`.
  - **`lsp-golden-and-fuzz`** (`needs: [build-and-selfhost]`, `fetch-depth: 25`) — runs `test_lsp_parity.py`, `lsp_diff.py`, live `mojodoc_golden.py` (`mojo doc` vs `test_mojoc_lower`, asserting `missing=0, extra=0`), `test_lifetimes_suite.py --suites tier1_f15,tier1_f16,tier1_f17,tier1_f18`, `run_inc_batch_fuzz.py --smoke --skip-unit`, and `run_grammar_fuzz.py --smoke`.
- **[`.github/workflows/oracles-nightly.yml`](.github/workflows/oracles-nightly.yml)** (external `modular` oracle CI — pins `MO_V4_TARGET_CPU: "x86-64-v2"`, daily `0 6 * * *` UTC + `workflow_dispatch`):
  - **`oracles`** — sparse-checks out `modular/modular` at `mojo/v1.3.0` (`Mojo/stdlib`, `Mojo/test/mojo-parser`, `Mojo/test/mojo-lsp-server`, `Mojo/include/Mojo`, `Mojo/lib`, `max/mojo`, `max/kernels/src`), runs `gen_mojoc_decoders.py --check`, full `lint_v4.py --strict-warnings` (`8/8`), release `-O3 --Werror` build, `lsp_replayer.py --bin bin/mo-lsp`, `run_lit.py` (baseline + `--split-input-file` + `--multi-file-temp-dir`), full 6-suite `test_lifetimes_suite.py`, and `test_kernels_corpus.py --corpora stdlib,max,kernels --strict-zero`.

---

## Verified Wave 5 Metrics & `-O3` Benchmarks

Measured on Linux `x86_64` (`nproc=4`), `Mojo 1.3.0 (421b1046)`, against the release `-O3 --Werror` binaries built on branch `feat/close-remaining-gaps` (`9fee860`, Wave 5 targeted `mojo format`, Fixes 1–4, unit tests & docs; verbatim tables and open-items ledger in [`docs/v4/correctness_delivery.md`](docs/v4/correctness_delivery.md) and [`docs/v4/benchmarks.md`](docs/v4/benchmarks.md)):

- **Release Binaries (`-O3 --Werror`, `0` warnings)**: `bin/mo-check` `11,098,664` B (`sha256: 8c69a318998df643c868511c72579d467c6d3f901088eec7be946aaa9d296837`), `bin/mo-lsp` `13,614,640` B (`sha256: 3a83308ce0dacb959d081a8866bf2a786334a4db1b42965c0ebcc073c4f0e2d8`).
- **Invariants & Codegen**: `lint_v4.py --strict-warnings` **`8 PASS, 0 WARN, 0 HARD FAIL`** (`46/46` `# upstream:` modules / `730` citations, `57` LSP `except` blocks / `0` silent); `gen_mojoc_decoders.py --check` **`OK (9 files match byte-for-byte)`**.
- **Python & Mojo Unit Tests**: `test_oracles_unit.py` **`11/11` PASS** (`0.007s`); Mojo `tools/v4_test.py -j 4 --build-jobs 2` **`39/39` PASS** (`39 HIT, 0 MISS`, `run=7.38s, wall=3.94s`).
- **Self-Host & External Corpora (`0` errors, `0` warnings)**:
  - `src/mo_v4` (`114` files, `2.09s` via `v4_ci.py`): **`errors=0, warnings=0`**.
  - `test_kernels_corpus.py --strict-zero` (`1,050` files): `stdlib` `293` (`0.65s`, **`0e/0w`**), `max` `146` (`0.35s`, **`0e/0w`**), `kernels` `611` (`4.32s`, **`0e/0w`**).
- **LSP Parity, Diff & Fuzz**: `lsp_replayer.py` **`12/12` pass, `0` fail, `1` skip** (`0.33s`); `lsp_diff.py` **`MATCH=13, UNSUPPORTED_UPSTREAM=8, DIVERGE=0, V4_FAIL=0`**; `test_lsp_parity.py` **`8/8` PASS** (`comp 3.14ms`, `dot 3.13ms`, `sig 2.17ms` p50); `run_grammar_fuzz.py --smoke` **`40/40`, `0` crashes**; `run_inc_batch_fuzz.py --smoke --skip-unit` **`0` mismatches (`inc_drift=0, lsp_vs_batch=0`), `0` crashes**.
- **Lit & Lifetimes**: `run_lit.py` baseline **`315/367` (`85.83%`, `fail=52`)** (`runnable_check_diagnostics` `26/27`, `runnable_verify_diagnostics` `109/146`), `--split-input-file` **`23/53` files / `224/419` segs (`53.46%`)**, `--multi-file-temp-dir` **`6/6` files / `7/7` runs (`100%`)** (`0` crashes/invalid JSON/timeouts); `test_lifetimes_suite.py` (6 suites, 65 fixtures) **`0` misclassified deprecated**, `pos_fp=0/27`, `crashes=0`, `match=94/94`, `other=97/137`, `all_oracle=311/380` (`81.8%`), `lifetime_oracle=214/243` (`88.1%`).
- **`mojodoc_golden.py` (`3,498` decls, `missing=0, extra=0`, `SEC_DECL_META=31`, `mov4-base-v9`)**: FULL **`1874/3498` (`53.5735%`)**, `--ignore-meta` **`1874/3498` (`53.5735%`)**, `--ignore-meta --ignore-signature-text` **`1897/3498` (`54.2310%`)** (`packages 50/50`, `modules 203/203`, `traits 47/47`).
- **Self-Contained CI (`tools/v4_ci.py --self-contained --skip-build --skip-unit --release --strict-warnings`)**: **`9 PASS, 0 FAIL, 5 SKIP`** (`20.34s`).

### `-O3` Benchmark Summary (`bench/v4/run_benchmarks.py` — `3 PASS, 5 MISS, 0 SKIP`)

| # | Benchmark | Budget | Status | Final Wave 5 Result (`-O3`, `nproc=4`) | Baseline (`4d38903`) |
|---:|---|---|---|---|---|
| 1 | Cold start (`hello.mojo` / `hello_diag.mojo`) | `<= 50 ms` | **PASS** | `p50=17.165ms` / `15.44ms` (`diags_ok=15/15`, `rss_p50=23.41MiB`) | `26.634ms` / `26.743ms` (`PASS`) |
| 2 | Open `check_body.mojo` (`37,333` LOC) | `full <= 300 ms, vis <= 100 ms` | **MISS** *(full >2×)* | **`visPub p50=89.557ms [PASS]`**, `full p50=1684.098ms [MISS]`, `unch=0.279ms`, `rss_p50=211.273MiB` | `vis=463.433ms`, `full=3371.414ms` |
| 3 | Body keystroke → diags (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** *(p50 >2×)* | `all(24) p50=76.973ms p99=87.691ms` (**`41.9×` faster**) | `p50=3223.285ms p99=3589.837ms` |
| 4 | Transient syntax-error (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** *(>2×)* | `all(24) p50=91.238ms p99=112.227ms` (`err_diags=[2,2,2,2,2]`, **`29.3×` faster**) | `p50=2669.794ms p99=4674.846ms` |
| 5 | Completion / hover / sigHelp under load | `p99 <= 10 ms` | **MISS** *(1.73×)* | `all_load(45) p50=13.267ms p99=17.338ms` (`errs=0`; idle `1.694–2.893ms` p50) | `p50=20.622ms p99=27.262ms` |
| 6 | Batch throughput (`src/mo_v4`, `114` files, `193,666` LOC) | `>= 40K LOC/s/core` | **MISS** *(1.08× / 1.42×)* | `-j 1: 5.249s (36,895/core)`, `-j 4: 1.723s (112,422 LOC/s, 28,106/core)`, `3.05x`, **`0e/0w`** | `-j1 10.644s`, `-j4 4.006s` |
| 7 | Long edit session RSS (`220` edits, `3` files) | `flat +-10%` | **PASS** | `192.91->193.43 MiB` (`+0.27%` drift, `+2.66 KiB/edit`, **`2.33s`**) | `+0.79%`, `97.60s` (`PASS`) |
| 8 | Kernels corpus (`611` files, `642,587` LOC) | `0e, <= 250 MiB, <= 15 s` | **PASS** | **`5.804s`**, **`197.19MiB`**, **`err=0/0w`**, `110,714 LOC/s` `[err:PASS rss:PASS time:PASS]` | `14.683s`, `192.36MiB`, `0e/0w` (`PASS`) |

*(See [`docs/v4/benchmarks.md`](docs/v4/benchmarks.md) for the complete verbatim Wave 5 benchmark tables alongside preserved `4d38903` and historical M7 `12cd44b` records.)*

---

## Documentation

- **Editor Setup & Configuration Guide (`mo-lsp`)**: [`docs/editors.md`](docs/editors.md)
- **Master Plan & Historical v3 Ledger**: [`docs/PLAN.md`](docs/PLAN.md)
- **Language Semantics & Design Blueprint**: [`docs/design/README.md`](docs/design/README.md)
- **v4 Reports & Milestone Index**: [`docs/v4/README.md`](docs/v4/README.md)
- **Correctness & Final Delivery Report**: [`docs/v4/correctness_delivery.md`](docs/v4/correctness_delivery.md)
- **`-O3` Release Benchmarks**: [`docs/v4/benchmarks.md`](docs/v4/benchmarks.md)
