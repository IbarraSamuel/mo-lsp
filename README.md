# mo-lsp (`mo-check` & `mo-lsp`)

A standalone, compiler-grade semantic checker and concurrent stdio JSON-RPC 2.0 Language Server for Mojo packages and programs, written in **Mojo `1.3.0`** (pinned to **`==1.3.0`** / build `421b1046` via `https://prefix.dev/max` in [`pixi.toml`](pixi.toml) and [`pixi.lock`](pixi.lock)).

**v4 (`src/mo_v4/`) is the sole `mo-lsp` implementation.** Legacy v3 (`src/mo_check/`, v3 `tests/{unit,integration,differential,invariants,e2e}/`, and v3 `tools/{build.sh,layer_cache.py,run_tests.py}`) has been completely removed; v4 is promoted directly to `bin/mo-check` ([`cmd/mo_check_cli.mojo`](cmd/mo_check_cli.mojo)) and `bin/mo-lsp` ([`cmd/mo_lsp_cli.mojo`](cmd/mo_lsp_cli.mojo)).

- **Lossless Green/Red CST & Incremental Reparse**: Indentation-aware lexer and lossless CST (`src/mo_v4/syntax/`) with incremental edit splicing, col-0 unclosed-delimiter recovery, and `ItemTree` summaries.
- **CoreIR & Zero-Copy `mmap` Base Image (`.moimg`)**: Decodes precompiled `.mojoc` archives (`MPKG` v1/v2 + `libzstd` + `MLIR24.0.0git` bytecode) via `.td`-generated decoders (`tools/gen_mojoc_decoders.py`) into the 31-section `MOV4BASE` v1 flat format (schema salt `mov4-base-v8`, incl. `SEC_DECL_META = 31` for deprecation/`since_version` metadata), mmap'd into `FrozenBaseImage` in microseconds. Zero hardcoded stdlib stub tables.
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

# 2. Build bin/mo-check and bin/mo-lsp (-O2 --Werror default; release = -O3 --Werror)
pixi run build          # python3 tools/v4_build.py --all
pixi run build-release  # python3 tools/v4_build.py --all --release
pixi run build-check    # python3 tools/v4_build.py
pixi run build-lsp      # python3 tools/v4_build.py --lsp

# 3. Verify architecture invariants, formatting, unit tests, and self-contained CI
pixi run lint           # python3 tests/v4/invariants/lint_v4.py --strict-warnings
pixi run format-check   # python3 tests/v4/invariants/lint_v4.py --format-check
pixi run format         # mojo format src/mo_v4 cmd tests/v4/unit tests/v4/integration
pixi run test           # python3 tools/v4_test.py (all 39 unit suites, content-addressed cache)
pixi run ci             # python3 tools/v4_ci.py --self-contained

# 4. Run bin/mo-check (incl. self-hosting) and bin/mo-lsp directly
./bin/mo-check -I src -I third_party/perno src/mo_v4
./bin/mo-check -I src -I third_party/perno --output-format json src/mo_v4
./bin/mo-check --diagnostic-format json path/to/file.mojo
./bin/mo-lsp --version
./bin/mo-lsp --help
./bin/mo-lsp --extended-capabilities
```

### Key Tooling Commands

- **`tools/v4_build.py`**: `[--lsp] [--all] [--release] [--force] [--force-layers]`. Always compiles with `-O2 --Werror` or `-O3 --Werror` (never `-O0`) and writes `bin/.mo-check.opt` / `bin/.mo-lsp.opt` stamps.
- **`tools/v4_layer_cache.py`**: Content-addressed per-layer `.mojoc` precompilation cache across the 17 layers (`MO_V4_CACHE_DIR` env override, default `/tmp/mo_v4_cache`).
- **`tools/v4_test.py`**: `[--layers ...] [--filter SUBSTR] [--release] [--force-layers] [--shard K/N] [-j N] [--build-jobs M]`. Features content-addressed test binary caching under `$MO_V4_CACHE_DIR/tests` (keyed independently of runtime env vars like `MO_V4_DUMP_GOLDEN_OUT`), empirical/dependency-weighted LPT `--shard K/N` balancing, and coordinated compile locking for `--build-jobs > 1`.
- **`tools/v4_ci.py`**: `[--self-contained] [--modular-dir DIR] [--skip-build] [--skip-slow] [--skip-unit] [--unit-timeout S] [--unit-shard K/N] [--release] [--bin-check PATH] [--bin-lsp PATH] [--golden PATH] [--golden-candidate PATH] [-j N] [--corpus-jobs N] [--strict-warnings] [--format-check] [--json-out PATH]`. Auto-generates `.cache/std_golden.json` from `mojo doc` if missing in self-contained mode, runs `lint_v4`, `unit_tests`, `mojodoc_golden`, `selfhost_mo_v4`, `lifetimes_suite`, `lsp_parity`, `lsp_diff`, `fuzz_inc_batch`, and `fuzz_grammar`, and adds `corpora`, `lit_suite`, `lsp_replayer`, and full `mojo_parser_*` lifetimes when `MO_V4_MODULAR_DIR` is present without `--self-contained`.
- **`tools/gen_mojoc_decoders.py`**: Generates and drift-checks (`--check`) the 9 dialect/property decoder files under `src/mo_v4/mojoc_base/generated/` from a `modular` checkout containing `Mojo/include/Mojo` and `Mojo/lib`.

---

## Architecture — 17-Layer `src/mo_v4/` Acyclic DAG

Verified via `lint_v4.py --strict-warnings` (`tests/v4/invariants/lint_v4.py`) and `tools/v4_layer_cache.py`: **`17` layers, `113` `.mojo` files, `180,679` LOC (`\n`), `76` cross-layer edges, `0` cycles, `0` order violations**. `cli` has zero dependency on `lsp`, and `interp` has zero dependency on `sema_*`.

| Rank | Layer | `.mojo` Files | LOC | Direct Cross-Layer Deps | Responsibility |
|---:|---|---:|---:|---|---|
| 0 | `base` | 10 | 3,196 | — | Typed `UInt32` IDs, arena/interner, `FileLineIndex`, persistent map, sync primitives, human/JSON v1/Modular NDJSON diagnostics |
| 1 | `syntax` | 8 | 7,991 | `base` | Mojo 1.3.0 lexer, lossless Green/Red CST, incremental reparser, `ItemTree`, AST views |
| 2 | `vfs` | 2 | 1,533 | `base` | `FileSystem` / `OsFileSystem` / `VfsStore` overlays & path-canonicalization caches |
| 3 | `query_db` | 3 | 2,492 | `base` | Incremental query engine & disk cache |
| 4 | `core_ir` | 6 | 5,782 | `base` | CoreIR types/ops/origins/`ParamExprId`/`ParamExprNode`/`ParamExprStore`, `MOV4BASE` v1 31-section flat format (incl. `SEC_DECL_META = 31`) |
| 5 | `mojoc_base` | 16 | 22,205 | `base`, `core_ir` | `MPKG` v1/v2 + `libzstd` + `MLIR24.0.0git` reader, 6 `.td`-generated dialect decoders (9 generated files total under `generated/`), CoreIR lowering, POSIX `mmap` `FrozenBaseImage`, golden dumper |
| 6 | `resolve` | 4 | 4,880 | `base`, `core_ir`, `mojoc_base`, `query_db`, `syntax`, `vfs` | Package precedence, module loader, lexical scopes, import/re-export resolution |
| 7 | `sig` | 5 | 6,915 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve`, `syntax` | Signature model, builder (incl. `img.decl_meta` (`SEC_DECL_META`) metadata), `where` parsing, signature printer |
| 8 | `interp` | 9 | 10,052 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve` | Single CoreIR comptime interpreter, symbolic folding, builtins, instantiation, fail-closed `ComptimeFFIPolicy` |
| 9 | `sema_infer` | 4 | 4,687 | `base`, `core_ir`, `interp` | `InferenceState`, `ParamBinding`, `MetaVar`, `DeferredObligation`, `InferCallResult` |
| 10 | `sema_traits` | 5 | 9,496 | `base`, `core_ir`, `mojoc_base`, `query_db`, `resolve`, `sema_infer`, `sig`, `syntax` | Nominal/`&`/`Some[Trait]`/conditional conformances, constraints, deferral |
| 11 | `sema_overload` | 4 | 4,314 | `base`, `core_ir`, `resolve`, `sema_infer`, `sema_traits`, `sig` | Overload sets, operand matching, 4-tier fitness scoring |
| 12 | `sema_expr` | 13 | 55,457 | `base`, `core_ir`, `interp`, `resolve`, `sema_infer`, `sema_overload`, `sema_traits`, `sig`, `syntax` | `check_body` (`34,822` LOC), `TypedBody`, closures, conversions, decorators, docstrings, linear/origin/match/`where` checks, opt-in lints |
| 13 | `lifetimes` | 10 | 11,329 | `base`, `core_ir`, `sema_expr` | `TypedBody` CFG, `__accesses` contracts, exclusivity, init/deinit, interior origins, match space |
| 14 | `engine` | 3 | 5,945 | `base`, `core_ir`, `interp`, `lifetimes`, `mojoc_base`, `resolve`, `sema_expr`, `sig`, `syntax`, `vfs` | `CheckerEngine` (schema salt `mov4-base-v8`), parallel work-stealing driver, workspace indices |
| 15 | `lsp` | 9 | 23,478 | `base`, `core_ir`, `engine`, `lifetimes`, `mojoc_base`, `resolve`, `sema_expr`, `sema_infer`, `sema_overload`, `sema_traits`, `sig`, `syntax`, `vfs` | Concurrent `perno` LSP server (`0.4.0`), JSON-RPC transport, protocol codec, scheduler, completion, syntax & semantic features |
| 16 | `cli` | 2 | 927 | `engine` | `bin/mo-check` argument parser, path discovery, rendering frontend |
| **Total** | **17 layers** | **113** | **180,679** | **76 edges** | **`0` cycles, `0` order violations** |

---

## LSP Server (`bin/mo-lsp`)

- **Version & Identity**: `MO_LSP_V4_VERSION = "0.4.0"` (`src/mo_v4/lsp/server.mojo:216`); `serverInfo.name = "mojo-lsp-server"` (matching upstream `initialize-params.test`).
- **CLI Flags** (`./bin/mo-lsp --help`):
  - `-I <dir>` — add module search root (repeatable)
  - `--cache-dir <dir>` — override `BaseImage` mmap cache directory (default: `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp`)
  - `--record-transcript <path>` — record framed stdio requests for replay
  - `--replay <path>` — replay recorded transcript deterministically
  - `--disable-prebuilt-packages` — disable precompiled `.mojoc`/`.moimg` loading
  - `--extended-capabilities` — advertise `typeDefinitionProvider: true` and `workspaceSymbolProvider: true`
  - `-V`, `--version` — print `mo-lsp 0.4.0` and exit
  - `-h`, `--help` — print help and exit

### Default vs `--extended-capabilities`

By default, `encode_initialize_result` (`src/mo_v4/lsp/protocol.mojo:1818-1861`) emits **18 capability keys** and omits `typeDefinitionProvider` and `workspaceSymbolProvider` even though both request handlers are implemented. This preserves byte-order compatibility with upstream Modular `Mojo/test/mojo-lsp-server/initialize-params.test`, which asserts `CHECK-NEXT:` directly after `"textDocumentSync"` (when serialized with `json.dumps(..., sort_keys=True)`, any key sorting alphabetically after `"textDocumentSync"` breaks that assertion and drops `lsp_replayer.py` from `12/12` to `11/12`). Pass **`--extended-capabilities`** to advertise all **20 capability keys** for editors that gate Go to Type Definition and Workspace Symbol search on server capabilities.

### Capabilities & Handled Methods Matrix

| Family | Method(s) | Advertised | Notes |
|---|---|---|---|
| **Lifecycle** | `initialize`, `initialized`, `shutdown`, `exit`, `$/cancelRequest`, `$/sync` | N/A (core / custom barrier) | Deterministic shutdown/EOF exit; `$/sync` flushes pending diagnostics |
| **Document Sync** | `textDocument/{didOpen,didChange,didSave,didClose}` | `textDocumentSync`: `change: 2`, `openClose: true`, `save: true` | Incremental UTF-16 edits; `positionEncoding: "utf-16"` |
| **Notebooks** | `notebookDocument/{didOpen,didChange,didSave,didClose}` | `notebookDocumentSync` (`jupyter-notebook` / `mojo` cells) | Cleanly accepted as no-ops (zero error spam) |
| **Workspace Watch/Config** | `workspace/{didChangeWatchedFiles,didChangeConfiguration}` | N/A | Reloads non-open watched files from disk |
| **Navigation** | `textDocument/{hover,definition,implementation,references,documentHighlight}` | `hoverProvider`, `definitionProvider`, `implementationProvider`, `referencesProvider`, `documentHighlightProvider` | Cross-file & `mojoc://` virtual document targets |
| **Extended Navigation** | `textDocument/typeDefinition`, `workspace/symbol` | Default: omitted; `--extended-capabilities`: `true` | Handlers always enabled; opt-in advertisement for `initialize-params.test` |
| **Symbols & Structure** | `textDocument/{documentSymbol,foldingRange,selectionRange}` | `documentSymbolProvider`, `foldingRangeProvider`, `selectionRangeProvider` | CST-backed structural ranges |
| **Semantic Tokens** | `textDocument/semanticTokens/{full,full/delta,range}` | `semanticTokensProvider` (`full.delta: true`, `range: true`) | Incremental delta and viewport range |
| **Diagnostics** | `textDocument/diagnostic`, `workspace/diagnostic` (plus `publishDiagnostics`) | `diagnosticProvider` (`identifier: "mo-lsp"`, `interFileDependencies: true`, `workspaceDiagnostics: true`) | Pull & push with digest dedup |
| **Completion & Help** | `textDocument/completion`, `completionItem/resolve`, `textDocument/signatureHelp` | `completionProvider` (`resolveProvider: true`, triggers `[".", "("]`), `signatureHelpProvider` (triggers `["(", ","]`) | Cross-file imported-member cache |
| **Editing & Hints** | `textDocument/{prepareRename,rename,codeAction,inlayHint}` | `renameProvider` (`prepareProvider: true`), `codeActionProvider`, `inlayHintProvider` | Scoped member/local rename, match/diagnostic code actions |
| **Custom Virtual Docs** | `mo-lsp/virtualDocument` | N/A (custom request) | Serves synthesized `mojoc://` source views |

*(Total dispatched in `src/mo_v4/lsp/server.mojo`: 13 notifications + 26 requests = 39 handlers.)*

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
  "summary": { "errors": 0, "warnings": 0, "files": 113 },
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

- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml)** (self-contained PR CI — triggers on `pull_request` to `main`, `push` to `main`/`v4`, `workflow_dispatch`; zero external git clones):
  - **`lint`** — verifies `pixi.toml` pins `mojo = "==1.3.0"` and runs `lint_v4.py --strict-warnings --skip-codegen` (`7/7` hard checks).
  - **`build-and-selfhost`** — builds `bin/mo-check` & `bin/mo-lsp` at `-O3 --Werror`, verifies exact `.opt` stamps, self-hosts `bin/mo-check -Werror -I src -I third_party/perno --output-format json src/mo_v4`, uploads `mo-v4-binaries`.
  - **`unit-tests`** — **8-shard** matrix (`shard: [1, 2, 3, 4, 5, 6, 7, 8]`) running `tools/v4_test.py --shard K/8 --build-jobs 2` with `actions/cache@v4` on `MO_V4_CACHE_DIR`.
  - **`lsp-golden-and-fuzz`** (`needs: [build-and-selfhost]`, `fetch-depth: 25`) — runs `test_lsp_parity.py`, `lsp_diff.py`, live `mojodoc_golden.py` (`mojo doc` vs `test_mojoc_lower`, asserting `missing=0, extra=0`), `test_lifetimes_suite.py --suites tier1_f15,tier1_f16,tier1_f17,tier1_f18`, `run_inc_batch_fuzz.py --smoke --skip-unit`, and `run_grammar_fuzz.py --smoke`.
- **[`.github/workflows/oracles-nightly.yml`](.github/workflows/oracles-nightly.yml)** (external `modular` oracle CI — daily `0 6 * * *` UTC + `workflow_dispatch`):
  - **`oracles`** — sparse-checks out `modular/modular` at `mojo/v1.3.0` (`Mojo/stdlib`, `Mojo/test/mojo-parser`, `Mojo/test/mojo-lsp-server`, `Mojo/include/Mojo`, `Mojo/lib`, `max/mojo`, `max/kernels/src`), runs `gen_mojoc_decoders.py --check`, full `lint_v4.py --strict-warnings` (`8/8`), release `-O3 --Werror` build, `lsp_replayer.py --bin bin/mo-lsp`, `run_lit.py` (baseline + `--split-input-file` + `--multi-file-temp-dir`), full 6-suite `test_lifetimes_suite.py`, and `test_kernels_corpus.py --corpora stdlib,max,kernels --strict-zero`.

---

## Verified Final Metrics & `-O3` Benchmarks

Measured on Linux `x86_64` (`nproc=4`), `Mojo 1.3.0 (421b1046)`, against the release `-O3 --Werror` working-tree binaries on top of `HEAD = 12cd44b` (WS1–WS4 complete, pre-commit; verbatim result tables and summaries in [`docs/v4/correctness_delivery.md`](docs/v4/correctness_delivery.md) and [`docs/v4/benchmarks.md`](docs/v4/benchmarks.md)):

- **Release Binaries (`-O3 --Werror`, `0` warnings)**: `bin/mo-check` `10,459,696` B (`sha256: a4245a2f97accdb3e22f849ad72f9ee101bffaa1cf6dd255de56c624c67d2926`), `bin/mo-lsp` `12,576,480` B (`sha256: 4938fc878992f400711a09190ddba2c0a34954c90ab60c0b1460f523e15d1161`).
- **Invariants & Codegen**: `lint_v4.py --strict-warnings` **`8 PASS, 0 WARN, 0 HARD FAIL`** (`46/46` `# upstream:` modules / `730` citations, `36` LSP `except` blocks / `0` silent); `gen_mojoc_decoders.py --check` **`OK (9 files match byte-for-byte)`**.
- **Unit Tests**: **`39/39` PASS** (`-O2 --Werror`, `0` warnings; warm `-j 4`: `39 HIT, 0 MISS, build=0.00s, run=9.31s, wall=3.85s`).
- **Self-Host & Zero-FP Corpora**: `src/mo_v4` **`113` files `0e/0w`**; `stdlib` (`293`) + `max` (`146`) + `kernels` (`611`) = **`1,050` files `0e/0w`**.
- **LSP Parity & Replay**: `lsp_replayer.py` **`12/12` pass, `0` fail, `1` skip** (`0.54s`); `lsp_diff.py` **`MATCH=13, UNSUPPORTED_UPSTREAM=8, DIVERGE=0, V4_FAIL=0`**; `test_lsp_parity.py` **`5/5` PASS**.
- **Lit & Lifetimes**: `run_lit.py` baseline **`315/367` (`85.83%`)**, `--split-input-file` **`23/53` files / `224/419` segs (`53.46%`)**, `--multi-file-temp-dir` **`6/6` files / `7/7` runs (`100%`)** (`0` crashes/invalid JSON/timeouts); `test_lifetimes_suite.py` (6 suites, 65 fixtures) **`0` misclassified `"are deprecated"`**, `pos_fp=0/27`, `crashes=0`, `match=94/94`, `other=97/137`, `all_oracle=311/380` (`81.84%`), `lifetime_oracle=214/243` (`88.07%`).
- **`mojodoc_golden.py` (`3,498` decls, `missing=0, extra=0`, `SEC_DECL_META=31`)**: FULL **`1840/3498` (`52.6015%`)**, `--ignore-meta` **`1840/3498` (`52.6015%`)**, `--ignore-meta --ignore-signature-text` **`1863/3498` (`53.259%`)** (`packages 50/50`, `modules 203/203`, `traits 47/47`).
- **Self-Contained CI (`tools/v4_ci.py --self-contained --skip-build --skip-unit --release`)**: **`8 PASS, 0 FAIL, 5 SKIP`** (`35.84s`).

### `-O3` Benchmark Summary (`bench/v4/run_benchmarks.py` — `3 PASS, 5 MISS, 0 SKIP`)

| # | Benchmark | Budget | Status | Result (`-O3`, `nproc=4`) |
|---:|---|---|---|---|
| 1 | Cold start (`hello.mojo` / `hello_diag.mojo`) | `<= 50 ms` | **PASS** | `p50=26.634ms` / `26.743ms` (`diags_ok=15/15`, `rss_p50=23.902MiB`) |
| 2 | Open `check_body.mojo` (`34,822` LOC) | `full <= 300 ms, vis <= 100 ms` | **MISS** | `visPub p50=463.433ms`, `full p50=3371.414ms`, `unch=0.397ms`, `rss_p50=203.898MiB` |
| 3 | Body keystroke → diags (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** | `all(24) p50=3223.285ms p99=3589.837ms` |
| 4 | Transient syntax-error (`check_body.mojo`) | `p50 <= 15 ms, p99 <= 50 ms` | **MISS** | `all(24) p50=2669.794ms p99=4674.846ms` (`err_diags=[10,10,10,10,10]`) |
| 5 | Completion / hover / sigHelp under load | `p99 <= 10 ms` | **MISS** | `all_load(45) p50=20.622ms p99=27.262ms` (`errs=0`; idle `1.909–2.679ms` p50) |
| 6 | Batch throughput (`src/mo_v4`, `113` files, `180,679` LOC) | `>= 40K LOC/s/core` | **MISS** | `-j 1: 10.644s (16,974/core)`, `-j 4: 4.006s (45,103 LOC/s, 11,276/core)`, `2.66x` |
| 7 | Long edit session RSS (`220` edits, `3` files) | `flat +-10%` | **PASS** | `195.18->196.72 MiB` (`+0.79%` drift, `+7.88 KiB/edit`, `97.60s`) |
| 8 | Kernels corpus (`611` files, `642,587` LOC) | `0e, <= 250 MiB, <= 15 s` | **PASS** | `14.683s`, `192.36MiB`, `0e/0w`, `43,765 LOC/s` |

*(Note: benchmarks `#2–#4` moved from removed v3 `infer_stmt.mojo` (`13,504` LOC) to the much larger `src/mo_v4/sema_expr/check_body.mojo` (`34,822` LOC) and `#6` moved from removed `src/mo_check/` to `src/mo_v4/`. See [`docs/v4/benchmarks.md`](docs/v4/benchmarks.md) for the complete verbatim benchmark tables, harness output, and comparison vs historical M7 `12cd44b`.)*

---

## Documentation

- **Master Plan & Historical v3 Ledger**: [`docs/PLAN.md`](docs/PLAN.md)
- **Language Semantics & Design Blueprint**: [`docs/design/README.md`](docs/design/README.md)
- **v4 Reports & Milestone Index**: [`docs/v4/README.md`](docs/v4/README.md)
- **Correctness & Final Delivery Report**: [`docs/v4/correctness_delivery.md`](docs/v4/correctness_delivery.md)
- **`-O3` Release Benchmarks**: [`docs/v4/benchmarks.md`](docs/v4/benchmarks.md)
