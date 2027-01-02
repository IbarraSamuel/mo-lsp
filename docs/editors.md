# Editor Setup & Configuration Guide (`mo-lsp`)

`mo-lsp` is a standalone, concurrent stdio JSON-RPC 2.0 Language Server for Mojo `1.3.0`. It supports **zero-config startup**, **O(1) automatic include-root discovery**, **project config files**, and **automatic LSP 3.17 capability negotiation**.

---

## 1. Zero-Config Startup

You do **not** need manual `-I` flags or `--extended-capabilities` for normal editor usage:

1. **Deferred `std.mojoc` / `.moimg` discovery** (`src/mo_v4/lsp/workspace_config.mojo:1982-2030`, `src/mo_v4/mojoc_base/mpkg.mojo:892-968`):
   If a base image was not loaded at process start (for example, a globally installed `mo-lsp` launched from `/` or `$HOME`), `mo-lsp` probes workspace roots during `initialize` / `workspace/didChangeWorkspaceFolders` in this order:
   1. Explicit `stdMojocPath` setting (if set and file exists)
   2. Explicit `mojoPath` setting (`<mojo>/../lib/mojo/std.mojoc`, `<dir>/lib/mojo/std.mojoc`, or `<dir>/bin/mojo`)
   3. `<root>/.pixi/envs/default/lib/mojo/std.mojoc`, then sorted `<root>/.pixi/envs/*/lib/mojo/std.mojoc`
   4. Sorted `<root>/.magic/envs/*/lib/mojo/std.mojoc`
   5. Active environment (`CONDA_PREFIX/lib/mojo/std.mojoc`, local `.pixi/envs/default/lib/mojo/std.mojoc`, or `mojo` found on `PATH` via `<dirname(realpath(mojo))>/../lib/mojo/std.mojoc`)

   The precompiled `.moimg` base image is stored at `$XDG_CACHE_HOME/mo-lsp` (or `~/.cache/mo-lsp`, fallback `/tmp/mo-lsp-cache`) and built atomically under `flock(LOCK_EX)` on a cold miss (reporting `window/workDoneProgress` when the client supports it).

2. **O(1) automatic include roots** (`discover_include_roots_o1`, `src/mo_v4/lsp/workspace_config.mojo:1778-1848`):
   No recursive directory walk runs during `initialize`. For each workspace root, `mo-lsp` inspects only top-level directories and adds (when present and not excluded):
   - `<root>`
   - `<root>/src`
   - `<root>/packages`
   - Direct Mojo package roots under `<root>/third_party/*` (adding `third_party/` when a child contains `__init__.mojo`/`__init__.🔥`, `<child>` when it directly holds `.mojo`/`.🔥` files or subpackages, and `<child>/src` when that holds Mojo packages)

   Hidden/dot directories (including `.git`, `.pixi`, `.magic`, `.cache`) as well as `build`, `dist`, `node_modules`, `__pycache__`, and `target` are skipped.

3. **Automatic LSP 3.17 capability negotiation** (`decode_initialize_client_caps` / `encode_initialize_result`, `src/mo_v4/lsp/protocol.mojo:2307-2474, 3231-3334`):
   - **Real modern editors** (non-empty `clientInfo.name`, any declared modern LSP 3.17 capability, or `--extended-capabilities`) automatically receive all **29 capability keys**, including Call/Type Hierarchy, Code Lens (`resolveProvider: true`), Document Links, Formatting / Range Formatting / On-Type Formatting (`"\n"`, `":"`), Linked Editing Ranges, Inlay Hints (`resolveProvider: true`), `codeActionKinds`, Signature Help `retriggerCharacters: [",", ")"]`, `typeDefinitionProvider`, `workspaceSymbolProvider`, and `workspace.workspaceFolders`.
   - **Bare legacy `initialize` params** (`{}` or `{"capabilities":{}}` with no `clientInfo` and no modern capabilities) receive the exact **18 legacy capability keys** and omit `"code"` in `publishDiagnostics` for byte-order compatibility with Modular's `initialize-params.test`.
   - **`--compat-upstream`** forces the 18-key legacy profile even for modern clients or when `--extended-capabilities` is passed.

---

## 2. Editor Configurations

All examples assume `mo-lsp` is on `PATH` (or replace `"mo-lsp"` with the absolute path to `/path/to/mo-lsp/bin/mo-lsp`). No `-I` or `--extended-capabilities` flags are required.

### 2.1 VS Code

VS Code's built-in client does not bundle a Mojo language definition; use either a Mojo extension that accepts a custom LSP server path or a generic LSP client (via `vscode-languageclient`).

Project settings in `.vscode/settings.json` (note that `mo-lsp` automatically unwraps `"settings"`, `"mo-lsp"`, `"moLsp"`, and `"mojo": { "lsp": ... }` objects):

```json
{
  "mojo.lsp": {
    "inlayHints": {
      "enabled": true,
      "parameterNames": true,
      "inferredTypes": true,
      "chainedTypes": true,
      "ownershipHints": true,
      "multilineCalls": true
    },
    "completion": {
      "snippets": true,
      "autoImport": true,
      "postfix": true,
      "fuzzy": true,
      "maxAutoImportItems": 25
    },
    "diagnostics": {
      "unusedWarnings": true,
      "deprecatedWarnings": true,
      "debounceMs": 75
    },
    "formatting": {
      "enabled": true,
      "onType": true,
      "tabSize": 4,
      "insertSpaces": true
    },
    "codeLens": {
      "enabled": true,
      "references": true,
      "implementations": true,
      "runMain": true,
      "runTests": true
    }
  }
}
```

If configuring a custom `vscode-languageclient` launcher directly:

```ts
const serverOptions = {
  command: "mo-lsp",
  args: ["--stdio"],
};
```

For workspace-local settings shared across editors (VS Code, Neovim, Helix, Zed, Emacs), prefer putting options in `mo-lsp.json` or `[tool.mo-lsp]` inside `pixi.toml` / `mojoproject.toml` (see [Section 4](#4-project-configuration-files)).

### 2.2 Neovim

First register the `.mojo` and `.🔥` filetypes (once in `init.lua`):

```lua
vim.filetype.add({
  extension = {
    mojo = "mojo",
    ["🔥"] = "mojo",
  },
})
```

#### Neovim 0.11+ (`vim.lsp.config` / `vim.lsp.enable`)

```lua
vim.lsp.config("mo_lsp", {
  cmd = { "mo-lsp", "--stdio" },
  filetypes = { "mojo" },
  root_markers = {
    "mo-lsp.json",
    ".mo-lsp.json",
    "pixi.toml",
    "mojoproject.toml",
    "pyproject.toml",
    ".git",
  },
  settings = {
    ["mo-lsp"] = {
      inlayHints = {
        enabled = true,
        ownershipHints = true,
      },
      diagnostics = {
        unusedWarnings = true,
        deprecatedWarnings = true,
      },
      formatting = {
        enabled = true,
        onType = true,
      },
      codeLens = {
        enabled = true,
      },
    },
  },
})

vim.lsp.enable("mo_lsp")
```

Enable inlay hints and code lenses in your `LspAttach` autocmd if desired:

```lua
vim.api.nvim_create_autocmd("LspAttach", {
  callback = function(ev)
    local client = vim.lsp.get_client_by_id(ev.data.client_id)
    if client and client.name == "mo_lsp" then
      if client:supports_method("textDocument/inlayHint") then
        vim.lsp.inlay_hint.enable(true, { bufnr = ev.buf })
      end
      if client:supports_method("textDocument/codeLens") then
        vim.lsp.codelens.refresh({ bufnr = ev.buf })
      end
    end
  end,
})
```

#### Legacy `nvim-lspconfig` (Neovim 0.10 and earlier)

```lua
local lspconfig = require("lspconfig")
local configs = require("lspconfig.configs")

if not configs.mo_lsp then
  configs.mo_lsp = {
    default_config = {
      cmd = { "mo-lsp", "--stdio" },
      filetypes = { "mojo" },
      root_dir = lspconfig.util.root_pattern(
        "mo-lsp.json",
        ".mo-lsp.json",
        "pixi.toml",
        "mojoproject.toml",
        "pyproject.toml",
        ".git"
      ),
      settings = {},
    },
  }
end

lspconfig.mo_lsp.setup({
  settings = {
    ["mo-lsp"] = {
      inlayHints = { enabled = true, ownershipHints = true },
      completion = { autoImport = true, postfix = true, fuzzy = true },
      diagnostics = { unusedWarnings = true, deprecatedWarnings = true },
    },
  },
})
```

### 2.3 Helix

Add to `~/.config/helix/languages.toml`:

```toml
[language-server.mo-lsp]
command = "mo-lsp"
args = ["--stdio"]

[language-server.mo-lsp.config]
inlayHints = { enabled = true, parameterNames = true, inferredTypes = true, ownershipHints = true }
completion = { snippets = true, autoImport = true, postfix = true, fuzzy = true }
diagnostics = { unusedWarnings = true, deprecatedWarnings = true, debounceMs = 75 }
formatting = { enabled = true, onType = true, tabSize = 4, insertSpaces = true }
codeLens = { enabled = true }

[[language]]
name = "mojo"
scope = "source.mojo"
injection-regex = "mojo"
file-types = ["mojo", "🔥"]
roots = ["mo-lsp.json", ".mo-lsp.json", "pixi.toml", "mojoproject.toml", "pyproject.toml", ".git"]
comment-token = "#"
indent = { tab-width = 4, unit = "    " }
language-servers = ["mo-lsp"]
auto-format = true
```

### 2.4 Zed

Add to `~/.config/zed/settings.json`:

```json
{
  "lsp": {
    "mo-lsp": {
      "binary": {
        "path": "mo-lsp",
        "arguments": ["--stdio"]
      },
      "initialization_options": {
        "inlayHints": {
          "enabled": true,
          "ownershipHints": true
        },
        "completion": {
          "snippets": true,
          "autoImport": true,
          "postfix": true,
          "fuzzy": true
        }
      },
      "settings": {
        "diagnostics": {
          "unusedWarnings": true,
          "deprecatedWarnings": true
        },
        "formatting": {
          "enabled": true,
          "onType": true
        },
        "codeLens": {
          "enabled": true
        }
      }
    }
  },
  "languages": {
    "Mojo": {
      "language_servers": ["mo-lsp", "..."],
      "format_on_save": "on",
      "tab_size": 4,
      "hard_tabs": false
    }
  }
}
```

### 2.5 Emacs (`eglot`)

Add to `~/.emacs.d/init.el`:

```elisp
(with-eval-after-load 'eglot
  (add-to-list 'eglot-server-programs
               '(mojo-mode . ("mo-lsp" "--stdio"))))

(setq-default eglot-workspace-configuration
              '(:mo-lsp
                (:inlayHints (:enabled t
                              :parameterNames t
                              :inferredTypes t
                              :chainedTypes t
                              :ownershipHints t
                              :multilineCalls t)
                 :completion (:snippets t
                              :autoImport t
                              :postfix t
                              :fuzzy t
                              :maxAutoImportItems 25)
                 :diagnostics (:unusedWarnings t
                               :deprecatedWarnings t
                               :debounceMs 75)
                 :formatting (:enabled t
                              :onType t
                              :tabSize 4
                              :insertSpaces t)
                 :codeLens (:enabled t
                            :references t
                            :implementations t
                            :runMain t
                            :runTests t))))

;; Optional: auto-start eglot in Mojo buffers (if mojo-mode is installed)
(add-hook 'mojo-mode-hook #'eglot-ensure)
```

---

## 3. CLI Flags

Verified against `src/mo_v4/lsp/server.mojo` and `src/mo_v4/lsp/workspace_config.mojo`:

| Flag | Description |
|---|---|
| `--stdio` | Standard no-op transport flag accepted for editor compatibility |
| `-I <dir>` (or `-I<dir>`) | Add module search root (repeatable; unnecessary for standard layouts thanks to O(1) auto-discovery) |
| `--cache-dir <dir>` | Override `.moimg` BaseImage cache directory (default: `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp`) |
| `--max-workspace-files <N>` | Maximum closed workspace files scanned (server runtime default: `2048`) |
| `--disable-prebuilt-packages` | Disable precompiled `.mojoc`/`.moimg` loading |
| `--extended-capabilities` | Advertise full 29-key modern LSP 3.17 capabilities even for bare `initialize` params (unless `--compat-upstream` is set) |
| `--compat-upstream` | Force legacy 18-key `initialize` response and omit `"code"` in `publishDiagnostics` |
| `--log-level <error\|warn\|info\|debug>` | Filter structured stderr logging by severity (default: `warn`) |
| `--doctor [workspace_dir] [--json]` | Check version, workspace health, capability profile, config file, `std.mojoc`, `.moimg` cache state & mmap latency, `mojo` CLI/formatter path, and auto-discovered include roots; exits `0` when healthy, `1` otherwise |
| `--record-transcript <path>` | Record framed stdio requests for deterministic replay |
| `--replay <path>` | Replay a recorded transcript deterministically |
| `-V`, `--version` | Print `mo-lsp 0.4.0` and exit |
| `-h`, `--help` | Print usage text and exit |

---

## 4. Project Configuration Files

At each workspace root, `load_workspace_config_file` (`src/mo_v4/lsp/workspace_config.mojo:1517-1605`) loads the **first** matching file in this probe order:

1. `mo-lsp.json`
2. `.mo-lsp.json`
3. `pixi.toml` *(only when a `[tool.mo-lsp]` or `[tool.mo-lsp.*]` section exists)*
4. `mojoproject.toml` *(only when a `[tool.mo-lsp]` or `[tool.mo-lsp.*]` section exists)*
5. `pyproject.toml` *(only when a `[tool.mo-lsp]` or `[tool.mo-lsp.*]` section exists)*

### 4.1 JSON Example (`mo-lsp.json` or `.mo-lsp.json`)

Both nested objects and dotted flat keys (`"inlayHints.ownershipHints": false`) are accepted, as are both `camelCase` and `snake_case` names. JSON payloads sent via `initializationOptions` or `workspace/didChangeConfiguration` are also unwrapped if nested inside `"settings"`, `"mo-lsp"`, `"moLsp"`, or `"mojo": { "lsp": ... }`.

```json
{
  "includePaths": ["extra_libs"],
  "excludePaths": ["generated", "scratch"],
  "mojoPath": "",
  "stdMojocPath": "",
  "maxWorkspaceFiles": 2048,
  "inlayHints": {
    "enabled": true,
    "parameterNames": true,
    "inferredTypes": true,
    "chainedTypes": true,
    "ownershipHints": true,
    "multilineCalls": true
  },
  "completion": {
    "snippets": true,
    "autoImport": true,
    "postfix": true,
    "fuzzy": true,
    "maxAutoImportItems": 25
  },
  "diagnostics": {
    "unusedWarnings": true,
    "deprecatedWarnings": true,
    "debounceMs": 75
  },
  "formatting": {
    "enabled": true,
    "onType": true,
    "tabSize": 4,
    "insertSpaces": true,
    "lineLength": 80,
    "quoteStyle": "double",
    "magicTrailingComma": true,
    "backend": "builtin"
  },
  "codeLens": {
    "enabled": true,
    "references": true,
    "implementations": true,
    "runMain": true,
    "runTests": true
  }
}
```

### 4.2 TOML Example (`pixi.toml`, `mojoproject.toml`, or `pyproject.toml`)

```toml
[tool.mo-lsp]
includePaths = ["extra_libs"]
excludePaths = ["generated", "scratch"]
mojoPath = ""
stdMojocPath = ""
maxWorkspaceFiles = 2048

[tool.mo-lsp.inlayHints]
enabled = true
parameterNames = true
inferredTypes = true
chainedTypes = true
ownershipHints = true
multilineCalls = true

[tool.mo-lsp.completion]
snippets = true
autoImport = true
postfix = true
fuzzy = true
maxAutoImportItems = 25

[tool.mo-lsp.diagnostics]
unusedWarnings = true
deprecatedWarnings = true
debounceMs = 75

[tool.mo-lsp.formatting]
enabled = true
onType = true
tabSize = 4
insertSpaces = true
lineLength = 80
quoteStyle = "double"
magicTrailingComma = true
backend = "builtin"

[tool.mo-lsp.codeLens]
enabled = true
references = true
implementations = true
runMain = true
runTests = true
```

*(The `[tool.mo-lsp]` parser uses `motoml` with full TOML 1.1 support, including inline tables, multiline triple-quoted strings, and hex/octal/binary integer literals, while rejecting NUL bytes in keys, strings, and array elements and rejecting non-string array elements.)*

### 4.3 Full Configuration Reference

Verified directly against `src/mo_v4/lsp/workspace_config.mojo:69-73, 126-269, 343-551`:

| Key (`camelCase` / `snake_case`) | Type | Default | Notes |
|---|---|---|---|
| `includePaths` / `include_paths` | `string[]` | `[]` | Extra include roots (relative paths resolve against the workspace root) |
| `excludePaths` / `exclude_paths` | `string[]` | `[]` | Directory/path names excluded from discovery and workspace scanning |
| `mojoPath` / `mojo_path` | `string` | `""` | Executable path (`mojo`/`mblack`), toolchain dir, or command name on `PATH` |
| `stdMojocPath` / `std_mojoc_path` | `string` | `""` | Explicit path to `std.mojoc` |
| `maxWorkspaceFiles` / `max_workspace_files` | `int` | `2048` (runtime default; `512` in standalone `LspRuntimeSettings`) | Maximum closed workspace files scanned; CLI flag overrides config when explicitly passed |
| `inlayHints.enabled` | `bool` | `true` | Master toggle for inlay hints |
| `inlayHints.parameterNames` / `parameter_names` | `bool` | `true` | Argument parameter-name hints |
| `inlayHints.inferredTypes` / `inferred_types` | `bool` | `true` | Inferred variable binding type hints |
| `inlayHints.chainedTypes` / `chained_types` | `bool` | `true` | Chained method-call return type hints |
| `inlayHints.ownershipHints` / `ownership_hints` | `bool` | `true` | Mojo ownership / mutating argument hints (`mut`, `^`) |
| `inlayHints.multilineCalls` / `multiline_calls` | `bool` | `true` | Parameter hints across multi-line calls |
| `completion.snippets` | `bool` | `true` | Callable tabstops and keyword snippets (also requires client `snippetSupport`) |
| `completion.autoImport` / `auto_import` | `bool` | `true` | Unimported workspace & stdlib symbols with `additionalTextEdits` (prefix `>= 2` chars) |
| `completion.postfix` | `bool` | `true` | `.var`, `.print`, `.return`, `.not`, `.if`, `.len` postfix templates |
| `completion.fuzzy` | `bool` | `true` | Subsequence & word-boundary/camelCase/snake_case ranking |
| `completion.maxAutoImportItems` / `max_auto_import_items` | `int` | `25` | Cap on auto-import completion candidates |
| `diagnostics.unusedWarnings` / `unused_warnings` | `bool` | `true` | Unused import/local diagnostics (`tags: [1]`) |
| `diagnostics.deprecatedWarnings` / `deprecated_warnings` | `bool` | `true` | Deprecation diagnostics (`tags: [2]`) |
| `diagnostics.debounceMs` / `debounce_ms` | `int` | `75` | Synced to `LspScheduler.debouncer`; async `didChange` diagnostics currently dispatch immediately via `_AsyncDiagWorker` coalescing to preserve `<= 100 ms` `visPub` latency |
| `formatting.enabled` | `bool` | `true` | Document and range formatting (built-in in-process `mo_v4.fmt` by default; `mblack`/`mojo format` opt-in via `formatting.backend`) |
| `formatting.onType` / `on_type` | `bool` | `true` | In-process auto-indent/dedent on `"\n"` and `":"` |
| `formatting.tabSize` / `tab_size` | `int` | `4` | Default spaces per indent level when not supplied by request `FormattingOptions` |
| `formatting.insertSpaces` / `insert_spaces` | `bool` | `true` | Default spaces vs tabs when not supplied by request `FormattingOptions` |
| `formatting.lineLength` / `line_length` | `int` | `80` | Maximum line width for formatting (config values `<= 0` are ignored with a warning, keeping the prior/default `80`; programmatic `FormatOptions` clamps `<= 0` to `80`) |
| `formatting.quoteStyle` / `quote_style` | `string` | `"double"` | String quote normalization: `"double"`, `"single"`, or `"preserve"` |
| `formatting.magicTrailingComma` / `magic_trailing_comma` | `bool` | `true` | Preserve multiline layout when a trailing comma is present |
| `formatting.backend` | `string` | `"builtin"` | `"builtin"` (in-process `mo_v4.fmt`, no subprocess), `"mblack"` (explicit `mblack`/`mojo format` subprocess escape hatch), or `"auto"` (try `mo_v4.fmt`, fall back to subprocess on non-syntax failure) |
| `codeLens.enabled` | `bool` | `true` | Master toggle for Code Lens |
| `codeLens.references` | `bool` | `true` | Reference-count lenses on non-dunder declarations |
| `codeLens.implementations` | `bool` | `true` | Implementation-count lenses on traits |
| `codeLens.runMain` / `run_main` | `bool` | `true` | `Run` lens (`mo-lsp.run`) on top-level `main` |
| `codeLens.runTests` / `run_tests` | `bool` | `true` | `Run Test` lens (`mo-lsp.test`) on top-level `test_*` functions |

*(When `formatting.backend` is `"builtin"`, `mo-lsp` skips external formatter discovery completely and formats in-process with `mo_v4.fmt` using the document's cached `PARSE_STRUCTURED` CST. When `formatting.backend` is `"mblack"` or `"auto"`, `discover_mojo_formatter` in `src/mo_v4/lsp/formatting.mojo:193-260` checks configured `mojoPath` / sibling `mblack`, discovered workspace `mojo` sibling `mblack`, `mblack` on `PATH`, and configured/discovered `mojo` or `mojo` on `PATH`.)*

### 4.4 Precedence Order

From highest to lowest (`merge_settings_precedence`, `src/mo_v4/lsp/workspace_config.mojo:823-837`):

```text
CLI flags
  > workspace/didChangeConfiguration
  > initializationOptions
  > project config file (mo-lsp.json / .mo-lsp.json / [tool.mo-lsp] in *.toml)
  > auto-detected defaults
```

Only explicitly specified fields override lower layers. In multi-root workspaces, per-folder project config `includePaths` (resolved relative to each folder root) and `excludePaths` are unioned across workspace folders rather than overwritten (`merge_workspace_folder_config`, `src/mo_v4/lsp/workspace_config.mojo:762-820`). Note: `workspace/didChangeConfiguration` overlays partial payloads onto the previous `didChangeConfiguration` layer rather than clearing omitted keys (so omitted keys retain their prior `didChangeConfiguration` override).

---

## 5. Troubleshooting

### Run `--doctor`

Inspect workspace discovery, config parsing, `std.mojoc` resolution, `.moimg` cache state, formatter discovery, and include roots:

```bash
mo-lsp --doctor /path/to/workspace
mo-lsp --doctor /path/to/workspace --json
```

Omit the path to inspect the current working directory. Exit code is `0` when healthy, `1` when unhealthy (missing workspace directory, missing `std.mojoc`, invalid config file, or corrupt `.moimg` cache).

The JSON output includes these 11 fields (plus `cacheError` / `configError` when applicable):
`capabilityProfile`, `configFile`, `healthy`, `includeRoots`, `moimgCachePath`, `moimgCacheState` (`hit` | `miss` | `corrupt` | `error` | `unavailable`), `moimgMmapUs`, `mojoPath`, `stdMojoc`, `version`, `workspace`.

### Enable Debug Logging

Configure your editor to pass `--log-level debug` so `mo-lsp` writes structured `[mo-lsp] level=... method=... id=... detail=...` diagnostics to `stderr` (never interfering with JSON-RPC on `stdout`):

```bash
mo-lsp --stdio --log-level debug
```

Valid levels: `error`, `warn`, `info`, `debug`.

### Common Issues

- **`std.mojoc` not found**: Confirm a `.pixi/envs/*` or `.magic/envs/*` environment exists under the workspace root, or set `stdMojocPath` / `mojoPath` in `mo-lsp.json`.
- **Stale or corrupt `.moimg` cache**: Inspect `$XDG_CACHE_HOME/mo-lsp` (or `~/.cache/mo-lsp`, override with `--cache-dir <dir>`). Deleting the `base_*.moimg` file forces a clean atomic rebuild on next startup.
- **Legacy client / `initialize-params.test` wire format**: Pass `--compat-upstream` to force the 18-key legacy capability object and omit `"code"` in push diagnostics.
- **Using `mblack` / `mojo format` instead of the built-in formatter**: `mo_v4.fmt` (`formatting.backend = "builtin"`) is the default in-process formatter and requires no external binaries. To opt in to the external `mblack`/`mojo format` escape hatch, set `formatting.backend` to `"mblack"` (or `"auto"`) and optionally set `mojoPath` to your Mojo toolchain directory or executable path.
