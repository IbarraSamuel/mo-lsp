# Wave 4 Contracts: `mo_v4.resolve`, `mo_v4.sig`, `mo_v4.engine`, `mo_v4.lsp`, `mo_v4.cli`

> **Historical Milestone Snapshot (Wave 4 Contract, 2026-12-23):** Point-in-time interface contract drafted during Wave 4 bring-up. The `cmd/mo_{check,lsp}_v4_cli.mojo` entrypoints and `bin/mo-{check,lsp}-v4` binaries listed below have since been promoted to `cmd/mo_{check,lsp}_cli.mojo` and `bin/mo-{check,lsp}` after removing legacy v3. See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current state.

Layer DAG (strictly acyclic):
`base` -> `syntax`, `vfs`, `query_db`, `core_ir` -> `mojoc_base` -> `resolve` -> `sig` -> `engine` -> `lsp`, `cli`.
(Keep `cli` independent of `lsp`!)

## Shared Rules
- Every semantic routine in `resolve/` and `sig/` carries `# upstream: Mojo/lib/MojoParser/<File>.cpp:<Function>` traceability comments pointing to `modular` (`mojo/v1.3.0`).
- Zero `mojo_source` vs `mojoc_bytecode` branches outside `mojoc_base/` (consume `FrozenBaseImage` + `ItemTree` through unified `DeclRef`/`ResolvedDecl` handles).
- Never silently give up: return `AnalysisResult[T]` (`Known | Failed | Indeterminate`), check `CancelToken` at query boundaries, and detect cycles in `query_db`.
- Zero `except: pass` in `src/mo_v4/lsp/`.
- Every `mojo build` / `mojo precompile` uses `flock /tmp/mo_v4_compile.lock` (or `tools/v4_test.py` / `tools/v4_build.py`). NEVER use `-O0`.

## `mo_v4.resolve` (`src/mo_v4/resolve/__init__.mojo`)
Upstream: `Mojo/lib/MojoParser/{DeclResolver.cpp,DeclResolution.cpp,ModuleLoader.cpp}`.
- `ScopeKind`: `PRELUDE`, `BASE_MODULE`, `SOURCE_MODULE`, `STRUCT`, `TRAIT`, `EXTENSION`, `LOCAL_BLOCK`.
- `ResolvedSymbol`: `(name: SymId, decl_id: DeclId, source_kind: UInt8, file_id: FileId, base_decl_idx: UInt32, overload_group: List[DeclId])`.
- `ModuleScope`: name -> `List[ResolvedSymbol]` table + re-exports (`__init__.mojo`) + imported module edges + prelude fallback.
- `ResolverContext`: holds `VfsStore` ref, `FrozenBaseImage`, `QueryDb` ref, search roots (`-I`), `ShardedSymInterner`, `ShardedDeclInterner`.
- Queries:
  - `load_module_item_tree(ctx, file_id) -> AnalysisResult[ItemTree]`
  - `module_scope(ctx, module_name) -> AnalysisResult[ModuleScope]` (resolves packages, relative imports `.foo`/`..bar`, `__init__.mojo` re-exports, prelude from `FrozenBaseImage`)
  - `resolve_path(ctx, scope, name) -> AnalysisResult[List[ResolvedSymbol]]` (cycle-detected via `query_db`, gathers overload sets)
  - `lookup_member(ctx, owner_decl_id, member_name) -> AnalysisResult[List[ResolvedSymbol]]`
  - `list_module_files(ctx, path_or_dir) -> List[String]` (sorted deterministic discovery of `.mojo` files)

## `mo_v4.sig` (`src/mo_v4/sig/__init__.mojo`)
Upstream: `Mojo/lib/MojoParser/{Signatures.cpp,SignatureModel.cpp,DeclSignaturePrinter.cpp}`.
- `DeclSignature`: params (`ParamSig`: name, type, default, convention, passing_kind, is_inferred, is_variadic, traits), args (`ArgSig`: name, type, default, convention, passing_kind, is_variadic), return_type, `raises: Bool`, `raises_type`, `where_clauses`, origins/`__accesses`, `is_static`, `is_async`, `is_implicit_conversion`, `is_method`, `owner_name`.
- `StructLayout`: fields (`FieldSig`: name, type, index, has_default), synthesized methods (`@fieldwise_init`, default `__init__`, `__copyinit__`, `__moveinit__`, `__deinit__`), convention (`register_passable`, `register_passable_trivial`, `memory_only`), trait conformances.
- `DeclSignaturePrinter` (`printer.mojo`):
  - Exact upstream display rules matching `mojo 1.3.0`:
    - Preserves type alias names (`'Int'`, NOT `'SIMD[DType.int, 1]'`; `'StringLiteral["hi"]'`, NOT `'StringLiteral'`).
    - Elides synthetic/hidden origin and closure params (`*.T`, `##__mojo_closure_*##`, trailing ABI `ref Error`/`ref None`).
    - Prints conventions (`read`/`mut`/`var`/`out`/`deinit`/`ref`), variadics (`*args`, `**kwargs`), defaults, `raises`, `where`, and `-> None` vs omitted return consistently with `mojo 1.3.0`.
- Queries:
  - `decl_signature(ctx, decl_id) -> AnalysisResult[DeclSignature]`
  - `struct_layout(ctx, decl_id) -> AnalysisResult[StructLayout]`
  - `print_decl_signature(sig) -> String`, `print_type_name(type_store, type_id) -> String`

## `mo_v4.engine` (`src/mo_v4/engine/__init__.mojo`)
- `CheckerConfig`: include_roots (`-I`), defines (`-D`), `strict_origins`, `strict_generic_exclusivity`, `output_format` (`human` | `json`), `target_triple`, `warnings_as_errors`, `allow_comptime_ffi`, `cache_dir`, `jobs`.
- `CheckSummary`: `files_checked`, `errors`, `warnings`, `notes`, `exit_code` (`0`/`1`/`2`), `wall_ms`, `diags`.
- `CheckerEngine`: owns `VfsStore`, `FrozenBaseImage` (auto-loaded/built into `~/.cache/mo-lsp/base_<ver>_<sha>.moimg`!), `QueryDb`, `ResolverContext`, `DiagnosticEngine`.
  - `check_paths(paths, config) -> CheckSummary`: parallel batch execution via `perno` `ComputePool` (`parallel_for`).
  - `check_single_file_text(file_id, text, rev) -> FileDiagnostics`: used by both CLI and LSP!

## `mo_v4.lsp` (`src/mo_v4/lsp/__init__.mojo`)
- `json.mojo`: total zero-abort RFC 8259 JSON parser/writer using pre-sized `List[UInt8]` buffers (zero byte-at-a-time string concat).
- `transport.mojo`: non-blocking `perno` `async_stdin()` / `async_stdout()` (`AsyncPipe`) + `perno.bytes` SIMD `find_crlf_crlf` `Content-Length` framing over `BoundedChannel`.
- `protocol.mojo`: LSP 3.17 structs covering push & pull diagnostics (`textDocument/diagnostic`, `workspace/diagnostic`, `resultId`), semantic tokens (full/delta/range), document/workspace symbols, inlay hints, rename/prepareRename, documentHighlight, foldingRange, selectionRange, codeAction, typeDefinition, implementation, completion + `completionItem/resolve`, `didSave`, `didChangeConfiguration`, dynamic `workspace/didChangeWatchedFiles`, `workDoneProgress`, `-32800 RequestCancelled`, `-32801 ContentModified`.
- `scheduler.mojo`: `perno` `Runtime` priority scheduler (`poll_io_on_heartbeat=True`), `StopSource`/`StopToken` cancellation, adaptive debounce (`75–150 ms`) via `TimingWheel`/`TimeoutStopGuard`, bounded `cancelled_ids`, `SimProactor`-testable core!
- `syntax_features.mojo`: L1 features (hover via `DeclSignaturePrinter`, goto_definition `.mojo` + `mojoc://`, documentSymbol, workspace/symbol, semanticTokens full/delta/range, foldingRange, selectionRange, push + pull diagnostics `resultId`).
- `server.mojo`: live JSON-RPC server loop, per-request raise boundary (zero `except: pass`), `--record-transcript <path>` and `--replay <path>`.

## `mo_v4.cli` (`src/mo_v4/cli/__init__.mojo`) & entrypoints
- `cmd/mo_check_v4_cli.mojo` -> `bin/mo-check-v4`: preserves `bin/mo-check` flags, exit codes (`0`/`1`/`2`), and exact JSON schema v1!
- `cmd/mo_lsp_v4_cli.mojo` -> `bin/mo-lsp-v4`: stdio JSON-RPC LSP server with `--record-transcript`, `--replay`, `--help`.
