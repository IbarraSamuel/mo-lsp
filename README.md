# mo-lsp (`mo-check`)

A standalone, compiler-grade 6-phase semantic checker for Mojo packages and programs, written in **Mojo `1.3.0`** (pinned to **`==1.3.0`** / build `421b1046` via `https://prefix.dev/max` in [`pixi.toml`](pixi.toml)).

- **Stub-Free `.mojoc` Ingestion**: Decodes precompiled `.mojoc` packages (`MPKG` v1/v2 + `libzstd` FFI + `MLIR24.0.0git` bytecode) directly into the same `DeclArena` used for `.mojo` source files — zero text stubs or hardcoded stdlib interface packs.
- **Zero-`Unknown` Type System**: Every expression resolves to a concrete, symbolic, bottom (`NeverType`), transient contextual (`UValue`), or post-diagnostic poisoned (`ErrorType(DiagId)`) state.
- **Scope Boundary**: `src/mo_check/` implements the standalone 6-phase semantic checker library + CLI (`bin/mo-check`), the v3 incremental Salsa-style `WorkspaceDb` + `LspQueryApi` engine (`hover`, `goto_definition`, `references`, 5-way `completion`, `signature_help`, `diagnostics` across `.mojo` and `.mojoc` targets), **and** the thin stdio JSON-RPC 2.0 LSP server (`src/mo_check/lsp/`, `cmd/mo_lsp_cli.mojo` -> `bin/mo-lsp`). Codegen / LLVM lowering is permanently out of scope.

---

## Quickstart

```bash
# Install the pinned stable Mojo 1.3.0 toolchain
pixi install

# Build bin/mo-check and bin/mo-lsp (default -O2; use --release for -O3)
pixi run build
pixi run build-dev
pixi run build-lsp      # or: bash tools/build.sh --lsp [--dev|--release]

# Run verification suites
pixi run lint           # Static invariants (zero UnknownType, raw_stdlib_strings=0, zero stubs, git hygiene)
pixi run format-check   # Incremental content-hashed mojo format verification
pixi run format         # Format Mojo sources
pixi run test           # Unified test runner (invariants, cached format, 4-shard parallel unit, parallel differential, cached integration)
python3 -B tests/integration/run_lsp_e2e.py   # Live stdio JSON-RPC 2.0 LSP E2E + 64-edit fuzz harness

# Run the checker and LSP server directly (including self-hosting)
./bin/mo-check -I src cmd/mo_check_cli.mojo
./bin/mo-check -I src cmd/mo_lsp_cli.mojo
./bin/mo-check -I src src/mo_check
./bin/mo-check --output-format json path/to/file_or_dir
./bin/mo-lsp --help     # Thin stdio JSON-RPC 2.0 LSP server (ComptimeFFIPolicy.disabled_lsp)
```

---

## CLI Contract (`bin/mo-check`)

**Usage**: `bin/mo-check [options] <paths...>`

| Flag | Description |
|---|---|
| `-I <root>` | Add module search root (repeatable) |
| `-D KEY[=VAL]` | Define comptime symbol for `std.sys.defines` (repeatable) |
| `--strict-origins` | Elevate unsafe origin erasure / comptime static coercion warnings to errors |
| `--strict-generic-exclusivity` | Enforce strict generic exclusivity (opaque nested origins & associated `Origin` conformance coverage) |
| `--ignore-incompatible-precompiled-file-errors` | Bypass `MPKG` version/checksum compatibility checks |
| `--expected-mlir-checksum <hex>` | Override expected MLIR checksum for precompiled `.mojoc` validation |
| `--disable-prebuilt-packages` | Disable precompiled `.mojoc`/`.mojopkg` lookup |
| `--loop-unrolling-warn-threshold <N>` | Comptime loop unrolling warning threshold (default: `65536`) |
| `--max-expr-nesting-depth <N>` | Maximum expression nesting depth in parser (default: `1000`, matching Mojo `1.3.0`) |
| `--allow-comptime-ffi` | Allow C FFI calls inside the comptime evaluator |
| `--interpreter-libs <path>` | Shared library path for comptime FFI (repeatable) |
| `--output-format <human\|json>` | Diagnostic output format (default: `human`) |
| `--target <triple>` | Compilation target triple (e.g., `x86_64-unknown-linux-gnu`, `arm64-apple-darwin`, `nvptx64-nvidia-cuda`, `amdgcn-amd-amdhsa`) |
| `--strict-target-asserts` | Emit errors for failed platform-guard `comptime assert`s in uncalled bodies |
| `--warnings-as-errors` | Treat warnings as errors (exit code `1`) |
| `-h`, `--help`, `--` | Show usage / end of options |

- **Exit Codes**: `0` (0 errors), `1` (syntax/semantic/precompiled check errors, or warnings with `--warnings-as-errors`), `2` (CLI usage or I/O failure).
- **JSON Schema (v1)**:
  ```json
  {
    "schema_version": 1,
    "tool": "mo-check",
    "exit_code": 0,
    "summary": { "errors": 0, "warnings": 0 },
    "diagnostics": [
      {
        "id": 0,
        "severity": "error|warning|note",
        "code": "type-mismatch",
        "message": "...",
        "custom_else_message": null,
        "span": { "file": "...", "start_byte": 0, "end_byte": 0, "line": 1, "col": 1 },
        "notes": []
      }
    ]
  }
  ```

---

## Architecture & Package Layout

`src/mo_check/` is a pure-namespace package directory organized into a strictly **acyclic 15-package DAG** (**135 modules**, **362,226 LOC**, plus the thin CLI/LSP entrypoints `cmd/mo_check_cli.mojo` and `cmd/mo_lsp_cli.mojo`), precompiled per layer with `mojo precompile --namespace mo_check`:

```text
ir  ──┬──▶  diag   ──▶  syntax  ──▶  vfs  ──┐
      └──▶  mojoc  ─────────────────────────┴──▶  loader  ──▶  eval  ──▶  sema  ──▶  lifetimes  ──┬──▶  driver  ──┬──▶  workspace  ──▶  query  ──▶  lsp
                                                                                                  │               └──▶  cli
                                                                                                  └──▶  index   ──────▶  workspace
```

| Package | Modules | LOC | Responsibility |
|---|---:|---:|---|
| `src/mo_check/ir/` | 13 | 14,420 | 13 canonical `UInt32` IDs with 2-bit tier tagging (`TAG_BASE`/`TAG_SIG`/`TAG_LOCAL`), `FrozenArc[T]` & `CancelToken` (`ir/sync.mojo`), `IrArenas`/`FileBodyArena`/`LayeredIrView` (`ir/arenas.mojo`), `StringInterner` (`WellKnownSyms`, 124 pre-interned `SYM_*`), `StdSymbols` (`ir/std_symbols.mojo`, `raw_stdlib_strings=0`), UTF-16 `FileLineIndex` (`ir/line_index.mojo`), zero-`Unknown` `TypeArena` (43 `TypeKind`s, alpha-invariant `OriginAccessSetEntry`), `ParamExprStore` (61 `ParamOpCode`s, 25 `ParamExprNode`s), 5-layer `OriginArena` (14 variants incl. `origin_element`/`witness_origin`, pure `covers_readonly`), `TraitRefArena`/`ConstraintArena`/`ConformanceArena`, `DeclArena`/`ScopeArena`, exhaustive iterative IR DAG transformer (`transform.mojo`) |
| `src/mo_check/diag/` | 4 | 1,385 | Two-pool `DiagnosticEngine` (`committed` + O(1) reclaimed `spec_records`, Rules E1–E4), acyclic AST-scoped `suppress_secondary_cascades` (`StmtErrorRange`, `E-LEX-*` tier 0), deterministic human & JSON renderers, trace helper |
| `src/mo_check/syntax/` | 5 | 10,097 | Mojo `1.3.0` tokens, indentation-aware lexer with col-0 delimiter recovery (`E-LEX-UNCLOSED-DELIM`), `FileAstArena` with 8-byte `LocalSpan`/`CallDelimMeta`/`AttrSpanMeta`/`DeclSubSpans`, completion-safe partial `foo.`/`.<cursor>`/unclosed-call parser & `collect_stmt_error_ranges` |
| `src/mo_check/mojoc/` | 7 | 16,440 | `MPKG` v1/v2 + `libzstd` FFI (streaming & single-shot), `MLIR24.0.0git` bytecode reader (1-byte `MojocOpKind`, evictable raw buffer), deterministic `MojocSchemaProfile` (`v2026_11` / `v2026_12_10` shared by `1.3.0`), `builtin`/`lit`/`kgen`/`pop`/`co`/`interp`/`M`/`debuginfo`/`hlcf` dialect & ODS property decoders, lazy `.mojoc` decl materializer, decode-once `FrozenArc[WorkspaceBase]` & `MojocIndex` (`workspace_base.mojo`) |
| `src/mo_check/vfs/` | 5 | 1,746 | L2 virtual filesystem (`FileSystemProvider`, `OsFileSystem`, `InMemoryFileSystem`, `AnyFileSystem`), immutable `FrozenArc[FileSnapshot]` (cached `FileLineIndex`, `FileAstArena`, `parse_diags`, `import_specs`, `mentioned_syms`, FNV-1a `interface_fingerprint`), `VfsStore` overlay shadowing, and `CancelToken` re-exports |
| `src/mo_check/loader/` | 10 | 29,525 | `ModuleLoader` (`SourcePackage > Precompiled > SourceModule > SourceDir`, **0** raw OS I/O calls via `FileSystemProvider`), `PackageProvider`, unified `.mojo`/`.mojoc` `DeclMaterializer`, `ScopeIndexer`, `ActiveDeclStack`, acyclic `ComptimeEvalBridge` (`loader/bridge_types.mojo`), AST-to-IR signature/origin/type bridges, and `SourceDeclMeta`/`WorkspaceSignatureOverlay`/`BridgeQueryCtx` (`sig_overlay.mojo`) |
| `src/mo_check/eval/` | 28 | 107,243 | `WhereAssumptionSet`-parameterized comptime evaluator (with incremental eq-poison, undo logs, and `EvalBudget` `CancelToken` polling every 256 steps), `PropositionFold` (`%`, `//`, `ceildiv`, intervals, CRT), Stage-1 folding & De Bruijn substitution, decomposed AST DAG walkers (`comptime_dag_{ctrl,ops,sub,attr_alias}.mojo`), 6-sub-struct `ComptimeCFContext` & stack-scoped `EvalQueryCtx` (`query_ctx.mojo`), Phase 2b `SignatureFinalizer` (`sig_finalize.mojo`), `TypeList`/`ParameterList`/`VariadicPack` combinators, `comptime if`/`match`/`for`/`guard`/`assert`, `reflect[T]`, `target_env.mojo`, `comptime_mem.mojo`, and isolated typed `comptime_ffi.mojo` (`ComptimeFFIPolicy`, `FFIArgKind`) |
| `src/mo_check/sema/` | 25 | 137,181 | `SolverContext` (transactional `M4Checkpoint` rollback), `ParamInf`/`ParamMatcher`, nominal/`&`/`Some[Trait]`/`where`/`not`/`__extension` trait solver, unified concrete `FnWitnessMatcher` (`fn_matching.mojo`), 4-tier `OverloadFitness` + `CandidateMatchPlan` (`overload_cand_{state,return}.mojo`), single-pass bidirectional `synthesize`/`check` threaded via concrete `InferHooks` (`infer_core.mojo`, `ExprDest`, `UValue` incl. `unresolved_lambda`, `TryRaiseSet`/`ResolvedTryInfo`, partial `foo.`/`.` completion synthesis), 6 retained `FileTypedInfo` LSP side tables, stack-scoped `InferQueryCtx` (`query_ctx.mojo`), and Phase 5 sealing (`phase5_seal.mojo`) |
| `src/mo_check/lifetimes/` | 15 | 32,405 | Statically read-only (`imm dm` + `Phase5Scratch` in `scratch.mojo`, cancellable) Phase 5: `O(1)`-indexed `SemanticCFG` (`cfg.mojo`), shared `__accesses` contract engine (`place_resolver.mojo`, `access_contract.mojo`, `access_check.mojo`), call-site `ExclusivityChecker`, flow-sensitive `InteriorOriginTracker` & `OriginSubtree`, lifecycle traits & linear `not Deinitable [else "..."]`, field-sensitive `InitBitvectorState` & `DestroyMode`, ASAP `__deinit__`, `enum`/`union` & `MatchCoveringSpace` |
| `src/mo_check/index/` | 4 | 1,695 | L7 LSP semantic indices: laminar O(log N + depth) `SpatialSpanIndex` (`spatial.mojo`, trailing-edge & partial `foo.` aware), per-file `FileSemanticIndex` (`semantic_index.mojo`), and visibility-pruned, mention-filtered, cancellable cross-file `WorkspaceRefIndex` (`ref_index.mojo`) |
| `src/mo_check/driver/` | 2 | 925 | `CheckerConfig`, `CheckResult`, 6-phase checking pipeline (`checker.mojo`) with AST-scoped cascade suppression, chunked Phase 3–5 memory reclamation, & `FileSystemProvider` wiring |
| `src/mo_check/workspace/` | 4 | 1,688 | L8 Salsa-style incremental engine: `WorkspaceDb` (`db.mojo`), `Revision`/`QueryCell[V]`/`FileCheckArtifact`/`diag_digest` (`revision.mojo`), `ReverseDepGraph` + early-cutoff `is_body_only_edit` + `bfs_dirty_closure` (`invalidation.mojo`); 0ms warm `.mojoc` re-decode, incremental == batch diagnostics byte-for-byte |
| `src/mo_check/query/` | 6 | 3,921 | L9 `LspQueryApi` (`lsp_api.mojo`, `types.mojo`, `format.mojo`, `resolve.mojo`, `completion.mojo`): `hover`, `goto_definition` (`.mojo` `name_span` + virtual `mojoc://` URI & stub), `references`, 5-way `completion` (`foo.`, `.enum`, `import`, `kwarg=`, lexical + prelude), `signature_help`, and UTF-16 `diagnostics` with `CancelToken` |
| `src/mo_check/lsp/` | 5 | 2,745 | L10 thin stdio JSON-RPC 2.0 LSP server (`json.mojo`, `transport.mojo`, `protocol.mojo`, `server.mojo`): strictly total zero-abort RFC 8259 JSON parser/writer, `Content-Length` stdio framing, RFC 3986 `file://`/`mojoc://` URIs, UTF-16 incremental `didChange`, `LspServer` event loop over `WorkspaceDb` + `LspQueryApi` with `ComptimeFFIPolicy.disabled_lsp` forced ON (built via `cmd/mo_lsp_cli.mojo` with `MO_CHECK_STRICT_INVARIANTS=False`) |
| `src/mo_check/cli/` | 2 | 810 | Argument parser, file discovery, bounded large-corpus batching (`< 250 MiB` peak RSS), Phase 6 human/JSON CLI frontend (`main.mojo`, independent of `index`/`workspace`/`query`/`lsp`) |

Supporting directories:
- `tools/`: `layer_cache.py` (**15-layer** content-addressed per-layer `mojo precompile --Werror --namespace mo_check` driver), `build.sh` (`-O2` default / `--release` `-O3` / `--dev` / `--lsp` for `bin/mo-lsp` with `MO_CHECK_STRICT_INVARIANTS=False`, `--Werror`, relocatable macOS `@executable_path` rpath, content-hashed LRU binary cache), `run_tests.py` (4-shard DAG-aligned parallel unit runner with `--filter`/`--test-filter`, cached integration, parallel differential)
- `tests/`: `unit/` (**49** Mojo test suites / **793** tests on custom zero-dep `tests/unit/_harness.mojo`), `integration/` (cached corpus parse **812/812**, `.mojoc` decode **6/6**, loader gate, `synthetic_mojoc.py`, live stdio `run_lsp_e2e.py` at **18.32 ms** median warm edit & **64** fuzz edits `0` crashes), `differential/` (`30/30` parallel vs `mojo 1.3.0` with oracle cache), `invariants/` (static linter enforcing `raw_stdlib_strings=0` across all **12** scanned packages, incremental format check, **15/15** harness self-tests incl. `test_layer_dag_is_acyclic_and_ordered`), `e2e/` (4-tier parallel opaque-box CLI suite with serial timing tail, **383/383** PASS across `mostra` `23/23`, `motoml` `25/25`, `mnist_mojo` `10/10`, live `1.3.0` stdlib `293/293`, `T4-CORPUS-MODULAR-MAX` `146/146` `0/0` at `189.08 MiB` RSS, `T4-CORPUS-MODULAR-KERNELS` `611/611` versioned error-budget gate `<= 1,553` at `235.67 MiB` RSS `< 250 MiB`, and self-host `cmd/mo_check_cli.mojo` `1/1`, `cmd/mo_lsp_cli.mojo` `1/1`, & `src/mo_check` **135/135** all `0/0`)

---

## Documentation

- **Design Blueprint**: [`docs/design/README.md`](docs/design/README.md) — concise subsystem specifications (`00-overview.md`–`08-value-semantics-and-lifetimes.md`, `10-worked-traces-and-validation.md`) covering IR contracts, `.mojoc`/MLIR24 schemas, comptime evaluation, generics/variadics, inference/overloads, traits, origins/`__accesses`, lifetimes/sum-types, and worked traces.
- **Master Plan & Parity Ledger**: [`docs/PLAN.md`](docs/PLAN.md) — unified v3 architecture blueprint (incremental VFS/snapshot LSP foundation, pipeline/build modernization, Mojo 1.3 soundness), phased M7–M12 roadmap (including `modular/max` & `kernels` corpora), and consolidated `MOCO-*` / `T2-E1`–`T2-E18` compiler-gap ledger.
- **Historical v1 Reference**: The original v1 `mo-lsp` codebase is preserved on branch `v1` (`53c259b`, parent 1 of merge `291486e`).
