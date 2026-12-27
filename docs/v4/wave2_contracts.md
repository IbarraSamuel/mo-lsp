# Wave 2 Foundation Module Contracts (`src/mo_v4/`)

> **Historical Milestone Snapshot (Wave 2 Contract, 2026-12-23):** Point-in-time interface contract drafted during Wave 2 bring-up. Legacy `tools/layer_cache.py` has since been deleted (use `tools/v4_layer_cache.py`) and `src/mo_check/ir/line_index.mojo` was removed with v3 (now `src/mo_v4/base/line_index.mojo`). See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current state.

All subpackages live under pure-namespace `src/mo_v4/` (NO `src/mo_v4/__init__.mojo`).
Layer order: `base` -> `syntax`, `vfs`, `query_db`.

## Mojo 1.3.0 / `perno` v1.3.2 Gotchas (from S0 spikes)
- Always wrap `mojo build` / `mojo precompile` with `flock /tmp/mo_v4_compile.lock` (or use `python3 tools/v4_test.py` / `tools/v4_layer_cache.py`). NEVER use `-O0`.
- `--Werror` rejects unused initial assignments; use `ptr[unsafe_offset=i]`, `def __init__(out self, *, deinit move: Self):`, `def __deinit__(deinit self):`, explicit `err.copy()` in `except err:`.
- ASAP destruction drops locals exposed via `MutUnsafeUntrackedOrigin`; never leak raw pointers past owning struct lifetime — use tracked `ref[o]` / `ImmPointer` / `FrozenArc[T]`.
- `{imm x}` inside `for` loops aliases reused stack slots across `IoGroup.spawn` fibers; pass loop-varying values by move `IoGroup.spawn(io, args^, fn)`.
- `OneshotSender`, `SpinLock`, `TimingWheel`, `ComputeCtx`, `join_recurse`, `Send`, `Sync` live in `perno.spi`. `Dict.pop`/`Dict[k]` raise `DictKeyError`.

## `mo_v4.base` Public Surface (`src/mo_v4/base/__init__.mojo`)
- `ids.mojo`: `FileId(raw: UInt32)`, `SymId(raw: UInt32)`, `DeclId(raw: UInt32)`, `TypeId(raw: UInt32)`, `TraitId(raw: UInt32)`, `OriginId(raw: UInt32)`, `NodeId(raw: UInt32)`, `DiagId(raw: UInt32)`, `ModuleId(raw: UInt32)`, `ScopeId(raw: UInt32)`, `BodyId(raw: UInt32)`, `ExprId(raw: UInt32)` — all `Copyable, Equatable, Hashable, ImplicitlyCopyable, Movable, RegisterPassable, Writable`, with `INVALID` sentinel (`UInt32.MAX`) and `.is_valid() -> Bool`. `DeclKey(file: FileId, path: List[SymId], disambiguator: UInt32)` with `==`, `hash`.
- `interner.mojo`: `StringInterner` (single-threaded), `ShardedSymInterner` (16 `@align(64)` `SpinLock` shards, monotonic IDs `(shard << 24) | local_id`, append-only, never reused), `ShardedDeclInterner` (`DeclKey <-> DeclId`, 16 shards).
- `sync.mojo`: `FrozenArc[T: Deinitable & Movable]` (immutable `ImmPointer`/`ImmOrigin` accessors, `Send`/`Sync`-safe wrapper for `perno` channels), `CancelToken` (wrapping `perno.core.stop.StopToken` + atomic workspace revision check, `CancelToken.none()`, `is_cancelled() -> Bool`).
- `result.mojo`: `IndeterminateReason` (struct/enum constants: `NONE`, `SYMBOLIC_PARAM`, `FUEL_EXHAUSTED`, `CYCLE`, `UNRESOLVED_IMPORT`, `UPSTREAM_ERROR`, `UNSUPPORTED_OP`, `CANCELLED`), `AnalysisStatus` (`KNOWN`, `FAILED`, `INDETERMINATE`), `AnalysisResult[T: Copyable & Movable]` with `.known(val)`, `.failed(diag_id)`, `.indeterminate(reason)`, `.is_known()`, `.is_failed()`, `.is_indeterminate()`.
- `diag.mojo`: `Severity` (`ERROR`, `WARNING`, `NOTE`), `TextSpan(file_path: String, start_byte: UInt32, end_byte: UInt32, line: UInt32, col: UInt32)`, `DiagNote(message: String, span: TextSpan)`, `Diagnostic(id: DiagId, severity: Severity, code: String, message: String, span: TextSpan, notes: List[DiagNote], depends_on_indeterminate: Bool)`, `DiagnosticEngine` (drops any error with `depends_on_indeterminate == True`, dedups, deterministic sort by `(file, line, col, severity, code, message)`, `render_human() -> String`, `render_json_v1(exit_code: Int) -> String` matching v1 JSON schema in `README.md`).
- `line_index.mojo`: `FileLineIndex` (ported from `src/mo_check/ir/line_index.mojo`, UTF-8 byte <-> 0-based/1-based line/col & UTF-16 LSP positions).
- `persistent_map.mojo`: `PersistentMap[K, V]` and `PersistentVec[T]` (structurally shared immutable/COW containers for speculative inference trials; zero undo logs).
- `arena.mojo`: `BumpArena` (query-local byte/object bump allocator freed wholesale when dropped).
- `hash.mojo`: `fnv1a_64(bytes: Span[UInt8, _]) -> UInt64`, `hash128(bytes: Span[UInt8, _]) -> Tuple[UInt64, UInt64]` (fast deterministic content hashing).
