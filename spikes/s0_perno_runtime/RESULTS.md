# S0 `perno` Runtime Spike — Results

> **Historical Milestone Snapshot (S0 Spike, 2026-12-23):** Point-in-time prototype results that informed `src/mo_v4/base/sync.mojo`, `query_db/`, and `lsp/`. Note that `spike_perno.mojo:35` retains a historical v3 `from mo_check.ir.sync import FrozenArc` import (`src/mo_check/` was deleted in v4 and replaced by `src/mo_v4/base/sync.mojo:FrozenArc`). See [`docs/v4/correctness_delivery.md`](../../docs/v4/correctness_delivery.md), [`docs/v4/benchmarks.md`](../../docs/v4/benchmarks.md), and [`README.md`](../../README.md) for current metrics.

Status: **PASS** (0 warnings with `--Werror`, 0 failures, 0 leaks, `open_fds == 0` at both `-O2` and `-O3`)

## Environment

- **Host**: Linux `devbox 6.18.65 #1-DevBox SMP PREEMPT_DYNAMIC x86_64`, `nproc = 4`
- **Mojo**: `Mojo 1.3.0 (421b1046)` (`.pixi/envs/default/bin/mojo`)
- **Perno**: `third_party/perno/` v1.3.2, precompiled at `/tmp/mo_v4_cache/perno.mojoc` (`4,844,840 B`)
- **Source**: [spike_perno.mojo](spike_perno.mojo)

## Build & Run Commands

```bash
CONDA_PREFIX=/home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default \
MODULAR_HOME=/home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default/share/max \
flock /tmp/mo_v4_compile.lock \
  /home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default/bin/mojo build \
  --Werror -O2 -I /tmp/mo_v4_cache -I src \
  spikes/s0_perno_runtime/spike_perno.mojo -o /tmp/spike_perno_o2
# real 32.35s, user 53.26s, sys 7.72s, binary size 920K

CONDA_PREFIX=/home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default \
MODULAR_HOME=/home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default/share/max \
flock /tmp/mo_v4_compile.lock \
  /home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default/bin/mojo build \
  --Werror -O3 -I /tmp/mo_v4_cache -I src \
  spikes/s0_perno_runtime/spike_perno.mojo -o /tmp/spike_perno_o3
# real 31.21s, user 58.07s, sys 1.89s, binary size 904K

/tmp/spike_perno_o2   # exit 0
/tmp/spike_perno_o3   # exit 0
```

## APIs Used

- **`mo_check.ir.sync`** *(historical v3 import in `spike_perno.mojo:35`; deleted in v4 and replaced by `mo_v4.base.sync`)*: `FrozenArc[T]` (immutable `ArcPointer[T]` wrapper exposing `ImmOrigin` accessors, `strong_count()`, `__is__`).
- **Tier 1 (`perno`)**: `AsyncRwLock`, `ComputePool`, `Duration`, `FiberIo`, `IoError`, `IoGroup`, `OneshotChannel`, `Runtime`, `RuntimeConfig`, `StopSource`, `StopToken`, `TaskPriority`, `TimeoutStopGuard`, `oneshot_channel`, `sim_run`.
- **Tier 2 (`perno.spi`)**: `CalibratedClock`, `ComputeCtx`, `CoreShard`, `FiberExecutor`, `IntrusiveOpHeader`, `NoopProactor`, `OneshotSender`, `OpKind`, `ProactorConfig`, `Send`, `SimFaultConfig`, `SimProactor`, `SleepSender`, `SpinLock`, `Sync`, `TimerNode`, `TimingWheel`, `WithStopToken`, `WorkerHandle`, `compute_pool_config`, `join_recurse`.
- **Proactor probe (`perno.proactor.linux_epoll`)**: `LinuxProactorKind`, `probe_linux_proactor_kind`.
- **Threading (`perno.sys.thread`)**: `pthread_self`.

## Verification Summary (Both `-O2` and `-O3`)

| Check | Result | Verified Invariants |
|---|---|---|
| `[S0-0]` Linux proactor probe | PASS | `probe_linux_proactor_kind(ProactorConfig())` -> `IO_URING`; `allow_epoll_fallback=True` -> `IO_URING` (native `io_uring` active on Linux `6.18.65`) |
| `[S0-1]` `FrozenArc[SnapshotData]` sharing | PASS | 256 concurrent chunk reads across 4 `ComputePool` threads, 0 checksum mismatches, `strong_count() == 1` post-exit; zero-copy `OneshotChannel` transfer (`got.arc is orig`, `sc_live == 2`, `sc_after == 1`), `zero_leaks=True`, `open_fds=0` |
| `[S0-2]` `ShardedInterner` & `AsyncRwLock` | PASS | 16 cache-line-aligned (`@align(64)`) shards guarded by `SpinLock`, monotonic non-reused IDs `(shard_id << 24) \| local_id`, 16,000 concurrent ops across 4 threads & 512 keys -> exact ID consistency & full resolve; `AsyncRwLock` 1-shard MT check + fiber-native `io.async_op(lock.write()/read())` ordering `[1, 2, 3]` under `sim_run` |
| `[S0-3]` In-flight query deduplication | PASS | 4 concurrent fibers on key `1001` -> `compute_calls == 1`, `waiter_parks == 3`, `inflight` empty, `leader_tid == waiter_tid` (same OS thread, fiber parked on `OneshotReceiver` via `io.async_op(rx^)`), all 4 return same `FrozenArc` allocation; subsequent hit skips compute (`cache_hits == 1`); leader failure closes `OneshotSender` -> waiter receives `IoError.CANCELED`; 500×2-fiber bench `compute_calls == 500`, `waiter_parks == 500` |
| `[S0-4]` `ComputePool`, `TaskPriority`, `StopSource` | PASS | `parallel_for_chunks` distributes across `3–4` unique OS threads; `parallel_reduce` and recursive `join_recurse` match sequential sum over `65,536` items; hybrid `Runtime[NoopProactor](num_p_shards=2, num_e_workers=2, enable_ecore_offload=True)` runs `LATENCY` and `BACKGROUND` on distinct threads (`p_e_distinct=True`); `StopSource` cancels `spawn_fiber_on_shard` compute loop cleanly (`task_stopped == 1`, `< 5M` iters) and `WithStopToken(SleepSender(10s), tok)` cancels in `< 1s` virtual time |
| `[S0-5]` `SimProactor` debounce & cancel races | PASS | 5-edit LSP burst (t=0,10,20,30,40ms, 50ms debounce) -> `diag_runs=1`, `last_diag_ver=5`, `cancelled_edits=4`, `virtual_now_ns >= 85ms`; direct `TimingWheel` 100 rapid reschedules -> `fired_count=1`, `last_version=100`, `active_count()==0`; 50-seed race stress (with `short_io_pct=60`, `reorder_pct=30`, 49/50/51ms gaps hitting exact deadline boundary) -> `total_diags=118`, `total_cancels=82` (`200/200` conserved), seed `0x51A0_2026` repeat bit-identical, `zero_leaks=True`, `open_fds=0` on all 50 seeds |

## Benchmark Measurements (3 Clean Runs Each)

> Note: Timings for `[S0-1]` parallel reads, `[S0-2]` interners, and `[S0-4]` `steal_ms`/`cancel_ms` include `ComputePool` thread spawn and shutdown overhead inside each section, so occasional 4–50 ms spikes reflect Linux CFS scheduling on the shared 4-vCPU VM.

### `-O2` (3 runs)

| Metric | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| `FrozenArc` parallel_ms (256 reads + pool) | 40.02 ms | 4.81 ms | 7.34 ms | 7.34 ms |
| `FrozenArc` clone+read (`200,000` iters) | 19.75 ns/op | 20.10 ns/op | 21.06 ns/op | 20.10 ns/op |
| `ShardedInterner` 16-shard `SpinLock` (16k ops, 4T + pool) | 2,462.11 ns/op | 391.81 ns/op | 366.48 ns/op | 391.81 ns/op (`2.55 Mops/s`) |
| `AsyncRwLock` 1-shard MT (16k ops, 4T + pool) | 2,000.39 ns/op | 885.45 ns/op | 2,009.69 ns/op | 2,000.39 ns/op |
| `InFlightDedup` 500×2-fiber pairs (`yield_now`) | 2.29 us/pair | 2.47 us/pair | 2.27 us/pair | 2.29 us/pair |
| `ComputePool` unique OS threads (out of 4) | 3 | 4 | 4 | 4 |
| `ComputePool` steal_ms (256 chunks + reduce + recurse + pool) | 5.87 ms | 5.04 ms | 53.66 ms | 5.87 ms |
| `TaskPriority.LATENCY` dispatch p50 / p95 (`n=200`) | 0.21 / 5.02 us | 0.58 / 0.89 us | 0.57 / 0.69 us | 0.57 / 0.89 us |
| `StopSource` cancel iters / wall_ms | 256 / 1.22 ms | 512 / 1.46 ms | 256 / 1.27 ms | 256 / 1.27 ms |
| `SimDebounce` 50 seeds (9.02 sim s) wall_ms | 10.45 ms | 9.88 ms | 10.16 ms | 10.16 ms (`888x` RT) |
| Total spike wall_ms | 139.75 ms | 52.36 ms | 146.65 ms | 139.75 ms |

### `-O3` (3 runs)

| Metric | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| `FrozenArc` parallel_ms (256 reads + pool) | 19.29 ms | 7.69 ms | 5.15 ms | 7.69 ms |
| `FrozenArc` clone+read (`200,000` iters) | 19.45 ns/op | 19.52 ns/op | 19.74 ns/op | 19.52 ns/op |
| `ShardedInterner` 16-shard `SpinLock` (16k ops, 4T + pool) | 419.03 ns/op | 400.88 ns/op | 362.71 ns/op | 400.88 ns/op (`2.49 Mops/s`) |
| `AsyncRwLock` 1-shard MT (16k ops, 4T + pool) | 1,010.02 ns/op | 1,999.66 ns/op | 1,007.52 ns/op | 1,010.02 ns/op |
| `InFlightDedup` 500×2-fiber pairs (`yield_now`) | 2.25 us/pair | 2.42 us/pair | 2.33 us/pair | 2.33 us/pair |
| `ComputePool` unique OS threads (out of 4) | 3 | 4 | 4 | 4 |
| `ComputePool` steal_ms (256 chunks + reduce + recurse + pool) | 5.84 ms | 16.66 ms | 3.22 ms | 5.84 ms |
| `TaskPriority.LATENCY` dispatch p50 / p95 (`n=200`) | 29.79 / 74.56 us | 40.01 / 98.54 us | 0.20 / 0.29 us | 29.79 / 74.56 us |
| `StopSource` cancel iters / wall_ms | 710,144 / 5.86 ms | 1,424,128 / 7.47 ms | 256 / 1.59 ms | 710,144 / 5.86 ms |
| `SimDebounce` 50 seeds (9.02 sim s) wall_ms | 10.21 ms | 10.57 ms | 10.73 ms | 10.57 ms (`853x` RT) |
| Total spike wall_ms | 83.80 ms | 100.25 ms | 54.77 ms | 83.80 ms |

### Key Observation: Bimodal `LATENCY` Dispatch

`compute_with_priority(TaskPriority.LATENCY, ...)` exhibits two clean regimes:
- **Warm/spinning shard**: `p50 = 0.20–0.58 us`, `p95 = 0.29–5.02 us`.
- **Parked/preempted shard (doorbell/condvar wakeup)**: `p50 = 29.79–40.01 us`, `p95 = 74.56–98.54 us`.

Both regimes are orders of magnitude below interactive LSP latency budgets (1–10 ms).

## Exact Mojo 1.3.0 / `perno` Linux Findings & Gotchas

1. **ASAP Destruction vs `unsafe_origin_cast[MutUnsafeUntrackedOrigin]` (Critical — caused SIGSEGV in `Dict::find`)**:
   - In Mojo 1.3.0, taking a raw untracked pointer via `Pointer(to=local).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()` does **not** extend `local`'s lifetime. In an early run, `shared_keys` was destroyed immediately after its last tracked read (`interner.resolve`), so `_rw_chunk` read reused stack memory as `(String.ptr, String.len)` and segfaulted inside `Dict::find`.
   - Likewise, `orig.strong_count()` read after `got.arc.get().checksum` saw `1` instead of `2` because ASAP destruction had already dropped `got`.
   - **Rule for Wave 2/4**: Every local variable exposed via `MutUnsafeUntrackedOrigin` to fibers or worker tasks MUST have **both** a tracked post-join reference (e.g., `assert_equal(len(x), ...)`, `_ = x^`) and an `inlined_assembly["", NoneType, constraints="r,~{memory}", has_side_effect=True](p)` barrier so neither the frontend destructor nor LLVM `-O2`/`-O3` shortens its lifetime.
2. **Closure `{imm x}` Capture Aliasing Across Loop Iterations (Critical — caused empty `Optional` abort)**:
   - Spawning fibers inside a `for` loop with `{imm slot}` aliased the reused loop stack slot so all 4 fibers wrote to `results[3]`, leaving `results[0..2]` as `None`.
   - **Rule for Wave 2/4**: Never use `{imm x}` for loop-varying locals passed to `IoGroup.spawn`. Use explicit by-value `IoGroup.spawn(io, args^, fn)` (as fixed in `_dedup_4way` and `_run_debounce_scenario`) or `{var x}` move/copy capture.
3. **`TimeoutStopGuard` Race Semantics**:
   - Per `perno/core/stop.mojo:725-761`, `_on_timer` only sets `_TSG_TIMED_OUT` when `(_TSG_DONE | _TSG_OUTER_STOPPED) == 0`, while `_on_outer_stop` sets `_TSG_OUTER_STOPPED` whenever `_TSG_DONE == 0`, and `was_outer_stopped()` also checks `_outer_tok.stop_requested()`. Therefore, if an outer stop arrives in the narrow window after the timer fires and before `disarm()`, **both** `was_timed_out()` and `was_outer_stopped()` can be `True`. Debounce callers must handle that boundary tie explicitly (suppress stale diagnostics).
4. **Tier 1 vs Tier 2 Export Placement**:
   - `OneshotChannel` and `oneshot_channel` are in Tier 1 (`perno`), but `OneshotSender`, `SpinLock`, `TimingWheel`, `ComputeCtx`, `join_recurse`, `SleepSender`, `WithStopToken`, `Send`, `Sync`, `compute_pool_config` are in Tier 2 (`perno.spi`).
   - `probe_linux_proactor_kind` / `LinuxProactorKind` are in `perno.proactor.linux_epoll`.
5. **`FrozenArc[T]` Interop with `perno.sync.channels`**:
   - `mo_check.ir.sync.FrozenArc[T]` *(historical v3 import; now `mo_v4.base.sync.FrozenArc[T]`)* did not conform to `perno.spi.Send` / `Sync` (to keep `mo_check.ir` decoupled from `perno`). Sending snapshots through `OneshotChannel` requires a thin wrapper struct conforming to `Copyable, Deinitable, Movable, Send, Sync`.
6. **Mojo 1.3.0 Syntax / `--Werror` Notes**:
   - Multi-statement `lambda` bodies fail to parse; use nested `def` functions.
   - `Dict.pop(key)` / `Dict[key]` raise `DictKeyError[K]`, which does not implicitly convert to `IoError`; catch and map explicitly.
   - `--Werror` flags unused initial assignments (e.g., `var x = 0` unconditionally overwritten in a following block); leave uninitialized (`var x: T`).
   - `not Movable` types (`SpinLock`, `StopSource`, `AsyncRwLock`) cannot be stored directly in `List`; allocate pinned shards via `alloc(Layout[T](length=1))` with `Optional[MutPointer[...]]` array slots (avoiding `unsafe_dangling`).
   - `perno` Linux `io_uring` works natively on Linux `6.18.65` here, so no `PERNO_ALLOW_EPOLL_FALLBACK=1` override is required on this devbox; still keep LD-3 explicit fallback handling for restricted CI containers.

## Recommendations for Wave 2 (`base`, `query_db`) & Wave 4 (`lsp`)

### Wave 2 (`base`, `query_db`)
1. **Use `FrozenArc[T]` + thin `Send` handle** in `query_db` for immutable file/AST/IR snapshots; clone+read overhead is only `~19.5–20.1 ns/op`. Keep a single reusable `SendFrozenArc[T]` adapter in the runtime bridge module (zero dependency from `ir/` to `perno`).
2. **Keep `ShardedInterner` on `SpinLock` (16–64 `@align(64)` shards)** rather than `AsyncRwLock` for short non-blocking critical sections: ~2.5x–5.5x faster under mixed 4-thread contention (`363–401 ns/op` vs `1,008–2,000 ns/op`), and never hold `SpinLock` across fiber suspension points. For zero-copy `StringSpan` resolution without copying under lock, back each shard's `by_id` storage with append-only fixed-size byte pages/slabs instead of `List[String]`.
3. **Use `OneshotChannel` + `io.async_op(rx^)` for single-flight query deduplication**: verified `compute_calls == 1`, zero blocked OS threads, clean `IoError.CANCELED` propagation on sender close, and `~2.3 us/pair` round-trip. Make sure `InFlightQueryCache` drops its `SpinLock` before calling `io.async_op(rx^)` and before waking waiters (`tx^.send` / `tx^.close`).
4. **Reuse a single long-lived `ComputePool` (`Runtime[NoopProactor]`)** per daemon/CLI invocation rather than constructing per query (avoiding repeated thread spawn/teardown overhead seen in benchmark noise).

### Wave 4 (`lsp`)
1. **Model LSP request routing with `TaskPriority`**: run interactive queries (hover, completion, diagnostics for active buffer) on `TaskPriority.LATENCY` P-core shards (`0.2–40 us` dispatch), and background workspace indexing / full-project scans on `TaskPriority.BACKGROUND` with `num_e_workers > 0` (verified distinct thread isolation).
2. **Use `StopSource` + `TimeoutStopGuard` + `WithStopToken` for debounce & superseding cancellation**: deterministic 50-seed `SimProactor` testing runs `~850–890x` faster than real time (`9.02s` simulated in `10.2–10.6 ms`) with `zero_leaks=True` and `open_fds=0`. Always treat `(was_timed_out() and was_outer_stopped())` as cancelled/superseded to eliminate stale-diagnostic races.
3. **Keep a deterministic `sim_run` harness** in LSP integration tests for edit-burst debouncing, cancellation races, and `OneshotChannel` in-flight dedup (reproducible seeds, zero flakes).
4. **Enforce raw-pointer lifetime hygiene**: centralize fiber spawning behind typed helpers using `IoGroup.spawn(io, args^, fn)` and tracked lifetime guards (avoiding ad-hoc `{imm ...}` loop captures and unpinned `MutUnsafeUntrackedOrigin` pointers).
5. **Proactor startup**: `probe_linux_proactor_kind` returns `IO_URING` on this kernel, while `RuntimeConfig(proactor_config=ProactorConfig(allow_epoll_fallback=True))` (or explicit CLI flag) should remain documented for older/seccomp-restricted Linux hosts.
