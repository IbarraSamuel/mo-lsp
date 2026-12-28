# S0 Spike Results: POSIX `mmap` / `munmap` Zero-Copy Base Image

> **Historical Milestone Snapshot (S0 Spike, 2026-12-23):** Point-in-time prototype results that informed `src/mo_v4/mojoc_base/mmap.mojo` and the `MOV4BASE` image format (now schema salt `mov4-base-v9`, `SEC_DECL_META = 31`). See [`docs/v4/correctness_delivery.md`](../../docs/v4/correctness_delivery.md), [`docs/v4/benchmarks.md`](../../docs/v4/benchmarks.md), and [`README.md`](../../README.md) for current metrics.

- **Date**: 2026-12-23
- **Toolchain**: Mojo `1.3.0 (421b1046)` (`--Werror` at `-O2` and `-O3`, guarded by `flock /tmp/mo_v4_compile.lock`)
- **Host**: `Linux devbox 6.18.65 x86_64`, 4 vCPU `Intel(R) Xeon(R) CPU @ 2.30GHz`, overlay filesystem, THP `always [madvise] never`
- **Source**: [spike_mmap.mojo](spike_mmap.mojo)

## 1. Build & Binary Size

| Mode | Command | Status | Warnings | Binary size |
| --- | --- | --- | --- | --- |
| `-O2` | `flock /tmp/mo_v4_compile.lock mojo build -O2 --Werror spikes/s0_mmap_base/spike_mmap.mojo -o /tmp/spike_mmap_O2` | Pass (`rc=0`) | 0 | `142K` |
| `-O3` | `flock /tmp/mo_v4_compile.lock mojo build -O3 --Werror spikes/s0_mmap_base/spike_mmap.mojo -o /tmp/spike_mmap_O3` | Pass (`rc=0`) | 0 | `139K` |

## 2. Synthetic CoreIR Image Format (`MOJOCIR\0` v1)

Exact file size: **`8,388,608` bytes (`8.00 MiB`)**, little-endian, 64-byte aligned sections, compile-time checked (`comptime assert`) struct layouts:

| Region | Offset | Bytes | Count | Stride / Align | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `ImageHeader` | `0` | `64` | 1 | `64 B` / `<= 8 B` | Magic `MOJOCIR\0`, `schema_version=1`, `flags=1`, `header_size=256`, `section_count=3`, `total_size`, 64-bit checksum |
| `SectionEntry[3]` | `64` | `96` | 3 | `32 B` / `<= 8 B` | Directory entries `(kind, elem_size, offset, byte_len, count)` |
| Reserved directory space | `160` | `96` | — | — | Room for 3 future sections without changing `header_size` |
| `DeclRecords` | `256` | `2,097,152` | `65,536` | `32 B` / `<= 8 B` | `decl_id, kind, name_off, name_len, type_id, parent_id, span_start, span_end` |
| `TypeRecords` | `2,097,408` | `2,097,152` | `65,536` | `32 B` / `<= 8 B` | `type_id, kind, decl_id, name_off, name_len, size_bytes, flags, arity` |
| `StringTable` | `4,194,560` | `4,194,048` | `4,194,048` | `1 B` / `1 B` | `2,109,741` active UTF-8 bytes + zero tail padding to exact 8 MiB |

Checksum: deterministic 4-lane 64-bit XXH64-inspired stripe hash over `[0..32]` and `[40..total_size]` (skipping the checksum field itself), covering both header/directory metadata and all payload bytes.

## 3. Verification & Negative Validation Tests

Both `-O2` and `-O3` binaries passed every functional and rejection test (`rc=0`):

- **Round-trip verification**: `65,536` `DeclRecord`s + `65,536` `TypeRecord`s (**`131,072` records**) checked field-by-field and every variable-length UTF-8 string slice verified byte-for-byte.
- **Zero-copy proof**: asserted `Int(decls.unsafe_ptr()) == base_addr + 256`, `Int(types.unsafe_ptr()) == base_addr + 2,097,408`, `Int(strings.unsafe_ptr()) == base_addr + 4,194,560`.
- **Bounds & lifetime checks**: `get_string` rejected out-of-bounds offset/length with `ERR_STRING_OOB`; `close()` is idempotent (double-close verified); `Span` / `StringSpan` return types use `origin_of(self)` so borrows cannot outlive `MappedCoreImage`.
- **Validation rejection tests (12/12 pass)**:
  1. `missing_file` -> `ERR_OPEN_FAILED(errno=2)` (`ENOENT`)
  2. `empty_0b` -> `ERR_TOO_SMALL(errno=0)`
  3. `truncated_header_16b` -> `ERR_TOO_SMALL(errno=0)`
  4. `bad_magic` -> `ERR_BAD_MAGIC(errno=0)`
  5. `bad_version` -> `ERR_BAD_VERSION(errno=0)`
  6. `bad_flags` -> `ERR_BAD_FLAGS(errno=0)`
  7. `truncated_minus_1b` -> `ERR_SIZE_MISMATCH(errno=0)`
  8. `truncated_header_only_256b` -> `ERR_SIZE_MISMATCH(errno=0)`
  9. `section_unaligned` -> `ERR_SECTION_UNALIGNED(errno=0)`
  10. `section_oob` -> `ERR_SECTION_OOB(errno=0)`
  11. `section_overlap` -> `ERR_SECTION_OOB(errno=0)`
  12. `corrupt_payload_checksum` -> `ERR_CHECKSUM_MISMATCH(errno=0)`

## 4. Latency Benchmarks (`n = 200` iterations, 8 MiB image)

Two runs were captured per optimization level: `--all` (writer ran earlier in-process) and `clean` (fresh `--bench-only` process with no writer buffer). Tail spikes (e.g., 4–19 ms max/p99 on warm runs) reflect concurrent CPU/I/O load from parallel swarm compilation on the shared 4-core VM.

### Open + Header Validation + 100 Random Reads + `munmap`

| Metric | Run | Min | Median | p95 | p99 | Max | Faults (200 iters) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `warm_open_validate` | `-O2 --all` | `12.831 us` | `13.512 us` (`0.014 ms`) | `23.249 us` | `34.081 us` (`0.034 ms`) | `47.780 us` | — |
| `warm_open_validate` | `-O2 clean` | `13.807 us` | `26.715 us` (`0.027 ms`) | `60.338 us` | `118.238 us` (`0.118 ms`) | `133.380 us` | — |
| `warm_open_validate` | `-O3 --all` | `12.842 us` | `13.669 us` (`0.014 ms`) | `25.768 us` | `51.772 us` (`0.052 ms`) | `4.077 ms` | — |
| `warm_open_validate` | `-O3 clean` | `13.062 us` | `13.764 us` (`0.014 ms`) | `26.550 us` | `4.120 ms` | `5.374 ms` | — |
| `warm_100_rand_reads` | `-O2 --all` | `145.001 us` | `158.299 us` (`0.158 ms`) | `227.051 us` | `8.234 ms` | `8.281 ms` | — |
| `warm_100_rand_reads` | `-O2 clean` | `187.543 us` | `257.205 us` (`0.257 ms`) | `427.414 us` | `4.530 ms` | `4.883 ms` | — |
| `warm_100_rand_reads` | `-O3 --all` | `148.430 us` | `159.669 us` (`0.160 ms`) | `338.444 us` | `4.262 ms` | `4.910 ms` | — |
| `warm_100_rand_reads` | `-O3 clean` | `148.843 us` | `158.804 us` (`0.159 ms`) | `269.153 us` | `4.292 ms` | `4.312 ms` | — |
| `warm_total_open_read_unmap` | `-O2 --all` | `186.234 us` | `203.267 us` (`0.203 ms`) | `306.797 us` | `8.289 ms` | `8.339 ms` | `minflt+=15,661`, `majflt+=0` |
| `warm_total_open_read_unmap` | `-O2 clean` | `251.684 us` | `350.314 us` (`0.350 ms`) | `581.478 us` | `4.608 ms` | `4.955 ms` | `minflt+=15,714`, `majflt+=0` |
| `warm_total_open_read_unmap` | `-O3 --all` | `192.865 us` | `205.738 us` (`0.206 ms`) | `421.170 us` | `4.313 ms` | `4.962 ms` | `minflt+=15,781`, `majflt+=0` |
| `warm_total_open_read_unmap` | `-O3 clean` | `191.504 us` | `204.323 us` (`0.204 ms`) | `493.146 us` | `4.379 ms` | `5.598 ms` | `minflt+=15,675`, `majflt+=0` |
| `fadvise_cold_open_validate` | `-O2 --all` | `3.265 ms` | `5.186 ms` | `10.592 ms` | `11.662 ms` | `12.151 ms` | `rc=0`, `majflt+=200/200` |
| `fadvise_cold_open_validate` | `-O2 clean` | `3.402 ms` | `5.344 ms` | `9.356 ms` | `14.007 ms` | `17.718 ms` | `rc=0`, `majflt+=200/200` |
| `fadvise_cold_open_validate` | `-O3 --all` | `3.257 ms` | `4.479 ms` | `7.966 ms` | `12.883 ms` | `16.616 ms` | `rc=0`, `majflt+=200/200` |
| `fadvise_cold_open_validate` | `-O3 clean` | `3.294 ms` | `4.341 ms` | `10.684 ms` | `14.810 ms` | `30.193 ms` | `rc=0`, `majflt+=200/200` |
| `fadvise_cold_total_open_100read_unmap` | `-O2 --all` | `5.282 ms` | `7.213 ms` | `11.705 ms` | `21.189 ms` | `27.319 ms` | `minflt+=15,508`, `majflt+=200` |
| `fadvise_cold_total_open_100read_unmap` | `-O2 clean` | `5.361 ms` | `7.547 ms` | `10.578 ms` | `23.895 ms` | `30.704 ms` | `minflt+=15,543`, `majflt+=200` |
| `fadvise_cold_total_open_100read_unmap` | `-O3 --all` | `5.020 ms` | `6.153 ms` | `8.981 ms` | `17.088 ms` | `20.507 ms` | `minflt+=15,576`, `majflt+=200` |
| `fadvise_cold_total_open_100read_unmap` | `-O3 clean` | `4.743 ms` | `6.184 ms` | `12.822 ms` | `30.790 ms` | `33.066 ms` | `minflt+=15,456`, `majflt+=200` |
| `warm_open_with_full_8mib_checksum` | `-O2 --all` | `1.974 ms` | `3.044 ms` (`2.76 GB/s`) | `10.847 ms` | `19.018 ms` | `20.878 ms` | — |
| `warm_open_with_full_8mib_checksum` | `-O2 clean` | `1.318 ms` | `1.457 ms` (`5.76 GB/s`) | `5.711 ms` | `5.953 ms` | `6.216 ms` | — |
| `warm_open_with_full_8mib_checksum` | `-O3 --all` | `1.322 ms` | `1.594 ms` (`5.26 GB/s`) | `7.795 ms` | `9.837 ms` | `10.691 ms` | — |
| `warm_open_with_full_8mib_checksum` | `-O3 clean` | `1.287 ms` | `1.382 ms` (`6.07 GB/s`) | `2.100 ms` | `2.514 ms` | `6.358 ms` | — |

**Key takeaway vs `<= 5 ms` target**:
- **Warm OS page cache** (normal LSP restarts / repeated CLI invocations): `open + validate` is **`13.5–26.7 us` median** (~185–370× under budget); `open + validate + 100 random reads + munmap` is **`203–350 us` median** (~14–25× under budget). Even eager **full 8 MiB checksum validation** is **`1.38–1.59 ms` median** (`5.26–6.07 GB/s` clean `-O2`/`-O3`), well under `5 ms`.
- **Truly evicted page cache** (`fsync` once + `posix_fadvise(POSIX_FADV_DONTNEED)` before every iteration, verified `rc=0` and `majflt+=200/200`): `open + validate` is **`4.34–5.34 ms` median** (`3.26 ms` min, `11.7–14.8 ms` p99), dominated entirely by the virtualized overlayfs single major page fault (~3.3 ms floor). Local NVMe hardware will be substantially faster, and lazy header validation avoids faulting all 8 MiB up front (only 1 major fault vs faulting the full image).

### Steady-State Random-Access Latency (`500,000` ops, `sink = 14551394084133087511`)

Each op computes `splitmix64`, indexes `DeclRecord[r % 65536]`, chases `TypeRecord[decl.type_id]`, and reads a zero-copy `StringSpan` (either first/mid/last byte `str3` or hashes every byte `strfull`).

| Workload | `-O2 --all` | `-O2 clean` | `-O3 --all` | `-O3 clean` |
| --- | ---: | ---: | ---: | ---: |
| `steady_prng_overhead` | `2.77 ns/op` | `1.94 ns/op` | `2.52 ns/op` | `2.51 ns/op` |
| `steady_rand_decl_type_str3` | `166.36 ns/op` | `32.79 ns/op` | `37.07 ns/op` | `38.17 ns/op` |
| `steady_rand_decl_type_strfull` | `561.56 ns/op` | `185.33 ns/op` | `91.20 ns/op` | `80.29 ns/op` |
| `steady_rand_madv_random` (`str3`) | `215.68 ns/op` | `31.49 ns/op` | `80.14 ns/op` | `29.02 ns/op` |

On quiet runs, zero-copy `DeclRecord -> TypeRecord -> StringSpan` chase takes **`~29–38 ns/op`** (including `~2–2.5 ns` PRNG), and hashing the full variable-length identifier takes **`~80–91 ns/op` at `-O3`**. `MADV_RANDOM` showed a slight benefit on clean runs (`31.49` vs `32.79 ns/op` at `-O2`, `29.02` vs `38.17 ns/op` at `-O3`) once pages are resident; note that `MADV_RANDOM` disables sequential read-ahead if a workload later performs a linear checksum scan.

### Write Time (Synthetic 8 MiB Generation + Full Checksum + POSIX `write`)

- `-O2 --all`: `118.98 ms` | `-O2 --write-only`: `24.04 ms`
- `-O3 --all`: `33.34 ms` | `-O3 --write-only`: `59.49 ms`

## 5. Memory Delta (`/proc/self/statm` & `getrusage`)

### Clean Process (`--rss-probe`, no writer buffer)

| Stage | `-O2` `VmRSS` (delta) | `-O3` `VmRSS` (delta) | `VmSize` delta | Fault delta (`minflt` / `majflt`) |
| --- | ---: | ---: | ---: | --- |
| Baseline | `10,040 KiB` | `10,088 KiB` | — | — |
| After `open + mmap + validate` | `12,088 KiB` (`+2,048 KiB`) | `12,136 KiB` (`+2,048 KiB`) | `+8,192 KiB` | `+1` / `+0` |
| After 100 random reads | `16,184 KiB` (`+6,144 KiB`) | `16,232 KiB` (`+6,144 KiB`) | `+8,192 KiB` | `+3` / `+0` |
| After full 8 MiB checksum | `18,244 KiB` (`+8,204 KiB`) | `18,292 KiB` (`+8,204 KiB`) | `+8,192 KiB` | `+7` / `+0` (`-O2`), `+4` / `+0` (`-O3`) |
| After `munmap` (`close`) | `10,052 KiB` (`+12 KiB`) | `10,100 KiB` (`+12 KiB`) | `+65,536 KiB` | — |

### In-Process Post-Write (`--all`, 4 KiB folio granularity)

| Stage | `-O2` `VmRSS` (delta) | `-O3` `VmRSS` (delta) | `VmSize` delta | Fault delta (`minflt` / `majflt`) |
| --- | ---: | ---: | ---: | --- |
| Baseline | `18,448 KiB` | `18,352 KiB` | — | — |
| After `open + mmap + validate` | `18,512 KiB` (`+64 KiB`) | `18,416 KiB` (`+64 KiB`) | `+8,192 KiB` | `+1` / `+0` |
| After 100 random reads | `23,492 KiB` (`+5,044 KiB`) | `23,244 KiB` (`+4,892 KiB`) | `+8,192 KiB` | `+79` / `+0` (`-O2`), `+77` / `+0` (`-O3`) |
| After full 8 MiB checksum | `26,640 KiB` (`+8,192 KiB`) | `26,544 KiB` (`+8,192 KiB`) | `+8,192 KiB` | `+129` / `+0` |
| After `munmap` (`close`) | `18,448 KiB` (`+0 KiB`) | `18,352 KiB` (`+0 KiB`) | `+0 KiB` | — |

Observations:
- Opening and validating the header never allocates an 8 MiB heap buffer: `VmSize` increases by exact `8,192 KiB`, and only a single fault occurs (`+64 KiB` with Linux `fault_around` on 4 KiB folios in `--all`, or `+2,048 KiB` on the clean `--rss-probe` run, consistent with Linux 6.18 2 MiB large folios in the page cache).
- `munmap` releases the full file-backed mapping (`VmRSS` returns to baseline `+0..+12 KiB`; clean-run `+65,536 KiB` `VmSize` is allocator virtual address reservation, not retained RSS).
- Peak `ru_maxrss` stayed at `18,100–18,116 KiB` in the clean probe even after full 8 MiB checksumming, with zero heap copy of the image bytes.

## 6. Portability & Mojo 1.3.0 Notes

1. **Avoid fragile `struct stat` layouts**: `lseek(fd, 0, SEEK_END)` uses only `SEEK_END = 2` (identical on Linux and macOS) and returns a 64-bit `off_t` with zero struct padding exposure. Guard against `sz < HEADER_SIZE`, `sz > MAX_IMAGE_SIZE`, and `sz < 0` (catches pipes/sockets with `ESPIPE`; directories fail `mmap` with `ENODEV` or `sz` cap). If Wave 3 ever needs `st_ino`/`st_mtime`/`S_ISREG` (e.g., cache staleness validation), reuse `perno.sys.posix.stat_t` / `fstat` rather than duplicating offsets.
2. **OS-divergent flags (verified on Linux via Python `os`/`mmap`)**:
   - Identical on Linux & macOS: `PROT_READ=1`, `PROT_WRITE=2`, `MAP_PRIVATE=2`, `MAP_SHARED=1`, `O_RDONLY=0`, `O_WRONLY=1`, `O_RDWR=2`, `SEEK_SET=0`, `SEEK_CUR=1`, `SEEK_END=2`, `MADV_NORMAL=0`, `MADV_RANDOM=1`, `MADV_SEQUENTIAL=2`, `MADV_WILLNEED=3`, `MAP_FAILED=~UInt(0)`.
   - Divergent: `O_CREAT` (`0x0040` Linux / `0x0200` macOS), `O_TRUNC` (`0x0200` Linux / `0x0400` macOS), `O_CLOEXEC` (`0x00080000` Linux / `0x01000000` macOS), `_SC_PAGESIZE` (`30` Linux / `29` macOS), `ru_maxrss` units (`KiB` Linux / `bytes` macOS). `posix_fadvise` is Linux-only.
3. **Variadic `open` ABI**: Always pass `num_fixed_args=2` to `external_call["open", c_int, num_fixed_args=2](p.as_c_string_span(), flags, mode)` so macOS arm64 stack-passed variadic `mode` matches Linux.
4. **Immediate `close(fd)` after `mmap`**: POSIX guarantees mappings remain valid after closing `fd`. Closing immediately keeps open FD count at `0` per mapped base image in long-running `mo-lsp` sessions.
5. **Mojo 1.3.0 syntax findings (with `--Werror`)**:
   - Non-copyable RAII move constructor syntax is `def __init__(out self, *, deinit move: Self):` (not `__moveinit__`), paired with `def __deinit__(deinit self):`.
   - Raw pointer indexing requires keyword syntax: `ptr[unsafe_offset=i]` (positional `ptr[i]` is rejected).
   - `perf_counter_ns()` returns `Int` (cast explicitly to `UInt64` when storing in `List[UInt64]`).
   - Non-`ImplicitlyCopyable` errors caught in `except err:` require explicit `err.copy()` or move transfer.
   - `Span[T, origin_of(self)]` and `StringSpan[origin_of(self)]` compile cleanly under `--Werror` and bind zero-copy slice lifetimes to the owning `MappedCoreImage`.
   - `std.memory` does not export `memcpy` in Mojo 1.3.0 (not needed for zero-copy reader).

## 7. API Design Recommendations for Wave 3 (`src/mo_v4/mojoc_base/mmap.mojo`)

1. **Split ownership and schema cleanly**:
   - `MmapRegion(Movable)` (non-`Copyable`, `Sendable`-safe for read-only sharing when wrapped in `FrozenArc[MmapRegion]` / `FrozenArc[BaseImage]`): owns `(ptr, len)` with `open_readonly(path)`, `base_addr()`, `length()`, `as_bytes() -> Span[UInt8, origin_of(self)]`, `advise(advice)`, idempotent `close()`, and `__deinit__`.
   - Keep binary format header/directory decoding and section validation in `mojoc_base/image.mojo` (or above `MmapRegion`) so `mmap.mojo` stays small and reusable for any read-only artifact.
2. **Validate eagerly on metadata, lazily on checksum**:
   - On `open()`, always validate: `file_size >= HEADER_SIZE`, `magic`, `schema_version`, `flags` (endianness), `header_size`, `section_count`, exact `total_size == file_size`, 64-byte section alignment, overflow-safe bounds, exact stride (`byte_len == count * elem_size`), unique known section kinds, and pairwise non-overlap. Cost is only `~14 us` warm (1 page touched).
   - Default `verify_checksum=False` on normal LSP open (or run `verify_checksum()` on a background fiber / right after cache build) — eager checksum touches all pages and adds `+1.4–1.6 ms` warm (and much more on cold disk for larger images).
   - Expose both `get_string(off, len) raises ImageError` (safe cold path) and `get_string_unchecked(off, len)` (hot path after load-time range validation over record tables, or validate string refs once at image build time + optional `--verify-base`).
3. **Zero-copy immutable sharing across `perno` tasks**:
   - Wrap the validated `MappedCoreImage` inside `FrozenArc[...]` (read-only `PROT_READ | MAP_PRIVATE`), returning `Span[T, origin_of(self)]` views. Zero locks, zero copies, zero retained FDs.
4. **Atomic image writes & cache invalidation**:
   - Write to `<target>.tmp.<pid>`, `fsync`, then `rename` atomically so readers never observe a truncated file or a torn mapping while a base image is replaced (on POSIX, existing readers keep their old inode mapping safely until `munmap`).
   - Consider `fstat` (`st_dev`, `st_ino`, `st_size`, `st_mtime`) or an embedded source-tree digest in `ImageHeader` to detect stale base images before mapping.
5. **Advisory policy**:
   - Do not set `MADV_RANDOM` before running `verify_checksum()`; apply `MADV_SEQUENTIAL` during checksum/verification scans and `MADV_RANDOM` only afterward for interactive LSP lookup workloads.
