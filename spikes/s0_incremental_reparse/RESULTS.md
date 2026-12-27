# S0 Incremental Reparse & Lossless Green/Red CST Spike — Results

> **Historical Milestone Snapshot (S0 Spike, 2026-12-23):** Point-in-time prototype results that informed `src/mo_v4/syntax/`. The `/home/antigravity/deps/modular` path below refers to the local `MO_V4_MODULAR_DIR` sparse-checkout oracle path. See [`docs/v4/correctness_delivery.md`](../../docs/v4/correctness_delivery.md), [`docs/v4/benchmarks.md`](../../docs/v4/benchmarks.md), and [`README.md`](../../README.md) for current metrics.

## 1. Environment & Build Commands

- **Toolchain**: `Mojo 1.3.0 (421b1046)` (`.pixi/envs/default/bin/mojo`)
- **Corpus**: `/home/antigravity/deps/modular/Mojo/stdlib` — **754** `.mojo` files, **7,214,774 bytes** (6.88 MiB), **212,486 lines**
- **Reference**: `/home/antigravity/deps/modular/Mojo/docs/compiler/overviews/LazyParsing.md`
- **Builds (both exit 0, 0 warnings)**:
  - `-O2`: `flock /tmp/mo_v4_compile.lock env CONDA_PREFIX=/home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default MODULAR_HOME=/home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default/share/max /home/antigravity/IbarraSamuel/mo-lsp/.pixi/envs/default/bin/mojo build -O2 --Werror spikes/s0_incremental_reparse/spike_cst.mojo -o spikes/s0_incremental_reparse/spike_cst_o2` (`228K`)
  - `-O3`: same command with `-O3` -> `spikes/s0_incremental_reparse/spike_cst_o3` (`223K`)
- **Note**: `-O0` was not used.

## 2. Prototype Architecture (`spike_cst.mojo`)

- **Immutable Green Tree** (no absolute offsets, no parent pointers):
  - `GreenNode`: `ArcPointer[GreenNodeData]` (`8 B`) — structural sharing on path-copy splice via O(1) refcount copies.
  - `GreenNodeData`: `kind: SyntaxKind`, `flags: UInt16`, `indent_cols: Int16`, `text_len: UInt32`, `children: List[GreenChild]` (`40 B`).
  - `GreenToken`: `kind: SyntaxKind`, `flags: UInt16`, `text_len: UInt32`, `text: String` (`32 B`) — stores exact source bytes including trivia (`tok_ws`, `tok_newline`, `tok_continuation`, `tok_comment`, `tok_skipped_body`, etc.) so `render_green(tree)` is standalone and lossless.
  - `GreenChild`: tagged slot holding `Optional[GreenToken]` or `Optional[GreenNode]` (`72 B`).
  - `RedNode`: ephemeral cursor (`green: GreenNode`, `offset: UInt32`, `child_idx: Int`, `24 B`) computing absolute offsets on demand by summing sibling `text_len`s.
- **Three Parse Modes**:
  - `PARSE_FULL`: full lossless CST with fine-grained tokens & trivia inside every block and statement.
  - `PARSE_LAZY_DECL` (`LazyParsing.md` style): parses top-level and `struct`/`trait`/`class`/`enum`/`__enum`/`union`/`__union`/`__extension` member headers, while skipping `def`/`fn` (and `async def`/`async fn`) bodies as a single `tok_skipped_body` leaf via a tight byte scanner.
  - `PARSE_TOP_SKIP`: skips all top-level declaration and compound bodies as single `tok_skipped_body` leaves.
- **Incremental Indentation-Block Reparse**:
  1. Walks down from `old_root` using Red offset tracking to collect enclosing `SyntaxKind.block` ancestors (allowing pure insertions at column 0 of a `BLOCK`'s first line, validated for indent stability).
  2. Reconstructs only the candidate block text from `render_green(cand_node)` + local edit slice (O(block size), independent of file size).
  3. Validates block-isolation invariants: non-empty with at least one code line, first code line indent unchanged (`== cand_node.indent_cols`), no non-blank (code or comment) line dedented below `expected_indent`, no mixed tab/space indent, no trailing blank line (which would detach to outer scope), trailing newline preserved, `bracket_depth == 0`, no unclosed/mismatched delimiters, no unclosed string/triple-quote/backtick, and no trailing backslash line continuation.
  4. On `PARSE_LAZY_DECL` single `tok_skipped_body` blocks, splices only the updated leaf without re-parsing sibling headers or bodies.
  5. On invariant failure, escalates to the next outer enclosing `BLOCK` (e.g., inner `if` dedent into enclosing `def` body), or falls back to a full-file parse if no enclosing block preserves invariants.
  6. Path-copies ancestors from the spliced block up to `MODULE`, sharing all unchanged sibling `ArcPointer` handles.

## 3. Correctness Verification

All checks passed identically at both `-O2` and `-O3`:

- **Synthetic Edge-Case Suite**: 100% pass — raw strings ending in `\\` (`r"\\"`), escaped quotes (`r"abc\""`), triple single quotes (`'''...'''`), `t`/`f` interpolated strings with nested braces/strings/triple strings, multiline decorators + multiline signatures + backslash line continuations, CRLF + backtick identifiers (`` `in` ``, `` `def` ``), tabs, mixed-indent fallback, unclosed triple quote/paren/dedent-to-col-0/trailing-blank fallbacks, nested dedent escalation to enclosing `def`, unclosed single-line quote, and EOF without trailing newline.
- **Stdlib Lossless Round-Trip (`render_bytes_eq(parse(s), s)`)**:
  - `PARSE_FULL`: **754 / 754 (100.0%)**
  - `PARSE_LAZY_DECL`: **754 / 754 (100.0%)**
  - `PARSE_TOP_SKIP`: **754 / 754 (100.0%)**
- **Stdlib Incremental vs Full Structural + Byte-Exact Verification (`green_equals(inc, full)`)**:
  - Tested across **14 files**: top 12 largest stdlib files (`math.mojo`, `_unicode_lookups.mojo`, `simd.mojo`, `_cpython.mojo`, `string.mojo`, `test_simd.mojo`, `string_span.mojo`, `pointer.mojo`, `dict.mojo`, `_format_float.mojo`, `bench_hash.mojo`, `words.mojo`) + `test/test_utils/cabi_check.mojo` + `std/collections/interval.mojo`.
  - Body + nested `PARSE_FULL` edits: **92 / 92 passed** (`0` unexpected fallbacks).
  - Body `PARSE_LAZY_DECL` edits: **60 / 60 passed** (`0` unexpected fallbacks).
  - Crossing-boundary fallback checks (unclosed `"""`, unclosed `(`, dedent to col 0 on first function block of each file with functions; 13 files × 3): **39 / 39 fell back and matched full parse byte-for-byte**.
  - Nested escalation count on safe interior edits: `0` (escalation path verified by synthetic test `nested_dedent_escalates_to_func`).

## 4. Benchmark Numbers

### 4.1 Full-Corpus Throughput (754 files, 7.21 MB, 212,486 lines)

| Build | `PARSE_FULL` | `PARSE_LAZY_DECL` | `PARSE_TOP_SKIP` |
|---|---|---|---|
| `-O2` | 376.79 ms (18 MiB/s) | 262.01 ms (26 MiB/s, **1.43x**) | 110.25 ms (62 MiB/s, **3.41x**) |
| `-O3` (run 1) | 328.33 ms (20 MiB/s) | 156.61 ms (43 MiB/s, **2.09x**) | 113.07 ms (60 MiB/s, **2.90x**) |
| `-O3` (run 2)* | 859.04 ms (8 MiB/s) | 360.31 ms (19 MiB/s, **2.38x**) | 302.44 ms (22 MiB/s, **2.84x**) |

*\*Run 2 experienced transient host CPU contention from concurrent swarm builds; shown for completeness.*

### 4.2 Per-File Parse & Incremental Edit Latency (30 parse iters, 150 single-block edits/file)

**`-O2` (`spike_cst_o2`)**:

| File (bytes / lines / targets) | Mode | Nodes / Tokens (Skipped) | p50 | p95 | p99 | Avg Reparsed / fb | Speedup |
|---|---|---|---:|---:|---:|---:|---:|
| `std/math/math.mojo` (250,769 B / 7,556 / 147) | `FULL` | 3,555 / 56,452 | 11.33 ms | 22.92 ms | 23.68 ms | — | 1.00x |
| | `LAZY_DECL` | 856 / 11,451 (181, 205,111 B) | 3.66 ms | 7.68 ms | 7.74 ms | — | 3.08x |
| | `TOP_SKIP` | 789 / 11,197 (182, 210,174 B) | 3.44 ms | 7.60 ms | 7.66 ms | — | 3.28x |
| | `INC_FULL` | — | **42.18 us** | 231.90 us | 439.19 us | 1,329 B / 0 | **268.66x** vs full |
| | `INC_LAZY` | — | **14.90 us** | 67.58 us | 110.51 us | 1,329 B / 0 | **760.53x** vs full (246.15x vs lazy) |
| `std/simd.mojo` (149,187 B / 4,472 / 134) | `FULL` | 2,363 / 22,817 | 6.19 ms | 14.16 ms | 15.09 ms | — | 1.00x |
| | `LAZY_DECL` | 922 / 8,547 (169, 106,524 B) | 2.97 ms | 6.77 ms | 8.87 ms | — | 2.08x |
| | `TOP_SKIP` | 200 / 2,267 (24, 135,453 B) | 1.40 ms | 5.41 ms | 5.51 ms | — | 4.40x |
| | `INC_FULL` | — | **29.32 us** | 78.89 us | 147.63 us | 720 B / 0 | **211.27x** vs full |
| | `INC_LAZY` | — | **13.47 us** | 32.47 us | 47.66 us | 731 B / 0 | **459.83x** vs full (220.86x vs lazy) |
| `std/python/_cpython.mojo` (134,017 B / 3,730 / 25) | `FULL` | 1,835 / 19,575 | 4.19 ms | 8.33 ms | 8.49 ms | — | 1.00x |
| | `LAZY_DECL` | 1,157 / 12,248 (160, 68,843 B) | 2.81 ms | 6.93 ms | 6.94 ms | — | 1.48x |
| | `TOP_SKIP` | 288 / 5,683 (22, 107,251 B) | 1.33 ms | 5.39 ms | 5.39 ms | — | 3.14x |
| | `INC_FULL` | — | **29.20 us** | 88.38 us | 645.49 us | 1,105 B / 0 | **143.54x** vs full |
| | `INC_LAZY` | — | **14.60 us** | 61.95 us | 133.34 us | 1,105 B / 0 | **287.01x** vs full (192.99x vs lazy) |
| `std/collections/string/string.mojo` (104,918 B / 3,071 / 48) | `FULL` | 1,580 / 13,214 | 3.33 ms | 13.70 ms | 20.64 ms | — | 1.00x |
| | `LAZY_DECL` | 721 / 5,892 (138, 74,847 B) | 1.84 ms | 5.95 ms | 6.63 ms | — | 1.80x |
| | `TOP_SKIP` | 98 / 909 (17, 100,476 B) | 0.71 ms | 1.26 ms | 1.27 ms | — | 4.65x |
| | `INC_FULL` | — | **30.77 us** | 76.86 us | 287.52 us | 773 B / 0 | **108.26x** vs full |
| | `INC_LAZY` | — | **12.65 us** | 18.36 us | 55.75 us | 773 B / 0 | **263.41x** vs full (146.14x vs lazy) |
| `std/memory/pointer.mojo` (92,177 B / 2,650 / 18) | `FULL` | 672 / 10,522 | 6.16 ms | 10.75 ms | 12.49 ms | — | 1.00x |
| | `LAZY_DECL` | 406 / 6,645 (79, 60,538 B) | 2.84 ms | 7.28 ms | 7.97 ms | — | 2.16x |
| | `TOP_SKIP` | 80 / 1,385 (7, 84,204 B) | 1.15 ms | 5.26 ms | 5.36 ms | — | 5.33x |
| | `INC_FULL` | — | **29.19 us** | 124.23 us | 138.57 us | 1,452 B / 0 | **211.05x** vs full |
| | `INC_LAZY` | — | **12.15 us** | 31.06 us | 40.71 us | 1,452 B / 0 | **506.82x** vs full (233.65x vs lazy) |
| `std/collections/dict.mojo` (82,370 B / 2,479 / 39) | `FULL` | 1,069 / 12,469 | 2.76 ms | 3.70 ms | 3.87 ms | — | 1.00x |
| | `LAZY_DECL` | 508 / 6,877 (96, 47,563 B) | 1.72 ms | 1.83 ms | 1.91 ms | — | 1.60x |
| | `TOP_SKIP` | 58 / 1,081 (10, 75,948 B) | 0.61 ms | 0.78 ms | 0.78 ms | — | 4.47x |
| | `INC_FULL` | — | **31.89 us** | 76.25 us | 111.40 us | 893 B / 0 | **86.76x** vs full |
| | `INC_LAZY` | — | **10.13 us** | 15.43 us | 38.47 us | 893 B / 0 | **273.17x** vs full (170.10x vs lazy) |

**`-O3` (`spike_cst_o3`, clean re-run)**:

| File | Mode | p50 | p95 | p99 | Speedup |
|---|---|---:|---:|---:|---:|
| `std/math/math.mojo` | `FULL` | 10.24 ms | 22.40 ms | 23.31 ms | 1.00x |
| | `LAZY_DECL` | 3.26 ms | 7.40 ms | 7.40 ms | 3.13x |
| | `TOP_SKIP` | 3.08 ms | 7.19 ms | 7.59 ms | 3.32x |
| | `INC_FULL` | **42.65 us** | 241.70 us | 4,107.26 us* | **240.10x** vs full |
| | `INC_LAZY` | **14.96 us** | 50.67 us | 107.77 us | **684.51x** vs full (218.15x vs lazy) |
| `std/simd.mojo` | `FULL` | 5.25 ms | 13.51 ms | 13.69 ms | 1.00x |
| | `LAZY_DECL` | 2.62 ms | 6.76 ms | 6.79 ms | 2.00x |
| | `TOP_SKIP` | 1.15 ms | 5.26 ms | 5.35 ms | 4.55x |
| | `INC_FULL` | **27.03 us** | 79.17 us | 134.55 us | **194.56x** vs full |
| | `INC_LAZY` | **13.34 us** | 28.01 us | 66.50 us | **394.10x** vs full (196.36x vs lazy) |
| `std/python/_cpython.mojo` | `FULL` | 8.18 ms | 12.29 ms | 12.43 ms | 1.00x |
| | `LAZY_DECL` | 2.85 ms | 6.95 ms | 6.98 ms | 2.86x |
| | `TOP_SKIP` | 1.34 ms | 5.42 ms | 5.42 ms | 6.06x |
| | `INC_FULL` | **29.23 us** | 106.11 us | 4,071.33 us* | **279.94x** vs full |
| | `INC_LAZY` | **14.68 us** | 25.56 us | 138.67 us | **557.25x** vs full (194.36x vs lazy) |
| `std/collections/string/string.mojo` | `FULL` | 3.33 ms | 7.44 ms | 7.46 ms | 1.00x |
| | `LAZY_DECL` | 1.83 ms | 5.95 ms | 5.99 ms | 1.82x |
| | `TOP_SKIP` | 0.71 ms | 4.79 ms | 5.26 ms | 4.69x |
| | `INC_FULL` | **30.43 us** | 87.40 us | 279.71 us | **109.75x** vs full |
| | `INC_LAZY` | **12.77 us** | 19.16 us | 50.83 us | **261.36x** vs full (143.50x vs lazy) |
| `std/memory/pointer.mojo` | `FULL` | 2.34 ms | 6.42 ms | 6.42 ms | 1.00x |
| | `LAZY_DECL` | 1.52 ms | 5.61 ms | 5.62 ms | 1.53x |
| | `TOP_SKIP` | 0.61 ms | 1.09 ms | 4.65 ms | 3.79x |
| | `INC_FULL` | **28.96 us** | 123.52 us | 131.02 us | **80.81x** vs full |
| | `INC_LAZY` | **12.17 us** | 32.07 us | 61.72 us | **192.25x** vs full (125.48x vs lazy) |
| `std/collections/dict.mojo` | `FULL` | 2.78 ms | 6.91 ms | 7.50 ms | 1.00x |
| | `LAZY_DECL` | 1.74 ms | 5.80 ms | 5.83 ms | 1.60x |
| | `TOP_SKIP` | 0.61 ms | 4.66 ms | 4.71 ms | 4.56x |
| | `INC_FULL` | **31.96 us** | 65.30 us | 105.91 us | **87.24x** vs full |
| | `INC_LAZY` | **10.17 us** | 15.68 us | 23.17 us | **274.07x** vs full (171.13x vs lazy) |

*\*Occasional ~4.0–4.1 ms single-sample p99 outliers match the host container's ~4 ms scheduling quantum (also observed in `s0_mmap_base`). All `p50` single-block edits finish in **10–43 us**.*

Key takeaways:
- **Incremental `INC_FULL` p50**: **27–43 us** (**81x–269x faster** than full-file parse; avg reparsed **720–1,452 B** vs 82–251 KB files).
- **Incremental `INC_LAZY` p50**: **10–15 us** (**192x–761x faster** than full parse, **125x–246x faster** than full lazy parse).
- **Body-skip `LAZY_DECL` speedup**: **1.5x–3.1x** on large files (skips **51%–82%** of bytes; cuts `math.mojo` from 56,452 tokens to 11,451 tokens, 4.9x fewer tokens).
- **Body-skip `TOP_SKIP` speedup**: **3.1x–6.1x** on large files (skips **80%–96%** of bytes; `math.mojo` 3.08 ms, `dict.mojo` 0.61 ms).

## 5. Stdlib Edge-Case Audit (754 files)

| Construct | Stdlib Files | Examples / Notes |
|---|---:|---|
| Backtick identifiers (`` `...` ``) | **465** | Very common (keyword escaping & MLIR dialect ops). Never enter string/comment scanning inside backticks. |
| Triple double-quoted strings (`"""..."""`) | **416** | Dominant multiline construct; may contain fake `def`/`struct` headers, `#`, brackets, and ASCII art `\\`. |
| Decorators (`@...`, excl. `@=`) | **314** | Must stay grouped inside `DECL_ITEM`'s `HEADER` (including multiline `@dec(...)`). |
| Non-ASCII UTF-8 bytes | **97** | Byte-indexed UTF-8 slicing handles all 97 files losslessly; non-ASCII outside strings/comments emits `tok_error` losslessly. |
| `t"..."` template strings | **79** | Mojo 1.3.0 interpolated template strings (e.g., `t"#include {header}\n"` in `test/test_utils/cabi_check.mojo`). Must parse nested `{...}`, `{{`/`}}`, nested quotes, and format specs. |
| `b"..."` bytes strings | **50** | Handled via prefix table. |
| Raw strings (`r"..."` / `R"..."`) | **37** | **2 files** (`std/collections/string/string.mojo`, `std/collections/string/string_span.mojo`) contain `r"\\"` — backslash must still escape `"` and `\` during lexing! |
| `f"..."` strings | **23** | Same interpolation scanner as `t"..."`. |
| `__enum` / `enum` | **6** | Type-level declarations whose member headers must be scanned in `LAZY_DECL`. |
| `__extension` | **4** | Extension blocks with member methods (same treatment as `struct`/`trait`). |
| Backslash + EOL (`\\\n`) | **4** | Mostly inside docstrings/ASCII trees (`std/collections/interval.mojo`, `benchmarks/math/bench_floordiv.mojo`); **1 file** (`test/test_utils/cabi_check.mojo`) uses `"""\` opening continuation. |
| Combined prefixes (`rt`/`tr`/`rf`/`fr`/`rb`/`br`) | **2** | `test/format/test_tstring.mojo`, `test/builtin/test_file.mojo`. |
| Tabs / mixed indent / CRLF / `'''...'''` / EOF-no-NL / `async def` | **0** | Absent in stdlib, but covered by synthetic self-tests in `spike_cst.mojo` (and must remain supported for user code). |

## 6. Mojo 1.3.0 Implementation Gotchas Hit

1. **Recursive `ArcPointer[GreenNodeData]` works cleanly**: `GreenNode` wrapping `ArcPointer[GreenNodeData]` mutually recursive with `List[GreenNode]` compiles with `--Werror` without any unsafe indirection.
2. **String/timing APIs**: `len(s)` is rejected on `String`/`StringSpan` (use `.byte_length()`); `perf_counter_ns()` returns `Int` (cast to `UInt64` for unsigned latency math).
3. **Exclusivity / aliasing**: `s = "0" + s` and `cur = cur.children_ref()[i].node.value().copy()` trigger aliasing errors under Mojo 1.3.0 borrow checking; introduce a temporary (`var next_cur = ...; cur = next_cur^`).
4. **Block-start insertion boundary**: Pure insertions at `edit_start == block.start` (column 0 of the first body line) must be allowed to descend into `SyntaxKind.block` (and rejected only if `_validate_block_text` sees an indent mismatch/dedent), otherwise inserting a line at the top of a function body needlessly falls back with `no_enclosing_block`.
5. **Block-end replacement**: Replacing the last line *including* its trailing `\n` (`local_end == block.text_len()`) is safe when `_validate_block_text` enforces `FLAG_EOF_NO_NL == 0` and `last_kind != LINE_BLANK`.

## 7. Recommendations for Wave 2 (`src/mo_v4/syntax/`)

1. **Shrink `GreenChild` from `72 B` to `8–16 B`**:
   - This spike used `Optional[GreenToken]` + `Optional[GreenNode]` side-by-side (`72 B`) and per-token `String` (`32 B` `GreenToken`).
   - In `src/mo_v4/syntax/`, move to a **flat `GreenArena` with 32-bit tagged indices** (bit 31 = node vs token; leaf token stores `(kind: u16, flags: u16, text_len: u32, text_sym_or_inline)` or references an immutable `ArcPointer[SourceText]` snapshot for untouched regions, materializing inline text only for edited/interned tokens). That cuts child-slot size **4.5x–9x** and slashes per-token heap/SSO traffic.
2. **Keep body-skipping dual-phase (`LazyParsing.md`)**:
   - Use `TOP_SKIP` for cross-file import indexing/name discovery (3.4x–6.1x faster, >60 MiB/s) and `LAZY_DECL` for struct/trait/extension outlines (1.5x–3.1x faster, keeping method headers parsed while skipping bodies).
   - Defer full token/expression parsing strictly to bodies needed for diagnostics, hover, completion, or edits.
3. **Avoid scanning skipped bodies twice**:
   - In this spike, `scan_logical_line` allocates a temporary `List[UInt8]` bracket stack on every code line (even inside `_skip_indented_body`). Replacing `bstack` with a fixed inline stack (e.g., `InlineArray[UInt8, 16]` with heap spill only at depth > 16) and sharing a single fast-path byte scanner will substantially reduce the `3 ms` floor on `math.mojo` (`PARSE_LAZY_DECL`/`PARSE_TOP_SKIP`) and cut `INC_FULL` from `30–42 us` toward `< 10 us`.
4. **Preserve block-isolation invariants + ancestor escalation**:
   - Keep `header` + attached `@decorator` lines inside `DECL_ITEM` (separate from `BLOCK`), attach trailing blank lines outside `BLOCK`, and keep comments with `indent >= body_indent` inside `BLOCK`.
   - Always validate the 6 block invariants (no lex/bracket crossing, no dedent below `expected_indent`, unchanged first-code-line indent, no mixed indent, no trailing blank line, preserved trailing newline) before splicing — escalating to enclosing `BLOCK` and falling back to full parse when violated.
   - Note for `src/mo_v4/syntax/`: add a unit check asserting `res.escalated == True` on real nested stdlib blocks too, and attach `has_trailing_colon` safety if a block's final line is mutated into an unbodied header inside a nested construct.
5. **Pre-handle all Mojo 1.3.0 lexical quirks from day one**:
   - Backtick identifiers (465 stdlib files), `t`/`f`/`b`/`r` + combined prefixes (`rt`/`rf`/`rb`, raw `r"\\"`), triple-quote opening backslash (`"""\`), UTF-8 multi-byte bytes, `enum`/`__enum`/`union`/`__union`/`__extension`, and `async def`/`async fn`.
   - Consider caching `token_count` or line-break count (`nl_count: UInt32`) directly on `GreenNodeData` in Wave 2 so Red cursors can compute LSP `(line, col)` in O(depth + local siblings) alongside byte offsets!
