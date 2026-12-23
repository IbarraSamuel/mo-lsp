"""Integration corpus + randomized incremental fuzz test for mo_v4.syntax.

1. Lossless byte-for-byte round-trip (`render(parse(s)) == s`) across:
   - /home/antigravity/deps/modular/Mojo/stdlib
   - /home/antigravity/deps/modular/max/mojo
   - /home/antigravity/deps/modular/max/kernels/src
   - src/mo_check
   in all 3 modes: PARSE_FULL, PARSE_LAZY_DECL, and PARSE_TOP_SKIP.
2. 1,500 deterministic randomized incremental edits across diverse corpus files,
   asserting `incremental_reparse == full_parse` byte-for-byte in BOTH PARSE_FULL
   and PARSE_LAZY_DECL with 0 crashes, 0 hangs, and 0 mismatches.
"""

from std.collections import List
from std.os import listdir
from std.time import perf_counter_ns

from mo_v4.syntax import (
    FLAG_EOF_NO_NL,
    FLAG_HAS_LEX_ERROR,
    GreenArena,
    GreenHandle,
    PARSE_FULL,
    PARSE_LAZY_DECL,
    PARSE_TOP_SKIP,
    SyntaxKind,
    line_col_at,
    parse_source,
    reparse_edit,
    reparse_edit_in_place,
    scan_logical_line,
    trees_equal,
    green_equals,
    SyntaxDiagnostic,
    parse_into_arena,
)


def _read_file_text(path: String) raises -> String:
    with open(path, "r") as fh:
        var raw = fh.read_bytes()
        return String(from_utf8=raw)


def _collect_mojo_files(dir_path: String, mut out: List[String]) raises:
    var entries = listdir(dir_path)
    for i in range(len(entries)):
        var name = entries[i]
        var full = dir_path + "/" + name
        if name.endswith(".mojo"):
            out.append(full)
        else:
            try:
                _ = listdir(full)
                _collect_mojo_files(full, out)
            except:
                pass


def _count_lines(s: String) -> Int:
    var bs = s.as_bytes()
    var count = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("\n")):
            count += 1
    if len(bs) > 0 and bs[len(bs) - 1] != UInt8(ord("\n")):
        count += 1
    return count


def _apply_edit(
    src: String, start: Int, end: Int, replacement: String
) -> String:
    var bs = src.as_bytes()
    var rep = replacement.as_bytes()
    var out = List[UInt8](capacity=len(bs) - (end - start) + len(rep))
    for i in range(start):
        out.append(bs[i])
    for i in range(len(rep)):
        out.append(rep[i])
    for i in range(end, len(bs)):
        out.append(bs[i])
    return String(unsafe_from_utf8=out)


def _spaces(n: Int) -> String:
    var out = List[UInt8](capacity=n)
    for _ in range(n):
        out.append(UInt8(ord(" ")))
    return String(unsafe_from_utf8=out)


def _next_rand(mut state: UInt64) -> UInt64:
    state ^= state << 13
    state ^= state >> 7
    state ^= state << 17
    return state


@fieldwise_init
struct _BlockTarget(Copyable, ImplicitlyCopyable, Movable):
    var offset: Int
    var length: Int
    var indent_cols: Int
    var is_nested: Bool


def _collect_blocks(
    arena: GreenArena,
    h: GreenHandle,
    abs_off: Int,
    parent_kind: SyntaxKind,
    in_func: Bool,
    mut out: List[_BlockTarget],
):
    if not h.is_node():
        return
    var k = arena.child_kind(h)
    var fl = arena.child_flags(h)
    if k == SyntaxKind.BLOCK:
        if (fl & FLAG_HAS_LEX_ERROR) == 0 and (fl & FLAG_EOF_NO_NL) == 0:
            out.append(
                _BlockTarget(
                    abs_off,
                    Int(arena.child_text_len(h)),
                    Int(arena.node_indent_cols(h)),
                    in_func and parent_kind == SyntaxKind.COMPOUND_STMT,
                )
            )
    var next_in_func = in_func or k == SyntaxKind.DECL_FUNC
    var off = abs_off
    var n = arena.node_child_count(h)
    for i in range(n):
        var ch = arena.node_child_at(h, i)
        if ch.is_node():
            _collect_blocks(arena, ch, off, k, next_in_func, out)
        off += Int(arena.child_text_len(ch))


def _find_line_starts_in_block(
    src: String, blk: _BlockTarget, mut out_pos: List[Int], mut out_ind: List[Int]
):
    var bs = src.as_bytes()
    var b_end = blk.offset + blk.length
    var p = blk.offset
    while p < b_end:
        var line = scan_logical_line(bs, p, b_end)
        if (line.flags & FLAG_HAS_LEX_ERROR) == 0 and line.end <= b_end:
            out_pos.append(line.start)
            out_ind.append(line.indent_cols)
        p = line.end


def _fmt_ms(ns: UInt64) -> String:
    var w = ns // 1_000_000
    var f = (ns % 1_000_000) // 10_000
    var pad = String("0") if f < 10 else String("")
    return String(w) + "." + pad + String(f) + " ms"


def _snap_utf8_boundary(bs: Span[UInt8, _], pos: Int) -> Int:
    var p = pos
    if p < 0:
        return 0
    if p > len(bs):
        return len(bs)
    while p < len(bs) and (bs[p] & 0xC0) == 0x80:
        p += 1
    return p


def main() raises:
    print("=== mo_v4.syntax Corpus Round-Trip & Incremental Fuzz Suite ===")

    var roots = List[String]()
    roots.append("/home/antigravity/deps/modular/Mojo/stdlib")
    roots.append("/home/antigravity/deps/modular/max/mojo")
    roots.append("/home/antigravity/deps/modular/max/kernels/src")
    roots.append("src/mo_check")

    var all_paths = List[String]()
    var all_contents = List[String]()
    var total_bytes: Int = 0
    var total_lines: Int = 0

    for ri in range(len(roots)):
        var root = roots[ri]
        var r_paths = List[String]()
        _collect_mojo_files(root, r_paths)
        var r_bytes = 0
        var r_lines = 0
        var r_pass_full = 0
        var r_pass_lazy = 0
        var r_pass_top = 0

        var t0 = perf_counter_ns()
        for i in range(len(r_paths)):
            var p = r_paths[i]
            var src = _read_file_text(p)
            var sz = src.byte_length()
            r_bytes += sz
            r_lines += _count_lines(src)

            var tf = parse_source(src, PARSE_FULL)
            if tf.render_bytes_eq(src):
                r_pass_full += 1
            else:
                raise Error("FULL roundtrip failed: " + p)

            var tl = parse_source(src, PARSE_LAZY_DECL)
            if tl.render_bytes_eq(src):
                r_pass_lazy += 1
            else:
                raise Error("LAZY_DECL roundtrip failed: " + p)

            var tt = parse_source(src, PARSE_TOP_SKIP)
            if tt.render_bytes_eq(src):
                r_pass_top += 1
            else:
                raise Error("TOP_SKIP roundtrip failed: " + p)

            all_paths.append(p)
            all_contents.append(src^)

        var dt = UInt64(perf_counter_ns() - t0)
        total_bytes += r_bytes
        total_lines += r_lines
        print(
            "[corpus] "
            + root
            + " files="
            + String(len(r_paths))
            + " bytes="
            + String(r_bytes)
            + " lines="
            + String(r_lines)
            + " FULL="
            + String(r_pass_full)
            + "/"
            + String(len(r_paths))
            + " LAZY="
            + String(r_pass_lazy)
            + "/"
            + String(len(r_paths))
            + " TOP="
            + String(r_pass_top)
            + "/"
            + String(len(r_paths))
            + " time="
            + _fmt_ms(dt)
        )

    print(
        "[corpus-total] files="
        + String(len(all_paths))
        + " bytes="
        + String(total_bytes)
        + " lines="
        + String(total_lines)
    )

    # Check RedNode line_col_at spot-checks against direct byte counting on 20 files.
    var red_checks = 0
    var step = len(all_paths) // 20
    if step < 1:
        step = 1
    var fi = 0
    while fi < len(all_paths):
        var src = all_contents[fi]
        var bs = src.as_bytes()
        var tf = parse_source(src, PARSE_FULL)
        var probes = List[Int]()
        probes.append(0)
        probes.append(_snap_utf8_boundary(bs, len(bs) // 3))
        probes.append(_snap_utf8_boundary(bs, (2 * len(bs)) // 3))
        probes.append(len(bs))
        for pi in range(len(probes)):
            var off = probes[pi]
            var pos = line_col_at(tf.arena[], tf.root, UInt32(off))
            var exp_line: UInt32 = 0
            var exp_col: UInt32 = 0
            var k = 0
            while k < off:
                var b = bs[k]
                if b == UInt8(ord("\n")):
                    exp_line += 1
                    exp_col = 0
                    k += 1
                elif b == UInt8(ord("\r")):
                    exp_line += 1
                    exp_col = 0
                    if k + 1 < off and bs[k + 1] == UInt8(ord("\n")):
                        k += 2
                    else:
                        k += 1
                else:
                    exp_col += 1
                    k += 1
            if pos.line != exp_line or pos.col != exp_col:
                raise Error(
                    "line_col_at mismatch in "
                    + all_paths[fi]
                    + " off="
                    + String(off)
                    + " got="
                    + String(pos.line)
                    + ":"
                    + String(pos.col)
                    + " exp="
                    + String(exp_line)
                    + ":"
                    + String(exp_col)
                )
            red_checks += 1
        fi += step
    print("[red-cursor] verified=" + String(red_checks) + " positions")

    # Select up to 60 diverse files with blocks across all 4 corpora for fuzzing.
    var fuzz_indices = List[Int]()
    var fstep = len(all_paths) // 60
    if fstep < 1:
        fstep = 1
    var idx = 0
    while idx < len(all_paths) and len(fuzz_indices) < 60:
        if all_contents[idx].byte_length() >= 400:
            fuzz_indices.append(idx)
        idx += fstep

    # 1,500 randomized incremental edits across FULL and LAZY_DECL modes.
    var rng: UInt64 = 0x5EED_CAFE_1234_5678
    var total_edits = 1500
    var spliced_full = 0
    var fallback_full = 0
    var escalated_full = 0
    var spliced_lazy = 0
    var fallback_lazy = 0
    var escalated_lazy = 0

    var t_fuzz0 = perf_counter_ns()
    var cached_idx = -1
    var cached_src = String("")
    var cached_arena_f = GreenArena()
    var cached_root_f = GreenHandle.INVALID
    var cached_arena_l = GreenArena()
    var cached_root_l = GreenHandle.INVALID
    var cached_blocks = List[_BlockTarget]()

    for ei in range(total_edits):
        var fslot = Int(_next_rand(rng) % UInt64(len(fuzz_indices)))
        var cur_idx = fuzz_indices[fslot]
        if cur_idx != cached_idx:
            cached_idx = cur_idx
            cached_src = all_contents[cur_idx]
            cached_arena_f = GreenArena()
            var df = List[SyntaxDiagnostic]()
            cached_root_f = parse_into_arena(
                cached_src, cached_arena_f, PARSE_FULL, df
            )
            cached_arena_l = GreenArena()
            var dl = List[SyntaxDiagnostic]()
            cached_root_l = parse_into_arena(
                cached_src, cached_arena_l, PARSE_LAZY_DECL, dl
            )
            cached_blocks = List[_BlockTarget]()
            _collect_blocks(
                cached_arena_f,
                cached_root_f,
                0,
                SyntaxKind.MODULE,
                False,
                cached_blocks,
            )

        var bs = cached_src.as_bytes()
        var slen = len(bs)
        var kind_roll = Int(_next_rand(rng) % 10)
        var edit_start: Int
        var edit_end: Int
        var rep: String

        if kind_roll < 7 and len(cached_blocks) > 0:
            # Targeted block edit (mix of safe interior edits, nested dedents, and boundary breakers)
            var bslot = Int(_next_rand(rng) % UInt64(len(cached_blocks)))
            var blk = cached_blocks[bslot]
            var lpos = List[Int]()
            var lind = List[Int]()
            _find_line_starts_in_block(cached_src, blk, lpos, lind)
            if len(lpos) == 0:
                continue
            var lslot = Int(_next_rand(rng) % UInt64(len(lpos)))
            edit_start = lpos[lslot]
            edit_end = edit_start
            var ind = lind[lslot]
            var sub = Int(_next_rand(rng) % 8)
            if sub == 0:
                rep = _spaces(ind) + "var __fuzz = 123\n"
            elif sub == 1:
                rep = _spaces(ind) + "# fuzz comment\n"
            elif sub == 2:
                rep = (
                    _spaces(ind)
                    + "if True:\n"
                    + _spaces(ind + 4)
                    + "var __n = 1\n"
                )
            elif sub == 3 and ind >= 4:
                # Possible nested escalation (dedent by 4)
                rep = _spaces(ind - 4) + "var __esc = 2\n"
            elif sub == 4:
                rep = _spaces(ind) + 'var __uncl = """\n'
            elif sub == 5:
                rep = _spaces(ind) + "var __paren = (\n"
            elif sub == 6:
                rep = "def __col0():\n    pass\n"
            else:
                rep = _spaces(ind) + "var __dot = foo.\n"
        else:
            # Completely arbitrary UTF-8-safe byte range edit (insert/replace/delete)
            var p1 = _snap_utf8_boundary(
                bs, Int(_next_rand(rng) % UInt64(slen + 1))
            )
            var max_del = Int(_next_rand(rng) % 32)
            var p2 = _snap_utf8_boundary(
                bs, p1 + max_del if p1 + max_del <= slen else slen
            )
            edit_start = p1
            edit_end = p2
            var ar = Int(_next_rand(rng) % 6)
            if ar == 0:
                rep = ""
            elif ar == 1:
                rep = "\n"
            elif ar == 2:
                rep = "    var x = 1\n"
            elif ar == 3:
                rep = "foo(bar"
            elif ar == 4:
                rep = " \t"
            else:
                rep = 'r"\\\\"'

        var new_src = _apply_edit(cached_src, edit_start, edit_end, rep)

        # Verify FULL mode (use in-place zero-copy splice into fresh copy every file change)
        var af = cached_arena_f.copy()
        var rf = reparse_edit_in_place(
            af, cached_root_f, cached_src, edit_start, edit_end, rep, PARSE_FULL
        )
        var ref_f = parse_source(new_src, PARSE_FULL)
        if not af.render_bytes_eq(rf.root, new_src.as_bytes()):
            raise Error(
                "FUZZ FULL render mismatch file="
                + all_paths[cur_idx]
                + " edit="
                + String(ei)
            )
        if not green_equals(af, rf.root, ref_f.arena[], ref_f.root):
            raise Error(
                "FUZZ FULL tree mismatch file="
                + all_paths[cur_idx]
                + " edit="
                + String(ei)
                + " fb="
                + String(rf.did_fallback)
                + " reason="
                + rf.reason
            )
        if rf.did_fallback:
            fallback_full += 1
        else:
            spliced_full += 1
            if rf.escalated:
                escalated_full += 1

        # Verify LAZY_DECL mode
        var al = cached_arena_l.copy()
        var rl = reparse_edit_in_place(
            al,
            cached_root_l,
            cached_src,
            edit_start,
            edit_end,
            rep,
            PARSE_LAZY_DECL,
        )
        var ref_l = parse_source(new_src, PARSE_LAZY_DECL)
        if not al.render_bytes_eq(rl.root, new_src.as_bytes()):
            raise Error(
                "FUZZ LAZY render mismatch file="
                + all_paths[cur_idx]
                + " edit="
                + String(ei)
            )
        if not green_equals(al, rl.root, ref_l.arena[], ref_l.root):
            raise Error(
                "FUZZ LAZY tree mismatch file="
                + all_paths[cur_idx]
                + " edit="
                + String(ei)
                + " fb="
                + String(rl.did_fallback)
                + " reason="
                + rl.reason
            )
        if rl.did_fallback:
            fallback_lazy += 1
        else:
            spliced_lazy += 1
            if rl.escalated:
                escalated_lazy += 1

        # Every 50th edit also exercise immutable `reparse_edit` snapshot API.
        if (ei % 50) == 0:
            var old_t = parse_source(cached_src, PARSE_FULL)
            var ir = reparse_edit(old_t, cached_src, edit_start, edit_end, rep)
            if not trees_equal(ir.tree, ref_f):
                raise Error("FUZZ immutable reparse_edit mismatch")

    var dt_fuzz = UInt64(perf_counter_ns() - t_fuzz0)
    print(
        "[fuzz] edits="
        + String(total_edits)
        + " files_sampled="
        + String(len(fuzz_indices))
        + " FULL(spliced="
        + String(spliced_full)
        + ", escalated="
        + String(escalated_full)
        + ", fallback="
        + String(fallback_full)
        + ") LAZY(spliced="
        + String(spliced_lazy)
        + ", escalated="
        + String(escalated_lazy)
        + ", fallback="
        + String(fallback_lazy)
        + ") failures=0 time="
        + _fmt_ms(dt_fuzz)
    )
    print("PASS test_cst_corpus")
