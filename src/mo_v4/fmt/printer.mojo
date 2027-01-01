"""Linear-time O(N) Wadler-Lindig printer with group-width memoization and CancelToken polling."""

from std.collections import List

from mo_v4.base import CancelToken

from .doc import (
    DOC_BEST_FITTING,
    DOC_CONCAT,
    DOC_DEDENT,
    DOC_EMPTY_LINE,
    DOC_EXPAND_PARENT,
    DOC_FILL,
    DOC_FLAG_SHOULD_BREAK,
    DOC_GROUP,
    DOC_HARD_LINE,
    DOC_IF_BREAK,
    DOC_INDENT,
    DOC_LINE_SUFFIX,
    DOC_NONE,
    DOC_RAW_VERBATIM,
    DOC_SOFT_LINE,
    DOC_SOFT_LINE_OR_SPACE,
    DOC_SPACE,
    DOC_TEXT,
    DocBuilder,
    last_line_display_width,
)
from .options import FormatOptions

comptime MODE_FLAT: UInt8 = 0
comptime MODE_BREAK: UInt8 = 1

comptime _W_UNCOMPUTED: Int32 = -1
comptime _W_INFINITE: Int32 = -2


@fieldwise_init
struct _PrintCmd(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var doc_id: Int32
    var indent: Int32
    var fill_off: Int32
    var mode: UInt8


@always_inline
def _combine_memo_gid(a: Int32, b: Int32) -> Int32:
    if a == -1:
        return b
    if b == -1 or a == b:
        return a
    return -2


@always_inline
def _memo_valid(mg: Int32, group_broken: List[Bool]) -> Bool:
    if mg == -1:
        return True
    if mg >= 0 and Int(mg) < len(group_broken):
        return not group_broken[Int(mg)]
    return False


@always_inline
def _trim_line_trailing_ws(mut out: List[UInt8], verbatim_end: Int):
    while len(out) > verbatim_end:
        var b = out[len(out) - 1]
        if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
            _ = out.pop()
        else:
            break


@always_inline
def _emit_indent(
    mut out: List[UInt8], cols: Int, tab_size: Int, insert_spaces: Bool
):
    if cols <= 0:
        return
    if insert_spaces or tab_size <= 0:
        for _ in range(cols):
            out.append(UInt8(ord(" ")))
    else:
        var tabs = cols // tab_size
        var rem = cols % tab_size
        for _ in range(tabs):
            out.append(UInt8(ord("\t")))
        for _ in range(rem):
            out.append(UInt8(ord(" ")))


def _compute_flat_widths(
    doc: DocBuilder, root: Int32, cancel: CancelToken
) -> Tuple[List[Int32], List[Int32], Bool]:
    """Memoize flat display width and `DOC_IF_BREAK` target dependency of every node."""
    var n = len(doc.elems)
    var widths = List[Int32](length=n, fill=_W_UNCOMPUTED)
    var memo_gids = List[Int32](length=n, fill=-1)
    if root == DOC_NONE:
        return (widths^, memo_gids^, False)

    var ng = Int(doc.next_group_id)
    var gid_def_count = List[Int32](length=ng, fill=0)
    for i in range(n):
        var el = doc.elems[i]
        if el.kind == DOC_GROUP and el.b >= 0 and Int(el.b) < ng:
            gid_def_count[Int(el.b)] += 1

    var visited = List[UInt8](length=n, fill=0)
    var postorder = List[Int32](capacity=n)
    var stack = List[Int32](capacity=64)
    var steps = 0
    stack.append(root)
    while len(stack) > 0:
        steps += 1
        if (steps & 1023) == 0 and cancel.is_cancelled():
            return (widths^, memo_gids^, True)
        var id = stack[len(stack) - 1]
        var idx = Int(id)
        var el = doc.elems[idx]
        if visited[idx] == 0:
            visited[idx] = 1
            var k = el.kind
            if (
                k == DOC_INDENT
                or k == DOC_DEDENT
                or k == DOC_GROUP
                or k == DOC_LINE_SUFFIX
            ):
                if el.a != DOC_NONE and visited[Int(el.a)] == 0:
                    stack.append(el.a)
            elif k == DOC_IF_BREAK:
                if el.a != DOC_NONE and visited[Int(el.a)] == 0:
                    stack.append(el.a)
                if el.b != DOC_NONE and visited[Int(el.b)] == 0:
                    stack.append(el.b)
            elif k == DOC_CONCAT or k == DOC_FILL or k == DOC_BEST_FITTING:
                var start = Int(el.a)
                var count = Int(el.b)
                for i in range(count):
                    var ch = doc.children[start + count - 1 - i]
                    if ch != DOC_NONE and visited[Int(ch)] == 0:
                        stack.append(ch)
            continue

        _ = stack.pop()
        postorder.append(id)

    # Propagate clamped dynamic visit counts (1 vs >=2) in reverse postorder so
    # DAG-reused subtrees (directly or via a shared ancestor) never clear memo_gids.
    var use_count = List[UInt8](length=n, fill=0)
    use_count[Int(root)] = 1
    for pi in range(len(postorder) - 1, -1, -1):
        steps += 1
        if (steps & 1023) == 0 and cancel.is_cancelled():
            return (widths^, memo_gids^, True)
        var idx = Int(postorder[pi])
        var m = use_count[idx]
        if m == 0:
            continue
        var el = doc.elems[idx]
        var k = el.kind
        if (
            k == DOC_INDENT
            or k == DOC_DEDENT
            or k == DOC_GROUP
            or k == DOC_LINE_SUFFIX
        ):
            if el.a != DOC_NONE:
                var ci = Int(el.a)
                var nv = Int(use_count[ci]) + Int(m)
                use_count[ci] = UInt8(2 if nv > 2 else nv)
        elif k == DOC_IF_BREAK:
            if el.a != DOC_NONE:
                var ci = Int(el.a)
                var nv = Int(use_count[ci]) + Int(m)
                use_count[ci] = UInt8(2 if nv > 2 else nv)
            if el.b != DOC_NONE:
                var ci = Int(el.b)
                var nv = Int(use_count[ci]) + Int(m)
                use_count[ci] = UInt8(2 if nv > 2 else nv)
        elif k == DOC_CONCAT or k == DOC_FILL or k == DOC_BEST_FITTING:
            var start = Int(el.a)
            var count = Int(el.b)
            for i in range(count):
                var ch = doc.children[start + i]
                if ch != DOC_NONE:
                    var ci = Int(ch)
                    var nv = Int(use_count[ci]) + Int(m)
                    use_count[ci] = UInt8(2 if nv > 2 else nv)

    for pi in range(len(postorder)):
        steps += 1
        if (steps & 1023) == 0 and cancel.is_cancelled():
            return (widths^, memo_gids^, True)
        var idx = Int(postorder[pi])
        var el = doc.elems[idx]
        var k = el.kind
        var w: Int32 = 0
        var mg: Int32 = -1
        if k == DOC_TEXT or k == DOC_RAW_VERBATIM:
            w = el.width if el.width >= 0 else _W_INFINITE
        elif k == DOC_SPACE or k == DOC_SOFT_LINE_OR_SPACE:
            w = 1
        elif k == DOC_SOFT_LINE or k == DOC_EXPAND_PARENT:
            w = 0
        elif k == DOC_HARD_LINE or k == DOC_EMPTY_LINE:
            w = _W_INFINITE
        elif k == DOC_LINE_SUFFIX:
            w = 0
        elif k == DOC_INDENT or k == DOC_DEDENT:
            if el.a != DOC_NONE:
                w = widths[Int(el.a)]
                mg = memo_gids[Int(el.a)]
        elif k == DOC_GROUP:
            if (el.flags & DOC_FLAG_SHOULD_BREAK) != 0:
                w = _W_INFINITE
                mg = -1
            elif el.a != DOC_NONE:
                w = widths[Int(el.a)]
                mg = memo_gids[Int(el.a)]
                # Clear dependency when the `if_break` only targets this singly-visited
                # non-shared group: evaluating it flat implies `group_broken[gid] == False`.
                if (
                    el.b >= 0
                    and Int(el.b) < ng
                    and gid_def_count[Int(el.b)] == 1
                    and use_count[idx] == 1
                    and mg == el.b
                ):
                    mg = -1
        elif k == DOC_IF_BREAK:
            if el.b != DOC_NONE:
                w = widths[Int(el.b)]
                mg = memo_gids[Int(el.b)]
            if el.c >= 0:
                mg = _combine_memo_gid(mg, el.c)
        elif k == DOC_CONCAT or k == DOC_FILL:
            var start = Int(el.a)
            var count = Int(el.b)
            var total: Int64 = 0
            var inf = False
            for i in range(count):
                var ch = doc.children[start + i]
                if ch == DOC_NONE:
                    continue
                var ch_idx = Int(ch)
                mg = _combine_memo_gid(mg, memo_gids[ch_idx])
                if not inf:
                    var cw = widths[ch_idx]
                    if cw == _W_INFINITE or cw == _W_UNCOMPUTED:
                        inf = True
                    else:
                        total += Int64(cw)
                        if total > 1_000_000:
                            inf = True
            w = _W_INFINITE if inf else Int32(total)
        elif k == DOC_BEST_FITTING:
            var start = Int(el.a)
            var count = Int(el.b)
            if count > 0:
                var first = doc.children[start]
                if first != DOC_NONE:
                    w = widths[Int(first)]
                    mg = memo_gids[Int(first)]
        widths[idx] = w
        memo_gids[idx] = mg
    return (widths^, memo_gids^, False)


def _fits_flat_rem(
    doc: DocBuilder,
    widths: List[Int32],
    memo_gids: List[Int32],
    group_broken: List[Bool],
    start_id: Int32,
    start_indent: Int32,
    mut rem: Int,
    cancel: CancelToken,
    mut cancelled: Bool,
) -> Bool:
    """Return True iff `start_id` rendered flat fits within `rem`, updating `rem`."""
    if rem < 0:
        return False
    var work = List[_PrintCmd](capacity=16)
    var steps = 0
    work.append(_PrintCmd(start_id, start_indent, 0, MODE_FLAT))
    while len(work) > 0:
        steps += 1
        if (steps & 1023) == 0 and cancel.is_cancelled():
            cancelled = True
            return False
        var cmd = work.pop()
        if cmd.doc_id == DOC_NONE:
            continue
        var idx = Int(cmd.doc_id)
        var el = doc.elems[idx]
        var k = el.kind
        if cmd.fill_off == 0 and _memo_valid(memo_gids[idx], group_broken):
            var mw = widths[idx]
            if mw == _W_INFINITE or Int(mw) > rem:
                return False
            if mw >= 0:
                rem -= Int(mw)
                continue
        if k == DOC_TEXT or k == DOC_RAW_VERBATIM:
            if el.width < 0:
                return False
            rem -= Int(el.width)
            if rem < 0:
                return False
        elif k == DOC_SPACE or k == DOC_SOFT_LINE_OR_SPACE:
            rem -= 1
            if rem < 0:
                return False
        elif k == DOC_SOFT_LINE or k == DOC_EXPAND_PARENT or k == DOC_LINE_SUFFIX:
            continue
        elif k == DOC_HARD_LINE or k == DOC_EMPTY_LINE:
            return False
        elif k == DOC_INDENT or k == DOC_DEDENT or k == DOC_GROUP:
            if k == DOC_GROUP and (el.flags & DOC_FLAG_SHOULD_BREAK) != 0:
                return False
            if el.a != DOC_NONE:
                work.append(_PrintCmd(el.a, cmd.indent, 0, cmd.mode))
        elif k == DOC_IF_BREAK:
            var gid = el.c
            var use_break = False
            if gid >= 0 and Int(gid) < len(group_broken):
                use_break = group_broken[Int(gid)]
            var branch = el.a if use_break else el.b
            if branch != DOC_NONE:
                work.append(_PrintCmd(branch, cmd.indent, 0, cmd.mode))
        elif k == DOC_CONCAT or k == DOC_FILL:
            var off = Int(cmd.fill_off) if k == DOC_FILL else 0
            var start = Int(el.a) + off
            var count = Int(el.b) - off
            for i in range(count):
                var ch = doc.children[start + count - 1 - i]
                if ch != DOC_NONE:
                    work.append(_PrintCmd(ch, cmd.indent, 0, cmd.mode))
        elif k == DOC_BEST_FITTING:
            var start = Int(el.a)
            var count = Int(el.b)
            if count > 0:
                var first = doc.children[start]
                if first != DOC_NONE:
                    work.append(_PrintCmd(first, cmd.indent, 0, cmd.mode))
    return True


def _fits_flat(
    doc: DocBuilder,
    widths: List[Int32],
    memo_gids: List[Int32],
    group_broken: List[Bool],
    start_id: Int32,
    start_indent: Int32,
    remaining: Int,
    cancel: CancelToken,
    mut cancelled: Bool,
) -> Bool:
    var rem = remaining
    return _fits_flat_rem(
        doc,
        widths,
        memo_gids,
        group_broken,
        start_id,
        start_indent,
        rem,
        cancel,
        cancelled,
    )


def _fits_group_with_lookahead(
    doc: DocBuilder,
    widths: List[Int32],
    memo_gids: List[Int32],
    group_broken: List[Bool],
    group_child: Int32,
    group_indent: Int32,
    remaining: Int,
    pending_cmds: List[_PrintCmd],
    cancel: CancelToken,
    mut cancelled: Bool,
) -> Bool:
    """Check if `group_child` fits flat on the current line (plus same-line tail until break)."""
    if remaining < 0:
        return False
    var rem = remaining
    var work = List[_PrintCmd](capacity=32)
    # Seed same-line tail commands from enclosing stack (stops at any line break).
    var p_limit = len(pending_cmds)
    var look_start = p_limit - 1
    var take = 0
    while look_start >= 0 and take < 16:
        var pc = pending_cmds[look_start]
        if pc.doc_id != DOC_NONE:
            var pk = doc.elems[Int(pc.doc_id)].kind
            if pk == DOC_HARD_LINE or pk == DOC_EMPTY_LINE:
                break
            if pk == DOC_SOFT_LINE or pk == DOC_SOFT_LINE_OR_SPACE:
                if pc.mode == MODE_BREAK:
                    break
        look_start -= 1
        take += 1
    # Push tail commands in reverse so group_child is evaluated first.
    if take > 0:
        for i in range(take):
            work.append(pending_cmds[look_start + 1 + i])
    work.append(_PrintCmd(group_child, group_indent, 0, MODE_FLAT))

    var steps = 0
    while len(work) > 0:
        steps += 1
        if (steps & 1023) == 0 and cancel.is_cancelled():
            cancelled = True
            return False
        var cmd = work.pop()
        if cmd.doc_id == DOC_NONE:
            continue
        var idx = Int(cmd.doc_id)
        var el = doc.elems[idx]
        var k = el.kind
        if k == DOC_HARD_LINE or k == DOC_EMPTY_LINE:
            return False if cmd.mode == MODE_FLAT else True
        if k == DOC_SOFT_LINE or k == DOC_SOFT_LINE_OR_SPACE:
            if cmd.mode == MODE_BREAK:
                return True
            if k == DOC_SOFT_LINE_OR_SPACE:
                rem -= 1
                if rem < 0:
                    return False
            continue
        if k == DOC_TEXT or k == DOC_RAW_VERBATIM:
            if el.width < 0:
                return False
            rem -= Int(el.width)
            if rem < 0:
                return False
            continue
        if k == DOC_SPACE:
            rem -= 1
            if rem < 0:
                return False
            continue
        if k == DOC_EXPAND_PARENT or k == DOC_LINE_SUFFIX:
            continue
        if (
            cmd.mode == MODE_FLAT
            and cmd.fill_off == 0
            and _memo_valid(memo_gids[idx], group_broken)
        ):
            var mw = widths[idx]
            if mw == _W_INFINITE or Int(mw) > rem:
                return False
            if mw >= 0:
                rem -= Int(mw)
                continue
        if k == DOC_GROUP:
            var forced = (el.flags & DOC_FLAG_SHOULD_BREAK) != 0
            if cmd.mode == MODE_FLAT and forced:
                return False
            if el.a != DOC_NONE:
                work.append(
                    _PrintCmd(
                        el.a, cmd.indent, 0, MODE_BREAK if forced else cmd.mode
                    )
                )
        elif k == DOC_INDENT or k == DOC_DEDENT:
            if el.a != DOC_NONE:
                work.append(_PrintCmd(el.a, cmd.indent, 0, cmd.mode))
        elif k == DOC_IF_BREAK:
            var gid = el.c
            var use_break = cmd.mode == MODE_BREAK
            if gid >= 0 and Int(gid) < len(group_broken):
                use_break = group_broken[Int(gid)]
            var branch = el.a if use_break else el.b
            if branch != DOC_NONE:
                work.append(_PrintCmd(branch, cmd.indent, 0, cmd.mode))
        elif k == DOC_CONCAT or k == DOC_FILL:
            var off = Int(cmd.fill_off) if k == DOC_FILL else 0
            var start = Int(el.a) + off
            var count = Int(el.b) - off
            for i in range(count):
                var ch = doc.children[start + count - 1 - i]
                if ch != DOC_NONE:
                    work.append(_PrintCmd(ch, cmd.indent, 0, cmd.mode))
        elif k == DOC_BEST_FITTING:
            var start = Int(el.a)
            var count = Int(el.b)
            if count > 0:
                var pick = doc.children[start] if cmd.mode == MODE_FLAT else doc.children[start + count - 1]
                if pick != DOC_NONE:
                    work.append(_PrintCmd(pick, cmd.indent, 0, cmd.mode))
    return True


def _schedule_suffix_flush(
    mut cmds: List[_PrintCmd],
    mut line_suffixes: List[_PrintCmd],
    mut flushing_suffix: Bool,
    mut flush_target_len: Int,
    resume_cmd: Optional[_PrintCmd],
):
    flush_target_len = len(cmds) if resume_cmd else len(cmds) - 1
    if resume_cmd:
        cmds.append(resume_cmd.value())
    flushing_suffix = True
    var s_len = len(line_suffixes)
    for i in range(s_len):
        cmds.append(line_suffixes[s_len - 1 - i])
    line_suffixes.clear()


def print_doc(
    mut doc: DocBuilder,
    root: Int32,
    opts: FormatOptions,
    cancel: CancelToken,
    initial_indent_cols: Int = 0,
    apply_final_newline: Bool = True,
    emit_initial_indent: Bool = False,
) -> Tuple[Bool, String, Bool]:
    """Render `root` in `doc` to a formatted UTF-8 string.

    Returns `(ok, text, cancelled)`.
    """
    if cancel.is_cancelled():
        return (False, "", True)
    if root == DOC_NONE:
        return (True, "", False)

    doc.propagate_breaks(root)
    var wm = _compute_flat_widths(doc, root, cancel)
    if wm[2]:
        return (False, "", True)
    var widths = wm[0].copy()
    var memo_gids = wm[1].copy()
    var group_broken = List[Bool](length=Int(doc.next_group_id), fill=False)

    var out = List[UInt8](capacity=len(doc.text_pool) + 256)
    var cmds = List[_PrintCmd](capacity=128)
    var line_suffixes = List[_PrintCmd](capacity=8)
    var pos = 0
    var verbatim_end = 0
    var flushing_suffix = False
    var flush_target_len = -1
    var line_has_verbatim_trailing = False
    var step_counter = 0
    var cancelled = False
    var max_width = opts.line_length
    var tab_size = opts.tab_size
    var insert_spaces = opts.insert_spaces
    var trim_ws = opts.trim_trailing_whitespace

    if emit_initial_indent and initial_indent_cols > 0:
        _emit_indent(out, initial_indent_cols, tab_size, insert_spaces)
        pos = initial_indent_cols

    cmds.append(_PrintCmd(root, Int32(initial_indent_cols), 0, MODE_BREAK))

    while len(cmds) > 0:
        step_counter += 1
        if (step_counter & 255) == 0 and cancel.is_cancelled():
            return (False, "", True)

        var cmd = cmds.pop()
        if flushing_suffix and len(cmds) <= flush_target_len:
            flushing_suffix = False
            flush_target_len = -1
        if cmd.doc_id == DOC_NONE:
            continue
        var el = doc.elems[Int(cmd.doc_id)]
        var k = el.kind

        if k == DOC_TEXT:
            var s = Int(el.a)
            var n = Int(el.b)
            for i in range(n):
                out.append(doc.text_pool[s + i])
            if el.width >= 0:
                pos += Int(el.width)
            else:
                pos = last_line_display_width(doc.text_pool[s : s + n])
            line_has_verbatim_trailing = False
        elif k == DOC_RAW_VERBATIM:
            var s = Int(el.a) + Int(cmd.fill_off)
            var n = Int(el.b) - Int(cmd.fill_off)
            if el.width < 0 and len(line_suffixes) > 0 and not flushing_suffix:
                # Emit up to the first newline, flush pending line suffixes, then emit the rest.
                var first_nl = n
                for i in range(n):
                    var b = doc.text_pool[s + i]
                    if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                        first_nl = i
                        break
                if first_nl < n:
                    for i in range(first_nl):
                        out.append(doc.text_pool[s + i])
                    verbatim_end = len(out)
                    _schedule_suffix_flush(
                        cmds,
                        line_suffixes,
                        flushing_suffix,
                        flush_target_len,
                        _PrintCmd(
                            cmd.doc_id,
                            cmd.indent,
                            cmd.fill_off + Int32(first_nl),
                            cmd.mode,
                        ),
                    )
                    continue
            for i in range(n):
                out.append(doc.text_pool[s + i])
            verbatim_end = len(out)
            if cmd.fill_off == 0 and el.width >= 0:
                pos += Int(el.width)
            else:
                pos = last_line_display_width(doc.text_pool[s : s + n])
            line_has_verbatim_trailing = n > 0 and (
                doc.text_pool[s + n - 1] == UInt8(ord("\n"))
                or doc.text_pool[s + n - 1] == UInt8(ord("\r"))
            )
        elif k == DOC_SPACE:
            out.append(UInt8(ord(" ")))
            pos += 1
            line_has_verbatim_trailing = False
        elif k == DOC_EXPAND_PARENT:
            pass
        elif k == DOC_LINE_SUFFIX:
            if flushing_suffix:
                if el.a != DOC_NONE:
                    cmds.append(_PrintCmd(el.a, cmd.indent, 0, cmd.mode))
            else:
                line_suffixes.append(_PrintCmd(el.a, cmd.indent, 0, cmd.mode))
        elif k == DOC_HARD_LINE or k == DOC_EMPTY_LINE:
            if len(line_suffixes) > 0 and not flushing_suffix:
                _schedule_suffix_flush(
                    cmds, line_suffixes, flushing_suffix, flush_target_len, cmd
                )
                continue
            if trim_ws:
                _trim_line_trailing_ws(out, verbatim_end)
            out.append(UInt8(ord("\n")))
            if k == DOC_EMPTY_LINE:
                pos = 0
            else:
                var ind = Int(cmd.indent)
                _emit_indent(out, ind, tab_size, insert_spaces)
                pos = ind
            line_has_verbatim_trailing = False
        elif k == DOC_SOFT_LINE:
            if cmd.mode == MODE_BREAK:
                if len(line_suffixes) > 0 and not flushing_suffix:
                    _schedule_suffix_flush(
                        cmds,
                        line_suffixes,
                        flushing_suffix,
                        flush_target_len,
                        cmd,
                    )
                    continue
                if trim_ws:
                    _trim_line_trailing_ws(out, verbatim_end)
                out.append(UInt8(ord("\n")))
                var ind = Int(cmd.indent)
                _emit_indent(out, ind, tab_size, insert_spaces)
                pos = ind
                line_has_verbatim_trailing = False
        elif k == DOC_SOFT_LINE_OR_SPACE:
            if cmd.mode == MODE_BREAK:
                if len(line_suffixes) > 0 and not flushing_suffix:
                    _schedule_suffix_flush(
                        cmds,
                        line_suffixes,
                        flushing_suffix,
                        flush_target_len,
                        cmd,
                    )
                    continue
                if trim_ws:
                    _trim_line_trailing_ws(out, verbatim_end)
                out.append(UInt8(ord("\n")))
                var ind = Int(cmd.indent)
                _emit_indent(out, ind, tab_size, insert_spaces)
                pos = ind
                line_has_verbatim_trailing = False
            else:
                out.append(UInt8(ord(" ")))
                pos += 1
                line_has_verbatim_trailing = False
        elif k == DOC_INDENT:
            if el.a != DOC_NONE:
                cmds.append(
                    _PrintCmd(el.a, cmd.indent + Int32(tab_size), 0, cmd.mode)
                )
        elif k == DOC_DEDENT:
            if el.a != DOC_NONE:
                var ni = cmd.indent - Int32(tab_size)
                if ni < 0:
                    ni = 0
                cmds.append(_PrintCmd(el.a, ni, 0, cmd.mode))
        elif k == DOC_GROUP:
            var gid = el.b
            var forced = (el.flags & DOC_FLAG_SHOULD_BREAK) != 0
            var next_mode = MODE_BREAK
            if not forced and el.a != DOC_NONE:
                var rem = max_width - pos
                var fits = _fits_group_with_lookahead(
                    doc,
                    widths,
                    memo_gids,
                    group_broken,
                    el.a,
                    cmd.indent,
                    rem,
                    cmds,
                    cancel,
                    cancelled,
                )
                if cancelled:
                    return (False, "", True)
                if fits:
                    next_mode = MODE_FLAT
            if gid >= 0 and Int(gid) < len(group_broken):
                group_broken[Int(gid)] = next_mode == MODE_BREAK
            if el.a != DOC_NONE:
                cmds.append(_PrintCmd(el.a, cmd.indent, 0, next_mode))
        elif k == DOC_IF_BREAK:
            var gid = el.c
            var use_break = cmd.mode == MODE_BREAK
            if gid >= 0 and Int(gid) < len(group_broken):
                use_break = group_broken[Int(gid)]
            var branch = el.a if use_break else el.b
            if branch != DOC_NONE:
                cmds.append(_PrintCmd(branch, cmd.indent, 0, cmd.mode))
        elif k == DOC_CONCAT:
            var start = Int(el.a)
            var count = Int(el.b)
            for i in range(count):
                var ch = doc.children[start + count - 1 - i]
                if ch != DOC_NONE:
                    cmds.append(_PrintCmd(ch, cmd.indent, 0, cmd.mode))
        elif k == DOC_FILL:
            var start = Int(el.a) + Int(cmd.fill_off)
            var count = Int(el.b) - Int(cmd.fill_off)
            if count == 1:
                var c0 = doc.children[start]
                if c0 != DOC_NONE:
                    cmds.append(_PrintCmd(c0, cmd.indent, 0, cmd.mode))
            elif count >= 2:
                var content = doc.children[start]
                var sep = doc.children[start + 1]
                var rem = max_width - pos
                var rem_after_c = rem
                var content_fits = content == DOC_NONE or _fits_flat_rem(
                    doc,
                    widths,
                    memo_gids,
                    group_broken,
                    content,
                    cmd.indent,
                    rem_after_c,
                    cancel,
                    cancelled,
                )
                if cancelled:
                    return (False, "", True)
                var content_mode = MODE_FLAT if content_fits else MODE_BREAK
                if count == 2:
                    if sep != DOC_NONE:
                        cmds.append(_PrintCmd(sep, cmd.indent, 0, content_mode))
                    if content != DOC_NONE:
                        cmds.append(
                            _PrintCmd(content, cmd.indent, 0, content_mode)
                        )
                else:
                    var nxt = doc.children[start + 2]
                    var pair_fits = content_fits
                    if pair_fits and sep != DOC_NONE:
                        pair_fits = _fits_flat_rem(
                            doc,
                            widths,
                            memo_gids,
                            group_broken,
                            sep,
                            cmd.indent,
                            rem_after_c,
                            cancel,
                            cancelled,
                        )
                        if cancelled:
                            return (False, "", True)
                    if pair_fits and nxt != DOC_NONE:
                        pair_fits = _fits_flat_rem(
                            doc,
                            widths,
                            memo_gids,
                            group_broken,
                            nxt,
                            cmd.indent,
                            rem_after_c,
                            cancel,
                            cancelled,
                        )
                        if cancelled:
                            return (False, "", True)
                    var sep_mode = MODE_FLAT if pair_fits else MODE_BREAK
                    # O(1) cursor advance — never mutates `doc.elems` or `doc.children`.
                    cmds.append(
                        _PrintCmd(
                            cmd.doc_id, cmd.indent, cmd.fill_off + 2, cmd.mode
                        )
                    )
                    if sep != DOC_NONE:
                        cmds.append(_PrintCmd(sep, cmd.indent, 0, sep_mode))
                    if content != DOC_NONE:
                        cmds.append(
                            _PrintCmd(content, cmd.indent, 0, content_mode)
                        )
        elif k == DOC_BEST_FITTING:
            var start = Int(el.a)
            var count = Int(el.b)
            var rem = max_width - pos
            var chosen = doc.children[start + count - 1]
            for i in range(count - 1):
                var cand = doc.children[start + i]
                if cand != DOC_NONE:
                    var fits = _fits_flat(
                        doc,
                        widths,
                        memo_gids,
                        group_broken,
                        cand,
                        cmd.indent,
                        rem,
                        cancel,
                        cancelled,
                    )
                    if cancelled:
                        return (False, "", True)
                    if fits:
                        chosen = cand
                        break
            if chosen != DOC_NONE:
                cmds.append(_PrintCmd(chosen, cmd.indent, 0, MODE_BREAK))

        if len(cmds) == 0 and len(line_suffixes) > 0:
            _schedule_suffix_flush(
                cmds, line_suffixes, flushing_suffix, flush_target_len, None
            )

    if trim_ws and not line_has_verbatim_trailing:
        _trim_line_trailing_ws(out, verbatim_end)

    if apply_final_newline and not line_has_verbatim_trailing:
        if opts.trim_final_newlines:
            while len(out) > verbatim_end and out[len(out) - 1] == UInt8(
                ord("\n")
            ):
                _ = out.pop()
            if opts.insert_final_newline and len(out) > 0:
                if len(out) != verbatim_end or out[len(out) - 1] != UInt8(
                    ord("\n")
                ):
                    out.append(UInt8(ord("\n")))
        elif opts.insert_final_newline and len(out) > 0:
            if out[len(out) - 1] != UInt8(ord("\n")):
                out.append(UInt8(ord("\n")))

    return (True, String(unsafe_from_utf8=out), False)
