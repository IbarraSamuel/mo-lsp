"""Comment directive handling (`# fmt: off/on/skip`) and trivia extraction helpers."""

from std.collections import List, Optional

from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

comptime FMT_DIR_NONE: UInt8 = 0
comptime FMT_DIR_OFF: UInt8 = 1
comptime FMT_DIR_ON: UInt8 = 2
comptime FMT_DIR_SKIP: UInt8 = 3


@always_inline
def _is_hws(b: UInt8) -> Bool:
    return b == UInt8(ord(" ")) or b == UInt8(ord("\t"))


def _match_directive_keyword(
    bytes: Span[UInt8, _], pos: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    var klen = len(kbs)
    if pos + klen > len(bytes):
        return False
    for i in range(klen):
        if bytes[pos + i] != kbs[i]:
            return False
    var after = pos + klen
    if after < len(bytes):
        var b = bytes[after]
        if (
            (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
            or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
            or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
            or b == UInt8(ord("_"))
        ):
            return False
    return True


def comment_directive_bytes(bytes: Span[UInt8, _]) -> UInt8:
    """Classify a `TOK_COMMENT` byte span as `FMT_DIR_{NONE,OFF,ON,SKIP}`."""
    var n = len(bytes)
    var i = 0
    if i >= n or bytes[i] != UInt8(ord("#")):
        return FMT_DIR_NONE
    i += 1
    while i < n and _is_hws(bytes[i]):
        i += 1
    # Match `fmt`
    if i + 3 > n:
        return FMT_DIR_NONE
    if (
        bytes[i] != UInt8(ord("f"))
        or bytes[i + 1] != UInt8(ord("m"))
        or bytes[i + 2] != UInt8(ord("t"))
    ):
        return FMT_DIR_NONE
    i += 3
    while i < n and _is_hws(bytes[i]):
        i += 1
    if i >= n or bytes[i] != UInt8(ord(":")):
        return FMT_DIR_NONE
    i += 1
    while i < n and _is_hws(bytes[i]):
        i += 1
    if _match_directive_keyword(bytes, i, "off"):
        return FMT_DIR_OFF
    if _match_directive_keyword(bytes, i, "on"):
        return FMT_DIR_ON
    if _match_directive_keyword(bytes, i, "skip"):
        return FMT_DIR_SKIP
    return FMT_DIR_NONE


def comment_directive(arena: GreenArena, tok: GreenHandle) -> UInt8:
    if not tok.is_token() or arena.child_kind(tok) != SyntaxKind.TOK_COMMENT:
        return FMT_DIR_NONE
    return comment_directive_bytes(arena.token_bytes_span(tok))


def is_fmt_off_comment(arena: GreenArena, tok: GreenHandle) -> Bool:
    return comment_directive(arena, tok) == FMT_DIR_OFF


def is_fmt_on_comment(arena: GreenArena, tok: GreenHandle) -> Bool:
    return comment_directive(arena, tok) == FMT_DIR_ON


def is_fmt_skip_comment(arena: GreenArena, tok: GreenHandle) -> Bool:
    return comment_directive(arena, tok) == FMT_DIR_SKIP


def trim_comment_text(arena: GreenArena, tok: GreenHandle, trim_trailing: Bool) -> String:
    """Return comment token bytes, optionally trimming trailing spaces/tabs only."""
    var bs = arena.token_bytes_span(tok)
    var end = len(bs)
    if trim_trailing:
        while end > 0 and _is_hws(bs[end - 1]):
            end -= 1
    if end == 0:
        return ""
    return String(StringSpan(unsafe_from_utf8=bs[0:end]))


def node_has_interior_comment(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if any `TOK_COMMENT` appears anywhere inside subtree `node`."""
    if node.is_token():
        return arena.child_kind(node) == SyntaxKind.TOK_COMMENT
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            if arena.child_kind(cur) == SyntaxKind.TOK_COMMENT:
                return True
            continue
        var clen = arena.node_child_count(cur)
        for i in range(clen):
            stack.append(arena.node_child_at(cur, i))
    return False


def node_has_fmt_off_or_on(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if any `# fmt: off` or `# fmt: on` directive lives in `node`."""
    var stack = List[GreenHandle](capacity=16)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            var d = comment_directive(arena, cur)
            if d == FMT_DIR_OFF or d == FMT_DIR_ON:
                return True
            continue
        var clen = arena.node_child_count(cur)
        for i in range(clen):
            stack.append(arena.node_child_at(cur, i))
    return False


def trivia_group_has_directive(
    arena: GreenArena, node: GreenHandle, target_dir: UInt8
) -> Bool:
    var stack = List[GreenHandle](capacity=8)
    stack.append(node)
    while len(stack) > 0:
        var cur = stack.pop()
        if cur.is_token():
            if comment_directive(arena, cur) == target_dir:
                return True
            continue
        var clen = arena.node_child_count(cur)
        for i in range(clen):
            stack.append(arena.node_child_at(cur, i))
    return False


def node_has_trailing_fmt_skip(arena: GreenArena, node: GreenHandle) -> Bool:
    """Return True if `node` (or its `HEADER` line) carries an inline `# fmt: skip`."""
    if not node.is_node():
        return False
    var k = arena.child_kind(node)
    if k == SyntaxKind.TRIVIA_GROUP:
        return False
    if (
        k.is_decl_node()
        or k == SyntaxKind.IMPORT_STMT
        or k == SyntaxKind.COMPOUND_STMT
    ):
        for i in range(arena.node_child_count(node)):
            var ch = arena.node_child_at(node, i)
            if arena.child_kind(ch) == SyntaxKind.HEADER:
                return _header_or_line_has_fmt_skip(arena, ch)
        return False
    return _header_or_line_has_fmt_skip(arena, node)


def _first_same_line_comment(
    arena: GreenArena, node: GreenHandle
) -> Tuple[Optional[GreenHandle], Bool]:
    """Return `(first_comment_before_nl, saw_newline)` scanning `node` in source order."""
    if node.is_token():
        var ck = arena.child_kind(node)
        if ck == SyntaxKind.TOK_NEWLINE:
            return (None, True)
        if ck == SyntaxKind.TOK_COMMENT:
            return (node, False)
        return (None, False)
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_NEWLINE:
            return (None, True)
        if ck == SyntaxKind.TOK_COMMENT:
            return (ch, False)
        if ck == SyntaxKind.TRIVIA_GROUP:
            var sub = _first_same_line_comment(arena, ch)
            if sub[0] or sub[1]:
                return sub
    return (None, False)


def _header_or_line_has_fmt_skip(
    arena: GreenArena, node: GreenHandle
) -> Bool:
    var n = arena.node_child_count(node)
    var last_sig = -1
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if not ck.is_trivia() and ck != SyntaxKind.TRIVIA_GROUP:
            last_sig = i
    if last_sig < 0:
        return False
    for i in range(last_sig + 1, n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_NEWLINE:
            return False
        if ck == SyntaxKind.TOK_COMMENT:
            if is_fmt_skip_comment(arena, ch):
                return True
        elif ck == SyntaxKind.TRIVIA_GROUP:
            var sub = _first_same_line_comment(arena, ch)
            if sub[0]:
                if is_fmt_skip_comment(arena, sub[0].value()):
                    return True
            if sub[1]:
                return False
    # Also check trailing comment nested on last significant child (e.g. compound header clause)
    var last_ch = arena.node_child_at(node, last_sig)
    if last_ch.is_node():
        return _header_or_line_has_fmt_skip(arena, last_ch)
    return False


@fieldwise_init
struct TriviaLine(Copyable, Movable):
    """One comment line inside a trivia group plus blank lines immediately before it."""

    var blanks_before: Int
    var comment: GreenHandle

    def __init__(out self, *, copy: Self):
        self.blanks_before = copy.blanks_before
        self.comment = copy.comment


def collect_trivia_lines(
    arena: GreenArena, node: GreenHandle
) -> Tuple[List[TriviaLine], Int]:
    """Walk a `TRIVIA_GROUP` linearly returning `(comment_lines, trailing_blank_lines)`.

    Never double-emits comments on comment-only modules or blocks because each
    `TOK_COMMENT` token is visited exactly once in source order.
    """
    var lines = List[TriviaLine]()
    var cur_blanks = 0
    var line_has_comment = False
    if node.is_node():
        for i in range(arena.node_child_count(node)):
            var ch = arena.node_child_at(node, i)
            var k = arena.child_kind(ch)
            if k == SyntaxKind.TOK_COMMENT:
                lines.append(TriviaLine(cur_blanks, ch))
                cur_blanks = 0
                line_has_comment = True
            elif k == SyntaxKind.TOK_NEWLINE:
                if not line_has_comment:
                    cur_blanks += 1
                line_has_comment = False
            elif k == SyntaxKind.TRIVIA_GROUP:
                var sub = collect_trivia_lines(arena, ch)
                for j in range(len(sub[0])):
                    var item = sub[0][j].copy()
                    if j == 0:
                        item.blanks_before += cur_blanks
                        cur_blanks = 0
                    lines.append(item^)
                cur_blanks += sub[1]
                line_has_comment = False
    return (lines^, cur_blanks)


def extract_line_trailing_comment(
    arena: GreenArena, node: GreenHandle
) -> Optional[GreenHandle]:
    """Return direct inline trailing `TOK_COMMENT` after the last non-trivia child."""
    if not node.is_node():
        return None
    var n = arena.node_child_count(node)
    var last_sig = -1
    for i in range(n):
        var ck = arena.child_kind(arena.node_child_at(node, i))
        if not ck.is_trivia() and ck != SyntaxKind.TRIVIA_GROUP:
            last_sig = i
    var start = last_sig + 1 if last_sig >= 0 else 0
    for i in range(start, n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_NEWLINE:
            return None
        if ck == SyntaxKind.TOK_COMMENT:
            return ch
        if ck == SyntaxKind.TRIVIA_GROUP:
            var sub = _first_same_line_comment(arena, ch)
            if sub[0]:
                return sub[0]
            if sub[1]:
                return None
    return None


def _find_directive_line_rec(
    arena: GreenArena,
    node: GreenHandle,
    node_start: Int,
    mut line_start: Int,
    mut matched: Bool,
    target_dir: UInt8,
    min_byte: Int,
) -> Optional[Tuple[Int, Int]]:
    var off = node_start
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var tlen = Int(arena.child_text_len(ch))
        if ch.is_token():
            var k = arena.child_kind(ch)
            if (
                off >= min_byte
                and k == SyntaxKind.TOK_COMMENT
                and comment_directive(arena, ch) == target_dir
            ):
                matched = True
            off += tlen
            if k == SyntaxKind.TOK_NEWLINE:
                if matched:
                    return (line_start, off)
                line_start = off
        else:
            var sub = _find_directive_line_rec(
                arena, ch, off, line_start, matched, target_dir, min_byte
            )
            if sub:
                return sub
            off += tlen
    return None


def find_directive_byte_in_trivia(
    arena: GreenArena,
    node: GreenHandle,
    node_start_byte: Int,
    target_dir: UInt8,
    min_byte: Int = 0,
) -> Optional[Tuple[Int, Int]]:
    """Return `(line_start_byte, line_end_byte)` of the first line inside `node`
    at or after `min_byte` containing `target_dir` (`FMT_DIR_OFF` or `FMT_DIR_ON`).

    Recurses through nested `TRIVIA_GROUP`, `HEADER`, `BLOCK`, and statement/decl nodes.
    """
    if not node.is_node():
        return None
    var line_start = node_start_byte
    var matched = False
    var found = _find_directive_line_rec(
        arena, node, node_start_byte, line_start, matched, target_dir, min_byte
    )
    if found:
        return found
    if matched:
        return (line_start, node_start_byte + Int(arena.child_text_len(node)))
    return None


def node_first_inline_fmt_dir(
    arena: GreenArena, node: GreenHandle, target_dir: UInt8
) -> Bool:
    """Return True if `node` (or its `HEADER` line) carries an inline `# fmt: off/on`."""
    if not node.is_node():
        return False
    var k = arena.child_kind(node)
    if k == SyntaxKind.TRIVIA_GROUP:
        return False
    if (
        k.is_decl_node()
        or k == SyntaxKind.IMPORT_STMT
        or k == SyntaxKind.COMPOUND_STMT
    ):
        for i in range(arena.node_child_count(node)):
            var ch = arena.node_child_at(node, i)
            if arena.child_kind(ch) == SyntaxKind.HEADER:
                return _header_or_line_has_fmt_dir(arena, ch, target_dir)
        return False
    return _header_or_line_has_fmt_dir(arena, node, target_dir)


def _header_or_line_has_fmt_dir(
    arena: GreenArena, node: GreenHandle, target_dir: UInt8
) -> Bool:
    var n = arena.node_child_count(node)
    var last_sig = -1
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if not ck.is_trivia() and ck != SyntaxKind.TRIVIA_GROUP:
            last_sig = i
    if last_sig < 0:
        return False
    for i in range(last_sig + 1, n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TOK_NEWLINE:
            return False
        if ck == SyntaxKind.TOK_COMMENT:
            if comment_directive(arena, ch) == target_dir:
                return True
        elif ck == SyntaxKind.TRIVIA_GROUP:
            var sub = _first_same_line_comment(arena, ch)
            if sub[0]:
                if comment_directive(arena, sub[0].value()) == target_dir:
                    return True
            if sub[1]:
                return False
    var last_ch = arena.node_child_at(node, last_sig)
    if last_ch.is_node():
        return _header_or_line_has_fmt_dir(arena, last_ch, target_dir)
    return False
