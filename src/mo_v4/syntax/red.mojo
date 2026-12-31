"""Cheap ephemeral RedNode cursor computing byte offsets and (line, col) on demand.

Uses cached `text_len` and `nl_count` stored on `GreenNodeData` / `GreenTokenData`
so skipping newline-free siblings is O(1) and LSP (line, col) resolution runs in
O(depth + local siblings) without scanning untouched bodies.
"""

from std.hash import Hasher

from .green import GreenArena, GreenHandle
from .syntax_kind import SyntaxKind


@fieldwise_init
struct RedPos(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """0-based byte offset and (line, byte-column) position computed from a green tree.
    """

    var byte_offset: UInt32
    var line: UInt32
    var col: UInt32

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return (
            self.byte_offset == other.byte_offset
            and self.line == other.line
            and self.col == other.col
        )

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def __hash__[H: Hasher](self, mut hasher: H):
        self.byte_offset.__hash__(hasher)
        self.line.__hash__(hasher)
        self.col.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        writer.write(t"({self.byte_offset}: {self.line}:{self.col})")


def _advance_pos_bytes(
    arena: GreenArena,
    tok: GreenHandle,
    rel_end: Int,
    mut line: UInt32,
    mut col: UInt32,
):
    var tbs = arena.token_bytes_span(tok)
    var limit = rel_end
    if limit > len(tbs):
        limit = len(tbs)
    var i = 0
    while i < limit:
        var b = tbs[i]
        if b == UInt8(ord("\n")):
            line += 1
            col = 0
            i += 1
        elif b == UInt8(ord("\r")):
            line += 1
            col = 0
            if i + 1 < limit and tbs[i + 1] == UInt8(ord("\n")):
                i += 2
            else:
                i += 1
        else:
            col += 1
            i += 1


@always_inline
def _advance_pos_child(
    arena: GreenArena,
    ch: GreenHandle,
    mut off: UInt32,
    mut line: UInt32,
    mut col: UInt32,
):
    var tlen = arena.child_text_len(ch)
    var nl = arena.child_nl_count(ch)
    off += tlen
    if nl == 0:
        col += tlen
    else:
        line += nl
        col = arena.trailing_col_bytes(ch)


def line_col_at(
    arena: GreenArena,
    root: GreenHandle,
    target_byte: UInt32,
    start_byte: UInt32 = 0,
    start_line: UInt32 = 0,
    start_col: UInt32 = 0,
) -> RedPos:
    """Compute `(target_byte, line, col)` in O(depth + local siblings) using cached nl_count.
    """
    var cur = root
    var off = start_byte
    var line = start_line
    var col = start_col

    if target_byte <= start_byte:
        return RedPos(start_byte, start_line, start_col)

    var total_end = start_byte + arena.child_text_len(root)
    var clamped = target_byte if target_byte <= total_end else total_end

    while cur.is_node():
        var nd = arena.node_data(cur)
        var clen = Int(nd.children_len)
        var descended = False
        for i in range(clen):
            var ch = arena.node_child_at(cur, i)
            var tlen = arena.child_text_len(ch)
            var ch_end = off + tlen
            if clamped < ch_end:
                cur = ch
                descended = True
                break
            _advance_pos_child(arena, ch, off, line, col)
            if clamped == off:
                return RedPos(off, line, col)
        if not descended:
            return RedPos(off, line, col)

    # Descended into a single token containing `clamped`.
    var rel = Int(clamped - off)
    if rel > 0:
        if arena.child_nl_count(cur) == 0:
            col += UInt32(rel)
        else:
            _advance_pos_bytes(arena, cur, rel, line, col)
        off = clamped
    return RedPos(off, line, col)


def token_at_offset(
    arena: GreenArena,
    root: GreenHandle,
    target_byte: UInt32,
) -> RedNode:
    """Return leaf token `RedNode` covering `target_byte` in O(depth + siblings).

    Returns an invalid `RedNode` if `root` is invalid, empty, or `target_byte`
    is at or past the end of the tree.
    """
    if not root.is_valid():
        return RedNode(GreenHandle.INVALID, 0, 0, 0, -1)
    var total_len = arena.child_text_len(root)
    if total_len == 0 or target_byte >= total_len:
        return RedNode(GreenHandle.INVALID, 0, 0, 0, -1)

    var cur = root
    var off: UInt32 = 0
    var line: UInt32 = 0
    var col: UInt32 = 0
    var cidx: Int32 = -1

    while cur.is_node():
        var clen = arena.node_child_count(cur)
        var descended = False
        for i in range(clen):
            var ch = arena.node_child_at(cur, i)
            var tlen = arena.child_text_len(ch)
            var ch_end = off + tlen
            if target_byte < ch_end:
                cur = ch
                cidx = Int32(i)
                descended = True
                break
            _advance_pos_child(arena, ch, off, line, col)
        if not descended:
            return RedNode(GreenHandle.INVALID, 0, 0, 0, -1)

    return RedNode(cur, off, line, col, cidx)


def covering_node(
    arena: GreenArena,
    root: GreenHandle,
    start_byte: UInt32,
    end_byte: UInt32,
) -> RedNode:
    """Return the deepest interior node covering `[start_byte, end_byte]`.

    If `root` is invalid or a token, returns `RedNode.root(root)`. When
    `start_byte == end_byte`, descends into the deepest interior node whose
    span contains `start_byte` (using `[start, end)` except at EOF).
    """
    if not root.is_valid() or not root.is_node():
        return RedNode(root, 0, 0, 0, -1)
    var total_len = arena.child_text_len(root)
    var req_start = start_byte if start_byte <= total_len else total_len
    var req_end = end_byte if end_byte <= total_len else total_len
    if req_end < req_start:
        req_end = req_start

    var cur = root
    var off: UInt32 = 0
    var line: UInt32 = 0
    var col: UInt32 = 0
    var cidx: Int32 = -1

    while cur.is_node():
        var clen = arena.node_child_count(cur)
        var child_off = off
        var child_line = line
        var child_col = col
        var next_cur = GreenHandle.INVALID
        var next_off: UInt32 = 0
        var next_line: UInt32 = 0
        var next_col: UInt32 = 0
        var next_idx: Int32 = -1

        for i in range(clen):
            var ch = arena.node_child_at(cur, i)
            var tlen = arena.child_text_len(ch)
            var ch_end = child_off + tlen
            if ch.is_node():
                if req_start == req_end:
                    var matches = (
                        child_off <= req_start and req_start < ch_end
                    ) or (
                        req_start == total_len
                        and tlen > 0
                        and ch_end == total_len
                    )
                    if matches:
                        next_cur = ch
                        next_off = child_off
                        next_line = child_line
                        next_col = child_col
                        next_idx = Int32(i)
                        break
                elif child_off <= req_start and req_end <= ch_end:
                    next_cur = ch
                    next_off = child_off
                    next_line = child_line
                    next_col = child_col
                    next_idx = Int32(i)
                    break
            _advance_pos_child(arena, ch, child_off, child_line, child_col)
            if child_off > req_start:
                break

        if not next_cur.is_valid():
            break
        cur = next_cur
        off = next_off
        line = next_line
        col = next_col
        cidx = next_idx

    return RedNode(cur, off, line, col, cidx)


@fieldwise_init
struct RedNode(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """Lightweight ephemeral cursor (20 bytes) over a GreenHandle carrying computed position.
    """

    var green: GreenHandle
    var byte_offset: UInt32
    var line: UInt32
    var col: UInt32
    var child_idx: Int32

    @staticmethod
    @always_inline
    def root(handle: GreenHandle) -> Self:
        return Self(handle, 0, 0, 0, -1)

    @always_inline
    def is_valid(self) -> Bool:
        return self.green.is_valid()

    @always_inline
    def is_node(self) -> Bool:
        return self.green.is_node()

    @always_inline
    def is_token(self) -> Bool:
        return self.green.is_token()

    @always_inline
    def start(self) -> UInt32:
        return self.byte_offset

    @always_inline
    def end(self, arena: GreenArena) -> UInt32:
        return self.byte_offset + arena.child_text_len(self.green)

    @always_inline
    def text_len(self, arena: GreenArena) -> UInt32:
        return arena.child_text_len(self.green)

    @always_inline
    def nl_count(self, arena: GreenArena) -> UInt32:
        return arena.child_nl_count(self.green)

    @always_inline
    def kind(self, arena: GreenArena) -> SyntaxKind:
        return arena.child_kind(self.green)

    @always_inline
    def flags(self, arena: GreenArena) -> UInt16:
        return arena.child_flags(self.green)

    @always_inline
    def indent_cols(self, arena: GreenArena) -> Int16:
        if not self.green.is_node():
            return 0
        return arena.node_indent_cols(self.green)

    @always_inline
    def child_count(self, arena: GreenArena) -> Int:
        return arena.node_child_count(self.green)

    @always_inline
    def start_pos(self) -> RedPos:
        return RedPos(self.byte_offset, self.line, self.col)

    def end_pos(self, arena: GreenArena) -> RedPos:
        var nl = arena.child_nl_count(self.green)
        var tlen = arena.child_text_len(self.green)
        if nl == 0:
            return RedPos(self.byte_offset + tlen, self.line, self.col + tlen)
        return RedPos(
            self.byte_offset + tlen,
            self.line + nl,
            arena.trailing_col_bytes(self.green),
        )

    def child(self, arena: GreenArena, idx: Int) -> RedNode:
        """Compute exact offset, line, and column of child `idx` using cached sibling metadata.
        """
        var off = self.byte_offset
        var line = self.line
        var col = self.col
        for i in range(idx):
            _advance_pos_child(
                arena, arena.node_child_at(self.green, i), off, line, col
            )
        return RedNode(
            arena.node_child_at(self.green, idx), off, line, col, Int32(idx)
        )

    def position_at(self, arena: GreenArena, abs_byte: UInt32) -> RedPos:
        return line_col_at(
            arena,
            self.green,
            abs_byte,
            self.byte_offset,
            self.line,
            self.col,
        )

    def text(self, arena: GreenArena) -> String:
        return arena.render(self.green)
