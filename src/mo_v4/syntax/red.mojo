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
    """0-based byte offset and (line, byte-column) position computed from a green tree."""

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
    var td = arena.token_data(tok)
    var s = Int(td.text_off)
    var limit = rel_end
    if limit > Int(td.text_len):
        limit = Int(td.text_len)
    var i = 0
    while i < limit:
        var b = arena.text_pool[s + i]
        if b == UInt8(ord("\n")):
            line += 1
            col = 0
            i += 1
        elif b == UInt8(ord("\r")):
            line += 1
            col = 0
            if i + 1 < limit and arena.text_pool[s + i + 1] == UInt8(ord("\n")):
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
    """Compute `(target_byte, line, col)` in O(depth + local siblings) using cached nl_count."""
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
        var cstart = Int(nd.children_start)
        var clen = Int(nd.children_len)
        var descended = False
        for i in range(clen):
            var ch = arena.children[cstart + i]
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


@fieldwise_init
struct RedNode(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """Lightweight ephemeral cursor (20 bytes) over a GreenHandle carrying computed position."""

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
        """Compute exact offset, line, and column of child `idx` using cached sibling metadata."""
        var off = self.byte_offset
        var line = self.line
        var col = self.col
        var nd = arena.node_data(self.green)
        var cstart = Int(nd.children_start)
        for i in range(idx):
            _advance_pos_child(arena, arena.children[cstart + i], off, line, col)
        return RedNode(arena.children[cstart + idx], off, line, col, Int32(idx))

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
