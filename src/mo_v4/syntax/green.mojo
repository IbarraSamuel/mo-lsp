"""Flat hash-consed GreenArena with compact 4-byte tagged UInt32 child handles.

Design highlights (promoting S0 spike recommendations):
- `GreenHandle` is a 4-byte tagged `UInt32` (bit 31 = 1 for token, 0 for node),
  shrinking child slots 18x compared to S0's 72-byte `GreenChild`.
- `GreenTokenData` is 16 bytes (kind, flags, text_len, text_off into text_pool, nl_count).
- `GreenNodeData` is 32 bytes (kind, flags, indent_cols, text_len, nl_count,
  children_start, children_len, 64-bit structural hash).
- Neither nodes nor tokens store absolute byte offsets or parent pointers.
- Identical tokens (up to 512 B for skipped bodies) and identical interior nodes
  are hash-consed in open-addressed tables inside `GreenArena`.
- Full trivia retention guarantees byte-exact lossless `render_green(arena, root) == src`.
"""

from std.collections import ImmSpan, List, Optional
from std.hash import Hasher
from std.memory import ArcPointer

from mo_v4.base import fnv1a_64

from .syntax_kind import FLAG_HAS_TAB, SyntaxKind

comptime HANDLE_TOKEN_BIT: UInt32 = 0x8000_0000
comptime HANDLE_INDEX_MASK: UInt32 = 0x7FFF_FFFF
comptime HANDLE_INVALID_RAW: UInt32 = 0xFFFF_FFFF
comptime TABLE_EMPTY: UInt32 = 0xFFFF_FFFF
comptime MAX_HASH_CONS_SKIP_BODY_LEN: Int = 512


@fieldwise_init
struct GreenHandle(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Compact 4-byte tagged handle referencing a node or token inside a GreenArena.
    """

    var raw: UInt32

    comptime INVALID = Self(HANDLE_INVALID_RAW)

    @staticmethod
    @always_inline
    def node(idx: UInt32) -> Self:
        return Self(idx & HANDLE_INDEX_MASK)

    @staticmethod
    @always_inline
    def token(idx: UInt32) -> Self:
        return Self((idx & HANDLE_INDEX_MASK) | HANDLE_TOKEN_BIT)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != HANDLE_INVALID_RAW

    @always_inline
    def is_token(self) -> Bool:
        return (
            self.raw != HANDLE_INVALID_RAW
            and (self.raw & HANDLE_TOKEN_BIT) != 0
        )

    @always_inline
    def is_node(self) -> Bool:
        return (
            self.raw != HANDLE_INVALID_RAW
            and (self.raw & HANDLE_TOKEN_BIT) == 0
        )

    @always_inline
    def index(self) -> Int:
        return Int(self.raw & HANDLE_INDEX_MASK)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.raw == other.raw

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.raw != other.raw

    def __hash__[H: Hasher](self, mut hasher: H):
        self.raw.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        if not self.is_valid():
            writer.write("GreenHandle(INVALID)")
        elif self.is_token():
            writer.write(t"GreenToken({self.index()})")
        else:
            writer.write(t"GreenNode({self.index()})")


@fieldwise_init
struct GreenTokenData(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    """Compact 16-byte immutable token record referencing arena.text_pool."""

    var kind: UInt16
    var flags: UInt16
    var text_len: UInt32
    var text_off: UInt32
    var nl_count: UInt32


@fieldwise_init
struct GreenNodeData(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    """Compact 32-byte immutable interior node record referencing arena.children.
    """

    var kind: UInt16
    var flags: UInt16
    var indent_cols: Int16
    var _pad: UInt16
    var text_len: UInt32
    var nl_count: UInt32
    var children_start: UInt32
    var children_len: UInt32
    var hash: UInt64


@fieldwise_init
struct SyntaxDiagnostic(Copyable, Movable):
    """Lexical or parse diagnostic emitted during CST construction with recovery.
    """

    var code: String
    var message: String
    var start_byte: UInt32
    var end_byte: UInt32
    var line: UInt32
    var col: UInt32

    def __init__(out self, *, copy: Self):
        self.code = copy.code
        self.message = copy.message
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte
        self.line = copy.line
        self.col = copy.col


@always_inline
def count_newlines(bytes: Span[UInt8, _]) -> UInt32:
    """Count line breaks treating CRLF (\\r\\n) as a single newline."""
    var n = len(bytes)
    var count: UInt32 = 0
    var i = 0
    while i < n:
        var b = bytes[i]
        if b == UInt8(ord("\n")):
            count += 1
            i += 1
        elif b == UInt8(ord("\r")):
            count += 1
            if i + 1 < n and bytes[i + 1] == UInt8(ord("\n")):
                i += 2
            else:
                i += 1
        else:
            i += 1
    return count


@always_inline
def _mix64(x: UInt64) -> UInt64:
    var z = x
    z = (z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)


@always_inline
def _hash_token(kind: UInt16, flags: UInt16, bytes: Span[UInt8, _]) -> UInt64:
    var h = fnv1a_64(bytes)
    var meta = (UInt64(kind) << 16) | UInt64(flags) | (UInt64(len(bytes)) << 32)
    return _mix64(h ^ _mix64(meta))


@always_inline
def _hash_node(
    kind: UInt16,
    flags: UInt16,
    indent_cols: Int16,
    text_len: UInt32,
    nl_count: UInt32,
    children: Span[GreenHandle, _],
) -> UInt64:
    var h: UInt64 = 0xCBF2_9CE4_8422_2325
    var p: UInt64 = 0x0000_0100_0000_01B3
    var meta0 = (
        (UInt64(kind) << 48)
        | (UInt64(flags) << 32)
        | (UInt64(UInt16(indent_cols)) << 16)
        | UInt64(len(children) & 0xFFFF)
    )
    h = (h ^ meta0) * p
    var meta1 = (UInt64(text_len) << 32) | UInt64(nl_count)
    h = (h ^ meta1) * p
    for i in range(len(children)):
        h = (h ^ UInt64(children[i].raw)) * p
    return _mix64(h)


def _init_table(size: Int) -> List[UInt32]:
    var t = List[UInt32](capacity=size)
    for _ in range(size):
        t.append(TABLE_EMPTY)
    return t^


struct GreenArena(Copyable, Movable):
    """Flat or single-hop COW overlay arena storing hash-consed green nodes, tokens, and UTF-8 bytes.

    Invariant: when `_base` is set, `_base[]._base` is always `None`, so all
    node/token/child/byte lookups take at most one pointer hop. Logical indices
    are contiguous across `[0, _base_*_count)` (in `_base`) and
    `[_base_*_count, _base_*_count + len(delta))` (in `self`). Hash tables
    `tok_table` and `node_table` store local delta indices while lookups probe
    `_base` (read-only) first, then local delta arrays.
    """

    var _base: Optional[ArcPointer[GreenArena]]
    var _base_tok_count: Int
    var _base_node_count: Int
    var _base_child_count: Int
    var _base_text_len: Int
    var tokens: List[GreenTokenData]
    var nodes: List[GreenNodeData]
    var children: List[GreenHandle]
    var text_pool: List[UInt8]
    var tok_table: List[UInt32]
    var tok_hashes: List[UInt64]
    var tok_table_entries: Int
    var node_table: List[UInt32]
    var node_table_entries: Int
    var token_dedup_hits: UInt64
    var node_dedup_hits: UInt64

    def __init__(out self):
        self._base = None
        self._base_tok_count = 0
        self._base_node_count = 0
        self._base_child_count = 0
        self._base_text_len = 0
        self.tokens = List[GreenTokenData]()
        self.nodes = List[GreenNodeData]()
        self.children = List[GreenHandle]()
        self.text_pool = List[UInt8]()
        self.tok_table = _init_table(256)
        self.tok_hashes = List[UInt64]()
        self.tok_table_entries = 0
        self.node_table = _init_table(128)
        self.node_table_entries = 0
        self.token_dedup_hits = 0
        self.node_dedup_hits = 0

    def __init__(out self, *, copy: Self):
        if case .some(ref base_ptr) = copy._base:
            self._base = Optional(base_ptr.copy())
        else:
            self._base = None
        self._base_tok_count = copy._base_tok_count
        self._base_node_count = copy._base_node_count
        self._base_child_count = copy._base_child_count
        self._base_text_len = copy._base_text_len
        self.tokens = copy.tokens.copy()
        self.nodes = copy.nodes.copy()
        self.children = copy.children.copy()
        self.text_pool = copy.text_pool.copy()
        self.tok_table = copy.tok_table.copy()
        self.tok_hashes = copy.tok_hashes.copy()
        self.tok_table_entries = copy.tok_table_entries
        self.node_table = copy.node_table.copy()
        self.node_table_entries = copy.node_table_entries
        self.token_dedup_hits = copy.token_dedup_hits
        self.node_dedup_hits = copy.node_dedup_hits

    @staticmethod
    def fork_overlay(base_ptr: ArcPointer[GreenArena]) -> Self:
        """Create a mutable single-hop COW overlay sharing `base_ptr`'s immutable root base.
        """
        if case .some(ref root_base) = base_ptr[]._base:
            var out = Self()
            out._base = Optional(root_base.copy())
            out._base_tok_count = base_ptr[]._base_tok_count
            out._base_node_count = base_ptr[]._base_node_count
            out._base_child_count = base_ptr[]._base_child_count
            out._base_text_len = base_ptr[]._base_text_len
            out.tokens = base_ptr[].tokens.copy()
            out.nodes = base_ptr[].nodes.copy()
            out.children = base_ptr[].children.copy()
            out.text_pool = base_ptr[].text_pool.copy()
            out.tok_table = base_ptr[].tok_table.copy()
            out.tok_hashes = base_ptr[].tok_hashes.copy()
            out.tok_table_entries = base_ptr[].tok_table_entries
            out.node_table = base_ptr[].node_table.copy()
            out.node_table_entries = base_ptr[].node_table_entries
            out.token_dedup_hits = base_ptr[].token_dedup_hits
            out.node_dedup_hits = base_ptr[].node_dedup_hits
            return out^
        var out = Self()
        out._base = Optional(base_ptr.copy())
        out._base_tok_count = len(base_ptr[].tokens)
        out._base_node_count = len(base_ptr[].nodes)
        out._base_child_count = len(base_ptr[].children)
        out._base_text_len = len(base_ptr[].text_pool)
        out.tok_table = _init_table(64)
        out.node_table = _init_table(64)
        out.token_dedup_hits = base_ptr[].token_dedup_hits
        out.node_dedup_hits = base_ptr[].node_dedup_hits
        return out^

    @always_inline
    def is_overlay(self) -> Bool:
        return Bool(self._base)

    @always_inline
    def node_count(self) -> Int:
        return self._base_node_count + len(self.nodes)

    @always_inline
    def token_count(self) -> Int:
        return self._base_tok_count + len(self.tokens)

    @always_inline
    def delta_node_count(self) -> Int:
        return len(self.nodes)

    @always_inline
    def delta_token_count(self) -> Int:
        return len(self.tokens)

    @always_inline
    def shares_base_with(self, other: Self) -> Bool:
        if case .some(ref a) = self._base:
            if case .some(ref b) = other._base:
                return a is b
        return False

    @always_inline
    def is_overlay_of(self, base_ptr: ArcPointer[GreenArena]) -> Bool:
        if case .some(ref a) = self._base:
            return a is base_ptr
        return False

    def _grow_tok_table(mut self):
        var new_cap = len(self.tok_table) * 2
        var new_tab = _init_table(new_cap)
        var mask = UInt64(new_cap - 1)
        for i in range(len(self.tok_table)):
            var idx = self.tok_table[i]
            if idx != TABLE_EMPTY:
                var slot = Int(self.tok_hashes[Int(idx)] & mask)
                while new_tab[slot] != TABLE_EMPTY:
                    slot = (slot + 1) & (new_cap - 1)
                new_tab[slot] = idx
        self.tok_table = new_tab^

    def _grow_node_table(mut self):
        var new_cap = len(self.node_table) * 2
        var new_tab = _init_table(new_cap)
        var mask = UInt64(new_cap - 1)
        for i in range(len(self.node_table)):
            var idx = self.node_table[i]
            if idx != TABLE_EMPTY:
                var slot = Int(self.nodes[Int(idx)].hash & mask)
                while new_tab[slot] != TABLE_EMPTY:
                    slot = (slot + 1) & (new_cap - 1)
                new_tab[slot] = idx
        self.node_table = new_tab^

    def _bytes_eq_local(
        self, local_off: Int, length: Int, target: Span[UInt8, _]
    ) -> Bool:
        if length != len(target):
            return False
        for i in range(length):
            if self.text_pool[local_off + i] != target[i]:
                return False
        return True

    def _bytes_eq_pool(
        self, off: Int, length: Int, target: Span[UInt8, _]
    ) -> Bool:
        if length != len(target):
            return False
        if off < self._base_text_len:
            if case .some(ref base_ptr) = self._base:
                for i in range(length):
                    if base_ptr[].text_pool[off + i] != target[i]:
                        return False
                return True
            return False
        return self._bytes_eq_local(off - self._base_text_len, length, target)

    def intern_token_bytes_with_nl(
        mut self,
        kind: SyntaxKind,
        flags: UInt16,
        bytes: Span[UInt8, _],
        nl_count: UInt32,
    ) -> GreenHandle:
        """Intern a leaf token with a precomputed line-break count."""
        var blen = len(bytes)
        var use_table = not (
            kind == SyntaxKind.TOK_SKIPPED_BODY
            and blen > MAX_HASH_CONS_SKIP_BODY_LEN
        )
        var h: UInt64 = 0
        if use_table:
            h = _hash_token(kind.value, flags, bytes)
            if case .some(ref base_ptr) = self._base:
                var bcap = len(base_ptr[].tok_table)
                var bmask = bcap - 1
                var bslot = Int(h) & bmask
                while True:
                    var bentry = base_ptr[].tok_table[bslot]
                    if bentry == TABLE_EMPTY:
                        break
                    var btok = base_ptr[].tokens[Int(bentry)]
                    if (
                        btok.kind == kind.value
                        and btok.flags == flags
                        and Int(btok.text_len) == blen
                        and base_ptr[]._bytes_eq_local(
                            Int(btok.text_off), blen, bytes
                        )
                    ):
                        self.token_dedup_hits += 1
                        return GreenHandle.token(bentry)
                    bslot = (bslot + 1) & bmask
            var cap = len(self.tok_table)
            var mask = cap - 1
            var slot = Int(h) & mask
            while True:
                var entry = self.tok_table[slot]
                if entry == TABLE_EMPTY:
                    break
                var tok = self.tokens[Int(entry)]
                if (
                    tok.kind == kind.value
                    and tok.flags == flags
                    and Int(tok.text_len) == blen
                    and self._bytes_eq_local(
                        Int(tok.text_off) - self._base_text_len, blen, bytes
                    )
                ):
                    self.token_dedup_hits += 1
                    return GreenHandle.token(
                        UInt32(self._base_tok_count) + entry
                    )
                slot = (slot + 1) & mask

        var text_off = UInt32(self._base_text_len + len(self.text_pool))
        for i in range(blen):
            self.text_pool.append(bytes[i])
        var local_idx = UInt32(len(self.tokens))
        self.tokens.append(
            GreenTokenData(kind.value, flags, UInt32(blen), text_off, nl_count)
        )
        self.tok_hashes.append(h)
        if use_table:
            if (self.tok_table_entries + 1) * 3 >= len(self.tok_table) * 2:
                self._grow_tok_table()
            var cap = len(self.tok_table)
            var mask = cap - 1
            var slot = Int(h) & mask
            while self.tok_table[slot] != TABLE_EMPTY:
                slot = (slot + 1) & mask
            self.tok_table[slot] = local_idx
            self.tok_table_entries += 1
        return GreenHandle.token(UInt32(self._base_tok_count) + local_idx)

    def intern_token_bytes(
        mut self, kind: SyntaxKind, flags: UInt16, bytes: Span[UInt8, _]
    ) -> GreenHandle:
        return self.intern_token_bytes_with_nl(
            kind, flags, bytes, count_newlines(bytes)
        )

    def intern_token(
        mut self, kind: SyntaxKind, flags: UInt16, text: String
    ) -> GreenHandle:
        return self.intern_token_bytes(kind, flags, text.as_bytes())

    def intern_empty_token(
        mut self, kind: SyntaxKind, flags: UInt16
    ) -> GreenHandle:
        var empty = List[UInt8]()
        return self.intern_token_bytes_with_nl(kind, flags, empty, 0)

    def intern_node(
        mut self,
        kind: SyntaxKind,
        indent_cols: Int16,
        kids: Span[GreenHandle, _],
        extra_flags: UInt16 = 0,
    ) -> GreenHandle:
        """Hash-cons an immutable interior node storing byte length and newline count.
        """
        var total_len: UInt32 = 0
        var total_nl: UInt32 = 0
        var flags = extra_flags
        var n = len(kids)
        for i in range(n):
            var ch = kids[i]
            total_len += self.child_text_len(ch)
            total_nl += self.child_nl_count(ch)
            flags |= self.child_flags(ch)

        var h = _hash_node(
            kind.value, flags, indent_cols, total_len, total_nl, kids
        )
        if case .some(ref base_ptr) = self._base:
            var bcap = len(base_ptr[].node_table)
            var bmask = bcap - 1
            var bslot = Int(h) & bmask
            while True:
                var bentry = base_ptr[].node_table[bslot]
                if bentry == TABLE_EMPTY:
                    break
                var bnd = base_ptr[].nodes[Int(bentry)]
                if (
                    bnd.hash == h
                    and bnd.kind == kind.value
                    and bnd.flags == flags
                    and bnd.indent_cols == indent_cols
                    and bnd.text_len == total_len
                    and bnd.nl_count == total_nl
                    and Int(bnd.children_len) == n
                ):
                    var bcstart = Int(bnd.children_start)
                    var beq = True
                    for i in range(n):
                        if base_ptr[].children[bcstart + i].raw != kids[i].raw:
                            beq = False
                            break
                    if beq:
                        self.node_dedup_hits += 1
                        return GreenHandle.node(bentry)
                bslot = (bslot + 1) & bmask
        var cap = len(self.node_table)
        var mask = cap - 1
        var slot = Int(h) & mask
        while True:
            var entry = self.node_table[slot]
            if entry == TABLE_EMPTY:
                break
            var nd = self.nodes[Int(entry)]
            if (
                nd.hash == h
                and nd.kind == kind.value
                and nd.flags == flags
                and nd.indent_cols == indent_cols
                and nd.text_len == total_len
                and nd.nl_count == total_nl
                and Int(nd.children_len) == n
            ):
                var cstart = Int(nd.children_start) - self._base_child_count
                var eq = True
                for i in range(n):
                    if self.children[cstart + i].raw != kids[i].raw:
                        eq = False
                        break
                if eq:
                    self.node_dedup_hits += 1
                    return GreenHandle.node(
                        UInt32(self._base_node_count) + entry
                    )
            slot = (slot + 1) & mask

        var cstart = UInt32(self._base_child_count + len(self.children))
        for i in range(n):
            self.children.append(kids[i])
        var local_idx = UInt32(len(self.nodes))
        self.nodes.append(
            GreenNodeData(
                kind.value,
                flags,
                indent_cols,
                0,
                total_len,
                total_nl,
                cstart,
                UInt32(n),
                h,
            )
        )
        if (self.node_table_entries + 1) * 3 >= len(self.node_table) * 2:
            self._grow_node_table()
        var ncap = len(self.node_table)
        var nmask = ncap - 1
        var nslot = Int(h) & nmask
        while self.node_table[nslot] != TABLE_EMPTY:
            nslot = (nslot + 1) & nmask
        self.node_table[nslot] = local_idx
        self.node_table_entries += 1
        return GreenHandle.node(UInt32(self._base_node_count) + local_idx)

    @always_inline
    def node_data(self, h: GreenHandle) -> GreenNodeData:
        var idx = h.index()
        if idx < self._base_node_count:
            if case .some(ref base_ptr) = self._base:
                return base_ptr[].nodes[idx]
        return self.nodes[idx - self._base_node_count]

    @always_inline
    def token_data(self, h: GreenHandle) -> GreenTokenData:
        var idx = h.index()
        if idx < self._base_tok_count:
            if case .some(ref base_ptr) = self._base:
                return base_ptr[].tokens[idx]
        return self.tokens[idx - self._base_tok_count]

    @always_inline
    def child_kind(self, h: GreenHandle) -> SyntaxKind:
        if h.is_token():
            return SyntaxKind(self.token_data(h).kind)
        return SyntaxKind(self.node_data(h).kind)

    @always_inline
    def child_flags(self, h: GreenHandle) -> UInt16:
        if h.is_token():
            return self.token_data(h).flags
        return self.node_data(h).flags

    @always_inline
    def child_text_len(self, h: GreenHandle) -> UInt32:
        if h.is_token():
            return self.token_data(h).text_len
        return self.node_data(h).text_len

    @always_inline
    def child_nl_count(self, h: GreenHandle) -> UInt32:
        if h.is_token():
            return self.token_data(h).nl_count
        return self.node_data(h).nl_count

    @always_inline
    def node_indent_cols(self, h: GreenHandle) -> Int16:
        return self.node_data(h).indent_cols

    @always_inline
    def node_child_count(self, h: GreenHandle) -> Int:
        if not h.is_node():
            return 0
        return Int(self.node_data(h).children_len)

    @always_inline
    def node_child_at(self, h: GreenHandle, idx: Int) -> GreenHandle:
        var pos = Int(self.node_data(h).children_start) + idx
        if pos < self._base_child_count:
            if case .some(ref base_ptr) = self._base:
                return base_ptr[].children[pos]
        return self.children[pos - self._base_child_count]

    def token_bytes_span(
        self, h: GreenHandle
    ) -> ImmSpan[UInt8, origin_of(self)]:
        var tok = self.token_data(h)
        var s = Int(tok.text_off)
        if s < self._base_text_len:
            if case .some(ref base_ptr) = self._base:
                var ptr = (
                    base_ptr[]
                    .text_pool.unsafe_ptr()
                    .as_imm()
                    .unsafe_origin_cast[origin_of(self)]()
                )
                return ImmSpan[UInt8, origin_of(self)](
                    unsafe_ptr=ptr.unsafe_offset(s), length=Int(tok.text_len)
                )
        var ls = s - self._base_text_len
        var ptr = (
            self.text_pool.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[origin_of(self)]()
        )
        return ImmSpan[UInt8, origin_of(self)](
            unsafe_ptr=ptr.unsafe_offset(ls), length=Int(tok.text_len)
        )

    def token_text(self, h: GreenHandle) -> String:
        var tok = self.token_data(h)
        var s = Int(tok.text_off)
        var tlen = Int(tok.text_len)
        if s < self._base_text_len:
            if case .some(ref base_ptr) = self._base:
                return String(
                    unsafe_from_utf8=base_ptr[].text_pool[s : s + tlen]
                )
        var ls = s - self._base_text_len
        return String(unsafe_from_utf8=self.text_pool[ls : ls + tlen])

    def token_bytes_eq(self, h: GreenHandle, target: Span[UInt8, _]) -> Bool:
        var tok = self.token_data(h)
        return self._bytes_eq_pool(Int(tok.text_off), Int(tok.text_len), target)

    def trailing_col_bytes(self, h: GreenHandle) -> UInt32:
        """Bytes after the last newline inside subtree `h` (precondition: nl_count > 0).
        """
        if h.is_token():
            var tbs = self.token_bytes_span(h)
            var n = len(tbs)
            var i = n - 1
            while i >= 0:
                var b = tbs[i]
                if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                    return UInt32(n - 1 - i)
                i -= 1
            return UInt32(n)

        var acc: UInt32 = 0
        var clen = self.node_child_count(h)
        var i = clen - 1
        while i >= 0:
            var ch = self.node_child_at(h, i)
            if self.child_nl_count(ch) > 0:
                return acc + self.trailing_col_bytes(ch)
            acc += self.child_text_len(ch)
            i -= 1
        return acc

    def render_into(self, h: GreenHandle, mut out: List[UInt8]):
        if h.is_token():
            var tbs = self.token_bytes_span(h)
            for i in range(len(tbs)):
                out.append(tbs[i])
            return
        var clen = self.node_child_count(h)
        for i in range(clen):
            self.render_into(self.node_child_at(h, i), out)

    def render(self, h: GreenHandle) -> String:
        var out = List[UInt8](capacity=Int(self.child_text_len(h)))
        self.render_into(h, out)
        return String(unsafe_from_utf8=out)

    def render_bytes_eq(self, h: GreenHandle, expected: Span[UInt8, _]) -> Bool:
        if Int(self.child_text_len(h)) != len(expected):
            return False
        var out = List[UInt8](capacity=len(expected))
        self.render_into(h, out)
        if len(out) != len(expected):
            return False
        for i in range(len(expected)):
            if out[i] != expected[i]:
                return False
        return True


struct GreenTree(Copyable, Movable):
    """Immutable shareable CST snapshot bundling a flat GreenArena, root handle, and diagnostics.
    """

    var arena: ArcPointer[GreenArena]
    var root: GreenHandle
    var mode: UInt8
    var diagnostics: ArcPointer[List[SyntaxDiagnostic]]

    def __init__(
        out self,
        var arena: GreenArena,
        root: GreenHandle,
        mode: UInt8,
        var diagnostics: List[SyntaxDiagnostic],
    ):
        self.arena = ArcPointer(arena^)
        self.root = root
        self.mode = mode
        self.diagnostics = ArcPointer(diagnostics^)

    def __init__(out self, *, copy: Self):
        self.arena = copy.arena
        self.root = copy.root
        self.mode = copy.mode
        self.diagnostics = copy.diagnostics

    def text_len(self) -> UInt32:
        return self.arena[].child_text_len(self.root)

    def nl_count(self) -> UInt32:
        return self.arena[].child_nl_count(self.root)

    def render(self) -> String:
        return self.arena[].render(self.root)

    def render_bytes_eq(self, expected: String) -> Bool:
        return self.arena[].render_bytes_eq(self.root, expected.as_bytes())

    def has_errors(self) -> Bool:
        return len(self.diagnostics[]) > 0


def render_green(arena: GreenArena, root: GreenHandle) -> String:
    return arena.render(root)


def render_bytes_eq(
    arena: GreenArena, root: GreenHandle, expected: String
) -> Bool:
    return arena.render_bytes_eq(root, expected.as_bytes())


def green_equals(
    arena_a: GreenArena,
    a: GreenHandle,
    arena_b: GreenArena,
    b: GreenHandle,
) -> Bool:
    """Deep structural + exact byte equality across two (possibly distinct) arenas.
    """
    if a.is_token() != b.is_token():
        return False
    if a.is_token():
        var ta = arena_a.token_data(a)
        var tb = arena_b.token_data(b)
        if (
            ta.kind != tb.kind
            or ta.flags != tb.flags
            or ta.text_len != tb.text_len
            or ta.nl_count != tb.nl_count
        ):
            return False
        var ba = arena_a.token_bytes_span(a)
        var bb = arena_b.token_bytes_span(b)
        var n = len(ba)
        for i in range(n):
            if ba[i] != bb[i]:
                return False
        return True

    var na = arena_a.node_data(a)
    var nb = arena_b.node_data(b)
    if (
        na.kind != nb.kind
        or na.flags != nb.flags
        or na.indent_cols != nb.indent_cols
        or na.text_len != nb.text_len
        or na.nl_count != nb.nl_count
        or na.children_len != nb.children_len
    ):
        return False
    var clen = Int(na.children_len)
    for i in range(clen):
        if not green_equals(
            arena_a,
            arena_a.node_child_at(a, i),
            arena_b,
            arena_b.node_child_at(b, i),
        ):
            return False
    return True


def trees_equal(a: GreenTree, b: GreenTree) -> Bool:
    return green_equals(a.arena[], a.root, b.arena[], b.root)


@fieldwise_init
struct TreeStats(Copyable, Movable):
    var nodes: Int
    var tokens: Int
    var skipped_bodies: Int
    var skipped_bytes: Int
    var blocks: Int

    def __init__(out self):
        self.nodes = 0
        self.tokens = 0
        self.skipped_bodies = 0
        self.skipped_bytes = 0
        self.blocks = 0


def collect_stats(arena: GreenArena, h: GreenHandle, mut stats: TreeStats):
    if h.is_token():
        stats.tokens += 1
        var tok = arena.token_data(h)
        if SyntaxKind(tok.kind) == SyntaxKind.TOK_SKIPPED_BODY:
            stats.skipped_bodies += 1
            stats.skipped_bytes += Int(tok.text_len)
        return
    stats.nodes += 1
    var nd = arena.node_data(h)
    if SyntaxKind(nd.kind) == SyntaxKind.BLOCK:
        stats.blocks += 1
    var clen = Int(nd.children_len)
    for i in range(clen):
        collect_stats(arena, arena.node_child_at(h, i), stats)


def check_has_tab_flag(flags: UInt16) -> Bool:
    return (flags & FLAG_HAS_TAB) != 0
