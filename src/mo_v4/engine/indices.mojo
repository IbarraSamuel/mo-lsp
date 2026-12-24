"""Fast spatial, per-file symbol/ref, and persisted workspace mention indices for `mo_v4.engine`.

Components:
- `SpatialSpanIndex`: laminar O(log N + depth) byte-offset lookup returning the
  innermost `SpanEntry` (supporting trailing-edge cursor queries and zero-width
  partial `foo.` / bare `.` completion points).
- `FileSymbolIndex`: per-file symbols and identifier/member/call/kwarg/import
  references extracted from `ItemTree` + lossless CST, with hook methods ready
  to attach `TypedBody` entries once `mo_v4.sema_expr` is wired in.
- `WorkspaceMentionIndex`: thread-safe (`perno.spi.SpinLock`) `name -> List[FileId]`
  inverted index with deterministic `MOV4IDX1` disk persistence via atomic
  write + `fsync` + `rename` and strict corruption rejection.
"""

from std.collections import Dict, List, Optional, Set
from std.hash import Hasher
from std.memory import Allocation, Layout, MutPointer, alloc, dealloc

from mo_v4.base import (
    DeclId,
    DeclKey,
    FileId,
    INVALID_RAW_ID,
    StringInterner,
    SymId,
    TypeId,
    fnv1a_64_str,
    hash128,
)
from mo_v4.mojoc_base import MmapRegion, atomic_write_file, ensure_dir_all
from mo_v4.syntax import (
    FLAG_IS_MISSING,
    FLAG_UNCLOSED_DELIM,
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemEntry,
    ItemKind,
    ItemTree,
    SyntaxKind,
    Visibility,
    lex_source,
)
from perno.spi import SpinLock, Sync


# ===-----------------------------------------------------------------------===#
# Constants & flags
# ===-----------------------------------------------------------------------===#

comptime SPAN_FLAG_IS_MISSING: UInt8 = 1 << 0
comptime SPAN_FLAG_IS_MUT: UInt8 = 1 << 1
comptime SPAN_FLAG_PARTIAL_DOT: UInt8 = 1 << 2
comptime SPAN_FLAG_UNCLOSED: UInt8 = 1 << 3
comptime SPAN_FLAG_IS_WRITE: UInt8 = 1 << 4
comptime SPAN_FLAG_IS_CALL: UInt8 = 1 << 5

comptime MENTION_INDEX_MAGIC: StaticString = "MOV4IDX1"
comptime MENTION_INDEX_VERSION: UInt32 = 1
comptime MENTION_INDEX_HEADER_SIZE: Int = 48
comptime MENTION_INDEX_MAX_FILE_BYTES: Int64 = 256 * 1024 * 1024
comptime MENTION_INDEX_MAX_NAME_LEN: UInt32 = 65536
comptime MENTION_INDEX_MAX_PATH_LEN: UInt32 = 65536


# ===-----------------------------------------------------------------------===#
# SpanKind / SpanEntry / SpatialSpanIndex
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct SpanKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Syntactic/semantic role of a `SpanEntry` in `SpatialSpanIndex`."""

    var value: UInt8

    comptime FILE = Self(0)
    comptime DECL = Self(1)
    comptime BLOCK = Self(2)
    comptime HEADER = Self(3)
    comptime STMT = Self(4)
    comptime EXPR = Self(5)
    comptime CALL_DELIM = Self(6)
    comptime PARAM_NAME = Self(7)
    comptime KWARG_NAME = Self(8)
    comptime IMPORT_SEG = Self(9)
    comptime DECL_NAME = Self(10)
    comptime PATTERN_BIND = Self(11)
    comptime ATTR_MEMBER = Self(12)
    comptime TOKEN = Self(13)
    comptime TYPED_EXPR = Self(14)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def __hash__[H: Hasher](self, mut hasher: H):
        self.value.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        if self == Self.FILE:
            writer.write("FILE")
        elif self == Self.DECL:
            writer.write("DECL")
        elif self == Self.BLOCK:
            writer.write("BLOCK")
        elif self == Self.HEADER:
            writer.write("HEADER")
        elif self == Self.STMT:
            writer.write("STMT")
        elif self == Self.EXPR:
            writer.write("EXPR")
        elif self == Self.CALL_DELIM:
            writer.write("CALL_DELIM")
        elif self == Self.PARAM_NAME:
            writer.write("PARAM_NAME")
        elif self == Self.KWARG_NAME:
            writer.write("KWARG_NAME")
        elif self == Self.IMPORT_SEG:
            writer.write("IMPORT_SEG")
        elif self == Self.DECL_NAME:
            writer.write("DECL_NAME")
        elif self == Self.PATTERN_BIND:
            writer.write("PATTERN_BIND")
        elif self == Self.ATTR_MEMBER:
            writer.write("ATTR_MEMBER")
        elif self == Self.TOKEN:
            writer.write("TOKEN")
        elif self == Self.TYPED_EXPR:
            writer.write("TYPED_EXPR")
        else:
            writer.write("UNKNOWN")


@always_inline
def _span_kind_rank(k: SpanKind) -> UInt8:
    # Monotonic outer -> inner tie-breaking rank on equal `[start, end)` spans.
    return k.value


@always_inline
def _is_ident_trailing_kind(k: SpanKind) -> Bool:
    return (
        k == SpanKind.PARAM_NAME
        or k == SpanKind.KWARG_NAME
        or k == SpanKind.IMPORT_SEG
        or k == SpanKind.DECL_NAME
        or k == SpanKind.PATTERN_BIND
        or k == SpanKind.ATTR_MEMBER
        or k == SpanKind.TOKEN
        or k == SpanKind.TYPED_EXPR
    )


@fieldwise_init
struct SpanEntry(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Single laminar span entry stored in `SpatialSpanIndex`."""

    comptime ROOT_PARENT: UInt32 = 0xFFFF_FFFF
    comptime INVALID_ID: UInt32 = 0xFFFF_FFFF

    var start_byte: UInt32
    var end_byte: UInt32
    var parent_idx: UInt32
    var kind: SpanKind
    var flags: UInt8
    var _pad: UInt16
    var payload_a: UInt32
    var payload_b: UInt32
    var symbol: SymId
    var type_id: TypeId
    var decl_id: DeclId

    @always_inline
    def is_root(self) -> Bool:
        return self.parent_idx == Self.ROOT_PARENT

    @always_inline
    def is_zero_width(self) -> Bool:
        return self.start_byte == self.end_byte

    @always_inline
    def is_partial_member(self) -> Bool:
        return (self.flags & SPAN_FLAG_PARTIAL_DOT) != 0

    @always_inline
    def is_missing(self) -> Bool:
        return (self.flags & SPAN_FLAG_IS_MISSING) != 0

    @always_inline
    def is_mut(self) -> Bool:
        return (self.flags & SPAN_FLAG_IS_MUT) != 0

    @always_inline
    def is_write(self) -> Bool:
        return (self.flags & SPAN_FLAG_IS_WRITE) != 0

    @always_inline
    def width(self) -> UInt32:
        if self.end_byte >= self.start_byte:
            return self.end_byte - self.start_byte
        return 0

    @always_inline
    def contains_half_open(self, offset: UInt32) -> Bool:
        return self.start_byte <= offset and offset < self.end_byte

    @always_inline
    def contains_point(self, offset: UInt32) -> Bool:
        if self.end_byte > self.start_byte:
            return self.start_byte <= offset and offset < self.end_byte
        return self.start_byte == offset

    def __eq__(self, other: Self) -> Bool:
        return (
            self.start_byte == other.start_byte
            and self.end_byte == other.end_byte
            and self.parent_idx == other.parent_idx
            and self.kind == other.kind
            and self.flags == other.flags
            and self.payload_a == other.payload_a
            and self.payload_b == other.payload_b
            and self.symbol == other.symbol
            and self.type_id == other.type_id
            and self.decl_id == other.decl_id
        )

    def __hash__[H: Hasher](self, mut hasher: H):
        self.start_byte.__hash__(hasher)
        self.end_byte.__hash__(hasher)
        self.parent_idx.__hash__(hasher)
        self.kind.__hash__(hasher)
        self.flags.__hash__(hasher)
        self.payload_a.__hash__(hasher)
        self.payload_b.__hash__(hasher)
        self.symbol.raw.__hash__(hasher)
        self.type_id.raw.__hash__(hasher)
        self.decl_id.raw.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "SpanEntry(",
            self.kind,
            ", ",
            self.start_byte,
            "..",
            self.end_byte,
            ", parent=",
            self.parent_idx,
            ")",
        )


struct RawSpanInput(
    Copyable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
):
    """Unparented span input accepted by `SpatialSpanIndex.build_from_entries`."""

    var start_byte: UInt32
    var end_byte: UInt32
    var kind: SpanKind
    var flags: UInt8
    var payload_a: UInt32
    var payload_b: UInt32
    var symbol: SymId
    var type_id: TypeId
    var decl_id: DeclId

    def __init__(
        out self,
        start_byte: UInt32,
        end_byte: UInt32,
        kind: SpanKind,
        flags: UInt8 = 0,
        payload_a: UInt32 = SpanEntry.INVALID_ID,
        payload_b: UInt32 = SpanEntry.INVALID_ID,
        symbol: SymId = SymId.INVALID,
        type_id: TypeId = TypeId.INVALID,
        decl_id: DeclId = DeclId.INVALID,
    ):
        self.start_byte = start_byte
        self.end_byte = end_byte if end_byte >= start_byte else start_byte
        self.kind = kind
        self.flags = flags
        self.payload_a = payload_a
        self.payload_b = payload_b
        self.symbol = symbol
        self.type_id = type_id
        self.decl_id = decl_id


@fieldwise_init
struct _OrderedRawSpan(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var entry: SpanEntry
    var order: UInt32


@always_inline
def _ordered_span_less(a: _OrderedRawSpan, b: _OrderedRawSpan) -> Bool:
    if a.entry.start_byte != b.entry.start_byte:
        return a.entry.start_byte < b.entry.start_byte
    if a.entry.end_byte != b.entry.end_byte:
        return a.entry.end_byte > b.entry.end_byte
    var ra = _span_kind_rank(a.entry.kind)
    var rb = _span_kind_rank(b.entry.kind)
    if ra != rb:
        return ra < rb
    return a.order < b.order


def _sort_ordered_spans(mut items: List[_OrderedRawSpan]):
    """Deterministic iterative O(N log N) merge sort preserving laminar nesting order."""
    var n = len(items)
    if n <= 1:
        return
    var buf = List[_OrderedRawSpan](capacity=n)
    for i in range(n):
        buf.append(items[i])
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = left + width
            if mid > n:
                mid = n
            var right = left + width * 2
            if right > n:
                right = n
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if _ordered_span_less(items[j], items[i]):
                    buf[k] = items[j]
                    j += 1
                else:
                    buf[k] = items[i]
                    i += 1
                k += 1
            while i < mid:
                buf[k] = items[i]
                i += 1
                k += 1
            while j < right:
                buf[k] = items[j]
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            items[idx] = buf[idx]
        width *= 2


def _finalize_spatial_index(
    file_id: FileId, mut raw: List[_OrderedRawSpan]
) -> SpatialSpanIndex:
    _sort_ordered_spans(raw)
    var out = SpatialSpanIndex(file_id=file_id)
    var n = len(raw)
    out.entries = List[SpanEntry](capacity=n)
    var stack = List[UInt32]()
    for i in range(n):
        var e = raw[i].entry
        while len(stack) > 0:
            var top = stack[len(stack) - 1]
            var pe = out.entries[Int(top)]
            if pe.start_byte <= e.start_byte and e.end_byte <= pe.end_byte:
                break
            _ = stack.pop()
        if len(stack) > 0:
            e.parent_idx = stack[len(stack) - 1]
        else:
            e.parent_idx = SpanEntry.ROOT_PARENT
        out.entries.append(e)
        stack.append(UInt32(i))
    return out^


struct SpatialSpanIndex(Copyable, Movable):
    """Laminar pre-order byte-span tree with O(log N + depth) cursor queries."""

    var file_id: FileId
    var entries: List[SpanEntry]

    def __init__(out self, file_id: FileId = FileId.INVALID):
        self.file_id = file_id
        self.entries = List[SpanEntry]()

    def __init__(out self, *, copy: Self):
        self.file_id = copy.file_id
        self.entries = copy.entries.copy()

    @always_inline
    def count(self) -> Int:
        return len(self.entries)

    @staticmethod
    def build_from_entries(
        file_id: FileId, raw: List[RawSpanInput]
    ) -> SpatialSpanIndex:
        """Build a laminar `SpatialSpanIndex` from arbitrary `RawSpanInput` items."""
        var items = List[_OrderedRawSpan](capacity=len(raw))
        for i in range(len(raw)):
            var r = raw[i]
            var eff_end = r.end_byte if r.end_byte >= r.start_byte else r.start_byte
            items.append(
                _OrderedRawSpan(
                    SpanEntry(
                        start_byte=r.start_byte,
                        end_byte=eff_end,
                        parent_idx=SpanEntry.ROOT_PARENT,
                        kind=r.kind,
                        flags=r.flags,
                        _pad=0,
                        payload_a=r.payload_a,
                        payload_b=r.payload_b,
                        symbol=r.symbol,
                        type_id=r.type_id,
                        decl_id=r.decl_id,
                    ),
                    UInt32(i),
                )
            )
        return _finalize_spatial_index(file_id, items)

    @staticmethod
    def build_from_cst(
        file_id: FileId,
        tree: GreenTree,
        item_tree: Optional[ItemTree] = None,
    ) -> SpatialSpanIndex:
        """Build a laminar `SpatialSpanIndex` directly from a lossless `GreenTree`."""
        var interner = StringInterner()
        return Self.build_from_cst_with_interner(
            file_id, tree.arena[], tree.root, interner, item_tree
        )

    @staticmethod
    def build_from_cst_with_interner(
        file_id: FileId,
        arena: GreenArena,
        root: GreenHandle,
        mut interner: StringInterner,
        item_tree: Optional[ItemTree] = None,
    ) -> SpatialSpanIndex:
        """Build a laminar `SpatialSpanIndex` from a CST node, populating `SymId`s."""
        var spatial_raw = List[_OrderedRawSpan]()
        var refs_raw = List[RefOccurrence]()
        var symbols = List[FileSymbolEntry]()
        var mentions = Set[String]()
        var item_cursor = _ItemTreeCursor(item_tree)
        if root.is_valid():
            _walk_cst_node(
                arena,
                root,
                UInt32(0),
                _WalkCtx.root(),
                item_cursor,
                interner,
                spatial_raw,
                refs_raw,
                symbols,
                mentions,
                emit_spatial=True,
                emit_refs=False,
            )
        return _finalize_spatial_index(file_id, spatial_raw)

    def merge_typed_entries(
        self, typed: List[TypedBodyRefInput]
    ) -> SpatialSpanIndex:
        """Return a new laminar index merging existing spans with `TypedBody` entries."""
        var items = List[_OrderedRawSpan](
            capacity=len(self.entries) + len(typed)
        )
        for i in range(len(self.entries)):
            var e = self.entries[i]
            e.parent_idx = SpanEntry.ROOT_PARENT
            items.append(_OrderedRawSpan(e, UInt32(i)))
        var base = UInt32(len(self.entries))
        for i in range(len(typed)):
            var t = typed[i]
            var flags: UInt8 = 0
            if t.is_mut:
                flags |= SPAN_FLAG_IS_MUT
            if t.is_write:
                flags |= SPAN_FLAG_IS_WRITE
            if t.is_call:
                flags |= SPAN_FLAG_IS_CALL
            var end_b = t.abs_start + t.abs_len
            items.append(
                _OrderedRawSpan(
                    SpanEntry(
                        start_byte=t.abs_start,
                        end_byte=end_b,
                        parent_idx=SpanEntry.ROOT_PARENT,
                        kind=SpanKind.TYPED_EXPR,
                        flags=flags,
                        _pad=0,
                        payload_a=t.type_id.raw,
                        payload_b=t.resolved_decl.raw,
                        symbol=t.name,
                        type_id=t.type_id,
                        decl_id=t.resolved_decl,
                    ),
                    base + UInt32(i),
                )
            )
        return _finalize_spatial_index(self.file_id, items)

    def is_laminar(self) -> Bool:
        """Verify sort ordering and monotonic parent containment invariants."""
        var n = len(self.entries)
        for i in range(n):
            var e = self.entries[i]
            if e.end_byte < e.start_byte:
                return False
            if i > 0:
                var prev = self.entries[i - 1]
                if prev.start_byte > e.start_byte:
                    return False
                if (
                    prev.start_byte == e.start_byte
                    and prev.end_byte < e.end_byte
                ):
                    return False
            if e.parent_idx != SpanEntry.ROOT_PARENT:
                if Int(e.parent_idx) >= i:
                    return False
                var p = self.entries[Int(e.parent_idx)]
                if not (
                    p.start_byte <= e.start_byte and e.end_byte <= p.end_byte
                ):
                    return False
        return True

    def _upper_bound_start(self, byte_offset: UInt32) -> Int:
        var lo = 0
        var hi = len(self.entries)
        while lo < hi:
            var mid = lo + ((hi - lo) >> 1)
            if self.entries[mid].start_byte <= byte_offset:
                lo = mid + 1
            else:
                hi = mid
        return lo - 1

    def _find_innermost_at(
        self, byte_offset: UInt32, allow_zero_width: Bool
    ) -> Int:
        var pos = self._upper_bound_start(byte_offset)
        if pos < 0:
            return -1
        # Check same-start zero-width entries first (e.g. partial `foo.<cursor>`).
        var cur = pos
        while cur >= 0 and self.entries[cur].start_byte == byte_offset:
            var e = self.entries[cur]
            if allow_zero_width and e.is_zero_width():
                return cur
            if e.contains_half_open(byte_offset):
                return cur
            cur -= 1
        var walk = UInt32(pos)
        while (
            walk != SpanEntry.ROOT_PARENT and Int(walk) < len(self.entries)
        ):
            var e = self.entries[Int(walk)]
            if e.contains_half_open(byte_offset):
                return Int(walk)
            walk = e.parent_idx
        return -1

    def _build_chain(self, leaf_idx: Int) -> List[UInt32]:
        var out = List[UInt32]()
        if leaf_idx < 0 or leaf_idx >= len(self.entries):
            return out^
        var cur = UInt32(leaf_idx)
        var guard_steps = 0
        while (
            cur != SpanEntry.ROOT_PARENT
            and Int(cur) < len(self.entries)
            and guard_steps <= len(self.entries)
        ):
            out.append(cur)
            cur = self.entries[Int(cur)].parent_idx
            guard_steps += 1
        return out^

    def lookup_index_at(
        self, byte_offset: UInt32, trailing_edge: Bool = True
    ) -> Int:
        """Return index of innermost `SpanEntry` covering `byte_offset`, or `-1`.

        Handles:
        - Exact zero-width partial member entries (`foo.<cursor>`, bare `.<cursor>`).
        - Trailing-edge cursor positions (`foo|<cursor>`, `foo.bar|<cursor>`, EOF).
        """
        if len(self.entries) == 0:
            return -1

        var direct = self._find_innermost_at(byte_offset, allow_zero_width=True)
        if direct >= 0:
            var de = self.entries[direct]
            if de.start_byte == byte_offset and de.end_byte == byte_offset:
                return direct

        if trailing_edge and byte_offset > 0:
            var trail = self._find_innermost_at(
                byte_offset - 1, allow_zero_width=False
            )
            if trail >= 0:
                var te = self.entries[trail]
                if te.end_byte == byte_offset:
                    if direct < 0:
                        return trail
                    var de = self.entries[direct]
                    if te.width() < de.width():
                        return trail
                    if (
                        te.width() == de.width()
                        and _span_kind_rank(te.kind) > _span_kind_rank(de.kind)
                    ):
                        return trail
                    # Prefer trailing identifier edge immediately before `(` or `[`.
                    if (
                        de.start_byte == byte_offset
                        and de.kind == SpanKind.CALL_DELIM
                        and _is_ident_trailing_kind(te.kind)
                    ):
                        return trail
                elif direct < 0:
                    return trail

        return direct

    def lookup_at(
        self, byte_offset: UInt32, trailing_edge: Bool = True
    ) -> Optional[SpanEntry]:
        """Return the innermost `SpanEntry` at `byte_offset`, or `None`."""
        var idx = self.lookup_index_at(byte_offset, trailing_edge)
        if idx < 0:
            return None
        return self.entries[idx]

    def stack_at(
        self, byte_offset: UInt32, trailing_edge: Bool = True
    ) -> List[UInt32]:
        """Return enclosing entry indices ordered innermost -> outermost."""
        return self._build_chain(
            self.lookup_index_at(byte_offset, trailing_edge)
        )

    def innermost_of_kind(
        self,
        byte_offset: UInt32,
        kind: SpanKind,
        trailing_edge: Bool = True,
    ) -> Optional[SpanEntry]:
        """Return the innermost ancestor entry matching `kind`, or `None`."""
        var chain = self.stack_at(byte_offset, trailing_edge)
        for i in range(len(chain)):
            var e = self.entries[Int(chain[i])]
            if e.kind == kind:
                return e
        return None

    def innermost_typed_at(
        self, byte_offset: UInt32, trailing_edge: Bool = True
    ) -> Optional[SpanEntry]:
        """Return the innermost entry carrying a valid `TypeId`, or `None`."""
        var chain = self.stack_at(byte_offset, trailing_edge)
        for i in range(len(chain)):
            var e = self.entries[Int(chain[i])]
            if e.type_id.is_valid():
                return e
        return None


# ===-----------------------------------------------------------------------===#
# SymbolRefKind / FileSymbolEntry / RefOccurrence / TypedBodyRefInput
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct SymbolRefKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Classification of a symbol/identifier occurrence inside a source file."""

    var value: UInt8

    comptime DEF = Self(0)
    comptime IDENT = Self(1)
    comptime MEMBER = Self(2)
    comptime CALL = Self(3)
    comptime KWARG = Self(4)
    comptime IMPORT = Self(5)
    comptime PARAM = Self(6)
    comptime LOCAL_VAR = Self(7)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def __hash__[H: Hasher](self, mut hasher: H):
        self.value.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        if self == Self.DEF:
            writer.write("DEF")
        elif self == Self.IDENT:
            writer.write("IDENT")
        elif self == Self.MEMBER:
            writer.write("MEMBER")
        elif self == Self.CALL:
            writer.write("CALL")
        elif self == Self.KWARG:
            writer.write("KWARG")
        elif self == Self.IMPORT:
            writer.write("IMPORT")
        elif self == Self.PARAM:
            writer.write("PARAM")
        elif self == Self.LOCAL_VAR:
            writer.write("LOCAL_VAR")
        else:
            writer.write("UNKNOWN")


struct FileSymbolEntry(Copyable, Movable):
    """Declaration symbol record extracted from `ItemTree` + lossless CST."""

    var key: DeclKey
    var kind: ItemKind
    var visibility: Visibility
    var name: SymId
    var name_text: String
    var parent_idx: Int32
    var anchor_start: UInt32
    var anchor_end: UInt32
    var name_start: UInt32
    var name_end: UInt32
    var header_hash: UInt64
    var decl_id: DeclId
    var type_id: TypeId
    var has_body: Bool

    def __init__(
        out self,
        var key: DeclKey,
        kind: ItemKind,
        visibility: Visibility,
        name: SymId,
        name_text: String,
        parent_idx: Int32,
        anchor_start: UInt32,
        anchor_end: UInt32,
        name_start: UInt32,
        name_end: UInt32,
        header_hash: UInt64,
        has_body: Bool,
        decl_id: DeclId = DeclId.INVALID,
        type_id: TypeId = TypeId.INVALID,
    ):
        self.key = key^
        self.kind = kind
        self.visibility = visibility
        self.name = name
        self.name_text = name_text.copy()
        self.parent_idx = parent_idx
        self.anchor_start = anchor_start
        self.anchor_end = anchor_end
        self.name_start = name_start
        self.name_end = name_end
        self.header_hash = header_hash
        self.decl_id = decl_id
        self.type_id = type_id
        self.has_body = has_body

    def __init__(out self, *, copy: Self):
        self.key = copy.key.copy()
        self.kind = copy.kind
        self.visibility = copy.visibility
        self.name = copy.name
        self.name_text = copy.name_text.copy()
        self.parent_idx = copy.parent_idx
        self.anchor_start = copy.anchor_start
        self.anchor_end = copy.anchor_end
        self.name_start = copy.name_start
        self.name_end = copy.name_end
        self.header_hash = copy.header_hash
        self.decl_id = copy.decl_id
        self.type_id = copy.type_id
        self.has_body = copy.has_body


@fieldwise_init
struct RefOccurrence(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Single source occurrence of a symbol, identifier, or member reference."""

    var start_byte: UInt32
    var end_byte: UInt32
    var name: SymId
    var kind: SymbolRefKind
    var is_def: Bool
    var is_write: Bool
    var is_call: Bool
    var decl_id: DeclId
    var type_id: TypeId

    def __eq__(self, other: Self) -> Bool:
        return (
            self.start_byte == other.start_byte
            and self.end_byte == other.end_byte
            and self.name == other.name
            and self.kind == other.kind
            and self.is_def == other.is_def
            and self.is_write == other.is_write
            and self.is_call == other.is_call
            and self.decl_id == other.decl_id
            and self.type_id == other.type_id
        )

    def __hash__[H: Hasher](self, mut hasher: H):
        self.start_byte.__hash__(hasher)
        self.end_byte.__hash__(hasher)
        self.name.raw.__hash__(hasher)
        self.kind.__hash__(hasher)
        self.is_def.__hash__(hasher)
        self.is_write.__hash__(hasher)
        self.is_call.__hash__(hasher)
        self.decl_id.raw.__hash__(hasher)
        self.type_id.raw.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "RefOccurrence(",
            self.kind,
            ", ",
            self.start_byte,
            "..",
            self.end_byte,
            ", sym=",
            self.name.raw,
            ")",
        )


struct TypedBodyRefInput(
    Copyable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
):
    """Decoupled bridge for attaching `mo_v4.sema_expr.TypedBody` entries once wired.

    Callers convert body-relative `TypedExprInfo(node_offset, node_len, type_id,
    resolved_decl, is_mut)` to file-absolute coordinates before passing here.
    """

    var abs_start: UInt32
    var abs_len: UInt32
    var type_id: TypeId
    var resolved_decl: DeclId
    var name: SymId
    var is_mut: Bool
    var is_write: Bool
    var is_def: Bool
    var is_call: Bool
    var kind: SymbolRefKind

    def __init__(
        out self,
        abs_start: UInt32,
        abs_len: UInt32,
        type_id: TypeId,
        resolved_decl: DeclId = DeclId.INVALID,
        name: SymId = SymId.INVALID,
        is_mut: Bool = False,
        is_write: Bool = False,
        is_def: Bool = False,
        is_call: Bool = False,
        kind: SymbolRefKind = SymbolRefKind.IDENT,
    ):
        self.abs_start = abs_start
        self.abs_len = abs_len
        self.type_id = type_id
        self.resolved_decl = resolved_decl
        self.name = name
        self.is_mut = is_mut
        self.is_write = is_write
        self.is_def = is_def
        self.is_call = is_call
        self.kind = kind


# ===-----------------------------------------------------------------------===#
# Shared lossless CST walker (feeds both SpatialSpanIndex & FileSymbolIndex)
# ===-----------------------------------------------------------------------===#


struct _ItemTreeCursor(Copyable, Movable):
    var active: Bool
    var items: List[ItemEntry]
    var next_pos: Int

    def __init__(out self, item_tree: Optional[ItemTree]):
        if case .some(it) = item_tree:
            self.active = True
            self.items = it.items.copy()
        else:
            self.active = False
            self.items = List[ItemEntry]()
        self.next_pos = 0

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.items = copy.items.copy()
        self.next_pos = copy.next_pos

    def peek_matches_parent(self, parent_idx: Int32) -> Bool:
        return (
            self.active
            and self.next_pos < len(self.items)
            and self.items[self.next_pos].parent_idx == parent_idx
        )

    def take_next_for_parent(
        mut self, parent_idx: Int32, kind: ItemKind
    ) -> Optional[Tuple[Int32, ItemEntry]]:
        if not self.active or self.next_pos >= len(self.items):
            return None
        ref cand = self.items[self.next_pos]
        if cand.parent_idx == parent_idx and cand.kind == kind:
            var idx = Int32(self.next_pos)
            var copy_entry = cand.copy()
            self.next_pos += 1
            return (idx, copy_entry^)
        # Guard against minor recovery drift inside the same parent scope.
        var scan = self.next_pos + 1
        while scan < len(self.items) and scan < self.next_pos + 4:
            if self.items[scan].parent_idx != parent_idx:
                break
            if self.items[scan].kind == kind:
                var idx = Int32(scan)
                var copy_entry = self.items[scan].copy()
                self.next_pos = scan + 1
                return (idx, copy_entry^)
            scan += 1
        return None


@fieldwise_init
struct _WalkCtx(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var after_dot: Bool
    var is_call_callee: Bool
    var in_import: Bool
    var in_param_list: Bool
    var in_arg_list: Bool
    var in_decl_header: Bool
    var in_variant_header: Bool
    var parent_is_enum_or_union: Bool
    var parent_item_idx: Int32
    var owner_handle_raw: UInt32
    var is_local_decl: Bool
    var decl_kind_val: UInt16
    var matched_sym_idx: Int32

    @staticmethod
    def root() -> Self:
        return Self(
            after_dot=False,
            is_call_callee=False,
            in_import=False,
            in_param_list=False,
            in_arg_list=False,
            in_decl_header=False,
            in_variant_header=False,
            parent_is_enum_or_union=False,
            parent_item_idx=-1,
            owner_handle_raw=SpanEntry.INVALID_ID,
            is_local_decl=False,
            decl_kind_val=0,
            matched_sym_idx=-1,
        )


@always_inline
def _push_spatial(
    mut out: List[_OrderedRawSpan],
    start_byte: UInt32,
    end_byte: UInt32,
    kind: SpanKind,
    flags: UInt8 = 0,
    payload_a: UInt32 = SpanEntry.INVALID_ID,
    payload_b: UInt32 = SpanEntry.INVALID_ID,
    symbol: SymId = SymId.INVALID,
    type_id: TypeId = TypeId.INVALID,
    decl_id: DeclId = DeclId.INVALID,
):
    var eff_end = end_byte if end_byte >= start_byte else start_byte
    var ord = UInt32(len(out))
    out.append(
        _OrderedRawSpan(
            SpanEntry(
                start_byte=start_byte,
                end_byte=eff_end,
                parent_idx=SpanEntry.ROOT_PARENT,
                kind=kind,
                flags=flags,
                _pad=0,
                payload_a=payload_a,
                payload_b=payload_b,
                symbol=symbol,
                type_id=type_id,
                decl_id=decl_id,
            ),
            ord,
        )
    )


@always_inline
def _is_assign_op(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.EQUAL
        or k == SyntaxKind.PLUS_EQ
        or k == SyntaxKind.MINUS_EQ
        or k == SyntaxKind.STAR_EQ
        or k == SyntaxKind.AT_EQ
        or k == SyntaxKind.SLASH_EQ
        or k == SyntaxKind.SLASH_SLASH_EQ
        or k == SyntaxKind.PERCENT_EQ
        or k == SyntaxKind.STAR_STAR_EQ
        or k == SyntaxKind.PIPE_EQ
        or k == SyntaxKind.CARET_EQ
        or k == SyntaxKind.AMP_EQ
        or k == SyntaxKind.LSHIFT_EQ
        or k == SyntaxKind.RSHIFT_EQ
        or k == SyntaxKind.COLON_EQ
    )


@always_inline
def _is_convention_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_READ
        or k == SyntaxKind.KW_MUT
        or k == SyntaxKind.KW_VAR
        or k == SyntaxKind.KW_OUT
        or k == SyntaxKind.KW_DEINIT
        or k == SyntaxKind.KW_REF
        or k == SyntaxKind.KW_BORROWED
        or k == SyntaxKind.KW_INOUT
        or k == SyntaxKind.KW_OWNED
        or k == SyntaxKind.KW_IMM
    )


@always_inline
def _is_decl_header_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_DEF
        or k == SyntaxKind.KW_FN
        or k == SyntaxKind.KW_STRUCT
        or k == SyntaxKind.KW_CLASS
        or k == SyntaxKind.KW_TRAIT
        or k == SyntaxKind.KW_ENUM
        or k == SyntaxKind.KW_UNION
        or k == SyntaxKind.KW_EXTENSION
        or k == SyntaxKind.KW_ALIAS
        or k == SyntaxKind.KW_COMPTIME
        or k == SyntaxKind.KW_VAR
    )


def _syntax_to_item_kind(k: SyntaxKind) -> Optional[ItemKind]:
    if k == SyntaxKind.DECL_FUNC:
        return ItemKind.FUNC
    if k == SyntaxKind.DECL_STRUCT:
        return ItemKind.STRUCT
    if k == SyntaxKind.DECL_TRAIT:
        return ItemKind.TRAIT
    if k == SyntaxKind.DECL_ENUM:
        return ItemKind.ENUM
    if k == SyntaxKind.DECL_UNION:
        return ItemKind.UNION
    if k == SyntaxKind.DECL_EXTENSION:
        return ItemKind.EXTENSION
    if k == SyntaxKind.DECL_ALIAS:
        return ItemKind.ALIAS
    if k == SyntaxKind.DECL_COMPTIME:
        return ItemKind.COMPTIME
    if k == SyntaxKind.DECL_VAR:
        return ItemKind.VAR
    if k == SyntaxKind.IMPORT_STMT:
        return ItemKind.IMPORT
    return None


def _next_non_trivia_token_kind(
    arena: GreenArena, node: GreenHandle, start_idx: Int
) -> SyntaxKind:
    var n = arena.node_child_count(node)
    for i in range(start_idx, n):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if not k.is_trivia():
            return k
    return SyntaxKind.TOK_EOF


def _first_non_trivia_kind(arena: GreenArena, node: GreenHandle) -> SyntaxKind:
    if not node.is_node():
        return arena.child_kind(node)
    return _next_non_trivia_token_kind(arena, node, 0)


def _find_child_of_kind(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> GreenHandle:
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == target:
            return ch
    return GreenHandle.INVALID


def _find_attr_dot_and_missing(
    arena: GreenArena, attr_node: GreenHandle, node_start: UInt32
) -> Tuple[Bool, UInt32]:
    """Return `(is_partial_missing_member, dot_end_byte)` for an `ATTR_EXPR`."""
    var n = arena.node_child_count(attr_node)
    var off = node_start
    var last_dot_end: UInt32 = 0
    var seen_dot = False
    for i in range(n):
        var ch = arena.node_child_at(attr_node, i)
        var k = arena.child_kind(ch)
        var tlen = arena.child_text_len(ch)
        if k == SyntaxKind.DOT:
            seen_dot = True
            last_dot_end = off + tlen
        elif seen_dot and not k.is_trivia():
            if k == SyntaxKind.MISSING or k == SyntaxKind.ERROR:
                return (True, last_dot_end)
            # Non-missing member token appeared after dot.
            seen_dot = False
        off += tlen
    if seen_dot:
        return (True, last_dot_end)
    return (False, node_start)


def _is_compound_variant_stmt(
    arena: GreenArena, stmt_node: GreenHandle
) -> Bool:
    var hdr = _find_child_of_kind(arena, stmt_node, SyntaxKind.HEADER)
    if not hdr.is_valid():
        return False
    return _first_non_trivia_kind(arena, hdr) == SyntaxKind.KW_CASE


def _record_token_and_ref(
    arena: GreenArena,
    tok: GreenHandle,
    tok_start: UInt32,
    tok_end: UInt32,
    span_kind: SpanKind,
    span_flags: UInt8,
    ref_kind: SymbolRefKind,
    is_def: Bool,
    is_write: Bool,
    is_call: Bool,
    payload_a: UInt32,
    mut interner: StringInterner,
    mut spatial_raw: List[_OrderedRawSpan],
    mut refs_raw: List[RefOccurrence],
    mut mentions: Set[String],
    emit_spatial: Bool,
    emit_refs: Bool,
) -> SymId:
    var text = arena.token_text(tok)
    var sym = interner.intern(text)
    if emit_spatial:
        _push_spatial(
            spatial_raw,
            tok_start,
            tok_end,
            span_kind,
            flags=span_flags,
            payload_a=payload_a,
            payload_b=sym.raw,
            symbol=sym,
        )
    if emit_refs:
        refs_raw.append(
            RefOccurrence(
                start_byte=tok_start,
                end_byte=tok_end,
                name=sym,
                kind=ref_kind,
                is_def=is_def,
                is_write=is_write,
                is_call=is_call,
                decl_id=DeclId.INVALID,
                type_id=TypeId.INVALID,
            )
        )
        if text.byte_length() > 0:
            mentions.add(text^)
    return sym


def _walk_cst_node(
    arena: GreenArena,
    node: GreenHandle,
    node_start: UInt32,
    ctx: _WalkCtx,
    mut item_cursor: _ItemTreeCursor,
    mut interner: StringInterner,
    mut spatial_raw: List[_OrderedRawSpan],
    mut refs_raw: List[RefOccurrence],
    mut symbols: List[FileSymbolEntry],
    mut mentions: Set[String],
    emit_spatial: Bool,
    emit_refs: Bool,
):
    if not node.is_node():
        return
    var nk = arena.child_kind(node)
    var node_len = arena.child_text_len(node)
    var node_end = node_start + node_len
    var node_flags = arena.child_flags(node)

    # Emit container span for this CST node.
    if emit_spatial:
        if nk == SyntaxKind.MODULE:
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.FILE,
                payload_a=node.raw,
            )
        elif nk.is_decl_node():
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.DECL,
                payload_a=node.raw,
            )
        elif nk == SyntaxKind.HEADER:
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.HEADER,
                payload_a=node.raw,
            )
        elif nk == SyntaxKind.BLOCK:
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.BLOCK,
                payload_a=node.raw,
            )
        elif nk == SyntaxKind.IMPORT_STMT or nk == SyntaxKind.COMPOUND_STMT or nk == SyntaxKind.STMT_LINE:
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.STMT,
                payload_a=node.raw,
            )
        elif nk == SyntaxKind.ATTR_EXPR:
            var ef: UInt8 = 0
            if (node_flags & FLAG_IS_MISSING) != 0:
                ef |= SPAN_FLAG_IS_MISSING | SPAN_FLAG_PARTIAL_DOT
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.EXPR,
                flags=ef,
                payload_a=node.raw,
            )
        elif nk == SyntaxKind.CALL_EXPR or nk == SyntaxKind.DECORATOR:
            var ef: UInt8 = 0
            if (node_flags & FLAG_UNCLOSED_DELIM) != 0:
                ef |= SPAN_FLAG_UNCLOSED
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.EXPR,
                flags=ef,
                payload_a=node.raw,
            )
        elif nk == SyntaxKind.ARG_LIST or nk == SyntaxKind.SUBSCRIPT_LIST:
            var is_unclosed = (node_flags & FLAG_UNCLOSED_DELIM) != 0
            var df: UInt8 = SPAN_FLAG_UNCLOSED if is_unclosed else 0
            var close_byte: UInt32 = SpanEntry.INVALID_ID
            if not is_unclosed and node_len > 0:
                close_byte = node_end - 1
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.CALL_DELIM,
                flags=df,
                payload_a=ctx.owner_handle_raw,
                payload_b=close_byte,
            )
        elif nk == SyntaxKind.PARAM_LIST:
            var ef: UInt8 = 0
            if (node_flags & FLAG_UNCLOSED_DELIM) != 0:
                ef |= SPAN_FLAG_UNCLOSED
            _push_spatial(
                spatial_raw,
                node_start,
                node_end,
                SpanKind.EXPR,
                flags=ef,
                payload_a=node.raw,
            )

    # Check if this ATTR_EXPR represents partial `foo.<cursor>` or bare `.<cursor>`.
    if emit_spatial and nk == SyntaxKind.ATTR_EXPR:
        var attr_info = _find_attr_dot_and_missing(arena, node, node_start)
        if attr_info[0]:
            _push_spatial(
                spatial_raw,
                attr_info[1],
                attr_info[1],
                SpanKind.ATTR_MEMBER,
                flags=SPAN_FLAG_PARTIAL_DOT | SPAN_FLAG_IS_MISSING,
                payload_a=node.raw,
                payload_b=SpanEntry.INVALID_ID,
            )

    # Per-node child traversal state.
    var n = arena.node_child_count(node)
    var off = node_start
    var after_dot = ctx.after_dot
    var is_call_callee = ctx.is_call_callee
    var seen_decl_kw = False
    var seen_decl_name = False
    var seen_import_kw = False
    var after_as = False
    var in_for_targets = False
    var param_expect_name = nk == SyntaxKind.PARAM_LIST
    var param_in_type_or_default = False
    var param_bracket_depth = 0
    var arg_at_start = nk == SyntaxKind.ARG_LIST
    var arg_bracket_depth = 0
    var stmt_var_expect_name = False

    # Precompute matched decl symbol index if this node is a HEADER.
    var cur_sym_idx = ctx.matched_sym_idx

    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        var clen = arena.child_text_len(ch)
        var ch_end = off + clen

        if ck.is_trivia():
            off = ch_end
            continue

        if ch.is_node():
            # Determine child context.
            var child_ctx = _WalkCtx.root()
            child_ctx.parent_item_idx = ctx.parent_item_idx
            child_ctx.owner_handle_raw = node.raw

            if nk == SyntaxKind.BLOCK or nk == SyntaxKind.MODULE:
                child_ctx.parent_is_enum_or_union = ctx.parent_is_enum_or_union
                var ik_opt = _syntax_to_item_kind(ck)
                var is_variant = (
                    not ik_opt
                    and ctx.parent_is_enum_or_union
                    and ck == SyntaxKind.COMPOUND_STMT
                    and _is_compound_variant_stmt(arena, ch)
                )
                if is_variant:
                    ik_opt = ItemKind.VARIANT

                if ik_opt:
                    var ik = ik_opt.value()
                    var matched_sym_idx: Int32 = -1
                    var matched_opt = item_cursor.take_next_for_parent(
                        ctx.parent_item_idx, ik
                    )
                    if case .some(pair) = matched_opt:
                        var matched_idx = pair[0]
                        if emit_refs:
                            var it_entry = pair[1].copy()
                            var nm_txt = interner.resolve(it_entry.name)
                            if nm_txt.byte_length() > 0:
                                mentions.add(nm_txt)
                            matched_sym_idx = Int32(len(symbols))
                            symbols.append(
                                FileSymbolEntry(
                                    key=it_entry.key.copy(),
                                    kind=it_entry.kind,
                                    visibility=it_entry.visibility,
                                    name=it_entry.name,
                                    name_text=nm_txt,
                                    parent_idx=it_entry.parent_idx,
                                    anchor_start=off,
                                    anchor_end=ch_end,
                                    name_start=off + it_entry.anchor_rel_offset,
                                    name_end=off + it_entry.anchor_rel_offset,
                                    header_hash=it_entry.header_hash,
                                    has_body=it_entry.has_body,
                                )
                            )
                        child_ctx.parent_item_idx = matched_idx
                        child_ctx.is_local_decl = False
                    else:
                        child_ctx.is_local_decl = True
                    child_ctx.decl_kind_val = ck.value
                    child_ctx.matched_sym_idx = matched_sym_idx
                    child_ctx.in_import = ik == ItemKind.IMPORT
                    child_ctx.in_variant_header = is_variant
                    child_ctx.parent_is_enum_or_union = (
                        ck == SyntaxKind.DECL_ENUM
                        or ck == SyntaxKind.DECL_UNION
                    )
            elif ck == SyntaxKind.HEADER:
                child_ctx.in_import = ctx.in_import or nk == SyntaxKind.IMPORT_STMT
                child_ctx.in_decl_header = nk.is_decl_node()
                child_ctx.in_variant_header = ctx.in_variant_header
                child_ctx.is_local_decl = ctx.is_local_decl
                child_ctx.decl_kind_val = ctx.decl_kind_val
                child_ctx.matched_sym_idx = cur_sym_idx
            elif ck == SyntaxKind.BLOCK:
                child_ctx.parent_is_enum_or_union = (
                    ctx.parent_is_enum_or_union
                    or nk == SyntaxKind.DECL_ENUM
                    or nk == SyntaxKind.DECL_UNION
                )
                # Only recurse into ItemTree entries for type-like declarations.
                if nk.is_type_decl_node():
                    child_ctx.parent_item_idx = ctx.parent_item_idx
                else:
                    child_ctx.parent_item_idx = -2  # sentinel: won't match ItemTree items
            elif ck == SyntaxKind.PARAM_LIST:
                child_ctx.in_param_list = True
                child_ctx.owner_handle_raw = node.raw
            elif ck == SyntaxKind.ARG_LIST:
                child_ctx.in_arg_list = True
                child_ctx.owner_handle_raw = node.raw
            elif ck == SyntaxKind.CALL_EXPR:
                # Preserve `after_dot` so `foo.bar()` marks `bar` as `ATTR_MEMBER`!
                child_ctx.after_dot = after_dot
                child_ctx.is_call_callee = True
                after_dot = False
            elif ck == SyntaxKind.ATTR_EXPR:
                child_ctx.after_dot = after_dot
                child_ctx.is_call_callee = is_call_callee
                after_dot = False
                is_call_callee = False
            elif ck == SyntaxKind.SUBSCRIPT_LIST:
                child_ctx.owner_handle_raw = node.raw
            else:
                if after_dot:
                    child_ctx.after_dot = True
                    after_dot = False

            # Inside `PARAM_LIST`, a `SUBSCRIPT_LIST` belongs to a type/ref specifier,
            # so don't consume `param_expect_name` until after the specifier ends.
            if nk == SyntaxKind.CALL_EXPR and i == 0 and ck == SyntaxKind.ATTR_EXPR:
                child_ctx.is_call_callee = True

            # Handle `def foo(...)` where parser emits `foo(...)` as `CALL_EXPR` inside HEADER.
            if (
                ctx.in_decl_header
                and seen_decl_kw
                and not seen_decl_name
                and ck == SyntaxKind.CALL_EXPR
            ):
                child_ctx.in_decl_header = True
                child_ctx.is_local_decl = ctx.is_local_decl
                child_ctx.matched_sym_idx = cur_sym_idx
                seen_decl_name = True

            _walk_cst_node(
                arena,
                ch,
                off,
                child_ctx,
                item_cursor,
                interner,
                spatial_raw,
                refs_raw,
                symbols,
                mentions,
                emit_spatial,
                emit_refs,
            )

            # Reset `after_dot` and callee flag after consuming the node.
            if nk == SyntaxKind.CALL_EXPR and ck != SyntaxKind.ARG_LIST:
                is_call_callee = False
            if nk == SyntaxKind.ARG_LIST:
                arg_at_start = False
            off = ch_end
            continue

        # --- Leaf tokens ---
        if ck == SyntaxKind.DOT:
            after_dot = True
            off = ch_end
            continue

        if ck == SyntaxKind.TOK_SKIPPED_BODY:
            off = ch_end
            continue

        # Track param-list state.
        if nk == SyntaxKind.PARAM_LIST:
            if ck == SyntaxKind.L_PAREN or ck == SyntaxKind.L_BRACKET:
                if i == 0:
                    param_expect_name = True
                else:
                    param_bracket_depth += 1
                off = ch_end
                continue
            if ck == SyntaxKind.R_PAREN or ck == SyntaxKind.R_BRACKET:
                if param_bracket_depth > 0:
                    param_bracket_depth -= 1
                off = ch_end
                continue
            if param_bracket_depth == 0:
                if ck == SyntaxKind.COMMA or ck == SyntaxKind.SEMI:
                    param_expect_name = True
                    param_in_type_or_default = False
                    off = ch_end
                    continue
                if ck == SyntaxKind.COLON or ck == SyntaxKind.EQUAL:
                    param_expect_name = False
                    param_in_type_or_default = True
                    off = ch_end
                    continue

        # Track arg-list state.
        if nk == SyntaxKind.ARG_LIST:
            if ck == SyntaxKind.L_PAREN or ck == SyntaxKind.L_BRACKET:
                if i == 0:
                    arg_at_start = True
                else:
                    arg_bracket_depth += 1
                off = ch_end
                continue
            if ck == SyntaxKind.R_PAREN or ck == SyntaxKind.R_BRACKET:
                if arg_bracket_depth > 0:
                    arg_bracket_depth -= 1
                off = ch_end
                continue
            if arg_bracket_depth == 0 and ck == SyntaxKind.COMMA:
                arg_at_start = True
                off = ch_end
                continue

        # Track compound header state (`for <target> in`, `case <Variant>`, `as <bind>`).
        if nk == SyntaxKind.HEADER and not ctx.in_decl_header and not ctx.in_import:
            if ck == SyntaxKind.KW_FOR:
                in_for_targets = True
                off = ch_end
                continue
            if ck == SyntaxKind.KW_IN and in_for_targets:
                in_for_targets = False
                off = ch_end
                continue
            if ck == SyntaxKind.KW_CASE and ctx.in_variant_header:
                seen_decl_kw = True
                off = ch_end
                continue
            if ck == SyntaxKind.KW_AS:
                after_as = True
                off = ch_end
                continue

        # Track import header state.
        if ctx.in_import:
            if ck == SyntaxKind.KW_IMPORT or ck == SyntaxKind.KW_FROM:
                seen_import_kw = True
                after_as = False
                off = ch_end
                continue
            if ck == SyntaxKind.KW_AS:
                after_as = True
                off = ch_end
                continue
            if ck == SyntaxKind.COMMA:
                after_as = False
                off = ch_end
                continue

        # Track declaration header keyword.
        if ctx.in_decl_header and not seen_decl_kw and not seen_decl_name:
            if ck == SyntaxKind.KW_ASYNC:
                off = ch_end
                continue
            if _is_decl_header_kw(ck):
                seen_decl_kw = True
                off = ch_end
                continue

        # Track local `var` / `comptime` / `alias` bindings in flat `STMT_LINE`s.
        if nk == SyntaxKind.STMT_LINE and (
            ck == SyntaxKind.KW_VAR
            or ck == SyntaxKind.KW_COMPTIME
            or ck == SyntaxKind.KW_ALIAS
        ):
            stmt_var_expect_name = True
            off = ch_end
            continue

        # Identifier-like leaf tokens.
        if ck.is_ident_like():
            var next_k = _next_non_trivia_token_kind(arena, node, i + 1)

            # 1. Import segment / name / alias.
            if ctx.in_import and seen_import_kw:
                var is_alias_def = after_as
                _ = _record_token_and_ref(
                    arena,
                    ch,
                    off,
                    ch_end,
                    SpanKind.IMPORT_SEG,
                    SPAN_FLAG_IS_WRITE if is_alias_def else 0,
                    SymbolRefKind.IMPORT,
                    is_def=is_alias_def,
                    is_write=is_alias_def,
                    is_call=False,
                    payload_a=node.raw,
                    interner=interner,
                    spatial_raw=spatial_raw,
                    refs_raw=refs_raw,
                    mentions=mentions,
                    emit_spatial=emit_spatial,
                    emit_refs=emit_refs,
                )
                after_dot = False
                after_as = False
                off = ch_end
                continue

            # 2. Declaration or enum/union variant name.
            if (
                (ctx.in_decl_header or ctx.in_variant_header)
                and seen_decl_kw
                and not seen_decl_name
            ):
                var sk = SpanKind.PATTERN_BIND if ctx.is_local_decl else SpanKind.DECL_NAME
                var rk = SymbolRefKind.LOCAL_VAR if ctx.is_local_decl else SymbolRefKind.DEF
                _ = _record_token_and_ref(
                    arena,
                    ch,
                    off,
                    ch_end,
                    sk,
                    SPAN_FLAG_IS_WRITE,
                    rk,
                    is_def=True,
                    is_write=True,
                    is_call=False,
                    payload_a=node.raw,
                    interner=interner,
                    spatial_raw=spatial_raw,
                    refs_raw=refs_raw,
                    mentions=mentions,
                    emit_spatial=emit_spatial,
                    emit_refs=emit_refs,
                )
                if emit_refs and cur_sym_idx >= 0 and Int(cur_sym_idx) < len(symbols):
                    symbols[Int(cur_sym_idx)].name_start = off
                    symbols[Int(cur_sym_idx)].name_end = ch_end
                seen_decl_name = True
                after_dot = False
                is_call_callee = False
                off = ch_end
                continue

            # 3. Convention keyword immediately before a parameter name (`mut x: Int`).
            if (
                nk == SyntaxKind.PARAM_LIST
                and param_bracket_depth == 0
                and param_expect_name
                and not param_in_type_or_default
                and _is_convention_kw(ck)
                and (
                    next_k.is_ident_like()
                    or next_k == SyntaxKind.STAR
                    or next_k == SyntaxKind.STAR_STAR
                    or next_k == SyntaxKind.SUBSCRIPT_LIST
                )
            ):
                off = ch_end
                continue

            # 4. Parameter name inside `PARAM_LIST`.
            if (
                nk == SyntaxKind.PARAM_LIST
                and param_bracket_depth == 0
                and param_expect_name
                and not param_in_type_or_default
                and not after_dot
            ):
                _ = _record_token_and_ref(
                    arena,
                    ch,
                    off,
                    ch_end,
                    SpanKind.PARAM_NAME,
                    SPAN_FLAG_IS_WRITE,
                    SymbolRefKind.PARAM,
                    is_def=True,
                    is_write=True,
                    is_call=False,
                    payload_a=ctx.owner_handle_raw,
                    interner=interner,
                    spatial_raw=spatial_raw,
                    refs_raw=refs_raw,
                    mentions=mentions,
                    emit_spatial=emit_spatial,
                    emit_refs=emit_refs,
                )
                param_expect_name = False
                off = ch_end
                continue

            # 5. Keyword argument name (`arg=val`) inside `ARG_LIST`.
            if (
                nk == SyntaxKind.ARG_LIST
                and arg_bracket_depth == 0
                and arg_at_start
                and next_k == SyntaxKind.EQUAL
            ):
                _ = _record_token_and_ref(
                    arena,
                    ch,
                    off,
                    ch_end,
                    SpanKind.KWARG_NAME,
                    0,
                    SymbolRefKind.KWARG,
                    is_def=False,
                    is_write=False,
                    is_call=False,
                    payload_a=ctx.owner_handle_raw,
                    interner=interner,
                    spatial_raw=spatial_raw,
                    refs_raw=refs_raw,
                    mentions=mentions,
                    emit_spatial=emit_spatial,
                    emit_refs=emit_refs,
                )
                arg_at_start = False
                after_dot = False
                off = ch_end
                continue

            # 6. `for` / `as` / local `var` pattern bindings.
            if (
                (in_for_targets or after_as or stmt_var_expect_name)
                and not after_dot
            ):
                _ = _record_token_and_ref(
                    arena,
                    ch,
                    off,
                    ch_end,
                    SpanKind.PATTERN_BIND,
                    SPAN_FLAG_IS_WRITE,
                    SymbolRefKind.LOCAL_VAR,
                    is_def=True,
                    is_write=True,
                    is_call=False,
                    payload_a=node.raw,
                    interner=interner,
                    spatial_raw=spatial_raw,
                    refs_raw=refs_raw,
                    mentions=mentions,
                    emit_spatial=emit_spatial,
                    emit_refs=emit_refs,
                )
                after_as = False
                stmt_var_expect_name = False
                off = ch_end
                continue

            # 7. Attribute / member access (`foo.bar`, `foo.bar()`, `.Variant`).
            if after_dot:
                var is_write = _is_assign_op(next_k) and nk != SyntaxKind.ARG_LIST
                var is_call_m = is_call_callee or (
                    nk == SyntaxKind.CALL_EXPR and next_k == SyntaxKind.ARG_LIST
                )
                var mflags: UInt8 = 0
                if is_write:
                    mflags |= SPAN_FLAG_IS_WRITE
                if is_call_m:
                    mflags |= SPAN_FLAG_IS_CALL
                _ = _record_token_and_ref(
                    arena,
                    ch,
                    off,
                    ch_end,
                    SpanKind.ATTR_MEMBER,
                    mflags,
                    SymbolRefKind.MEMBER,
                    is_def=False,
                    is_write=is_write,
                    is_call=is_call_m,
                    payload_a=node.raw,
                    interner=interner,
                    spatial_raw=spatial_raw,
                    refs_raw=refs_raw,
                    mentions=mentions,
                    emit_spatial=emit_spatial,
                    emit_refs=emit_refs,
                )
                after_dot = False
                is_call_callee = False
                arg_at_start = False
                off = ch_end
                continue

            # 8. Regular identifier or call callee (`foo`, `foo()`).
            var is_write = _is_assign_op(next_k) and nk != SyntaxKind.ARG_LIST
            var is_call_i = (
                nk == SyntaxKind.CALL_EXPR and next_k == SyntaxKind.ARG_LIST
            ) or is_call_callee
            var rk = SymbolRefKind.CALL if is_call_i else SymbolRefKind.IDENT
            var iflags: UInt8 = 0
            if is_write:
                iflags |= SPAN_FLAG_IS_WRITE
            if is_call_i:
                iflags |= SPAN_FLAG_IS_CALL
            # Avoid misclassifying `foo` in `foo.bar()` as a call when next token is `.`.
            if next_k == SyntaxKind.DOT:
                rk = SymbolRefKind.IDENT
                is_call_i = False
                iflags &= ~SPAN_FLAG_IS_CALL
            _ = _record_token_and_ref(
                arena,
                ch,
                off,
                ch_end,
                SpanKind.TOKEN,
                iflags,
                rk,
                is_def=False,
                is_write=is_write,
                is_call=is_call_i,
                payload_a=node.raw,
                interner=interner,
                spatial_raw=spatial_raw,
                refs_raw=refs_raw,
                mentions=mentions,
                emit_spatial=emit_spatial,
                emit_refs=emit_refs,
            )
            if nk == SyntaxKind.ARG_LIST:
                arg_at_start = False
            is_call_callee = False
            off = ch_end
            continue

        # Any non-trivia non-dot non-ident token clears `after_dot` and `arg_at_start`
        # (except `*`/`**` prefix inside args/params or `L_PAREN` already handled).
        after_dot = False
        if nk == SyntaxKind.ARG_LIST and arg_bracket_depth == 0:
            if ck != SyntaxKind.STAR and ck != SyntaxKind.STAR_STAR:
                arg_at_start = False
        if nk == SyntaxKind.CALL_EXPR and ck == SyntaxKind.ARG_LIST:
            is_call_callee = False
        off = ch_end


# ===-----------------------------------------------------------------------===#
# Sorting helpers
# ===-----------------------------------------------------------------------===#


@always_inline
def _ref_occ_less(a: RefOccurrence, b: RefOccurrence) -> Bool:
    if a.start_byte != b.start_byte:
        return a.start_byte < b.start_byte
    if a.end_byte != b.end_byte:
        return a.end_byte < b.end_byte
    if a.kind.value != b.kind.value:
        return a.kind.value < b.kind.value
    if a.name.raw != b.name.raw:
        return a.name.raw < b.name.raw
    if a.is_def != b.is_def:
        return a.is_def
    return a.is_write and not b.is_write


def _sort_and_dedup_refs(mut refs: List[RefOccurrence]):
    var n = len(refs)
    if n <= 1:
        return
    var buf = List[RefOccurrence](capacity=n)
    for i in range(n):
        buf.append(refs[i])
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = left + width
            if mid > n:
                mid = n
            var right = left + width * 2
            if right > n:
                right = n
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if _ref_occ_less(refs[j], refs[i]):
                    buf[k] = refs[j]
                    j += 1
                else:
                    buf[k] = refs[i]
                    i += 1
                k += 1
            while i < mid:
                buf[k] = refs[i]
                i += 1
                k += 1
            while j < right:
                buf[k] = refs[j]
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            refs[idx] = buf[idx]
        width *= 2

    var merged = List[RefOccurrence](capacity=n)
    for i in range(n):
        var cur = refs[i]
        if len(merged) > 0:
            var prev = merged[len(merged) - 1]
            if (
                prev.start_byte == cur.start_byte
                and prev.end_byte == cur.end_byte
                and prev.name == cur.name
                and prev.kind == cur.kind
            ):
                var d = prev.decl_id if prev.decl_id.is_valid() else cur.decl_id
                var t = prev.type_id if prev.type_id.is_valid() else cur.type_id
                merged[len(merged) - 1] = RefOccurrence(
                    start_byte=prev.start_byte,
                    end_byte=prev.end_byte,
                    name=prev.name,
                    kind=prev.kind,
                    is_def=prev.is_def or cur.is_def,
                    is_write=prev.is_write or cur.is_write,
                    is_call=prev.is_call or cur.is_call,
                    decl_id=d,
                    type_id=t,
                )
                continue
        merged.append(cur)
    refs = merged^


def _sort_and_dedup_strings(mut items: List[String]):
    var n = len(items)
    if n <= 1:
        return
    var buf = List[String](capacity=n)
    for i in range(n):
        buf.append(items[i].copy())
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = left + width
            if mid > n:
                mid = n
            var right = left + width * 2
            if right > n:
                right = n
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if items[j] < items[i]:
                    buf[k] = items[j].copy()
                    j += 1
                else:
                    buf[k] = items[i].copy()
                    i += 1
                k += 1
            while i < mid:
                buf[k] = items[i].copy()
                i += 1
                k += 1
            while j < right:
                buf[k] = items[j].copy()
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            items[idx] = buf[idx].copy()
        width *= 2

    var out = List[String](capacity=n)
    for i in range(n):
        if items[i].byte_length() == 0:
            continue
        if len(out) == 0 or out[len(out) - 1] != items[i]:
            out.append(items[i].copy())
    items = out^


def _insert_sorted_unique_file_id(mut list: List[FileId], fid: FileId):
    var lo = 0
    var hi = len(list)
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if list[mid].raw < fid.raw:
            lo = mid + 1
        elif list[mid].raw > fid.raw:
            hi = mid
        else:
            return
    list.insert(lo, fid)


def _remove_file_id_sorted(mut list: List[FileId], fid: FileId) -> Bool:
    var lo = 0
    var hi = len(list)
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if list[mid].raw < fid.raw:
            lo = mid + 1
        elif list[mid].raw > fid.raw:
            hi = mid
        else:
            _ = list.pop(mid)
            return True
    return False


def _sort_and_dedup_file_ids(mut items: List[FileId]):
    var n = len(items)
    if n <= 1:
        return
    var buf = List[FileId](capacity=n)
    for i in range(n):
        buf.append(items[i])
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = left + width
            if mid > n:
                mid = n
            var right = left + width * 2
            if right > n:
                right = n
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if items[j].raw < items[i].raw:
                    buf[k] = items[j]
                    j += 1
                else:
                    buf[k] = items[i]
                    i += 1
                k += 1
            while i < mid:
                buf[k] = items[i]
                i += 1
                k += 1
            while j < right:
                buf[k] = items[j]
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            items[idx] = buf[idx]
        width *= 2

    var out = List[FileId](capacity=n)
    for i in range(n):
        if len(out) == 0 or out[len(out) - 1].raw != items[i].raw:
            out.append(items[i])
    items = out^


# ===-----------------------------------------------------------------------===#
# FileSymbolIndex
# ===-----------------------------------------------------------------------===#


struct FileSymbolIndex(Copyable, Movable):
    """Per-file symbol and reference index extracted from `ItemTree` + lossless CST."""

    var file_id: FileId
    var file_path: String
    var symbols: List[FileSymbolEntry]
    var refs: List[RefOccurrence]
    var refs_by_name: Dict[SymId, List[UInt32]]
    var refs_by_decl: Dict[DeclId, List[UInt32]]
    var mentioned_names: List[String]
    var content_hash: UInt64

    def __init__(
        out self,
        file_id: FileId = FileId.INVALID,
        file_path: String = String(""),
    ):
        self.file_id = file_id
        self.file_path = file_path.copy()
        self.symbols = List[FileSymbolEntry]()
        self.refs = List[RefOccurrence]()
        self.refs_by_name = Dict[SymId, List[UInt32]]()
        self.refs_by_decl = Dict[DeclId, List[UInt32]]()
        self.mentioned_names = List[String]()
        self.content_hash = 0

    def __init__(out self, *, copy: Self):
        self.file_id = copy.file_id
        self.file_path = copy.file_path.copy()
        self.symbols = copy.symbols.copy()
        self.refs = copy.refs.copy()
        self.refs_by_name = copy.refs_by_name.copy()
        self.refs_by_decl = copy.refs_by_decl.copy()
        self.mentioned_names = copy.mentioned_names.copy()
        self.content_hash = copy.content_hash

    def _rebuild_lookup_maps(mut self):
        self.refs_by_name = Dict[SymId, List[UInt32]]()
        self.refs_by_decl = Dict[DeclId, List[UInt32]]()
        for i in range(len(self.refs)):
            var r = self.refs[i]
            if r.name.is_valid():
                ref nlist = self.refs_by_name.setdefault(
                    r.name, List[UInt32]()
                )
                nlist.append(UInt32(i))
            if r.decl_id.is_valid():
                ref dlist = self.refs_by_decl.setdefault(
                    r.decl_id, List[UInt32]()
                )
                dlist.append(UInt32(i))

    @staticmethod
    def build(
        file_id: FileId,
        file_path: String,
        tree: GreenTree,
        item_tree: ItemTree,
        mut interner: StringInterner,
    ) -> FileSymbolIndex:
        """Extract symbols and identifier/member references from `ItemTree` + `GreenTree`."""
        return Self.build_from_cst(
            file_id, file_path, tree.arena[], tree.root, item_tree, interner
        )

    @staticmethod
    def build_from_cst(
        file_id: FileId,
        file_path: String,
        arena: GreenArena,
        root: GreenHandle,
        item_tree: ItemTree,
        mut interner: StringInterner,
    ) -> FileSymbolIndex:
        """Extract symbols and references directly from a `GreenArena` root + `ItemTree`."""
        var idx = FileSymbolIndex(file_id=file_id, file_path=file_path)
        var spatial_raw = List[_OrderedRawSpan]()
        var mentions_set = Set[String]()
        var item_cursor = _ItemTreeCursor(Optional(item_tree.copy()))
        if root.is_valid():
            _walk_cst_node(
                arena,
                root,
                UInt32(0),
                _WalkCtx.root(),
                item_cursor,
                interner,
                spatial_raw,
                idx.refs,
                idx.symbols,
                mentions_set,
                emit_spatial=False,
                emit_refs=True,
            )
            idx.content_hash = fnv1a_64_str(arena.render(root))
        _sort_and_dedup_refs(idx.refs)
        idx._rebuild_lookup_maps()
        for nm in mentions_set:
            if nm.byte_length() > 0:
                idx.mentioned_names.append(nm.copy())
        _sort_and_dedup_strings(idx.mentioned_names)
        return idx^

    def attach_typed_entries(mut self, entries: List[TypedBodyRefInput]):
        """Attach resolved `DeclId`/`TypeId` info from `TypedBody` entries.

        Updates matching CST references in place when `[start, end)` aligns and
        inserts any additional body-checked occurrences otherwise.
        """
        if len(entries) == 0:
            return
        for i in range(len(entries)):
            var te = entries[i]
            var start_b = te.abs_start
            var end_b = te.abs_start + te.abs_len
            var matched = False
            # Binary search for first ref with `start_byte >= start_b`.
            var lo = 0
            var hi = len(self.refs)
            while lo < hi:
                var mid = lo + ((hi - lo) >> 1)
                if self.refs[mid].start_byte < start_b:
                    lo = mid + 1
                else:
                    hi = mid
            var scan = lo
            while scan < len(self.refs) and self.refs[scan].start_byte == start_b:
                if self.refs[scan].end_byte == end_b:
                    var cur = self.refs[scan]
                    var d = te.resolved_decl if te.resolved_decl.is_valid() else cur.decl_id
                    var t = te.type_id if te.type_id.is_valid() else cur.type_id
                    var nm = cur.name if cur.name.is_valid() else te.name
                    self.refs[scan] = RefOccurrence(
                        start_byte=cur.start_byte,
                        end_byte=cur.end_byte,
                        name=nm,
                        kind=cur.kind,
                        is_def=cur.is_def or te.is_def,
                        is_write=cur.is_write or te.is_write,
                        is_call=cur.is_call or te.is_call,
                        decl_id=d,
                        type_id=t,
                    )
                    matched = True
                scan += 1
            if not matched:
                self.refs.append(
                    RefOccurrence(
                        start_byte=start_b,
                        end_byte=end_b,
                        name=te.name,
                        kind=te.kind,
                        is_def=te.is_def,
                        is_write=te.is_write,
                        is_call=te.is_call,
                        decl_id=te.resolved_decl,
                        type_id=te.type_id,
                    )
                )
            # Also propagate resolved decl/type onto matching symbol declaration name.
            if te.resolved_decl.is_valid() or te.type_id.is_valid():
                for si in range(len(self.symbols)):
                    if (
                        self.symbols[si].name_start == start_b
                        and self.symbols[si].name_end == end_b
                    ):
                        if te.resolved_decl.is_valid():
                            self.symbols[si].decl_id = te.resolved_decl
                        if te.type_id.is_valid():
                            self.symbols[si].type_id = te.type_id
        _sort_and_dedup_refs(self.refs)
        self._rebuild_lookup_maps()

    def attach_symbol_type(
        mut self, key: DeclKey, decl_id: DeclId, type_id: TypeId
    ) -> Bool:
        """Attach resolved `DeclId` and `TypeId` onto the symbol matching `key`."""
        for i in range(len(self.symbols)):
            if self.symbols[i].key == key:
                self.symbols[i].decl_id = decl_id
                self.symbols[i].type_id = type_id
                return True
        return False

    def refs_for_name(self, name: SymId) -> List[RefOccurrence]:
        var out = List[RefOccurrence]()
        if not name.is_valid():
            return out^
        if case .some(idxs) = self.refs_by_name.find(name):
            out = List[RefOccurrence](capacity=len(idxs))
            for i in range(len(idxs)):
                out.append(self.refs[Int(idxs[i])])
        return out^

    def refs_for_decl(self, decl_id: DeclId) -> List[RefOccurrence]:
        var out = List[RefOccurrence]()
        if not decl_id.is_valid():
            return out^
        if case .some(idxs) = self.refs_by_decl.find(decl_id):
            out = List[RefOccurrence](capacity=len(idxs))
            for i in range(len(idxs)):
                out.append(self.refs[Int(idxs[i])])
        return out^

    def symbols_for_name(self, name: SymId) -> List[FileSymbolEntry]:
        var out = List[FileSymbolEntry]()
        for i in range(len(self.symbols)):
            if self.symbols[i].name == name:
                out.append(self.symbols[i].copy())
        return out^

    def member_refs(self) -> List[RefOccurrence]:
        var out = List[RefOccurrence]()
        for i in range(len(self.refs)):
            if self.refs[i].kind == SymbolRefKind.MEMBER:
                out.append(self.refs[i])
        return out^

    def find_symbol_at(
        self, byte_offset: UInt32, trailing_edge: Bool = True
    ) -> Optional[FileSymbolEntry]:
        for i in range(len(self.symbols)):
            ref s = self.symbols[i]
            if s.name_start <= byte_offset and byte_offset < s.name_end:
                return s.copy()
            if (
                trailing_edge
                and s.name_end > s.name_start
                and byte_offset == s.name_end
            ):
                return s.copy()
        return None

    def find_ref_at(
        self, byte_offset: UInt32, trailing_edge: Bool = True
    ) -> Optional[RefOccurrence]:
        # Prefer exact half-open hit, then narrowest match, then trailing edge.
        var best_idx = -1
        var best_width = UInt32.max
        for i in range(len(self.refs)):
            var r = self.refs[i]
            if r.start_byte > byte_offset:
                break
            if r.start_byte <= byte_offset and byte_offset < r.end_byte:
                var w = r.end_byte - r.start_byte
                if w < best_width:
                    best_width = w
                    best_idx = i
        if best_idx >= 0:
            return self.refs[best_idx]
        if trailing_edge and byte_offset > 0:
            for i in range(len(self.refs) - 1, -1, -1):
                var r = self.refs[i]
                if r.end_byte == byte_offset and r.end_byte > r.start_byte:
                    return r
        return None

    def unique_mentioned_names(self) -> List[String]:
        return self.mentioned_names.copy()

    @always_inline
    def def_count(self) -> Int:
        var c = 0
        for i in range(len(self.refs)):
            if self.refs[i].is_def:
                c += 1
        return c

    @always_inline
    def ref_count(self) -> Int:
        return len(self.refs)


def extract_mentioned_names_from_source(source: String) -> List[String]:
    """Fast lexer-based unique identifier extraction (ignores comments & strings)."""
    var lex = lex_source(source)
    var bytes = source.as_bytes()
    var seen = Set[String]()
    for i in range(len(lex.tokens)):
        var tok = lex.tokens[i]
        if tok.kind.is_ident_like():
            var s = Int(tok.start_byte)
            var e = Int(tok.end_byte)
            if s >= 0 and e > s and e <= len(bytes):
                seen.add(String(unsafe_from_utf8=bytes[s:e]))
    var out = List[String](capacity=len(seen))
    for nm in seen:
        out.append(nm.copy())
    _sort_and_dedup_strings(out)
    return out^


# ===-----------------------------------------------------------------------===#
# Binary serialization helpers for `MOV4IDX1`
# ===-----------------------------------------------------------------------===#


@always_inline
def _put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _put_u64_le(mut out: List[UInt8], v: UInt64):
    _put_u32_le(out, UInt32(v & 0xFFFF_FFFF))
    _put_u32_le(out, UInt32(v >> 32))


@always_inline
def _get_u32_le(data: Span[UInt8, _], offset: Int) -> UInt32:
    return (
        UInt32(data[offset])
        | (UInt32(data[offset + 1]) << 8)
        | (UInt32(data[offset + 2]) << 16)
        | (UInt32(data[offset + 3]) << 24)
    )


@always_inline
def _get_u64_le(data: Span[UInt8, _], offset: Int) -> UInt64:
    var lo = UInt64(_get_u32_le(data, offset))
    var hi = UInt64(_get_u32_le(data, offset + 4))
    return lo | (hi << 32)


def _is_valid_utf8(bytes: Span[UInt8, _]) -> Bool:
    var n = len(bytes)
    var i = 0
    while i < n:
        var b0 = bytes[i]
        if b0 < 0x80:
            i += 1
        elif (b0 & 0xE0) == 0xC0:
            if b0 < 0xC2 or i + 1 >= n or (bytes[i + 1] & 0xC0) != 0x80:
                return False
            i += 2
        elif (b0 & 0xF0) == 0xE0:
            if i + 2 >= n:
                return False
            var b1 = bytes[i + 1]
            var b2 = bytes[i + 2]
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80:
                return False
            if b0 == 0xE0 and b1 < 0xA0:
                return False
            if b0 == 0xED and b1 >= 0xA0:
                return False
            i += 3
        elif (b0 & 0xF8) == 0xF0:
            if i + 3 >= n:
                return False
            var b1 = bytes[i + 1]
            var b2 = bytes[i + 2]
            var b3 = bytes[i + 3]
            if (
                (b1 & 0xC0) != 0x80
                or (b2 & 0xC0) != 0x80
                or (b3 & 0xC0) != 0x80
            ):
                return False
            if b0 == 0xF0 and b1 < 0x90:
                return False
            if b0 > 0xF4 or (b0 == 0xF4 and b1 >= 0x90):
                return False
            i += 4
        else:
            return False
    return True


def _parent_dir_of(path: String) -> String:
    var b = path.as_bytes()
    var last_slash = -1
    for i in range(len(b)):
        if b[i] == UInt8(ord("/")):
            last_slash = i
    if last_slash <= 0:
        return String("")
    return String(unsafe_from_utf8=b[0:last_slash])


# ===-----------------------------------------------------------------------===#
# WorkspaceMentionIndex (SpinLock-guarded + MOV4IDX1 disk persistence)
# ===-----------------------------------------------------------------------===#


struct _MentionSnapshot(Copyable, Movable):
    var files: List[FileId]
    var hashes: List[UInt64]
    var paths: List[String]
    var names: List[String]
    var postings: List[List[UInt32]]  # indices into `files`
    var total_postings: UInt32
    var save_seq: UInt64

    def __init__(out self):
        self.files = List[FileId]()
        self.hashes = List[UInt64]()
        self.paths = List[String]()
        self.names = List[String]()
        self.postings = List[List[UInt32]]()
        self.total_postings = 0
        self.save_seq = 0

    def __init__(out self, *, copy: Self):
        self.files = copy.files.copy()
        self.hashes = copy.hashes.copy()
        self.paths = copy.paths.copy()
        self.names = copy.names.copy()
        self.postings = copy.postings.copy()
        self.total_postings = copy.total_postings
        self.save_seq = copy.save_seq


struct _MentionIndexState(Defaultable, Deinitable, not Movable):
    var lock: SpinLock
    var name_to_files: Dict[String, List[FileId]]
    var file_to_names: Dict[FileId, List[String]]
    var file_hashes: Dict[FileId, UInt64]
    var file_paths: Dict[FileId, String]
    var epoch: UInt64
    var save_seq: UInt64

    def __init__(out self):
        self.lock = SpinLock()
        self.name_to_files = Dict[String, List[FileId]]()
        self.file_to_names = Dict[FileId, List[String]]()
        self.file_hashes = Dict[FileId, UInt64]()
        self.file_paths = Dict[FileId, String]()
        self.epoch = 0
        self.save_seq = 0

    def _remove_file_locked(mut self, file_id: FileId):
        if case .some(old_names) = self.file_to_names.find(file_id):
            var names_copy = old_names.copy()
            for i in range(len(names_copy)):
                var nm = names_copy[i].copy()
                var became_empty = False
                if case .some(flist_val) = self.name_to_files.find(nm):
                    var flist = flist_val.copy()
                    if _remove_file_id_sorted(flist, file_id):
                        if len(flist) == 0:
                            became_empty = True
                        else:
                            self.name_to_files[nm] = flist^
                if became_empty:
                    _ = self.name_to_files.pop(nm, List[FileId]())
            _ = self.file_to_names.pop(file_id, List[String]())
        _ = self.file_hashes.pop(file_id, UInt64(0))
        _ = self.file_paths.pop(file_id, String(""))

    def _update_file_locked(
        mut self,
        file_id: FileId,
        file_path: String,
        set_path: Bool,
        var sorted_names: List[String],
        content_hash: UInt64,
    ):
        var kept_path = String("")
        if not set_path:
            if case .some(ep) = self.file_paths.find(file_id):
                kept_path = ep.copy()
        self._remove_file_locked(file_id)
        for i in range(len(sorted_names)):
            ref nm = sorted_names[i]
            ref flist = self.name_to_files.setdefault(nm, List[FileId]())
            _insert_sorted_unique_file_id(flist, file_id)
        self.file_to_names[file_id] = sorted_names^
        self.file_hashes[file_id] = content_hash
        if set_path and file_path.byte_length() > 0:
            self.file_paths[file_id] = file_path.copy()
        elif kept_path.byte_length() > 0:
            self.file_paths[file_id] = kept_path^
        self.epoch += 1

    def _snapshot_locked(mut self, bump_save_seq: Bool) -> _MentionSnapshot:
        var snap = _MentionSnapshot()
        if bump_save_seq:
            self.save_seq += 1
        snap.save_seq = self.save_seq

        for kv in self.file_to_names.items():
            snap.files.append(kv.key)
        _sort_and_dedup_file_ids(snap.files)

        var fid_to_idx = Dict[FileId, UInt32]()
        snap.hashes = List[UInt64](capacity=len(snap.files))
        snap.paths = List[String](capacity=len(snap.files))
        for i in range(len(snap.files)):
            var fid = snap.files[i]
            fid_to_idx[fid] = UInt32(i)
            snap.hashes.append(self.file_hashes.find(fid).or_else(UInt64(0)))
            snap.paths.append(
                self.file_paths.find(fid).or_else(String("")).copy()
            )

        for kv in self.name_to_files.items():
            if len(kv.value) > 0:
                snap.names.append(kv.key.copy())
        _sort_and_dedup_strings(snap.names)

        snap.postings = List[List[UInt32]](capacity=len(snap.names))
        var total_p: UInt32 = 0
        for i in range(len(snap.names)):
            var plist = List[UInt32]()
            if case .some(fids) = self.name_to_files.find(snap.names[i]):
                for j in range(len(fids)):
                    if case .some(fidx) = fid_to_idx.find(fids[j]):
                        plist.append(fidx)
                        total_p += 1
            snap.postings.append(plist^)
        snap.total_postings = total_p
        return snap^


def _encode_snapshot(snap: _MentionSnapshot) -> List[UInt8]:
    var payload = List[UInt8]()
    # 1. File table
    for i in range(len(snap.files)):
        _put_u32_le(payload, snap.files[i].raw)
        _put_u64_le(payload, snap.hashes[i])
        var pb = snap.paths[i].as_bytes()
        _put_u32_le(payload, UInt32(len(pb)))
        for bi in range(len(pb)):
            payload.append(pb[bi])
    # 2. Name table
    for i in range(len(snap.names)):
        var nb = snap.names[i].as_bytes()
        _put_u32_le(payload, UInt32(len(nb)))
        for bi in range(len(nb)):
            payload.append(nb[bi])
    # 3. Posting table
    for i in range(len(snap.postings)):
        ref pl = snap.postings[i]
        _put_u32_le(payload, UInt32(len(pl)))
        for j in range(len(pl)):
            _put_u32_le(payload, pl[j])

    var h = hash128(Span(payload))
    var out = List[UInt8](capacity=MENTION_INDEX_HEADER_SIZE + len(payload))
    var mb = MENTION_INDEX_MAGIC.as_bytes()
    for i in range(len(mb)):
        out.append(mb[i])
    _put_u32_le(out, MENTION_INDEX_VERSION)
    _put_u32_le(out, UInt32(0))  # reserved flags
    _put_u32_le(out, UInt32(len(snap.files)))
    _put_u32_le(out, UInt32(len(snap.names)))
    _put_u32_le(out, UInt32(len(payload)))
    _put_u32_le(out, snap.total_postings)
    _put_u64_le(out, h[0])
    _put_u64_le(out, h[1])
    for i in range(len(payload)):
        out.append(payload[i])
    return out^


struct WorkspaceMentionIndex(Deinitable, Movable, Sync):
    """Thread-safe `name -> List[FileId]` index with `MOV4IDX1` disk persistence."""

    var _state: Optional[MutPointer[_MentionIndexState, MutUnsafeUntrackedOrigin]]

    @staticmethod
    def _alloc_state() -> MutPointer[_MentionIndexState, MutUnsafeUntrackedOrigin]:
        var ptr = alloc(Layout[_MentionIndexState](length=1)).unsafe_leak()

        def _init_state() -> _MentionIndexState:
            return _MentionIndexState()

        ptr.unsafe_write(init_with=_init_state)
        return ptr

    def __init__(out self):
        self._state = Optional(Self._alloc_state())

    def __init__(out self, *, deinit move: Self):
        self._state = move._state

    def __deinit__(deinit self):
        if case .some(ptr) = self._state:
            ptr.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=ptr,
                    layout=Layout[_MentionIndexState](length=1),
                )
            )

    def _ptr(self) -> MutPointer[_MentionIndexState, MutUnsafeUntrackedOrigin]:
        return self._state.value()

    def update_file(
        self,
        file_id: FileId,
        names: List[String],
        content_hash: UInt64 = 0,
    ):
        """Replace all mentioned names recorded for `file_id` (preserving existing path)."""
        if not file_id.is_valid():
            return
        var cleaned = names.copy()
        _sort_and_dedup_strings(cleaned)
        var p = self._ptr()
        p[].lock.lock()
        p[]._update_file_locked(file_id, String(""), False, cleaned^, content_hash)
        p[].lock.unlock()

    def update_file_with_path(
        self,
        file_id: FileId,
        file_path: String,
        names: List[String],
        content_hash: UInt64 = 0,
    ):
        """Replace all mentioned names and path recorded for `file_id`."""
        if not file_id.is_valid():
            return
        var cleaned = names.copy()
        _sort_and_dedup_strings(cleaned)
        var p = self._ptr()
        p[].lock.lock()
        p[]._update_file_locked(file_id, file_path, True, cleaned^, content_hash)
        p[].lock.unlock()

    def remove_file(self, file_id: FileId):
        """Remove `file_id` and prune any name posting lists that become empty."""
        if not file_id.is_valid():
            return
        var p = self._ptr()
        p[].lock.lock()
        p[]._remove_file_locked(file_id)
        p[].epoch += 1
        p[].lock.unlock()

    def index_file_from_symbol_index(self, sym_idx: FileSymbolIndex):
        """Update this mention index from a built `FileSymbolIndex`."""
        self.update_file_with_path(
            sym_idx.file_id,
            sym_idx.file_path,
            sym_idx.mentioned_names,
            sym_idx.content_hash,
        )

    def index_file_source(
        self, file_id: FileId, file_path: String, source: String
    ):
        """Lex and hash `source` outside the lock, then atomically update postings."""
        if not file_id.is_valid():
            return
        var names = extract_mentioned_names_from_source(source)
        var h = fnv1a_64_str(source)
        self.update_file_with_path(file_id, file_path, names, h)

    def clear(self):
        var p = self._ptr()
        p[].lock.lock()
        p[].name_to_files = Dict[String, List[FileId]]()
        p[].file_to_names = Dict[FileId, List[String]]()
        p[].file_hashes = Dict[FileId, UInt64]()
        p[].file_paths = Dict[FileId, String]()
        p[].epoch += 1
        p[].lock.unlock()

    def files_mentioning(self, name: String) -> List[FileId]:
        """Return a sorted, deduplicated snapshot of `FileId`s mentioning `name`."""
        if name.byte_length() == 0:
            return List[FileId]()
        var p = self._ptr()
        p[].lock.lock()
        var out = List[FileId]()
        if case .some(flist) = p[].name_to_files.find(name):
            out = flist.copy()
        p[].lock.unlock()
        return out^

    def files_mentioning_any(self, names: List[String]) -> List[FileId]:
        """Return sorted unique `FileId`s mentioning at least one name in `names`."""
        var out = List[FileId]()
        if len(names) == 0:
            return out^
        var p = self._ptr()
        p[].lock.lock()
        for i in range(len(names)):
            if names[i].byte_length() == 0:
                continue
            if case .some(flist) = p[].name_to_files.find(names[i]):
                for j in range(len(flist)):
                    out.append(flist[j])
        p[].lock.unlock()
        _sort_and_dedup_file_ids(out)
        return out^

    def files_mentioning_all(self, names: List[String]) -> List[FileId]:
        """Return sorted unique `FileId`s mentioning every non-empty name in `names`."""
        var nonempty = List[String]()
        for i in range(len(names)):
            if names[i].byte_length() > 0:
                nonempty.append(names[i].copy())
        if len(nonempty) == 0:
            return List[FileId]()
        var p = self._ptr()
        p[].lock.lock()
        var cur = List[FileId]()
        if case .some(first) = p[].name_to_files.find(nonempty[0]):
            cur = first.copy()
        for i in range(1, len(nonempty)):
            if len(cur) == 0:
                break
            var next_list = List[FileId]()
            if case .some(other) = p[].name_to_files.find(nonempty[i]):
                var a = 0
                var b = 0
                while a < len(cur) and b < len(other):
                    if cur[a].raw < other[b].raw:
                        a += 1
                    elif cur[a].raw > other[b].raw:
                        b += 1
                    else:
                        next_list.append(cur[a])
                        a += 1
                        b += 1
            cur = next_list^
        p[].lock.unlock()
        return cur^

    def has_file(self, file_id: FileId) -> Bool:
        var p = self._ptr()
        p[].lock.lock()
        var found = file_id in p[].file_to_names
        p[].lock.unlock()
        return found

    def file_hash(self, file_id: FileId) -> Optional[UInt64]:
        var p = self._ptr()
        p[].lock.lock()
        var out = p[].file_hashes.find(file_id)
        p[].lock.unlock()
        return out

    def file_path(self, file_id: FileId) -> Optional[String]:
        var p = self._ptr()
        p[].lock.lock()
        var out = Optional[String](None)
        if case .some(fp) = p[].file_paths.find(file_id):
            out = Optional(fp.copy())
        p[].lock.unlock()
        return out^

    def file_count(self) -> Int:
        var p = self._ptr()
        p[].lock.lock()
        var c = len(p[].file_to_names)
        p[].lock.unlock()
        return c

    def name_count(self) -> Int:
        var p = self._ptr()
        p[].lock.lock()
        var c = len(p[].name_to_files)
        p[].lock.unlock()
        return c

    def total_postings(self) -> Int:
        var p = self._ptr()
        p[].lock.lock()
        var c = 0
        for kv in p[].name_to_files.items():
            c += len(kv.value)
        p[].lock.unlock()
        return c

    def current_epoch(self) -> UInt64:
        var p = self._ptr()
        p[].lock.lock()
        var e = p[].epoch
        p[].lock.unlock()
        return e

    def encode_bytes(self) -> List[UInt8]:
        """Serialize the index into canonical `MOV4IDX1` binary format."""
        var p = self._ptr()
        p[].lock.lock()
        var snap = p[]._snapshot_locked(bump_save_seq=False)
        p[].lock.unlock()
        return _encode_snapshot(snap)

    @staticmethod
    def decode_bytes(data: Span[UInt8, _]) raises -> WorkspaceMentionIndex:
        """Decode and strictly validate a `MOV4IDX1` binary buffer."""
        var total = len(data)
        if total < MENTION_INDEX_HEADER_SIZE:
            raise Error("MOV4IDX1: truncated header")
        if Int64(total) > MENTION_INDEX_MAX_FILE_BYTES:
            raise Error("MOV4IDX1: file exceeds safety size limit")

        var mb = MENTION_INDEX_MAGIC.as_bytes()
        for i in range(8):
            if data[i] != mb[i]:
                raise Error("MOV4IDX1: invalid magic header")

        var version = _get_u32_le(data, 8)
        if version != MENTION_INDEX_VERSION:
            raise Error(t"MOV4IDX1: unsupported format version {version}")

        var flags = _get_u32_le(data, 12)
        if flags != 0:
            raise Error(t"MOV4IDX1: unsupported non-zero flags {flags}")

        var file_count = _get_u32_le(data, 16)
        var name_count = _get_u32_le(data, 20)
        var payload_len = _get_u32_le(data, 24)
        var expected_postings = _get_u32_le(data, 28)
        var chk_lo = _get_u64_le(data, 32)
        var chk_hi = _get_u64_le(data, 40)

        var actual_payload_len = total - MENTION_INDEX_HEADER_SIZE
        if Int(payload_len) != actual_payload_len:
            raise Error("MOV4IDX1: payload length mismatch")

        var payload = data[MENTION_INDEX_HEADER_SIZE:total]
        var h = hash128(payload)
        if h[0] != chk_lo or h[1] != chk_hi:
            raise Error("MOV4IDX1: payload checksum mismatch")

        # Guard allocation counts against crafted length bombs.
        if Int(file_count) > actual_payload_len // 16:
            raise Error("MOV4IDX1: file_count exceeds payload capacity")
        if Int(name_count) > actual_payload_len // 9:
            raise Error("MOV4IDX1: name_count exceeds payload capacity")

        var pos = 0
        var files = List[FileId](capacity=Int(file_count))
        var hashes = List[UInt64](capacity=Int(file_count))
        var paths = List[String](capacity=Int(file_count))
        var prev_fid_raw: UInt32 = 0

        # 1. File table (strictly ascending valid FileIds)
        for fi in range(Int(file_count)):
            if pos + 16 > actual_payload_len:
                raise Error("MOV4IDX1: truncated file table entry")
            var fid_raw = _get_u32_le(payload, pos)
            var fhash = _get_u64_le(payload, pos + 4)
            var path_len = _get_u32_le(payload, pos + 12)
            pos += 16
            if fid_raw == INVALID_RAW_ID:
                raise Error("MOV4IDX1: invalid FileId sentinel in file table")
            if fi > 0 and fid_raw <= prev_fid_raw:
                raise Error("MOV4IDX1: file table not strictly sorted")
            prev_fid_raw = fid_raw
            if path_len > MENTION_INDEX_MAX_PATH_LEN:
                raise Error("MOV4IDX1: path exceeds max length")
            if pos + Int(path_len) > actual_payload_len:
                raise Error("MOV4IDX1: truncated file path bytes")
            var pbytes = payload[pos : pos + Int(path_len)]
            if not _is_valid_utf8(pbytes):
                raise Error("MOV4IDX1: invalid UTF-8 in file path")
            files.append(FileId(fid_raw))
            hashes.append(fhash)
            paths.append(String(unsafe_from_utf8=pbytes))
            pos += Int(path_len)

        # 2. Name table (non-empty, strictly ascending, valid UTF-8)
        var names = List[String](capacity=Int(name_count))
        for ni in range(Int(name_count)):
            if pos + 4 > actual_payload_len:
                raise Error("MOV4IDX1: truncated name length")
            var nlen = _get_u32_le(payload, pos)
            pos += 4
            if nlen == 0 or nlen > MENTION_INDEX_MAX_NAME_LEN:
                raise Error("MOV4IDX1: invalid name length")
            if pos + Int(nlen) > actual_payload_len:
                raise Error("MOV4IDX1: truncated name bytes")
            var nbytes = payload[pos : pos + Int(nlen)]
            if not _is_valid_utf8(nbytes):
                raise Error("MOV4IDX1: invalid UTF-8 in symbol name")
            var nm = String(unsafe_from_utf8=nbytes)
            if ni > 0 and not (names[ni - 1] < nm):
                raise Error("MOV4IDX1: name table not strictly sorted")
            names.append(nm^)
            pos += Int(nlen)

        # 3. Posting table (non-empty, strictly ascending valid file indices)
        var out = WorkspaceMentionIndex()
        var p = out._ptr()
        var seen_postings: UInt64 = 0
        for fi in range(Int(file_count)):
            var fid = files[fi]
            p[].file_to_names[fid] = List[String]()
            p[].file_hashes[fid] = hashes[fi]
            if paths[fi].byte_length() > 0:
                p[].file_paths[fid] = paths[fi].copy()

        for ni in range(Int(name_count)):
            if pos + 4 > actual_payload_len:
                raise Error("MOV4IDX1: truncated posting count")
            var pcount = _get_u32_le(payload, pos)
            pos += 4
            if pcount == 0 or pcount > file_count:
                raise Error("MOV4IDX1: invalid posting count")
            if Int(pcount) > (actual_payload_len - pos) // 4:
                raise Error("MOV4IDX1: truncated posting entries")
            var flist = List[FileId](capacity=Int(pcount))
            var prev_idx: UInt32 = 0
            ref nm = names[ni]
            for pi in range(Int(pcount)):
                var fidx = _get_u32_le(payload, pos)
                pos += 4
                if fidx >= file_count:
                    raise Error("MOV4IDX1: posting file index out of bounds")
                if pi > 0 and fidx <= prev_idx:
                    raise Error("MOV4IDX1: posting list not strictly sorted")
                prev_idx = fidx
                var fid = files[Int(fidx)]
                flist.append(fid)
                ref fnames = p[].file_to_names.setdefault(fid, List[String]())
                fnames.append(nm.copy())
                seen_postings += 1
            p[].name_to_files[nm.copy()] = flist^

        if pos != actual_payload_len:
            raise Error("MOV4IDX1: unexpected trailing bytes")
        if seen_postings != UInt64(expected_postings):
            raise Error("MOV4IDX1: posting count mismatch")

        p[].epoch = 1
        return out^

    def save_to_disk(self, target_path: String) raises:
        """Persist atomically via temp file + `fsync` + `rename`."""
        var p = self._ptr()
        p[].lock.lock()
        var snap = p[]._snapshot_locked(bump_save_seq=True)
        p[].lock.unlock()

        var bytes = _encode_snapshot(snap)
        var parent = _parent_dir_of(target_path)
        if parent.byte_length() > 0:
            ensure_dir_all(parent)
        atomic_write_file(target_path, Span(bytes), String(snap.save_seq))

    @staticmethod
    def load_from_disk(target_path: String) raises -> WorkspaceMentionIndex:
        """Open `target_path` via read-only `mmap` and strictly validate `MOV4IDX1`."""
        var region = MmapRegion.open_readonly(
            target_path,
            min_size=MENTION_INDEX_HEADER_SIZE,
            max_size=MENTION_INDEX_MAX_FILE_BYTES,
        )
        return Self.decode_bytes(region.as_bytes())
