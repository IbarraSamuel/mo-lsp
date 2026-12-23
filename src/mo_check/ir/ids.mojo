"""Canonical 32-bit arena IDs, 2-bit tier tags, contiguous SliceSpan, IdArena, FileSpan, and TriBool."""

from std.collections import ImmSpan, List
from std.hash import Hashable, Hasher
from std.sys.defines import get_defined_bool


comptime TAG_BASE: UInt32 = 0x0000_0000
comptime TAG_SIG: UInt32 = 0x4000_0000
comptime TAG_LOCAL: UInt32 = 0x8000_0000
comptime TAG_MASK: UInt32 = 0xC000_0000
comptime INDEX_MASK: UInt32 = 0x3FFF_FFFF


@always_inline
def id_tier_tag(raw: UInt32) -> UInt32:
    """Return the top-2-bit ownership tier tag (`TAG_BASE`, `TAG_SIG`, `TAG_LOCAL`, or `TAG_MASK` for `INVALID`).
    """
    return raw & TAG_MASK


@always_inline
def id_local_index(raw: UInt32) -> UInt32:
    """Return the 30-bit local index within the owning tier arena."""
    return raw & INDEX_MASK


@always_inline
def make_tagged_raw(tier_tag: UInt32, local_idx: UInt32) -> UInt32:
    """Combine a 2-bit tier tag and 30-bit local index into a tagged raw `UInt32` ID.
    """
    return (tier_tag & TAG_MASK) | (local_idx & INDEX_MASK)


@always_inline
def is_base_raw(raw: UInt32) -> Bool:
    """Return True iff `raw` belongs to `TAG_BASE`."""
    return (raw & TAG_MASK) == TAG_BASE


@always_inline
def is_sig_raw(raw: UInt32) -> Bool:
    """Return True iff `raw` belongs to `TAG_SIG`."""
    return (raw & TAG_MASK) == TAG_SIG


@always_inline
def is_local_raw(raw: UInt32) -> Bool:
    """Return True iff `raw` belongs to `TAG_LOCAL`."""
    return (raw & TAG_MASK) == TAG_LOCAL


@fieldwise_init
struct ModuleId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into PackageGraphArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct FileId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into SourceFileTable."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF


@fieldwise_init
struct ScopeId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into ScopeArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct DeclId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into DeclArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct TypeId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into TypeArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct ParamExprId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into ParamExprStore."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct OriginId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into OriginArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct ConstraintId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into ConstraintArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct TraitRefId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into TraitRefArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct ConformanceId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into ConformanceArena."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.raw)

    def local_index(self) -> UInt32:
        return id_local_index(self.raw)

    def is_base(self) -> Bool:
        return is_base_raw(self.raw)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.raw)

    def is_local(self) -> Bool:
        return is_local_raw(self.raw)


@fieldwise_init
struct ExprId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into FileAstArena expression table."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF


@fieldwise_init
struct StmtId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into FileAstArena statement table."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF


@fieldwise_init
struct DiagId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical UInt32 index into DiagnosticEngine."""

    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)
    comptime INTERNAL_FALLBACK = Self(0xFFFF_FFFE)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF

    def is_internal_fallback(self) -> Bool:
        return self.raw == 0xFFFF_FFFE


@fieldwise_init
struct SliceSpan(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Persistent index slice into a contiguous arena sub-table (`start` carries top-2-bit tier tag).
    """

    var start: UInt32
    var count: UInt32

    comptime EMPTY = Self(0, 0)

    def is_empty(self) -> Bool:
        return self.count == 0

    def tier_tag(self) -> UInt32:
        return id_tier_tag(self.start)

    def local_start(self) -> UInt32:
        return id_local_index(self.start)

    def is_base(self) -> Bool:
        return is_base_raw(self.start)

    def is_sig(self) -> Bool:
        return is_sig_raw(self.start)

    def is_local(self) -> Bool:
        return is_local_raw(self.start)

    def view[
        T: AnyType, origin: ImmOrigin
    ](self, pool: ImmSpan[T, origin]) -> ImmSpan[T, origin]:
        var s = Int(id_local_index(self.start))
        var e = s + Int(self.count)
        comptime if not get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
            if self.count == 0 or s < 0 or e > len(pool) or e < s:
                return pool[0:0]
        return pool[s:e]


struct IdArena[T: Copyable & Deinitable](Movable, Sized):
    """Generic contiguous arena storing value-semantic IR nodes by 2-bit tagged UInt32 index.
    """

    var _nodes: List[Self.T]
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self._nodes = List[Self.T]()
        self.tier_tag = tier_tag & TAG_MASK

    def push(mut self, var item: Self.T) -> UInt32:
        var idx = make_tagged_raw(self.tier_tag, UInt32(len(self._nodes)))
        self._nodes.append(item^)
        return idx

    def get(
        ref self, idx: UInt32
    ) -> ref[List[Self.T]._InteriorOrigin[origin_of(self._nodes)]] Self.T:
        return self._nodes[Int(id_local_index(idx))]

    def count(self) -> UInt32:
        return UInt32(len(self._nodes))

    def __len__(self) -> Int:
        return len(self._nodes)


@fieldwise_init
struct FileSpan(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Half-open byte offset range within a source or archive FileId."""

    var file: FileId
    var start_byte: UInt32
    var end_byte: UInt32

    comptime INVALID = Self(FileId.INVALID, 0, 0)


enum TriBool(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Three-valued conformance & proposition verdict."""

    case no
    case unknown
    case yes

    def is_yes(self) -> Bool:
        return self == Self.yes

    def is_no(self) -> Bool:
        return self == Self.no

    def is_unknown(self) -> Bool:
        return self == Self.unknown

    def logical_and(self, other: Self) -> Self:
        if self == Self.no or other == Self.no:
            return Self.no
        if self == Self.unknown or other == Self.unknown:
            return Self.unknown
        return Self.yes

    def logical_or(self, other: Self) -> Self:
        if self == Self.yes or other == Self.yes:
            return Self.yes
        if self == Self.unknown or other == Self.unknown:
            return Self.unknown
        return Self.no

    def logical_not(self) -> Self:
        match self:
            case .no:
                return Self.yes
            case .yes:
                return Self.no
            case .unknown:
                return Self.unknown
