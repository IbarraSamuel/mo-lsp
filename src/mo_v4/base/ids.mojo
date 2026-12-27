"""Canonical 32-bit IDs and stable `DeclKey` for `mo_v4`."""

from std.collections import List
from std.hash import Hashable, Hasher

from mo_v4.base.hash import FNV1A_64_OFFSET_BASIS, fnv1a_64_u32


comptime INVALID_RAW_ID: UInt32 = UInt32.max


@fieldwise_init
struct FileId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a source or virtual file."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct SymId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for an interned symbol string."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct DeclId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for an interned declaration key."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct TypeId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a canonicalized type."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct TraitId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a trait declaration."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct OriginId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for an origin expression."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct NodeId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a syntax or IR node."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct DiagId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a diagnostic record."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct ModuleId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a module in the package graph."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct ScopeId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a lexical scope."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct BodyId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for a function/item body."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct ExprId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` identifier for an expression node."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


struct DeclKey(Copyable, Equatable, Hashable, Movable, Writable):
    """Stable declaration identity independent of source byte offsets.

    Identified by `(file, path, disambiguator)` so edits that shift line numbers
    or alter function bodies preserve declaration identity across queries.
    """

    var file: FileId
    var path: List[SymId]
    var disambiguator: UInt32

    def __init__(
        out self,
        file: FileId,
        path: List[SymId],
        disambiguator: UInt32 = UInt32(0),
    ):
        self.file = file
        self.path = path.copy()
        self.disambiguator = disambiguator

    def stable_hash64(self) -> UInt64:
        """Compute a deterministic 64-bit hash suitable for shard routing."""
        var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, self.file.raw)
        h = fnv1a_64_u32(h, UInt32(len(self.path)))
        for i in range(len(self.path)):
            h = fnv1a_64_u32(h, self.path[i].raw)
        return fnv1a_64_u32(h, self.disambiguator)

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.file != rhs.file
            or self.disambiguator != rhs.disambiguator
            or len(self.path) != len(rhs.path)
        ):
            return False
        for i in range(len(self.path)):
            if self.path[i] != rhs.path[i]:
                return False
        return True

    def __hash__[H: Hasher](self, mut hasher: H):
        self.file.raw.__hash__(hasher)
        UInt64(len(self.path)).__hash__(hasher)
        for i in range(len(self.path)):
            self.path[i].raw.__hash__(hasher)
        self.disambiguator.__hash__(hasher)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("DeclKey(file=", self.file.raw, ", path=[")
        for i in range(len(self.path)):
            if i > 0:
                writer.write(",")
            writer.write(self.path[i].raw)
        writer.write("], disamb=", self.disambiguator, ")")
