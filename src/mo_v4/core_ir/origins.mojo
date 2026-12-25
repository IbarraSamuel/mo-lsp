"""Two-tier origin representation (`TIER_BASE` + query-local `TIER_BODY_LOCAL`).

Eliminates global table cloning by keeping base/stdlib origins in a read-only
backing slice or `FrozenArc` while each query allocates body-local origins in a
fresh mutable arena. Every `OriginRef` packs `(tier: 1 bit, index: 31 bits)`.
"""

from std.collections import Dict, List, Optional
from std.hash import Hashable, Hasher
from std.memory import ImmPointer
from std.os import abort

from mo_v4.base.hash import FNV1A_64_OFFSET_BASIS, fnv1a_64_u32
from mo_v4.base.ids import INVALID_RAW_ID, OriginId
from mo_v4.base.sync import FrozenArc


comptime ORIGIN_TIER_SHIFT: UInt32 = UInt32(31)
comptime ORIGIN_TIER_MASK: UInt32 = UInt32(0x8000_0000)
comptime ORIGIN_INDEX_MASK: UInt32 = UInt32(0x7FFF_FFFF)
comptime ORIGIN_MAX_INDEX: UInt32 = UInt32(0x7FFF_FFFE)
# Marks `OriginKind.INTERIOR` records representing regular struct field projections
# (`s.a`, `o.x.q`) rather than dynamic container interiors (`xs["element"]`,
# `_get_owned_interior[...]`), keeping field projections active for exclusivity
# without causing false `E_INTERIOR_INVALIDATED` errors on field writes.
comptime ORIGIN_FLAG_FIELD_PROJECTION: UInt16 = UInt16(1)


@fieldwise_init
struct OriginTier(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Backing arena tier encoded in bit 31 of `OriginRef`."""

    var code: UInt8

    comptime TIER_BASE = Self(0)
    comptime TIER_BODY_LOCAL = Self(1)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "base"
        return "body_local"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct OriginRef(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Bit-tagged 32-bit origin handle: bit 31 = tier, bits 0..30 = index."""

    var raw: UInt32

    comptime INVALID = Self(INVALID_RAW_ID)

    @staticmethod
    @always_inline
    def make(tier: OriginTier, index: UInt32) -> Self:
        if index > ORIGIN_MAX_INDEX:
            abort("OriginRef index exceeded 31-bit limit")
        var tag = UInt32(tier.code & UInt8(1)) << ORIGIN_TIER_SHIFT
        return Self(tag | index)

    @staticmethod
    @always_inline
    def from_base(index: UInt32) -> Self:
        return Self.make(OriginTier.TIER_BASE, index)

    @staticmethod
    @always_inline
    def from_local(index: UInt32) -> Self:
        return Self.make(OriginTier.TIER_BODY_LOCAL, index)

    @staticmethod
    @always_inline
    def from_origin_id(id: OriginId) -> Self:
        return Self(id.raw)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID

    @always_inline
    def tier(self) -> OriginTier:
        if (self.raw & ORIGIN_TIER_MASK) != UInt32(0):
            return OriginTier.TIER_BODY_LOCAL
        return OriginTier.TIER_BASE

    @always_inline
    def index(self) -> UInt32:
        return self.raw & ORIGIN_INDEX_MASK

    @always_inline
    def is_base(self) -> Bool:
        return self.is_valid() and (self.raw & ORIGIN_TIER_MASK) == UInt32(0)

    @always_inline
    def is_local(self) -> Bool:
        return self.is_valid() and (self.raw & ORIGIN_TIER_MASK) != UInt32(0)

    @always_inline
    def to_origin_id(self) -> OriginId:
        return OriginId(self.raw)

    def write_to(self, mut writer: Some[Writer]):
        if not self.is_valid():
            writer.write("OriginRef(INVALID)")
            return
        var prefix = "B" if self.is_base() else "L"
        writer.write("OriginRef(", prefix, self.index(), ")")


@fieldwise_init
struct OriginMutability(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Mutability qualifier carried by an `OriginRecord`."""

    var code: UInt8

    comptime IMM = Self(0)
    comptime MUT = Self(1)

    @always_inline
    def is_mut(self) -> Bool:
        return self.code == 1

    def as_str(self) -> StaticString:
        if self.code == 1:
            return "mut"
        return "imm"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct OriginKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical origin expression kind shared by `.mojoc` and `.mojo` IR."""

    var code: UInt8

    comptime EMPTY = Self(0)
    comptime STATIC = Self(1)
    comptime EXTERNAL = Self(2)
    comptime UNTRACKED = Self(3)
    comptime ANY = Self(4)
    comptime PARAM = Self(5)
    comptime BINDING = Self(6)
    comptime INTERIOR = Self(7)
    comptime UNION = Self(8)
    comptime ORIGIN_ELEMENT = Self(9)
    comptime WITNESS_ORIGIN = Self(10)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "empty"
        if self.code == 1:
            return "static"
        if self.code == 2:
            return "external"
        if self.code == 3:
            return "untracked"
        if self.code == 4:
            return "any"
        if self.code == 5:
            return "param"
        if self.code == 6:
            return "binding"
        if self.code == 7:
            return "interior"
        if self.code == 8:
            return "union"
        if self.code == 9:
            return "origin_element"
        if self.code == 10:
            return "witness_origin"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct OriginRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """Fixed 32-byte POD origin node (1:1 with `FlatOriginRecord`)."""

    var kind: OriginKind  # @0
    var mutability: OriginMutability  # @1
    var flags: UInt16  # @2
    var decl_id: UInt32  # @4
    var sym_id: UInt32  # @8
    var parent: OriginRef  # @12
    var member_start: UInt32  # @16 (UNION slice start or param/binding slot)
    var member_count: UInt32  # @20 (UNION slice count or field index)
    var depth: UInt32  # @24 (De Bruijn depth for PARAM / lexical depth)
    var reserved: UInt32  # @28

    def __init__(out self):
        self.kind = OriginKind.EMPTY
        self.mutability = OriginMutability.IMM
        self.flags = UInt16(0)
        self.decl_id = INVALID_RAW_ID
        self.sym_id = INVALID_RAW_ID
        self.parent = OriginRef.INVALID
        self.member_start = UInt32(0)
        self.member_count = UInt32(0)
        self.depth = UInt32(0)
        self.reserved = UInt32(0)

    @staticmethod
    def empty(mutability: OriginMutability = OriginMutability.IMM) -> Self:
        return Self(
            OriginKind.EMPTY,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            OriginRef.INVALID,
            UInt32(0),
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def static_origin(
        mutability: OriginMutability = OriginMutability.IMM,
    ) -> Self:
        return Self(
            OriginKind.STATIC,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            OriginRef.INVALID,
            UInt32(0),
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def external(mutability: OriginMutability = OriginMutability.IMM) -> Self:
        return Self(
            OriginKind.EXTERNAL,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            OriginRef.INVALID,
            UInt32(0),
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def untracked(mutability: OriginMutability = OriginMutability.MUT) -> Self:
        return Self(
            OriginKind.UNTRACKED,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            OriginRef.INVALID,
            UInt32(0),
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def any_origin(mutability: OriginMutability = OriginMutability.MUT) -> Self:
        return Self(
            OriginKind.ANY,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            OriginRef.INVALID,
            UInt32(0),
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def param(
        mutability: OriginMutability,
        decl_id: UInt32,
        sym_id: UInt32,
        index: UInt32,
        depth: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            OriginKind.PARAM,
            mutability,
            UInt16(0),
            decl_id,
            sym_id,
            OriginRef.INVALID,
            index,
            UInt32(0),
            depth,
            UInt32(0),
        )

    @staticmethod
    def binding(
        mutability: OriginMutability,
        sym_id: UInt32,
        slot: UInt32,
        depth: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            OriginKind.BINDING,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            sym_id,
            OriginRef.INVALID,
            slot,
            UInt32(0),
            depth,
            UInt32(0),
        )

    @staticmethod
    def interior(
        mutability: OriginMutability,
        parent: OriginRef,
        field_sym: UInt32,
        field_index: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            OriginKind.INTERIOR,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            field_sym,
            parent,
            UInt32(0),
            field_index,
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def union_origin(
        mutability: OriginMutability,
        member_start: UInt32,
        member_count: UInt32,
    ) -> Self:
        return Self(
            OriginKind.UNION,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            OriginRef.INVALID,
            member_start,
            member_count,
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def origin_element(
        mutability: OriginMutability,
        parent: OriginRef,
        elem_index: UInt32,
    ) -> Self:
        return Self(
            OriginKind.ORIGIN_ELEMENT,
            mutability,
            UInt16(0),
            INVALID_RAW_ID,
            INVALID_RAW_ID,
            parent,
            elem_index,
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    @staticmethod
    def witness_origin(
        mutability: OriginMutability,
        decl_id: UInt32,
        parent: OriginRef,
        witness_index: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            OriginKind.WITNESS_ORIGIN,
            mutability,
            UInt16(0),
            decl_id,
            INVALID_RAW_ID,
            parent,
            witness_index,
            UInt32(0),
            UInt32(0),
            UInt32(0),
        )

    def hash64(self, members: Span[OriginRef, _]) -> UInt64:
        var h = fnv1a_64_u32(
            FNV1A_64_OFFSET_BASIS,
            UInt32(self.kind.code)
            | (UInt32(self.mutability.code) << UInt32(8))
            | (UInt32(self.flags) << UInt32(16)),
        )
        h = fnv1a_64_u32(h, self.decl_id)
        h = fnv1a_64_u32(h, self.sym_id)
        h = fnv1a_64_u32(h, self.parent.raw)
        if self.kind == OriginKind.UNION:
            h = fnv1a_64_u32(h, UInt32(len(members)))
            for i in range(len(members)):
                h = fnv1a_64_u32(h, members[i].raw)
        else:
            h = fnv1a_64_u32(h, self.member_start)
            h = fnv1a_64_u32(h, self.member_count)
        h = fnv1a_64_u32(h, self.depth)
        return h


struct _BaseOriginData(Copyable, Movable):
    var records: List[OriginRecord]
    var members: List[OriginRef]

    def __init__(
        out self,
        var records: List[OriginRecord],
        var members: List[OriginRef],
    ):
        self.records = records^
        self.members = members^


def _sort_and_dedup_refs(mut items: List[OriginRef]):
    var n = len(items)
    if n <= 1:
        return
    # Insertion sort is fast for small union sets; switch to shell gaps for larger.
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var key = items[i]
            var j = i
            while j >= gap and items[j - gap].raw > key.raw:
                items[j] = items[j - gap]
                j -= gap
            items[j] = key
        gap //= 2
    var write = 0
    for read in range(n):
        if write == 0 or items[read].raw != items[write - 1].raw:
            items[write] = items[read]
            write += 1
    while len(items) > write:
        _ = items.pop()


struct OriginTable(Copyable, Movable):
    """Two-tier origin table: read-only base view + query-local mutable arena.

    Base origins are either:
    - owned transiently during base construction, then frozen into a
      `FrozenArc[_BaseOriginData]` shared O(1) across queries with zero cloning;
    - or borrowed directly from a memory-mapped base image (`from_base_views`)
      whose lifetime must outlive the `OriginTable` and all forked locals.

    `fork_local()` returns a new `OriginTable` sharing the read-only base with
    an empty body-local arena.
    """

    var _base_records: List[OriginRecord]
    var _base_members: List[OriginRef]
    var _base_dedup: Dict[UInt64, List[OriginRef]]
    var _frozen_base: Optional[FrozenArc[_BaseOriginData]]
    var _base_rec_ptr: Optional[
        ImmPointer[OriginRecord, ImmUnsafeUntrackedOrigin]
    ]
    var _base_rec_len: Int
    var _base_mem_ptr: Optional[ImmPointer[OriginRef, ImmUnsafeUntrackedOrigin]]
    var _base_mem_len: Int
    var _base_frozen: Bool

    var _local_records: List[OriginRecord]
    var _local_members: List[OriginRef]
    var _local_dedup: Dict[UInt64, List[OriginRef]]

    def __init__(out self):
        self._base_records = List[OriginRecord]()
        self._base_members = List[OriginRef]()
        self._base_dedup = Dict[UInt64, List[OriginRef]]()
        self._frozen_base = None
        self._base_rec_ptr = None
        self._base_rec_len = 0
        self._base_mem_ptr = None
        self._base_mem_len = 0
        self._base_frozen = False
        self._local_records = List[OriginRecord]()
        self._local_members = List[OriginRef]()
        self._local_dedup = Dict[UInt64, List[OriginRef]]()

    @staticmethod
    def from_base_views(
        rec_ptr: ImmPointer[OriginRecord, ImmUnsafeUntrackedOrigin],
        rec_count: Int,
        mem_ptr: ImmPointer[OriginRef, ImmUnsafeUntrackedOrigin],
        mem_count: Int,
    ) -> Self:
        """Create a table reading `TIER_BASE` directly from zero-copy pointers.

        Safety contract: `rec_ptr` and `mem_ptr` must remain valid for the
        lifetime of this `OriginTable` and any tables returned by `fork_local()`.
        """
        var tbl = Self()
        tbl._base_rec_ptr = Optional(rec_ptr)
        tbl._base_rec_len = rec_count
        tbl._base_mem_ptr = Optional(mem_ptr)
        tbl._base_mem_len = mem_count
        tbl._base_frozen = True
        return tbl^

    @staticmethod
    def from_frozen_base(base: FrozenArc[_BaseOriginData]) -> Self:
        var tbl = Self()
        tbl._frozen_base = Optional(base)
        tbl._base_frozen = True
        return tbl^

    @always_inline
    def is_base_frozen(self) -> Bool:
        return self._base_frozen

    def base_len(self) -> Int:
        if self._base_rec_ptr:
            return self._base_rec_len
        if case .some(ref fb) = self._frozen_base:
            return len(fb.get().records)
        return len(self._base_records)

    def base_member_len(self) -> Int:
        if self._base_mem_ptr:
            return self._base_mem_len
        if case .some(ref fb) = self._frozen_base:
            return len(fb.get().members)
        return len(self._base_members)

    @always_inline
    def local_len(self) -> Int:
        return len(self._local_records)

    @always_inline
    def local_member_len(self) -> Int:
        return len(self._local_members)

    def freeze_base(mut self):
        """Freeze owned base records into a `FrozenArc` for O(1) zero-clone sharing."""
        if self._base_frozen:
            return
        var recs = self._base_records^
        var mems = self._base_members^
        self._base_records = List[OriginRecord]()
        self._base_members = List[OriginRef]()
        self._base_dedup = Dict[UInt64, List[OriginRef]]()
        self._frozen_base = Optional(
            FrozenArc(_BaseOriginData(recs^, mems^))
        )
        self._base_frozen = True

    def fork_local(self) -> Self:
        """Create a query-local table sharing `TIER_BASE` with zero cloning."""
        if not self._base_frozen and not self._base_rec_ptr:
            abort("OriginTable.fork_local() requires a frozen or viewed base")
        var out = Self()
        out._frozen_base = self._frozen_base
        out._base_rec_ptr = self._base_rec_ptr
        out._base_rec_len = self._base_rec_len
        out._base_mem_ptr = self._base_mem_ptr
        out._base_mem_len = self._base_mem_len
        out._base_frozen = True
        return out^

    def reset_local(mut self):
        """Clear the body-local arena without touching `TIER_BASE`."""
        self._local_records.clear()
        self._local_members.clear()
        self._local_dedup.clear()

    def _get_base_record(self, idx: Int) -> Optional[OriginRecord]:
        if idx < 0:
            return None
        if case .some(ptr) = self._base_rec_ptr:
            if idx >= self._base_rec_len:
                return None
            return Optional(ptr[unsafe_offset=idx])
        if case .some(ref fb) = self._frozen_base:
            ref recs = fb.get().records
            if idx >= len(recs):
                return None
            return Optional(recs[idx])
        if idx >= len(self._base_records):
            return None
        return Optional(self._base_records[idx])

    def _get_base_member_raw(self, idx: Int) -> OriginRef:
        if idx < 0:
            return OriginRef.INVALID
        if case .some(ptr) = self._base_mem_ptr:
            if idx >= self._base_mem_len:
                return OriginRef.INVALID
            return ptr[unsafe_offset=idx]
        if case .some(ref fb) = self._frozen_base:
            ref mems = fb.get().members
            if idx >= len(mems):
                return OriginRef.INVALID
            return mems[idx]
        if idx >= len(self._base_members):
            return OriginRef.INVALID
        return self._base_members[idx]

    def get(self, ref_id: OriginRef) -> Optional[OriginRecord]:
        if not ref_id.is_valid():
            return None
        var idx = Int(ref_id.index())
        if ref_id.is_base():
            return self._get_base_record(idx)
        if idx >= len(self._local_records):
            return None
        return Optional(self._local_records[idx])

    def get_member(self, ref_id: OriginRef, idx: Int) -> OriginRef:
        if idx < 0:
            return OriginRef.INVALID
        if case .some(rec) = self.get(ref_id):
            if rec.kind != OriginKind.UNION or UInt32(idx) >= rec.member_count:
                return OriginRef.INVALID
            var slot = Int(rec.member_start) + idx
            if ref_id.is_base():
                return self._get_base_member_raw(slot)
            if slot >= len(self._local_members):
                return OriginRef.INVALID
            return self._local_members[slot]
        return OriginRef.INVALID

    def get_members(self, ref_id: OriginRef) -> List[OriginRef]:
        var out = List[OriginRef]()
        if case .some(rec) = self.get(ref_id):
            if rec.kind != OriginKind.UNION:
                return out^
            var count = Int(rec.member_count)
            var start = Int(rec.member_start)
            for i in range(count):
                if ref_id.is_base():
                    out.append(self._get_base_member_raw(start + i))
                else:
                    if start + i < len(self._local_members):
                        out.append(self._local_members[start + i])
        return out^

    def _record_eq(
        self, a: OriginRecord, b: OriginRecord, b_members: Span[OriginRef, _], tier: OriginTier
    ) -> Bool:
        if (
            a.kind != b.kind
            or a.mutability != b.mutability
            or a.flags != b.flags
            or a.decl_id != b.decl_id
            or a.sym_id != b.sym_id
            or a.parent != b.parent
            or a.depth != b.depth
            or a.reserved != b.reserved
        ):
            return False
        if a.kind == OriginKind.UNION:
            var n = len(b_members)
            if Int(a.member_count) != n:
                return False
            var start = Int(a.member_start)
            for i in range(n):
                var existing = (
                    self._get_base_member_raw(start + i)
                    if tier == OriginTier.TIER_BASE
                    else self._local_members[start + i]
                )
                if existing != b_members[i]:
                    return False
            return True
        return (
            a.member_start == b.member_start
            and a.member_count == b.member_count
        )

    def intern_base(mut self, rec: OriginRecord) -> OriginRef:
        """Intern a non-union origin into mutable `TIER_BASE` before freezing."""
        if self._base_frozen:
            abort("OriginTable.intern_base() called after base was frozen")
        if rec.kind == OriginKind.UNION:
            abort("use intern_base_union() for OriginKind.UNION")
        if rec.parent.is_local():
            abort("TIER_BASE origin must not reference TIER_BODY_LOCAL")
        var empty = List[OriginRef]()
        var h = rec.hash64(empty)
        if case .some(ref bucket) = self._base_dedup.find(h):
            for i in range(len(bucket)):
                var cand = bucket[i]
                if self._record_eq(
                    self._base_records[Int(cand.index())],
                    rec,
                    empty,
                    OriginTier.TIER_BASE,
                ):
                    return cand
        var idx = len(self._base_records)
        if idx > Int(ORIGIN_MAX_INDEX):
            abort("OriginTable base tier exhausted")
        var ref_id = OriginRef.from_base(UInt32(idx))
        self._base_records.append(rec)
        if case .some(ref bucket) = self._base_dedup.find(h):
            var copy_b = bucket.copy()
            copy_b.append(ref_id)
            self._base_dedup[h] = copy_b^
        else:
            var new_b = List[OriginRef]()
            new_b.append(ref_id)
            self._base_dedup[h] = new_b^
        return ref_id

    def intern_base_union(
        mut self, mutability: OriginMutability, members: Span[OriginRef, _]
    ) -> OriginRef:
        """Flatten, sort, deduplicate, and intern a union into `TIER_BASE`."""
        if self._base_frozen:
            abort("OriginTable.intern_base_union() called after base was frozen")
        var flat = List[OriginRef]()
        var stack = List[OriginRef]()
        for i in range(len(members)):
            stack.append(members[i])
        while len(stack) > 0:
            var cur = stack.pop()
            if not cur.is_valid():
                continue
            if cur.is_local():
                abort("TIER_BASE union must not contain TIER_BODY_LOCAL member")
            if case .some(rec) = self.get(cur):
                if rec.kind == OriginKind.EMPTY:
                    continue
                if rec.kind == OriginKind.UNION:
                    var start = Int(rec.member_start)
                    for j in range(Int(rec.member_count)):
                        stack.append(self._get_base_member_raw(start + j))
                    continue
            flat.append(cur)
        _sort_and_dedup_refs(flat)
        if len(flat) == 0:
            return self.intern_base(OriginRecord.empty(mutability))
        if len(flat) == 1:
            if case .some(only_rec) = self.get(flat[0]):
                if only_rec.mutability == mutability:
                    return flat[0]
        var probe = OriginRecord.union_origin(
            mutability, UInt32(0), UInt32(len(flat))
        )
        var h = probe.hash64(flat)
        if case .some(ref bucket) = self._base_dedup.find(h):
            for i in range(len(bucket)):
                var cand = bucket[i]
                if self._record_eq(
                    self._base_records[Int(cand.index())],
                    probe,
                    flat,
                    OriginTier.TIER_BASE,
                ):
                    return cand
        var start = UInt32(len(self._base_members))
        for i in range(len(flat)):
            self._base_members.append(flat[i])
        var rec = OriginRecord.union_origin(
            mutability, start, UInt32(len(flat))
        )
        var idx = len(self._base_records)
        if idx > Int(ORIGIN_MAX_INDEX):
            abort("OriginTable base tier exhausted")
        var ref_id = OriginRef.from_base(UInt32(idx))
        self._base_records.append(rec)
        if case .some(ref bucket) = self._base_dedup.find(h):
            var copy_b = bucket.copy()
            copy_b.append(ref_id)
            self._base_dedup[h] = copy_b^
        else:
            var new_b = List[OriginRef]()
            new_b.append(ref_id)
            self._base_dedup[h] = new_b^
        return ref_id

    def intern_local(mut self, rec: OriginRecord) -> OriginRef:
        """Intern a non-union origin into the query-local `TIER_BODY_LOCAL` arena."""
        if rec.kind == OriginKind.UNION:
            abort("use intern_local_union() for OriginKind.UNION")
        var empty = List[OriginRef]()
        var h = rec.hash64(empty)
        if case .some(ref bucket) = self._local_dedup.find(h):
            for i in range(len(bucket)):
                var cand = bucket[i]
                if self._record_eq(
                    self._local_records[Int(cand.index())],
                    rec,
                    empty,
                    OriginTier.TIER_BODY_LOCAL,
                ):
                    return cand
        var idx = len(self._local_records)
        if idx > Int(ORIGIN_MAX_INDEX):
            abort("OriginTable body-local tier exhausted")
        var ref_id = OriginRef.from_local(UInt32(idx))
        self._local_records.append(rec)
        if case .some(ref bucket) = self._local_dedup.find(h):
            var copy_b = bucket.copy()
            copy_b.append(ref_id)
            self._local_dedup[h] = copy_b^
        else:
            var new_b = List[OriginRef]()
            new_b.append(ref_id)
            self._local_dedup[h] = new_b^
        return ref_id

    def intern_local_union(
        mut self, mutability: OriginMutability, members: Span[OriginRef, _]
    ) -> OriginRef:
        """Flatten, sort, deduplicate, and intern a union into `TIER_BODY_LOCAL`."""
        var flat = List[OriginRef]()
        var stack = List[OriginRef]()
        for i in range(len(members)):
            stack.append(members[i])
        while len(stack) > 0:
            var cur = stack.pop()
            if not cur.is_valid():
                continue
            if case .some(rec) = self.get(cur):
                if rec.kind == OriginKind.EMPTY:
                    continue
                if rec.kind == OriginKind.UNION:
                    var start = Int(rec.member_start)
                    for j in range(Int(rec.member_count)):
                        var mem = (
                            self._get_base_member_raw(start + j)
                            if cur.is_base()
                            else self._local_members[start + j]
                        )
                        stack.append(mem)
                    continue
            flat.append(cur)
        _sort_and_dedup_refs(flat)
        if len(flat) == 0:
            return self.intern_local(OriginRecord.empty(mutability))
        if len(flat) == 1:
            if case .some(only_rec) = self.get(flat[0]):
                if only_rec.mutability == mutability:
                    return flat[0]
        var probe = OriginRecord.union_origin(
            mutability, UInt32(0), UInt32(len(flat))
        )
        var h = probe.hash64(flat)
        if case .some(ref bucket) = self._local_dedup.find(h):
            for i in range(len(bucket)):
                var cand = bucket[i]
                if self._record_eq(
                    self._local_records[Int(cand.index())],
                    probe,
                    flat,
                    OriginTier.TIER_BODY_LOCAL,
                ):
                    return cand
        var start = UInt32(len(self._local_members))
        for i in range(len(flat)):
            self._local_members.append(flat[i])
        var rec = OriginRecord.union_origin(
            mutability, start, UInt32(len(flat))
        )
        var idx = len(self._local_records)
        if idx > Int(ORIGIN_MAX_INDEX):
            abort("OriginTable body-local tier exhausted")
        var ref_id = OriginRef.from_local(UInt32(idx))
        self._local_records.append(rec)
        if case .some(ref bucket) = self._local_dedup.find(h):
            var copy_b = bucket.copy()
            copy_b.append(ref_id)
            self._local_dedup[h] = copy_b^
        else:
            var new_b = List[OriginRef]()
            new_b.append(ref_id)
            self._local_dedup[h] = new_b^
        return ref_id

    def is_mutable(self, ref_id: OriginRef) -> Bool:
        if case .some(rec) = self.get(ref_id):
            return rec.mutability.is_mut()
        return False

    def snapshot_base_records(self) -> List[OriginRecord]:
        """Return a copy of all `TIER_BASE` records for flat-image serialization."""
        if case .some(ptr) = self._base_rec_ptr:
            var out = List[OriginRecord](capacity=self._base_rec_len)
            for i in range(self._base_rec_len):
                out.append(ptr[unsafe_offset=i])
            return out^
        if case .some(ref fb) = self._frozen_base:
            return fb.get().records.copy()
        return self._base_records.copy()

    def snapshot_base_members(self) -> List[OriginRef]:
        """Return a copy of all `TIER_BASE` union members for serialization."""
        if case .some(ptr) = self._base_mem_ptr:
            var out = List[OriginRef](capacity=self._base_mem_len)
            for i in range(self._base_mem_len):
                out.append(ptr[unsafe_offset=i])
            return out^
        if case .some(ref fb) = self._frozen_base:
            return fb.get().members.copy()
        return self._base_members.copy()

    def base_record_at(self, idx: Int) -> OriginRecord:
        if case .some(rec) = self._get_base_record(idx):
            return rec
        return OriginRecord.empty()

    def base_member_at(self, idx: Int) -> OriginRef:
        return self._get_base_member_raw(idx)
