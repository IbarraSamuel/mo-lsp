"""Single-threaded and 16-shard concurrent append-only interners for `SymId` and `DeclId`."""

from std.collections import Array, Dict, List, Optional
from std.memory import Allocation, Layout, MutPointer, alloc, dealloc
from std.os import abort

from mo_v4.base.hash import fnv1a_64
from mo_v4.base.ids import DeclId, DeclKey, SymId
from perno.spi import SpinLock, Sync


comptime INTERNER_SHARDS: Int = 16
comptime INTERNER_SHARD_MASK: UInt64 = UInt64(INTERNER_SHARDS - 1)
comptime INTERNER_LOCAL_MASK: UInt32 = UInt32(0x00FF_FFFF)
comptime INTERNER_LOCAL_LIMIT: Int = 0x00FF_FFFF


struct StringInterner(Copyable, Movable, Sized):
    """Single-threaded append-only string interner producing monotonic `SymId`s."""

    var _by_text: Dict[String, SymId]
    var _by_id: List[String]

    def __init__(out self):
        self._by_text = Dict[String, SymId]()
        self._by_id = List[String]()

    def intern(mut self, text: StringSpan[_]) -> SymId:
        var key = String(text)
        if case .some(existing) = self._by_text.find(key):
            return existing
        var idx = len(self._by_id)
        if idx >= Int(UInt32.max):
            abort("StringInterner exhausted UInt32 SymId space")
        var id = SymId(UInt32(idx))
        self._by_id.append(key)
        self._by_text[key] = id
        return id

    def lookup(self, text: StringSpan[_]) -> Optional[SymId]:
        var key = String(text)
        return self._by_text.find(key)

    def resolve_opt(self, id: SymId) -> Optional[String]:
        if not id.is_valid():
            return None
        var idx = Int(id.raw)
        if idx < 0 or idx >= len(self._by_id):
            return None
        return Optional(self._by_id[idx])

    def resolve(self, id: SymId) -> String:
        if case .some(s) = self.resolve_opt(id):
            return s
        return String("")

    @always_inline
    def __len__(self) -> Int:
        return len(self._by_id)


@align(64)
struct _SymInternShard(Defaultable, Deinitable, not Movable):
    """Cache-line-aligned append-only `SymId` shard guarded by `SpinLock`."""

    var lock: SpinLock
    var by_text: Dict[String, SymId]
    var by_id: List[String]
    var shard_id: UInt32

    def __init__(out self):
        self.lock = SpinLock()
        self.by_text = Dict[String, SymId]()
        self.by_id = List[String]()
        self.shard_id = UInt32(0)

    def __init__(out self, shard_id: UInt32):
        self.lock = SpinLock()
        self.by_text = Dict[String, SymId]()
        self.by_id = List[String]()
        self.shard_id = shard_id


struct ShardedSymInterner(Deinitable, not Movable, Sync):
    """16-shard append-only concurrent symbol interner (`(shard << 24) | local_id`).

    IDs are permanently assigned and never reused. `resolve` returns an owned
    `String` copied under the shard lock so concurrent `intern` calls that grow
    `by_id` can never dangle caller references.
    """

    var _shards: Array[
        Optional[MutPointer[_SymInternShard, MutUnsafeUntrackedOrigin]],
        INTERNER_SHARDS,
    ]

    def __init__(out self):
        self._shards = Array[
            Optional[MutPointer[_SymInternShard, MutUnsafeUntrackedOrigin]],
            INTERNER_SHARDS,
        ](fill=None)
        for i in range(INTERNER_SHARDS):
            var ptr = alloc(Layout[_SymInternShard](length=1)).unsafe_leak()
            var sid = UInt32(i)

            def _init_shard() {imm sid} -> _SymInternShard:
                return _SymInternShard(sid)

            ptr.unsafe_write(init_with=_init_shard)
            self._shards[i] = Optional(ptr)

    def __deinit__(deinit self):
        for i in range(INTERNER_SHARDS):
            if case .some(ptr) = self._shards[i]:
                ptr.unsafe_deinit_pointee()
                dealloc(
                    Allocation(
                        unsafe_owned_ptr=ptr,
                        layout=Layout[_SymInternShard](length=1),
                    )
                )

    @inline(.always)
    @staticmethod
    def _shard_for(bytes: Span[UInt8, _]) -> Int:
        return Int(fnv1a_64(bytes) & INTERNER_SHARD_MASK)

    def intern(self, text: StringSpan[_]) -> SymId:
        var sidx = Self._shard_for(text.as_bytes())
        var key = String(text)
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        if case .some(existing) = shard[].by_text.find(key):
            shard[].lock.unlock()
            return existing
        var local_idx = len(shard[].by_id)
        if local_idx >= INTERNER_LOCAL_LIMIT:
            shard[].lock.unlock()
            abort("ShardedSymInterner shard exhausted 24-bit local ID space")
        var global_id = SymId(
            (shard[].shard_id << UInt32(24)) | UInt32(local_idx)
        )
        shard[].by_id.append(key)
        shard[].by_text[key] = global_id
        shard[].lock.unlock()
        return global_id

    def lookup(self, text: StringSpan[_]) -> Optional[SymId]:
        var sidx = Self._shard_for(text.as_bytes())
        var key = String(text)
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        var found = shard[].by_text.find(key)
        shard[].lock.unlock()
        return found

    def resolve_opt(self, id: SymId) -> Optional[String]:
        if not id.is_valid():
            return None
        var sidx = Int(id.raw >> UInt32(24))
        var local_id = Int(id.raw & INTERNER_LOCAL_MASK)
        if sidx < 0 or sidx >= INTERNER_SHARDS:
            return None
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        if local_id < 0 or local_id >= len(shard[].by_id):
            shard[].lock.unlock()
            return None
        var out = shard[].by_id[local_id]
        shard[].lock.unlock()
        return Optional(out^)

    def resolve(self, id: SymId) -> String:
        if case .some(s) = self.resolve_opt(id):
            return s
        return String("")

    def total_count(self) -> Int:
        var total = 0
        for i in range(INTERNER_SHARDS):
            var shard = self._shards[i].value()
            shard[].lock.lock()
            total += len(shard[].by_id)
            shard[].lock.unlock()
        return total


@align(64)
struct _DeclInternShard(Defaultable, Deinitable, not Movable):
    """Cache-line-aligned append-only `DeclKey <-> DeclId` shard guarded by `SpinLock`."""

    var lock: SpinLock
    var by_key: Dict[DeclKey, DeclId]
    var by_id: List[DeclKey]
    var shard_id: UInt32

    def __init__(out self):
        self.lock = SpinLock()
        self.by_key = Dict[DeclKey, DeclId]()
        self.by_id = List[DeclKey]()
        self.shard_id = UInt32(0)

    def __init__(out self, shard_id: UInt32):
        self.lock = SpinLock()
        self.by_key = Dict[DeclKey, DeclId]()
        self.by_id = List[DeclKey]()
        self.shard_id = shard_id


struct ShardedDeclInterner(Deinitable, not Movable, Sync):
    """16-shard append-only concurrent declaration interner mapping `DeclKey <-> DeclId`."""

    var _shards: Array[
        Optional[MutPointer[_DeclInternShard, MutUnsafeUntrackedOrigin]],
        INTERNER_SHARDS,
    ]

    def __init__(out self):
        self._shards = Array[
            Optional[MutPointer[_DeclInternShard, MutUnsafeUntrackedOrigin]],
            INTERNER_SHARDS,
        ](fill=None)
        for i in range(INTERNER_SHARDS):
            var ptr = alloc(Layout[_DeclInternShard](length=1)).unsafe_leak()
            var sid = UInt32(i)

            def _init_shard() {imm sid} -> _DeclInternShard:
                return _DeclInternShard(sid)

            ptr.unsafe_write(init_with=_init_shard)
            self._shards[i] = Optional(ptr)

    def __deinit__(deinit self):
        for i in range(INTERNER_SHARDS):
            if case .some(ptr) = self._shards[i]:
                ptr.unsafe_deinit_pointee()
                dealloc(
                    Allocation(
                        unsafe_owned_ptr=ptr,
                        layout=Layout[_DeclInternShard](length=1),
                    )
                )

    @inline(.always)
    @staticmethod
    def _shard_for(key: DeclKey) -> Int:
        return Int(key.stable_hash64() & INTERNER_SHARD_MASK)

    def intern(self, key: DeclKey) -> DeclId:
        var sidx = Self._shard_for(key)
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        if case .some(existing) = shard[].by_key.find(key):
            shard[].lock.unlock()
            return existing
        var local_idx = len(shard[].by_id)
        if local_idx >= INTERNER_LOCAL_LIMIT:
            shard[].lock.unlock()
            abort("ShardedDeclInterner shard exhausted 24-bit local ID space")
        var global_id = DeclId(
            (shard[].shard_id << UInt32(24)) | UInt32(local_idx)
        )
        shard[].by_id.append(key.copy())
        shard[].by_key[key.copy()] = global_id
        shard[].lock.unlock()
        return global_id

    def lookup(self, key: DeclKey) -> Optional[DeclId]:
        var sidx = Self._shard_for(key)
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        var found = shard[].by_key.find(key)
        shard[].lock.unlock()
        return found

    def resolve(self, id: DeclId) -> Optional[DeclKey]:
        if not id.is_valid():
            return None
        var sidx = Int(id.raw >> UInt32(24))
        var local_id = Int(id.raw & INTERNER_LOCAL_MASK)
        if sidx < 0 or sidx >= INTERNER_SHARDS:
            return None
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        if local_id < 0 or local_id >= len(shard[].by_id):
            shard[].lock.unlock()
            return None
        var out = shard[].by_id[local_id].copy()
        shard[].lock.unlock()
        return Optional(out^)

    def total_count(self) -> Int:
        var total = 0
        for i in range(INTERNER_SHARDS):
            var shard = self._shards[i].value()
            shard[].lock.lock()
            total += len(shard[].by_id)
            shard[].lock.unlock()
        return total
