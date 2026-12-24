"""Query-local bump allocator freed wholesale on deinit (`BumpArena`)."""

from std.collections import List
from std.memory import Allocation, Layout, MutPointer, alloc, dealloc


comptime DEFAULT_ARENA_CHUNK_SIZE: Int = 65536


@fieldwise_init
struct _ArenaChunk(TrivialRegisterPassable):
    var ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var capacity: Int
    var used: Int


struct BumpArena(Deinitable, not Movable):
    """Append-only bump allocator for query-local bytes and POD values.

    All backing slabs are freed wholesale when the arena is dropped in
    `__deinit__`. Individual allocations are never freed and element destructors
    are NOT invoked.
    """

    var _chunks: List[_ArenaChunk]
    var _chunk_size: Int
    var _bytes_used: Int
    var _bytes_allocated: Int

    def __init__(out self, chunk_size: Int = DEFAULT_ARENA_CHUNK_SIZE):
        var cs = chunk_size if chunk_size >= 64 else 64
        self._chunks = List[_ArenaChunk]()
        self._chunk_size = cs
        self._bytes_used = 0
        self._bytes_allocated = 0

    def __deinit__(deinit self):
        for i in range(len(self._chunks)):
            var chunk = self._chunks[i]
            dealloc(
                Allocation(
                    unsafe_owned_ptr=chunk.ptr,
                    layout=Layout[UInt8](length=chunk.capacity),
                )
            )

    def _grow(mut self, min_bytes: Int):
        var cap = self._chunk_size
        if min_bytes > cap:
            cap = min_bytes
        var ptr = alloc(Layout[UInt8](length=cap)).unsafe_leak()
        self._chunks.append(_ArenaChunk(ptr, cap, 0))
        self._bytes_allocated += cap

    @staticmethod
    def _align_pad(base_addr: Int, offset: Int, align: Int) -> Int:
        var a = align if align > 1 else 1
        var rem = (base_addr + offset) & (a - 1)
        if rem == 0:
            return 0
        return a - rem

    def alloc_bytes(
        mut self, size: Int, align: Int = 8
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        """Allocate `size` uninitialized bytes aligned to power-of-two `align`.

        Returned pointers remain valid until `reset()` or arena destruction.
        """
        var n = size if size > 0 else 1
        var a = align if align > 1 else 1
        var n_chunks = len(self._chunks)
        if n_chunks > 0:
            var idx = n_chunks - 1
            var chunk = self._chunks[idx]
            var pad = Self._align_pad(Int(chunk.ptr), chunk.used, a)
            if chunk.used + pad + n <= chunk.capacity:
                var start = chunk.used + pad
                self._chunks[idx].used = start + n
                self._bytes_used += pad + n
                return chunk.ptr.unsafe_offset(start)

        # Allocate enough slack to satisfy alignment regardless of base pointer.
        self._grow(n + a - 1)
        var last = len(self._chunks) - 1
        var new_chunk = self._chunks[last]
        var pad = Self._align_pad(Int(new_chunk.ptr), 0, a)
        self._chunks[last].used = pad + n
        self._bytes_used += pad + n
        return new_chunk.ptr.unsafe_offset(pad)

    def alloc_bytes_zeroed(
        mut self, size: Int, align: Int = 8
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        """Allocate `size` zero-initialized bytes aligned to `align`."""
        var ptr = self.alloc_bytes(size, align)
        var n = size if size > 0 else 1
        for i in range(n):
            ptr[unsafe_offset=i] = UInt8(0)
        return ptr

    def copy_bytes(
        mut self, bytes: Span[UInt8, _], align: Int = 1
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        """Copy `bytes` into arena memory and return the stable base pointer."""
        var n = len(bytes)
        var dst = self.alloc_bytes(n, align)
        for i in range(n):
            dst[unsafe_offset=i] = bytes[i]
        return dst

    def alloc_str(
        mut self, text: StringSpan[_]
    ) -> StringSpan[ImmUnsafeUntrackedOrigin]:
        """Copy a UTF-8 string into the arena; valid until `reset()` or deinit."""
        var bytes = text.as_bytes()
        var n = len(bytes)
        var dst = self.copy_bytes(bytes, align=1)
        var imm_ptr = dst.as_imm().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        return StringSpan(
            unsafe_from_utf8=ImmSpan[UInt8, ImmUnsafeUntrackedOrigin](
                unsafe_ptr=imm_ptr, length=n
            )
        )

    def reset(mut self):
        """Release all extra chunks and rewind the first chunk for reuse."""
        var n_chunks = len(self._chunks)
        if n_chunks == 0:
            return
        for i in range(1, n_chunks):
            var chunk = self._chunks[i]
            dealloc(
                Allocation(
                    unsafe_owned_ptr=chunk.ptr,
                    layout=Layout[UInt8](length=chunk.capacity),
                )
            )
        var first = self._chunks[0]
        self._chunks.clear()
        self._chunks.append(_ArenaChunk(first.ptr, first.capacity, 0))
        self._bytes_used = 0
        self._bytes_allocated = first.capacity

    @always_inline
    def bytes_used(self) -> Int:
        return self._bytes_used

    @always_inline
    def bytes_allocated(self) -> Int:
        return self._bytes_allocated

    @always_inline
    def chunk_count(self) -> Int:
        return len(self._chunks)
