"""S0 spike: Portable POSIX mmap/munmap zero-copy base image prototype and benchmark.

Validates:
- Portable POSIX open/lseek/mmap/munmap/close via std.ffi.external_call (no fragile struct stat layout).
- 8 MiB CoreIR-like binary image format (versioned header, checksum, 64-byte aligned sections).
- Zero-copy typed Span/StringSpan views tied to the mapped owner's lifetime (origin_of(self)).
- Full round-trip verification across 131,072 records (65,536 DeclRecords + 65,536 TypeRecords).
- Negative validation tests (bad magic, bad version, truncated files, misaligned/OOB/overlap, bad checksum).
- Latency & RSS benchmarks (warm/fadvise-cold open + header validate + random reads, steady-state ns/op, checksum scan).
"""

from std.collections import Array, List
from std.ffi import c_int, c_long, c_size_t, c_ssize_t, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
)
from std.sys import CompilationTarget, align_of, argv, size_of
from std.time import perf_counter_ns


# ===-----------------------------------------------------------------------===#
# Portable POSIX constants (Linux x86_64/aarch64 & macOS arm64)
# ===-----------------------------------------------------------------------===#

comptime PROT_NONE: c_int = 0
comptime PROT_READ: c_int = 1
comptime PROT_WRITE: c_int = 2

comptime MAP_SHARED: c_int = 1
comptime MAP_PRIVATE: c_int = 2
comptime MAP_FAILED_ADDR: UInt = ~UInt(0)

comptime O_RDONLY: c_int = 0
comptime O_WRONLY: c_int = 1
comptime O_RDWR: c_int = 2
comptime O_CREAT: c_int = 0x0200 if CompilationTarget.is_macos() else 0x0040
comptime O_TRUNC: c_int = 0x0400 if CompilationTarget.is_macos() else 0x0200
comptime O_CLOEXEC: c_int = (
    0x01000000 if CompilationTarget.is_macos() else 0x00080000
)

comptime SEEK_SET: c_int = 0
comptime SEEK_CUR: c_int = 1
comptime SEEK_END: c_int = 2

comptime MADV_NORMAL: c_int = 0
comptime MADV_RANDOM: c_int = 1
comptime MADV_SEQUENTIAL: c_int = 2
comptime MADV_WILLNEED: c_int = 3

comptime POSIX_FADV_DONTNEED: c_int = 4

comptime _SC_PAGESIZE: c_int = 29 if CompilationTarget.is_macos() else 30
comptime RUSAGE_SELF: c_int = 0


@fieldwise_init
struct _timeval_t(Defaultable, TrivialRegisterPassable):
    var tv_sec: Int64
    var tv_usec: Int64

    def __init__(out self):
        self.tv_sec = 0
        self.tv_usec = 0


@fieldwise_init
struct _rusage_t(Defaultable, TrivialRegisterPassable):
    """POSIX `struct rusage` (144 bytes on LP64 Linux and macOS)."""

    var ru_utime: _timeval_t
    var ru_stime: _timeval_t
    var ru_maxrss: Int64
    var ru_ixrss: Int64
    var ru_idrss: Int64
    var ru_isrss: Int64
    var ru_minflt: Int64
    var ru_majflt: Int64
    var ru_nswap: Int64
    var ru_inblock: Int64
    var ru_oublock: Int64
    var ru_msgsnd: Int64
    var ru_msgrcv: Int64
    var ru_nsignals: Int64
    var ru_nvcsw: Int64
    var ru_nivcsw: Int64

    def __init__(out self):
        self.ru_utime = _timeval_t()
        self.ru_stime = _timeval_t()
        self.ru_maxrss = 0
        self.ru_ixrss = 0
        self.ru_idrss = 0
        self.ru_isrss = 0
        self.ru_minflt = 0
        self.ru_majflt = 0
        self.ru_nswap = 0
        self.ru_inblock = 0
        self.ru_oublock = 0
        self.ru_msgsnd = 0
        self.ru_msgrcv = 0
        self.ru_nsignals = 0
        self.ru_nvcsw = 0
        self.ru_nivcsw = 0


# ===-----------------------------------------------------------------------===#
# Guarded POSIX external_call bindings
# ===-----------------------------------------------------------------------===#


@inline(.always)
def posix_errno() -> Int32:
    comptime if CompilationTarget.is_macos():
        return external_call[
            "__error", MutPointer[c_int, MutUnsafeUntrackedOrigin]
        ]()[]
    elif CompilationTarget.is_linux():
        return external_call[
            "__errno_location", MutPointer[c_int, MutUnsafeUntrackedOrigin]
        ]()[]
    else:
        return 0


@inline(.always)
def posix_open(path: String, flags: c_int, mode: c_int = 0) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        # `num_fixed_args=2` is required for variadic `open` ABI on macOS arm64.
        return external_call["open", c_int, num_fixed_args=2](
            p.as_c_string_span(), flags, mode
        )
    else:
        return -1


@inline(.always)
def posix_close(fd: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["close", c_int](fd)
    else:
        return -1


@inline(.always)
def posix_lseek(fd: c_int, offset: Int64, whence: c_int) -> Int64:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["lseek", Int64](fd, offset, whence)
    else:
        return -1


@inline(.always)
def posix_read(
    fd: c_int,
    buf: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    length: Int,
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["read", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


@inline(.always)
def posix_write(
    fd: c_int,
    buf: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
    length: Int,
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["write", c_ssize_t](fd, buf, c_size_t(length))
        )
    else:
        return -1


@inline(.always)
def posix_unlink(path: String) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["unlink", c_int](p.as_c_string_span())
    else:
        return -1


@inline(.always)
def posix_mmap(
    addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    length: Int,
    prot: c_int,
    flags: c_int,
    fd: c_int,
    offset: Int64,
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw = external_call["mmap", UInt](
            addr, c_size_t(length), prot, flags, fd, offset
        )
        if raw == MAP_FAILED_ADDR or raw == 0:
            return None
        return MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(raw)
        )
    else:
        return None


@inline(.always)
def posix_munmap(
    addr: MutOpaquePointer[MutUnsafeUntrackedOrigin], length: Int
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["munmap", c_int](addr, c_size_t(length))
    else:
        return -1


@inline(.always)
def posix_madvise(
    addr: MutOpaquePointer[MutUnsafeUntrackedOrigin], length: Int, advice: c_int
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["madvise", c_int](addr, c_size_t(length), advice)
    else:
        return -1


@inline(.always)
def posix_fadvise_dontneed(fd: c_int, length: Int64 = 0) -> c_int:
    comptime if CompilationTarget.is_linux():
        return external_call["posix_fadvise", c_int](
            fd, Int64(0), length, POSIX_FADV_DONTNEED
        )
    else:
        return -1


@inline(.always)
def posix_sysconf(name: c_int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["sysconf", c_long](name))
    else:
        return 4096


@inline(.always)
def posix_getrusage(who: c_int, usage: MutPointer[_rusage_t, _]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getrusage", c_int](who, usage)
    else:
        return -1


# ===-----------------------------------------------------------------------===#
# Binary image format ("MOJOCIR\0" v1)
# ===-----------------------------------------------------------------------===#

comptime IMAGE_MAGIC: UInt64 = 0x005249434F4A4F4D  # "MOJOCIR\0" LE
comptime SCHEMA_VERSION: UInt32 = 1
comptime FLAG_LITTLE_ENDIAN: UInt32 = 1

comptime HEADER_SIZE: Int = 256
comptime SECTION_ALIGN: Int = 64
comptime SECTION_COUNT: Int = 3
comptime MAX_IMAGE_SIZE: Int64 = 256 * 1024 * 1024  # 256 MiB safety cap

comptime SECTION_DECLS: UInt32 = 1
comptime SECTION_TYPES: UInt32 = 2
comptime SECTION_STRINGS: UInt32 = 3

comptime CHECKSUM_FIELD_OFFSET: Int = 32
comptime CHECKSUM_FIELD_SIZE: Int = 8

comptime TARGET_IMAGE_SIZE: Int = 8 * 1024 * 1024  # 8,388,608 bytes (8.00 MiB)
comptime NUM_DECLS: Int = 65_536  # 2,097,152 bytes (2.00 MiB)
comptime NUM_TYPES: Int = 65_536  # 2,097,152 bytes (2.00 MiB)
comptime DECL_SEC_OFFSET: Int = HEADER_SIZE  # 256
comptime TYPE_SEC_OFFSET: Int = DECL_SEC_OFFSET + NUM_DECLS * 32  # 2,097,408
comptime STR_SEC_OFFSET: Int = TYPE_SEC_OFFSET + NUM_TYPES * 32  # 4,194,560
comptime STRING_TABLE_SIZE: Int = TARGET_IMAGE_SIZE - STR_SEC_OFFSET  # 4,194,048

comptime NO_INDEX: UInt32 = 0xFFFF_FFFF


@fieldwise_init
struct ImageHeader(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Fixed 64-byte versioned header at byte offset 0."""

    var magic: UInt64  # @0
    var schema_version: UInt32  # @8
    var flags: UInt32  # @12
    var header_size: UInt32  # @16
    var section_count: UInt32  # @20
    var total_size: UInt64  # @24
    var checksum: UInt64  # @32 (covers [0..32] + [40..total_size])
    var reserved0: UInt64  # @40
    var reserved1: UInt64  # @48
    var reserved2: UInt64  # @56

    def __init__(out self):
        self.magic = 0
        self.schema_version = 0
        self.flags = 0
        self.header_size = 0
        self.section_count = 0
        self.total_size = 0
        self.checksum = 0
        self.reserved0 = 0
        self.reserved1 = 0
        self.reserved2 = 0


@fieldwise_init
struct SectionEntry(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Fixed 32-byte section directory entry starting at byte offset 64."""

    var kind: UInt32  # @0
    var elem_size: UInt32  # @4
    var offset: UInt64  # @8  (must be 64-byte aligned)
    var byte_len: UInt64  # @16 (must equal count * elem_size)
    var count: UInt64  # @24

    def __init__(out self):
        self.kind = 0
        self.elem_size = 0
        self.offset = 0
        self.byte_len = 0
        self.count = 0


@fieldwise_init
struct DeclRecord(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Fixed 32-byte declaration record (POD, zero-copy safe)."""

    var decl_id: UInt32
    var kind: UInt32
    var name_off: UInt32
    var name_len: UInt32
    var type_id: UInt32
    var parent_id: UInt32
    var span_start: UInt32
    var span_end: UInt32

    def __init__(out self):
        self.decl_id = 0
        self.kind = 0
        self.name_off = 0
        self.name_len = 0
        self.type_id = 0
        self.parent_id = NO_INDEX
        self.span_start = 0
        self.span_end = 0


@fieldwise_init
struct TypeRecord(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Fixed 32-byte type record (POD, zero-copy safe)."""

    var type_id: UInt32
    var kind: UInt32
    var decl_id: UInt32
    var name_off: UInt32
    var name_len: UInt32
    var size_bytes: UInt32
    var flags: UInt32
    var arity: UInt32

    def __init__(out self):
        self.type_id = 0
        self.kind = 0
        self.decl_id = NO_INDEX
        self.name_off = 0
        self.name_len = 0
        self.size_bytes = 0
        self.flags = 0
        self.arity = 0


# ===-----------------------------------------------------------------------===#
# Error model
# ===-----------------------------------------------------------------------===#

comptime ERR_OK: Int32 = 0
comptime ERR_OPEN_FAILED: Int32 = 1
comptime ERR_SEEK_FAILED: Int32 = 2
comptime ERR_TOO_SMALL: Int32 = 3
comptime ERR_TOO_LARGE: Int32 = 4
comptime ERR_MMAP_FAILED: Int32 = 5
comptime ERR_BAD_MAGIC: Int32 = 6
comptime ERR_BAD_VERSION: Int32 = 7
comptime ERR_BAD_FLAGS: Int32 = 8
comptime ERR_BAD_HEADER_SIZE: Int32 = 9
comptime ERR_BAD_SECTION_COUNT: Int32 = 10
comptime ERR_SIZE_MISMATCH: Int32 = 11
comptime ERR_SECTION_UNALIGNED: Int32 = 12
comptime ERR_SECTION_OOB: Int32 = 13
comptime ERR_SECTION_STRIDE: Int32 = 14
comptime ERR_BAD_SECTION_KIND: Int32 = 15
comptime ERR_CHECKSUM_MISMATCH: Int32 = 16
comptime ERR_STRING_OOB: Int32 = 17
comptime ERR_IO_FAILED: Int32 = 18


struct ImageError(Copyable, Movable, Writable):
    var code: Int32
    var sys_errno: Int32

    def __init__(out self, code: Int32, sys_errno: Int32 = 0):
        self.code = code
        self.sys_errno = sys_errno

    def label(self) -> StaticString:
        if self.code == ERR_OK:
            return "OK"
        if self.code == ERR_OPEN_FAILED:
            return "ERR_OPEN_FAILED"
        if self.code == ERR_SEEK_FAILED:
            return "ERR_SEEK_FAILED"
        if self.code == ERR_TOO_SMALL:
            return "ERR_TOO_SMALL"
        if self.code == ERR_TOO_LARGE:
            return "ERR_TOO_LARGE"
        if self.code == ERR_MMAP_FAILED:
            return "ERR_MMAP_FAILED"
        if self.code == ERR_BAD_MAGIC:
            return "ERR_BAD_MAGIC"
        if self.code == ERR_BAD_VERSION:
            return "ERR_BAD_VERSION"
        if self.code == ERR_BAD_FLAGS:
            return "ERR_BAD_FLAGS"
        if self.code == ERR_BAD_HEADER_SIZE:
            return "ERR_BAD_HEADER_SIZE"
        if self.code == ERR_BAD_SECTION_COUNT:
            return "ERR_BAD_SECTION_COUNT"
        if self.code == ERR_SIZE_MISMATCH:
            return "ERR_SIZE_MISMATCH"
        if self.code == ERR_SECTION_UNALIGNED:
            return "ERR_SECTION_UNALIGNED"
        if self.code == ERR_SECTION_OOB:
            return "ERR_SECTION_OOB"
        if self.code == ERR_SECTION_STRIDE:
            return "ERR_SECTION_STRIDE"
        if self.code == ERR_BAD_SECTION_KIND:
            return "ERR_BAD_SECTION_KIND"
        if self.code == ERR_CHECKSUM_MISMATCH:
            return "ERR_CHECKSUM_MISMATCH"
        if self.code == ERR_STRING_OOB:
            return "ERR_STRING_OOB"
        if self.code == ERR_IO_FAILED:
            return "ERR_IO_FAILED"
        return "ERR_UNKNOWN"

    def write_to[W: Writer](self, mut writer: W):
        writer.write(self.label(), "(errno=", self.sys_errno, ")")


# ===-----------------------------------------------------------------------===#
# Fast 4-lane 64-bit checksum (XXH64-inspired stripe hash, 8-byte aligned)
# ===-----------------------------------------------------------------------===#

comptime _PRIME1: UInt64 = 0x9E3779B185EBCA87
comptime _PRIME2: UInt64 = 0xC2B2AE3D27D4EB4F
comptime _PRIME3: UInt64 = 0x165667B19E3779F9
comptime _PRIME4: UInt64 = 0x85EBCA77C2B2AE63
comptime _PRIME5: UInt64 = 0x27D4EB2F165667C5


@inline(.always)
def _rotl64(x: UInt64, r: UInt64) -> UInt64:
    return (x << r) | (x >> (64 - r))


@inline(.always)
def _hash_round(acc: UInt64, lane: UInt64) -> UInt64:
    var a = acc + lane * _PRIME2
    a = _rotl64(a, 31)
    return a * _PRIME1


def _hash_range_aligned(
    ptr: ImmPointer[UInt8, _], length: Int, seed: UInt64
) -> UInt64:
    var n_u64 = length // 8
    var u64_ptr = ptr.unsafe_bitcast[UInt64]()
    var h: UInt64

    if n_u64 >= 4:
        var v1 = seed + _PRIME1 + _PRIME2
        var v2 = seed + _PRIME2
        var v3 = seed
        var v4 = seed - _PRIME1
        var i = 0
        var limit = n_u64 - 3
        while i < limit:
            v1 = _hash_round(v1, u64_ptr[unsafe_offset=i])
            v2 = _hash_round(v2, u64_ptr[unsafe_offset=i + 1])
            v3 = _hash_round(v3, u64_ptr[unsafe_offset=i + 2])
            v4 = _hash_round(v4, u64_ptr[unsafe_offset=i + 3])
            i += 4
        h = (
            _rotl64(v1, 1)
            + _rotl64(v2, 7)
            + _rotl64(v3, 12)
            + _rotl64(v4, 18)
        )
        h ^= _hash_round(0, v1)
        h = h * _PRIME1 + _PRIME4
        h ^= _hash_round(0, v2)
        h = h * _PRIME1 + _PRIME4
        h ^= _hash_round(0, v3)
        h = h * _PRIME1 + _PRIME4
        h ^= _hash_round(0, v4)
        h = h * _PRIME1 + _PRIME4
        while i < n_u64:
            h ^= _hash_round(0, u64_ptr[unsafe_offset=i])
            h = _rotl64(h, 27) * _PRIME1 + _PRIME4
            i += 1
    else:
        h = seed + _PRIME5
        for i in range(n_u64):
            h ^= _hash_round(0, u64_ptr[unsafe_offset=i])
            h = _rotl64(h, 27) * _PRIME1 + _PRIME4

    var rem = n_u64 * 8
    while rem < length:
        h ^= UInt64(ptr[unsafe_offset=rem]) * _PRIME5
        h = _rotl64(h, 11) * _PRIME1
        rem += 1

    h += UInt64(length)
    h ^= h >> 33
    h *= _PRIME2
    h ^= h >> 29
    h *= _PRIME3
    h ^= h >> 32
    return h


def compute_image_checksum(ptr: ImmPointer[UInt8, _], total_size: Int) -> UInt64:
    """Computes checksum over `[0..32]` and `[40..total_size]`, skipping the checksum field."""
    var h = _hash_range_aligned(ptr, CHECKSUM_FIELD_OFFSET, 0x4D4F4A4F_00000001)
    var tail_off = CHECKSUM_FIELD_OFFSET + CHECKSUM_FIELD_SIZE
    return _hash_range_aligned(
        ptr.unsafe_offset(tail_off), total_size - tail_off, h
    )


# ===-----------------------------------------------------------------------===#
# RAII MmapRegion & Zero-Copy MappedCoreImage
# ===-----------------------------------------------------------------------===#


struct MmapRegion(Movable):
    """Unique owner of a read-only POSIX mmap region (non-copyable, unmaps on drop)."""

    var _ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _len: Int

    def __init__(
        out self,
        ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        length: Int,
    ):
        self._ptr = ptr
        self._len = length

    def __init__(out self, *, deinit move: Self):
        self._ptr = move._ptr
        self._len = move._len

    def __deinit__(deinit self):
        if self._ptr:
            _ = posix_munmap(self._ptr.unsafe_value(), self._len)

    @staticmethod
    def open_readonly(path: String) raises ImageError -> MmapRegion:
        var fd = posix_open(path, O_RDONLY | O_CLOEXEC, 0)
        if fd < 0:
            raise ImageError(ERR_OPEN_FAILED, posix_errno())

        # Use lseek(SEEK_END) so sizing has zero dependence on OS-specific struct stat padding.
        var sz = posix_lseek(fd, 0, SEEK_END)
        if sz < 0:
            var err = posix_errno()
            _ = posix_close(fd)
            raise ImageError(ERR_SEEK_FAILED, err)

        if sz < Int64(HEADER_SIZE):
            _ = posix_close(fd)
            raise ImageError(ERR_TOO_SMALL, 0)

        if sz > MAX_IMAGE_SIZE:
            _ = posix_close(fd)
            raise ImageError(ERR_TOO_LARGE, 0)

        var file_len = Int(sz)
        var null_addr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        var mapped = posix_mmap(
            null_addr, file_len, PROT_READ, MAP_PRIVATE, fd, 0
        )
        var map_err = posix_errno()
        # POSIX permits closing fd immediately after mmap succeeds; mapping stays valid.
        _ = posix_close(fd)

        if not mapped:
            raise ImageError(ERR_MMAP_FAILED, map_err)

        return MmapRegion(mapped.unsafe_value(), file_len)

    @inline(.always)
    def base_addr(self) -> Int:
        if not self._ptr:
            return 0
        return Int(self._ptr.unsafe_value())

    @inline(.always)
    def length(self) -> Int:
        return self._len

    @inline(.always)
    def is_open(self) -> Bool:
        return Bool(self._ptr)

    def advise(self, advice: c_int) -> c_int:
        if not self._ptr:
            return -1
        return posix_madvise(self._ptr.unsafe_value(), self._len, advice)

    def close(mut self):
        if self._ptr:
            _ = posix_munmap(self._ptr.unsafe_value(), self._len)
            self._ptr = None
            self._len = 0


struct MappedCoreImage(Movable):
    """Zero-copy validated reader over a memory-mapped MOJOCIR v1 base image."""

    var _region: MmapRegion
    var _header: ImageHeader
    var _decl_off: Int
    var _decl_count: Int
    var _type_off: Int
    var _type_count: Int
    var _str_off: Int
    var _str_len: Int

    def __init__(
        out self,
        var region: MmapRegion,
        header: ImageHeader,
        decl_off: Int,
        decl_count: Int,
        type_off: Int,
        type_count: Int,
        str_off: Int,
        str_len: Int,
    ):
        self._region = region^
        self._header = header
        self._decl_off = decl_off
        self._decl_count = decl_count
        self._type_off = type_off
        self._type_count = type_count
        self._str_off = str_off
        self._str_len = str_len

    def __init__(out self, *, deinit move: Self):
        self._region = move._region^
        self._header = move._header
        self._decl_off = move._decl_off
        self._decl_count = move._decl_count
        self._type_off = move._type_off
        self._type_count = move._type_count
        self._str_off = move._str_off
        self._str_len = move._str_len

    @staticmethod
    def open(
        path: String,
        verify_checksum: Bool = False,
        advise_random: Bool = False,
    ) raises ImageError -> MappedCoreImage:
        var region = MmapRegion.open_readonly(path)
        var base = region.base_addr()
        var file_len = region.length()

        if advise_random:
            _ = region.advise(MADV_RANDOM)

        var hdr_ptr = ImmPointer[ImageHeader, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base
        )
        var hdr = hdr_ptr[]

        if hdr.magic != IMAGE_MAGIC:
            raise ImageError(ERR_BAD_MAGIC)
        if hdr.schema_version != SCHEMA_VERSION:
            raise ImageError(ERR_BAD_VERSION)
        if hdr.flags != FLAG_LITTLE_ENDIAN:
            raise ImageError(ERR_BAD_FLAGS)
        if Int(hdr.header_size) != HEADER_SIZE:
            raise ImageError(ERR_BAD_HEADER_SIZE)
        if Int(hdr.section_count) != SECTION_COUNT:
            raise ImageError(ERR_BAD_SECTION_COUNT)
        if hdr.total_size != UInt64(file_len):
            raise ImageError(ERR_SIZE_MISMATCH)

        var sec_ptr = ImmPointer[SectionEntry, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base + size_of[ImageHeader]()
        )

        var seen_decls = False
        var seen_types = False
        var seen_strings = False
        var decl_off = 0
        var decl_count = 0
        var type_off = 0
        var type_count = 0
        var str_off = 0
        var str_len = 0

        var starts = Array[UInt64, SECTION_COUNT](fill=0)
        var ends = Array[UInt64, SECTION_COUNT](fill=0)
        var total_u64 = UInt64(file_len)

        for i in range(SECTION_COUNT):
            var sec = sec_ptr[unsafe_offset=i]
            if sec.offset < UInt64(HEADER_SIZE):
                raise ImageError(ERR_SECTION_OOB)
            if (sec.offset % UInt64(SECTION_ALIGN)) != 0:
                raise ImageError(ERR_SECTION_UNALIGNED)
            if sec.offset > total_u64 or sec.byte_len > (total_u64 - sec.offset):
                raise ImageError(ERR_SECTION_OOB)

            var s_end = sec.offset + sec.byte_len
            for j in range(i):
                if sec.offset < ends[j] and starts[j] < s_end:
                    raise ImageError(ERR_SECTION_OOB)
            starts[i] = sec.offset
            ends[i] = s_end

            if sec.kind == SECTION_DECLS:
                if seen_decls:
                    raise ImageError(ERR_BAD_SECTION_KIND)
                if sec.elem_size != UInt32(size_of[DeclRecord]()):
                    raise ImageError(ERR_SECTION_STRIDE)
                if sec.count > (UInt64(total_u64) // UInt64(sec.elem_size)):
                    raise ImageError(ERR_SECTION_STRIDE)
                if sec.byte_len != sec.count * UInt64(sec.elem_size):
                    raise ImageError(ERR_SECTION_STRIDE)
                seen_decls = True
                decl_off = Int(sec.offset)
                decl_count = Int(sec.count)
            elif sec.kind == SECTION_TYPES:
                if seen_types:
                    raise ImageError(ERR_BAD_SECTION_KIND)
                if sec.elem_size != UInt32(size_of[TypeRecord]()):
                    raise ImageError(ERR_SECTION_STRIDE)
                if sec.count > (UInt64(total_u64) // UInt64(sec.elem_size)):
                    raise ImageError(ERR_SECTION_STRIDE)
                if sec.byte_len != sec.count * UInt64(sec.elem_size):
                    raise ImageError(ERR_SECTION_STRIDE)
                seen_types = True
                type_off = Int(sec.offset)
                type_count = Int(sec.count)
            elif sec.kind == SECTION_STRINGS:
                if seen_strings:
                    raise ImageError(ERR_BAD_SECTION_KIND)
                if sec.elem_size != 1 or sec.byte_len != sec.count:
                    raise ImageError(ERR_SECTION_STRIDE)
                seen_strings = True
                str_off = Int(sec.offset)
                str_len = Int(sec.byte_len)
            else:
                raise ImageError(ERR_BAD_SECTION_KIND)

        if not (seen_decls and seen_types and seen_strings):
            raise ImageError(ERR_BAD_SECTION_KIND)

        if verify_checksum:
            var byte_ptr = ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=base
            )
            var got = compute_image_checksum(byte_ptr, file_len)
            if got != hdr.checksum:
                raise ImageError(ERR_CHECKSUM_MISMATCH)

        return MappedCoreImage(
            region^,
            hdr,
            decl_off,
            decl_count,
            type_off,
            type_count,
            str_off,
            str_len,
        )

    @inline(.always)
    def base_addr(self) -> Int:
        return self._region.base_addr()

    @inline(.always)
    def file_size(self) -> Int:
        return self._region.length()

    @inline(.always)
    def is_open(self) -> Bool:
        return self._region.is_open()

    @inline(.always)
    def header(self) -> ImageHeader:
        return self._header

    @inline(.always)
    def decls(self) -> Span[DeclRecord, origin_of(self)]:
        var ptr = ImmPointer[DeclRecord, origin_of(self)](
            unsafe_from_address=self._region.base_addr() + self._decl_off
        )
        return Span[DeclRecord, origin_of(self)](
            unsafe_ptr=ptr, length=self._decl_count
        )

    @inline(.always)
    def types(self) -> Span[TypeRecord, origin_of(self)]:
        var ptr = ImmPointer[TypeRecord, origin_of(self)](
            unsafe_from_address=self._region.base_addr() + self._type_off
        )
        return Span[TypeRecord, origin_of(self)](
            unsafe_ptr=ptr, length=self._type_count
        )

    @inline(.always)
    def strings(self) -> Span[UInt8, origin_of(self)]:
        var ptr = ImmPointer[UInt8, origin_of(self)](
            unsafe_from_address=self._region.base_addr() + self._str_off
        )
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=ptr, length=self._str_len
        )

    @inline(.always)
    def get_string(
        self, off: UInt32, length: UInt32
    ) raises ImageError -> StringSpan[origin_of(self)]:
        var o = Int(off)
        var n = Int(length)
        if o < 0 or n < 0 or o > self._str_len or n > (self._str_len - o):
            raise ImageError(ERR_STRING_OOB)
        var ptr = ImmPointer[UInt8, origin_of(self)](
            unsafe_from_address=self._region.base_addr() + self._str_off + o
        )
        return StringSpan(
            unsafe_from_utf8=Span[UInt8, origin_of(self)](
                unsafe_ptr=ptr, length=n
            )
        )

    @inline(.always)
    def get_string_unchecked(
        self, off: UInt32, length: UInt32
    ) -> StringSpan[origin_of(self)]:
        var ptr = ImmPointer[UInt8, origin_of(self)](
            unsafe_from_address=self._region.base_addr()
            + self._str_off
            + Int(off)
        )
        return StringSpan(
            unsafe_from_utf8=Span[UInt8, origin_of(self)](
                unsafe_ptr=ptr, length=Int(length)
            )
        )

    def verify_checksum(self) -> Bool:
        if not self._region.is_open():
            return False
        var ptr = ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=self._region.base_addr()
        )
        return compute_image_checksum(ptr, self._region.length()) == self._header.checksum

    def close(mut self):
        self._region.close()
        self._decl_count = 0
        self._type_count = 0
        self._str_len = 0


# ===-----------------------------------------------------------------------===#
# Deterministic synthetic 8 MiB CoreIR image generator & POSIX writer
# ===-----------------------------------------------------------------------===#


def _append_u32_decimal(
    dst: MutPointer[UInt8, _], mut pos: Int, value: UInt32
):
    var digits = Array[UInt8, 10](fill=0)
    var v = value
    var count = 0
    if v == 0:
        dst[unsafe_offset=pos] = UInt8(ord("0"))
        pos += 1
        return
    while v > 0:
        digits[count] = UInt8(ord("0")) + UInt8(v % 10)
        v //= 10
        count += 1
    while count > 0:
        count -= 1
        dst[unsafe_offset=pos] = digits[count]
        pos += 1


def _format_decl_name(
    buf: MutPointer[UInt8, _], idx: Int
) -> Int:
    var p = 0
    buf[unsafe_offset=p] = UInt8(ord("d"))
    p += 1
    buf[unsafe_offset=p] = UInt8(ord("_"))
    p += 1
    buf[unsafe_offset=p] = UInt8(ord("m"))
    p += 1
    _append_u32_decimal(buf, p, UInt32(idx % 64))
    buf[unsafe_offset=p] = UInt8(ord("_"))
    p += 1
    _append_u32_decimal(buf, p, UInt32(idx))
    var extra = (idx * 7) % 13
    for k in range(extra):
        buf[unsafe_offset=p] = UInt8(ord("a")) + UInt8((idx + k) % 16)
        p += 1
    return p


def _format_type_name(
    buf: MutPointer[UInt8, _], idx: Int
) -> Int:
    var p = 0
    buf[unsafe_offset=p] = UInt8(ord("t"))
    p += 1
    buf[unsafe_offset=p] = UInt8(ord("_"))
    p += 1
    buf[unsafe_offset=p] = UInt8(ord("k"))
    p += 1
    _append_u32_decimal(buf, p, UInt32(idx % 32))
    buf[unsafe_offset=p] = UInt8(ord("_"))
    p += 1
    _append_u32_decimal(buf, p, UInt32(idx))
    var extra = (idx * 5) % 11
    for k in range(extra):
        buf[unsafe_offset=p] = UInt8(ord("A")) + UInt8((idx + k) % 16)
        p += 1
    return p


def _write_all_bytes(path: String, data: Span[UInt8, _]) raises ImageError:
    var fd = posix_open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o644)
    if fd < 0:
        raise ImageError(ERR_OPEN_FAILED, posix_errno())

    var base = Int(data.unsafe_ptr())
    var total = len(data)
    var written = 0
    while written < total:
        var ptr = ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base + written
        )
        var n = posix_write(fd, ptr, total - written)
        if n <= 0:
            var err = posix_errno()
            _ = posix_close(fd)
            raise ImageError(ERR_IO_FAILED, err)
        written += n

    if posix_close(fd) != 0:
        raise ImageError(ERR_IO_FAILED, posix_errno())


def build_synthetic_image_bytes(mut active_str_bytes: Int) -> List[UInt8]:
    """Builds a deterministic exact 8 MiB MOJOCIR v1 image in memory."""
    var buf = List[UInt8](length=TARGET_IMAGE_SIZE, fill=0)
    var base_ptr = buf.unsafe_ptr()
    var base_addr = Int(base_ptr)

    # Write section directory
    var sec_ptr = MutPointer[SectionEntry, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr + size_of[ImageHeader]()
    )
    sec_ptr[unsafe_offset=0] = SectionEntry(
        kind=SECTION_DECLS,
        elem_size=UInt32(size_of[DeclRecord]()),
        offset=UInt64(DECL_SEC_OFFSET),
        byte_len=UInt64(NUM_DECLS * size_of[DeclRecord]()),
        count=UInt64(NUM_DECLS),
    )
    sec_ptr[unsafe_offset=1] = SectionEntry(
        kind=SECTION_TYPES,
        elem_size=UInt32(size_of[TypeRecord]()),
        offset=UInt64(TYPE_SEC_OFFSET),
        byte_len=UInt64(NUM_TYPES * size_of[TypeRecord]()),
        count=UInt64(NUM_TYPES),
    )
    sec_ptr[unsafe_offset=2] = SectionEntry(
        kind=SECTION_STRINGS,
        elem_size=1,
        offset=UInt64(STR_SEC_OFFSET),
        byte_len=UInt64(STRING_TABLE_SIZE),
        count=UInt64(STRING_TABLE_SIZE),
    )

    var decls_ptr = MutPointer[DeclRecord, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr + DECL_SEC_OFFSET
    )
    var types_ptr = MutPointer[TypeRecord, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr + TYPE_SEC_OFFSET
    )
    var str_ptr = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr + STR_SEC_OFFSET
    )

    var str_cursor = 0
    for i in range(NUM_DECLS):
        var name_len = _format_decl_name(str_ptr.unsafe_offset(str_cursor), i)
        var type_id = UInt32((i * 2654435761) % NUM_TYPES)
        var parent_id = NO_INDEX if i < 64 else UInt32(i % 64)
        var span_start = UInt32(i * 17)
        decls_ptr[unsafe_offset=i] = DeclRecord(
            decl_id=UInt32(i),
            kind=UInt32(i % 5),
            name_off=UInt32(str_cursor),
            name_len=UInt32(name_len),
            type_id=type_id,
            parent_id=parent_id,
            span_start=span_start,
            span_end=span_start + UInt32(name_len + 4),
        )
        str_cursor += name_len

    for j in range(NUM_TYPES):
        var name_len = _format_type_name(str_ptr.unsafe_offset(str_cursor), j)
        var decl_id = NO_INDEX if (j % 3 == 0) else UInt32(j % NUM_DECLS)
        types_ptr[unsafe_offset=j] = TypeRecord(
            type_id=UInt32(j),
            kind=UInt32(j % 5),
            decl_id=decl_id,
            name_off=UInt32(str_cursor),
            name_len=UInt32(name_len),
            size_bytes=UInt32(((j % 16) + 1) * 4),
            flags=UInt32(j & 0xFF),
            arity=UInt32(j % 6),
        )
        str_cursor += name_len

    active_str_bytes = str_cursor

    var hdr_ptr = MutPointer[ImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr
    )
    var hdr = ImageHeader(
        magic=IMAGE_MAGIC,
        schema_version=SCHEMA_VERSION,
        flags=FLAG_LITTLE_ENDIAN,
        header_size=UInt32(HEADER_SIZE),
        section_count=UInt32(SECTION_COUNT),
        total_size=UInt64(TARGET_IMAGE_SIZE),
        checksum=0,
        reserved0=0,
        reserved1=0,
        reserved2=0,
    )
    hdr_ptr[] = hdr
    hdr.checksum = compute_image_checksum(
        ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](unsafe_from_address=base_addr),
        TARGET_IMAGE_SIZE,
    )
    hdr_ptr[] = hdr
    return buf^


def write_synthetic_image(path: String) raises ImageError -> Int:
    var active_str_bytes = 0
    var buf = build_synthetic_image_bytes(active_str_bytes)
    _write_all_bytes(path, Span(buf))
    return active_str_bytes


# ===-----------------------------------------------------------------------===#
# Verification & negative validation tests
# ===-----------------------------------------------------------------------===#


def _fail(msg: StaticString) raises Error:
    raise Error(msg)


def verify_roundtrip(path: String) raises:
    var img = MappedCoreImage.open(path, verify_checksum=True)
    if img.file_size() != TARGET_IMAGE_SIZE:
        _fail("unexpected file size")
    var hdr = img.header()
    if hdr.magic != IMAGE_MAGIC or hdr.schema_version != SCHEMA_VERSION:
        _fail("unexpected header values")

    # Zero-copy pointer identity checks: views point straight into the mapped page range.
    var decls = img.decls()
    var types = img.types()
    var strs = img.strings()
    if Int(decls.unsafe_ptr()) != img.base_addr() + DECL_SEC_OFFSET:
        _fail("decls view is not zero-copy")
    if Int(types.unsafe_ptr()) != img.base_addr() + TYPE_SEC_OFFSET:
        _fail("types view is not zero-copy")
    if Int(strs.unsafe_ptr()) != img.base_addr() + STR_SEC_OFFSET:
        _fail("strings view is not zero-copy")
    if len(decls) != NUM_DECLS or len(types) != NUM_TYPES:
        _fail("unexpected record counts")
    if len(strs) != STRING_TABLE_SIZE:
        _fail("unexpected string table size")

    var scratch = Array[UInt8, 64](fill=0)
    var scratch_ptr = Pointer(to=scratch).unsafe_bitcast[UInt8]()

    for i in range(NUM_DECLS):
        var d = decls[i]
        var expected_type = UInt32((i * 2654435761) % NUM_TYPES)
        var expected_parent = NO_INDEX if i < 64 else UInt32(i % 64)
        var expected_len = _format_decl_name(scratch_ptr, i)
        if (
            d.decl_id != UInt32(i)
            or d.kind != UInt32(i % 5)
            or d.type_id != expected_type
            or d.parent_id != expected_parent
            or Int(d.name_len) != expected_len
            or d.span_start != UInt32(i * 17)
            or d.span_end != UInt32(i * 17 + expected_len + 4)
        ):
            raise Error(String("decl mismatch at index ", i))
        var s = img.get_string(d.name_off, d.name_len)
        var s_bytes = s.as_bytes()
        for k in range(expected_len):
            if s_bytes[k] != scratch_ptr[unsafe_offset=k]:
                raise Error(String("decl string mismatch at index ", i))

    for j in range(NUM_TYPES):
        var t = types[j]
        var expected_decl = NO_INDEX if (j % 3 == 0) else UInt32(j % NUM_DECLS)
        var expected_len = _format_type_name(scratch_ptr, j)
        if (
            t.type_id != UInt32(j)
            or t.kind != UInt32(j % 5)
            or t.decl_id != expected_decl
            or Int(t.name_len) != expected_len
            or t.size_bytes != UInt32(((j % 16) + 1) * 4)
            or t.flags != UInt32(j & 0xFF)
            or t.arity != UInt32(j % 6)
        ):
            raise Error(String("type mismatch at index ", j))
        var s = img.get_string(t.name_off, t.name_len)
        var s_bytes = s.as_bytes()
        for k in range(expected_len):
            if s_bytes[k] != scratch_ptr[unsafe_offset=k]:
                raise Error(String("type string mismatch at index ", j))

    # Bounds-checked string OOB test
    var caught_oob = False
    try:
        _ = img.get_string(UInt32(STRING_TABLE_SIZE - 2), UInt32(4))
    except err:
        caught_oob = err.code == ERR_STRING_OOB
    if not caught_oob:
        _fail("expected ERR_STRING_OOB")

    # Idempotent close check
    img.close()
    img.close()
    if img.is_open():
        _fail("image still open after close")

    print(
        "roundtrip_ok: decls=",
        NUM_DECLS,
        " types=",
        NUM_TYPES,
        " total_records=",
        NUM_DECLS + NUM_TYPES,
        " zero_copy_ptrs=PASS",
    )


def _expect_open_error(
    label: StaticString,
    path: String,
    expected: Int32,
    verify_checksum: Bool = False,
) raises:
    var got = ImageError(ERR_OK, 0)
    try:
        var img = MappedCoreImage.open(path, verify_checksum=verify_checksum)
        _ = img.file_size()
        img.close()
    except err:
        got = err.copy()
    if got.code != expected:
        raise Error(
            String(
                "negative test ",
                label,
                " failed: expected=",
                expected,
                " got=",
                got.code,
            )
        )
    print("  reject_ok:", label, "->", got)


def _recompute_header_checksum(mut buf: List[UInt8]):
    var base_addr = Int(buf.unsafe_ptr())
    var hdr_ptr = MutPointer[ImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr
    )
    var c = compute_image_checksum(
        ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base_addr
        ),
        len(buf),
    )
    hdr_ptr[].checksum = c


def run_validation_tests(valid_path: String) raises:
    print("validation_tests:")
    var base_tmp = "/tmp/mo_v4_mmap_neg_"

    # 1. Missing file
    _expect_open_error(
        "missing_file",
        "/tmp/mo_v4_mmap_does_not_exist_999.img",
        ERR_OPEN_FAILED,
    )

    # 2. Empty file
    var p_empty = base_tmp + "empty.img"
    var empty_buf = List[UInt8]()
    _write_all_bytes(p_empty, Span(empty_buf))
    _expect_open_error("empty_0b", p_empty, ERR_TOO_SMALL)
    _ = posix_unlink(p_empty)

    # 3. Truncated header (16 bytes)
    var p_trunc_hdr = base_tmp + "trunc_hdr.img"
    var trunc_hdr_buf = List[UInt8](length=16, fill=0x41)
    _write_all_bytes(p_trunc_hdr, Span(trunc_hdr_buf))
    _expect_open_error("truncated_header_16b", p_trunc_hdr, ERR_TOO_SMALL)
    _ = posix_unlink(p_trunc_hdr)

    # Build a small valid-like buffer for header mutation tests
    var small_len = HEADER_SIZE + 192  # room for 3 x 64-byte sections
    var make_valid_small = List[UInt8](length=small_len, fill=0)
    var base_addr = Int(make_valid_small.unsafe_ptr())
    var hp = MutPointer[ImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr
    )
    hp[] = ImageHeader(
        magic=IMAGE_MAGIC,
        schema_version=SCHEMA_VERSION,
        flags=FLAG_LITTLE_ENDIAN,
        header_size=UInt32(HEADER_SIZE),
        section_count=UInt32(SECTION_COUNT),
        total_size=UInt64(small_len),
        checksum=0,
        reserved0=0,
        reserved1=0,
        reserved2=0,
    )
    var sp = MutPointer[SectionEntry, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr + size_of[ImageHeader]()
    )
    sp[unsafe_offset=0] = SectionEntry(SECTION_DECLS, 32, UInt64(HEADER_SIZE), 64, 2)
    sp[unsafe_offset=1] = SectionEntry(SECTION_TYPES, 32, UInt64(HEADER_SIZE + 64), 64, 2)
    sp[unsafe_offset=2] = SectionEntry(SECTION_STRINGS, 1, UInt64(HEADER_SIZE + 128), 64, 64)
    _recompute_header_checksum(make_valid_small)

    # Sanity check that the small image actually opens cleanly
    var p_small_ok = base_tmp + "small_ok.img"
    _write_all_bytes(p_small_ok, Span(make_valid_small))
    var small_img = MappedCoreImage.open(p_small_ok, verify_checksum=True)
    small_img.close()
    _ = posix_unlink(p_small_ok)

    # 4. Bad magic
    var bad_magic = make_valid_small.copy()
    bad_magic[0] ^= 0xFF
    var p_magic = base_tmp + "bad_magic.img"
    _write_all_bytes(p_magic, Span(bad_magic))
    _expect_open_error("bad_magic", p_magic, ERR_BAD_MAGIC)
    _ = posix_unlink(p_magic)

    # 5. Bad schema version
    var bad_ver = make_valid_small.copy()
    MutPointer[ImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_ver.unsafe_ptr())
    )[].schema_version = 99
    var p_ver = base_tmp + "bad_version.img"
    _write_all_bytes(p_ver, Span(bad_ver))
    _expect_open_error("bad_version", p_ver, ERR_BAD_VERSION)
    _ = posix_unlink(p_ver)

    # 6. Bad flags
    var bad_flags = make_valid_small.copy()
    MutPointer[ImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_flags.unsafe_ptr())
    )[].flags = 0
    var p_flags = base_tmp + "bad_flags.img"
    _write_all_bytes(p_flags, Span(bad_flags))
    _expect_open_error("bad_flags", p_flags, ERR_BAD_FLAGS)
    _ = posix_unlink(p_flags)

    # 7. Truncated body (1 byte short)
    var p_trunc_1b = base_tmp + "trunc_1b.img"
    _write_all_bytes(
        p_trunc_1b, Span(make_valid_small)[0 : small_len - 1]
    )
    _expect_open_error("truncated_minus_1b", p_trunc_1b, ERR_SIZE_MISMATCH)
    _ = posix_unlink(p_trunc_1b)

    # 8. Truncated body (header only, 256 B)
    var p_hdr_only = base_tmp + "hdr_only.img"
    _write_all_bytes(p_hdr_only, Span(make_valid_small)[0:HEADER_SIZE])
    _expect_open_error("truncated_header_only_256b", p_hdr_only, ERR_SIZE_MISMATCH)
    _ = posix_unlink(p_hdr_only)

    # 9. Unaligned section offset
    var bad_align = make_valid_small.copy()
    MutPointer[SectionEntry, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_align.unsafe_ptr()) + size_of[ImageHeader]()
    )[unsafe_offset=0].offset = UInt64(HEADER_SIZE + 4)
    var p_align = base_tmp + "unaligned.img"
    _write_all_bytes(p_align, Span(bad_align))
    _expect_open_error("section_unaligned", p_align, ERR_SECTION_UNALIGNED)
    _ = posix_unlink(p_align)

    # 10. Section out of bounds
    var bad_oob = make_valid_small.copy()
    MutPointer[SectionEntry, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_oob.unsafe_ptr()) + size_of[ImageHeader]()
    )[unsafe_offset=0].byte_len = 4096
    var p_oob = base_tmp + "oob.img"
    _write_all_bytes(p_oob, Span(bad_oob))
    _expect_open_error("section_oob", p_oob, ERR_SECTION_OOB)
    _ = posix_unlink(p_oob)

    # 11. Overlapping sections
    var bad_ov = make_valid_small.copy()
    MutPointer[SectionEntry, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_ov.unsafe_ptr()) + size_of[ImageHeader]()
    )[unsafe_offset=1].offset = UInt64(HEADER_SIZE)
    var p_ov = base_tmp + "overlap.img"
    _write_all_bytes(p_ov, Span(bad_ov))
    _expect_open_error("section_overlap", p_ov, ERR_SECTION_OOB)
    _ = posix_unlink(p_ov)

    # 12. Corrupted payload byte with checksum verification enabled
    var bad_ck = make_valid_small.copy()
    bad_ck[HEADER_SIZE + 129] ^= 0x01
    var p_ck = base_tmp + "bad_checksum.img"
    _write_all_bytes(p_ck, Span(bad_ck))
    _expect_open_error(
        "corrupt_payload_checksum",
        p_ck,
        ERR_CHECKSUM_MISMATCH,
        verify_checksum=True,
    )
    _ = posix_unlink(p_ck)

    # Confirm the real 8 MiB image still passes checksum
    var real_img = MappedCoreImage.open(valid_path, verify_checksum=True)
    real_img.close()


# ===-----------------------------------------------------------------------===#
# Memory sampling (/proc/self/statm + getrusage) & latency helpers
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct MemSample(Copyable, Movable):
    var vm_size_kb: Int64
    var vm_rss_kb: Int64
    var ru_maxrss_kb: Int64
    var minflt: Int64
    var majflt: Int64


def _parse_next_i64(ptr: ImmPointer[UInt8, _], length: Int, mut pos: Int) -> Int64:
    while pos < length and (ptr[unsafe_offset=pos] == UInt8(ord(" ")) or ptr[unsafe_offset=pos] == UInt8(ord("\t"))):
        pos += 1
    var val: Int64 = 0
    while pos < length and ptr[unsafe_offset=pos] >= UInt8(ord("0")) and ptr[unsafe_offset=pos] <= UInt8(ord("9")):
        val = val * 10 + Int64(ptr[unsafe_offset=pos] - UInt8(ord("0")))
        pos += 1
    return val


def sample_memory() -> MemSample:
    var ru = _rusage_t()
    _ = posix_getrusage(RUSAGE_SELF, Pointer(to=ru))
    var maxrss_kb = ru.ru_maxrss
    comptime if CompilationTarget.is_macos():
        maxrss_kb = ru.ru_maxrss // 1024

    var vm_size_kb: Int64 = 0
    var vm_rss_kb: Int64 = 0
    comptime if CompilationTarget.is_linux():
        var page_bytes = Int64(posix_sysconf(_SC_PAGESIZE))
        if page_bytes <= 0:
            page_bytes = 4096
        var fd = posix_open("/proc/self/statm", O_RDONLY | O_CLOEXEC, 0)
        if fd >= 0:
            var raw = Array[UInt8, 128](fill=0)
            var n = posix_read(
                fd,
                MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(Pointer(to=raw))
                ),
                128,
            )
            _ = posix_close(fd)
            if n > 0:
                var pos = 0
                var bp = Pointer(to=raw).unsafe_bitcast[UInt8]()
                var sz_pages = _parse_next_i64(bp, n, pos)
                var rss_pages = _parse_next_i64(bp, n, pos)
                vm_size_kb = (sz_pages * page_bytes) // 1024
                vm_rss_kb = (rss_pages * page_bytes) // 1024
    return MemSample(vm_size_kb, vm_rss_kb, maxrss_kb, ru.ru_minflt, ru.ru_majflt)


def _sort_u64(mut vals: List[UInt64]):
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key


def _print_latency_stats(label: StaticString, mut samples_ns: List[UInt64]):
    _sort_u64(samples_ns)
    var n = len(samples_ns)
    var min_ns = samples_ns[0]
    var med_ns = samples_ns[n // 2]
    var p95_ns = samples_ns[(n * 95) // 100]
    var p99_ns = samples_ns[(n * 99) // 100]
    var max_ns = samples_ns[n - 1]
    print(
        " ",
        label,
        " (n=",
        n,
        "): min=",
        Float64(min_ns) / 1000.0,
        "us med=",
        Float64(med_ns) / 1000.0,
        "us p95=",
        Float64(p95_ns) / 1000.0,
        "us p99=",
        Float64(p99_ns) / 1000.0,
        "us max=",
        Float64(max_ns) / 1000.0,
        "us  (med_ms=",
        Float64(med_ns) / 1_000_000.0,
        " p99_ms=",
        Float64(p99_ns) / 1_000_000.0,
        ")",
    )


@inline(.always)
def _splitmix64(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _do_random_reads(
    img: MappedCoreImage, count: Int, mut state: UInt64, full_str: Bool
) -> UInt64:
    var decls = img.decls()
    var types = img.types()
    var n_decls = UInt64(len(decls))
    var acc: UInt64 = 0
    for _ in range(count):
        var r = _splitmix64(state)
        var d = decls[Int(r % n_decls)]
        var t = types[Int(d.type_id)]
        var s = img.get_string_unchecked(d.name_off, d.name_len)
        var sb = s.as_bytes()
        var slen = len(sb)
        acc ^= UInt64(d.span_start) ^ (UInt64(t.size_bytes) << 16)
        if full_str:
            var h: UInt64 = 0
            for k in range(slen):
                h = h * 31 + UInt64(sb[k])
            acc ^= h
        elif slen > 0:
            acc ^= (
                UInt64(sb[0])
                | (UInt64(sb[slen // 2]) << 8)
                | (UInt64(sb[slen - 1]) << 16)
            )
    return acc


def run_rss_probe(path: String) raises:
    print("rss_probe (fresh process, 8 MiB image):")
    var m0 = sample_memory()
    var img = MappedCoreImage.open(path, verify_checksum=False)
    var m1 = sample_memory()

    var state: UInt64 = 0xCAFEBABE12345678
    var sink = _do_random_reads(img, 100, state, False)
    var m2 = sample_memory()

    var ck_ok = img.verify_checksum()
    var m3 = sample_memory()

    img.close()
    var m4 = sample_memory()

    print("  baseline:            VmRSS=", m0.vm_rss_kb, "KiB VmSize=", m0.vm_size_kb, "KiB maxRSS=", m0.ru_maxrss_kb, "KiB minflt=", m0.minflt, " majflt=", m0.majflt)
    print("  after_open_validate: VmRSS=", m1.vm_rss_kb, "KiB (d=", m1.vm_rss_kb - m0.vm_rss_kb, "KiB) VmSize=", m1.vm_size_kb, "KiB (d=", m1.vm_size_kb - m0.vm_size_kb, "KiB) minflt+=", m1.minflt - m0.minflt, " majflt+=", m1.majflt - m0.majflt)
    print("  after_100_rand:      VmRSS=", m2.vm_rss_kb, "KiB (d=", m2.vm_rss_kb - m0.vm_rss_kb, "KiB) minflt+=", m2.minflt - m0.minflt, " majflt+=", m2.majflt - m0.majflt)
    print("  after_full_checksum: VmRSS=", m3.vm_rss_kb, "KiB (d=", m3.vm_rss_kb - m0.vm_rss_kb, "KiB) maxRSS=", m3.ru_maxrss_kb, "KiB minflt+=", m3.minflt - m0.minflt, " majflt+=", m3.majflt - m0.majflt)
    print("  after_munmap:        VmRSS=", m4.vm_rss_kb, "KiB (d=", m4.vm_rss_kb - m0.vm_rss_kb, "KiB) VmSize=", m4.vm_size_kb, "KiB (d=", m4.vm_size_kb - m0.vm_size_kb, "KiB) sink=", sink, " ck=", ck_ok)


def _evict_page_cache(path: String) -> c_int:
    var fd = posix_open(path, O_RDONLY | O_CLOEXEC, 0)
    if fd < 0:
        return -1
    var rc = posix_fadvise_dontneed(fd, 0)
    _ = posix_close(fd)
    return rc


def _fsync_file(path: String):
    var fd = posix_open(path, O_RDONLY | O_CLOEXEC, 0)
    if fd >= 0:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            _ = external_call["fsync", c_int](fd)
        _ = posix_close(fd)


def run_benchmarks(path: String) raises:
    comptime ITERS = 200
    comptime RAND_PER_OPEN = 100
    comptime STEADY_OPS = 500_000

    print("benchmarks:")
    var total_sink: UInt64 = 0
    var state: UInt64 = 0x123456789ABCDEF0

    # Warm-up
    var warm = MappedCoreImage.open(path, verify_checksum=False)
    total_sink ^= _do_random_reads(warm, 1000, state, False)
    _ = warm.verify_checksum()
    warm.close()

    # 1. Warm page-cache: open + header validate + 100 random reads + munmap
    var open_val_ns = List[UInt64](capacity=ITERS)
    var rand_ns = List[UInt64](capacity=ITERS)
    var total_warm_ns = List[UInt64](capacity=ITERS)
    var m_w0 = sample_memory()
    for _ in range(ITERS):
        var t0 = perf_counter_ns()
        var img = MappedCoreImage.open(path, verify_checksum=False)
        var t1 = perf_counter_ns()
        total_sink ^= _do_random_reads(img, RAND_PER_OPEN, state, False)
        var t2 = perf_counter_ns()
        img.close()
        var t3 = perf_counter_ns()
        open_val_ns.append(UInt64(t1 - t0))
        rand_ns.append(UInt64(t2 - t1))
        total_warm_ns.append(UInt64(t3 - t0))
    var m_w1 = sample_memory()
    _print_latency_stats("warm_open_validate", open_val_ns)
    _print_latency_stats("warm_100_rand_reads", rand_ns)
    _print_latency_stats("warm_total_open_read_unmap", total_warm_ns)
    print("  warm_faults: minflt+=", m_w1.minflt - m_w0.minflt, " majflt+=", m_w1.majflt - m_w0.majflt)

    # 2. Evicted page-cache via posix_fadvise(POSIX_FADV_DONTNEED) before each open
    _fsync_file(path)
    var cold_open_ns = List[UInt64](capacity=ITERS)
    var cold_total_ns = List[UInt64](capacity=ITERS)
    var last_fadv_rc: c_int = 0
    var m_c0 = sample_memory()
    for _ in range(ITERS):
        last_fadv_rc = _evict_page_cache(path)
        var t0 = perf_counter_ns()
        var img = MappedCoreImage.open(path, verify_checksum=False)
        var t1 = perf_counter_ns()
        total_sink ^= _do_random_reads(img, RAND_PER_OPEN, state, False)
        img.close()
        var t2 = perf_counter_ns()
        cold_open_ns.append(UInt64(t1 - t0))
        cold_total_ns.append(UInt64(t2 - t0))
    var m_c1 = sample_memory()
    _print_latency_stats("fadvise_cold_open_validate", cold_open_ns)
    _print_latency_stats("fadvise_cold_total_open_100read_unmap", cold_total_ns)
    print("  fadvise_cold_faults: rc=", last_fadv_rc, " minflt+=", m_c1.minflt - m_c0.minflt, " majflt+=", m_c1.majflt - m_c0.majflt)

    # 3. Warm open + full 8 MiB payload checksum validate + munmap
    var ck_total_ns = List[UInt64](capacity=ITERS)
    for _ in range(ITERS):
        var t0 = perf_counter_ns()
        var img = MappedCoreImage.open(path, verify_checksum=True)
        var t1 = perf_counter_ns()
        total_sink ^= img.header().checksum
        img.close()
        ck_total_ns.append(UInt64(t1 - t0))
    _print_latency_stats("warm_open_with_full_8mib_checksum", ck_total_ns)

    # 4. Steady-state random-access read throughput (default vs MADV_RANDOM)
    var img = MappedCoreImage.open(path, verify_checksum=False)
    var prng_state = state
    var t_p0 = perf_counter_ns()
    var prng_sink: UInt64 = 0
    for _ in range(STEADY_OPS):
        prng_sink ^= _splitmix64(prng_state)
    var t_p1 = perf_counter_ns()
    total_sink ^= prng_sink

    var s1 = state
    var t_r0 = perf_counter_ns()
    total_sink ^= _do_random_reads(img, STEADY_OPS, s1, False)
    var t_r1 = perf_counter_ns()

    var s2 = state
    var t_r2 = perf_counter_ns()
    total_sink ^= _do_random_reads(img, STEADY_OPS, s2, True)
    var t_r3 = perf_counter_ns()
    img.close()

    var img_madv = MappedCoreImage.open(
        path, verify_checksum=False, advise_random=True
    )
    var s3 = state
    var t_m0 = perf_counter_ns()
    total_sink ^= _do_random_reads(img_madv, STEADY_OPS, s3, False)
    var t_m1 = perf_counter_ns()
    img_madv.close()

    print(
        "  steady_prng_overhead:       ",
        Float64(t_p1 - t_p0) / Float64(STEADY_OPS),
        "ns/op",
    )
    print(
        "  steady_rand_decl_type_str3: ",
        Float64(t_r1 - t_r0) / Float64(STEADY_OPS),
        "ns/op (ops=",
        STEADY_OPS,
        ")",
    )
    print(
        "  steady_rand_decl_type_strfull: ",
        Float64(t_r3 - t_r2) / Float64(STEADY_OPS),
        "ns/op (ops=",
        STEADY_OPS,
        ")",
    )
    print(
        "  steady_rand_madv_random:    ",
        Float64(t_m1 - t_m0) / Float64(STEADY_OPS),
        "ns/op (ops=",
        STEADY_OPS,
        ")",
    )
    var ck_med = ck_total_ns[ITERS // 2]
    var gbps = (Float64(TARGET_IMAGE_SIZE) / 1e9) / (
        Float64(ck_med) / 1e9
    )
    print("  checksum_median_throughput: ", gbps, "GB/s (sink=", total_sink, ")")


def main() raises:
    comptime assert size_of[ImageHeader]() == 64, "ImageHeader must be 64B"
    comptime assert size_of[SectionEntry]() == 32, "SectionEntry must be 32B"
    comptime assert size_of[DeclRecord]() == 32, "DeclRecord must be 32B"
    comptime assert size_of[TypeRecord]() == 32, "TypeRecord must be 32B"
    comptime assert align_of[ImageHeader]() <= 8, "ImageHeader align <= 8"
    comptime assert align_of[SectionEntry]() <= 8, "SectionEntry align <= 8"
    comptime assert align_of[DeclRecord]() <= 8, "DeclRecord align <= 8"
    comptime assert align_of[TypeRecord]() <= 8, "TypeRecord align <= 8"

    var args = argv()
    var mode = String("--all")
    var path = String("/tmp/mo_v4_s0_coreir_8mib.img")
    if len(args) >= 2:
        mode = String(args[1])
    if len(args) >= 3:
        path = String(args[2])

    print(
        "s0_mmap_base: mode=",
        mode,
        " path=",
        path,
        " target_bytes=",
        TARGET_IMAGE_SIZE,
        " sizes(hdr/sec/decl/type)=",
        size_of[ImageHeader](),
        "/",
        size_of[SectionEntry](),
        "/",
        size_of[DeclRecord](),
        "/",
        size_of[TypeRecord](),
    )

    if mode == "--write-only":
        var t0 = perf_counter_ns()
        var active = write_synthetic_image(path)
        var t1 = perf_counter_ns()
        print(
            "write_ok: file_bytes=",
            TARGET_IMAGE_SIZE,
            " active_str_bytes=",
            active,
            " write_ms=",
            Float64(t1 - t0) / 1_000_000.0,
        )
        return

    if mode == "--rss-probe":
        run_rss_probe(path)
        return

    if mode == "--bench-only":
        run_benchmarks(path)
        return

    # --all: write, verify roundtrip, negative tests, benchmarks, rss probe (note writer ran in-process)
    var t0 = perf_counter_ns()
    var active = write_synthetic_image(path)
    var t1 = perf_counter_ns()
    print(
        "write_ok: file_bytes=",
        TARGET_IMAGE_SIZE,
        " active_str_bytes=",
        active,
        " write_ms=",
        Float64(t1 - t0) / 1_000_000.0,
    )
    verify_roundtrip(path)
    run_validation_tests(path)
    run_benchmarks(path)
    run_rss_probe(path)
    _ = posix_unlink(path)
