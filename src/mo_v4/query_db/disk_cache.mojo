"""Content-hashed binary disk cache for `mo_v4.query_db`.

Stores serialized `item_tree` / `signature` / `check_body` summaries keyed by
`(schema_version, toolchain_id, content_hash, dep_fingerprint, query_kind)` with
atomic temp-file write + `fsync` + `rename` and full header/checksum rejection
for corrupted or mismatched entries.

Binary layout (little-endian, 72-byte fixed header + payload):
- [0..8]   Magic bytes `"MOV4DC01"`
- [8..12]  `schema_version: UInt32`
- [12..20] `toolchain_id: UInt64`
- [20..28] `content_hash.lo: UInt64`
- [28..36] `content_hash.hi: UInt64`
- [36..44] `dep_fingerprint.lo: UInt64`
- [44..52] `dep_fingerprint.hi: UInt64`
- [52..54] `query_kind: UInt16`
- [54..56] `flags: UInt16` (0)
- [56..60] `payload_len: UInt32`
- [60..64] `reserved: UInt32` (0)
- [64..72] `checksum: UInt64` (`fnv1a_64` over frame with bytes [64..72] zeroed)
"""

from std.collections import ImmSpan, List, Optional
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.memory import (
    ImmOpaquePointer,
    MutOpaquePointer,
    MutPointer,
)
from std.sys import CompilationTarget, inlined_assembly

from mo_v4.base.hash import fnv1a_64
from mo_v4.query_db.engine import ValueHash


@inline(.always)
def _keep_alive(p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


@inline(.always)
def _keep_alive_mut(p: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


comptime DISK_CACHE_MAGIC_LEN: Int = 8
comptime DISK_CACHE_HEADER_SIZE: Int = 72
comptime DISK_CACHE_CHECKSUM_OFFSET: Int = 64
comptime DISK_CACHE_MAX_ENTRY_BYTES: Int = 256 * 1024 * 1024

comptime _O_RDONLY: c_int = 0
comptime _O_WRONLY: c_int = 1
comptime _O_CREAT: c_int = 0x0200 if CompilationTarget.is_macos() else 0x0040
comptime _O_TRUNC: c_int = 0x0400 if CompilationTarget.is_macos() else 0x0200
comptime _O_CLOEXEC: c_int = (
    0x01000000 if CompilationTarget.is_macos() else 0x00080000
)
comptime _SEEK_END: c_int = 2
comptime _SEEK_SET: c_int = 0
comptime _EINTR: Int32 = 4
comptime _EEXIST: Int32 = 17
comptime _MODE_0644: c_int = 0o644
comptime _MODE_0755: Int = 0o755


# ===-----------------------------------------------------------------------===#
# Guarded POSIX Helpers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _posix_errno() -> Int32:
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
def _posix_open(path: String, flags: c_int, mode: c_int = 0) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["open", c_int, num_fixed_args=2](
            p.as_c_string_span(), flags, mode
        )
    else:
        return -1


@inline(.always)
def _posix_close(fd: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["close", c_int](fd)
    else:
        return -1


@inline(.always)
def _posix_lseek(fd: c_int, offset: Int64, whence: c_int) -> Int64:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["lseek", Int64](fd, offset, whence)
    else:
        return -1


@inline(.always)
def _posix_read(
    fd: c_int,
    buf: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    length: Int,
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["read", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


@inline(.always)
def _posix_write(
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
def _posix_fsync(fd: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["fsync", c_int](fd)
    else:
        return -1


@inline(.always)
def _posix_rename(src: String, dst: String) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var s = src
        var d = dst
        return external_call["rename", c_int](
            s.as_c_string_span(), d.as_c_string_span()
        )
    else:
        return -1


@inline(.always)
def _posix_unlink(path: String) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["unlink", c_int](p.as_c_string_span())
    else:
        return -1


@inline(.always)
def _posix_mkdir(path: String, mode: Int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["mkdir", c_int](p.as_c_string_span(), mode)
    else:
        return -1


@inline(.always)
def _posix_getpid() -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["getpid", c_int]())
    else:
        return 0


# ===-----------------------------------------------------------------------===#
# Encoding Helpers
# ===-----------------------------------------------------------------------===#


def _write_magic(mut out: List[UInt8]):
    var magic = "MOV4DC01"
    var mb = magic.as_bytes()
    for i in range(DISK_CACHE_MAGIC_LEN):
        out.append(mb[i])


def _magic_matches(buf: Span[UInt8, _]) -> Bool:
    if len(buf) < DISK_CACHE_MAGIC_LEN:
        return False
    var magic = "MOV4DC01"
    var mb = magic.as_bytes()
    for i in range(DISK_CACHE_MAGIC_LEN):
        if buf[i] != mb[i]:
            return False
    return True


def _push_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


def _push_u32_le(mut out: List[UInt8], v: UInt32):
    for i in range(4):
        out.append(UInt8((v >> UInt32(i * 8)) & UInt32(0xFF)))


def _push_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))


def _get_u16_le(buf: Span[UInt8, _], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << UInt16(8))


def _get_u32_le(buf: Span[UInt8, _], off: Int) -> UInt32:
    var v: UInt32 = 0
    for i in range(4):
        v |= UInt32(buf[off + i]) << UInt32(i * 8)
    return v


def _get_u64_le(buf: Span[UInt8, _], off: Int) -> UInt64:
    var v: UInt64 = 0
    for i in range(8):
        v |= UInt64(buf[off + i]) << UInt64(i * 8)
    return v


def _set_u64_le(mut buf: List[UInt8], off: Int, v: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((v >> UInt64(i * 8)) & UInt64(0xFF))


def _hex_digit(n: UInt8) -> UInt8:
    if n < UInt8(10):
        return UInt8(ord("0")) + n
    return UInt8(ord("a")) + (n - UInt8(10))


def _u64_hex(v: UInt64) -> String:
    var buf = List[UInt8](capacity=16)
    var i = 15
    while i >= 0:
        var nib = UInt8((v >> UInt64(i * 4)) & UInt64(0xF))
        buf.append(_hex_digit(nib))
        i -= 1
    return String(unsafe_from_utf8=buf)


def _ensure_dir_p(path: String) -> Bool:
    if path.byte_length() == 0:
        return False
    var rc = _posix_mkdir(path, _MODE_0755)
    if rc == 0 or _posix_errno() == _EEXIST:
        return True
    # Create parent prefixes sequentially.
    var bytes = path.as_bytes()
    for i in range(1, len(bytes)):
        if bytes[i] == UInt8(ord("/")):
            var prefix = String(path[byte = 0 : i])
            var prc = _posix_mkdir(prefix, _MODE_0755)
            if prc != 0 and _posix_errno() != _EEXIST:
                return False
    rc = _posix_mkdir(path, _MODE_0755)
    return rc == 0 or _posix_errno() == _EEXIST


def compute_dep_fingerprint(dep_hashes: Span[ValueHash, _]) -> ValueHash:
    """Order-sensitive 128-bit fingerprint across dependency `ValueHash`es."""
    var acc = ValueHash.from_u64(UInt64(len(dep_hashes)))
    for i in range(len(dep_hashes)):
        acc = acc.mix(dep_hashes[i])
    return acc


# ===-----------------------------------------------------------------------===#
# Public Cache Key & Read Status
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct CacheKey(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Cache key tuple `(schema_version, toolchain_id, content_hash, dep_fingerprint, query_kind)`."""

    var schema_version: UInt32
    var toolchain_id: UInt64
    var content_hash: ValueHash
    var dep_fingerprint: ValueHash
    var query_kind: UInt16

    def to_filename(self) -> String:
        return String(
            t"k{self.query_kind}_s{self.schema_version}_t{_u64_hex(self.toolchain_id)}_c{_u64_hex(self.content_hash.hi)}{_u64_hex(self.content_hash.lo)}_d{_u64_hex(self.dep_fingerprint.hi)}{_u64_hex(self.dep_fingerprint.lo)}.moqc"
        )


enum DiskCacheStatus(Equatable, ImplicitlyCopyable, Writable):
    """Detailed validation verdict for `DiskCache.load_checked`."""

    case hit
    case miss
    case corrupt_size
    case corrupt_magic
    case corrupt_flags
    case corrupt_checksum
    case mismatch_schema
    case mismatch_toolchain
    case mismatch_content
    case mismatch_deps
    case mismatch_kind
    case io_error


struct DiskCacheReadResult(Copyable, Movable):
    var status: DiskCacheStatus
    var payload: List[UInt8]

    def __init__(out self, status: DiskCacheStatus):
        self.status = status
        self.payload = List[UInt8]()

    def __init__(out self, status: DiskCacheStatus, var payload: List[UInt8]):
        self.status = status
        self.payload = payload^

    def is_hit(self) -> Bool:
        return self.status == DiskCacheStatus.hit


# ===-----------------------------------------------------------------------===#
# DiskCache
# ===-----------------------------------------------------------------------===#


struct DiskCache(Copyable, Movable):
    """Atomic, checksummed binary cache for content-hashed query summaries."""

    var root_dir: String
    var schema_version: UInt32
    var toolchain_id: UInt64
    var _tmp_seq: UInt64

    def __init__(
        out self,
        root_dir: String,
        schema_version: UInt32,
        toolchain_id: UInt64,
    ):
        self.root_dir = root_dir
        self.schema_version = schema_version
        self.toolchain_id = toolchain_id
        self._tmp_seq = 0

    def make_key(
        self,
        query_kind: UInt16,
        content_hash: ValueHash,
        dep_fingerprint: ValueHash,
    ) -> CacheKey:
        return CacheKey(
            schema_version=self.schema_version,
            toolchain_id=self.toolchain_id,
            content_hash=content_hash,
            dep_fingerprint=dep_fingerprint,
            query_kind=query_kind,
        )

    def entry_path(self, key: CacheKey) -> String:
        var n = self.root_dir.byte_length()
        if n > 0 and self.root_dir.as_bytes()[n - 1] == UInt8(ord("/")):
            return self.root_dir + key.to_filename()
        return self.root_dir + "/" + key.to_filename()

    def encode_frame(
        self, key: CacheKey, payload: Span[UInt8, _]
    ) raises -> List[UInt8]:
        if len(payload) > DISK_CACHE_MAX_ENTRY_BYTES:
            raise Error("disk cache payload exceeds maximum size")
        var total = DISK_CACHE_HEADER_SIZE + len(payload)
        var frame = List[UInt8](capacity=total)
        _write_magic(frame)
        _push_u32_le(frame, key.schema_version)
        _push_u64_le(frame, key.toolchain_id)
        _push_u64_le(frame, key.content_hash.lo)
        _push_u64_le(frame, key.content_hash.hi)
        _push_u64_le(frame, key.dep_fingerprint.lo)
        _push_u64_le(frame, key.dep_fingerprint.hi)
        _push_u16_le(frame, key.query_kind)
        _push_u16_le(frame, UInt16(0))  # flags
        _push_u32_le(frame, UInt32(len(payload)))
        _push_u32_le(frame, UInt32(0))  # reserved
        _push_u64_le(frame, UInt64(0))  # checksum placeholder
        for i in range(len(payload)):
            frame.append(payload[i])
        var chk = fnv1a_64(frame)
        _set_u64_le(frame, DISK_CACHE_CHECKSUM_OFFSET, chk)
        return frame^

    def store(
        mut self, key: CacheKey, payload: Span[UInt8, _]
    ) raises:
        """Atomically persist `payload` using temp file + `fsync` + `rename`."""
        var final_path = self.entry_path(key)
        self.store_at_path(final_path, key, payload)

    def store_at_path(
        mut self, final_path: String, key: CacheKey, payload: Span[UInt8, _]
    ) raises:
        """Atomically persist an encoded entry at an explicit path."""
        if not _ensure_dir_p(self.root_dir):
            raise Error(t"disk cache failed to create directory {self.root_dir}")

        var frame = self.encode_frame(key, payload)
        self._tmp_seq += UInt64(1)
        var pid = _posix_getpid()
        var tmp_path = String(t"{final_path}.tmp.{pid}.{self._tmp_seq}")

        var fd = _posix_open(
            tmp_path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_CLOEXEC, _MODE_0644
        )
        if fd < 0:
            raise Error(t"disk cache open failed for {tmp_path}")

        var total = len(frame)
        var written = 0
        var frame_span = ImmSpan(frame)
        var base_ptr = frame_span.unsafe_ptr().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        while written < total:
            var chunk_ptr = base_ptr.unsafe_offset(written).unsafe_bitcast[NoneType]()
            var n = _posix_write(fd, chunk_ptr, total - written)
            if n < 0:
                if _posix_errno() == _EINTR:
                    continue
                _ = _posix_close(fd)
                _ = _posix_unlink(tmp_path)
                raise Error(t"disk cache write failed for {tmp_path}")
            if n == 0:
                _ = _posix_close(fd)
                _ = _posix_unlink(tmp_path)
                raise Error(t"disk cache short write for {tmp_path}")
            written += n
        _keep_alive(base_ptr.unsafe_bitcast[NoneType]())

        if _posix_fsync(fd) != 0:
            _ = _posix_close(fd)
            _ = _posix_unlink(tmp_path)
            raise Error(t"disk cache fsync failed for {tmp_path}")

        if _posix_close(fd) != 0:
            _ = _posix_unlink(tmp_path)
            raise Error(t"disk cache close failed for {tmp_path}")

        if _posix_rename(tmp_path, final_path) != 0:
            _ = _posix_unlink(tmp_path)
            raise Error(
                t"disk cache atomic rename failed: {tmp_path} -> {final_path}"
            )
        _ = frame^

    def load(self, key: CacheKey) -> Optional[List[UInt8]]:
        var res = self.load_checked(key)
        if res.is_hit():
            return Optional(res.payload.copy())
        return None

    def load_checked(self, key: CacheKey) -> DiskCacheReadResult:
        return self.load_checked_at_path(self.entry_path(key), key)

    def load_checked_at_path(
        self, path: String, key: CacheKey
    ) -> DiskCacheReadResult:
        var fd = _posix_open(path, _O_RDONLY | _O_CLOEXEC, 0)
        if fd < 0:
            return DiskCacheReadResult(DiskCacheStatus.miss)

        var size_i64 = _posix_lseek(fd, Int64(0), _SEEK_END)
        if (
            size_i64 < Int64(DISK_CACHE_HEADER_SIZE)
            or size_i64 > Int64(DISK_CACHE_HEADER_SIZE + DISK_CACHE_MAX_ENTRY_BYTES)
        ):
            _ = _posix_close(fd)
            return DiskCacheReadResult(DiskCacheStatus.corrupt_size)

        if _posix_lseek(fd, Int64(0), _SEEK_SET) != Int64(0):
            _ = _posix_close(fd)
            return DiskCacheReadResult(DiskCacheStatus.io_error)

        var file_size = Int(size_i64)
        var raw = List[UInt8](length=file_size, fill=UInt8(0))
        var read_total = 0
        var base_ptr = raw.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        while read_total < file_size:
            var chunk_ptr = base_ptr.unsafe_offset(read_total).unsafe_bitcast[NoneType]()
            var n = _posix_read(fd, chunk_ptr, file_size - read_total)
            if n < 0:
                if _posix_errno() == _EINTR:
                    continue
                _ = _posix_close(fd)
                return DiskCacheReadResult(DiskCacheStatus.io_error)
            if n == 0:
                _ = _posix_close(fd)
                return DiskCacheReadResult(DiskCacheStatus.corrupt_size)
            read_total += n
        _keep_alive_mut(base_ptr.unsafe_bitcast[NoneType]())
        _ = _posix_close(fd)

        if not _magic_matches(raw):
            return DiskCacheReadResult(DiskCacheStatus.corrupt_magic)

        var schema_ver = _get_u32_le(raw, 8)
        var toolchain = _get_u64_le(raw, 12)
        var ch_lo = _get_u64_le(raw, 20)
        var ch_hi = _get_u64_le(raw, 28)
        var df_lo = _get_u64_le(raw, 36)
        var df_hi = _get_u64_le(raw, 44)
        var qkind = _get_u16_le(raw, 52)
        var flags = _get_u16_le(raw, 54)
        var payload_len = _get_u32_le(raw, 56)
        var reserved = _get_u32_le(raw, 60)
        var stored_chk = _get_u64_le(raw, DISK_CACHE_CHECKSUM_OFFSET)

        if flags != UInt16(0) or reserved != UInt32(0):
            return DiskCacheReadResult(DiskCacheStatus.corrupt_flags)
        if DISK_CACHE_HEADER_SIZE + Int(payload_len) != file_size:
            return DiskCacheReadResult(DiskCacheStatus.corrupt_size)

        # Verify checksum over full frame with checksum slot zeroed.
        _set_u64_le(raw, DISK_CACHE_CHECKSUM_OFFSET, UInt64(0))
        var actual_chk = fnv1a_64(raw)
        if actual_chk != stored_chk:
            return DiskCacheReadResult(DiskCacheStatus.corrupt_checksum)

        if schema_ver != key.schema_version:
            return DiskCacheReadResult(DiskCacheStatus.mismatch_schema)
        if toolchain != key.toolchain_id:
            return DiskCacheReadResult(DiskCacheStatus.mismatch_toolchain)
        if qkind != key.query_kind:
            return DiskCacheReadResult(DiskCacheStatus.mismatch_kind)
        if (
            ch_lo != key.content_hash.lo
            or ch_hi != key.content_hash.hi
        ):
            return DiskCacheReadResult(DiskCacheStatus.mismatch_content)
        if (
            df_lo != key.dep_fingerprint.lo
            or df_hi != key.dep_fingerprint.hi
        ):
            return DiskCacheReadResult(DiskCacheStatus.mismatch_deps)

        var plen = Int(payload_len)
        var out = List[UInt8](capacity=plen)
        for i in range(plen):
            out.append(raw[DISK_CACHE_HEADER_SIZE + i])
        return DiskCacheReadResult(DiskCacheStatus.hit, out^)

    def delete_entry(self, key: CacheKey) -> Bool:
        return _posix_unlink(self.entry_path(key)) == 0
