"""Portable POSIX read-only `mmap`/`munmap` region and atomic file writer.

Promoted from S0 (`spikes/s0_mmap_base/spike_mmap.mojo`) for production use in
`mo_v4.mojoc_base`:
- Immediate `close(fd)` after `mmap` (zero retained file descriptors).
- Uses `lseek(fd, 0, SEEK_END)` to avoid fragile OS-specific `struct stat`
  padding layouts.
- Portable Linux (`x86_64`/`aarch64`) and macOS (`arm64`) flag definitions,
  including `num_fixed_args=2` for variadic POSIX `open`.
- Zero-copy `Span` and `StringSpan` views tied to the owning `MmapRegion`'s
  immutable origin (`ImmOrigin(o)`) so ASAP destruction cannot unmap pages
  while borrowed views remain live.
- Atomic file writer (`write` loop -> `fsync` -> `close` -> `rename`).
"""

from std.ffi import c_int, c_long, c_size_t, c_ssize_t, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
)
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of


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

comptime _EINTR: Int32 = 4
comptime _EEXIST: Int32 = 17
comptime _MODE_0644: c_int = 0o644
comptime _MODE_0755: c_int = 0o755

comptime DEFAULT_MAX_MMAP_SIZE: Int64 = 512 * 1024 * 1024  # 512 MiB safety cap


# ===-----------------------------------------------------------------------===#
# Error model
# ===-----------------------------------------------------------------------===#

comptime MMAP_ERR_OK: Int32 = 0
comptime MMAP_ERR_OPEN_FAILED: Int32 = 1
comptime MMAP_ERR_SEEK_FAILED: Int32 = 2
comptime MMAP_ERR_TOO_SMALL: Int32 = 3
comptime MMAP_ERR_TOO_LARGE: Int32 = 4
comptime MMAP_ERR_MMAP_FAILED: Int32 = 5
comptime MMAP_ERR_BOUNDS_OOB: Int32 = 6
comptime MMAP_ERR_UNALIGNED: Int32 = 7
comptime MMAP_ERR_CLOSED: Int32 = 8
comptime MMAP_ERR_IO_FAILED: Int32 = 9
comptime MMAP_ERR_FSYNC_FAILED: Int32 = 10
comptime MMAP_ERR_RENAME_FAILED: Int32 = 11
comptime MMAP_ERR_MKDIR_FAILED: Int32 = 12


struct MmapError(Copyable, Movable, Writable):
    """Error reported by `MmapRegion` and POSIX atomic write helpers."""

    var code: Int32
    var sys_errno: Int32
    var detail: String

    def __init__(out self, code: Int32, sys_errno: Int32 = 0, detail: String = ""):
        self.code = code
        self.sys_errno = sys_errno
        self.detail = detail

    def label(self) -> StaticString:
        if self.code == MMAP_ERR_OK:
            return "OK"
        if self.code == MMAP_ERR_OPEN_FAILED:
            return "MMAP_ERR_OPEN_FAILED"
        if self.code == MMAP_ERR_SEEK_FAILED:
            return "MMAP_ERR_SEEK_FAILED"
        if self.code == MMAP_ERR_TOO_SMALL:
            return "MMAP_ERR_TOO_SMALL"
        if self.code == MMAP_ERR_TOO_LARGE:
            return "MMAP_ERR_TOO_LARGE"
        if self.code == MMAP_ERR_MMAP_FAILED:
            return "MMAP_ERR_MMAP_FAILED"
        if self.code == MMAP_ERR_BOUNDS_OOB:
            return "MMAP_ERR_BOUNDS_OOB"
        if self.code == MMAP_ERR_UNALIGNED:
            return "MMAP_ERR_UNALIGNED"
        if self.code == MMAP_ERR_CLOSED:
            return "MMAP_ERR_CLOSED"
        if self.code == MMAP_ERR_IO_FAILED:
            return "MMAP_ERR_IO_FAILED"
        if self.code == MMAP_ERR_FSYNC_FAILED:
            return "MMAP_ERR_FSYNC_FAILED"
        if self.code == MMAP_ERR_RENAME_FAILED:
            return "MMAP_ERR_RENAME_FAILED"
        if self.code == MMAP_ERR_MKDIR_FAILED:
            return "MMAP_ERR_MKDIR_FAILED"
        return "MMAP_ERR_UNKNOWN"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.label(), "(errno=", self.sys_errno, ")")
        if self.detail.byte_length() > 0:
            writer.write(": ", self.detail)


# ===-----------------------------------------------------------------------===#
# ASAP-safe keep-alive barriers for FFI calls
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _keep_alive_imm(p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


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
        var cstr = p.as_c_string_span()
        # `num_fixed_args=2` is required for variadic `open` ABI on macOS arm64.
        var fd = external_call["open", c_int, num_fixed_args=2](
            cstr, flags, mode
        )
        _keep_alive_imm(
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(p.as_bytes().unsafe_ptr())
            )
        )
        return fd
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
def posix_fsync(fd: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["fsync", c_int](fd)
    else:
        return -1


@inline(.always)
def posix_rename(src: String, dst: String) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var s = src
        var d = dst
        var sc = s.as_c_string_span()
        var dc = d.as_c_string_span()
        var rc = external_call["rename", c_int](sc, dc)
        _keep_alive_imm(
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(s.as_bytes().unsafe_ptr())
            )
        )
        _keep_alive_imm(
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(d.as_bytes().unsafe_ptr())
            )
        )
        return rc
    else:
        return -1


@inline(.always)
def posix_unlink(path: String) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        var cstr = p.as_c_string_span()
        var rc = external_call["unlink", c_int](cstr)
        _keep_alive_imm(
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(p.as_bytes().unsafe_ptr())
            )
        )
        return rc
    else:
        return -1


@inline(.always)
def posix_mkdir(path: String, mode: c_int = _MODE_0755) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        var cstr = p.as_c_string_span()
        var rc = external_call["mkdir", c_int](cstr, Int(mode))
        _keep_alive_imm(
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(p.as_bytes().unsafe_ptr())
            )
        )
        return rc
    else:
        return -1


@inline(.always)
def posix_getpid() -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["getpid", c_int]())
    else:
        return 0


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
def os_page_size() -> Int:
    """Return the runtime OS virtual memory page size (fallback 4096)."""
    var ps = posix_sysconf(_SC_PAGESIZE)
    return ps if ps > 0 else 4096


def posix_getenv(name: String) -> String:
    """Return environment variable value or empty string if unset."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var k = name
        var cstr = k.as_c_string_span()
        var raw = external_call["getenv", UInt](cstr)
        _keep_alive_imm(
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(k.as_bytes().unsafe_ptr())
            )
        )
        if raw == 0:
            return String("")
        var ptr = ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(raw)
        )
        var n = 0
        while ptr[unsafe_offset=n] != 0:
            n += 1
        var out = String()
        out.write(
            StringSpan(
                unsafe_from_utf8=Span[UInt8, ImmUnsafeUntrackedOrigin](
                    unsafe_ptr=ptr, length=n
                )
            )
        )
        return out^
    else:
        return String("")


# ===-----------------------------------------------------------------------===#
# Directory & atomic write helpers
# ===-----------------------------------------------------------------------===#


def ensure_dir_all(dir_path: String) raises MmapError:
    """Create `dir_path` and any missing parent directories (`mkdir -p`)."""
    var n = dir_path.byte_length()
    if n == 0:
        return
    var raw = dir_path.as_bytes()
    var cur = String()
    for i in range(n):
        var b = raw[i]
        if b == UInt8(ord("/")) and cur.byte_length() > 0:
            if posix_mkdir(cur, _MODE_0755) != 0:
                var err = posix_errno()
                if err != _EEXIST:
                    raise MmapError(MMAP_ERR_MKDIR_FAILED, err, cur)
        cur.write(StringSpan(unsafe_from_utf8=raw[i : i + 1]))
    if cur.byte_length() > 0 and cur != "/":
        if posix_mkdir(cur, _MODE_0755) != 0:
            var err = posix_errno()
            if err != _EEXIST:
                raise MmapError(MMAP_ERR_MKDIR_FAILED, err, cur)


def atomic_write_file(
    target_path: String, data: Span[UInt8, _], tmp_suffix: String = ""
) raises MmapError:
    """Atomically write `data` to `target_path` via temp file + `fsync` + `rename`."""
    var pid = posix_getpid()
    var tmp_path = String(target_path, ".tmp.", pid)
    if tmp_suffix.byte_length() > 0:
        tmp_path.write(".", tmp_suffix)

    var fd = posix_open(
        tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, _MODE_0644
    )
    if fd < 0:
        raise MmapError(MMAP_ERR_OPEN_FAILED, posix_errno(), tmp_path)

    var base = Int(data.unsafe_ptr())
    var total = len(data)
    var written = 0
    while written < total:
        var ptr = ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base + written
        )
        var n = posix_write(fd, ptr, total - written)
        if n < 0:
            var err = posix_errno()
            if err == _EINTR:
                continue
            _ = posix_close(fd)
            _ = posix_unlink(tmp_path)
            raise MmapError(MMAP_ERR_IO_FAILED, err, tmp_path)
        if n == 0:
            _ = posix_close(fd)
            _ = posix_unlink(tmp_path)
            raise MmapError(MMAP_ERR_IO_FAILED, 0, tmp_path)
        written += n

    _keep_alive_imm(
        ImmOpaquePointer[ImmUnsafeUntrackedOrigin](unsafe_from_address=base)
    )

    if posix_fsync(fd) != 0:
        var err = posix_errno()
        _ = posix_close(fd)
        _ = posix_unlink(tmp_path)
        raise MmapError(MMAP_ERR_FSYNC_FAILED, err, tmp_path)

    if posix_close(fd) != 0:
        var err = posix_errno()
        _ = posix_unlink(tmp_path)
        raise MmapError(MMAP_ERR_IO_FAILED, err, tmp_path)

    if posix_rename(tmp_path, target_path) != 0:
        var err = posix_errno()
        _ = posix_unlink(tmp_path)
        raise MmapError(MMAP_ERR_RENAME_FAILED, err, target_path)


# ===-----------------------------------------------------------------------===#
# Production RAII non-copyable MmapRegion
# ===-----------------------------------------------------------------------===#


struct MmapRegion(Movable):
    """Unique owner of a read-only POSIX `mmap` region (non-copyable).

    Closes the underlying file descriptor immediately after `mmap` succeeds so
    long-running `mo-lsp` sessions hold zero open FDs per mapped base image.
    Wrap in `mo_v4.base.FrozenArc[MmapRegion]` (or inside `FrozenBaseImage`)
    for lock-free immutable sharing across worker threads.
    """

    var _ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _len: Int

    def __init__(
        out self,
        ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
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
    def open_readonly(
        path: String,
        min_size: Int = 0,
        max_size: Int64 = DEFAULT_MAX_MMAP_SIZE,
    ) raises MmapError -> MmapRegion:
        """Open `path` read-only, map via `PROT_READ | MAP_PRIVATE`, and close fd."""
        var fd = posix_open(path, O_RDONLY | O_CLOEXEC, 0)
        if fd < 0:
            raise MmapError(MMAP_ERR_OPEN_FAILED, posix_errno(), path)

        # Use lseek(SEEK_END) so sizing avoids OS-specific struct stat padding.
        var sz = posix_lseek(fd, 0, SEEK_END)
        if sz < 0:
            var err = posix_errno()
            _ = posix_close(fd)
            raise MmapError(MMAP_ERR_SEEK_FAILED, err, path)

        if sz < Int64(min_size):
            _ = posix_close(fd)
            raise MmapError(MMAP_ERR_TOO_SMALL, 0, path)

        if sz > max_size:
            _ = posix_close(fd)
            raise MmapError(MMAP_ERR_TOO_LARGE, 0, path)

        if sz == 0:
            _ = posix_close(fd)
            return MmapRegion(None, 0)

        var file_len = Int(sz)
        var null_addr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        var mapped = posix_mmap(
            null_addr, file_len, PROT_READ, MAP_PRIVATE, fd, 0
        )
        var map_err = posix_errno()
        # POSIX guarantees mappings stay valid after close(fd).
        _ = posix_close(fd)

        if not mapped:
            raise MmapError(MMAP_ERR_MMAP_FAILED, map_err, path)

        return MmapRegion(mapped, file_len)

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
        """Apply POSIX `madvise` hint over the mapped region."""
        if not self._ptr:
            return -1
        return posix_madvise(self._ptr.unsafe_value(), self._len, advice)

    def advise_normal(self) -> c_int:
        return self.advise(MADV_NORMAL)

    def advise_random(self) -> c_int:
        return self.advise(MADV_RANDOM)

    def advise_sequential(self) -> c_int:
        return self.advise(MADV_SEQUENTIAL)

    def advise_willneed(self) -> c_int:
        return self.advise(MADV_WILLNEED)

    @inline(.always)
    def as_bytes[o: Origin, //](ref[o] self) -> Span[UInt8, ImmOrigin(o)]:
        """Return a zero-copy byte view bound to `self`'s immutable origin."""
        if not self._ptr or self._len == 0:
            return Span[UInt8, ImmOrigin(o)]()
        var ptr = ImmPointer[UInt8, ImmOrigin(o)](
            unsafe_from_address=Int(self._ptr.unsafe_value())
        )
        return Span[UInt8, ImmOrigin(o)](unsafe_ptr=ptr, length=self._len)

    def as_span[
        o: Origin, //, T: AnyType
    ](
        ref[o] self, byte_offset: Int, count: Int
    ) raises MmapError -> Span[T, ImmOrigin(o)]:
        """Return a bounds- and alignment-checked zero-copy typed `Span`."""
        if not self._ptr:
            if count == 0 and byte_offset == 0:
                return Span[T, ImmOrigin(o)]()
            raise MmapError(MMAP_ERR_CLOSED)
        if byte_offset < 0 or count < 0 or byte_offset > self._len:
            raise MmapError(MMAP_ERR_BOUNDS_OOB)
        var elem_sz = size_of[T]()
        if elem_sz > 0 and count > (self._len - byte_offset) // elem_sz:
            raise MmapError(MMAP_ERR_BOUNDS_OOB)
        var addr = Int(self._ptr.unsafe_value()) + byte_offset
        var elem_align = align_of[T]()
        if elem_align > 1 and (addr % elem_align) != 0:
            raise MmapError(MMAP_ERR_UNALIGNED)
        var ptr = ImmPointer[T, ImmOrigin(o)](unsafe_from_address=addr)
        return Span[T, ImmOrigin(o)](unsafe_ptr=ptr, length=count)

    @inline(.always)
    def as_span_unchecked[
        o: Origin, //, T: AnyType
    ](
        ref[o] self, byte_offset: Int, count: Int
    ) -> Span[T, ImmOrigin(o)]:
        """Return a zero-copy typed `Span` after caller validated bounds/alignment."""
        var addr = self.base_addr() + byte_offset
        var ptr = ImmPointer[T, ImmOrigin(o)](unsafe_from_address=addr)
        return Span[T, ImmOrigin(o)](unsafe_ptr=ptr, length=count)

    def as_string_span[
        o: Origin, //
    ](
        ref[o] self, byte_offset: Int, byte_len: Int
    ) raises MmapError -> StringSpan[ImmOrigin(o)]:
        """Return a bounds-checked zero-copy UTF-8 `StringSpan`."""
        var bytes = self.as_span[UInt8](byte_offset, byte_len)
        return StringSpan(unsafe_from_utf8=bytes)

    @inline(.always)
    def as_string_span_unchecked[
        o: Origin, //
    ](ref[o] self, byte_offset: Int, byte_len: Int) -> StringSpan[ImmOrigin(o)]:
        """Return a zero-copy UTF-8 `StringSpan` after caller validated bounds."""
        var bytes = self.as_span_unchecked[UInt8](byte_offset, byte_len)
        return StringSpan(unsafe_from_utf8=bytes)

    def close(mut self):
        """Idempotently unmap the region early (also run automatically on drop)."""
        if self._ptr:
            _ = posix_munmap(self._ptr.unsafe_value(), self._len)
            self._ptr = None
            self._len = 0
