"""Virtual filesystem abstraction, durability tiers, immutable `FileText`, and thread-safe `VfsStore`."""

from std.collections import Dict, List, Optional, Set
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.hash import Hashable, Hasher
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    alloc,
    dealloc,
)
from std.os import listdir
from std.os.path import (
    basename,
    dirname,
    exists as os_exists,
    is_absolute,
    isdir as os_isdir,
    join,
    normpath,
    realpath as os_realpath,
)
from std.pathlib import cwd as os_cwd
from std.sys import CompilationTarget

from mo_v4.base.hash import hash128
from mo_v4.base.ids import FileId
from mo_v4.base.sync import FrozenArc
from perno.spi import SpinLock, Sync


# ===-----------------------------------------------------------------------===#
# Portable POSIX constants and wrappers for `OsFileSystem`
# ===-----------------------------------------------------------------------===#

comptime _O_RDONLY: c_int = 0
comptime _O_CLOEXEC: c_int = (
    0x01000000 if CompilationTarget.is_macos() else 0x00080000
)
comptime _SEEK_SET: c_int = 0
comptime _SEEK_END: c_int = 2
comptime _EINTR: Int32 = 4
comptime _ENOENT: Int32 = 2
comptime _ENOTDIR: Int32 = 20
comptime _EINVAL: Int32 = 22
comptime _ESPIPE: Int32 = 29
comptime _CHUNK_BYTES: Int = 65536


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
        # `num_fixed_args=2` matches the variadic `open` ABI on macOS arm64.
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
def _posix_readlink_is_symlink(path: String) -> Int8:
    """Return 1 if `path` is a symlink, 0 if non-symlink or absent, -1 on other errors.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        var buf = Array[UInt8, 64](fill=UInt8(0))
        var n = external_call["readlink", c_ssize_t](
            p.as_c_string_span(),
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(buf.unsafe_ptr())
            ),
            c_size_t(64),
        )
        _ = buf[0]
        _ = p.byte_length()
        if n >= 0:
            return Int8(1)
        var err = _posix_errno()
        if err == _ENOENT or err == _ENOTDIR or err == _EINVAL:
            return Int8(0)
        return Int8(-1)
    else:
        return Int8(-1)


def _posix_read_all_bytes(path: String) raises -> List[UInt8]:
    """Read all bytes of `path` using POSIX `open`/`lseek`/`read`/`close`."""
    if path.byte_length() == 0:
        raise Error("cannot read empty path")
    if os_isdir(path):
        raise Error(t"path is a directory: '{path}'")

    var fd = _posix_open(path, _O_RDONLY | _O_CLOEXEC, 0)
    if fd < 0:
        var err = _posix_errno()
        raise Error(t"failed to open '{path}' (errno={err})")

    var size = _posix_lseek(fd, 0, _SEEK_END)
    if size >= 0:
        if _posix_lseek(fd, 0, _SEEK_SET) < 0:
            var err = _posix_errno()
            _ = _posix_close(fd)
            raise Error(t"failed to rewind '{path}' (errno={err})")

        var out = List[UInt8](length=Int(size), fill=UInt8(0))
        var offset = 0
        var target = Int(size)
        while offset < target:
            var remaining = target - offset
            var addr = Int(out.unsafe_ptr()) + offset
            var n = _posix_read(
                fd,
                MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=addr
                ),
                remaining,
            )
            if n < 0:
                var err = _posix_errno()
                if err == _EINTR:
                    continue
                _ = _posix_close(fd)
                raise Error(t"failed to read '{path}' (errno={err})")
            if n == 0:
                break
            offset += n

        if offset < target:
            out.shrink(offset)

        # Handle files that grew concurrently between `lseek` and `read` EOF.
        var chunk = List[UInt8](length=_CHUNK_BYTES, fill=UInt8(0))
        while True:
            var addr = Int(chunk.unsafe_ptr())
            var n = _posix_read(
                fd,
                MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=addr
                ),
                _CHUNK_BYTES,
            )
            if n < 0:
                var err = _posix_errno()
                if err == _EINTR:
                    continue
                _ = _posix_close(fd)
                raise Error(t"failed to read '{path}' (errno={err})")
            if n == 0:
                break
            for i in range(n):
                out.append(chunk[i])

        _ = len(chunk)
        _ = _posix_close(fd)
        return out^

    var seek_err = _posix_errno()
    if seek_err != _ESPIPE:
        _ = _posix_close(fd)
        raise Error(t"failed to seek '{path}' (errno={seek_err})")

    # Non-seekable stream (e.g., FIFO/pipe): read in chunks until EOF.
    var stream_out = List[UInt8]()
    var chunk = List[UInt8](length=_CHUNK_BYTES, fill=UInt8(0))
    while True:
        var addr = Int(chunk.unsafe_ptr())
        var n = _posix_read(
            fd,
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=addr
            ),
            _CHUNK_BYTES,
        )
        if n < 0:
            var err = _posix_errno()
            if err == _EINTR:
                continue
            _ = _posix_close(fd)
            raise Error(t"failed to read '{path}' (errno={err})")
        if n == 0:
            break
        for i in range(n):
            stream_out.append(chunk[i])
    _ = len(chunk)
    _ = _posix_close(fd)
    return stream_out^


# ===-----------------------------------------------------------------------===#
# Path Normalization Helpers
# ===-----------------------------------------------------------------------===#


def _strip_trailing_slash(path: String) -> String:
    var p = normpath(path)
    var n = p.byte_length()
    if n > 1 and p.as_bytes()[n - 1] == UInt8(ord("/")):
        return String(p[byte = 0 : n - 1])
    return p^


def _os_realpath_with_ancestor(abs_norm: String) -> String:
    """Resolve OS symlinks for `abs_norm`, or for its nearest existing ancestor.
    """
    if abs_norm.byte_length() == 0:
        return String("")
    if os_exists(abs_norm):
        try:
            return _strip_trailing_slash(os_realpath(abs_norm))
        except:
            return abs_norm.copy()

    var suffix = List[String]()
    var cur = abs_norm.copy()
    var steps = 0
    while cur.byte_length() > 0 and steps < 256:
        var parent = dirname(cur)
        var leaf = basename(cur)
        if parent == cur or parent.byte_length() == 0:
            break
        suffix.append(leaf^)
        cur = parent^
        if os_exists(cur):
            var resolved = cur.copy()
            try:
                resolved = os_realpath(cur)
            except:
                pass
            var out = _strip_trailing_slash(resolved)
            var idx = len(suffix) - 1
            while idx >= 0:
                out = join(out, suffix[idx])
                idx -= 1
            return _strip_trailing_slash(out)
        steps += 1
    return abs_norm.copy()


# ===-----------------------------------------------------------------------===#
# `Durability` and `FileText`
# ===-----------------------------------------------------------------------===#


struct Durability(
    Copyable,
    Defaultable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    RegisterPassable,
    Writable,
):
    """Input durability tier (higher tiers change less frequently)."""

    var raw: UInt8

    comptime LOW: Self = Self(UInt8(0))
    """Open editor buffers (frequently edited)."""
    comptime MEDIUM: Self = Self(UInt8(1))
    """Closed workspace source files on disk."""
    comptime HIGH: Self = Self(UInt8(2))
    """Base / stdlib / `.mojoc` inputs (rarely or never edited)."""

    def __init__(out self):
        self.raw = UInt8(1)

    def __init__(out self, raw: UInt8):
        self.raw = raw

    def __eq__(self, rhs: Self) -> Bool:
        return self.raw == rhs.raw

    def __ne__(self, rhs: Self) -> Bool:
        return self.raw != rhs.raw

    def __lt__(self, rhs: Self) -> Bool:
        return self.raw < rhs.raw

    def __le__(self, rhs: Self) -> Bool:
        return self.raw <= rhs.raw

    def __gt__(self, rhs: Self) -> Bool:
        return self.raw > rhs.raw

    def __ge__(self, rhs: Self) -> Bool:
        return self.raw >= rhs.raw

    def __hash__(self, mut hasher: Some[Hasher]):
        self.raw.__hash__(hasher)

    def write_to(self, mut writer: Some[Writer]):
        if self.raw == UInt8(0):
            writer.write("LOW")
        elif self.raw == UInt8(1):
            writer.write("MEDIUM")
        elif self.raw == UInt8(2):
            writer.write("HIGH")
        else:
            writer.write("Durability(", self.raw, ")")


struct FileText(Copyable, Deinitable, Equatable, Movable):
    """Immutable UTF-8 file text snapshot with 128-bit content hash and byte length.
    """

    var _text: String
    var _hash_lo: UInt64
    var _hash_hi: UInt64
    var _byte_len: UInt64

    def __init__(out self, var text: String):
        var bytes = text.as_bytes()
        var h = hash128(bytes)
        self._byte_len = UInt64(len(bytes))
        self._hash_lo = h[0]
        self._hash_hi = h[1]
        self._text = text^

    def __init__(
        out self,
        var text: String,
        hash_lo: UInt64,
        hash_hi: UInt64,
        byte_len: UInt64,
    ):
        self._text = text^
        self._hash_lo = hash_lo
        self._hash_hi = hash_hi
        self._byte_len = byte_len

    def text[o: Origin, //](ref[o] self) -> ref[ImmOrigin(o)] String:
        """Borrow the immutable UTF-8 text tied to `self`'s origin."""
        return self._text

    def as_bytes(
        self,
    ) -> Span[UInt8, String._InteriorOrigin[origin_of(self._text)]]:
        """Borrow the UTF-8 byte span tied to `self`'s origin."""
        return self._text.as_bytes()

    def byte_length(self) -> UInt64:
        return self._byte_len

    def content_hash(self) -> Tuple[UInt64, UInt64]:
        return (self._hash_lo, self._hash_hi)

    def hash_lo(self) -> UInt64:
        return self._hash_lo

    def hash_hi(self) -> UInt64:
        return self._hash_hi

    def same_content(self, rhs: Self) -> Bool:
        return (
            self._byte_len == rhs._byte_len
            and self._hash_lo == rhs._hash_lo
            and self._hash_hi == rhs._hash_hi
            and self._text == rhs._text
        )

    def __eq__(self, rhs: Self) -> Bool:
        return self.same_content(rhs)


# ===-----------------------------------------------------------------------===#
# `FileSystem` trait, `OsFileSystem`, `InMemoryFileSystem`, `AnyFileSystem`
# ===-----------------------------------------------------------------------===#


trait FileSystem:
    """Abstract filesystem interface decoupling VFS reads from raw OS calls."""

    def read_file(self, path: String) raises -> String:
        ...

    def exists(self, path: String) -> Bool:
        ...

    def is_dir(self, path: String) -> Bool:
        ...

    def list_dir(self, path: String) raises -> List[String]:
        ...


struct OsFileSystem(Copyable, FileSystem, Movable):
    """OS-backed `FileSystem` performing POSIX file reads (`open`/`lseek`/`read`/`close`).
    """

    def __init__(out self):
        pass

    def read_file(self, path: String) raises -> String:
        var raw = _posix_read_all_bytes(path)
        try:
            return String(from_utf8=raw)
        except err:
            raise Error(t"invalid UTF-8 in '{path}': {err.copy()}")

    def exists(self, path: String) -> Bool:
        if path.byte_length() == 0:
            return False
        return os_exists(path)

    def is_dir(self, path: String) -> Bool:
        if path.byte_length() == 0:
            return False
        return os_isdir(path)

    def list_dir(self, path: String) raises -> List[String]:
        var entries = listdir(path)
        sort(entries)
        return entries^

    def realpath(self, path: String) -> String:
        if path.byte_length() == 0:
            return String("")
        if os_exists(path):
            try:
                return _strip_trailing_slash(os_realpath(path))
            except:
                pass
        return _strip_trailing_slash(path)

    def cwd(self) -> String:
        try:
            return os_cwd().path
        except:
            return String(".")


struct InMemoryFileSystem(Copyable, FileSystem, Movable):
    """Deterministic in-memory `FileSystem` with optional OS fallback."""

    var working_dir: String
    var fallback_to_os: Bool
    var files: Dict[String, String]
    var dirs: Set[String]
    var tombstones: Set[String]
    var symlinks: Dict[String, String]

    def __init__(
        out self,
        working_dir: String = "/",
        fallback_to_os: Bool = False,
    ):
        self.fallback_to_os = fallback_to_os
        var wd = working_dir.copy()
        if wd.byte_length() == 0:
            wd = OsFileSystem().cwd() if fallback_to_os else String("/")
        elif fallback_to_os and not is_absolute(wd):
            wd = join(OsFileSystem().cwd(), wd)
        if fallback_to_os:
            self.working_dir = _os_realpath_with_ancestor(
                _strip_trailing_slash(wd)
            )
        else:
            self.working_dir = _strip_trailing_slash(wd)
        self.files = Dict[String, String]()
        self.dirs = Set[String]()
        self.tombstones = Set[String]()
        self.symlinks = Dict[String, String]()
        self.dirs.add(String("/"))
        var init_wd = self.working_dir.copy()
        self._ensure_parent_dirs(init_wd)
        self.dirs.add(init_wd^)

    def _normalize(self, path: String) -> String:
        if path.byte_length() == 0:
            return String("")
        var abs_p = path.copy()
        if not is_absolute(abs_p):
            abs_p = join(self.working_dir, abs_p)
        var stripped = _strip_trailing_slash(abs_p)
        if self.fallback_to_os:
            return _os_realpath_with_ancestor(stripped)
        return stripped^

    def _resolve_symlinks(self, norm_path: String) -> String:
        var cur = norm_path.copy()
        var steps = 0
        while steps < 32:
            if case .some(target) = self.symlinks.find(cur):
                cur = self._normalize(target)
                steps += 1
            else:
                break
        return cur^

    def _ensure_parent_dirs(mut self, norm_path: String):
        var cur = dirname(norm_path)
        var steps = 0
        while cur.byte_length() > 0 and steps < 256:
            var clean = _strip_trailing_slash(cur)
            self.dirs.add(clean.copy())
            self.tombstones.discard(clean)
            var parent = dirname(clean)
            if parent == clean or parent.byte_length() == 0:
                break
            cur = parent^
            steps += 1

    def set_cwd(mut self, dir_path: String):
        var norm = self._normalize(dir_path)
        self.working_dir = norm.copy()
        self._ensure_parent_dirs(norm)
        self.dirs.add(norm^)

    def mkdir(mut self, path: String):
        var norm = self._normalize(path)
        if norm.byte_length() == 0:
            return
        self._ensure_parent_dirs(norm)
        self.dirs.add(norm.copy())
        self.tombstones.discard(norm)

    def write_file(mut self, path: String, text: String):
        var norm = self._normalize(path)
        if norm.byte_length() == 0:
            return
        self._ensure_parent_dirs(norm)
        self.tombstones.discard(norm)
        self.files[norm] = text.copy()

    def remove_file(mut self, path: String):
        var norm = self._normalize(path)
        _ = self.files.pop(norm, String(""))
        self.dirs.discard(norm)
        if self.fallback_to_os:
            self.tombstones.add(norm^)

    def add_symlink(mut self, link_path: String, target_path: String):
        var norm_link = self._normalize(link_path)
        var norm_target = self._normalize(target_path)
        self._ensure_parent_dirs(norm_link)
        self.symlinks[norm_link] = norm_target^

    def _has_virtual_children(self, norm_dir: String) -> Bool:
        var prefix = String("/") if norm_dir == "/" else String(norm_dir, "/")
        for fk in self.files.keys():
            if fk.startswith(prefix):
                return True
        for dk in self.dirs:
            if dk != norm_dir and dk.startswith(prefix):
                return True
        for sk in self.symlinks.keys():
            if sk.startswith(prefix):
                return True
        return False

    def read_file(self, path: String) raises -> String:
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            raise Error(t"file not found: '{path}'")
        if case .some(txt) = self.files.find(norm):
            return txt.copy()
        if self.fallback_to_os:
            return OsFileSystem().read_file(norm)
        raise Error(t"file not found in virtual filesystem: '{path}'")

    def exists(self, path: String) -> Bool:
        if path.byte_length() == 0:
            return False
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            return False
        if norm in self.files or norm in self.dirs:
            return True
        if self._has_virtual_children(norm):
            return True
        if self.fallback_to_os:
            return OsFileSystem().exists(norm)
        return False

    def is_dir(self, path: String) -> Bool:
        if path.byte_length() == 0:
            return False
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            return False
        if norm in self.files:
            return False
        if norm in self.dirs or self._has_virtual_children(norm):
            return True
        if self.fallback_to_os:
            return OsFileSystem().is_dir(norm)
        return False

    def _collect_direct_child_name(
        self,
        candidate: String,
        prefix: String,
        mut seen: Set[String],
        mut out: List[String],
    ):
        if not candidate.startswith(prefix):
            return
        var rest = String(candidate[byte = prefix.byte_length() :])
        if rest.byte_length() == 0:
            return
        var child_name = rest.copy()
        if case .some(slash_idx) = rest.find("/"):
            if slash_idx == 0:
                return
            child_name = String(rest[byte=0:slash_idx])
        if child_name.byte_length() == 0 or child_name in seen:
            return
        var full_child = String("/", child_name) if prefix == "/" else String(
            prefix, child_name
        )
        if full_child in self.tombstones:
            return
        seen.add(child_name.copy())
        out.append(child_name^)

    def list_dir(self, path: String) raises -> List[String]:
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            raise Error(t"directory not found: '{path}'")
        if not self.is_dir(norm):
            raise Error(t"not a directory: '{path}'")

        var prefix = String("/") if norm == "/" else String(norm, "/")
        var seen = Set[String]()
        var out = List[String]()

        if self.fallback_to_os and OsFileSystem().is_dir(norm):
            try:
                var os_ents = OsFileSystem().list_dir(norm)
                for i in range(len(os_ents)):
                    var name = os_ents[i]
                    var full = String("/", name) if prefix == "/" else String(
                        prefix, name
                    )
                    if full not in self.tombstones and name not in seen:
                        seen.add(name.copy())
                        out.append(name.copy())
            except:
                pass

        for fk in self.files.keys():
            self._collect_direct_child_name(fk, prefix, seen, out)
        for dk in self.dirs:
            if dk != norm:
                self._collect_direct_child_name(dk, prefix, seen, out)
        for sk in self.symlinks.keys():
            self._collect_direct_child_name(sk, prefix, seen, out)

        sort(out)
        return out^

    def realpath(self, path: String) -> String:
        if path.byte_length() == 0:
            return String("")
        return self._resolve_symlinks(self._normalize(path))

    def cwd(self) -> String:
        return self.working_dir.copy()


union AnyFileSystem(Copyable, FileSystem, Movable):
    """Concrete `FileSystem` union avoiding generic monomorphization bloat."""

    case os(OsFileSystem)
    case memory(InMemoryFileSystem)

    def read_file(self, path: String) raises -> String:
        match self:
            case .os(fs):
                return fs.read_file(path)
            case .memory(fs):
                return fs.read_file(path)

    def exists(self, path: String) -> Bool:
        match self:
            case .os(fs):
                return fs.exists(path)
            case .memory(fs):
                return fs.exists(path)

    def is_dir(self, path: String) -> Bool:
        match self:
            case .os(fs):
                return fs.is_dir(path)
            case .memory(fs):
                return fs.is_dir(path)

    def list_dir(self, path: String) raises -> List[String]:
        match self:
            case .os(fs):
                return fs.list_dir(path)
            case .memory(fs):
                return fs.list_dir(path)

    def realpath(self, path: String) -> String:
        match self:
            case .os(fs):
                return fs.realpath(path)
            case .memory(fs):
                return fs.realpath(path)

    def cwd(self) -> String:
        match self:
            case .os(fs):
                return fs.cwd()
            case .memory(fs):
                return fs.cwd()

    def is_os_backed(self) -> Bool:
        match self:
            case .os(_):
                return True
            case .memory(mem):
                return mem.fallback_to_os

    def is_pure_os(self) -> Bool:
        match self:
            case .os(_):
                return True
            case .memory(_):
                return False


# ===-----------------------------------------------------------------------===#
# `VfsStore`: thread-safe overlay store with monotonic `FileId`s and dedup
# ===-----------------------------------------------------------------------===#


struct _VfsEntry(Copyable, Deinitable, Movable):
    var path: String
    var text: Optional[FrozenArc[FileText]]
    var durability: Durability
    var version: UInt64
    var state_epoch: UInt64
    var is_overlay: Bool
    var has_last_content: Bool
    var last_hash_lo: UInt64
    var last_hash_hi: UInt64
    var last_byte_len: UInt64

    def __init__(out self, var path: String):
        self.path = path^
        self.text = None
        self.durability = Durability.MEDIUM
        self.version = UInt64(0)
        self.state_epoch = UInt64(0)
        self.is_overlay = False
        self.has_last_content = False
        self.last_hash_lo = UInt64(0)
        self.last_hash_hi = UInt64(0)
        self.last_byte_len = UInt64(0)


struct _VfsState(Deinitable, not Movable):
    var lock: SpinLock
    var base_fs: AnyFileSystem
    var path_to_id: Dict[String, FileId]
    var entries: List[_VfsEntry]
    var overlay_indices: List[Int]
    var dir_realpath_cache: Dict[String, String]
    var path_norm_cache: Dict[String, String]
    var change_epoch: UInt64

    def __init__(out self, var base_fs: AnyFileSystem):
        self.lock = SpinLock()
        self.base_fs = base_fs^
        self.path_to_id = Dict[String, FileId]()
        self.entries = List[_VfsEntry]()
        self.overlay_indices = List[Int]()
        self.dir_realpath_cache = Dict[String, String]()
        self.path_norm_cache = Dict[String, String]()
        self.change_epoch = UInt64(0)


def _add_overlay_index_locked(
    st: MutPointer[_VfsState, MutUnsafeUntrackedOrigin], idx: Int
):
    if not st[].entries[idx].is_overlay:
        st[].entries[idx].is_overlay = True
        st[].overlay_indices.append(idx)


def _remove_overlay_index_locked(
    st: MutPointer[_VfsState, MutUnsafeUntrackedOrigin], idx: Int
):
    if st[].entries[idx].is_overlay:
        st[].entries[idx].is_overlay = False
        var n = len(st[].overlay_indices)
        for i in range(n):
            if st[].overlay_indices[i] == idx:
                var last = n - 1
                if i != last:
                    st[].overlay_indices[i] = st[].overlay_indices[last]
                _ = st[].overlay_indices.pop()
                break


def _set_entry_text_locked(
    mut entry: _VfsEntry,
    text: String,
    hash_lo: UInt64,
    hash_hi: UInt64,
    byte_len: UInt64,
) -> Bool:
    """Install `text` into `entry`, bumping `version` iff content changed.

    Returns True when `entry.version` was incremented.
    """
    var same_as_last = (
        entry.has_last_content
        and entry.last_byte_len == byte_len
        and entry.last_hash_lo == hash_lo
        and entry.last_hash_hi == hash_hi
    )
    if case .some(existing) = entry.text:
        ref cur = existing.get()
        if (
            same_as_last
            and cur.byte_length() == byte_len
            and cur.text() == text
        ):
            return False
        if (
            cur.byte_length() == byte_len
            and cur.hash_lo() == hash_lo
            and cur.hash_hi() == hash_hi
            and cur.text() == text
        ):
            entry.has_last_content = True
            entry.last_hash_lo = hash_lo
            entry.last_hash_hi = hash_hi
            entry.last_byte_len = byte_len
            return False

    var arc = FrozenArc(FileText(text.copy(), hash_lo, hash_hi, byte_len))
    entry.text = Optional(arc)
    entry.has_last_content = True
    entry.last_hash_lo = hash_lo
    entry.last_hash_hi = hash_hi
    entry.last_byte_len = byte_len
    if same_as_last:
        return False
    entry.version += UInt64(1)
    return True


def _clear_entry_content_locked(mut entry: _VfsEntry) -> Bool:
    """Clear content when backing file is absent; bump version if previously present.
    """
    entry.text = None
    if entry.has_last_content:
        entry.has_last_content = False
        entry.last_hash_lo = UInt64(0)
        entry.last_hash_hi = UInt64(0)
        entry.last_byte_len = UInt64(0)
        entry.version += UInt64(1)
        return True
    return False


struct VfsStore(Deinitable, Movable, Sync):
    """Thread-safe virtual file overlay store guarded by `perno.spi.SpinLock`.

    - Maps normalized canonical paths <-> monotonic, never-reused `FileId`s.
    - Stores immutable `FrozenArc[FileText]` snapshots and `Durability` tiers.
    - Content-hash deduplicates updates: setting identical text never bumps `version`.
    - Releases the lock before backing filesystem reads to avoid blocking readers/writers.
    """

    var _state: Optional[MutPointer[_VfsState, MutUnsafeUntrackedOrigin]]

    @staticmethod
    def _alloc_state(
        var base_fs: AnyFileSystem,
    ) -> MutPointer[_VfsState, MutUnsafeUntrackedOrigin]:
        var ptr = alloc(Layout[_VfsState](length=1)).unsafe_leak()

        def _init_state() -> _VfsState:
            return _VfsState(AnyFileSystem.os(OsFileSystem()))

        ptr.unsafe_write(init_with=_init_state)
        ptr[].base_fs = base_fs^
        return ptr

    def __init__(out self):
        self._state = Optional(
            Self._alloc_state(AnyFileSystem.os(OsFileSystem()))
        )

    def __init__(out self, var base_fs: AnyFileSystem):
        self._state = Optional(Self._alloc_state(base_fs^))

    def __init__(out self, var os_fs: OsFileSystem):
        self._state = Optional(Self._alloc_state(AnyFileSystem.os(os_fs^)))

    def __init__(out self, var mem_fs: InMemoryFileSystem):
        self._state = Optional(Self._alloc_state(AnyFileSystem.memory(mem_fs^)))

    def __init__(out self, *, deinit move: Self):
        self._state = move._state

    def __deinit__(deinit self):
        if case .some(ptr) = self._state:
            ptr.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=ptr,
                    layout=Layout[_VfsState](length=1),
                )
            )

    @staticmethod
    def in_memory(var mem_fs: InMemoryFileSystem) -> Self:
        return Self(AnyFileSystem.memory(mem_fs^))

    @inline(.always)
    def _ptr(self) -> MutPointer[_VfsState, MutUnsafeUntrackedOrigin]:
        return self._state.value()

    def normalize_path(self, path: String) -> String:
        """Canonicalize `path` consistently across OS symlinks and virtual overlays.
        """
        if path.byte_length() == 0:
            return String("")
        var st = self._ptr()
        var abs_p = path.copy()
        if not is_absolute(abs_p):
            abs_p = join(st[].base_fs.cwd(), abs_p)
        var abs_norm = _strip_trailing_slash(abs_p)
        if not st[].base_fs.is_pure_os():
            if st[].base_fs.is_os_backed():
                return _os_realpath_with_ancestor(abs_norm)
            return st[].base_fs.realpath(abs_norm)

        st[].lock.lock()
        if case .some(cached) = st[].path_norm_cache.find(abs_norm):
            var hit = cached.copy()
            st[].lock.unlock()
            return hit^
        var parent = dirname(abs_norm)
        var has_parent_cache = False
        var canon_parent = String("")
        if case .some(cp) = st[].dir_realpath_cache.find(parent):
            has_parent_cache = True
            canon_parent = cp.copy()
        st[].lock.unlock()

        if (
            not has_parent_cache
            and parent != abs_norm
            and parent.byte_length() > 0
        ):
            if os_isdir(parent):
                canon_parent = _os_realpath_with_ancestor(parent)
                has_parent_cache = True
                st[].lock.lock()
                if len(st[].dir_realpath_cache) > 4096:
                    st[].dir_realpath_cache.clear()
                st[].dir_realpath_cache[parent] = canon_parent.copy()
                st[].lock.unlock()

        var canon: String
        if has_parent_cache:
            var cand = _strip_trailing_slash(
                join(canon_parent, basename(abs_norm))
            )
            if _posix_readlink_is_symlink(cand) == Int8(0):
                canon = cand^
            else:
                canon = _os_realpath_with_ancestor(abs_norm)
        else:
            canon = _os_realpath_with_ancestor(abs_norm)

        st[].lock.lock()
        if len(st[].path_norm_cache) > 16384:
            st[].path_norm_cache.clear()
        st[].path_norm_cache[abs_norm] = canon.copy()
        st[].lock.unlock()
        return canon^

    def _get_or_alloc_id_locked(
        self, st: MutPointer[_VfsState, MutUnsafeUntrackedOrigin], canon: String
    ) -> FileId:
        if case .some(existing) = st[].path_to_id.find(canon):
            return existing
        var raw_idx = len(st[].entries)
        debug_assert(
            raw_idx < Int(FileId.INVALID.raw),
            "VfsStore FileId space exhausted",
        )
        var fid = FileId(UInt32(raw_idx))
        st[].entries.append(_VfsEntry(canon.copy()))
        st[].path_to_id[canon] = fid
        st[].change_epoch += UInt64(1)
        return fid

    def file_id_for_path(self, path: String) -> FileId:
        """Return the stable `FileId` for `path`, allocating a monotonic ID if unseen.
        """
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var fid = self._get_or_alloc_id_locked(st, canon)
        st[].lock.unlock()
        return fid

    def lookup_file_id(self, path: String) -> Optional[FileId]:
        """Return the `FileId` for `path` if already registered, without allocating.
        """
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var found = st[].path_to_id.find(canon)
        st[].lock.unlock()
        return found

    def path_for_file_id(self, file_id: FileId) -> Optional[String]:
        """Return the normalized path for `file_id`, or `None` if invalid/unknown.
        """
        if not file_id.is_valid():
            return None
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        if idx >= len(st[].entries):
            st[].lock.unlock()
            return None
        var out = st[].entries[idx].path.copy()
        st[].lock.unlock()
        return out^

    def file_count(self) -> Int:
        var st = self._ptr()
        st[].lock.lock()
        var n = len(st[].entries)
        st[].lock.unlock()
        return n

    def change_epoch(self) -> UInt64:
        """Return the monotonic epoch incremented on every VFS state mutation.
        """
        var st = self._ptr()
        st[].lock.lock()
        var ep = st[].change_epoch
        st[].lock.unlock()
        return ep

    def open_overlay(self, path: String, text: String) -> FileId:
        """Open (or replace) an editor overlay for `path` at `Durability.LOW`.

        Deduplicates by 128-bit content hash: opening with identical content
        does not bump `version`.
        """
        var canon = self.normalize_path(path)
        var bytes = text.as_bytes()
        var byte_len = UInt64(len(bytes))
        var h = hash128(bytes)
        var st = self._ptr()
        st[].lock.lock()
        var fid = self._get_or_alloc_id_locked(st, canon)
        var idx = Int(fid.raw)
        _add_overlay_index_locked(st, idx)
        st[].entries[idx].durability = Durability.LOW
        st[].entries[idx].state_epoch += UInt64(1)
        st[].change_epoch += UInt64(1)
        _ = _set_entry_text_locked(
            st[].entries[idx], text, h[0], h[1], byte_len
        )
        st[].lock.unlock()
        return fid

    def update_overlay(self, path: String, text: String) -> Bool:
        """Update an open overlay buffer for `path` at `Durability.LOW`.

        Returns True iff the content changed and `version` was incremented.
        """
        var canon = self.normalize_path(path)
        var bytes = text.as_bytes()
        var byte_len = UInt64(len(bytes))
        var h = hash128(bytes)
        var st = self._ptr()
        st[].lock.lock()
        var fid = self._get_or_alloc_id_locked(st, canon)
        var idx = Int(fid.raw)
        var prev_dur = st[].entries[idx].durability
        var prev_is_overlay = st[].entries[idx].is_overlay
        _add_overlay_index_locked(st, idx)
        st[].entries[idx].durability = Durability.LOW
        var changed = _set_entry_text_locked(
            st[].entries[idx], text, h[0], h[1], byte_len
        )
        if changed or prev_dur != Durability.LOW or not prev_is_overlay:
            st[].entries[idx].state_epoch += UInt64(1)
            st[].change_epoch += UInt64(1)
        st[].lock.unlock()
        return changed

    def update_overlay(self, file_id: FileId, text: String) -> Bool:
        """Update an open overlay buffer by `FileId` at `Durability.LOW`.

        Returns True iff `file_id` is valid and content changed (`version` bumped).
        """
        if not file_id.is_valid():
            return False
        var bytes = text.as_bytes()
        var byte_len = UInt64(len(bytes))
        var h = hash128(bytes)
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        if idx >= len(st[].entries):
            st[].lock.unlock()
            return False
        var prev_dur = st[].entries[idx].durability
        var prev_is_overlay = st[].entries[idx].is_overlay
        _add_overlay_index_locked(st, idx)
        st[].entries[idx].durability = Durability.LOW
        var changed = _set_entry_text_locked(
            st[].entries[idx], text, h[0], h[1], byte_len
        )
        if changed or prev_dur != Durability.LOW or not prev_is_overlay:
            st[].entries[idx].state_epoch += UInt64(1)
            st[].change_epoch += UInt64(1)
        st[].lock.unlock()
        return changed

    def _reload_unlocked(
        self,
        st: MutPointer[_VfsState, MutUnsafeUntrackedOrigin],
        idx: Int,
        expected_epoch: UInt64,
        canon: String,
    ) -> Tuple[Optional[FrozenArc[FileText]], Bool, Bool]:
        var disk_ok = False
        var disk_text = String("")
        try:
            disk_text = st[].base_fs.read_file(canon)
            disk_ok = True
        except:
            pass

        var hash_lo: UInt64 = 0
        var hash_hi: UInt64 = 0
        var byte_len: UInt64 = 0
        if disk_ok:
            var bs = disk_text.as_bytes()
            byte_len = UInt64(len(bs))
            var h = hash128(bs)
            hash_lo = h[0]
            hash_hi = h[1]

        st[].lock.lock()
        if (
            idx >= len(st[].entries)
            or st[].entries[idx].is_overlay
            or st[].entries[idx].state_epoch != expected_epoch
        ):
            var valid_idx = idx < len(st[].entries)
            var cur: Optional[FrozenArc[FileText]] = None
            var raced_empty = False
            if valid_idx:
                cur = st[].entries[idx].text
                raced_empty = (
                    not st[].entries[idx].is_overlay and not cur and disk_ok
                )
            st[].lock.unlock()
            if raced_empty:
                return (
                    Optional(
                        FrozenArc(
                            FileText(disk_text^, hash_lo, hash_hi, byte_len)
                        )
                    ),
                    False,
                    True,
                )
            return (cur, False, False)

        var changed: Bool
        if disk_ok:
            changed = _set_entry_text_locked(
                st[].entries[idx], disk_text, hash_lo, hash_hi, byte_len
            )
        else:
            changed = _clear_entry_content_locked(st[].entries[idx])
        if changed:
            st[].change_epoch += UInt64(1)
        var out = st[].entries[idx].text
        st[].lock.unlock()
        return (out, changed, False)

    def close_overlay(self, path: String):
        """Close the editor overlay for `path`, restoring disk reads at `Durability.MEDIUM`.

        Reloads backing filesystem content outside the lock. If disk content matches
        the last known content hash, `version` is not bumped; otherwise `version` bumps.
        """
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var found = st[].path_to_id.find(canon)
        if not found:
            st[].lock.unlock()
            return
        var idx = Int(found.value().raw)
        _remove_overlay_index_locked(st, idx)
        st[].entries[idx].durability = Durability.MEDIUM
        st[].entries[idx].text = None
        st[].entries[idx].state_epoch += UInt64(1)
        st[].change_epoch += UInt64(1)
        var epoch = st[].entries[idx].state_epoch
        var entry_path = st[].entries[idx].path.copy()
        st[].lock.unlock()

        _ = self._reload_unlocked(st, idx, epoch, entry_path)

    def close_overlay(self, file_id: FileId):
        """Close the editor overlay for `file_id`, restoring disk reads at `Durability.MEDIUM`.
        """
        if not file_id.is_valid():
            return
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        if idx >= len(st[].entries):
            st[].lock.unlock()
            return
        _remove_overlay_index_locked(st, idx)
        st[].entries[idx].durability = Durability.MEDIUM
        st[].entries[idx].text = None
        st[].entries[idx].state_epoch += UInt64(1)
        st[].change_epoch += UInt64(1)
        var epoch = st[].entries[idx].state_epoch
        var entry_path = st[].entries[idx].path.copy()
        st[].lock.unlock()

        _ = self._reload_unlocked(st, idx, epoch, entry_path)

    def invalidate(self, file_id: FileId):
        """Drop the cached disk `FileText` for a non-overlay `file_id`.

        Preserves the last content hash so reloading identical disk content does
        not bump `version`.
        """
        if not file_id.is_valid():
            return
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        if idx < len(st[].entries) and not st[].entries[idx].is_overlay:
            st[].entries[idx].text = None
            st[].entries[idx].state_epoch += UInt64(1)
            st[].change_epoch += UInt64(1)
        st[].lock.unlock()

    def reload_from_disk(self, file_id: FileId) -> Bool:
        """Re-read a non-overlay `file_id` from the backing filesystem.

        Returns True iff content changed and `version` was incremented.
        """
        if not file_id.is_valid():
            return False
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        if idx >= len(st[].entries) or st[].entries[idx].is_overlay:
            st[].lock.unlock()
            return False
        st[].path_norm_cache.clear()
        st[].dir_realpath_cache.clear()
        st[].entries[idx].state_epoch += UInt64(1)
        var epoch = st[].entries[idx].state_epoch
        var entry_path = st[].entries[idx].path.copy()
        st[].lock.unlock()

        var _, changed, _ = self._reload_unlocked(st, idx, epoch, entry_path)
        return changed

    def set_durability(self, file_id: FileId, durability: Durability):
        """Set the `Durability` tier for `file_id` if valid."""
        if not file_id.is_valid():
            return
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        if idx < len(st[].entries):
            st[].entries[idx].durability = durability
            st[].change_epoch += UInt64(1)
        st[].lock.unlock()

    def set_durability(self, path: String, durability: Durability) -> FileId:
        """Set the `Durability` tier for `path`, registering a `FileId` if unseen.
        """
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var fid = self._get_or_alloc_id_locked(st, canon)
        st[].entries[Int(fid.raw)].durability = durability
        st[].change_epoch += UInt64(1)
        st[].lock.unlock()
        return fid

    def durability(self, file_id: FileId) -> Durability:
        """Return the `Durability` tier for `file_id` (defaults to `MEDIUM` if invalid).
        """
        if not file_id.is_valid():
            return Durability.MEDIUM
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        var d = (
            st[].entries[idx].durability if idx
            < len(st[].entries) else Durability.MEDIUM
        )
        st[].lock.unlock()
        return d

    def has_overlay(self, file_id: FileId) -> Bool:
        if not file_id.is_valid():
            return False
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        var res = (
            st[].entries[idx].is_overlay if idx < len(st[].entries) else False
        )
        st[].lock.unlock()
        return res

    def has_overlay(self, path: String) -> Bool:
        var found = self.lookup_file_id(path)
        if not found:
            return False
        return self.has_overlay(found.value())

    def version(self, file_id: FileId) -> UInt64:
        """Return the content-hash-deduplicated monotonic version for `file_id`.
        """
        if not file_id.is_valid():
            return UInt64(0)
        var st = self._ptr()
        st[].lock.lock()
        var idx = Int(file_id.raw)
        var v = st[].entries[idx].version if idx < len(
            st[].entries
        ) else UInt64(0)
        st[].lock.unlock()
        return v

    def read(self, file_id: FileId) -> Optional[FrozenArc[FileText]]:
        """Read immutable `FrozenArc[FileText]` for `file_id` (overlay shadows disk).
        """
        if not file_id.is_valid():
            return None
        var st = self._ptr()
        var idx = Int(file_id.raw)
        var last_disk: Optional[FrozenArc[FileText]] = None
        for _ in range(32):
            st[].lock.lock()
            if idx >= len(st[].entries):
                st[].lock.unlock()
                return None
            var cached = st[].entries[idx].text
            if cached:
                st[].lock.unlock()
                return cached
            if st[].entries[idx].is_overlay:
                st[].lock.unlock()
                return None
            var epoch = st[].entries[idx].state_epoch
            var entry_path = st[].entries[idx].path.copy()
            st[].lock.unlock()

            var out, _, raced_empty = self._reload_unlocked(
                st, idx, epoch, entry_path
            )
            if not raced_empty:
                return out
            last_disk = out
        return last_disk

    def read_path(self, path: String) -> Optional[FrozenArc[FileText]]:
        """Register `path` if unseen and return its immutable `FrozenArc[FileText]`.
        """
        return self.read(self.file_id_for_path(path))

    def stat_kind(self, path: String) -> UInt8:
        """Return `0` = absent, `1` = regular file/non-dir, `2` = directory."""
        if path.byte_length() == 0:
            return UInt8(0)
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var n_ov = len(st[].overlay_indices)
        if n_ov > 0:
            var prefix = String("/") if canon == "/" else String(canon, "/")
            for k in range(n_ov):
                var idx = st[].overlay_indices[k]
                ref p = st[].entries[idx].path
                if p == canon:
                    st[].lock.unlock()
                    return UInt8(1)
                if p.startswith(prefix):
                    st[].lock.unlock()
                    return UInt8(2)
        st[].lock.unlock()
        if not st[].base_fs.exists(canon):
            return UInt8(0)
        return UInt8(2) if st[].base_fs.is_dir(canon) else UInt8(1)

    def exists(self, path: String) -> Bool:
        if path.byte_length() == 0:
            return False
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var n_ov = len(st[].overlay_indices)
        if n_ov > 0:
            var prefix = String("/") if canon == "/" else String(canon, "/")
            for k in range(n_ov):
                var idx = st[].overlay_indices[k]
                ref p = st[].entries[idx].path
                if p == canon or p.startswith(prefix):
                    st[].lock.unlock()
                    return True
        st[].lock.unlock()
        return st[].base_fs.exists(canon)

    def is_dir(self, path: String) -> Bool:
        if path.byte_length() == 0:
            return False
        var canon = self.normalize_path(path)
        var st = self._ptr()
        st[].lock.lock()
        var n_ov = len(st[].overlay_indices)
        if n_ov > 0:
            var prefix = String("/") if canon == "/" else String(canon, "/")
            for k in range(n_ov):
                var idx = st[].overlay_indices[k]
                ref p = st[].entries[idx].path
                if p == canon:
                    st[].lock.unlock()
                    return False
                if p.startswith(prefix):
                    st[].lock.unlock()
                    return True
        st[].lock.unlock()
        return st[].base_fs.is_dir(canon)

    def list_dir(self, path: String) raises -> List[String]:
        var canon = self.normalize_path(path)
        var overlay_children = List[String]()
        var has_ov = False
        var st = self._ptr()
        st[].lock.lock()
        var n_ov = len(st[].overlay_indices)
        if n_ov > 0:
            var prefix = String("/") if canon == "/" else String(canon, "/")
            for k in range(n_ov):
                var idx = st[].overlay_indices[k]
                ref p = st[].entries[idx].path
                if not p.startswith(prefix):
                    continue
                var rest = String(p[byte = prefix.byte_length() :])
                if rest.byte_length() == 0:
                    continue
                has_ov = True
                var child = rest.copy()
                if case .some(slash_idx) = rest.find("/"):
                    if slash_idx == 0:
                        continue
                    child = String(rest[byte=0:slash_idx])
                if child.byte_length() > 0:
                    overlay_children.append(child^)
        st[].lock.unlock()

        var base_is_dir = st[].base_fs.is_dir(canon)
        if not base_is_dir and not has_ov:
            raise Error(t"not a directory: '{path}'")

        var seen = Set[String]()
        var out = List[String]()
        if base_is_dir:
            try:
                var ents = st[].base_fs.list_dir(canon)
                for i in range(len(ents)):
                    if ents[i] not in seen:
                        seen.add(ents[i].copy())
                        out.append(ents[i].copy())
            except:
                pass
        for i in range(len(overlay_children)):
            if overlay_children[i] not in seen:
                seen.add(overlay_children[i].copy())
                out.append(overlay_children[i].copy())
        sort(out)
        return out^
