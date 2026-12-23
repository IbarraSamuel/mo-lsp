"""FileSystemProvider trait, OsFileSystem, InMemoryFileSystem, and AnyFileSystem dispatch."""

from std.collections import Dict, List, Optional, Set
from std.os import listdir
from std.os.path import (
    basename,
    dirname,
    exists,
    is_absolute,
    isdir,
    isfile,
    join,
    normpath,
    realpath,
)
from std.pathlib import cwd


enum FsEntryKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Classification of a filesystem path entry."""

    case missing
    case file
    case dir


trait FileSystemProvider:
    """Abstract filesystem interface decoupling compiler I/O from raw OS calls.
    """

    def read_text(self, path: String) raises -> String:
        ...

    def read_bytes(self, path: String) raises -> List[UInt8]:
        ...

    def stat_kind(self, path: String) -> FsEntryKind:
        ...

    def list_dir(self, path: String) raises -> List[String]:
        ...

    def realpath(self, path: String) -> String:
        ...

    def cwd(self) -> String:
        ...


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
    if exists(abs_norm):
        try:
            return _strip_trailing_slash(realpath(abs_norm))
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
        if exists(cur):
            var resolved = cur.copy()
            try:
                resolved = realpath(cur)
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


struct OsFileSystem(Copyable, FileSystemProvider, Movable):
    """Real OS-backed `FileSystemProvider` used by batch `mo-check`."""

    def __init__(out self):
        pass

    def read_text(self, path: String) raises -> String:
        with open(path, "r") as fh:
            return fh.read()

    def read_bytes(self, path: String) raises -> List[UInt8]:
        with open(path, "r") as fh:
            return fh.read_bytes()

    def stat_kind(self, path: String) -> FsEntryKind:
        if path.byte_length() == 0:
            return FsEntryKind.missing
        if isdir(path):
            return FsEntryKind.dir
        if isfile(path):
            return FsEntryKind.file
        return FsEntryKind.missing

    def list_dir(self, path: String) raises -> List[String]:
        return listdir(path)

    def realpath(self, path: String) -> String:
        if path.byte_length() == 0:
            return String("")
        if exists(path):
            try:
                return realpath(path)
            except:
                pass
        return normpath(path)

    def cwd(self) -> String:
        try:
            return cwd().path
        except:
            return String(".")


struct InMemoryFileSystem(Copyable, FileSystemProvider, Movable):
    """Virtual in-memory `FileSystemProvider` with optional disk-backed overlay fallback.

    - When `fallback_to_os == False` (default), serves purely from in-memory
      files/directories and never performs OS I/O.
    - When `fallback_to_os == True`, in-memory files, directories, and
      tombstones shadow `OsFileSystem`, merging `list_dir` entries cleanly.
    """

    var working_dir: String
    var fallback_to_os: Bool
    var files: Dict[String, String]
    var binary_files: Dict[String, List[UInt8]]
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
        self.binary_files = Dict[String, List[UInt8]]()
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

    def write_text(mut self, path: String, text: String):
        var norm = self._normalize(path)
        if norm.byte_length() == 0:
            return
        self._ensure_parent_dirs(norm)
        self.tombstones.discard(norm)
        _ = self.binary_files.pop(norm, List[UInt8]())
        self.files[norm] = text.copy()

    def write_bytes(mut self, path: String, var data: List[UInt8]):
        var norm = self._normalize(path)
        if norm.byte_length() == 0:
            return
        self._ensure_parent_dirs(norm)
        self.tombstones.discard(norm)
        _ = self.files.pop(norm, String(""))
        self.binary_files[norm] = data^

    def remove_file(mut self, path: String):
        var norm = self._normalize(path)
        _ = self.files.pop(norm, String(""))
        _ = self.binary_files.pop(norm, List[UInt8]())
        self.dirs.discard(norm)
        if self.fallback_to_os:
            self.tombstones.add(norm^)

    def clear_overlay(mut self, path: String):
        """Remove any in-memory override/tombstone for `path` so disk fallback is restored.
        """
        var norm = self._normalize(path)
        _ = self.files.pop(norm, String(""))
        _ = self.binary_files.pop(norm, List[UInt8]())
        self.tombstones.discard(norm)

    def add_symlink(mut self, link_path: String, target_path: String):
        var norm_link = self._normalize(link_path)
        var norm_target = self._normalize(target_path)
        self._ensure_parent_dirs(norm_link)
        self.symlinks[norm_link] = norm_target^

    def read_text(self, path: String) raises -> String:
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            raise Error(t"file not found: '{path}'")
        if case .some(txt) = self.files.find(norm):
            return txt.copy()
        if case .some(raw) = self.binary_files.find(norm):
            return String(from_utf8=raw)
        if self.fallback_to_os:
            return OsFileSystem().read_text(norm)
        raise Error(t"file not found in virtual filesystem: '{path}'")

    def read_bytes(self, path: String) raises -> List[UInt8]:
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            raise Error(t"file not found: '{path}'")
        if case .some(raw) = self.binary_files.find(norm):
            return raw.copy()
        if case .some(txt) = self.files.find(norm):
            var bs = txt.as_bytes()
            var out = List[UInt8](capacity=len(bs))
            for i in range(len(bs)):
                out.append(bs[i])
            return out^
        if self.fallback_to_os:
            return OsFileSystem().read_bytes(norm)
        raise Error(t"file not found in virtual filesystem: '{path}'")

    def _has_virtual_children(self, norm_dir: String) -> Bool:
        var prefix = String("/") if norm_dir == "/" else String(norm_dir, "/")
        for fk in self.files.keys():
            if fk.startswith(prefix):
                return True
        for bk in self.binary_files.keys():
            if bk.startswith(prefix):
                return True
        for dk in self.dirs:
            if dk != norm_dir and dk.startswith(prefix):
                return True
        return False

    def stat_kind(self, path: String) -> FsEntryKind:
        if path.byte_length() == 0:
            return FsEntryKind.missing
        var norm = self._resolve_symlinks(self._normalize(path))
        if norm in self.tombstones:
            return FsEntryKind.missing
        if norm in self.files or norm in self.binary_files:
            return FsEntryKind.file
        if norm in self.dirs or self._has_virtual_children(norm):
            return FsEntryKind.dir
        if self.fallback_to_os:
            return OsFileSystem().stat_kind(norm)
        return FsEntryKind.missing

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
        var kind = self.stat_kind(norm)
        if kind != FsEntryKind.dir:
            raise Error(t"not a directory: '{path}'")

        var prefix = String("/") if norm == "/" else String(norm, "/")
        var seen = Set[String]()
        var out = List[String]()

        if (
            self.fallback_to_os
            and OsFileSystem().stat_kind(norm) == FsEntryKind.dir
        ):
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
        for bk in self.binary_files.keys():
            self._collect_direct_child_name(bk, prefix, seen, out)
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
        var norm = self._normalize(path)
        return self._resolve_symlinks(norm)

    def cwd(self) -> String:
        return self.working_dir.copy()


union AnyFileSystem(Copyable, FileSystemProvider, Movable):
    """Concrete `FileSystemProvider` enum avoiding generic monomorphization bloat.
    """

    case os(OsFileSystem)
    case memory(InMemoryFileSystem)

    def read_text(self, path: String) raises -> String:
        match self:
            case .os(fs):
                return fs.read_text(path)
            case .memory(fs):
                return fs.read_text(path)

    def read_bytes(self, path: String) raises -> List[UInt8]:
        match self:
            case .os(fs):
                return fs.read_bytes(path)
            case .memory(fs):
                return fs.read_bytes(path)

    def stat_kind(self, path: String) -> FsEntryKind:
        match self:
            case .os(fs):
                return fs.stat_kind(path)
            case .memory(fs):
                return fs.stat_kind(path)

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


def fs_resolve_real_path[
    FS: FileSystemProvider
](fs: FS, path: String) -> String:
    """Resolve symlinks through `FileSystemProvider.realpath`."""
    return fs.realpath(path)
