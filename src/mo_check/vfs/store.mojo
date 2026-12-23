"""`VfsStore` managing open editor overlay buffers (shadowing disk) and `FrozenArc[FileSnapshot]` caching."""

from std.collections import Dict, List, Optional, Set
from std.os.path import is_absolute, join, normpath
from mo_check.ir.ids import FileId
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken, FrozenArc
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH

from .fs import (
    AnyFileSystem,
    FileSystemProvider,
    FsEntryKind,
    InMemoryFileSystem,
    OsFileSystem,
    _os_realpath_with_ancestor,
    _strip_trailing_slash,
)
from .snapshot import FileSnapshot, build_file_snapshot


struct VfsStore(FileSystemProvider, Movable):
    """Virtual file store overlaying open editor buffers over a base `AnyFileSystem`
    and caching immutable `FrozenArc[FileSnapshot]` instances per path/revision.
    """

    var _base_fs: AnyFileSystem
    var _overlays: Dict[String, String]
    var _overlay_revs: Dict[String, UInt64]
    var _file_ids: Dict[String, FileId]
    var _id_to_path: List[String]
    var _snapshots: Dict[String, FrozenArc[FileSnapshot]]
    var revision: UInt64
    var max_expr_nesting_depth: Int

    def __init__(
        out self,
        var base_fs: AnyFileSystem = AnyFileSystem.os(OsFileSystem()),
        max_expr_nesting_depth: Int = MAX_PARSE_EXPR_DEPTH,
    ):
        self._base_fs = base_fs^
        self._overlays = Dict[String, String]()
        self._overlay_revs = Dict[String, UInt64]()
        self._file_ids = Dict[String, FileId]()
        self._id_to_path = List[String]()
        self._snapshots = Dict[String, FrozenArc[FileSnapshot]]()
        self.revision = 0
        self.max_expr_nesting_depth = (
            max_expr_nesting_depth if max_expr_nesting_depth
            > 0 else MAX_PARSE_EXPR_DEPTH
        )

    @staticmethod
    def in_memory(
        var mem_fs: InMemoryFileSystem,
        max_expr_nesting_depth: Int = MAX_PARSE_EXPR_DEPTH,
    ) -> Self:
        """Create a `VfsStore` backed by an `InMemoryFileSystem`."""
        return Self(
            AnyFileSystem.memory(mem_fs^),
            max_expr_nesting_depth=max_expr_nesting_depth,
        )

    def _is_os_backed(self) -> Bool:
        match self._base_fs:
            case .os(_):
                return True
            case .memory(mem):
                return mem.fallback_to_os

    def canonical_path(self, path: String) -> String:
        """Canonicalize a path consistently across OS symlinks and virtual overlays.
        """
        if path.byte_length() == 0:
            return String("")
        var abs_p = path.copy()
        if not is_absolute(abs_p):
            abs_p = join(self._base_fs.cwd(), abs_p)
        var stripped = _strip_trailing_slash(abs_p)
        if self._is_os_backed():
            return _os_realpath_with_ancestor(stripped)
        return self._base_fs.realpath(stripped)

    def file_id_for_path(mut self, path: String) -> FileId:
        """Return a stable `FileId` for `path`, allocating one if unseen."""
        var canon = self.canonical_path(path)
        if case .some(existing) = self._file_ids.find(canon):
            return existing
        var fid = FileId(UInt32(len(self._id_to_path)))
        self._id_to_path.append(canon.copy())
        self._file_ids[canon] = fid
        return fid

    def path_for_file_id(self, fid: FileId) -> String:
        if not fid.is_valid() or Int(fid.raw) >= len(self._id_to_path):
            return String("<unknown>")
        return self._id_to_path[Int(fid.raw)].copy()

    def has_overlay(self, path: String) -> Bool:
        return self.canonical_path(path) in self._overlays

    def _evict_snapshot(mut self, canon: String):
        if canon in self._snapshots:
            try:
                _ = self._snapshots.pop(canon)
            except:
                pass

    def set_overlay(mut self, path: String, text: String) -> UInt64:
        """Install or replace an open editor buffer shadowing disk for `path`.
        """
        var canon = self.canonical_path(path)
        self.revision += 1
        self._overlays[canon] = text.copy()
        self._overlay_revs[canon] = self.revision
        self._evict_snapshot(canon)
        return self.revision

    def clear_overlay(mut self, path: String) -> UInt64:
        """Remove an open editor buffer so `path` reverts to the underlying filesystem.
        """
        var canon = self.canonical_path(path)
        self.revision += 1
        _ = self._overlays.pop(canon, String(""))
        _ = self._overlay_revs.pop(canon, UInt64(0))
        self._evict_snapshot(canon)
        return self.revision

    def invalidate_path(mut self, path: String) -> UInt64:
        """Evict any cached `FileSnapshot` for `path` (e.g. after external disk edit).
        """
        var canon = self.canonical_path(path)
        self.revision += 1
        self._evict_snapshot(canon)
        return self.revision

    def to_filesystem(self) -> AnyFileSystem:
        """Export a snapshot `AnyFileSystem` view with all active overlays shadowing the base FS.
        """
        match self._base_fs:
            case .os(_):
                if len(self._overlays) == 0:
                    return AnyFileSystem.os(OsFileSystem())
                var overlay_fs = InMemoryFileSystem(
                    working_dir=self._base_fs.cwd(),
                    fallback_to_os=True,
                )
                for kv in self._overlays.items():
                    overlay_fs.write_text(kv.key, kv.value)
                return AnyFileSystem.memory(overlay_fs^)
            case .memory(mem):
                var merged = mem.copy()
                for kv in self._overlays.items():
                    merged.write_text(kv.key, kv.value)
                return AnyFileSystem.memory(merged^)

    def read_text(self, path: String) raises -> String:
        var canon = self.canonical_path(path)
        if case .some(txt) = self._overlays.find(canon):
            return txt.copy()
        return self._base_fs.read_text(path)

    def read_bytes(self, path: String) raises -> List[UInt8]:
        var canon = self.canonical_path(path)
        if case .some(txt) = self._overlays.find(canon):
            var bs = txt.as_bytes()
            var out = List[UInt8](capacity=len(bs))
            for i in range(len(bs)):
                out.append(bs[i])
            return out^
        return self._base_fs.read_bytes(path)

    def _has_overlay_dir(self, canon_dir: String) -> Bool:
        var prefix = String("/") if canon_dir == "/" else String(canon_dir, "/")
        for ok in self._overlays.keys():
            if ok.startswith(prefix):
                return True
        return False

    def stat_kind(self, path: String) -> FsEntryKind:
        if path.byte_length() == 0:
            return FsEntryKind.missing
        var canon = self.canonical_path(path)
        if canon in self._overlays:
            return FsEntryKind.file
        if self._has_overlay_dir(canon):
            return FsEntryKind.dir
        return self._base_fs.stat_kind(path)

    def list_dir(self, path: String) raises -> List[String]:
        var canon = self.canonical_path(path)
        var prefix = String("/") if canon == "/" else String(canon, "/")
        var seen = Set[String]()
        var out = List[String]()
        var base_is_dir = self._base_fs.stat_kind(path) == FsEntryKind.dir
        var has_ov = self._has_overlay_dir(canon)
        if not base_is_dir and not has_ov:
            raise Error(t"not a directory: '{path}'")

        if base_is_dir:
            try:
                var ents = self._base_fs.list_dir(path)
                for i in range(len(ents)):
                    if ents[i] not in seen:
                        seen.add(ents[i].copy())
                        out.append(ents[i].copy())
            except:
                pass

        for ok in self._overlays.keys():
            if not ok.startswith(prefix):
                continue
            var rest = String(ok[byte = prefix.byte_length() :])
            if rest.byte_length() == 0:
                continue
            var child = rest.copy()
            if case .some(slash_idx) = rest.find("/"):
                if slash_idx == 0:
                    continue
                child = String(rest[byte=0:slash_idx])
            if child.byte_length() > 0 and child not in seen:
                seen.add(child.copy())
                out.append(child^)

        sort(out)
        return out^

    def realpath(self, path: String) -> String:
        return self.canonical_path(path)

    def cwd(self) -> String:
        return self._base_fs.cwd()

    def get_snapshot(
        mut self,
        path: String,
        mut interner: StringInterner,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> FrozenArc[FileSnapshot]:
        """Return a cached immutable `FrozenArc[FileSnapshot]` for `path`, parsing on miss.

        Open overlay buffers always shadow disk. Cancelled parses are never
        cached so subsequent requests observe a complete snapshot.
        """
        var canon = self.canonical_path(path)
        var text = self.read_text(path)
        var target_rev = self._overlay_revs.find(canon).or_else(self.revision)

        if case .some(cached) = self._snapshots.find(canon):
            if not cached.get().was_cancelled and cached.get().source == text:
                return cached

        var fid = self.file_id_for_path(canon)
        var snap = build_file_snapshot(
            file_id=fid,
            path=canon,
            revision=target_rev,
            source=text^,
            interner=interner,
            max_expr_nesting_depth=self.max_expr_nesting_depth,
            cancel=cancel,
        )
        var was_cancelled = snap.was_cancelled
        var arc = FrozenArc(snap^)
        if not was_cancelled:
            self._snapshots[canon] = arc
        return arc
