"""Cross-file visibility-pruned `WorkspaceRefIndex` with `mentioned_names`/`mentioned_syms` pre-filtering."""

from std.collections import Dict, List, Optional, Set
from mo_check.ir.arenas import IrArenas
from mo_check.ir.decls import DeclKind, DeclOriginSource, ScopeKind
from mo_check.ir.ids import DeclId, FileSpan
from mo_check.ir.sync import CancelToken, FrozenArc
from mo_check.vfs.snapshot import FileSnapshot
from .semantic_index import FileSemanticIndex, RefOccurrence


enum DeclVisibilityScope(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Cross-file search visibility class for a target `DeclId`."""

    case local_file
    case package_private
    case workspace_public
    case mojoc_external


@fieldwise_init
struct FileRefLocation(Copyable, Equatable, Movable, Writable):
    """Deterministically sortable cross-file reference occurrence."""

    var file_path: String
    var span: FileSpan
    var is_def: Bool
    var is_write: Bool


def _ref_loc_less(a: FileRefLocation, b: FileRefLocation) -> Bool:
    if a.file_path != b.file_path:
        return a.file_path < b.file_path
    if a.span.start_byte != b.span.start_byte:
        return a.span.start_byte < b.span.start_byte
    if a.span.end_byte != b.span.end_byte:
        return a.span.end_byte < b.span.end_byte
    if a.is_def != b.is_def:
        return a.is_def
    return a.is_write and not b.is_write


def _sort_and_dedup_ref_locs(mut locs: List[FileRefLocation]):
    var n = len(locs)
    if n <= 1:
        return
    var buf = List[FileRefLocation](capacity=n)
    for i in range(n):
        buf.append(locs[i].copy())
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = left + width
            if mid > n:
                mid = n
            var right = left + width * 2
            if right > n:
                right = n
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if _ref_loc_less(locs[j], locs[i]):
                    buf[k] = locs[j].copy()
                    j += 1
                else:
                    buf[k] = locs[i].copy()
                    i += 1
                k += 1
            while i < mid:
                buf[k] = locs[i].copy()
                i += 1
                k += 1
            while j < right:
                buf[k] = locs[j].copy()
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            locs[idx] = buf[idx].copy()
        width *= 2

    var dedup = List[FileRefLocation](capacity=n)
    for i in range(n):
        var cur = locs[i].copy()
        if len(dedup) > 0:
            var prev = dedup[len(dedup) - 1].copy()
            if (
                prev.file_path == cur.file_path
                and prev.span.start_byte == cur.span.start_byte
                and prev.span.end_byte == cur.span.end_byte
            ):
                dedup[len(dedup) - 1] = FileRefLocation(
                    file_path=prev.file_path.copy(),
                    span=prev.span,
                    is_def=prev.is_def or cur.is_def,
                    is_write=prev.is_write or cur.is_write,
                )
                continue
        dedup.append(cur^)
    locs = dedup^


def _bfs_reverse_deps_paths(
    seed: String, reverse_deps: Dict[String, Set[String]]
) -> Set[String]:
    var out = Set[String]()
    var queue = List[String]()
    if seed.byte_length() > 0:
        out.add(seed.copy())
        queue.append(seed.copy())
    var head = 0
    while head < len(queue):
        var cur = queue[head].copy()
        head += 1
        if case .some(importers) = reverse_deps.find(cur):
            for imp in importers:
                if imp.byte_length() > 0 and imp not in out:
                    out.add(imp.copy())
                    queue.append(imp.copy())
    return out^


def _snap_mentions_decl(
    snap: FileSnapshot, decl_name: String, decl_name_sym: UInt32
) -> Bool:
    if decl_name.byte_length() == 0:
        return True
    if snap.mentions_name(decl_name):
        return True
    if decl_name_sym != 0 and snap.mentions_sym(decl_name_sym):
        return True
    return False


struct WorkspaceRefIndex:
    """Cross-file visibility-pruned reference search engine with snapshot symbol pre-filtering.
    """

    @staticmethod
    @inline(.never)
    def classify_visibility(
        decl_id: DeclId, arenas: IrArenas
    ) -> DeclVisibilityScope:
        """Classify a `DeclId` into `local_file`, `package_private`, `workspace_public`,
        or `mojoc_external` for cross-file search pruning."""
        if not decl_id.is_valid() or not arenas.decls.is_valid_id(decl_id):
            return DeclVisibilityScope.local_file
        var entry = arenas.decls.get_entry(decl_id).copy()
        if entry.source_kind == DeclOriginSource.mojoc_bytecode:
            return DeclVisibilityScope.mojoc_external

        # Check enclosing lexical scope kind: locals and function/block/param bindings stay in 1 file
        if entry.scope.is_valid() and arenas.scopes.is_valid_id(entry.scope):
            var sk = arenas.scopes.kind_of(entry.scope)
            if (
                sk == ScopeKind.fn_scope
                or sk == ScopeKind.block_scope
                or sk == ScopeKind.param_scope
            ):
                # Struct/trait type params and named kwargs of public fns may be referenced via `kwarg=val`
                var is_public_fn_param = False
                if (
                    entry.kind == DeclKind.var_decl
                    or entry.kind == DeclKind.param_decl
                ) and entry.parent_decl.is_valid():
                    if arenas.decls.is_valid_id(entry.parent_decl):
                        var pe = arenas.decls.get_entry(
                            entry.parent_decl
                        ).copy()
                        if (
                            pe.kind == DeclKind.fn_decl
                            or pe.kind == DeclKind.struct_decl
                            or pe.kind == DeclKind.trait_decl
                        ):
                            if (
                                pe.scope.is_valid()
                                and arenas.scopes.is_valid_id(pe.scope)
                            ):
                                var psk = arenas.scopes.kind_of(pe.scope)
                                if (
                                    psk == ScopeKind.module_scope
                                    or psk == ScopeKind.struct_scope
                                    or psk == ScopeKind.trait_scope
                                    or psk == ScopeKind.extension_scope
                                ):
                                    if (
                                        entry.kind == DeclKind.param_decl
                                        or entry.name_sym != 0
                                    ):
                                        # Only escalate if this param belongs to a public container/fn
                                        # and is explicitly a parameter (not a body-local `var`)
                                        if entry.kind == DeclKind.param_decl:
                                            is_public_fn_param = True
                if not is_public_fn_param:
                    return DeclVisibilityScope.local_file

        var name = String(
            arenas.interner.resolve_ref(entry.name_sym)
        ) if entry.name_sym != 0 else String("")
        var is_private_name = name.startswith("_") and not (
            name.startswith("__") and name.endswith("__")
        )
        if is_private_name:
            return DeclVisibilityScope.package_private
        if arenas.decls.has_signature(decl_id):
            if not arenas.decls.get_signature(decl_id).is_public:
                return DeclVisibilityScope.package_private
        return DeclVisibilityScope.workspace_public

    @staticmethod
    @inline(.never)
    def compute_candidate_files(
        decl_name: String,
        decl_name_sym: UInt32,
        decl_file: String,
        decl_pkg_dir: String,
        visibility: DeclVisibilityScope,
        all_files: List[String],
        file_pkg_dirs: Dict[String, String],
        reverse_deps: Dict[String, Set[String]],
        snapshots: Dict[String, FrozenArc[FileSnapshot]],
        include_decl: Bool = True,
    ) -> List[String]:
        """Compute visibility-pruned, `mentioned_names`/`mentioned_syms`-filtered
        candidate file paths BEFORE inspecting any `FileCheckArtifact`."""
        var raw_cands = List[String]()
        match visibility:
            case .local_file:
                if decl_file.byte_length() > 0:
                    raw_cands.append(decl_file.copy())
                return raw_cands^
            case .package_private:
                for i in range(len(all_files)):
                    var fp = all_files[i]
                    var fdir = file_pkg_dirs.find(fp).or_else(String(""))
                    if fp == decl_file or (
                        decl_pkg_dir.byte_length() > 0 and fdir == decl_pkg_dir
                    ):
                        raw_cands.append(fp.copy())
            case .workspace_public:
                var closure = _bfs_reverse_deps_paths(decl_file, reverse_deps)
                for i in range(len(all_files)):
                    var fp = all_files[i]
                    if fp in closure:
                        raw_cands.append(fp.copy())
                if decl_file.byte_length() > 0 and decl_file not in closure:
                    raw_cands.append(decl_file.copy())
            case .mojoc_external:
                for i in range(len(all_files)):
                    raw_cands.append(all_files[i].copy())

        # Pre-filter by `FileSnapshot.mentioned_names` / `mentioned_syms`
        var filtered = List[String]()
        for i in range(len(raw_cands)):
            var fp = raw_cands[i]
            if fp == decl_file and include_decl:
                filtered.append(fp.copy())
                continue
            if case .some(snap_arc) = snapshots.find(fp):
                if _snap_mentions_decl(
                    snap_arc.get(), decl_name, decl_name_sym
                ):
                    filtered.append(fp.copy())
            else:
                filtered.append(fp.copy())
        return filtered^

    @staticmethod
    @inline(.never)
    def find_references(
        decl_id: DeclId,
        canonical_key: String,
        decl_name: String,
        decl_name_sym: UInt32,
        decl_file: String,
        decl_pkg_dir: String,
        visibility: DeclVisibilityScope,
        all_files: List[String],
        file_pkg_dirs: Dict[String, String],
        reverse_deps: Dict[String, Set[String]],
        snapshots: Dict[String, FrozenArc[FileSnapshot]],
        semantic_indices: Dict[String, FileSemanticIndex],
        include_decl: Bool = True,
        cancel: CancelToken = CancelToken.none(),
    ) -> Tuple[List[FileRefLocation], Bool]:
        """Search visibility-pruned, mention-filtered candidate files for all
        references to `decl_id` / `canonical_key`.

        Polls `cancel` once per candidate file and sorts results deterministically
        by `(file_path, start_byte, end_byte)`.
        Returns `(results, was_cancelled)`.
        """
        var out = List[FileRefLocation]()
        if cancel.is_cancelled():
            return (out^, True)
        var candidates = Self.compute_candidate_files(
            decl_name=decl_name,
            decl_name_sym=decl_name_sym,
            decl_file=decl_file,
            decl_pkg_dir=decl_pkg_dir,
            visibility=visibility,
            all_files=all_files,
            file_pkg_dirs=file_pkg_dirs,
            reverse_deps=reverse_deps,
            snapshots=snapshots,
            include_decl=include_decl,
        )
        for i in range(len(candidates)):
            if cancel.is_cancelled():
                return (List[FileRefLocation](), True)
            var fp = candidates[i]
            if case .some(sidx) = semantic_indices.find(fp):
                var occs = sidx.occurrences_for(decl_id, canonical_key)
                for oi in range(len(occs)):
                    var o = occs[oi]
                    if not include_decl and o.is_def:
                        continue
                    out.append(
                        FileRefLocation(
                            file_path=fp.copy(),
                            span=o.span,
                            is_def=o.is_def,
                            is_write=o.is_write,
                        )
                    )
        _sort_and_dedup_ref_locs(out)
        return (out^, False)
