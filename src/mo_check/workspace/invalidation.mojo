"""Reverse-dependency graph updates, early-cutoff interface checks, and BFS dirty closure."""

from std.collections import Dict, List, Set
from mo_check.vfs.snapshot import FileImportSpec, FileSnapshot


def import_specs_equal(
    a: List[FileImportSpec], b: List[FileImportSpec]
) -> Bool:
    """Return True iff two files' normalized `FileImportSpec` lists are identical.
    """
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def is_body_only_edit(old_snap: FileSnapshot, new_snap: FileSnapshot) -> Bool:
    """Salsa early-cutoff predicate: returns True iff top-level interface fingerprint
    AND normalized import specs are unchanged (meaning importers need zero re-checking).
    """
    return (
        old_snap.interface_fingerprint == new_snap.interface_fingerprint
        and import_specs_equal(old_snap.import_specs, new_snap.import_specs)
    )


struct ReverseDepGraph(Copyable, Movable):
    """Bidirectional file-level dependency graph (`importer <-> imported`) for
    exact transitive BFS invalidation on signature/import edits."""

    var forward_deps: Dict[String, Set[String]]
    var reverse_deps: Dict[String, Set[String]]

    def __init__(out self):
        self.forward_deps = Dict[String, Set[String]]()
        self.reverse_deps = Dict[String, Set[String]]()

    def __init__(out self, *, copy: Self):
        self.forward_deps = copy.forward_deps.copy()
        self.reverse_deps = copy.reverse_deps.copy()

    def clear(mut self):
        self.forward_deps.clear()
        self.reverse_deps.clear()

    def add_edge(mut self, importer: String, imported: String):
        """Record a dependency edge `importer -> imported` (ignoring self-loops).
        """
        if (
            importer.byte_length() == 0
            or imported.byte_length() == 0
            or importer == imported
        ):
            return
        ref fwd = self.forward_deps.setdefault(importer, Set[String]())
        fwd.add(imported.copy())
        ref rev = self.reverse_deps.setdefault(imported, Set[String]())
        rev.add(importer.copy())

    def set_file_deps(mut self, importer: String, imported_files: Set[String]):
        """Replace all outgoing dependency edges for `importer`, keeping `reverse_deps`
        incrementally synchronized."""
        if importer.byte_length() == 0:
            return
        if case .some(old_deps) = self.forward_deps.find(importer):
            var old_copy = old_deps.copy()
            for old_dep in old_copy:
                if case .some(rev_set) = self.reverse_deps.find(old_dep):
                    var updated = rev_set.copy()
                    updated.discard(importer)
                    if len(updated) == 0:
                        _ = self.reverse_deps.pop(
                            old_dep, default=Set[String]()
                        )
                    else:
                        self.reverse_deps[old_dep] = updated^
        var clean_new = Set[String]()
        for dep in imported_files:
            if dep.byte_length() > 0 and dep != importer:
                clean_new.add(dep.copy())
                ref rev = self.reverse_deps.setdefault(dep, Set[String]())
                rev.add(importer.copy())
        if len(clean_new) == 0:
            _ = self.forward_deps.pop(importer, default=Set[String]())
        else:
            self.forward_deps[importer] = clean_new^

    def remove_file(mut self, path: String):
        """Remove all outgoing edges from `path` (incoming edges remain until importers re-index).
        """
        self.set_file_deps(path, Set[String]())

    def importers_of(self, imported: String) -> Set[String]:
        if case .some(imps) = self.reverse_deps.find(imported):
            return imps.copy()
        return Set[String]()

    def dependencies_of(self, importer: String) -> Set[String]:
        if case .some(deps) = self.forward_deps.find(importer):
            return deps.copy()
        return Set[String]()

    def bfs_dirty_closure(self, seeds: List[String]) -> Set[String]:
        """Compute `{seeds} ∪ reverse_deps*(seeds)` via BFS."""
        var dirty = Set[String]()
        var queue = List[String]()
        for i in range(len(seeds)):
            var s = seeds[i]
            if s.byte_length() > 0 and s not in dirty:
                dirty.add(s.copy())
                queue.append(s.copy())
        var head = 0
        while head < len(queue):
            var cur = queue[head].copy()
            head += 1
            if case .some(importers) = self.reverse_deps.find(cur):
                for imp in importers:
                    if imp.byte_length() > 0 and imp not in dirty:
                        dirty.add(imp.copy())
                        queue.append(imp.copy())
        return dirty^

    def bfs_dirty_closure_single(self, seed: String) -> Set[String]:
        """Compute `{seed} ∪ reverse_deps*(seed)` for a single edited file."""
        var seeds: List[String] = [seed.copy()]
        return self.bfs_dirty_closure(seeds)
