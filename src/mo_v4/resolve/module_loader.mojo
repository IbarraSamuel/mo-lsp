"""Module path resolution, package/dir classification, and CST import parsing.

Layer: `mo_v4.resolve` (depends on `base`, `syntax`, `vfs`, `query_db`,
`core_ir`, `mojoc_base`).

# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp
# upstream: Mojo/lib/MojoParser/SharedState.cpp
"""

from std.collections import List, Optional, Set
from std.os.path import basename, join

from mo_v4.base import CancelToken, FileId
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind
from mo_v4.vfs import VfsStore


# ===-----------------------------------------------------------------------===#
# ModuleSpec & Classification
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ModuleKind(Equatable, TrivialRegisterPassable, Writable):
    """Module entry kind ordered by upstream import precedence (smaller wins).
    """

    var code: UInt8

    comptime PRECOMPILED = Self(0)
    comptime SOURCE_PACKAGE = Self(1)
    comptime SOURCE_MODULE = Self(2)
    comptime SOURCE_DIR = Self(3)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "PRECOMPILED"
        if c == 1:
            return "SOURCE_PACKAGE"
        if c == 2:
            return "SOURCE_MODULE"
        if c == 3:
            return "SOURCE_DIR"
        return "UNKNOWN"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct ModuleSpec(Copyable, Movable):
    """Resolved filesystem/VFS specification for a Mojo module or package."""

    var name: String
    var path: String
    var kind: ModuleKind
    var namespace_components: List[String]

    def __init__(
        out self,
        name: String,
        path: String,
        kind: ModuleKind,
        var namespace_components: List[String] = List[String](),
    ):
        self.name = name
        self.path = path
        self.kind = kind
        self.namespace_components = namespace_components^

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.path = copy.path
        self.kind = copy.kind
        self.namespace_components = copy.namespace_components.copy()

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:162 (takesImportPrecedence)
    @always_inline
    def takes_import_precedence(self, other: Self) -> Bool:
        return self.kind.code < other.kind.code

    @always_inline
    def is_precompiled(self) -> Bool:
        return self.kind == ModuleKind.PRECOMPILED

    @always_inline
    def is_source_package(self) -> Bool:
        return self.kind == ModuleKind.SOURCE_PACKAGE

    @always_inline
    def is_source_module(self) -> Bool:
        return self.kind == ModuleKind.SOURCE_MODULE

    @always_inline
    def is_namespace(self) -> Bool:
        return self.kind == ModuleKind.SOURCE_DIR

    @always_inline
    def is_package_like(self) -> Bool:
        return (
            self.kind == ModuleKind.SOURCE_PACKAGE
            or self.kind == ModuleKind.SOURCE_DIR
        )

    def init_file_path(self, vfs: VfsStore) -> String:
        """Return the `__init__.mojo` (or `__init__.🔥`) path inside a source package.
        """
        var mojo_init = join(self.path, "__init__.mojo")
        if vfs.stat_kind(mojo_init) == UInt8(1):
            return mojo_init^
        var fire_init = join(self.path, "__init__.🔥")
        if vfs.stat_kind(fire_init) == UInt8(1):
            return fire_init^
        return mojo_init^

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:75-79 (canonicalPath)
    def canonical_path(self, vfs: VfsStore) -> String:
        """Return canonical realpath for dual-mount detection across symlinks and overlays.
        """
        return vfs.normalize_path(self.path)


def _is_mojo_source_ext(filename: String) -> Bool:
    return filename.endswith(".mojo") or filename.endswith(".🔥")


def _is_mojoc_ext(filename: String) -> Bool:
    return filename.endswith(".mojoc")


def _strip_ext(filename: String) -> String:
    if filename.endswith(".mojoc"):
        return String(filename[byte = 0 : filename.byte_length() - 6])
    if filename.endswith(".mojo"):
        return String(filename[byte = 0 : filename.byte_length() - 5])
    if filename.endswith(".🔥"):
        return String(filename[byte = 0 : filename.byte_length() - 4])
    return filename.copy()


def _has_package_init(vfs: VfsStore, dir_path: String) -> Bool:
    var p1 = join(dir_path, "__init__.mojo")
    if vfs.stat_kind(p1) == UInt8(1):
        return True
    var p2 = join(dir_path, "__init__.🔥")
    if vfs.stat_kind(p2) == UInt8(1):
        return True
    return False


def _is_source_package_dir(vfs: VfsStore, dir_path: String) -> Bool:
    if vfs.stat_kind(dir_path) != UInt8(2):
        return False
    return _has_package_init(vfs, dir_path)


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:47 (ModuleSpec::classify)
def classify_module_path(
    vfs: VfsStore, path: String, module_name: String = ""
) -> Optional[ModuleSpec]:
    """Classify a file or directory path into a `ModuleSpec` if importable."""
    var leaf = basename(path)
    if leaf.byte_length() == 0:
        return None
    if module_name.byte_length() > 0:
        if leaf != module_name and _strip_ext(leaf) != module_name:
            return None

    var kind = vfs.stat_kind(path)
    if kind == UInt8(0):
        return None

    if kind == UInt8(2):
        if module_name.byte_length() == 0 or leaf == module_name:
            if _has_package_init(vfs, path):
                return Optional(
                    ModuleSpec(leaf, path, ModuleKind.SOURCE_PACKAGE)
                )
            return Optional(ModuleSpec(leaf, path, ModuleKind.SOURCE_DIR))
        return None

    var stem = _strip_ext(leaf)
    if module_name.byte_length() == 0 or stem == module_name:
        if _is_mojoc_ext(leaf):
            return Optional(ModuleSpec(stem, path, ModuleKind.PRECOMPILED))
        if _is_mojo_source_ext(leaf):
            return Optional(ModuleSpec(stem, path, ModuleKind.SOURCE_MODULE))
    return None


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:341 (traverseImportDirectories)
def collect_search_dirs(
    vfs: VfsStore, include_roots: List[String], working_dir: String
) -> List[String]:
    """Return deduplicated search roots (`-I` roots, then entry `working_dir`).
    """
    var out = List[String]()
    var seen = Set[String]()
    for i in range(len(include_roots)):
        var raw = include_roots[i]
        if raw.byte_length() == 0:
            continue
        var norm = vfs.normalize_path(raw)
        if not (norm in seen):
            seen.add(norm.copy())
            out.append(norm^)
    if working_dir.byte_length() > 0:
        var wd_norm = vfs.normalize_path(working_dir)
        if not (wd_norm in seen):
            seen.add(wd_norm.copy())
            out.append(wd_norm^)
    return out^


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:137 (ModuleLoader::resolveModulePath)
def resolve_child_in_dir(
    vfs: VfsStore,
    module_name: String,
    include_dir: String,
    ignore_prebuilt: Bool = False,
    is_inside_source_package: Bool = False,
) -> Optional[ModuleSpec]:
    """Find the highest-precedence importable child named `module_name` in `include_dir`.
    """
    if vfs.stat_kind(include_dir) != UInt8(2):
        return None
    if module_name.byte_length() == 0:
        return None

    if not ignore_prebuilt and not is_inside_source_package:
        var p_mojoc = join(include_dir, String(module_name, ".mojoc"))
        if vfs.stat_kind(p_mojoc) == UInt8(1):
            return Optional(
                ModuleSpec(module_name, p_mojoc, ModuleKind.PRECOMPILED)
            )

    var p_dir = join(include_dir, module_name)
    var dir_is_dir = vfs.stat_kind(p_dir) == UInt8(2)
    if dir_is_dir and _has_package_init(vfs, p_dir):
        return Optional(
            ModuleSpec(module_name, p_dir, ModuleKind.SOURCE_PACKAGE)
        )

    var p_mojo = join(include_dir, String(module_name, ".mojo"))
    if vfs.stat_kind(p_mojo) == UInt8(1):
        return Optional(
            ModuleSpec(module_name, p_mojo, ModuleKind.SOURCE_MODULE)
        )

    var p_fire = join(include_dir, String(module_name, ".🔥"))
    if vfs.stat_kind(p_fire) == UInt8(1):
        return Optional(
            ModuleSpec(module_name, p_fire, ModuleKind.SOURCE_MODULE)
        )

    if dir_is_dir:
        return Optional(ModuleSpec(module_name, p_dir, ModuleKind.SOURCE_DIR))
    return None


def strip_outer_backticks(raw: String) -> String:
    """Strip one pair of surrounding backticks from an escaped identifier."""
    var bs = raw.as_bytes()
    if (
        len(bs) >= 2
        and bs[0] == UInt8(ord("`"))
        and bs[len(bs) - 1] == UInt8(ord("`"))
    ):
        return String(raw[byte = 1 : len(bs) - 1])
    return raw.copy()


def escape_segment_if_dotted(seg: String) -> String:
    """Wrap `seg` in backticks when it contains `.` and is not already escaped.
    """
    var bs = seg.as_bytes()
    if (
        len(bs) >= 2
        and bs[0] == UInt8(ord("`"))
        and bs[len(bs) - 1] == UInt8(ord("`"))
    ):
        return seg.copy()
    for i in range(len(bs)):
        if bs[i] == UInt8(ord(".")):
            return String("`", seg, "`")
    return seg.copy()


def join_child_mod(parent: String, child: String) -> String:
    """Join `parent` and `child` module segments, quoting dotted names."""
    return String(parent, ".", escape_segment_if_dotted(child))


def _split_dotted(raw: String) -> List[String]:
    var out = List[String]()
    var bs = raw.as_bytes()
    var start = 0
    var in_bt = False
    for i in range(len(bs)):
        var b = bs[i]
        if b == UInt8(ord("`")):
            in_bt = not in_bt
        elif b == UInt8(ord(".")) and not in_bt:
            if i > start:
                var seg = strip_outer_backticks(String(raw[byte=start:i]))
                if seg.byte_length() > 0:
                    out.append(seg^)
            start = i + 1
    if start < len(bs):
        var seg = strip_outer_backticks(String(raw[byte = start : len(bs)]))
        if seg.byte_length() > 0:
            out.append(seg^)
    return out^


def _join_dotted(parts: List[String], end_exclusive: Int) -> String:
    var out = String("")
    for i in range(end_exclusive):
        if i > 0:
            out.write(".")
        out.write(escape_segment_if_dotted(parts[i]))
    return out^


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:207 (collectNamespacePortions)
def collect_namespace_portions(
    vfs: VfsStore,
    components: List[String],
    search_dirs: List[String],
) -> List[String]:
    """Collect deduplicated directory portions matching a namespace component chain.
    """
    var portions = List[String]()
    var seen = Set[String]()
    for i in range(len(search_dirs)):
        var root = search_dirs[i]
        if _is_source_package_dir(vfs, root):
            continue
        var cur = root.copy()
        var matched = True
        for c in range(len(components)):
            var comp = components[c]
            if comp.byte_length() == 0:
                matched = False
                break
            var cand = join(cur, comp)
            if vfs.stat_kind(cand) != UInt8(2) or _has_package_init(vfs, cand):
                matched = False
                break
            cur = cand^
        if matched:
            var norm = vfs.normalize_path(cur)
            if not (norm in seen):
                seen.add(norm.copy())
                portions.append(norm^)
    return portions^


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:170 (resolveModulePath)
# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:248 (resolveNamespaceSubModule)
def resolve_module_spec(
    vfs: VfsStore,
    qualified_name: String,
    include_roots: List[String],
    working_dir: String = "",
    disable_prebuilt: Bool = False,
) -> Optional[ModuleSpec]:
    """Resolve a dotted absolute module name to a `ModuleSpec` across `-I` roots.
    """
    var parts = _split_dotted(qualified_name)
    if len(parts) == 0:
        return None
    var search_dirs = collect_search_dirs(vfs, include_roots, working_dir)
    if len(search_dirs) == 0:
        return None

    # Resolve leading component: closed candidate in earliest root beats plain dirs.
    var top_name = parts[0]
    var cur_spec: Optional[ModuleSpec] = None
    var first_dir: Optional[ModuleSpec] = None
    for i in range(len(search_dirs)):
        var d = search_dirs[i]
        if _is_source_package_dir(vfs, d):
            continue
        if case .some(cand) = resolve_child_in_dir(
            vfs, top_name, d, disable_prebuilt, False
        ):
            if cand.kind != ModuleKind.SOURCE_DIR:
                cur_spec = Optional(cand.copy())
                break
            if not first_dir:
                var ns_comps = List[String]()
                ns_comps.append(top_name)
                first_dir = Optional(
                    ModuleSpec(cand.name, cand.path, cand.kind, ns_comps^)
                )
    if not cur_spec:
        cur_spec = first_dir^
    if not cur_spec:
        return None

    # Walk remaining components inside packages or namespace directories.
    for idx in range(1, len(parts)):
        var seg = parts[idx]
        var parent = cur_spec.value().copy()
        if parent.kind == ModuleKind.SOURCE_MODULE:
            # Cannot descend beneath a file module.
            return None
        if parent.kind == ModuleKind.PRECOMPILED:
            return None
        if parent.kind == ModuleKind.SOURCE_PACKAGE:
            var child = resolve_child_in_dir(
                vfs, seg, parent.path, disable_prebuilt, True
            )
            if not child:
                return None
            cur_spec = child^
            continue

        # Namespace directory: merge portions; closed candidates win over dirs.
        var portions = collect_namespace_portions(
            vfs, parent.namespace_components, search_dirs
        )
        var best_closed: Optional[ModuleSpec] = None
        var next_dir: Optional[ModuleSpec] = None
        for p in range(len(portions)):
            if case .some(cand) = resolve_child_in_dir(
                vfs, seg, portions[p], disable_prebuilt, False
            ):
                if cand.kind == ModuleKind.SOURCE_DIR:
                    if not next_dir:
                        var nc = parent.namespace_components.copy()
                        nc.append(seg)
                        next_dir = Optional(
                            ModuleSpec(cand.name, cand.path, cand.kind, nc^)
                        )
                elif not best_closed:
                    best_closed = Optional(cand.copy())
        if best_closed:
            cur_spec = best_closed^
        elif next_dir:
            cur_spec = next_dir^
        else:
            return None

    return cur_spec^


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:756-767, 882-910
def diagnose_module_lookup(
    vfs: VfsStore,
    mod_name: String,
    include_roots: List[String],
    working_dir: String = "",
    disable_prebuilt: Bool = False,
) -> String:
    """Return an exact diagnostic for ambiguous namespace imports or descending below a file module.
    """
    var parts = _split_dotted(mod_name)
    if len(parts) == 0:
        return String("")
    var search_dirs = collect_search_dirs(vfs, include_roots, working_dir)
    var cur_spec: Optional[ModuleSpec] = None
    var first_dir: Optional[ModuleSpec] = None
    for i in range(len(search_dirs)):
        if case .some(cand) = resolve_child_in_dir(
            vfs, parts[0], search_dirs[i], disable_prebuilt, False
        ):
            if cand.kind == ModuleKind.SOURCE_DIR:
                if not first_dir:
                    var nc = List[String]()
                    nc.append(parts[0])
                    first_dir = Optional(
                        ModuleSpec(cand.name, cand.path, cand.kind, nc^)
                    )
            elif not cur_spec:
                cur_spec = Optional(cand.copy())
    if not cur_spec:
        cur_spec = first_dir^
    if not cur_spec:
        return String("")
    for idx in range(1, len(parts)):
        var seg = parts[idx]
        var parent = cur_spec.value().copy()
        if idx >= 2 and parent.kind == ModuleKind.SOURCE_MODULE:
            return String(
                "'",
                parts[idx - 1],
                (
                    "' is a module, not a package; it has no nested module or"
                    " package '"
                ),
                seg,
                "'",
            )
        if parent.kind == ModuleKind.PRECOMPILED:
            return String("")
        if parent.kind == ModuleKind.SOURCE_PACKAGE:
            var child = resolve_child_in_dir(
                vfs, seg, parent.path, disable_prebuilt, True
            )
            if not child:
                return String("")
            cur_spec = child^
            continue
        var portions = collect_namespace_portions(
            vfs, parent.namespace_components, search_dirs
        )
        var best_closed: Optional[ModuleSpec] = None
        var next_dir: Optional[ModuleSpec] = None
        var closed_paths = List[String]()
        for p in range(len(portions)):
            if case .some(cand) = resolve_child_in_dir(
                vfs, seg, portions[p], disable_prebuilt, False
            ):
                if cand.kind == ModuleKind.SOURCE_DIR:
                    if not next_dir:
                        var nc = parent.namespace_components.copy()
                        nc.append(seg)
                        next_dir = Optional(
                            ModuleSpec(cand.name, cand.path, cand.kind, nc^)
                        )
                else:
                    if not best_closed:
                        best_closed = Optional(cand.copy())
                    var dup_c = False
                    for ci in range(len(closed_paths)):
                        if closed_paths[ci] == cand.path:
                            dup_c = True
                            break
                    if not dup_c:
                        closed_paths.append(cand.path)
        if len(closed_paths) > 1:
            return String(
                "ambiguous import '",
                seg,
                "': found ",
                closed_paths[0],
                " and ",
                closed_paths[1],
            )
        if best_closed:
            cur_spec = best_closed^
        elif next_dir:
            cur_spec = next_dir^
        else:
            return String("")
    return String("")


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:961 (registerSourcePackageChildren)
def list_package_children(
    vfs: VfsStore,
    spec: ModuleSpec,
    include_roots: List[String],
    working_dir: String = "",
    disable_prebuilt: Bool = False,
) -> List[ModuleSpec]:
    """Enumerate direct importable children of a source package or namespace dir.
    """
    var dirs = List[String]()
    if spec.is_namespace():
        var search_dirs = collect_search_dirs(vfs, include_roots, working_dir)
        dirs = collect_namespace_portions(
            vfs, spec.namespace_components, search_dirs
        )
    elif spec.is_source_package():
        dirs.append(spec.path.copy())
    else:
        return List[ModuleSpec]()

    var names = List[String]()
    var specs = List[ModuleSpec]()
    var inside_pkg = spec.is_source_package()
    for d in range(len(dirs)):
        var entries: List[String]
        try:
            entries = vfs.list_dir(dirs[d])
        except:
            continue
        for e in range(len(entries)):
            var ent_name = entries[e]
            if ent_name == "__init__.mojo" or ent_name == "__init__.🔥":
                continue
            var full = join(dirs[d], ent_name)
            if case .some(child) = classify_module_path(vfs, full):
                if child.name == "__init__":
                    continue
                if child.is_precompiled() and (disable_prebuilt or inside_pkg):
                    continue
                var existing_idx = -1
                for k in range(len(names)):
                    if names[k] == child.name:
                        existing_idx = k
                        break
                if existing_idx < 0:
                    names.append(child.name.copy())
                    specs.append(child.copy())
                elif child.takes_import_precedence(specs[existing_idx]):
                    specs[existing_idx] = child.copy()

    # Sort deterministically by module name.
    var n = len(names)
    for i in range(1, n):
        var kn = names[i]
        var ks = specs[i].copy()
        var j = i - 1
        while j >= 0 and names[j] > kn:
            names[j + 1] = names[j]
            specs[j + 1] = specs[j].copy()
            j -= 1
        names[j + 1] = kn
        specs[j + 1] = ks^
    return specs^


def _is_excluded_workspace_dir(name: String, skip_third_party: Bool) -> Bool:
    """Return True for VCS/build/cache directories skipped during workspace discovery.
    """
    if name.byte_length() == 0:
        return True
    if name.as_bytes()[0] == UInt8(ord(".")):
        return True
    if (
        name == "build"
        or name == "target"
        or name == "dist"
        or name == "node_modules"
        or name == "__pycache__"
        or name == "CMakeFiles"
        or name == "bazel-bin"
        or name == "bazel-out"
        or name == "bazel-testlogs"
    ):
        return True
    if skip_third_party and (name == "third_party" or name == "vendor"):
        return True
    return False


def _split_path_segments(path: String) -> List[String]:
    """Split a normalized POSIX path on `/` omitting empty segments."""
    var segs = List[String]()
    var bs = path.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        while i < n and bs[i] == UInt8(ord("/")):
            i += 1
        var s = i
        while i < n and bs[i] != UInt8(ord("/")):
            i += 1
        if i > s:
            segs.append(String(path[byte=s:i]))
    return segs^


def _has_excluded_path_segment(
    norm_path: String, root_norm: String, skip_third_party: Bool
) -> Bool:
    """Return True if any segment of `norm_path` below its common prefix with `root_norm` is excluded.
    """
    var p_segs = _split_path_segments(norm_path)
    if len(p_segs) == 0:
        return True
    var r_segs = _split_path_segments(root_norm)
    var common = 0
    var min_len = len(p_segs) if len(p_segs) < len(r_segs) else len(r_segs)
    while common < min_len and p_segs[common] == r_segs[common]:
        common += 1
    for i in range(common, len(p_segs)):
        if _is_excluded_workspace_dir(p_segs[i], skip_third_party):
            return True
    return False


def _is_priority_source_dir(name: String) -> Bool:
    """Return True for primary project source directories visited first."""
    return (
        name == "src"
        or name == "packages"
        or name == "pkg"
        or name == "lib"
        or name == "app"
        or name == "cmd"
        or name == "tests"
    )


def _is_deferred_workspace_dir(name: String) -> Bool:
    """Return True for vendored directories deferred behind project sources."""
    return name == "third_party" or name == "vendor"


def _has_deferred_path_segment(norm_path: String, root_norm: String) -> Bool:
    """Return True if any segment of `norm_path` below its common prefix with `root_norm` is deferred.
    """
    var p_segs = _split_path_segments(norm_path)
    if len(p_segs) == 0:
        return False
    var r_segs = _split_path_segments(root_norm)
    var common = 0
    var min_len = len(p_segs) if len(p_segs) < len(r_segs) else len(r_segs)
    while common < min_len and p_segs[common] == r_segs[common]:
        common += 1
    for i in range(common, len(p_segs)):
        if _is_deferred_workspace_dir(p_segs[i]):
            return True
    return False


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:341 (traverseImportDirectories)
# mo-lsp diverges by using 3-tier iterative stacks (priority source dirs ->
# normal project dirs -> deferred `third_party`/`vendor`) so `max_files`
# truncation favors first-party code while `list_module_files_impl` still
# sorts the returned list deterministically.
def _walk_mojo_files(
    vfs: VfsStore,
    root_dir: String,
    mut out: List[String],
    max_files: Int = 0,
    skip_third_party: Bool = False,
    cancel: CancelToken = CancelToken.none(),
):
    """Iteratively discover Mojo source files with symlink-cycle and exclusion guards.
    """
    var priority_stack = List[String]()
    var normal_stack = List[String]()
    var deferred_stack = List[String]()
    var deferred_files = List[String]()
    var visited_dirs = Set[String]()
    var visited_files = Set[String]()
    var root_norm = vfs.normalize_path(root_dir)
    visited_dirs.add(root_norm)
    normal_stack.append(root_norm)

    while (
        len(priority_stack) > 0
        or len(normal_stack) > 0
        or len(deferred_stack) > 0
    ):
        if cancel.is_cancelled():
            return
        if max_files > 0 and len(out) >= max_files:
            return
        var dir_path: String
        var in_deferred = False
        if len(priority_stack) > 0:
            dir_path = priority_stack.pop()
        elif len(normal_stack) > 0:
            dir_path = normal_stack.pop()
        else:
            if len(deferred_files) > 0:
                for df_i in range(len(deferred_files)):
                    if cancel.is_cancelled():
                        return
                    if max_files > 0 and len(out) >= max_files:
                        return
                    out.append(deferred_files[df_i].copy())
                deferred_files.clear()
            dir_path = deferred_stack.pop()
            in_deferred = True
        var entries: List[String]
        try:
            entries = vfs.list_dir(dir_path)
        except:
            continue
        sort(entries)
        var priority_subdirs = List[String]()
        var normal_subdirs = List[String]()
        var deferred_subdirs = List[String]()
        for i in range(len(entries)):
            if cancel.is_cancelled():
                return
            if max_files > 0 and len(out) >= max_files:
                return
            var name = entries[i]
            if name.byte_length() == 0:
                continue
            if name.as_bytes()[0] == UInt8(ord(".")):
                continue
            var full = join(dir_path, name)
            if vfs.is_dir(full):
                if _is_excluded_workspace_dir(name, skip_third_party):
                    continue
                var norm_dir = vfs.normalize_path(full)
                if _is_excluded_workspace_dir(
                    basename(norm_dir), skip_third_party
                ):
                    continue
                if _has_excluded_path_segment(
                    norm_dir, root_norm, skip_third_party
                ):
                    continue
                if norm_dir in visited_dirs:
                    continue
                visited_dirs.add(norm_dir)
                if (
                    in_deferred
                    or _is_deferred_workspace_dir(name)
                    or _has_deferred_path_segment(norm_dir, root_norm)
                ):
                    deferred_subdirs.append(norm_dir^)
                elif _is_priority_source_dir(name):
                    priority_subdirs.append(norm_dir^)
                else:
                    normal_subdirs.append(norm_dir^)
            elif _is_mojo_source_ext(name):
                if not vfs.exists(full):
                    continue
                var norm_file = vfs.normalize_path(full)
                if _has_excluded_path_segment(
                    norm_file, root_norm, skip_third_party
                ):
                    continue
                if norm_file in visited_files:
                    continue
                visited_files.add(norm_file)
                if (
                    not skip_third_party
                    and not in_deferred
                    and _has_deferred_path_segment(norm_file, root_norm)
                ):
                    deferred_files.append(norm_file^)
                else:
                    out.append(norm_file^)
        var j = len(priority_subdirs)
        while j > 0:
            j -= 1
            priority_stack.append(priority_subdirs[j].copy())
        j = len(normal_subdirs)
        while j > 0:
            j -= 1
            normal_stack.append(normal_subdirs[j].copy())
        j = len(deferred_subdirs)
        while j > 0:
            j -= 1
            deferred_stack.append(deferred_subdirs[j].copy())

    for df_i in range(len(deferred_files)):
        if cancel.is_cancelled():
            return
        if max_files > 0 and len(out) >= max_files:
            return
        out.append(deferred_files[df_i].copy())


def list_module_files_impl(
    vfs: VfsStore,
    path_or_dir: String,
    max_files: Int = 0,
    skip_third_party: Bool = False,
    cancel: CancelToken = CancelToken.none(),
) -> List[String]:
    """Deterministically discover and sort `.mojo`/`.🔥` files under `path_or_dir`.
    """
    var out = List[String]()
    if path_or_dir.byte_length() == 0:
        return out^
    if cancel.is_cancelled():
        return out^
    var norm = vfs.normalize_path(path_or_dir)
    if not vfs.exists(norm):
        return out^
    if vfs.is_dir(norm):
        _walk_mojo_files(vfs, norm, out, max_files, skip_third_party, cancel)
        sort(out)
        return out^
    if _is_mojo_source_ext(basename(norm)):
        out.append(norm^)
    return out^


# ===-----------------------------------------------------------------------===#
# ImportPath & Relative Import Resolution
# ===-----------------------------------------------------------------------===#


struct ImportPath(Copyable, Movable):
    """Structured absolute or relative Mojo import path (`relative_level`, `components`).
    """

    var relative_level: Int
    var components: List[String]

    def __init__(
        out self,
        relative_level: Int = 0,
        var components: List[String] = List[String](),
    ):
        self.relative_level = relative_level
        self.components = components^

    def __init__(out self, *, copy: Self):
        self.relative_level = copy.relative_level
        self.components = copy.components.copy()

    # upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:85 (ImportPath::toAttr)
    def to_dotted_string(self) -> String:
        var out = String("")
        for _ in range(self.relative_level):
            out.write(".")
        for i in range(len(self.components)):
            if i > 0:
                out.write(".")
            out.write(escape_segment_if_dotted(self.components[i]))
        return out^

    @staticmethod
    def parse(raw: String) -> Self:
        var bs = raw.as_bytes()
        var rel = 0
        while rel < len(bs) and bs[rel] == UInt8(ord(".")):
            rel += 1
        var rest = String(raw[byte = rel : len(bs)])
        return Self(rel, _split_dotted(rest))


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:845 (importModuleState)
def resolve_relative_module_name(
    current_module: String,
    current_is_package: Bool,
    import_path: ImportPath,
) raises -> String:
    """Resolve `import_path` relative to `current_module` to an absolute dotted name.
    """
    if import_path.relative_level <= 0:
        return _join_dotted(import_path.components, len(import_path.components))

    var cur_parts = _split_dotted(current_module)
    if len(cur_parts) == 0:
        raise Error("cannot import relative to a top-level package")

    # Find enclosing package: a file module steps up once; a package starts at itself.
    var pkg_len = len(cur_parts) if current_is_package else len(cur_parts) - 1
    if pkg_len <= 0:
        raise Error("cannot import relative to a top-level package")

    # Additional leading dots walk up enclosing packages.
    var steps_up = import_path.relative_level - 1
    while steps_up > 0:
        pkg_len -= 1
        if pkg_len <= 0:
            raise Error(
                "attempted relative import with no known parent package"
            )
        steps_up -= 1

    var combined = List[String]()
    for i in range(pkg_len):
        combined.append(cur_parts[i])
    for i in range(len(import_path.components)):
        combined.append(import_path.components[i])
    return _join_dotted(combined, len(combined))


# ===-----------------------------------------------------------------------===#
# Lossless CST Import Statement Extraction
# ===-----------------------------------------------------------------------===#


struct ParsedImportItem(Copyable, Movable):
    var source_name: String
    var alias_name: String
    var has_alias: Bool

    def __init__(
        out self,
        source_name: String,
        alias_name: String = "",
        has_alias: Bool = False,
    ):
        self.source_name = source_name
        self.alias_name = alias_name if has_alias else source_name
        self.has_alias = has_alias


struct ParsedImport(Copyable, Movable):
    """Structured import statement parsed strictly from top-level `IMPORT_STMT` headers.
    """

    var module_path: ImportPath
    var is_from: Bool
    var is_wildcard: Bool
    var items: List[ParsedImportItem]
    var byte_offset: UInt32

    def __init__(
        out self,
        var module_path: ImportPath,
        is_from: Bool,
        is_wildcard: Bool = False,
        var items: List[ParsedImportItem] = List[ParsedImportItem](),
        byte_offset: UInt32 = UInt32(0),
    ):
        self.module_path = module_path^
        self.is_from = is_from
        self.is_wildcard = is_wildcard
        self.items = items^
        self.byte_offset = byte_offset


@fieldwise_init
struct _FlatTok(Copyable, Movable):
    var kind: SyntaxKind
    var text: String


def _collect_header_tokens(
    arena: GreenArena, node: GreenHandle, mut out: List[_FlatTok]
):
    if node.is_token():
        var td = arena.token_data(node)
        var k = SyntaxKind(td.kind)
        if not k.is_trivia():
            out.append(_FlatTok(k, arena.token_text(node)))
        return
    var n = arena.node_child_count(node)
    for i in range(n):
        _collect_header_tokens(arena, arena.node_child_at(node, i), out)


def _parse_single_import_header(
    toks: List[_FlatTok], byte_offset: UInt32, mut out: List[ParsedImport]
):
    var n = len(toks)
    if n == 0:
        return

    if toks[0].kind == SyntaxKind.KW_FROM:
        var i = 1
        var rel = 0
        var comps = List[String]()
        # Count leading dots (`.`, `..`, `...` may lex as DOT or ELLIPSIS).
        while i < n:
            if toks[i].kind == SyntaxKind.DOT:
                rel += 1
                i += 1
            elif toks[i].text == "...":
                rel += 3
                i += 1
            else:
                break
        while i < n and toks[i].kind != SyntaxKind.KW_IMPORT:
            if toks[i].kind.is_ident_like():
                comps.append(strip_outer_backticks(toks[i].text))
            i += 1
        if i >= n or toks[i].kind != SyntaxKind.KW_IMPORT:
            return
        i += 1  # consume `import`
        if i < n and toks[i].kind == SyntaxKind.STAR:
            out.append(
                ParsedImport(
                    ImportPath(rel, comps^),
                    is_from=True,
                    is_wildcard=True,
                    byte_offset=byte_offset,
                )
            )
            return
        var items = List[ParsedImportItem]()
        while i < n:
            var tk = toks[i].kind
            if (
                tk == SyntaxKind.L_PAREN
                or tk == SyntaxKind.R_PAREN
                or tk == SyntaxKind.COMMA
            ):
                i += 1
                continue
            if not tk.is_ident_like():
                break
            var src_name = strip_outer_backticks(toks[i].text)
            i += 1
            if (
                i + 1 < n
                and toks[i].kind == SyntaxKind.KW_AS
                and toks[i + 1].kind.is_ident_like()
            ):
                items.append(
                    ParsedImportItem(
                        src_name,
                        strip_outer_backticks(toks[i + 1].text),
                        has_alias=True,
                    )
                )
                i += 2
            else:
                items.append(ParsedImportItem(src_name))
        out.append(
            ParsedImport(
                ImportPath(rel, comps^),
                is_from=True,
                is_wildcard=False,
                items=items^,
                byte_offset=byte_offset,
            )
        )
        return

    if toks[0].kind == SyntaxKind.KW_IMPORT:
        var i = 1
        while i < n:
            if toks[i].kind == SyntaxKind.COMMA:
                i += 1
                continue
            var comps = List[String]()
            if not toks[i].kind.is_ident_like():
                break
            comps.append(strip_outer_backticks(toks[i].text))
            i += 1
            while (
                i + 1 < n
                and toks[i].kind == SyntaxKind.DOT
                and toks[i + 1].kind.is_ident_like()
            ):
                comps.append(strip_outer_backticks(toks[i + 1].text))
                i += 2
            var items = List[ParsedImportItem]()
            if (
                i + 1 < n
                and toks[i].kind == SyntaxKind.KW_AS
                and toks[i + 1].kind.is_ident_like()
            ):
                items.append(
                    ParsedImportItem(
                        comps[len(comps) - 1],
                        strip_outer_backticks(toks[i + 1].text),
                        has_alias=True,
                    )
                )
                i += 2
            elif len(comps) > 0:
                items.append(ParsedImportItem(comps[0]))
            out.append(
                ParsedImport(
                    ImportPath(0, comps^),
                    is_from=False,
                    is_wildcard=False,
                    items=items^,
                    byte_offset=byte_offset,
                )
            )


def parse_imports_from_cst(
    arena: GreenArena, root: GreenHandle
) -> List[ParsedImport]:
    """Extract all top-level `IMPORT_STMT` declarations from a module CST root.
    """
    var out = List[ParsedImport]()
    if not root.is_node():
        return out^
    var n = arena.node_child_count(root)
    var off: UInt32 = 0
    for i in range(n):
        var ch = arena.node_child_at(root, i)
        var tlen = arena.child_text_len(ch)
        if ch.is_node() and arena.child_kind(ch) == SyntaxKind.IMPORT_STMT:
            var cn = arena.node_child_count(ch)
            for j in range(cn):
                var sub = arena.node_child_at(ch, j)
                if sub.is_node() and arena.child_kind(sub) == SyntaxKind.HEADER:
                    var toks = List[_FlatTok]()
                    _collect_header_tokens(arena, sub, toks)
                    _parse_single_import_header(toks, off, out)
                    break
        off += tlen
    return out^


def is_base_image_module_sentinel(file_id: FileId) -> Bool:
    """Return True if `file_id` lies in the synthetic base-image FileId range.
    """
    return (file_id.raw & UInt32(0x8000_0000)) != UInt32(0)


def base_module_synthetic_file_id(base_module_id: UInt32) -> FileId:
    """Map a base-image `module_id` into a collision-free synthetic `FileId`."""
    return FileId(UInt32(0x8000_0000) | (base_module_id & UInt32(0x7FFF_FFFF)))
