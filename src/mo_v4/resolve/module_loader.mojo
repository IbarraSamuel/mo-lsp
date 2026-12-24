"""Module path resolution, package/dir classification, CST import parsing, and prelude manifest.

Layer: `mo_v4.resolve` (depends on `base`, `syntax`, `vfs`, `query_db`,
`core_ir`, `mojoc_base`).

# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp
# upstream: Mojo/lib/MojoParser/SharedState.cpp
"""

from std.collections import List, Optional, Set
from std.os.path import basename, join

from mo_v4.base import FileId
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind
from mo_v4.vfs import VfsStore


# ===-----------------------------------------------------------------------===#
# ModuleSpec & Classification
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ModuleKind(Equatable, TrivialRegisterPassable, Writable):
    """Module entry kind ordered by upstream import precedence (smaller wins)."""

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
        """Return the `__init__.mojo` (or `__init__.🔥`) path inside a source package."""
        var mojo_init = join(self.path, "__init__.mojo")
        if vfs.stat_kind(mojo_init) == UInt8(1):
            return mojo_init^
        var fire_init = join(self.path, "__init__.🔥")
        if vfs.stat_kind(fire_init) == UInt8(1):
            return fire_init^
        return mojo_init^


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
    """Return deduplicated search roots (`-I` roots, then entry `working_dir`)."""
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
    """Find the highest-precedence importable child named `module_name` in `include_dir`."""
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


def _split_dotted(raw: String) -> List[String]:
    var out = List[String]()
    var bs = raw.as_bytes()
    var start = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord(".")):
            if i > start:
                out.append(String(raw[byte=start:i]))
            start = i + 1
    if start < len(bs):
        out.append(String(raw[byte = start : len(bs)]))
    return out^


def _join_dotted(parts: List[String], end_exclusive: Int) -> String:
    var out = String("")
    for i in range(end_exclusive):
        if i > 0:
            out.write(".")
        out.write(parts[i])
    return out^


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:207 (collectNamespacePortions)
def collect_namespace_portions(
    vfs: VfsStore,
    components: List[String],
    search_dirs: List[String],
) -> List[String]:
    """Collect deduplicated directory portions matching a namespace component chain."""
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
    """Resolve a dotted absolute module name to a `ModuleSpec` across `-I` roots."""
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
                    ModuleSpec(
                        cand.name, cand.path, cand.kind, ns_comps^
                    )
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


# upstream: Mojo/lib/MojoParser/ModuleLoader.cpp:961 (registerSourcePackageChildren)
def list_package_children(
    vfs: VfsStore,
    spec: ModuleSpec,
    include_roots: List[String],
    working_dir: String = "",
    disable_prebuilt: Bool = False,
) -> List[ModuleSpec]:
    """Enumerate direct importable children of a source package or namespace dir."""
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


def _sort_strings_det(mut items: List[String]):
    var n = len(items)
    for i in range(1, n):
        var key = items[i]
        var j = i - 1
        while j >= 0 and items[j] > key:
            items[j + 1] = items[j]
            j -= 1
        items[j + 1] = key


def _walk_mojo_files(
    vfs: VfsStore, dir_path: String, mut out: List[String], depth: Int
):
    if depth > 64:
        return
    var entries: List[String]
    try:
        entries = vfs.list_dir(dir_path)
    except:
        return
    for i in range(len(entries)):
        var name = entries[i]
        if name.byte_length() == 0:
            continue
        if name.as_bytes()[0] == UInt8(ord(".")):
            continue
        var full = join(dir_path, name)
        if vfs.is_dir(full):
            _walk_mojo_files(vfs, full, out, depth + 1)
        elif _is_mojo_source_ext(name):
            out.append(vfs.normalize_path(full))


def list_module_files_impl(vfs: VfsStore, path_or_dir: String) -> List[String]:
    """Deterministically discover and sort `.mojo`/`.🔥` files under `path_or_dir`."""
    var out = List[String]()
    if path_or_dir.byte_length() == 0:
        return out^
    var norm = vfs.normalize_path(path_or_dir)
    if not vfs.exists(norm):
        return out^
    if vfs.is_dir(norm):
        _walk_mojo_files(vfs, norm, out, 0)
        _sort_strings_det(out)
        return out^
    if _is_mojo_source_ext(basename(norm)):
        out.append(norm^)
    return out^


# ===-----------------------------------------------------------------------===#
# ImportPath & Relative Import Resolution
# ===-----------------------------------------------------------------------===#


struct ImportPath(Copyable, Movable):
    """Structured absolute or relative Mojo import path (`relative_level`, `components`)."""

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
            out.write(self.components[i])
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
    """Resolve `import_path` relative to `current_module` to an absolute dotted name."""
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
    """Structured import statement parsed strictly from top-level `IMPORT_STMT` headers."""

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
                comps.append(toks[i].text.copy())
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
            var src_name = toks[i].text.copy()
            i += 1
            if (
                i + 1 < n
                and toks[i].kind == SyntaxKind.KW_AS
                and toks[i + 1].kind.is_ident_like()
            ):
                items.append(
                    ParsedImportItem(
                        src_name, toks[i + 1].text.copy(), has_alias=True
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
            comps.append(toks[i].text.copy())
            i += 1
            while (
                i + 1 < n
                and toks[i].kind == SyntaxKind.DOT
                and toks[i + 1].kind.is_ident_like()
            ):
                comps.append(toks[i + 1].text.copy())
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
                        toks[i + 1].text.copy(),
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
    """Extract all top-level `IMPORT_STMT` declarations from a module CST root."""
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


# ===-----------------------------------------------------------------------===#
# Mojo 1.3.0 `std.prelude` Re-export Manifest
# upstream: mojo/stdlib/std/prelude/__init__.mojo
# upstream: Mojo/lib/MojoParser/SharedState.cpp:1184 (importBuiltinModules)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct PreludeReexport(TrivialRegisterPassable):
    """One re-export declared by `std/prelude/__init__.mojo`."""

    var source_module: StaticString
    var source_name: StaticString
    var export_name: StaticString


def _add_pr(
    mut out: List[PreludeReexport],
    mod: StaticString,
    name: StaticString,
    export_as: StaticString = "",
):
    out.append(
        PreludeReexport(
            mod,
            name,
            export_as if export_as.byte_length() > 0 else name,
        )
    )


def std_prelude_manifest() -> List[PreludeReexport]:
    """Return the exact Mojo 1.3.0 `std.prelude` re-export list."""
    var out = List[PreludeReexport](capacity=160)

    # std.collections
    _add_pr(out, "std.collections", "Dict")
    _add_pr(out, "std.collections", "Array")
    _add_pr(out, "std.collections", "KeyElement")
    _add_pr(out, "std.collections", "List")
    _add_pr(out, "std.collections", "Optional")
    _add_pr(out, "std.collections", "ImmSpan")
    _add_pr(out, "std.collections", "MutSpan")
    _add_pr(out, "std.collections", "Span")

    # std.collections.string
    _add_pr(out, "std.collections.string", "Codepoint")
    _add_pr(out, "std.collections.string", "ImmStringSpan")
    _add_pr(out, "std.collections.string", "ImmStringSlice")
    _add_pr(out, "std.collections.string", "StaticString")
    _add_pr(out, "std.collections.string", "String")
    _add_pr(out, "std.collections.string", "StringSpan")
    _add_pr(out, "std.collections.string", "StringSlice")
    _add_pr(out, "std.collections.string", "ascii")
    _add_pr(out, "std.collections.string", "atof")
    _add_pr(out, "std.collections.string", "atol")
    _add_pr(out, "std.collections.string", "chr")
    _add_pr(out, "std.collections.string", "ord")

    # std.format / std.hash / std.io
    _add_pr(out, "std.format", "Writable")
    _add_pr(out, "std.format", "Writer")
    _add_pr(out, "std.format", "repr")
    _add_pr(out, "std.hash.hash", "Hashable")
    _add_pr(out, "std.hash.hash", "hash")
    _add_pr(out, "std.hash.hash", "hash_bytes")
    _add_pr(out, "std.io.file", "FileHandle")
    _add_pr(out, "std.io.file", "open")
    _add_pr(out, "std.io.file_descriptor", "BorrowedFileDescriptor")
    _add_pr(out, "std.io.file_descriptor", "RawFileDescriptor")
    _add_pr(out, "std.io.io", "input")
    _add_pr(out, "std.io.io", "print")

    # std.builtin.*
    _add_pr(out, "std.builtin.anytype", "Some")
    _add_pr(out, "std.builtin.anytype", "SomeTypeList")
    _add_pr(out, "std.builtin.bool", "Bool")
    _add_pr(out, "std.builtin.bool", "Boolable")
    _add_pr(out, "std.builtin.bool", "all")
    _add_pr(out, "std.builtin.bool", "any")
    _add_pr(out, "std.builtin.breakpoint", "breakpoint")
    _add_pr(out, "std.builtin.builtin_slice", "Slice")
    _add_pr(out, "std.builtin.builtin_slice", "slice")
    _add_pr(out, "std.builtin.calling_convention", "CallingConvention")
    _add_pr(out, "std.builtin.comparable", "Comparable")
    _add_pr(out, "std.builtin.comparable", "Equatable")
    _add_pr(out, "std.builtin.debug_assert", "debug_assert")
    _add_pr(out, "std.builtin.dtype", "DType")
    _add_pr(out, "std.builtin.inline_level", "InlineLevel")
    _add_pr(out, "std.builtin.error", "Error")
    _add_pr(out, "std.builtin.float_literal", "FloatLiteral")
    _add_pr(out, "std.builtin.floatable", "Floatable")
    _add_pr(out, "std.builtin.floatable", "FloatableRaising")
    _add_pr(out, "std.builtin.format_int", "bin")
    _add_pr(out, "std.builtin.format_int", "hex")
    _add_pr(out, "std.builtin.format_int", "oct")
    _add_pr(out, "std.builtin.identifiable", "Identifiable")
    _add_pr(out, "std.builtin.int", "Indexer")
    _add_pr(out, "std.builtin.int", "Intable")
    _add_pr(out, "std.builtin.int", "IntableRaising")
    _add_pr(out, "std.builtin.int", "index")
    _add_pr(out, "std.builtin.int_literal", "IntLiteral")
    _add_pr(out, "std.builtin.len", "Sized")
    _add_pr(out, "std.builtin.len", "SizedRaising")
    _add_pr(out, "std.builtin.len", "len")
    _add_pr(out, "std.builtin.none", "NoneType")
    _add_pr(out, "std.builtin.range", "range")
    _add_pr(out, "std.builtin.rebind", "rebind")
    _add_pr(out, "std.builtin.rebind", "rebind_var")
    _add_pr(out, "std.builtin.reversed", "ReversibleRange")
    _add_pr(out, "std.builtin.reversed", "reversed")
    _add_pr(out, "std.builtin.simd_length", "SIMDLength")
    _add_pr(out, "std.builtin.sort", "partition")
    _add_pr(out, "std.builtin.sort", "sort")
    _add_pr(out, "std.builtin.string_literal", "StringLiteral")
    _add_pr(out, "std.builtin.swap", "swap")
    _add_pr(out, "std.builtin.tuple", "Tuple")
    _add_pr(out, "std.builtin.type_aliases", "Never")
    _add_pr(out, "std.builtin.value", "Defaultable")
    _add_pr(out, "std.builtin.value", "materialize")
    _add_pr(out, "std.builtin.value", "RegisterPassable")
    _add_pr(out, "std.builtin.value", "TrivialRegisterPassable")
    _add_pr(out, "std.builtin.variadics", "TypeList")
    _add_pr(out, "std.builtin.variadics", "ParameterList")
    _add_pr(out, "std.builtin.variadics", "VariadicList")
    _add_pr(out, "std.builtin.variadics", "VariadicPack")

    # std.math.math
    _add_pr(out, "std.math.math", "Absable")
    _add_pr(out, "std.math.math", "Roundable")
    _add_pr(out, "std.math.math", "abs")
    _add_pr(out, "std.math.math", "divmod")
    _add_pr(out, "std.math.math", "max")
    _add_pr(out, "std.math.math", "min")
    _add_pr(out, "std.math.math", "pow")
    _add_pr(out, "std.math.math", "round")

    # std.simd
    _add_pr(out, "std.simd", "SIMD")
    _add_pr(out, "std.simd", "BFloat16")
    _add_pr(out, "std.simd", "Byte")
    _add_pr(out, "std.simd", "Float4_e2m1fn")
    _add_pr(out, "std.simd", "Float8_e4m3fn")
    _add_pr(out, "std.simd", "Float8_e4m3fnuz")
    _add_pr(out, "std.simd", "Float8_e5m2")
    _add_pr(out, "std.simd", "Float8_e5m2fnuz")
    _add_pr(out, "std.simd", "Float8_e8m0fnu")
    _add_pr(out, "std.simd", "Float16")
    _add_pr(out, "std.simd", "Float32")
    _add_pr(out, "std.simd", "Float64")
    _add_pr(out, "std.simd", "Int")
    _add_pr(out, "std.simd", "Int8")
    _add_pr(out, "std.simd", "Int16")
    _add_pr(out, "std.simd", "Int32")
    _add_pr(out, "std.simd", "Int64")
    _add_pr(out, "std.simd", "Int128")
    _add_pr(out, "std.simd", "Int256")
    _add_pr(out, "std.simd", "Scalar")
    _add_pr(out, "std.simd", "UInt8")
    _add_pr(out, "std.simd", "UInt16")
    _add_pr(out, "std.simd", "UInt32")
    _add_pr(out, "std.simd", "UInt64")
    _add_pr(out, "std.simd", "UInt128")
    _add_pr(out, "std.simd", "UInt256")
    _add_pr(out, "std.simd", "UInt")

    # std.documentation / std.iter / std.memory / std.origin / std.reflection / std.traits
    _add_pr(out, "std.documentation", "doc_hidden")
    _add_pr(out, "std.iter", "Iterable")
    _add_pr(out, "std.iter", "IterableOwned")
    _add_pr(out, "std.iter", "Iterator")
    _add_pr(out, "std.iter", "StopIteration")
    _add_pr(out, "std.iter", "enumerate")
    _add_pr(out, "std.iter", "filter")
    _add_pr(out, "std.iter", "iter")
    _add_pr(out, "std.iter", "map")
    _add_pr(out, "std.iter", "next")
    _add_pr(out, "std.iter", "zip")
    _add_pr(out, "std.memory", "AddressSpace")
    _add_pr(out, "std.memory", "OptionalImmPointer")
    _add_pr(out, "std.memory", "OptionalMutPointer")
    _add_pr(out, "std.memory", "OptionalPointer")
    _add_pr(out, "std.memory", "ImmPointer")
    _add_pr(out, "std.memory", "MutPointer")
    _add_pr(out, "std.memory", "Pointer")
    _add_pr(out, "std.memory", "OpaquePointer")
    _add_pr(out, "std.memory", "MutOpaquePointer")
    _add_pr(out, "std.memory", "ImmOpaquePointer")
    _add_pr(out, "std.memory", "alloc")
    _add_pr(out, "std.origin", "AnyOrigin")
    _add_pr(out, "std.origin", "ImmAnyOrigin")
    _add_pr(out, "std.origin", "ImmutAnyOrigin")
    _add_pr(out, "std.origin", "ImmOrigin")
    _add_pr(out, "std.origin", "MutAnyOrigin")
    _add_pr(out, "std.origin", "MutOrigin")
    _add_pr(out, "std.origin", "Origin")
    _add_pr(out, "std.origin", "OriginSet")
    _add_pr(out, "std.origin", "ImmStaticOrigin")
    _add_pr(out, "std.origin", "UntrackedOrigin")
    _add_pr(out, "std.origin", "ImmUntrackedOrigin")
    _add_pr(out, "std.origin", "MutUntrackedOrigin")
    _add_pr(out, "std.origin", "UnsafeUntrackedOrigin")
    _add_pr(out, "std.origin", "ImmUnsafeUntrackedOrigin")
    _add_pr(out, "std.origin", "MutUnsafeUntrackedOrigin")
    _add_pr(out, "std.origin", "UnsafeAnyOrigin")
    _add_pr(out, "std.origin", "MutUnsafeAnyOrigin")
    _add_pr(out, "std.origin", "ImmUnsafeAnyOrigin")
    _add_pr(out, "std.reflection", "reflect")
    _add_pr(out, "std.traits", "AnyType")
    _add_pr(out, "std.traits", "Copyable")
    _add_pr(out, "std.traits", "Deinitable")
    _add_pr(out, "std.traits", "ImplicitlyCopyable")
    _add_pr(out, "std.traits", "Movable")
    _add_pr(out, "std.traits.deinitable", "deinit")
    return out^


def is_base_image_module_sentinel(file_id: FileId) -> Bool:
    """Return True if `file_id` lies in the synthetic base-image FileId range."""
    return (file_id.raw & UInt32(0x8000_0000)) != UInt32(0)


def base_module_synthetic_file_id(base_module_id: UInt32) -> FileId:
    """Map a base-image `module_id` into a collision-free synthetic `FileId`."""
    return FileId(UInt32(0x8000_0000) | (base_module_id & UInt32(0x7FFF_FFFF)))
