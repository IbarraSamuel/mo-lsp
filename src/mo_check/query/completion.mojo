"""5-way LSP completion engine: `foo.` members, `.` enum/static, `import` paths/symbols, call `kwarg=`, and lexical + prelude scopes."""

from std.collections import List, Optional, Set
from std.os.path import basename, dirname, join
from mo_check.index.spatial import SpatialNodeKind, SpatialSpanIndex
from mo_check.ir.decls import DeclKind, DeclOriginSource, ScopeKind
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    ModuleId,
    ScopeId,
    SliceSpan,
    StmtId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.types import PassingKind, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import FileTypedInfo, p3_expr_key, p3_stmt_key
from mo_check.sema.param_inf import unwrap_import_decl_fast
from mo_check.syntax.ast import CallDelimMeta, FileAstArena
from mo_check.vfs.fs import FsEntryKind
from mo_check.workspace.db import WorkspaceDb
from .format import (
    extract_docstring,
    format_decl_signature,
    format_type,
)
from .resolve import (
    analyze_active_call_arg,
    ensure_mojoc_body_ready,
    ensure_mojoc_sig_ready,
    find_enclosing_call_delim,
    resolve_callee_overloads,
    unwrap_type_to_container_decl,
)
from .types import LspCompletionItem, LspCompletionKind


def _completion_kind_for_decl(
    decl_id: DeclId, dm: DeclMaterializer, in_type_member: Bool = False
) -> LspCompletionKind:
    if not decl_id.is_valid() or not dm.arenas.decls.is_valid_id(decl_id):
        return LspCompletionKind.variable
    match dm.arenas.decls.get_entry(decl_id).kind:
        case .fn_decl:
            return (
                LspCompletionKind.method if in_type_member else LspCompletionKind.function
            )
        case .struct_decl | .union_decl | .extension_decl:
            return LspCompletionKind.struct_type
        case .trait_decl:
            return LspCompletionKind.trait_type
        case .enum_decl:
            return LspCompletionKind.enum_type
        case .enum_case_decl:
            return LspCompletionKind.enum_member
        case .field_decl:
            return LspCompletionKind.field
        case .param_decl:
            return LspCompletionKind.parameter
        case .alias_decl:
            return LspCompletionKind.constant
        case .module_decl | .package_decl | .file_module_decl:
            return LspCompletionKind.module
        case _:
            return LspCompletionKind.variable


def _is_private_member_name(name: String) -> Bool:
    if name.byte_length() == 0:
        return True
    if name.startswith("__") and name.endswith("__"):
        return False
    return name.startswith("_")


def _matches_prefix(label: String, prefix: String) -> Bool:
    if prefix.byte_length() == 0:
        return True
    return label.startswith(prefix)


def _item_less(a: LspCompletionItem, b: LspCompletionItem) -> Bool:
    if a.sort_priority != b.sort_priority:
        return a.sort_priority < b.sort_priority
    return a.label < b.label


@inline(.never)
def _sort_completion_items(mut items: List[LspCompletionItem]):
    var n = len(items)
    if n <= 1:
        return
    var buf = List[LspCompletionItem](capacity=n)
    for i in range(n):
        buf.append(items[i].copy())
    var width = 1
    while width < n:
        var left = 0
        while left < n:
            var mid = min(left + width, n)
            var right = min(left + width * 2, n)
            var i = left
            var j = mid
            var k = left
            while i < mid and j < right:
                if _item_less(items[j], items[i]):
                    buf[k] = items[j].copy()
                    j += 1
                else:
                    buf[k] = items[i].copy()
                    i += 1
                k += 1
            while i < mid:
                buf[k] = items[i].copy()
                i += 1
                k += 1
            while j < right:
                buf[k] = items[j].copy()
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            items[idx] = buf[idx].copy()
        width *= 2


def _add_decl_item(
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    label: String,
    decl_id: DeclId,
    mut dm: DeclMaterializer,
    prefix: String,
    in_type_member: Bool,
    priority: UInt8,
    allow_private: Bool,
):
    if label.byte_length() == 0 or label == "_Self" or label in seen:
        return
    if not _matches_prefix(label, prefix):
        return
    if not allow_private and _is_private_member_name(label):
        return
    if (
        not prefix.startswith("__")
        and label.startswith("__")
        and label.endswith("__")
    ):
        if in_type_member:
            return
    var eff = unwrap_import_decl_fast(dm, decl_id)
    if not eff.is_valid() or not dm.arenas.decls.is_valid_id(eff):
        return
    if not allow_private and dm.arenas.decls.has_signature(eff):
        if not dm.arenas.decls.get_signature(eff).is_public:
            return
    seen.add(label.copy())
    var kind = _completion_kind_for_decl(eff, dm, in_type_member)
    var detail = format_decl_signature(eff, dm)
    var doc = extract_docstring(eff, dm)
    out.append(
        LspCompletionItem(
            label=label.copy(),
            kind=kind,
            detail=detail^,
            insert_text=label.copy(),
            docstring=doc^,
            sort_priority=priority,
        )
    )


def _can_see_private_members(
    dm: DeclMaterializer, cur_fid: FileId, container_decl: DeclId
) -> Bool:
    if not dm.arenas.decls.is_valid_id(container_decl):
        return False
    var e = dm.arenas.decls.get_entry(container_decl).copy()
    if e.source_kind == DeclOriginSource.mojoc_bytecode:
        return False
    if e.span.file == cur_fid:
        return True
    if (
        e.span.file.is_valid()
        and dm.files.has_file(e.span.file)
        and dm.files.has_file(cur_fid)
    ):
        var d1 = dirname(dm.files.entries[Int(e.span.file.raw)].canonical_path)
        var d2 = dirname(dm.files.entries[Int(cur_fid.raw)].canonical_path)
        if d1.byte_length() > 0 and d1 == d2:
            return True
    return False


@inline(.never)
def _complete_attr_members(
    mut db: WorkspaceDb,
    fid: FileId,
    base_tid: TypeId,
    prefix: String,
    cancel: CancelToken,
) -> List[LspCompletionItem]:
    """Mode 1: `foo.<cursor>` member completion across struct fields, methods,
    comptime members, trait conformances, extensions, modules, and `.mojoc` stdlib.
    """
    var out = List[LspCompletionItem]()
    var seen = Set[String]()
    if cancel.is_cancelled() or not base_tid.is_valid():
        return out^
    ref dm = db._dm
    var unwrapped = unwrap_type_to_container_decl(base_tid, dm)
    var container_d = unwrapped[0]
    var mod_id = unwrapped[2]

    # Module attribute access: `mod.<cursor>`
    if mod_id.is_valid():
        var h = dm.pg.get_handle(mod_id)
        if h.init_scope.is_valid():
            var pairs = dm.arenas.scopes.binding_names_and_decls(h.init_scope)
            for i in range(len(pairs)):
                if cancel.is_cancelled():
                    return List[LspCompletionItem]()
                var nm = String(dm.arenas.interner.resolve_ref(pairs[i][0]))
                _add_decl_item(
                    out, seen, nm, pairs[i][1], dm, prefix, False, 1, False
                )
        _sort_completion_items(out)
        return out^

    if not container_d.is_valid() or not dm.arenas.decls.is_valid_id(
        container_d
    ):
        return out^

    ensure_mojoc_body_ready(container_d, dm)
    var allow_priv = _can_see_private_members(dm, fid, container_d)

    # 1. Direct struct/enum/union/trait members
    if dm.arenas.decls.has_signature(container_d):
        var mscope = dm.arenas.decls.get_signature(container_d).members_scope
        if mscope.is_valid():
            var pairs = dm.arenas.scopes.binding_names_and_decls(mscope)
            for i in range(len(pairs)):
                if cancel.is_cancelled():
                    return List[LspCompletionItem]()
                var md = unwrap_import_decl_fast(dm, pairs[i][1])
                if not dm.arenas.decls.is_valid_id(md):
                    continue
                var me = dm.arenas.decls.get_entry(md).copy()
                if me.kind == DeclKind.param_decl:
                    continue
                var nm = String(dm.arenas.interner.resolve_ref(pairs[i][0]))
                var prio: UInt8 = 0 if (
                    me.kind == DeclKind.field_decl
                    or me.kind == DeclKind.enum_case_decl
                ) else 1
                _add_decl_item(
                    out, seen, nm, md, dm, prefix, True, prio, allow_priv
                )

        # 2. Methods & aliases inherited from trait conformances
        var trait_decls = List[DeclId]()
        var confs = dm.arenas.decls.conformance_specs_view(
            dm.arenas.decls.get_signature(container_d).conformances
        )
        for ci in range(len(confs)):
            if confs[ci].is_negated:
                continue
            var tr = confs[ci].trait_ref
            if tr.is_valid() and Int(tr.local_index()) < Int(
                dm.arenas.traits.count()
            ):
                var td = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tr).decl
                )
                if td.is_valid():
                    trait_decls.append(td)
        for ti_idx in range(len(trait_decls)):
            if cancel.is_cancelled():
                return List[LspCompletionItem]()
            var td = trait_decls[ti_idx]
            ensure_mojoc_body_ready(td, dm)
            if dm.arenas.decls.has_signature(td):
                var tscope = dm.arenas.decls.get_signature(td).members_scope
                if tscope.is_valid():
                    var tpairs = dm.arenas.scopes.binding_names_and_decls(
                        tscope
                    )
                    for ti in range(len(tpairs)):
                        var tmd = unwrap_import_decl_fast(dm, tpairs[ti][1])
                        if not dm.arenas.decls.is_valid_id(tmd):
                            continue
                        var tme = dm.arenas.decls.get_entry(tmd).copy()
                        if tme.kind == DeclKind.param_decl:
                            continue
                        var tnm = String(
                            dm.arenas.interner.resolve_ref(tpairs[ti][0])
                        )
                        _add_decl_item(
                            out, seen, tnm, tmd, dm, prefix, True, 2, False
                        )

    # 3. Extension methods from `.mojoc` & source extension tables
    var mojoc_ext_items = List[Tuple[String, DeclId]]()
    for kv in dm.mojoc.extension_table.items():
        if kv.key[0] == container_d:
            var enm = String(dm.arenas.interner.resolve_ref(kv.key[1]))
            for ei in range(len(kv.value)):
                mojoc_ext_items.append((enm.copy(), kv.value[ei]))
    for i in range(len(mojoc_ext_items)):
        _add_decl_item(
            out,
            seen,
            mojoc_ext_items[i][0],
            mojoc_ext_items[i][1],
            dm,
            prefix,
            True,
            2,
            False,
        )

    var src_ext_items = List[Tuple[String, DeclId]]()
    var cname_sym = dm.arenas.decls.get_entry(container_d).name_sym
    for kv in dm.source_extension_table.items():
        if kv.key[1] == cname_sym:
            for ei in range(len(kv.value)):
                var ext_d = kv.value[ei]
                if dm.arenas.decls.has_signature(ext_d):
                    var escope = dm.arenas.decls.get_signature(
                        ext_d
                    ).members_scope
                    if escope.is_valid():
                        var epairs = dm.arenas.scopes.binding_names_and_decls(
                            escope
                        )
                        for epi in range(len(epairs)):
                            var enm = String(
                                dm.arenas.interner.resolve_ref(epairs[epi][0])
                            )
                            src_ext_items.append((enm^, epairs[epi][1]))
    for i in range(len(src_ext_items)):
        _add_decl_item(
            out,
            seen,
            src_ext_items[i][0],
            src_ext_items[i][1],
            dm,
            prefix,
            True,
            2,
            allow_priv,
        )

    _sort_completion_items(out)
    return out^


@inline(.never)
def _infer_expected_type_for_inferred_dot(
    mut db: WorkspaceDb,
    fid: FileId,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    spatial: SpatialSpanIndex,
    stack: List[UInt32],
    dot_eid: ExprId,
) -> TypeId:
    """Resolve contextual expected `TypeId` for `.<cursor>` (`inferred_attr_ref`).
    """
    ref dm = db._dm
    # 1. Direct `FileTypedInfo.expr_cvalues` (recorded by sema M11 partial dot recovery!)
    if case .some(cv) = typed_info.expr_cvalues.find(p3_expr_key(fid, dot_eid)):
        if cv.type_id.is_valid() and not dm.arenas.types.is_error_type(
            cv.type_id
        ):
            return cv.type_id

    # 2. Fallback: walk enclosing statement / var_decl type annotation
    for i in range(len(stack)):
        var e = spatial.entries[Int(stack[i])]
        if e.kind == SpatialNodeKind.stmt:
            var sid = StmtId(e.payload_a)
            if Int(sid.raw) < len(dm.files.asts[Int(ast_idx)].stmts):
                var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
                match sk:
                    case .var_decl(_, _, ty_e, _, _):
                        if ty_e.is_valid():
                            if case .some(
                                td
                            ) = typed_info.lookup_type_expr_decl(fid, ty_e):
                                var u = unwrap_import_decl_fast(dm, td)
                                if u.is_valid():
                                    return dm.arenas.types.intern(
                                        TypeKind.struct_type(u, SliceSpan.EMPTY)
                                    )
                    case _:
                        pass
            break
    return TypeId.INVALID


@inline(.never)
def _complete_inferred_dot(
    mut db: WorkspaceDb,
    fid: FileId,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    spatial: SpatialSpanIndex,
    stack: List[UInt32],
    dot_eid: ExprId,
    prefix: String,
    cancel: CancelToken,
) -> List[LspCompletionItem]:
    """Mode 2: `.<cursor>` enum/union cases & static aliases from expected `TypeId`.
    """
    var out = List[LspCompletionItem]()
    var seen = Set[String]()
    if cancel.is_cancelled():
        return out^
    ref dm = db._dm
    var expected_tid = _infer_expected_type_for_inferred_dot(
        db, fid, ast_idx, typed_info, spatial, stack, dot_eid
    )
    if not expected_tid.is_valid():
        return out^
    var unwrapped = unwrap_type_to_container_decl(expected_tid, dm)
    var container_d = unwrapped[0]
    if not container_d.is_valid() or not dm.arenas.decls.is_valid_id(
        container_d
    ):
        return out^
    ensure_mojoc_body_ready(container_d, dm)
    var allow_priv = _can_see_private_members(dm, fid, container_d)

    if dm.arenas.decls.has_signature(container_d):
        var mscope = dm.arenas.decls.get_signature(container_d).members_scope
        if mscope.is_valid():
            var pairs = dm.arenas.scopes.binding_names_and_decls(mscope)
            for i in range(len(pairs)):
                var md = unwrap_import_decl_fast(dm, pairs[i][1])
                if not dm.arenas.decls.is_valid_id(md):
                    continue
                var me = dm.arenas.decls.get_entry(md).copy()
                var include_it = (
                    me.kind == DeclKind.enum_case_decl
                    or me.kind == DeclKind.alias_decl
                )
                if (
                    me.kind == DeclKind.fn_decl
                    and dm.arenas.decls.has_signature(md)
                ):
                    var st = dm.arenas.types.resolve_canonical(
                        dm.arenas.decls.get_signature(md).type_id
                    )
                    if st.is_valid() and Int(st.local_index()) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, _, _, midx) = dm.arenas.types.get(
                            st
                        ).kind:
                            if Int(midx) < len(
                                dm.arenas.types._fn_metadata_pool
                            ):
                                if dm.arenas.types._fn_metadata_pool[
                                    Int(midx)
                                ].is_static:
                                    include_it = True
                if include_it:
                    var nm = String(dm.arenas.interner.resolve_ref(pairs[i][0]))
                    var prio: UInt8 = 0 if (
                        me.kind == DeclKind.enum_case_decl
                    ) else 1
                    _add_decl_item(
                        out, seen, nm, md, dm, prefix, True, prio, allow_priv
                    )
    _sort_completion_items(out)
    return out^


def _add_module_item(
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
    label: String,
    detail: String,
    prefix: String,
):
    if (
        label.byte_length() == 0
        or label.startswith("__")
        or label in seen
        or not _matches_prefix(label, prefix)
    ):
        return
    seen.add(label.copy())
    out.append(
        LspCompletionItem(
            label=label.copy(),
            kind=LspCompletionKind.module,
            detail=detail.copy(),
            insert_text=label.copy(),
            docstring=None,
            sort_priority=0,
        )
    )


def _strip_mojo_suffix(name: String) -> String:
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 4])
    return String("")


def _complete_dir_modules(
    db: WorkspaceDb,
    dir_path: String,
    prefix: String,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    if dir_path.byte_length() == 0:
        return
    if db.vfs.stat_kind(dir_path) != FsEntryKind.dir:
        return
    try:
        var entries = db.vfs.list_dir(dir_path)
        for i in range(len(entries)):
            var name = entries[i]
            if name == "__init__.mojo" or name == "__init__.🔥":
                continue
            var full = join(dir_path, name)
            var sk = db.vfs.stat_kind(full)
            if sk == FsEntryKind.dir:
                _add_module_item(out, seen, name, String("package"), prefix)
            elif sk == FsEntryKind.file:
                var stem = _strip_mojo_suffix(name)
                if stem.byte_length() > 0:
                    _add_module_item(out, seen, stem, String("module"), prefix)
    except:
        pass


@inline(.never)
def _complete_import_line(
    mut db: WorkspaceDb,
    canon_path: String,
    line_prefix: String,
    cancel: CancelToken,
) -> List[LspCompletionItem]:
    """Mode 3: `import` / `from <pkg> import <sym>` completion over VFS,
    `PackageGraphArena`, and `WorkspaceBase`/`.mojoc` packages."""
    var out = List[LspCompletionItem]()
    var seen = Set[String]()
    if cancel.is_cancelled():
        return out^
    ref dm = db._dm

    var is_from_symbol_pos = False
    var mod_path_str = String("")
    var sym_prefix = String("")

    if case .some(imp_kw_idx) = line_prefix.find(" import "):
        if line_prefix.startswith("from "):
            is_from_symbol_pos = True
            var raw_mod = String(line_prefix[byte=5:imp_kw_idx])
            # Trim spaces around module path
            var bs = raw_mod.as_bytes()
            var a = 0
            var b = len(bs)
            while a < b and (bs[a] == UInt8(0x20) or bs[a] == UInt8(0x09)):
                a += 1
            while b > a and (
                bs[b - 1] == UInt8(0x20) or bs[b - 1] == UInt8(0x09)
            ):
                b -= 1
            mod_path_str = String(raw_mod[byte=a:b])
            var after_imp = String(line_prefix[byte = imp_kw_idx + 8 :])
            # Extract trailing partial identifier after last `,` or `(` or whitespace
            var ab = after_imp.as_bytes()
            var pstart = len(ab)
            while pstart > 0:
                var c = ab[pstart - 1]
                var is_id = (
                    (c >= UInt8(0x41) and c <= UInt8(0x5A))
                    or (c >= UInt8(0x61) and c <= UInt8(0x7A))
                    or (c >= UInt8(0x30) and c <= UInt8(0x39))
                    or c == UInt8(0x5F)
                )
                if not is_id:
                    break
                pstart -= 1
            sym_prefix = String(after_imp[byte=pstart:])

    if is_from_symbol_pos and mod_path_str.byte_length() > 0:
        # 1. Check loaded source modules in `PackageGraphArena`
        var matched_mod = ModuleId.INVALID
        for kv in dm.pg.module_mounts.items():
            if kv.value == mod_path_str:
                matched_mod = kv.key
                break
        if matched_mod.is_valid():
            var h = dm.pg.get_handle(matched_mod)
            var scope_to_scan = h.init_scope
            if not scope_to_scan.is_valid():
                if case .some(init_d) = dm.pg.init_decl_of_package.find(
                    matched_mod
                ):
                    if dm.arenas.decls.has_signature(init_d):
                        scope_to_scan = dm.arenas.decls.get_signature(
                            init_d
                        ).members_scope
            if scope_to_scan.is_valid():
                var pairs = dm.arenas.scopes.binding_names_and_decls(
                    scope_to_scan
                )
                for i in range(len(pairs)):
                    var nm = String(dm.arenas.interner.resolve_ref(pairs[i][0]))
                    _add_decl_item(
                        out,
                        seen,
                        nm,
                        pairs[i][1],
                        dm,
                        sym_prefix,
                        False,
                        0,
                        False,
                    )
            if case .some(rpath) = dm.pg.raw_path_by_module.find(matched_mod):
                if db.vfs.stat_kind(rpath) == FsEntryKind.dir:
                    _complete_dir_modules(db, rpath, sym_prefix, out, seen)

        # 2. Check `.mojoc` mounted packages (e.g. `from std.collections import ...`)
        var seg_parts = mod_path_str.split(".")
        if len(seg_parts) > 0:
            var root_pkg = String(seg_parts[0])
            var sub_segs = List[String]()
            for si in range(1, len(seg_parts)):
                sub_segs.append(String(seg_parts[si]))
            try:
                if case .some(mdecl) = dm.mojoc.lookup_user_symbol_path(
                    root_pkg, sub_segs, dm.arenas
                ):
                    ensure_mojoc_body_ready(mdecl, dm)
                    if dm.arenas.decls.has_signature(mdecl):
                        var msc = dm.arenas.decls.get_signature(
                            mdecl
                        ).members_scope
                        if msc.is_valid():
                            var pairs = (
                                dm.arenas.scopes.binding_names_and_decls(msc)
                            )
                            for i in range(len(pairs)):
                                var nm = String(
                                    dm.arenas.interner.resolve_ref(pairs[i][0])
                                )
                                _add_decl_item(
                                    out,
                                    seen,
                                    nm,
                                    pairs[i][1],
                                    dm,
                                    sym_prefix,
                                    False,
                                    0,
                                    False,
                                )
            except:
                pass

        # 3. Also check VFS directories for subpackages/modules under `mod_path_str`
        var rel_sub = mod_path_str.replace(".", "/")
        var search_roots = List[String]()
        var cur_dir = dirname(canon_path)
        if cur_dir.byte_length() > 0:
            search_roots.append(cur_dir^)
        for ri in range(len(db.config.include_roots)):
            search_roots.append(db.config.include_roots[ri].copy())
        for ri in range(len(search_roots)):
            _complete_dir_modules(
                db, join(search_roots[ri], rel_sub), sym_prefix, out, seen
            )

        _sort_completion_items(out)
        return out^

    # Module/package path position (`import <pkg>` or `from <pkg.sub>`)
    var raw_tail = line_prefix.copy()
    if raw_tail.startswith("from "):
        var sliced = String(raw_tail[byte=5:])
        raw_tail = sliced^
    elif raw_tail.startswith("import "):
        var sliced = String(raw_tail[byte=7:])
        raw_tail = sliced^
    var tb = raw_tail.as_bytes()
    var ts = 0
    while ts < len(tb) and (tb[ts] == UInt8(0x20) or tb[ts] == UInt8(0x09)):
        ts += 1
    var path_so_far = String(raw_tail[byte=ts:])

    var parent_rel = String("")
    var seg_prefix = path_so_far.copy()
    if case .some(dot_idx) = path_so_far.rfind("."):
        parent_rel = String(path_so_far[byte=0:dot_idx])
        seg_prefix = String(path_so_far[byte = dot_idx + 1 :])

    var search_roots = List[String]()
    var cur_dir = dirname(canon_path)
    if cur_dir.byte_length() > 0:
        search_roots.append(cur_dir^)
    for ri in range(len(db.config.include_roots)):
        search_roots.append(db.config.include_roots[ri].copy())

    for ri in range(len(search_roots)):
        var target_dir = (
            join(
                search_roots[ri], parent_rel.replace(".", "/")
            ) if parent_rel.byte_length()
            > 0 else search_roots[ri].copy()
        )
        _complete_dir_modules(db, target_dir, seg_prefix, out, seen)

    # Include mounted `.mojoc` root packages & subpackages
    if parent_rel.byte_length() == 0:
        for kv in dm.mojoc.package_by_root_sym.items():
            var pnm = String(dm.arenas.interner.resolve_ref(kv.key))
            _add_module_item(
                out, seen, pnm, String("package (.mojoc)"), seg_prefix
            )
    else:
        var segs = parent_rel.split(".")
        var root_pkg = String(segs[0])
        var sub_segs = List[String]()
        for si in range(1, len(segs)):
            sub_segs.append(String(segs[si]))
        try:
            if case .some(mdecl) = dm.mojoc.lookup_user_symbol_path(
                root_pkg, sub_segs, dm.arenas
            ):
                ensure_mojoc_body_ready(mdecl, dm)
                if dm.arenas.decls.has_signature(mdecl):
                    var msc = dm.arenas.decls.get_signature(mdecl).members_scope
                    if msc.is_valid():
                        var pairs = dm.arenas.scopes.binding_names_and_decls(
                            msc
                        )
                        for i in range(len(pairs)):
                            var md = unwrap_import_decl_fast(dm, pairs[i][1])
                            if dm.arenas.decls.is_valid_id(md):
                                var mk = dm.arenas.decls.get_entry(md).kind
                                if (
                                    mk == DeclKind.package_decl
                                    or mk == DeclKind.module_decl
                                    or mk == DeclKind.file_module_decl
                                ):
                                    var nm = String(
                                        dm.arenas.interner.resolve_ref(
                                            pairs[i][0]
                                        )
                                    )
                                    _add_module_item(
                                        out,
                                        seen,
                                        nm,
                                        String("module (.mojoc)"),
                                        seg_prefix,
                                    )
        except:
            pass

    _sort_completion_items(out)
    return out^


@inline(.never)
def _collect_call_kwarg_completions(
    mut db: WorkspaceDb,
    fid: FileId,
    src: String,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    call_eid: ExprId,
    cd: CallDelimMeta,
    scope: ScopeId,
    byte_offset: UInt32,
    prefix: String,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    """Mode 4: emit unused `pos_or_kw` / `kw_only` callee parameter names as `name=`.
    """
    var is_sub = False
    var args_sp = SliceSpan.EMPTY
    if Int(call_eid.raw) < len(db._dm.files.asts[Int(ast_idx)].exprs):
        match db._dm.files.asts[Int(ast_idx)].expr_kind(call_eid):
            case .call(_, asp):
                args_sp = asp
            case .subscript(_, asp):
                args_sp = asp
                is_sub = True
            case _:
                return

    var arg_info = analyze_active_call_arg(
        src,
        db._dm.files.asts[Int(ast_idx)],
        call_eid,
        cd,
        byte_offset,
        db._dm.arenas.interner,
    )
    var comma_count = arg_info[0]
    var used_kw = Set[UInt32]()
    var kw_before_cursor = 0
    var av = db._dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
    for ai in range(len(av)):
        var a = av[ai]
        if a.keyword_sym != 0:
            if not a.span.file.is_valid() or a.span.start_byte < byte_offset:
                used_kw.add(a.keyword_sym)
                if a.span.file.is_valid() and a.span.end_byte <= byte_offset:
                    kw_before_cursor += 1
    var pos_count = (
        comma_count - kw_before_cursor if comma_count > kw_before_cursor else 0
    )

    var ov_res = resolve_callee_overloads(
        db, fid, ast_idx, typed_info, call_eid, scope
    )
    ref dm = db._dm
    ref overloads = ov_res[0]
    var is_bound_method = ov_res[1]

    for oi in range(len(overloads)):
        var fn_d = overloads[oi]
        ensure_mojoc_sig_ready(fn_d, dm)
        if not dm.arenas.decls.has_signature(fn_d):
            continue
        var sig_tid = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fn_d).type_id
        )
        if not sig_tid.is_valid() or Int(sig_tid.local_index()) >= Int(
            dm.arenas.types.count()
        ):
            continue
        var tk = dm.arenas.types.get(sig_tid).kind
        if case .generator_type(_, inner_t, _) = tk:
            var ic = dm.arenas.types.resolve_canonical(inner_t)
            if ic.is_valid() and Int(ic.local_index()) < Int(
                dm.arenas.types.count()
            ):
                tk = dm.arenas.types.get(ic).kind
        if case .fn_type(pspan, aspan, _, _) = tk:
            var target_span = pspan if is_sub else aspan
            var pv = dm.arenas.types.fn_param_slice_view(target_span)
            var visible_pos_idx = 0
            for pi in range(len(pv)):
                var spec = pv[pi]
                if (
                    not is_sub
                    and is_bound_method
                    and pi == 0
                    and spec.name_sym == StringInterner.SYM_SELF
                ):
                    continue
                if (
                    spec.passing != PassingKind.pos_or_kw
                    and spec.passing != PassingKind.kw_only
                    and spec.passing != PassingKind.infer_only
                ):
                    continue
                if spec.name_sym == 0 or spec.name_sym in used_kw:
                    visible_pos_idx += 1
                    continue
                if (
                    spec.passing == PassingKind.pos_or_kw
                    and visible_pos_idx < pos_count
                ):
                    visible_pos_idx += 1
                    continue
                visible_pos_idx += 1
                var pname = String(
                    dm.arenas.interner.resolve_ref(spec.name_sym)
                )
                if pname.byte_length() == 0 or not _matches_prefix(
                    pname, prefix
                ):
                    continue
                var lbl = String(pname, "=")
                if lbl in seen:
                    continue
                seen.add(lbl.copy())
                var detail = format_type(spec.type_id, dm, 0)
                out.append(
                    LspCompletionItem(
                        label=lbl.copy(),
                        kind=LspCompletionKind.parameter,
                        detail=detail^,
                        insert_text=lbl^,
                        docstring=None,
                        sort_priority=0,
                    )
                )


@inline(.never)
def _collect_lexical_completions(
    mut db: WorkspaceDb,
    canon_path: String,
    start_scope: ScopeId,
    prefix: String,
    priority_base: UInt8,
    cancel: CancelToken,
    mut out: List[LspCompletionItem],
    mut seen: Set[String],
):
    """Mode 5: walk `ScopeArena` from `start_scope` -> parent scopes -> module
    scope -> `prelude_scope`, deduplicating shadowed names (innermost wins)."""
    ref dm = db._dm
    var visited_scopes = Set[ScopeId]()

    var cur = start_scope
    if not cur.is_valid():
        if case .some(fdecl) = db._file_decls.find(canon_path):
            if dm.arenas.decls.has_signature(fdecl):
                cur = dm.arenas.decls.get_signature(fdecl).members_scope

    var prio = priority_base
    var steps = 0
    while cur.is_valid() and dm.arenas.scopes.is_valid_id(cur) and steps < 64:
        if cancel.is_cancelled():
            return
        if cur in visited_scopes:
            break
        visited_scopes.add(cur)
        var pairs = dm.arenas.scopes.binding_names_and_decls(cur)
        for i in range(len(pairs)):
            var nm = String(dm.arenas.interner.resolve_ref(pairs[i][0]))
            _add_decl_item(
                out, seen, nm, pairs[i][1], dm, prefix, False, prio, True
            )
        if dm.arenas.scopes.kind_of(cur) == ScopeKind.fn_scope:
            var owner_fn = dm.arenas.scopes.owner_decl_of(cur)
            if owner_fn.is_valid():
                var arg_items = List[Tuple[String, DeclId]]()
                for kv in dm.fn_arg_decls.items():
                    if kv.key[0] == owner_fn and kv.key[1] != 0:
                        var anm = String(
                            dm.arenas.interner.resolve_ref(kv.key[1])
                        )
                        arg_items.append((anm^, kv.value))
                for ai in range(len(arg_items)):
                    _add_decl_item(
                        out,
                        seen,
                        arg_items[ai][0],
                        arg_items[ai][1],
                        dm,
                        prefix,
                        False,
                        prio,
                        True,
                    )
                if dm.arenas.decls.has_signature(owner_fn):
                    var pdecls = List[DeclId]()
                    var pv = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(owner_fn).param_decls
                    )
                    for pi in range(len(pv)):
                        pdecls.append(pv[pi])
                    for pi in range(len(pdecls)):
                        var pd = pdecls[pi]
                        if dm.arenas.decls.is_valid_id(pd):
                            var psym = dm.arenas.decls.get_entry(pd).name_sym
                            if psym != 0:
                                var pnm = String(
                                    dm.arenas.interner.resolve_ref(psym)
                                )
                                _add_decl_item(
                                    out,
                                    seen,
                                    pnm,
                                    pd,
                                    dm,
                                    prefix,
                                    False,
                                    prio,
                                    True,
                                )
        cur = dm.arenas.scopes.lexical_parent_of(cur)
        if prio < 200:
            prio += 1
        steps += 1

    # Ensure file module scope is visited if `start_scope` was detached
    if case .some(fdecl) = db._file_decls.find(canon_path):
        if dm.arenas.decls.has_signature(fdecl):
            var msc = dm.arenas.decls.get_signature(fdecl).members_scope
            if msc.is_valid() and msc not in visited_scopes:
                visited_scopes.add(msc)
                var pairs = dm.arenas.scopes.binding_names_and_decls(msc)
                for i in range(len(pairs)):
                    var nm = String(dm.arenas.interner.resolve_ref(pairs[i][0]))
                    _add_decl_item(
                        out,
                        seen,
                        nm,
                        pairs[i][1],
                        dm,
                        prefix,
                        False,
                        prio,
                        True,
                    )

    # Walk `prelude_scope` last (lowest priority, shadowed names already in `seen`)
    var pscope = dm._prelude_scope
    if not pscope.is_valid():
        pscope = db.base.get().prelude_scope
    if pscope.is_valid() and pscope not in visited_scopes:
        var ppairs = dm.arenas.scopes.binding_names_and_decls(pscope)
        for i in range(len(ppairs)):
            if cancel.is_cancelled():
                return
            var nm = String(dm.arenas.interner.resolve_ref(ppairs[i][0]))
            _add_decl_item(
                out, seen, nm, ppairs[i][1], dm, prefix, False, 250, False
            )


def _extract_ident_prefix_at(src: String, byte_offset: UInt32) -> String:
    var bytes = src.as_bytes()
    var end = min(Int(byte_offset), len(bytes))
    var start = end
    while start > 0:
        var c = bytes[start - 1]
        var is_id = (
            (c >= UInt8(0x41) and c <= UInt8(0x5A))
            or (c >= UInt8(0x61) and c <= UInt8(0x7A))
            or (c >= UInt8(0x30) and c <= UInt8(0x39))
            or c == UInt8(0x5F)
        )
        if not is_id:
            break
        start -= 1
    if end <= start:
        return String("")
    return String(src[byte=start:end])


def _extract_current_line_prefix(src: String, byte_offset: UInt32) -> String:
    var bytes = src.as_bytes()
    var end = min(Int(byte_offset), len(bytes))
    var start = end
    while start > 0 and bytes[start - 1] != UInt8(0x0A):
        start -= 1
    while start < end and (
        bytes[start] == UInt8(0x20) or bytes[start] == UInt8(0x09)
    ):
        start += 1
    if end <= start:
        return String("")
    return String(src[byte=start:end])


@inline(.never)
def compute_completions(
    mut db: WorkspaceDb,
    canon_path: String,
    fid: FileId,
    src: String,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    spatial: SpatialSpanIndex,
    byte_offset: UInt32,
    cancel: CancelToken,
) -> List[LspCompletionItem]:
    """5-way completion dispatch via `SpatialSpanIndex.stack_at(byte_offset)`.
    """
    if cancel.is_cancelled():
        return List[LspCompletionItem]()
    var cur_line_prefix = _extract_current_line_prefix(src, byte_offset)
    if cur_line_prefix.startswith("from ") or cur_line_prefix.startswith(
        "import "
    ):
        return _complete_import_line(db, canon_path, cur_line_prefix, cancel)

    var stack = spatial.stack_at(byte_offset)
    var ident_prefix = _extract_ident_prefix_at(src, byte_offset)

    # Check Mode 3 (`import_stmt`) for multi-line parenthesized imports
    for i in range(len(stack)):
        var e = spatial.entries[Int(stack[i])]
        if e.kind == SpatialNodeKind.stmt:
            var sid = StmtId(e.payload_a)
            if Int(sid.raw) < len(db._dm.files.asts[Int(ast_idx)].stmts):
                var snode = db._dm.files.asts[Int(ast_idx)].get_stmt(sid)
                if case .import_stmt(_, _, _) = snode.kind:
                    var s_start = Int(snode.span.start_byte)
                    var s_end = min(Int(byte_offset), src.byte_length())
                    if s_end < s_start:
                        s_end = s_start
                    var imp_pfx = String(src[byte=s_start:s_end])
                    return _complete_import_line(
                        db, canon_path, imp_pfx, cancel
                    )

    # Check Mode 1 (`attr_ref`: `foo.<cursor>`) and Mode 2 (`inferred_attr_ref`: `.<cursor>`)
    for i in range(len(stack)):
        var e = spatial.entries[Int(stack[i])]
        if (
            e.kind == SpatialNodeKind.attr_member
            or e.kind == SpatialNodeKind.expr
        ):
            var eid = ExprId(e.payload_a)
            if Int(eid.raw) < len(db._dm.files.asts[Int(ast_idx)].exprs):
                var ekind = db._dm.files.asts[Int(ast_idx)].expr_kind(eid)
                var am = db._dm.files.asts[Int(ast_idx)].get_attr_span_meta(eid)
                match ekind:
                    case .attr_ref(base_e, _, _):
                        if not am.is_valid() or byte_offset > am.dot_byte:
                            var btid = TypeId.INVALID
                            if case .some(bcv) = typed_info.expr_cvalues.find(
                                p3_expr_key(fid, base_e)
                            ):
                                btid = bcv.type_id
                            elif case .some(
                                bd
                            ) = typed_info.expr_ref_decls.find(
                                p3_expr_key(fid, base_e)
                            ):
                                var u = unwrap_import_decl_fast(db._dm, bd)
                                if db._dm.arenas.decls.has_signature(u):
                                    btid = db._dm.arenas.decls.get_signature(
                                        u
                                    ).type_id
                            if btid.is_valid():
                                return _complete_attr_members(
                                    db, fid, btid, ident_prefix, cancel
                                )
                    case .inferred_attr_ref(_, _):
                        if not am.is_valid() or byte_offset > am.dot_byte:
                            return _complete_inferred_dot(
                                db,
                                fid,
                                ast_idx,
                                typed_info,
                                spatial,
                                stack,
                                eid,
                                ident_prefix,
                                cancel,
                            )
                    case _:
                        pass
            if e.kind == SpatialNodeKind.attr_member:
                break

    # Determine enclosing lexical scope from spatial stack / `stmt_scopes`
    var lex_scope = ScopeId.INVALID
    for i in range(len(stack)):
        var e = spatial.entries[Int(stack[i])]
        if e.scope.is_valid():
            lex_scope = e.scope
            break
        if e.kind == SpatialNodeKind.stmt:
            if case .some(sc) = typed_info.lookup_stmt_scope(
                fid, StmtId(e.payload_a)
            ):
                if sc.is_valid():
                    lex_scope = sc
                    break

    var out = List[LspCompletionItem]()
    var seen = Set[String]()

    # Mode 4: inside `call`/`subscript` arg position -> unused `kwarg=` items first
    var call_ctx = find_enclosing_call_delim(
        db._dm.files.asts[Int(ast_idx)], spatial, src, byte_offset
    )
    if call_ctx[0].is_valid():
        var call_scope = call_ctx[2] if call_ctx[2].is_valid() else lex_scope
        _collect_call_kwarg_completions(
            db,
            fid,
            src,
            ast_idx,
            typed_info,
            call_ctx[0],
            call_ctx[1],
            call_scope,
            byte_offset,
            ident_prefix,
            out,
            seen,
        )

    # Mode 5: default lexical scope walk -> module scope -> `prelude_scope`
    var lex_prio: UInt8 = 10 if len(out) > 0 else 1
    _collect_lexical_completions(
        db, canon_path, lex_scope, ident_prefix, lex_prio, cancel, out, seen
    )
    _sort_completion_items(out)
    return out^
