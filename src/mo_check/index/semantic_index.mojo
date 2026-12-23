"""Per-file `FileSemanticIndex` mapping declarations & canonical keys to `RefOccurrence` lists."""

from std.collections import Dict, List, Optional, Set
from mo_check.ir.arenas import IrArenas
from mo_check.ir.decls import DeclKind, DeclOriginSource
from mo_check.ir.ids import DeclId, ExprId, FileId, FileSpan, SliceSpan, StmtId
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.module_loader import PackageGraphArena
from mo_check.sema.infer_core import (
    FileTypedInfo,
    p3_expr_key,
    p3_import_item_key,
    p3_stmt_key,
)
from mo_check.sema.param_inf import unwrap_import_decl_fast
from mo_check.syntax.ast import AstBinaryOp, FileAstArena


@fieldwise_init
struct RefOccurrence(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Single source occurrence of a symbol (definition, read reference, or write target).
    """

    var span: FileSpan
    var is_def: Bool
    var is_write: Bool


def _decl_kind_code(k: DeclKind) -> StaticString:
    match k:
        case .package_decl:
            return "pkg"
        case .module_decl:
            return "mod"
        case .file_module_decl:
            return "file"
        case .struct_decl:
            return "struct"
        case .enum_decl:
            return "enum"
        case .union_decl:
            return "union"
        case .trait_decl:
            return "trait"
        case .extension_decl:
            return "ext"
        case .fn_decl:
            return "fn"
        case .alias_decl:
            return "alias"
        case .var_decl:
            return "var"
        case .field_decl:
            return "field"
        case .enum_case_decl:
            return "case"
        case .param_decl:
            return "param"
        case .import_decl:
            return "import"
        case .conformance_decl:
            return "conf"
        case .witness_decl:
            return "wit"


@inline(.never)
def canonical_decl_key_str(
    decl_id: DeclId,
    arenas: IrArenas,
    pg: PackageGraphArena,
    file_path_for_id: Dict[FileId, String],
) -> String:
    """Compute a revision-stable canonical identity key string for `decl_id`
    that matches reliably across incremental signature re-indexing and `.mojoc` archives.
    """
    if not decl_id.is_valid() or not arenas.decls.is_valid_id(decl_id):
        return String("")
    var entry = arenas.decls.get_entry(decl_id).copy()
    var origin_tag = String(
        "mojoc"
    ) if entry.source_kind == DeclOriginSource.mojoc_bytecode else String("src")
    var mount = pg.module_mounts.find(entry.owner_module).or_else(String(""))
    var fpath = String("")
    if entry.span.file.is_valid():
        fpath = file_path_for_id.find(entry.span.file).or_else(String(""))
    var chain = List[String]()
    var cur = decl_id
    var steps = 0
    while cur.is_valid() and arenas.decls.is_valid_id(cur) and steps < 16:
        var ce = arenas.decls.get_entry(cur).copy()
        var nm = String(
            arenas.interner.resolve_ref(ce.name_sym)
        ) if ce.name_sym != 0 else String("<anon>")
        chain.append(nm^)
        if (
            ce.kind == DeclKind.file_module_decl
            or ce.kind == DeclKind.package_decl
        ):
            break
        cur = ce.parent_decl
        steps += 1
    var qual = String("")
    for i in range(len(chain) - 1, -1, -1):
        if qual.byte_length() > 0:
            qual += "."
        qual += chain[i]
    var out = String(
        origin_tag,
        ":",
        mount,
        ":",
        fpath,
        ":",
        qual,
        ":",
        _decl_kind_code(entry.kind),
    )
    # Disambiguate local variables/params by definition byte offset within their file
    if (
        entry.kind == DeclKind.var_decl or entry.kind == DeclKind.param_decl
    ) and entry.span.file.is_valid():
        out.write("@", entry.span.start_byte)
    return out^


def canonical_decl_key_for_dm(decl_id: DeclId, dm: DeclMaterializer) -> String:
    """Convenience wrapper building `canonical_decl_key_str` directly from `DeclMaterializer`.
    """
    var eff = unwrap_import_decl_fast(dm, decl_id)
    if not eff.is_valid() or not dm.arenas.decls.is_valid_id(eff):
        return String("")
    var entry = dm.arenas.decls.get_entry(eff).copy()
    var fpath_map = Dict[FileId, String]()
    if entry.span.file.is_valid() and dm.files.has_file(entry.span.file):
        fpath_map[entry.span.file] = dm.files.entries[
            Int(entry.span.file.raw)
        ].canonical_path.copy()
    return canonical_decl_key_str(eff, dm.arenas, dm.pg, fpath_map)


def _collect_write_expr_ids(ast: FileAstArena) -> Set[UInt32]:
    """Collect `ExprId.raw` values appearing on the LHS of assignment/augmented-assignment ops.
    """
    var writes = Set[UInt32]()
    for i in range(len(ast.exprs)):
        if case .binary_op(bop, lhs, _) = ast.exprs.get(UInt32(i)).kind:
            var is_assign = False
            match bop:
                case (
                    .assign
                    | .aug_add
                    | .aug_sub
                    | .aug_mul
                    | .aug_matmul
                    | .aug_true_div
                    | .aug_floor_div
                    | .aug_mod
                    | .aug_pow
                    | .aug_bit_or
                    | .aug_bit_xor
                    | .aug_bit_and
                    | .aug_lshift
                    | .aug_rshift
                ):
                    is_assign = True
                case _:
                    pass
            if is_assign and lhs.is_valid():
                var lu = ast.unwrap_parens(lhs)
                if lu.is_valid():
                    writes.add(lu.raw)
    return writes^


def _occ_less(a: RefOccurrence, b: RefOccurrence) -> Bool:
    if a.span.start_byte != b.span.start_byte:
        return a.span.start_byte < b.span.start_byte
    if a.span.end_byte != b.span.end_byte:
        return a.span.end_byte < b.span.end_byte
    if a.is_def != b.is_def:
        return a.is_def
    return a.is_write and not b.is_write


def _dedup_and_sort_occs(mut occs: List[RefOccurrence]):
    var n = len(occs)
    if n <= 1:
        return
    # Deterministic insertion/merge sort for per-decl occurrences in a single file
    for i in range(1, n):
        var key = occs[i]
        var j = i - 1
        while j >= 0 and _occ_less(key, occs[j]):
            occs[j + 1] = occs[j]
            j -= 1
        occs[j + 1] = key
    var merged = List[RefOccurrence](capacity=n)
    for i in range(n):
        var cur = occs[i]
        if len(merged) > 0:
            var prev = merged[len(merged) - 1]
            if (
                prev.span.file == cur.span.file
                and prev.span.start_byte == cur.span.start_byte
                and prev.span.end_byte == cur.span.end_byte
            ):
                merged[len(merged) - 1] = RefOccurrence(
                    span=prev.span,
                    is_def=prev.is_def or cur.is_def,
                    is_write=prev.is_write or cur.is_write,
                )
                continue
        merged.append(cur)
    occs = merged^


struct FileSemanticIndex(Copyable, Movable):
    """Per-file reverse symbol-reference index retained on `FileCheckArtifact`.
    """

    var file_id: FileId
    var file_path: String
    var refs_by_decl: Dict[DeclId, List[RefOccurrence]]
    var refs_by_key: Dict[String, List[RefOccurrence]]
    var decl_to_key: Dict[DeclId, String]

    def __init__(
        out self,
        file_id: FileId = FileId.INVALID,
        file_path: String = String(""),
    ):
        self.file_id = file_id
        self.file_path = file_path.copy()
        self.refs_by_decl = Dict[DeclId, List[RefOccurrence]]()
        self.refs_by_key = Dict[String, List[RefOccurrence]]()
        self.decl_to_key = Dict[DeclId, String]()

    def __init__(out self, *, copy: Self):
        self.file_id = copy.file_id
        self.file_path = copy.file_path.copy()
        self.refs_by_decl = copy.refs_by_decl.copy()
        self.refs_by_key = copy.refs_by_key.copy()
        self.decl_to_key = copy.decl_to_key.copy()

    @inline(.never)
    def _record_occ(
        mut self,
        raw_decl: DeclId,
        span: FileSpan,
        is_def: Bool,
        is_write: Bool,
        dm: DeclMaterializer,
    ):
        if not raw_decl.is_valid() or not span.file.is_valid():
            return
        var decl = unwrap_import_decl_fast(dm, raw_decl)
        if not decl.is_valid() or not dm.arenas.decls.is_valid_id(decl):
            return
        var occ = RefOccurrence(span=span, is_def=is_def, is_write=is_write)
        ref dlist = self.refs_by_decl.setdefault(decl, List[RefOccurrence]())
        dlist.append(occ)
        var ckey: String
        if case .some(existing_k) = self.decl_to_key.find(decl):
            ckey = existing_k.copy()
        else:
            ckey = canonical_decl_key_for_dm(decl, dm)
            if ckey.byte_length() > 0:
                self.decl_to_key[decl] = ckey.copy()
        if ckey.byte_length() > 0:
            ref klist = self.refs_by_key.setdefault(ckey, List[RefOccurrence]())
            klist.append(occ)

    @inline(.never)
    def _finalize(mut self):
        for kv in self.refs_by_decl.items():
            var sorted = kv.value.copy()
            _dedup_and_sort_occs(sorted)
            self.refs_by_decl[kv.key] = sorted^
        for kv in self.refs_by_key.items():
            var sorted = kv.value.copy()
            _dedup_and_sort_occs(sorted)
            self.refs_by_key[kv.key] = sorted^

    def occurrences_for(
        self, decl_id: DeclId, canonical_key: String = String("")
    ) -> List[RefOccurrence]:
        """Look up sorted occurrences by exact `DeclId`, falling back to `canonical_key`
        across incremental revisions or `.mojoc` matches."""
        if decl_id.is_valid():
            if case .some(occs) = self.refs_by_decl.find(decl_id):
                return occs.copy()
        if canonical_key.byte_length() > 0:
            if case .some(occs) = self.refs_by_key.find(canonical_key):
                return occs.copy()
        return List[RefOccurrence]()

    @staticmethod
    @inline(.never)
    def build(
        file_id: FileId,
        file_path: String,
        ast: FileAstArena,
        typed_info: FileTypedInfo,
        dm: DeclMaterializer,
    ) -> FileSemanticIndex:
        """Populate `FileSemanticIndex` once per `FileCheckArtifact` from decl
        `name_span`s and all 6+ `FileTypedInfo` reference maps."""
        var idx = FileSemanticIndex(file_id=file_id, file_path=file_path)
        if not file_id.is_valid():
            return idx^
        var fprefix = UInt64(file_id.raw)
        var write_exprs = _collect_write_expr_ids(ast)

        # 1. Declaration definitions in this file (using exact `name_span` when available)
        for kv in dm.decl_ast_ref.items():
            if kv.value[0] != file_id:
                continue
            var d = kv.key
            var sid = kv.value[1]
            if not dm.arenas.decls.is_valid_id(d):
                continue
            var de = dm.arenas.decls.get_entry(d).copy()
            if (
                de.kind == DeclKind.import_decl
                or de.kind == DeclKind.file_module_decl
            ):
                continue
            var dspan = de.span
            if sid.is_valid() and Int(sid.raw) < len(ast.stmts):
                var ns = ast.stmt_name_span(sid)
                if ns.is_valid():
                    dspan = ns.to_file_span(file_id)
            idx._record_occ(d, dspan, is_def=True, is_write=True, dm=dm)

        # Also record fn argument / param / local binding defs
        for kv in dm.fn_arg_decls.items():
            var ad = kv.value
            if dm.arenas.decls.is_valid_id(ad):
                var ae = dm.arenas.decls.get_entry(ad).copy()
                if ae.span.file == file_id:
                    idx._record_occ(
                        ad, ae.span, is_def=True, is_write=True, dm=dm
                    )
        for kv in typed_info.fn_local_bindings.items():
            for bi in range(len(kv.value)):
                var lb = kv.value[bi].copy()
                if lb.span.file == file_id and lb.decl_id.is_valid():
                    idx._record_occ(
                        lb.decl_id, lb.span, is_def=True, is_write=True, dm=dm
                    )

        # 2. `expr_ref_decls`
        for kv in typed_info.expr_ref_decls.items():
            if (kv.key >> 32) != fprefix:
                continue
            var eid = ExprId(UInt32(kv.key & UInt64(0xFFFF_FFFF)))
            if Int(eid.raw) < len(ast.exprs):
                var sp = ast.expr_span(eid)
                idx._record_occ(
                    kv.value,
                    sp,
                    is_def=False,
                    is_write=(eid.raw in write_exprs),
                    dm=dm,
                )

        # 3. `type_expr_decls`
        for kv in typed_info.type_expr_decls.items():
            if (kv.key >> 32) != fprefix:
                continue
            var eid = ExprId(UInt32(kv.key & UInt64(0xFFFF_FFFF)))
            if Int(eid.raw) < len(ast.exprs):
                # Avoid duplicating the full `List[Int]` span when `List` itself is recorded
                if case .subscript(_, _) = ast.expr_kind(eid):
                    continue
                idx._record_occ(
                    kv.value,
                    ast.expr_span(eid),
                    is_def=False,
                    is_write=False,
                    dm=dm,
                )

        # 4. `attr_ref_decls` (prefer exact `member_span` over full `base.member` span)
        for kv in typed_info.attr_ref_decls.items():
            if (kv.key >> 32) != fprefix:
                continue
            var eid = ExprId(UInt32(kv.key & UInt64(0xFFFF_FFFF)))
            if Int(eid.raw) < len(ast.exprs):
                var ms = ast.attr_member_span(eid)
                var sp = ms.to_file_span(
                    file_id
                ) if ms.is_valid() else ast.expr_span(eid)
                idx._record_occ(
                    kv.value,
                    sp,
                    is_def=False,
                    is_write=(eid.raw in write_exprs),
                    dm=dm,
                )

        # 5. `kwarg_param_decls` (use exact `AstCallArg.keyword_span`)
        for ei in range(len(ast.exprs)):
            var ceid = ExprId(UInt32(ei))
            var args_sp: SliceSpan
            match ast.expr_kind(ceid):
                case .call(_, asp) | .subscript(_, asp):
                    args_sp = asp
                case _:
                    continue
            var av = ast.view_call_args(args_sp)
            for ai in range(len(av)):
                var arg = av[ai]
                if arg.keyword_sym == 0 or not arg.value.is_valid():
                    continue
                if case .some(pd) = typed_info.kwarg_param_decls.find(
                    p3_expr_key(file_id, arg.value)
                ):
                    var sp = arg.keyword_span.to_file_span(
                        file_id
                    ) if arg.keyword_span.is_valid() else arg.span
                    idx._record_occ(pd, sp, is_def=False, is_write=False, dm=dm)

        # 6. `import_item_targets` & `import_targets`
        var covered_import_stmts = Set[UInt32]()
        for si in range(len(ast.stmts)):
            var sid = StmtId(UInt32(si))
            if case .import_stmt(_, items_sp, _) = ast.get_stmt(sid).kind:
                var iv = ast.view_import_items(items_sp)
                for ii in range(len(iv)):
                    var item_idx = items_sp.start + UInt32(ii)
                    if case .some(tgt) = typed_info.import_item_targets.find(
                        p3_import_item_key(file_id, item_idx)
                    ):
                        covered_import_stmts.add(sid.raw)
                        var sp = (
                            iv[ii]
                            .name_span.to_file_span(file_id) if iv[ii]
                            .name_span.is_valid() else iv[ii]
                            .span
                        )
                        idx._record_occ(
                            tgt, sp, is_def=False, is_write=False, dm=dm
                        )
                if sid.raw not in covered_import_stmts:
                    if case .some(tgt) = typed_info.import_targets.find(
                        p3_stmt_key(file_id, sid)
                    ):
                        idx._record_occ(
                            tgt,
                            ast.stmt_span(sid),
                            is_def=False,
                            is_write=False,
                            dm=dm,
                        )

        # 7. `call_info.callee_decl` fallback (when callee wasn't recorded above)
        for kv in typed_info.call_info.items():
            if (kv.key >> 32) != fprefix:
                continue
            var cd = kv.value.callee_decl
            if not cd.is_valid():
                continue
            var eid = ExprId(UInt32(kv.key & UInt64(0xFFFF_FFFF)))
            if Int(eid.raw) >= len(ast.exprs):
                continue
            var callee_e: ExprId
            match ast.expr_kind(eid):
                case .call(ce, _) | .subscript(ce, _):
                    callee_e = ast.unwrap_parens(ce)
                case _:
                    continue
            if not callee_e.is_valid() or Int(callee_e.raw) >= len(ast.exprs):
                continue
            var ckey = p3_expr_key(file_id, callee_e)
            if (
                ckey in typed_info.expr_ref_decls
                or ckey in typed_info.attr_ref_decls
            ):
                continue
            var sp = ast.expr_span(callee_e)
            var ms = ast.attr_member_span(callee_e)
            if ms.is_valid():
                sp = ms.to_file_span(file_id)
            idx._record_occ(cd, sp, is_def=False, is_write=False, dm=dm)

        idx._finalize()
        return idx^
