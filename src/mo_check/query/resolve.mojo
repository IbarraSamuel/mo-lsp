"""Cursor-to-symbol, AST-context, overload-set, and UTF-16 location resolution helpers."""

from std.collections import List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.index.spatial import SpatialNodeKind, SpatialSpanIndex
from mo_check.ir.decls import DeclKind, DeclOriginSource, DeclResolvedness
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    ScopeId,
    SliceSpan,
    StmtId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.line_index import FileLineIndex, LspPosition, LspRange
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import (
    FileTypedInfo,
    p3_expr_key,
    p3_import_item_key,
    p3_stmt_key,
)
from mo_check.sema.param_inf import unwrap_import_decl_fast
from mo_check.syntax.ast import (
    AstCallArg,
    CallDelimMeta,
    FileAstArena,
    LocalSpan,
)
from mo_check.workspace.db import WorkspaceDb
from .types import LspLocation


@fieldwise_init
struct CursorTarget(Copyable, Movable):
    """Resolved semantic & syntactic target at a cursor byte offset."""

    var decl_id: DeclId
    var expr_id: ExprId
    var stmt_id: StmtId
    var span: LocalSpan
    var scope: ScopeId


def ensure_mojoc_sig_ready(decl_id: DeclId, mut dm: DeclMaterializer):
    if not decl_id.is_valid() or not dm.arenas.decls.is_valid_id(decl_id):
        return
    var e = dm.arenas.decls.get_entry(decl_id).copy()
    if (
        e.source_kind == DeclOriginSource.mojoc_bytecode
        and not e.resolvedness.at_least(DeclResolvedness.signature)
    ):
        try:
            dm.mojoc.resolve_mojoc_signature(decl_id, dm.arenas)
        except:
            pass


def ensure_mojoc_body_ready(decl_id: DeclId, mut dm: DeclMaterializer):
    if not decl_id.is_valid() or not dm.arenas.decls.is_valid_id(decl_id):
        return
    ensure_mojoc_sig_ready(decl_id, dm)
    var e = dm.arenas.decls.get_entry(decl_id).copy()
    if (
        e.source_kind == DeclOriginSource.mojoc_bytecode
        and not e.resolvedness.at_least(DeclResolvedness.body)
    ):
        try:
            dm.mojoc.materialize_mojoc_body(decl_id, dm.arenas)
        except:
            pass


def unwrap_type_to_container_decl(
    tid: TypeId, mut dm: DeclMaterializer
) -> Tuple[DeclId, Bool, ModuleId]:
    """Unwrap a `TypeId` to `(container_decl, is_meta_type, module_id)`.

    Strips `ref_type`, `generator_type`, and `meta_type`, and follows
    `param_decl_type` bounds to their trait/struct container.
    """
    var cur = tid
    var is_meta = False
    for _ in range(12):
        if not cur.is_valid():
            return (DeclId.INVALID, is_meta, ModuleId.INVALID)
        var ct = dm.arenas.types.resolve_canonical(cur)
        if not ct.is_valid() or Int(ct.local_index()) >= Int(
            dm.arenas.types.count()
        ):
            return (DeclId.INVALID, is_meta, ModuleId.INVALID)
        match dm.arenas.types.get(ct).kind:
            case .meta_type(inner):
                is_meta = True
                cur = inner
            case .ref_type(inner, _, _):
                cur = inner
            case .generator_type(_, inner, _):
                cur = inner
            case .some_trait(inner):
                cur = inner
            case .struct_type(sd_raw, _):
                var sd = unwrap_import_decl_fast(dm, sd_raw)
                return (sd, is_meta, ModuleId.INVALID)
            case .trait_type(tr):
                if tr.is_valid() and Int(tr.local_index()) < Int(
                    dm.arenas.traits.count()
                ):
                    var td = unwrap_import_decl_fast(
                        dm, dm.arenas.traits.get(tr).decl
                    )
                    return (td, is_meta, ModuleId.INVALID)
                return (DeclId.INVALID, is_meta, ModuleId.INVALID)
            case .module_type(mid):
                return (DeclId.INVALID, True, mid)
            case .param_decl_type(pd):
                if dm.arenas.decls.has_signature(pd):
                    cur = dm.arenas.decls.get_signature(pd).type_id
                else:
                    return (DeclId.INVALID, is_meta, ModuleId.INVALID)
            case .type_projection(_, member_d, _):
                var md = unwrap_import_decl_fast(dm, member_d)
                if dm.arenas.decls.has_signature(md):
                    cur = dm.arenas.decls.get_signature(md).type_id
                else:
                    return (md, is_meta, ModuleId.INVALID)
            case _:
                return (DeclId.INVALID, is_meta, ModuleId.INVALID)
    return (DeclId.INVALID, is_meta, ModuleId.INVALID)


def _find_decl_for_stmt(
    dm: DeclMaterializer, fid: FileId, sid: StmtId
) -> DeclId:
    for kv in dm.decl_ast_ref.items():
        if kv.value[0] == fid and kv.value[1] == sid:
            var d = kv.key
            if dm.arenas.decls.is_valid_id(d):
                var ek = dm.arenas.decls.get_entry(d).kind
                if ek != DeclKind.import_decl:
                    return d
    return DeclId.INVALID


def _find_param_decl_at(
    dm: DeclMaterializer,
    fid: FileId,
    ast_idx: UInt32,
    owner_sid: StmtId,
    tagged_idx: UInt32,
) -> DeclId:
    var owner_d = _find_decl_for_stmt(dm, fid, owner_sid)
    if not owner_d.is_valid():
        return DeclId.INVALID
    var is_arg = (tagged_idx & UInt32(0x8000_0000)) != 0
    var is_cap = (tagged_idx & UInt32(0x4000_0000)) != 0
    var idx = tagged_idx & UInt32(0x3FFF_FFFF)
    if is_arg:
        if Int(ast_idx) < len(dm.files.asts) and Int(owner_sid.raw) < len(
            dm.files.asts[Int(ast_idx)].stmts
        ):
            var st_kind = dm.files.asts[Int(ast_idx)].get_stmt(owner_sid).kind
            if case .def_decl(di) = st_kind:
                var av = dm.files.asts[Int(ast_idx)].view_params(
                    dm.files.asts[Int(ast_idx)].get_def_decl(di).sig.args
                )
                if Int(idx) < len(av):
                    var asym = av[Int(idx)].name_sym
                    if case .some(ad) = dm.fn_arg_decls.find((owner_d, asym)):
                        return ad
        if case .some(ad) = dm.fn_arg_decls.find((owner_d, idx)):
            return ad
        return DeclId.INVALID
    if not is_cap and dm.arenas.decls.has_signature(owner_d):
        var pdecls = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(owner_d).param_decls
        )
        if Int(idx) < len(pdecls):
            return pdecls[Int(idx)]
    return DeclId.INVALID


def _lookup_lexical_or_prelude(
    mut dm: DeclMaterializer, scope: ScopeId, sym: UInt32
) -> List[DeclId]:
    if sym == 0:
        return List[DeclId]()
    if scope.is_valid():
        var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
        if len(hits) > 0:
            return hits^
    var tmp_diag = DiagnosticEngine()
    var pre = dm.lookup_prelude_symbol(tmp_diag, sym)
    if len(pre) > 0:
        return pre^
    return List[DeclId]()


def _lookup_member_decls_on_container(
    mut dm: DeclMaterializer,
    container_decl: DeclId,
    msym: UInt32,
) -> List[DeclId]:
    var out = List[DeclId]()
    if (
        not container_decl.is_valid()
        or msym == 0
        or not dm.arenas.decls.is_valid_id(container_decl)
    ):
        return out^
    ensure_mojoc_body_ready(container_decl, dm)
    var seen = Set[DeclId]()
    if dm.arenas.decls.has_signature(container_decl):
        var mscope = dm.arenas.decls.get_signature(container_decl).members_scope
        if mscope.is_valid():
            var local_hits = dm.arenas.scopes.lookup_local(mscope, msym)
            for i in range(len(local_hits)):
                var d = unwrap_import_decl_fast(dm, local_hits[i])
                if d.is_valid() and d not in seen:
                    seen.add(d)
                    out.append(d)
        # Check direct trait conformances if not found
        if len(out) == 0:
            var trait_decls = List[DeclId]()
            var confs = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(container_decl).conformances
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
                var td = trait_decls[ti_idx]
                ensure_mojoc_body_ready(td, dm)
                if dm.arenas.decls.has_signature(td):
                    var tscope = dm.arenas.decls.get_signature(td).members_scope
                    if tscope.is_valid():
                        var thits = dm.arenas.scopes.lookup_local(tscope, msym)
                        for ti in range(len(thits)):
                            var md = unwrap_import_decl_fast(dm, thits[ti])
                            if md.is_valid() and md not in seen:
                                seen.add(md)
                                out.append(md)
    # Also check `.mojoc` extensions targeting `container_decl`
    if case .some(ext_decls) = dm.mojoc.extension_table.find(
        (container_decl, msym)
    ):
        for ei in range(len(ext_decls)):
            var ed = unwrap_import_decl_fast(dm, ext_decls[ei])
            if ed.is_valid() and ed not in seen:
                seen.add(ed)
                out.append(ed)
    return out^


@inline(.never)
def _resolve_import_seg_decl(
    mut dm: DeclMaterializer,
    fid: FileId,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    item_pool_idx: UInt32,
    seg_tag: UInt32,
) -> DeclId:
    # Imported symbol name or `as` alias -> target decl
    if seg_tag == UInt32(0x8000_0000) or seg_tag == UInt32(0x8000_0001):
        if case .some(tgt) = typed_info.lookup_import_item_target(
            fid, item_pool_idx
        ):
            return unwrap_import_decl_fast(dm, tgt)
    # Module path segment -> resolve module root_decl if possible
    var seg_syms = List[UInt32]()
    if Int(ast_idx) < len(dm.files.asts) and Int(item_pool_idx) < len(
        dm.files.asts[Int(ast_idx)]._import_item_pool
    ):
        var it = dm.files.asts[Int(ast_idx)]._import_item_pool[
            Int(item_pool_idx)
        ]
        var segs = dm.files.asts[Int(ast_idx)].view_syms(it.module_path)
        for si in range(len(segs)):
            seg_syms.append(segs[si])
    if len(seg_syms) > 0:
        var limit = len(seg_syms)
        if seg_tag < UInt32(0x8000_0000) and Int(seg_tag) + 1 <= limit:
            limit = Int(seg_tag) + 1
        var mod_path = String("")
        for si in range(limit):
            if si > 0:
                mod_path += "."
            mod_path += dm.arenas.interner.resolve_ref(seg_syms[si])
        if mod_path.byte_length() > 0:
            for kv in dm.pg.module_mounts.items():
                if kv.value == mod_path:
                    var h = dm.pg.get_handle(kv.key)
                    if h.root_decl.is_valid():
                        return h.root_decl
            # Try .mojoc package lookup
            if limit > 0:
                var root_name = String(
                    dm.arenas.interner.resolve_ref(seg_syms[0])
                )
                var sub_names = List[String]()
                for si in range(1, limit):
                    sub_names.append(
                        String(dm.arenas.interner.resolve_ref(seg_syms[si]))
                    )
                try:
                    if case .some(md) = dm.mojoc.lookup_user_symbol_path(
                        root_name, sub_names, dm.arenas
                    ):
                        return unwrap_import_decl_fast(dm, md)
                except:
                    pass
    if case .some(tgt) = typed_info.lookup_import_item_target(
        fid, item_pool_idx
    ):
        return unwrap_import_decl_fast(dm, tgt)
    return DeclId.INVALID


@inline(.never)
def resolve_cursor_target(
    mut db: WorkspaceDb,
    fid: FileId,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    spatial: SpatialSpanIndex,
    byte_offset: UInt32,
) -> CursorTarget:
    """Walk `spatial.stack_at(byte_offset)` innermost -> outermost and resolve
    the target `DeclId`, `ExprId`, `StmtId`, highlight `LocalSpan`, and `ScopeId`.
    """
    var stack = spatial.stack_at(byte_offset)
    var best_expr = ExprId.INVALID
    var best_stmt = StmtId.INVALID
    var best_span = LocalSpan.EMPTY
    var best_scope = ScopeId.INVALID
    ref dm = db._dm

    for si in range(len(stack)):
        var e = spatial.entries[Int(stack[si])]
        if not best_scope.is_valid() and e.scope.is_valid():
            best_scope = e.scope
        if e.kind == SpatialNodeKind.stmt and not best_stmt.is_valid():
            best_stmt = StmtId(e.payload_a)
        if e.kind == SpatialNodeKind.expr and not best_expr.is_valid():
            best_expr = ExprId(e.payload_a)
            if not best_span.is_valid():
                best_span = LocalSpan(e.start_byte, e.end_byte)

    for si in range(len(stack)):
        var e = spatial.entries[Int(stack[si])]
        var sp = LocalSpan(e.start_byte, e.end_byte)
        match e.kind:
            case .attr_member:
                var eid = ExprId(e.payload_a)
                if case .some(ad) = typed_info.lookup_attr_ref_decl(fid, eid):
                    var u = unwrap_import_decl_fast(dm, ad)
                    if u.is_valid():
                        return CursorTarget(u, eid, best_stmt, sp, best_scope)
                # Check if this attr_ref is the callee of a parent call expression
                for psi in range(si + 1, len(stack)):
                    var pe = spatial.entries[Int(stack[psi])]
                    if pe.kind == SpatialNodeKind.expr:
                        var peid = ExprId(pe.payload_a)
                        if case .some(ci) = typed_info.call_info.find(
                            p3_expr_key(fid, peid)
                        ):
                            if ci.callee_decl.is_valid():
                                return CursorTarget(
                                    unwrap_import_decl_fast(dm, ci.callee_decl),
                                    eid,
                                    best_stmt,
                                    sp,
                                    best_scope,
                                )
                        break
                # Fallback: synthesize base type and look up member directly
                if Int(eid.raw) < len(dm.files.asts[Int(ast_idx)].exprs):
                    var ekind = dm.files.asts[Int(ast_idx)].expr_kind(eid)
                    if case .attr_ref(base_e, msym, _) = ekind:
                        if case .some(bcv) = typed_info.expr_cvalues.find(
                            p3_expr_key(fid, base_e)
                        ):
                            var unwrapped = unwrap_type_to_container_decl(
                                bcv.type_id, dm
                            )
                            if unwrapped[0].is_valid():
                                var hits = _lookup_member_decls_on_container(
                                    dm, unwrapped[0], msym
                                )
                                if len(hits) > 0:
                                    return CursorTarget(
                                        hits[0],
                                        eid,
                                        best_stmt,
                                        sp,
                                        best_scope,
                                    )
            case .kwarg_name:
                var call_eid = ExprId(e.payload_a)
                var arg_idx = Int(e.payload_b)
                if Int(call_eid.raw) < len(dm.files.asts[Int(ast_idx)].exprs):
                    var args_sp = SliceSpan.EMPTY
                    match dm.files.asts[Int(ast_idx)].expr_kind(call_eid):
                        case .call(_, asp) | .subscript(_, asp):
                            args_sp = asp
                        case _:
                            pass
                    var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
                    if arg_idx >= 0 and arg_idx < len(av):
                        var val_e = av[arg_idx].value
                        if case .some(kd) = typed_info.lookup_kwarg_param_decl(
                            fid, val_e
                        ):
                            return CursorTarget(
                                unwrap_import_decl_fast(dm, kd),
                                val_e,
                                best_stmt,
                                sp,
                                best_scope,
                            )
            case .import_seg:
                var imp_d = _resolve_import_seg_decl(
                    dm, fid, ast_idx, typed_info, e.payload_a, e.payload_b
                )
                if imp_d.is_valid():
                    return CursorTarget(
                        imp_d, best_expr, best_stmt, sp, best_scope
                    )
            case .decl_name:
                var sid = StmtId(e.payload_a)
                var dd = _find_decl_for_stmt(dm, fid, sid)
                if dd.is_valid():
                    return CursorTarget(dd, best_expr, sid, sp, best_scope)
            case .param_name:
                var owner_sid = StmtId(e.payload_a)
                var pd = _find_param_decl_at(
                    dm, fid, ast_idx, owner_sid, e.payload_b
                )
                if pd.is_valid():
                    return CursorTarget(
                        pd, best_expr, owner_sid, sp, best_scope
                    )
            case .pattern_bind:
                var eid = ExprId(e.payload_a)
                var sym = e.payload_b
                if case .some(rd) = typed_info.expr_ref_decls.find(
                    p3_expr_key(fid, eid)
                ):
                    return CursorTarget(
                        unwrap_import_decl_fast(dm, rd),
                        eid,
                        best_stmt,
                        sp,
                        best_scope,
                    )
                for kv in typed_info.fn_local_bindings.items():
                    for bi in range(len(kv.value)):
                        var lb = kv.value[bi].copy()
                        if (
                            lb.span.file == fid
                            and lb.span.start_byte == e.start_byte
                            and lb.decl_id.is_valid()
                        ):
                            return CursorTarget(
                                lb.decl_id, eid, best_stmt, sp, best_scope
                            )
                var lex = _lookup_lexical_or_prelude(dm, e.scope, sym)
                if len(lex) > 0:
                    return CursorTarget(
                        unwrap_import_decl_fast(dm, lex[0]),
                        eid,
                        best_stmt,
                        sp,
                        best_scope,
                    )
            case .expr:
                var eid = ExprId(e.payload_a)
                var ek = p3_expr_key(fid, eid)
                if case .some(rd) = typed_info.expr_ref_decls.find(ek):
                    return CursorTarget(
                        unwrap_import_decl_fast(dm, rd),
                        eid,
                        best_stmt,
                        sp,
                        best_scope,
                    )
                if case .some(td) = typed_info.type_expr_decls.find(ek):
                    return CursorTarget(
                        unwrap_import_decl_fast(dm, td),
                        eid,
                        best_stmt,
                        sp,
                        best_scope,
                    )
                if case .some(ad) = typed_info.attr_ref_decls.find(ek):
                    return CursorTarget(
                        unwrap_import_decl_fast(dm, ad),
                        eid,
                        best_stmt,
                        sp,
                        best_scope,
                    )
                if Int(eid.raw) < len(dm.files.asts[Int(ast_idx)].exprs):
                    var ekind = dm.files.asts[Int(ast_idx)].expr_kind(eid)
                    if case .decl_ref(sym, _) = ekind:
                        var lex = _lookup_lexical_or_prelude(dm, e.scope, sym)
                        if len(lex) > 0:
                            return CursorTarget(
                                unwrap_import_decl_fast(dm, lex[0]),
                                eid,
                                best_stmt,
                                sp,
                                best_scope,
                            )
            case .stmt:
                var sid = StmtId(e.payload_a)
                if case .some(it) = typed_info.lookup_import_target(fid, sid):
                    return CursorTarget(
                        unwrap_import_decl_fast(dm, it),
                        best_expr,
                        sid,
                        sp,
                        best_scope,
                    )
            case _:
                pass

    return CursorTarget(
        DeclId.INVALID, best_expr, best_stmt, best_span, best_scope
    )


@inline(.never)
def find_enclosing_call_delim(
    ast: FileAstArena,
    spatial: SpatialSpanIndex,
    src: String,
    byte_offset: UInt32,
) -> Tuple[ExprId, CallDelimMeta, ScopeId]:
    """Find the nearest enclosing `call_delim` (`(` or `[`) around `byte_offset`,
    handling both closed calls and unclosed partial calls with trailing spaces.
    """
    var bytes = src.as_bytes()
    var probe = byte_offset
    # Try direct offset first, then trim back horizontal whitespace for `foo(1,  <cursor>`
    for pass_idx in range(2):
        var stack = spatial.stack_at(probe)
        for i in range(len(stack)):
            var e = spatial.entries[Int(stack[i])]
            if e.kind == SpatialNodeKind.call_delim:
                var ceid = ExprId(e.payload_a)
                var cd = ast.get_call_delim_meta(ceid)
                if cd.is_valid() and byte_offset > cd.open_byte:
                    if not cd.is_closed() or byte_offset <= cd.close_byte:
                        return (ceid, cd, e.scope)
        if pass_idx == 0:
            var p_i = Int(probe)
            if p_i > len(bytes):
                p_i = len(bytes)
            while p_i > 0 and (
                bytes[p_i - 1] == UInt8(0x20) or bytes[p_i - 1] == UInt8(0x09)
            ):
                p_i -= 1
            if UInt32(p_i) == probe:
                break
            probe = UInt32(p_i)

    # Fallback scan for unclosed call delimiters whose AST end_byte stopped before cursor
    var best_eid = ExprId.INVALID
    var best_cd = CallDelimMeta.INVALID
    var best_scope = ScopeId.INVALID
    for i in range(spatial.count() - 1, -1, -1):
        var e = spatial.entries[i]
        if e.kind != SpatialNodeKind.call_delim:
            continue
        if e.start_byte >= byte_offset:
            continue
        var ceid = ExprId(e.payload_a)
        var cd = ast.get_call_delim_meta(ceid)
        if not cd.is_valid() or byte_offset <= cd.open_byte:
            continue
        if cd.is_closed() and byte_offset > cd.close_byte:
            continue
        # Ensure we didn't cross a newline into a separate col-0 declaration
        var crossed_decl = False
        var scan_end = min(Int(byte_offset), len(bytes))
        var j = Int(cd.open_byte) + 1
        while j < scan_end:
            if bytes[j] == UInt8(0x0A) and j + 1 < scan_end:
                var nb = bytes[j + 1]
                if (
                    nb != UInt8(0x20)
                    and nb != UInt8(0x09)
                    and nb != UInt8(0x0A)
                ):
                    crossed_decl = True
                    break
            j += 1
        if crossed_decl:
            continue
        best_eid = ceid
        best_cd = cd
        best_scope = e.scope
        break
    return (best_eid, best_cd, best_scope)


@inline(.never)
def analyze_active_call_arg(
    src: String,
    ast: FileAstArena,
    call_eid: ExprId,
    cd: CallDelimMeta,
    byte_offset: UInt32,
    mut interner: StringInterner,
) -> Tuple[Int, UInt32]:
    """Compute `(active_positional_index, active_kwarg_sym)` inside a call/subscript.

    Counts depth-0 commas before `byte_offset` (skipping nested parens/brackets/braces
    and string literals) and detects active `kw=` keyword arguments.
    """
    var bytes = src.as_bytes()
    var n = len(bytes)
    var start = Int(cd.open_byte) + 1
    var end = min(Int(byte_offset), n)
    if start < 0 or start > end:
        return (0, 0)

    var comma_count = 0
    var last_sep = start
    var depth = 0
    var in_quote: UInt8 = 0
    var i = start
    while i < end:
        var b = bytes[i]
        if in_quote != 0:
            if b == UInt8(0x5C):  # backslash
                i += 2
                continue
            if b == in_quote:
                in_quote = 0
            i += 1
            continue
        if b == UInt8(0x22) or b == UInt8(0x27):
            in_quote = b
            i += 1
            continue
        if b == UInt8(0x28) or b == UInt8(0x5B) or b == UInt8(0x7B):
            depth += 1
        elif b == UInt8(0x29) or b == UInt8(0x5D) or b == UInt8(0x7D):
            if depth > 0:
                depth -= 1
        elif b == UInt8(0x2C) and depth == 0:
            comma_count += 1
            last_sep = i + 1
        i += 1

    # Check if the current argument segment `[last_sep..end]` starts with `<ident>=`
    var kw_sym: UInt32 = 0
    var seg_i = last_sep
    while seg_i < end and (
        bytes[seg_i] == UInt8(0x20)
        or bytes[seg_i] == UInt8(0x09)
        or bytes[seg_i] == UInt8(0x0A)
        or bytes[seg_i] == UInt8(0x0D)
    ):
        seg_i += 1
    var id_start = seg_i
    while seg_i < end:
        var c = bytes[seg_i]
        var is_id = (
            (c >= UInt8(0x41) and c <= UInt8(0x5A))
            or (c >= UInt8(0x61) and c <= UInt8(0x7A))
            or (c >= UInt8(0x30) and c <= UInt8(0x39))
            or c == UInt8(0x5F)
        )
        if not is_id:
            break
        seg_i += 1
    if seg_i > id_start:
        var eq_i = seg_i
        while eq_i < end and (
            bytes[eq_i] == UInt8(0x20) or bytes[eq_i] == UInt8(0x09)
        ):
            eq_i += 1
        if eq_i < end and bytes[eq_i] == UInt8(0x3D):
            var is_eq_eq = eq_i + 1 < n and bytes[eq_i + 1] == UInt8(0x3D)
            if not is_eq_eq:
                var kw_str = String(src[byte=id_start:seg_i])
                if case .some(existing) = interner.lookup(kw_str):
                    kw_sym = existing
                else:
                    kw_sym = interner.intern(kw_str)

    # Also check parsed `AstCallArg`s if cursor is inside a parsed keyword arg
    if kw_sym == 0 and Int(call_eid.raw) < len(ast.exprs):
        var args_sp = SliceSpan.EMPTY
        match ast.expr_kind(call_eid):
            case .call(_, asp) | .subscript(_, asp):
                args_sp = asp
            case _:
                pass
        var av = ast.view_call_args(args_sp)
        for ai in range(len(av)):
            var a = av[ai]
            if a.keyword_sym != 0 and a.span.file.is_valid():
                if (
                    a.span.start_byte <= byte_offset
                    and byte_offset <= a.span.end_byte
                ):
                    kw_sym = a.keyword_sym
                    break

    return (comma_count, kw_sym)


def _append_unique_decl(
    mut out: List[DeclId], mut seen: Set[DeclId], d: DeclId
):
    if d.is_valid() and d not in seen:
        seen.add(d)
        out.append(d)


@inline(.never)
def resolve_callee_overloads(
    mut db: WorkspaceDb,
    fid: FileId,
    ast_idx: UInt32,
    typed_info: FileTypedInfo,
    call_eid: ExprId,
    scope: ScopeId,
) -> Tuple[List[DeclId], Bool, DeclId]:
    """Resolve all candidate overload `DeclId`s for `call_eid` across `.mojo` and `.mojoc`.

    Returns `(overloads, is_bound_method, matched_decl)`.
    """
    var out = List[DeclId]()
    var seen = Set[DeclId]()
    var is_bound_method = False
    var matched_decl = DeclId.INVALID
    ref dm = db._dm

    if (
        not call_eid.is_valid()
        or Int(ast_idx) >= len(dm.files.asts)
        or Int(call_eid.raw) >= len(dm.files.asts[Int(ast_idx)].exprs)
    ):
        return (out^, is_bound_method, matched_decl)

    if case .some(ci) = typed_info.call_info.find(p3_expr_key(fid, call_eid)):
        if ci.callee_decl.is_valid():
            matched_decl = unwrap_import_decl_fast(dm, ci.callee_decl)

    var callee_e = ExprId.INVALID
    match dm.files.asts[Int(ast_idx)].expr_kind(call_eid):
        case .call(ce, _) | .subscript(ce, _):
            callee_e = dm.files.asts[Int(ast_idx)].unwrap_parens(ce)
        case _:
            pass

    # Unwrap generic subscript on callee: `foo[Int](...)` -> `foo`
    if callee_e.is_valid() and Int(callee_e.raw) < len(
        dm.files.asts[Int(ast_idx)].exprs
    ):
        if case .subscript(inner_c, _) = dm.files.asts[Int(ast_idx)].expr_kind(
            callee_e
        ):
            callee_e = dm.files.asts[Int(ast_idx)].unwrap_parens(inner_c)

    if callee_e.is_valid() and Int(callee_e.raw) < len(
        dm.files.asts[Int(ast_idx)].exprs
    ):
        var cekind = dm.files.asts[Int(ast_idx)].expr_kind(callee_e)
        match cekind:
            case .decl_ref(sym, _):
                var hits = _lookup_lexical_or_prelude(dm, scope, sym)
                for hi in range(len(hits)):
                    var d = unwrap_import_decl_fast(dm, hits[hi])
                    if not d.is_valid() or not dm.arenas.decls.is_valid_id(d):
                        continue
                    ensure_mojoc_sig_ready(d, dm)
                    var ek = dm.arenas.decls.get_entry(d).kind
                    if ek == DeclKind.fn_decl:
                        _append_unique_decl(out, seen, d)
                    elif (
                        ek == DeclKind.struct_decl
                        or ek == DeclKind.enum_decl
                        or ek == DeclKind.union_decl
                    ):
                        # Constructor call `Point(...)` -> collect `__init__` overloads
                        var inits = _lookup_member_decls_on_container(
                            dm, d, StringInterner.SYM_INIT
                        )
                        if len(inits) > 0:
                            is_bound_method = True
                            for ii in range(len(inits)):
                                _append_unique_decl(out, seen, inits[ii])
            case .attr_ref(base_e, msym, _):
                if case .some(bcv) = typed_info.expr_cvalues.find(
                    p3_expr_key(fid, base_e)
                ):
                    var unwrapped = unwrap_type_to_container_decl(
                        bcv.type_id, dm
                    )
                    if unwrapped[2].is_valid():
                        # Module member call `mod.fn(...)`
                        var h = dm.pg.get_handle(unwrapped[2])
                        if h.init_scope.is_valid():
                            var mhits = dm.arenas.scopes.lookup_local(
                                h.init_scope, msym
                            )
                            for mi in range(len(mhits)):
                                var md = unwrap_import_decl_fast(dm, mhits[mi])
                                if dm.arenas.decls.is_valid_id(md):
                                    ensure_mojoc_sig_ready(md, dm)
                                    if (
                                        dm.arenas.decls.get_entry(md).kind
                                        == DeclKind.fn_decl
                                    ):
                                        _append_unique_decl(out, seen, md)
                    elif unwrapped[0].is_valid():
                        is_bound_method = not unwrapped[1]
                        var mhits = _lookup_member_decls_on_container(
                            dm, unwrapped[0], msym
                        )
                        for mi in range(len(mhits)):
                            var md = mhits[mi]
                            if dm.arenas.decls.is_valid_id(md):
                                ensure_mojoc_sig_ready(md, dm)
                                if (
                                    dm.arenas.decls.get_entry(md).kind
                                    == DeclKind.fn_decl
                                ):
                                    _append_unique_decl(out, seen, md)
                # Fallback via `attr_ref_decls`
                if len(out) == 0:
                    if case .some(ad) = typed_info.lookup_attr_ref_decl(
                        fid, callee_e
                    ):
                        var u = unwrap_import_decl_fast(dm, ad)
                        if u.is_valid():
                            ensure_mojoc_sig_ready(u, dm)
                            _append_unique_decl(out, seen, u)
            case _:
                pass

    if matched_decl.is_valid():
        ensure_mojoc_sig_ready(matched_decl, dm)
        _append_unique_decl(out, seen, matched_decl)

    return (out^, is_bound_method, matched_decl)


@inline(.never)
def file_span_to_lsp_location(
    db: WorkspaceDb, span: FileSpan
) -> Optional[LspLocation]:
    """Convert a `FileSpan` in `db` into a UTF-16 `LspLocation`."""
    ref dm = db._dm
    if not span.file.is_valid() or not dm.files.has_file(span.file):
        return None
    var fpath = dm.files.entries[Int(span.file.raw)].canonical_path.copy()
    if case .some(snap_arc) = db.get_snapshot(fpath):
        ref snap = snap_arc.get()
        var rng = snap.line_index.utf16_range(
            snap.source, span.start_byte, span.end_byte
        )
        return LspLocation(file_path=fpath^, range=rng)
    var src = dm.files.entries[Int(span.file.raw)].text.copy()
    var li = FileLineIndex(src)
    var rng = li.utf16_range(src, span.start_byte, span.end_byte)
    return LspLocation(file_path=fpath^, range=rng)


@inline(.never)
def resolve_source_decl_location(
    db: WorkspaceDb, decl_id: DeclId
) -> Optional[LspLocation]:
    """Resolve a `.mojo` source declaration's exact `name_span` to a UTF-16 `LspLocation`.
    """
    ref dm = db._dm
    var eff = unwrap_import_decl_fast(dm, decl_id)
    if not eff.is_valid() or not dm.arenas.decls.is_valid_id(eff):
        return None
    var entry = dm.arenas.decls.get_entry(eff).copy()
    var target_span = entry.span

    if case .some(ast_ref) = dm.decl_ast_ref.find(eff):
        var fid = ast_ref[0]
        var sid = ast_ref[1]
        if dm.files.has_file(fid):
            var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
            if ast_idx != 0xFFFF_FFFF and Int(ast_idx) < len(dm.files.asts):
                ref ast = dm.files.asts[Int(ast_idx)]
                if sid.is_valid() and Int(sid.raw) < len(ast.stmts):
                    var ns = ast.stmt_name_span(sid)
                    if ns.is_valid():
                        target_span = ns.to_file_span(fid)
                    else:
                        target_span = ast.stmt_span(sid)

    if not target_span.file.is_valid():
        return None
    return file_span_to_lsp_location(db, target_span)
