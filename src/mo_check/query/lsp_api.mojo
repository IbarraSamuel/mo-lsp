"""L9 `LspQueryApi`: all 6 incremental LSP query methods (`hover`, `goto_definition`, `references`, `completion`, `signature_help`, `diagnostics`)."""

from std.collections import List, Optional
from mo_check.ir.decls import DeclKind, DeclOriginSource
from mo_check.ir.ids import DeclId, ExprId, FileId, ScopeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.line_index import FileLineIndex, LspPosition, LspRange
from mo_check.ir.sync import CancelToken
from mo_check.ir.types import PassingKind
from mo_check.lifetimes.origin_utils import format_origin
from mo_check.sema.infer_core import p3_expr_key
from mo_check.sema.param_inf import unwrap_import_decl_fast
from mo_check.syntax.ast import FileAstArena
from mo_check.workspace.db import WorkspaceDb
from .completion import compute_completions
from .format import (
    build_mojoc_virtual_uri,
    extract_docstring,
    format_decl_signature,
    format_fn_param_spec,
    format_pvalue,
    format_type,
    synthesize_mojoc_stub,
)
from .resolve import (
    analyze_active_call_arg,
    ensure_mojoc_sig_ready,
    file_span_to_lsp_location,
    find_enclosing_call_delim,
    resolve_callee_overloads,
    resolve_cursor_target,
    resolve_source_decl_location,
)
from .types import (
    LspCompletionItem,
    LspCompletionKind,
    LspDefinitionTarget,
    LspDiagnostic,
    LspDiagnosticNote,
    LspDiagnosticsResult,
    LspHover,
    LspLocation,
    LspParamInfo,
    LspSignatureHelp,
    LspSignatureInfo,
)


def _lsp_loc_less(a: LspLocation, b: LspLocation) -> Bool:
    if a.file_path != b.file_path:
        return a.file_path < b.file_path
    if a.range.start.line != b.range.start.line:
        return a.range.start.line < b.range.start.line
    if a.range.start.col != b.range.start.col:
        return a.range.start.col < b.range.start.col
    if a.range.end.line != b.range.end.line:
        return a.range.end.line < b.range.end.line
    return a.range.end.col < b.range.end.col


@inline(.never)
def _sort_and_dedup_lsp_locs(mut locs: List[LspLocation]):
    var n = len(locs)
    if n <= 1:
        return
    var buf = List[LspLocation](capacity=n)
    for i in range(n):
        buf.append(locs[i].copy())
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
                if _lsp_loc_less(locs[j], locs[i]):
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

    var dedup = List[LspLocation](capacity=n)
    for i in range(n):
        if len(dedup) > 0 and dedup[len(dedup) - 1] == locs[i]:
            continue
        dedup.append(locs[i].copy())
    locs = dedup^


@inline(.never)
def _build_signature_info(
    mut db: WorkspaceDb,
    fn_decl: DeclId,
    is_bound_method: Bool,
    active_kw_sym: UInt32,
) -> Tuple[LspSignatureInfo, Int]:
    """Build an `LspSignatureInfo` and keyword-matched parameter index (-1 if none).
    """
    ref dm = db._dm
    ensure_mojoc_sig_ready(fn_decl, dm)
    var label = format_decl_signature(fn_decl, dm)
    var doc = extract_docstring(fn_decl, dm)
    var params = List[LspParamInfo]()
    var kw_match_idx = -1

    if dm.arenas.decls.has_signature(fn_decl):
        var sig_tid = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fn_decl).type_id
        )
        if sig_tid.is_valid() and Int(sig_tid.local_index()) < Int(
            dm.arenas.types.count()
        ):
            var tk = dm.arenas.types.get(sig_tid).kind
            if case .generator_type(_, inner_t, _) = tk:
                var ic = dm.arenas.types.resolve_canonical(inner_t)
                if ic.is_valid() and Int(ic.local_index()) < Int(
                    dm.arenas.types.count()
                ):
                    tk = dm.arenas.types.get(ic).kind
            if case .fn_type(_, aspan, _, _) = tk:
                var av = dm.arenas.types.fn_param_slice_view(aspan)
                for i in range(len(av)):
                    var spec = av[i]
                    if (
                        is_bound_method
                        and i == 0
                        and spec.name_sym == StringInterner.SYM_SELF
                    ):
                        continue
                    var plbl = format_fn_param_spec(spec, dm, False, 0)
                    var tstr = format_type(spec.type_id, dm, 0)
                    if active_kw_sym != 0 and spec.name_sym == active_kw_sym:
                        kw_match_idx = len(params)
                    params.append(
                        LspParamInfo(
                            label=plbl^,
                            type_str=tstr^,
                            has_default=spec.has_default,
                        )
                    )

    return (
        LspSignatureInfo(
            label=label^,
            docstring=doc^,
            parameters=params^,
            target_decl=fn_decl,
        ),
        kw_match_idx,
    )


struct LspQueryApi:
    """Stateless L9 LSP query facade over `WorkspaceDb`."""

    @staticmethod
    @inline(.never)
    def hover(
        mut db: WorkspaceDb,
        path: String,
        pos: LspPosition,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> Optional[LspHover]:
        """Compute hover signature, docstring, and instantiated `CValue`/`OriginId`/comptime `PValue`.
        """
        if cancel.is_cancelled():
            return None
        var art = db.check_file(path, cancel=cancel)
        if cancel.is_cancelled() or art.get().cancelled:
            return None
        ref snap = art.get().snapshot.get()
        var fid = art.get().file_id
        var ast_idx = db._dm.files.entries[Int(fid.raw)].ast_idx
        if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(db._dm.files.asts):
            return None

        var offset = snap.line_index.byte_offset_from_utf16(snap.source, pos)
        var target = resolve_cursor_target(
            db,
            fid,
            ast_idx,
            art.get().typed_info,
            art.get().spatial_index,
            offset,
        )
        if cancel.is_cancelled():
            return None

        var sig_str = String("")
        var doc_opt: Optional[String] = None
        var val_parts = List[String]()

        if target.decl_id.is_valid():
            sig_str = format_decl_signature(target.decl_id, db._dm)
            doc_opt = extract_docstring(target.decl_id, db._dm)
            # Check comptime value stored directly on `alias_decl` body
            var eff_d = unwrap_import_decl_fast(db._dm, target.decl_id)
            if db._dm.arenas.decls.has_body(eff_d):
                if case .some(bpv) = db._dm.arenas.decls.get_body(
                    eff_d
                ).comptime_value:
                    val_parts.append(
                        String("comptime = ", format_pvalue(bpv, db._dm, 0))
                    )

        if target.expr_id.is_valid():
            var ek = p3_expr_key(fid, target.expr_id)
            if case .some(cv) = art.get().typed_info.expr_cvalues.find(ek):
                var t_str = format_type(cv.type_id, db._dm, 0)
                if sig_str.byte_length() == 0 and t_str != "<error>":
                    sig_str = t_str.copy()
                elif (
                    t_str.byte_length() > 0
                    and t_str != "<error>"
                    and t_str != "<type>"
                ):
                    val_parts.append(String("type: ", t_str))
                if cv.origin.is_valid():
                    var o_str = format_origin(cv.origin, db._dm, 0)
                    if o_str.byte_length() > 0 and o_str != "<untracked>":
                        val_parts.append(String("origin: ", o_str))
                if case .some(pv) = cv.pval:
                    var p_str = format_pvalue(pv, db._dm, 0)
                    if p_str.byte_length() > 0 and p_str != "<error>":
                        val_parts.append(String("value: ", p_str))
            if case .some(cpv) = art.get().typed_info.lookup_comptime_expr_val(
                fid, target.expr_id
            ):
                var cp_str = format_pvalue(cpv, db._dm, 0)
                if cp_str.byte_length() > 0 and cp_str != "<error>":
                    var tagged = String("comptime = ", cp_str)
                    var already = False
                    for vi in range(len(val_parts)):
                        if val_parts[vi] == tagged:
                            already = True
                            break
                    if not already:
                        val_parts.append(tagged^)

        if sig_str.byte_length() == 0 and len(val_parts) == 0:
            return None

        var val_detail: Optional[String] = None
        if len(val_parts) > 0:
            var joined = String("")
            for i in range(len(val_parts)):
                if i > 0:
                    joined += " | "
                joined += val_parts[i]
            val_detail = joined^

        var contents = String("")
        if sig_str.byte_length() > 0:
            contents += "```mojo\n"
            contents += sig_str
            contents += "\n```"
        if case .some(vd) = val_detail:
            if contents.byte_length() > 0:
                contents += "\n\n"
            contents += vd
        if case .some(doc) = doc_opt:
            if contents.byte_length() > 0:
                contents += "\n\n"
            contents += doc

        var hover_rng: Optional[LspRange] = None
        if target.span.is_valid():
            hover_rng = snap.line_index.utf16_range(
                snap.source, target.span.start, target.span.end
            )

        return LspHover(
            signature=sig_str^,
            docstring=doc_opt^,
            value_detail=val_detail^,
            contents=contents^,
            range=hover_rng,
            target_decl=target.decl_id,
        )

    @staticmethod
    @inline(.never)
    def goto_definition(
        mut db: WorkspaceDb,
        path: String,
        pos: LspPosition,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> Optional[LspDefinitionTarget]:
        """Resolve symbol under `pos` to exact `.mojo` `name_span` `LspLocation`
        or virtual `mojoc://...` URI + synthesized read-only signature stub."""
        if cancel.is_cancelled():
            return None
        var art = db.check_file(path, cancel=cancel)
        if cancel.is_cancelled() or art.get().cancelled:
            return None
        ref snap = art.get().snapshot.get()
        var fid = art.get().file_id
        var ast_idx = db._dm.files.entries[Int(fid.raw)].ast_idx
        if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(db._dm.files.asts):
            return None

        var offset = snap.line_index.byte_offset_from_utf16(snap.source, pos)
        var target = resolve_cursor_target(
            db,
            fid,
            ast_idx,
            art.get().typed_info,
            art.get().spatial_index,
            offset,
        )
        if cancel.is_cancelled() or not target.decl_id.is_valid():
            return None

        var eff = unwrap_import_decl_fast(db._dm, target.decl_id)
        if not eff.is_valid() or not db._dm.arenas.decls.is_valid_id(eff):
            return None
        var entry = db._dm.arenas.decls.get_entry(eff).copy()

        if entry.source_kind == DeclOriginSource.mojoc_bytecode:
            var vuri = build_mojoc_virtual_uri(eff, db._dm)
            var stub = synthesize_mojoc_stub(eff, db._dm)
            return LspDefinitionTarget(
                location=None,
                virtual_uri=vuri^,
                synthesized_stub=stub^,
                is_mojoc=True,
                target_decl=eff,
            )

        if case .some(loc) = resolve_source_decl_location(db, eff):
            return LspDefinitionTarget(
                location=loc.copy(),
                virtual_uri=None,
                synthesized_stub=None,
                is_mojoc=False,
                target_decl=eff,
            )
        return None

    @staticmethod
    @inline(.never)
    def references(
        mut db: WorkspaceDb,
        path: String,
        pos: LspPosition,
        include_decl: Bool = True,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> List[LspLocation]:
        """Find all cross-file references (for both `.mojo` source & `.mojoc` stdlib decls),
        deterministically sorted by `(file_path, start_line, start_col)` with UTF-16 ranges.
        """
        var out = List[LspLocation]()
        if cancel.is_cancelled():
            return out^
        var art = db.check_file(path, cancel=cancel)
        if cancel.is_cancelled() or art.get().cancelled:
            return out^
        ref snap = art.get().snapshot.get()
        var fid = art.get().file_id
        var ast_idx = db._dm.files.entries[Int(fid.raw)].ast_idx
        if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(db._dm.files.asts):
            return out^

        var offset = snap.line_index.byte_offset_from_utf16(snap.source, pos)
        var target = resolve_cursor_target(
            db,
            fid,
            ast_idx,
            art.get().typed_info,
            art.get().spatial_index,
            offset,
        )
        if cancel.is_cancelled() or not target.decl_id.is_valid():
            return out^

        var ref_res = db.find_references(
            target.decl_id, include_decl=include_decl, cancel=cancel
        )
        if ref_res[1] or cancel.is_cancelled():
            return List[LspLocation]()

        ref raw_locs = ref_res[0]
        for i in range(len(raw_locs)):
            if cancel.is_cancelled():
                return List[LspLocation]()
            if case .some(loc) = file_span_to_lsp_location(
                db, raw_locs[i].span
            ):
                out.append(loc.copy())

        _sort_and_dedup_lsp_locs(out)
        return out^

    @staticmethod
    @inline(.never)
    def completion(
        mut db: WorkspaceDb,
        path: String,
        pos: LspPosition,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> List[LspCompletionItem]:
        """5-way completion: `foo.`, `.`, `import`, call `kwarg=`, and lexical + prelude scopes.
        """
        if cancel.is_cancelled():
            return List[LspCompletionItem]()
        var art = db.check_file(path, cancel=cancel)
        if cancel.is_cancelled() or art.get().cancelled:
            return List[LspCompletionItem]()
        ref snap = art.get().snapshot.get()
        var fid = art.get().file_id
        var ast_idx = db._dm.files.entries[Int(fid.raw)].ast_idx
        if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(db._dm.files.asts):
            return List[LspCompletionItem]()

        var offset = snap.line_index.byte_offset_from_utf16(snap.source, pos)
        var canon = db.vfs.canonical_path(path)
        return compute_completions(
            db,
            canon,
            fid,
            snap.source,
            ast_idx,
            art.get().typed_info,
            art.get().spatial_index,
            offset,
            cancel,
        )

    @staticmethod
    @inline(.never)
    def signature_help(
        mut db: WorkspaceDb,
        path: String,
        pos: LspPosition,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> Optional[LspSignatureHelp]:
        """Compute active call signature help (closed & unclosed calls, named kwargs,
        overloaded `.mojo` & `.mojoc` callees)."""
        if cancel.is_cancelled():
            return None
        var art = db.check_file(path, cancel=cancel)
        if cancel.is_cancelled() or art.get().cancelled:
            return None
        ref snap = art.get().snapshot.get()
        var fid = art.get().file_id
        var ast_idx = db._dm.files.entries[Int(fid.raw)].ast_idx
        if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(db._dm.files.asts):
            return None

        var offset = snap.line_index.byte_offset_from_utf16(snap.source, pos)
        var call_ctx = find_enclosing_call_delim(
            db._dm.files.asts[Int(ast_idx)],
            art.get().spatial_index,
            snap.source,
            offset,
        )
        var call_eid = call_ctx[0]
        var cd = call_ctx[1]
        var call_scope = call_ctx[2]
        if not call_eid.is_valid() or not cd.is_valid():
            return None

        var arg_info = analyze_active_call_arg(
            snap.source,
            db._dm.files.asts[Int(ast_idx)],
            call_eid,
            cd,
            offset,
            db._dm.arenas.interner,
        )
        var pos_arg_idx = arg_info[0]
        var kw_sym = arg_info[1]

        var ov_res = resolve_callee_overloads(
            db,
            fid,
            ast_idx,
            art.get().typed_info,
            call_eid,
            call_scope,
        )
        ref overloads = ov_res[0]
        var is_bound_method = ov_res[1]
        var matched_decl = ov_res[2]
        if len(overloads) == 0:
            return None

        var sigs = List[LspSignatureInfo](capacity=len(overloads))
        var kw_indices = List[Int](capacity=len(overloads))
        for i in range(len(overloads)):
            if cancel.is_cancelled():
                return None
            var built = _build_signature_info(
                db, overloads[i], is_bound_method, kw_sym
            )
            sigs.append(built[0].copy())
            kw_indices.append(built[1])

        var active_sig = 0
        var found_active = False
        if kw_sym != 0:
            for i in range(len(sigs)):
                if kw_indices[i] >= 0:
                    active_sig = i
                    found_active = True
                    break
        if not found_active and matched_decl.is_valid():
            for i in range(len(sigs)):
                if sigs[i].target_decl == matched_decl:
                    active_sig = i
                    found_active = True
                    break
        if not found_active:
            for i in range(len(sigs)):
                if pos_arg_idx < len(sigs[i].parameters):
                    active_sig = i
                    break

        var active_param = pos_arg_idx
        if kw_indices[active_sig] >= 0:
            active_param = kw_indices[active_sig]
        elif len(sigs[active_sig].parameters) > 0 and active_param >= len(
            sigs[active_sig].parameters
        ):
            active_param = len(sigs[active_sig].parameters) - 1

        return LspSignatureHelp(
            signatures=sigs^,
            active_signature=active_sig,
            active_parameter=active_param,
        )

    @staticmethod
    @inline(.never)
    def diagnostics(
        mut db: WorkspaceDb,
        path: String,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> LspDiagnosticsResult:
        """Return merged P1+P2+body, AST-cascade-suppressed, deterministically sorted
        UTF-16 diagnostics for `path` together with `diag_digest: UInt64`."""
        var canon = db.vfs.canonical_path(path)
        if cancel.is_cancelled():
            return LspDiagnosticsResult(
                file_path=canon^,
                diagnostics=List[LspDiagnostic](),
                diag_digest=UInt64(0),
                cancelled=True,
            )

        var art = db.check_file(path, cancel=cancel)
        if cancel.is_cancelled() or art.get().cancelled:
            return LspDiagnosticsResult(
                file_path=canon^,
                diagnostics=List[LspDiagnostic](),
                diag_digest=UInt64(0),
                cancelled=True,
            )

        ref fdiag = art.get().diag
        ref snap = art.get().snapshot.get()
        var fid = art.get().file_id
        var exported = db._dm.files.export_paths_and_sources()
        ref file_paths = exported[0]
        var indices = fdiag.ordered_deduplicated_indices(file_paths)

        var out = List[LspDiagnostic](capacity=len(indices))
        for i in range(len(indices)):
            if cancel.is_cancelled():
                return LspDiagnosticsResult(
                    file_path=canon^,
                    diagnostics=List[LspDiagnostic](),
                    diag_digest=UInt64(0),
                    cancelled=True,
                )
            ref rec = fdiag.records[Int(indices[i])]
            var dpath = canon.copy()
            var drng: LspRange
            if rec.span.file == fid:
                drng = snap.line_index.utf16_range(
                    snap.source, rec.span.start_byte, rec.span.end_byte
                )
            elif case .some(loc) = file_span_to_lsp_location(db, rec.span):
                dpath = loc.file_path.copy()
                drng = loc.range
            else:
                drng = LspRange(LspPosition(0, 0), LspPosition(0, 0))

            var notes = List[LspDiagnosticNote](capacity=len(rec.notes))
            for ni in range(len(rec.notes)):
                ref nrec = rec.notes[ni]
                var npath = canon.copy()
                var nrng: LspRange
                if nrec.span.file == fid:
                    nrng = snap.line_index.utf16_range(
                        snap.source, nrec.span.start_byte, nrec.span.end_byte
                    )
                elif case .some(nloc) = file_span_to_lsp_location(
                    db, nrec.span
                ):
                    npath = nloc.file_path.copy()
                    nrng = nloc.range
                else:
                    nrng = LspRange(LspPosition(0, 0), LspPosition(0, 0))
                notes.append(
                    LspDiagnosticNote(
                        file_path=npath^,
                        range=nrng,
                        message=nrec.message.copy(),
                    )
                )

            var full_msg = rec.message.copy()
            if case .some(cmsg) = rec.custom_else_msg:
                if cmsg.byte_length() > 0:
                    full_msg += ": "
                    full_msg += cmsg

            out.append(
                LspDiagnostic(
                    file_path=dpath^,
                    range=drng,
                    severity=rec.severity,
                    code=rec.code.copy(),
                    message=full_msg^,
                    notes=notes^,
                )
            )

        return LspDiagnosticsResult(
            file_path=canon^,
            diagnostics=out^,
            diag_digest=art.get().diag_digest,
            cancelled=False,
        )
