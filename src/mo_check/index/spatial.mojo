"""Pre-order DFS laminar `SpatialSpanIndex` for O(log N + depth) cursor ancestor queries."""

from std.collections import Dict, List
from mo_check.ir.ids import ExprId, FileId, FileSpan, ScopeId, SliceSpan, StmtId
from mo_check.sema.infer_core import p3_stmt_key
from mo_check.syntax.ast import (
    AstFnSignature,
    FileAstArena,
    LocalSpan,
)


enum SpatialNodeKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Granular syntactic role of a `SpatialEntry` in `SpatialSpanIndex`."""

    case stmt
    case expr
    case decl_name
    case param_name
    case kwarg_name
    case import_seg
    case attr_member
    case call_delim
    case pattern_bind


@fieldwise_init
struct SpatialEntry(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Single laminar span entry in `SpatialSpanIndex`.

    - `parent_idx == ROOT_PARENT` (`0xFFFF_FFFF`) for top-level roots.
    - `payload_a`: primary AST ID (`StmtId.raw`, `ExprId.raw`, or `import_item_pool_idx`).
    - `payload_b`: sub-index (param index, arg index, import segment index, or `CallDelimMeta.close_byte`).
    """

    comptime ROOT_PARENT: UInt32 = 0xFFFF_FFFF

    var start_byte: UInt32
    var end_byte: UInt32
    var parent_idx: UInt32
    var kind: SpatialNodeKind
    var payload_a: UInt32
    var payload_b: UInt32
    var scope: ScopeId

    def is_root(self) -> Bool:
        return self.parent_idx == Self.ROOT_PARENT

    def width(self) -> UInt32:
        if self.end_byte >= self.start_byte:
            return self.end_byte - self.start_byte
        return 0

    def contains_half_open(self, offset: UInt32) -> Bool:
        return self.start_byte <= offset and offset < self.end_byte

    def contains_point(self, offset: UInt32) -> Bool:
        if self.end_byte > self.start_byte:
            return self.start_byte <= offset and offset < self.end_byte
        return self.start_byte == offset and self.end_byte == offset


@fieldwise_init
struct _RawSpatialItem(Copyable, Movable, TrivialRegisterPassable):
    var entry: SpatialEntry
    var dfs_order: UInt32


def _kind_order_rank(k: SpatialNodeKind) -> UInt32:
    match k:
        case .stmt:
            return 0
        case .expr:
            return 1
        case .call_delim:
            return 2
        case .decl_name:
            return 3
        case .param_name:
            return 4
        case .kwarg_name:
            return 5
        case .import_seg:
            return 6
        case .attr_member:
            return 7
        case .pattern_bind:
            return 8


def _raw_item_less(a: _RawSpatialItem, b: _RawSpatialItem) -> Bool:
    if a.entry.start_byte != b.entry.start_byte:
        return a.entry.start_byte < b.entry.start_byte
    if a.entry.end_byte != b.entry.end_byte:
        return a.entry.end_byte > b.entry.end_byte
    var ra = _kind_order_rank(a.entry.kind)
    var rb = _kind_order_rank(b.entry.kind)
    if ra != rb:
        return ra < rb
    return a.dfs_order < b.dfs_order


@inline(.never)
def _sort_raw_spatial_items(mut items: List[_RawSpatialItem]):
    """Deterministic O(N log N) merge sort by `(start_byte ASC, end_byte DESC, kind_rank ASC, dfs_order ASC)`.
    """
    var n = len(items)
    if n <= 1:
        return
    var buf = List[_RawSpatialItem](capacity=n)
    for i in range(n):
        buf.append(items[i])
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
                if _raw_item_less(items[j], items[i]):
                    buf[k] = items[j]
                    j += 1
                else:
                    buf[k] = items[i]
                    i += 1
                k += 1
            while i < mid:
                buf[k] = items[i]
                i += 1
                k += 1
            while j < right:
                buf[k] = items[j]
                j += 1
                k += 1
            left += width * 2
        for idx in range(n):
            items[idx] = buf[idx]
        width *= 2


def _push_raw(
    mut out: List[_RawSpatialItem],
    start_byte: UInt32,
    end_byte: UInt32,
    kind: SpatialNodeKind,
    payload_a: UInt32,
    payload_b: UInt32,
    scope: ScopeId,
):
    if start_byte == FileSpan.INVALID.start_byte:
        return
    var eff_end = end_byte if end_byte >= start_byte else start_byte
    var ord = UInt32(len(out))
    out.append(
        _RawSpatialItem(
            SpatialEntry(
                start_byte=start_byte,
                end_byte=eff_end,
                parent_idx=SpatialEntry.ROOT_PARENT,
                kind=kind,
                payload_a=payload_a,
                payload_b=payload_b,
                scope=scope,
            ),
            dfs_order=ord,
        )
    )


def _push_local_span(
    mut out: List[_RawSpatialItem],
    ls: LocalSpan,
    kind: SpatialNodeKind,
    payload_a: UInt32,
    payload_b: UInt32,
    scope: ScopeId,
):
    if ls.is_valid():
        _push_raw(out, ls.start, ls.end, kind, payload_a, payload_b, scope)


@inline(.never)
def _visit_pattern_binds(
    ast: FileAstArena,
    eid: ExprId,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int = 0,
):
    """Emit `pattern_bind` entries for leaf variable bindings inside a target/pattern expression.
    """
    if depth > 32 or not eid.is_valid() or Int(eid.raw) >= len(ast.exprs):
        return
    var node = ast.get_expr(eid)
    match node.kind:
        case .decl_ref(sym, _):
            if sym != 0 and node.span.file.is_valid():
                _push_raw(
                    out,
                    node.span.start_byte,
                    node.span.end_byte,
                    SpatialNodeKind.pattern_bind,
                    eid.raw,
                    sym,
                    scope,
                )
        case .paren(inner) | .unary_op(_, inner):
            _visit_pattern_binds(ast, inner, scope, out, depth + 1)
        case .tuple_lit(sp) | .list_lit(sp):
            var items = ast.view_expr_ids(sp)
            for i in range(len(items)):
                _visit_pattern_binds(ast, items[i], scope, out, depth + 1)
        case .call(_, args_sp):
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                _visit_pattern_binds(ast, av[i].value, scope, out, depth + 1)
        case .dict_lit(sp) | .set_init_lit(sp):
            var ev = ast.view_dict_entries(sp)
            for i in range(len(ev)):
                _visit_pattern_binds(ast, ev[i].value, scope, out, depth + 1)
        case .binary_op(_, a, b):
            _visit_pattern_binds(ast, a, scope, out, depth + 1)
            _visit_pattern_binds(ast, b, scope, out, depth + 1)
        case _:
            pass


@inline(.never)
def _visit_params(
    ast: FileAstArena,
    params_span: SliceSpan,
    owner_payload: UInt32,
    is_args: Bool,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int,
):
    var pv = ast.view_params(params_span)
    var base_tag = UInt32(0x8000_0000) if is_args else UInt32(0)
    for i in range(len(pv)):
        var p = pv[i]
        _push_local_span(
            out,
            p.name_span,
            SpatialNodeKind.param_name,
            owner_payload,
            base_tag | UInt32(i),
            scope,
        )
        _visit_expr(ast, p.ref_origin_expr, scope, out, depth + 1)
        _visit_expr(ast, p.type_expr, scope, out, depth + 1)
        _visit_expr(ast, p.default_expr, scope, out, depth + 1)


@inline(.never)
def _visit_fn_sig(
    ast: FileAstArena,
    sig: AstFnSignature,
    owner_payload: UInt32,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int,
):
    _visit_params(ast, sig.params, owner_payload, False, scope, out, depth)
    _visit_params(ast, sig.args, owner_payload, True, scope, out, depth)
    var caps = ast.view_captures(sig.captures)
    for i in range(len(caps)):
        _push_local_span(
            out,
            caps[i].name_span,
            SpatialNodeKind.param_name,
            owner_payload,
            UInt32(0x4000_0000) | UInt32(i),
            scope,
        )
    _visit_expr(ast, sig.error_type, scope, out, depth + 1)
    _visit_expr(ast, sig.abi_expr, scope, out, depth + 1)
    _visit_expr(ast, sig.origin_set_expr, scope, out, depth + 1)
    _visit_expr(ast, sig.return_type, scope, out, depth + 1)
    var ws = ast.view_constraints(sig.where_clauses)
    for i in range(len(ws)):
        _visit_expr(ast, ws[i].condition, scope, out, depth + 1)
        _visit_expr(ast, ws[i].else_msg_expr, scope, out, depth + 1)
    var accs = ast.view_access_specs(sig.access_specs)
    for i in range(len(accs)):
        _visit_expr(ast, accs[i].origin_expr, scope, out, depth + 1)


@inline(.never)
def _visit_call_args(
    ast: FileAstArena,
    call_eid: ExprId,
    args_span: SliceSpan,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int,
):
    var av = ast.view_call_args(args_span)
    for i in range(len(av)):
        var a = av[i]
        _push_local_span(
            out,
            a.keyword_span,
            SpatialNodeKind.kwarg_name,
            call_eid.raw,
            UInt32(i),
            scope,
        )
        _visit_expr(ast, a.value, scope, out, depth + 1)


@inline(.never)
def _visit_expr_list(
    ast: FileAstArena,
    span: SliceSpan,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int,
):
    var ev = ast.view_expr_ids(span)
    for i in range(len(ev)):
        _visit_expr(ast, ev[i], scope, out, depth + 1)


@inline(.never)
def _visit_expr(
    ast: FileAstArena,
    eid: ExprId,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int = 0,
):
    if depth > 128 or not eid.is_valid() or Int(eid.raw) >= len(ast.exprs):
        return
    var node = ast.get_expr(eid)
    if node.span.file.is_valid():
        _push_raw(
            out,
            node.span.start_byte,
            node.span.end_byte,
            SpatialNodeKind.expr,
            eid.raw,
            0,
            scope,
        )
    match node.kind:
        case .paren(inner):
            _visit_expr(ast, inner, scope, out, depth + 1)
        case .tuple_lit(sp) | .list_lit(sp):
            _visit_expr_list(ast, sp, scope, out, depth)
        case .dict_lit(sp) | .set_init_lit(sp):
            var ev = ast.view_dict_entries(sp)
            for i in range(len(ev)):
                _visit_expr(ast, ev[i].key, scope, out, depth + 1)
                _visit_expr(ast, ev[i].value, scope, out, depth + 1)
        case .slice_lit(a, b, c):
            _visit_expr(ast, a, scope, out, depth + 1)
            _visit_expr(ast, b, scope, out, depth + 1)
            _visit_expr(ast, c, scope, out, depth + 1)
        case .list_comp(e, cs) | .set_comp(e, cs):
            _visit_expr(ast, e, scope, out, depth + 1)
            var cls = ast.view_comp_clauses(cs)
            for i in range(len(cls)):
                if cls[i].is_for:
                    _visit_pattern_binds(ast, cls[i].target, scope, out)
                _visit_expr(ast, cls[i].target, scope, out, depth + 1)
                _visit_expr(ast, cls[i].expr, scope, out, depth + 1)
        case .dict_comp(k, v, cs):
            _visit_expr(ast, k, scope, out, depth + 1)
            _visit_expr(ast, v, scope, out, depth + 1)
            var cls = ast.view_comp_clauses(cs)
            for i in range(len(cls)):
                if cls[i].is_for:
                    _visit_pattern_binds(ast, cls[i].target, scope, out)
                _visit_expr(ast, cls[i].target, scope, out, depth + 1)
                _visit_expr(ast, cls[i].expr, scope, out, depth + 1)
        case .tstring_lit(parts, _):
            var ps = ast.view_interp_parts(parts)
            for i in range(len(ps)):
                if ps[i].is_expr:
                    _visit_expr(ast, ps[i].expr, scope, out, depth + 1)
        case .attr_ref(base, msym, _):
            _visit_expr(ast, base, scope, out, depth + 1)
            var am = ast.get_attr_span_meta(eid)
            if am.member_span.is_valid():
                _push_raw(
                    out,
                    am.member_span.start,
                    am.member_span.end,
                    SpatialNodeKind.attr_member,
                    eid.raw,
                    msym,
                    scope,
                )
            elif am.is_valid():
                # Partial `foo.<cursor>`: emit a point entry immediately after `.`
                _push_raw(
                    out,
                    am.dot_byte + 1,
                    am.dot_byte + 1,
                    SpatialNodeKind.attr_member,
                    eid.raw,
                    msym,
                    scope,
                )
        case .inferred_attr_ref(msym, _):
            var am = ast.get_attr_span_meta(eid)
            if am.member_span.is_valid():
                _push_raw(
                    out,
                    am.member_span.start,
                    am.member_span.end,
                    SpatialNodeKind.attr_member,
                    eid.raw,
                    msym,
                    scope,
                )
            elif am.is_valid():
                _push_raw(
                    out,
                    am.dot_byte + 1,
                    am.dot_byte + 1,
                    SpatialNodeKind.attr_member,
                    eid.raw,
                    msym,
                    scope,
                )
        case .call(callee, args_sp) | .subscript(callee, args_sp):
            _visit_expr(ast, callee, scope, out, depth + 1)
            var cd = ast.get_call_delim_meta(eid)
            if cd.is_valid():
                var d_end = (
                    cd.close_byte + 1 if cd.is_closed() else node.span.end_byte
                )
                if d_end < cd.open_byte:
                    d_end = cd.open_byte
                _push_raw(
                    out,
                    cd.open_byte,
                    d_end,
                    SpatialNodeKind.call_delim,
                    eid.raw,
                    cd.close_byte,
                    scope,
                )
            _visit_call_args(ast, eid, args_sp, scope, out, depth)
        case .magic_call(_, args_sp):
            var cd = ast.get_call_delim_meta(eid)
            if cd.is_valid():
                var d_end = (
                    cd.close_byte + 1 if cd.is_closed() else node.span.end_byte
                )
                if d_end < cd.open_byte:
                    d_end = cd.open_byte
                _push_raw(
                    out,
                    cd.open_byte,
                    d_end,
                    SpatialNodeKind.call_delim,
                    eid.raw,
                    cd.close_byte,
                    scope,
                )
            _visit_call_args(ast, eid, args_sp, scope, out, depth)
        case .unary_op(_, x):
            _visit_expr(ast, x, scope, out, depth + 1)
        case .binary_op(_, a, b):
            _visit_expr(ast, a, scope, out, depth + 1)
            _visit_expr(ast, b, scope, out, depth + 1)
        case .chained_cmp(ops_sp, _):
            _visit_expr_list(ast, ops_sp, scope, out, depth)
        case .if_else(a, b, c):
            _visit_expr(ast, a, scope, out, depth + 1)
            _visit_expr(ast, b, scope, out, depth + 1)
            _visit_expr(ast, c, scope, out, depth + 1)
        case .fn_type(sig_idx):
            _visit_fn_sig(
                ast, ast.get_fn_sig(sig_idx), eid.raw, scope, out, depth
            )
        case .generator_type(pspan, body_t):
            _visit_params(ast, pspan, eid.raw, False, scope, out, depth)
            _visit_expr(ast, body_t, scope, out, depth + 1)
        case .lambda_expr(sig_idx, body_e):
            _visit_fn_sig(
                ast, ast.get_fn_sig(sig_idx), eid.raw, scope, out, depth
            )
            _visit_expr(ast, body_e, scope, out, depth + 1)
        case _:
            pass


@inline(.never)
def _visit_cond_clauses(
    ast: FileAstArena,
    span: SliceSpan,
    scope: ScopeId,
    mut out: List[_RawSpatialItem],
    depth: Int,
):
    var cls = ast.view_cond_clauses(span)
    for i in range(len(cls)):
        if cls[i].is_pattern:
            _visit_pattern_binds(ast, cls[i].pattern, scope, out)
            _visit_expr(ast, cls[i].pattern, scope, out, depth + 1)
        _visit_expr(ast, cls[i].expr, scope, out, depth + 1)


@inline(.never)
def _visit_stmt_list(
    ast: FileAstArena,
    span: SliceSpan,
    parent_scope: ScopeId,
    stmt_scopes: Dict[UInt64, ScopeId],
    mut out: List[_RawSpatialItem],
    depth: Int,
):
    if depth > 64 or span.is_empty():
        return
    var sids = ast.view_stmt_ids(span)
    for i in range(len(sids)):
        _visit_stmt(ast, sids[i], parent_scope, stmt_scopes, out, depth + 1)


@inline(.never)
def _visit_stmt(
    ast: FileAstArena,
    sid: StmtId,
    parent_scope: ScopeId,
    stmt_scopes: Dict[UInt64, ScopeId],
    mut out: List[_RawSpatialItem],
    depth: Int = 0,
):
    if depth > 64 or not sid.is_valid() or Int(sid.raw) >= len(ast.stmts):
        return
    var scope = parent_scope
    if ast.file_id.is_valid():
        if case .some(sc) = stmt_scopes.find(p3_stmt_key(ast.file_id, sid)):
            if sc.is_valid():
                scope = sc
    var node = ast.get_stmt(sid)
    if node.span.file.is_valid():
        _push_raw(
            out,
            node.span.start_byte,
            node.span.end_byte,
            SpatialNodeKind.stmt,
            sid.raw,
            0,
            scope,
        )
    match node.kind:
        case .def_decl(idx):
            ref d = ast.get_def_decl(idx)
            _visit_expr_list(ast, d.decorators, scope, out, depth)
            _push_local_span(
                out,
                d.name_span,
                SpatialNodeKind.decl_name,
                sid.raw,
                d.name_sym,
                scope,
            )
            _visit_fn_sig(ast, d.sig, sid.raw, scope, out, depth)
            _visit_stmt_list(ast, d.body, scope, stmt_scopes, out, depth)
        case .type_decl(idx):
            ref d = ast.get_type_decl(idx)
            _visit_expr_list(ast, d.decorators, scope, out, depth)
            _push_local_span(
                out,
                d.name_span,
                SpatialNodeKind.decl_name,
                sid.raw,
                d.name_sym,
                scope,
            )
            _visit_expr(ast, d.target_expr, scope, out, depth + 1)
            _visit_params(ast, d.params, sid.raw, False, scope, out, depth)
            var cs = ast.view_conformances(d.conformances)
            for ci in range(len(cs)):
                _visit_expr(ast, cs[ci].trait_expr, scope, out, depth + 1)
                _visit_expr(ast, cs[ci].where_cond, scope, out, depth + 1)
                _visit_expr(ast, cs[ci].else_msg_expr, scope, out, depth + 1)
            var ws = ast.view_constraints(d.where_clauses)
            for wi in range(len(ws)):
                _visit_expr(ast, ws[wi].condition, scope, out, depth + 1)
                _visit_expr(ast, ws[wi].else_msg_expr, scope, out, depth + 1)
            _visit_stmt_list(ast, d.body, scope, stmt_scopes, out, depth)
        case .enum_case_decl(name_sym, payloads, _, _):
            _push_local_span(
                out,
                ast.stmt_name_span(sid),
                SpatialNodeKind.decl_name,
                sid.raw,
                name_sym,
                scope,
            )
            _visit_expr_list(ast, payloads, scope, out, depth)
        case .comptime_decl(idx):
            ref d = ast.get_comptime_decl(idx)
            _visit_expr_list(ast, d.decorators, scope, out, depth)
            _push_local_span(
                out,
                d.name_span,
                SpatialNodeKind.decl_name,
                sid.raw,
                d.name_sym,
                scope,
            )
            _visit_pattern_binds(ast, d.target_expr, scope, out)
            _visit_expr(ast, d.target_expr, scope, out, depth + 1)
            _visit_params(ast, d.params, sid.raw, False, scope, out, depth)
            _visit_expr(ast, d.type_ann, scope, out, depth + 1)
            var ws = ast.view_constraints(d.where_clauses)
            for wi in range(len(ws)):
                _visit_expr(ast, ws[wi].condition, scope, out, depth + 1)
                _visit_expr(ast, ws[wi].else_msg_expr, scope, out, depth + 1)
            _visit_expr(ast, d.init_expr, scope, out, depth + 1)
        case .var_decl(decs, tgt, ty, init_e, _):
            _visit_expr_list(ast, decs, scope, out, depth)
            _visit_pattern_binds(ast, tgt, scope, out)
            _visit_expr(ast, tgt, scope, out, depth + 1)
            _visit_expr(ast, ty, scope, out, depth + 1)
            _visit_expr(ast, init_e, scope, out, depth + 1)
        case .import_stmt(decs, items_sp, _):
            _visit_expr_list(ast, decs, scope, out, depth)
            var items = ast.view_import_items(items_sp)
            for ii in range(len(items)):
                var it = items[ii]
                var item_pool_idx = items_sp.start + UInt32(ii)
                var seg_spans = ast.view_local_spans(it.segment_spans)
                for si in range(len(seg_spans)):
                    _push_local_span(
                        out,
                        seg_spans[si],
                        SpatialNodeKind.import_seg,
                        item_pool_idx,
                        UInt32(si),
                        scope,
                    )
                _push_local_span(
                    out,
                    it.name_span,
                    SpatialNodeKind.import_seg,
                    item_pool_idx,
                    UInt32(0x8000_0000),
                    scope,
                )
                _push_local_span(
                    out,
                    it.as_span,
                    SpatialNodeKind.import_seg,
                    item_pool_idx,
                    UInt32(0x8000_0001),
                    scope,
                )
        case .mlir_region_decl(_, args_sp, body_sp):
            _visit_call_args(ast, ExprId.INVALID, args_sp, scope, out, depth)
            _visit_stmt_list(ast, body_sp, scope, stmt_scopes, out, depth)
        case .if_stmt(arms_sp, else_sp, _):
            var arms = ast.view_if_arms(arms_sp)
            for ai in range(len(arms)):
                _visit_cond_clauses(ast, arms[ai].clauses, scope, out, depth)
                _visit_stmt_list(
                    ast, arms[ai].body, scope, stmt_scopes, out, depth
                )
            _visit_stmt_list(ast, else_sp, scope, stmt_scopes, out, depth)
        case .guard_stmt(clauses_sp, else_sp, _):
            _visit_cond_clauses(ast, clauses_sp, scope, out, depth)
            _visit_stmt_list(ast, else_sp, scope, stmt_scopes, out, depth)
        case .match_stmt(subj, cases_sp, _):
            _visit_expr(ast, subj, scope, out, depth + 1)
            var cs = ast.view_match_cases(cases_sp)
            for ci in range(len(cs)):
                _visit_pattern_binds(ast, cs[ci].pattern, scope, out)
                _visit_expr(ast, cs[ci].pattern, scope, out, depth + 1)
                _visit_expr(ast, cs[ci].guard_expr, scope, out, depth + 1)
                _visit_stmt_list(
                    ast, cs[ci].body, scope, stmt_scopes, out, depth
                )
        case .for_stmt(tgt, it, body_sp, else_sp, _):
            _visit_pattern_binds(ast, tgt, scope, out)
            _visit_expr(ast, tgt, scope, out, depth + 1)
            _visit_expr(ast, it, scope, out, depth + 1)
            _visit_stmt_list(ast, body_sp, scope, stmt_scopes, out, depth)
            _visit_stmt_list(ast, else_sp, scope, stmt_scopes, out, depth)
        case .while_stmt(clauses_sp, body_sp, else_sp):
            _visit_cond_clauses(ast, clauses_sp, scope, out, depth)
            _visit_stmt_list(ast, body_sp, scope, stmt_scopes, out, depth)
            _visit_stmt_list(ast, else_sp, scope, stmt_scopes, out, depth)
        case .try_stmt(body_sp, excepts_sp, else_sp, finally_sp):
            _visit_stmt_list(ast, body_sp, scope, stmt_scopes, out, depth)
            var exs = ast.view_excepts(excepts_sp)
            for ei in range(len(exs)):
                _visit_expr(ast, exs[ei].type_expr, scope, out, depth + 1)
                _visit_pattern_binds(ast, exs[ei].target_expr, scope, out)
                _visit_expr(ast, exs[ei].target_expr, scope, out, depth + 1)
                _visit_stmt_list(
                    ast, exs[ei].body, scope, stmt_scopes, out, depth
                )
            _visit_stmt_list(ast, else_sp, scope, stmt_scopes, out, depth)
            _visit_stmt_list(ast, finally_sp, scope, stmt_scopes, out, depth)
        case .with_stmt(items_sp, body_sp):
            var ws = ast.view_with_items(items_sp)
            for wi in range(len(ws)):
                _visit_expr(ast, ws[wi].context_expr, scope, out, depth + 1)
                _visit_pattern_binds(ast, ws[wi].target_expr, scope, out)
                _visit_expr(ast, ws[wi].target_expr, scope, out, depth + 1)
            _visit_stmt_list(ast, body_sp, scope, stmt_scopes, out, depth)
        case (
            .return_stmt(e)
            | .raise_stmt(e)
            | .del_stmt(e)
            | .yield_stmt(e)
            | .expr_stmt(e)
        ):
            _visit_expr(ast, e, scope, out, depth + 1)
        case .assert_stmt(c, m, _):
            _visit_expr(ast, c, scope, out, depth + 1)
            _visit_expr(ast, m, scope, out, depth + 1)
        case _:
            pass


struct SpatialSpanIndex(Copyable, Movable):
    """Laminar pre-order byte-span tree supporting O(log N + depth) cursor stack queries.
    """

    var file_id: FileId
    var entries: List[SpatialEntry]

    def __init__(out self, file_id: FileId = FileId.INVALID):
        self.file_id = file_id
        self.entries = List[SpatialEntry]()

    def __init__(out self, *, copy: Self):
        self.file_id = copy.file_id
        self.entries = copy.entries.copy()

    def count(self) -> Int:
        return len(self.entries)

    @staticmethod
    @inline(.never)
    def build(
        ast: FileAstArena,
        stmt_scopes: Dict[UInt64, ScopeId] = Dict[UInt64, ScopeId](),
        default_scope: ScopeId = ScopeId.INVALID,
    ) -> SpatialSpanIndex:
        """Build a laminar `(start_byte ASC, end_byte DESC)` `SpatialSpanIndex` in
        a single pre-order DFS + O(N log N) sort + O(N) monotonic-stack parent pass.
        """
        var raw = List[_RawSpatialItem]()
        _visit_stmt_list(
            ast, ast.module_stmts, default_scope, stmt_scopes, raw, 0
        )
        _sort_raw_spatial_items(raw)

        var idx = SpatialSpanIndex(file_id=ast.file_id)
        var n = len(raw)
        idx.entries = List[SpatialEntry](capacity=n)
        var stack = List[UInt32]()
        for i in range(n):
            var e = raw[i].entry
            while len(stack) > 0:
                var top = stack[len(stack) - 1]
                var pe = idx.entries[Int(top)]
                if pe.start_byte <= e.start_byte and e.end_byte <= pe.end_byte:
                    break
                _ = stack.pop()
            if len(stack) > 0:
                e.parent_idx = stack[len(stack) - 1]
            else:
                e.parent_idx = SpatialEntry.ROOT_PARENT
            idx.entries.append(e)
            stack.append(UInt32(i))
        return idx^

    def _upper_bound_start(self, byte_offset: UInt32) -> Int:
        """Return the index of the last entry with `start_byte <= byte_offset`, or `-1`.
        """
        var lo = 0
        var hi = len(self.entries)
        while lo < hi:
            var mid = lo + ((hi - lo) >> 1)
            if self.entries[mid].start_byte <= byte_offset:
                lo = mid + 1
            else:
                hi = mid
        return lo - 1

    def _find_innermost_at(
        self, byte_offset: UInt32, allow_zero_width: Bool
    ) -> Int:
        """Locate the innermost entry containing `byte_offset` in O(log N + depth).
        """
        var pos = self._upper_bound_start(byte_offset)
        if pos < 0:
            return -1
        # Check same-start zero-width entries first when `allow_zero_width` (e.g. `foo.<cursor>`)
        var cur = pos
        while cur >= 0 and self.entries[cur].start_byte == byte_offset:
            var e = self.entries[cur]
            if allow_zero_width and e.start_byte == e.end_byte:
                return cur
            if e.contains_half_open(byte_offset):
                return cur
            cur -= 1
        # Climb from `pos` via `parent_idx` to find innermost enclosing ancestor
        var walk = UInt32(pos)
        while walk != SpatialEntry.ROOT_PARENT and Int(walk) < len(
            self.entries
        ):
            var e = self.entries[Int(walk)]
            if e.contains_half_open(byte_offset):
                return Int(walk)
            walk = e.parent_idx
        return -1

    def _build_chain(self, leaf_idx: Int) -> List[UInt32]:
        var out = List[UInt32]()
        if leaf_idx < 0 or leaf_idx >= len(self.entries):
            return out^
        var cur = UInt32(leaf_idx)
        var guard_steps = 0
        while (
            cur != SpatialEntry.ROOT_PARENT
            and Int(cur) < len(self.entries)
            and guard_steps <= len(self.entries)
        ):
            out.append(cur)
            cur = self.entries[Int(cur)].parent_idx
            guard_steps += 1
        return out^

    @inline(.never)
    def stack_at(self, byte_offset: UInt32) -> List[UInt32]:
        """Return entry indices enclosing `byte_offset` ordered innermost -> outermost
        in O(log N + depth), with trailing-edge `byte_offset - 1` retry for
        `foo|<cursor>` and `foo.<cursor>`."""
        if len(self.entries) == 0:
            return List[UInt32]()

        var direct = self._find_innermost_at(byte_offset, allow_zero_width=True)
        # Immediate zero-width point hit (e.g. partial `foo.<cursor>` attr_member) wins!
        if direct >= 0:
            var de = self.entries[direct]
            if de.start_byte == byte_offset and de.end_byte == byte_offset:
                return self._build_chain(direct)

        if byte_offset > 0:
            var trail = self._find_innermost_at(
                byte_offset - 1, allow_zero_width=False
            )
            if trail >= 0:
                var te = self.entries[trail]
                if te.end_byte == byte_offset:
                    if direct < 0:
                        return self._build_chain(trail)
                    var de = self.entries[direct]
                    if te.width() < de.width() or (
                        te.width() == de.width()
                        and _kind_order_rank(te.kind)
                        > _kind_order_rank(de.kind)
                    ):
                        return self._build_chain(trail)
                elif direct < 0:
                    return self._build_chain(trail)

        return self._build_chain(direct)
