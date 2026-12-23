"""Immutable `FileSnapshot` with `FileLineIndex`, `FileAstArena`, imports, mentions, and `interface_fingerprint`."""

from std.collections import List, Set
from mo_check.diag.engine import DiagnosticEngine, DiagnosticRecord
from mo_check.ir.ids import ExprId, FileId, SliceSpan, StmtId
from mo_check.ir.interner import StringInterner
from mo_check.ir.line_index import FileLineIndex
from mo_check.ir.sync import CancelToken
from mo_check.syntax.ast import (
    AstArgConvention,
    AstArgUnpackStyle,
    AstBinaryOp,
    AstCaptureConv,
    AstFnSignature,
    AstMagicKind,
    AstParamSpec,
    AstPassingKind,
    AstTypeDeclKind,
    AstUnaryOp,
    FileAstArena,
)
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH, parse_tokens

comptime _FNV1A_OFFSET: UInt64 = 14695981039346656037
comptime _FNV1A_PRIME: UInt64 = 1099511628211


@always_inline
def _mix_u64(h: UInt64, v: UInt64) -> UInt64:
    return (h ^ v) * _FNV1A_PRIME


@always_inline
def _mix_bool(h: UInt64, b: Bool) -> UInt64:
    return _mix_u64(h, UInt64(1) if b else UInt64(0))


def _mix_str(h_in: UInt64, s: StringSpan[_]) -> UInt64:
    var h = _mix_u64(h_in, UInt64(s.byte_length()))
    var bs = s.as_bytes()
    for i in range(len(bs)):
        h = (h ^ UInt64(bs[i])) * _FNV1A_PRIME
    return _mix_u64(h, UInt64(0xFF))


def _mix_sym(h: UInt64, sym: UInt32, interner: StringInterner) -> UInt64:
    if sym == 0:
        return _mix_u64(h, UInt64(0xDEAD_0000))
    return _mix_str(h, interner.resolve_ref(sym))


def _conv_tag(c: AstArgConvention) -> UInt64:
    match c:
        case .unspecified:
            return 0
        case .imm:
            return 1
        case .read_deprecated:
            return 2
        case .mut:
            return 3
        case .owned_var:
            return 4
        case .out:
            return 5
        case .deinit_arg:
            return 6
        case .ref_arg:
            return 7


def _passing_tag(p: AstPassingKind) -> UInt64:
    match p:
        case .infer_only:
            return 0
        case .pos_only:
            return 1
        case .pos_or_kw:
            return 2
        case .kw_only:
            return 3
        case .variadic_pos:
            return 4
        case .variadic_pack:
            return 5
        case .variadic_kw:
            return 6


def _cap_conv_tag(c: AstCaptureConv) -> UInt64:
    match c:
        case .unspecified:
            return 0
        case .imm:
            return 1
        case .read_deprecated:
            return 2
        case .mut:
            return 3
        case .var_copy:
            return 4
        case .var_move:
            return 5
        case .ref_cap:
            return 6


def _unpack_tag(u: AstArgUnpackStyle) -> UInt64:
    match u:
        case .positional:
            return 0
        case .keyword:
            return 1
        case .star:
            return 2
        case .star_star:
            return 3


def _type_decl_kind_tag(k: AstTypeDeclKind) -> UInt64:
    match k:
        case .struct_decl:
            return 1
        case .enum_decl:
            return 2
        case .union_decl:
            return 3
        case .trait_decl:
            return 4
        case .extension_decl:
            return 5


def _unary_op_tag(op: AstUnaryOp) -> UInt64:
    match op:
        case .neg:
            return 1
        case .pos:
            return 2
        case .invert:
            return 3
        case .unpack_star:
            return 4
        case .unpack_star_star:
            return 5
        case .bool_not:
            return 6
        case .await_expr:
            return 7
        case .transfer_caret:
            return 8
        case .var_pat:
            return 9
        case .ref_pat:
            return 10
        case .prefix_eq:
            return 11
        case .comptime_expr:
            return 12


def _binary_op_tag(op: AstBinaryOp) -> UInt64:
    match op:
        case .add:
            return 1
        case .sub:
            return 2
        case .mul:
            return 3
        case .matmul:
            return 4
        case .true_div:
            return 5
        case .floor_div:
            return 6
        case .mod:
            return 7
        case .pow:
            return 8
        case .bit_or:
            return 9
        case .bit_xor:
            return 10
        case .bit_and:
            return 11
        case .lshift:
            return 12
        case .rshift:
            return 13
        case .bool_or:
            return 14
        case .bool_and:
            return 15
        case .cmp_lt:
            return 16
        case .cmp_le:
            return 17
        case .cmp_gt:
            return 18
        case .cmp_ge:
            return 19
        case .cmp_eq:
            return 20
        case .cmp_ne:
            return 21
        case .cmp_in:
            return 22
        case .cmp_not_in:
            return 23
        case .cmp_is:
            return 24
        case .cmp_is_not:
            return 25
        case .walrus:
            return 26
        case .as_pat:
            return 27
        case .type_pat:
            return 28
        case .assign:
            return 29
        case .aug_add:
            return 30
        case .aug_sub:
            return 31
        case .aug_mul:
            return 32
        case .aug_matmul:
            return 33
        case .aug_true_div:
            return 34
        case .aug_floor_div:
            return 35
        case .aug_mod:
            return 36
        case .aug_pow:
            return 37
        case .aug_bit_or:
            return 38
        case .aug_bit_xor:
            return 39
        case .aug_bit_and:
            return 40
        case .aug_lshift:
            return 41
        case .aug_rshift:
            return 42


def _magic_kind_tag(mk: AstMagicKind) -> UInt64:
    match mk:
        case .magic_origin_of:
            return 1
        case .magic_type_of:
            return 2
        case .magic_conforms_to:
            return 3
        case .get_mvalue_as_litref:
            return 4
        case .get_litref_as_mvalue:
            return 5
        case .get_address_as_uninit_lvalue:
            return 6
        case .get_address_as_owned_value:
            return 7
        case .functions_in_module:
            return 8
        case .get_current_function_name:
            return 9
        case .struct_field_ref:
            return 10
        case .is_run_in_comptime_interpreter:
            return 11


@inline(.never)
def _hash_expr_list(
    h_in: UInt64,
    span: SliceSpan,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    var items = ast.view_expr_ids(span)
    var h = _mix_u64(h_in, UInt64(len(items)))
    for i in range(len(items)):
        h = _hash_expr(h, items[i], ast, interner, depth + 1)
    return h


@inline(.never)
def _hash_call_args(
    h_in: UInt64,
    span: SliceSpan,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    var args = ast.view_call_args(span)
    var h = _mix_u64(h_in, UInt64(len(args)))
    for i in range(len(args)):
        h = _mix_sym(h, args[i].keyword_sym, interner)
        h = _mix_u64(h, _unpack_tag(args[i].unpack_style))
        h = _hash_expr(h, args[i].value, ast, interner, depth + 1)
    return h


@inline(.never)
def _hash_params(
    h_in: UInt64,
    span: SliceSpan,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    var params = ast.view_params(span)
    var h = _mix_u64(h_in, UInt64(len(params)))
    for i in range(len(params)):
        var p = params[i]
        h = _mix_sym(h, p.name_sym, interner)
        h = _mix_u64(h, _conv_tag(p.convention))
        h = _hash_expr(h, p.ref_origin_expr, ast, interner, depth + 1)
        h = _mix_u64(h, _passing_tag(p.passing))
        h = _hash_expr(h, p.type_expr, ast, interner, depth + 1)
        h = _hash_expr(h, p.default_expr, ast, interner, depth + 1)
    return h


@inline(.never)
def _hash_constraints(
    h_in: UInt64,
    span: SliceSpan,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    var ws = ast.view_constraints(span)
    var h = _mix_u64(h_in, UInt64(len(ws)))
    for i in range(len(ws)):
        h = _hash_expr(h, ws[i].condition, ast, interner, depth + 1)
        h = _hash_expr(h, ws[i].else_msg_expr, ast, interner, depth + 1)
    return h


@inline(.never)
def _hash_fn_sig(
    h_in: UInt64,
    sig: AstFnSignature,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    var h = _mix_u64(h_in, UInt64(0x5160_0001))
    h = _hash_params(h, sig.params, ast, interner, depth + 1)
    h = _hash_params(h, sig.args, ast, interner, depth + 1)
    var caps = ast.view_captures(sig.captures)
    h = _mix_u64(h, UInt64(len(caps)))
    for i in range(len(caps)):
        h = _mix_sym(h, caps[i].name_sym, interner)
        h = _mix_u64(h, _cap_conv_tag(caps[i].convention))
    h = _mix_bool(h, sig.has_capture_list)
    h = _mix_u64(h, _cap_conv_tag(sig.default_capture))
    h = _mix_bool(h, sig.is_async)
    h = _mix_bool(h, sig.is_unprefixed_async)
    h = _mix_bool(h, sig.is_raising)
    h = _hash_expr(h, sig.error_type, ast, interner, depth + 1)
    h = _mix_bool(h, sig.is_thin)
    h = _mix_sym(h, sig.abi_sym, interner)
    h = _hash_expr(h, sig.abi_expr, ast, interner, depth + 1)
    h = _hash_expr(h, sig.origin_set_expr, ast, interner, depth + 1)
    h = _hash_expr(h, sig.return_type, ast, interner, depth + 1)
    h = _hash_constraints(h, sig.where_clauses, ast, interner, depth + 1)
    h = _mix_u64(h, UInt64(sig.nested_origin_access))
    var accs = ast.view_access_specs(sig.access_specs)
    h = _mix_u64(h, UInt64(len(accs)))
    for i in range(len(accs)):
        h = _mix_u64(h, UInt64(accs[i].kind))
        h = _hash_expr(h, accs[i].origin_expr, ast, interner, depth + 1)
    return h


@inline(.never)
def _hash_expr(
    h_in: UInt64,
    eid: ExprId,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    if not eid.is_valid() or Int(eid.raw) >= len(ast.exprs):
        return _mix_u64(h_in, UInt64(0xE000_0000))
    if depth > 64:
        return _mix_u64(h_in, UInt64(0xE000_FFFF))

    var h = h_in
    match ast.expr_kind(eid):
        case .int_lit(v, ovf, txt_sym):
            h = _mix_u64(h, 1)
            h = _mix_u64(h, v)
            h = _mix_bool(h, ovf)
            return _mix_sym(h, txt_sym, interner)
        case .float_lit(txt_sym):
            return _mix_sym(_mix_u64(h, 2), txt_sym, interner)
        case .bool_lit(b):
            return _mix_bool(_mix_u64(h, 3), b)
        case .none_lit():
            return _mix_u64(h, 4)
        case .self_type_lit():
            return _mix_u64(h, 5)
        case .discard_lit():
            return _mix_u64(h, 6)
        case .ellipsis_lit():
            return _mix_u64(h, 7)
        case .string_lit(syms_span, is_b):
            h = _mix_bool(_mix_u64(h, 8), is_b)
            var syms = ast.view_syms(syms_span)
            h = _mix_u64(h, UInt64(len(syms)))
            for i in range(len(syms)):
                h = _mix_sym(h, syms[i], interner)
            return h
        case .tstring_lit(parts_span, is_f):
            h = _mix_bool(_mix_u64(h, 9), is_f)
            var ps = ast.view_interp_parts(parts_span)
            h = _mix_u64(h, UInt64(len(ps)))
            for i in range(len(ps)):
                h = _mix_bool(h, ps[i].is_expr)
                if ps[i].is_expr:
                    h = _hash_expr(h, ps[i].expr, ast, interner, depth + 1)
                else:
                    h = _mix_sym(h, ps[i].literal_sym, interner)
            return h
        case .decl_ref(sym, is_esc):
            return _mix_bool(_mix_sym(_mix_u64(h, 10), sym, interner), is_esc)
        case .paren(inner):
            return _hash_expr(_mix_u64(h, 11), inner, ast, interner, depth + 1)
        case .tuple_lit(sp):
            return _hash_expr_list(_mix_u64(h, 12), sp, ast, interner, depth)
        case .list_lit(sp):
            return _hash_expr_list(_mix_u64(h, 13), sp, ast, interner, depth)
        case .dict_lit(sp):
            h = _mix_u64(h, 14)
            var ents = ast.view_dict_entries(sp)
            h = _mix_u64(h, UInt64(len(ents)))
            for i in range(len(ents)):
                h = _mix_bool(h, ents[i].is_kw_field)
                h = _mix_bool(h, ents[i].is_unpack)
                h = _hash_expr(h, ents[i].key, ast, interner, depth + 1)
                h = _hash_expr(h, ents[i].value, ast, interner, depth + 1)
            return h
        case .set_init_lit(sp):
            h = _mix_u64(h, 15)
            var ents = ast.view_dict_entries(sp)
            h = _mix_u64(h, UInt64(len(ents)))
            for i in range(len(ents)):
                h = _mix_bool(h, ents[i].is_kw_field)
                h = _mix_bool(h, ents[i].is_unpack)
                h = _hash_expr(h, ents[i].key, ast, interner, depth + 1)
                h = _hash_expr(h, ents[i].value, ast, interner, depth + 1)
            return h
        case .slice_lit(a, b, c):
            h = _mix_u64(h, 16)
            h = _hash_expr(h, a, ast, interner, depth + 1)
            h = _hash_expr(h, b, ast, interner, depth + 1)
            return _hash_expr(h, c, ast, interner, depth + 1)
        case .list_comp(e, cs) | .set_comp(e, cs):
            h = _hash_expr(_mix_u64(h, 17), e, ast, interner, depth + 1)
            var cls = ast.view_comp_clauses(cs)
            h = _mix_u64(h, UInt64(len(cls)))
            for i in range(len(cls)):
                h = _mix_bool(h, cls[i].is_for)
                h = _hash_expr(h, cls[i].target, ast, interner, depth + 1)
                h = _hash_expr(h, cls[i].expr, ast, interner, depth + 1)
            return h
        case .dict_comp(k, v, cs):
            h = _hash_expr(_mix_u64(h, 18), k, ast, interner, depth + 1)
            h = _hash_expr(h, v, ast, interner, depth + 1)
            var cls = ast.view_comp_clauses(cs)
            h = _mix_u64(h, UInt64(len(cls)))
            for i in range(len(cls)):
                h = _mix_bool(h, cls[i].is_for)
                h = _hash_expr(h, cls[i].target, ast, interner, depth + 1)
                h = _hash_expr(h, cls[i].expr, ast, interner, depth + 1)
            return h
        case .attr_ref(base, sym, is_esc):
            h = _hash_expr(_mix_u64(h, 19), base, ast, interner, depth + 1)
            return _mix_bool(_mix_sym(h, sym, interner), is_esc)
        case .inferred_attr_ref(sym, is_esc):
            return _mix_bool(_mix_sym(_mix_u64(h, 20), sym, interner), is_esc)
        case .call(callee, args):
            h = _hash_expr(_mix_u64(h, 21), callee, ast, interner, depth + 1)
            return _hash_call_args(h, args, ast, interner, depth)
        case .subscript(base, args):
            h = _hash_expr(_mix_u64(h, 22), base, ast, interner, depth + 1)
            return _hash_call_args(h, args, ast, interner, depth)
        case .unary_op(uop, x):
            h = _mix_u64(_mix_u64(h, 23), _unary_op_tag(uop))
            return _hash_expr(h, x, ast, interner, depth + 1)
        case .binary_op(bop, a, b):
            h = _mix_u64(_mix_u64(h, 24), _binary_op_tag(bop))
            h = _hash_expr(h, a, ast, interner, depth + 1)
            return _hash_expr(h, b, ast, interner, depth + 1)
        case .chained_cmp(ops_sp, cmp_sp):
            h = _hash_expr_list(_mix_u64(h, 25), ops_sp, ast, interner, depth)
            var cmps = ast.view_cmp_ops(cmp_sp)
            h = _mix_u64(h, UInt64(len(cmps)))
            for i in range(len(cmps)):
                h = _mix_u64(h, _binary_op_tag(cmps[i].op))
            return h
        case .if_else(a, b, c):
            h = _mix_u64(h, 26)
            h = _hash_expr(h, a, ast, interner, depth + 1)
            h = _hash_expr(h, b, ast, interner, depth + 1)
            return _hash_expr(h, c, ast, interner, depth + 1)
        case .fn_type(sig_idx):
            return _hash_fn_sig(
                _mix_u64(h, 27), ast.get_fn_sig(sig_idx), ast, interner, depth
            )
        case .generator_type(pspan, body_t):
            h = _hash_params(_mix_u64(h, 28), pspan, ast, interner, depth)
            return _hash_expr(h, body_t, ast, interner, depth + 1)
        case .lambda_expr(sig_idx, body_e):
            h = _hash_fn_sig(
                _mix_u64(h, 29), ast.get_fn_sig(sig_idx), ast, interner, depth
            )
            return _hash_expr(h, body_e, ast, interner, depth + 1)
        case .magic_call(mk, args):
            h = _mix_u64(_mix_u64(h, 30), _magic_kind_tag(mk))
            return _hash_call_args(h, args, ast, interner, depth)
        case .error_expr(_):
            return _mix_u64(h, 31)


@inline(.never)
def _hash_cond_clauses(
    h_in: UInt64,
    span: SliceSpan,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    var cls = ast.view_cond_clauses(span)
    var h = _mix_u64(h_in, UInt64(len(cls)))
    for i in range(len(cls)):
        h = _mix_bool(h, cls[i].is_pattern)
        h = _hash_expr(h, cls[i].pattern, ast, interner, depth + 1)
        h = _hash_expr(h, cls[i].expr, ast, interner, depth + 1)
    return h


@inline(.never)
def _hash_interface_stmts(
    h_in: UInt64,
    stmts_span: SliceSpan,
    ast: FileAstArena,
    interner: StringInterner,
    depth: Int,
) -> UInt64:
    if depth > 32:
        return _mix_u64(h_in, UInt64(0x5700_FFFF))
    var sids = ast.view_stmt_ids(stmts_span)
    var h = h_in
    for i in range(len(sids)):
        var sid = sids[i]
        if not sid.is_valid() or Int(sid.raw) >= len(ast.stmts):
            continue
        match ast.get_stmt(sid).kind:
            case .import_stmt(decs, items_sp, is_from):
                h = _mix_bool(_mix_u64(h, 0x101), is_from)
                h = _hash_expr_list(h, decs, ast, interner, depth + 1)
                var items = ast.view_import_items(items_sp)
                h = _mix_u64(h, UInt64(len(items)))
                for ii in range(len(items)):
                    var it = items[ii]
                    h = _mix_u64(h, UInt64(it.relative_dots))
                    var segs = ast.view_syms(it.module_path)
                    h = _mix_u64(h, UInt64(len(segs)))
                    for si in range(len(segs)):
                        h = _mix_sym(h, segs[si], interner)
                    h = _mix_sym(h, it.name_sym, interner)
                    h = _mix_sym(h, it.as_sym, interner)
                    h = _mix_bool(h, it.is_wildcard)
            case .def_decl(idx):
                # Deliberately exclude `body` and `docstring_sym`!
                ref d = ast.get_def_decl(idx)
                h = _mix_u64(h, 0x102)
                h = _hash_expr_list(h, d.decorators, ast, interner, depth + 1)
                h = _mix_sym(h, d.name_sym, interner)
                h = _mix_bool(h, d.is_removed_fn_kw)
                h = _hash_fn_sig(h, d.sig, ast, interner, depth + 1)
            case .type_decl(idx):
                # Deliberately exclude `docstring_sym`; include member headers recursively.
                ref d = ast.get_type_decl(idx)
                h = _mix_u64(_mix_u64(h, 0x103), _type_decl_kind_tag(d.kind))
                h = _hash_expr_list(h, d.decorators, ast, interner, depth + 1)
                h = _mix_sym(h, d.name_sym, interner)
                h = _hash_expr(h, d.target_expr, ast, interner, depth + 1)
                h = _hash_params(h, d.params, ast, interner, depth + 1)
                var confs = ast.view_conformances(d.conformances)
                h = _mix_u64(h, UInt64(len(confs)))
                for ci in range(len(confs)):
                    h = _hash_expr(
                        h, confs[ci].trait_expr, ast, interner, depth + 1
                    )
                    h = _mix_bool(h, confs[ci].is_negated)
                    h = _hash_expr(
                        h, confs[ci].where_cond, ast, interner, depth + 1
                    )
                    h = _hash_expr(
                        h, confs[ci].else_msg_expr, ast, interner, depth + 1
                    )
                h = _hash_constraints(
                    h, d.where_clauses, ast, interner, depth + 1
                )
                h = _hash_interface_stmts(h, d.body, ast, interner, depth + 1)
            case .enum_case_decl(name_sym, payloads, has_parens, _):
                h = _mix_sym(_mix_u64(h, 0x104), name_sym, interner)
                h = _mix_bool(h, has_parens)
                h = _hash_expr_list(h, payloads, ast, interner, depth + 1)
            case .comptime_decl(idx):
                # Include `init_expr` since importers fold comptime alias values; exclude docstring.
                ref d = ast.get_comptime_decl(idx)
                h = _mix_u64(h, 0x105)
                h = _hash_expr_list(h, d.decorators, ast, interner, depth + 1)
                h = _mix_sym(h, d.name_sym, interner)
                h = _hash_expr(h, d.target_expr, ast, interner, depth + 1)
                h = _hash_params(h, d.params, ast, interner, depth + 1)
                h = _hash_expr(h, d.type_ann, ast, interner, depth + 1)
                h = _hash_constraints(
                    h, d.where_clauses, ast, interner, depth + 1
                )
                h = _hash_expr(h, d.init_expr, ast, interner, depth + 1)
            case .var_decl(decs, target, type_ann, init_expr, is_ref):
                h = _mix_bool(_mix_u64(h, 0x106), is_ref)
                h = _hash_expr_list(h, decs, ast, interner, depth + 1)
                h = _hash_expr(h, target, ast, interner, depth + 1)
                h = _hash_expr(h, type_ann, ast, interner, depth + 1)
                if not type_ann.is_valid():
                    h = _hash_expr(h, init_expr, ast, interner, depth + 1)
            case .if_stmt(arms_sp, else_sp, is_ct):
                if is_ct:
                    h = _mix_u64(h, 0x107)
                    var arms = ast.view_if_arms(arms_sp)
                    h = _mix_u64(h, UInt64(len(arms)))
                    for ai in range(len(arms)):
                        h = _hash_cond_clauses(
                            h, arms[ai].clauses, ast, interner, depth + 1
                        )
                        h = _hash_interface_stmts(
                            h, arms[ai].body, ast, interner, depth + 1
                        )
                    h = _hash_interface_stmts(
                        h, else_sp, ast, interner, depth + 1
                    )
            case .for_stmt(tgt, it, body_sp, else_sp, is_ct):
                if is_ct:
                    h = _mix_u64(h, 0x108)
                    h = _hash_expr(h, tgt, ast, interner, depth + 1)
                    h = _hash_expr(h, it, ast, interner, depth + 1)
                    h = _hash_interface_stmts(
                        h, body_sp, ast, interner, depth + 1
                    )
                    h = _hash_interface_stmts(
                        h, else_sp, ast, interner, depth + 1
                    )
            case .match_stmt(subj, cases_sp, is_ct):
                if is_ct:
                    h = _mix_u64(h, 0x109)
                    h = _hash_expr(h, subj, ast, interner, depth + 1)
                    var cases = ast.view_match_cases(cases_sp)
                    h = _mix_u64(h, UInt64(len(cases)))
                    for ci in range(len(cases)):
                        h = _hash_expr(
                            h, cases[ci].pattern, ast, interner, depth + 1
                        )
                        h = _hash_expr(
                            h, cases[ci].guard_expr, ast, interner, depth + 1
                        )
                        h = _hash_interface_stmts(
                            h, cases[ci].body, ast, interner, depth + 1
                        )
            case .guard_stmt(clauses_sp, else_sp, is_ct):
                if is_ct:
                    h = _mix_u64(h, 0x10A)
                    h = _hash_cond_clauses(
                        h, clauses_sp, ast, interner, depth + 1
                    )
                    h = _hash_interface_stmts(
                        h, else_sp, ast, interner, depth + 1
                    )
            case .error_stmt(_):
                h = _mix_u64(h, 0x10F)
            case _:
                pass
    return h


def compute_interface_fingerprint(
    ast: FileAstArena, interner: StringInterner
) -> UInt64:
    """Compute a deterministic span-independent FNV-1a fingerprint over a file's public/top-level interface.

    Body-only edits inside functions, whitespace/comment changes, and docstring
    edits produce the exact same fingerprint, whereas signature, import, field,
    conformance, enum/union case, or comptime alias edits change it.
    """
    var h = _mix_bool(_FNV1A_OFFSET, ast.has_errors)
    return _hash_interface_stmts(h, ast.module_stmts, ast, interner, 0)


@fieldwise_init
struct FileImportSpec(Copyable, Equatable, Movable):
    """Normalized import specification extracted from a `FileSnapshot`."""

    var is_from: Bool
    var relative_dots: UInt16
    var module_path: List[String]
    var name: String
    var alias_name: String
    var is_wildcard: Bool

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.is_from != rhs.is_from
            or self.relative_dots != rhs.relative_dots
            or self.name != rhs.name
            or self.alias_name != rhs.alias_name
            or self.is_wildcard != rhs.is_wildcard
            or len(self.module_path) != len(rhs.module_path)
        ):
            return False
        for i in range(len(self.module_path)):
            if self.module_path[i] != rhs.module_path[i]:
                return False
        return True


def _record_mention(
    sym: UInt32,
    interner: StringInterner,
    mut mentioned_syms: Set[UInt32],
    mut mentioned_names: Set[String],
):
    if sym == 0:
        return
    mentioned_syms.add(sym)
    mentioned_names.add(String(interner.resolve_ref(sym)))


def _record_sig_mentions(
    sig: AstFnSignature,
    ast: FileAstArena,
    interner: StringInterner,
    mut mentioned_syms: Set[UInt32],
    mut mentioned_names: Set[String],
):
    var params = ast.view_params(sig.params)
    for i in range(len(params)):
        _record_mention(
            params[i].name_sym, interner, mentioned_syms, mentioned_names
        )
    var args = ast.view_params(sig.args)
    for i in range(len(args)):
        _record_mention(
            args[i].name_sym, interner, mentioned_syms, mentioned_names
        )
    var caps = ast.view_captures(sig.captures)
    for i in range(len(caps)):
        _record_mention(
            caps[i].name_sym, interner, mentioned_syms, mentioned_names
        )


@inline(.never)
def collect_imports_and_mentions(
    ast: FileAstArena,
    interner: StringInterner,
    mut import_specs: List[FileImportSpec],
    mut mentioned_syms: Set[UInt32],
    mut mentioned_names: Set[String],
):
    """Linear O(N) pass over `ast.exprs` and `ast.stmts` collecting imports and mentioned symbols.
    """
    var n_exprs = len(ast.exprs)
    for i in range(n_exprs):
        match ast.exprs.get(UInt32(i)).kind:
            case .decl_ref(sym, _):
                _record_mention(sym, interner, mentioned_syms, mentioned_names)
            case .attr_ref(_, sym, _) | .inferred_attr_ref(sym, _):
                _record_mention(sym, interner, mentioned_syms, mentioned_names)
            case .call(_, args_sp) | .subscript(_, args_sp) | .magic_call(
                _, args_sp
            ):
                var args = ast.view_call_args(args_sp)
                for ai in range(len(args)):
                    _record_mention(
                        args[ai].keyword_sym,
                        interner,
                        mentioned_syms,
                        mentioned_names,
                    )
            case .fn_type(sig_idx) | .lambda_expr(sig_idx, _):
                _record_sig_mentions(
                    ast.get_fn_sig(sig_idx),
                    ast,
                    interner,
                    mentioned_syms,
                    mentioned_names,
                )
            case .generator_type(pspan, _):
                var ps = ast.view_params(pspan)
                for pi in range(len(ps)):
                    _record_mention(
                        ps[pi].name_sym,
                        interner,
                        mentioned_syms,
                        mentioned_names,
                    )
            case _:
                pass

    var n_stmts = len(ast.stmts)
    for i in range(n_stmts):
        match ast.stmts.get(UInt32(i)).kind:
            case .def_decl(idx):
                ref d = ast.get_def_decl(idx)
                _record_mention(
                    d.name_sym, interner, mentioned_syms, mentioned_names
                )
                _record_sig_mentions(
                    d.sig, ast, interner, mentioned_syms, mentioned_names
                )
            case .type_decl(idx):
                ref d = ast.get_type_decl(idx)
                _record_mention(
                    d.name_sym, interner, mentioned_syms, mentioned_names
                )
                var ps = ast.view_params(d.params)
                for pi in range(len(ps)):
                    _record_mention(
                        ps[pi].name_sym,
                        interner,
                        mentioned_syms,
                        mentioned_names,
                    )
            case .enum_case_decl(name_sym, _, _, _):
                _record_mention(
                    name_sym, interner, mentioned_syms, mentioned_names
                )
            case .comptime_decl(idx):
                ref d = ast.get_comptime_decl(idx)
                _record_mention(
                    d.name_sym, interner, mentioned_syms, mentioned_names
                )
                var ps = ast.view_params(d.params)
                for pi in range(len(ps)):
                    _record_mention(
                        ps[pi].name_sym,
                        interner,
                        mentioned_syms,
                        mentioned_names,
                    )
            case .import_stmt(_, items_sp, is_from):
                var items = ast.view_import_items(items_sp)
                for ii in range(len(items)):
                    var it = items[ii]
                    var seg_syms = ast.view_syms(it.module_path)
                    var mod_path = List[String](capacity=len(seg_syms))
                    for si in range(len(seg_syms)):
                        var ss = seg_syms[si]
                        _record_mention(
                            ss, interner, mentioned_syms, mentioned_names
                        )
                        mod_path.append(String(interner.resolve_ref(ss)))
                    _record_mention(
                        it.name_sym, interner, mentioned_syms, mentioned_names
                    )
                    _record_mention(
                        it.as_sym, interner, mentioned_syms, mentioned_names
                    )
                    var nm = String(
                        interner.resolve_ref(it.name_sym)
                    ) if it.name_sym != 0 else String("")
                    var al = String(
                        interner.resolve_ref(it.as_sym)
                    ) if it.as_sym != 0 else String("")
                    import_specs.append(
                        FileImportSpec(
                            is_from=is_from,
                            relative_dots=it.relative_dots,
                            module_path=mod_path^,
                            name=nm^,
                            alias_name=al^,
                            is_wildcard=it.is_wildcard,
                        )
                    )
            case .global_stmt(syms_sp) | .nonlocal_stmt(syms_sp):
                var syms = ast.view_syms(syms_sp)
                for si in range(len(syms)):
                    _record_mention(
                        syms[si], interner, mentioned_syms, mentioned_names
                    )
            case _:
                pass


struct FileSnapshot(Movable):
    """Immutable per-file parse snapshot cached as `FrozenArc[FileSnapshot]` in `VfsStore`.
    """

    var file_id: FileId
    var path: String
    var revision: UInt64
    var source: String
    var line_index: FileLineIndex
    var ast: FileAstArena
    var parse_diags: List[DiagnosticRecord]
    var import_specs: List[FileImportSpec]
    var mentioned_syms: Set[UInt32]
    var mentioned_names: Set[String]
    var interface_fingerprint: UInt64
    var was_cancelled: Bool

    def __init__(
        out self,
        file_id: FileId,
        path: String,
        revision: UInt64,
        var source: String,
        var line_index: FileLineIndex,
        var ast: FileAstArena,
        var parse_diags: List[DiagnosticRecord],
        var import_specs: List[FileImportSpec],
        var mentioned_syms: Set[UInt32],
        var mentioned_names: Set[String],
        interface_fingerprint: UInt64,
        was_cancelled: Bool,
    ):
        self.file_id = file_id
        self.path = path.copy()
        self.revision = revision
        self.source = source^
        self.line_index = line_index^
        self.ast = ast^
        self.parse_diags = parse_diags^
        self.import_specs = import_specs^
        self.mentioned_syms = mentioned_syms^
        self.mentioned_names = mentioned_names^
        self.interface_fingerprint = interface_fingerprint
        self.was_cancelled = was_cancelled

    def mentions_sym(self, sym: UInt32) -> Bool:
        return sym in self.mentioned_syms

    def mentions_name(self, name: String) -> Bool:
        return name in self.mentioned_names


def build_file_snapshot(
    file_id: FileId,
    path: String,
    revision: UInt64,
    var source: String,
    mut interner: StringInterner,
    max_expr_nesting_depth: Int = MAX_PARSE_EXPR_DEPTH,
    cancel: CancelToken = CancelToken.none(),
) -> FileSnapshot:
    """Lex, parse, index lines, extract imports/mentions, and fingerprint a source buffer.
    """
    var line_index = FileLineIndex(source)
    var diag = DiagnosticEngine()
    var stream = lex_source(file_id, source, interner, diag, cancel=cancel)
    var ast = parse_tokens(
        stream^,
        source,
        interner,
        diag,
        max_expr_nesting_depth=max_expr_nesting_depth,
        cancel=cancel,
    )
    var cancelled = ast.cancelled

    var parse_diags = List[DiagnosticRecord]()
    for i in range(len(diag.records)):
        if (
            i < len(diag.is_committed)
            and diag.is_committed[i]
            and i < len(diag.is_discarded)
            and not diag.is_discarded[i]
        ):
            parse_diags.append(diag.records[i].copy())

    var import_specs = List[FileImportSpec]()
    var mentioned_syms = Set[UInt32]()
    var mentioned_names = Set[String]()
    var fingerprint: UInt64 = 0
    if not cancelled:
        collect_imports_and_mentions(
            ast, interner, import_specs, mentioned_syms, mentioned_names
        )
        fingerprint = compute_interface_fingerprint(ast, interner)

    return FileSnapshot(
        file_id=file_id,
        path=path,
        revision=revision,
        source=source^,
        line_index=line_index^,
        ast=ast^,
        parse_diags=parse_diags^,
        import_specs=import_specs^,
        mentioned_syms=mentioned_syms^,
        mentioned_names=mentioned_names^,
        interface_fingerprint=fingerprint,
        was_cancelled=cancelled,
    )
