"""`where` clause validation, parametric `Bool` alias expansion, specialization
checks, and address-space triviality helpers for `mo_v4.sema_expr`.

Keeps `check_body.mojo` thin by concentrating D4a logic grounded in upstream
Modular C++:
- `where` message parse diagnostics (`Signatures.cpp:1438-1538`)
- violated / inconclusive multi-note formatting (`Constraints.cpp:64-234`,
  `OverloadSet.cpp:380-461`)
- generic `ref[AS]` / `ref[o, AS]` parameter parsing & triviality checks under
  `where` assumptions (`IREmitter.cpp:1301-1316, 1440-1447`, `ASTType.cpp:830-837`)

# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
# upstream: Mojo/lib/MojoParser/Constraints.cpp:64-234
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:380-461
# upstream: Mojo/lib/MojoParser/IREmitter.cpp:1301-1316
# upstream: Mojo/lib/MojoParser/ASTType.cpp:830-837
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import (
    DiagId,
    DiagNote,
    Diagnostic,
    FileLineIndex,
    Severity,
    TextSpan,
)
from mo_v4.core_ir import ArgConvention
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_infer import InferenceState
from mo_v4.sema_traits import (
    ConformanceNote,
    DeferredConstraint,
    DeferredTypingContext,
    LocalConformanceItem,
    TraitAliasDeclInfo,
    TraitConformanceRecord,
    TraitDiagItem,
    TraitDiagNote,
    TraitMethodDeclInfo,
    UnionCasePayloadInfo,
    WhereClause,
    can_shed_generator_body_constraints,
    canonicalize_trait_composition,
    check_where_clause,
    conforms_by_name,
    extract_fn_type_trailing_where,
    format_where_proposition_for_diag,
    get_trait_bound_from_assumptions,
    is_constraint_concrete,
    is_subtrait_by_name,
    is_trait_name_in_scope,
    parse_where_clause,
    resolve_source_trait_alias_info,
    select_cond_type_arm,
    split_conjunctive_assumptions,
    validate_fn_type_inline_where,
)
from mo_v4.sig import (
    ArgSig,
    DeclSignature,
    ParamSig,
    PassingKind,
    WhereClauseSig,
    parse_where_constraint_text,
)
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from .typed_body import TypedBody


# ===-----------------------------------------------------------------------===#
# Byte/string helpers
# ===-----------------------------------------------------------------------===#


@always_inline
def _wc_is_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


@always_inline
def _wc_is_ws_byte(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\r"))
        or b == UInt8(ord("\n"))
    )


def _wc_trim(s: String) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and _wc_is_ws_byte(bs[lo]):
        lo += 1
    while hi > lo and _wc_is_ws_byte(bs[hi - 1]):
        hi -= 1
    return String(StringSpan(unsafe_from_utf8=bs[lo:hi]))


def _wc_has_ident_in_text(text: String, ident: String) -> Bool:
    if ident.byte_length() == 0:
        return False
    var sb = text.as_bytes()
    var sn = len(sb)
    var un = ident.byte_length()
    var k = 0
    while k + un <= sn:
        var p_ok = k == 0 or not _wc_is_ident_byte(sb[k - 1])
        var n_ok = k + un == sn or not _wc_is_ident_byte(sb[k + un])
        if (
            p_ok
            and n_ok
            and String(StringSpan(unsafe_from_utf8=sb[k : k + un])) == ident
        ):
            return True
        k += 1
    return False


def _wc_skip_quoted(bs: Span[UInt8, _], pos: Int, end: Int) -> Int:
    var q = bs[pos]
    var is_triple = pos + 2 < end and bs[pos + 1] == q and bs[pos + 2] == q
    var i = pos + (3 if is_triple else 1)
    while i < end:
        if bs[i] == UInt8(ord("\\")) and i + 1 < end:
            i += 2
            continue
        if is_triple:
            if i + 2 < end and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
        elif bs[i] == q:
            return i + 1
        i += 1
    return end


def _wc_span_from_bytes(
    file_path: String,
    line_index: FileLineIndex,
    start_off: UInt32,
    end_off: UInt32,
) -> TextSpan:
    var lc = line_index.line_col(start_off)
    return TextSpan(
        file_path=file_path,
        start_byte=start_off,
        end_byte=end_off if end_off >= start_off else start_off,
        line=lc[0],
        col=lc[1],
    )


def _wc_emit_diag(
    code: String,
    msg: String,
    start_off: UInt32,
    end_off: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
    notes: List[DiagNote] = List[DiagNote](),
):
    var resolved_notes = List[DiagNote](capacity=len(notes))
    for i in range(len(notes)):
        ref n = notes[i]
        var n_off = (
            n.span.start_byte if n.span.start_byte > UInt32(0) else start_off
        )
        var n_end = n.span.end_byte if n.span.end_byte >= n_off else n_off
        var nf = (
            n.span.file_path if n.span.file_path.byte_length()
            > 0 else body.file_path
        )
        var nsp = _wc_span_from_bytes(nf, line_index, n_off, n_end)
        resolved_notes.append(DiagNote(n.message, nsp))
    _ = body.emit_error(
        code, msg, start_off, end_off, line_index, resolved_notes
    )


def _wc_find_top_level_keyword(s: String, kw: String) -> Int:
    var bs = s.as_bytes()
    var n = len(bs)
    var klen = kw.byte_length()
    var pd = 0
    var bd = 0
    var cd = 0
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _wc_skip_quoted(bs, i, n)
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0 and i + klen <= n:
            var prev_ok = i == 0 or not _wc_is_ident_byte(bs[i - 1])
            var next_ok = i + klen == n or not _wc_is_ident_byte(bs[i + klen])
            if (
                prev_ok
                and next_ok
                and StringSpan(unsafe_from_utf8=bs[i : i + klen]) == kw
            ):
                return i
        i += 1
    return -1


def _wc_split_top_level_char(s: String, sep: UInt8) -> List[Tuple[Int, Int]]:
    var out = List[Tuple[Int, Int]]()
    var bs = s.as_bytes()
    var n = len(bs)
    var pd = 0
    var bd = 0
    var cd = 0
    var seg_s = 0
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _wc_skip_quoted(bs, i, n)
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif c == sep and pd == 0 and bd == 0 and cd == 0:
            out.append((seg_s, i))
            seg_s = i + 1
        i += 1
    out.append((seg_s, n))
    return out^


def _wc_find_header_end(bs: Span[UInt8, _], stop_at_eq: Bool) -> Int:
    """Find trailing depth-0 `:` (or `=` for `comptime` aliases)."""
    var n = len(bs)
    var pd = 0
    var bd = 0
    var cd = 0
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _wc_skip_quoted(bs, i, n)
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0:
            if stop_at_eq and c == UInt8(ord("=")):
                var prev_cmp = i > 0 and (
                    bs[i - 1] == UInt8(ord("="))
                    or bs[i - 1] == UInt8(ord("!"))
                    or bs[i - 1] == UInt8(ord("<"))
                    or bs[i - 1] == UInt8(ord(">"))
                    or bs[i - 1] == UInt8(ord(":"))
                )
                var next_eq = i + 1 < n and bs[i + 1] == UInt8(ord("="))
                if not prev_cmp and not next_eq:
                    return i
            if not stop_at_eq and c == UInt8(ord(":")):
                return i
        i += 1
    return n


# ===-----------------------------------------------------------------------===#
# `where` message parse validation (`Signatures.cpp:1438-1538`)
# ===-----------------------------------------------------------------------===#


def _wc_extract_raw_where_spans(
    hdr_text: String, hdr_abs_off: UInt32, stop_at_eq: Bool
) -> List[Tuple[String, UInt32, UInt32]]:
    """Extract raw unstripped `where` clauses (preserving `(cond, "msg")` / `else ...`) and byte spans.
    """
    var out = List[Tuple[String, UInt32, UInt32]]()
    var bs = hdr_text.as_bytes()
    var limit = _wc_find_header_end(bs, stop_at_eq)
    var pd = 0
    var bd = 0
    var cd = 0
    var w_starts = List[Int]()
    var w_ends = List[Int]()
    var cur = -1
    var i = 0
    while i < limit:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < limit and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _wc_skip_quoted(bs, i, limit)
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0 and i + 5 <= limit:
            var prev_ok = i == 0 or not _wc_is_ident_byte(bs[i - 1])
            var next_ok = i + 5 < limit and (
                _wc_is_ws_byte(bs[i + 5]) or bs[i + 5] == UInt8(ord("("))
            )
            if (
                prev_ok
                and next_ok
                and StringSpan(unsafe_from_utf8=bs[i : i + 5]) == "where"
            ):
                if cur >= 0:
                    w_ends.append(i)
                w_starts.append(i + 5)
                cur = i + 5
                i += 5
                continue
        i += 1
    if cur >= 0:
        w_ends.append(limit)
        for wi in range(len(w_starts)):
            var ws = w_starts[wi]
            var we = w_ends[wi]
            var raw = String(StringSpan(unsafe_from_utf8=bs[ws:we]))
            out.append(
                (raw^, hdr_abs_off + UInt32(ws), hdr_abs_off + UInt32(we))
            )
    return out^


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
def validate_where_header_messages(
    hdr_text: String,
    hdr_abs_off: UInt32,
    stop_at_eq: Bool,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Validate `(cond, "msg")` and `else "msg"` syntax in a `def`/`struct`/`comptime` header.

    Returns True if any parse diagnostic was emitted.
    """
    var clauses = _wc_extract_raw_where_spans(hdr_text, hdr_abs_off, stop_at_eq)
    var saw_err = False
    for i in range(len(clauses)):
        ref raw_w = clauses[i][0]
        var pw = parse_where_constraint_text(raw_w)
        if pw.has_error():
            var es = clauses[i][1] + UInt32(pw.error_rel_start)
            var ee = clauses[i][1] + UInt32(pw.error_rel_end)
            _wc_emit_diag(pw.error_code, pw.error_msg, es, ee, line_index, body)
            saw_err = True
    return saw_err


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
def validate_conformance_list_where_messages(
    raw_list_txt: String,
    list_abs_off: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Validate `(cond, "msg")` and `else "msg"` syntax inside a conformance list.
    """
    var entries = _wc_split_top_level_char(raw_list_txt, UInt8(ord(",")))
    var bs = raw_list_txt.as_bytes()
    var saw_err = False
    for i in range(len(entries)):
        var es = entries[i][0]
        var ee = entries[i][1]
        var ent = String(StringSpan(unsafe_from_utf8=bs[es:ee]))
        var wpos = _wc_find_top_level_keyword(ent, "where")
        if wpos < 0:
            continue
        var raw_w = String(
            StringSpan(unsafe_from_utf8=ent.as_bytes()[wpos + 5 :])
        )
        var pw = parse_where_constraint_text(raw_w)
        if pw.has_error():
            var abs_base = list_abs_off + UInt32(es + wpos + 5)
            _wc_emit_diag(
                pw.error_code,
                pw.error_msg,
                abs_base + UInt32(pw.error_rel_start),
                abs_base + UInt32(pw.error_rel_end),
                line_index,
                body,
            )
            saw_err = True
    return saw_err


# ===-----------------------------------------------------------------------===#
# Parametric `Bool` alias expansion & type-param collection
# ===-----------------------------------------------------------------------===#


def collect_type_param_names_from_sig(params: List[ParamSig]) -> List[String]:
    """Return parameter names denoting types (`AnyType`, `type_of(AnyType)`, trait-bounded).
    """
    var out = List[String]()
    for i in range(len(params)):
        ref p = params[i]
        var tn = p.type_name
        if tn == "AnyType" or tn == "type_of(AnyType)" or len(p.traits) > 0:
            out.append(p.name)
    return out^


def _wc_substitute_idents(expr: String, pmap: Dict[String, String]) -> String:
    var bs = expr.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var qe = _wc_skip_quoted(bs, i, n)
            out.write(StringSpan(unsafe_from_utf8=bs[i:qe]))
            i = qe
            continue
        if _wc_is_ident_byte(c):
            var st = i
            while i < n and _wc_is_ident_byte(bs[i]):
                i += 1
            var prev_dot = st > 0 and bs[st - 1] == UInt8(ord("."))
            var tok = String(StringSpan(unsafe_from_utf8=bs[st:i]))
            if not prev_dot:
                if case .some(val) = pmap.find(tok):
                    out.write(val)
                    continue
            out.write(tok)
            continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


def _wc_split_arg_list(s: String) -> List[String]:
    var segs = _wc_split_top_level_char(s, UInt8(ord(",")))
    var bs = s.as_bytes()
    var out = List[String](capacity=len(segs))
    for i in range(len(segs)):
        out.append(
            _wc_trim(
                String(StringSpan(unsafe_from_utf8=bs[segs[i][0] : segs[i][1]]))
            )
        )
    return out^


def expand_bool_alias_in_prop(
    raw_prop: String,
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
    seen_aliases: List[String] = List[String](),
) -> String:
    """Expand parametric `Bool` aliases (e.g. `NotOther[T]`, `guarded[T, fallback]`) with active-alias cycle detection.
    """
    if len(alias_rhs) == 0:
        return raw_prop
    var bs = raw_prop.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var qe = _wc_skip_quoted(bs, i, n)
            out.write(StringSpan(unsafe_from_utf8=bs[i:qe]))
            i = qe
            continue
        if _wc_is_ident_byte(c):
            var st = i
            while i < n and _wc_is_ident_byte(bs[i]):
                i += 1
            var name = String(StringSpan(unsafe_from_utf8=bs[st:i]))
            var prev_dot = st > 0 and bs[st - 1] == UInt8(ord("."))
            if not prev_dot and i < n and bs[i] == UInt8(ord("[")):
                if case .some(ref rhs_tmpl) = alias_rhs.find(name):
                    # Active-alias cycle guard: stops both `Same[T] = Same[T]` and `Loop[T] = Loop[Box[T]]`.
                    var is_active = False
                    for si in range(len(seen_aliases)):
                        if seen_aliases[si] == name:
                            is_active = True
                            break
                    if not is_active:
                        # Find matching `]`.
                        var bd = 1
                        var j = i + 1
                        while j < n and bd > 0:
                            if bs[j] == UInt8(ord('"')) or bs[j] == UInt8(
                                ord("'")
                            ):
                                j = _wc_skip_quoted(bs, j, n)
                                continue
                            if bs[j] == UInt8(ord("[")):
                                bd += 1
                            elif bs[j] == UInt8(ord("]")):
                                bd -= 1
                            j += 1
                        if bd == 0:
                            var inner = String(
                                StringSpan(unsafe_from_utf8=bs[i + 1 : j - 1])
                            )
                            var args = _wc_split_arg_list(inner)
                            var pmap = Dict[String, String]()
                            if case .some(ref pnames) = alias_params.find(name):
                                var cnt = min(len(pnames), len(args))
                                for pi in range(cnt):
                                    var av = _wc_trim(args[pi])
                                    if av.startswith("*") and not pnames[
                                        pi
                                    ].startswith("*"):
                                        av = _wc_trim(String(av[byte=1:]))
                                    pmap[pnames[pi]] = av
                            var substituted = _wc_substitute_idents(
                                rhs_tmpl, pmap
                            )
                            var next_seen = seen_aliases.copy()
                            next_seen.append(name)
                            var expanded = expand_bool_alias_in_prop(
                                substituted, alias_params, alias_rhs, next_seen
                            )
                            out.write("(", expanded, ")")
                            i = j
                            continue
            out.write(name)
            continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


# ===-----------------------------------------------------------------------===#
# Struct / alias / generic specialization `where` clause checker
# ===-----------------------------------------------------------------------===#


def _wc_lookup_param_map(
    params: List[ParamSig], explicit_args: List[String]
) -> Dict[String, String]:
    """Bind comptime parameters supporting `name=value` keyword args and omitted leading `//` inferred params.
    """
    var pmap = Dict[String, String]()
    var pos_args = List[String]()
    for i in range(len(explicit_args)):
        var a = _wc_trim(explicit_args[i])
        if a.byte_length() == 0:
            continue
        var eqp = _wc_find_top_level_char_pos(a, UInt8(ord("=")))
        if eqp > 0:
            var k = _wc_trim(String(a[byte=0:eqp]))
            var v = _wc_trim(String(a[byte = eqp + 1 :]))
            var is_ident_k = True
            var kb = k.as_bytes()
            for ki in range(len(kb)):
                if not _wc_is_ident_byte(kb[ki]):
                    is_ident_k = False
                    break
            if is_ident_k and k.byte_length() > 0:
                pmap[k] = v
                continue
        pos_args.append(a)
    var non_inf_idxs = List[Int]()
    for i in range(len(params)):
        if (
            not params[i].is_inferred
            and params[i].passing_kind != PassingKind.INFERRED
            and params[i].name not in pmap
        ):
            non_inf_idxs.append(i)
    if (
        len(pos_args) <= len(non_inf_idxs)
        and len(non_inf_idxs) > 0
        and len(non_inf_idxs) < len(params)
    ):
        for i in range(len(pos_args)):
            var pi = non_inf_idxs[i]
            if (
                params[pi].name.byte_length() > 0
                and pos_args[i].byte_length() > 0
            ):
                pmap[params[pi].name] = pos_args[i]
    else:
        var cnt = min(len(params), len(pos_args))
        for i in range(cnt):
            if (
                params[i].name.byte_length() > 0
                and pos_args[i].byte_length() > 0
            ):
                if params[i].name not in pmap:
                    pmap[params[i].name] = pos_args[i]
    return pmap^


# upstream: Mojo/lib/MojoParser/Constraints.cpp:157-234
# upstream: Mojo/lib/MojoParser/Traits.cpp
def substitute_cond_with_type_args(
    cond: String,
    owner_name: String,
    full_type_name: String,
    local_struct_params: Dict[String, List[ParamSig]],
) -> String:
    """Substitute receiver type arguments from `full_type_name` into conditional-conformance `cond`.
    """
    if cond.byte_length() == 0 or full_type_name.byte_length() == 0:
        return cond
    var ha = _wc_split_generic_head_and_args(
        _wc_strip_type_prefix_mods(full_type_name)
    )
    if len(ha[1]) == 0:
        return cond
    if case .some(ref sps) = local_struct_params.find(owner_name):
        var pmap = _wc_lookup_param_map(sps, ha[1])
        if len(pmap) > 0:
            return _wc_substitute_idents(cond, pmap)
    return cond


# upstream: Mojo/lib/MojoParser/Constraints.cpp:157-234
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:380-461
def check_specialized_where_clauses(
    decl_kind: String,
    decl_name: String,
    decl_span_start: UInt32,
    decl_span_end: UInt32,
    params: List[ParamSig],
    where_clauses: List[WhereClauseSig],
    explicit_args: List[String],
    call_start: UInt32,
    call_end: UInt32,
    assumptions: List[WhereClause],
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
    fn_decl_spans: Dict[String, Tuple[UInt32, UInt32]],
    mut ctx: ResolverContext,
    line_index: FileLineIndex,
    mut body: TypedBody,
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
) -> Bool:
    """Evaluate `where_clauses` for a specialized struct/alias/fn instantiation.

    Returns True if a violation or inconclusive error was emitted.
    """
    if len(where_clauses) == 0 or len(explicit_args) == 0:
        return False
    var pmap = _wc_lookup_param_map(params, explicit_args)
    if len(pmap) == 0:
        return False
    var type_pnames = collect_type_param_names_from_sig(params)
    var base_state = InferenceState(fuel_limit=UInt32(256))
    var d_span = TextSpan(start_byte=decl_span_start, end_byte=decl_span_end)

    var fail_notes = List[DiagNote]()
    var inc_notes = List[DiagNote]()
    var non_builtin_notes = List[DiagNote]()
    var saw_fail = False
    var saw_inc = False

    for wi in range(len(where_clauses)):
        ref wcs = where_clauses[wi]
        var wc_span = (
            TextSpan(
                start_byte=wcs.span_start, end_byte=wcs.span_end
            ) if wcs.span_end
            > wcs.span_start else d_span.copy()
        )
        var raw_cond = expand_bool_alias_in_prop(
            wcs.text, alias_params, alias_rhs
        )
        var sub_cond = _wc_substitute_idents(raw_cond, pmap)
        var wc_eval = parse_where_clause(sub_cond, wcs.message)
        wc_eval.orig_text = (
            wcs.orig_text if wcs.orig_text.byte_length() > 0 else wcs.text
        )
        wc_eval.decl_span = wc_span.copy()
        # Skip partial-binding clauses that still depend on `_` hole arguments
        # or on unbound parameters of a curried alias (`curried_x3[5]`).
        if not is_constraint_concrete(wc_eval, base_state):
            continue
        if len(explicit_args) < len(params):
            var _has_unbound_p = False
            for _upi in range(len(explicit_args), len(params)):
                if _wc_has_ident_in_text(raw_cond, params[_upi].name):
                    _has_unbound_p = True
                    break
            if _has_unbound_p:
                continue
        var res = check_where_clause(
            ctx, base_state, wc_eval, scope=scope, assumptions=assumptions
        )
        if res.is_conforms():
            continue
        if res.is_does_not_conform():
            saw_fail = True
            var fmt_orig = format_where_proposition_for_diag(
                wc_eval.orig_text, type_pnames
            )
            var nm = String(
                "constraint declared here evaluated to False, expected '",
                fmt_orig,
                "'",
            )
            if wcs.message.byte_length() > 0:
                nm.write(": ", wcs.message)
            fail_notes.append(DiagNote(nm, wc_span))
        else:
            saw_inc = True
            # Format substituted proposition for inconclusive note (`is_prime(Int(2))`).
            var fmt_inc = format_where_proposition_for_diag(
                sub_cond if "(" in sub_cond
                and not sub_cond.startswith("conforms_to")
                and not sub_cond.startswith(
                    "not conforms_to"
                ) else wc_eval.orig_text,
                type_pnames,
            )
            var nm = String(
                "constraint declared here needs evidence for '", fmt_inc, "'"
            )
            if wcs.message.byte_length() > 0:
                nm.write(": ", wcs.message)
            inc_notes.append(DiagNote(nm, wc_span))
            # Attach non-builtin callee note (`Constraints.cpp:80-86`).
            var lp = sub_cond.find("(")
            if lp and lp.value() > 0:
                var callee_nm = _wc_trim(
                    String(sub_cond[byte = 0 : lp.value()])
                )
                if (
                    callee_nm != "conforms_to"
                    and callee_nm != "cond"
                    and callee_nm != "identical"
                    and callee_nm != "Bool"
                ):
                    if case .some(ref fsp) = fn_decl_spans.find(callee_nm):
                        non_builtin_notes.append(
                            DiagNote(
                                String(
                                    "cannot evaluate call to non-builtin"
                                    " function declared here"
                                ),
                                TextSpan(start_byte=fsp[0], end_byte=fsp[1]),
                            )
                        )

    if saw_fail:
        var notes = List[DiagNote]()
        if decl_kind == "struct":
            notes.append(
                DiagNote(String("'", decl_name, "' declared here"), d_span)
            )
        elif decl_kind == "fn":
            notes.append(DiagNote(String("function declared here"), d_span))
        for ni in range(len(fail_notes)):
            notes.append(fail_notes[ni].copy())
        var err_msg = String(
            "invalid call to '", decl_name, "': violated constraint"
        ) if decl_kind == "fn" else String("violated constraint")
        _wc_emit_diag(
            String("E_WHERE_CLAUSE"),
            err_msg,
            call_start,
            call_end,
            line_index,
            body,
            notes,
        )
        return True

    if saw_inc:
        var notes = List[DiagNote]()
        for ni in range(len(non_builtin_notes)):
            notes.append(non_builtin_notes[ni].copy())
        if decl_kind != "alias":
            notes.append(
                DiagNote(
                    String("cannot prove constraint for candidate"), d_span
                )
            )
        for ni in range(len(inc_notes)):
            notes.append(inc_notes[ni].copy())
        if decl_kind == "fn":
            notes.append(
                DiagNote(
                    String(
                        "provide evidence for the constraint here to aid in"
                        " candidate selection"
                    ),
                    TextSpan(start_byte=call_start, end_byte=call_end),
                )
            )
        var err_msg = String(
            "invalid call to '",
            decl_name,
            "': lacking evidence to prove correctness",
        ) if decl_kind == "fn" else String(
            "lacking evidence to prove correctness"
        )
        _wc_emit_diag(
            String("E_OVERLOAD_INDETERMINATE"),
            err_msg,
            call_start,
            call_end,
            line_index,
            body,
            notes,
        )
        return True

    return False


# ===-----------------------------------------------------------------------===#
# Generic `ref[AS]` / `ref[o, AS]` address-space triviality helpers
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ASTType.cpp:830-837
def parse_ref_param_addr_space_arg(raw_arg_prefix: String) -> String:
    """Extract the address-space param name from `ref[AS]`, `ref[_, AS]`, or `ref[o, AS]`.
    """
    var s = _wc_trim(raw_arg_prefix)
    var rb = s.find("ref[")
    if not rb:
        return String("")
    var start = rb.value() + 4
    var close = s.find("]", start)
    if not close:
        return String("")
    var inner = String(s[byte = start : close.value()])
    var parts = _wc_split_arg_list(inner)
    if len(parts) == 1:
        var p0 = parts[0]
        if p0 == "ImmutableOrigin" or p0 == "MutOrigin" or p0 == "ImmOrigin":
            return String("")
        return p0
    if len(parts) >= 2:
        return parts[len(parts) - 1]
    return String("")


def is_addr_space_default_under_assumptions(
    as_expr: String,
    assumptions: List[WhereClause],
    mut ctx: ResolverContext,
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
) -> Bool:
    """Return True iff `as_expr` is `AddressSpace.generic`/`GENERIC` or proven equal under `assumptions`.
    """
    var target = _wc_trim(as_expr)
    if (
        target.byte_length() == 0
        or target == "AddressSpace.GENERIC"
        or target == "AddressSpace.generic"
        or target == ".GENERIC"
        or target == ".generic"
        or target == "AddressSpace(0)"
        or target == "0"
    ):
        return True
    if len(assumptions) == 0:
        return False
    var base_state = InferenceState()
    var defaults = List[StaticString]()
    defaults.append("AddressSpace.GENERIC")
    defaults.append("AddressSpace.generic")
    defaults.append(".GENERIC")
    defaults.append(".generic")
    defaults.append("AddressSpace(0)")
    for i in range(len(defaults)):
        var wc = parse_where_clause(String(target, " == ", defaults[i]))
        if check_where_clause(
            ctx, base_state, wc, scope=scope, assumptions=assumptions
        ).is_conforms():
            return True
    return False


def _wc_substitute_struct_field(
    fty: String, pmap: Dict[String, String]
) -> String:
    """Substitute struct type params in field types, handling both `Self.T` and `T`.
    """
    var bs = fty.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var qe = _wc_skip_quoted(bs, i, n)
            out.write(StringSpan(unsafe_from_utf8=bs[i:qe]))
            i = qe
            continue
        if _wc_is_ident_byte(c):
            var st = i
            while i < n and _wc_is_ident_byte(bs[i]):
                i += 1
            var prev_dot = st > 0 and bs[st - 1] == UInt8(ord("."))
            var tok = String(StringSpan(unsafe_from_utf8=bs[st:i]))
            if (
                not prev_dot
                and tok == "Self"
                and i + 1 < n
                and bs[i] == UInt8(ord("."))
            ):
                var ms = i + 1
                if _wc_is_ident_byte(bs[ms]):
                    var me = ms
                    while me < n and _wc_is_ident_byte(bs[me]):
                        me += 1
                    var mtok = String(StringSpan(unsafe_from_utf8=bs[ms:me]))
                    if case .some(val) = pmap.find(mtok):
                        out.write(val)
                        i = me
                        continue
            if not prev_dot:
                if case .some(val) = pmap.find(tok):
                    out.write(val)
                    continue
            out.write(tok)
            continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


def _is_single_type_trivially_copyable_by_assumptions(
    type_name: String, assumptions: List[WhereClause]
) -> Bool:
    var expanded = split_conjunctive_assumptions(assumptions)
    var t = _wc_trim(type_name)
    for i in range(len(expanded)):
        var a = _wc_trim(expanded[i].raw_text)
        # Never split disjunction or ternary assumptions (`FIXME: MOCO-5482`).
        if (
            _wc_find_top_level_keyword(a, "or") >= 0
            or _wc_find_top_level_keyword(a, "if") >= 0
            or _wc_find_top_level_keyword(a, "else") >= 0
        ):
            continue
        if a == String(
            "downcast[", t, ", Copyable].__unsafe_is_trivially_copyable"
        ):
            return True
        if a == String(
            "downcast[", t, ",Copyable].__unsafe_is_trivially_copyable"
        ):
            return True
        if a == String("conforms_to(", t, ", TrivialRegisterPassable)"):
            return True
        if a == String("conforms_to(", t, ",TrivialRegisterPassable)"):
            return True
    return False


# upstream: Mojo/lib/MojoParser/ASTType.cpp:830-837
# upstream: Mojo/lib/MojoParser/IREmitter.cpp:1301-1316, 1440-1447
def is_type_trivially_copyable_under_assumptions(
    type_name: String,
    assumptions: List[WhereClause],
    struct_field_types: Dict[String, List[String]],
    struct_params: Dict[String, List[ParamSig]] = Dict[
        String, List[ParamSig]
    ](),
    visited: List[String] = List[String](),
) -> Bool:
    """Return True iff `type_name` (or all substituted fields of composite `Pair[A, B]`) is proven trivially copyable.
    """
    var t = _wc_trim(type_name)
    if t.byte_length() == 0:
        return False
    if (
        t == "Int"
        or t == "Bool"
        or t == "Float16"
        or t == "Float32"
        or t == "Float64"
        or t == "UInt"
        or t == "UInt8"
        or t == "UInt16"
        or t == "UInt32"
        or t == "UInt64"
        or t == "Int8"
        or t == "Int16"
        or t == "Int32"
        or t == "Int64"
    ):
        return True
    if _is_single_type_trivially_copyable_by_assumptions(t, assumptions):
        return True
    var lb = t.find("[")
    if lb and t.endswith("]"):
        var head = _wc_trim(String(t[byte = 0 : lb.value()]))
        for vi in range(len(visited)):
            if visited[vi] == head:
                return False
        var inner = String(t[byte = lb.value() + 1 : t.byte_length() - 1])
        var args = _wc_split_arg_list(inner)
        if case .some(ref ftypes) = struct_field_types.find(head):
            if len(ftypes) == 0:
                return False
            var pmap = Dict[String, String]()
            var unmapped = List[String]()
            if case .some(ref sparams) = struct_params.find(head):
                var cnt = min(len(sparams), len(args))
                for pi in range(cnt):
                    if sparams[pi].name.byte_length() > 0:
                        pmap[sparams[pi].name] = args[pi]
                for pi in range(cnt, len(sparams)):
                    if sparams[pi].name.byte_length() > 0:
                        unmapped.append(sparams[pi].name)
            else:
                return False
            var next_visited = visited.copy()
            next_visited.append(head)
            for fi in range(len(ftypes)):
                # Conservatively reject bare unmapped defaulted params (`U` in
                # `Defaulted[T, U = String]`) so caller `U` assumptions cannot shadow them.
                var raw_f = ftypes[fi]
                for ui in range(len(unmapped)):
                    var up = unmapped[ui]
                    var rb = raw_f.as_bytes()
                    var ulen = len(up.as_bytes())
                    var k = 0
                    while k + ulen <= len(rb):
                        var prev_ok = k == 0 or (
                            not _wc_is_ident_byte(rb[k - 1])
                            and rb[k - 1] != UInt8(ord("."))
                        )
                        var next_ok = k + ulen == len(
                            rb
                        ) or not _wc_is_ident_byte(rb[k + ulen])
                        if (
                            prev_ok
                            and next_ok
                            and StringSpan(unsafe_from_utf8=rb[k : k + ulen])
                            == up
                        ):
                            return False
                        k += 1
                var sub_fty = _wc_substitute_struct_field(raw_f, pmap)
                if not is_type_trivially_copyable_under_assumptions(
                    sub_fty,
                    assumptions,
                    struct_field_types,
                    struct_params,
                    next_visited,
                ):
                    return False
            return True
    return False


# ===-----------------------------------------------------------------------===#
# D4b W2-2 helper: exact ident-boundary `ref[...]` param AS scanner
# ===-----------------------------------------------------------------------===#


def parse_ref_arg_addr_space_for_name(
    hdr_text: String, arg_name: String
) -> String:
    """Locate `arg_name` at an identifier boundary and return its `ref[...]` AS param.
    """
    if arg_name.byte_length() == 0:
        return String("")
    var hb = hdr_text.as_bytes()
    var ab = arg_name.as_bytes()
    var hn = len(hb)
    var an = len(ab)
    var pos = 0
    while pos + an <= hn:
        var prev_ok = pos == 0 or not _wc_is_ident_byte(hb[pos - 1])
        var next_ok = pos + an == hn or not _wc_is_ident_byte(hb[pos + an])
        if (
            prev_ok
            and next_ok
            and StringSpan(unsafe_from_utf8=hb[pos : pos + an]) == arg_name
        ):
            # Walk back past whitespace to confirm a preceding `ref[...]` convention slice.
            var j = pos
            while j > 0 and _wc_is_ws_byte(hb[j - 1]):
                j -= 1
            if j > 0 and hb[j - 1] == UInt8(ord("]")):
                var depth = 0
                var lb = -1
                var k = j - 1
                while k >= 0:
                    if hb[k] == UInt8(ord("]")):
                        depth += 1
                    elif hb[k] == UInt8(ord("[")):
                        depth -= 1
                        if depth == 0:
                            lb = k
                            break
                    k -= 1
                if (
                    lb >= 3
                    and StringSpan(unsafe_from_utf8=hb[lb - 3 : lb]) == "ref"
                ):
                    var before_ref_ok = lb - 3 == 0 or not _wc_is_ident_byte(
                        hb[lb - 4]
                    )
                    if before_ref_ok:
                        var slice_txt = String(
                            StringSpan(unsafe_from_utf8=hb[lb - 3 : j])
                        )
                        return parse_ref_param_addr_space_arg(slice_txt)
        pos += 1
    return String("")


# ===-----------------------------------------------------------------------===#
# D4b bridge helpers for `mo_v4.sema_traits.constraint_checks`
# ===-----------------------------------------------------------------------===#


def emit_trait_diag_items(
    items: List[TraitDiagItem],
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Emit a batch of `TraitDiagItem`s onto `body` with exact byte-offset notes.
    """
    for i in range(len(items)):
        ref it = items[i]
        var notes = List[DiagNote]()
        for ni in range(len(it.notes)):
            ref n = it.notes[ni]
            var nlc = line_index.line_col(n.start_byte)
            notes.append(
                DiagNote(
                    n.message,
                    TextSpan(
                        body.file_path,
                        n.start_byte,
                        n.end_byte if n.end_byte
                        >= n.start_byte else n.start_byte,
                        nlc[0],
                        nlc[1],
                    ),
                )
            )
        if it.severity == Severity.WARNING:
            _ = body.emit_warning(
                it.code,
                it.message,
                it.start_byte,
                it.end_byte if it.end_byte >= it.start_byte else it.start_byte,
                line_index,
                notes,
            )
        else:
            _ = body.emit_error(
                it.code,
                it.message,
                it.start_byte,
                it.end_byte if it.end_byte >= it.start_byte else it.start_byte,
                line_index,
                notes,
            )


def _wc_render_handle(arena: GreenArena, h: GreenHandle, mut out: String):
    if h.is_token():
        var k = arena.child_kind(h)
        if k == SyntaxKind.TOK_SKIPPED_BODY or k == SyntaxKind.TOK_EOF:
            return
        out.write(arena.token_text(h))
        return
    var n = arena.node_child_count(h)
    for i in range(n):
        _wc_render_handle(arena, arena.node_child_at(h, i), out)


def _wc_node_text(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    if h.is_valid():
        _wc_render_handle(arena, h, out)
    return out^


def _wc_find_child(
    arena: GreenArena, parent: GreenHandle, target: SyntaxKind
) -> Tuple[GreenHandle, UInt32]:
    if not parent.is_node():
        return (GreenHandle.INVALID, UInt32(0))
    var off = UInt32(0)
    var n = arena.node_child_count(parent)
    for i in range(n):
        var ch = arena.node_child_at(parent, i)
        if arena.child_kind(ch) == target:
            return (ch, off)
        off += arena.child_text_len(ch)
    return (GreenHandle.INVALID, UInt32(0))


def _wc_find_top_level_char_pos(raw: String, target: UInt8) -> Int:
    var b = raw.as_bytes()
    var n = len(b)
    var dp = 0
    var db = 0
    var dc = 0
    var in_q: UInt8 = 0
    var esc = False
    for i in range(n):
        var c = b[i]
        if in_q != 0:
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
        elif c == target and dp == 0 and db == 0 and dc == 0:
            return i
        elif c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif c == UInt8(ord("{")):
            dc += 1
        elif c == UInt8(ord("}")) and dc > 0:
            dc -= 1
    return -1


def _wc_find_top_level_assign_eq(raw: String) -> Int:
    """Find top-level assignment `=` skipping `==`, `<=`, `>=`, `!=`, strings, backticks, comments.
    """
    var b = raw.as_bytes()
    var n = len(b)
    var dp = 0
    var db = 0
    var dc = 0
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _wc_skip_quoted(b, i, n)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while (
                i < n
                and b[i] != UInt8(ord("`"))
                and b[i] != UInt8(ord("\n"))
                and b[i] != UInt8(ord("\r"))
            ):
                i += 1
            if i < n and b[i] == UInt8(ord("`")):
                i += 1
            continue
        if c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif c == UInt8(ord("{")):
            dc += 1
        elif c == UInt8(ord("}")) and dc > 0:
            dc -= 1
        elif c == UInt8(ord("=")) and dp == 0 and db == 0 and dc == 0:
            var prev = b[i - 1] if i > 0 else UInt8(0)
            var next = b[i + 1] if i + 1 < n else UInt8(0)
            if (
                prev == UInt8(ord("<"))
                or prev == UInt8(ord(">"))
                or prev == UInt8(ord("!"))
                or prev == UInt8(ord("="))
                or next == UInt8(ord("="))
            ):
                i += 1
                continue
            return i
        i += 1
    return -1


def _wc_is_fn_type_prefix(s: String) -> Bool:
    """True if `s` begins with a function-type keyword (`def`/`fn`) followed by `(`, `[`, or space.
    """
    var bs = s.as_bytes()
    var n = len(bs)
    if n >= 4 and s.startswith("def"):
        var b3 = bs[3]
        return (
            b3 == UInt8(ord("(")) or b3 == UInt8(ord("[")) or _wc_is_ws_byte(b3)
        )
    if n >= 3 and s.startswith("fn"):
        var b2 = bs[2]
        return (
            b2 == UInt8(ord("(")) or b2 == UInt8(ord("[")) or _wc_is_ws_byte(b2)
        )
    return False


def _wc_find_top_level_kw(raw: String, kw: StaticString) -> Int:
    var b = raw.as_bytes()
    var kb = kw.as_bytes()
    var n = len(b)
    var kn = len(kb)
    var dp = 0
    var db = 0
    var dc = 0
    var in_q: UInt8 = 0
    var esc = False
    var i = 0
    while i < n:
        var c = b[i]
        if in_q != 0:
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            i += 1
            continue
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
        elif c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif c == UInt8(ord("{")):
            dc += 1
        elif c == UInt8(ord("}")) and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0 and i + kn <= n:
            var prev_ok = i == 0 or not _wc_is_ident_byte(b[i - 1])
            var next_ok = i + kn == n or not _wc_is_ident_byte(b[i + kn])
            if (
                prev_ok
                and next_ok
                and StringSpan(unsafe_from_utf8=b[i : i + kn]) == kw
            ):
                return i
        i += 1
    return -1


def _wc_find_first_non_trivia_span(
    arena: GreenArena, node: GreenHandle, abs_off: UInt32
) -> Tuple[UInt32, UInt32]:
    if not node.is_node():
        return (abs_off, abs_off + arena.child_text_len(node))
    var off = abs_off
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        var clen = arena.child_text_len(ch)
        if (
            not k.is_trivia()
            and k != SyntaxKind.TRIVIA_GROUP
            and k != SyntaxKind.DECORATOR
        ):
            return (off, off + clen)
        off += clen
    return (abs_off, abs_off + arena.child_text_len(node))


def _wc_strip_comments_and_decorators(
    raw: String, strip_decs: Bool = False
) -> String:
    """Skip leading whitespace, `# ...` comments, and optionally `@decorator` lines.
    """
    var b = raw.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if _wc_is_ws_byte(b[i]):
            i += 1
            continue
        if b[i] == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if strip_decs and b[i] == UInt8(ord("@")):
            var dp = 0
            while i < n:
                if b[i] == UInt8(ord("(")):
                    dp += 1
                elif b[i] == UInt8(ord(")")) and dp > 0:
                    dp -= 1
                elif b[i] == UInt8(ord("\n")) and dp == 0:
                    i += 1
                    break
                i += 1
            continue
        break
    return _wc_trim(String(StringSpan(unsafe_from_utf8=b[i:n])))


def _wc_strip_inline_comments(raw: String) -> String:
    """Remove `# ...` line comments outside quotes while preserving newlines as spaces.
    """
    var b = raw.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    var in_q: UInt8 = 0
    var esc = False
    while i < n:
        var c = b[i]
        if in_q != 0:
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            i += 1
            continue
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
        i += 1
    return out^


def build_union_case_payloads(
    arena: GreenArena, decl_handle: GreenHandle, abs_off: UInt32
) -> List[UnionCasePayloadInfo]:
    """Extract `case name(T1, T2)` payload types and source byte spans from a `DECL_UNION`.
    """
    var out = List[UnionCasePayloadInfo]()
    var blk_pair = _wc_find_child(arena, decl_handle, SyntaxKind.BLOCK)
    if not blk_pair[0].is_valid():
        return out^
    var blk = blk_pair[0]
    var boff = abs_off + blk_pair[1]
    var n = arena.node_child_count(blk)
    var running = UInt32(0)
    for i in range(n):
        var ch = arena.node_child_at(blk, i)
        var clen = arena.child_text_len(ch)
        var ck = arena.child_kind(ch)
        if (
            not ck.is_trivia()
            and ck != SyntaxKind.TRIVIA_GROUP
            and ck != SyntaxKind.DECORATOR
            and ck != SyntaxKind.DECL_FUNC
            and ck != SyntaxKind.DECL_VAR
            and ck != SyntaxKind.DECL_ALIAS
            and ck != SyntaxKind.DECL_COMPTIME
        ):
            var hdr_pair = _wc_find_child(arena, ch, SyntaxKind.HEADER)
            var target_h = hdr_pair[0] if hdr_pair[0].is_valid() else ch
            var target_off = (
                boff
                + running
                + (hdr_pair[1] if hdr_pair[0].is_valid() else UInt32(0))
            )
            var raw = _wc_strip_comments_and_decorators(
                _wc_node_text(arena, target_h)
            )
            if raw.startswith("case ") or raw.startswith("case\t"):
                var body_txt = _wc_trim(String(raw[byte=4:]))
                var lp = _wc_find_top_level_char_pos(body_txt, UInt8(ord("(")))
                var cname: String
                var ptypes = List[String]()
                if lp > 0:
                    cname = _wc_trim(String(body_txt[byte=0:lp]))
                    var rb = body_txt.as_bytes()
                    var depth = 0
                    var rp = -1
                    for k in range(lp, len(rb)):
                        if rb[k] == UInt8(ord("(")):
                            depth += 1
                        elif rb[k] == UInt8(ord(")")):
                            depth -= 1
                            if depth == 0:
                                rp = k
                                break
                    if rp > lp + 1:
                        var inner = String(
                            StringSpan(unsafe_from_utf8=rb[lp + 1 : rp])
                        )
                        var args = _wc_split_arg_list(inner)
                        for ai in range(len(args)):
                            var a = _wc_trim(args[ai])
                            if a.byte_length() > 0:
                                ptypes.append(a^)
                else:
                    cname = _wc_trim(body_txt)
                var cspan = _wc_find_first_non_trivia_span(
                    arena, target_h, target_off
                )
                if cname.byte_length() > 0 and len(ptypes) > 0:
                    out.append(
                        UnionCasePayloadInfo(cname, ptypes, cspan[0], cspan[1])
                    )
        running += clen
    return out^


def _wc_classify_block_body(
    arena: GreenArena,
    decl_handle: GreenHandle,
    abs_off: UInt32,
) -> Tuple[Bool, Bool, Bool, UInt32, UInt32]:
    """Return `(has_body, is_ellipsis_only, is_pass_only, body_start, body_end)` for a `DECL_FUNC`.
    """
    var blk_pair = _wc_find_child(arena, decl_handle, SyntaxKind.BLOCK)
    if not blk_pair[0].is_valid():
        # Single-line inline body after `:` inside HEADER.
        var hdr_pair = _wc_find_child(arena, decl_handle, SyntaxKind.HEADER)
        if hdr_pair[0].is_valid():
            var htxt = _wc_trim(_wc_node_text(arena, hdr_pair[0]))
            var cp = _wc_find_top_level_char_pos(htxt, UInt8(ord(":")))
            if cp >= 0:
                var tail = _wc_trim(String(htxt[byte = cp + 1 :]))
                var bs = abs_off + hdr_pair[1] + UInt32(cp + 1)
                var be = (
                    abs_off + hdr_pair[1] + arena.child_text_len(hdr_pair[0])
                )
                if tail == "...":
                    return (True, True, False, bs, be)
                if tail == "pass":
                    return (True, False, True, bs, be)
                if tail.byte_length() > 0:
                    return (True, False, False, bs, be)
        return (False, False, False, abs_off, abs_off)
    var blk = blk_pair[0]
    var boff = abs_off + blk_pair[1]
    var stmts = List[Tuple[String, UInt32, UInt32]]()
    var running = UInt32(0)
    var n = arena.node_child_count(blk)
    for i in range(n):
        var ch = arena.node_child_at(blk, i)
        var k = arena.child_kind(ch)
        var clen = arena.child_text_len(ch)
        if not k.is_trivia() and k != SyntaxKind.TRIVIA_GROUP:
            var t = _wc_trim(_wc_node_text(arena, ch))
            if t.byte_length() > 0:
                # Skip leading docstrings when classifying `...` / `pass`.
                var is_doc = (t.startswith('"""') or t.startswith("'''")) and (
                    t.endswith('"""') or t.endswith("'''")
                )
                if not is_doc:
                    var sp = _wc_find_first_non_trivia_span(
                        arena, ch, boff + running
                    )
                    stmts.append((t, sp[0], sp[1]))
        running += clen
    if len(stmts) == 0:
        return (False, False, False, boff, boff)
    if len(stmts) == 1:
        if stmts[0][0] == "...":
            return (True, True, False, stmts[0][1], stmts[0][2])
        if stmts[0][0] == "pass":
            return (True, False, True, stmts[0][1], stmts[0][2])
    return (True, False, False, stmts[0][1], stmts[0][2])


def _wc_parse_method_decl_info(
    arena: GreenArena,
    fn_handle: GreenHandle,
    fn_abs_off: UInt32,
) -> Optional[TraitMethodDeclInfo]:
    """Parse a `DECL_FUNC` CST node inside a struct/trait/extension into `TraitMethodDeclInfo`.
    """
    var hdr_pair = _wc_find_child(arena, fn_handle, SyntaxKind.HEADER)
    if not hdr_pair[0].is_valid():
        return None
    var hdr = hdr_pair[0]
    var hdr_abs = fn_abs_off + hdr_pair[1]
    var hdr_len = arena.child_text_len(hdr)
    var htxt = _wc_node_text(arena, hdr)
    var htrim = _wc_strip_comments_and_decorators(htxt, strip_decs=True)
    var hclean = _wc_strip_inline_comments(htrim)
    var hspan = _wc_find_first_non_trivia_span(arena, hdr, hdr_abs)

    var is_async = False
    var s = hclean
    if s.startswith("__async "):
        is_async = True
        s = _wc_trim(String(s[byte=8:]))
    elif s.startswith("async "):
        is_async = True
        s = _wc_trim(String(s[byte=6:]))
    if s.startswith("def "):
        s = _wc_trim(String(s[byte=4:]))
    elif s.startswith("fn "):
        s = _wc_trim(String(s[byte=3:]))

    var sb = s.as_bytes()
    var ne = 0
    while ne < len(sb) and _wc_is_ident_byte(sb[ne]):
        ne += 1
    if ne == 0:
        return None
    var mname = String(StringSpan(unsafe_from_utf8=sb[:ne]))
    var rest = _wc_trim(String(StringSpan(unsafe_from_utf8=sb[ne:])))
    if rest.endswith(":"):
        rest = _wc_trim(String(rest[byte = 0 : rest.byte_length() - 1]))

    var sig = DeclSignature(mname)
    var param_names = List[String]()
    # Parse optional `[...]` parameter list.
    if rest.startswith("["):
        var rb = rest.as_bytes()
        var d = 0
        var close_b = -1
        for k in range(len(rb)):
            if rb[k] == UInt8(ord("[")):
                d += 1
            elif rb[k] == UInt8(ord("]")):
                d -= 1
                if d == 0:
                    close_b = k
                    break
        if close_b > 0:
            var p_inner = String(StringSpan(unsafe_from_utf8=rb[1:close_b]))
            var p_segs = _wc_split_arg_list(p_inner)
            var infer_sep_idx = -1
            for pi_s in range(len(p_segs)):
                if _wc_trim(p_segs[pi_s]) == "//":
                    infer_sep_idx = pi_s
                    break
            for pi in range(len(p_segs)):
                var p = _wc_trim(p_segs[pi])
                if p.byte_length() == 0 or p == "/" or p == "//" or p == "*":
                    continue
                var cpos = _wc_find_top_level_char_pos(p, UInt8(ord(":")))
                var pname = p
                var ptype = String("")
                var pdefault = String("")
                if cpos >= 0:
                    pname = _wc_trim(String(p[byte=0:cpos]))
                    var prhs = _wc_trim(String(p[byte = cpos + 1 :]))
                    var eqp = _wc_find_top_level_char_pos(prhs, UInt8(ord("=")))
                    if eqp >= 0:
                        pdefault = _wc_trim(String(prhs[byte = eqp + 1 :]))
                        ptype = _wc_trim(String(prhs[byte=0:eqp]))
                    else:
                        ptype = prhs
                else:
                    var eqp = _wc_find_top_level_char_pos(
                        pname, UInt8(ord("="))
                    )
                    if eqp >= 0:
                        pdefault = _wc_trim(String(pname[byte = eqp + 1 :]))
                        pname = _wc_trim(String(pname[byte=0:eqp]))
                if pname.startswith("*"):
                    pname = _wc_trim(String(pname[byte=1:]))
                if pname.byte_length() > 0:
                    param_names.append(pname)
                    sig.params.append(
                        ParamSig(
                            pname,
                            ptype,
                            default_expr=pdefault,
                            is_inferred=(
                                infer_sep_idx >= 0 and pi < infer_sep_idx
                            ),
                        )
                    )
            rest = _wc_trim(
                String(StringSpan(unsafe_from_utf8=rb[close_b + 1 :]))
            )

    # Parse `(...)` argument list.
    var raw_self_type = String("")
    if rest.startswith("("):
        var rb = rest.as_bytes()
        var d = 0
        var close_p = -1
        for k in range(len(rb)):
            if rb[k] == UInt8(ord("(")):
                d += 1
            elif rb[k] == UInt8(ord(")")):
                d -= 1
                if d == 0:
                    close_p = k
                    break
        if close_p > 0:
            var a_inner = String(StringSpan(unsafe_from_utf8=rb[1:close_p]))
            var a_segs = _wc_split_arg_list(a_inner)
            var in_kw_only = False
            for ai in range(len(a_segs)):
                var a = _wc_trim(a_segs[ai])
                if a.byte_length() == 0 or a == "/":
                    continue
                if a == "*":
                    in_kw_only = True
                    continue
                var conv = ArgConvention.READ
                if a.startswith("out "):
                    conv = ArgConvention.OUT
                    a = _wc_trim(String(a[byte=4:]))
                elif a.startswith("mut "):
                    conv = ArgConvention.MUT
                    a = _wc_trim(String(a[byte=4:]))
                elif a.startswith("var "):
                    conv = ArgConvention.OWNED
                    a = _wc_trim(String(a[byte=4:]))
                elif a.startswith("deinit "):
                    conv = ArgConvention.DEINIT
                    a = _wc_trim(String(a[byte=7:]))
                elif a.startswith("ref["):
                    conv = ArgConvention.REF
                    var rclose = a.find("]")
                    if rclose:
                        a = _wc_trim(String(a[byte = rclose.value() + 1 :]))
                elif a.startswith("ref "):
                    conv = ArgConvention.REF
                    a = _wc_trim(String(a[byte=4:]))
                var cpos = _wc_find_top_level_char_pos(a, UInt8(ord(":")))
                var aname = a
                var atype = String("")
                var adef = String("")
                if cpos >= 0:
                    aname = _wc_trim(String(a[byte=0:cpos]))
                    var rhs = _wc_trim(String(a[byte = cpos + 1 :]))
                    var eqp = _wc_find_top_level_char_pos(rhs, UInt8(ord("=")))
                    if eqp >= 0:
                        adef = _wc_trim(String(rhs[byte = eqp + 1 :]))
                        atype = _wc_trim(String(rhs[byte=0:eqp]))
                    else:
                        atype = rhs
                var is_self = aname == "self"
                if is_self and atype.byte_length() > 0:
                    raw_self_type = atype
                sig.args.append(
                    ArgSig(
                        name=aname,
                        type_name=atype,
                        convention=conv,
                        passing_kind=(
                            PassingKind.KW_ONLY if in_kw_only else PassingKind.POS_OR_KW
                        ),
                        is_self=is_self,
                        default_expr=adef,
                    )
                )
            rest = _wc_trim(
                String(StringSpan(unsafe_from_utf8=rb[close_p + 1 :]))
            )

    # Parse trailing `where` and `-> RetType`.
    var wpos = _wc_find_top_level_kw(rest, "where")
    var w_start = UInt32(0)
    var w_end = UInt32(0)
    if wpos >= 0:
        var wraw = _wc_trim(String(rest[byte = wpos + 5 :]))
        var acc_pos = _wc_find_top_level_kw(wraw, "__accesses")
        if acc_pos >= 0:
            wraw = _wc_trim(String(wraw[byte=0:acc_pos]))
        var pw = parse_where_constraint_text(wraw)
        var wtxt = _wc_trim(pw.cond_text)
        var hw_off = htxt.find("where")
        if hw_off:
            w_start = hdr_abs + UInt32(hw_off.value())
            w_end = hdr_abs + hdr_len
        if wtxt.byte_length() > 0:
            sig.where_clauses.append(
                WhereClauseSig(
                    wtxt,
                    message=pw.message,
                    orig_text=wtxt,
                    span_start=w_start,
                    span_end=w_end,
                    has_message=pw.has_message,
                )
            )
        rest = _wc_trim(String(rest[byte=0:wpos]))

    var arrow_pos = rest.find("->")
    if arrow_pos:
        sig.return_type = _wc_trim(String(rest[byte = arrow_pos.value() + 2 :]))

    var binfo = _wc_classify_block_body(arena, fn_handle, fn_abs_off)
    return Optional(
        TraitMethodDeclInfo(
            mname,
            sig,
            has_default_body=binfo[0],
            is_ellipsis_only=binfo[1],
            is_pass_only=binfo[2],
            is_async=is_async,
            start_byte=hspan[0],
            end_byte=hspan[1],
            body_start_byte=binfo[3],
            body_end_byte=binfo[4],
            where_start_byte=w_start,
            where_end_byte=w_end,
            param_names=param_names,
            raw_self_type=raw_self_type,
        )
    )


def _wc_is_type_param_spec(type_name: String) -> Bool:
    var t = _wc_trim(type_name)
    if t.byte_length() == 0:
        return False
    if (
        t == "Int"
        or t == "Bool"
        or t == "DType"
        or t == "String"
        or t == "StringLiteral"
        or t == "AddressSpace"
        or t.startswith("SIMD")
        or t.startswith("Origin")
    ):
        return False
    return True


def build_trait_conformance_record(
    arena: GreenArena,
    decl_handle: GreenHandle,
    abs_off: UInt32,
    name: String,
    is_trait: Bool,
    conf_items: List[LocalConformanceItem],
    has_fn_type_err: Bool = False,
    has_fieldwise_init: Bool = False,
) -> TraitConformanceRecord:
    """Build a `TraitConformanceRecord` for a local struct/trait/extension declaration.
    """
    var hdr_pair = _wc_find_child(arena, decl_handle, SyntaxKind.HEADER)
    var hspan = _wc_find_first_non_trivia_span(
        arena, hdr_pair[0], abs_off + hdr_pair[1]
    ) if hdr_pair[0].is_valid() else (
        abs_off,
        abs_off + arena.child_text_len(decl_handle),
    )
    var rec = TraitConformanceRecord(name, name, is_trait, hspan[0], hspan[1])
    rec.conformances = conf_items.copy()
    rec.has_fieldwise_init = has_fieldwise_init
    rec.has_fn_type_conformance_err = has_fn_type_err

    if hdr_pair[0].is_valid():
        var hdr = hdr_pair[0]
        var hn = arena.node_child_count(hdr)
        for i in range(hn):
            var ch = arena.node_child_at(hdr, i)
            if arena.child_kind(ch) == SyntaxKind.PARAM_LIST:
                var raw = _wc_trim(_wc_node_text(arena, ch))
                if raw.startswith("[") and raw.endswith("]"):
                    var inner = String(raw[byte = 1 : raw.byte_length() - 1])
                    var p_segs = _wc_split_arg_list(inner)
                    for pi in range(len(p_segs)):
                        var p = _wc_trim(p_segs[pi])
                        if (
                            p.byte_length() == 0
                            or p == "/"
                            or p == "//"
                            or p == "*"
                        ):
                            continue
                        var pspec = p
                        var eqp0 = _wc_find_top_level_char_pos(
                            pspec, UInt8(ord("="))
                        )
                        if eqp0 >= 0:
                            pspec = _wc_trim(String(pspec[byte=0:eqp0]))
                        var cpos = _wc_find_top_level_char_pos(
                            pspec, UInt8(ord(":"))
                        )
                        var pname = pspec
                        var ptype = String("")
                        if cpos >= 0:
                            pname = _wc_trim(String(pspec[byte=0:cpos]))
                            ptype = _wc_trim(String(pspec[byte = cpos + 1 :]))
                        if pname.startswith("*"):
                            pname = _wc_trim(String(pname[byte=1:]))
                        if pname.byte_length() > 0:
                            rec.param_names.append(pname)
                            rec.param_specs.append(pspec)
                            if _wc_is_type_param_spec(ptype):
                                rec.type_param_names.append(pname)
        if len(rec.param_names) > 0:
            var disp = String(name, "[")
            for pi in range(len(rec.param_names)):
                if pi > 0:
                    disp.write(", ")
                disp.write(rec.param_names[pi])
            disp.write("]")
            rec.display_name = disp^
        var htxt = _wc_trim(_wc_node_text(arena, hdr))
        if htxt.endswith(":"):
            htxt = _wc_trim(String(htxt[byte = 0 : htxt.byte_length() - 1]))
        var wpos = _wc_find_top_level_kw(htxt, "where")
        if wpos >= 0:
            var pw = parse_where_constraint_text(
                _wc_trim(String(htxt[byte = wpos + 5 :]))
            )
            if _wc_trim(pw.cond_text).byte_length() > 0:
                rec.header_where_clauses.append(_wc_trim(pw.cond_text))

    var blk_pair = _wc_find_child(arena, decl_handle, SyntaxKind.BLOCK)
    if blk_pair[0].is_valid():
        var blk = blk_pair[0]
        var boff = abs_off + blk_pair[1]
        var running = UInt32(0)
        var bn = arena.node_child_count(blk)
        for i in range(bn):
            var ch = arena.node_child_at(blk, i)
            var k = arena.child_kind(ch)
            var clen = arena.child_text_len(ch)
            if k == SyntaxKind.DECL_FUNC:
                var m_opt = _wc_parse_method_decl_info(
                    arena, ch, boff + running
                )
                if case .some(ref mi) = m_opt:
                    if mi.name == "__init__":
                        for ai in range(len(mi.signature.args)):
                            if mi.signature.args[ai].name == "copy":
                                rec.has_explicit_copy_init = True
                            elif (
                                mi.signature.args[ai].name == "take"
                                or mi.signature.args[ai].name == "move"
                            ):
                                rec.has_explicit_move_init = True
                    rec.methods.append(mi.copy())
            elif k == SyntaxKind.DECL_VAR:
                var vh_pair = _wc_find_child(arena, ch, SyntaxKind.HEADER)
                if vh_pair[0].is_valid():
                    var vtxt = _wc_trim(_wc_node_text(arena, vh_pair[0]))
                    if vtxt.startswith("var "):
                        vtxt = _wc_trim(String(vtxt[byte=4:]))
                        var cpos = _wc_find_top_level_char_pos(
                            vtxt, UInt8(ord(":"))
                        )
                        if cpos > 0:
                            var fnm = _wc_trim(String(vtxt[byte=0:cpos]))
                            var rhs = _wc_trim(String(vtxt[byte = cpos + 1 :]))
                            var eqp = _wc_find_top_level_char_pos(
                                rhs, UInt8(ord("="))
                            )
                            if eqp >= 0:
                                rhs = _wc_trim(String(rhs[byte=0:eqp]))
                            var fsp = _wc_find_first_non_trivia_span(
                                arena, vh_pair[0], boff + running + vh_pair[1]
                            )
                            rec.fields.append((fnm, rhs, fsp[0], fsp[1]))
            elif k == SyntaxKind.DECL_ALIAS or k == SyntaxKind.DECL_COMPTIME:
                var ah_pair = _wc_find_child(arena, ch, SyntaxKind.HEADER)
                if ah_pair[0].is_valid():
                    var atxt = _wc_trim(_wc_node_text(arena, ah_pair[0]))
                    if atxt.startswith("comptime "):
                        atxt = _wc_trim(String(atxt[byte=9:]))
                    elif atxt.startswith("alias "):
                        atxt = _wc_trim(String(atxt[byte=6:]))
                    var eqp = _wc_find_top_level_assign_eq(atxt)
                    var has_def = eqp >= 0
                    var lhs = _wc_trim(
                        String(atxt[byte=0:eqp])
                    ) if has_def else atxt
                    var rhs = _wc_trim(
                        String(atxt[byte = eqp + 1 :])
                    ) if has_def else String("")
                    var cpos = _wc_find_top_level_char_pos(lhs, UInt8(ord(":")))
                    var anm = (
                        _wc_trim(String(lhs[byte=0:cpos])) if cpos >= 0 else lhs
                    )
                    var lb = _wc_find_top_level_char_pos(anm, UInt8(ord("[")))
                    if lb >= 0:
                        anm = _wc_trim(String(anm[byte=0:lb]))
                    var req_ty = _wc_trim(
                        String(lhs[byte = cpos + 1 :])
                    ) if cpos >= 0 else String("")
                    var wcond = String("")
                    var wpos = _wc_find_top_level_kw(req_ty, "where")
                    if wpos >= 0:
                        wcond = _wc_trim(String(req_ty[byte = wpos + 5 :]))
                        req_ty = _wc_trim(String(req_ty[byte=0:wpos]))
                    else:
                        var wpos_n = _wc_find_top_level_kw(anm, "where")
                        if wpos_n >= 0:
                            wcond = _wc_trim(String(anm[byte = wpos_n + 5 :]))
                            anm = _wc_trim(String(anm[byte=0:wpos_n]))
                    var asp = _wc_find_first_non_trivia_span(
                        arena, ah_pair[0], boff + running + ah_pair[1]
                    )
                    if anm.byte_length() > 0:
                        rec.aliases.append(
                            TraitAliasDeclInfo(
                                anm, req_ty, wcond, rhs, has_def, asp[0], asp[1]
                            )
                        )
            running += clen
    return rec^


def _wc_split_trait_comp_parts(raw: String) -> List[String]:
    var out = List[String]()
    var b = raw.as_bytes()
    var n = len(b)
    var dp = 0
    var db = 0
    var s = 0
    for i in range(n):
        var c = b[i]
        if c == UInt8(ord("(")):
            dp += 1
        elif c == UInt8(ord(")")) and dp > 0:
            dp -= 1
        elif c == UInt8(ord("[")):
            db += 1
        elif c == UInt8(ord("]")) and db > 0:
            db -= 1
        elif c == UInt8(ord("&")) and dp == 0 and db == 0:
            var part = _wc_trim(String(StringSpan(unsafe_from_utf8=b[s:i])))
            if part.byte_length() > 0:
                out.append(part^)
            s = i + 1
    var tail = _wc_trim(String(StringSpan(unsafe_from_utf8=b[s:])))
    if tail.byte_length() > 0:
        out.append(tail^)
    return out^


def _wc_is_builtin_std_trait(name: String) -> Bool:
    var t = _wc_trim(name)
    return (
        t == "AnyType"
        or t == "Copyable"
        or t == "Deinitable"
        or t == "ImplicitlyCopyable"
        or t == "Movable"
        or t == "RegisterPassable"
        or t == "TrivialRegisterPassable"
    )


def _wc_canonical_trait_display(raw: String) -> String:
    var parts = _wc_split_trait_comp_parts(raw)
    if len(parts) <= 1:
        return _wc_trim(raw)
    var canon = canonicalize_trait_composition(parts)
    # Match upstream `std.*` traits ordered before user-module traits (`Deinitable & Base`).
    var std_parts = List[String]()
    var usr_parts = List[String]()
    for i in range(len(canon)):
        if _wc_is_builtin_std_trait(canon[i]):
            std_parts.append(canon[i])
        else:
            usr_parts.append(canon[i])
    var out = String("")
    for i in range(len(std_parts)):
        if out.byte_length() > 0:
            out.write(" & ")
        out.write(std_parts[i])
    for i in range(len(usr_parts)):
        if out.byte_length() > 0:
            out.write(" & ")
        out.write(usr_parts[i])
    return out^


# upstream: Mojo/lib/MojoParser/Constraints.cpp:43-59
# upstream: Mojo/lib/MojoParser/ASTType.cpp:444-462
def check_call_param_trait_bounds(
    fn_sig: DeclSignature,
    fn_decl_start: UInt32,
    fn_decl_end: UInt32,
    arg_types: List[String],
    arg_indets: List[Bool],
    call_start: UInt32,
    call_end: UInt32,
    assumptions: List[WhereClause],
    local_type_names: Dict[String, Tuple[UInt32, UInt32]],
    mut ctx: ResolverContext,
    scope: ModuleScope,
    line_index: FileLineIndex,
    mut body: TypedBody,
    nonmaterializable_types: Set[String] = Set[String](),
    local_trait_names: Set[String] = Set[String](),
    in_scope_param_bounds: Dict[String, String] = Dict[String, String](),
    arg_names: List[String] = List[String](),
) -> Bool:
    """Check call argument types against local generic trait bounds & surface `ConformanceNote`s.
    """
    if len(fn_sig.params) == 0 or len(arg_types) == 0:
        return False
    # Map each param name to its declared trait bound (if any non-trivial bound).
    var param_bounds = Dict[String, String]()
    for pi in range(len(fn_sig.params)):
        ref p = fn_sig.params[pi]
        var pt = _wc_trim(p.type_name)
        if (
            p.name.byte_length() == 0
            or pt.byte_length() == 0
            or pt == "AnyType"
            or pt == "Int"
            or pt == "Bool"
            or pt == "DType"
            or pt == "String"
            or pt.startswith("type_of(")
            or pt.startswith("Origin")
            or pt.startswith("AddressSpace")
            or "def(" in pt
            or "def[" in pt
            or "fn(" in pt
            or "fn[" in pt
        ):
            continue
        param_bounds[p.name] = pt

    if len(param_bounds) == 0:
        return False

    var st = InferenceState(fuel_limit=UInt32(256))
    var assumption_texts = List[String]()
    for ai in range(len(assumptions)):
        assumption_texts.append(assumptions[ai].raw_text)

    for ai in range(len(arg_types)):
        var fa_idx = ai
        if ai < len(arg_names) and arg_names[ai].byte_length() > 0:
            fa_idx = -1
            for _fi in range(len(fn_sig.args)):
                if fn_sig.args[_fi].name == arg_names[ai]:
                    fa_idx = _fi
                    break
            if fa_idx < 0:
                continue
        elif ai >= len(fn_sig.args):
            break
        ref fa = fn_sig.args[fa_idx]
        var arg_ty = _wc_trim(arg_types[ai])
        if (
            arg_ty.byte_length() == 0
            or arg_ty.startswith("ref ")
            or arg_ty.startswith("ref[")
        ):
            continue
        var at_head = arg_ty
        var lb_a = at_head.find("[")
        if lb_a:
            at_head = _wc_trim(String(at_head[byte = 0 : lb_a.value()]))
        var expected_p = _wc_trim(fa.type_name)
        if expected_p.startswith("*"):
            expected_p = _wc_trim(String(expected_p[byte=1:]))

        # Handle generic type-param argument `val: T` where `T: OrigBound` (`ExprNodes.cpp:1150-1268`).
        if at_head in in_scope_param_bounds and not ("[" in arg_ty):
            if case .some(bound_str) = param_bounds.find(expected_p):
                var orig_b = _wc_trim(
                    in_scope_param_bounds.find(at_head).or_else(String(""))
                )
                if orig_b.byte_length() > 0 and not _wc_is_non_trait_param_type(
                    orig_b
                ):
                    var merged_ts = _wc_split_trait_comp_parts(orig_b)
                    var extra_ts = get_trait_bound_from_assumptions(
                        at_head, assumptions
                    )
                    for ei in range(len(extra_ts)):
                        var et = _wc_trim(extra_ts[ei])
                        if et.byte_length() > 0 and not (et in merged_ts):
                            merged_ts.append(et)
                    var req_ts = _wc_split_trait_comp_parts(bound_str)
                    var satisfied = len(req_ts) > 0
                    for rqi in range(len(req_ts)):
                        var rqt = _wc_trim(req_ts[rqi])
                        if rqt.byte_length() == 0:
                            continue
                        var rq_ok = False
                        for mi in range(len(merged_ts)):
                            var mt = _wc_trim(merged_ts[mi])
                            if mt == rqt or is_subtrait_by_name(
                                ctx, scope, mt, rqt
                            ):
                                rq_ok = True
                                break
                        if not rq_ok:
                            satisfied = False
                            break
                    if not satisfied:
                        var disp_arg = String("")
                        for mi in range(len(merged_ts)):
                            var mt = _wc_trim(merged_ts[mi])
                            if mt == "AnyType" and len(merged_ts) > 1:
                                continue
                            if disp_arg.byte_length() > 0:
                                disp_arg.write(" & ")
                            disp_arg.write(mt)
                        if disp_arg.byte_length() == 0:
                            disp_arg = orig_b
                        var disp_bound_g = _wc_canonical_trait_display(
                            bound_str
                        )
                        var notes_g = List[DiagNote]()
                        var flc_g = line_index.line_col(fn_decl_start)
                        notes_g.append(
                            DiagNote(
                                String("function declared here"),
                                TextSpan(
                                    body.file_path,
                                    fn_decl_start,
                                    fn_decl_end,
                                    flc_g[0],
                                    flc_g[1],
                                ),
                            )
                        )
                        _ = body.emit_error(
                            String("E_TRAIT_CONFORMANCE"),
                            String(
                                "invalid call to '",
                                fn_sig.name,
                                "': value passed to '",
                                fa.name,
                                "' cannot be converted from '",
                                disp_arg,
                                "' to '",
                                expected_p,
                                "', value has type '",
                                disp_arg,
                                "' which does not conform to trait '",
                                disp_bound_g,
                                "'",
                            ),
                            call_start,
                            call_end,
                            line_index,
                            notes_g,
                        )
                        return True
            continue

        if ai < len(arg_indets) and arg_indets[ai]:
            continue
        if (
            at_head not in local_type_names
            or at_head in nonmaterializable_types
            or at_head in local_trait_names
        ):
            continue

        if case .some(bound_str) = param_bounds.find(expected_p):
            var cr = conforms_by_name(
                ctx, scope, arg_ty, bound_str, st, assumption_texts
            )
            var should_emit = cr.is_does_not_conform() or (
                cr.is_indeterminate() and len(cr.located_notes) > 0
            )
            if not should_emit:
                continue
            var disp_bound = _wc_canonical_trait_display(bound_str)
            var notes = List[DiagNote]()
            # Emit `located_notes` anchored at the conformance entry `where` clause!
            for ni in range(len(cr.located_notes)):
                ref ln = cr.located_notes[ni]
                var nlc = line_index.line_col(ln.start_byte)
                notes.append(
                    DiagNote(
                        ln.message,
                        TextSpan(
                            body.file_path,
                            ln.start_byte,
                            ln.end_byte if ln.end_byte
                            >= ln.start_byte else ln.start_byte,
                            nlc[0],
                            nlc[1],
                        ),
                    )
                )
            var flc = line_index.line_col(fn_decl_start)
            notes.append(
                DiagNote(
                    String("function declared here"),
                    TextSpan(
                        body.file_path,
                        fn_decl_start,
                        fn_decl_end,
                        flc[0],
                        flc[1],
                    ),
                )
            )
            # Attach `'Alias' is aka 'Trait1 & Trait2'` note for trait aliases (`ASTType.cpp:444-462`).
            var al_info = resolve_source_trait_alias_info(ctx, scope, bound_str)
            if (
                al_info[0]
                and al_info[1].byte_length() == 0
                and al_info[2].byte_length() > 0
            ):
                var clc = line_index.line_col(call_start)
                notes.append(
                    DiagNote(
                        String("'", bound_str, "' is aka '", al_info[2], "'"),
                        TextSpan(
                            body.file_path, call_start, call_end, clc[0], clc[1]
                        ),
                    )
                )
            var msg = String(
                "invalid call to '",
                fn_sig.name,
                "': value passed to '",
                fa.name,
                "' cannot be converted from '",
                arg_ty,
                "' to '",
                expected_p,
                "', argument type '",
                arg_ty,
                "' does not conform to trait '",
                disp_bound,
                "'",
            )
            _ = body.emit_error(
                String("E_TRAIT_CONFORMANCE"),
                msg,
                call_start,
                call_end,
                line_index,
                notes,
            )
            return True
    return False


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1150-1268
def check_explicit_type_param_bounds(
    fn_sig: DeclSignature,
    fn_decl_start: UInt32,
    fn_decl_end: UInt32,
    explicit_args: List[String],
    call_start: UInt32,
    call_end: UInt32,
    assumptions: List[WhereClause],
    in_scope_param_bounds: Dict[String, String],
    mut ctx: ResolverContext,
    scope: ModuleScope,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Check explicit type-param args (`needs_needed_trait[T]()`) against merged refined trait bounds.
    """
    if (
        len(fn_sig.params) == 0
        or len(explicit_args) == 0
        or len(in_scope_param_bounds) == 0
    ):
        return False
    var pmap = _wc_lookup_param_map(fn_sig.params, explicit_args)
    if len(pmap) == 0:
        return False
    for i in range(len(fn_sig.params)):
        var pname = fn_sig.params[i].name
        var bound_str = _wc_trim(fn_sig.params[i].type_name)
        var is_sibling_param = False
        for _spi in range(len(fn_sig.params)):
            if _spi != i and fn_sig.params[_spi].name == bound_str:
                is_sibling_param = True
                break
        if (
            bound_str.byte_length() == 0
            or _wc_is_non_trait_param_type(bound_str)
            or "[" in bound_str
            or is_sibling_param
        ):
            continue
        var arg_opt = pmap.find(pname)
        if not arg_opt:
            continue
        var arg_nm = _wc_trim(arg_opt.value())
        if arg_nm.byte_length() == 0 or "[" in arg_nm:
            continue
        if case .some(orig_b) = in_scope_param_bounds.find(arg_nm):
            var extra_ts = get_trait_bound_from_assumptions(arg_nm, assumptions)
            var merged_ts = List[String]()
            var ob_clean = _wc_trim(orig_b)
            if ob_clean.byte_length() > 0:
                var ob_parts = _wc_split_trait_comp_parts(ob_clean)
                for oi in range(len(ob_parts)):
                    var op = _wc_trim(ob_parts[oi])
                    if op.byte_length() > 0 and not (op in merged_ts):
                        merged_ts.append(op)
            for ei in range(len(extra_ts)):
                var et = _wc_trim(extra_ts[ei])
                if et.byte_length() > 0 and not (et in merged_ts):
                    merged_ts.append(et)
            if len(merged_ts) == 0:
                continue
            var req_ts = _wc_split_trait_comp_parts(bound_str)
            var satisfied = len(req_ts) > 0
            for rqi in range(len(req_ts)):
                var rqt = _wc_trim(req_ts[rqi])
                if rqt.byte_length() == 0:
                    continue
                var rqt_is_tr = is_trait_name_in_scope(ctx, scope, rqt)
                if rqt_is_tr == 2:
                    continue
                var rq_ok = False
                for mi in range(len(merged_ts)):
                    var mt = _wc_trim(merged_ts[mi])
                    if mt == rqt or is_subtrait_by_name(ctx, scope, mt, rqt):
                        rq_ok = True
                        break
                if not rq_ok:
                    satisfied = False
                    break
            if not satisfied:
                var disp_refined = String("")
                for mi in range(len(merged_ts)):
                    var mt = _wc_trim(merged_ts[mi])
                    if mt == "AnyType" and len(merged_ts) > 1:
                        continue
                    if disp_refined.byte_length() > 0:
                        disp_refined.write(" & ")
                    disp_refined.write(mt)
                if disp_refined.byte_length() == 0:
                    disp_refined = ob_clean
                var notes = List[DiagNote]()
                var flc = line_index.line_col(fn_decl_start)
                notes.append(
                    DiagNote(
                        String("function declared here"),
                        TextSpan(
                            body.file_path,
                            fn_decl_start,
                            fn_decl_end,
                            flc[0],
                            flc[1],
                        ),
                    )
                )
                _ = body.emit_error(
                    String("E_TRAIT_CONFORMANCE"),
                    String(
                        "invalid call to '",
                        fn_sig.name,
                        "': parameter '",
                        pname,
                        "' expects '",
                        _wc_canonical_trait_display(bound_str),
                        "', but value has type '",
                        disp_refined,
                        "'",
                    ),
                    call_start,
                    call_end,
                    line_index,
                    notes,
                )
                return True
    return False


def _wc_ascii_digits_gt(digits: String, limit: StaticString) -> Bool:
    """Return True if equal-length ASCII digit string `digits` > `limit`."""
    var db = digits.as_bytes()
    var lb = limit.as_bytes()
    if len(db) != len(lb):
        return len(db) > len(lb)
    for i in range(len(db)):
        if db[i] != lb[i]:
            return db[i] > lb[i]
    return False


def _wc_is_hex_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or (b >= UInt8(ord("a")) and b <= UInt8(ord("f")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("F")))
    )


def _wc_hex_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("F")):
        return b + UInt8(32)
    return b


def _wc_is_unary_minus_before(
    cb: Span[UInt8, _], cond_s: Int, lit_start: Int
) -> Bool:
    """Return True if integer literal at `lit_start` is immediately negated by unary `-`.
    """
    var k = lit_start - 1
    while k >= cond_s and _wc_is_ws_byte(cb[k]):
        k -= 1
    if k < cond_s or cb[k] != UInt8(ord("-")):
        return False
    var p = k - 1
    while p >= cond_s and _wc_is_ws_byte(cb[p]):
        p -= 1
    if p < cond_s:
        return True
    var pc = cb[p]
    if (
        pc == UInt8(ord("("))
        or pc == UInt8(ord("["))
        or pc == UInt8(ord("{"))
        or pc == UInt8(ord(","))
        or pc == UInt8(ord(":"))
        or pc == UInt8(ord("<"))
        or pc == UInt8(ord(">"))
        or pc == UInt8(ord("="))
        or pc == UInt8(ord("!"))
        or pc == UInt8(ord("&"))
        or pc == UInt8(ord("|"))
        or pc == UInt8(ord("^"))
        or pc == UInt8(ord("~"))
        or pc == UInt8(ord("+"))
        or pc == UInt8(ord("-"))
        or pc == UInt8(ord("*"))
        or pc == UInt8(ord("/"))
        or pc == UInt8(ord("%"))
    ):
        return True
    if _wc_is_ident_byte(pc):
        var we = p + 1
        var ws = p
        while ws > cond_s and _wc_is_ident_byte(cb[ws - 1]):
            ws -= 1
        var kw = StringSpan(unsafe_from_utf8=cb[ws:we])
        if (
            kw == "and"
            or kw == "or"
            or kw == "not"
            or kw == "if"
            or kw == "else"
            or kw == "in"
            or kw == "is"
        ):
            return True
    return False


def _wc_has_overflow_int_literal(cond_type_str: String) -> Bool:
    """Return True if the top-level condition of `A if <cond> else B` has an integer literal overflowing Int64.
    """
    var cb = cond_type_str.as_bytes()
    var n = len(cb)
    var pd = 0
    var bd = 0
    var cd = 0
    var if_pos = -1
    var if_depth = 0
    var else_pos = -1
    var i = 0
    while i < n:
        var c = cb[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q = c
            i += 1
            while i < n:
                if cb[i] == UInt8(ord("\\")) and i + 1 < n:
                    i += 2
                    continue
                if cb[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0 and _wc_is_ident_byte(c):
            var ks = i
            while i < n and _wc_is_ident_byte(cb[i]):
                i += 1
            var prev_dot = ks > 0 and cb[ks - 1] == UInt8(ord("."))
            if not prev_dot:
                var kw = StringSpan(unsafe_from_utf8=cb[ks:i])
                if kw == "if":
                    if if_pos < 0:
                        if_pos = ks
                    else:
                        if_depth += 1
                elif kw == "else" and if_pos >= 0:
                    if if_depth == 0:
                        else_pos = ks
                        break
                    else:
                        if_depth -= 1
            continue
        i += 1
    if if_pos <= 0 or else_pos <= if_pos + 2:
        return False
    var cond_s = if_pos + 2
    var cond_e = else_pos
    i = cond_s
    while i < cond_e:
        var ch = cb[i]
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            var q = ch
            i += 1
            while i < cond_e:
                if cb[i] == UInt8(ord("\\")) and i + 1 < cond_e:
                    i += 2
                    continue
                if cb[i] == q:
                    i += 1
                    break
                i += 1
            continue
        # Skip identifier tokens so trailing digits (e.g. `x00000000000000000000`) are ignored.
        if (
            (ch >= UInt8(ord("a")) and ch <= UInt8(ord("z")))
            or (ch >= UInt8(ord("A")) and ch <= UInt8(ord("Z")))
            or ch == UInt8(ord("_"))
        ):
            while i < cond_e and _wc_is_ident_byte(cb[i]):
                i += 1
            continue
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            var lit_start = i
            var neg = _wc_is_unary_minus_before(cb, cond_s, lit_start)
            if ch == UInt8(ord("0")) and i + 1 < cond_e:
                var pfx = cb[i + 1]
                if pfx == UInt8(ord("x")) or pfx == UInt8(ord("X")):
                    i += 2
                    var hex_digits = String("")
                    var saw_nz = False
                    while i < cond_e and (
                        _wc_is_hex_byte(cb[i]) or cb[i] == UInt8(ord("_"))
                    ):
                        if cb[i] != UInt8(ord("_")):
                            var lh = _wc_hex_lower(cb[i])
                            if saw_nz or lh != UInt8(ord("0")):
                                saw_nz = True
                                hex_digits += String(
                                    StringSpan(unsafe_from_utf8=cb[i : i + 1])
                                )
                        i += 1
                    var hlen = hex_digits.byte_length()
                    if hlen > 16:
                        return True
                    if hlen == 16:
                        var h0 = _wc_hex_lower(hex_digits.as_bytes()[0])
                        if not neg and h0 >= UInt8(ord("8")):
                            return True
                        if neg:
                            if h0 > UInt8(ord("8")):
                                return True
                            if h0 == UInt8(ord("8")):
                                var hbs = hex_digits.as_bytes()
                                for hi in range(1, 16):
                                    if hbs[hi] != UInt8(ord("0")):
                                        return True
                    continue
                if (
                    pfx == UInt8(ord("b"))
                    or pfx == UInt8(ord("B"))
                    or pfx == UInt8(ord("o"))
                    or pfx == UInt8(ord("O"))
                ):
                    i += 2
                    while i < cond_e and _wc_is_ident_byte(cb[i]):
                        i += 1
                    continue
            var dec_digits = String("")
            var saw_nz_dec = False
            while i < cond_e and (
                (cb[i] >= UInt8(ord("0")) and cb[i] <= UInt8(ord("9")))
                or cb[i] == UInt8(ord("_"))
            ):
                if cb[i] != UInt8(ord("_")):
                    if saw_nz_dec or cb[i] != UInt8(ord("0")):
                        saw_nz_dec = True
                        dec_digits += String(
                            StringSpan(unsafe_from_utf8=cb[i : i + 1])
                        )
                i += 1
            # Ignore float literals (e.g. `1.00000000000000000001` or `1e30`).
            if i < cond_e and (
                cb[i] == UInt8(ord("."))
                or cb[i] == UInt8(ord("e"))
                or cb[i] == UInt8(ord("E"))
            ):
                if cb[i] == UInt8(ord(".")):
                    i += 1
                    while i < cond_e and (
                        (cb[i] >= UInt8(ord("0")) and cb[i] <= UInt8(ord("9")))
                        or cb[i] == UInt8(ord("_"))
                    ):
                        i += 1
                if i < cond_e and (
                    cb[i] == UInt8(ord("e")) or cb[i] == UInt8(ord("E"))
                ):
                    i += 1
                    if i < cond_e and (
                        cb[i] == UInt8(ord("+")) or cb[i] == UInt8(ord("-"))
                    ):
                        i += 1
                    while i < cond_e and (
                        (cb[i] >= UInt8(ord("0")) and cb[i] <= UInt8(ord("9")))
                        or cb[i] == UInt8(ord("_"))
                    ):
                        i += 1
                continue
            var dlen = dec_digits.byte_length()
            if dlen > 19:
                return True
            if dlen == 19:
                if neg:
                    if _wc_ascii_digits_gt(dec_digits, "9223372036854775808"):
                        return True
                else:
                    if _wc_ascii_digits_gt(dec_digits, "9223372036854775807"):
                        return True
            continue
        i += 1
    return False


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:1275-1285
def check_cond_type_call_args(
    fn_sig: DeclSignature,
    fn_decl_start: UInt32,
    fn_decl_end: UInt32,
    explicit_param_texts: List[String],
    arg_types: List[String],
    arg_indets: List[Bool],
    call_start: UInt32,
    call_end: UInt32,
    assumptions: List[WhereClause],
    local_type_names: Dict[String, Tuple[UInt32, UInt32]],
    line_index: FileLineIndex,
    mut body: TypedBody,
    arg_names: List[String] = List[String](),
) -> Bool:
    """Check call args passed into conditional parameter types `A if c else B`.
    """
    if len(arg_types) == 0 or len(fn_sig.args) == 0:
        return False
    var pmap = (
        _wc_lookup_param_map(fn_sig.params, explicit_param_texts) if len(
            explicit_param_texts
        )
        > 0 else Dict[String, String]()
    )
    for ai in range(len(arg_types)):
        var fa_idx = ai
        if ai < len(arg_names) and arg_names[ai].byte_length() > 0:
            fa_idx = -1
            for _fi in range(len(fn_sig.args)):
                if fn_sig.args[_fi].name == arg_names[ai]:
                    fa_idx = _fi
                    break
            if fa_idx < 0:
                continue
        elif ai >= len(fn_sig.args):
            break
        if ai < len(arg_indets) and arg_indets[ai]:
            continue
        var raw_dst = _wc_trim(fn_sig.args[fa_idx].type_name)
        if not (" if " in raw_dst and " else " in raw_dst):
            continue
        var arg_ty = _wc_trim(arg_types[ai])
        if arg_ty.byte_length() == 0:
            continue
        var arg_head = arg_ty
        var lb_a = arg_head.find("[")
        if lb_a:
            arg_head = _wc_trim(String(arg_head[byte = 0 : lb_a.value()]))
        if arg_head not in local_type_names:
            continue
        var sub_dst = (
            _wc_substitute_idents(raw_dst, pmap) if len(pmap) > 0 else raw_dst
        )
        var sel = select_cond_type_arm(sub_dst, assumptions)
        if not sel[1] and _wc_has_overflow_int_literal(sub_dst):
            continue
        var ok = sel[1] and sel[0] == arg_ty
        if not ok:
            var notes = List[DiagNote]()
            var flc = line_index.line_col(fn_decl_start)
            notes.append(
                DiagNote(
                    String("function declared here"),
                    TextSpan(
                        body.file_path,
                        fn_decl_start,
                        fn_decl_end,
                        flc[0],
                        flc[1],
                    ),
                )
            )
            _ = body.emit_error(
                String("E_IMPLICIT_CONVERT"),
                String(
                    "invalid call to '",
                    fn_sig.name,
                    "': value passed to '",
                    fn_sig.args[fa_idx].name,
                    "' cannot be converted from '",
                    arg_ty,
                    "' to '",
                    sel[0],
                    "'",
                ),
                call_start,
                call_end,
                line_index,
                notes,
            )
            return True
    return False


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/Signatures.cpp
def validate_autoparam_deps(
    params: List[ParamSig],
    local_struct_params: Dict[String, List[ParamSig]],
    decl_start: UInt32,
    decl_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Diagnose hole-synthesized inferred parameters depending on non-inferred sibling parameters.
    """
    if len(params) == 0 or len(local_struct_params) == 0:
        return
    var non_inf_names = List[String]()
    for pi in range(len(params)):
        ref p = params[pi]
        if p.name.byte_length() == 0:
            continue
        var pty = _wc_trim(p.type_name)
        var ha = _wc_split_generic_head_and_args(pty)
        var has_hole = False
        for ai in range(len(ha[1])):
            if _wc_trim(ha[1][ai]) == "_":
                has_hole = True
                break
        if has_hole and ha[0].byte_length() > 0:
            if case .some(ref sps) = local_struct_params.find(ha[0]):
                var pmap = Dict[String, String]()
                var n_bind = min(len(sps), len(ha[1]))
                for bi in range(n_bind):
                    var bv = _wc_trim(ha[1][bi])
                    if (
                        bv != "_"
                        and bv.byte_length() > 0
                        and sps[bi].name.byte_length() > 0
                    ):
                        pmap[sps[bi].name] = bv
                var emitted_deps = Set[String]()
                var emitted_variadic = False
                for hi in range(n_bind):
                    if _wc_trim(ha[1][hi]) != "_":
                        continue
                    var raw_h_ty = _wc_trim(sps[hi].type_name)
                    if raw_h_ty.byte_length() == 0:
                        continue
                    var subst_ty = (
                        _wc_substitute_idents(raw_h_ty, pmap) if len(pmap)
                        > 0 else raw_h_ty
                    )
                    for ni in range(len(non_inf_names)):
                        var dep_nm = non_inf_names[ni]
                        if dep_nm in emitted_deps:
                            continue
                        if _wc_has_ident_in_text(subst_ty, dep_nm):
                            emitted_deps.add(dep_nm)
                            if p.is_variadic:
                                if not emitted_variadic:
                                    emitted_variadic = True
                                    _ = body.emit_error(
                                        String("E_AUTOPARAM_DEP"),
                                        String(
                                            "element type parameter '",
                                            ha[0],
                                            "[",
                                            _wc_join_param_names(sps),
                                            (
                                                "]' must be an 'inferred'"
                                                " parameter"
                                            ),
                                        ),
                                        decl_start,
                                        decl_end,
                                        line_index,
                                    )
                            else:
                                _ = body.emit_error(
                                    String("E_AUTOPARAM_DEP"),
                                    String(
                                        "inferred parameter of type '",
                                        subst_ty,
                                        (
                                            "' cannot depend on non-inferred"
                                            " parameter '"
                                        ),
                                        dep_nm,
                                        "'",
                                    ),
                                    decl_start,
                                    decl_end,
                                    line_index,
                                )
        if not p.is_inferred and p.passing_kind != PassingKind.INFERRED:
            non_inf_names.append(p.name)


def _wc_join_param_names(params: List[ParamSig]) -> String:
    var out = String("")
    for i in range(len(params)):
        if i > 0:
            out.write(", ")
        out.write(params[i].name)
    return out^


def _wc_extract_call_names_in_expr(expr: String) -> List[Tuple[String, String]]:
    """Extract `(callee_name, arg_text)` pairs for direct calls in a `where` expression.
    """
    var out = List[Tuple[String, String]]()
    var bs = expr.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        if _wc_is_ident_byte(bs[i]):
            var st = i
            while i < n and _wc_is_ident_byte(bs[i]):
                i += 1
            var nm = String(StringSpan(unsafe_from_utf8=bs[st:i]))
            var prev_dot = st > 0 and bs[st - 1] == UInt8(ord("."))
            var j = i
            while j < n and _wc_is_ws_byte(bs[j]):
                j += 1
            if not prev_dot and j < n and bs[j] == UInt8(ord("(")):
                var depth = 1
                var k = j + 1
                while k < n and depth > 0:
                    if bs[k] == UInt8(ord('"')) or bs[k] == UInt8(ord("'")):
                        k = _wc_skip_quoted(bs, k, n)
                        continue
                    if bs[k] == UInt8(ord("(")):
                        depth += 1
                    elif bs[k] == UInt8(ord(")")):
                        depth -= 1
                    k += 1
                if depth == 0:
                    var args = _wc_trim(
                        String(StringSpan(unsafe_from_utf8=bs[j + 1 : k - 1]))
                    )
                    out.append((nm, args))
            continue
        i += 1
    return out^


# upstream: Mojo/lib/MojoParser/DeclResolver.cpp
def check_where_call_cycles(
    local_fn_sigs: Dict[String, List[DeclSignature]],
    local_struct_method_sigs: Dict[
        String, List[Tuple[DeclSignature, UInt32, UInt32]]
    ],
    local_fn_decl_spans: Dict[String, Tuple[UInt32, UInt32]],
    local_struct_decl_spans: Dict[String, Tuple[UInt32, UInt32]],
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Detect recursive declaration cycles through `where` clauses (including `@implicit` ctors).
    """
    var node_names = List[String]()
    var node_spans = List[Tuple[UInt32, UInt32]]()
    var node_idx = Dict[String, Int]()
    var implicit_ctors = Dict[String, List[Tuple[String, String]]]()
    var edges = List[List[Tuple[Int, UInt32, UInt32]]]()

    for kv in local_fn_sigs.items():
        var fnm = kv.key
        if fnm in node_idx:
            continue
        var sp = local_fn_decl_spans.find(fnm).or_else((UInt32(0), UInt32(0)))
        if len(kv.value) > 0 and kv.value[0].decl_byte_offset > UInt32(0):
            sp = (
                kv.value[0].decl_byte_offset,
                kv.value[0].decl_byte_offset
                + max(UInt32(1), kv.value[0].decl_byte_len),
            )
        node_idx[fnm] = len(node_names)
        node_names.append(fnm)
        node_spans.append(sp)
        edges.append(List[Tuple[Int, UInt32, UInt32]]())

    for kv in local_struct_method_sigs.items():
        var snm = kv.key
        for mi in range(len(kv.value)):
            ref msig = kv.value[mi][0]
            if msig.name != "__init__":
                continue
            if len(msig.where_clauses) == 0 and not msig.is_implicit_conversion:
                continue
            var key = String(snm, ".__init__")
            var sp = (kv.value[mi][1], kv.value[mi][2])
            if key not in node_idx:
                node_idx[key] = len(node_names)
                node_names.append(key)
                node_spans.append(sp)
                edges.append(List[Tuple[Int, UInt32, UInt32]]())
            if msig.is_implicit_conversion:
                for ai in range(len(msig.args)):
                    if msig.args[ai].is_self or msig.args[ai].name == "self":
                        continue
                    var at = _wc_trim(msig.args[ai].type_name)
                    if at.byte_length() > 0:
                        if case .some(ref existing) = implicit_ctors.find(snm):
                            var upd = existing.copy()
                            upd.append((at, key))
                            implicit_ctors[snm] = upd^
                        else:
                            var lst = List[Tuple[String, String]]()
                            lst.append((at, key))
                            implicit_ctors[snm] = lst^
                    break

    if len(node_names) == 0:
        return

    for kv in local_fn_sigs.items():
        if kv.key not in node_idx:
            continue
        var src_i = node_idx.find(kv.key).value()
        for si in range(len(kv.value)):
            ref fsig = kv.value[si]
            for wi in range(len(fsig.where_clauses)):
                var wtxt = fsig.where_clauses[wi].text
                var ws = fsig.decl_byte_offset
                var we = ws + max(UInt32(1), fsig.decl_byte_len)
                var calls = _wc_extract_call_names_in_expr(wtxt)
                for ci in range(len(calls)):
                    var cnm = calls[ci][0]
                    if (
                        cnm == "conforms_to"
                        or cnm == "identical"
                        or cnm == "type_of"
                    ):
                        continue
                    if case .some(dst_i) = node_idx.find(cnm):
                        edges[src_i].append((dst_i, ws, we))
                    if case .some(ref cal_sigs) = local_fn_sigs.find(cnm):
                        var inner_calls = _wc_extract_call_names_in_expr(
                            calls[ci][1]
                        )
                        if len(cal_sigs) > 0 and len(inner_calls) > 0:
                            for ai in range(len(cal_sigs[0].args)):
                                var dst_ty = _wc_trim(
                                    cal_sigs[0].args[ai].type_name
                                )
                                if case .some(ref ictors) = implicit_ctors.find(
                                    dst_ty
                                ):
                                    for ici in range(len(ictors)):
                                        for ici2 in range(len(inner_calls)):
                                            if (
                                                inner_calls[ici2][0]
                                                == ictors[ici][0]
                                            ):
                                                if case .some(
                                                    cd_i
                                                ) = node_idx.find(
                                                    ictors[ici][1]
                                                ):
                                                    edges[src_i].append(
                                                        (cd_i, ws, we)
                                                    )

    for kv in local_struct_method_sigs.items():
        var key = String(kv.key, ".__init__")
        if key not in node_idx:
            continue
        var src_i = node_idx.find(key).value()
        for mi in range(len(kv.value)):
            ref msig = kv.value[mi][0]
            if msig.name != "__init__":
                continue
            var ws = kv.value[mi][1]
            var we = kv.value[mi][2]
            for wi in range(len(msig.where_clauses)):
                var calls = _wc_extract_call_names_in_expr(
                    msig.where_clauses[wi].text
                )
                for ci in range(len(calls)):
                    var cnm = calls[ci][0]
                    if (
                        cnm == "conforms_to"
                        or cnm == "identical"
                        or cnm == "type_of"
                    ):
                        continue
                    if case .some(dst_i) = node_idx.find(cnm):
                        edges[src_i].append((dst_i, ws, we))
                    if case .some(ref cal_sigs) = local_fn_sigs.find(cnm):
                        if len(cal_sigs) > 0:
                            var inner_calls = _wc_extract_call_names_in_expr(
                                calls[ci][1]
                            )
                            var arg_t = _wc_trim(calls[ci][1])
                            var is_int_lit_arg = arg_t.byte_length() > 0
                            var _abs = arg_t.as_bytes()
                            for _abi in range(len(_abs)):
                                var _ab = _abs[_abi]
                                if not (
                                    (
                                        _ab >= UInt8(ord("0"))
                                        and _ab <= UInt8(ord("9"))
                                    )
                                    or (_abi == 0 and _ab == UInt8(ord("-")))
                                ):
                                    is_int_lit_arg = False
                                    break
                            for ai in range(len(cal_sigs[0].args)):
                                var dst_ty = _wc_trim(
                                    cal_sigs[0].args[ai].type_name
                                )
                                if (
                                    is_int_lit_arg
                                    and (dst_ty == "Int" or dst_ty == "SIMD")
                                    and kv.key == "SIMD"
                                ):
                                    edges[src_i].append((src_i, ws, we))
                                if case .some(ref ictors) = implicit_ctors.find(
                                    dst_ty
                                ):
                                    for ici in range(len(ictors)):
                                        for ici2 in range(len(inner_calls)):
                                            if (
                                                inner_calls[ici2][0]
                                                == ictors[ici][0]
                                            ):
                                                if case .some(
                                                    cd_i
                                                ) = node_idx.find(
                                                    ictors[ici][1]
                                                ):
                                                    edges[src_i].append(
                                                        (cd_i, ws, we)
                                                    )

    var color = List[Int](capacity=len(node_names))
    for _ in range(len(node_names)):
        color.append(0)
    var reported = Set[Int]()
    for start_i in range(len(node_names)):
        if len(edges[start_i]) == 0 or start_i in reported:
            continue
        var stack = List[Tuple[Int, Int]]()
        stack.append((start_i, 0))
        color[start_i] = 1
        while len(stack) > 0:
            var top_idx = len(stack) - 1
            var u = stack[top_idx][0]
            var ei = stack[top_idx][1]
            if ei >= len(edges[u]):
                color[u] = 2
                _ = stack.pop()
                continue
            stack[top_idx] = (u, ei + 1)
            var v = edges[u][ei][0]
            var e_s = edges[u][ei][1]
            var e_e = edges[u][ei][2]
            if color[v] == 1 and v not in reported:
                var report_v = v
                var report_u = u
                if not (".__init__" in node_names[report_v]) and (
                    ".__init__" in node_names[report_u]
                ):
                    var tmp_r = report_v
                    report_v = report_u
                    report_u = tmp_r
                reported.add(report_v)
                reported.add(report_u)
                var nm = node_names[report_v]
                if report_u == report_v and nm.endswith(".__init__"):
                    nm = String("__init__")
                var vsp = node_spans[report_v]
                var notes = List[DiagNote]()
                var elc = line_index.line_col(e_s)
                var vlc = line_index.line_col(vsp[0])
                var ulc = line_index.line_col(node_spans[report_u][0])
                notes.append(
                    DiagNote(
                        String("referenced from here"),
                        TextSpan(body.file_path, e_s, e_e, elc[0], elc[1]),
                    )
                )
                if report_u != report_v:
                    notes.append(
                        DiagNote(
                            String("referenced through this use"),
                            TextSpan(
                                body.file_path,
                                node_spans[report_u][0],
                                node_spans[report_u][1],
                                ulc[0],
                                ulc[1],
                            ),
                        )
                    )
                notes.append(
                    DiagNote(
                        String("by declaration '", nm, "'"),
                        TextSpan(
                            body.file_path, vsp[0], vsp[1], vlc[0], vlc[1]
                        ),
                    )
                )
                _ = body.emit_error(
                    String("E_RECURSIVE_DECL"),
                    String(
                        (
                            "attempt to resolve a recursive reference to"
                            " declaration '"
                        ),
                        nm,
                        "'",
                    ),
                    vsp[0],
                    vsp[1],
                    line_index,
                    notes,
                )
            elif color[v] == 0:
                color[v] = 1
                stack.append((v, 0))


# ===-----------------------------------------------------------------------===#
# D4c Shared Helpers: Bracket Param Assumptions, Signature Deferral & Shedding
# ===-----------------------------------------------------------------------===#


def _wc_is_non_trait_param_type(tname: String) -> Bool:
    var b = _wc_trim(tname)
    if b.byte_length() == 0 or b == "AnyType" or b == "type_of(AnyType)":
        return True
    if (
        b == "Int"
        or b == "Bool"
        or b == "UInt"
        or b == "String"
        or b == "StaticString"
    ):
        return True
    if (
        b == "DType"
        or b == "AddressSpace"
        or b == "Float64"
        or b == "Float32"
        or b == "Float16"
    ):
        return True
    if (
        b.startswith("Int")
        or b.startswith("UInt")
        or b.startswith("SIMD[")
        or b.startswith("Scalar[")
    ):
        return True
    if (
        b.startswith("Origin")
        or b == "MutOrigin"
        or b == "ImmOrigin"
        or b == "AnyOrigin"
    ):
        return True
    if (
        b.startswith("type_of(")
        or b.startswith("def(")
        or b.startswith("def[")
        or b.startswith("fn(")
        or b.startswith("fn[")
    ):
        return True
    return False


def _wc_append_transitive_trait_bounds(
    subj: String,
    tr: String,
    local_struct_raw_traits: Dict[String, List[String]],
    mut seen: Set[String],
    mut out: List[WhereClause],
):
    var key = String(subj, "::", tr)
    if key in seen:
        return
    seen.add(key)
    out.append(parse_where_clause(String("conforms_to(", subj, ", ", tr, ")")))
    if case .some(ref raw_ts) = local_struct_raw_traits.find(tr):
        for i in range(len(raw_ts)):
            var rt = _wc_trim(raw_ts[i])
            if " where " in rt or rt.startswith("not "):
                continue
            var parts = _wc_split_trait_comp_parts(rt)
            for pi in range(len(parts)):
                var pt = _wc_trim(parts[pi])
                if pt.byte_length() > 0 and not _wc_is_non_trait_param_type(pt):
                    _wc_append_transitive_trait_bounds(
                        subj, pt, local_struct_raw_traits, seen, out
                    )


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/Constraints.cpp:100-155
def extract_param_trait_bound_assumptions(
    params: List[ParamSig],
    local_struct_names: Dict[String, Tuple[UInt32, UInt32]],
    prefix: String = "",
    local_struct_raw_traits: Dict[String, List[String]] = Dict[
        String, List[String]
    ](),
    local_struct_sigs: Dict[String, DeclSignature] = Dict[
        String, DeclSignature
    ](),
) -> List[WhereClause]:
    """Turn bracket parameter trait bounds (`[T: Copyable & Movable]`) into `conforms_to(...)` assumptions.
    """
    var out = List[WhereClause]()
    var seen = Set[String]()
    for i in range(len(params)):
        ref p = params[i]
        var pname = p.name
        if pname.byte_length() == 0:
            continue
        var subj = String(prefix, pname) if prefix.byte_length() > 0 else pname
        var raw_ty = _wc_trim(p.type_name)
        if raw_ty.byte_length() == 0:
            continue
        # Non-`thin` closure parameter types refine `Copyable` & `Movable` (`iter/__init__.mojo:835`).
        if (
            raw_ty.startswith("def(")
            or raw_ty.startswith("def[")
            or raw_ty.startswith("fn(")
            or raw_ty.startswith("fn[")
        ) and not (" thin " in raw_ty or " thin->" in raw_ty):
            _wc_append_transitive_trait_bounds(
                subj, String("Copyable"), local_struct_raw_traits, seen, out
            )
            _wc_append_transitive_trait_bounds(
                subj, String("Movable"), local_struct_raw_traits, seen, out
            )
            continue
        var parts = _wc_split_trait_comp_parts(raw_ty)
        for pi in range(len(parts)):
            var tr = _wc_trim(parts[pi])
            if tr.byte_length() == 0 or _wc_is_non_trait_param_type(tr):
                continue
            var lp = _wc_find_top_level_char_pos(tr, UInt8(ord("[")))
            var tr_head = _wc_trim(String(tr[byte=0:lp])) if lp > 0 else tr
            # Do not treat a concrete local struct param (`[F: MyStruct]`) as a trait bound;
            # local traits live in `local_struct_names` (decl spans) but NOT in `local_struct_sigs`.
            if len(local_struct_sigs) > 0:
                if tr_head in local_struct_sigs:
                    continue
            elif (
                tr_head in local_struct_names
                and tr_head not in local_struct_raw_traits
            ):
                continue
            _wc_append_transitive_trait_bounds(
                subj, tr, local_struct_raw_traits, seen, out
            )
    return out^


def _wc_split_generic_head_and_args(raw: String) -> Tuple[String, List[String]]:
    var s = _wc_trim(raw)
    var lp = _wc_find_top_level_char_pos(s, UInt8(ord("[")))
    if lp <= 0:
        return (s, List[String]())
    var sb = s.as_bytes()
    var d = 0
    var rp = -1
    for i in range(lp, len(sb)):
        if sb[i] == UInt8(ord("[")):
            d += 1
        elif sb[i] == UInt8(ord("]")):
            d -= 1
            if d == 0:
                rp = i
                break
    if rp <= lp:
        return (s, List[String]())
    var head = _wc_trim(String(StringSpan(unsafe_from_utf8=sb[:lp])))
    var inner = String(StringSpan(unsafe_from_utf8=sb[lp + 1 : rp]))
    var args = _wc_split_arg_list(inner)
    return (head, args^)


def _wc_strip_type_prefix_mods(raw: String) -> String:
    var s = _wc_trim(raw)
    if s.startswith("ref["):
        var sb = s.as_bytes()
        var d = 0
        for i in range(3, len(sb)):
            if sb[i] == UInt8(ord("[")):
                d += 1
            elif sb[i] == UInt8(ord("]")):
                d -= 1
                if d == 0:
                    s = _wc_trim(
                        String(StringSpan(unsafe_from_utf8=sb[i + 1 :]))
                    )
                    break
    for _ in range(3):
        if s.startswith("var "):
            s = _wc_trim(String(s[byte=4:]))
        elif s.startswith("read "):
            s = _wc_trim(String(s[byte=5:]))
        elif s.startswith("mut "):
            s = _wc_trim(String(s[byte=4:]))
        elif s.startswith("out "):
            s = _wc_trim(String(s[byte=4:]))
        elif s.startswith("deinit "):
            s = _wc_trim(String(s[byte=7:]))
        elif s.startswith("owned "):
            s = _wc_trim(String(s[byte=6:]))
        elif s.startswith("borrowed "):
            s = _wc_trim(String(s[byte=9:]))
        elif s.startswith("ref "):
            s = _wc_trim(String(s[byte=4:]))
        else:
            break
    return s


def _wc_strip_self_dot(raw: String) -> String:
    var bs = raw.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    while i < n:
        if i + 5 <= n and StringSpan(unsafe_from_utf8=bs[i : i + 5]) == "Self.":
            var prev_ok = i == 0 or not _wc_is_ident_byte(bs[i - 1])
            if prev_ok:
                i += 5
                continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


comptime _WC_SELF_ALIAS_MAX_BYTES: Int = 4096
comptime _WC_SELF_ALIAS_HARD_CAP: Int = 16384


def _wc_skip_quoted(bs: Span[UInt8, _], start: Int) -> Int:
    var n = len(bs)
    var q = bs[start]
    if start + 2 < n and bs[start + 1] == q and bs[start + 2] == q:
        var i = start + 3
        while i < n:
            if bs[i] == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if i + 2 < n and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
            i += 1
        return n
    var i = start + 1
    while i < n:
        if bs[i] == UInt8(ord("\\")) and i + 1 < n:
            i += 2
            continue
        if bs[i] == q:
            return i + 1
        i += 1
    return n


def _wc_expand_self_aliases(
    raw: String, owner_alias_rhs: Dict[String, String]
) -> String:
    """Expand `Self.<alias>` references using enclosing struct alias RHS bindings (cycle- & size-safe).
    """
    if len(owner_alias_rhs) == 0 or raw.byte_length() == 0:
        return raw
    var max_bytes = max(
        _WC_SELF_ALIAS_MAX_BYTES,
        min(raw.byte_length() * 4, _WC_SELF_ALIAS_HARD_CAP),
    )
    var cur = raw
    for _ in range(8):
        var bs = cur.as_bytes()
        var n = len(bs)
        var out = String("")
        var changed = False
        var overflow = False
        var i = 0
        while i < n:
            var c = bs[i]
            if c == UInt8(ord('"')) or c == UInt8(ord("'")):
                var q_end = _wc_skip_quoted(bs, i)
                var q_len = q_end - i
                if out.byte_length() + q_len > max_bytes:
                    overflow = True
                    break
                out.write(StringSpan(unsafe_from_utf8=bs[i:q_end]))
                i = q_end
                continue
            if (
                i + 5 <= n
                and StringSpan(unsafe_from_utf8=bs[i : i + 5]) == "Self."
            ):
                var prev_ok = i == 0 or not _wc_is_ident_byte(bs[i - 1])
                if prev_ok:
                    var j = i + 5
                    while j < n and _wc_is_ident_byte(bs[j]):
                        j += 1
                    if j > i + 5:
                        var mem = String(
                            StringSpan(unsafe_from_utf8=bs[i + 5 : j])
                        )
                        if case .some(ref rhs) = owner_alias_rhs.find(mem):
                            var r_clean = _wc_trim(rhs)
                            if r_clean.byte_length() > 0 and r_clean != String(
                                "Self.", mem
                            ):
                                if (
                                    out.byte_length() + r_clean.byte_length()
                                    > max_bytes
                                ):
                                    overflow = True
                                    break
                                out.write(r_clean)
                                i = j
                                changed = True
                                continue
            if out.byte_length() + 1 > max_bytes:
                overflow = True
                break
            out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
            i += 1
        if overflow:
            return cur^
        cur = out^
        if not changed:
            break
    return cur^


def _wc_is_type_param_name(
    name: String, params: List[ParamSig], owner_params: List[ParamSig]
) -> Bool:
    var nm = _wc_trim(name)
    if nm.startswith("Self."):
        nm = _wc_trim(String(nm[byte=5:]))
    for i in range(len(params)):
        if params[i].name == nm:
            return not _wc_is_non_trait_param_type_strict(params[i].type_name)
    for i in range(len(owner_params)):
        if owner_params[i].name == nm:
            return not _wc_is_non_trait_param_type_strict(
                owner_params[i].type_name
            )
    return False


def _wc_is_non_trait_param_type_strict(tname: String) -> Bool:
    var b = _wc_trim(tname)
    if (
        b == "Int"
        or b == "Bool"
        or b == "UInt"
        or b == "String"
        or b == "StaticString"
    ):
        return True
    if (
        b == "DType"
        or b == "AddressSpace"
        or b == "Float64"
        or b == "Float32"
        or b == "Float16"
    ):
        return True
    if (
        b.startswith("Int")
        or b.startswith("UInt")
        or b.startswith("Origin")
        or b == "MutOrigin"
        or b == "ImmOrigin"
    ):
        return True
    return False


def _wc_find_local_struct_cond_for_trait(
    arena: GreenArena,
    head: String,
    args: List[String],
    trait_name: String,
    local_struct_sigs: Dict[String, DeclSignature],
    local_struct_raw_traits: Dict[String, List[String]],
) -> Optional[String]:
    _ = arena
    if case .some(ref raw_ts) = local_struct_raw_traits.find(head):
        for i in range(len(raw_ts)):
            var rt = _wc_trim(raw_ts[i])
            var wp = _wc_find_top_level_kw(rt, "where")
            if wp > 0:
                var tr_part = _wc_trim(String(rt[byte=0:wp]))
                if tr_part == trait_name:
                    var cond_raw = _wc_trim(String(rt[byte = wp + 5 :]))
                    var pw = parse_where_constraint_text(cond_raw)
                    var cond = _wc_strip_self_dot(_wc_trim(pw.cond_text))
                    if cond.byte_length() > 0:
                        if case .some(ref ssig) = local_struct_sigs.find(head):
                            var pm = _wc_lookup_param_map(ssig.params, args)
                            if len(pm) > 0:
                                cond = _wc_substitute_idents(cond, pm)
                        return Optional(cond)
    return None


def _wc_collect_hole_assumptions(
    ty_text: String,
    access_prefix: String,
    local_struct_sigs: Dict[String, DeclSignature],
    local_struct_raw_traits: Dict[String, List[String]],
    mut dctx: DeferredTypingContext,
):
    """Propagate constraints on auto-parameterized `_` holes (`PositiveOnly[_]`, `WantsCopyable[CondCopyable[_]]`).
    """
    var clean = _wc_strip_type_prefix_mods(ty_text)
    var ha = _wc_split_generic_head_and_args(clean)
    var head = ha[0]
    ref args = ha[1]
    if head.byte_length() == 0:
        return
    if case .some(ref ssig) = local_struct_sigs.find(head):
        if len(ssig.params) == 0:
            return
        var eff_args = args.copy()
        if len(eff_args) == 0 and len(ssig.params) > 0:
            # Bare `x: PositiveOnly` treats all params as `_` holes.
            for _ in range(len(ssig.params)):
                eff_args.append(String("_"))
        var pmap = Dict[String, String]()
        var has_hole = False
        for pi in range(min(len(ssig.params), len(eff_args))):
            var av = _wc_trim(eff_args[pi])
            var pn = ssig.params[pi].name
            if av == "_":
                has_hole = True
                pmap[pn] = String(access_prefix, ".", pn)
            elif "[" in av and "_" in av:
                has_hole = True
                var inner_acc = String(access_prefix, ".", pn)
                pmap[pn] = inner_acc
                var iha = _wc_split_generic_head_and_args(av)
                # If the outer struct's body/param requires `pn: Trait` and `iha` conditionally conforms,
                # propagate the reduced condition onto the nested hole.
                var tr_req = _wc_trim(ssig.params[pi].type_name)
                if tr_req.byte_length() > 0 and tr_req != "AnyType":
                    var tr_parts = _wc_split_trait_comp_parts(tr_req)
                    for tpi in range(len(tr_parts)):
                        var cond_opt = _wc_find_local_struct_cond_for_trait(
                            GreenArena(),
                            iha[0],
                            iha[1],
                            _wc_trim(tr_parts[tpi]),
                            local_struct_sigs,
                            local_struct_raw_traits,
                        )
                        if case .some(c_red) = cond_opt:
                            if case .some(ref isig) = local_struct_sigs.find(
                                iha[0]
                            ):
                                var ipm = Dict[String, String]()
                                for ipi in range(
                                    min(len(isig.params), len(iha[1]))
                                ):
                                    if _wc_trim(iha[1][ipi]) == "_":
                                        ipm[isig.params[ipi].name] = String(
                                            inner_acc,
                                            ".",
                                            isig.params[ipi].name,
                                        )
                                    else:
                                        ipm[isig.params[ipi].name] = _wc_trim(
                                            iha[1][ipi]
                                        )
                                dctx.add_auto_param_assumption(
                                    _wc_substitute_idents(c_red, ipm)
                                )
                for wi in range(len(ssig.where_clauses)):
                    var wsub = _wc_substitute_idents(
                        _wc_strip_self_dot(ssig.where_clauses[wi].text), pmap
                    )
                    if wsub.startswith("conforms_to("):
                        var lp_c = wsub.find("(")
                        var cm_c = _wc_find_top_level_char_pos(
                            wsub, UInt8(ord(","))
                        )
                        var rp_c = wsub.rfind(")")
                        if lp_c and rp_c and cm_c > lp_c.value():
                            var c_tr = _wc_trim(
                                String(wsub[byte = cm_c + 1 : rp_c.value()])
                            )
                            var cond_opt = _wc_find_local_struct_cond_for_trait(
                                GreenArena(),
                                iha[0],
                                iha[1],
                                c_tr,
                                local_struct_sigs,
                                local_struct_raw_traits,
                            )
                            if case .some(c_red) = cond_opt:
                                if case .some(
                                    ref isig
                                ) = local_struct_sigs.find(iha[0]):
                                    var ipm = Dict[String, String]()
                                    for ipi in range(
                                        min(len(isig.params), len(iha[1]))
                                    ):
                                        if _wc_trim(iha[1][ipi]) == "_":
                                            ipm[isig.params[ipi].name] = String(
                                                inner_acc,
                                                ".",
                                                isig.params[ipi].name,
                                            )
                                        else:
                                            ipm[
                                                isig.params[ipi].name
                                            ] = _wc_trim(iha[1][ipi])
                                    dctx.add_auto_param_assumption(
                                        _wc_substitute_idents(c_red, ipm)
                                    )
                _wc_collect_hole_assumptions(
                    av,
                    inner_acc,
                    local_struct_sigs,
                    local_struct_raw_traits,
                    dctx,
                )
            else:
                pmap[pn] = av
        if has_hole:
            for wi in range(len(ssig.where_clauses)):
                var wraw = _wc_strip_self_dot(ssig.where_clauses[wi].text)
                var wsub = _wc_substitute_idents(wraw, pmap)
                var any_hole_in_clause = False
                for pi in range(min(len(ssig.params), len(eff_args))):
                    if _wc_trim(eff_args[pi]) == "_":
                        var tok_acc = String(
                            access_prefix, ".", ssig.params[pi].name
                        )
                        if tok_acc in wsub:
                            any_hole_in_clause = True
                            break
                if any_hole_in_clause:
                    dctx.add_auto_param_assumption(wsub)


def _wc_collect_deferred_for_type_ref(
    ty_text: String,
    site_start: UInt32,
    site_end: UInt32,
    decl_params: List[ParamSig],
    owner_params: List[ParamSig],
    local_struct_sigs: Dict[String, DeclSignature],
    local_struct_decl_spans: Dict[String, Tuple[UInt32, UInt32]],
    local_struct_raw_traits: Dict[String, List[String]],
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
    base_assumptions: List[WhereClause],
    mut ctx: ResolverContext,
    scope: ModuleScope,
    mut dctx: DeferredTypingContext,
    skip_owner_where_check: Bool = False,
):
    """Collect unprovable body constraints and trait-slot obligations from a type expression in a signature.
    """
    var clean = _wc_strip_type_prefix_mods(ty_text)
    if clean.byte_length() == 0 or _wc_is_fn_type_prefix(clean):
        return
    var ha = _wc_split_generic_head_and_args(clean)
    var head = ha[0]
    ref args = ha[1]
    if head.byte_length() == 0 or len(args) == 0:
        return
    if case .some(ref ssig) = local_struct_sigs.find(head):
        var sd_s = ssig.decl_byte_offset
        var sd_e = sd_s + max(UInt32(1), ssig.decl_byte_len)
        if case .some(ref sp) = local_struct_decl_spans.find(head):
            sd_s = sp[0]
            sd_e = sp[1]
        var pmap = _wc_lookup_param_map(ssig.params, args)
        var base_state = InferenceState(fuel_limit=UInt32(256))
        var expanded_base = split_conjunctive_assumptions(base_assumptions)
        # 1. Body `where` clauses on the referenced struct.
        if not skip_owner_where_check:
            for wi in range(len(ssig.where_clauses)):
                ref wcs = ssig.where_clauses[wi]
                var raw_c = expand_bool_alias_in_prop(
                    _wc_strip_self_dot(wcs.text), alias_params, alias_rhs
                )
                var sub_c = _wc_strip_star_pack_prefix(
                    _wc_substitute_idents(raw_c, pmap)
                )
                # Skip clauses referencing an unbound `//` inferred parameter not supplied
                # explicitly (e.g. `_FilterIterator[Function]` omitting `InnerIteratorType`).
                var _unbound_inf = False
                for _upi in range(len(ssig.params)):
                    ref _up = ssig.params[_upi]
                    if (
                        (
                            _up.is_inferred
                            or _up.passing_kind == PassingKind.INFERRED
                        )
                        and _up.name not in pmap
                        and _wc_has_ident_in_text(raw_c, _up.name)
                    ):
                        _unbound_inf = True
                        break
                if _unbound_inf:
                    continue
                var wc_eval = parse_where_clause(sub_c, wcs.message)
                # Partial-bind with `_` hole: defer only concrete clauses that don't reference `_`.
                if not is_constraint_concrete(wc_eval, base_state):
                    continue
                var cr = check_where_clause(
                    ctx,
                    base_state,
                    wc_eval,
                    scope=scope,
                    assumptions=expanded_base,
                )
                if cr.is_conforms():
                    continue
                var ws = (
                    wcs.span_start if wcs.span_end > wcs.span_start else sd_s
                )
                var we = wcs.span_end if wcs.span_end > wcs.span_start else sd_e
                dctx.add_constraint(
                    DeferredConstraint(
                        prop_text=sub_c,
                        orig_text=wcs.orig_text if wcs.orig_text.byte_length()
                        > 0 else wcs.text,
                        decl_start=ws,
                        decl_end=we,
                        site_start=site_start,
                        site_end=site_end,
                        message=wcs.message,
                    )
                )
        # 2. Trait-bounded parameter slot obligations (`NeedsCopyable[T]`, `NeedsCopyable[CondCopyable[U]]`).
        var atexts = List[String]()
        for ai in range(len(expanded_base)):
            atexts.append(expanded_base[ai].raw_text)
        for pi in range(len(ssig.params)):
            var _av_opt = pmap.find(ssig.params[pi].name)
            if not _av_opt:
                continue
            var av = _wc_trim(_av_opt.value())
            if av.byte_length() == 0 or av == "_":
                continue
            var pbound = _wc_trim(ssig.params[pi].type_name)
            if pbound.byte_length() == 0 or _wc_is_non_trait_param_type(pbound):
                continue
            var pbound_head = _wc_split_generic_head_and_args(pbound)[0]
            if (
                pbound in local_struct_decl_spans
                or pbound_head in local_struct_decl_spans
            ):
                continue
            # Skip dependent value-type bounds where the bound itself is a param (`accum_layout: accum_layout_t`).
            if _wc_is_type_param_name(pbound_head, ssig.params, owner_params):
                continue
            var aha = _wc_split_generic_head_and_args(av)
            var is_tparam = len(aha[1]) == 0 and _wc_is_type_param_name(
                av, decl_params, owner_params
            )
            var is_cond_local = len(aha[1]) > 0 and aha[0] in local_struct_sigs
            if not is_tparam and not is_cond_local:
                # Concrete non-generic local struct failing a trait-bounded slot (`body_constraint_deferral.mojo:421`).
                if len(aha[1]) == 0:
                    if case .some(ref _av_sig) = local_struct_sigs.find(av):
                        if len(_av_sig.params) == 0:
                            var _ctr_parts = _wc_split_trait_comp_parts(pbound)
                            for _cpi in range(len(_ctr_parts)):
                                var _ctr = _wc_trim(_ctr_parts[_cpi])
                                if (
                                    _ctr.byte_length() == 0
                                    or _wc_is_non_trait_param_type(_ctr)
                                ):
                                    continue
                                var _ccr = conforms_by_name(
                                    ctx, scope, av, _ctr, base_state
                                )
                                if _ccr.is_does_not_conform():
                                    dctx.add_constraint(
                                        DeferredConstraint(
                                            prop_text=String(
                                                "conforms_to(",
                                                av,
                                                ", ",
                                                _ctr,
                                                ")",
                                            ),
                                            orig_text=String(
                                                "conforms_to(",
                                                av,
                                                ", ",
                                                _ctr,
                                                ")",
                                            ),
                                            decl_start=sd_s,
                                            decl_end=sd_e,
                                            site_start=site_start,
                                            site_end=site_end,
                                            message=String(
                                                "__SLOT_CONCRETE__:",
                                                head,
                                                ":",
                                                ssig.params[pi].name,
                                                ":",
                                                pbound,
                                                ":",
                                                av,
                                            ),
                                            is_slot_obligation=True,
                                        )
                                    )
                                    break
                continue
            var tr_parts = _wc_split_trait_comp_parts(pbound)
            for tpi in range(len(tr_parts)):
                var tr = _wc_trim(tr_parts[tpi])
                if tr.byte_length() == 0 or _wc_is_non_trait_param_type(tr):
                    continue
                if is_tparam:
                    var cprop = String("conforms_to(", av, ", ", tr, ")")
                    var wc_t = parse_where_clause(cprop)
                    var cr_t = check_where_clause(
                        ctx,
                        base_state,
                        wc_t,
                        scope=scope,
                        assumptions=expanded_base,
                    )
                    if cr_t.is_indeterminate():
                        dctx.add_constraint(
                            DeferredConstraint(
                                prop_text=cprop,
                                orig_text=cprop,
                                decl_start=site_start,
                                decl_end=site_end,
                                site_start=site_start,
                                site_end=site_end,
                                is_slot_obligation=True,
                            )
                        )
                elif is_cond_local:
                    var cond_opt = _wc_find_local_struct_cond_for_trait(
                        GreenArena(),
                        aha[0],
                        aha[1],
                        tr,
                        local_struct_sigs,
                        local_struct_raw_traits,
                    )
                    if case .some(c_red) = cond_opt:
                        var cr_c = check_where_clause(
                            ctx,
                            base_state,
                            parse_where_clause(c_red),
                            scope=scope,
                            assumptions=expanded_base,
                        )
                        if cr_c.is_indeterminate():
                            var alt_prop = String(
                                "conforms_to(", av, ", ", tr, ")"
                            )
                            dctx.add_constraint(
                                DeferredConstraint(
                                    prop_text=c_red,
                                    orig_text=c_red,
                                    decl_start=site_start,
                                    decl_end=site_end,
                                    site_start=site_start,
                                    site_end=site_end,
                                    alt_prop_text=alt_prop,
                                    is_slot_obligation=True,
                                )
                            )


def _wc_strip_star_pack_prefix(raw: String) -> String:
    """Strip leading `*` from variadic pack refs (`*Ts.length` -> `Ts.length`) for syntactic equivalence.
    """
    var bs = raw.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    while i < n:
        if (
            bs[i] == UInt8(ord("*"))
            and i + 1 < n
            and _wc_is_ident_byte(bs[i + 1])
        ):
            var prev_ident = i > 0 and _wc_is_ident_byte(bs[i - 1])
            if not prev_ident:
                i += 1
                continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


def _wc_find_tok_slice_span(
    arena: GreenArena,
    hdr: GreenHandle,
    hdr_abs: UInt32,
    needle: String,
) -> Tuple[UInt32, UInt32]:
    """Find `needle` in `hdr` text while skipping `# ...` comments so annotations never match comment text.
    """
    var htxt = _wc_node_text(arena, hdr)
    var hb = htxt.as_bytes()
    var nb = needle.as_bytes()
    var hn = len(hb)
    var nn = len(nb)
    if nn > 0 and nn <= hn:
        var i = 0
        while i + nn <= hn:
            if hb[i] == UInt8(ord("#")):
                while i < hn and hb[i] != UInt8(ord("\n")):
                    i += 1
                continue
            if StringSpan(unsafe_from_utf8=hb[i : i + nn]) == needle:
                var s = hdr_abs + UInt32(i)
                return (s, s + UInt32(nn))
            i += 1
    return _wc_find_first_non_trivia_span(arena, hdr, hdr_abs)


# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h:39-127
# upstream: Mojo/lib/MojoParser/Signatures.cpp:1360-1419
def check_decl_signature_deferral(
    arena: GreenArena,
    decl_handle: GreenHandle,
    abs_off: UInt32,
    sig: DeclSignature,
    is_struct: Bool,
    owner_name: String,
    owner_params: List[ParamSig],
    owner_header_wheres: List[WhereClauseSig],
    local_struct_sigs: Dict[String, DeclSignature],
    local_struct_decl_spans: Dict[String, Tuple[UInt32, UInt32]],
    local_struct_raw_traits: Dict[String, List[String]],
    local_struct_alias_wheres: Dict[
        String, List[Tuple[String, String, UInt32, UInt32]]
    ],
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
    local_fn_sigs: Dict[String, List[DeclSignature]],
    local_fn_decl_spans: Dict[String, Tuple[UInt32, UInt32]],
    mut ctx: ResolverContext,
    scope: ModuleScope,
    line_index: FileLineIndex,
    mut body: TypedBody,
    owner_alias_rhs: Dict[String, String] = Dict[String, String](),
) -> Bool:
    """Collect and discharge deferred body constraints across all signature positions of a `def` or `struct`.
    """
    var hdr_pair = _wc_find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_pair[0].is_valid():
        return False
    var hdr = hdr_pair[0]
    var hdr_abs = abs_off + hdr_pair[1]
    var hdr_span = _wc_find_first_non_trivia_span(arena, hdr, hdr_abs)
    var hdr_s = hdr_span[0]
    var hdr_e = hdr_span[1]

    var base_assumps = extract_param_trait_bound_assumptions(
        sig.params,
        local_struct_decl_spans,
        local_struct_raw_traits=local_struct_raw_traits,
        local_struct_sigs=local_struct_sigs,
    )
    if len(owner_params) > 0:
        var ow_ass = extract_param_trait_bound_assumptions(
            owner_params,
            local_struct_decl_spans,
            prefix=String("Self."),
            local_struct_raw_traits=local_struct_raw_traits,
            local_struct_sigs=local_struct_sigs,
        )
        for oi in range(len(ow_ass)):
            base_assumps.append(ow_ass[oi].copy())
        var ow_bare = extract_param_trait_bound_assumptions(
            owner_params,
            local_struct_decl_spans,
            local_struct_raw_traits=local_struct_raw_traits,
            local_struct_sigs=local_struct_sigs,
        )
        for oi in range(len(ow_bare)):
            base_assumps.append(ow_bare[oi].copy())
    for ohi in range(len(owner_header_wheres)):
        var oc = _wc_strip_star_pack_prefix(
            _wc_strip_self_dot(
                _wc_expand_self_aliases(
                    _wc_trim(owner_header_wheres[ohi].text), owner_alias_rhs
                )
            )
        )
        if oc.byte_length() > 0:
            base_assumps.append(parse_where_clause(oc))

    var trailing = List[WhereClause]()
    for wi in range(len(sig.where_clauses)):
        var raw_w = _wc_strip_star_pack_prefix(
            expand_bool_alias_in_prop(
                _wc_strip_self_dot(
                    _wc_expand_self_aliases(
                        _wc_trim(sig.where_clauses[wi].text), owner_alias_rhs
                    )
                ),
                alias_params,
                alias_rhs,
            )
        )
        if raw_w.byte_length() > 0:
            trailing.append(
                parse_where_clause(raw_w, sig.where_clauses[wi].message)
            )
            var orig_w = _wc_trim(sig.where_clauses[wi].text)
            if orig_w != raw_w:
                trailing.append(
                    parse_where_clause(orig_w, sig.where_clauses[wi].message)
                )

    var dctx = DeferredTypingContext()

    # Collect auto-parameterized `_` hole assumptions first so subsequent positions see them.
    for pi in range(len(sig.params)):
        var pty = _wc_trim(sig.params[pi].type_name)
        if "_" in pty and "[" in pty:
            _wc_collect_hole_assumptions(
                pty,
                sig.params[pi].name,
                local_struct_sigs,
                local_struct_raw_traits,
                dctx,
            )
    if not is_struct:
        for ai in range(len(sig.args)):
            var aty = _wc_trim(sig.args[ai].type_name)
            var anm = sig.args[ai].name
            if sig.args[ai].is_variadic and "_" in aty and "[" in aty:
                _wc_collect_hole_assumptions(
                    aty,
                    String("type_of(", anm, ").element_type"),
                    local_struct_sigs,
                    local_struct_raw_traits,
                    dctx,
                )
            elif "_" in aty and "[" in aty:
                _wc_collect_hole_assumptions(
                    aty,
                    String("type_of(", anm, ")"),
                    local_struct_sigs,
                    local_struct_raw_traits,
                    dctx,
                )
                _wc_collect_hole_assumptions(
                    aty, anm, local_struct_sigs, local_struct_raw_traits, dctx
                )
            elif case .some(ref _bsig) = local_struct_sigs.find(aty):
                if len(_bsig.params) > 0:
                    _wc_collect_hole_assumptions(
                        aty,
                        String("type_of(", anm, ")"),
                        local_struct_sigs,
                        local_struct_raw_traits,
                        dctx,
                    )
                    _wc_collect_hole_assumptions(
                        aty,
                        anm,
                        local_struct_sigs,
                        local_struct_raw_traits,
                        dctx,
                    )

    var all_base_plus_holes = base_assumps.copy()
    for hi in range(len(dctx.auto_param_assumptions)):
        all_base_plus_holes.append(dctx.auto_param_assumptions[hi].copy())

    # 1. Parameter declaration types (`[K: Int, X: PosForParam[K]]`).
    for pi in range(len(sig.params)):
        var pty = _wc_trim(sig.params[pi].type_name)
        if "[" in pty:
            var ps = _wc_find_tok_slice_span(
                arena, hdr, hdr_abs, String(sig.params[pi].name, ": ", pty)
            )
            if ps[0] == hdr_s:
                ps = _wc_find_tok_slice_span(arena, hdr, hdr_abs, pty)
            _wc_collect_deferred_for_type_ref(
                pty,
                ps[0],
                ps[1],
                sig.params,
                owner_params,
                local_struct_sigs,
                local_struct_decl_spans,
                local_struct_raw_traits,
                alias_params,
                alias_rhs,
                all_base_plus_holes,
                ctx,
                scope,
                dctx,
            )

    if not is_struct:
        # 2. Argument types (`x: PosForArg[K]`, `x: AutoParamExplicitPair[K, _]`, `MCReceiver[mc_target[K](0)]`).
        for ai in range(len(sig.args)):
            var aty = _wc_trim(sig.args[ai].type_name)
            if "[" in aty:
                var asp = _wc_find_tok_slice_span(
                    arena, hdr, hdr_abs, String(sig.args[ai].name, ": ", aty)
                )
                if asp[0] == hdr_s:
                    asp = _wc_find_tok_slice_span(arena, hdr, hdr_abs, aty)
                # Multi-candidate deferral rejection (`body_constraint_deferral.mojo:328`).
                var _aha = _wc_split_generic_head_and_args(
                    _wc_strip_type_prefix_mods(aty)
                )
                for _aai in range(len(_aha[1])):
                    var _aa = _wc_trim(_aha[1][_aai])
                    if "[" in _aa and "(" in _aa:
                        var _cha = _wc_split_generic_head_and_args(_aa)
                        var _cname = _cha[0]
                        if case .some(ref _cands_f) = local_fn_sigs.find(
                            _cname
                        ):
                            if len(_cands_f) > 1:
                                var _inc_cands = List[Int]()
                                var _mc_notes = List[DiagNote]()
                                var _mc_st = InferenceState(
                                    fuel_limit=UInt32(256)
                                )
                                for _fi in range(len(_cands_f)):
                                    if len(_cands_f[_fi].where_clauses) > 0:
                                        var _fpm = _wc_lookup_param_map(
                                            _cands_f[_fi].params, _cha[1]
                                        )
                                        var _f_unprov = False
                                        var _f_w_notes = List[DiagNote]()
                                        for _wi in range(
                                            len(_cands_f[_fi].where_clauses)
                                        ):
                                            ref _fwc = _cands_f[
                                                _fi
                                            ].where_clauses[_wi]
                                            var _fsub = _wc_substitute_idents(
                                                _fwc.text, _fpm
                                            )
                                            var _fcr = check_where_clause(
                                                ctx,
                                                _mc_st,
                                                parse_where_clause(_fsub),
                                                scope=scope,
                                                assumptions=all_base_plus_holes,
                                            )
                                            if _fcr.is_indeterminate():
                                                _f_unprov = True
                                                var _flc_w = (
                                                    line_index.line_col(
                                                        _fwc.span_start
                                                    )
                                                )
                                                _f_w_notes.append(
                                                    DiagNote(
                                                        String(
                                                            "constraint"
                                                            " declared here"
                                                        ),
                                                        TextSpan(
                                                            body.file_path,
                                                            _fwc.span_start,
                                                            _fwc.span_end,
                                                            _flc_w[0],
                                                            _flc_w[1],
                                                        ),
                                                    )
                                                )
                                        if _f_unprov:
                                            _inc_cands.append(_fi)
                                            var _fcs = _cands_f[
                                                _fi
                                            ].decl_byte_offset
                                            var _fce = _fcs + max(
                                                UInt32(1),
                                                _cands_f[_fi].decl_byte_len,
                                            )
                                            if case .some(
                                                ref _dsp
                                            ) = local_fn_decl_spans.find(
                                                _cname
                                            ):
                                                if (
                                                    _dsp[0] <= _fcs
                                                    and _fcs <= _dsp[1]
                                                ):
                                                    _fcs = _dsp[0]
                                                    _fce = _dsp[1]
                                            var _flc_c = line_index.line_col(
                                                _fcs
                                            )
                                            _mc_notes.append(
                                                DiagNote(
                                                    String(
                                                        "cannot prove"
                                                        " constraint for"
                                                        " candidate"
                                                    ),
                                                    TextSpan(
                                                        body.file_path,
                                                        _fcs,
                                                        _fce,
                                                        _flc_c[0],
                                                        _flc_c[1],
                                                    ),
                                                )
                                            )
                                            for _ni_w in range(len(_f_w_notes)):
                                                _mc_notes.append(
                                                    _f_w_notes[_ni_w].copy()
                                                )
                                if len(_inc_cands) > 1:
                                    var _alc_mc = line_index.line_col(asp[0])
                                    _mc_notes.append(
                                        DiagNote(
                                            String(
                                                "provide evidence for or"
                                                " against the constraints here"
                                                " to aid in candidate selection"
                                            ),
                                            TextSpan(
                                                body.file_path,
                                                asp[0],
                                                asp[1],
                                                _alc_mc[0],
                                                _alc_mc[1],
                                            ),
                                        )
                                    )
                                    _mc_notes.append(
                                        DiagNote(
                                            String(
                                                "body constraints cannot be"
                                                " deferred because more than"
                                                " one candidate is inconclusive"
                                            ),
                                            TextSpan(
                                                body.file_path,
                                                asp[0],
                                                asp[1],
                                                _alc_mc[0],
                                                _alc_mc[1],
                                            ),
                                        )
                                    )
                                    _ = body.emit_error(
                                        String("E_OVERLOAD_INDETERMINATE"),
                                        String(
                                            "ambiguous call to '",
                                            _cname,
                                            (
                                                "': lacking evidence to select"
                                                " candidate"
                                            ),
                                        ),
                                        asp[0],
                                        asp[1],
                                        line_index,
                                        _mc_notes,
                                    )
                var _skip_own = (
                    sig.args[ai].name == "self"
                    and owner_name.byte_length() > 0
                    and _aha[0] == owner_name
                )
                _wc_collect_deferred_for_type_ref(
                    aty,
                    asp[0],
                    asp[1],
                    sig.params,
                    owner_params,
                    local_struct_sigs,
                    local_struct_decl_spans,
                    local_struct_raw_traits,
                    alias_params,
                    alias_rhs,
                    all_base_plus_holes,
                    ctx,
                    scope,
                    dctx,
                    skip_owner_where_check=_skip_own,
                )
        # 3. Return type (`-> PosForRet[K]`, `-> NeedsCopyable[T]`, `-> Self.Output`).
        var ret_t = _wc_trim(sig.return_type)
        if sig.has_explicit_return and ret_t.byte_length() > 0:
            if "[" in ret_t:
                var ret_sp = _wc_find_tok_slice_span(arena, hdr, hdr_abs, ret_t)
                _wc_collect_deferred_for_type_ref(
                    ret_t,
                    ret_sp[0],
                    ret_sp[1],
                    sig.params,
                    owner_params,
                    local_struct_sigs,
                    local_struct_decl_spans,
                    local_struct_raw_traits,
                    alias_params,
                    alias_rhs,
                    all_base_plus_holes,
                    ctx,
                    scope,
                    dctx,
                )
            elif ret_t.startswith("Self.") and owner_name.byte_length() > 0:
                var member_nm = _wc_trim(String(ret_t[byte=5:]))
                if case .some(ref al_list) = local_struct_alias_wheres.find(
                    owner_name
                ):
                    for ali in range(len(al_list)):
                        if al_list[ali][0] == member_nm:
                            var w_cond = _wc_strip_self_dot(al_list[ali][1])
                            dctx.add_constraint(
                                DeferredConstraint(
                                    prop_text=w_cond,
                                    orig_text=al_list[ali][1],
                                    decl_start=al_list[ali][2],
                                    decl_end=al_list[ali][3],
                                    site_start=hdr_s,
                                    site_end=hdr_e,
                                )
                            )
        # 4. Thrown type (`raises PosForThrows[K]`).
        var exc_t = _wc_trim(sig.raises_type)
        if sig.raises and exc_t.byte_length() > 0 and "[" in exc_t:
            _wc_collect_deferred_for_type_ref(
                exc_t,
                hdr_s,
                hdr_e,
                sig.params,
                owner_params,
                local_struct_sigs,
                local_struct_decl_spans,
                local_struct_raw_traits,
                alias_params,
                alias_rhs,
                all_base_plus_holes,
                ctx,
                scope,
                dctx,
            )

    if len(dctx.constraints) == 0:
        return False

    if len(owner_alias_rhs) > 0:
        for dci in range(len(dctx.constraints)):
            var expanded_p = _wc_strip_self_dot(
                _wc_expand_self_aliases(
                    dctx.constraints[dci].prop_text, owner_alias_rhs
                )
            )
            if expanded_p != dctx.constraints[dci].prop_text:
                dctx.constraints[dci].prop_text = expanded_p^

    var all_discharge_assumps = base_assumps.copy()
    for ti in range(len(trailing)):
        all_discharge_assumps.append(trailing[ti].copy())
    var type_pnames = collect_type_param_names_from_sig(sig.params)
    for opi in range(len(owner_params)):
        if not _wc_is_non_trait_param_type_strict(owner_params[opi].type_name):
            type_pnames.append(owner_params[opi].name)
    var diags = dctx.discharge(
        ctx, scope, all_discharge_assumps, type_pnames, hdr_s, hdr_e
    )
    if len(diags) > 0:
        emit_trait_diag_items(diags, line_index, body)
        return True
    return False


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:137-195
def check_generator_conversion_where_shed(
    callee_sig: DeclSignature,
    callee_decl_start: UInt32,
    callee_decl_end: UInt32,
    explicit_param_texts: List[String],
    local_fn_sigs: Dict[String, List[DeclSignature]],
    local_alias_sigs: Dict[String, DeclSignature],
    file_alias_rhs_names: Dict[String, String],
    assumptions: List[WhereClause],
    call_start: UInt32,
    call_end: UInt32,
    mut ctx: ResolverContext,
    scope: ModuleScope,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Refuse binding a `where`-constrained fn or `comptime` generator to an unconstrained param type.
    """
    if len(explicit_param_texts) == 0 or len(callee_sig.params) == 0:
        return False
    for pi in range(min(len(callee_sig.params), len(explicit_param_texts))):
        ref fp = callee_sig.params[pi]
        var arg_nm = _wc_trim(explicit_param_texts[pi])
        if arg_nm.byte_length() == 0 or "[" in arg_nm:
            continue
        var p_ty = _wc_trim(fp.type_name)
        if p_ty.byte_length() == 0:
            continue
        # Resolve target parameter type (unwrapping `comptime PlainGenType = type_of(plain_gen)`).
        var is_alias_type_of = False
        var resolved_p_ty = p_ty
        var dst_wheres = List[WhereClauseSig]()
        if case .some(ref rhs_nm) = file_alias_rhs_names.find(p_ty):
            if _wc_trim(rhs_nm).startswith("type_of("):
                is_alias_type_of = True
                var inner_nm = _wc_trim(rhs_nm)
                inner_nm = _wc_trim(
                    String(inner_nm[byte = 8 : inner_nm.byte_length() - 1])
                )
                if case .some(ref ds_al) = local_alias_sigs.find(inner_nm):
                    dst_wheres = ds_al.where_clauses.copy()
                    var pdisp = String("__generator_type[")
                    for dpi in range(len(ds_al.params)):
                        if dpi > 0:
                            pdisp.write(", ")
                        pdisp.write(ds_al.params[dpi].name)
                        if ds_al.params[dpi].type_name.byte_length() > 0:
                            pdisp.write(": ", ds_al.params[dpi].type_name)
                    pdisp.write("] AnyType")
                    resolved_p_ty = pdisp
        elif _wc_is_fn_type_prefix(p_ty):
            dst_wheres = extract_fn_type_trailing_where(p_ty)
        else:
            continue

        # Check fn value (`marked_impl`).
        if case .some(ref f_cands) = local_fn_sigs.find(arg_nm):
            if len(f_cands) == 1 and len(f_cands[0].where_clauses) > 0:
                ref src_fn = f_cands[0]
                var shed = can_shed_generator_body_constraints(
                    ctx, scope, src_fn.where_clauses, dst_wheres, assumptions
                )
                if not shed[0]:
                    var val_disp = String("def ", src_fn.name, "[")
                    for spi in range(len(src_fn.params)):
                        if spi > 0:
                            val_disp.write(", ")
                        val_disp.write(src_fn.params[spi].name)
                        if src_fn.params[spi].type_name.byte_length() > 0:
                            val_disp.write(": ", src_fn.params[spi].type_name)
                    val_disp.write("](")
                    for sai in range(len(src_fn.args)):
                        if sai > 0:
                            val_disp.write(", ")
                        if src_fn.args[sai].name.byte_length() > 0:
                            val_disp.write(src_fn.args[sai].name, ": ")
                        val_disp.write(src_fn.args[sai].type_name)
                    val_disp.write(") thin -> ")
                    val_disp.write(
                        src_fn.return_type if src_fn.return_type.byte_length()
                        > 0 else String("None")
                    )
                    for swi in range(len(src_fn.where_clauses)):
                        val_disp.write(
                            " where ", src_fn.where_clauses[swi].text
                        )
                    var notes = List[DiagNote]()
                    var flc = line_index.line_col(callee_decl_start)
                    notes.append(
                        DiagNote(
                            String("function declared here"),
                            TextSpan(
                                body.file_path,
                                callee_decl_start,
                                callee_decl_end,
                                flc[0],
                                flc[1],
                            ),
                        )
                    )
                    _ = body.emit_error(
                        String("E_TYPE_MISMATCH"),
                        String(
                            "parameter '",
                            fp.name,
                            "' has '",
                            p_ty,
                            "' type, but value has type '",
                            val_disp,
                            "'",
                        ),
                        call_start,
                        call_end,
                        line_index,
                        notes,
                    )
                    return True
        # Check non-function `comptime` generator alias value (`marked_gen`).
        elif case .some(ref src_al) = local_alias_sigs.find(arg_nm):
            if len(src_al.where_clauses) > 0:
                var shed = can_shed_generator_body_constraints(
                    ctx, scope, src_al.where_clauses, dst_wheres, assumptions
                )
                if not shed[0]:
                    var val_disp = String("__generator_type[")
                    for spi in range(len(src_al.params)):
                        if spi > 0:
                            val_disp.write(", ")
                        val_disp.write(src_al.params[spi].name)
                        if src_al.params[spi].type_name.byte_length() > 0:
                            val_disp.write(": ", src_al.params[spi].type_name)
                    val_disp.write("] AnyType")
                    for swi in range(len(src_al.where_clauses)):
                        val_disp.write(
                            " where ", src_al.where_clauses[swi].text
                        )
                    var notes = List[DiagNote]()
                    var flc = line_index.line_col(callee_decl_start)
                    notes.append(
                        DiagNote(
                            String("function declared here"),
                            TextSpan(
                                body.file_path,
                                callee_decl_start,
                                callee_decl_end,
                                flc[0],
                                flc[1],
                            ),
                        )
                    )
                    if is_alias_type_of:
                        var clc = line_index.line_col(call_start)
                        notes.append(
                            DiagNote(
                                String(
                                    "'", p_ty, "' is aka '", resolved_p_ty, "'"
                                ),
                                TextSpan(
                                    body.file_path,
                                    call_start,
                                    call_end,
                                    clc[0],
                                    clc[1],
                                ),
                            )
                        )
                    _ = body.emit_error(
                        String("E_TYPE_MISMATCH"),
                        String(
                            "parameter '",
                            fp.name,
                            "' has '",
                            p_ty,
                            "' type, but value has type '",
                            val_disp,
                            "'",
                        ),
                        call_start,
                        call_end,
                        line_index,
                        notes,
                    )
                    return True
    return False
