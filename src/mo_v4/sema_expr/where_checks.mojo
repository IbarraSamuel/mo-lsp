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
    LocalConformanceItem,
    TraitAliasDeclInfo,
    TraitConformanceRecord,
    TraitDiagItem,
    TraitDiagNote,
    TraitMethodDeclInfo,
    UnionCasePayloadInfo,
    WhereClause,
    canonicalize_trait_composition,
    check_where_clause,
    conforms_by_name,
    format_where_proposition_for_diag,
    is_constraint_concrete,
    parse_where_clause,
    resolve_source_trait_alias_info,
    split_conjunctive_assumptions,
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
    file_path: String, line_index: FileLineIndex, start_off: UInt32, end_off: UInt32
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
        var n_off = n.span.start_byte if n.span.start_byte > UInt32(0) else start_off
        var n_end = n.span.end_byte if n.span.end_byte >= n_off else n_off
        var nf = n.span.file_path if n.span.file_path.byte_length() > 0 else body.file_path
        var nsp = _wc_span_from_bytes(nf, line_index, n_off, n_end)
        resolved_notes.append(DiagNote(n.message, nsp))
    _ = body.emit_error(code, msg, start_off, end_off, line_index, resolved_notes)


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
            if prev_ok and next_ok and StringSpan(unsafe_from_utf8=bs[i : i + klen]) == kw:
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
    """Extract raw unstripped `where` clauses (preserving `(cond, "msg")` / `else ...`) and byte spans."""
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
            out.append((raw^, hdr_abs_off + UInt32(ws), hdr_abs_off + UInt32(we)))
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
            _wc_emit_diag(
                pw.error_code, pw.error_msg, es, ee, line_index, body
            )
            saw_err = True
    return saw_err


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
def validate_conformance_list_where_messages(
    raw_list_txt: String,
    list_abs_off: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Validate `(cond, "msg")` and `else "msg"` syntax inside a conformance list."""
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
        var raw_w = String(StringSpan(unsafe_from_utf8=ent.as_bytes()[wpos + 5 :]))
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
    """Return parameter names denoting types (`AnyType`, `type_of(AnyType)`, trait-bounded)."""
    var out = List[String]()
    for i in range(len(params)):
        ref p = params[i]
        var tn = p.type_name
        if (
            tn == "AnyType"
            or tn == "type_of(AnyType)"
            or len(p.traits) > 0
        ):
            out.append(p.name)
    return out^


def _wc_substitute_idents(
    expr: String, pmap: Dict[String, String]
) -> String:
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
        out.append(_wc_trim(String(StringSpan(unsafe_from_utf8=bs[segs[i][0] : segs[i][1]]))))
    return out^


def expand_bool_alias_in_prop(
    raw_prop: String,
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
    seen_aliases: List[String] = List[String](),
) -> String:
    """Expand parametric `Bool` aliases (e.g. `NotOther[T]`, `guarded[T, fallback]`) with active-alias cycle detection."""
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
                            if bs[j] == UInt8(ord('"')) or bs[j] == UInt8(ord("'")):
                                j = _wc_skip_quoted(bs, j, n)
                                continue
                            if bs[j] == UInt8(ord("[")):
                                bd += 1
                            elif bs[j] == UInt8(ord("]")):
                                bd -= 1
                            j += 1
                        if bd == 0:
                            var inner = String(StringSpan(unsafe_from_utf8=bs[i + 1 : j - 1]))
                            var args = _wc_split_arg_list(inner)
                            var pmap = Dict[String, String]()
                            if case .some(ref pnames) = alias_params.find(name):
                                var cnt = min(len(pnames), len(args))
                                for pi in range(cnt):
                                    pmap[pnames[pi]] = args[pi]
                            var substituted = _wc_substitute_idents(rhs_tmpl, pmap)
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
    var pmap = Dict[String, String]()
    var cnt = min(len(params), len(explicit_args))
    for i in range(cnt):
        if params[i].name.byte_length() > 0 and explicit_args[i].byte_length() > 0:
            pmap[params[i].name] = _wc_trim(explicit_args[i])
    return pmap^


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
            TextSpan(start_byte=wcs.span_start, end_byte=wcs.span_end)
            if wcs.span_end > wcs.span_start
            else d_span.copy()
        )
        var raw_cond = expand_bool_alias_in_prop(wcs.text, alias_params, alias_rhs)
        var sub_cond = _wc_substitute_idents(raw_cond, pmap)
        var wc_eval = parse_where_clause(sub_cond, wcs.message)
        wc_eval.orig_text = wcs.orig_text if wcs.orig_text.byte_length() > 0 else wcs.text
        wc_eval.decl_span = wc_span.copy()
        # Skip partial-binding clauses that still depend on `_` hole arguments.
        if not is_constraint_concrete(wc_eval, base_state):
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
                sub_cond if "(" in sub_cond and not sub_cond.startswith("conforms_to") and not sub_cond.startswith("not conforms_to") else wc_eval.orig_text,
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
                var callee_nm = _wc_trim(String(sub_cond[byte=0 : lp.value()]))
                if (
                    callee_nm != "conforms_to"
                    and callee_nm != "cond"
                    and callee_nm != "identical"
                    and callee_nm != "Bool"
                ):
                    if case .some(ref fsp) = fn_decl_spans.find(callee_nm):
                        non_builtin_notes.append(
                            DiagNote(
                                String("cannot evaluate call to non-builtin function declared here"),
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
        var err_msg = (
            String("invalid call to '", decl_name, "': violated constraint")
            if decl_kind == "fn"
            else String("violated constraint")
        )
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
        notes.append(DiagNote(String("cannot prove constraint for candidate"), d_span))
        for ni in range(len(inc_notes)):
            notes.append(inc_notes[ni].copy())
        notes.append(
            DiagNote(
                String(
                    "provide evidence for the constraint here to aid in candidate"
                    " selection"
                ),
                TextSpan(start_byte=call_start, end_byte=call_end),
            )
        )
        var err_msg = (
            String(
                "invalid call to '",
                decl_name,
                "': lacking evidence to prove correctness",
            )
            if decl_kind == "fn"
            else String("lacking evidence to prove correctness")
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
    """Extract the address-space param name from `ref[AS]`, `ref[_, AS]`, or `ref[o, AS]`."""
    var s = _wc_trim(raw_arg_prefix)
    var rb = s.find("ref[")
    if not rb:
        return String("")
    var start = rb.value() + 4
    var close = s.find("]", start)
    if not close:
        return String("")
    var inner = String(s[byte=start : close.value()])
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
    """Return True iff `as_expr` is `AddressSpace.generic`/`GENERIC` or proven equal under `assumptions`."""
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
    """Substitute struct type params in field types, handling both `Self.T` and `T`."""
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
            if not prev_dot and tok == "Self" and i + 1 < n and bs[i] == UInt8(ord(".")):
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
        if a == String("downcast[", t, ", Copyable].__unsafe_is_trivially_copyable"):
            return True
        if a == String("downcast[", t, ",Copyable].__unsafe_is_trivially_copyable"):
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
    struct_params: Dict[String, List[ParamSig]] = Dict[String, List[ParamSig]](),
    visited: List[String] = List[String](),
) -> Bool:
    """Return True iff `type_name` (or all substituted fields of composite `Pair[A, B]`) is proven trivially copyable."""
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
        var head = _wc_trim(String(t[byte=0 : lb.value()]))
        for vi in range(len(visited)):
            if visited[vi] == head:
                return False
        var inner = String(t[byte=lb.value() + 1 : t.byte_length() - 1])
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
                            not _wc_is_ident_byte(rb[k - 1]) and rb[k - 1] != UInt8(ord("."))
                        )
                        var next_ok = k + ulen == len(rb) or not _wc_is_ident_byte(rb[k + ulen])
                        if (
                            prev_ok
                            and next_ok
                            and StringSpan(unsafe_from_utf8=rb[k : k + ulen]) == up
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


def parse_ref_arg_addr_space_for_name(hdr_text: String, arg_name: String) -> String:
    """Locate `arg_name` at an identifier boundary and return its `ref[...]` AS param."""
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
                if lb >= 3 and StringSpan(unsafe_from_utf8=hb[lb - 3 : lb]) == "ref":
                    var before_ref_ok = lb - 3 == 0 or not _wc_is_ident_byte(hb[lb - 4])
                    if before_ref_ok:
                        var slice_txt = String(StringSpan(unsafe_from_utf8=hb[lb - 3 : j]))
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
    """Emit a batch of `TraitDiagItem`s onto `body` with exact byte-offset notes."""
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
                        n.end_byte if n.end_byte >= n.start_byte else n.start_byte,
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
        elif c == target and dp == 0 and db == 0 and dc == 0:
            return i
    return -1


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
            if prev_ok and next_ok and StringSpan(unsafe_from_utf8=b[i : i + kn]) == kw:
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
        if not k.is_trivia() and k != SyntaxKind.TRIVIA_GROUP and k != SyntaxKind.DECORATOR:
            return (off, off + clen)
        off += clen
    return (abs_off, abs_off + arena.child_text_len(node))


def _wc_strip_comments_and_decorators(raw: String, strip_decs: Bool = False) -> String:
    """Skip leading whitespace, `# ...` comments, and optionally `@decorator` lines."""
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
    """Remove `# ...` line comments outside quotes while preserving newlines as spaces."""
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
    """Extract `case name(T1, T2)` payload types and source byte spans from a `DECL_UNION`."""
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
            var target_off = boff + running + (hdr_pair[1] if hdr_pair[0].is_valid() else UInt32(0))
            var raw = _wc_strip_comments_and_decorators(_wc_node_text(arena, target_h))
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
                        var inner = String(StringSpan(unsafe_from_utf8=rb[lp + 1 : rp]))
                        var args = _wc_split_arg_list(inner)
                        for ai in range(len(args)):
                            var a = _wc_trim(args[ai])
                            if a.byte_length() > 0:
                                ptypes.append(a^)
                else:
                    cname = _wc_trim(body_txt)
                var cspan = _wc_find_first_non_trivia_span(arena, target_h, target_off)
                if cname.byte_length() > 0 and len(ptypes) > 0:
                    out.append(UnionCasePayloadInfo(cname, ptypes, cspan[0], cspan[1]))
        running += clen
    return out^


def _wc_classify_block_body(
    arena: GreenArena,
    decl_handle: GreenHandle,
    abs_off: UInt32,
) -> Tuple[Bool, Bool, Bool, UInt32, UInt32]:
    """Return `(has_body, is_ellipsis_only, is_pass_only, body_start, body_end)` for a `DECL_FUNC`."""
    var blk_pair = _wc_find_child(arena, decl_handle, SyntaxKind.BLOCK)
    if not blk_pair[0].is_valid():
        # Single-line inline body after `:` inside HEADER.
        var hdr_pair = _wc_find_child(arena, decl_handle, SyntaxKind.HEADER)
        if hdr_pair[0].is_valid():
            var htxt = _wc_trim(_wc_node_text(arena, hdr_pair[0]))
            var cp = _wc_find_top_level_char_pos(htxt, UInt8(ord(":")))
            if cp >= 0:
                var tail = _wc_trim(String(htxt[byte=cp + 1 :]))
                var bs = abs_off + hdr_pair[1] + UInt32(cp + 1)
                var be = abs_off + hdr_pair[1] + arena.child_text_len(hdr_pair[0])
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
                var is_doc = (
                    (t.startswith('"""') or t.startswith("'''"))
                    and (t.endswith('"""') or t.endswith("'''"))
                )
                if not is_doc:
                    var sp = _wc_find_first_non_trivia_span(arena, ch, boff + running)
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
    """Parse a `DECL_FUNC` CST node inside a struct/trait/extension into `TraitMethodDeclInfo`."""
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
        rest = _wc_trim(String(rest[byte=0 : rest.byte_length() - 1]))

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
                    var prhs = _wc_trim(String(p[byte=cpos + 1 :]))
                    var eqp = _wc_find_top_level_char_pos(prhs, UInt8(ord("=")))
                    if eqp >= 0:
                        pdefault = _wc_trim(String(prhs[byte=eqp + 1 :]))
                        ptype = _wc_trim(String(prhs[byte=0:eqp]))
                    else:
                        ptype = prhs
                else:
                    var eqp = _wc_find_top_level_char_pos(pname, UInt8(ord("=")))
                    if eqp >= 0:
                        pdefault = _wc_trim(String(pname[byte=eqp + 1 :]))
                        pname = _wc_trim(String(pname[byte=0:eqp]))
                if pname.startswith("*"):
                    pname = _wc_trim(String(pname[byte=1:]))
                if pname.byte_length() > 0:
                    param_names.append(pname)
                    sig.params.append(ParamSig(pname, ptype, default_expr=pdefault))
            rest = _wc_trim(String(StringSpan(unsafe_from_utf8=rb[close_b + 1 :])))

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
                        a = _wc_trim(String(a[byte=rclose.value() + 1 :]))
                elif a.startswith("ref "):
                    conv = ArgConvention.REF
                    a = _wc_trim(String(a[byte=4:]))
                var cpos = _wc_find_top_level_char_pos(a, UInt8(ord(":")))
                var aname = a
                var atype = String("")
                var adef = String("")
                if cpos >= 0:
                    aname = _wc_trim(String(a[byte=0:cpos]))
                    var rhs = _wc_trim(String(a[byte=cpos + 1 :]))
                    var eqp = _wc_find_top_level_char_pos(rhs, UInt8(ord("=")))
                    if eqp >= 0:
                        adef = _wc_trim(String(rhs[byte=eqp + 1 :]))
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
                            PassingKind.KW_ONLY
                            if in_kw_only
                            else PassingKind.POS_OR_KW
                        ),
                        is_self=is_self,
                        default_expr=adef,
                    )
                )
            rest = _wc_trim(String(StringSpan(unsafe_from_utf8=rb[close_p + 1 :])))

    # Parse trailing `where` and `-> RetType`.
    var wpos = _wc_find_top_level_kw(rest, "where")
    var w_start = UInt32(0)
    var w_end = UInt32(0)
    if wpos >= 0:
        var wraw = _wc_trim(String(rest[byte=wpos + 5 :]))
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
        sig.return_type = _wc_trim(String(rest[byte=arrow_pos.value() + 2 :]))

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
    """Build a `TraitConformanceRecord` for a local struct/trait/extension declaration."""
    var hdr_pair = _wc_find_child(arena, decl_handle, SyntaxKind.HEADER)
    var hspan = (
        _wc_find_first_non_trivia_span(arena, hdr_pair[0], abs_off + hdr_pair[1])
        if hdr_pair[0].is_valid()
        else (abs_off, abs_off + arena.child_text_len(decl_handle))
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
                    var inner = String(raw[byte=1 : raw.byte_length() - 1])
                    var p_segs = _wc_split_arg_list(inner)
                    for pi in range(len(p_segs)):
                        var p = _wc_trim(p_segs[pi])
                        if p.byte_length() == 0 or p == "/" or p == "//" or p == "*":
                            continue
                        var pspec = p
                        var eqp0 = _wc_find_top_level_char_pos(pspec, UInt8(ord("=")))
                        if eqp0 >= 0:
                            pspec = _wc_trim(String(pspec[byte=0:eqp0]))
                        var cpos = _wc_find_top_level_char_pos(pspec, UInt8(ord(":")))
                        var pname = pspec
                        var ptype = String("")
                        if cpos >= 0:
                            pname = _wc_trim(String(pspec[byte=0:cpos]))
                            ptype = _wc_trim(String(pspec[byte=cpos + 1 :]))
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
            htxt = _wc_trim(String(htxt[byte=0 : htxt.byte_length() - 1]))
        var wpos = _wc_find_top_level_kw(htxt, "where")
        if wpos >= 0:
            var pw = parse_where_constraint_text(_wc_trim(String(htxt[byte=wpos + 5 :])))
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
                var m_opt = _wc_parse_method_decl_info(arena, ch, boff + running)
                if case .some(ref mi) = m_opt:
                    if mi.name == "__init__":
                        for ai in range(len(mi.signature.args)):
                            if mi.signature.args[ai].name == "copy":
                                rec.has_explicit_copy_init = True
                            elif mi.signature.args[ai].name == "take" or mi.signature.args[ai].name == "move":
                                rec.has_explicit_move_init = True
                    rec.methods.append(mi.copy())
            elif k == SyntaxKind.DECL_VAR:
                var vh_pair = _wc_find_child(arena, ch, SyntaxKind.HEADER)
                if vh_pair[0].is_valid():
                    var vtxt = _wc_trim(_wc_node_text(arena, vh_pair[0]))
                    if vtxt.startswith("var "):
                        vtxt = _wc_trim(String(vtxt[byte=4:]))
                        var cpos = _wc_find_top_level_char_pos(vtxt, UInt8(ord(":")))
                        if cpos > 0:
                            var fnm = _wc_trim(String(vtxt[byte=0:cpos]))
                            var rhs = _wc_trim(String(vtxt[byte=cpos + 1 :]))
                            var eqp = _wc_find_top_level_char_pos(rhs, UInt8(ord("=")))
                            if eqp >= 0:
                                rhs = _wc_trim(String(rhs[byte=0:eqp]))
                            var fsp = _wc_find_first_non_trivia_span(arena, vh_pair[0], boff + running + vh_pair[1])
                            rec.fields.append((fnm, rhs, fsp[0], fsp[1]))
            elif k == SyntaxKind.DECL_ALIAS or k == SyntaxKind.DECL_COMPTIME:
                var ah_pair = _wc_find_child(arena, ch, SyntaxKind.HEADER)
                if ah_pair[0].is_valid():
                    var atxt = _wc_trim(_wc_node_text(arena, ah_pair[0]))
                    if atxt.startswith("comptime "):
                        atxt = _wc_trim(String(atxt[byte=9:]))
                    elif atxt.startswith("alias "):
                        atxt = _wc_trim(String(atxt[byte=6:]))
                    var eqp = _wc_find_top_level_char_pos(atxt, UInt8(ord("=")))
                    var has_def = eqp >= 0
                    var lhs = _wc_trim(String(atxt[byte=0:eqp])) if has_def else atxt
                    var rhs = _wc_trim(String(atxt[byte=eqp + 1 :])) if has_def else String("")
                    var cpos = _wc_find_top_level_char_pos(lhs, UInt8(ord(":")))
                    var anm = _wc_trim(String(lhs[byte=0:cpos])) if cpos >= 0 else lhs
                    var lb = _wc_find_top_level_char_pos(anm, UInt8(ord("[")))
                    if lb >= 0:
                        anm = _wc_trim(String(anm[byte=0:lb]))
                    var req_ty = _wc_trim(String(lhs[byte=cpos + 1 :])) if cpos >= 0 else String("")
                    var wcond = String("")
                    var wpos = _wc_find_top_level_kw(req_ty, "where")
                    if wpos >= 0:
                        wcond = _wc_trim(String(req_ty[byte=wpos + 5 :]))
                        req_ty = _wc_trim(String(req_ty[byte=0:wpos]))
                    var asp = _wc_find_first_non_trivia_span(arena, ah_pair[0], boff + running + ah_pair[1])
                    if anm.byte_length() > 0:
                        rec.aliases.append(
                            TraitAliasDeclInfo(anm, req_ty, wcond, rhs, has_def, asp[0], asp[1])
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
) -> Bool:
    """Check call argument types against local generic trait bounds & surface `ConformanceNote`s."""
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
        if ai >= len(fn_sig.args):
            break
        if ai < len(arg_indets) and arg_indets[ai]:
            continue
        ref fa = fn_sig.args[ai]
        var arg_ty = _wc_trim(arg_types[ai])
        if arg_ty.byte_length() == 0 or arg_ty.startswith("ref ") or arg_ty.startswith("ref["):
            continue
        var at_head = arg_ty
        var lb_a = at_head.find("[")
        if lb_a:
            at_head = _wc_trim(String(at_head[byte=0 : lb_a.value()]))
        if (
            at_head not in local_type_names
            or at_head in nonmaterializable_types
            or at_head in local_trait_names
        ):
            continue

        var expected_p = _wc_trim(fa.type_name)
        if expected_p.startswith("*"):
            expected_p = _wc_trim(String(expected_p[byte=1:]))
        if case .some(bound_str) = param_bounds.find(expected_p):
            var cr = conforms_by_name(ctx, scope, arg_ty, bound_str, st, assumption_texts)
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
                            ln.end_byte if ln.end_byte >= ln.start_byte else ln.start_byte,
                            nlc[0],
                            nlc[1],
                        ),
                    )
                )
            var flc = line_index.line_col(fn_decl_start)
            notes.append(
                DiagNote(
                    String("function declared here"),
                    TextSpan(body.file_path, fn_decl_start, fn_decl_end, flc[0], flc[1]),
                )
            )
            # Attach `'Alias' is aka 'Trait1 & Trait2'` note for trait aliases (`ASTType.cpp:444-462`).
            var al_info = resolve_source_trait_alias_info(ctx, scope, bound_str)
            if al_info[0] and al_info[1].byte_length() == 0 and al_info[2].byte_length() > 0:
                var clc = line_index.line_col(call_start)
                notes.append(
                    DiagNote(
                        String("'", bound_str, "' is aka '", al_info[2], "'"),
                        TextSpan(body.file_path, call_start, call_end, clc[0], clc[1]),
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
