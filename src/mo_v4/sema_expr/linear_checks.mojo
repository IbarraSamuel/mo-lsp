"""Linear type (`@explicit_destroy`, `not Deinitable`) validation & metadata helpers.

Layer: `mo_v4.sema_expr`. Pure AST/token helpers keeping `check_body.mojo` modular
and preserving the acyclic package DAG.

# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3895-4010, 4241-4313, 5487-5556
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp:744-773
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:621-745, 4085-4175
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:4468-4479
"""

from std.collections import List, Optional

from mo_v4.base import DiagNote, FileLineIndex, Severity, TextSpan
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from mo_v4.sema_expr.typed_body import TypedBody


comptime DEINIT_CLAUSE_IMPLICIT: UInt8 = UInt8(0)
comptime DEINIT_CLAUSE_UNCONDITIONAL: UInt8 = UInt8(1)
comptime DEINIT_CLAUSE_OPT_OUT: UInt8 = UInt8(2)
comptime DEINIT_CLAUSE_CONDITIONAL: UInt8 = UInt8(3)


struct LinearDiagSpec(Copyable, Movable):
    """Deferred diagnostic (error or warning) with optional note for type decls."""

    var severity: Severity
    var code: String
    var message: String
    var abs_start: UInt32
    var abs_end: UInt32
    var note_message: String
    var note_start: UInt32
    var note_end: UInt32

    def __init__(
        out self,
        severity: Severity,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
        note_message: String = "",
        note_start: UInt32 = UInt32(0),
        note_end: UInt32 = UInt32(0),
    ):
        self.severity = severity
        self.code = code
        self.message = message
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.note_message = note_message
        self.note_start = note_start
        self.note_end = note_end


struct DeinitMethodHint(Copyable, Movable):
    """One unique non-static, non-`__deinit__` `deinit self` method hint."""

    var name: String
    var has_extra_args: Bool
    var decl_offset: UInt32
    var decl_len: UInt32

    def __init__(
        out self,
        name: String,
        has_extra_args: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        decl_len: UInt32 = UInt32(0),
    ):
        self.name = name
        self.has_extra_args = has_extra_args
        self.decl_offset = decl_offset
        self.decl_len = decl_len


struct ExplicitDestroyDecInfo(Copyable, Movable):
    """Structured parse result for `@explicit_destroy` on a `struct` or `trait`."""

    var present: Bool
    var is_bare: Bool
    var arg_count: Int
    var is_string_lit: Bool
    var message: String
    var dec_abs_start: UInt32
    var dec_abs_end: UInt32
    var arg_abs_start: UInt32
    var arg_abs_end: UInt32

    def __init__(out self):
        self.present = False
        self.is_bare = False
        self.arg_count = 0
        self.is_string_lit = False
        self.message = String("")
        self.dec_abs_start = UInt32(0)
        self.dec_abs_end = UInt32(0)
        self.arg_abs_start = UInt32(0)
        self.arg_abs_end = UInt32(0)


struct DeinitableClauseInfo(Copyable, Movable):
    """Parsed `Deinitable` conformance entry metadata from a type header."""

    var kind: UInt8
    var cond_expr: String
    var has_else_message: Bool
    var else_message: String
    var clause_abs_start: UInt32
    var clause_abs_end: UInt32

    def __init__(out self):
        self.kind = DEINIT_CLAUSE_IMPLICIT
        self.cond_expr = String("")
        self.has_else_message = False
        self.else_message = String("")
        self.clause_abs_start = UInt32(0)
        self.clause_abs_end = UInt32(0)


@always_inline
def _is_ws_byte(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


@always_inline
def _is_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _trim_span_bytes(raw: String, start: Int, end: Int) -> Tuple[Int, Int]:
    var bs = raw.as_bytes()
    var lo = start if start >= 0 else 0
    var hi = end if end <= len(bs) else len(bs)
    while lo < hi and _is_ws_byte(bs[lo]):
        lo += 1
    while hi > lo and _is_ws_byte(bs[hi - 1]):
        hi -= 1
    return (lo, hi)


def _strip_outer_parens_range(
    raw: String, start: Int, end: Int
) -> Tuple[Int, Int]:
    var bs = raw.as_bytes()
    var se = _trim_span_bytes(raw, start, end)
    var lo = se[0]
    var hi = se[1]
    while hi - lo >= 2 and bs[lo] == UInt8(ord("(")) and bs[hi - 1] == UInt8(ord(")")):
        var depth = 0
        var in_q: UInt8 = 0
        var esc = False
        var wraps = True
        for i in range(lo, hi):
            var ch = bs[i]
            if in_q != 0:
                if esc:
                    esc = False
                elif ch == UInt8(ord("\\")):
                    esc = True
                elif ch == in_q:
                    in_q = 0
                continue
            if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
                in_q = ch
            elif ch == UInt8(ord("(")):
                depth += 1
            elif ch == UInt8(ord(")")):
                depth -= 1
                if depth == 0 and i < hi - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            se = _trim_span_bytes(raw, lo + 1, hi - 1)
            lo = se[0]
            hi = se[1]
        else:
            break
    return (lo, hi)


def _parse_adjacent_string_literals(
    raw: String, start: Int, end: Int
) -> Tuple[Bool, String]:
    """Parse one or more adjacent quoted string literals (optionally parenthesized).

    Rejects t-strings / f-strings / non-string expressions.
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3924-3931
    # upstream: Mojo/lib/MojoParser/Signatures.cpp:1499-1530
    """
    var rng = _strip_outer_parens_range(raw, start, end)
    var lo = rng[0]
    var hi = rng[1]
    var bs = raw.as_bytes()
    if lo >= hi:
        return (False, String(""))
    var out = String("")
    var pos = lo
    var count = 0
    while pos < hi:
        while pos < hi and _is_ws_byte(bs[pos]):
            pos += 1
        if pos >= hi:
            break
        var q = bs[pos]
        if q != UInt8(ord('"')) and q != UInt8(ord("'")):
            return (False, String(""))
        var i = pos + 1
        var closed = False
        while i < hi:
            if bs[i] == UInt8(ord("\\")) and i + 1 < hi:
                var nxt = bs[i + 1]
                if nxt == UInt8(ord("n")):
                    out.write("\n")
                elif nxt == UInt8(ord("t")):
                    out.write("\t")
                elif nxt == UInt8(ord("r")):
                    out.write("\r")
                else:
                    out.write(StringSpan(unsafe_from_utf8=bs[i + 1 : i + 2]))
                i += 2
            elif bs[i] == q:
                closed = True
                i += 1
                break
            else:
                out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
                i += 1
        if not closed:
            return (False, String(""))
        count += 1
        pos = i
    if count == 0:
        return (False, String(""))
    return (True, out^)


def _count_top_level_args(raw: String, start: Int, end: Int) -> Tuple[Int, Int, Int]:
    """Return `(arg_count, first_arg_start, first_arg_end)` inside `(...)`."""
    var se = _trim_span_bytes(raw, start, end)
    var lo = se[0]
    var hi = se[1]
    if lo >= hi:
        return (0, lo, hi)
    var bs = raw.as_bytes()
    var depth = 0
    var in_q: UInt8 = 0
    var esc = False
    var count = 0
    var cur_s = lo
    var first_s = lo
    var first_e = hi
    for i in range(lo, hi):
        var ch = bs[i]
        if in_q != 0:
            if esc:
                esc = False
            elif ch == UInt8(ord("\\")):
                esc = True
            elif ch == in_q:
                in_q = 0
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
        elif ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
            depth += 1
        elif ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
        elif ch == UInt8(ord(",")) and depth == 0:
            var seg = _trim_span_bytes(raw, cur_s, i)
            if seg[0] < seg[1]:
                if count == 0:
                    first_s = seg[0]
                    first_e = seg[1]
                count += 1
            cur_s = i + 1
    var tail = _trim_span_bytes(raw, cur_s, hi)
    if tail[0] < tail[1]:
        if count == 0:
            first_s = tail[0]
            first_e = tail[1]
        count += 1
    return (count, first_s, first_e)


def _render_handle_text_local(
    arena: GreenArena, h: GreenHandle, mut out: String
):
    if h.is_token():
        out += arena.token_text(h)
        return
    if h.is_node():
        var n = arena.node_child_count(h)
        for i in range(n):
            _render_handle_text_local(arena, arena.node_child_at(h, i), out)


def _node_text_local(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    _render_handle_text_local(arena, h, out)
    return out^


def parse_explicit_destroy_decorator(
    arena: GreenArena, decl_handle: GreenHandle, decl_abs_off: UInt32
) -> ExplicitDestroyDecInfo:
    """Parse exact `@explicit_destroy` decorator from a `struct`/`trait` HEADER.

    Avoids substring matching and skips allocations when no `DECORATOR` child exists.
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3895-3932
    """
    var info = ExplicitDestroyDecInfo()
    if not decl_handle.is_node():
        return info^
    var hdr = GreenHandle.INVALID
    var hdr_off = decl_abs_off
    var cur_off = decl_abs_off
    for i in range(arena.node_child_count(decl_handle)):
        var ch = arena.node_child_at(decl_handle, i)
        var clen = arena.child_text_len(ch)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            hdr = ch
            hdr_off = cur_off
            break
        cur_off += clen
    if not hdr.is_valid() or not hdr.is_node():
        return info^

    var d_off = hdr_off
    for i in range(arena.node_child_count(hdr)):
        var ch = arena.node_child_at(hdr, i)
        var clen = arena.child_text_len(ch)
        if arena.child_kind(ch) == SyntaxKind.DECORATOR:
            var raw = _node_text_local(arena, ch)
            var bs = raw.as_bytes()
            var n = len(bs)
            var at = 0
            while at < n and _is_ws_byte(bs[at]):
                at += 1
            if at < n and bs[at] == UInt8(ord("@")):
                var ns = at + 1
                while ns < n and _is_ws_byte(bs[ns]):
                    ns += 1
                var ne = ns
                while ne < n and _is_ident_byte(bs[ne]):
                    ne += 1
                if (
                    ne - ns == 16
                    and StringSpan(unsafe_from_utf8=bs[ns:ne]) == "explicit_destroy"
                ):
                    info.present = True
                    info.dec_abs_start = d_off + UInt32(at)
                    var raw_end = n
                    while raw_end > at and _is_ws_byte(bs[raw_end - 1]):
                        raw_end -= 1
                    info.dec_abs_end = d_off + UInt32(raw_end)
                    var after_nm = ne
                    while after_nm < n and _is_ws_byte(bs[after_nm]):
                        after_nm += 1
                    if after_nm >= n or bs[after_nm] != UInt8(ord("(")):
                        info.is_bare = True
                        return info^
                    # Locate matching closing paren.
                    var depth = 0
                    var in_q: UInt8 = 0
                    var esc = False
                    var rp = -1
                    for j in range(after_nm, n):
                        var c = bs[j]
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
                            depth += 1
                        elif c == UInt8(ord(")")):
                            depth -= 1
                            if depth == 0:
                                rp = j
                                break
                    if rp < 0:
                        info.is_bare = True
                        return info^
                    info.dec_abs_end = d_off + UInt32(rp + 1)
                    var arg_stats = _count_top_level_args(raw, after_nm + 1, rp)
                    info.arg_count = arg_stats[0]
                    info.arg_abs_start = d_off + UInt32(arg_stats[1])
                    info.arg_abs_end = d_off + UInt32(arg_stats[2])
                    if arg_stats[0] == 1:
                        var str_res = _parse_adjacent_string_literals(
                            raw, arg_stats[1], arg_stats[2]
                        )
                        info.is_string_lit = str_res[0]
                        if str_res[0]:
                            info.message = str_res[1]
                    return info^
        d_off += clen
    return info^


def _skip_ws_and_comments(
    raw: String, start: Int, end: Int
) -> Int:
    var bs = raw.as_bytes()
    var i = start
    while i < end:
        if _is_ws_byte(bs[i]):
            i += 1
        elif bs[i] == UInt8(ord("#")):
            while i < end and bs[i] != UInt8(ord("\n")):
                i += 1
        else:
            break
    return i


def _find_top_level_kw_in_range(
    raw: String, start: Int, end: Int, kw: StaticString
) -> Int:
    var bs = raw.as_bytes()
    var kb = kw.as_bytes()
    var kn = len(kb)
    var depth = 0
    var in_q: UInt8 = 0
    var esc = False
    var i = start
    while i < end:
        var ch = bs[i]
        if in_q != 0:
            if esc:
                esc = False
            elif ch == UInt8(ord("\\")):
                esc = True
            elif ch == in_q:
                in_q = 0
            i += 1
            continue
        if ch == UInt8(ord("#")):
            while i < end and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
            i += 1
            continue
        if ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
            depth += 1
            i += 1
            continue
        if ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0 and i + kn <= end:
            var ok_l = i == start or not _is_ident_byte(bs[i - 1])
            var ok_r = i + kn == end or not _is_ident_byte(bs[i + kn])
            if ok_l and ok_r:
                var matched = True
                for j in range(kn):
                    if bs[i + j] != kb[j]:
                        matched = False
                        break
                if matched:
                    return i
        i += 1
    return -1


def parse_deinitable_clause(
    trait_list_text: String, list_abs_start: UInt32
) -> DeinitableClauseInfo:
    """Parse `Deinitable` conformance entry (if any) from `(conformance_list)` text.

    Handles `not Deinitable [else ...]`, `Deinitable where cond [else (...)]`,
    bare unconditional `Deinitable`, and interleaved `#` comments.
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3652-3658, 3965-3972
    """
    var out = DeinitableClauseInfo()
    var bs = trait_list_text.as_bytes()
    var n = len(bs)
    var depth = 0
    var in_q: UInt8 = 0
    var esc = False
    var seg_start = 0

    var i = 0
    while i <= n:
        var at_end = i == n
        var is_sep = False
        if not at_end:
            var ch = bs[i]
            if in_q != 0:
                if esc:
                    esc = False
                elif ch == UInt8(ord("\\")):
                    esc = True
                elif ch == in_q:
                    in_q = 0
                i += 1
                continue
            if ch == UInt8(ord("#")):
                while i < n and bs[i] != UInt8(ord("\n")):
                    i += 1
                continue
            if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
                in_q = ch
                i += 1
                continue
            if ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
                depth += 1
                i += 1
                continue
            if ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
                if depth > 0:
                    depth -= 1
                i += 1
                continue
            if ch == UInt8(ord(",")) and depth == 0:
                is_sep = True
        if at_end or is_sep:
            var lo = _skip_ws_and_comments(trait_list_text, seg_start, i)
            var hi = i
            while hi > lo and _is_ws_byte(bs[hi - 1]):
                hi -= 1
            seg_start = i + 1
            if lo >= hi:
                i += 1
                continue

            var else_pos = _find_top_level_kw_in_range(
                trait_list_text, lo, hi, "else"
            )
            var main_hi = else_pos if else_pos >= 0 else hi
            var where_pos = _find_top_level_kw_in_range(
                trait_list_text, lo, main_hi, "where"
            )
            var head_hi = where_pos if where_pos >= 0 else main_hi
            var hse = _trim_span_bytes(trait_list_text, lo, head_hi)
            var hlo = hse[0]
            var hhi = hse[1]

            var is_neg = False
            if (
                hhi - hlo >= 4
                and StringSpan(unsafe_from_utf8=bs[hlo : hlo + 3]) == "not"
                and _is_ws_byte(bs[hlo + 3])
            ):
                is_neg = True
                var rest = _trim_span_bytes(trait_list_text, hlo + 3, hhi)
                hlo = rest[0]
                hhi = rest[1]

            var head_str = String(StringSpan(unsafe_from_utf8=bs[hlo:hhi]))
            var is_deinitable = head_str == "Deinitable"
            if not is_deinitable and head_str.byte_length() > 11:
                var hb = head_str.as_bytes()
                if (
                    StringSpan(unsafe_from_utf8=hb[len(hb) - 11 :])
                    == ".Deinitable"
                ):
                    is_deinitable = True
            if not is_deinitable:
                i += 1
                continue

            out.clause_abs_start = list_abs_start + UInt32(lo)
            out.clause_abs_end = list_abs_start + UInt32(hi)
            if else_pos >= 0:
                var mr = _parse_adjacent_string_literals(
                    trait_list_text, else_pos + 4, hi
                )
                if mr[0]:
                    out.has_else_message = True
                    out.else_message = mr[1]
            if is_neg:
                out.kind = DEINIT_CLAUSE_OPT_OUT
                return out^
            if where_pos >= 0:
                var cr = _strip_outer_parens_range(
                    trait_list_text, where_pos + 5, main_hi
                )
                var cstr = String(StringSpan(unsafe_from_utf8=bs[cr[0] : cr[1]]))
                out.cond_expr = cstr
                if cstr == "False":
                    out.kind = DEINIT_CLAUSE_OPT_OUT
                elif cstr == "True":
                    out.kind = DEINIT_CLAUSE_UNCONDITIONAL
                else:
                    out.kind = DEINIT_CLAUSE_CONDITIONAL
                return out^
            out.kind = DEINIT_CLAUSE_UNCONDITIONAL
            return out^
        i += 1
    return out^


def _truncate_deprecated_message(msg: String) -> String:
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3982-3984
    if msg.byte_length() > 40:
        return String(msg[byte = 0:37]) + "..."
    return msg


def validate_explicit_destroy_decl(
    is_trait: Bool,
    trait_conforms_deinitable: Bool,
    dec: ExplicitDestroyDecInfo,
    clause: DeinitableClauseInfo,
    is_precluded_linear: Bool,
    decl_kw_start: UInt32,
    decl_kw_end: UInt32,
) -> List[LinearDiagSpec]:
    """Validate `@explicit_destroy` on a `struct` or `trait` (R1–R9).

    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3895-4010, 4241-4313, 5487-5556
    """
    var diags = List[LinearDiagSpec]()
    if not dec.present:
        return diags^

    # R1 / R2: bare `@explicit_destroy` without argument list.
    if dec.is_bare:
        var note = (
            String(
                "Use a `not Deinitable` conformance on struct declarations instead. `@explicit_destroy` on traits is deprecated."
            )
            if is_trait
            else String(
                "Use a `not Deinitable` conformance to opt out of implicit deletion. `@explicit_destroy` is deprecated."
            )
        )
        diags.append(
            LinearDiagSpec(
                Severity.ERROR,
                String("E_EXPLICIT_DESTROY_REQUIRES_ARG"),
                String('@explicit_destroy requires an argument: `@explicit_destroy("...")`'),
                dec.dec_abs_start,
                dec.dec_abs_end,
                note,
                decl_kw_start,
                decl_kw_end,
            )
        )
        return diags^

    # R3: empty `()` or `> 1` arguments.
    if dec.arg_count != 1:
        diags.append(
            LinearDiagSpec(
                Severity.ERROR,
                String("E_EXPLICIT_DESTROY_ARITY"),
                String('expected exactly one argument: `@explicit_destroy("...")`'),
                dec.dec_abs_start,
                dec.dec_abs_end,
            )
        )
        return diags^

    # R4: non-string-literal argument.
    if not dec.is_string_lit:
        diags.append(
            LinearDiagSpec(
                Severity.ERROR,
                String("E_EXPLICIT_DESTROY_NON_STR"),
                String('expected a string literal argument: `@explicit_destroy("...")`'),
                dec.arg_abs_start,
                dec.arg_abs_end,
            )
        )
        return diags^

    if is_trait:
        # R5: trait conforming to `Deinitable` cannot carry `@explicit_destroy` (anchored at `trait`).
        if trait_conforms_deinitable:
            diags.append(
                LinearDiagSpec(
                    Severity.ERROR,
                    String("E_EXPLICIT_DESTROY_DEINITABLE"),
                    String("@explicit_destroy cannot be used on a trait that conforms to Deinitable"),
                    decl_kw_start,
                    decl_kw_end,
                )
            )
        else:
            # R6: deprecated on linear trait.
            diags.append(
                LinearDiagSpec(
                    Severity.WARNING,
                    String("W_EXPLICIT_DESTROY_TRAIT_DEPRECATED"),
                    String("'@explicit_destroy' on a trait is deprecated; only structs support custom destruction messages right now"),
                    dec.dec_abs_start,
                    dec.dec_abs_end,
                )
            )
        return diags^

    # Struct rules R7 / R8 / R9.
    var is_uncond = (
        clause.kind == DEINIT_CLAUSE_IMPLICIT
        or clause.kind == DEINIT_CLAUSE_UNCONDITIONAL
    ) and not is_precluded_linear
    if is_uncond:
        # R8: unconditional `Deinitable` conflict.
        diags.append(
            LinearDiagSpec(
                Severity.ERROR,
                String("E_EXPLICIT_DESTROY_UNCONDITIONAL"),
                String("@explicit_destroy is not valid on `struct` with unconditional conformance to `Deinitable`"),
                dec.dec_abs_start,
                dec.dec_abs_end,
                String("Add a `not Deinitable` conformance or remove `@explicit_destroy`"),
                decl_kw_start,
                decl_kw_end,
            )
        )
        return diags^

    # R7: both non-empty `@explicit_destroy` and conformance `else` message.
    if dec.message.byte_length() > 0 and clause.has_else_message:
        diags.append(
            LinearDiagSpec(
                Severity.ERROR,
                String("E_EXPLICIT_DESTROY_DUPLICATE_MSG"),
                String("@explicit_destroy and the 'Deinitable' opt-out both give a message; remove '@explicit_destroy'"),
                dec.dec_abs_start,
                dec.dec_abs_end,
                String("opt-out message written here"),
                clause.clause_abs_start,
                clause.clause_abs_end,
            )
        )
        return diags^

    # R9: deprecation warning on struct with explicit opt-out or conditional `Deinitable`.
    var note_msg = (
        String("conformance already gives a message; remove '@explicit_destroy'")
        if clause.has_else_message
        else (
            String('add \'else "')
            + _truncate_deprecated_message(dec.message)
            + '"\' to this conformance'
        )
    )
    diags.append(
        LinearDiagSpec(
            Severity.WARNING,
            String("W_EXPLICIT_DESTROY_DEPRECATED"),
            String("'@explicit_destroy' is deprecated; use an 'else' message on the 'Deinitable' conformance"),
            dec.dec_abs_start,
            dec.dec_abs_end,
            note_msg,
            clause.clause_abs_start,
            clause.clause_abs_end,
        )
    )
    return diags^


def format_synth_dtor_field_error(
    field_name: String, field_type_name: String
) -> String:
    """Exact diagnostic for a non-`Deinitable` field in a synthesized `__deinit__`.

    # upstream: Mojo/lib/MojoParser/StructEmitter.cpp:744-773
    """
    return (
        String("field '")
        + field_name
        + "' has non-'Deinitable' type '"
        + field_type_name
        + "'"
    )


def emit_linear_diag_spec(
    spec: LinearDiagSpec,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    var notes = List[DiagNote]()
    if spec.note_message.byte_length() > 0:
        var nlc = line_index.line_col(spec.note_start)
        notes.append(
            DiagNote(
                spec.note_message,
                TextSpan(
                    body.file_path,
                    spec.note_start,
                    spec.note_end,
                    nlc[0],
                    nlc[1],
                ),
            )
        )
    if spec.severity == Severity.WARNING:
        _ = body.emit_warning(
            spec.code, spec.message, spec.abs_start, spec.abs_end, line_index, notes
        )
    else:
        _ = body.emit_error(
            spec.code, spec.message, spec.abs_start, spec.abs_end, line_index, notes
        )


def maybe_warn_redundant_transfer(
    is_rvalue: Bool,
    is_indeterminate: Bool,
    is_error: Bool,
    abs_start: UInt32,
    abs_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Warn on redundant `^` transfer from an already-owned RValue (R12).

    # upstream: Mojo/lib/MojoParser/ExprNodes.cpp:4468-4479
    """
    if not is_rvalue or is_indeterminate or is_error:
        return
    _ = body.emit_warning(
        String("W_REDUNDANT_TRANSFER"),
        String("transfer from an owned value has no effect and can be removed"),
        abs_start,
        abs_end,
        line_index,
    )
