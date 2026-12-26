"""Shared `where` clause message parsing, validation, and proposition formatting.

Ports upstream `Signatures.cpp:1438-1538` (`ParsedConstraint::parse`,
`extractParenthesizedMessage`, `parseElseMessage`) verbatim so `sig/builder`,
`sema_traits/constraints`, `sema_traits/conformance`, and `sema_expr/check_body`
share a single source of truth with zero duplication.

# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
# upstream: Mojo/lib/MojoParser/Constraints.cpp:64-234
"""

from std.collections import List


# upstream: Mojo/lib/MojoParser/Signatures.h:ParsedConstraint
struct ParsedWhereConstraint(Copyable, Movable):
    """Parsed `where` clause split into condition, optional message, and parse error."""

    var cond_text: String
    var message: String
    var has_message: Bool
    var error_code: String
    var error_msg: String
    var error_rel_start: Int
    var error_rel_end: Int

    def __init__(
        out self,
        cond_text: String,
        message: String = "",
        has_message: Bool = False,
        error_code: String = "",
        error_msg: String = "",
        error_rel_start: Int = 0,
        error_rel_end: Int = 0,
    ):
        self.cond_text = cond_text
        self.message = message
        self.has_message = has_message
        self.error_code = error_code
        self.error_msg = error_msg
        self.error_rel_start = error_rel_start
        self.error_rel_end = error_rel_end

    def __init__(out self, *, copy: Self):
        self.cond_text = copy.cond_text
        self.message = copy.message
        self.has_message = copy.has_message
        self.error_code = copy.error_code
        self.error_msg = copy.error_msg
        self.error_rel_start = copy.error_rel_start
        self.error_rel_end = copy.error_rel_end

    @always_inline
    def has_error(self) -> Bool:
        return self.error_msg.byte_length() > 0


@always_inline
def _wp_is_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


@always_inline
def _wp_is_ws_byte(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\r"))
        or b == UInt8(ord("\n"))
    )


def _wp_trim_bounds(bs: Span[UInt8, _], start: Int, end: Int) -> Tuple[Int, Int]:
    var s = start
    var e = end
    while s < e and _wp_is_ws_byte(bs[s]):
        s += 1
    while e > s and _wp_is_ws_byte(bs[e - 1]):
        e -= 1
    return (s, e)


def _wp_skip_comment(bs: Span[UInt8, _], pos: Int, end: Int) -> Int:
    var i = pos
    while i < end and bs[i] != UInt8(ord("\n")) and bs[i] != UInt8(ord("\r")):
        i += 1
    return i


def _wp_skip_string_token(
    bs: Span[UInt8, _], pos: Int, end: Int
) -> Tuple[Int, Bool, Bool, Bool]:
    """Scan a string literal starting at optional prefix + quote.

    Returns `(end_pos, ok, is_disallowed_interp, is_raw)`.
    Rejects `t"..."` / `f"..."` as non-string-literal messages per `Signatures.cpp:1531`.
    """
    var i = pos
    var is_raw = False
    var is_interp = False
    var p_start = i
    while i < end and _wp_is_ident_byte(bs[i]):
        var c = bs[i]
        if c == UInt8(ord("r")) or c == UInt8(ord("R")):
            is_raw = True
            i += 1
        elif (
            c == UInt8(ord("t"))
            or c == UInt8(ord("T"))
            or c == UInt8(ord("f"))
            or c == UInt8(ord("F"))
        ):
            is_interp = True
            i += 1
        elif c == UInt8(ord("b")) or c == UInt8(ord("B")):
            is_interp = True
            i += 1
        else:
            return (pos, False, False, False)
        if i - p_start > 2:
            return (pos, False, False, False)
    if i >= end or (bs[i] != UInt8(ord('"')) and bs[i] != UInt8(ord("'"))):
        return (pos, False, False, False)
    var q = bs[i]
    var is_triple = (
        i + 2 < end and bs[i + 1] == q and bs[i + 2] == q
    )
    if is_triple:
        i += 3
        while i < end:
            if bs[i] == UInt8(ord("\\")) and i + 1 < end:
                i += 2
                continue
            if i + 2 < end and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                return (i + 3, True, is_interp, is_raw)
            i += 1
        return (end, False, is_interp, is_raw)
    i += 1
    while i < end:
        if bs[i] == UInt8(ord("\\")) and i + 1 < end:
            i += 2
            continue
        if bs[i] == q:
            return (i + 1, True, is_interp, is_raw)
        if bs[i] == UInt8(ord("\n")) or bs[i] == UInt8(ord("\r")):
            return (i, False, is_interp, is_raw)
        i += 1
    return (end, False, is_interp, is_raw)


def _wp_decode_string_token(
    bs: Span[UInt8, _], start: Int, end: Int, is_raw: Bool
) -> String:
    var i = start
    while i < end and bs[i] != UInt8(ord('"')) and bs[i] != UInt8(ord("'")):
        i += 1
    if i >= end:
        return String("")
    var q = bs[i]
    var is_triple = (
        i + 2 < end and bs[i + 1] == q and bs[i + 2] == q
    )
    var body_s = i + (3 if is_triple else 1)
    var body_e = end - (3 if is_triple else 1)
    if body_e < body_s:
        return String("")
    var out = List[UInt8](capacity=body_e - body_s)
    var p = body_s
    while p < body_e:
        if not is_raw and bs[p] == UInt8(ord("\\")) and p + 1 < body_e:
            var nc = bs[p + 1]
            if nc == UInt8(ord("n")):
                out.append(UInt8(ord("\n")))
            elif nc == UInt8(ord("t")):
                out.append(UInt8(ord("\t")))
            elif nc == UInt8(ord("r")):
                out.append(UInt8(ord("\r")))
            elif nc == UInt8(ord("\\")):
                out.append(UInt8(ord("\\")))
            elif nc == UInt8(ord('"')):
                out.append(UInt8(ord('"')))
            elif nc == UInt8(ord("'")):
                out.append(UInt8(ord("'")))
            else:
                out.append(UInt8(ord("\\")))
                out.append(nc)
            p += 2
            continue
        out.append(bs[p])
        p += 1
    return String(unsafe_from_utf8=out)


def _wp_is_wrapped_in_single_paren(
    bs: Span[UInt8, _], start: Int, end: Int
) -> Bool:
    var tb = _wp_trim_bounds(bs, start, end)
    var s = tb[0]
    var e = tb[1]
    if e - s < 2 or bs[s] != UInt8(ord("(")) or bs[e - 1] != UInt8(ord(")")):
        return False
    var pd = 0
    var bd = 0
    var cd = 0
    var i = s
    while i < e:
        var c = bs[i]
        if c == UInt8(ord("#")):
            i = _wp_skip_comment(bs, i, e)
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var sr = _wp_skip_string_token(bs, i, e)
            if sr[0] > i:
                i = sr[0]
                continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")):
            pd -= 1
            if pd == 0 and bd == 0 and cd == 0 and i != e - 1:
                return False
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        i += 1
    return pd == 0 and bd == 0 and cd == 0


def _wp_parse_string_literal_concat(
    bs: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, String]:
    """Parse one or more adjacent string literals (optionally wrapped in outer parens).

    # upstream: Mojo/lib/MojoParser/Signatures.cpp:1487-1494, 1525-1536
    """
    var tb = _wp_trim_bounds(bs, start, end)
    var s = tb[0]
    var e = tb[1]
    while _wp_is_wrapped_in_single_paren(bs, s, e):
        tb = _wp_trim_bounds(bs, s + 1, e - 1)
        s = tb[0]
        e = tb[1]
    if s >= e:
        return (False, String(""))
    var i = s
    var count = 0
    var buf = String("")
    while i < e:
        while i < e:
            if _wp_is_ws_byte(bs[i]):
                i += 1
                continue
            if bs[i] == UInt8(ord("#")):
                i = _wp_skip_comment(bs, i, e)
                continue
            break
        if i >= e:
            break
        var sr = _wp_skip_string_token(bs, i, e)
        if not sr[1] or sr[2] or sr[0] <= i:
            return (False, String(""))
        buf.write(_wp_decode_string_token(bs, i, sr[0], sr[3]))
        count += 1
        i = sr[0]
    if count == 0:
        return (False, String(""))
    return (True, buf^)


def _wp_find_message_else(bs: Span[UInt8, _], start: Int, end: Int) -> Int:
    """Find a top-level `else` that is NOT paired with a preceding ternary `if`."""
    var pd = 0
    var bd = 0
    var cd = 0
    var if_depth = 0
    var i = start
    while i < end:
        var c = bs[i]
        if c == UInt8(ord("#")):
            i = _wp_skip_comment(bs, i, end)
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var sr = _wp_skip_string_token(bs, i, end)
            if sr[0] > i:
                i = sr[0]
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
        elif pd == 0 and bd == 0 and cd == 0 and _wp_is_ident_byte(c):
            var ks = i
            while i < end and _wp_is_ident_byte(bs[i]):
                i += 1
            var prev_dot = ks > start and bs[ks - 1] == UInt8(ord("."))
            if not prev_dot:
                var kw = StringSpan(unsafe_from_utf8=bs[ks:i])
                if kw == "if":
                    if_depth += 1
                elif kw == "else":
                    if if_depth > 0:
                        if_depth -= 1
                    else:
                        return ks
            continue
        i += 1
    return -1


def _wp_split_top_level_commas(
    bs: Span[UInt8, _], start: Int, end: Int
) -> List[Tuple[Int, Int]]:
    var out = List[Tuple[Int, Int]]()
    var pd = 0
    var bd = 0
    var cd = 0
    var seg_s = start
    var i = start
    while i < end:
        var c = bs[i]
        if c == UInt8(ord("#")):
            i = _wp_skip_comment(bs, i, end)
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var sr = _wp_skip_string_token(bs, i, end)
            if sr[0] > i:
                i = sr[0]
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
        elif c == UInt8(ord(",")) and pd == 0 and bd == 0 and cd == 0:
            out.append((seg_s, i))
            seg_s = i + 1
        i += 1
    out.append((seg_s, end))
    return out^


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
def parse_where_constraint_text(
    raw: String, what: String = "a 'where' clause"
) -> ParsedWhereConstraint:
    """Parse and validate `(cond, "msg")` and `cond else "msg"` on a `where` clause."""
    var bs = raw.as_bytes()
    var tb = _wp_trim_bounds(bs, 0, len(bs))
    var s = tb[0]
    var e = tb[1]
    if s >= e:
        return ParsedWhereConstraint(String(""))

    # Split optional trailing `else` message (skipping ternary `if ... else ...`).
    var else_pos = _wp_find_message_else(bs, s, e)
    var cond_s = s
    var cond_e = e
    if else_pos >= 0:
        var cb = _wp_trim_bounds(bs, s, else_pos)
        cond_s = cb[0]
        cond_e = cb[1]

    var message = String("")
    var has_message = False
    var final_cond = String(StringSpan(unsafe_from_utf8=bs[cond_s:cond_e]))

    # Step 1: Check parenthesized tuple form `where (cond, "msg")` (`Signatures.cpp:1456-1497`).
    if _wp_is_wrapped_in_single_paren(bs, cond_s, cond_e):
        var ib = _wp_trim_bounds(bs, cond_s + 1, cond_e - 1)
        var elems = _wp_split_top_level_commas(bs, ib[0], ib[1])
        if len(elems) > 1:
            if len(elems) != 2:
                return ParsedWhereConstraint(
                    cond_text=final_cond,
                    error_code=String("E_WHERE_MESSAGE"),
                    error_msg=String(
                        "a 'where' clause takes a condition and an optional"
                        " message: 'where (condition, \"message\")'"
                    ),
                    error_rel_start=ib[0],
                    error_rel_end=ib[1],
                )
            var e0b = _wp_trim_bounds(bs, elems[0][0], elems[0][1])
            var e1b = _wp_trim_bounds(bs, elems[1][0], elems[1][1])
            if e1b[0] >= e1b[1]:
                # Trailing comma `(cond,)` has wrong arity.
                return ParsedWhereConstraint(
                    cond_text=final_cond,
                    error_code=String("E_WHERE_MESSAGE"),
                    error_msg=String(
                        "a 'where' clause takes a condition and an optional"
                        " message: 'where (condition, \"message\")'"
                    ),
                    error_rel_start=ib[0],
                    error_rel_end=ib[1],
                )
            var msg_res = _wp_parse_string_literal_concat(bs, e1b[0], e1b[1])
            if not msg_res[0]:
                return ParsedWhereConstraint(
                    cond_text=String(
                        StringSpan(unsafe_from_utf8=bs[e0b[0] : e0b[1]])
                    ),
                    error_code=String("E_WHERE_MESSAGE"),
                    error_msg=String(
                        "the message in ", what, " must be a string literal"
                    ),
                    error_rel_start=e1b[0],
                    error_rel_end=e1b[1],
                )
            final_cond = String(
                StringSpan(unsafe_from_utf8=bs[e0b[0] : e0b[1]])
            )
            message = msg_res[1].copy()
            has_message = True

    # Step 2: Check `else "msg"` form (`Signatures.cpp:1499-1538`).
    if else_pos >= 0:
        if has_message:
            return ParsedWhereConstraint(
                cond_text=final_cond,
                message=message,
                has_message=True,
                error_code=String("E_WHERE_MESSAGE"),
                error_msg=String(
                    "a 'where' clause takes at most one message: prefer"
                    " 'where condition else \"message\"'"
                ),
                error_rel_start=else_pos,
                error_rel_end=else_pos + 4,
            )
        var eb = _wp_trim_bounds(bs, else_pos + 4, e)
        if eb[0] >= eb[1]:
            return ParsedWhereConstraint(
                cond_text=final_cond,
                error_code=String("E_WHERE_MESSAGE"),
                error_msg=String("expected a string literal message after 'else'"),
                error_rel_start=else_pos,
                error_rel_end=e,
            )
        var fc = bs[eb[0]]
        if (
            fc == UInt8(ord(":"))
            or fc == UInt8(ord(","))
            or fc == UInt8(ord("="))
            or fc == UInt8(ord(")"))
            or fc == UInt8(ord("]"))
        ):
            return ParsedWhereConstraint(
                cond_text=final_cond,
                error_code=String("E_WHERE_MESSAGE"),
                error_msg=String("expected a string literal message after 'else'"),
                error_rel_start=eb[0],
                error_rel_end=eb[0] + 1,
            )
        var else_msg_res = _wp_parse_string_literal_concat(bs, eb[0], eb[1])
        if not else_msg_res[0]:
            return ParsedWhereConstraint(
                cond_text=final_cond,
                error_code=String("E_WHERE_MESSAGE"),
                error_msg=String(
                    "the message in ", what, " must be a string literal"
                ),
                error_rel_start=eb[0],
                error_rel_end=eb[1],
            )
        message = else_msg_res[1].copy()
        has_message = True

    return ParsedWhereConstraint(
        cond_text=final_cond,
        message=message,
        has_message=has_message,
    )
