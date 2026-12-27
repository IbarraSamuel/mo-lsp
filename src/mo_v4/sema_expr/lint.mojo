"""Opt-in stability marker (`@deprecated`/`@unavailable`/`@stable`), decorator validation, and docstring lints.

Layer: `mo_v4.sema_expr`. Disabled by default (`enable_lints: Bool = False`) so
semantic checking never produces unrequested style/deprecation noise.

# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:29-415
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:250-540,2696-2705
# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1025-1035,5118-5207,5735-5743
# upstream: Mojo/lib/MojoParser/DocString.cpp:238-243,965-980
"""

from std.collections import List, Optional, Set

from mo_v4.base import DiagFixIt, DiagNote, FileLineIndex, Severity, TextSpan
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from mo_v4.sema_expr.typed_body import TypedBody


struct LintConfig(Copyable, Movable):
    """Configuration for stability markers, decorator validation, API-author checks, and docstrings."""

    var enable_lints: Bool
    var check_deprecated: Bool
    var check_unavailable: Bool
    var check_unstable: Bool
    var warn_on_unstable_apis: Bool
    var check_docstrings: Bool
    var diagnose_missing_doc_strings: Bool
    var ignored_deprecations: List[String]
    var package_name: String
    var check_decorator_syntax: Bool
    var check_api_author: Bool

    def __init__(
        out self,
        enable_lints: Bool = False,
        check_deprecated: Bool = True,
        check_unavailable: Bool = True,
        check_unstable: Bool = False,
        check_docstrings: Bool = False,
        ignored_deprecations: List[String] = List[String](),
        warn_on_unstable_apis: Bool = False,
        diagnose_missing_doc_strings: Bool = False,
        package_name: String = "",
        check_decorator_syntax: Bool = False,
        check_api_author: Bool = False,
    ):
        self.enable_lints = enable_lints
        self.check_deprecated = check_deprecated
        self.check_unavailable = check_unavailable
        self.check_unstable = check_unstable
        self.warn_on_unstable_apis = warn_on_unstable_apis
        self.check_docstrings = check_docstrings
        self.diagnose_missing_doc_strings = diagnose_missing_doc_strings
        self.ignored_deprecations = ignored_deprecations.copy()
        self.package_name = package_name
        self.check_decorator_syntax = check_decorator_syntax
        self.check_api_author = check_api_author

    def wants_unstable(self) -> Bool:
        return self.check_unstable or self.warn_on_unstable_apis

    def wants_docstrings(self) -> Bool:
        return self.check_docstrings or self.diagnose_missing_doc_strings

    def is_ignored_deprecation(self, name: String) -> Bool:
        for i in range(len(self.ignored_deprecations)):
            if self.ignored_deprecations[i] == name:
                return True
        return False


struct DecoratorInfo(Copyable, Movable):
    """Parsed decorator and stability metadata attached to a declaration."""

    var is_deprecated: Bool
    var deprecation_message: String
    var deprecation_replacement: String
    var is_unavailable: Bool
    var unavailable_reason: String
    var unavailable_replacement: String
    var is_stable: Bool
    var is_stability_tracked: Bool
    var stable_since: String
    var stable_recursive: Bool
    var has_doc_hidden: Bool
    var is_invalid_deprecated: Bool
    var is_invalid_unavailable: Bool
    var is_invalid_stable: Bool
    var is_implicit: Bool
    var is_fieldwise_init: Bool
    var is_register_passable: Bool
    var is_register_passable_trivial: Bool
    var is_always_inline: Bool
    var is_staticmethod: Bool
    var is_parameter: Bool
    var is_export: Bool
    var is_synthetic: Bool
    var is_nested_origins_read_only: Bool
    var is_nested_origins_read_none: Bool
    var decl_file_path: String
    var package_name: String
    var owner_name: String
    var decl_offset: UInt32
    var decl_len: UInt32
    var decl_line: UInt32
    var decl_col: UInt32
    var deprecated_offset: UInt32
    var deprecated_len: UInt32
    var unavailable_offset: UInt32
    var unavailable_len: UInt32
    var stable_offset: UInt32
    var stable_len: UInt32

    def __init__(out self):
        self.is_deprecated = False
        self.deprecation_message = String("")
        self.deprecation_replacement = String("")
        self.is_unavailable = False
        self.unavailable_reason = String("")
        self.unavailable_replacement = String("")
        self.is_stable = False
        self.is_stability_tracked = False
        self.stable_since = String("")
        self.stable_recursive = False
        self.has_doc_hidden = False
        self.is_invalid_deprecated = False
        self.is_invalid_unavailable = False
        self.is_invalid_stable = False
        self.is_implicit = False
        self.is_fieldwise_init = False
        self.is_register_passable = False
        self.is_register_passable_trivial = False
        self.is_always_inline = False
        self.is_staticmethod = False
        self.is_parameter = False
        self.is_export = False
        self.is_synthetic = False
        self.is_nested_origins_read_only = False
        self.is_nested_origins_read_none = False
        self.decl_file_path = String("")
        self.package_name = String("")
        self.owner_name = String("")
        self.decl_offset = UInt32(0)
        self.decl_len = UInt32(0)
        self.decl_line = UInt32(0)
        self.decl_col = UInt32(0)
        self.deprecated_offset = UInt32(0)
        self.deprecated_len = UInt32(0)
        self.unavailable_offset = UInt32(0)
        self.unavailable_len = UInt32(0)
        self.stable_offset = UInt32(0)
        self.stable_len = UInt32(0)

    def nested_origin_access_code(self) -> UInt8:
        """Returns 2 for read_none, 1 for read_only, 0 for unrestricted."""
        if self.is_nested_origins_read_none:
            return UInt8(2)
        if self.is_nested_origins_read_only:
            return UInt8(1)
        return UInt8(0)


struct _ParsedDecArg(Copyable, Movable):
    var is_keyword: Bool
    var kw_name: String
    var raw_value: String
    var is_string: Bool
    var string_value: String
    var is_ident: Bool
    var ident_value: String
    var is_bool_true: Bool
    var val_rel_start: Int
    var val_rel_end: Int

    def __init__(out self):
        self.is_keyword = False
        self.kw_name = String("")
        self.raw_value = String("")
        self.is_string = False
        self.string_value = String("")
        self.is_ident = False
        self.ident_value = String("")
        self.is_bool_true = False
        self.val_rel_start = 0
        self.val_rel_end = 0


def _render_handle_text(arena: GreenArena, h: GreenHandle, mut out: String):
    if h.is_token():
        out += arena.token_text(h)
        return
    if h.is_node():
        var n = arena.node_child_count(h)
        for i in range(n):
            _render_handle_text(arena, arena.node_child_at(h, i), out)


def _node_text(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    _render_handle_text(arena, h, out)
    return out^


def _is_ws_byte(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


def _is_ident_start_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
    )


def _is_ident_cont_byte(b: UInt8) -> Bool:
    return _is_ident_start_byte(b) or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))


def _is_digit_byte(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("9"))


def _is_alnum_byte(b: UInt8) -> Bool:
    return _is_digit_byte(b) or (b >= UInt8(ord("a")) and b <= UInt8(ord("z"))) or (
        b >= UInt8(ord("A")) and b <= UInt8(ord("Z"))
    )


def _skip_ws_and_comments(bs: Span[UInt8, _], start: Int) -> Int:
    var n = len(bs)
    var i = start
    while i < n:
        if _is_ws_byte(bs[i]):
            i += 1
            continue
        if bs[i] == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        break
    return i


def _trim_span(text: String, lo: Int, hi: Int) -> Tuple[Int, Int]:
    var bs = text.as_bytes()
    var s = lo
    var e = hi
    while s < e and _is_ws_byte(bs[s]):
        s += 1
    while e > s and _is_ws_byte(bs[e - 1]):
        e -= 1
    return (s, e)


def _unescape_string_literal(raw: String) -> String:
    var bs = raw.as_bytes()
    var n = len(bs)
    if n == 0:
        return String("")
    var out = String("")
    var i = 0
    while i < n:
        if bs[i] == UInt8(ord("\\")) and i + 1 < n:
            var nx = bs[i + 1]
            if nx == UInt8(ord("n")):
                out += "\n"
            elif nx == UInt8(ord("t")):
                out += "\t"
            elif nx == UInt8(ord("r")):
                out += "\r"
            else:
                out += String(raw[byte = i + 1 : i + 2])
            i += 2
            continue
        out += String(raw[byte = i : i + 1])
        i += 1
    return out^


def _strip_quotes(raw: String) -> String:
    var bs = raw.as_bytes()
    var n = len(bs)
    if n >= 6:
        if (
            (bs[0] == UInt8(ord('"')) and bs[1] == UInt8(ord('"')) and bs[2] == UInt8(ord('"')))
            or (bs[0] == UInt8(ord("'")) and bs[1] == UInt8(ord("'")) and bs[2] == UInt8(ord("'")))
        ):
            return String(raw[byte=3 : n - 3])
    if n >= 2:
        var q = bs[0]
        if (q == UInt8(ord('"')) or q == UInt8(ord("'"))) and bs[n - 1] == q:
            return String(raw[byte=1 : n - 1])
    return raw


def _parse_single_string_literal(text: String, lo: Int, hi: Int) -> Tuple[Bool, String]:
    """Parse one or more implicitly concatenated adjacent string literals."""
    var bs = text.as_bytes()
    var trimmed = _trim_span(text, lo, hi)
    var s = trimmed[0]
    var e = trimmed[1]
    if s >= e:
        return (False, String(""))
    var out = String("")
    var count = 0
    var p = _skip_ws_and_comments(bs, s)
    while p < e:
        var q = bs[p]
        if q != UInt8(ord('"')) and q != UInt8(ord("'")):
            return (False, String(""))
        var triple = p + 2 < e and bs[p + 1] == q and bs[p + 2] == q
        var body_s = p + 3 if triple else p + 1
        var i = body_s
        var closed = False
        while i < e:
            if bs[i] == UInt8(ord("\\")) and i + 1 < e:
                i += 2
                continue
            if triple:
                if i + 2 < e and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                    out += _unescape_string_literal(String(text[byte=body_s:i]))
                    p = i + 3
                    closed = True
                    break
            elif bs[i] == q:
                out += _unescape_string_literal(String(text[byte=body_s:i]))
                p = i + 1
                closed = True
                break
            i += 1
        if not closed:
            return (False, String(""))
        count += 1
        p = _skip_ws_and_comments(bs, p)
    if count == 0:
        return (False, String(""))
    return (True, out^)


def _parse_decorator_call_args(
    raw: String, tail_offset: Int
) -> Tuple[Bool, List[_ParsedDecArg]]:
    """Parse `(arg1, kw=arg2, ...)` after `@name`. Returns `(has_parens, args)`."""
    var bs = raw.as_bytes()
    var n = len(bs)
    var p = _skip_ws_and_comments(bs, tail_offset)
    var args = List[_ParsedDecArg]()
    if p >= n or bs[p] != UInt8(ord("(")):
        return (False, args^)
    var close_p = -1
    var depth = 0
    var i = p
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q = c
            var triple = i + 2 < n and bs[i + 1] == q and bs[i + 2] == q
            i += 3 if triple else 1
            while i < n:
                if bs[i] == UInt8(ord("\\")) and i + 1 < n:
                    i += 2
                    continue
                if triple:
                    if i + 2 < n and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                        i += 3
                        break
                elif bs[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == UInt8(ord("(")):
            depth += 1
        elif c == UInt8(ord(")")):
            depth -= 1
            if depth == 0:
                close_p = i
                break
        i += 1
    if close_p < 0:
        close_p = n

    var seg_start = p + 1
    depth = 0
    var cur = p + 1
    while cur <= close_p:
        var at_split = cur == close_p
        if not at_split:
            var c = bs[cur]
            if c == UInt8(ord("#")):
                while cur < close_p and bs[cur] != UInt8(ord("\n")):
                    cur += 1
                continue
            if c == UInt8(ord('"')) or c == UInt8(ord("'")):
                var q = c
                var triple = cur + 2 < close_p and bs[cur + 1] == q and bs[cur + 2] == q
                cur += 3 if triple else 1
                while cur < close_p:
                    if bs[cur] == UInt8(ord("\\")) and cur + 1 < close_p:
                        cur += 2
                        continue
                    if triple:
                        if cur + 2 < close_p and bs[cur] == q and bs[cur + 1] == q and bs[cur + 2] == q:
                            cur += 3
                            break
                    elif bs[cur] == q:
                        cur += 1
                        break
                    cur += 1
                continue
            if c == UInt8(ord("(")) or c == UInt8(ord("[")) or c == UInt8(ord("{")):
                depth += 1
                cur += 1
                continue
            if (c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}"))) and depth > 0:
                depth -= 1
                cur += 1
                continue
            if c == UInt8(ord(",")) and depth == 0:
                at_split = True
        if at_split:
            var ts = _skip_ws_and_comments(bs, seg_start)
            var te = cur
            while te > ts and _is_ws_byte(bs[te - 1]):
                te -= 1
            if ts < te:
                var parsed_arg = _ParsedDecArg()
                var val_s = ts
                var val_e = te
                # Check keyword arg `ident = expr`
                if _is_ident_start_byte(bs[ts]):
                    var ks = ts
                    var ke = ks
                    while ke < te and _is_ident_cont_byte(bs[ke]):
                        ke += 1
                    var eq_p = _skip_ws_and_comments(bs, ke)
                    if eq_p < te and bs[eq_p] == UInt8(ord("=")) and (
                        eq_p + 1 >= te or bs[eq_p + 1] != UInt8(ord("="))
                    ):
                        parsed_arg.is_keyword = True
                        parsed_arg.kw_name = String(raw[byte=ks:ke])
                        val_s = _skip_ws_and_comments(bs, eq_p + 1)
                parsed_arg.val_rel_start = val_s
                parsed_arg.val_rel_end = val_e
                var vstr = String(raw[byte=val_s:val_e])
                parsed_arg.raw_value = vstr
                var sp = _parse_single_string_literal(raw, val_s, val_e)
                if sp[0]:
                    parsed_arg.is_string = True
                    parsed_arg.string_value = sp[1].copy()
                else:
                    if vstr == "True":
                        parsed_arg.is_bool_true = True
                    # Check bare or backtick-escaped identifier (no dots/parens/quotes)
                    if (
                        val_s + 2 < val_e
                        and bs[val_s] == UInt8(ord("`"))
                        and bs[val_e - 1] == UInt8(ord("`"))
                        and _is_ident_start_byte(bs[val_s + 1])
                    ):
                        var ie = val_s + 1
                        while ie < val_e - 1 and _is_ident_cont_byte(bs[ie]):
                            ie += 1
                        if ie == val_e - 1:
                            parsed_arg.is_ident = True
                            parsed_arg.ident_value = String(
                                raw[byte = val_s + 1 : val_e - 1]
                            )
                    elif val_s < val_e and _is_ident_start_byte(bs[val_s]):
                        var ie = val_s
                        while ie < val_e and _is_ident_cont_byte(bs[ie]):
                            ie += 1
                        if ie == val_e:
                            parsed_arg.is_ident = True
                            parsed_arg.ident_value = vstr
                args.append(parsed_arg^)
            seg_start = cur + 1
        cur += 1
    return (True, args^)


def _is_valid_since_version(ver: String) -> Bool:
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:448
    var bs = ver.as_bytes()
    if len(bs) == 0 or not _is_digit_byte(bs[0]):
        return False
    for i in range(len(bs)):
        if not (_is_alnum_byte(bs[i]) or bs[i] == UInt8(ord("."))):
            return False
    return True


def _find_header_and_offset(
    arena: GreenArena, decl_handle: GreenHandle, item_anchor: UInt32
) -> Tuple[Optional[GreenHandle], UInt32, UInt32]:
    """Return `(header_handle, header_abs_offset, decl_keyword_abs_offset)`."""
    if not decl_handle.is_node():
        return (None, item_anchor, item_anchor)
    var n = arena.node_child_count(decl_handle)
    var off = item_anchor
    for i in range(n):
        var ch = arena.node_child_at(decl_handle, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.HEADER:
            var kw_off = off
            if ch.is_node():
                var hc = arena.node_child_count(ch)
                for j in range(hc):
                    var hch = arena.node_child_at(ch, j)
                    var hck = arena.child_kind(hch)
                    if hck != SyntaxKind.DECORATOR and hck != SyntaxKind.TRIVIA_GROUP and not hck.is_trivia():
                        break
                    kw_off += arena.child_text_len(hch)
            return (Optional(ch), off, kw_off)
        off += arena.child_text_len(ch)
    return (None, item_anchor, item_anchor)


def _split_decorator_name_and_at_offset(raw: String, ch_abs_off: UInt32) -> Tuple[String, Int, UInt32]:
    var bs = raw.as_bytes()
    var start = 0
    while start < len(bs) and (
        bs[start] == UInt8(ord(" "))
        or bs[start] == UInt8(ord("\t"))
        or bs[start] == UInt8(ord("\n"))
        or bs[start] == UInt8(ord("\r"))
    ):
        start += 1
    var at_off = ch_abs_off + UInt32(start)
    if start < len(bs) and bs[start] == UInt8(ord("@")):
        start += 1
    while start < len(bs) and (bs[start] == UInt8(ord(" ")) or bs[start] == UInt8(ord("\t"))):
        start += 1
    var end = start
    while end < len(bs) and _is_ident_cont_byte(bs[end]):
        end += 1
    return (String(raw[byte=start:end]), end, at_off)


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:66 (hasStableDecorator)
def parse_decorators_from_header(
    arena: GreenArena,
    decl_handle: GreenHandle,
    decl_name: String = "",
    item_anchor: UInt32 = UInt32(0),
) -> DecoratorInfo:
    """Extract stability, deprecation, unavailable, doc_hidden, implicit, and struct decorators."""
    var info = DecoratorInfo()
    if not decl_handle.is_node():
        return info^
    var found = _find_header_and_offset(arena, decl_handle, item_anchor)
    if not found[0]:
        return info^
    var hdr = found[0].value()
    var off = found[1]
    var hn = arena.node_child_count(hdr)
    for i in range(hn):
        var ch = arena.node_child_at(hdr, i)
        var ch_len = arena.child_text_len(ch)
        if arena.child_kind(ch) != SyntaxKind.DECORATOR:
            off += ch_len
            continue
        var raw = _node_text(arena, ch)
        var parsed_hdr = _split_decorator_name_and_at_offset(raw, off)
        var dname = parsed_hdr[0]
        var tail_off = parsed_hdr[1]
        var at_off = parsed_hdr[2]
        var call_parsed = _parse_decorator_call_args(raw, tail_off)
        var has_parens = call_parsed[0]
        ref args = call_parsed[1]

        if dname == "deprecated":
            info.is_deprecated = True
            info.deprecated_offset = at_off
            info.deprecated_len = ch_len
            if not has_parens or len(args) != 1:
                info.is_invalid_deprecated = True
            else:
                ref a = args[0]
                if (not a.is_keyword or a.kw_name == "reason") and a.is_string:
                    info.deprecation_message = a.string_value.copy()
                elif a.is_keyword and a.kw_name == "use" and a.is_ident:
                    info.deprecation_replacement = a.ident_value.copy()
                    if decl_name.byte_length() > 0:
                        info.deprecation_message = String(
                            t"'{decl_name}' is deprecated, use '{a.ident_value}' instead"
                        )
                else:
                    info.is_invalid_deprecated = True
        elif dname == "unavailable":
            info.is_unavailable = True
            info.unavailable_offset = at_off
            info.unavailable_len = ch_len
            if not has_parens or len(args) != 1:
                info.is_invalid_unavailable = True
            else:
                ref a = args[0]
                if (not a.is_keyword or a.kw_name == "reason") and a.is_string:
                    info.unavailable_reason = a.string_value.copy()
                elif a.is_keyword and a.kw_name == "use" and a.is_ident:
                    info.unavailable_replacement = a.ident_value.copy()
                    if decl_name.byte_length() > 0:
                        info.unavailable_reason = String(
                            t"'{decl_name}' is unavailable, use '{a.ident_value}' instead"
                        )
                else:
                    info.is_invalid_unavailable = True
        elif dname == "stable":
            info.is_stable = True
            info.stable_offset = at_off
            info.stable_len = ch_len
            if has_parens:
                if len(args) != 1:
                    info.is_invalid_stable = True
                else:
                    ref a = args[0]
                    if not a.is_keyword:
                        info.is_invalid_stable = True
                    elif a.kw_name == "recursive":
                        if a.is_bool_true:
                            info.stable_recursive = True
                        else:
                            info.is_invalid_stable = True
                    elif a.kw_name == "since":
                        if a.is_string and _is_valid_since_version(a.string_value):
                            info.stable_since = a.string_value.copy()
                        else:
                            info.is_invalid_stable = True
                    else:
                        info.is_invalid_stable = True
        elif dname == "doc_hidden":
            info.has_doc_hidden = True
        elif dname == "implicit":
            info.is_implicit = True
        elif dname == "fieldwise_init":
            info.is_fieldwise_init = True
        elif dname == "register_passable":
            var tail = String(raw[byte = tail_off : raw.byte_length()])
            if "trivial" in tail:
                info.is_register_passable_trivial = True
            info.is_register_passable = True
        elif dname == "always_inline":
            info.is_always_inline = True
        elif dname == "staticmethod":
            info.is_staticmethod = True
        elif dname == "parameter":
            info.is_parameter = True
        elif dname == "export":
            info.is_export = True
        elif dname == "__unsafe_nested_origins_read_only":
            info.is_nested_origins_read_only = True
        elif dname == "__unsafe_nested_origins_read_none":
            info.is_nested_origins_read_none = True
            info.is_nested_origins_read_only = True
        off += ch_len
    return info^


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:250-540
def _validate_one_decl_decorator(
    arena: GreenArena,
    ch: GreenHandle,
    off: UInt32,
    decl_name: String,
    decl_kind_str: String,
    is_member_of_type: Bool,
    enclosing_type_members: Set[String],
    line_index: FileLineIndex,
    config: LintConfig,
    mut seen_deprecated: Bool,
    mut seen_unavailable: Bool,
    mut seen_stable: Bool,
    mut info: DecoratorInfo,
    mut body: TypedBody,
):
    var ch_len = arena.child_text_len(ch)
    var emit_syntax = config.enable_lints and config.check_decorator_syntax
    var raw = _node_text(arena, ch)
    var parsed_hdr = _split_decorator_name_and_at_offset(raw, off)
    var dname = parsed_hdr[0]
    var tail_off = parsed_hdr[1]
    var at_off = parsed_hdr[2]
    var at_end = at_off + UInt32(1) + UInt32(dname.byte_length())
    var call_parsed = _parse_decorator_call_args(raw, tail_off)
    var has_parens = call_parsed[0]
    ref args = call_parsed[1]

    if dname == "deprecated" or dname == "unavailable":
        var is_unavail = dname == "unavailable"
        if is_unavail:
            if seen_deprecated and emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@unavailable and @deprecated cannot be used together"),
                    at_off,
                    at_end,
                    line_index,
                )
            if seen_stable and emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@unavailable and @stable cannot be used together"),
                    at_off,
                    at_end,
                    line_index,
                )
            seen_unavailable = True
            info.is_unavailable = True
            info.unavailable_offset = at_off
            info.unavailable_len = ch_len
        else:
            if seen_unavailable and emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@unavailable and @deprecated cannot be used together"),
                    at_off,
                    at_end,
                    line_index,
                )
            if seen_stable and emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@deprecated and @stable cannot be used together"),
                    at_off,
                    at_end,
                    line_index,
                )
            seen_deprecated = True
            info.is_deprecated = True
            info.deprecated_offset = at_off
            info.deprecated_len = ch_len

        if is_unavail and decl_kind_str != "fn":
            info.is_invalid_unavailable = True
            if emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@unavailable can only be applied to functions and methods"),
                    at_off,
                    at_end,
                    line_index,
                )
            return

        if not has_parens:
            if is_unavail:
                info.is_invalid_unavailable = True
            else:
                info.is_invalid_deprecated = True
            if emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(t"@{dname} requires a reason message"),
                    at_off,
                    at_end,
                    line_index,
                )
        elif len(args) != 1:
            if is_unavail:
                info.is_invalid_unavailable = True
            else:
                info.is_invalid_deprecated = True
            if emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"@{dname} accepts either a reason message or a replacement symbol (with 'use')"
                    ),
                    at_off,
                    at_end,
                    line_index,
                )
        else:
            ref a = args[0]
            var a_abs_s = off + UInt32(a.val_rel_start)
            var a_abs_e = off + UInt32(a.val_rel_end)
            if not a.is_keyword or a.kw_name == "reason":
                if not a.is_string:
                    if is_unavail:
                        info.is_invalid_unavailable = True
                    else:
                        info.is_invalid_deprecated = True
                    if emit_syntax:
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String("'reason' argument must be a string literal"),
                            a_abs_s,
                            a_abs_e,
                            line_index,
                        )
                elif is_unavail:
                    info.unavailable_reason = a.string_value.copy()
                else:
                    info.deprecation_message = a.string_value.copy()
            elif a.kw_name == "use":
                if not a.is_ident:
                    if is_unavail:
                        info.is_invalid_unavailable = True
                    else:
                        info.is_invalid_deprecated = True
                    if emit_syntax:
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String("'use' must reference a symbol"),
                            a_abs_s,
                            a_abs_e,
                            line_index,
                        )
                else:
                    var target_sym = a.ident_value.copy()
                    if is_member_of_type and target_sym not in enclosing_type_members:
                        if is_unavail:
                            info.is_invalid_unavailable = True
                        else:
                            info.is_invalid_deprecated = True
                        if emit_syntax:
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String(t"cannot reference unknown value '{target_sym}'"),
                                a_abs_s,
                                a_abs_e,
                                line_index,
                            )
                    elif is_unavail:
                        info.unavailable_replacement = target_sym.copy()
                        info.unavailable_reason = String(
                            t"'{decl_name}' is unavailable, use '{target_sym}' instead"
                        )
                    else:
                        info.deprecation_replacement = target_sym.copy()
                        info.deprecation_message = String(
                            t"'{decl_name}' is deprecated, use '{target_sym}' instead"
                        )
            else:
                if is_unavail:
                    info.is_invalid_unavailable = True
                else:
                    info.is_invalid_deprecated = True
                if emit_syntax:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String(
                            t"{dname} must specify either a message or a symbol (with the 'use' argument)"
                        ),
                        at_off,
                        at_end,
                        line_index,
                    )
    elif dname == "stable":
        if seen_deprecated and emit_syntax:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@deprecated and @stable cannot be used together"),
                at_off,
                at_end,
                line_index,
            )
        if seen_unavailable and emit_syntax:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@unavailable and @stable cannot be used together"),
                at_off,
                at_end,
                line_index,
            )
        seen_stable = True
        info.is_stable = True
        info.stable_offset = at_off
        info.stable_len = ch_len
        if has_parens:
            if len(args) != 1:
                info.is_invalid_stable = True
                if emit_syntax:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String("@stable accepts only one argument, either 'since' or 'recursive'"),
                        at_off,
                        at_end,
                        line_index,
                    )
            else:
                ref a = args[0]
                var a_abs_s = off + UInt32(a.val_rel_start)
                var a_abs_e = off + UInt32(a.val_rel_end)
                if not a.is_keyword:
                    info.is_invalid_stable = True
                    if emit_syntax:
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String("@stable requires a keyword argument ('since' or 'recursive'), not a positional argument"),
                            a_abs_s,
                            a_abs_e,
                            line_index,
                        )
                elif a.kw_name == "recursive":
                    if not a.is_bool_true:
                        info.is_invalid_stable = True
                        if emit_syntax:
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String("'recursive' argument to @stable must be True"),
                                a_abs_s,
                                a_abs_e,
                                line_index,
                            )
                    else:
                        info.stable_recursive = True
                        if decl_kind_str != "import" and emit_syntax:
                            info.is_invalid_stable = True
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String("@stable(recursive=True) is only valid on import statements"),
                                at_off,
                                at_end,
                                line_index,
                            )
                elif a.kw_name == "since":
                    if not a.is_string:
                        info.is_invalid_stable = True
                        if emit_syntax:
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String("'since' argument must be a string literal"),
                                a_abs_s,
                                a_abs_e,
                                line_index,
                            )
                    elif not _is_valid_since_version(a.string_value):
                        info.is_invalid_stable = True
                        if emit_syntax:
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String(
                                    '\'since\' argument must be a valid version string (e.g. "1.0", "1.2.3", "2.0rc1")'
                                ),
                                a_abs_s,
                                a_abs_e,
                                line_index,
                            )
                    else:
                        info.stable_since = a.string_value.copy()
                else:
                    info.is_invalid_stable = True
                    if emit_syntax:
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String("@stable only accepts keyword arguments 'since' or 'recursive'"),
                            a_abs_s,
                            a_abs_e,
                            line_index,
                        )
    elif dname == "doc_hidden":
        info.has_doc_hidden = True
    elif dname == "implicit":
        info.is_implicit = True
    elif dname == "fieldwise_init":
        info.is_fieldwise_init = True
    elif dname == "register_passable":
        var tail = String(raw[byte = tail_off : raw.byte_length()])
        if "trivial" in tail:
            info.is_register_passable_trivial = True
        info.is_register_passable = True
    elif dname == "always_inline":
        info.is_always_inline = True
    elif dname == "staticmethod":
        info.is_staticmethod = True
    elif dname == "parameter":
        info.is_parameter = True
    elif dname == "export":
        info.is_export = True
    elif dname == "__unsafe_nested_origins_read_only":
        info.is_nested_origins_read_only = True
    elif dname == "__unsafe_nested_origins_read_none":
        info.is_nested_origins_read_none = True
        info.is_nested_origins_read_only = True


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:250-540
def validate_decl_decorators(
    arena: GreenArena,
    decl_handle: GreenHandle,
    item_anchor: UInt32,
    decl_name: String,
    decl_kind_str: String,
    is_member_of_type: Bool,
    enclosing_type_members: Set[String],
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
) -> DecoratorInfo:
    """Parse and validate `@deprecated`, `@unavailable`, `@stable`, and `@doc_hidden` on a declaration header."""
    var info = DecoratorInfo()
    var found = _find_header_and_offset(arena, decl_handle, item_anchor)
    info.decl_offset = found[2]
    info.decl_len = arena.child_text_len(decl_handle)
    if not found[0]:
        return info^
    var hdr = found[0].value()
    var off = found[1]
    var seen_deprecated = False
    var seen_unavailable = False
    var seen_stable = False
    var hn = arena.node_child_count(hdr)
    for i in range(hn):
        var ch = arena.node_child_at(hdr, i)
        var ch_len = arena.child_text_len(ch)
        if arena.child_kind(ch) == SyntaxKind.DECORATOR:
            _validate_one_decl_decorator(
                arena,
                ch,
                off,
                decl_name,
                decl_kind_str,
                is_member_of_type,
                enclosing_type_members,
                line_index,
                config,
                seen_deprecated,
                seen_unavailable,
                seen_stable,
                info,
                body,
            )
        off += ch_len
    return info^


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:250-540
def validate_decorator_nodes(
    arena: GreenArena,
    dec_nodes: List[Tuple[GreenHandle, UInt32]],
    decl_offset: UInt32,
    decl_len: UInt32,
    decl_name: String,
    decl_kind_str: String,
    is_member_of_type: Bool,
    enclosing_type_members: Set[String],
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
) -> DecoratorInfo:
    """Parse and validate sibling `SyntaxKind.DECORATOR` nodes preceding `comptime`/`alias`."""
    var info = DecoratorInfo()
    info.decl_offset = decl_offset
    info.decl_len = decl_len
    var seen_deprecated = False
    var seen_unavailable = False
    var seen_stable = False
    for i in range(len(dec_nodes)):
        _validate_one_decl_decorator(
            arena,
            dec_nodes[i][0],
            dec_nodes[i][1],
            decl_name,
            decl_kind_str,
            is_member_of_type,
            enclosing_type_members,
            line_index,
            config,
            seen_deprecated,
            seen_unavailable,
            seen_stable,
            info,
            body,
        )
    return info^


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:5118-5207
def _validate_one_import_decorator(
    arena: GreenArena,
    ch: GreenHandle,
    off: UInt32,
    is_wildcard: Bool,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    stmt_kw_off: UInt32 = UInt32(0),
    stmt_kw_len: UInt32 = UInt32(0),
    has_rename: Bool = False,
) -> Bool:
    var emit_syntax = config.enable_lints and config.check_decorator_syntax
    var raw = _node_text(arena, ch)
    var parsed_hdr = _split_decorator_name_and_at_offset(raw, off)
    var dname = parsed_hdr[0]
    var tail_off = parsed_hdr[1]
    var at_off = parsed_hdr[2]
    var at_end = at_off + UInt32(1) + UInt32(dname.byte_length())
    var call_parsed = _parse_decorator_call_args(raw, tail_off)
    var has_parens = call_parsed[0]
    ref args = call_parsed[1]
    if dname == "stable":
        if not has_parens or len(args) != 1:
            if emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@stable on import requires 'recursive=True' argument"),
                    at_off,
                    at_end,
                    line_index,
                )
            return False
        ref a = args[0]
        var a_abs_s = off + UInt32(a.val_rel_start)
        var a_abs_e = off + UInt32(a.val_rel_end)
        if not a.is_keyword or a.kw_name != "recursive":
            if emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@stable on import requires 'recursive=True' argument"),
                    at_off,
                    at_end,
                    line_index,
                )
            return False
        if not a.is_bool_true:
            if emit_syntax:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'recursive' argument to @stable must be True"),
                    a_abs_s,
                    a_abs_e,
                    line_index,
                )
            return False
        if is_wildcard:
            if emit_syntax:
                var e_s = stmt_kw_off if stmt_kw_len > UInt32(0) else at_off
                var e_e = (stmt_kw_off + stmt_kw_len) if stmt_kw_len > UInt32(0) else at_end
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@stable(recursive=True) is not supported on wildcard imports"),
                    e_s,
                    e_e,
                    line_index,
                )
            return False
        return True
    if dname == "__doc_inline":
        if emit_syntax:
            var e_s = stmt_kw_off if stmt_kw_len > UInt32(0) else at_off
            var e_e = (stmt_kw_off + stmt_kw_len) if stmt_kw_len > UInt32(0) else at_end
            if has_parens or len(args) > 0:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@__doc_inline does not accept arguments"),
                    at_off,
                    at_end,
                    line_index,
                )
            elif is_wildcard:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@__doc_inline is not supported on wildcard imports"),
                    e_s,
                    e_e,
                    line_index,
                )
            elif has_rename:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@__doc_inline is not supported on renamed imports ('import ... as ...')"),
                    e_s,
                    e_e,
                    line_index,
                )
        return False
    if dname.byte_length() > 0:
        if emit_syntax:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("'from' statement supports only the @stable and @__doc_inline decorators; remove the decorator"),
                at_off,
                at_end,
                line_index,
            )
    return False


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:5118-5207
def validate_import_decorators(
    arena: GreenArena,
    hdr_handle: GreenHandle,
    hdr_abs_off: UInt32,
    is_wildcard: Bool,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    stmt_kw_off: UInt32 = UInt32(0),
    stmt_kw_len: UInt32 = UInt32(0),
    has_rename: Bool = False,
) -> Bool:
    """Validate decorators on a `from ... import ...` header. Returns True if `@stable(recursive=True)` is valid."""
    if not hdr_handle.is_node():
        return False
    var off = hdr_abs_off
    var has_recursive_stable = False
    var hn = arena.node_child_count(hdr_handle)
    for i in range(hn):
        var ch = arena.node_child_at(hdr_handle, i)
        var ch_len = arena.child_text_len(ch)
        if arena.child_kind(ch) == SyntaxKind.DECORATOR:
            if _validate_one_import_decorator(
                arena,
                ch,
                off,
                is_wildcard,
                line_index,
                config,
                body,
                stmt_kw_off,
                stmt_kw_len,
                has_rename,
            ):
                has_recursive_stable = True
        off += ch_len
    return has_recursive_stable


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:5118-5207
def validate_import_decorator_nodes(
    arena: GreenArena,
    dec_nodes: List[Tuple[GreenHandle, UInt32]],
    is_wildcard: Bool,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    stmt_kw_off: UInt32 = UInt32(0),
    stmt_kw_len: UInt32 = UInt32(0),
    has_rename: Bool = False,
) -> Bool:
    """Validate sibling `SyntaxKind.DECORATOR` nodes preceding an `IMPORT_STMT`."""
    var has_recursive_stable = False
    for i in range(len(dec_nodes)):
        if _validate_one_import_decorator(
            arena,
            dec_nodes[i][0],
            dec_nodes[i][1],
            is_wildcard,
            line_index,
            config,
            body,
            stmt_kw_off,
            stmt_kw_len,
            has_rename,
        ):
            has_recursive_stable = True
    return has_recursive_stable


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:66 (hasStableDecorator)
def parse_decorator_nodes(
    arena: GreenArena,
    dec_nodes: List[Tuple[GreenHandle, UInt32]],
    decl_name: String = "",
) -> DecoratorInfo:
    """Parse sibling `SyntaxKind.DECORATOR` nodes preceding `comptime`/`alias`/`import`."""
    var info = DecoratorInfo()
    for i in range(len(dec_nodes)):
        var ch = dec_nodes[i][0]
        var off = dec_nodes[i][1]
        var ch_len = arena.child_text_len(ch)
        var raw = _node_text(arena, ch)
        var parsed_hdr = _split_decorator_name_and_at_offset(raw, off)
        var dname = parsed_hdr[0]
        var tail_off = parsed_hdr[1]
        var at_off = parsed_hdr[2]
        var call_parsed = _parse_decorator_call_args(raw, tail_off)
        var has_parens = call_parsed[0]
        ref args = call_parsed[1]
        if dname == "deprecated":
            info.is_deprecated = True
            info.deprecated_offset = at_off
            info.deprecated_len = ch_len
            if not has_parens or len(args) != 1:
                info.is_invalid_deprecated = True
            else:
                ref a = args[0]
                if (not a.is_keyword or a.kw_name == "reason") and a.is_string:
                    info.deprecation_message = a.string_value.copy()
                elif a.is_keyword and a.kw_name == "use" and a.is_ident:
                    info.deprecation_replacement = a.ident_value.copy()
                    if decl_name.byte_length() > 0:
                        info.deprecation_message = String(
                            t"'{decl_name}' is deprecated, use '{a.ident_value}' instead"
                        )
                else:
                    info.is_invalid_deprecated = True
        elif dname == "unavailable":
            info.is_unavailable = True
            info.unavailable_offset = at_off
            info.unavailable_len = ch_len
            if not has_parens or len(args) != 1:
                info.is_invalid_unavailable = True
            else:
                ref a = args[0]
                if (not a.is_keyword or a.kw_name == "reason") and a.is_string:
                    info.unavailable_reason = a.string_value.copy()
                elif a.is_keyword and a.kw_name == "use" and a.is_ident:
                    info.unavailable_replacement = a.ident_value.copy()
                    if decl_name.byte_length() > 0:
                        info.unavailable_reason = String(
                            t"'{decl_name}' is unavailable, use '{a.ident_value}' instead"
                        )
                else:
                    info.is_invalid_unavailable = True
        elif dname == "stable":
            info.is_stable = True
            info.stable_offset = at_off
            info.stable_len = ch_len
            if has_parens:
                if len(args) != 1:
                    info.is_invalid_stable = True
                else:
                    ref a = args[0]
                    if not a.is_keyword:
                        info.is_invalid_stable = True
                    elif a.kw_name == "recursive":
                        if a.is_bool_true:
                            info.stable_recursive = True
                        else:
                            info.is_invalid_stable = True
                    elif a.kw_name == "since":
                        if a.is_string and _is_valid_since_version(a.string_value):
                            info.stable_since = a.string_value.copy()
                        else:
                            info.is_invalid_stable = True
                    else:
                        info.is_invalid_stable = True
        elif dname == "doc_hidden":
            info.has_doc_hidden = True
    return info^


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:888,1026-1035,5737-5743
def is_allowed_local_var_decorator(arena: GreenArena, dec_node: GreenHandle) -> Bool:
    """Return True for compiler-supported local `var` decorators (`@__address_space`)."""
    var raw = _node_text(arena, dec_node)
    var parsed = _split_decorator_name_and_at_offset(raw, UInt32(0))
    return parsed[0] == "__address_space"


def emit_local_var_decorator_error(
    dec_offset: UInt32,
    dec_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.check_decorator_syntax:
        return
    _ = body.emit_error(
        String("E_DECORATOR"),
        String("'var' statement in function body does not support decorators; remove the decorator"),
        dec_offset,
        dec_end,
        line_index,
    )


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2697-2705
def validate_unavailable_body(
    dec: DecoratorInfo,
    decl_name: String,
    body_stmt_start: UInt32,
    body_stmt_end: UInt32,
    is_ellipsis_only: Bool,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.check_decorator_syntax:
        return
    if not dec.is_unavailable or dec.is_invalid_unavailable:
        return
    if is_ellipsis_only:
        return
    var notes = List[DiagNote]()
    if dec.decl_len > 0 or dec.decl_offset > 0:
        var dpos = line_index.line_col(dec.decl_offset)
        notes.append(
            DiagNote(
                String(t"in '{decl_name}', declared here"),
                TextSpan(
                    body.file_path,
                    dec.decl_offset,
                    dec.decl_offset + dec.decl_len,
                    dpos[0],
                    dpos[1],
                ),
            )
        )
    _ = body.emit_error(
        String("E_UNAVAILABLE_BODY"),
        String("unexpected function body in @unavailable function declaration, use '...'"),
        body_stmt_start,
        body_stmt_end,
        line_index,
        notes,
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:29 (isPackageOptedIntoStabilityMarkers)
def is_package_opted_into_stability_markers(package_name: StringSpan[_]) -> Bool:
    return package_name == "std" or package_name == "test_std_mock"


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:76 (findOptedInPackage)
def find_opted_in_package(package_or_path: String) -> String:
    """Resolve the nearest opted-in ancestor package name (`std` or `test_std_mock`)."""
    if package_or_path == "std":
        return String("std")
    if package_or_path == "test_std_mock":
        return String("test_std_mock")
    var bs = package_or_path.as_bytes()
    var end = len(bs)
    if end == 0:
        return String("")
    # Skip filename when given a file path.
    var has_slash = False
    for i in range(end):
        if bs[i] == UInt8(ord("/")):
            has_slash = True
            break
    if not has_slash:
        return String("")
    while end > 0 and bs[end - 1] != UInt8(ord("/")):
        end -= 1
    while end > 0:
        while end > 0 and bs[end - 1] == UInt8(ord("/")):
            end -= 1
        var seg_end = end
        while end > 0 and bs[end - 1] != UInt8(ord("/")):
            end -= 1
        var seg = StringSpan(unsafe_from_utf8=bs[end:seg_end])
        if seg == "std":
            return String("std")
        if seg == "test_std_mock":
            return String("test_std_mock")
    return String("")


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:58 (getIgnoreDeprecatedName)
def canonical_ignore_deprecated_name(owner_name: String, decl_name: String) -> String:
    if owner_name.byte_length() > 0:
        return String(t"{owner_name}.{decl_name}")
    return decl_name


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:395-414
def is_stable_magic_function(spelling: String) -> Bool:
    return (
        spelling == "origin_of"
        or spelling == "type_of"
        or spelling == "conforms_to"
        or spelling == "__functions_in_module"
        or spelling == "__is_run_in_comptime_interpreter"
    )


def _make_decl_note(
    dec: DecoratorInfo,
    note_msg: String,
    fallback_file_path: String,
    line_index: FileLineIndex,
) -> List[DiagNote]:
    var notes = List[DiagNote]()
    var nfile = dec.decl_file_path if dec.decl_file_path.byte_length() > 0 else fallback_file_path
    if dec.decl_line > UInt32(0):
        notes.append(
            DiagNote(
                note_msg,
                TextSpan(
                    nfile,
                    dec.decl_offset,
                    dec.decl_offset + dec.decl_len,
                    dec.decl_line,
                    dec.decl_col if dec.decl_col > UInt32(0) else UInt32(1),
                ),
            )
        )
    elif dec.decl_len > UInt32(0) and nfile == fallback_file_path:
        var dpos = line_index.line_col(dec.decl_offset)
        notes.append(
            DiagNote(
                note_msg,
                TextSpan(
                    nfile,
                    dec.decl_offset,
                    dec.decl_offset + dec.decl_len,
                    dpos[0],
                    dpos[1],
                ),
            )
        )
    return notes^


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:102 (checkStabilityAndWarn)
def check_stability_and_warn(
    dec: DecoratorInfo,
    decl_name: String,
    use_start: UInt32,
    use_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Emit a warning for cross-package use of an unstable API when `--warn-on-unstable-apis` is set."""
    if not config.enable_lints or not config.wants_unstable():
        return
    if dec.is_stable:
        return
    var decl_pkg = find_opted_in_package(dec.package_name)
    if decl_pkg.byte_length() == 0:
        if dec.is_stability_tracked and dec.decl_file_path.byte_length() > 0:
            decl_pkg = find_opted_in_package(dec.decl_file_path)
    if decl_pkg.byte_length() == 0:
        return
    var use_pkg = find_opted_in_package(config.package_name)
    if use_pkg.byte_length() == 0:
        use_pkg = find_opted_in_package(body.file_path)
    if use_pkg.byte_length() > 0 and decl_pkg == use_pkg:
        return
    var notes = _make_decl_note(
        dec, String(t"'{decl_name}' declared here"), body.file_path, line_index
    )
    _ = body.emit_warning(
        String("W_UNSTABLE_API"),
        String(t"use of unstable API '{decl_name}'"),
        use_start,
        use_end,
        line_index,
        notes,
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:132 (checkDeprecationAndWarn)
def check_deprecation_and_warn(
    dec: DecoratorInfo,
    decl_name: String,
    use_start: UInt32,
    use_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    is_call_syntax: Bool = False,
    is_conformance_witness: Bool = False,
):
    """Emit a deprecation warning when `enable_lints` and `check_deprecated` are active."""
    if not config.enable_lints or not config.check_deprecated:
        return
    if is_conformance_witness or not dec.is_deprecated or dec.is_invalid_deprecated:
        return
    var ignore_key = canonical_ignore_deprecated_name(dec.owner_name, decl_name)
    if config.is_ignored_deprecation(ignore_key):
        return
    var msg: String
    if dec.deprecation_message.byte_length() > 0:
        msg = dec.deprecation_message
    elif dec.deprecation_replacement.byte_length() > 0:
        msg = String(
            t"'{decl_name}' is deprecated, use '{dec.deprecation_replacement}' instead"
        )
    else:
        msg = String(t"'{decl_name}' is deprecated")
    var notes = _make_decl_note(
        dec, String(t"'{decl_name}' declared here"), body.file_path, line_index
    )
    var fix_its = List[DiagFixIt]()
    if is_call_syntax and dec.deprecation_replacement.byte_length() > 0:
        var s_pos = line_index.line_col(use_start)
        var e_pos = line_index.line_col(use_end)
        fix_its.append(
            DiagFixIt(
                s_pos[0],
                s_pos[1],
                e_pos[0],
                e_pos[1],
                dec.deprecation_replacement.copy(),
            )
        )
    _ = body.emit_warning(
        String("W_DEPRECATED"), msg, use_start, use_end, line_index, notes, fix_its
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:170 (checkUnavailableAndError)
def check_unavailable_and_error(
    dec: DecoratorInfo,
    decl_name: String,
    use_start: UInt32,
    use_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    is_call_syntax: Bool = False,
):
    """Emit an error for `@unavailable` declarations (never suppressed by witnesses or recursive imports)."""
    if not config.enable_lints or not config.check_unavailable:
        return
    if not dec.is_unavailable or dec.is_invalid_unavailable:
        return
    var msg: String
    if dec.unavailable_reason.byte_length() > 0:
        msg = dec.unavailable_reason
    elif dec.unavailable_replacement.byte_length() > 0:
        msg = String(
            t"'{decl_name}' is unavailable, use '{dec.unavailable_replacement}' instead"
        )
    else:
        msg = String(t"'{decl_name}' is unavailable")
    var notes = _make_decl_note(
        dec, String(t"'{decl_name}' declared here"), body.file_path, line_index
    )
    var fix_its = List[DiagFixIt]()
    if is_call_syntax and dec.unavailable_replacement.byte_length() > 0:
        var s_pos = line_index.line_col(use_start)
        var e_pos = line_index.line_col(use_end)
        fix_its.append(
            DiagFixIt(
                s_pos[0],
                s_pos[1],
                e_pos[0],
                e_pos[1],
                dec.unavailable_replacement.copy(),
            )
        )
    _ = body.emit_error(
        String("E_UNAVAILABLE"),
        msg,
        use_start,
        use_end,
        line_index,
        notes,
        False,
        fix_its,
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:233 (checkDeclUsageWarnings)
def check_decl_usage_warnings(
    dec: DecoratorInfo,
    decl_name: String,
    use_start: UInt32,
    use_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    is_call_syntax: Bool = False,
    is_conformance_witness: Bool = False,
    is_recursively_stable: Bool = False,
):
    if not config.enable_lints:
        return
    check_unavailable_and_error(
        dec, decl_name, use_start, use_end, line_index, config, body, is_call_syntax
    )
    if not is_conformance_witness:
        check_deprecation_and_warn(
            dec,
            decl_name,
            use_start,
            use_end,
            line_index,
            config,
            body,
            is_call_syntax,
            False,
        )
    if not is_recursively_stable:
        check_stability_and_warn(
            dec, decl_name, use_start, use_end, line_index, config, body
        )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:395 (checkMagicFunctionAndWarn)
def check_magic_function_and_warn(
    spelling: String,
    use_start: UInt32,
    use_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.wants_unstable():
        return
    if is_stable_magic_function(spelling):
        return
    var use_pkg = find_opted_in_package(config.package_name)
    if use_pkg.byte_length() == 0:
        use_pkg = find_opted_in_package(body.file_path)
    if use_pkg.byte_length() > 0:
        return
    _ = body.emit_warning(
        String("W_UNSTABLE_API"),
        String(t"use of unstable function '{spelling}'"),
        use_start,
        use_end,
        line_index,
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:365 (checkStableMemberInUnstableParent)
def check_stable_member_in_unstable_parent(
    parent_dec: DecoratorInfo,
    parent_kind: String,
    member_dec: DecoratorInfo,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.check_api_author:
        return
    if not member_dec.is_stable or parent_dec.is_stable:
        return
    var pkg = find_opted_in_package(parent_dec.package_name)
    if pkg.byte_length() == 0:
        pkg = find_opted_in_package(config.package_name)
    if pkg.byte_length() == 0:
        return
    var emit_off = member_dec.stable_offset if member_dec.stable_len > UInt32(0) else member_dec.decl_offset
    var emit_end = emit_off + (member_dec.stable_len if member_dec.stable_len > UInt32(0) else UInt32(7))
    if parent_kind == "struct":
        _ = body.emit_warning(
            String("W_STABLE_API"),
            String("@stable member cannot be declared in an unstable struct"),
            emit_off,
            emit_end,
            line_index,
        )
    elif parent_kind == "trait":
        _ = body.emit_warning(
            String("W_STABLE_API"),
            String("@stable member cannot be declared in an unstable trait"),
            emit_off,
            emit_end,
            line_index,
        )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:337 (checkStableTraitInheritance)
def check_stable_trait_inheritance(
    trait_name: String,
    trait_dec: DecoratorInfo,
    parent_trait_name: String,
    parent_trait_dec: DecoratorInfo,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.check_api_author:
        return
    if not trait_dec.is_stable or parent_trait_dec.is_stable:
        return
    var pkg = find_opted_in_package(parent_trait_dec.package_name)
    if pkg.byte_length() == 0:
        return
    var notes = _make_decl_note(
        parent_trait_dec,
        String(t"trait '{parent_trait_name}' is not marked @stable"),
        body.file_path,
        line_index,
    )
    _ = body.emit_warning(
        String("W_STABLE_API"),
        String(
            t"stable trait '{trait_name}' cannot inherit from unstable trait '{parent_trait_name}'"
        ),
        trait_dec.decl_offset,
        trait_dec.decl_offset + trait_dec.decl_len,
        line_index,
        notes,
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:302 (checkStableFunctionReturnType)
def check_stable_function_return_type(
    func_name: String,
    func_dec: DecoratorInfo,
    return_type_name: String,
    return_type_dec: DecoratorInfo,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.check_api_author:
        return
    if not func_dec.is_stable or return_type_dec.is_stable:
        return
    var fn_pkg = find_opted_in_package(func_dec.package_name)
    var ret_pkg = find_opted_in_package(return_type_dec.package_name)
    if fn_pkg.byte_length() == 0 or ret_pkg.byte_length() == 0:
        return
    var notes = _make_decl_note(
        return_type_dec,
        String(t"type '{return_type_name}' is not marked @stable"),
        body.file_path,
        line_index,
    )
    _ = body.emit_warning(
        String("W_STABLE_API"),
        String(
            t"stable function '{func_name}' returns unstable type '{return_type_name}'"
        ),
        func_dec.decl_offset,
        func_dec.decl_offset + func_dec.decl_len,
        line_index,
        notes,
    )


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:255 (checkStableTraitMemberImplementation)
def check_stable_trait_member_implementation(
    struct_name: String,
    struct_dec: DecoratorInfo,
    trait_name: String,
    trait_dec: DecoratorInfo,
    member_name: String,
    member_kind: String,
    struct_member_dec: DecoratorInfo,
    trait_member_dec: DecoratorInfo,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    if not config.enable_lints or not config.check_api_author:
        return
    if struct_member_dec.is_synthetic:
        return
    if not struct_dec.is_stable or not trait_dec.is_stable or not trait_member_dec.is_stable:
        return
    if struct_member_dec.is_stable:
        return
    if (
        find_opted_in_package(struct_dec.package_name).byte_length() == 0
        or find_opted_in_package(trait_dec.package_name).byte_length() == 0
    ):
        return
    var notes = _make_decl_note(
        trait_member_dec,
        String(t"trait {member_kind} '{member_name}' in '{trait_name}' is marked @stable"),
        body.file_path,
        line_index,
    )
    _ = body.emit_warning(
        String("W_STABLE_API"),
        String(
            t"stable struct '{struct_name}' implements stable trait {member_kind} '{member_name}' with unstable implementation"
        ),
        struct_member_dec.decl_offset,
        struct_member_dec.decl_offset + struct_member_dec.decl_len,
        line_index,
        notes,
    )


def _is_valid_summary_first_char(b: UInt8) -> Bool:
    if b >= UInt8(ord("a")) and b <= UInt8(ord("z")):
        return False
    return True


def _is_valid_summary_last_char(b: UInt8) -> Bool:
    return (
        b == UInt8(ord("."))
        or b == UInt8(ord("!"))
        or b == UInt8(ord("?"))
        or b == UInt8(ord("`"))
    )


# upstream: Mojo/lib/MojoParser/DocString.cpp:238-243,965 (DocStringValidator::validateSummary)
def check_docstring_summary(
    raw_literal: String,
    abs_start: UInt32,
    abs_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Validate a docstring summary sentence (joining wrapped lines up to first blank line)."""
    if not config.enable_lints or not config.wants_docstrings():
        return
    var inner = _strip_quotes(raw_literal)
    var bs = inner.as_bytes()
    var n = len(bs)
    var pos = 0
    var summary = String("")
    var started = False
    while pos < n:
        var line_s = pos
        while pos < n and bs[pos] != UInt8(ord("\n")) and bs[pos] != UInt8(ord("\r")):
            pos += 1
        var line_e = pos
        if pos < n and bs[pos] == UInt8(ord("\r")):
            pos += 1
        if pos < n and bs[pos] == UInt8(ord("\n")):
            pos += 1
        var ts = line_s
        var te = line_e
        while ts < te and (bs[ts] == UInt8(ord(" ")) or bs[ts] == UInt8(ord("\t"))):
            ts += 1
        while te > ts and (bs[te - 1] == UInt8(ord(" ")) or bs[te - 1] == UInt8(ord("\t"))):
            te -= 1
        if ts >= te:
            if started:
                break
            continue
        var part = String(inner[byte=ts:te])
        if started:
            summary += " "
        summary += part
        started = True
    if not started or summary.byte_length() == 0:
        return
    var sbs = summary.as_bytes()
    var first = sbs[0]
    var last = sbs[len(sbs) - 1]
    if not _is_valid_summary_first_char(first):
        var ch_s = String(summary[byte=0:1])
        _ = body.emit_warning(
            String("W_DOCSTRING_SUMMARY"),
            String(
                t"doc string summary should begin with a capital letter or non-alpha character, but this begins with '{ch_s}'"
            ),
            abs_start,
            abs_end,
            line_index,
        )
    if not _is_valid_summary_last_char(last):
        var ch_e = String(summary[byte = len(sbs) - 1 : len(sbs)])
        _ = body.emit_warning(
            String("W_DOCSTRING_SUMMARY"),
            String(
                t"doc string summary should end with a period '.', exclamation mark '!', question mark '?', or backtick '`', but this ends with '{ch_e}'"
            ),
            abs_start,
            abs_end,
            line_index,
        )
