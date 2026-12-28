"""Closures, capture lists, function effects, `__accesses`, lambda inference, and `matchFunctionTypes`.

Layer: `mo_v4.sema_expr`. Always-on semantic checks (not gated on `LintConfig`)
mirroring `docstring_checks.mojo` and `decorator_checks.mojo`.

# upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:736-754,825-834,2045-2100,2181-2295,2363-2632
# upstream: Mojo/lib/MojoParser/Signatures.cpp:1580-1865,1926-1995,2265-2278,2931-3109
# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:57-114,1212-1252,1908-1960,2059-2071
# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:71-174,224-232,306-792,978-1006
# upstream: Mojo/lib/MojoParser/ParamBindings.cpp:93-119
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:994-1019,1425-1483,1675-1698,1793-1804,1915-1955,2537-2580
# upstream: Mojo/lib/MojoParser/Traits.cpp:379-380,530-554,801-812
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:894-895,1241-1270
# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:81-211
# upstream: Mojo/lib/MojoParser/ASTPrinter.cpp:1559-1771
# upstream: Mojo/lib/MojoParser/IREmitter.cpp:1653-1671
# upstream: Mojo/lib/LITDialect/LITUtils.cpp:448-496
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import DiagNote, FileLineIndex, TextSpan
from mo_v4.core_ir import ArgConvention
from mo_v4.sig import (
    ABI_C,
    ABI_MOJO,
    ACCESS_IMMUTABLE,
    ACCESS_MUTABLE,
    ACCESS_NONE_SPEC,
    ACCESS_STRING,
    AccessSig,
    ArgSig,
    CLOSURE_CONV_DEINIT,
    CLOSURE_CONV_IMM,
    CLOSURE_CONV_MUT,
    CLOSURE_CONV_NONE,
    DeclSignature,
    FnTypeSig,
    NESTED_ORIGINS_READ_NONE,
    NESTED_ORIGINS_READ_ONLY,
    NESTED_ORIGINS_UNRESTRICTED,
    ParamSig,
    PassingKind,
    VariadicKind,
    format_variadic_elem_type,
    parse_fn_type_sig,
    print_fn_type_sig,
)

from mo_v4.sema_expr.typed_body import TypedBody


# ===-----------------------------------------------------------------------===#
# Byte/string helpers
# ===-----------------------------------------------------------------------===#


def _is_ws(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\r"))
        or b == UInt8(ord("\n"))
    )


def _is_ident_start(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
    )


def _is_ident_cont(b: UInt8) -> Bool:
    return _is_ident_start(b) or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))


def _contains_ident_token(haystack: String, needle: String) -> Bool:
    """Return True iff `needle` occurs as a standalone identifier token outside quotes.
    """
    var nb = needle.as_bytes()
    var nlen = len(nb)
    if nlen == 0:
        return False
    var hb = haystack.as_bytes()
    var hlen = len(hb)
    var i = 0
    while i < hlen:
        var ch = hb[i]
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            var q = ch
            i += 1
            while i < hlen:
                if hb[i] == UInt8(ord("\\")) and i + 1 < hlen:
                    i += 2
                    continue
                if hb[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if _is_ident_start(ch):
            var s = i
            i += 1
            while i < hlen and _is_ident_cont(hb[i]):
                i += 1
            if i - s == nlen:
                var eq = True
                for k in range(nlen):
                    if hb[s + k] != nb[k]:
                        eq = False
                        break
                if eq:
                    return True
            continue
        i += 1
    return False


def _trim(s: StringSpan[_]) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and _is_ws(b[lo]):
        lo += 1
    while hi > lo and _is_ws(b[hi - 1]):
        hi -= 1
    if lo >= hi:
        return String("")
    return String(StringSpan(unsafe_from_utf8=b[lo:hi]))


def _trim_s(s: String) -> String:
    return _trim(s)


def _starts_with(s: StringSpan[_], pfx: StringSpan[_]) -> Bool:
    var sb = s.as_bytes()
    var pb = pfx.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _span_of(
    body: TypedBody,
    line_index: FileLineIndex,
    s: UInt32,
    e: UInt32,
) -> TextSpan:
    var lc = line_index.line_col(s)
    return TextSpan(body.file_path, s, e, lc[0], lc[1])


def _ends_with(s: StringSpan[_], sfx: StaticString) -> Bool:
    var sb = s.as_bytes()
    var xb = sfx.as_bytes()
    if len(sb) < len(xb):
        return False
    var off = len(sb) - len(xb)
    for i in range(len(xb)):
        if sb[off + i] != xb[i]:
            return False
    return True


def _contains_str(s: String, needle: StaticString) -> Bool:
    return needle in s


def _skip_quoted(b: Span[UInt8, _], start: Int) -> Int:
    var n = len(b)
    var q = b[start]
    if start + 2 < n and b[start + 1] == q and b[start + 2] == q:
        var i = start + 3
        while i < n:
            if b[i] == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if i + 2 < n and b[i] == q and b[i + 1] == q and b[i + 2] == q:
                return i + 3
            i += 1
        return n
    var i = start + 1
    while i < n:
        if b[i] == UInt8(ord("\\")) and i + 1 < n:
            i += 2
            continue
        if b[i] == q:
            return i + 1
        i += 1
    return n


def _strip_comments_quote_aware(s: String) -> String:
    var b = s.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q_end = _skip_quoted(b, i)
            out.write(StringSpan(unsafe_from_utf8=b[i:q_end]))
            i = q_end
            continue
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
        i += 1
    return out^


def _trim_ws_and_comments_span(
    b: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Int, Int]:
    var first_s = -1
    var last_e = start
    var i = start
    while i < end:
        var c = b[i]
        if _is_ws(c):
            i += 1
            continue
        if c == UInt8(ord("#")):
            while i < end and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if first_s < 0:
            first_s = i
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q_end = _skip_quoted(b, i)
            if q_end > end:
                q_end = end
            last_e = q_end
            i = q_end
            continue
        last_e = i + 1
        i += 1
    if first_s < 0:
        return (start, start)
    return (first_s, last_e)


def _find_matching(
    b: Span[UInt8, _], start: Int, open_c: UInt8, close_c: UInt8
) -> Int:
    var n = len(b)
    var depth = 0
    var i = start
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted(b, i)
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _is_plain_ident(s: String) -> Bool:
    var b = s.as_bytes()
    if len(b) == 0 or not _is_ident_start(b[0]):
        return False
    for i in range(1, len(b)):
        if not _is_ident_cont(b[i]):
            return False
    return True


def _split_top_level_comma(s: String) -> List[Tuple[String, Int, Int]]:
    """Split `s` on top-level commas returning `(trimmed_text, byte_start, byte_end)`.
    """
    var out = List[Tuple[String, Int, Int]]()
    var b = s.as_bytes()
    var n = len(b)
    var stack = List[UInt8]()
    var seg_s = 0
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted(b, i)
            continue
        if c == UInt8(ord("(")):
            stack.append(UInt8(ord(")")))
        elif c == UInt8(ord("[")):
            stack.append(UInt8(ord("]")))
        elif c == UInt8(ord("{")):
            stack.append(UInt8(ord("}")))
        elif (
            c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}"))
        ):
            var match_idx = -1
            var si = len(stack) - 1
            while si >= 0:
                if stack[si] == c:
                    match_idx = si
                    break
                si -= 1
            if match_idx >= 0:
                while len(stack) > match_idx:
                    _ = stack.pop()
        elif c == UInt8(ord(",")) and len(stack) == 0:
            var lo = seg_s
            var hi = i
            while lo < hi and _is_ws(b[lo]):
                lo += 1
            while hi > lo and _is_ws(b[hi - 1]):
                hi -= 1
            if lo < hi:
                out.append(
                    (String(StringSpan(unsafe_from_utf8=b[lo:hi])), lo, hi)
                )
            seg_s = i + 1
        i += 1
    var lo = seg_s
    var hi = n
    while lo < hi and _is_ws(b[lo]):
        lo += 1
    while hi > lo and _is_ws(b[hi - 1]):
        hi -= 1
    if lo < hi:
        out.append((String(StringSpan(unsafe_from_utf8=b[lo:hi])), lo, hi))
    return out^


def _find_matching_clause_close(b: Span[UInt8, _], start: Int) -> Int:
    """Find outer `)` matching `(` at `start`, tracking nested `()`/`[]`/`{}`, quotes, and `#` comments.
    """
    var n = len(b)
    var stack = List[UInt8]()
    var i = start
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted(b, i)
            continue
        if c == UInt8(ord("(")):
            stack.append(UInt8(ord(")")))
        elif c == UInt8(ord("[")):
            stack.append(UInt8(ord("]")))
        elif c == UInt8(ord("{")):
            stack.append(UInt8(ord("}")))
        elif (
            c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}"))
        ):
            if len(stack) == 0:
                return -1
            if stack[len(stack) - 1] == c:
                _ = stack.pop()
                if len(stack) == 0:
                    return i
            else:
                # Ignore stray `)` inside nested `[...]`/`{...}` so sibling args stay intact;
                # for mismatched `]`/`}` matching an enclosing nested opener, unwind to it.
                if c != UInt8(ord(")")):
                    var match_idx = -1
                    var si = len(stack) - 1
                    while si >= 1:
                        if stack[si] == c:
                            match_idx = si
                            break
                        si -= 1
                    if match_idx >= 1:
                        while len(stack) > match_idx:
                            _ = stack.pop()
        i += 1
    return -1


def _strip_type_head(t: String) -> String:
    var s = _trim_s(t)
    var b = s.as_bytes()
    for i in range(len(b)):
        if b[i] == UInt8(ord("[")):
            return _trim(StringSpan(unsafe_from_utf8=b[0:i]))
    return s^


def _split_head_and_bracket_args(t: String) -> Tuple[String, List[String]]:
    var s = _trim_s(t)
    var b = s.as_bytes()
    var n = len(b)
    var br = -1
    for i in range(n):
        if b[i] == UInt8(ord("[")):
            br = i
            break
    if br < 0:
        return (s^, List[String]())
    var close = _find_matching(b, br, UInt8(ord("[")), UInt8(ord("]")))
    if close < 0:
        return (s^, List[String]())
    var head = _trim(StringSpan(unsafe_from_utf8=b[0:br]))
    var inner = String(StringSpan(unsafe_from_utf8=b[br + 1 : close]))
    var parts = _split_top_level_comma(inner)
    var args = List[String]()
    for i in range(len(parts)):
        args.append(parts[i][0])
    return (head^, args^)


def _normalize_fn_ret(rt: String) -> String:
    var s = _trim_s(rt)
    if s.byte_length() == 0 or s == "NoneType":
        return String("None")
    return s^


def _arg_eff_type(a: ArgSig) -> String:
    if a.type_name.byte_length() > 0:
        return a.type_name
    return a.name


def _arg_has_explicit_name(a: ArgSig) -> Bool:
    return a.type_name.byte_length() > 0


# ===-----------------------------------------------------------------------===#
# Capture list & closure property models
# ===-----------------------------------------------------------------------===#


comptime CAP_CONV_NONE: UInt8 = 0
comptime CAP_CONV_UNSPECIFIED: UInt8 = 1
comptime CAP_CONV_IMM: UInt8 = 2
comptime CAP_CONV_MUT: UInt8 = 3
comptime CAP_CONV_REF: UInt8 = 4
comptime CAP_CONV_COPY: UInt8 = 5  # `var x`
comptime CAP_CONV_MOVE: UInt8 = 6  # `var x^` or `var^ x`


struct ParsedCaptureItem(Copyable, Movable):
    """Single item in a `{...}` capture list."""

    var name: String
    var conv: UInt8
    var is_explicit_conv: Bool
    var is_move: Bool
    var is_read_legacy: Bool
    var is_expr: Bool
    var is_dup: Bool
    var caret_without_var: Bool
    var raw_text: String
    var abs_start: UInt32
    var abs_end: UInt32

    def __init__(out self):
        self.name = String("")
        self.conv = CAP_CONV_UNSPECIFIED
        self.is_explicit_conv = False
        self.is_move = False
        self.is_read_legacy = False
        self.is_expr = False
        self.is_dup = False
        self.caret_without_var = False
        self.raw_text = String("")
        self.abs_start = UInt32(0)
        self.abs_end = UInt32(0)

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.conv = copy.conv
        self.is_explicit_conv = copy.is_explicit_conv
        self.is_move = copy.is_move
        self.is_read_legacy = copy.is_read_legacy
        self.is_expr = copy.is_expr
        self.is_dup = copy.is_dup
        self.caret_without_var = copy.caret_without_var
        self.raw_text = copy.raw_text
        self.abs_start = copy.abs_start
        self.abs_end = copy.abs_end


struct ParsedCaptureList(Copyable, Movable):
    """Parsed `{...}` capture list on a nested `def` or `lambda`."""

    var has_list: Bool
    var default_conv: UInt8
    var has_default_conv: Bool
    var dup_default_conv: Bool
    var items: List[ParsedCaptureItem]
    var open_off: UInt32
    var close_off: UInt32

    def __init__(out self):
        self.has_list = False
        self.default_conv = CAP_CONV_NONE
        self.has_default_conv = False
        self.dup_default_conv = False
        self.items = List[ParsedCaptureItem]()
        self.open_off = UInt32(0)
        self.close_off = UInt32(0)

    def __init__(out self, *, copy: Self):
        self.has_list = copy.has_list
        self.default_conv = copy.default_conv
        self.has_default_conv = copy.has_default_conv
        self.dup_default_conv = copy.dup_default_conv
        self.items = copy.items.copy()
        self.open_off = copy.open_off
        self.close_off = copy.close_off

    def find_item(self, name: String) -> Int:
        for i in range(len(self.items)):
            if not self.items[i].is_expr and self.items[i].name == name:
                return i
        return -1

    def effective_conv_for(self, name: String) -> UInt8:
        var idx = self.find_item(name)
        if idx >= 0:
            var ic = self.items[idx].conv
            if ic != CAP_CONV_UNSPECIFIED and ic != CAP_CONV_NONE:
                return ic
        if self.has_default_conv:
            return self.default_conv
        return CAP_CONV_NONE


struct ClosureProps(Copyable, Movable):
    """Derived wrapper-struct marker-trait & convention properties for a closure.

    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2045-2100,2181-2295
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:1675-1698
    """

    var is_rp: Bool
    var is_trivial_rp: Bool
    var is_copyable: Bool
    var is_implicitly_copyable: Bool
    var is_device_passable: Bool
    var has_by_ref_capture: Bool
    var self_conv: UInt8
    var failed_move_caps: Set[String]
    var has_any_runtime_capture: Bool

    def __init__(out self):
        self.is_rp = True
        self.is_trivial_rp = True
        self.is_copyable = True
        self.is_implicitly_copyable = True
        self.is_device_passable = True
        self.has_by_ref_capture = False
        self.self_conv = CLOSURE_CONV_MUT
        self.failed_move_caps = Set[String]()
        self.has_any_runtime_capture = False

    def __init__(out self, *, copy: Self):
        self.is_rp = copy.is_rp
        self.is_trivial_rp = copy.is_trivial_rp
        self.is_copyable = copy.is_copyable
        self.is_implicitly_copyable = copy.is_implicitly_copyable
        self.is_device_passable = copy.is_device_passable
        self.has_by_ref_capture = copy.has_by_ref_capture
        self.self_conv = copy.self_conv
        self.failed_move_caps = copy.failed_move_caps.copy()
        self.has_any_runtime_capture = copy.has_any_runtime_capture

    def conforms_to_marker(self, trait_name: String) -> Bool:
        if trait_name == "RegisterPassable":
            return self.is_rp
        if trait_name == "TrivialRegisterPassable":
            return self.is_trivial_rp
        if trait_name == "Copyable":
            return self.is_copyable
        if trait_name == "ImplicitlyCopyable":
            return self.is_implicitly_copyable
        if trait_name == "DevicePassable":
            return self.is_device_passable
        return True


struct FnMatchResult(Copyable, Movable):
    """Outcome of `match_fn_type_sigs`."""

    var matched: Bool
    var is_indeterminate: Bool
    var reason: String
    var is_direct_reason: Bool
    var inferred_pack_elems: List[String]

    def __init__(
        out self,
        matched: Bool = True,
        is_indeterminate: Bool = False,
        reason: String = "",
        is_direct_reason: Bool = False,
    ):
        self.matched = matched
        self.is_indeterminate = is_indeterminate
        self.reason = reason
        self.is_direct_reason = is_direct_reason
        self.inferred_pack_elems = List[String]()

    def __init__(out self, *, copy: Self):
        self.matched = copy.matched
        self.is_indeterminate = copy.is_indeterminate
        self.reason = copy.reason
        self.is_direct_reason = copy.is_direct_reason
        self.inferred_pack_elems = copy.inferred_pack_elems.copy()


# ===-----------------------------------------------------------------------===#
# Slice A: Legacy closure decorators & effects
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:994-1019
def check_legacy_closure_decorator(
    dname: String,
    at_off: UInt32,
    at_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Emit always-on errors for removed legacy closure decorators (`@__parameter`, `@parameter`, etc.).
    """
    if dname == "__parameter":
        _ = body.emit_error(
            String("E_LEGACY_CLOSURE"),
            String(
                "'@__parameter' closures are no longer supported; remove the"
                " decorator and declare the captures in a capture list like"
                " '{var}' or '{mut x}'"
            ),
            at_off,
            at_end,
            line_index,
        )
        return True
    if dname == "parameter":
        _ = body.emit_error(
            String("E_LEGACY_CLOSURE"),
            String(
                "'@parameter' closures are no longer supported; remove the"
                " decorator and declare the captures in a capture list like"
                " '{var}' or '{mut x}'"
            ),
            at_off,
            at_end,
            line_index,
        )
        return True
    if dname == "__copy_capture":
        _ = body.emit_error(
            String("E_LEGACY_CLOSURE"),
            String(
                "'@__copy_capture' is no longer supported; list the captures"
                " in a capture list like '{var x}' instead"
            ),
            at_off,
            at_end,
            line_index,
        )
        return True
    if dname == "__move_capture":
        _ = body.emit_error(
            String("E_LEGACY_CLOSURE"),
            String(
                "'@__move_capture' is no longer supported; list the captures"
                " in a capture list like '{var x}' instead"
            ),
            at_off,
            at_end,
            line_index,
        )
        return True
    return False


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1719-1865
def validate_fn_decl_header_effects(
    hdr_text: String,
    hdr_abs_off: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Tuple[Bool, Bool]:
    """Validate effects and disallowed `self` conventions on a `def` declaration header.

    Returns `(saw_capturing, saw_escaping)`.
    """
    var b = hdr_text.as_bytes()
    var n = len(b)
    var i = 0
    # Advance past decorators, keywords, name, `[params]`, and `(args)`.
    var pd = 0
    var bd = 0
    var cd = 0
    var saw_arg_list = False
    # Locate the def/fn keyword at depth 0 (after decorators).
    var kw_pos = -1
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted(b, i)
            continue
        if c == UInt8(ord("@")) and pd == 0 and bd == 0 and cd == 0:
            i += 1
            var dpd = 0
            var dbd = 0
            var dcd = 0
            while i < n:
                var dc = b[i]
                if dc == UInt8(ord('"')) or dc == UInt8(ord("'")):
                    i = _skip_quoted(b, i)
                    continue
                if dc == UInt8(ord("(")):
                    dpd += 1
                elif dc == UInt8(ord(")")) and dpd > 0:
                    dpd -= 1
                elif dc == UInt8(ord("[")):
                    dbd += 1
                elif dc == UInt8(ord("]")) and dbd > 0:
                    dbd -= 1
                elif dc == UInt8(ord("{")):
                    dcd += 1
                elif dc == UInt8(ord("}")) and dcd > 0:
                    dcd -= 1
                elif (
                    dc == UInt8(ord("\n"))
                    and dpd == 0
                    and dbd == 0
                    and dcd == 0
                ):
                    break
                i += 1
            continue
        if _is_ident_start(c):
            var s = i
            while i < n and _is_ident_cont(b[i]):
                i += 1
            var w = StringSpan(unsafe_from_utf8=b[s:i])
            if w == "def" or w == "fn":
                kw_pos = i
                break
            continue
        i += 1
    if kw_pos < 0:
        return (False, False)
    i = kw_pos
    while i < n and _is_ws(b[i]):
        i += 1
    # Skip function name.
    if i < n and b[i] == UInt8(ord("`")):
        i += 1
        while i < n and b[i] != UInt8(ord("`")):
            i += 1
        if i < n:
            i += 1
    else:
        while i < n and _is_ident_cont(b[i]):
            i += 1
    while i < n and _is_ws(b[i]):
        i += 1
    # Skip `[params]`.
    if i < n and b[i] == UInt8(ord("[")):
        var cb = _find_matching(b, i, UInt8(ord("[")), UInt8(ord("]")))
        if cb < 0:
            return (False, False)
        i = cb + 1
        while i < n and _is_ws(b[i]):
            i += 1
    # Skip `{captures}` if placed before `(`.
    if i < n and b[i] == UInt8(ord("{")):
        var cc = _find_matching(b, i, UInt8(ord("{")), UInt8(ord("}")))
        if cc < 0:
            return (False, False)
        i = cc + 1
        while i < n and _is_ws(b[i]):
            i += 1
    if i < n and b[i] == UInt8(ord("(")):
        var cp = _find_matching(b, i, UInt8(ord("(")), UInt8(ord(")")))
        if cp < 0:
            return (False, False)
        i = cp + 1
        saw_arg_list = True
    if not saw_arg_list:
        return (False, False)

    var saw_capturing = False
    var saw_escaping = False
    var saw_thin = False
    var after_arrow = False
    while i < n:
        while i < n and _is_ws(b[i]):
            i += 1
        if i >= n:
            break
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord(":")):
            break
        if c == UInt8(ord("{")):
            var cc = _find_matching(b, i, UInt8(ord("{")), UInt8(ord("}")))
            if cc < 0:
                break
            i = cc + 1
            continue
        if c == UInt8(ord("(")):
            var cp = _find_matching(b, i, UInt8(ord("(")), UInt8(ord(")")))
            if cp < 0:
                break
            i = cp + 1
            continue
        if c == UInt8(ord("[")):
            var cb = _find_matching(b, i, UInt8(ord("[")), UInt8(ord("]")))
            if cb < 0:
                break
            i = cb + 1
            continue
        if c == UInt8(ord("-")) and i + 1 < n and b[i + 1] == UInt8(ord(">")):
            after_arrow = True
            i += 2
            continue
        if _is_ident_start(c):
            var ws = i
            while i < n and _is_ident_cont(b[i]):
                i += 1
            var kw = StringSpan(unsafe_from_utf8=b[ws:i])
            if kw == "where":
                break
            if kw == "__accesses" or kw == "abi":
                after_arrow = False
                continue
            if after_arrow:
                # Skip return type tokens until `__accesses`, `abi`, `raises`, `where`, or `:`.
                continue
            var ks = hdr_abs_off + UInt32(ws)
            var ke = hdr_abs_off + UInt32(i)
            if (
                kw == "imm"
                or kw == "mut"
                or kw == "deinit"
                or kw == "var"
                or kw == "ref"
            ):
                var kw_s = String(kw)
                _ = body.emit_error(
                    String("E_CLOSURE_CONV"),
                    String(
                        (
                            "a `self` convention can only be written on a"
                            " function type; remove '"
                        ),
                        kw_s,
                        "' from the definition",
                    ),
                    ks,
                    ke,
                    line_index,
                )
            elif kw == "capturing":
                saw_capturing = True
                _ = body.emit_error(
                    String("E_LEGACY_CLOSURE"),
                    String(
                        "the 'capturing' function effect is no longer"
                        " supported; use a closure capture list like '{var}' or"
                        " '{mut x}' instead"
                    ),
                    ks,
                    ke,
                    line_index,
                )
            elif kw == "escaping":
                saw_escaping = True
                _ = body.emit_error(
                    String("E_LEGACY_CLOSURE"),
                    String(
                        "the 'escaping' function effect is no longer supported"
                    ),
                    ks,
                    ke,
                    line_index,
                )
            elif kw == "register_passable":
                _ = body.emit_warning(
                    String("W_DEPRECATED_RP_EFFECT"),
                    String(
                        "the 'register_passable' function effect is no longer"
                        " supported; use trait constraints like"
                        " 'RegisterPassable & def(...) -> ...' instead"
                    ),
                    ks,
                    ke,
                    line_index,
                )
            elif kw == "thin":
                if saw_thin:
                    _ = body.emit_error(
                        String("E_DUP_THIN"),
                        String(
                            "function effect 'thin' was already specified;"
                            " remove the duplicate"
                        ),
                        ks,
                        ke,
                        line_index,
                    )
                saw_thin = True
            elif kw == "raises":
                # Do NOT swallow closure conventions (`imm`/`mut`/`deinit`/`var`/`ref`).
                var j = i
                while j < n and _is_ws(b[j]):
                    j += 1
                if j < n and _is_ident_start(b[j]):
                    var je = j
                    while je < n and _is_ident_cont(b[je]):
                        je += 1
                    var next_w = StringSpan(unsafe_from_utf8=b[j:je])
                    if (
                        next_w != "imm"
                        and next_w != "mut"
                        and next_w != "deinit"
                        and next_w != "var"
                        and next_w != "ref"
                        and next_w != "thin"
                        and next_w != "capturing"
                        and next_w != "escaping"
                        and next_w != "register_passable"
                        and next_w != "abi"
                        and next_w != "where"
                        and next_w != "__accesses"
                    ):
                        i = je
            continue
        i += 1
    return (saw_capturing, saw_escaping)


def _is_singleton_param_type(ptype: String) -> Bool:
    var t = _trim_s(ptype)
    if t.byte_length() == 0:
        return False
    return (
        _starts_with(t, "Origin")
        or _starts_with(t, "MutOrigin")
        or _starts_with(t, "ImmOrigin")
        or _starts_with(t, "origin")
    )


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1719-1865,2265-2278
def validate_fn_type_effects_and_args(
    fn_sig: FnTypeSig,
    is_runtime_arg: Bool,
    span_start: UInt32,
    span_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Validate effects, conventions, and parametric runtime-arg ban on a parsed `FnTypeSig`.
    """
    if fn_sig.has_capturing:
        _ = body.emit_error(
            String("E_LEGACY_CLOSURE"),
            String(
                "the 'capturing' function effect is no longer supported; use a"
                " closure capture list like '{var}' or '{mut x}' instead"
            ),
            span_start,
            span_end,
            line_index,
        )
    if fn_sig.has_escaping:
        _ = body.emit_error(
            String("E_LEGACY_CLOSURE"),
            String("the 'escaping' function effect is no longer supported"),
            span_start,
            span_end,
            line_index,
        )
    if fn_sig.has_register_passable:
        _ = body.emit_warning(
            String("W_DEPRECATED_RP_EFFECT"),
            String(
                "the 'register_passable' function effect is no longer"
                " supported; use trait constraints like 'RegisterPassable &"
                " def(...) -> ...' instead"
            ),
            span_start,
            span_end,
            line_index,
        )
    if fn_sig.dup_thin:
        _ = body.emit_error(
            String("E_DUP_THIN"),
            String(
                "function effect 'thin' was already specified; remove the"
                " duplicate"
            ),
            span_start,
            span_end,
            line_index,
        )
    if fn_sig.invalid_closure_conv_kw.byte_length() > 0:
        _ = body.emit_error(
            String("E_CLOSURE_CONV"),
            String(
                "a closure's `self` convention is 'imm', 'mut' or 'deinit'; '",
                fn_sig.invalid_closure_conv_kw,
                "' is not supported for closures",
            ),
            span_start,
            span_end,
            line_index,
        )
    if fn_sig.thin_conv_conflict:
        _ = body.emit_error(
            String("E_CLOSURE_CONV"),
            String(
                "a `thin` function type has no `self` argument, so it has no"
                " closure convention"
            ),
            span_start,
            span_end,
            line_index,
        )
    if fn_sig.dup_closure_conv:
        _ = body.emit_error(
            String("E_CLOSURE_CONV"),
            String(
                "closure convention was already specified; remove the duplicate"
            ),
            span_start,
            span_end,
            line_index,
        )
    if is_runtime_arg and len(fn_sig.params) > 0:
        var has_non_singleton = False
        for pi in range(len(fn_sig.params)):
            if not _is_singleton_param_type(fn_sig.params[pi].type_name):
                has_non_singleton = True
                break
        if has_non_singleton:
            var notes = List[DiagNote]()
            notes.append(
                DiagNote(
                    String(
                        "alternatively, bind its type parameters to create a"
                        " concrete function"
                    ),
                    _span_of(body, line_index, span_start, span_end),
                )
            )
            _ = body.emit_error(
                String("E_PARAMETRIC_FN_ARG"),
                String(
                    "parametric functions must not be used as arguments; pass"
                    " as a parameter instead"
                ),
                span_start,
                span_end,
                line_index,
                notes=notes,
            )


# upstream: Mojo/lib/MojoParser/IREmitter.cpp:1653-1671
def is_non_concrete_some_fn_type(type_str: String) -> Bool:
    """Return True if `type_str` is `Some[def(...) -> ...]` (non-concrete return type).
    """
    var t = _trim_s(type_str)
    if not _starts_with(t, "Some[") or not _ends_with(t, "]"):
        return False
    if case .some(fs) = parse_fn_type_sig(t):
        return fs.is_some_wrapped
    return False


# ===-----------------------------------------------------------------------===#
# Slice A: Capture list parsing & syntax/sema diagnostics
# ===-----------------------------------------------------------------------===#


def _parse_conv_kw(kw: String) -> UInt8:
    if kw == "imm":
        return CAP_CONV_IMM
    if kw == "mut":
        return CAP_CONV_MUT
    if kw == "ref":
        return CAP_CONV_REF
    if kw == "var":
        return CAP_CONV_COPY
    if kw == "var^":
        return CAP_CONV_MOVE
    if kw == "read":
        return CAP_CONV_IMM
    return CAP_CONV_NONE


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1580-1685
def parse_capture_list_d3(
    raw_inner: String,
    open_off: UInt32,
    close_off: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
    emit_diags: Bool = True,
) -> ParsedCaptureList:
    """Parse a `{...}` capture list and diagnose malformed entries without aborting on `read`.
    """
    var res = ParsedCaptureList()
    res.has_list = True
    res.open_off = open_off
    res.close_off = close_off
    var base_off = open_off + UInt32(1)
    var entries = _split_top_level_comma(raw_inner)
    var seen = Set[String]()
    for ei in range(len(entries)):
        var raw = entries[ei][0]
        var s_off = base_off + UInt32(entries[ei][1])
        var e_off = base_off + UInt32(entries[ei][2])
        if raw.byte_length() == 0:
            continue
        # Check standalone default capture convention (`{imm}`, `{mut}`, `{var}`, `{ref}`, `{read}`).
        var maybe_def = _parse_conv_kw(raw)
        if maybe_def != CAP_CONV_NONE:
            if raw == "read" and emit_diags:
                _ = body.emit_error(
                    String("E_READ_REMOVED"),
                    String("'read' was removed; use 'imm'"),
                    s_off,
                    e_off,
                    line_index,
                )
            if res.has_default_conv:
                res.dup_default_conv = True
                if emit_diags:
                    var notes = List[DiagNote]()
                    notes.append(
                        DiagNote(
                            String(
                                "a capture convention (like 'mut' or 'var')"
                                " before the capture list sets the default for"
                                " all captured variables"
                            ),
                            _span_of(body, line_index, open_off, close_off),
                        )
                    )
                    _ = body.emit_error(
                        String("E_DUP_DEFAULT_CAPTURE"),
                        String(
                            "default capture convention was already specified;"
                            " remove the duplicate"
                        ),
                        open_off,
                        close_off,
                        line_index,
                        notes=notes,
                    )
            else:
                res.has_default_conv = True
                res.default_conv = maybe_def
            continue

        # Parse individual capture entry: `[conv[^]] ident[^]`.
        var item = ParsedCaptureItem()
        item.raw_text = raw
        item.abs_start = s_off
        item.abs_end = e_off
        var rest = raw
        var caret_prefix = False
        # Handle leading convention token (`var^ f`, `var x^`, `mut x`, `imm x`, `ref x^`, `read x`).
        var sp = -1
        var rb = rest.as_bytes()
        for k in range(len(rb)):
            if _is_ws(rb[k]):
                sp = k
                break
        if sp > 0:
            var first_tok = String(StringSpan(unsafe_from_utf8=rb[0:sp]))
            var after_tok = _trim(StringSpan(unsafe_from_utf8=rb[sp:]))
            if first_tok == "var^":
                item.conv = CAP_CONV_MOVE
                item.is_explicit_conv = True
                item.is_move = True
                caret_prefix = True
                rest = after_tok^
            elif first_tok == "var" and _starts_with(after_tok, "^"):
                item.conv = CAP_CONV_MOVE
                item.is_explicit_conv = True
                item.is_move = True
                caret_prefix = True
                var tmp = _trim(
                    StringSpan(unsafe_from_utf8=after_tok.as_bytes()[1:])
                )
                rest = tmp^
            else:
                var kw_c = _parse_conv_kw(first_tok)
                if kw_c != CAP_CONV_NONE:
                    item.conv = kw_c
                    item.is_explicit_conv = True
                    if first_tok == "read":
                        item.is_read_legacy = True
                        # Signatures.cpp:1595-1598: diagnose AND keep CAP_CONV_IMM!
                        if emit_diags:
                            _ = body.emit_error(
                                String("E_READ_REMOVED"),
                                String("'read' was removed; use 'imm'"),
                                s_off,
                                e_off,
                                line_index,
                            )
                    rest = after_tok^
        # Check trailing `^`.
        var r_trim = _trim_s(rest)
        var rtb = r_trim.as_bytes()
        var caret_suffix = False
        if len(rtb) > 0 and rtb[len(rtb) - 1] == UInt8(ord("^")):
            caret_suffix = True
            var tmp_rt = _trim(
                StringSpan(unsafe_from_utf8=rtb[0 : len(rtb) - 1])
            )
            r_trim = tmp_rt^
        if not _is_plain_ident(r_trim):
            item.is_expr = True
            if emit_diags:
                _ = body.emit_error(
                    String("E_CAPTURE_EXPR"),
                    String("capture lists expect references to variables"),
                    s_off,
                    e_off,
                    line_index,
                )
            res.items.append(item^)
            continue
        item.name = r_trim
        if caret_suffix and not caret_prefix:
            if item.is_explicit_conv and item.conv == CAP_CONV_COPY:
                item.conv = CAP_CONV_MOVE
                item.is_move = True
            elif not item.is_explicit_conv:
                if (
                    not res.has_default_conv
                    or res.default_conv == CAP_CONV_COPY
                ):
                    item.conv = CAP_CONV_MOVE
                    item.is_move = True
                else:
                    item.caret_without_var = True
                    if emit_diags:
                        _ = body.emit_error(
                            String("E_CAPTURE_CARET"),
                            String(
                                "'^' requires 'var' convention; write 'var ",
                                item.name,
                                "^' to move a capture",
                            ),
                            open_off,
                            close_off,
                            line_index,
                        )
            else:
                item.caret_without_var = True
                if emit_diags:
                    _ = body.emit_error(
                        String("E_CAPTURE_CARET"),
                        String(
                            "'^' requires 'var' convention; write 'var ",
                            item.name,
                            "^' to move a capture",
                        ),
                        open_off,
                        close_off,
                        line_index,
                    )
        elif not item.is_explicit_conv and not item.is_move:
            # upstream: Mojo/lib/MojoParser/Signatures.cpp:1622-1626
            # Explicitly listed entries without a convention default to `imm`
            # (`kConventionRead`); standalone `{mut}`/`{var}` only sets the
            # default for implicit (unlisted) captures.
            item.conv = CAP_CONV_IMM
        if item.name in seen:
            item.is_dup = True
            if emit_diags:
                _ = body.emit_error(
                    String("E_DUP_CAPTURE"),
                    String(
                        "duplicate capture of '",
                        item.name,
                        "'; remove the duplicate entry",
                    ),
                    open_off,
                    close_off,
                    line_index,
                )
        else:
            seen.add(item.name)
        res.items.append(item^)
    return res^


# ===-----------------------------------------------------------------------===#
# Slice A: Capture item semantic diagnostics
# ===-----------------------------------------------------------------------===#


def emit_uncaptured_outer_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1693-1696
    _ = body.emit_error(
        String("E_UNCAPTURED_VAR"),
        String(
            "Could not infer capture convention of the captured value ", name
        ),
        start,
        end,
        line_index,
    )


def emit_capture_unknown_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2445
    _ = body.emit_error(
        String("E_CAPTURE_UNKNOWN"),
        String("reference to an unknown value: ", name),
        start,
        end,
        line_index,
    )


def emit_capture_ambiguous_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2363-2366
    _ = body.emit_error(
        String("E_CAPTURE_AMBIGUOUS"),
        String("ambiguous captured value: '", name, "'"),
        start,
        end,
        line_index,
    )


def emit_capture_param_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2448-2451
    _ = body.emit_error(
        String("E_CAPTURE_PARAM"),
        String(
            "value ",
            name,
            " is a parameter and does not need a capture convention",
        ),
        start,
        end,
        line_index,
    )


def emit_capture_non_capturable_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2471-2473
    _ = body.emit_error(
        String("E_CAPTURE_NON_CAPTURABLE"),
        String("'", name, "' does not name a capturable value"),
        start,
        end,
        line_index,
    )


def emit_capture_mut_immut_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2498-2500
    _ = body.emit_error(
        String("E_CAPTURE_MUT_IMMUT"),
        String(
            "Cannot capture ", name, " by mut because it could be immutable"
        ),
        start,
        end,
        line_index,
    )


def emit_capture_rtp_mut_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2515-2519 (sic: "passible")
    _ = body.emit_error(
        String("E_CAPTURE_RTP_MUT"),
        String(
            "register passible value '",
            name,
            "' can not be captured by 'mut'. Do you mean 'imm'?",
        ),
        start,
        end,
        line_index,
    )


def emit_capture_non_movable_error(
    name: String,
    start: UInt32,
    end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2538-2541
    _ = body.emit_error(
        String("E_CAPTURE_NON_MOVABLE"),
        String(
            "Cannot capture ", name, " by move because the type is not movable"
        ),
        start,
        end,
        line_index,
    )


def emit_capture_non_copyable_errors(
    name: String,
    type_name: String,
    decl_start: UInt32,
    decl_end: UInt32,
    cap_start: UInt32,
    cap_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2591-2607
    _ = body.emit_error(
        String("E_IMPLICIT_COPY"),
        String(
            "value of type '",
            type_name,
            (
                "' cannot be implicitly copied, it does not conform to"
                " 'ImplicitlyCopyable'"
            ),
        ),
        decl_start,
        decl_end,
        line_index,
    )
    _ = body.emit_error(
        String("E_CAPTURE_NON_COPYABLE"),
        String("cannot capture ", name, " by copy because it is not copyable."),
        cap_start,
        cap_end,
        line_index,
    )


def emit_nested_fn_recursion_error(
    fn_name: String,
    use_start: UInt32,
    use_end: UInt32,
    decl_start: UInt32,
    decl_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    # upstream: Mojo/lib/MojoParser/ParamBindings.cpp:93-119
    var notes = List[DiagNote]()
    notes.append(
        DiagNote(
            String("nested function declared here"),
            _span_of(body, line_index, decl_start, decl_end),
        )
    )
    _ = body.emit_error(
        String("E_NESTED_RECURSION"),
        String(
            (
                "recursive references to nested functions are not supported;"
                " define '"
            ),
            fn_name,
            "' at file scope",
        ),
        use_start,
        use_end,
        line_index,
        notes=notes,
    )


# ===-----------------------------------------------------------------------===#
# Slice A: abi("C") captures & ABI-agnostic redefinition
# ===-----------------------------------------------------------------------===#


def check_abi_c_no_captures(
    is_c_abi: Bool,
    has_runtime_captures: Bool,
    fn_name_start: UInt32,
    fn_name_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:1793-1804 (sic: "a abi")
    if is_c_abi and has_runtime_captures:
        _ = body.emit_error(
            String("E_ABI_C_CAPTURE"),
            String('a abi("C") function cannot capture variables'),
            fn_name_start,
            fn_name_end,
            line_index,
        )
        return True
    return False


def _same_fn_redef_sig(a: DeclSignature, b: DeclSignature) -> Bool:
    """Return True if two declarations collide as redefinitions (ignoring `abi_kind`).
    """
    if a.name != b.name or a.owner_name != b.owner_name:
        return False
    if a.decl_byte_offset == b.decl_byte_offset:
        return False
    if len(a.params) != len(b.params) or len(a.args) != len(b.args):
        return False
    if len(a.where_clauses) != len(b.where_clauses):
        return False
    for wi in range(len(a.where_clauses)):
        if a.where_clauses[wi].text != b.where_clauses[wi].text:
            return False
    for pi in range(len(a.params)):
        if _trim_s(a.params[pi].type_name) != _trim_s(b.params[pi].type_name):
            return False
        if a.params[pi].variadic_kind != b.params[pi].variadic_kind:
            return False
        if a.params[pi].passing_kind != b.params[pi].passing_kind:
            return False
        if (
            a.params[pi].passing_kind == PassingKind.KW_ONLY
            and a.params[pi].name != b.params[pi].name
        ):
            return False
    for ai in range(len(a.args)):
        if _arg_eff_type(a.args[ai]) != _arg_eff_type(b.args[ai]):
            return False
        if a.args[ai].convention != b.args[ai].convention:
            return False
        if a.args[ai].variadic_kind != b.args[ai].variadic_kind:
            return False
        if a.args[ai].passing_kind != b.args[ai].passing_kind:
            return False
        if (
            a.args[ai].passing_kind == PassingKind.KW_ONLY
            and a.args[ai].name != b.args[ai].name
        ):
            return False
    return True


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2537-2580
def check_fn_redefinition(
    prev_sigs: List[DeclSignature],
    new_sig: DeclSignature,
    fn_name_start: UInt32,
    fn_name_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Emit redefinition error if `new_sig` matches a prior signature (ignoring `abi_kind`).
    """
    # Only flag when ABI differs OR exact same scope/signature with distinct offset.
    # For safety against conditional `comptime if` branches & valid corpus overloads
    # that differ only by unresolved types, require concrete non-empty arg types or
    # explicit ABI mismatch.
    for i in range(len(prev_sigs)):
        ref prev = prev_sigs[i]
        if _same_fn_redef_sig(prev, new_sig):
            if prev.abi_kind != new_sig.abi_kind:
                var notes = List[DiagNote]()
                notes.append(
                    DiagNote(
                        String("previous definition here"),
                        _span_of(
                            body,
                            line_index,
                            prev.decl_byte_offset,
                            prev.decl_byte_offset
                            + max(UInt32(1), prev.decl_byte_len),
                        ),
                    )
                )
                _ = body.emit_error(
                    String("E_REDEF_FN"),
                    String(
                        "redefinition of function '",
                        new_sig.name,
                        "' with identical signature",
                    ),
                    fn_name_start,
                    fn_name_end,
                    line_index,
                    notes=notes,
                )
                return True
    return False


# ===-----------------------------------------------------------------------===#
# Slice A: `__accesses(...)` header validation & nested-origins no-effect warnings
# ===-----------------------------------------------------------------------===#


def _is_valid_access_path(path: String) -> Bool:
    """Return True if `path` is a dotted identifier or subscript element path.
    """
    var p = _trim_s(path)
    var b = p.as_bytes()
    var n = len(b)
    if n == 0 or not _is_ident_start(b[0]):
        return False
    var i = 0
    while i < n:
        if not _is_ident_start(b[i]):
            return False
        while i < n and _is_ident_cont(b[i]):
            i += 1
        while i < n and b[i] == UInt8(ord("[")):
            var delim_stack = List[UInt8]()
            var closed = False
            while i < n:
                var ch = b[i]
                if ch == UInt8(ord("#")):
                    while i < n and b[i] != UInt8(ord("\n")):
                        i += 1
                    continue
                if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
                    i = _skip_quoted(b, i)
                    continue
                if ch == UInt8(ord("[")):
                    delim_stack.append(UInt8(ord("]")))
                elif ch == UInt8(ord("(")):
                    delim_stack.append(UInt8(ord(")")))
                elif ch == UInt8(ord("{")):
                    delim_stack.append(UInt8(ord("}")))
                elif (
                    ch == UInt8(ord("]"))
                    or ch == UInt8(ord(")"))
                    or ch == UInt8(ord("}"))
                ):
                    if (
                        len(delim_stack) == 0
                        or delim_stack[len(delim_stack) - 1] != ch
                    ):
                        break
                    _ = delim_stack.pop()
                    if len(delim_stack) == 0:
                        i += 1
                        closed = True
                        break
                i += 1
            if not closed:
                return False
        if i == n:
            return True
        if b[i] != UInt8(ord(".")):
            return False
        i += 1
    return False


def _paths_overlap(a: String, b: String) -> Bool:
    if a == b:
        return True
    if _starts_with(a, b):
        var ab = a.as_bytes()
        var bb = b.as_bytes()
        if len(ab) > len(bb) and (
            ab[len(bb)] == UInt8(ord(".")) or ab[len(bb)] == UInt8(ord("["))
        ):
            return True
    if _starts_with(b, a):
        var bb = b.as_bytes()
        var ab = a.as_bytes()
        if len(bb) > len(ab) and (
            bb[len(ab)] == UInt8(ord(".")) or bb[len(ab)] == UInt8(ord("["))
        ):
            return True
    return False


def _access_root_name(path: String) -> String:
    var b = path.as_bytes()
    for i in range(len(b)):
        if b[i] == UInt8(ord(".")) or b[i] == UInt8(ord("[")):
            return String(StringSpan(unsafe_from_utf8=b[0:i]))
    return path


def _default_access_kind_for_arg(a: ArgSig, params: List[ParamSig]) -> UInt8:
    if (
        a.convention == ArgConvention.MUT
        or a.convention == ArgConvention.MUT_REF
    ):
        return ACCESS_MUTABLE
    if a.convention == ArgConvention.REF:
        var rp = _trim_s(a.ref_prefix)
        if _contains_str(rp, "mut") or _contains_str(rp, "Mut"):
            return ACCESS_MUTABLE
        for pi in range(len(params)):
            if rp == String("[", params[pi].name, "]") or rp == params[pi].name:
                if _contains_str(params[pi].type_name, "Mut"):
                    return ACCESS_MUTABLE
                if _contains_str(params[pi].type_name, "Imm"):
                    return ACCESS_IMMUTABLE
                # Generic `Origin` may be mutable or immutable; expanding `mut`
                # onto an unknown `ref[origin]` is forbidden upstream!
                return ACCESS_IMMUTABLE
        return ACCESS_IMMUTABLE
    return ACCESS_IMMUTABLE


# upstream: Mojo/lib/MojoParser/Signatures.cpp:2931-3109
def validate_accesses_clause(
    hdr_or_type_text: String,
    base_abs_off: UInt32,
    args: List[ArgSig],
    params: List[ParamSig],
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Validate every `__accesses(...)` clause in a `def` header or function type.
    """
    if "__accesses" not in hdr_or_type_text:
        return
    var b = hdr_or_type_text.as_bytes()
    var n = len(b)
    var i = 0
    var seen_paths = List[Tuple[String, UInt32, UInt32]]()
    while i + 10 <= n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted(b, i)
            continue
        var prev_id = i > 0 and _is_ident_cont(b[i - 1])
        if (
            not prev_id
            and StringSpan(unsafe_from_utf8=b[i : i + 10]) == "__accesses"
            and (i + 10 >= n or not _is_ident_cont(b[i + 10]))
        ):
            var open_p = i + 10
            while open_p < n and _is_ws(b[open_p]):
                open_p += 1
            if open_p >= n or b[open_p] != UInt8(ord("(")):
                i += 10
                continue
            var close_p = _find_matching_clause_close(b, open_p)
            if close_p < 0:
                _ = body.emit_error(
                    String("E_ACCESSES_PATH"),
                    String("unclosed '(' in '__accesses' clause"),
                    base_abs_off + UInt32(i),
                    base_abs_off + UInt32(n),
                    line_index,
                )
                return
            var clause_s = base_abs_off + UInt32(i)
            var clause_e = base_abs_off + UInt32(close_p + 1)
            var inner_raw = String(
                StringSpan(unsafe_from_utf8=b[open_p + 1 : close_p])
            )
            var inner = _trim_s(_strip_comments_quote_aware(inner_raw))
            if inner.byte_length() == 0:
                _ = body.emit_error(
                    String("E_ACCESSES_EMPTY"),
                    String(
                        "'__accesses' requires at least one access specifier"
                    ),
                    clause_s,
                    clause_e,
                    line_index,
                )
                i = close_p + 1
                continue
            var parts = _split_top_level_comma(inner_raw)
            var inner_bytes = inner_raw.as_bytes()
            for pi in range(len(parts)):
                var span_trim = _trim_ws_and_comments_span(
                    inner_bytes, parts[pi][1], parts[pi][2]
                )
                if span_trim[1] <= span_trim[0]:
                    continue
                var p_s = base_abs_off + UInt32(open_p + 1 + span_trim[0])
                var p_e = base_abs_off + UInt32(open_p + 1 + span_trim[1])
                var part_raw = String(
                    StringSpan(
                        unsafe_from_utf8=inner_bytes[
                            span_trim[0] : span_trim[1]
                        ]
                    )
                )
                var item = _trim_s(_strip_comments_quote_aware(part_raw))
                if item.byte_length() == 0:
                    continue
                # Quoted experimental access set strings.
                if _starts_with(item, '"') or _starts_with(item, "'"):
                    if (
                        item != '"__unsafe_nested_origins_read_only"'
                        and item != "'__unsafe_nested_origins_read_only'"
                        and item != '"__unsafe_nested_origins_read_none"'
                        and item != "'__unsafe_nested_origins_read_none'"
                    ):
                        var unq = item
                        if item.byte_length() >= 2:
                            unq = String(
                                StringSpan(
                                    unsafe_from_utf8=item.as_bytes()[
                                        1 : item.byte_length() - 1
                                    ]
                                )
                            )
                        _ = body.emit_error(
                            String("E_ACCESSES_UNKNOWN"),
                            String(
                                'unsupported experimental access set "',
                                unq,
                                '"',
                            ),
                            p_s,
                            p_e,
                            line_index,
                        )
                    continue
                var spec_kind = ACCESS_IMMUTABLE
                var path = item
                var ib = item.as_bytes()
                if _starts_with(item, "mut") and len(ib) > 3 and _is_ws(ib[3]):
                    spec_kind = ACCESS_MUTABLE
                    path = _trim(StringSpan(unsafe_from_utf8=ib[4:]))
                elif (
                    _starts_with(item, "imm") and len(ib) > 3 and _is_ws(ib[3])
                ):
                    spec_kind = ACCESS_IMMUTABLE
                    path = _trim(StringSpan(unsafe_from_utf8=ib[4:]))
                elif (
                    _starts_with(item, "read") and len(ib) > 4 and _is_ws(ib[4])
                ):
                    spec_kind = ACCESS_IMMUTABLE
                    path = _trim(StringSpan(unsafe_from_utf8=ib[5:]))
                elif (
                    _starts_with(item, "none") and len(ib) > 4 and _is_ws(ib[4])
                ):
                    spec_kind = ACCESS_NONE_SPEC
                    path = _trim(StringSpan(unsafe_from_utf8=ib[5:]))
                elif (
                    item == "mut"
                    or item == "imm"
                    or item == "read"
                    or item == "none"
                ):
                    _ = body.emit_error(
                        String("E_ACCESSES_PATH"),
                        String(
                            "invalid __accesses entry '",
                            item,
                            "'; expected '<perm> <origin>'",
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue

                if not _is_valid_access_path(path):
                    _ = body.emit_error(
                        String("E_ACCESSES_PATH"),
                        String(
                            "access origin must be a name, field, or element"
                            " path"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue

                if (
                    "AnyOrigin" in path
                    or _ends_with(path, ".subtree")
                    or _contains_str(path, ".origin_union")
                ):
                    _ = body.emit_error(
                        String("E_ACCESSES_FORBIDDEN_ORIGIN"),
                        String(
                            "access specifications may not use AnyOrigin,"
                            " origin unions, subtree origins, or interior"
                            " origins"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue

                # Overlap check against earlier specifiers.
                var overlapped = False
                for si in range(len(seen_paths)):
                    if _paths_overlap(seen_paths[si][0], path):
                        var notes = List[DiagNote]()
                        notes.append(
                            DiagNote(
                                String("previous access specification is here"),
                                _span_of(
                                    body,
                                    line_index,
                                    seen_paths[si][1],
                                    seen_paths[si][2],
                                ),
                            )
                        )
                        _ = body.emit_error(
                            String("E_ACCESSES_OVERLAP"),
                            String("overlapping origin access specifications"),
                            p_s,
                            p_e,
                            line_index,
                            notes=notes,
                        )
                        overlapped = True
                        break
                if not overlapped:
                    seen_paths.append((path, p_s, p_e))

                # Validate against matching argument.
                var root = _access_root_name(path)
                var arg_idx = -1
                for ai in range(len(args)):
                    if args[ai].name == root and _arg_has_explicit_name(
                        args[ai]
                    ):
                        arg_idx = ai
                        break
                if arg_idx < 0:
                    continue
                ref arg = args[arg_idx]
                if arg.is_variadic or arg.variadic_kind.is_variadic():
                    _ = body.emit_error(
                        String("E_ACCESSES_VARIADIC"),
                        String(
                            "variadic arguments and packs cannot have refined"
                            " access specifications"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue
                if (
                    arg.convention == ArgConvention.VAR
                    or arg.convention == ArgConvention.OWNED
                ):
                    _ = body.emit_error(
                        String("E_ACCESSES_VAR"),
                        String(
                            "'var' arguments are always mutable and cannot have"
                            " refined access specifications"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue
                if arg.convention == ArgConvention.OUT:
                    _ = body.emit_error(
                        String("E_ACCESSES_OUT"),
                        String(
                            "'out' arguments cannot have refined access"
                            " specifications"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue
                var def_kind = _default_access_kind_for_arg(arg, params)
                if spec_kind == ACCESS_MUTABLE and def_kind != ACCESS_MUTABLE:
                    _ = body.emit_error(
                        String("E_ACCESSES_EXPAND"),
                        String(
                            "access specification may not expand the argument's"
                            " default access"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
                    continue
                if path == root and spec_kind == def_kind and not overlapped:
                    _ = body.emit_warning(
                        String("W_ACCESSES_REDUNDANT"),
                        String(
                            "access specification is redundant with the"
                            " argument's default access"
                        ),
                        p_s,
                        p_e,
                        line_index,
                    )
            i = close_p + 1
            continue
        i += 1


def _type_may_have_nested_origins(
    type_name: String,
    generic_type_params: Set[String],
    owner_has_nested_origin_param: Bool = False,
) -> Bool:
    """Conservatively return True if `type_name` may carry nested origins."""
    var t = _trim_s(type_name)
    if t.byte_length() == 0:
        return False
    if t == "Self":
        # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:1444-1474
        # `Self` carries the enclosing struct's generic type and origin params.
        return owner_has_nested_origin_param
    if _starts_with(t, "Self."):
        var sub = String(StringSpan(unsafe_from_utf8=t.as_bytes()[5:]))
        if sub in generic_type_params:
            return True
    var head = _strip_type_head(t)
    if head in generic_type_params:
        return True
    if (
        head == "Int"
        or head == "Bool"
        or head == "Float"
        or head == "Float16"
        or head == "Float32"
        or head == "Float64"
        or head == "String"
        or head == "StaticString"
        or head == "None"
        or head == "NoneType"
        or head == "NoNestedOrigins"
    ):
        return False
    if (
        head == "Pointer"
        or head == "UnsafePointer"
        or head == "OpaquePointer"
        or head == "MutOpaquePointer"
        or head == "Span"
        or head == "StringSpan"
        or head == "StringSlice"
        or head == "List"
        or head == "Dict"
        or head == "Optional"
        or head == "Tuple"
        or _contains_str(t, "Origin")
        or _contains_str(t, "mut=")
    ):
        return True
    # Parameterized concrete types with an origin param arg carry nested origins.
    if "[" in t:
        var parts = _split_head_and_bracket_args(t)
        for i in range(len(parts[1])):
            var a = _trim_s(parts[1][i])
            if (
                a in generic_type_params
                or _contains_str(a, "Origin")
                or _contains_str(a, "mut=")
                or a == "o"
            ):
                return True
    return False


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:1425-1483
def check_nested_origins_decorator_no_effect(
    is_read_only: Bool,
    is_read_none: Bool,
    dec_start: UInt32,
    dec_end: UInt32,
    owner_is_trait: Bool,
    owner_params: List[ParamSig],
    sig: DeclSignature,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Warn when `@__unsafe_nested_origins_read_only` / `_read_none` has no nested origins.
    """
    if (not is_read_only and not is_read_none) or owner_is_trait:
        return
    var generic_type_params = Set[String]()
    var owner_has_nested_origin_param = False
    for pi in range(len(owner_params)):
        var pt = _trim_s(owner_params[pi].type_name)
        if _is_singleton_param_type(pt):
            owner_has_nested_origin_param = True
        else:
            generic_type_params.add(owner_params[pi].name)
            if (
                pt == "AnyType"
                or pt == "Copyable"
                or pt == "Movable"
                or pt == "ImplicitlyCopyable"
                or pt == "Equatable"
                or pt == "TrivialRegisterPassable"
                or pt == "RegisterPassable"
                or pt == "Origin"
                or _contains_str(pt, "Origin")
            ):
                owner_has_nested_origin_param = True
    for pi in range(len(sig.params)):
        if not _is_singleton_param_type(sig.params[pi].type_name):
            generic_type_params.add(sig.params[pi].name)
    # Check arguments (note: `ref[o] arg: Int` is a direct ref to Int, NOT a nested origin!).
    for ai in range(len(sig.args)):
        var aty = sig.args[ai].type_name
        if sig.args[ai].name == "self" and aty.byte_length() == 0:
            if owner_has_nested_origin_param:
                return
            continue
        if _type_may_have_nested_origins(
            aty, generic_type_params, owner_has_nested_origin_param
        ):
            return
    if is_read_only:
        _ = body.emit_warning(
            String("W_NESTED_ORIGINS_NO_EFFECT"),
            String(
                "nested-origins read-only decorator has no effect because this"
                " method has no nested origins; remove the decorator"
            ),
            dec_start,
            dec_end,
            line_index,
        )
    elif is_read_none:
        _ = body.emit_warning(
            String("W_NESTED_ORIGINS_NO_EFFECT"),
            String(
                "nested-origins no-access decorator has no effect because this"
                " method has no nested origins; remove the decorator"
            ),
            dec_start,
            dec_end,
            line_index,
        )


# ===-----------------------------------------------------------------------===#
# Slice B: Closure marker properties & partial lambda sig parsing
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2045-2100,2181-2252
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:1675-1698
def compute_closure_props(
    cap_list: ParsedCaptureList,
    captured_names: List[String],
    cap_is_rp: List[Bool],
    cap_is_trivial_rp: List[Bool],
    cap_is_copyable: List[Bool],
    cap_is_ic: List[Bool],
    cap_is_device_passable: List[Bool],
) -> ClosureProps:
    """Compute wrapper marker traits (`RP`, `TrivialRP`, `Copyable`, `ImplicitlyCopyable`, `DevicePassable`).
    """
    var props = ClosureProps()
    for i in range(len(captured_names)):
        var nm = captured_names[i]
        var conv = cap_list.effective_conv_for(nm)
        if conv == CAP_CONV_NONE:
            conv = CAP_CONV_IMM
        props.has_any_runtime_capture = True
        var is_by_ref = (
            conv == CAP_CONV_IMM or conv == CAP_CONV_MUT or conv == CAP_CONV_REF
        )
        if is_by_ref:
            props.has_by_ref_capture = True
            props.is_device_passable = False
            # Host pointer capture stays RP/TrivialRP? Wait: upstream marks
            # by-ref captures non-DevicePassable (`MOCO-4045`).
        if conv == CAP_CONV_MUT:
            props.self_conv = CLOSURE_CONV_MUT
        if not cap_is_rp[i]:
            props.is_rp = False
            props.is_trivial_rp = False
            props.is_device_passable = False
        elif not cap_is_trivial_rp[i]:
            props.is_trivial_rp = False
            props.is_device_passable = False
        if not cap_is_device_passable[i]:
            props.is_device_passable = False
        # DeclResolution.cpp:1675-1698: only move/unspecified captures restrict copyability.
        if conv == CAP_CONV_MOVE or conv == CAP_CONV_UNSPECIFIED:
            if not cap_is_copyable[i]:
                props.is_copyable = False
                props.is_implicitly_copyable = False
            elif not cap_is_ic[i]:
                props.is_implicitly_copyable = False
    return props^


# ===-----------------------------------------------------------------------===#
# Slice C: Access subtyping, closure convention rebind & `matchFunctionTypes`
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:1908-1915
def can_rebind_closure_convention(src_conv: UInt8, tgt_conv: UInt8) -> Bool:
    """Strict closure `self` convention equality (`def() -> Int` != `def() imm -> Int`).
    """
    var s = CLOSURE_CONV_MUT if src_conv == CLOSURE_CONV_NONE else src_conv
    var t = CLOSURE_CONV_MUT if tgt_conv == CLOSURE_CONV_NONE else tgt_conv
    return s == t


def _effective_arg_access_entries(
    sig: FnTypeSig, arg_idx: Int
) -> List[Tuple[UInt8, String]]:
    """Return `(access_kind, field_suffix)` entries governing `sig.args[arg_idx]`.
    """
    var out = List[Tuple[UInt8, String]]()
    if arg_idx < 0 or arg_idx >= len(sig.args):
        return out^
    ref a = sig.args[arg_idx]
    var aname = a.name if _arg_has_explicit_name(a) else String("")
    if aname.byte_length() > 0:
        for i in range(len(sig.accesses)):
            ref ac = sig.accesses[i]
            if ac.kind == ACCESS_STRING:
                continue
            var root = _access_root_name(ac.origin_name)
            if root == aname:
                var suffix = String("")
                if ac.origin_name.byte_length() > aname.byte_length():
                    suffix = String(
                        StringSpan(
                            unsafe_from_utf8=ac.origin_name.as_bytes()[
                                aname.byte_length() :
                            ]
                        )
                    )
                out.append((ac.kind, suffix))
    if len(out) == 0:
        out.append((_default_access_kind_for_arg(a, sig.params), String("")))
    return out^


def _access_kind_allows(actual_kind: UInt8, expected_kind: UInt8) -> Bool:
    if expected_kind == ACCESS_MUTABLE:
        return True
    if expected_kind == ACCESS_IMMUTABLE:
        return (
            actual_kind == ACCESS_IMMUTABLE or actual_kind == ACCESS_NONE_SPEC
        )
    if expected_kind == ACCESS_NONE_SPEC:
        return actual_kind == ACCESS_NONE_SPEC
    return True


def _suffix_covered_by(sub: String, sup: String) -> Bool:
    if sup.byte_length() == 0:
        return True
    if sub == sup:
        return True
    if _starts_with(sub, sup):
        var sb = sub.as_bytes()
        var spb = sup.as_bytes()
        if len(sb) > len(spb) and (
            sb[len(spb)] == UInt8(ord(".")) or sb[len(spb)] == UInt8(ord("["))
        ):
            return True
    return False


# upstream: Mojo/lib/LITDialect/LITUtils.cpp:448-496
def are_argument_accesses_subtype(
    actual_sig: FnTypeSig,
    actual_idx: Int,
    expected_sig: FnTypeSig,
    expected_idx: Int,
) -> Bool:
    """Return True if actual arg's `__accesses` are permitted by expected arg's `__accesses`.
    """
    var act_entries = _effective_arg_access_entries(actual_sig, actual_idx)
    var exp_entries = _effective_arg_access_entries(expected_sig, expected_idx)
    # Every actual access `(ak, asuf)` must be covered by some expected entry
    # whose kind permits `ak` (if actual accesses whole object `""` while expected
    # only lists field `.x`, NOT a subtype!).
    for ai in range(len(act_entries)):
        var ak = act_entries[ai][0]
        var asuf = act_entries[ai][1]
        if ak == ACCESS_NONE_SPEC:
            continue
        var covered = False
        for ei in range(len(exp_entries)):
            var ek = exp_entries[ei][0]
            var esuf = exp_entries[ei][1]
            if _suffix_covered_by(asuf, esuf) and _access_kind_allows(ak, ek):
                covered = True
                break
        if not covered:
            return False
    return True


def _canonicalize_type_with_param_map(
    t: String,
    param_map: Dict[String, String],
) -> String:
    var s = _trim_s(t)
    if s.byte_length() == 0:
        return String("")
    if case .some(mapped) = param_map.find(s):
        return mapped
    if "[" not in s:
        return s^
    var parts = _split_head_and_bracket_args(s)
    var out = parts[0]
    if case .some(hm) = param_map.find(parts[0]):
        out = hm
    out.write("[")
    for i in range(len(parts[1])):
        if i > 0:
            out.write(", ")
        out.write(_canonicalize_type_with_param_map(parts[1][i], param_map))
    out.write("]")
    return out^


def _canonicalize_dtype_shorthand(s: String) -> String:
    if _starts_with(s, "DType."):
        return String(StringSpan(unsafe_from_utf8=s.as_bytes()[5:]))
    if s == "Byte":
        return String(".uint8")
    return s


def _types_match_with_alpha(
    act_t: String,
    exp_t: String,
    act_map: Dict[String, String],
    exp_map: Dict[String, String],
) -> Bool:
    var ca = _canonicalize_dtype_shorthand(
        _canonicalize_type_with_param_map(act_t, act_map)
    )
    var ce = _canonicalize_dtype_shorthand(
        _canonicalize_type_with_param_map(exp_t, exp_map)
    )
    if ca == ce:
        return True
    if (ca == "None" and ce == "NoneType") or (
        ca == "NoneType" and ce == "None"
    ):
        return True
    if "[" in ca and "[" in ce:
        var pa = _split_head_and_bracket_args(ca)
        var pe = _split_head_and_bracket_args(ce)
        if pa[0] == pe[0] and len(pa[1]) == len(pe[1]):
            var all_ok = True
            for i in range(len(pa[1])):
                if not _types_match_with_alpha(
                    pa[1][i],
                    pe[1][i],
                    Dict[String, String](),
                    Dict[String, String](),
                ):
                    all_ok = False
                    break
            if all_ok:
                return True
    return False


def _conv_label(c: ArgConvention) -> StaticString:
    if c == ArgConvention.MUT or c == ArgConvention.MUT_REF:
        return "mut"
    if c == ArgConvention.VAR or c == ArgConvention.OWNED:
        return "var"
    if c == ArgConvention.OUT:
        return "out"
    if c == ArgConvention.DEINIT:
        return "deinit"
    if c == ArgConvention.REF:
        return "ref"
    return "imm"


def _extract_typelist_elem_trait(param_type: String) -> Tuple[Bool, String]:
    """Extract `T` from `TypeList[Trait=T, ...]` or `*T`."""
    var pt = _trim_s(param_type)
    if _starts_with(pt, "TypeList[") and _ends_with(pt, "]"):
        var inner = String(
            StringSpan(unsafe_from_utf8=pt.as_bytes()[9 : pt.byte_length() - 1])
        )
        var parts = _split_top_level_comma(inner)
        for i in range(len(parts)):
            var p = _trim_s(parts[i][0])
            if _starts_with(p, "Trait="):
                return (
                    True,
                    _trim(StringSpan(unsafe_from_utf8=p.as_bytes()[6:])),
                )
            if p != "...":
                return (True, p)
    return (False, pt)


def _norm_conv(c: ArgConvention) -> ArgConvention:
    if c == ArgConvention.IMM_REF:
        return ArgConvention.READ
    if c == ArgConvention.MUT_REF:
        return ArgConvention.MUT
    if c == ArgConvention.OWNED:
        return ArgConvention.VAR
    return c


def _has_lossy_mojoc_param_token(t: String) -> Bool:
    return "_mlir_origin" in t


def _strip_single_digit_suffix_match(e_ty: String, param_name: String) -> Bool:
    var eb = e_ty.as_bytes()
    var pb = param_name.as_bytes()
    if len(eb) != len(pb) + 1 or len(pb) == 0:
        return False
    for i in range(len(pb)):
        if eb[i] != pb[i]:
            return False
    var last = eb[len(pb)]
    return last >= UInt8(ord("0")) and last <= UInt8(ord("9"))


# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:306-792
def match_fn_type_sigs(
    actual: FnTypeSig,
    expected: FnTypeSig,
    is_partially_typed: Bool = False,
    check_closure_conv: Bool = False,
    trait_checker_known: Bool = False,
    var_elem_conforms: Optional[List[Bool]] = None,
    param_subtrait_ok: Bool = True,
    allow_return_convert: Bool = False,
    wildcard_params: Optional[Set[String]] = None,
    exp_convs_unknown: Bool = False,
) -> FnMatchResult:
    """Compare `actual` against `expected` matching upstream `ParamMatcher::matchFunctionTypes`.
    """
    # Build positional alpha-renaming maps for generic params (`w` vs `n`).
    var act_map = Dict[String, String]()
    var exp_map = Dict[String, String]()
    var exp_has_pack_param = False
    var exp_pack_param_name = String("")
    var exp_pack_trait = String("")
    for pi in range(len(expected.params)):
        ref ep = expected.params[pi]
        var e_is_typelist = _starts_with(_trim_s(ep.type_name), "TypeList[")
        if ep.is_variadic or e_is_typelist:
            exp_has_pack_param = True
            exp_pack_param_name = ep.name
            var tl = _extract_typelist_elem_trait(ep.type_name)
            exp_pack_trait = tl[1]

    # Check variadic pack parameter mismatches for partially typed lambdas (`lambda [T](*x)`).
    if (
        is_partially_typed
        and len(actual.params) > 0
        and len(expected.params) > 0
    ):
        if len(actual.params) == len(expected.params):
            for pi in range(len(expected.params)):
                var e_is_pack = expected.params[pi].is_variadic or _starts_with(
                    _trim_s(expected.params[pi].type_name), "TypeList["
                )
                var a_is_pack = actual.params[pi].is_variadic
                if e_is_pack and not a_is_pack:
                    return FnMatchResult(
                        False,
                        False,
                        String(
                            "compile-time parameter '",
                            actual.params[pi].name,
                            "' must be variadic",
                        ),
                    )
    elif len(actual.params) > 0 and len(expected.params) == 0:
        return FnMatchResult(
            False,
            False,
            String(
                "compile-time parameter '",
                actual.params[0].name,
                "' has no match in the expected type",
            ),
        )
    elif (
        len(actual.params) > 0
        and exp_has_pack_param
        and len(expected.params) == 1
    ):
        # `issue3_compile[issue3_device_func_unusedT]` — concrete pack cannot absorb `[T: AnyType]`.
        var a_has_matching_pack = (
            len(actual.params) == 1 and actual.params[0].is_variadic
        )
        if not a_has_matching_pack:
            return FnMatchResult(
                False,
                False,
                String(
                    "compile-time parameter '",
                    actual.params[0].name,
                    "' has no match in the expected type",
                ),
            )
    elif len(actual.params) == len(expected.params):
        for pi in range(len(expected.params)):
            var canon = String(t"__tparam_{pi}")
            act_map[actual.params[pi].name] = canon
            exp_map[expected.params[pi].name] = canon
            if exp_convs_unknown:
                # `std.mojoc` lowering occasionally emits disambiguated param refs (e.g. `T1` for `T`).
                exp_map[String(expected.params[pi].name, "1")] = canon
                exp_map[String("_mlir_origin")] = canon

    # `raises` compatibility (cannot pass raising fn to non-raising expected fn).
    if not is_partially_typed:
        if actual.raises and not expected.raises:
            return FnMatchResult(
                False, False, String("function must not be 'raises'")
            )
        # ABI compatibility.
        if expected.abi_kind == ABI_C and actual.abi_kind != ABI_C:
            return FnMatchResult(
                False, False, String("function must be 'abi(\"C\")'")
            )
        if expected.abi_kind != ABI_C and actual.abi_kind == ABI_C:
            return FnMatchResult(
                False, False, String("function must not be 'abi(\"C\")'")
            )
        # Nested-origins compatibility (D3-F direct errors).
        if (
            expected.nested_origin_access == NESTED_ORIGINS_READ_ONLY
            and actual.nested_origin_access == NESTED_ORIGINS_UNRESTRICTED
        ):
            return FnMatchResult(
                False, False, String("function may mutate nested origins"), True
            )
        if (
            expected.nested_origin_access == NESTED_ORIGINS_READ_NONE
            and actual.nested_origin_access != NESTED_ORIGINS_READ_NONE
        ):
            return FnMatchResult(
                False, False, String("function may access nested origins"), True
            )

    # `**kwargs` presence check.
    var exp_has_kw = len(expected.args) > 0 and (
        expected.args[len(expected.args) - 1].variadic_kind
        == VariadicKind.KW_VARARG
    )
    var act_has_kw = len(actual.args) > 0 and (
        actual.args[len(actual.args) - 1].variadic_kind
        == VariadicKind.KW_VARARG
    )
    if exp_has_kw and not act_has_kw:
        return FnMatchResult(
            False, False, String("function must take a '**kwargs' argument")
        )
    if act_has_kw and not exp_has_kw:
        return FnMatchResult(
            False, False, String("function must not take a '**kwargs' argument")
        )

    # Count non-kwargs arguments.
    var exp_n = len(expected.args) - (1 if exp_has_kw else 0)
    var act_n = len(actual.args) - (1 if act_has_kw else 0)
    var exp_has_pack_arg = exp_n > 0 and (
        expected.args[exp_n - 1].variadic_kind == VariadicKind.PACK_VARARG
    )
    var exp_has_pos_va = exp_n > 0 and (
        expected.args[exp_n - 1].variadic_kind == VariadicKind.POS_VARARG
    )
    var exp_fixed = exp_n - (1 if (exp_has_pack_arg or exp_has_pos_va) else 0)

    # For partially typed lambdas, require exact positional variadic kind alignment first.
    if is_partially_typed and exp_n == act_n:
        for i in range(exp_n):
            ref ea = expected.args[i]
            ref aa = actual.args[i]
            if (
                ea.variadic_kind == VariadicKind.POS_VARARG
                and aa.variadic_kind == VariadicKind.NONE
            ):
                return FnMatchResult(
                    False,
                    False,
                    String("argument '", aa.name, "' must be variadic"),
                )
            if (
                ea.variadic_kind == VariadicKind.PACK_VARARG
                and aa.variadic_kind == VariadicKind.NONE
            ):
                return FnMatchResult(
                    False,
                    False,
                    String("argument '", aa.name, "' must be a variadic pack"),
                )
            if (
                ea.variadic_kind == VariadicKind.NONE
                and aa.variadic_kind != VariadicKind.NONE
            ):
                return FnMatchResult(
                    False,
                    False,
                    String("argument '", aa.name, "' must not be variadic"),
                )

    # Arity check.
    if exp_has_pack_arg:
        if act_n < exp_fixed:
            return FnMatchResult(
                False,
                False,
                String(
                    "expected at least ",
                    String(exp_fixed),
                    " arguments, found ",
                    String(act_n),
                ),
            )
    elif exp_has_pos_va:
        if act_n < exp_fixed:
            return FnMatchResult(
                False,
                False,
                String(
                    "expected at least ",
                    String(exp_fixed),
                    " arguments, found ",
                    String(act_n),
                ),
            )
    else:
        if act_n != exp_n:
            return FnMatchResult(
                False,
                False,
                String(
                    "expected ",
                    String(exp_n),
                    " arguments, found ",
                    String(act_n),
                ),
            )

    # Compare fixed arguments.
    var fixed_check = min(
        act_n, exp_fixed if (exp_has_pack_arg or exp_has_pos_va) else exp_n
    )
    for i in range(fixed_check):
        ref aa = actual.args[i]
        ref ea = expected.args[i]
        var a_conv = _norm_conv(aa.convention)
        var e_conv = _norm_conv(ea.convention)
        # Allow immutable/read-only actual arg where caller permits `mut`
        # (upstream TTSMFS `muttoimm` thunk); keep rejecting `mut -> imm` and `var`.
        var conv_ok = a_conv == e_conv or (
            a_conv == ArgConvention.READ and e_conv == ArgConvention.MUT
        )
        if (
            not conv_ok
            and not exp_convs_unknown
            and not (is_partially_typed and not aa.has_explicit_conv)
        ):
            var aname = aa.name if aa.name.byte_length() > 0 else ea.name
            return FnMatchResult(
                False,
                False,
                String(
                    "argument '",
                    aname,
                    "': expected '",
                    _conv_label(e_conv),
                    "' convention, found '",
                    _conv_label(a_conv),
                    "'",
                ),
            )
        if ea.passing_kind == PassingKind.KW_ONLY:
            if (
                _arg_has_explicit_name(ea)
                and _arg_has_explicit_name(aa)
                and aa.name != ea.name
            ):
                return FnMatchResult(
                    False,
                    False,
                    String(
                        "expected keyword-only argument '",
                        ea.name,
                        "', found '",
                        aa.name,
                        "'",
                    ),
                )
        if not is_partially_typed:
            if not are_argument_accesses_subtype(actual, i, expected, i):
                var aname = ea.name if _arg_has_explicit_name(ea) else aa.name
                return FnMatchResult(
                    False,
                    False,
                    String(
                        (
                            "function may exceed the permitted accesses for"
                            " argument '"
                        ),
                        aname,
                        "'",
                    ),
                    True,
                )
            var a_ty = _arg_eff_type(aa)
            var e_ty = _arg_eff_type(ea)
            var is_wild = False
            if exp_convs_unknown and _has_lossy_mojoc_param_token(e_ty):
                is_wild = True
            if not is_wild and exp_convs_unknown:
                for pi_s in range(len(expected.params)):
                    if _strip_single_digit_suffix_match(
                        e_ty, expected.params[pi_s].name
                    ):
                        is_wild = True
                        break
            if not is_wild and wildcard_params:
                if e_ty in wildcard_params.value():
                    is_wild = True
                elif _strip_type_head(e_ty) in wildcard_params.value():
                    is_wild = True
                else:
                    for wk in wildcard_params.value():
                        if _contains_ident_token(e_ty, wk):
                            is_wild = True
                            break
            if not is_wild and not _types_match_with_alpha(
                a_ty, e_ty, act_map, exp_map
            ):
                return FnMatchResult(False, False, String("type mismatch"))
            if not param_subtrait_ok:
                return FnMatchResult(False, False, String("trait mismatch"))

    # Collect trailing args into expected variadic pack (`*args: *ArgTypes`).
    var res = FnMatchResult(True)
    if exp_has_pack_arg and act_n >= exp_fixed:
        var elem_idx = 0
        for i in range(exp_fixed, act_n):
            ref aa = actual.args[i]
            var a_ty = _arg_eff_type(aa)
            if a_ty.byte_length() > 0:
                res.inferred_pack_elems.append(a_ty)
            if var_elem_conforms:
                ref vec = var_elem_conforms.value()
                if elem_idx < len(vec) and not vec[elem_idx]:
                    var disp_trait = format_variadic_elem_type(exp_pack_trait)
                    return FnMatchResult(
                        False,
                        False,
                        String(
                            "argument '",
                            aa.name,
                            "' of type '",
                            a_ty,
                            "' does not match variadic element type '",
                            disp_trait,
                            "'",
                        ),
                    )
            elif (
                aa.variadic_kind == VariadicKind.PACK_VARARG
                or aa.variadic_kind == VariadicKind.POS_VARARG
            ) and is_partially_typed:
                if _norm_conv(aa.convention) != _norm_conv(
                    expected.args[exp_n - 1].convention
                ):
                    return FnMatchResult(
                        False,
                        False,
                        String(
                            "argument '",
                            aa.name,
                            "': expected '",
                            _conv_label(
                                _norm_conv(expected.args[exp_n - 1].convention)
                            ),
                            "' convention, found '",
                            _conv_label(_norm_conv(aa.convention)),
                            "'",
                        ),
                    )
            elem_idx += 1
    elif exp_has_pos_va and is_partially_typed and act_n > exp_fixed:
        ref aa = actual.args[exp_fixed]
        ref ea = expected.args[exp_fixed]
        if _norm_conv(aa.convention) != _norm_conv(ea.convention):
            return FnMatchResult(
                False,
                False,
                String(
                    "argument '",
                    aa.name,
                    "': expected '",
                    _conv_label(_norm_conv(ea.convention)),
                    "' convention, found '",
                    _conv_label(_norm_conv(aa.convention)),
                    "'",
                ),
            )

    # Return type match (skip for partially typed lambdas without explicit return).
    if not is_partially_typed or actual.has_explicit_return:
        var ar = _normalize_fn_ret(actual.return_type)
        var er = _normalize_fn_ret(expected.return_type)
        var ret_wild = False
        if exp_convs_unknown and _has_lossy_mojoc_param_token(er):
            ret_wild = True
        if not ret_wild and wildcard_params:
            if er in wildcard_params.value():
                ret_wild = True
            else:
                for wk in wildcard_params.value():
                    if _contains_ident_token(er, wk):
                        ret_wild = True
                        break
        if not ret_wild and not _types_match_with_alpha(
            ar, er, act_map, exp_map
        ):
            if allow_return_convert:
                var ar_clean = ar
                if _starts_with(ar_clean, "ref["):
                    var rc = _find_matching(
                        ar_clean.as_bytes(), 3, UInt8(ord("[")), UInt8(ord("]"))
                    )
                    if rc >= 0:
                        var tmp_ac = _trim(
                            StringSpan(
                                unsafe_from_utf8=ar_clean.as_bytes()[rc + 1 :]
                            )
                        )
                        ar_clean = tmp_ac^
                elif _starts_with(ar_clean, "ref "):
                    var tmp_ac2 = _trim(
                        StringSpan(unsafe_from_utf8=ar_clean.as_bytes()[4:])
                    )
                    ar_clean = tmp_ac2^
                var ok_ret = _types_match_with_alpha(
                    ar_clean, er, act_map, exp_map
                )
                if (
                    not ok_ret
                    and (ar_clean == "Int" or ar_clean == "IntLiteral")
                    and (er == "Float32" or er == "Float64" or er == "Float16")
                ):
                    ok_ret = True
                if not ok_ret:
                    return FnMatchResult(
                        False, False, String("return type mismatch")
                    )
            else:
                return FnMatchResult(
                    False, False, String("return type mismatch")
                )

    # Closure `self` convention rebind check.
    if check_closure_conv and not expected.is_thin:
        if not can_rebind_closure_convention(
            actual.closure_convention, expected.closure_convention
        ):
            return FnMatchResult(
                False, False, String("closure convention mismatch")
            )

    _ = trait_checker_known
    _ = exp_pack_param_name
    return res^


# ===-----------------------------------------------------------------------===#
# Slice C: Diagnostic formatters & explicit fn-trait helpers
# ===-----------------------------------------------------------------------===#


def is_explicit_fn_trait_str(raw_trait: String) -> Bool:
    var t = _trim_s(raw_trait)
    if (
        _starts_with(t, "def(")
        or _starts_with(t, "def[")
        or _starts_with(t, "def (")
        or _starts_with(t, "def [")
        or _starts_with(t, "fn(")
        or _starts_with(t, "fn[")
        or _starts_with(t, "fn (")
        or _starts_with(t, "fn [")
    ):
        return True
    if _starts_with(t, "Some["):
        if case .some(_) = parse_fn_type_sig(t):
            return True
    return False


def format_fn_trait_with_extras(sig: FnTypeSig) -> String:
    """Print `def(...) -> R` followed by ` & ExtraTrait` (matching `unified_closures_diags.mojo:360`).
    """
    var out = print_fn_type_sig(sig, include_name=False)
    for i in range(len(sig.extra_intersection_traits)):
        out.write(" & ", sig.extra_intersection_traits[i])
    return out^


def format_fn_param_mismatch(
    call_name: String,
    param_name: String,
    expected_str: String,
    actual_str: String,
) -> String:
    return String(
        "invalid call to '",
        call_name,
        "': '",
        call_name,
        "' parameter '",
        param_name,
        "' has '",
        expected_str,
        "' type, but value has type '",
        actual_str,
        "'",
    )


def format_fn_arg_cannot_convert(
    call_name: String,
    arg_name: String,
    actual_str: String,
    expected_str: String,
    reason: String,
) -> String:
    if actual_str == "lambda expression":
        return String(
            "invalid call to '",
            call_name,
            "': value passed to '",
            arg_name,
            "' cannot be converted from lambda expression to '",
            expected_str,
            "', ",
            reason,
        )
    return String(
        "invalid call to '",
        call_name,
        "': value passed to '",
        arg_name,
        "' cannot be converted from '",
        actual_str,
        "' to '",
        expected_str,
        "', ",
        reason,
    )


def format_fn_does_not_conform(
    call_name: String,
    arg_name: String,
    actual_str: String,
    param_name: String,
    trait_str: String,
) -> String:
    return String(
        "invalid call to '",
        call_name,
        "': value passed to '",
        arg_name,
        "' cannot be converted from '",
        actual_str,
        "' to '",
        param_name,
        "', argument type '",
        actual_str,
        "' does not conform to trait '",
        trait_str,
        "'",
    )


def parse_conforms_to_marker_where(
    where_text: String,
) -> Tuple[Bool, String, String]:
    """Parse `conforms_to(Param, MarkerTrait)` for D3 Test 2 (`closure_marker_conformance_refinement_diags`).
    """
    var t = _trim_s(where_text)
    if not _starts_with(t, "conforms_to(") or not _ends_with(t, ")"):
        return (False, String(""), String(""))
    var inner = String(
        StringSpan(unsafe_from_utf8=t.as_bytes()[12 : t.byte_length() - 1])
    )
    var parts = _split_top_level_comma(inner)
    if len(parts) != 2:
        return (False, String(""), String(""))
    var subj = _trim_s(parts[0][0])
    var tr = _trim_s(parts[1][0])
    if subj.byte_length() == 0 or tr.byte_length() == 0:
        return (False, String(""), String(""))
    return (True, subj^, tr^)


def fn_method_sig_for_diag(
    sig: DeclSignature,
    struct_display_name: String,
    include_arg_names: Bool = True,
) -> FnTypeSig:
    """Convert a struct method `DeclSignature` to a printable `FnTypeSig` substituting `Self`.
    """
    var fs = FnTypeSig.from_decl_signature(
        sig, is_thin=True, include_name=False
    )
    for i in range(len(fs.args)):
        var t = _trim_s(fs.args[i].type_name)
        if fs.args[i].name == "self" and (t.byte_length() == 0 or t == "Self"):
            fs.args[i].type_name = struct_display_name
        elif t == "Self":
            fs.args[i].type_name = struct_display_name
    if fs.return_type == "Self":
        fs.return_type = struct_display_name
    if not include_arg_names:
        for i in range(len(fs.args)):
            if fs.args[i].type_name.byte_length() == 0:
                fs.args[i].type_name = fs.args[i].name
            fs.args[i].name = String("")
    return fs^


def expected_call_sig_from_fn_trait(
    trait_sig: FnTypeSig,
    struct_display_name: String,
) -> FnTypeSig:
    """Prepend unnamed `struct_display_name` as `self` arg for `__call__` diagnostics.
    """
    var out = FnTypeSig()
    out.is_thin = True
    out.raises = trait_sig.raises
    out.raises_type = trait_sig.raises_type
    out.return_type = trait_sig.return_type
    out.has_explicit_return = trait_sig.has_explicit_return
    out.nested_origin_access = trait_sig.nested_origin_access
    out.accesses = trait_sig.accesses.copy()
    out.args.append(ArgSig(String(""), struct_display_name))
    for i in range(len(trait_sig.args)):
        var a = trait_sig.args[i].copy()
        var ty = _arg_eff_type(a)
        a.name = String("")
        a.type_name = ty
        out.args.append(a^)
    return out^


def check_explicit_fn_trait_conformance(
    struct_name: String,
    struct_display_name: String,
    raw_trait: String,
    call_methods: List[DeclSignature],
    decl_start: UInt32,
    decl_end: UInt32,
    method_spans: List[Tuple[UInt32, UInt32]],
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Validate explicit `struct S(def[...](...) -> ...)` (`__call__` presence & signature).

    # upstream: Mojo/lib/MojoParser/Traits.cpp:379-380,530-554,801-812
    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:1241-1255
    """
    var opt_sig = parse_fn_type_sig(raw_trait)
    if not opt_sig:
        return True
    var trait_sig = opt_sig.value().copy()
    var disp_trait = _trim_s(raw_trait)
    # Normalize `def(Int)` -> `def(Int) -> None` only if already written; preserve raw_trait!
    if len(call_methods) == 0:
        var notes = List[DiagNote]()
        notes.append(
            DiagNote(
                String("required function '__call__' is not implemented"),
                _span_of(body, line_index, decl_start, decl_end),
            )
        )
        _ = body.emit_error(
            String("E_TRAIT_CONFORMANCE"),
            String(
                "'",
                struct_display_name,
                "' does not implement all requirements for '",
                disp_trait,
                "'",
            ),
            decl_start,
            decl_end,
            line_index,
            notes=notes,
        )
        return False

    var disp_parts = _split_head_and_bracket_args(struct_display_name)
    var struct_param_names = Set[String]()
    for spi in range(len(disp_parts[1])):
        var spn = _trim_s(disp_parts[1][spi])
        if _is_plain_ident(spn):
            struct_param_names.add(spn)
    var exp_call = expected_call_sig_from_fn_trait(
        trait_sig, struct_display_name
    )
    for mi in range(len(call_methods)):
        var act_call = fn_method_sig_for_diag(
            call_methods[mi], struct_display_name, True
        )
        # Match ignoring `self` at index 0.
        var act_no_self = FnTypeSig()
        act_no_self.params = act_call.params.copy()
        act_no_self.return_type = act_call.return_type
        if _starts_with(act_no_self.return_type, "Self."):
            var r_sub = String(
                StringSpan(
                    unsafe_from_utf8=act_no_self.return_type.as_bytes()[5:]
                )
            )
            if r_sub in struct_param_names:
                act_no_self.return_type = r_sub
        act_no_self.has_explicit_return = act_call.has_explicit_return
        act_no_self.raises = act_call.raises
        act_no_self.raises_type = act_call.raises_type
        act_no_self.nested_origin_access = act_call.nested_origin_access
        act_no_self.accesses = act_call.accesses.copy()
        act_no_self.is_thin = True
        for ai in range(1, len(act_call.args)):
            var aa = act_call.args[ai].copy()
            if _starts_with(aa.type_name, "Self."):
                var a_sub = String(
                    StringSpan(unsafe_from_utf8=aa.type_name.as_bytes()[5:])
                )
                if a_sub in struct_param_names:
                    aa.type_name = a_sub
            act_no_self.args.append(aa^)
        var mr = match_fn_type_sigs(act_no_self, trait_sig, False, False)
        if mr.matched:
            return True

    var exp_str = print_fn_type_sig(
        exp_call, include_name=False, include_arg_names=False
    )
    var notes = List[DiagNote]()
    notes.append(
        DiagNote(
            String("no '__call__' candidates have type '", exp_str, "'"),
            _span_of(body, line_index, decl_start, decl_end),
        )
    )
    for mi in range(len(call_methods)):
        var cand_sig = fn_method_sig_for_diag(
            call_methods[mi], struct_display_name, True
        )
        var cand_str = print_fn_type_sig(
            cand_sig, include_name=False, include_arg_names=True
        )
        var ms = method_spans[mi][0] if mi < len(method_spans) else decl_start
        var me = method_spans[mi][1] if mi < len(method_spans) else decl_end
        notes.append(
            DiagNote(
                String("candidate declared here with type '", cand_str, "'"),
                _span_of(body, line_index, ms, me),
            )
        )
    _ = body.emit_error(
        String("E_TRAIT_CONFORMANCE"),
        String(
            "'",
            struct_display_name,
            "' does not implement all requirements for '",
            disp_trait,
            "'",
        ),
        decl_start,
        decl_end,
        line_index,
        notes=notes,
    )
    _ = struct_name
    return False


# upstream: Mojo/lib/MojoParser/ParserExprs.cpp:1507-1556
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:251-310
def parse_partial_lambda_sig(raw_hdr_text: String) -> Optional[FnTypeSig]:
    """Parse a partially typed `lambda [params](args) {caps} [-> Ret]` header via `parse_fn_type_sig`.
    """
    var s = _trim_s(raw_hdr_text)
    if not _starts_with(s, "lambda"):
        return None
    var rest = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[6:]))
    var rb = rest.as_bytes()
    var rn = len(rb)
    # Bare `lambda x, y:` without parens -> wrap in `(...)`.
    var i = 0
    if i < rn and rb[i] == UInt8(ord("[")):
        var cb = _find_matching(rb, i, UInt8(ord("[")), UInt8(ord("]")))
        if cb >= 0:
            i = cb + 1
            while i < rn and _is_ws(rb[i]):
                i += 1
    var def_str: String
    if i < rn and rb[i] == UInt8(ord("(")):
        def_str = String("def", rest)
    else:
        # Split bare arg list at top-level `->` or `{` (`lambda x -> Int`, `lambda x, {}`).
        var arg_end = rn
        var pd = 0
        var bd = 0
        var j = 0
        while j < rn:
            var c = rb[j]
            if c == UInt8(ord("(")):
                pd += 1
            elif c == UInt8(ord(")")) and pd > 0:
                pd -= 1
            elif c == UInt8(ord("[")):
                bd += 1
            elif c == UInt8(ord("]")) and bd > 0:
                bd -= 1
            elif pd == 0 and bd == 0:
                if c == UInt8(ord("{")):
                    arg_end = j
                    break
                if (
                    c == UInt8(ord("-"))
                    and j + 1 < rn
                    and rb[j + 1] == UInt8(ord(">"))
                ):
                    arg_end = j
                    break
            j += 1
        var args_part = _trim(StringSpan(unsafe_from_utf8=rb[0:arg_end]))
        var tail_part = _trim(StringSpan(unsafe_from_utf8=rb[arg_end:rn]))
        def_str = String("def(", args_part, ") ", tail_part)
    var parsed = parse_fn_type_sig(def_str)
    if parsed:
        var out = parsed.value().copy()
        out.is_partial = True
        # Record whether each lambda argument explicitly wrote a convention keyword.
        var db = def_str.as_bytes()
        var dn = len(db)
        var lp = -1
        for k in range(dn):
            if db[k] == UInt8(ord("(")):
                lp = k
                break
        if lp >= 0:
            var rp = _find_matching(db, lp, UInt8(ord("(")), UInt8(ord(")")))
            if rp > lp:
                var inner_a = String(
                    StringSpan(unsafe_from_utf8=db[lp + 1 : rp])
                )
                var asegs = _split_top_level_comma(inner_a)
                for ai in range(min(len(out.args), len(asegs))):
                    var seg_t = _trim_s(asegs[ai][0])
                    var has_kw = (
                        _starts_with(seg_t, "imm ")
                        or _starts_with(seg_t, "mut ")
                        or _starts_with(seg_t, "var ")
                        or _starts_with(seg_t, "read ")
                        or _starts_with(seg_t, "deinit ")
                        or _starts_with(seg_t, "ref ")
                        or _starts_with(seg_t, "ref[")
                        or _starts_with(seg_t, "out ")
                    )
                    out.args[ai].has_explicit_conv = has_kw
        return out^
    return None
