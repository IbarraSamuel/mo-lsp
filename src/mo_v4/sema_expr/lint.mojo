"""Opt-in stability marker (`@deprecated`/`@unavailable`/`@stable`) and docstring lints.

Layer: `mo_v4.sema_expr`. Disabled by default (`enable_lints: Bool = False`) so
semantic checking never produces unrequested style/deprecation noise.

# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp
# upstream: Mojo/lib/MojoParser/DocString.cpp
"""

from std.collections import List, Optional

from mo_v4.base import DiagNote, FileLineIndex, Severity, TextSpan
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from mo_v4.sema_expr.typed_body import TypedBody


struct LintConfig(Copyable, Movable):
    """Opt-in configuration for stability markers and docstring diagnostics."""

    var enable_lints: Bool
    var check_deprecated: Bool
    var check_unavailable: Bool
    var check_unstable: Bool
    var check_docstrings: Bool
    var ignored_deprecations: List[String]

    def __init__(
        out self,
        enable_lints: Bool = False,
        check_deprecated: Bool = True,
        check_unavailable: Bool = True,
        check_unstable: Bool = False,
        check_docstrings: Bool = False,
        ignored_deprecations: List[String] = List[String](),
    ):
        self.enable_lints = enable_lints
        self.check_deprecated = check_deprecated
        self.check_unavailable = check_unavailable
        self.check_unstable = check_unstable
        self.check_docstrings = check_docstrings
        self.ignored_deprecations = ignored_deprecations.copy()


    def is_ignored_deprecation(self, name: String) -> Bool:
        for i in range(len(self.ignored_deprecations)):
            if self.ignored_deprecations[i] == name:
                return True
        return False


struct DecoratorInfo(Copyable, Movable):
    """Parsed decorator metadata attached to a declaration header."""

    var is_deprecated: Bool
    var deprecation_message: String
    var deprecation_replacement: String
    var is_unavailable: Bool
    var unavailable_reason: String
    var is_stable: Bool
    var is_implicit: Bool
    var is_fieldwise_init: Bool
    var is_register_passable: Bool
    var is_register_passable_trivial: Bool
    var is_always_inline: Bool
    var is_staticmethod: Bool
    var is_parameter: Bool
    var is_export: Bool
    var is_nested_origins_read_only: Bool
    var is_nested_origins_read_none: Bool
    var decl_offset: UInt32
    var decl_len: UInt32

    def __init__(out self):
        self.is_deprecated = False
        self.deprecation_message = String("")
        self.deprecation_replacement = String("")
        self.is_unavailable = False
        self.unavailable_reason = String("")
        self.is_stable = False
        self.is_implicit = False
        self.is_fieldwise_init = False
        self.is_register_passable = False
        self.is_register_passable_trivial = False
        self.is_always_inline = False
        self.is_staticmethod = False
        self.is_parameter = False
        self.is_export = False
        self.is_nested_origins_read_only = False
        self.is_nested_origins_read_none = False
        self.decl_offset = UInt32(0)
        self.decl_len = UInt32(0)

    def nested_origin_access_code(self) -> UInt8:
        """Returns 2 for read_none, 1 for read_only, 0 for unrestricted."""
        if self.is_nested_origins_read_none:
            return UInt8(2)
        if self.is_nested_origins_read_only:
            return UInt8(1)
        return UInt8(0)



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


def _extract_first_string_arg(text: String) -> String:
    var bs = text.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        var b = bs[i]
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            var q = b
            var start = i + 1
            var j = start
            while j < n:
                if bs[j] == UInt8(ord("\\")) and j + 1 < n:
                    j += 2
                    continue
                if bs[j] == q:
                    return String(text[byte=start:j])
                j += 1
            return String(text[byte=start:n])
        i += 1
    return String("")


def _extract_kw_string_arg(text: String, key: StaticString) -> String:
    var key_bs = key.as_bytes()
    var bs = text.as_bytes()
    var n = len(bs)
    var klen = len(key_bs)
    var i = 0
    while i + klen < n:
        var matched = True
        for j in range(klen):
            if bs[i + j] != key_bs[j]:
                matched = False
                break
        if matched:
            var p = i + klen
            while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
                p += 1
            if p < n and bs[p] == UInt8(ord("=")):
                p += 1
                return _extract_first_string_arg(String(text[byte=p:n]))
        i += 1
    return String("")


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:66 (hasStableDecorator)
def parse_decorators_from_header(
    arena: GreenArena, decl_handle: GreenHandle
) -> DecoratorInfo:
    """Extract stability, deprecation, implicit, and struct decorators from a declaration node."""
    var info = DecoratorInfo()
    if not decl_handle.is_node():
        return info^
    var hdr_opt: Optional[GreenHandle] = None
    var n = arena.node_child_count(decl_handle)
    for i in range(n):
        var ch = arena.node_child_at(decl_handle, i)
        if arena.child_kind(ch) == SyntaxKind.HEADER:
            hdr_opt = Optional(ch)
            break
    if not hdr_opt:
        return info^
    var hdr = hdr_opt.value()
    var hn = arena.node_child_count(hdr)
    for i in range(hn):
        var ch = arena.node_child_at(hdr, i)
        if arena.child_kind(ch) != SyntaxKind.DECORATOR:
            continue
        var raw = _node_text(arena, ch)
        var bs = raw.as_bytes()
        var start = 0
        while start < len(bs) and (
            bs[start] == UInt8(ord(" "))
            or bs[start] == UInt8(ord("\t"))
            or bs[start] == UInt8(ord("@"))
        ):
            start += 1
        var end = start
        while end < len(bs):
            var c = bs[end]
            var is_id = (
                (c >= UInt8(ord("a")) and c <= UInt8(ord("z")))
                or (c >= UInt8(ord("A")) and c <= UInt8(ord("Z")))
                or (c >= UInt8(ord("0")) and c <= UInt8(ord("9")))
                or c == UInt8(ord("_"))
            )
            if not is_id:
                break
            end += 1
        var dname = String(raw[byte=start:end])
        var tail = String(raw[byte = end : len(bs)])
        if dname == "deprecated":
            info.is_deprecated = True
            var msg = _extract_first_string_arg(tail)
            var use_rep = _extract_kw_string_arg(tail, "use")
            if msg.byte_length() > 0:
                info.deprecation_message = msg
            if use_rep.byte_length() > 0:
                info.deprecation_replacement = use_rep
        elif dname == "unavailable":
            info.is_unavailable = True
            var reason = _extract_first_string_arg(tail)
            if reason.byte_length() > 0:
                info.unavailable_reason = reason
        elif dname == "stable":
            info.is_stable = True
        elif dname == "implicit":
            info.is_implicit = True
        elif dname == "fieldwise_init":
            info.is_fieldwise_init = True
        elif dname == "register_passable":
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
    return info^


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:29 (isPackageOptedIntoStabilityMarkers)
def is_package_opted_into_stability_markers(package_name: StringSpan[_]) -> Bool:
    return package_name == "std" or package_name == "test_std_mock"


# upstream: Mojo/lib/MojoParser/StabilityMarkers.cpp:132 (checkDeprecationAndWarn)
def check_deprecation_and_warn(
    dec: DecoratorInfo,
    decl_name: String,
    use_start: UInt32,
    use_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Emit a deprecation warning when `enable_lints` and `check_deprecated` are active."""
    if not config.enable_lints or not config.check_deprecated:
        return
    if not dec.is_deprecated:
        return
    if config.is_ignored_deprecation(decl_name):
        return
    var msg: String
    if dec.deprecation_message.byte_length() > 0:
        msg = dec.deprecation_message
    else:
        msg = String(t"'{decl_name}' is deprecated")
    if dec.deprecation_replacement.byte_length() > 0 and dec.deprecation_replacement not in msg:
        msg = String(t"{msg} (use '{dec.deprecation_replacement}')")
    var notes = List[DiagNote]()
    if dec.decl_len > 0:
        var dpos = line_index.line_col(dec.decl_offset)
        notes.append(
            DiagNote(
                String(t"'{decl_name}' declared here"),
                TextSpan(
                    body.file_path,
                    dec.decl_offset,
                    dec.decl_offset + dec.decl_len,
                    dpos[0],
                    dpos[1],
                ),
            )
        )
    _ = body.emit_warning(
        String("W_DEPRECATED"), msg, use_start, use_end, line_index, notes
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
):
    """Emit an error for `@unavailable` declarations when stability lints are enabled."""
    if not config.enable_lints or not config.check_unavailable:
        return
    if not dec.is_unavailable:
        return
    var msg: String
    if dec.unavailable_reason.byte_length() > 0:
        msg = dec.unavailable_reason
    else:
        msg = String(t"'{decl_name}' is unavailable")
    var notes = List[DiagNote]()
    if dec.decl_len > 0:
        var dpos = line_index.line_col(dec.decl_offset)
        notes.append(
            DiagNote(
                String(t"'{decl_name}' declared here"),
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
        String("E_UNAVAILABLE"), msg, use_start, use_end, line_index, notes
    )


def _is_valid_summary_first_char(b: UInt8) -> Bool:
    # Capital ASCII letter or any non-alpha character (e.g. backtick, digit, quote).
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


# upstream: Mojo/lib/MojoParser/DocString.cpp:965 (DocStringValidator::validateSummary)
def check_docstring_summary(
    raw_literal: String,
    abs_start: UInt32,
    abs_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Validate a docstring summary sentence when `enable_lints` and `check_docstrings` are set."""
    if not config.enable_lints or not config.check_docstrings:
        return
    var inner = _strip_quotes(raw_literal)
    var bs = inner.as_bytes()
    var n = len(bs)
    var lo = 0
    while lo < n and (
        bs[lo] == UInt8(ord(" "))
        or bs[lo] == UInt8(ord("\t"))
        or bs[lo] == UInt8(ord("\n"))
        or bs[lo] == UInt8(ord("\r"))
    ):
        lo += 1
    if lo >= n:
        return
    var hi = lo
    while hi < n and bs[hi] != UInt8(ord("\n")) and bs[hi] != UInt8(ord("\r")):
        hi += 1
    while hi > lo and (
        bs[hi - 1] == UInt8(ord(" ")) or bs[hi - 1] == UInt8(ord("\t"))
    ):
        hi -= 1
    if hi <= lo:
        return
    var first = bs[lo]
    var last = bs[hi - 1]
    if not _is_valid_summary_first_char(first):
        var ch_s = String(inner[byte=lo : lo + 1])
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
        var ch_e = String(inner[byte = hi - 1 : hi])
        _ = body.emit_warning(
            String("W_DOCSTRING_SUMMARY"),
            String(
                t"doc string summary should end with a period '.', exclamation mark '!', question mark '?', or backtick '`', but this ends with '{ch_e}'"
            ),
            abs_start,
            abs_end,
            line_index,
        )
