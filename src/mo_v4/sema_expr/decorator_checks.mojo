"""Decorator validation, `__del__` deprecation, ABI checking, dead-code warnings, and materialization diagnostics.

Layer: `mo_v4.sema_expr`. Cohesive module mirroring `linear_checks.mojo` and
`docstring_checks.mojo`. Every check fast-paths on undecorated declarations
and non-literal conditions so valid corpora pay minimal overhead and remain
warning-free.

# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:508-515,594-690,718-823,946-1627,2880,3754-3874,4436-4594,5064-5089,5423-5441
# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:2092-2099
# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:182,888-954,1003-1035,1252-1258,5035-5064,5155-5208,5303-5313,5740-5742
# upstream: Mojo/lib/MojoParser/Signatures.cpp:76-105,2863-2925,3289-3298
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:596,1352-1380,4376-4402,4583-4601,4770-4795
# upstream: Mojo/lib/MojoParser/IREmitter.cpp:264,595-629,1301-1316
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:996-1013
# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:108-113
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:1851-1860
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import DiagFixIt, DiagNote, FileLineIndex, TextSpan
from mo_v4.core_ir import ArgConvention
from mo_v4.sig import DeclSignature, ParamSig, PassingKind
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from mo_v4.sema_expr.lint import (
    LintConfig,
    _ParsedDecArg,
    _is_digit_byte,
    _is_ident_cont_byte,
    _is_ident_start_byte,
    _is_ws_byte,
    _node_text,
    _parse_single_string_literal,
    _skip_ws_and_comments,
    _trim_span,
)
from mo_v4.sema_expr.typed_body import TypedBody


struct AbiEffectInfo(Copyable, Movable):
    """Parsed `abi(...)` effect clause from a function header."""

    var has_abi: Bool
    var arg_text: String
    var kw_start: UInt32
    var kw_end: UInt32
    var arg_start: UInt32
    var arg_end: UInt32

    def __init__(out self):
        self.has_abi = False
        self.arg_text = String("")
        self.kw_start = UInt32(0)
        self.kw_end = UInt32(0)
        self.arg_start = UInt32(0)
        self.arg_end = UInt32(0)


struct DecLineInfo(Copyable, Movable):
    """Parsed single `SyntaxKind.DECORATOR` node, supporting t-strings and multiline calls."""

    var raw: String
    var abs_off: UInt32
    var at_off: UInt32
    var name: String
    var name_end: UInt32
    var has_parens: Bool
    var args: List[_ParsedDecArg]
    var is_invalid_expr: Bool
    var has_unexpected_tokens: Bool
    var has_same_line_stmt: Bool
    var trailing_start: UInt32
    var trailing_end: UInt32
    var indent_cols: Int

    def __init__(out self):
        self.raw = String("")
        self.abs_off = UInt32(0)
        self.at_off = UInt32(0)
        self.name = String("")
        self.name_end = UInt32(0)
        self.has_parens = False
        self.args = List[_ParsedDecArg]()
        self.is_invalid_expr = False
        self.has_unexpected_tokens = False
        self.has_same_line_stmt = False
        self.trailing_start = UInt32(0)
        self.trailing_end = UInt32(0)
        self.indent_cols = 0


struct FnDecResult(Copyable, Movable):
    """Summary emitted by `validate_fn_decorators_d2` for caller state updates."""

    var is_deprecated_implicit: Bool
    var implicit_decl_start: UInt32
    var implicit_decl_end: UInt32
    var has_c_abi_from_decorator: Bool
    var has_extern: Bool
    var has_export: Bool
    var export_name: String
    var export_start: UInt32
    var export_end: UInt32

    def __init__(out self):
        self.is_deprecated_implicit = False
        self.implicit_decl_start = UInt32(0)
        self.implicit_decl_end = UInt32(0)
        self.has_c_abi_from_decorator = False
        self.has_extern = False
        self.has_export = False
        self.export_name = String("")
        self.export_start = UInt32(0)
        self.export_end = UInt32(0)


# ===----------------------------------------------------------------------===#
# Shared lexical / syntax helpers
# ===----------------------------------------------------------------------===#


def _trim_str(s: String) -> String:
    var sp = _trim_span(s, 0, s.byte_length())
    return String(s[byte = sp[0] : sp[1]])


def is_c_identifier(name: String) -> Bool:
    """Return True if `name` matches `[A-Za-z_][A-Za-z0-9_]*`."""
    var bs = name.as_bytes()
    if len(bs) == 0 or not _is_ident_start_byte(bs[0]):
        return False
    for i in range(1, len(bs)):
        if not _is_ident_cont_byte(bs[i]):
            return False
    return True


def _is_valid_mojo_ident(s: String) -> Bool:
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    if len(bs) >= 2 and bs[0] == UInt8(ord("`")) and bs[len(bs) - 1] == UInt8(ord("`")):
        return is_c_identifier(String(s[byte = 1 : len(bs) - 1]))
    return is_c_identifier(s)


def _strip_quotes_or_tstring(s: String) -> Tuple[Bool, Bool, String]:
    """Return `(is_str_or_tstr, is_tstring, unescaped_or_raw_body)`."""
    var t = _trim_str(s)
    var bs = t.as_bytes()
    var n = len(bs)
    if n >= 3 and bs[0] == UInt8(ord("t")) and (
        bs[1] == UInt8(ord('"')) or bs[1] == UInt8(ord("'"))
    ):
        var q = bs[1]
        var triple = n >= 7 and bs[2] == q and bs[3] == q
        if triple and bs[n - 1] == q and bs[n - 2] == q and bs[n - 3] == q:
            return (True, True, String(t[byte = 4 : n - 3]))
        if not triple and bs[n - 1] == q:
            return (True, True, String(t[byte = 2 : n - 1]))
    var sp = _parse_single_string_literal(t, 0, n)
    if sp[0]:
        return (True, False, sp[1].copy())
    return (False, False, String(""))


def _skip_string_or_tstring(bs: Span[UInt8, _], start: Int, limit: Int) -> Int:
    """Advance past `'...'`, `\"...\"`, triple quotes, or `t\"...\"` (handling `{...}` braces)."""
    var i = start
    var is_t = False
    if (
        i + 1 < limit
        and bs[i] == UInt8(ord("t"))
        and (bs[i + 1] == UInt8(ord('"')) or bs[i + 1] == UInt8(ord("'")))
    ):
        is_t = True
        i += 1
    if i >= limit or (bs[i] != UInt8(ord('"')) and bs[i] != UInt8(ord("'"))):
        return start + 1
    var q = bs[i]
    var triple = i + 2 < limit and bs[i + 1] == q and bs[i + 2] == q
    i += 3 if triple else 1
    var brace_depth = 0
    while i < limit:
        var c = bs[i]
        if c == UInt8(ord("\\")) and i + 1 < limit:
            i += 2
            continue
        if is_t:
            if c == UInt8(ord("{")):
                if i + 1 < limit and bs[i + 1] == UInt8(ord("{")):
                    i += 2
                    continue
                brace_depth += 1
                i += 1
                continue
            if c == UInt8(ord("}")) and brace_depth > 0:
                brace_depth -= 1
                i += 1
                continue
            if brace_depth > 0 and (c == UInt8(ord('"')) or c == UInt8(ord("'"))):
                i = _skip_string_or_tstring(bs, i, limit)
                continue
        if brace_depth == 0:
            if triple:
                if i + 2 < limit and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                    return i + 3
            elif c == q:
                return i + 1
        i += 1
    return limit


def _parse_dec_args_tstring_aware(
    raw: String, tail_offset: Int
) -> Tuple[Bool, Int, List[_ParsedDecArg]]:
    """Parse `(args...)` handling t-strings with nested quotes and multiline calls.

    Returns `(has_parens, close_paren_idx_or_neg1, args)`.
    """
    var bs = raw.as_bytes()
    var n = len(bs)
    var p = tail_offset
    while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    var args = List[_ParsedDecArg]()
    if p >= n or bs[p] != UInt8(ord("(")):
        return (False, -1, args^)
    var close_p = -1
    var depth = 0
    var i = p
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if (
            c == UInt8(ord('"'))
            or c == UInt8(ord("'"))
            or (
                c == UInt8(ord("t"))
                and i + 1 < n
                and (bs[i + 1] == UInt8(ord('"')) or bs[i + 1] == UInt8(ord("'")))
                and (i == 0 or not _is_ident_cont_byte(bs[i - 1]))
            )
        ):
            i = _skip_string_or_tstring(bs, i, n)
            continue
        if c == UInt8(ord("(")):
            depth += 1
        elif c == UInt8(ord(")")):
            depth -= 1
            if depth == 0:
                close_p = i
                break
        i += 1
    var limit = close_p if close_p >= 0 else n
    var seg_start = p + 1
    depth = 0
    var cur = p + 1
    while cur <= limit:
        var at_split = cur == limit
        if not at_split:
            var c = bs[cur]
            if c == UInt8(ord("#")):
                while cur < limit and bs[cur] != UInt8(ord("\n")):
                    cur += 1
                continue
            if (
                c == UInt8(ord('"'))
                or c == UInt8(ord("'"))
                or (
                    c == UInt8(ord("t"))
                    and cur + 1 < limit
                    and (bs[cur + 1] == UInt8(ord('"')) or bs[cur + 1] == UInt8(ord("'")))
                    and (cur == 0 or not _is_ident_cont_byte(bs[cur - 1]))
                )
            ):
                cur = _skip_string_or_tstring(bs, cur, limit)
                continue
            if c == UInt8(ord("(")) or c == UInt8(ord("[")) or c == UInt8(ord("{")):
                depth += 1
                cur += 1
                continue
            if (
                c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}"))
            ) and depth > 0:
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
                        parsed_arg.kw_name = String(raw[byte = ks:ke])
                        val_s = _skip_ws_and_comments(bs, eq_p + 1)
                parsed_arg.val_rel_start = val_s
                parsed_arg.val_rel_end = val_e
                var vstr = String(raw[byte = val_s:val_e])
                parsed_arg.raw_value = vstr
                var st = _strip_quotes_or_tstring(vstr)
                if st[0]:
                    parsed_arg.is_string = True
                    parsed_arg.string_value = st[2].copy()
                else:
                    if vstr == "True":
                        parsed_arg.is_bool_true = True
                    if _is_valid_mojo_ident(vstr):
                        parsed_arg.is_ident = True
                        if vstr.startswith("`"):
                            parsed_arg.ident_value = String(
                                vstr[byte = 1 : vstr.byte_length() - 1]
                            )
                        else:
                            parsed_arg.ident_value = vstr
                args.append(parsed_arg^)
            seg_start = cur + 1
        cur += 1
    return (True, close_p, args^)


def _is_stmt_lead_keyword(word: String) -> Bool:
    return (
        word == "def"
        or word == "fn"
        or word == "async"
        or word == "struct"
        or word == "trait"
        or word == "enum"
        or word == "union"
        or word == "__extension"
        or word == "if"
        or word == "elif"
        or word == "else"
        or word == "while"
        or word == "for"
        or word == "try"
        or word == "match"
        or word == "var"
        or word == "ref"
        or word == "comptime"
        or word == "alias"
        or word == "from"
        or word == "import"
        or word == "return"
        or word == "raise"
        or word == "pass"
        or word == "assert"
    )


def _leading_indent_cols(raw: String) -> Int:
    var bs = raw.as_bytes()
    var i = 0
    while i < len(bs) and (bs[i] == UInt8(ord("\n")) or bs[i] == UInt8(ord("\r"))):
        i += 1
    var cols = 0
    while i < len(bs):
        if bs[i] == UInt8(ord(" ")):
            cols += 1
        elif bs[i] == UInt8(ord("\t")):
            cols += 4
        else:
            break
        i += 1
    return cols


def parse_decorator_line_info(raw: String, abs_off: UInt32) -> DecLineInfo:
    """Parse a `SyntaxKind.DECORATOR` node, flagging malformed exprs and same-line trailing tokens."""
    var info = DecLineInfo()
    info.raw = raw
    info.abs_off = abs_off
    info.indent_cols = _leading_indent_cols(raw)
    var bs = raw.as_bytes()
    var n = len(bs)
    var at_i = -1
    var i = 0
    while i < n:
        if bs[i] == UInt8(ord("@")):
            at_i = i
            break
        if not _is_ws_byte(bs[i]):
            break
        i += 1
    if at_i < 0:
        info.at_off = abs_off
        info.is_invalid_expr = True
        return info^
    info.at_off = abs_off + UInt32(at_i)
    var p = at_i + 1
    while p < n and (bs[p] == UInt8(ord(" ")) or bs[p] == UInt8(ord("\t"))):
        p += 1
    if p >= n or not _is_ident_start_byte(bs[p]):
        info.is_invalid_expr = True
        info.name_end = info.at_off + UInt32(1)
        return info^
    var ne = p
    while ne < n and (_is_ident_cont_byte(bs[ne]) or bs[ne] == UInt8(ord("."))):
        ne += 1
    info.name = String(raw[byte = p:ne])
    info.name_end = abs_off + UInt32(ne)
    var tail = ne
    while tail < n and (bs[tail] == UInt8(ord(" ")) or bs[tail] == UInt8(ord("\t"))):
        tail += 1
    if tail < n and bs[tail] == UInt8(ord("[")):
        info.is_invalid_expr = True
        return info^
    var parsed = _parse_dec_args_tstring_aware(raw, tail)
    info.has_parens = parsed[0]
    info.args = parsed[2].copy()
    var after = tail
    if parsed[0]:
        if parsed[1] < 0:
            return info^
        after = parsed[1] + 1
    # Scan remainder of the line before newline/comment for trailing tokens.
    while after < n and (bs[after] == UInt8(ord(" ")) or bs[after] == UInt8(ord("\t"))):
        after += 1
    if after < n and bs[after] != UInt8(ord("\n")) and bs[after] != UInt8(ord("\r")) and bs[after] != UInt8(ord("#")):
        var ws = after
        if bs[ws] == UInt8(ord("[")):
            info.is_invalid_expr = True
            return info^
        var we = ws
        while we < n and bs[we] != UInt8(ord("\n")) and bs[we] != UInt8(ord("\r")) and bs[we] != UInt8(ord("#")):
            we += 1
        while we > ws and (bs[we - 1] == UInt8(ord(" ")) or bs[we - 1] == UInt8(ord("\t"))):
            we -= 1
        var lead_e = ws
        while lead_e < we and _is_ident_cont_byte(bs[lead_e]):
            lead_e += 1
        var lead_word = String(raw[byte = ws:lead_e])
        info.trailing_start = abs_off + UInt32(ws)
        info.trailing_end = abs_off + UInt32(we)
        if _is_stmt_lead_keyword(lead_word):
            info.has_same_line_stmt = True
        else:
            info.has_unexpected_tokens = True
    return info^


def is_known_valid_decorator_name(name: String) -> Bool:
    """Allowlist of all valid Mojo 1.3.0 / compiler / stdlib decorators."""
    if name.startswith("extensibility."):
        return True
    return (
        name == "always_inline"
        or name == "inline"
        or name == "no_inline"
        or name == "staticmethod"
        or name == "implicit"
        or name == "fieldwise_init"
        or name == "explicit_destroy"
        or name == "register_passable"
        or name == "parameter"
        or name == "__parameter"
        or name == "__move_capture"
        or name == "__copy_capture"
        or name == "export"
        or name == "extern"
        or name == "__name"
        or name == "align"
        or name == "__annotation"
        or name == "__transparent_wrapper"
        or name == "__nonmaterializable"
        or name == "__doc_inline"
        or name == "__address_space"
        or name == "__llvm_metadata"
        or name == "__llvm_arg_metadata"
        or name == "deprecated"
        or name == "unavailable"
        or name == "stable"
        or name == "doc_hidden"
        or name == "lldb_formatter_wrapping_type"
        or name == "register"
        or name == "register_internal"
        or name == "register_shape_function"
        or name == "enforce_io_param"
        or name == "elementwise"
        or name == "mutable"
        or name == "__allow_legacy_any_origin_fields"
        or name == "__allow_legacy_custom_self_type"
        or name == "__unsafe_nested_origins_read_only"
        or name == "__unsafe_nested_origins_read_none"
    )


def parse_int_literal_expr(raw: String) -> Tuple[Bool, Int64]:
    """Parse a constant integer literal (with optional unary `-`/`+` and `_` separators)."""
    var t = _trim_str(raw)
    var bs = t.as_bytes()
    var n = len(bs)
    if n == 0:
        return (False, Int64(0))
    var i = 0
    var neg = False
    if bs[i] == UInt8(ord("-")):
        neg = True
        i += 1
        while i < n and _is_ws_byte(bs[i]):
            i += 1
    elif bs[i] == UInt8(ord("+")):
        i += 1
        while i < n and _is_ws_byte(bs[i]):
            i += 1
    if i >= n or not _is_digit_byte(bs[i]):
        return (False, Int64(0))
    var base: Int64 = 10
    if bs[i] == UInt8(ord("0")) and i + 1 < n:
        var p = bs[i + 1]
        if p == UInt8(ord("x")) or p == UInt8(ord("X")):
            base = 16
            i += 2
        elif p == UInt8(ord("b")) or p == UInt8(ord("B")):
            base = 2
            i += 2
        elif p == UInt8(ord("o")) or p == UInt8(ord("O")):
            base = 8
            i += 2
    var val: Int64 = 0
    var saw_digit = False
    var overflow = False
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("_")):
            i += 1
            continue
        var d: Int64 = -1
        if c >= UInt8(ord("0")) and c <= UInt8(ord("9")):
            d = Int64(c - UInt8(ord("0")))
        elif base == 16 and c >= UInt8(ord("a")) and c <= UInt8(ord("f")):
            d = Int64(c - UInt8(ord("a"))) + 10
        elif base == 16 and c >= UInt8(ord("A")) and c <= UInt8(ord("F")):
            d = Int64(c - UInt8(ord("A"))) + 10
        if d < 0 or d >= base:
            return (False, Int64(0))
        saw_digit = True
        if val > (Int64.max - d) // base:
            overflow = True
        else:
            val = val * base + d
        i += 1
    if not saw_digit:
        return (False, Int64(0))
    if overflow:
        return (True, Int64.max)
    return (True, -val if neg else val)


def _is_power_of_2(v: Int64) -> Bool:
    return v > 0 and (v & (v - 1)) == 0


def has_header_decorators(
    arena: GreenArena, decl_handle: GreenHandle
) -> Bool:
    """Zero-allocation check for whether a decl or its HEADER contains any DECORATOR node."""
    if not decl_handle.is_node():
        return False
    for i in range(arena.node_child_count(decl_handle)):
        var ch = arena.node_child_at(decl_handle, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.DECORATOR:
            return True
        if ck == SyntaxKind.HEADER and ch.is_node():
            for hi in range(arena.node_child_count(ch)):
                if arena.child_kind(arena.node_child_at(ch, hi)) == SyntaxKind.DECORATOR:
                    return True
    return False


def _collect_header_decorators(
    arena: GreenArena, decl_handle: GreenHandle, abs_off: UInt32
) -> List[DecLineInfo]:
    var out = List[DecLineInfo]()
    if not decl_handle.is_node():
        return out^
    var off = abs_off
    for i in range(arena.node_child_count(decl_handle)):
        var ch = arena.node_child_at(decl_handle, i)
        var clen = arena.child_text_len(ch)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.DECORATOR:
            out.append(parse_decorator_line_info(_node_text(arena, ch), off))
        elif ck == SyntaxKind.HEADER and ch.is_node():
            var hoff = off
            for hi in range(arena.node_child_count(ch)):
                var hch = arena.node_child_at(ch, hi)
                var hlen = arena.child_text_len(hch)
                if arena.child_kind(hch) == SyntaxKind.DECORATOR:
                    out.append(
                        parse_decorator_line_info(_node_text(arena, hch), hoff)
                    )
                hoff += hlen
        off += clen
    return out^


def _has_syntax_error_in_dec(
    info: DecLineInfo,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
) -> Bool:
    """Emit syntax error if `info` is malformed/same-line/trailing. Returns True if error emitted."""
    if not config.enable_lints or not config.check_decorator_syntax:
        return False
    if info.is_invalid_expr:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("invalid expression in decorator"),
            info.at_off,
            info.name_end,
            line_index,
        )
        return True
    if info.has_unexpected_tokens:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("unexpected tokens after decorator, each need to be on their own line"),
            info.trailing_start,
            info.trailing_end,
            line_index,
        )
        return True
    if info.has_same_line_stmt:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("decorators must be on their own line; add a newline after the decorator"),
            info.at_off,
            info.name_end,
            line_index,
        )
        return True
    return False


# ===----------------------------------------------------------------------===#
# ABI & AddressSpace helpers
# ===----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Signatures.cpp:2863-2925
def extract_abi_effect(hdr_text: String, hdr_abs_off: UInt32) -> AbiEffectInfo:
    """Extract top-level `abi(...)` effect from a function header text."""
    var info = AbiEffectInfo()
    if "abi(" not in hdr_text:
        return info^
    var bs = hdr_text.as_bytes()
    var n = len(bs)
    var i = 0
    var pdepth = 0
    var bdepth = 0
    var cdepth = 0
    var saw_arg_paren = False
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_string_or_tstring(bs, i, n)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while i < n and bs[i] != UInt8(ord("`")):
                i += 1
            if i < n:
                i += 1
            continue
        if c == UInt8(ord("(")):
            if pdepth == 0 and bdepth == 0 and cdepth == 0 and saw_arg_paren:
                pass
            pdepth += 1
        elif c == UInt8(ord(")")) and pdepth > 0:
            pdepth -= 1
            if pdepth == 0 and bdepth == 0 and cdepth == 0:
                saw_arg_paren = True
        elif c == UInt8(ord("[")):
            bdepth += 1
        elif c == UInt8(ord("]")) and bdepth > 0:
            bdepth -= 1
        elif c == UInt8(ord("{")):
            cdepth += 1
        elif c == UInt8(ord("}")) and cdepth > 0:
            cdepth -= 1
        elif pdepth == 0 and bdepth == 0 and cdepth == 0 and saw_arg_paren:
            if c == UInt8(ord(":")):
                break
            var prev_ident = i > 0 and _is_ident_cont_byte(bs[i - 1])
            if (
                not prev_ident
                and i + 4 <= n
                and StringSpan(unsafe_from_utf8=bs[i : i + 4]) == "abi("
            ):
                var open_p = i + 3
                var d = 1
                var j = open_p + 1
                while j < n and d > 0:
                    var jc = bs[j]
                    if jc == UInt8(ord('"')) or jc == UInt8(ord("'")):
                        j = _skip_string_or_tstring(bs, j, n)
                        continue
                    if jc == UInt8(ord("(")):
                        d += 1
                    elif jc == UInt8(ord(")")):
                        d -= 1
                    j += 1
                var close_p = j - 1
                info.has_abi = True
                info.kw_start = hdr_abs_off + UInt32(i)
                info.kw_end = hdr_abs_off + UInt32(i + 3)
                var ts = _skip_ws_and_comments(bs, open_p + 1)
                var te = close_p
                while te > ts and _is_ws_byte(bs[te - 1]):
                    te -= 1
                info.arg_start = hdr_abs_off + UInt32(ts)
                info.arg_end = hdr_abs_off + UInt32(te)
                if ts < te:
                    info.arg_text = String(hdr_text[byte = ts:te])
                return info^
        i += 1
    return info^


# upstream: Mojo/lib/MojoParser/Signatures.cpp:2863-2925
def validate_abi_effect(
    abi: AbiEffectInfo,
    fn_raises: Bool,
    params: List[ParamSig],
    aliases: Dict[String, String],
    fn_name_start: UInt32,
    fn_name_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Validate `abi(...)` operand and `abi("C") + raises`. Returns True if calling convention is C."""
    if not abi.has_abi:
        return False
    var expr = _trim_str(abi.arg_text)
    var cur = expr
    var hops = 0
    while hops < 8:
        hops += 1
        var nxt = String("")
        if case .some(av) = aliases.find(cur):
            nxt = _trim_str(av)
        if nxt.byte_length() == 0 or nxt == cur:
            break
        cur = nxt
    var is_c = False
    var is_mojo = False
    var st = _strip_quotes_or_tstring(cur)
    if st[0]:
        var sv = st[2]
        if sv == "C" or sv == "c":
            is_c = True
        elif sv == "Mojo" or sv == "mojo":
            is_mojo = True
        else:
            _ = body.emit_error(
                String("E_ABI"),
                String(
                    t'cannot implicitly convert \'StringLiteral["{sv}"]\' value to \'CallingConvention\''
                ),
                fn_name_start,
                fn_name_end,
                line_index,
            )
            return False
    elif cur == ".c" or cur == "CallingConvention.c":
        is_c = True
    elif cur == ".mojo" or cur == "CallingConvention.mojo":
        is_mojo = True
    elif cur.startswith(".") or cur.startswith("CallingConvention."):
        var dot_i = cur.find(".")
        var mem = String(cur[byte = dot_i.value() + 1 :]) if dot_i else cur
        _ = body.emit_error(
            String("E_ABI"),
            String(t"'CallingConvention' value has no attribute '{mem}'"),
            fn_name_start,
            fn_name_end,
            line_index,
        )
        return False
    else:
        var iv = parse_int_literal_expr(cur)
        if iv[0]:
            _ = body.emit_error(
                String("E_ABI"),
                String(
                    t"cannot implicitly convert 'IntLiteral[{iv[1]}]' value to 'CallingConvention'"
                ),
                fn_name_start,
                fn_name_end,
                line_index,
            )
            return False
        for pi in range(len(params)):
            if params[pi].name == cur:
                _ = body.emit_error(
                    String("E_ABI"),
                    String(
                        "'abi()' operand must fold to a concrete CallingConvention; the calling convention is part of the function type and cannot depend on a parameter"
                    ),
                    fn_name_start,
                    fn_name_end,
                    line_index,
                )
                return False
    if is_c and fn_raises:
        _ = body.emit_error(
            String("E_ABI"),
            String(
                "'abi(\"C\")' function may not be marked 'raises'; remove 'raises' or use 'abi(\"Mojo\")'"
            ),
            fn_name_start,
            fn_name_end,
            line_index,
        )
    _ = is_mojo
    return is_c


# upstream: Mojo/lib/MojoParser/Signatures.cpp:76-105
# upstream: Mojo/stdlib/std/memory/address_space.mojo:114-129
def address_space_enum_discriminant(raw_llvm_val: Int) -> Int:
    """Map LLVM `AddressSpace._value` to Mojo enum discriminant used in diagnostics."""
    if raw_llvm_val == 0:
        return 0
    if raw_llvm_val == 1:
        return 1
    if raw_llvm_val == 3:
        return 2
    if raw_llvm_val == 4:
        return 3
    if raw_llvm_val == 5:
        return 4
    if raw_llvm_val == 7:
        return 5
    if raw_llvm_val == 8:
        return 6
    return raw_llvm_val


def resolve_address_space_display(raw: String) -> Tuple[UInt8, String]:
    """Classify an `AddressSpace` expression.

    Returns `(kind, display)`:
    - `0`: unknown / unresolved (do not emit FP)
    - `1`: concrete known (`display` is discriminant `'0'..'6'`)
    - `2`: parametric identifier (`display` is param name)
    - `3`: string literal error (`display` is literal content)
    - `4`: integer literal (display is raw int)
    - `5`: bad member (`display` is member name)
    """
    var t = _trim_str(raw)
    if t.byte_length() == 0:
        return (UInt8(0), String(""))
    var st = _strip_quotes_or_tstring(t)
    if st[0]:
        return (UInt8(3), st[2].copy())
    if t == ".generic" or t == "AddressSpace.generic" or t == "AddressSpace.GENERIC" or t == ".GENERIC":
        return (UInt8(1), String("0"))
    if t == ".global" or t == "AddressSpace.global" or t == "AddressSpace.GLOBAL" or t == ".GLOBAL" or t == "AddressSpace.`global`":
        return (UInt8(1), String("1"))
    if t == ".shared" or t == "AddressSpace.shared" or t == "AddressSpace.SHARED" or t == ".SHARED":
        return (UInt8(1), String("2"))
    if t == ".constant" or t == "AddressSpace.constant" or t == "AddressSpace.CONSTANT" or t == ".CONSTANT":
        return (UInt8(1), String("3"))
    if t == ".local" or t == "AddressSpace.local" or t == "AddressSpace.LOCAL" or t == ".LOCAL":
        return (UInt8(1), String("4"))
    if t == ".shared_cluster" or t == "AddressSpace.shared_cluster" or t == "AddressSpace.SHARED_CLUSTER":
        return (UInt8(1), String("5"))
    if t == ".buffer_resource" or t == "AddressSpace.buffer_resource" or t == "AddressSpace.BUFFER_RESOURCE":
        return (UInt8(1), String("6"))
    if t.startswith("AddressSpace(") and t.endswith(")"):
        var inner = _trim_str(String(t[byte = 13 : t.byte_length() - 1]))
        var iv = parse_int_literal_expr(inner)
        if iv[0]:
            return (UInt8(1), String(address_space_enum_discriminant(Int(iv[1]))))
    if t.startswith(".") or t.startswith("AddressSpace."):
        var di = t.find(".")
        var mem = String(t[byte = di.value() + 1 :]) if di else t
        return (UInt8(5), mem)
    var iv2 = parse_int_literal_expr(t)
    if iv2[0]:
        return (UInt8(4), String(iv2[1]))
    if _is_valid_mojo_ident(t):
        return (UInt8(2), t)
    return (UInt8(0), String(""))


def extract_out_addr_space(hdr_text: String) -> String:
    """Extract `AS` from `out[AS] self` in an `__init__` header, or `""` for default `out self`."""
    var p = hdr_text.find("out[")
    if not p:
        return String("")
    var si = p.value()
    if si > 0 and _is_ident_cont_byte(hdr_text.as_bytes()[si - 1]):
        return String("")
    var bs = hdr_text.as_bytes()
    var d = 1
    var j = si + 4
    while j < len(bs) and d > 0:
        if bs[j] == UInt8(ord("[")):
            d += 1
        elif bs[j] == UInt8(ord("]")):
            d -= 1
        j += 1
    if d != 0:
        return String("")
    return _trim_str(String(hdr_text[byte = si + 4 : j - 1]))


def extract_ref_addr_space(arg_type_name: String) -> String:
    """Extract `AS` from `ref[_, AS]` arg type prefix, or `""` if default/unspecified."""
    var t = _trim_str(arg_type_name)
    if not t.startswith("ref["):
        return String("")
    var bs = t.as_bytes()
    var d = 1
    var comma_i = -1
    var j = 4
    while j < len(bs) and d > 0:
        if bs[j] == UInt8(ord("[")):
            d += 1
        elif bs[j] == UInt8(ord("]")):
            d -= 1
        elif bs[j] == UInt8(ord(",")) and d == 1 and comma_i < 0:
            comma_i = j
        j += 1
    if d != 0 or comma_i < 0:
        return String("")
    var close_b = j - 1
    return _trim_str(String(t[byte = comma_i + 1 : close_b]))


# ===----------------------------------------------------------------------===#
# `__del__` -> `__deinit__` deprecation warning + FixIt
# ===----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Signatures.cpp:3289-3298
def check_del_deprecation(
    fn_name: String,
    is_method_or_in_type: Bool,
    fn_name_start: UInt32,
    fn_name_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> String:
    """Warn on deprecated `def __del__` and return canonical `"__deinit__"`."""
    if fn_name != "__del__" or not is_method_or_in_type:
        return fn_name
    var s_pos = line_index.line_col(fn_name_start)
    var e_pos = line_index.line_col(fn_name_end)
    var fixits = List[DiagFixIt]()
    fixits.append(
        DiagFixIt(
            s_pos[0],
            s_pos[1],
            e_pos[0],
            e_pos[1],
            String("__deinit__"),
        )
    )
    _ = body.emit_warning(
        String("W_DEPRECATED_DEL"),
        String("'__del__' is deprecated; use '__deinit__'"),
        fn_name_start,
        fn_name_end,
        line_index,
        List[DiagNote](),
        fixits,
    )
    return String("__deinit__")


# ===----------------------------------------------------------------------===#
# `@align`, `@__annotation`, `@__transparent_wrapper`, `@fieldwise_init`
# ===----------------------------------------------------------------------===#


def _is_known_non_index_type(tname: String) -> Bool:
    return (
        tname == "String"
        or tname == "StaticString"
        or tname == "StringSlice"
        or tname == "StringSpan"
        or tname == "Float64"
        or tname == "Float32"
        or tname == "Bool"
        or tname == "None"
        or tname == "NoneType"
    )


def _is_known_type_name(tname: String, known_types: Set[String]) -> Bool:
    if tname in known_types:
        return True
    return (
        tname == "Int"
        or tname == "UInt"
        or tname == "Bool"
        or tname == "String"
        or tname == "StaticString"
        or tname == "Float64"
        or tname == "Float32"
        or tname == "Float16"
        or tname == "Int8"
        or tname == "Int16"
        or tname == "Int32"
        or tname == "Int64"
        or tname == "UInt8"
        or tname == "UInt16"
        or tname == "UInt32"
        or tname == "UInt64"
        or tname == "SIMD"
        or tname == "DType"
        or tname == "List"
        or tname == "Dict"
        or tname == "Optional"
        or tname == "Tuple"
        or tname == "NoneType"
        or tname == "AnyType"
        or tname == "Movable"
        or tname == "Copyable"
        or tname == "Deinitable"
        or tname == "RegisterPassable"
        or tname == "TrivialRegisterPassable"
    )


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3765-3874
def _validate_align_decorator(
    info: DecLineInfo,
    params: List[ParamSig],
    known_id_names: Set[String],
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    if not info.has_parens or len(info.args) != 1:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("@align requires exactly one argument"),
            info.at_off,
            info.name_end,
            line_index,
        )
        return
    ref a = info.args[0]
    var a_s = info.abs_off + UInt32(a.val_rel_start)
    var a_e = info.abs_off + UInt32(a.val_rel_end)
    if a.is_string:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String(
                t'\'StringLiteral["{a.string_value}"]\' does not implement the \'__mlir_index__\' method'
            ),
            a_s,
            a_e,
            line_index,
        )
        return
    var raw_v = _trim_str(a.raw_value)
    if raw_v.startswith("Self."):
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("'Self' type is not available in this context"),
            a_s,
            a_e,
            line_index,
        )
        return
    var iv = parse_int_literal_expr(raw_v)
    if iv[0]:
        var val = iv[1]
        if val <= 0 or not _is_power_of_2(val):
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@align value must be a positive power of 2"),
                a_s,
                a_e,
                line_index,
            )
            return
        if val > Int64(1 << 29):
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@align value exceeds maximum alignment (2^29)"),
                a_s,
                a_e,
                line_index,
            )
        return
    if a.is_ident:
        var id = a.ident_value
        for pi in range(len(params)):
            if params[pi].name == id:
                var pt = _trim_str(params[pi].type_name)
                if _is_known_non_index_type(pt):
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String(
                            t"'{pt}' does not implement the '__mlir_index__' method"
                        ),
                        a_s,
                        a_e,
                        line_index,
                    )
                return
        if id in known_id_names:
            return
        _ = body.emit_error(
            String("E_UNKNOWN_DECL"),
            String(t"use of unknown declaration '{id}'"),
            a_s,
            a_e,
            line_index,
        )


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:616-690
def _validate_annotation_decorator(
    info: DecLineInfo,
    owner_name: String,
    owner_members: Set[String],
    known_types: Set[String],
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    if not info.has_parens or len(info.args) == 0:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("@__annotation requires at least one value"),
            info.at_off,
            info.name_end,
            line_index,
        )
        return
    for ai in range(len(info.args)):
        ref a = info.args[ai]
        var a_s = info.abs_off + UInt32(a.val_rel_start)
        var a_e = info.abs_off + UInt32(a.val_rel_end)
        if a.is_keyword:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__annotation does not accept keyword arguments"),
                a_s,
                a_e,
                line_index,
            )
            continue
        var rv = _trim_str(a.raw_value)
        if rv.startswith("*"):
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__annotation does not accept unpacked arguments"),
                a_s,
                a_e,
                line_index,
            )
            continue
        if a.is_ident and _is_known_type_name(a.ident_value, known_types):
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__annotation value must be a value, not a type"),
                a_s,
                a_e,
                line_index,
            )
            continue
        if rv.startswith("Self.") and owner_name.byte_length() > 0:
            var attr = _trim_str(String(rv[byte = 5 :]))
            if attr.byte_length() > 0 and is_c_identifier(attr) and not (attr in owner_members):
                _ = body.emit_error(
                    String("E_NO_ATTR"),
                    String(t"'{owner_name}' value has no attribute '{attr}'"),
                    a_s,
                    a_e,
                    line_index,
                )


def _inline_level_valid_int(v: Int64) -> Bool:
    return v == 0 or v == 1 or v == 2 or v == 4


def _is_copy_init_sig(sig: DeclSignature) -> Bool:
    """Return True for `def __init__(out self, *, copy: Self)` (`kCopyInit`)."""
    if sig.name != "__init__":
        return False
    var non_self = 0
    var has_kw_copy = False
    for ai in range(len(sig.args)):
        ref a = sig.args[ai]
        if (
            a.name == "self"
            or a.is_self
            or a.is_synthetic
            or a.convention == ArgConvention.OUT
        ):
            continue
        non_self += 1
        if a.name == "copy" and (
            a.passing_kind == PassingKind.KW_ONLY
            or a.type_name == "Self"
        ):
            has_kw_copy = True
    return non_self == 1 and has_kw_copy


# ===----------------------------------------------------------------------===#
# Function decorator validator (bottom-up for @export/@__name/@inline)
# ===----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:808-823,946-1627,2880
# upstream: Mojo/lib/MojoParser/DeclResolver.cpp:2092-2099
def validate_fn_decorators_d2(
    arena: GreenArena,
    decl_handle: GreenHandle,
    abs_off: UInt32,
    fn_name: String,
    fn_name_start: UInt32,
    fn_name_end: UInt32,
    in_type: Bool,
    is_ellipsis_body: Bool,
    has_explicit_abi: Bool,
    fn_raises: Bool,
    sig_opt: Optional[DeclSignature],
    has_local_dynamic_var: Set[String],
    mut exported_symbols: Dict[String, Tuple[UInt32, UInt32]],
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
    has_c_abi_effect: Bool = False,
) -> FnDecResult:
    """Validate function/method decorators bottom-up and track file-level `@export` collisions."""
    var res = FnDecResult()
    if not config.enable_lints or not config.check_decorator_syntax:
        return res^
    var decs = _collect_header_decorators(arena, decl_handle, abs_off)
    if len(decs) == 0:
        return res^

    var prev_inline_spell = String("")
    var prev_inline_level = -1
    var prev_linkage_name = String("")
    var has_prev_linkage = False
    var has_c_abi_dec = False
    var has_export = False
    var export_failed = False
    var export_name = String("")
    var export_at_s = UInt32(0)
    var export_at_e = UInt32(0)
    var export_from_bare = False
    var export_needs_c_id = False
    var has_extern = False

    # Walk bottom-up to match upstream `DeclResolution.cpp`.
    var di = len(decs) - 1
    while di >= 0:
        ref d = decs[di]
        di -= 1
        if _has_syntax_error_in_dec(d, line_index, config, body):
            continue
        var dname = d.name
        if dname in has_local_dynamic_var:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("cannot use a dynamic value in decorator"),
                d.at_off,
                d.name_end,
                line_index,
            )
            continue

        if dname == "__annotation":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__annotation is only supported on structs and struct fields"),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif dname == "__address_space":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__address_space only applies to a 'var' in a function body"),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif dname == "__doc_inline":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__doc_inline is only supported on import statements"),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif dname == "always_inline":
            var cur_lvl = 1
            if len(d.args) == 1 and not d.args[0].is_keyword and d.args[0].is_string:
                if d.args[0].string_value == "nodebug":
                    cur_lvl = 2
                elif d.args[0].string_value == "builtin":
                    cur_lvl = 3
            if prev_inline_level >= 0 and prev_inline_level != cur_lvl:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"function has conflicting inline level from a previous '@{prev_inline_spell}' decorator"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif len(d.args) > 1:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"'@always_inline' decorator takes 0 or 1 arguments, found {len(d.args)}"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif len(d.args) == 1:
                ref a0 = d.args[0]
                if a0.is_keyword or not a0.is_string or (
                    a0.string_value != "nodebug" and a0.string_value != "builtin"
                ):
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String("'@always_inline' operand must be \"nodebug\" or \"builtin\""),
                        d.abs_off + UInt32(a0.val_rel_start),
                        d.abs_off + UInt32(a0.val_rel_end),
                        line_index,
                    )
            if prev_inline_spell.byte_length() == 0:
                prev_inline_spell = String("always_inline")
                prev_inline_level = cur_lvl
        elif dname == "inline":
            var cur_lvl = -2
            var bad_inline_arg = False
            if not d.has_parens or len(d.args) != 1:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"'@inline' decorator takes exactly 1 argument, found {len(d.args)}"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
                bad_inline_arg = True
            else:
                ref a0 = d.args[0]
                var a_s = d.abs_off + UInt32(a0.val_rel_start)
                var a_e = d.abs_off + UInt32(a0.val_rel_end)
                if a0.is_keyword:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String("'@inline' argument must be positional"),
                        a_s,
                        a_e,
                        line_index,
                    )
                    bad_inline_arg = True
                elif a0.is_string:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String(
                            "'@inline' argument must be an InlineLevel, not a string; use '.always', '.nodebug', '.never' or '.automatic'"
                        ),
                        a_s,
                        a_e,
                        line_index,
                    )
                    bad_inline_arg = True
                else:
                    var rv = _trim_str(a0.raw_value)
                    if rv == ".automatic" or rv == "InlineLevel.automatic":
                        cur_lvl = 0
                    elif rv == ".always" or rv == "InlineLevel.always":
                        cur_lvl = 1
                    elif rv == ".nodebug" or rv == "InlineLevel.nodebug":
                        cur_lvl = 2
                    elif rv == ".never" or rv == "InlineLevel.never":
                        cur_lvl = 4
                    else:
                        var iv = parse_int_literal_expr(rv)
                        if iv[0]:
                            if not _inline_level_valid_int(iv[1]):
                                _ = body.emit_error(
                                    String("E_DECORATOR"),
                                    String(
                                        t"cannot implicitly convert 'IntLiteral[{iv[1]}]' value to 'InlineLevel'"
                                    ),
                                    a_s,
                                    a_e,
                                    line_index,
                                )
                                bad_inline_arg = True
                            else:
                                cur_lvl = Int(iv[1])
            if not bad_inline_arg and prev_inline_level >= 0 and cur_lvl >= 0 and prev_inline_level != cur_lvl:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"function has conflicting inline level from a previous '@{prev_inline_spell}' decorator"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            if prev_inline_spell.byte_length() == 0 and not bad_inline_arg:
                prev_inline_spell = String("inline")
                prev_inline_level = cur_lvl
        elif dname == "no_inline":
            if prev_inline_level >= 0 and prev_inline_level != 4:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"function has conflicting inline level from a previous '@{prev_inline_spell}' decorator"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif d.has_parens:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@no_inline' cannot have arguments"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            if prev_inline_spell.byte_length() == 0:
                prev_inline_spell = String("no_inline")
                prev_inline_level = 4
        elif dname == "staticmethod":
            if not in_type:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("only methods on structs may be declared static"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif d.has_parens:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@staticmethod' cannot have arguments"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
        elif dname == "implicit":
            var ok_args = True
            var is_dep = False
            if len(d.args) > 1:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        t"'@implicit' decorator takes 0 or 1 arguments, found {len(d.args)}"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
                ok_args = False
            elif len(d.args) == 1:
                ref a0 = d.args[0]
                if not a0.is_keyword or a0.kw_name != "deprecated" or (
                    a0.raw_value != "True" and a0.raw_value != "False"
                ):
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String(
                            "'@implicit' may only have a keyword argument 'deprecated' with literal boolean value"
                        ),
                        d.abs_off + UInt32(a0.val_rel_start),
                        d.abs_off + UInt32(a0.val_rel_end),
                        line_index,
                    )
                    ok_args = False
                elif a0.raw_value == "True":
                    is_dep = True
            if ok_args:
                var is_copy = False
                if case .some(ref sg) = sig_opt:
                    is_copy = _is_copy_init_sig(sg)
                if fn_name != "__init__" or is_copy:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String("'@implicit' may only be applied to '__init__' methods"),
                        d.at_off,
                        d.name_end,
                        line_index,
                    )
                elif case .some(ref sg) = sig_opt:
                    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:1058-1075
                    var eff_idxs = List[Int]()
                    for ai in range(len(sg.args)):
                        ref a = sg.args[ai]
                        if (
                            a.name == "self"
                            or a.is_self
                            or a.is_synthetic
                            or a.convention == ArgConvention.OUT
                        ):
                            continue
                        if a.passing_kind == PassingKind.IMPLICIT:
                            continue
                        eff_idxs.append(ai)
                    while len(eff_idxs) > 1:
                        ref last_a = sg.args[eff_idxs[len(eff_idxs) - 1]]
                        if last_a.default_expr.byte_length() > 0 or last_a.is_variadic:
                            _ = eff_idxs.pop()
                        else:
                            break
                    var ok_impl = (
                        len(eff_idxs) == 1
                        and sg.args[eff_idxs[0]].passing_kind != PassingKind.KW_ONLY
                    )
                    if not ok_impl:
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String(
                                "'@implicit' initializers must accept a single positional argument value"
                            ),
                            fn_name_start,
                            fn_name_end,
                            line_index,
                        )
                    elif is_dep:
                        res.is_deprecated_implicit = True
                        res.implicit_decl_start = d.at_off
                        res.implicit_decl_end = d.name_end
        elif dname == "extern":
            has_extern = True
            var extern_arg_ok = True
            if not d.has_parens or len(d.args) != 1:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@extern' requires 1 argument"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
                extern_arg_ok = False
            else:
                ref a0 = d.args[0]
                if a0.is_keyword or not a0.is_string:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String("'@extern' requires a string literal argument"),
                        d.abs_off + UInt32(a0.val_rel_start),
                        d.abs_off + UInt32(a0.val_rel_end),
                        line_index,
                    )
                    extern_arg_ok = False
            if in_type:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@extern' cannot be applied to a method"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif extern_arg_ok and not has_explicit_abi:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@extern' requires an explicit 'abi()' effect on the function"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            if not is_ellipsis_body:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("unexpected function body in extern function declaration, use `...`"),
                    fn_name_start,
                    fn_name_end,
                    line_index,
                )
        elif dname == "__llvm_metadata":
            if not d.has_parens or len(d.args) == 0:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@__llvm_metadata' requires operands"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
        elif dname == "__llvm_arg_metadata":
            if not d.has_parens or len(d.args) == 0:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@__llvm_arg_metadata' requires operands"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            else:
                ref a0 = d.args[0]
                if a0.is_keyword or not a0.is_ident:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String("First argument of '@__llvm_arg_metadata' must be an argument name"),
                        d.at_off,
                        d.name_end,
                        line_index,
                    )
                elif case .some(ref sg) = sig_opt:
                    var found_arg = False
                    for ai in range(len(sg.args)):
                        if sg.args[ai].name == a0.ident_value:
                            found_arg = True
                            break
                    if not found_arg:
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String(
                                t"Function decorated by '@__llvm_arg_metadata' has no argument named '{a0.ident_value}'"
                            ),
                            d.at_off,
                            d.name_end,
                            line_index,
                        )
        elif dname == "export" or dname == "__name":
            var is_exp = dname == "export"
            var dec_label = String("@export") if is_exp else String("@__name")
            var bad_arity = False
            if not is_exp and (not d.has_parens or len(d.args) == 0):
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@__name must have at least 1 argument"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
                bad_arity = True
            elif len(d.args) > 2:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(t"{dec_label} requires at most 2 arguments"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
                bad_arity = True
            var seen_name_arg = False
            var dec_name_val = String("")
            var dec_name_is_lit = False
            var dec_has_c_abi = False
            if not bad_arity:
                for ai in range(len(d.args)):
                    ref a = d.args[ai]
                    var a_s = d.abs_off + UInt32(a.val_rel_start)
                    var a_e = d.abs_off + UInt32(a.val_rel_end)
                    if a.is_keyword and a.kw_name == "ABI":
                        if not a.is_string or a.string_value != "C":
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String('only "C" ABI is supported at the moment'),
                                a_s,
                                a_e,
                                line_index,
                            )
                        else:
                            dec_has_c_abi = True
                            has_c_abi_dec = True
                            _ = body.emit_warning(
                                String("W_DEPRECATED_ABI"),
                                String('ABI="C" is deprecated; use abi("C") instead'),
                                a_s,
                                a_e,
                                line_index,
                            )
                    else:
                        if seen_name_arg:
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String(t"{dec_label} must have at most 1 name argument"),
                                d.at_off,
                                d.name_end,
                                line_index,
                            )
                            continue
                        seen_name_arg = True
                        if a.is_string:
                            dec_name_val = a.string_value
                            dec_name_is_lit = True
                        elif is_exp:
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String(
                                    "@export requires a string specifying the name of the exported symbol"
                                ),
                                d.at_off,
                                d.name_end,
                                line_index,
                            )
            var eff_name = (
                dec_name_val
                if seen_name_arg and dec_name_is_lit
                else (prev_linkage_name if has_prev_linkage else fn_name)
            )
            if not bad_arity and seen_name_arg and dec_name_is_lit:
                if has_prev_linkage and prev_linkage_name != dec_name_val:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String(
                            "function has conflicting linkage name from a previous @__name or @export decorator"
                        ),
                        d.at_off,
                        d.name_end,
                        line_index,
                    )
                else:
                    prev_linkage_name = dec_name_val
                    has_prev_linkage = True
            if is_exp and not bad_arity:
                has_export = True
                export_name = eff_name
                export_at_s = d.at_off
                export_at_e = d.name_end
                export_from_bare = not seen_name_arg
                export_needs_c_id = dec_has_c_abi or has_c_abi_effect
                if dec_has_c_abi or has_c_abi_effect:
                    if seen_name_arg and dec_name_is_lit and not is_c_identifier(eff_name):
                        _ = body.emit_error(
                            String("E_DECORATOR"),
                            String(t"{eff_name} is not a valid C identifier"),
                            d.at_off,
                            d.name_end,
                            line_index,
                        )
                        export_failed = True
                    if fn_raises:
                        if dec_has_c_abi:
                            _ = body.emit_error(
                                String("E_ABI"),
                                String(
                                    "'abi(\"C\")' function may not be marked 'raises'; remove 'raises' or use 'abi(\"Mojo\")'"
                                ),
                                d.at_off,
                                d.name_end,
                                line_index,
                            )
                        export_failed = True
                elif not has_explicit_abi:
                    _ = body.emit_warning(
                        String("W_EXPORT_ABI"),
                        String("@export requires an explicit 'abi()' effect on the function"),
                        d.at_off,
                        d.name_end,
                        line_index,
                    )
        elif dname == "register_passable":
            var is_triv = len(d.args) == 1 and d.args[0].is_string and d.args[0].string_value == "trivial"
            if is_triv:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        'decorator @register_passable("trivial") is removed, conform to TrivialRegisterPassable trait instead'
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            else:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        "decorator @register_passable is removed, conform to RegisterPassable trait instead"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
        elif dname.byte_length() > 0 and not is_known_valid_decorator_name(dname):
            _ = body.emit_error(
                String("E_UNKNOWN_DECL"),
                String(t"use of unknown declaration '{dname}'"),
                d.at_off,
                d.name_end,
                line_index,
            )

    if has_export and export_from_bare:
        if has_prev_linkage:
            export_name = prev_linkage_name
        if export_needs_c_id and not is_c_identifier(export_name):
            _ = body.emit_error(
                String("E_DECORATOR"),
                String(t"{export_name} is not a valid C identifier"),
                export_at_s,
                export_at_e,
                line_index,
            )
            export_failed = True

    if has_export and not export_failed and export_name.byte_length() > 0:
        if case .some(prev_loc) = exported_symbols.find(export_name):
            var ppos = line_index.line_col(prev_loc[0])
            var notes = List[DiagNote]()
            notes.append(
                DiagNote(
                    String("previous export here"),
                    TextSpan(
                        body.file_path,
                        prev_loc[0],
                        prev_loc[1],
                        ppos[0],
                        ppos[1],
                    ),
                )
            )
            _ = body.emit_error(
                String("E_DECORATOR"),
                String(t"invalid re-export of {export_name}"),
                export_at_s,
                export_at_e,
                line_index,
                notes,
            )
        else:
            exported_symbols[export_name] = (export_at_s, export_at_e)

    res.has_c_abi_from_decorator = has_c_abi_dec
    res.has_extern = has_extern
    res.has_export = has_export
    res.export_name = export_name
    res.export_start = export_at_s
    res.export_end = export_at_e
    return res^


# ===----------------------------------------------------------------------===#
# Struct / trait / field decorators
# ===----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3765-3874,4436-4594,5423-5441
def validate_type_decorators_d2(
    arena: GreenArena,
    decl_handle: GreenHandle,
    abs_off: UInt32,
    type_name: String,
    decl_kind: String,
    field_count: Int,
    field_types: List[String],
    struct_params: List[ParamSig],
    init_sigs: List[DeclSignature],
    init_offsets: List[Tuple[UInt32, UInt32]],
    unconditionally_reg_passable: Bool,
    known_id_names: Set[String],
    known_types: Set[String],
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Validate decorators on `struct`, `trait`, `enum`, `union`, and `__extension`."""
    if not config.enable_lints or not config.check_decorator_syntax:
        return
    var decs = _collect_header_decorators(arena, decl_handle, abs_off)
    if len(decs) == 0:
        return
    var has_align = False
    for i in range(len(decs)):
        if decs[i].name == "align":
            has_align = True
            break

    if decl_kind == "trait":
        for i in range(len(decs)):
            ref d = decs[i]
            if _has_syntax_error_in_dec(d, line_index, config, body):
                continue
            var dn = d.name
            if (
                dn == "explicit_destroy"
                or dn == "deprecated"
                or dn == "unavailable"
                or dn == "stable"
                or dn == "doc_hidden"
                or dn == "__allow_legacy_any_origin_fields"
                or dn == "__allow_legacy_custom_self_type"
            ):
                continue
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("unrecognized body decorators"),
                d.at_off,
                d.name_end,
                line_index,
            )
            return
        return

    for i in range(len(decs)):
        ref d = decs[i]
        if _has_syntax_error_in_dec(d, line_index, config, body):
            continue
        var dn = d.name
        if dn == "align":
            _validate_align_decorator(d, struct_params, known_id_names, line_index, body)
        elif dn == "__annotation":
            var _ann_mems = Set[String]()
            for _pi in range(len(struct_params)):
                _ann_mems.add(struct_params[_pi].name)
            _validate_annotation_decorator(
                d, type_name, _ann_mems, known_types, line_index, body
            )
        elif dn == "__transparent_wrapper":
            if field_count != 1:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@__transparent_wrapper is only valid on structs with a single field"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif has_align:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("@__transparent_wrapper is not valid on a struct with @align"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif not unconditionally_reg_passable:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        "@__transparent_wrapper is only valid on structs that unconditionally conform to 'RegisterPassable'"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
        elif dn == "__address_space":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__address_space only applies to a 'var' in a function body"),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif dn == "__doc_inline":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__doc_inline is only supported on import statements"),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif dn == "fieldwise_init":
            if decl_kind == "union":
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@fieldwise_init' cannot be applied to a union"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif decl_kind == "enum":
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String("'@fieldwise_init' cannot be applied to an enum"),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            elif len(d.args) > 0:
                if len(d.args) != 1 or not d.args[0].is_string or d.args[0].string_value != "implicit":
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String('@fieldwise_init only allows an "implicit" argument'),
                        d.at_off,
                        d.name_end,
                        line_index,
                    )
                elif field_count != 1:
                    _ = body.emit_error(
                        String("E_DECORATOR"),
                        String('@fieldwise_init("implicit") is only valid on structs with a single field'),
                        d.at_off,
                        d.name_end,
                        line_index,
                    )
            else:
                # Check if struct declares an explicit matching fieldwise `__init__`.
                for ii in range(len(init_sigs)):
                    ref isig = init_sigs[ii]
                    if _is_copy_init_sig(isig):
                        continue
                    var non_self_types = List[String]()
                    for ai in range(len(isig.args)):
                        ref a = isig.args[ai]
                        if (
                            a.name == "self"
                            or a.is_self
                            or a.is_synthetic
                            or a.convention == ArgConvention.OUT
                        ):
                            continue
                        if a.passing_kind == PassingKind.IMPLICIT:
                            continue
                        non_self_types.append(_trim_str(a.type_name))
                    if len(non_self_types) == field_count and field_count > 0:
                        var all_match = True
                        for fi in range(field_count):
                            var ft = _trim_str(field_types[fi])
                            var at = non_self_types[fi]
                            if at != ft and not (at.startswith("Self.") and ft == at) and not (ft.startswith("Self.") and at == String(ft[byte = 5 :])) and not (at.startswith("Self.") and String(at[byte = 5 :]) == ft):
                                all_match = False
                                break
                        if all_match:
                            var notes = List[DiagNote]()
                            if ii < len(init_offsets):
                                var ioff = init_offsets[ii]
                                var ipos = line_index.line_col(ioff[0])
                                notes.append(
                                    DiagNote(
                                        String("initializer declared here"),
                                        TextSpan(
                                            body.file_path,
                                            ioff[0],
                                            ioff[1],
                                            ipos[0],
                                            ipos[1],
                                        ),
                                    )
                                )
                            _ = body.emit_error(
                                String("E_DECORATOR"),
                                String(
                                    t"'{type_name}' has an explicitly declared fieldwise initializer"
                                ),
                                d.at_off,
                                d.name_end,
                                line_index,
                                notes,
                            )
                            break
        elif dn == "register_passable":
            var is_triv = len(d.args) == 1 and d.args[0].is_string and d.args[0].string_value == "trivial"
            if is_triv:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        'decorator @register_passable("trivial") is removed, conform to TrivialRegisterPassable trait instead'
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
            else:
                _ = body.emit_error(
                    String("E_DECORATOR"),
                    String(
                        "decorator @register_passable is removed, conform to RegisterPassable trait instead"
                    ),
                    d.at_off,
                    d.name_end,
                    line_index,
                )
        elif dn.byte_length() > 0 and not is_known_valid_decorator_name(dn):
            _ = body.emit_error(
                String("E_UNKNOWN_DECL"),
                String(t"use of unknown declaration '{dn}'"),
                d.at_off,
                d.name_end,
                line_index,
            )


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:5064-5089
def validate_struct_field_decorators_d2(
    arena: GreenArena,
    dec_nodes: List[Tuple[GreenHandle, UInt32]],
    owner_name: String,
    owner_members: Set[String],
    known_types: Set[String],
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Validate decorators attached to a struct field (`@__address_space`, `@__annotation`)."""
    if not config.enable_lints or not config.check_decorator_syntax:
        return
    for i in range(len(dec_nodes)):
        var d = parse_decorator_line_info(
            _node_text(arena, dec_nodes[i][0]), dec_nodes[i][1]
        )
        if _has_syntax_error_in_dec(d, line_index, config, body):
            continue
        if d.name == "__address_space":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String(
                    "struct fields can't have an address space; put @__address_space on the 'var' that holds the struct"
                ),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif d.name == "__annotation":
            _validate_annotation_decorator(
                d, owner_name, owner_members, known_types, line_index, body
            )
        elif d.name == "__doc_inline":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__doc_inline is only supported on import statements"),
                d.at_off,
                d.name_end,
                line_index,
            )
        elif (
            d.name.byte_length() > 0
            and d.name != "doc_hidden"
            and d.name != "__allow_legacy_any_origin_fields"
            and not is_known_valid_decorator_name(d.name)
        ):
            _ = body.emit_error(
                String("E_UNKNOWN_DECL"),
                String(t"use of unknown declaration '{d.name}'"),
                d.at_off,
                d.name_end,
                line_index,
            )


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:888-954,1017-1035,1252-1258,5740-5742
def validate_local_var_decorators_d2(
    arena: GreenArena,
    dec_nodes: List[Tuple[GreenHandle, UInt32]],
    var_names_count: Int,
    stmt_kw_off: UInt32,
    stmt_kw_len: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
) -> Tuple[Bool, UInt8, String]:
    """Validate sibling decorators on a function-body `var` statement.

    Returns `(has_addr_space, addr_space_kind, addr_space_display)`.
    """
    var has_as = False
    var as_kind: UInt8 = 0
    var as_disp = String("")
    if not config.enable_lints or not config.check_decorator_syntax:
        return (False, UInt8(0), String(""))
    var kw_end = stmt_kw_off + stmt_kw_len
    for i in range(len(dec_nodes)):
        var d = parse_decorator_line_info(
            _node_text(arena, dec_nodes[i][0]), dec_nodes[i][1]
        )
        if _has_syntax_error_in_dec(d, line_index, config, body):
            continue
        if d.name != "__address_space":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String(
                    "'var' statement in function body does not support decorators; remove the decorator"
                ),
                stmt_kw_off,
                kw_end,
                line_index,
            )
            continue
        if has_as:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__address_space is specified more than once; remove the duplicate"),
                d.at_off,
                d.name_end,
                line_index,
            )
            continue
        has_as = True
        if not d.has_parens or len(d.args) != 1 or d.args[0].is_keyword:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__address_space takes a single positional 'AddressSpace' argument"),
                d.at_off,
                d.name_end,
                line_index,
            )
            continue
        if var_names_count > 1:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__address_space only applies to a 'var' that declares a single name"),
                stmt_kw_off,
                kw_end,
                line_index,
            )
            continue
        var cls = resolve_address_space_display(d.args[0].raw_value)
        as_kind = cls[0]
        as_disp = cls[1]
        var a_s = d.abs_off + UInt32(d.args[0].val_rel_start)
        var a_e = d.abs_off + UInt32(d.args[0].val_rel_end)
        if as_kind == UInt8(3):
            _ = body.emit_error(
                String("E_IMPLICIT_CONVERT"),
                String(
                    t'cannot implicitly convert \'StringLiteral["{as_disp}"]\' value to \'AddressSpace\''
                ),
                a_s,
                a_e,
                line_index,
            )
            has_as = False
        elif as_kind == UInt8(4):
            _ = body.emit_error(
                String("E_IMPLICIT_CONVERT"),
                String(
                    t"cannot implicitly convert 'IntLiteral[{as_disp}]' value to 'AddressSpace'"
                ),
                a_s,
                a_e,
                line_index,
            )
            has_as = False
        elif as_kind == UInt8(5):
            _ = body.emit_error(
                String("E_NO_ATTR"),
                String(t"'AddressSpace' value has no attribute '{as_disp}'"),
                a_s,
                a_e,
                line_index,
            )
            has_as = False
    return (has_as, as_kind, as_disp^)


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1017-1035,1252-1258,5740-5742
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:508-515
def validate_pending_stmt_decorators_d2(
    arena: GreenArena,
    dec_nodes: List[Tuple[GreenHandle, UInt32]],
    target_kind: SyntaxKind,
    target_kw_text: String,
    in_fn: Bool,
    in_type: Bool,
    stmt_off: UInt32,
    stmt_end: UInt32,
    stmt_indent_cols: Int,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Diagnose decorators attached to unsupported statements (`comptime`, `while`, expr, floating)."""
    if not config.enable_lints or not config.check_decorator_syntax or len(dec_nodes) == 0:
        return
    var first_d = parse_decorator_line_info(
        _node_text(arena, dec_nodes[0][0]), dec_nodes[0][1]
    )
    if _has_syntax_error_in_dec(first_d, line_index, config, body):
        return
    # Floating / mismatched-indent decorator (e.g. `decorators_diags.mojo:62-63`).
    var dec_col = Int(line_index.line_col(first_d.at_off)[1])
    var stmt_col = Int(line_index.line_col(stmt_off)[1])
    _ = stmt_indent_cols
    if stmt_col < dec_col:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String(
                "decorator must be followed by a definition on the next line; remove any blank lines between them"
            ),
            first_d.at_off,
            first_d.name_end,
            line_index,
        )
        return
    if target_kind == SyntaxKind.DECL_COMPTIME or target_kind == SyntaxKind.DECL_ALIAS:
        if in_fn:
            _ = body.emit_error(
                String("E_DECORATOR"),
                String(
                    "'comptime' statement in function body does not support decorators; remove the decorator"
                ),
                stmt_off,
                stmt_end,
                line_index,
            )
            return
        if first_d.name == "__annotation":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String(
                    "decorator on this statement is unsupported; remove, replace, or correct the decorator"
                ),
                first_d.at_off,
                first_d.name_end,
                line_index,
            )
            return
        if first_d.name == "__doc_inline":
            _ = body.emit_error(
                String("E_DECORATOR"),
                String("@__doc_inline is only supported on import statements"),
                first_d.at_off,
                first_d.name_end,
                line_index,
            )
            return
        _ = in_type
        return
    if target_kind == SyntaxKind.COMPOUND_STMT and target_kw_text.byte_length() > 0:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String(
                t"'{target_kw_text}' statement does not support decorators; remove the decorator"
            ),
            stmt_off,
            stmt_end,
            line_index,
        )
        return
    if target_kind == SyntaxKind.STMT_LINE:
        _ = body.emit_error(
            String("E_DECORATOR"),
            String("statement does not support decorators; remove the decorator"),
            stmt_off,
            stmt_end,
            line_index,
        )


# ===----------------------------------------------------------------------===#
# Constant-condition dead-code warnings
# ===----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:5035-5064
def check_const_if_warning(
    const_val: Bool,
    cond_start: UInt32,
    cond_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    if const_val:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("'if' condition always evaluates to 'True'; 'else' branch is unreachable"),
            cond_start,
            cond_end,
            line_index,
        )
    else:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("'if' condition always evaluates to 'False'; 'if' branch is unreachable"),
            cond_start,
            cond_end,
            line_index,
        )


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:4376-4402
def check_const_bool_binop_warning(
    is_and: Bool,
    lhs_const_val: Bool,
    expr_start: UInt32,
    expr_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
) -> Bool:
    """Emit dead-code warning for constant LHS of `and`/`or`. Returns True if RHS is unreachable."""
    if is_and and not lhs_const_val:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("unreachable code on right side of 'False and ...'"),
            expr_start,
            expr_end,
            line_index,
        )
        return True
    if not is_and and lhs_const_val:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("unreachable code on right side of 'True or ...'"),
            expr_start,
            expr_end,
            line_index,
        )
        return True
    if not is_and and not lhs_const_val:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("constant value on left side of 'False or ...'"),
            expr_start,
            expr_end,
            line_index,
        )
        return False
    _ = body.emit_warning(
        String("W_DEAD_CODE"),
        String("constant value on left side of 'True and ...'"),
        expr_start,
        expr_end,
        line_index,
    )
    return False


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:4770-4795
def check_const_ternary_warning(
    cond_val: Bool,
    in_comptime_ctx: Bool,
    expr_start: UInt32,
    expr_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    """Emit dead-code warning for runtime ternary `a if True/False else b`.

    Skipped in comptime/param contexts (avoids 316 FPs in `kernels/.../tuning_configs.mojo`).
    """
    if in_comptime_ctx:
        return
    if cond_val:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("right hand side expression of 'if True' is dead"),
            expr_start,
            expr_end,
            line_index,
        )
    else:
        _ = body.emit_warning(
            String("W_DEAD_CODE"),
            String("left hand side expression of 'if False' is dead"),
            expr_start,
            expr_end,
            line_index,
        )


# ===----------------------------------------------------------------------===#
# Explicit materialization, deprecated `@implicit`, & AddressSpace checks
# ===----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/IREmitter.cpp:595-629
def emit_cannot_materialize_error(
    type_name: String,
    var_name: String,
    can_global_constant: Bool,
    expr_start: UInt32,
    expr_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
    fixit_start: UInt32 = UInt32(0),
    fixit_end: UInt32 = UInt32(0),
):
    var s_pos = line_index.line_col(expr_start)
    var notes = List[DiagNote]()
    notes.append(
        DiagNote(
            String("use 'materialize' to materialize into a mutable stack object"),
            TextSpan(body.file_path, expr_start, expr_end, s_pos[0], s_pos[1]),
        )
    )
    if can_global_constant:
        notes.append(
            DiagNote(
                String("or use 'global_constant' to materialize into global constant memory"),
                TextSpan(body.file_path, expr_start, expr_end, s_pos[0], s_pos[1]),
            )
        )
    var fixits = List[DiagFixIt]()
    if fixit_end > fixit_start:
        var fs_pos = line_index.line_col(fixit_start)
        var fe_pos = line_index.line_col(fixit_end)
        fixits.append(
            DiagFixIt(
                fs_pos[0],
                fs_pos[1],
                fe_pos[0],
                fe_pos[1],
                String(t"materialize[{var_name}]()"),
            )
        )
    _ = body.emit_error(
        String("E_MATERIALIZE"),
        String(
            t"cannot materialize comptime value of type '{type_name}' to runtime because it is not 'ImplicitlyCopyable'"
        ),
        expr_start,
        expr_end,
        line_index,
        notes,
        False,
        fixits,
    )


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:996-1013
def emit_deprecated_implicit_conversion_warning(
    src_type: String,
    dst_type: String,
    decl_start: UInt32,
    decl_end: UInt32,
    expr_start: UInt32,
    expr_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    var epos = line_index.line_col(expr_start)
    var dpos = line_index.line_col(decl_start)
    var notes = List[DiagNote]()
    notes.append(
        DiagNote(
            String(t"call '{dst_type}(...)' explicitly"),
            TextSpan(body.file_path, expr_start, expr_end, epos[0], epos[1]),
        )
    )
    notes.append(
        DiagNote(
            String(t"implicit constructor for '{dst_type}' declared here"),
            TextSpan(body.file_path, decl_start, decl_end, dpos[0], dpos[1]),
        )
    )
    _ = body.emit_warning(
        String("W_DEPRECATED_IMPLICIT"),
        String(t"deprecated implicit conversion from '{src_type}' to '{dst_type}'"),
        expr_start,
        expr_end,
        line_index,
        notes,
    )


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1352-1380
def emit_address_space_deinit_error(
    var_name: String,
    as_display: String,
    type_name: String,
    is_generic_param: Bool,
    var_start: UInt32,
    var_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    if is_generic_param:
        _ = body.emit_error(
            String("E_ADDRESS_SPACE"),
            String(
                t"variable '{var_name}' in address space '{as_display}' must have a trivially deinitable type; add 'where is_trivially_deinitable[{type_name}]'"
            ),
            var_start,
            var_end,
            line_index,
        )
    else:
        _ = body.emit_error(
            String("E_ADDRESS_SPACE"),
            String(
                t"variable '{var_name}' in address space '{as_display}' must have a trivially deinitable type, not '{type_name}'"
            ),
            var_start,
            var_end,
            line_index,
        )


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:1851-1860
def emit_address_space_init_mismatch(
    actual_as_disp: String,
    expected_as_disp: String,
    init_start: UInt32,
    init_end: UInt32,
    expr_start: UInt32,
    expr_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    var ipos = line_index.line_col(init_start)
    var notes = List[DiagNote]()
    notes.append(
        DiagNote(
            String("function declared here"),
            TextSpan(body.file_path, init_start, init_end, ipos[0], ipos[1]),
        )
    )
    _ = body.emit_error(
        String("E_ADDRESS_SPACE"),
        String(
            t"invalid initialization: cannot initialize a value in address space '{actual_as_disp}' with an initializer for address space '{expected_as_disp}'"
        ),
        expr_start,
        expr_end,
        line_index,
        notes,
    )


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:108-113
def emit_address_space_arg_mismatch(
    fn_name: String,
    arg_name: String,
    type_name: String,
    actual_as_disp: String,
    expected_as_disp: String,
    callee_start: UInt32,
    callee_end: UInt32,
    call_start: UInt32,
    call_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    var cpos = line_index.line_col(call_start)
    var fpos = line_index.line_col(callee_start)
    var notes = List[DiagNote]()
    notes.append(
        DiagNote(
            String(
                t"operand address space '{actual_as_disp}' doesn't match expected address space '{expected_as_disp}'"
            ),
            TextSpan(body.file_path, call_start, call_end, cpos[0], cpos[1]),
        )
    )
    notes.append(
        DiagNote(
            String("function declared here"),
            TextSpan(body.file_path, callee_start, callee_end, fpos[0], fpos[1]),
        )
    )
    _ = body.emit_error(
        String("E_ADDRESS_SPACE"),
        String(
            t"invalid call to '{fn_name}': value passed to '{arg_name}' cannot be converted from '{type_name}' to ref '{type_name}'"
        ),
        call_start,
        call_end,
        line_index,
        notes,
    )
