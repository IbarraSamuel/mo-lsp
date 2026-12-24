"""S0 spike: lossless green/red CST, LazyParsing body-skipping, and incremental indentation-block reparse.

Measures:
1. Lossless round-trip (`render(parse(s)) == s`) across the entire Mojo stdlib corpus (all `.mojo` files).
2. Incremental vs full parse structural + byte-for-byte equality across simulated edits on large stdlib files
   (single-line body edits, multi-line body edits, nested block edits, and boundary/crossing fallbacks).
3. Synthetic edge-case suite covering tabs, mixed indent, CRLF, triple single quotes, raw strings ending in `\\\\`,
   escaped newlines, decorators, interpolated `t`/`f` strings, and backtick identifiers.
4. Latency benchmarks (median / p95 / p99) for full parse, lazy decl-header body-skip parse, top-level skip parse,
   and incremental single-block edits on large stdlib files.
"""

from std.collections import List
from std.memory import ArcPointer
from std.os import listdir
from std.sys import size_of
from std.time import perf_counter_ns


# ---------------------------------------------------------------------------
# Parse modes & syntax kinds
# ---------------------------------------------------------------------------

comptime PARSE_FULL: UInt8 = 0
comptime PARSE_LAZY_DECL: UInt8 = 1
comptime PARSE_TOP_SKIP: UInt8 = 2

# Node / token flags (bitmask)
comptime FLAG_UNCLOSED_DELIM: UInt16 = 1 << 0
comptime FLAG_MISMATCH_DELIM: UInt16 = 1 << 1
comptime FLAG_UNCLOSED_STR: UInt16 = 1 << 2
comptime FLAG_UNCLOSED_TRIPLE: UInt16 = 1 << 3
comptime FLAG_UNCLOSED_BACKTICK: UInt16 = 1 << 4
comptime FLAG_HAS_TAB: UInt16 = 1 << 5
comptime FLAG_MIXED_INDENT: UInt16 = 1 << 6
comptime FLAG_HAS_CONTINUATION: UInt16 = 1 << 7
comptime FLAG_HAS_TRIPLE: UInt16 = 1 << 8
comptime FLAG_EOF_NO_NL: UInt16 = 1 << 9
comptime FLAG_TRAILING_CONTINUATION: UInt16 = 1 << 10
comptime FLAG_HAS_LEX_ERROR: UInt16 = (
    FLAG_UNCLOSED_DELIM
    | FLAG_MISMATCH_DELIM
    | FLAG_UNCLOSED_STR
    | FLAG_UNCLOSED_TRIPLE
    | FLAG_UNCLOSED_BACKTICK
)

# Header classifications
comptime HDR_NONE: UInt8 = 0
comptime HDR_DECL_FUNC: UInt8 = 1
comptime HDR_DECL_TYPE: UInt8 = 2
comptime HDR_COMPOUND: UInt8 = 3

# Line classifications
comptime LINE_BLANK: UInt8 = 0
comptime LINE_COMMENT: UInt8 = 1
comptime LINE_CODE: UInt8 = 2


@fieldwise_init
struct SyntaxKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    var value: UInt8

    # Interior node kinds
    comptime module = Self(0)
    comptime decl_func = Self(1)
    comptime decl_type = Self(2)
    comptime compound_stmt = Self(3)
    comptime header = Self(4)
    comptime block = Self(5)
    comptime stmt_line = Self(6)
    comptime trivia_group = Self(7)

    # Leaf token kinds
    comptime tok_ws = Self(16)
    comptime tok_newline = Self(17)
    comptime tok_continuation = Self(18)
    comptime tok_comment = Self(19)
    comptime tok_ident = Self(20)
    comptime tok_keyword = Self(21)
    comptime tok_backtick = Self(22)
    comptime tok_number = Self(23)
    comptime tok_string = Self(24)
    comptime tok_punct = Self(25)
    comptime tok_skipped_body = Self(26)
    comptime tok_raw_line = Self(27)
    comptime tok_error = Self(28)

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value


# ---------------------------------------------------------------------------
# Immutable Green Tree (lengths + leaf text, NO absolute offsets, NO parents)
# ---------------------------------------------------------------------------


struct GreenToken(Copyable, Equatable, Movable):
    var kind: SyntaxKind
    var flags: UInt16
    var text_len: UInt32
    var text: String

    def __init__(
        out self,
        kind: SyntaxKind,
        flags: UInt16,
        var text: String,
    ):
        self.kind = kind
        self.flags = flags
        self.text_len = UInt32(text.byte_length())
        self.text = text^

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.flags = copy.flags
        self.text_len = copy.text_len
        self.text = copy.text

    def __eq__(self, other: Self) -> Bool:
        return (
            self.kind == other.kind
            and self.flags == other.flags
            and self.text_len == other.text_len
            and self.text == other.text
        )


struct GreenChild(Copyable, Movable):
    """Tagged child slot: either an inline GreenToken or an Arc-shared GreenNode."""

    var is_node: Bool
    var text_len: UInt32
    var flags: UInt16
    var token: Optional[GreenToken]
    var node: Optional[GreenNode]

    def __init__(out self, var tok: GreenToken):
        self.is_node = False
        self.text_len = tok.text_len
        self.flags = tok.flags
        self.token = tok^
        self.node = None

    def __init__(out self, var n: GreenNode):
        self.is_node = True
        self.text_len = n.text_len()
        self.flags = n.flags()
        self.token = None
        self.node = n^

    def __init__(out self, *, copy: Self):
        self.is_node = copy.is_node
        self.text_len = copy.text_len
        self.flags = copy.flags
        self.token = copy.token.copy()
        self.node = copy.node.copy()


struct GreenNodeData(Copyable, Movable):
    """Immutable interior CST node storing only length, metadata, and children."""

    var kind: SyntaxKind
    var flags: UInt16
    var indent_cols: Int16
    var text_len: UInt32
    var children: List[GreenChild]

    def __init__(
        out self,
        kind: SyntaxKind,
        flags: UInt16,
        indent_cols: Int16,
        text_len: UInt32,
        var children: List[GreenChild],
    ):
        self.kind = kind
        self.flags = flags
        self.indent_cols = indent_cols
        self.text_len = text_len
        self.children = children^

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.flags = copy.flags
        self.indent_cols = copy.indent_cols
        self.text_len = copy.text_len
        self.children = copy.children.copy()


struct GreenNode(Copyable, Movable):
    """Cheaply copyable handle to an immutable Arc-shared GreenNodeData."""

    var _ptr: ArcPointer[GreenNodeData]

    def __init__(out self, var data: GreenNodeData):
        self._ptr = ArcPointer(data^)

    def __init__(out self, *, copy: Self):
        self._ptr = copy._ptr

    def kind(self) -> SyntaxKind:
        return self._ptr[].kind

    def flags(self) -> UInt16:
        return self._ptr[].flags

    def indent_cols(self) -> Int16:
        return self._ptr[].indent_cols

    def text_len(self) -> UInt32:
        return self._ptr[].text_len

    def child_count(self) -> Int:
        return len(self._ptr[].children)

    def children_ref(ref self) -> ref[self._ptr[]] List[GreenChild]:
        return self._ptr[].children

    def child_offset(self, idx: Int) -> UInt32:
        var acc: UInt32 = 0
        for i in range(idx):
            acc += self._ptr[].children[i].text_len
        return acc


def _make_node(
    kind: SyntaxKind,
    indent_cols: Int16,
    var children: List[GreenChild],
    extra_flags: UInt16 = 0,
) -> GreenNode:
    var total_len: UInt32 = 0
    var flags = extra_flags
    for i in range(len(children)):
        total_len += children[i].text_len
        flags |= children[i].flags
    return GreenNode(
        GreenNodeData(kind, flags, indent_cols, total_len, children^)
    )


def green_equals(a: GreenNode, b: GreenNode) -> Bool:
    """Deep structural + exact text equality check between two green trees."""
    if a.kind() != b.kind():
        return False
    if a.flags() != b.flags():
        return False
    if a.indent_cols() != b.indent_cols():
        return False
    if a.text_len() != b.text_len():
        return False
    var n = a.child_count()
    if n != b.child_count():
        return False
    for i in range(n):
        ref ca = a.children_ref()[i]
        ref cb = b.children_ref()[i]
        if ca.is_node != cb.is_node:
            return False
        if ca.text_len != cb.text_len or ca.flags != cb.flags:
            return False
        if ca.is_node:
            if not green_equals(ca.node.value(), cb.node.value()):
                return False
        else:
            if ca.token.value() != cb.token.value():
                return False
    return True


def _render_into(node: GreenNode, mut out: List[UInt8]):
    var n = node.child_count()
    for i in range(n):
        ref ch = node.children_ref()[i]
        if ch.is_node:
            _render_into(ch.node.value(), out)
        else:
            var bs = ch.token.value().text.as_bytes()
            for j in range(len(bs)):
                out.append(bs[j])


def render_green(node: GreenNode) -> String:
    """Reconstruct exact UTF-8 source bytes solely from the green tree."""
    var out = List[UInt8](capacity=Int(node.text_len()))
    _render_into(node, out)
    return String(unsafe_from_utf8=out)


def render_bytes_eq(node: GreenNode, expected: String) -> Bool:
    var exp_bs = expected.as_bytes()
    if Int(node.text_len()) != len(exp_bs):
        return False
    var out = List[UInt8](capacity=len(exp_bs))
    _render_into(node, out)
    if len(out) != len(exp_bs):
        return False
    for i in range(len(exp_bs)):
        if out[i] != exp_bs[i]:
            return False
    return True


# ---------------------------------------------------------------------------
# Cheap Red Cursor (computes absolute offsets on demand)
# ---------------------------------------------------------------------------


struct RedNode(Copyable, Movable):
    """Lightweight ephemeral view over a GreenNode carrying its computed offset."""

    var green: GreenNode
    var offset: UInt32
    var child_idx: Int

    def __init__(
        out self, var green: GreenNode, offset: UInt32, child_idx: Int = -1
    ):
        self.green = green^
        self.offset = offset
        self.child_idx = child_idx

    def __init__(out self, *, copy: Self):
        self.green = copy.green.copy()
        self.offset = copy.offset
        self.child_idx = copy.child_idx

    def start(self) -> UInt32:
        return self.offset

    def end(self) -> UInt32:
        return self.offset + self.green.text_len()

    def child_node(self, idx: Int) -> RedNode:
        var off = self.offset
        for i in range(idx):
            off += self.green.children_ref()[i].text_len
        return RedNode(
            self.green.children_ref()[idx].node.value().copy(), off, idx
        )


struct PathFrame(Copyable, Movable):
    var node: GreenNode
    var child_idx: Int
    var abs_offset: UInt32

    def __init__(
        out self, var node: GreenNode, child_idx: Int, abs_offset: UInt32
    ):
        self.node = node^
        self.child_idx = child_idx
        self.abs_offset = abs_offset

    def __init__(out self, *, copy: Self):
        self.node = copy.node.copy()
        self.child_idx = copy.child_idx
        self.abs_offset = copy.abs_offset


struct TreeStats(Copyable, Movable):
    var nodes: Int
    var tokens: Int
    var skipped_bodies: Int
    var skipped_bytes: Int
    var blocks: Int

    def __init__(out self):
        self.nodes = 0
        self.tokens = 0
        self.skipped_bodies = 0
        self.skipped_bytes = 0
        self.blocks = 0

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes
        self.tokens = copy.tokens
        self.skipped_bodies = copy.skipped_bodies
        self.skipped_bytes = copy.skipped_bytes
        self.blocks = copy.blocks


def collect_stats(node: GreenNode, mut stats: TreeStats):
    stats.nodes += 1
    if node.kind() == SyntaxKind.block:
        stats.blocks += 1
    var n = node.child_count()
    for i in range(n):
        ref ch = node.children_ref()[i]
        if ch.is_node:
            collect_stats(ch.node.value(), stats)
        else:
            stats.tokens += 1
            if ch.token.value().kind == SyntaxKind.tok_skipped_body:
                stats.skipped_bodies += 1
                stats.skipped_bytes += Int(ch.text_len)


# ---------------------------------------------------------------------------
# Byte / lexical helpers (Mojo 1.3.0 aware)
# ---------------------------------------------------------------------------


@always_inline
def _is_alpha(b: UInt8) -> Bool:
    return (b >= UInt8(ord("a")) and b <= UInt8(ord("z"))) or (
        b >= UInt8(ord("A")) and b <= UInt8(ord("Z"))
    )


@always_inline
def _is_digit(b: UInt8) -> Bool:
    return b >= UInt8(ord("0")) and b <= UInt8(ord("9"))


@always_inline
def _is_ident_start(b: UInt8) -> Bool:
    return _is_alpha(b) or b == UInt8(ord("_"))


@always_inline
def _is_ident_cont(b: UInt8) -> Bool:
    return (
        _is_alpha(b)
        or _is_digit(b)
        or b == UInt8(ord("_"))
        or b == UInt8(ord("$"))
    )


@always_inline
def _is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord("'")) or b == UInt8(ord('"'))


@always_inline
def _is_eol(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


@always_inline
def _consume_eol(bytes: Span[UInt8, _], pos: Int, end: Int) -> Int:
    if pos >= end:
        return pos
    var b = bytes[pos]
    if b == UInt8(ord("\r")):
        if pos + 1 < end and bytes[pos + 1] == UInt8(ord("\n")):
            return pos + 2
        return pos + 1
    if b == UInt8(ord("\n")):
        return pos + 1
    return pos


@always_inline
def _match_ci(b: UInt8, lower: UInt8) -> Bool:
    return b == lower or b == (lower - 32)


@always_inline
def _is_triple_at(
    bytes: Span[UInt8, _], pos: Int, end: Int, quote: UInt8
) -> Bool:
    return (
        pos + 2 < end
        and bytes[pos] == quote
        and bytes[pos + 1] == quote
        and bytes[pos + 2] == quote
    )


@fieldwise_init
struct StrPrefix(ImplicitlyCopyable, TrivialRegisterPassable):
    var matched: Bool
    var is_raw: Bool
    var is_triple: Bool
    var is_interp: Bool
    var quote: UInt8
    var prefix_len: Int


def _detect_str_prefix(bytes: Span[UInt8, _], pos: Int, end: Int) -> StrPrefix:
    if pos >= end:
        return StrPrefix(False, False, False, False, 0, 0)
    var b0 = bytes[pos]
    if _is_quote(b0):
        return StrPrefix(
            True, False, _is_triple_at(bytes, pos, end, b0), False, b0, 0
        )
    if pos + 1 < end and _is_quote(bytes[pos + 1]):
        var q = bytes[pos + 1]
        var tr = _is_triple_at(bytes, pos + 1, end, q)
        if _match_ci(b0, UInt8(ord("r"))):
            return StrPrefix(True, True, tr, False, q, 1)
        if _match_ci(b0, UInt8(ord("b"))):
            return StrPrefix(True, False, tr, False, q, 1)
        if _match_ci(b0, UInt8(ord("t"))) or _match_ci(b0, UInt8(ord("f"))):
            return StrPrefix(True, False, tr, True, q, 1)
    if pos + 2 < end and _is_quote(bytes[pos + 2]):
        var b1 = bytes[pos + 1]
        var q = bytes[pos + 2]
        var tr = _is_triple_at(bytes, pos + 2, end, q)
        var r0 = _match_ci(b0, UInt8(ord("r")))
        var r1 = _match_ci(b1, UInt8(ord("r")))
        var tf0 = _match_ci(b0, UInt8(ord("t"))) or _match_ci(
            b0, UInt8(ord("f"))
        )
        var tf1 = _match_ci(b1, UInt8(ord("t"))) or _match_ci(
            b1, UInt8(ord("f"))
        )
        if (r0 and tf1) or (tf0 and r1):
            return StrPrefix(True, True, tr, True, q, 2)
        if (r0 and _match_ci(b1, UInt8(ord("b")))) or (
            _match_ci(b0, UInt8(ord("b"))) and r1
        ):
            return StrPrefix(True, True, tr, False, q, 2)
    return StrPrefix(False, False, False, False, 0, 0)


def _skip_plain_str(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    quote: UInt8,
    is_triple: Bool,
    is_raw: Bool,
) -> UInt16:
    """Assumes `pos` is right after the opening quote(s). Returns error flags."""
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("\\")):
            if is_raw:
                if pos + 1 < end and (
                    bytes[pos + 1] == quote
                    or bytes[pos + 1] == UInt8(ord("\\"))
                ):
                    pos += 2
                elif (
                    not is_triple and pos + 1 < end and _is_eol(bytes[pos + 1])
                ):
                    pos = _consume_eol(bytes, pos + 1, end)
                else:
                    pos += 1
            else:
                if pos + 1 < end and _is_eol(bytes[pos + 1]):
                    pos = _consume_eol(bytes, pos + 1, end)
                elif pos + 1 < end:
                    pos += 2
                else:
                    pos += 1
            continue
        if is_triple:
            if _is_triple_at(bytes, pos, end, quote):
                pos += 3
                return 0
            if _is_eol(b):
                pos = _consume_eol(bytes, pos, end)
            else:
                pos += 1
        else:
            if b == quote:
                pos += 1
                return 0
            if _is_eol(b):
                return FLAG_UNCLOSED_STR
            pos += 1
    if is_triple:
        return FLAG_UNCLOSED_TRIPLE
    return FLAG_UNCLOSED_STR


def _skip_interp_expr(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    is_triple: Bool,
    depth: Int,
) -> UInt16:
    """Assumes `bytes[pos] == '{'`. Scans through matching '}' handling nested strings/braces."""
    if depth > 20:
        pos += 1
        return FLAG_UNCLOSED_STR
    pos += 1
    var brace_depth = 1
    var paren_depth = 0
    var in_fmt = False
    while pos < end and brace_depth > 0:
        var b = bytes[pos]
        if b == UInt8(ord("{")):
            brace_depth += 1
            pos += 1
        elif b == UInt8(ord("}")):
            brace_depth -= 1
            if brace_depth == 0:
                pos += 1
                return 0
            pos += 1
        elif b == UInt8(ord("(")) or b == UInt8(ord("[")):
            paren_depth += 1
            pos += 1
        elif b == UInt8(ord(")")) or b == UInt8(ord("]")):
            if paren_depth > 0:
                paren_depth -= 1
            pos += 1
        elif (
            brace_depth == 1
            and paren_depth == 0
            and not in_fmt
            and b == UInt8(ord(":"))
            and not (pos + 1 < end and bytes[pos + 1] == UInt8(ord("=")))
        ):
            in_fmt = True
            pos += 1
        elif is_triple and not in_fmt and b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
        elif b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                pos = _consume_eol(bytes, pos + 1, end)
            elif pos + 1 < end:
                pos += 2
            else:
                pos += 1
        elif _is_eol(b):
            if not is_triple:
                return FLAG_UNCLOSED_STR
            pos = _consume_eol(bytes, pos, end)
        elif _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                if pfx.is_interp:
                    var fl = _skip_interp_str(
                        bytes,
                        pos,
                        end,
                        pfx.quote,
                        pfx.is_triple,
                        pfx.is_raw,
                        depth + 1,
                    )
                    if fl != 0:
                        return fl
                else:
                    var fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                    if fl != 0:
                        return fl
            else:
                pos += 1
                while pos < end and _is_ident_cont(bytes[pos]):
                    pos += 1
        elif _is_quote(b):
            var tr = _is_triple_at(bytes, pos, end, b)
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            if fl != 0:
                return fl
        else:
            pos += 1
    if is_triple:
        return FLAG_UNCLOSED_TRIPLE
    return FLAG_UNCLOSED_STR


def _skip_interp_str(
    bytes: Span[UInt8, _],
    mut pos: Int,
    end: Int,
    quote: UInt8,
    is_triple: Bool,
    is_raw: Bool,
    depth: Int,
) -> UInt16:
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("{")):
            if pos + 1 < end and bytes[pos + 1] == UInt8(ord("{")):
                pos += 2
                continue
            var fl = _skip_interp_expr(bytes, pos, end, is_triple, depth)
            if fl != 0:
                return fl
            continue
        if b == UInt8(ord("}")):
            if pos + 1 < end and bytes[pos + 1] == UInt8(ord("}")):
                pos += 2
                continue
            pos += 1
            continue
        if b == UInt8(ord("\\")):
            if is_raw:
                if pos + 1 < end and (
                    bytes[pos + 1] == quote
                    or bytes[pos + 1] == UInt8(ord("\\"))
                ):
                    pos += 2
                elif (
                    not is_triple and pos + 1 < end and _is_eol(bytes[pos + 1])
                ):
                    pos = _consume_eol(bytes, pos + 1, end)
                else:
                    pos += 1
            else:
                if pos + 1 < end and _is_eol(bytes[pos + 1]):
                    pos = _consume_eol(bytes, pos + 1, end)
                elif pos + 1 < end:
                    pos += 2
                else:
                    pos += 1
            continue
        if is_triple:
            if _is_triple_at(bytes, pos, end, quote):
                pos += 3
                return 0
            if _is_eol(b):
                pos = _consume_eol(bytes, pos, end)
            else:
                pos += 1
        else:
            if b == quote:
                pos += 1
                return 0
            if _is_eol(b):
                return FLAG_UNCLOSED_STR
            pos += 1
    if is_triple:
        return FLAG_UNCLOSED_TRIPLE
    return FLAG_UNCLOSED_STR


def _skip_backtick(bytes: Span[UInt8, _], mut pos: Int, end: Int) -> UInt16:
    """Assumes `bytes[pos] == '`'`. Scans to closing backtick or EOL."""
    pos += 1
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord("`")):
            pos += 1
            return 0
        if _is_eol(b):
            return FLAG_UNCLOSED_BACKTICK
        pos += 1
    return FLAG_UNCLOSED_BACKTICK


def _span_eq_kw(
    bytes: Span[UInt8, _], start: Int, end: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    if end - start != len(kbs):
        return False
    for i in range(len(kbs)):
        if bytes[start + i] != kbs[i]:
            return False
    return True


def _classify_keyword(bytes: Span[UInt8, _], start: Int, end: Int) -> Bool:
    var n = end - start
    if n < 2 or n > 11:
        return False
    var b0 = bytes[start]
    if b0 == UInt8(ord("d")):
        return _span_eq_kw(bytes, start, end, "def") or _span_eq_kw(
            bytes, start, end, "del"
        )
    if b0 == UInt8(ord("f")):
        return (
            _span_eq_kw(bytes, start, end, "fn")
            or _span_eq_kw(bytes, start, end, "for")
            or _span_eq_kw(bytes, start, end, "from")
            or _span_eq_kw(bytes, start, end, "finally")
        )
    if b0 == UInt8(ord("s")):
        return _span_eq_kw(bytes, start, end, "struct")
    if b0 == UInt8(ord("t")):
        return _span_eq_kw(bytes, start, end, "trait") or _span_eq_kw(
            bytes, start, end, "try"
        )
    if b0 == UInt8(ord("c")):
        return (
            _span_eq_kw(bytes, start, end, "class")
            or _span_eq_kw(bytes, start, end, "case")
            or _span_eq_kw(bytes, start, end, "comptime")
            or _span_eq_kw(bytes, start, end, "continue")
        )
    if b0 == UInt8(ord("e")):
        return (
            _span_eq_kw(bytes, start, end, "enum")
            or _span_eq_kw(bytes, start, end, "elif")
            or _span_eq_kw(bytes, start, end, "else")
            or _span_eq_kw(bytes, start, end, "except")
        )
    if b0 == UInt8(ord("i")):
        return (
            _span_eq_kw(bytes, start, end, "if")
            or _span_eq_kw(bytes, start, end, "in")
            or _span_eq_kw(bytes, start, end, "is")
            or _span_eq_kw(bytes, start, end, "import")
        )
    if b0 == UInt8(ord("w")):
        return (
            _span_eq_kw(bytes, start, end, "with")
            or _span_eq_kw(bytes, start, end, "while")
            or _span_eq_kw(bytes, start, end, "where")
        )
    if b0 == UInt8(ord("r")):
        return (
            _span_eq_kw(bytes, start, end, "return")
            or _span_eq_kw(bytes, start, end, "raise")
            or _span_eq_kw(bytes, start, end, "raises")
            or _span_eq_kw(bytes, start, end, "read")
            or _span_eq_kw(bytes, start, end, "ref")
        )
    if b0 == UInt8(ord("v")):
        return _span_eq_kw(bytes, start, end, "var")
    if b0 == UInt8(ord("m")):
        return _span_eq_kw(bytes, start, end, "match") or _span_eq_kw(
            bytes, start, end, "mut"
        )
    if b0 == UInt8(ord("p")):
        return _span_eq_kw(bytes, start, end, "pass")
    if b0 == UInt8(ord("b")):
        return _span_eq_kw(bytes, start, end, "break")
    if b0 == UInt8(ord("a")):
        return (
            _span_eq_kw(bytes, start, end, "and")
            or _span_eq_kw(bytes, start, end, "as")
            or _span_eq_kw(bytes, start, end, "assert")
            or _span_eq_kw(bytes, start, end, "async")
            or _span_eq_kw(bytes, start, end, "await")
            or _span_eq_kw(bytes, start, end, "alias")
        )
    if b0 == UInt8(ord("o")):
        return (
            _span_eq_kw(bytes, start, end, "or")
            or _span_eq_kw(bytes, start, end, "out")
            or _span_eq_kw(bytes, start, end, "owned")
        )
    if b0 == UInt8(ord("n")):
        return _span_eq_kw(bytes, start, end, "not")
    if b0 == UInt8(ord("u")):
        return _span_eq_kw(bytes, start, end, "union")
    if b0 == UInt8(ord("y")):
        return _span_eq_kw(bytes, start, end, "yield")
    if b0 == UInt8(ord("_")):
        return (
            _span_eq_kw(bytes, start, end, "__extension")
            or _span_eq_kw(bytes, start, end, "__enum")
            or _span_eq_kw(bytes, start, end, "__union")
        )
    return False


def _classify_header_start(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> UInt8:
    var p = start
    var i = p
    while i < end and _is_ident_cont(bytes[i]):
        i += 1
    if i == p:
        return HDR_NONE
    if _span_eq_kw(bytes, p, i, "async"):
        var j = i
        while j < end and (
            bytes[j] == UInt8(ord(" ")) or bytes[j] == UInt8(ord("\t"))
        ):
            j += 1
        var k = j
        while k < end and _is_ident_cont(bytes[k]):
            k += 1
        if _span_eq_kw(bytes, j, k, "def") or _span_eq_kw(bytes, j, k, "fn"):
            return HDR_DECL_FUNC
        if _span_eq_kw(bytes, j, k, "for") or _span_eq_kw(bytes, j, k, "with"):
            return HDR_COMPOUND
        return HDR_NONE
    if _span_eq_kw(bytes, p, i, "def") or _span_eq_kw(bytes, p, i, "fn"):
        return HDR_DECL_FUNC
    if (
        _span_eq_kw(bytes, p, i, "struct")
        or _span_eq_kw(bytes, p, i, "trait")
        or _span_eq_kw(bytes, p, i, "class")
        or _span_eq_kw(bytes, p, i, "enum")
        or _span_eq_kw(bytes, p, i, "__enum")
        or _span_eq_kw(bytes, p, i, "union")
        or _span_eq_kw(bytes, p, i, "__union")
        or _span_eq_kw(bytes, p, i, "__extension")
    ):
        return HDR_DECL_TYPE
    if (
        _span_eq_kw(bytes, p, i, "if")
        or _span_eq_kw(bytes, p, i, "elif")
        or _span_eq_kw(bytes, p, i, "else")
        or _span_eq_kw(bytes, p, i, "for")
        or _span_eq_kw(bytes, p, i, "while")
        or _span_eq_kw(bytes, p, i, "with")
        or _span_eq_kw(bytes, p, i, "try")
        or _span_eq_kw(bytes, p, i, "except")
        or _span_eq_kw(bytes, p, i, "finally")
        or _span_eq_kw(bytes, p, i, "match")
        or _span_eq_kw(bytes, p, i, "case")
    ):
        return HDR_COMPOUND
    return HDR_NONE


# ---------------------------------------------------------------------------
# Logical line scanner & body skipper
# ---------------------------------------------------------------------------


@fieldwise_init
struct LineInfo(Copyable, ImplicitlyCopyable, Movable):
    var start: Int
    var end: Int
    var kind: UInt8
    var indent_cols: Int
    var is_decorator: Bool
    var header_kind: UInt8
    var has_block_colon: Bool
    var has_inline_suite: Bool
    var flags: UInt16


@always_inline
def _bracket_match(open_b: UInt8, close_b: UInt8) -> Bool:
    return (
        (open_b == UInt8(ord("(")) and close_b == UInt8(ord(")")))
        or (open_b == UInt8(ord("[")) and close_b == UInt8(ord("]")))
        or (open_b == UInt8(ord("{")) and close_b == UInt8(ord("}")))
    )


def _scan_indent(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Int, Int, UInt16]:
    """Returns `(pos_after_ws, indent_cols, flags)`."""
    var pos = start
    var cols = 0
    var has_sp = False
    var has_tab = False
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord(" ")):
            has_sp = True
            cols += 1
            pos += 1
        elif b == UInt8(ord("\t")):
            has_tab = True
            cols += 8 - (cols % 8)
            pos += 1
        else:
            break
    var flags: UInt16 = 0
    if has_tab:
        flags |= FLAG_HAS_TAB
        if has_sp:
            flags |= FLAG_MIXED_INDENT
    return (pos, cols, flags)


def scan_logical_line(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> LineInfo:
    """Scan one complete logical line starting at `start` (respecting brackets, strings, backticks, `\\` continuations)."""
    var ind = _scan_indent(bytes, start, end)
    var pos = ind[0]
    var indent_cols = ind[1]
    var flags = ind[2]

    if pos >= end:
        return LineInfo(
            start,
            end,
            LINE_BLANK,
            indent_cols,
            False,
            HDR_NONE,
            False,
            False,
            flags | FLAG_EOF_NO_NL,
        )

    var b0 = bytes[pos]
    if _is_eol(b0):
        pos = _consume_eol(bytes, pos, end)
        return LineInfo(
            start,
            pos,
            LINE_BLANK,
            indent_cols,
            False,
            HDR_NONE,
            False,
            False,
            flags,
        )
    if b0 == UInt8(ord("#")):
        while pos < end and not _is_eol(bytes[pos]):
            pos += 1
        if pos < end:
            pos = _consume_eol(bytes, pos, end)
        else:
            flags |= FLAG_EOF_NO_NL
        return LineInfo(
            start,
            pos,
            LINE_COMMENT,
            indent_cols,
            False,
            HDR_NONE,
            False,
            False,
            flags,
        )

    var is_decorator = b0 == UInt8(ord("@")) and (
        pos + 1 >= end or bytes[pos + 1] != UInt8(ord("="))
    )
    var header_kind = HDR_NONE if is_decorator else _classify_header_start(
        bytes, pos, end
    )

    var bstack = List[UInt8]()
    var last_sig_byte: UInt8 = 0
    var saw_depth0_colon = False
    var saw_token_after_d0_colon = False
    var ends_with_nl = False

    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
            pos += 1
            continue
        if _is_eol(b):
            pos = _consume_eol(bytes, pos, end)
            if len(bstack) == 0:
                ends_with_nl = True
                break
            continue
        if b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                flags |= FLAG_HAS_CONTINUATION
                pos = _consume_eol(bytes, pos + 1, end)
                if pos >= end:
                    flags |= FLAG_TRAILING_CONTINUATION | FLAG_EOF_NO_NL
                continue
            pos += 1
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if b == UInt8(ord("#")):
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            continue
        if b == UInt8(ord("`")):
            var fl = _skip_backtick(bytes, pos, end)
            flags |= fl
            last_sig_byte = UInt8(ord("a"))
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if _is_quote(b):
            var tr = _is_triple_at(bytes, pos, end, b)
            if tr:
                flags |= FLAG_HAS_TRIPLE
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            flags |= fl
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                if pfx.is_triple:
                    flags |= FLAG_HAS_TRIPLE
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                var fl: UInt16
                if pfx.is_interp:
                    fl = _skip_interp_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw, 0
                    )
                else:
                    fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                flags |= fl
                last_sig_byte = pfx.quote
            else:
                pos += 1
                while pos < end and _is_ident_cont(bytes[pos]):
                    pos += 1
                last_sig_byte = UInt8(ord("a"))
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            continue
        if (
            b == UInt8(ord("("))
            or b == UInt8(ord("["))
            or b == UInt8(ord("{"))
        ):
            bstack.append(b)
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            pos += 1
            continue
        if (
            b == UInt8(ord(")"))
            or b == UInt8(ord("]"))
            or b == UInt8(ord("}"))
        ):
            if len(bstack) > 0:
                if not _bracket_match(bstack[len(bstack) - 1], b):
                    flags |= FLAG_MISMATCH_DELIM
                _ = bstack.pop()
            else:
                flags |= FLAG_MISMATCH_DELIM
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            pos += 1
            continue
        if b == UInt8(ord(":")):
            if len(bstack) == 0 and header_kind != HDR_NONE:
                var is_walrus = pos + 1 < end and bytes[pos + 1] == UInt8(
                    ord("=")
                )
                if not is_walrus and not saw_depth0_colon:
                    saw_depth0_colon = True
                    last_sig_byte = b
                    pos += 1
                    continue
                if is_walrus:
                    pos += 2
                    last_sig_byte = UInt8(ord("="))
                    if saw_depth0_colon:
                        saw_token_after_d0_colon = True
                    continue
            last_sig_byte = b
            if saw_depth0_colon:
                saw_token_after_d0_colon = True
            pos += 1
            continue

        last_sig_byte = b
        if saw_depth0_colon:
            saw_token_after_d0_colon = True
        pos += 1

    if len(bstack) > 0:
        flags |= FLAG_UNCLOSED_DELIM
    if pos >= end and not ends_with_nl:
        flags |= FLAG_EOF_NO_NL

    var has_block_colon = (
        header_kind != HDR_NONE
        and saw_depth0_colon
        and not saw_token_after_d0_colon
        and last_sig_byte == UInt8(ord(":"))
    )
    var has_inline_suite = (
        header_kind != HDR_NONE and saw_depth0_colon and saw_token_after_d0_colon
    )
    return LineInfo(
        start,
        pos,
        LINE_CODE,
        indent_cols,
        is_decorator,
        header_kind,
        has_block_colon,
        has_inline_suite,
        flags,
    )


def _peek_next_code_indent(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, Int, Int]:
    """Skip blank/comment lines; returns `(found_code, code_indent, code_start_pos)`."""
    var p = start
    while p < end:
        var ind = _scan_indent(bytes, p, end)
        var q = ind[0]
        if q >= end:
            return (False, 0, end)
        var b = bytes[q]
        if _is_eol(b):
            p = _consume_eol(bytes, q, end)
            continue
        if b == UInt8(ord("#")):
            while q < end and not _is_eol(bytes[q]):
                q += 1
            p = _consume_eol(bytes, q, end)
            continue
        return (True, ind[1], p)
    return (False, 0, end)


def _skip_indented_body(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    body_indent: Int,
) -> Tuple[Int, UInt16]:
    """Fast LazyParsing body-skip: scan until next non-blank line with indent < body_indent.
    Respects multiline strings, raw strings, interpolated t/f strings, backticks, comments,
    backslash line continuations, and `()[]{}` brackets. Returns `(body_end, flags)`.
    """
    var p = start
    var last_in_block = start
    var flags: UInt16 = 0
    while p < end:
        var line = scan_logical_line(bytes, p, end)
        if line.kind == LINE_BLANK:
            flags |= line.flags & FLAG_HAS_TAB
            p = line.end
            continue
        if line.indent_cols < body_indent:
            break
        flags |= line.flags
        last_in_block = line.end
        p = line.end
    return (last_in_block, flags)


def _find_body_end(
    bytes: Span[UInt8, _], start: Int, end: Int, body_indent: Int
) -> Int:
    var p = start
    var last_in_block = start
    while p < end:
        var ind = _scan_indent(bytes, p, end)
        var q = ind[0]
        if q >= end:
            break
        var b = bytes[q]
        if _is_eol(b):
            p = _consume_eol(bytes, q, end)
            continue
        if ind[1] < body_indent:
            break
        if b == UInt8(ord("#")):
            while q < end and not _is_eol(bytes[q]):
                q += 1
            p = _consume_eol(bytes, q, end)
            last_in_block = p
            continue
        var line = scan_logical_line(bytes, p, end)
        last_in_block = line.end
        p = line.end
    return last_in_block


# ---------------------------------------------------------------------------
# Lossless tokenizer for a byte slice (used for headers, statements, full bodies)
# ---------------------------------------------------------------------------


def _slice_string(bytes: Span[UInt8, _], start: Int, end: Int) -> String:
    return String(unsafe_from_utf8=bytes[start:end])


def _emit_tok(
    mut out: List[GreenChild],
    bytes: Span[UInt8, _],
    kind: SyntaxKind,
    start: Int,
    end: Int,
    flags: UInt16 = 0,
):
    if end > start:
        out.append(
            GreenChild(GreenToken(kind, flags, _slice_string(bytes, start, end)))
        )


def _scan_number_end(bytes: Span[UInt8, _], start: Int, end: Int) -> Int:
    var p = start
    if (
        p + 1 < end
        and bytes[p] == UInt8(ord("0"))
        and (
            _match_ci(bytes[p + 1], UInt8(ord("x")))
            or _match_ci(bytes[p + 1], UInt8(ord("b")))
            or _match_ci(bytes[p + 1], UInt8(ord("o")))
        )
    ):
        p += 2
        while p < end and (
            _is_digit(bytes[p])
            or _is_alpha(bytes[p])
            or bytes[p] == UInt8(ord("_"))
        ):
            p += 1
        return p
    while p < end and (_is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))):
        p += 1
    if p < end and bytes[p] == UInt8(ord(".")):
        if p + 1 < end and bytes[p + 1] == UInt8(ord(".")):
            return p
        p += 1
        while p < end and (_is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))):
            p += 1
    if p < end and _match_ci(bytes[p], UInt8(ord("e"))):
        var q = p + 1
        if q < end and (
            bytes[q] == UInt8(ord("+")) or bytes[q] == UInt8(ord("-"))
        ):
            q += 1
        if q < end and _is_digit(bytes[q]):
            p = q
            while p < end and (
                _is_digit(bytes[p]) or bytes[p] == UInt8(ord("_"))
            ):
                p += 1
    if p < end and _match_ci(bytes[p], UInt8(ord("j"))):
        p += 1
    return p


def _scan_punct_end(bytes: Span[UInt8, _], pos: Int, end: Int) -> Int:
    var b = bytes[pos]
    var b1: UInt8 = bytes[pos + 1] if pos + 1 < end else 0
    var b2: UInt8 = bytes[pos + 2] if pos + 2 < end else 0
    # 3-char punctuators
    if b == UInt8(ord(".")) and b1 == UInt8(ord(".")) and b2 == UInt8(ord(".")):
        return pos + 3
    if (
        (
            b == UInt8(ord("*"))
            and b1 == UInt8(ord("*"))
            and b2 == UInt8(ord("="))
        )
        or (
            b == UInt8(ord("/"))
            and b1 == UInt8(ord("/"))
            and b2 == UInt8(ord("="))
        )
        or (
            b == UInt8(ord("<"))
            and b1 == UInt8(ord("<"))
            and b2 == UInt8(ord("="))
        )
        or (
            b == UInt8(ord(">"))
            and b1 == UInt8(ord(">"))
            and b2 == UInt8(ord("="))
        )
    ):
        return pos + 3
    # 2-char punctuators
    if b1 == UInt8(ord("=")) and (
        b == UInt8(ord("!"))
        or b == UInt8(ord("%"))
        or b == UInt8(ord("&"))
        or b == UInt8(ord("*"))
        or b == UInt8(ord("+"))
        or b == UInt8(ord("-"))
        or b == UInt8(ord("/"))
        or b == UInt8(ord(":"))
        or b == UInt8(ord("<"))
        or b == UInt8(ord("="))
        or b == UInt8(ord(">"))
        or b == UInt8(ord("@"))
        or b == UInt8(ord("^"))
        or b == UInt8(ord("|"))
    ):
        return pos + 2
    if (
        (b == UInt8(ord("-")) and b1 == UInt8(ord(">")))
        or (b == UInt8(ord("*")) and b1 == UInt8(ord("*")))
        or (b == UInt8(ord("/")) and b1 == UInt8(ord("/")))
        or (b == UInt8(ord("<")) and b1 == UInt8(ord("<")))
        or (b == UInt8(ord(">")) and b1 == UInt8(ord(">")))
        or (b == UInt8(ord("<")) and b1 == UInt8(ord(">")))
    ):
        return pos + 2
    return pos + 1


def tokenize_range(
    bytes: Span[UInt8, _], start: Int, end: Int, mut out: List[GreenChild]
):
    """Lossless byte-covering tokenization of `bytes[start:end]` including all trivia."""
    var pos = start
    while pos < end:
        var b = bytes[pos]
        if b == UInt8(ord(" ")) or b == UInt8(ord("\t")):
            var s = pos
            pos += 1
            while pos < end and (
                bytes[pos] == UInt8(ord(" ")) or bytes[pos] == UInt8(ord("\t"))
            ):
                pos += 1
            _emit_tok(out, bytes, SyntaxKind.tok_ws, s, pos)
            continue
        if _is_eol(b):
            var s = pos
            pos = _consume_eol(bytes, pos, end)
            _emit_tok(out, bytes, SyntaxKind.tok_newline, s, pos)
            continue
        if b == UInt8(ord("\\")):
            if pos + 1 < end and _is_eol(bytes[pos + 1]):
                var s = pos
                pos = _consume_eol(bytes, pos + 1, end)
                _emit_tok(
                    out,
                    bytes,
                    SyntaxKind.tok_continuation,
                    s,
                    pos,
                    FLAG_HAS_CONTINUATION,
                )
                continue
            _emit_tok(out, bytes, SyntaxKind.tok_punct, pos, pos + 1)
            pos += 1
            continue
        if b == UInt8(ord("#")):
            var s = pos
            while pos < end and not _is_eol(bytes[pos]):
                pos += 1
            _emit_tok(out, bytes, SyntaxKind.tok_comment, s, pos)
            continue
        if b == UInt8(ord("`")):
            var s = pos
            var fl = _skip_backtick(bytes, pos, end)
            _emit_tok(out, bytes, SyntaxKind.tok_backtick, s, pos, fl)
            continue
        if _is_quote(b):
            var s = pos
            var tr = _is_triple_at(bytes, pos, end, b)
            pos += 3 if tr else 1
            var fl = _skip_plain_str(bytes, pos, end, b, tr, False)
            if tr:
                fl |= FLAG_HAS_TRIPLE
            _emit_tok(out, bytes, SyntaxKind.tok_string, s, pos, fl)
            continue
        if _is_ident_start(b):
            var pfx = _detect_str_prefix(bytes, pos, end)
            if pfx.matched:
                var s = pos
                pos += pfx.prefix_len + (3 if pfx.is_triple else 1)
                var fl: UInt16
                if pfx.is_interp:
                    fl = _skip_interp_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw, 0
                    )
                else:
                    fl = _skip_plain_str(
                        bytes, pos, end, pfx.quote, pfx.is_triple, pfx.is_raw
                    )
                if pfx.is_triple:
                    fl |= FLAG_HAS_TRIPLE
                _emit_tok(out, bytes, SyntaxKind.tok_string, s, pos, fl)
                continue
            var s = pos
            pos += 1
            while pos < end and _is_ident_cont(bytes[pos]):
                pos += 1
            var kind = SyntaxKind.tok_keyword if _classify_keyword(
                bytes, s, pos
            ) else SyntaxKind.tok_ident
            _emit_tok(out, bytes, kind, s, pos)
            continue
        if _is_digit(b):
            var s = pos
            pos = _scan_number_end(bytes, s, end)
            _emit_tok(out, bytes, SyntaxKind.tok_number, s, pos)
            continue
        if b < 128:
            var s = pos
            pos = _scan_punct_end(bytes, s, end)
            _emit_tok(out, bytes, SyntaxKind.tok_punct, s, pos)
            continue
        # Non-ASCII UTF-8 sequence outside string/comment: preserve losslessly
        var s = pos
        pos += 1
        while pos < end and bytes[pos] >= 128:
            pos += 1
        _emit_tok(out, bytes, SyntaxKind.tok_error, s, pos)


# ---------------------------------------------------------------------------
# Recursive Green CST Parser (supports PARSE_FULL, PARSE_LAZY_DECL, PARSE_TOP_SKIP)
# ---------------------------------------------------------------------------


def _build_trivia_group(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
) -> GreenNode:
    var kids = List[GreenChild]()
    tokenize_range(bytes, start, end, kids)
    return _make_node(SyntaxKind.trivia_group, indent_cols, kids^, flags)


def _build_header_node(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
) -> GreenNode:
    var kids = List[GreenChild]()
    tokenize_range(bytes, start, end, kids)
    return _make_node(SyntaxKind.header, indent_cols, kids^, flags)


def _build_stmt_node(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    indent_cols: Int16,
    flags: UInt16,
) -> GreenNode:
    var kids = List[GreenChild]()
    tokenize_range(bytes, start, end, kids)
    return _make_node(SyntaxKind.stmt_line, indent_cols, kids^, flags)


def _build_skipped_block(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    body_indent: Int16,
    flags: UInt16,
) -> GreenNode:
    var kids = List[GreenChild]()
    _emit_tok(kids, bytes, SyntaxKind.tok_skipped_body, start, end, flags)
    return _make_node(SyntaxKind.block, body_indent, kids^, flags)


def _parse_block_contents(
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
    block_kind: SyntaxKind,
    block_indent: Int16,
    mode: UInt8,
) -> GreenNode:
    """Parse `bytes[start:end]` as a `MODULE` or indented `BLOCK`."""
    var children = List[GreenChild]()
    var pos = start

    while pos < end:
        var line = scan_logical_line(bytes, pos, end)
        if line.kind == LINE_BLANK or line.kind == LINE_COMMENT:
            var t_start = line.start
            var t_end = line.end
            var t_flags = line.flags
            var t_ind = line.indent_cols
            pos = line.end
            while pos < end:
                var nxt = scan_logical_line(bytes, pos, end)
                if nxt.kind == LINE_BLANK or nxt.kind == LINE_COMMENT:
                    t_end = nxt.end
                    t_flags |= nxt.flags
                    pos = nxt.end
                else:
                    break
            children.append(
                GreenChild(
                    _build_trivia_group(
                        bytes, t_start, t_end, Int16(t_ind), t_flags
                    )
                )
            )
            continue

        # Check decorators grouped with a following declaration header at same indent
        var hdr_start = line.start
        var hdr_end = line.end
        var hdr_indent = line.indent_cols
        var hdr_flags = line.flags
        var cur = line.copy()

        if cur.is_decorator:
            var p = cur.end
            var dec_ok = False
            var cand_line = cur.copy()
            var dec_flags = cur.flags
            while p < end:
                var nxt = scan_logical_line(bytes, p, end)
                if nxt.kind == LINE_BLANK or nxt.kind == LINE_COMMENT:
                    dec_flags |= nxt.flags
                    p = nxt.end
                    continue
                if nxt.indent_cols == hdr_indent and nxt.is_decorator:
                    dec_flags |= nxt.flags
                    p = nxt.end
                    continue
                if nxt.indent_cols == hdr_indent and (
                    nxt.header_kind == HDR_DECL_FUNC
                    or nxt.header_kind == HDR_DECL_TYPE
                ):
                    dec_flags |= nxt.flags
                    cand_line = nxt.copy()
                    dec_ok = True
                    break
                break
            if dec_ok:
                hdr_end = cand_line.end
                hdr_flags = dec_flags
                cur = cand_line.copy()
            else:
                children.append(
                    GreenChild(
                        _build_stmt_node(
                            bytes, cur.start, cur.end, Int16(cur.indent_cols), cur.flags
                        )
                    )
                )
                pos = cur.end
                continue

        if cur.header_kind != HDR_NONE:
            var node_kind = SyntaxKind.compound_stmt
            if cur.header_kind == HDR_DECL_FUNC:
                node_kind = SyntaxKind.decl_func
            elif cur.header_kind == HDR_DECL_TYPE:
                node_kind = SyntaxKind.decl_type

            var item_kids = List[GreenChild]()
            item_kids.append(
                GreenChild(
                    _build_header_node(
                        bytes, hdr_start, hdr_end, Int16(hdr_indent), hdr_flags
                    )
                )
            )
            pos = hdr_end

            if cur.has_block_colon:
                var peek = _peek_next_code_indent(bytes, pos, end)
                if peek[0] and peek[1] > hdr_indent:
                    var body_indent = peek[1]
                    var should_skip = (
                        mode == PARSE_TOP_SKIP
                        or (
                            mode == PARSE_LAZY_DECL
                            and cur.header_kind == HDR_DECL_FUNC
                        )
                    )
                    if should_skip:
                        var sk = _skip_indented_body(bytes, pos, end, body_indent)
                        var body_end = sk[0]
                        if body_end > pos:
                            item_kids.append(
                                GreenChild(
                                    _build_skipped_block(
                                        bytes,
                                        pos,
                                        body_end,
                                        Int16(body_indent),
                                        sk[1],
                                    )
                                )
                            )
                            pos = body_end
                    else:
                        var body_end = _find_body_end(
                            bytes, pos, end, body_indent
                        )
                        if body_end > pos:
                            var blk = _parse_block_contents(
                                bytes,
                                pos,
                                body_end,
                                SyntaxKind.block,
                                Int16(body_indent),
                                mode,
                            )
                            item_kids.append(GreenChild(blk^))
                            pos = body_end

            children.append(
                GreenChild(_make_node(node_kind, Int16(hdr_indent), item_kids^))
            )
            continue

        # Ordinary statement line
        children.append(
            GreenChild(
                _build_stmt_node(
                    bytes, cur.start, cur.end, Int16(cur.indent_cols), cur.flags
                )
            )
        )
        pos = cur.end

    return _make_node(block_kind, block_indent, children^)


def parse_source(source: String, mode: UInt8 = PARSE_FULL) -> GreenNode:
    var bs = source.as_bytes()
    return _parse_block_contents(bs, 0, len(bs), SyntaxKind.module, 0, mode)


# ---------------------------------------------------------------------------
# Indentation-block incremental reparse with boundary validation & splicing
# ---------------------------------------------------------------------------


def _splice_path(
    path: List[PathFrame], depth: Int, var new_child: GreenNode
) -> GreenNode:
    """Path-copy ancestors from `depth` up to root sharing all unchanged sibling ArcPointers."""
    var cur = new_child^
    var d = depth
    while d >= 0:
        ref frame = path[d]
        var n = frame.node.child_count()
        var new_kids = List[GreenChild](capacity=n)
        var new_len: UInt32 = 0
        var new_flags: UInt16 = 0
        for i in range(n):
            if i == frame.child_idx:
                new_len += cur.text_len()
                new_flags |= cur.flags()
                new_kids.append(GreenChild(cur.copy()))
            else:
                var ch = frame.node.children_ref()[i].copy()
                new_len += ch.text_len
                new_flags |= ch.flags
                new_kids.append(ch^)
        cur = GreenNode(
            GreenNodeData(
                frame.node.kind(),
                new_flags,
                frame.node.indent_cols(),
                new_len,
                new_kids^,
            )
        )
        d -= 1
    return cur^


def _validate_block_text(
    bytes: Span[UInt8, _],
    expected_indent: Int,
) -> Tuple[Bool, UInt16, String]:
    """Validate that `bytes` stays cleanly within a single indented block at `expected_indent`."""
    var end = len(bytes)
    if end == 0:
        return (False, 0, "empty_block")
    var p = 0
    var saw_code = False
    var first_code_indent = -1
    var last_kind = LINE_BLANK
    var flags: UInt16 = 0

    while p < end:
        var line = scan_logical_line(bytes, p, end)
        flags |= line.flags
        if (line.flags & FLAG_HAS_LEX_ERROR) != 0:
            return (False, flags, "lex_or_bracket_crossing")
        if (line.flags & FLAG_TRAILING_CONTINUATION) != 0:
            return (False, flags, "trailing_continuation")
        if line.kind == LINE_BLANK:
            last_kind = LINE_BLANK
            p = line.end
            continue
        if line.indent_cols < expected_indent:
            return (False, flags, "dedent_below_block")
        if (line.flags & FLAG_MIXED_INDENT) != 0:
            return (False, flags, "mixed_indent")
        if line.kind == LINE_CODE:
            if not saw_code:
                saw_code = True
                first_code_indent = line.indent_cols
            last_kind = LINE_CODE
        else:
            last_kind = LINE_COMMENT
        p = line.end

    if not saw_code:
        return (False, flags, "no_code_lines")
    if first_code_indent != expected_indent:
        return (False, flags, "first_line_indent_changed")
    if last_kind == LINE_BLANK:
        return (False, flags, "trailing_blank_line")
    if (flags & FLAG_EOF_NO_NL) != 0:
        return (False, flags, "missing_trailing_newline")
    return (True, flags, "ok")


def _build_edited_source(
    old_source: String, edit_start: Int, edit_end: Int, replacement: String
) -> String:
    var old_bs = old_source.as_bytes()
    var rep_bs = replacement.as_bytes()
    var out = List[UInt8](capacity=len(old_bs) - (edit_end - edit_start) + len(rep_bs))
    for i in range(edit_start):
        out.append(old_bs[i])
    for i in range(len(rep_bs)):
        out.append(rep_bs[i])
    for i in range(edit_end, len(old_bs)):
        out.append(old_bs[i])
    return String(unsafe_from_utf8=out)


def _apply_local_edit(
    old_block: GreenNode,
    local_start: Int,
    local_end: Int,
    replacement: String,
) -> String:
    """Reconstruct only the edited block text from `old_block` + local edit slice."""
    var old_text = render_green(old_block)
    return _build_edited_source(old_text, local_start, local_end, replacement)


struct IncrementalResult(Copyable, Movable):
    var root: GreenNode
    var did_fallback: Bool
    var escalated: Bool
    var reparsed_bytes: Int
    var reason: String

    def __init__(
        out self,
        var root: GreenNode,
        did_fallback: Bool,
        escalated: Bool,
        reparsed_bytes: Int,
        var reason: String,
    ):
        self.root = root^
        self.did_fallback = did_fallback
        self.escalated = escalated
        self.reparsed_bytes = reparsed_bytes
        self.reason = reason^

    def __init__(out self, *, copy: Self):
        self.root = copy.root.copy()
        self.did_fallback = copy.did_fallback
        self.escalated = copy.escalated
        self.reparsed_bytes = copy.reparsed_bytes
        self.reason = copy.reason


def incremental_reparse(
    old_root: GreenNode,
    old_source: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
    mode: UInt8 = PARSE_FULL,
) -> IncrementalResult:
    """Find smallest enclosing unchanged-indent BLOCK via red cursor, reparse only that block, and splice.
    Escalates to outer enclosing BLOCK or falls back to full parse if any boundary invariant fails.
    """
    var total_len = Int(old_root.text_len())
    if edit_start < 0 or edit_end < edit_start or edit_end > total_len:
        var full_src = _build_edited_source(
            old_source, edit_start, edit_end, replacement
        )
        return IncrementalResult(
            parse_source(full_src, mode),
            True,
            False,
            full_src.byte_length(),
            "out_of_bounds",
        )

    # Descend with red-offset tracking to collect ancestor frames enclosing [edit_start, edit_end]
    var path = List[PathFrame]()
    var cur = old_root.copy()
    var cur_off: UInt32 = 0

    while True:
        var found_child = -1
        var child_off = cur_off
        var n = cur.child_count()
        for i in range(n):
            ref ch = cur.children_ref()[i]
            var c_start = Int(child_off)
            var c_end = c_start + Int(ch.text_len)
            if ch.is_node and c_start <= edit_start and edit_end <= c_end:
                # For pure insertions at exact boundary between nodes, avoid entering header/edge ambiguously,
                # except at the start of a BLOCK (validated for first-line indent by _validate_block_text).
                var is_block_start_ins = (
                    edit_start == edit_end
                    and edit_start == c_start
                    and ch.node.value().kind() == SyntaxKind.block
                )
                if (
                    edit_start == edit_end
                    and not is_block_start_ins
                    and (edit_start == c_start or edit_start == c_end)
                ):
                    child_off += ch.text_len
                    continue
                found_child = i
                break
            child_off += ch.text_len
        if found_child < 0:
            break
        path.append(PathFrame(cur.copy(), found_child, cur_off))
        var next_cur = cur.children_ref()[found_child].node.value().copy()
        cur = next_cur^
        cur_off = child_off

    # Candidate BLOCK nodes: consider `cur` first (if it's a block), then walk path backwards
    var block_candidates = List[Int]()  # -1 represents `cur`, >=0 is index in `path` (child of path[i])
    if cur.kind() == SyntaxKind.block:
        block_candidates.append(-1)
    var p_idx = len(path) - 1
    while p_idx >= 0:
        if path[p_idx].node.kind() == SyntaxKind.block:
            block_candidates.append(p_idx)
        p_idx -= 1

    var last_reason = String("no_enclosing_block")
    for ci in range(len(block_candidates)):
        var slot = block_candidates[ci]
        var cand_node: GreenNode
        var cand_off: UInt32
        var splice_depth: Int
        if slot == -1:
            cand_node = cur.copy()
            cand_off = cur_off
            splice_depth = len(path) - 1
        else:
            cand_node = path[slot].node.copy()
            cand_off = path[slot].abs_offset
            splice_depth = slot - 1

        if splice_depth < 0:
            continue

        # Old block must not already contain crossing/unclosed errors
        if (cand_node.flags() & FLAG_HAS_LEX_ERROR) != 0:
            last_reason = "old_block_has_lex_error"
            continue
        if (cand_node.flags() & FLAG_EOF_NO_NL) != 0:
            last_reason = "old_block_no_trailing_nl"
            continue
        if (cand_node.flags() & FLAG_MIXED_INDENT) != 0:
            last_reason = "old_block_mixed_indent"
            continue

        var local_start = edit_start - Int(cand_off)
        var local_end = edit_end - Int(cand_off)
        # Validate bounds within block; _validate_block_text checks first-line indent and trailing newline.
        if local_start < 0 or local_end > Int(cand_node.text_len()):
            last_reason = "edit_at_block_boundary"
            continue

        var new_blk_src = _apply_local_edit(
            cand_node, local_start, local_end, replacement
        )
        var new_blk_bs = new_blk_src.as_bytes()
        var exp_ind = Int(cand_node.indent_cols())
        var v = _validate_block_text(new_blk_bs, exp_ind)
        if not v[0]:
            last_reason = v[2]
            continue

        # Check lazy skipped-body fast path!
        var new_blk: GreenNode
        var is_single_skip = (
            cand_node.child_count() == 1
            and not cand_node.children_ref()[0].is_node
            and cand_node.children_ref()[0].token.value().kind
            == SyntaxKind.tok_skipped_body
        )
        if is_single_skip and mode != PARSE_FULL:
            new_blk = _build_skipped_block(
                new_blk_bs, 0, len(new_blk_bs), Int16(exp_ind), v[1]
            )
        else:
            new_blk = _parse_block_contents(
                new_blk_bs,
                0,
                len(new_blk_bs),
                SyntaxKind.block,
                Int16(exp_ind),
                mode,
            )

        var new_root = _splice_path(path, splice_depth, new_blk^)
        return IncrementalResult(
            new_root^,
            False,
            ci > 0,
            new_blk_src.byte_length(),
            "ok_escalated" if ci > 0 else "ok_block_splice",
        )

    var full_src = _build_edited_source(
        old_source, edit_start, edit_end, replacement
    )
    return IncrementalResult(
        parse_source(full_src, mode),
        True,
        False,
        full_src.byte_length(),
        last_reason^,
    )


# ---------------------------------------------------------------------------
# Edit target discovery via Red cursor
# ---------------------------------------------------------------------------


struct BlockTarget(Copyable, Movable):
    var offset: Int
    var length: Int
    var indent_cols: Int
    var is_func_body: Bool
    var is_nested: Bool

    def __init__(
        out self,
        offset: Int,
        length: Int,
        indent_cols: Int,
        is_func_body: Bool,
        is_nested: Bool,
    ):
        self.offset = offset
        self.length = length
        self.indent_cols = indent_cols
        self.is_func_body = is_func_body
        self.is_nested = is_nested

    def __init__(out self, *, copy: Self):
        self.offset = copy.offset
        self.length = copy.length
        self.indent_cols = copy.indent_cols
        self.is_func_body = copy.is_func_body
        self.is_nested = copy.is_nested


def _collect_blocks(
    node: GreenNode,
    abs_off: Int,
    parent_kind: SyntaxKind,
    in_func: Bool,
    mut out: List[BlockTarget],
):
    if node.kind() == SyntaxKind.block:
        if (node.flags() & FLAG_HAS_LEX_ERROR) == 0 and (
            node.flags() & FLAG_EOF_NO_NL
        ) == 0:
            out.append(
                BlockTarget(
                    abs_off,
                    Int(node.text_len()),
                    Int(node.indent_cols()),
                    parent_kind == SyntaxKind.decl_func,
                    in_func and parent_kind == SyntaxKind.compound_stmt,
                )
            )
    var next_in_func = in_func or node.kind() == SyntaxKind.decl_func
    var off = abs_off
    var n = node.child_count()
    for i in range(n):
        ref ch = node.children_ref()[i]
        if ch.is_node:
            _collect_blocks(
                ch.node.value(), off, node.kind(), next_in_func, out
            )
        off += Int(ch.text_len)


def _find_safe_edit_offset(
    src: String, blk: BlockTarget
) -> Tuple[Bool, Int, Int]:
    """Find a safe interior line start inside `blk` (skipping triple-quoted docstrings & lines with < block_indent)."""
    var bs = src.as_bytes()
    var b_start = blk.offset
    var b_end = blk.offset + blk.length
    var p = b_start
    var first_code_seen = False
    while p < b_end:
        var line = scan_logical_line(bs, p, b_end)
        if line.kind == LINE_CODE:
            if first_code_seen and (line.flags & FLAG_HAS_LEX_ERROR) == 0:
                if line.indent_cols == blk.indent_cols and line.end < b_end:
                    # Insert right before newline? Better: insert a full properly-indented comment line right before `line.start`
                    return (True, line.start, line.indent_cols)
            first_code_seen = True
        p = line.end
    return (False, 0, 0)


def _spaces(n: Int) -> String:
    var out = List[UInt8](capacity=n)
    for _ in range(n):
        out.append(UInt8(ord(" ")))
    return String(unsafe_from_utf8=out)


# ---------------------------------------------------------------------------
# File discovery & helpers
# ---------------------------------------------------------------------------


def _read_file_text(path: String) raises -> String:
    with open(path, "r") as fh:
        var raw = fh.read_bytes()
        return String(from_utf8=raw)


def _collect_mojo_files(dir_path: String, mut out: List[String]) raises:
    var entries = listdir(dir_path)
    for i in range(len(entries)):
        var name = entries[i]
        var full = dir_path + "/" + name
        if name.endswith(".mojo"):
            out.append(full)
        else:
            # Probe subdirectory using listdir (errors if regular file)
            try:
                _ = listdir(full)
                _collect_mojo_files(full, out)
            except:
                pass


def _sort_files_by_size_desc(mut paths: List[String], mut sizes: List[Int]):
    # Insertion sort for ~754 items (fast, zero stdlib comparator quirks)
    for i in range(1, len(paths)):
        var kp = paths[i]
        var ks = sizes[i]
        var j = i - 1
        while j >= 0 and sizes[j] < ks:
            paths[j + 1] = paths[j]
            sizes[j + 1] = sizes[j]
            j -= 1
        paths[j + 1] = kp
        sizes[j + 1] = ks


def _sort_u64(mut vals: List[UInt64]):
    for i in range(1, len(vals)):
        var k = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > k:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = k


def _pct(sorted_vals: List[UInt64], p: Int) -> UInt64:
    var n = len(sorted_vals)
    if n == 0:
        return 0
    var idx = (n * p) // 100
    if idx >= n:
        idx = n - 1
    return sorted_vals[idx]


def _fmt_us(ns: UInt64) -> String:
    var whole = ns // 1000
    var frac = (ns % 1000) // 10
    var frac_s = String(frac)
    var pad = String("0") if frac < 10 else String("")
    return String(whole) + "." + pad + frac_s + " us"


def _fmt_ms(ns: UInt64) -> String:
    var whole = ns // 1_000_000
    var frac = (ns % 1_000_000) // 10_000
    var frac_s = String(frac)
    var pad = String("0") if frac < 10 else String("")
    return String(whole) + "." + pad + frac_s + " ms"


def _fmt_ratio(num: UInt64, den: UInt64) -> String:
    if den == 0:
        return "inf"
    var x100 = (num * 100) // den
    var w = x100 // 100
    var f = x100 % 100
    var fs = String(f)
    var pad = String("0") if f < 10 else String("")
    return String(w) + "." + pad + fs + "x"


def _count_lines(s: String) -> Int:
    var bs = s.as_bytes()
    var count = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("\n")):
            count += 1
    return count + (1 if len(bs) > 0 and bs[len(bs) - 1] != UInt8(ord("\n")) else 0)


# ---------------------------------------------------------------------------
# Synthetic edge-case test suite
# ---------------------------------------------------------------------------


def _assert_roundtrip(name: String, src: String) raises:
    var g_full = parse_source(src, PARSE_FULL)
    var g_lazy = parse_source(src, PARSE_LAZY_DECL)
    var g_top = parse_source(src, PARSE_TOP_SKIP)
    if not render_bytes_eq(g_full, src):
        raise Error("roundtrip FULL failed on " + name)
    if not render_bytes_eq(g_lazy, src):
        raise Error("roundtrip LAZY failed on " + name)
    if not render_bytes_eq(g_top, src):
        raise Error("roundtrip TOP_SKIP failed on " + name)


def _assert_inc_eq(
    name: String,
    src: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
    expect_fallback: Bool,
    mode: UInt8 = PARSE_FULL,
) raises:
    var old_g = parse_source(src, mode)
    var res = incremental_reparse(old_g, src, edit_start, edit_end, replacement, mode)
    var new_src = _build_edited_source(src, edit_start, edit_end, replacement)
    var full_g = parse_source(new_src, mode)
    if not render_bytes_eq(res.root, new_src):
        raise Error("inc render mismatch on " + name)
    if not green_equals(res.root, full_g):
        raise Error("inc != full tree on " + name + " reason=" + res.reason)
    if res.did_fallback != expect_fallback:
        raise Error(
            "inc fallback mismatch on "
            + name
            + " got="
            + String(res.did_fallback)
            + " exp="
            + String(expect_fallback)
            + " reason="
            + res.reason
        )


def _find_sub(haystack: String, needle: String) raises -> Int:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    if len(n) == 0:
        return 0
    for i in range(len(h) - len(n) + 1):
        var ok = True
        for j in range(len(n)):
            if h[i + j] != n[j]:
                ok = False
                break
        if ok:
            return i
    raise Error("needle not found: " + needle)


def run_synthetic_tests() raises:
    # 1. Raw strings ending in \\, escaped quotes, triple single quotes
    var s_raw = (
        "def f() -> String:\n"
        '    var a = r"\\\\"\n'
        '    var b = r"abc\\""\n'
        "    var c = '''line1\n"
        "def fake():\n"
        "    pass\n"
        "'''\n"
        "    return a\n"
        "def g():\n"
        "    return 1\n"
    )
    _assert_roundtrip("raw_and_triple_sq", s_raw)
    var pos_ret = _find_sub(s_raw, "    return a\n")
    _assert_inc_eq(
        "raw_body_edit",
        s_raw,
        pos_ret,
        pos_ret + "    return a\n".byte_length(),
        "    var z = 99\n    return a\n",
        False,
    )
    _assert_inc_eq(
        "raw_body_edit_lazy",
        s_raw,
        pos_ret,
        pos_ret + "    return a\n".byte_length(),
        "    var z = 99\n    return a\n",
        False,
        PARSE_LAZY_DECL,
    )

    # 2. Interpolated t-strings & f-strings with nested braces, quotes, triple strings
    var s_interp = (
        "def fmt(x: Int) -> String:\n"
        '    var a = t"val={x + 1} {{esc}} {String(\'hi\')}"\n'
        '    var b = f"""multi\n'
        "    {x}\n"
        "    def not_a_func():\n"
        '    """\n'
        "    return a\n"
    )
    _assert_roundtrip("interp_strings", s_interp)
    var pos_b = _find_sub(s_interp, "    return a\n")
    _assert_inc_eq(
        "interp_body_edit",
        s_interp,
        pos_b,
        pos_b,
        '    var c = t"{x}"\n',
        False,
    )

    # 3. Backslash line continuation & multiline decorator & multiline signature
    var s_dec = (
        "@decorator(\n"
        "    arg=1,\n"
        "    flag=True,\n"
        ")\n"
        "@always_inline\n"
        "def foo(\n"
        "    a: Int,\n"
        "    b: Int,\n"
        ") raises -> Int:\n"
        "    var s = a \\\n"
        "        + b\n"
        "    return s\n"
        "\n"
        "def bar():\n"
        "    pass\n"
    )
    _assert_roundtrip("decorator_multiline_cont", s_dec)
    var pos_s = _find_sub(s_dec, "    var s = a")
    _assert_inc_eq(
        "decorator_body_edit", s_dec, pos_s, pos_s, "    var t = 0\n", False
    )
    # Header edit must fall back cleanly
    var pos_hdr = _find_sub(s_dec, "arg=1")
    _assert_inc_eq(
        "decorator_header_fallback", s_dec, pos_hdr, pos_hdr + 5, "arg=2", True
    )

    # 4. CRLF line endings + backtick identifiers
    var s_crlf = (
        "def `in`(x: Int) -> Int:\r\n"
        "    var y = x + 1\r\n"
        "    return y\r\n"
        "\r\n"
        "def `def`():\r\n"
        "    pass\r\n"
    )
    _assert_roundtrip("crlf_and_backticks", s_crlf)
    var pos_y = _find_sub(s_crlf, "    return y\r\n")
    _assert_inc_eq(
        "crlf_body_edit",
        s_crlf,
        pos_y,
        pos_y,
        "    var z = y\r\n",
        False,
    )

    # 5. Tabs and mixed indentation
    var s_tabs = (
        "def tabbed():\n"
        "\tvar a = 1\n"
        "\treturn a\n"
        "\n"
        "def mixed():\n"
        " \tvar b = 2\n"
        " \treturn b\n"
    )
    _assert_roundtrip("tabs_and_mixed", s_tabs)
    var pos_ta = _find_sub(s_tabs, "\treturn a\n")
    _assert_inc_eq("tabs_body_edit", s_tabs, pos_ta, pos_ta, "\tvar c = 3\n", False)
    var pos_mb = _find_sub(s_tabs, " \treturn b\n")
    _assert_inc_eq(
        "mixed_indent_fallback", s_tabs, pos_mb, pos_mb, " \tvar d = 4\n", True
    )

    # 6. Crossing boundary fallbacks: unclosed triple quote, unclosed paren, dedent, trailing blank
    var s_fb = (
        "def alpha():\n"
        "    var x = 1\n"
        "    if x > 0:\n"
        "        x += 1\n"
        "    return x\n"
        "\n"
        "def beta():\n"
        "    return 2\n"
    )
    var p_x1 = _find_sub(s_fb, "        x += 1\n")
    _assert_inc_eq(
        "unclosed_triple_fallback",
        s_fb,
        p_x1,
        p_x1,
        '        var s = """\n',
        True,
    )
    _assert_inc_eq(
        "unclosed_paren_fallback",
        s_fb,
        p_x1,
        p_x1,
        "        var s = (\n",
        True,
    )
    _assert_inc_eq(
        "dedent_to_col0_fallback",
        s_fb,
        p_x1,
        p_x1,
        "def injected():\n    pass\n",
        True,
    )
    # Escalation from inner `if` block to outer `def alpha` block (indent 4 >= alpha block indent 4!)
    _assert_inc_eq(
        "nested_dedent_escalates_to_func",
        s_fb,
        p_x1,
        p_x1,
        "    var outer = 5\n",
        False,
    )
    # Trailing blank line inside alpha detaches to module scope -> fallback
    var p_end_alpha = _find_sub(s_fb, "    return x\n") + "    return x\n".byte_length()
    _assert_inc_eq(
        "trailing_blank_fallback",
        s_fb,
        p_end_alpha - 1,
        p_end_alpha - 1,
        "\n",
        True,
    )

    # 7. Unclosed single-line quote + EOF without newline
    var s_broken = 'def bad():\n    var s = "unterminated\n    return 0'
    _assert_roundtrip("unclosed_quote_eof_no_nl", s_broken)

    print("[synthetic] PASS: all edge-case round-trip, splice, escalation, and fallback tests passed")


# ---------------------------------------------------------------------------
# Main benchmark & stdlib verification driver
# ---------------------------------------------------------------------------


def main() raises:
    print("=== S0 Incremental Reparse / Lossless Green-Red CST Spike ===")
    print(
        "sizeof(GreenNode)="
        + String(size_of[GreenNode]())
        + " sizeof(GreenNodeData)="
        + String(size_of[GreenNodeData]())
        + " sizeof(GreenToken)="
        + String(size_of[GreenToken]())
        + " sizeof(GreenChild)="
        + String(size_of[GreenChild]())
        + " sizeof(RedNode)="
        + String(size_of[RedNode]())
    )

    run_synthetic_tests()

    # 1. Discover all stdlib .mojo files
    var stdlib_root = "/home/antigravity/deps/modular/Mojo/stdlib"
    var paths = List[String]()
    _collect_mojo_files(stdlib_root, paths)
    var sizes = List[Int](capacity=len(paths))
    var contents = List[String](capacity=len(paths))
    var total_bytes = 0
    var total_lines = 0
    for i in range(len(paths)):
        var text = _read_file_text(paths[i])
        var sz = text.byte_length()
        sizes.append(sz)
        total_bytes += sz
        total_lines += _count_lines(text)
        contents.append(text^)

    # Sort copy of indices by descending size (keep contents aligned via sort on parallel lists)
    # Sort paths + sizes first, then reload top contents cleanly to avoid huge String swap copies.
    var sorted_paths = paths.copy()
    var sorted_sizes = sizes.copy()
    _sort_files_by_size_desc(sorted_paths, sorted_sizes)

    print(
        "\n[corpus] root="
        + stdlib_root
        + " files="
        + String(len(paths))
        + " bytes="
        + String(total_bytes)
        + " lines="
        + String(total_lines)
    )

    # 2. Lossless round-trip across ALL stdlib files in all 3 modes + total throughput
    var pass_full = 0
    var pass_lazy = 0
    var pass_top = 0
    var t0_full = perf_counter_ns()
    for i in range(len(contents)):
        var g = parse_source(contents[i], PARSE_FULL)
        if render_bytes_eq(g, contents[i]):
            pass_full += 1
        else:
            print("FAIL FULL roundtrip: " + paths[i])
    var dt_corpus_full = UInt64(perf_counter_ns() - t0_full)

    var t0_lazy = perf_counter_ns()
    for i in range(len(contents)):
        var g = parse_source(contents[i], PARSE_LAZY_DECL)
        if render_bytes_eq(g, contents[i]):
            pass_lazy += 1
        else:
            print("FAIL LAZY roundtrip: " + paths[i])
    var dt_corpus_lazy = UInt64(perf_counter_ns() - t0_lazy)

    var t0_top = perf_counter_ns()
    for i in range(len(contents)):
        var g = parse_source(contents[i], PARSE_TOP_SKIP)
        if render_bytes_eq(g, contents[i]):
            pass_top += 1
        else:
            print("FAIL TOP_SKIP roundtrip: " + paths[i])
    var dt_corpus_top = UInt64(perf_counter_ns() - t0_top)

    var mb_per_s_full = (
        Float64(total_bytes) / 1_048_576.0
    ) / (Float64(dt_corpus_full) / 1e9)
    var mb_per_s_lazy = (
        Float64(total_bytes) / 1_048_576.0
    ) / (Float64(dt_corpus_lazy) / 1e9)
    var mb_per_s_top = (
        Float64(total_bytes) / 1_048_576.0
    ) / (Float64(dt_corpus_top) / 1e9)

    print(
        "[corpus-roundtrip] FULL="
        + String(pass_full)
        + "/"
        + String(len(contents))
        + " time="
        + _fmt_ms(dt_corpus_full)
        + " ("
        + String(Int(mb_per_s_full))
        + " MiB/s)"
    )
    print(
        "[corpus-roundtrip] LAZY_DECL="
        + String(pass_lazy)
        + "/"
        + String(len(contents))
        + " time="
        + _fmt_ms(dt_corpus_lazy)
        + " ("
        + String(Int(mb_per_s_lazy))
        + " MiB/s) speedup="
        + _fmt_ratio(dt_corpus_full, dt_corpus_lazy)
    )
    print(
        "[corpus-roundtrip] TOP_SKIP="
        + String(pass_top)
        + "/"
        + String(len(contents))
        + " time="
        + _fmt_ms(dt_corpus_top)
        + " ("
        + String(Int(mb_per_s_top))
        + " MiB/s) speedup="
        + _fmt_ratio(dt_corpus_full, dt_corpus_top)
    )
    if (
        pass_full != len(contents)
        or pass_lazy != len(contents)
        or pass_top != len(contents)
    ):
        raise Error("Round-trip verification failed on stdlib corpus!")

    # 3. Incremental correctness across top 12 largest stdlib files + special edge-case files
    var check_paths = List[String]()
    for i in range(12):
        check_paths.append(sorted_paths[i])
    check_paths.append(stdlib_root + "/test/test_utils/cabi_check.mojo")
    check_paths.append(stdlib_root + "/std/collections/interval.mojo")

    var inc_ok_full = 0
    var inc_ok_lazy = 0
    var inc_fallback_verified = 0
    var inc_escalated_count = 0

    for fi in range(len(check_paths)):
        var p = check_paths[fi]
        var src = _read_file_text(p)
        var g_full = parse_source(src, PARSE_FULL)
        var g_lazy = parse_source(src, PARSE_LAZY_DECL)
        var blocks = List[BlockTarget]()
        _collect_blocks(g_full, 0, SyntaxKind.module, False, blocks)

        var edits_done = 0
        var nested_done = 0
        var fb_done = 0
        for bi in range(len(blocks)):
            ref blk = blocks[bi]
            if not blk.is_func_body and not blk.is_nested:
                continue
            var loc = _find_safe_edit_offset(src, blk)
            if not loc[0]:
                continue
            var pos = loc[1]
            var ind = loc[2]
            if blk.is_func_body and edits_done < 5:
                var rep = _spaces(ind) + "var __spike_edit = 12345\n"
                if edits_done % 2 == 1:
                    rep = (
                        _spaces(ind)
                        + "if True:\n"
                        + _spaces(ind + 4)
                        + "var __spike_nested = 7\n"
                    )
                # Verify FULL mode
                var r_f = incremental_reparse(
                    g_full, src, pos, pos, rep, PARSE_FULL
                )
                var new_src = _build_edited_source(src, pos, pos, rep)
                var ref_f = parse_source(new_src, PARSE_FULL)
                if r_f.did_fallback or not green_equals(r_f.root, ref_f):
                    raise Error(
                        "INC FULL failed in "
                        + p
                        + " off="
                        + String(pos)
                        + " fb="
                        + String(r_f.did_fallback)
                        + " reason="
                        + r_f.reason
                    )
                inc_ok_full += 1
                # Verify LAZY_DECL mode
                var r_l = incremental_reparse(
                    g_lazy, src, pos, pos, rep, PARSE_LAZY_DECL
                )
                var ref_l = parse_source(new_src, PARSE_LAZY_DECL)
                if r_l.did_fallback or not green_equals(r_l.root, ref_l):
                    raise Error(
                        "INC LAZY failed in "
                        + p
                        + " off="
                        + String(pos)
                        + " fb="
                        + String(r_l.did_fallback)
                        + " reason="
                        + r_l.reason
                    )
                inc_ok_lazy += 1
                edits_done += 1

                # Also verify crossing boundary fallback on the first func block per file
                if fb_done == 0:
                    var fb_reps = List[String]()
                    fb_reps.append(_spaces(ind) + 'var __u = """\n')
                    fb_reps.append(_spaces(ind) + "var __p = (\n")
                    fb_reps.append("def __dedent():\n    pass\n")
                    for ri in range(len(fb_reps)):
                        var frep = fb_reps[ri]
                        var rf = incremental_reparse(
                            g_full, src, pos, pos, frep, PARSE_FULL
                        )
                        var fsrc = _build_edited_source(src, pos, pos, frep)
                        var reff = parse_source(fsrc, PARSE_FULL)
                        if not rf.did_fallback or not green_equals(rf.root, reff):
                            raise Error(
                                "FALLBACK check failed in "
                                + p
                                + " ri="
                                + String(ri)
                                + " fb="
                                + String(rf.did_fallback)
                                + " reason="
                                + rf.reason
                            )
                        inc_fallback_verified += 1
                    fb_done = 1
            elif blk.is_nested and nested_done < 3:
                var rep = _spaces(ind) + "# nested edit check\n"
                var r_n = incremental_reparse(
                    g_full, src, pos, pos, rep, PARSE_FULL
                )
                var new_src = _build_edited_source(src, pos, pos, rep)
                var ref_n = parse_source(new_src, PARSE_FULL)
                if r_n.did_fallback or not green_equals(r_n.root, ref_n):
                    raise Error(
                        "INC NESTED failed in "
                        + p
                        + " off="
                        + String(pos)
                        + " fb="
                        + String(r_n.did_fallback)
                        + " reason="
                        + r_n.reason
                    )
                if r_n.escalated:
                    inc_escalated_count += 1
                inc_ok_full += 1
                nested_done += 1

    print(
        "\n[incremental-verify] files="
        + String(len(check_paths))
        + " body+nested_full_ok="
        + String(inc_ok_full)
        + " body_lazy_ok="
        + String(inc_ok_lazy)
        + " fallbacks_verified="
        + String(inc_fallback_verified)
        + " escalated="
        + String(inc_escalated_count)
    )

    # 4. Detailed latency benchmarks on the top 6 largest stdlib/std files
    var bench_files = List[String]()
    bench_files.append(stdlib_root + "/std/math/math.mojo")
    bench_files.append(stdlib_root + "/std/simd.mojo")
    bench_files.append(stdlib_root + "/std/python/_cpython.mojo")
    bench_files.append(stdlib_root + "/std/collections/string/string.mojo")
    bench_files.append(stdlib_root + "/std/memory/pointer.mojo")
    bench_files.append(stdlib_root + "/std/collections/dict.mojo")

    print("\n[benchmarks]")
    for bi in range(len(bench_files)):
        var p = bench_files[bi]
        var src = _read_file_text(p)
        var sz = src.byte_length()
        var lines = _count_lines(src)

        # Warmup
        var g_full_base = parse_source(src, PARSE_FULL)
        var g_lazy_base = parse_source(src, PARSE_LAZY_DECL)
        var g_top_base = parse_source(src, PARSE_TOP_SKIP)

        var st_full = TreeStats()
        collect_stats(g_full_base, st_full)
        var st_lazy = TreeStats()
        collect_stats(g_lazy_base, st_lazy)
        var st_top = TreeStats()
        collect_stats(g_top_base, st_top)

        var n_parse = 30
        var t_full = List[UInt64](capacity=n_parse)
        var t_lazy = List[UInt64](capacity=n_parse)
        var t_top = List[UInt64](capacity=n_parse)
        for _ in range(n_parse):
            var a = perf_counter_ns()
            var g = parse_source(src, PARSE_FULL)
            var b = perf_counter_ns()
            if g.text_len() != UInt32(sz):
                raise Error("bench full len mismatch")
            t_full.append(UInt64(b - a))

            a = perf_counter_ns()
            g = parse_source(src, PARSE_LAZY_DECL)
            b = perf_counter_ns()
            if g.text_len() != UInt32(sz):
                raise Error("bench lazy len mismatch")
            t_lazy.append(UInt64(b - a))

            a = perf_counter_ns()
            g = parse_source(src, PARSE_TOP_SKIP)
            b = perf_counter_ns()
            if g.text_len() != UInt32(sz):
                raise Error("bench top len mismatch")
            t_top.append(UInt64(b - a))

        _sort_u64(t_full)
        _sort_u64(t_lazy)
        _sort_u64(t_top)

        # Prepare up to 100 distinct single-block edit targets inside real func bodies
        var blocks = List[BlockTarget]()
        _collect_blocks(g_full_base, 0, SyntaxKind.module, False, blocks)
        var edit_offsets = List[Int]()
        var edit_reps = List[String]()
        for k in range(len(blocks)):
            if not blocks[k].is_func_body:
                continue
            var loc = _find_safe_edit_offset(src, blocks[k])
            if loc[0]:
                edit_offsets.append(loc[1])
                edit_reps.append(_spaces(loc[2]) + "var __bench_x = 42\n")

        if len(edit_offsets) == 0:
            continue

        var n_edits = 150
        var t_inc_full = List[UInt64](capacity=n_edits)
        var t_inc_lazy = List[UInt64](capacity=n_edits)
        var total_reparsed_full = 0
        var total_reparsed_lazy = 0
        var fb_full = 0
        var fb_lazy = 0

        for k in range(n_edits):
            var ti = k % len(edit_offsets)
            var epos = edit_offsets[ti]
            var erep = edit_reps[ti]

            var a = perf_counter_ns()
            var rf = incremental_reparse(
                g_full_base, src, epos, epos, erep, PARSE_FULL
            )
            var b = perf_counter_ns()
            t_inc_full.append(UInt64(b - a))
            total_reparsed_full += rf.reparsed_bytes
            if rf.did_fallback:
                fb_full += 1

            a = perf_counter_ns()
            var rl = incremental_reparse(
                g_lazy_base, src, epos, epos, erep, PARSE_LAZY_DECL
            )
            b = perf_counter_ns()
            t_inc_lazy.append(UInt64(b - a))
            total_reparsed_lazy += rl.reparsed_bytes
            if rl.did_fallback:
                fb_lazy += 1

        _sort_u64(t_inc_full)
        _sort_u64(t_inc_lazy)

        var full_p50 = _pct(t_full, 50)
        var lazy_p50 = _pct(t_lazy, 50)
        var top_p50 = _pct(t_top, 50)
        var incf_p50 = _pct(t_inc_full, 50)
        var incl_p50 = _pct(t_inc_lazy, 50)

        print("FILE: " + p + " (" + String(sz) + " B, " + String(lines) + " lines, " + String(len(edit_offsets)) + " func targets)")
        print(
            "  nodes/tokens: FULL="
            + String(st_full.nodes)
            + "/"
            + String(st_full.tokens)
            + " LAZY="
            + String(st_lazy.nodes)
            + "/"
            + String(st_lazy.tokens)
            + " (skipped="
            + String(st_lazy.skipped_bodies)
            + " bodies, "
            + String(st_lazy.skipped_bytes)
            + " B)"
            + " TOP_SKIP="
            + String(st_top.nodes)
            + "/"
            + String(st_top.tokens)
            + " (skipped="
            + String(st_top.skipped_bodies)
            + " bodies, "
            + String(st_top.skipped_bytes)
            + " B)"
        )
        print(
            "  PARSE_FULL      p50="
            + _fmt_ms(full_p50)
            + " p95="
            + _fmt_ms(_pct(t_full, 95))
            + " p99="
            + _fmt_ms(_pct(t_full, 99))
        )
        print(
            "  PARSE_LAZY_DECL p50="
            + _fmt_ms(lazy_p50)
            + " p95="
            + _fmt_ms(_pct(t_lazy, 95))
            + " p99="
            + _fmt_ms(_pct(t_lazy, 99))
            + " speedup="
            + _fmt_ratio(full_p50, lazy_p50)
        )
        print(
            "  PARSE_TOP_SKIP  p50="
            + _fmt_ms(top_p50)
            + " p95="
            + _fmt_ms(_pct(t_top, 95))
            + " p99="
            + _fmt_ms(_pct(t_top, 99))
            + " speedup="
            + _fmt_ratio(full_p50, top_p50)
        )
        print(
            "  INC_FULL        p50="
            + _fmt_us(incf_p50)
            + " p95="
            + _fmt_us(_pct(t_inc_full, 95))
            + " p99="
            + _fmt_us(_pct(t_inc_full, 99))
            + " avg_reparsed="
            + String(total_reparsed_full // n_edits)
            + " B fb="
            + String(fb_full)
            + " speedup_vs_full="
            + _fmt_ratio(full_p50, incf_p50)
        )
        print(
            "  INC_LAZY        p50="
            + _fmt_us(incl_p50)
            + " p95="
            + _fmt_us(_pct(t_inc_lazy, 95))
            + " p99="
            + _fmt_us(_pct(t_inc_lazy, 99))
            + " avg_reparsed="
            + String(total_reparsed_lazy // n_edits)
            + " B fb="
            + String(fb_lazy)
            + " speedup_vs_full="
            + _fmt_ratio(full_p50, incl_p50)
            + " speedup_vs_lazy="
            + _fmt_ratio(lazy_p50, incl_p50)
        )
