"""Flat arena Wadler-Lindig / Prettier-style Doc IR and Unicode display width helpers."""

from std.collections import List

comptime DOC_NONE: Int32 = -1

comptime DOC_TEXT: UInt8 = 0
comptime DOC_SPACE: UInt8 = 1
comptime DOC_SOFT_LINE: UInt8 = 2
comptime DOC_SOFT_LINE_OR_SPACE: UInt8 = 3
comptime DOC_HARD_LINE: UInt8 = 4
comptime DOC_EMPTY_LINE: UInt8 = 5
comptime DOC_INDENT: UInt8 = 6
comptime DOC_DEDENT: UInt8 = 7
comptime DOC_GROUP: UInt8 = 8
comptime DOC_IF_BREAK: UInt8 = 9
comptime DOC_FILL: UInt8 = 10
comptime DOC_LINE_SUFFIX: UInt8 = 11
comptime DOC_EXPAND_PARENT: UInt8 = 12
comptime DOC_BEST_FITTING: UInt8 = 13
comptime DOC_CONCAT: UInt8 = 14
comptime DOC_RAW_VERBATIM: UInt8 = 15

# Extra flag bits on `DocElem.flags`
comptime DOC_FLAG_SHOULD_BREAK: UInt8 = 1 << 0


# ---------------------------------------------------------------------------
# UTF-8 decoding & Unicode terminal/column display width
# ---------------------------------------------------------------------------


@always_inline
def decode_utf8_at(bytes: Span[UInt8, _], pos: Int) -> Tuple[UInt32, Int]:
    """Decode one UTF-8 scalar value at `pos`, returning `(codepoint, byte_step)`."""
    var n = len(bytes)
    if pos >= n:
        return (UInt32(0), 0)
    var b0 = bytes[pos]
    if b0 < UInt8(0x80):
        return (UInt32(b0), 1)
    if (b0 & UInt8(0xE0)) == UInt8(0xC0) and pos + 1 < n:
        var b1 = bytes[pos + 1]
        if (b1 & UInt8(0xC0)) == UInt8(0x80):
            var cp = (UInt32(b0 & UInt8(0x1F)) << 6) | UInt32(b1 & UInt8(0x3F))
            if cp >= 0x80:
                return (cp, 2)
    elif (b0 & UInt8(0xF0)) == UInt8(0xE0) and pos + 2 < n:
        var b1 = bytes[pos + 1]
        var b2 = bytes[pos + 2]
        if (b1 & UInt8(0xC0)) == UInt8(0x80) and (
            b2 & UInt8(0xC0)
        ) == UInt8(0x80):
            var cp = (
                (UInt32(b0 & UInt8(0x0F)) << 12)
                | (UInt32(b1 & UInt8(0x3F)) << 6)
                | UInt32(b2 & UInt8(0x3F))
            )
            if cp >= 0x800 and not (cp >= 0xD800 and cp <= 0xDFFF):
                return (cp, 3)
    elif (b0 & UInt8(0xF8)) == UInt8(0xF0) and pos + 3 < n:
        var b1 = bytes[pos + 1]
        var b2 = bytes[pos + 2]
        var b3 = bytes[pos + 3]
        if (
            (b1 & UInt8(0xC0)) == UInt8(0x80)
            and (b2 & UInt8(0xC0)) == UInt8(0x80)
            and (b3 & UInt8(0xC0)) == UInt8(0x80)
        ):
            var cp = (
                (UInt32(b0 & UInt8(0x07)) << 18)
                | (UInt32(b1 & UInt8(0x3F)) << 12)
                | (UInt32(b2 & UInt8(0x3F)) << 6)
                | UInt32(b3 & UInt8(0x3F))
            )
            if cp >= 0x10000 and cp <= 0x10FFFF:
                return (cp, 4)
    return (UInt32(0xFFFD), 1)


@always_inline
def _is_zero_width_cp(cp: UInt32) -> Bool:
    """Return True for combining marks, format controls, ZWJ, and variation selectors."""
    if cp == 0x00AD or cp == 0x200B or cp == 0x200C or cp == 0x200D:
        return True
    if cp == 0x200E or cp == 0x200F or cp == 0x2060 or cp == 0xFEFF:
        return True
    if (
        (cp >= 0x0300 and cp <= 0x036F)
        or (cp >= 0x0483 and cp <= 0x0489)
        or (cp >= 0x0591 and cp <= 0x05BD)
        or cp == 0x05BF
        or (cp >= 0x05C1 and cp <= 0x05C2)
        or (cp >= 0x05C4 and cp <= 0x05C5)
        or cp == 0x05C7
        or (cp >= 0x0610 and cp <= 0x061A)
        or (cp >= 0x064B and cp <= 0x065F)
        or cp == 0x0670
        or (cp >= 0x06D6 and cp <= 0x06DC)
        or (cp >= 0x06DF and cp <= 0x06E4)
        or (cp >= 0x06E7 and cp <= 0x06E8)
        or (cp >= 0x06EA and cp <= 0x06ED)
    ):
        return True
    if (
        (cp >= 0x1AB0 and cp <= 0x1AFF)
        or (cp >= 0x1DC0 and cp <= 0x1DFF)
        or (cp >= 0x20D0 and cp <= 0x20FF)
        or (cp >= 0xFE00 and cp <= 0xFE0F)
        or (cp >= 0xFE20 and cp <= 0xFE2F)
        or (cp >= 0xE0100 and cp <= 0xE01EF)
    ):
        return True
    # Control chars
    if cp < 0x20 or (cp >= 0x7F and cp < 0xA0):
        return True
    return False


@always_inline
def _is_wide_cp(cp: UInt32) -> Bool:
    """Return True for Unicode East Asian Wide/Fullwidth and common wide emoji ranges."""
    if cp < 0x1100:
        return False
    if (
        (cp >= 0x1100 and cp <= 0x115F)
        or cp == 0x2329
        or cp == 0x232A
        or (cp >= 0x231A and cp <= 0x231B)
        or (cp >= 0x23E9 and cp <= 0x23EC)
        or cp == 0x23F0
        or cp == 0x23F3
        or (cp >= 0x25FD and cp <= 0x25FE)
        or (cp >= 0x2614 and cp <= 0x2615)
        or (cp >= 0x2648 and cp <= 0x2653)
        or cp == 0x267F
        or cp == 0x2693
        or cp == 0x26A1
        or (cp >= 0x26AA and cp <= 0x26AB)
        or (cp >= 0x26BD and cp <= 0x26BE)
        or (cp >= 0x26C4 and cp <= 0x26C5)
        or cp == 0x26CE
        or cp == 0x26D4
        or cp == 0x26EA
        or (cp >= 0x26F2 and cp <= 0x26F3)
        or cp == 0x26F5
        or cp == 0x26FA
        or cp == 0x26FD
        or cp == 0x2705
        or (cp >= 0x270A and cp <= 0x270B)
        or cp == 0x2728
        or cp == 0x274C
        or cp == 0x274E
        or (cp >= 0x2753 and cp <= 0x2755)
        or cp == 0x2757
        or (cp >= 0x2795 and cp <= 0x2797)
        or cp == 0x27B0
        or cp == 0x27BF
        or (cp >= 0x2B1B and cp <= 0x2B1C)
        or cp == 0x2B50
        or cp == 0x2B55
    ):
        return True
    if (
        (cp >= 0x2E80 and cp <= 0x303E)
        or (cp >= 0x3040 and cp <= 0xA4CF)
        or (cp >= 0xAC00 and cp <= 0xD7A3)
        or (cp >= 0xF900 and cp <= 0xFAFF)
        or (cp >= 0xFE10 and cp <= 0xFE19)
        or (cp >= 0xFE30 and cp <= 0xFE6F)
        or (cp >= 0xFF00 and cp <= 0xFF60)
        or (cp >= 0xFFE0 and cp <= 0xFFE6)
    ):
        return True
    if (
        (cp >= 0x1F004 and cp <= 0x1F0CF)
        or (cp >= 0x1F18E and cp <= 0x1F1FF)
        or (cp >= 0x1F200 and cp <= 0x1F2FF)
        or (cp >= 0x1F300 and cp <= 0x1F64F)
        or (cp >= 0x1F680 and cp <= 0x1F6FF)
        or (cp >= 0x1F900 and cp <= 0x1F9FF)
        or (cp >= 0x1FA00 and cp <= 0x1FAFF)
        or (cp >= 0x20000 and cp <= 0x2FFFD)
        or (cp >= 0x30000 and cp <= 0x3FFFD)
    ):
        return True
    return False


def codepoint_display_width(cp: UInt32) -> Int:
    """Display column width of one Unicode scalar value (0, 1, or 2)."""
    if cp >= 0x20 and cp < 0x7F:
        return 1
    if _is_zero_width_cp(cp):
        return 0
    if _is_wide_cp(cp):
        return 2
    return 1


def unicode_display_width(bytes: Span[UInt8, _], tab_size: Int = 4) -> Int:
    """Compute column display width for a UTF-8 byte span (handles ZWJ emoji clusters & RI pairs)."""
    var n = len(bytes)
    var i = 0
    var width = 0
    var after_zwj = False
    var prev_ri = False
    var tw = tab_size if tab_size > 0 else 4
    while i < n:
        var b = bytes[i]
        if b < UInt8(0x80):
            if b >= UInt8(0x20) and b < UInt8(0x7F):
                width += 1
            elif b == UInt8(ord("\t")):
                width += tw
            after_zwj = False
            prev_ri = False
            i += 1
            continue
        var dec = decode_utf8_at(bytes, i)
        var cp = dec[0]
        var step = dec[1]
        if step <= 0:
            break
        i += step
        if cp == 0x200D:
            after_zwj = True
            prev_ri = False
            continue
        var cw = codepoint_display_width(cp)
        if cw == 0:
            continue
        if after_zwj:
            after_zwj = False
            prev_ri = False
            continue
        # Regional indicator flags (pairs of U+1F1E6..U+1F1FF) occupy 2 cols total
        if cp >= 0x1F1E6 and cp <= 0x1F1FF:
            if prev_ri:
                prev_ri = False
                continue
            prev_ri = True
            width += 2
            continue
        prev_ri = False
        # Emoji skin-tone modifiers don't double width
        if cp >= 0x1F3FB and cp <= 0x1F3FF:
            continue
        width += cw
    return width


def has_newline_bytes(bytes: Span[UInt8, _]) -> Bool:
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
            return True
    return False


def last_line_display_width(bytes: Span[UInt8, _]) -> Int:
    """Display width after the final newline in `bytes`."""
    var n = len(bytes)
    var start = n
    while start > 0:
        var b = bytes[start - 1]
        if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
            break
        start -= 1
    return unicode_display_width(bytes[start:n])


# ---------------------------------------------------------------------------
# Flat Doc IR Arena
# ---------------------------------------------------------------------------


@fieldwise_init
struct DocElem(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """Compact 20-byte flat Doc IR node stored in `DocBuilder.elems`."""

    var kind: UInt8
    var flags: UInt8
    var _pad: UInt16
    var a: Int32
    var b: Int32
    var c: Int32
    var width: Int32


struct DocBuilder(Copyable, Movable):
    """Flat arena builder supporting all 14 Wadler-Lindig / Prettier Doc IR constructors."""

    var elems: List[DocElem]
    var children: List[Int32]
    var text_pool: List[UInt8]
    var next_group_id: Int32
    var _space_id: Int32
    var _soft_line_id: Int32
    var _soft_line_or_space_id: Int32
    var _hard_line_id: Int32
    var _empty_line_id: Int32
    var _expand_parent_id: Int32
    var _empty_id: Int32

    def __init__(out self):
        self.elems = List[DocElem]()
        self.children = List[Int32]()
        self.text_pool = List[UInt8]()
        self.next_group_id = 0
        self._space_id = DOC_NONE
        self._soft_line_id = DOC_NONE
        self._soft_line_or_space_id = DOC_NONE
        self._hard_line_id = DOC_NONE
        self._empty_line_id = DOC_NONE
        self._expand_parent_id = DOC_NONE
        self._empty_id = DOC_NONE

    def __init__(out self, *, copy: Self):
        self.elems = copy.elems.copy()
        self.children = copy.children.copy()
        self.text_pool = copy.text_pool.copy()
        self.next_group_id = copy.next_group_id
        self._space_id = copy._space_id
        self._soft_line_id = copy._soft_line_id
        self._soft_line_or_space_id = copy._soft_line_or_space_id
        self._hard_line_id = copy._hard_line_id
        self._empty_line_id = copy._empty_line_id
        self._expand_parent_id = copy._expand_parent_id
        self._empty_id = copy._empty_id

    @always_inline
    def _push(
        mut self,
        kind: UInt8,
        a: Int32 = DOC_NONE,
        b: Int32 = DOC_NONE,
        c: Int32 = DOC_NONE,
        width: Int32 = 0,
        flags: UInt8 = 0,
    ) -> Int32:
        var id = Int32(len(self.elems))
        self.elems.append(DocElem(kind, flags, 0, a, b, c, width))
        return id

    def empty(mut self) -> Int32:
        if self._empty_id == DOC_NONE:
            self._empty_id = self._push(DOC_TEXT, 0, 0, DOC_NONE, 0)
        return self._empty_id

    def _append_and_measure(mut self, bytes: Span[UInt8, _]) -> Tuple[Int32, Int32, Int32]:
        var n = len(bytes)
        var off = Int32(len(self.text_pool))
        var has_nl = False
        var non_ascii = False
        for i in range(n):
            var b = bytes[i]
            self.text_pool.append(b)
            if b == UInt8(ord("\n")) or b == UInt8(ord("\r")):
                has_nl = True
            elif b < UInt8(0x20) or b >= UInt8(0x7F):
                non_ascii = True
        var w: Int32
        if has_nl:
            w = Int32(-1)
        elif non_ascii:
            w = Int32(unicode_display_width(bytes))
        else:
            w = Int32(n)
        return (off, Int32(n), w)

    def text_bytes(mut self, bytes: Span[UInt8, _]) -> Int32:
        if len(bytes) == 0:
            return self.empty()
        var m = self._append_and_measure(bytes)
        return self._push(DOC_TEXT, m[0], m[1], DOC_NONE, m[2])

    def text(mut self, s: String) -> Int32:
        return self.text_bytes(s.as_bytes())

    def text_span(mut self, s: StringSpan[_]) -> Int32:
        return self.text_bytes(s.as_bytes())

    def raw_verbatim_bytes(mut self, bytes: Span[UInt8, _]) -> Int32:
        """Emit bytes verbatim with zero trimming or indentation rewriting."""
        if len(bytes) == 0:
            return self.empty()
        var m = self._append_and_measure(bytes)
        return self._push(DOC_RAW_VERBATIM, m[0], m[1], DOC_NONE, m[2])

    def raw_verbatim(mut self, s: String) -> Int32:
        return self.raw_verbatim_bytes(s.as_bytes())

    def space(mut self) -> Int32:
        if self._space_id == DOC_NONE:
            self._space_id = self._push(DOC_SPACE, DOC_NONE, DOC_NONE, DOC_NONE, 1)
        return self._space_id

    def soft_line(mut self) -> Int32:
        if self._soft_line_id == DOC_NONE:
            self._soft_line_id = self._push(DOC_SOFT_LINE)
        return self._soft_line_id

    def soft_line_or_space(mut self) -> Int32:
        if self._soft_line_or_space_id == DOC_NONE:
            self._soft_line_or_space_id = self._push(
                DOC_SOFT_LINE_OR_SPACE, DOC_NONE, DOC_NONE, DOC_NONE, 1
            )
        return self._soft_line_or_space_id

    def hard_line(mut self) -> Int32:
        if self._hard_line_id == DOC_NONE:
            self._hard_line_id = self._push(
                DOC_HARD_LINE,
                DOC_NONE,
                DOC_NONE,
                DOC_NONE,
                -1,
                DOC_FLAG_SHOULD_BREAK,
            )
        return self._hard_line_id

    def empty_line(mut self) -> Int32:
        if self._empty_line_id == DOC_NONE:
            self._empty_line_id = self._push(
                DOC_EMPTY_LINE,
                DOC_NONE,
                DOC_NONE,
                DOC_NONE,
                -1,
                DOC_FLAG_SHOULD_BREAK,
            )
        return self._empty_line_id

    def indent(mut self, child: Int32) -> Int32:
        if child == DOC_NONE:
            return self.empty()
        return self._push(DOC_INDENT, child)

    def dedent(mut self, child: Int32) -> Int32:
        if child == DOC_NONE:
            return self.empty()
        return self._push(DOC_DEDENT, child)

    def group(
        mut self,
        child: Int32,
        should_break: Bool = False,
        explicit_id: Int32 = DOC_NONE,
    ) -> Int32:
        var gid = explicit_id
        if gid == DOC_NONE:
            gid = self.next_group_id
            self.next_group_id += 1
        var fl: UInt8 = DOC_FLAG_SHOULD_BREAK if should_break else 0
        return self._push(DOC_GROUP, child, gid, DOC_NONE, 0, fl)

    def alloc_group_id(mut self) -> Int32:
        var gid = self.next_group_id
        self.next_group_id += 1
        return gid

    def if_break(
        mut self,
        break_doc: Int32,
        flat_doc: Int32,
        group_id: Int32 = DOC_NONE,
    ) -> Int32:
        return self._push(DOC_IF_BREAK, break_doc, flat_doc, group_id)

    def fill(mut self, parts: List[Int32]) -> Int32:
        var n = len(parts)
        if n == 0:
            return self.empty()
        if n == 1:
            return parts[0]
        var start = Int32(len(self.children))
        for i in range(n):
            self.children.append(parts[i])
        return self._push(DOC_FILL, start, Int32(n))

    def line_suffix(mut self, child: Int32) -> Int32:
        if child == DOC_NONE:
            return self.empty()
        return self._push(DOC_LINE_SUFFIX, child)

    def expand_parent(mut self) -> Int32:
        if self._expand_parent_id == DOC_NONE:
            self._expand_parent_id = self._push(
                DOC_EXPAND_PARENT,
                DOC_NONE,
                DOC_NONE,
                DOC_NONE,
                0,
                DOC_FLAG_SHOULD_BREAK,
            )
        return self._expand_parent_id

    def best_fitting(mut self, variants: List[Int32]) -> Int32:
        var n = len(variants)
        if n == 0:
            return self.empty()
        if n == 1:
            return variants[0]
        var start = Int32(len(self.children))
        for i in range(n):
            self.children.append(variants[i])
        return self._push(DOC_BEST_FITTING, start, Int32(n))

    def concat(mut self, parts: List[Int32]) -> Int32:
        var n = len(parts)
        if n == 0:
            return self.empty()
        if n == 1:
            return parts[0]
        var start = Int32(len(self.children))
        for i in range(n):
            if parts[i] != DOC_NONE:
                self.children.append(parts[i])
        var actual = Int32(len(self.children)) - start
        if actual == 0:
            return self.empty()
        if actual == 1:
            return self.children[Int(start)]
        return self._push(DOC_CONCAT, start, actual)

    def pair(mut self, first: Int32, second: Int32) -> Int32:
        if first == DOC_NONE:
            return second
        if second == DOC_NONE:
            return first
        var start = Int32(len(self.children))
        self.children.append(first)
        self.children.append(second)
        return self._push(DOC_CONCAT, start, 2)

    def triple(mut self, first: Int32, second: Int32, third: Int32) -> Int32:
        var p = List[Int32](capacity=3)
        if first != DOC_NONE:
            p.append(first)
        if second != DOC_NONE:
            p.append(second)
        if third != DOC_NONE:
            p.append(third)
        return self.concat(p)

    def elem_breaks(self, id: Int32) -> Bool:
        if id == DOC_NONE:
            return False
        return (self.elems[Int(id)].flags & DOC_FLAG_SHOULD_BREAK) != 0

    def propagate_breaks(mut self, root: Int32):
        """Iteratively propagate forced breaks from children and shared explicit group IDs."""
        if root == DOC_NONE:
            return
        var n = len(self.elems)
        var visited = List[UInt8](length=n, fill=0)
        var stack = List[Int32](capacity=64)
        var postorder = List[Int32](capacity=n)
        var group_breaks = List[Bool](length=Int(self.next_group_id), fill=False)
        var group_seen_unbroken = List[Bool](
            length=Int(self.next_group_id), fill=False
        )
        var needs_reprop = False
        stack.append(root)
        while len(stack) > 0:
            var id = stack[len(stack) - 1]
            var idx = Int(id)
            var el = self.elems[idx]
            if visited[idx] == 0:
                visited[idx] = 1
                var k = el.kind
                if (
                    k == DOC_INDENT
                    or k == DOC_DEDENT
                    or k == DOC_GROUP
                    or k == DOC_LINE_SUFFIX
                ):
                    if el.a != DOC_NONE and visited[Int(el.a)] == 0:
                        stack.append(el.a)
                elif k == DOC_IF_BREAK:
                    # Only `flat_doc` forces the enclosing group to break.
                    # `break_doc` is still visited so its own nested groups break internally.
                    if el.a != DOC_NONE and visited[Int(el.a)] == 0:
                        stack.append(el.a)
                    if el.b != DOC_NONE and visited[Int(el.b)] == 0:
                        stack.append(el.b)
                elif k == DOC_CONCAT or k == DOC_FILL or k == DOC_BEST_FITTING:
                    var start = Int(el.a)
                    var count = Int(el.b)
                    for i in range(count):
                        var ch = self.children[start + count - 1 - i]
                        if ch != DOC_NONE and visited[Int(ch)] == 0:
                            stack.append(ch)
                continue

            _ = stack.pop()
            postorder.append(id)
            var k = el.kind
            var should_b = (el.flags & DOC_FLAG_SHOULD_BREAK) != 0
            if k == DOC_INDENT or k == DOC_DEDENT:
                if el.a != DOC_NONE and self.elem_breaks(el.a):
                    should_b = True
            elif k == DOC_LINE_SUFFIX:
                # Line suffix hardlines should not collapse the line body before it.
                should_b = False
            elif k == DOC_GROUP:
                if el.a != DOC_NONE and self.elem_breaks(el.a):
                    should_b = True
                if el.b >= 0 and Int(el.b) < len(group_breaks):
                    var gid = Int(el.b)
                    if should_b:
                        if not group_breaks[gid]:
                            group_breaks[gid] = True
                            if group_seen_unbroken[gid]:
                                needs_reprop = True
                    elif group_breaks[gid]:
                        should_b = True
                    else:
                        group_seen_unbroken[gid] = True
            elif k == DOC_IF_BREAK:
                # An `if_break` only propagates breaks from `flat_doc` (not `break_doc`).
                if el.b != DOC_NONE and self.elem_breaks(el.b):
                    should_b = True
            elif k == DOC_CONCAT or k == DOC_FILL:
                var start = Int(el.a)
                var count = Int(el.b)
                for i in range(count):
                    var ch = self.children[start + i]
                    if ch != DOC_NONE and self.elem_breaks(ch):
                        should_b = True
                        break
            elif k == DOC_BEST_FITTING:
                # BestFitting only forces parent break if its last (fallback) variant breaks.
                var start = Int(el.a)
                var count = Int(el.b)
                if count > 0 and self.elem_breaks(self.children[start + count - 1]):
                    should_b = True

            if should_b:
                self.elems[idx].flags |= DOC_FLAG_SHOULD_BREAK

        # Second+ propagation pass when a shared `explicit_id` forced an earlier group to break.
        var max_iters = len(group_breaks) + 1
        var iter_n = 0
        while needs_reprop and iter_n < max_iters:
            needs_reprop = False
            iter_n += 1
            for pi in range(len(postorder)):
                var idx = Int(postorder[pi])
                var el = self.elems[idx]
                var k = el.kind
                var was_b = (el.flags & DOC_FLAG_SHOULD_BREAK) != 0
                var should_b = was_b
                if k == DOC_INDENT or k == DOC_DEDENT:
                    if not should_b and el.a != DOC_NONE and self.elem_breaks(el.a):
                        should_b = True
                elif k == DOC_LINE_SUFFIX:
                    should_b = False
                elif k == DOC_GROUP:
                    if not should_b and el.a != DOC_NONE and self.elem_breaks(el.a):
                        should_b = True
                    if el.b >= 0 and Int(el.b) < len(group_breaks):
                        var gid = Int(el.b)
                        if should_b:
                            if not group_breaks[gid]:
                                group_breaks[gid] = True
                                needs_reprop = True
                        elif group_breaks[gid]:
                            should_b = True
                elif k == DOC_IF_BREAK:
                    if not should_b and el.b != DOC_NONE and self.elem_breaks(el.b):
                        should_b = True
                elif k == DOC_CONCAT or k == DOC_FILL:
                    if not should_b:
                        var start = Int(el.a)
                        var count = Int(el.b)
                        for i in range(count):
                            var ch = self.children[start + i]
                            if ch != DOC_NONE and self.elem_breaks(ch):
                                should_b = True
                                break
                elif k == DOC_BEST_FITTING:
                    if not should_b:
                        var start = Int(el.a)
                        var count = Int(el.b)
                        if count > 0 and self.elem_breaks(
                            self.children[start + count - 1]
                        ):
                            should_b = True
                if should_b and not was_b:
                    self.elems[idx].flags |= DOC_FLAG_SHOULD_BREAK
                    if k == DOC_GROUP and el.b >= 0 and Int(el.b) < len(group_breaks):
                        if not group_breaks[Int(el.b)]:
                            group_breaks[Int(el.b)] = True
                    needs_reprop = True
