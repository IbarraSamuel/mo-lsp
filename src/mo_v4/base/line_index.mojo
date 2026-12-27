"""Precomputed O(N) line-start and UTF-16 position index for CLI rendering and LSP queries."""

from std.collections import List, Optional


@fieldwise_init
struct LspPosition(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """0-based line and 0-based UTF-16 code-unit column per the LSP specification.
    """

    var line: UInt32
    var col: UInt32


@fieldwise_init
struct LspRange(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Half-open LSP source range in UTF-16 code-unit coordinates."""

    var start: LspPosition
    var end: LspPosition


struct FileLineIndex(Copyable, Movable):
    """Precomputed O(N) line-start and per-line ASCII index.

    Enables O(log L) byte-offset -> `(line, col)` lookups for CLI rendering and
    O(log L) + O(1) ASCII fast-path / single-line UTF-8 -> UTF-16 scanning for
    LSP positions and ranges.
    """

    var line_starts: List[UInt32]
    var line_is_ascii: List[Bool]
    var source_len: UInt32

    def __init__(out self, source: StringSpan[_]):
        var bytes = source.as_bytes()
        var n = len(bytes)
        self.source_len = UInt32(n)
        self.line_starts = List[UInt32]()
        self.line_is_ascii = List[Bool]()
        self.line_starts.append(UInt32(0))
        var cur_ascii = True
        for i in range(n):
            var b = bytes[i]
            if b == UInt8(0x0A):
                self.line_is_ascii.append(cur_ascii)
                self.line_starts.append(UInt32(i + 1))
                cur_ascii = True
            elif b >= UInt8(0x80):
                cur_ascii = False
        self.line_is_ascii.append(cur_ascii)

    def line_count(self) -> Int:
        return len(self.line_starts)

    def _find_line(self, clamped_offset: Int) -> Int:
        var n_lines = len(self.line_starts)
        if n_lines <= 1:
            return 0
        var lo = 0
        var hi = n_lines - 1
        while lo < hi:
            var mid = (lo + hi + 1) // 2
            if Int(self.line_starts[mid]) <= clamped_offset:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def line_col(self, byte_offset: UInt32) -> Tuple[UInt32, UInt32]:
        """Resolve a byte offset to 1-based `(line, col)` in O(log L) via binary search.
        """
        if len(self.line_starts) == 0:
            return (UInt32(1), UInt32(1))
        var target = Int(byte_offset)
        var max_len = Int(self.source_len)
        if target < 0:
            target = 0
        if target > max_len:
            target = max_len
        var line_idx = self._find_line(target)
        var line_start = Int(self.line_starts[line_idx])
        return (UInt32(line_idx + 1), UInt32(target - line_start + 1))

    def line_col_0based(self, byte_offset: UInt32) -> Tuple[UInt32, UInt32]:
        """Resolve a byte offset to 0-based `(line, byte_col)` in O(log L)."""
        var lc = self.line_col(byte_offset)
        return (lc[0] - UInt32(1), lc[1] - UInt32(1))

    def line_text(self, source: StringSpan[_], line_1based: Int) -> String:
        """Extract the 1-based source line text stripped of trailing CR/LF."""
        var idx = line_1based - 1
        var n_lines = len(self.line_starts)
        if idx < 0 or idx >= n_lines:
            return String("")
        var bytes = source.as_bytes()
        var total = len(bytes)
        var start = Int(self.line_starts[idx])
        if start < 0 or start >= total:
            return String("")
        var end = Int(self.line_starts[idx + 1]) if idx + 1 < n_lines else total
        if end > total:
            end = total
        while end > start and (
            bytes[end - 1] == UInt8(0x0A) or bytes[end - 1] == UInt8(0x0D)
        ):
            end -= 1
        if end <= start:
            return String("")
        return String(StringSpan(unsafe_from_utf8=bytes[start:end]))

    def utf16_pos(self, src: StringSpan[_], byte_offset: UInt32) -> LspPosition:
        """Convert a UTF-8 byte offset to a 0-based LSP UTF-16 `LspPosition`.

        Uses O(log L) binary search and an O(1) fast-path for pure-ASCII lines;
        non-ASCII lines scan UTF-8 code points (4-byte supplementary scalar
        values count as 2 UTF-16 code units).
        """
        if len(self.line_starts) == 0:
            return LspPosition(UInt32(0), UInt32(0))
        var bytes = src.as_bytes()
        var max_len = min(Int(self.source_len), len(bytes))
        var target = Int(byte_offset)
        if target < 0:
            target = 0
        if target > max_len:
            target = max_len

        var line_idx = self._find_line(target)
        var line_start = Int(self.line_starts[line_idx])
        if target <= line_start:
            return LspPosition(UInt32(line_idx), UInt32(0))

        if line_idx < len(self.line_is_ascii) and self.line_is_ascii[line_idx]:
            return LspPosition(UInt32(line_idx), UInt32(target - line_start))

        var i = line_start
        var utf16_col: UInt32 = 0
        while i < target:
            var b = bytes[i]
            var step = 1
            var units: UInt32 = 1
            if b < UInt8(0x80):
                step = 1
                units = 1
            elif (b & UInt8(0xE0)) == UInt8(0xC0):
                step = 2
                units = 1
            elif (b & UInt8(0xF0)) == UInt8(0xE0):
                step = 3
                units = 1
            elif (b & UInt8(0xF8)) == UInt8(0xF0):
                step = 4
                units = 2
            if i + step > target:
                break
            i += step
            utf16_col += units
        return LspPosition(UInt32(line_idx), utf16_col)

    def utf16_range(
        self, src: StringSpan[_], start_byte: UInt32, end_byte: UInt32
    ) -> LspRange:
        """Convert a half-open UTF-8 byte range to an LSP UTF-16 `LspRange`."""
        var safe_end = end_byte if end_byte >= start_byte else start_byte
        return LspRange(
            self.utf16_pos(src, start_byte),
            self.utf16_pos(src, safe_end),
        )

    def byte_offset_from_utf16(
        self, src: StringSpan[_], pos: LspPosition
    ) -> UInt32:
        """Convert a 0-based LSP UTF-16 `LspPosition` back to a UTF-8 byte offset.

        Safely clamps positions past EOL to the line's content end (before
        CR/LF) and positions past EOF to the document byte length. Always
        returns a valid UTF-8 character boundary (snapping mid-surrogate
        columns to the start of the code point).
        """
        var bytes = src.as_bytes()
        var max_len = min(Int(self.source_len), len(bytes))
        var n_lines = len(self.line_starts)
        if n_lines == 0:
            return UInt32(0)
        var line_idx = Int(pos.line)
        if line_idx >= n_lines:
            return UInt32(max_len)

        var line_start = Int(self.line_starts[line_idx])
        if line_start >= max_len:
            return UInt32(max_len)

        var raw_end = (
            Int(self.line_starts[line_idx + 1]) if line_idx + 1
            < n_lines else max_len
        )
        if raw_end > max_len:
            raw_end = max_len
        var line_end = raw_end
        if line_end > line_start and bytes[line_end - 1] == UInt8(0x0A):
            line_end -= 1
            if line_end > line_start and bytes[line_end - 1] == UInt8(0x0D):
                line_end -= 1

        if pos.col == 0:
            return UInt32(line_start)

        if line_idx < len(self.line_is_ascii) and self.line_is_ascii[line_idx]:
            var line_len = line_end - line_start
            var col_i = Int(pos.col)
            if col_i >= line_len:
                return UInt32(line_end)
            return UInt32(line_start + col_i)

        var i = line_start
        var cur_utf16: UInt32 = 0
        while i < line_end and cur_utf16 < pos.col:
            var b = bytes[i]
            var step = 1
            var units: UInt32 = 1
            if b < UInt8(0x80):
                step = 1
                units = 1
            elif (b & UInt8(0xE0)) == UInt8(0xC0):
                step = 2
                units = 1
            elif (b & UInt8(0xF0)) == UInt8(0xE0):
                step = 3
                units = 1
            elif (b & UInt8(0xF8)) == UInt8(0xF0):
                step = 4
                units = 2
            if i + step > line_end:
                break
            if cur_utf16 + units > pos.col:
                break
            i += step
            cur_utf16 += units
        return UInt32(i)

    def try_byte_offset_from_utf16(
        self, src: StringSpan[_], pos: LspPosition
    ) -> Optional[UInt32]:
        """Convert a 0-based LSP UTF-16 `LspPosition` to a UTF-8 byte offset, or `None` if out of range.

        Trailing-edge columns (`col == line_len`, including `col == 0` on an
        empty trailing line after a final newline) are valid. Mid-surrogate
        columns snap back to the start of the enclosing code point.
        """
        var bytes = src.as_bytes()
        var max_len = min(Int(self.source_len), len(bytes))
        var n_lines = len(self.line_starts)
        if n_lines == 0:
            if pos.line == 0 and pos.col == 0:
                return Optional(UInt32(0))
            return None
        var line_idx = Int(pos.line)
        if line_idx >= n_lines:
            return None

        var line_start = Int(self.line_starts[line_idx])
        if line_start >= max_len:
            if pos.col == 0:
                return Optional(UInt32(max_len))
            return None

        var raw_end = (
            Int(self.line_starts[line_idx + 1]) if line_idx + 1
            < n_lines else max_len
        )
        if raw_end > max_len:
            raw_end = max_len
        var line_end = raw_end
        if line_end > line_start and bytes[line_end - 1] == UInt8(0x0A):
            line_end -= 1
            if line_end > line_start and bytes[line_end - 1] == UInt8(0x0D):
                line_end -= 1

        if pos.col == 0:
            return Optional(UInt32(line_start))

        if line_idx < len(self.line_is_ascii) and self.line_is_ascii[line_idx]:
            var line_len = line_end - line_start
            if Int(pos.col) > line_len:
                return None
            return Optional(UInt32(line_start + Int(pos.col)))

        var i = line_start
        var cur_utf16: UInt32 = 0
        var snapped_mid_surrogate = False
        while i < line_end and cur_utf16 < pos.col:
            var b = bytes[i]
            var step = 1
            var units: UInt32 = 1
            if b < UInt8(0x80):
                step = 1
                units = 1
            elif (b & UInt8(0xE0)) == UInt8(0xC0):
                step = 2
                units = 1
            elif (b & UInt8(0xF0)) == UInt8(0xE0):
                step = 3
                units = 1
            elif (b & UInt8(0xF8)) == UInt8(0xF0):
                step = 4
                units = 2
            if i + step > line_end:
                break
            if cur_utf16 + units > pos.col:
                snapped_mid_surrogate = True
                break
            i += step
            cur_utf16 += units
        if not snapped_mid_surrogate and cur_utf16 < pos.col:
            return None
        return Optional(UInt32(i))
