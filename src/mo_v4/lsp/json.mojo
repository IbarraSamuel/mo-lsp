"""`mojn`-backed RFC 8259 JSON parsing helpers, lossy UTF-8 utils, and buffered writer for `mo_v4.lsp`."""

from std.collections import Array, ImmSpan, List, Optional

from mojn import (
    CaseStyle,
    Json,
    JsonDocument,
    JsonError,
    JsonSerializable,
    JsonSerializer,
    KindTag,
    Mode,
    ParseLimits,
    Result,
    json_attr,
    to_json,
    try_from_json,
    try_parse_json,
)
from perno.bytes import validate_utf8

comptime MAX_JSON_DEPTH: Int = 128
comptime LSP_JSON_LIMITS: ParseLimits = ParseLimits(max_depth=MAX_JSON_DEPTH)


@inline(.always)
def _hex_lower_byte(n: UInt8) -> UInt8:
    if n < UInt8(10):
        return UInt8(48) + n
    return UInt8(97) + (n - UInt8(10))


def _append_utf8_cp(mut out: List[UInt8], cp: UInt32):
    if cp <= UInt32(0x7F):
        out.append(UInt8(cp))
    elif cp <= UInt32(0x7FF):
        out.append(UInt8(0xC0 | (cp >> 6)))
        out.append(UInt8(0x80 | (cp & UInt32(0x3F))))
    elif cp <= UInt32(0xFFFF):
        out.append(UInt8(0xE0 | (cp >> 12)))
        out.append(UInt8(0x80 | ((cp >> 6) & UInt32(0x3F))))
        out.append(UInt8(0x80 | (cp & UInt32(0x3F))))
    elif cp <= UInt32(0x10FFFF):
        out.append(UInt8(0xF0 | (cp >> 18)))
        out.append(UInt8(0x80 | ((cp >> 12) & UInt32(0x3F))))
        out.append(UInt8(0x80 | ((cp >> 6) & UInt32(0x3F))))
        out.append(UInt8(0x80 | (cp & UInt32(0x3F))))
    else:
        out.append(UInt8(0xEF))
        out.append(UInt8(0xBF))
        out.append(UInt8(0xBD))


@inline(.always)
def _is_cont_byte(b: UInt8) -> Bool:
    return (b & UInt8(0xC0)) == UInt8(0x80)


def bytes_to_lossy_utf8(raw: ImmSpan[UInt8, _]) -> String:
    """Convert arbitrary bytes to a valid UTF-8 `String`, replacing invalid
    sequences with U+FFFD without raising, aborting, or using `except: pass`."""
    var n = len(raw)
    if n == 0:
        return String("")
    if validate_utf8(raw):
        return String(StringSpan(unsafe_from_utf8=raw))

    var cleaned = List[UInt8](capacity=n + 16)
    var i = 0
    while i < n:
        var b0 = raw[i]
        if b0 < UInt8(0x80):
            cleaned.append(b0)
            i += 1
        elif b0 >= UInt8(0xC2) and b0 <= UInt8(0xDF):
            if i + 1 < n and _is_cont_byte(raw[i + 1]):
                cleaned.append(b0)
                cleaned.append(raw[i + 1])
                i += 2
            else:
                _append_utf8_cp(cleaned, UInt32(0xFFFD))
                i += 1
        elif b0 >= UInt8(0xE0) and b0 <= UInt8(0xEF):
            if (
                i + 2 < n
                and _is_cont_byte(raw[i + 1])
                and _is_cont_byte(raw[i + 2])
            ):
                var b1 = raw[i + 1]
                var overlong = b0 == UInt8(0xE0) and b1 < UInt8(0xA0)
                var surrogate = b0 == UInt8(0xED) and b1 >= UInt8(0xA0)
                if not overlong and not surrogate:
                    cleaned.append(b0)
                    cleaned.append(b1)
                    cleaned.append(raw[i + 2])
                    i += 3
                    continue
            _append_utf8_cp(cleaned, UInt32(0xFFFD))
            i += 1
        elif b0 >= UInt8(0xF0) and b0 <= UInt8(0xF4):
            if (
                i + 3 < n
                and _is_cont_byte(raw[i + 1])
                and _is_cont_byte(raw[i + 2])
                and _is_cont_byte(raw[i + 3])
            ):
                var b1 = raw[i + 1]
                var overlong = b0 == UInt8(0xF0) and b1 < UInt8(0x90)
                var too_high = b0 == UInt8(0xF4) and b1 >= UInt8(0x90)
                if not overlong and not too_high:
                    cleaned.append(b0)
                    cleaned.append(b1)
                    cleaned.append(raw[i + 2])
                    cleaned.append(raw[i + 3])
                    i += 4
                    continue
            _append_utf8_cp(cleaned, UInt32(0xFFFD))
            i += 1
        else:
            _append_utf8_cp(cleaned, UInt32(0xFFFD))
            i += 1

    return String(StringSpan(unsafe_from_utf8=ImmSpan(cleaned)))


def write_json_escaped_bytes(mut out: List[UInt8], text: StringSpan[_]):
    """Append `text` escaped per RFC 8259 (no surrounding quotes) into `out`."""
    var bs = text.as_bytes()
    var n = len(bs)
    var chunk_start = 0
    for i in range(n):
        var b = bs[i]
        if b != UInt8(0x22) and b != UInt8(0x5C) and b >= UInt8(0x20):
            continue
        if i > chunk_start:
            out.extend(bs[chunk_start:i])
        out.append(UInt8(0x5C))  # '\'
        if b == UInt8(0x22):
            out.append(UInt8(0x22))
        elif b == UInt8(0x5C):
            out.append(UInt8(0x5C))
        elif b == UInt8(0x08):
            out.append(UInt8(0x62))  # 'b'
        elif b == UInt8(0x0C):
            out.append(UInt8(0x66))  # 'f'
        elif b == UInt8(0x0A):
            out.append(UInt8(0x6E))  # 'n'
        elif b == UInt8(0x0D):
            out.append(UInt8(0x72))  # 'r'
        elif b == UInt8(0x09):
            out.append(UInt8(0x74))  # 't'
        else:
            out.append(UInt8(0x75))  # 'u'
            out.append(UInt8(0x30))
            out.append(UInt8(0x30))
            out.append(_hex_lower_byte((b >> 4) & UInt8(0x0F)))
            out.append(_hex_lower_byte(b & UInt8(0x0F)))
        chunk_start = i + 1
    if chunk_start < n:
        out.extend(bs[chunk_start:n])


def write_decimal_u64_bytes(mut out: List[UInt8], val: UInt64):
    """Append unsigned decimal ASCII digits of `val` into `out` with zero heap allocs."""
    if val == UInt64(0):
        out.append(UInt8(48))
        return
    var digits = Array[UInt8, 24](fill=UInt8(0))
    var n = val
    var idx = 0
    while n > UInt64(0):
        digits[idx] = UInt8(48) + UInt8(n % UInt64(10))
        n //= UInt64(10)
        idx += 1
    while idx > 0:
        idx -= 1
        out.append(digits[idx])


def write_decimal_i64_bytes(mut out: List[UInt8], val: Int64):
    """Append signed decimal ASCII digits of `val` into `out` (handles `Int64.MIN`)."""
    if val < Int64(0):
        out.append(UInt8(0x2D))  # '-'
        # Unsigned negation avoids signed overflow on Int64.MIN (-2^63).
        var mag = UInt64(0) - UInt64(val)
        write_decimal_u64_bytes(out, mag)
    else:
        write_decimal_u64_bytes(out, UInt64(val))


@fieldwise_init
struct RawJson(Copyable, JsonSerializable, Movable):
    """Pre-encoded JSON fragment embedded verbatim by `mojn.to_json`."""

    var raw: String

    def write_json(self, mut out: Some[JsonSerializer]):
        out.write_raw_json(self.raw)


def serialize_json_view(val: Json[_, _]) -> String:
    """Serialize a `mojn.Json` view into a compact owned `String`."""
    var out = String()
    val.write_to(out)
    return out^


def parse_lsp_json_eager(
    text: StringSpan[_],
) -> Result[JsonDocument[Mode.eager, ImmUntrackedOrigin], JsonError]:
    """Parse JSON text eagerly with owned storage and `LSP_JSON_LIMITS`."""
    return try_parse_json[Mode.eager](text, limits=LSP_JSON_LIMITS)


def parse_lsp_json_strict[
    origin: ImmOrigin
](text: StringSpan[origin]) -> Result[JsonDocument[Mode.strict, origin], JsonError]:
    """Parse JSON text strictly (zero-copy over `text`) with `LSP_JSON_LIMITS`."""
    return try_parse_json[Mode.strict](text, limits=LSP_JSON_LIMITS)


@inline(.always)
def json_get_str(val: Json[_, _], key: StringSpan[_]) -> Optional[String]:
    """Non-trapping lookup of a string property from a `mojn.Json` object view."""
    if case .some(child) = val.get(key):
        return child.as_string()
    return None


@inline(.always)
def json_get_i64(val: Json[_, _], key: StringSpan[_]) -> Optional[Int64]:
    """Non-trapping lookup of an `Int64` property from a `mojn.Json` object view."""
    if case .some(child) = val.get(key):
        return child.as_int64()
    return None


@inline(.always)
def json_get_bool(val: Json[_, _], key: StringSpan[_]) -> Optional[Bool]:
    """Non-trapping lookup of a boolean property from a `mojn.Json` object view."""
    if case .some(child) = val.get(key):
        return child.as_bool()
    return None


@inline(.always)
def json_get_array[
    origin: ImmOrigin, mode: Mode
](val: Json[origin, mode], key: StringSpan[_]) -> Optional[Json[origin, mode]]:
    """Non-trapping lookup of an array property preserving input view origin."""
    if case .some(child) = val.get(key):
        if child.kind() == KindTag.array:
            return child
    return None


@inline(.always)
def json_get_object[
    origin: ImmOrigin, mode: Mode
](val: Json[origin, mode], key: StringSpan[_]) -> Optional[Json[origin, mode]]:
    """Non-trapping lookup of an object property preserving input view origin."""
    if case .some(child) = val.get(key):
        if child.kind() == KindTag.object:
            return child
    return None


struct JsonWriter(Movable):
    """Streaming pre-sized `List[UInt8]` RFC 8259 JSON serializer (zero byte-at-a-time String concat)."""

    var buf: List[UInt8]

    def __init__(out self, capacity: Int = 256):
        var cap = capacity if capacity > 0 else 64
        self.buf = List[UInt8](capacity=cap)

    @inline(.always)
    def reserve(mut self, additional: Int):
        var need = len(self.buf) + additional
        if need > self.buf.capacity():
            self.buf.reserve(need)

    @inline(.always)
    def byte_len(self) -> Int:
        return len(self.buf)

    @inline(.always)
    def write_byte(mut self, b: UInt8):
        self.buf.append(b)

    @inline(.always)
    def write_bytes(mut self, data: ImmSpan[UInt8, _]):
        self.buf.extend(data)

    @inline(.always)
    def write_raw(mut self, s: String):
        self.buf.extend(s.as_bytes())

    @inline(.always)
    def write_raw_lit(mut self, s: StaticString):
        self.buf.extend(s.as_bytes())

    @inline(.always)
    def write_str(mut self, s: String):
        self.buf.append(UInt8(0x22))
        write_json_escaped_bytes(self.buf, s)
        self.buf.append(UInt8(0x22))

    @inline(.always)
    def write_str_lit(mut self, s: StaticString):
        self.buf.append(UInt8(0x22))
        write_json_escaped_bytes(self.buf, s)
        self.buf.append(UInt8(0x22))

    @inline(.always)
    def write_key(mut self, k: StaticString, first: Bool = False):
        if not first:
            self.buf.append(UInt8(0x2C))  # ','
        self.buf.append(UInt8(0x22))  # '"'
        self.buf.extend(k.as_bytes())
        self.buf.append(UInt8(0x22))  # '"'
        self.buf.append(UInt8(0x3A))  # ':'

    @inline(.always)
    def write_key_str(mut self, k: String, first: Bool = False):
        if not first:
            self.buf.append(UInt8(0x2C))
        self.buf.append(UInt8(0x22))
        write_json_escaped_bytes(self.buf, k)
        self.buf.append(UInt8(0x22))
        self.buf.append(UInt8(0x3A))

    @inline(.always)
    def write_int(mut self, v: Int64):
        write_decimal_i64_bytes(self.buf, v)

    @inline(.always)
    def write_int_val(mut self, v: Int):
        write_decimal_i64_bytes(self.buf, Int64(v))

    @inline(.always)
    def write_uint(mut self, v: UInt32):
        write_decimal_u64_bytes(self.buf, UInt64(v))

    @inline(.always)
    def write_u64(mut self, v: UInt64):
        write_decimal_u64_bytes(self.buf, v)

    @inline(.always)
    def write_bool(mut self, v: Bool):
        if v:
            self.buf.extend(StaticString("true").as_bytes())
        else:
            self.buf.extend(StaticString("false").as_bytes())

    @inline(.always)
    def write_null(mut self):
        self.buf.extend(StaticString("null").as_bytes())

    def take_bytes(deinit self) -> List[UInt8]:
        return self.buf^

    def take(deinit self) -> String:
        return bytes_to_lossy_utf8(ImmSpan(self.buf))
