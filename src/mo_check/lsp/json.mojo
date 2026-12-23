"""Lightweight, zero-abort RFC 8259 JSON parser, arena DOM, and writer for `mo-lsp`."""

from std.collections import ImmSpan, List, Optional
from mo_check.diag.render import write_json_escaped

comptime MAX_JSON_DEPTH: Int = 128


def _hex_digit_value(b: UInt8) -> Int:
    if b >= UInt8(48) and b <= UInt8(57):
        return Int(b - UInt8(48))
    if b >= UInt8(65) and b <= UInt8(70):
        return Int(b - UInt8(65)) + 10
    if b >= UInt8(97) and b <= UInt8(102):
        return Int(b - UInt8(97)) + 10
    return -1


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


def _is_cont_byte(b: UInt8) -> Bool:
    return (b & UInt8(0xC0)) == UInt8(0x80)


def bytes_to_lossy_utf8(raw: ImmSpan[UInt8, _]) -> String:
    """Convert arbitrary bytes to a valid UTF-8 `String`, replacing invalid
    sequences with U+FFFD without ever raising or aborting."""
    var n = len(raw)
    if n == 0:
        return String("")
    try:
        return String(from_utf8=raw)
    except:
        pass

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


enum JsonKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """JSON value discriminant."""

    case null
    case boolean
    case integer
    case number
    case string
    case array
    case object


struct JsonNode(Copyable, Movable):
    """Single arena-stored JSON node (non-recursive for zero-overhead value semantics).
    """

    var kind: JsonKind
    var bool_val: Bool
    var int_val: Int64
    var raw_num: String
    var str_val: String
    var arr_items: List[Int]
    var obj_keys: List[String]
    var obj_vals: List[Int]

    def __init__(out self, kind: JsonKind = JsonKind.null):
        self.kind = kind
        self.bool_val = False
        self.int_val = 0
        self.raw_num = String("")
        self.str_val = String("")
        self.arr_items = List[Int]()
        self.obj_keys = List[String]()
        self.obj_vals = List[Int]()


struct JsonDoc(Copyable, Movable):
    """Arena-backed JSON document with safe accessors and RFC 8259 serializer.
    """

    var nodes: List[JsonNode]
    var root: Int

    def __init__(out self):
        self.nodes = List[JsonNode]()
        self.root = -1

    def is_valid_id(self, node_id: Int) -> Bool:
        return node_id >= 0 and node_id < len(self.nodes)

    def kind_of(self, node_id: Int) -> JsonKind:
        if not self.is_valid_id(node_id):
            return JsonKind.null
        return self.nodes[node_id].kind

    def add_null(mut self) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(JsonNode(JsonKind.null))
        return idx

    def add_bool(mut self, val: Bool) -> Int:
        var idx = len(self.nodes)
        var node = JsonNode(JsonKind.boolean)
        node.bool_val = val
        self.nodes.append(node^)
        return idx

    def add_int(mut self, val: Int64) -> Int:
        var idx = len(self.nodes)
        var node = JsonNode(JsonKind.integer)
        node.int_val = val
        node.raw_num = String(val)
        self.nodes.append(node^)
        return idx

    def add_number_raw(mut self, raw: String) -> Int:
        var idx = len(self.nodes)
        var node = JsonNode(JsonKind.number)
        node.raw_num = raw.copy()
        self.nodes.append(node^)
        return idx

    def add_string(mut self, val: String) -> Int:
        var idx = len(self.nodes)
        var node = JsonNode(JsonKind.string)
        node.str_val = val.copy()
        self.nodes.append(node^)
        return idx

    def add_array(mut self) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(JsonNode(JsonKind.array))
        return idx

    def add_object(mut self) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(JsonNode(JsonKind.object))
        return idx

    def arr_push(mut self, arr_id: Int, elem_id: Int):
        if (
            self.is_valid_id(arr_id)
            and self.nodes[arr_id].kind == JsonKind.array
        ):
            self.nodes[arr_id].arr_items.append(elem_id)

    def obj_set(mut self, obj_id: Int, key: String, val_id: Int):
        if (
            not self.is_valid_id(obj_id)
            or self.nodes[obj_id].kind != JsonKind.object
        ):
            return
        ref keys = self.nodes[obj_id].obj_keys
        for i in range(len(keys)):
            if keys[i] == key:
                self.nodes[obj_id].obj_vals[i] = val_id
                return
        self.nodes[obj_id].obj_keys.append(key.copy())
        self.nodes[obj_id].obj_vals.append(val_id)

    def is_null(self, node_id: Int) -> Bool:
        return self.kind_of(node_id) == JsonKind.null

    def as_bool(self, node_id: Int) -> Optional[Bool]:
        if (
            self.is_valid_id(node_id)
            and self.nodes[node_id].kind == JsonKind.boolean
        ):
            return self.nodes[node_id].bool_val
        return None

    def as_int(self, node_id: Int) -> Optional[Int64]:
        if (
            self.is_valid_id(node_id)
            and self.nodes[node_id].kind == JsonKind.integer
        ):
            return self.nodes[node_id].int_val
        return None

    def as_number_raw(self, node_id: Int) -> Optional[String]:
        if not self.is_valid_id(node_id):
            return None
        var k = self.nodes[node_id].kind
        if k == JsonKind.integer or k == JsonKind.number:
            return self.nodes[node_id].raw_num.copy()
        return None

    def as_string(self, node_id: Int) -> Optional[String]:
        if (
            self.is_valid_id(node_id)
            and self.nodes[node_id].kind == JsonKind.string
        ):
            return self.nodes[node_id].str_val.copy()
        return None

    def arr_len(self, node_id: Int) -> Int:
        if (
            self.is_valid_id(node_id)
            and self.nodes[node_id].kind == JsonKind.array
        ):
            return len(self.nodes[node_id].arr_items)
        return 0

    def arr_get(self, node_id: Int, idx: Int) -> Int:
        if (
            not self.is_valid_id(node_id)
            or self.nodes[node_id].kind != JsonKind.array
        ):
            return -1
        if idx < 0 or idx >= len(self.nodes[node_id].arr_items):
            return -1
        return self.nodes[node_id].arr_items[idx]

    def obj_len(self, node_id: Int) -> Int:
        if (
            self.is_valid_id(node_id)
            and self.nodes[node_id].kind == JsonKind.object
        ):
            return len(self.nodes[node_id].obj_keys)
        return 0

    def obj_get(self, node_id: Int, key: String) -> Optional[Int]:
        if (
            not self.is_valid_id(node_id)
            or self.nodes[node_id].kind != JsonKind.object
        ):
            return None
        ref keys = self.nodes[node_id].obj_keys
        for i in range(len(keys)):
            if keys[i] == key:
                return self.nodes[node_id].obj_vals[i]
        return None

    def obj_get_string(self, node_id: Int, key: String) -> Optional[String]:
        if case .some(cid) = self.obj_get(node_id, key):
            return self.as_string(cid)
        return None

    def obj_get_int(self, node_id: Int, key: String) -> Optional[Int64]:
        if case .some(cid) = self.obj_get(node_id, key):
            return self.as_int(cid)
        return None

    def obj_get_bool(self, node_id: Int, key: String) -> Optional[Bool]:
        if case .some(cid) = self.obj_get(node_id, key):
            return self.as_bool(cid)
        return None

    @inline(.never)
    def _write_node(self, node_id: Int, mut out: String, depth: Int):
        if not self.is_valid_id(node_id) or depth > MAX_JSON_DEPTH:
            out.write("null")
            return
        ref node = self.nodes[node_id]
        match node.kind:
            case .null:
                out.write("null")
            case .boolean:
                out.write("true" if node.bool_val else "false")
            case .integer:
                out.write(node.int_val)
            case .number:
                out.write(node.raw_num)
            case .string:
                out.write('"')
                write_json_escaped(out, node.str_val)
                out.write('"')
            case .array:
                out.write("[")
                for i in range(len(node.arr_items)):
                    if i > 0:
                        out.write(",")
                    self._write_node(node.arr_items[i], out, depth + 1)
                out.write("]")
            case .object:
                out.write("{")
                for i in range(len(node.obj_keys)):
                    if i > 0:
                        out.write(",")
                    out.write('"')
                    write_json_escaped(out, node.obj_keys[i])
                    out.write('":')
                    self._write_node(node.obj_vals[i], out, depth + 1)
                out.write("}")

    def serialize_node(self, node_id: Int) -> String:
        var out = String("")
        self._write_node(node_id, out, 0)
        return out^

    def to_json(self) -> String:
        if not self.is_valid_id(self.root):
            return String("null")
        return self.serialize_node(self.root)

    @staticmethod
    @inline(.never)
    def parse(text: String) -> JsonParseResult:
        """Strictly total RFC 8259 JSON parser (zero `abort()`, zero unhandled throws).
        """
        var parser = _JsonParser(text)
        return parser.run()


@fieldwise_init
struct JsonParseResult(Copyable, Movable):
    """Total result of `JsonDoc.parse`."""

    var ok: Bool
    var doc: JsonDoc
    var error_message: String
    var error_offset: Int


struct _JsonParser(Movable):
    var src: String
    var pos: Int
    var n: Int
    var doc: JsonDoc
    var has_error: Bool
    var error_message: String
    var error_offset: Int

    def __init__(out self, src: String):
        self.src = src.copy()
        self.pos = 0
        self.n = src.byte_length()
        self.doc = JsonDoc()
        self.has_error = False
        self.error_message = String("")
        self.error_offset = 0

    @inline(.always)
    def _byte(self, idx: Int) -> UInt8:
        return self.src.as_bytes()[idx]

    def _fail(mut self, msg: String) -> Int:
        if not self.has_error:
            self.has_error = True
            self.error_message = msg.copy()
            self.error_offset = self.pos
        return -1

    def _skip_ws(mut self):
        var bs = self.src.as_bytes()
        while self.pos < self.n:
            var b = bs[self.pos]
            if (
                b == UInt8(0x20)
                or b == UInt8(0x09)
                or b == UInt8(0x0A)
                or b == UInt8(0x0D)
            ):
                self.pos += 1
            else:
                break

    def _parse_hex4(mut self) -> Int:
        if self.pos + 4 > self.n:
            _ = self._fail("truncated \\uXXXX escape in JSON string")
            return -1
        var bs = self.src.as_bytes()
        var acc = 0
        for _ in range(4):
            var d = _hex_digit_value(bs[self.pos])
            if d < 0:
                _ = self._fail("invalid hex digit in \\uXXXX escape")
                return -1
            acc = (acc << 4) | d
            self.pos += 1
        return acc

    @inline(.never)
    def _parse_string_raw(mut self) -> Optional[String]:
        if self.pos >= self.n or self._byte(self.pos) != UInt8(0x22):
            _ = self._fail("expected '\"' to start JSON string")
            return None
        self.pos += 1
        var out = List[UInt8]()
        while self.pos < self.n:
            var b = self._byte(self.pos)
            if b == UInt8(0x22):
                self.pos += 1
                return bytes_to_lossy_utf8(ImmSpan(out))
            if b < UInt8(0x20):
                _ = self._fail("unescaped control character in JSON string")
                return None
            if b == UInt8(0x5C):
                self.pos += 1
                if self.pos >= self.n:
                    _ = self._fail("unterminated escape in JSON string")
                    return None
                var esc = self._byte(self.pos)
                self.pos += 1
                if esc == UInt8(0x22):
                    out.append(UInt8(0x22))
                elif esc == UInt8(0x5C):
                    out.append(UInt8(0x5C))
                elif esc == UInt8(0x2F):
                    out.append(UInt8(0x2F))
                elif esc == UInt8(0x62):  # 'b'
                    out.append(UInt8(0x08))
                elif esc == UInt8(0x66):  # 'f'
                    out.append(UInt8(0x0C))
                elif esc == UInt8(0x6E):  # 'n'
                    out.append(UInt8(0x0A))
                elif esc == UInt8(0x72):  # 'r'
                    out.append(UInt8(0x0D))
                elif esc == UInt8(0x74):  # 't'
                    out.append(UInt8(0x09))
                elif esc == UInt8(0x75):  # 'u'
                    var u1 = self._parse_hex4()
                    if u1 < 0:
                        return None
                    if u1 >= 0xD800 and u1 <= 0xDBFF:
                        if (
                            self.pos + 2 <= self.n
                            and self._byte(self.pos) == UInt8(0x5C)
                            and self._byte(self.pos + 1) == UInt8(0x75)
                        ):
                            var saved = self.pos
                            self.pos += 2
                            var u2 = self._parse_hex4()
                            if u2 < 0:
                                return None
                            if u2 >= 0xDC00 and u2 <= 0xDFFF:
                                var cp = (
                                    UInt32(0x10000)
                                    + (UInt32(u1 - 0xD800) << 10)
                                    + UInt32(u2 - 0xDC00)
                                )
                                _append_utf8_cp(out, cp)
                            else:
                                self.pos = saved
                                _append_utf8_cp(out, UInt32(0xFFFD))
                        else:
                            _append_utf8_cp(out, UInt32(0xFFFD))
                    elif u1 >= 0xDC00 and u1 <= 0xDFFF:
                        _append_utf8_cp(out, UInt32(0xFFFD))
                    else:
                        _append_utf8_cp(out, UInt32(u1))
                else:
                    _ = self._fail("invalid escape sequence in JSON string")
                    return None
            else:
                out.append(b)
                self.pos += 1
        _ = self._fail("unterminated JSON string")
        return None

    @inline(.never)
    def _parse_number(mut self) -> Int:
        var bs = self.src.as_bytes()
        var start = self.pos
        var neg = False
        if self.pos < self.n and bs[self.pos] == UInt8(0x2D):  # '-'
            neg = True
            self.pos += 1
        if self.pos >= self.n:
            return self._fail("invalid JSON number")
        var first = bs[self.pos]
        if first == UInt8(0x30):  # '0'
            self.pos += 1
            if (
                self.pos < self.n
                and bs[self.pos] >= UInt8(0x30)
                and bs[self.pos] <= UInt8(0x39)
            ):
                return self._fail("leading zero in JSON number")
        elif first >= UInt8(0x31) and first <= UInt8(0x39):
            while (
                self.pos < self.n
                and bs[self.pos] >= UInt8(0x30)
                and bs[self.pos] <= UInt8(0x39)
            ):
                self.pos += 1
        else:
            return self._fail("expected digit in JSON number")

        var is_float = False
        if self.pos < self.n and bs[self.pos] == UInt8(0x2E):  # '.'
            is_float = True
            self.pos += 1
            var frac_start = self.pos
            while (
                self.pos < self.n
                and bs[self.pos] >= UInt8(0x30)
                and bs[self.pos] <= UInt8(0x39)
            ):
                self.pos += 1
            if self.pos == frac_start:
                return self._fail("expected fraction digit in JSON number")

        if self.pos < self.n and (
            bs[self.pos] == UInt8(0x65) or bs[self.pos] == UInt8(0x45)
        ):  # 'e'/'E'
            is_float = True
            self.pos += 1
            if self.pos < self.n and (
                bs[self.pos] == UInt8(0x2B) or bs[self.pos] == UInt8(0x2D)
            ):
                self.pos += 1
            var exp_start = self.pos
            while (
                self.pos < self.n
                and bs[self.pos] >= UInt8(0x30)
                and bs[self.pos] <= UInt8(0x39)
            ):
                self.pos += 1
            if self.pos == exp_start:
                return self._fail("expected exponent digit in JSON number")

        var raw = String(self.src[byte = start : self.pos])
        if not is_float:
            var acc: UInt64 = 0
            var limit: UInt64 = UInt64(9223372036854775808) if neg else UInt64(
                9223372036854775807
            )
            var overflow = False
            var dstart = start + (1 if neg else 0)
            for idx in range(dstart, self.pos):
                var dig = UInt64(bs[idx] - UInt8(0x30))
                if acc > (limit - dig) // UInt64(10):
                    overflow = True
                    break
                acc = acc * UInt64(10) + dig
            if not overflow:
                var signed_val: Int64
                if neg:
                    if acc == UInt64(9223372036854775808):
                        signed_val = Int64(-9223372036854775807) - Int64(1)
                    else:
                        signed_val = -Int64(acc)
                else:
                    signed_val = Int64(acc)
                return self.doc.add_int(signed_val)
        return self.doc.add_number_raw(raw)

    @inline(.never)
    def _parse_array(mut self, depth: Int) -> Int:
        self.pos += 1  # '['
        var arr_id = self.doc.add_array()
        self._skip_ws()
        if self.pos < self.n and self._byte(self.pos) == UInt8(0x5D):  # ']'
            self.pos += 1
            return arr_id
        while True:
            self._skip_ws()
            var elem = self._parse_value(depth + 1)
            if self.has_error or elem < 0:
                return -1
            self.doc.arr_push(arr_id, elem)
            self._skip_ws()
            if self.pos >= self.n:
                return self._fail("unterminated JSON array")
            var b = self._byte(self.pos)
            if b == UInt8(0x5D):  # ']'
                self.pos += 1
                return arr_id
            if b == UInt8(0x2C):  # ','
                self.pos += 1
                continue
            return self._fail("expected ',' or ']' in JSON array")

    @inline(.never)
    def _parse_object(mut self, depth: Int) -> Int:
        self.pos += 1  # '{'
        var obj_id = self.doc.add_object()
        self._skip_ws()
        if self.pos < self.n and self._byte(self.pos) == UInt8(0x7D):  # '}'
            self.pos += 1
            return obj_id
        while True:
            self._skip_ws()
            var key_opt = self._parse_string_raw()
            if not key_opt:
                return -1
            var key = key_opt.take()
            self._skip_ws()
            if self.pos >= self.n or self._byte(self.pos) != UInt8(0x3A):  # ':'
                return self._fail("expected ':' after JSON object key")
            self.pos += 1
            self._skip_ws()
            var val_id = self._parse_value(depth + 1)
            if self.has_error or val_id < 0:
                return -1
            self.doc.obj_set(obj_id, key, val_id)
            self._skip_ws()
            if self.pos >= self.n:
                return self._fail("unterminated JSON object")
            var b = self._byte(self.pos)
            if b == UInt8(0x7D):  # '}'
                self.pos += 1
                return obj_id
            if b == UInt8(0x2C):  # ','
                self.pos += 1
                continue
            return self._fail("expected ',' or '}' in JSON object")

    def _match_literal(mut self, lit: StaticString) -> Bool:
        var lbs = lit.as_bytes()
        var ln = len(lbs)
        if self.pos + ln > self.n:
            return False
        var bs = self.src.as_bytes()
        for i in range(ln):
            if bs[self.pos + i] != lbs[i]:
                return False
        self.pos += ln
        return True

    @inline(.never)
    def _parse_value(mut self, depth: Int) -> Int:
        if depth > MAX_JSON_DEPTH:
            return self._fail("JSON nesting depth exceeded")
        self._skip_ws()
        if self.pos >= self.n:
            return self._fail("unexpected end of JSON input")
        var b = self.src.as_bytes()[self.pos]
        if b == UInt8(0x7B):  # '{'
            return self._parse_object(depth)
        if b == UInt8(0x5B):  # '['
            return self._parse_array(depth)
        if b == UInt8(0x22):  # '"'
            var s_opt = self._parse_string_raw()
            if case .some(sv) = s_opt:
                return self.doc.add_string(sv)
            return -1
        if b == UInt8(0x74):  # 't'
            if self._match_literal("true"):
                return self.doc.add_bool(True)
            return self._fail("invalid literal in JSON")
        if b == UInt8(0x66):  # 'f'
            if self._match_literal("false"):
                return self.doc.add_bool(False)
            return self._fail("invalid literal in JSON")
        if b == UInt8(0x6E):  # 'n'
            if self._match_literal("null"):
                return self.doc.add_null()
            return self._fail("invalid literal in JSON")
        if b == UInt8(0x2D) or (b >= UInt8(0x30) and b <= UInt8(0x39)):
            return self._parse_number()
        return self._fail("unexpected character in JSON value")

    def run(mut self) -> JsonParseResult:
        var root_id = self._parse_value(0)
        if not self.has_error:
            self._skip_ws()
            if self.pos != self.n:
                _ = self._fail("trailing characters after JSON value")
        if self.has_error or root_id < 0:
            return JsonParseResult(
                ok=False,
                doc=JsonDoc(),
                error_message=self.error_message.copy(),
                error_offset=self.error_offset,
            )
        self.doc.root = root_id
        return JsonParseResult(
            ok=True,
            doc=self.doc.copy(),
            error_message=String(""),
            error_offset=0,
        )


struct JsonWriter(Movable):
    """Streaming zero-allocation-DOM RFC 8259 JSON serializer for fast LSP replies.
    """

    var buf: String

    def __init__(out self):
        self.buf = String("")

    def write_raw(mut self, s: String):
        self.buf.write(s)

    def write_raw_lit(mut self, s: StaticString):
        self.buf.write(s)

    def write_str(mut self, s: String):
        self.buf.write('"')
        write_json_escaped(self.buf, s)
        self.buf.write('"')

    def write_key(mut self, k: StaticString, first: Bool = False):
        if not first:
            self.buf.write(",")
        self.buf.write('"', k, '":')

    def write_int(mut self, v: Int64):
        self.buf.write(v)

    def write_uint(mut self, v: UInt32):
        self.buf.write(v)

    def write_bool(mut self, v: Bool):
        self.buf.write("true" if v else "false")

    def write_null(mut self):
        self.buf.write("null")

    def take(deinit self) -> String:
        return self.buf^
