"""Binary-safe LSP stdio framing (`Content-Length: N\\r\\n\\r\\n`) with buffered reads & EOF handling."""

from std.collections import ImmSpan, List, MutSpan
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from .json import bytes_to_lossy_utf8

comptime MAX_LSP_CONTENT_LENGTH: Int = 64 * 1024 * 1024
comptime _READ_CHUNK_SIZE: Int = 4096


enum TransportStatus(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Outcome of reading one LSP framed message."""

    case ok
    case eof
    case error


@fieldwise_init
struct TransportReadResult(Copyable, Movable):
    """Result of reading a framed LSP JSON payload."""

    var status: TransportStatus
    var payload: String
    var error_message: String

    @staticmethod
    def ok_msg(var payload: String) -> Self:
        return Self(TransportStatus.ok, payload^, String(""))

    @staticmethod
    def eof_msg() -> Self:
        return Self(TransportStatus.eof, String(""), String(""))

    @staticmethod
    def err_msg(msg: String) -> Self:
        return Self(TransportStatus.error, String(""), msg.copy())


def encode_lsp_frame(payload: String) -> String:
    """Wrap `payload` in an LSP `Content-Length: <bytes>\\r\\n\\r\\n` frame."""
    var n = payload.byte_length()
    var out = String("Content-Length: ", n, "\r\n\r\n")
    out += payload
    return out^


def _ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(65) and b <= UInt8(90):
        return b + UInt8(32)
    return b


def _ascii_eq_ignore_case(raw: ImmSpan[UInt8, _], lit: StaticString) -> Bool:
    var lbs = lit.as_bytes()
    if len(raw) != len(lbs):
        return False
    for i in range(len(raw)):
        if _ascii_lower(raw[i]) != _ascii_lower(lbs[i]):
            return False
    return True


def _trim_ascii_ws_bounds(raw: ImmSpan[UInt8, _]) -> Tuple[Int, Int]:
    var s = 0
    var e = len(raw)
    while s < e and (raw[s] == UInt8(0x20) or raw[s] == UInt8(0x09)):
        s += 1
    while e > s and (raw[e - 1] == UInt8(0x20) or raw[e - 1] == UInt8(0x09)):
        e -= 1
    return (s, e)


def _parse_nonneg_int_bytes(raw: ImmSpan[UInt8, _]) -> Int:
    if len(raw) == 0:
        return -1
    var acc = 0
    for i in range(len(raw)):
        var b = raw[i]
        if b < UInt8(48) or b > UInt8(57):
            return -1
        var d = Int(b - UInt8(48))
        if acc > (MAX_LSP_CONTENT_LENGTH - d) // 10:
            return -2
        acc = acc * 10 + d
    return acc


def parse_header_block(header_bytes: ImmSpan[UInt8, _]) -> Tuple[Int, String]:
    """Parse LSP header lines and return `(content_length, error_message)`.

    Returns `content_length >= 0` on success, or `-1` with a descriptive error.
    """
    var n = len(header_bytes)
    var content_len = -1
    var line_start = 0
    var i = 0
    while i <= n:
        var at_end = i == n
        var is_nl = not at_end and header_bytes[i] == UInt8(0x0A)
        if at_end or is_nl:
            var line_end = i
            if line_end > line_start and header_bytes[line_end - 1] == UInt8(
                0x0D
            ):
                line_end -= 1
            if line_end > line_start:
                var colon = -1
                for j in range(line_start, line_end):
                    if header_bytes[j] == UInt8(0x3A):  # ':'
                        colon = j
                        break
                if colon < 0:
                    return (-1, String("malformed LSP header (missing ':')"))
                var k_bounds = _trim_ascii_ws_bounds(
                    header_bytes[line_start:colon]
                )
                var v_bounds = _trim_ascii_ws_bounds(
                    header_bytes[colon + 1 : line_end]
                )
                var k_slice = header_bytes[
                    line_start + k_bounds[0] : line_start + k_bounds[1]
                ]
                var v_slice = header_bytes[
                    colon + 1 + v_bounds[0] : colon + 1 + v_bounds[1]
                ]
                if _ascii_eq_ignore_case(k_slice, "Content-Length"):
                    var parsed = _parse_nonneg_int_bytes(v_slice)
                    if parsed == -2:
                        return (
                            -1,
                            String("Content-Length exceeds maximum frame size"),
                        )
                    if parsed < 0:
                        return (
                            -1,
                            String("invalid Content-Length header value"),
                        )
                    content_len = parsed
            line_start = i + 1
        i += 1
    if content_len < 0:
        return (-1, String("missing Content-Length header"))
    return (content_len, String(""))


def _find_header_end(buf: List[UInt8], start: Int) -> Tuple[Int, Int]:
    """Locate `\\r\\n\\r\\n` or `\\n\\n` header boundary starting at `start`.

    Returns `(header_end_idx, body_start_idx)` or `(-1, -1)` if incomplete.
    """
    var n = len(buf)
    var i = start
    while i < n:
        if (
            i + 3 < n
            and buf[i] == UInt8(0x0D)
            and buf[i + 1] == UInt8(0x0A)
            and buf[i + 2] == UInt8(0x0D)
            and buf[i + 3] == UInt8(0x0A)
        ):
            return (i, i + 4)
        if i + 1 < n and buf[i] == UInt8(0x0A) and buf[i + 1] == UInt8(0x0A):
            return (i, i + 2)
        i += 1
    return (-1, -1)


def _compact_buffer(mut buf: List[UInt8], mut pos: Int):
    if pos <= 0:
        return
    var n = len(buf)
    if pos >= n:
        buf.clear()
        pos = 0
        return
    if pos < 4096 and pos * 2 < n:
        return
    var rem = n - pos
    var next_buf = List[UInt8](capacity=rem)
    for i in range(pos, n):
        next_buf.append(buf[i])
    buf = next_buf^
    pos = 0


def _write_all_fd(fd: c_int, data: ImmSpan[UInt8, _]) -> Bool:
    var total = len(data)
    var written = 0
    while written < total:
        var chunk_ptr = data.unsafe_ptr().unsafe_offset(written)
        var rc = external_call["write", c_ssize_t](
            fd, chunk_ptr, c_size_t(total - written)
        )
        if rc <= 0:
            return False
        written += Int(rc)
    return True


def _read_some_fd(fd: c_int, mut buf: List[UInt8]) -> Int:
    """Read up to `_READ_CHUNK_SIZE` bytes from `fd` and append to `buf`.

    Returns bytes read (`> 0`), `0` on EOF, or `-1` on OS read error.
    """
    var tmp = List[UInt8](length=_READ_CHUNK_SIZE, fill=UInt8(0))
    var rc = external_call["read", c_ssize_t](
        fd, tmp.unsafe_ptr(), c_size_t(_READ_CHUNK_SIZE)
    )
    if rc < 0:
        return -1
    var got = Int(rc)
    for i in range(got):
        buf.append(tmp[i])
    return got


struct StdioTransport(Movable):
    """Buffered binary-safe LSP stdio framing reader/writer over POSIX fds."""

    var in_fd: c_int
    var out_fd: c_int
    var _buf: List[UInt8]
    var _pos: Int

    def __init__(out self, in_fd: Int = 0, out_fd: Int = 1):
        self.in_fd = c_int(in_fd)
        self.out_fd = c_int(out_fd)
        self._buf = List[UInt8]()
        self._pos = 0

    def _try_extract_buffered_frame(mut self) -> Optional[TransportReadResult]:
        var hdr_pos = _find_header_end(self._buf, self._pos)
        if hdr_pos[0] < 0:
            return None
        var hdr_end = hdr_pos[0]
        var body_start = hdr_pos[1]
        var span_all = ImmSpan(self._buf)
        var parsed = parse_header_block(span_all[self._pos : hdr_end])
        if parsed[0] < 0:
            self._pos = body_start
            _compact_buffer(self._buf, self._pos)
            return TransportReadResult.err_msg(parsed[1])
        var clen = parsed[0]
        if len(self._buf) < body_start + clen:
            return None
        var body_span = span_all[body_start : body_start + clen]
        var payload = bytes_to_lossy_utf8(body_span)
        self._pos = body_start + clen
        _compact_buffer(self._buf, self._pos)
        return TransportReadResult.ok_msg(payload^)

    @inline(.never)
    def read_message(mut self) -> TransportReadResult:
        """Read one `Content-Length`-framed LSP payload from `in_fd`."""
        while True:
            if case .some(res) = self._try_extract_buffered_frame():
                return res.copy()
            var got = _read_some_fd(self.in_fd, self._buf)
            if got < 0:
                return TransportReadResult.err_msg(
                    String("OS read error on stdin")
                )
            if got == 0:
                if self._pos >= len(self._buf):
                    return TransportReadResult.eof_msg()
                return TransportReadResult.err_msg(
                    String("unexpected EOF in LSP frame")
                )

    def write_message(self, payload: String) -> Bool:
        """Frame and write one JSON-RPC payload to `out_fd`."""
        var frame = encode_lsp_frame(payload)
        return _write_all_fd(self.out_fd, frame.as_bytes())


struct MemoryTransport(Copyable, Movable):
    """In-memory byte-stream transport for deterministic framing unit tests."""

    var _in_buf: List[UInt8]
    var _pos: Int
    var _out_frames: List[String]

    def __init__(out self):
        self._in_buf = List[UInt8]()
        self._pos = 0
        self._out_frames = List[String]()

    def feed_str(mut self, data: String):
        var bs = data.as_bytes()
        for i in range(len(bs)):
            self._in_buf.append(bs[i])

    def feed_bytes(mut self, data: ImmSpan[UInt8, _]):
        for i in range(len(data)):
            self._in_buf.append(data[i])

    @inline(.never)
    def read_message(mut self) -> TransportReadResult:
        if self._pos >= len(self._in_buf):
            return TransportReadResult.eof_msg()
        var hdr_pos = _find_header_end(self._in_buf, self._pos)
        if hdr_pos[0] < 0:
            return TransportReadResult.err_msg(
                String("incomplete LSP header before EOF")
            )
        var hdr_end = hdr_pos[0]
        var body_start = hdr_pos[1]
        var span_all = ImmSpan(self._in_buf)
        var parsed = parse_header_block(span_all[self._pos : hdr_end])
        if parsed[0] < 0:
            self._pos = body_start
            return TransportReadResult.err_msg(parsed[1])
        var clen = parsed[0]
        if len(self._in_buf) < body_start + clen:
            return TransportReadResult.err_msg(
                String("truncated LSP body before Content-Length bytes")
            )
        var payload = bytes_to_lossy_utf8(
            span_all[body_start : body_start + clen]
        )
        self._pos = body_start + clen
        _compact_buffer(self._in_buf, self._pos)
        return TransportReadResult.ok_msg(payload^)

    def write_message(mut self, payload: String) -> Bool:
        self._out_frames.append(encode_lsp_frame(payload))
        return True
