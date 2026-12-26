"""Non-blocking LSP framing transport over `perno` `AsyncPipe` / `AsyncRead` / `AsyncWrite` + SIMD `find_crlf_crlf` + `BoundedChannel`."""

from std.collections import ImmSpan, List, Optional, Span
from std.memory import unsafe_memmove
from std.sys import stderr

from mo_v4.lsp.json import bytes_to_lossy_utf8, write_decimal_u64_bytes
from perno import (
    AsyncPipe,
    BoundedChannel,
    IoError,
    StopToken,
    async_stdin,
    async_stdout,
)
from perno.bytes import find_crlf_crlf, find_subslice
from perno.io import AsyncRead, AsyncWrite, Io
from perno.spi import Send

comptime MAX_LSP_CONTENT_LENGTH: Int = 64 * 1024 * 1024
comptime MAX_LSP_HEADER_BYTES: Int = 16 * 1024
comptime DEFAULT_READ_CHUNK_SIZE: Int = 8192
comptime DEFAULT_TRANSPORT_CHANNEL_CAP: Int = 64


@inline(.never)
def _log_transport_err(context: StaticString, detail: String):
    print(
        "[mo-lsp-v4] level=error method=transport.",
        context,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


enum TransportStatus(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Outcome of reading one LSP framed message."""

    case ok
    case eof
    case error

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .ok:
                writer.write("ok")
            case .eof:
                writer.write("eof")
            case .error:
                writer.write("error")


@fieldwise_init
struct TransportReadResult(Copyable, Defaultable, Deinitable, Movable, Send):
    """Result of reading one framed LSP JSON payload (safe to send across `BoundedChannel`)."""

    var status: TransportStatus
    var payload: String
    var error_message: String

    def __init__(out self):
        self.status = TransportStatus.eof
        self.payload = String("")
        self.error_message = String("")

    @staticmethod
    def ok_msg(var payload: String) -> Self:
        return Self(TransportStatus.ok, payload^, String(""))

    @staticmethod
    def eof_msg() -> Self:
        return Self(TransportStatus.eof, String(""), String(""))

    @staticmethod
    def err_msg(msg: String) -> Self:
        return Self(TransportStatus.error, String(""), msg.copy())


comptime LspMessageChannel = BoundedChannel[TransportReadResult]


def encode_lsp_frame_into(mut out: List[UInt8], payload: ImmSpan[UInt8, _]):
    """Append `Content-Length: <bytes>\\r\\n\\r\\n<payload>` into `out`."""
    var n = len(payload)
    out.reserve(len(out) + n + 32)
    out.extend(StaticString("Content-Length: ").as_bytes())
    write_decimal_u64_bytes(out, UInt64(n))
    out.extend(StaticString("\r\n\r\n").as_bytes())
    if n > 0:
        out.extend(payload)


def encode_lsp_frame_bytes(payload: ImmSpan[UInt8, _]) -> List[UInt8]:
    """Encode `payload` bytes into a pre-sized LSP `Content-Length` frame buffer."""
    var out = List[UInt8](capacity=len(payload) + 32)
    encode_lsp_frame_into(out, payload)
    return out^


def encode_lsp_frame(payload: String) -> String:
    """Wrap `payload` in an LSP `Content-Length: <bytes>\\r\\n\\r\\n` frame."""
    var raw = encode_lsp_frame_bytes(payload.as_bytes())
    return bytes_to_lossy_utf8(ImmSpan(raw))


@inline(.always)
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


def _parse_nonneg_int_bytes(
    raw: ImmSpan[UInt8, _], max_len: Int = MAX_LSP_CONTENT_LENGTH
) -> Int:
    if len(raw) == 0:
        return -1
    var acc = 0
    for i in range(len(raw)):
        var b = raw[i]
        if b < UInt8(48) or b > UInt8(57):
            return -1
        var d = Int(b - UInt8(48))
        if acc > (max_len - d) // 10:
            return -2
        acc = acc * 10 + d
    return acc


def parse_header_block(
    header_bytes: ImmSpan[UInt8, _],
    max_content_length: Int = MAX_LSP_CONTENT_LENGTH,
) -> Tuple[Int, String]:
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
                if len(k_slice) == 0:
                    return (-1, String("malformed LSP header (empty name)"))
                if _ascii_eq_ignore_case(k_slice, "Content-Length"):
                    var parsed = _parse_nonneg_int_bytes(
                        v_slice, max_content_length
                    )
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
                    if content_len >= 0 and content_len != parsed:
                        return (
                            -1,
                            String("conflicting duplicate Content-Length header"),
                        )
                    content_len = parsed
            line_start = i + 1
        i += 1
    if content_len < 0:
        return (-1, String("missing Content-Length header"))
    return (content_len, String(""))


def find_header_end_simd(data: ImmSpan[UInt8, _]) -> Tuple[Int, Int]:
    """Locate `\\r\\n\\r\\n` via `perno.bytes.find_crlf_crlf` (with `\\n\\n` fallback).

    Returns `(header_end_offset, body_start_offset)` relative to `data`,
    or `(-1, -1)` if no header terminator is present yet.
    """
    var crlf_pos = find_crlf_crlf(data)
    var search_slice = data if crlf_pos < 0 else data[0:crlf_pos]
    var lflf_pos = find_subslice(
        search_slice, StaticString("\n\n").as_bytes()
    )
    if lflf_pos >= 0:
        return (lflf_pos, lflf_pos + 2)
    if crlf_pos >= 0:
        return (crlf_pos, crlf_pos + 4)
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
    var dst = buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var src = (
        buf.unsafe_ptr()
        .unsafe_offset(pos)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    unsafe_memmove(dest=dst, src=src, count=rem)
    buf.shrink(rem)
    pos = 0


struct LspFrameDecoder(Copyable, Movable):
    """Incremental partial-frame `Content-Length` decoder using SIMD `find_crlf_crlf`."""

    var _buf: List[UInt8]
    var _pos: Int
    var max_content_length: Int
    var max_header_bytes: Int
    var eof_seen: Bool

    def __init__(
        out self,
        max_content_length: Int = MAX_LSP_CONTENT_LENGTH,
        max_header_bytes: Int = MAX_LSP_HEADER_BYTES,
        initial_capacity: Int = DEFAULT_READ_CHUNK_SIZE,
    ):
        self._buf = List[UInt8](capacity=initial_capacity)
        self._pos = 0
        self.max_content_length = max_content_length
        self.max_header_bytes = max_header_bytes
        self.eof_seen = False

    def buffered_len(self) -> Int:
        return len(self._buf) - self._pos

    def push_bytes(mut self, data: ImmSpan[UInt8, _]):
        if len(data) > 0:
            self._buf.extend(data)

    def push_str(mut self, data: String):
        self.push_bytes(data.as_bytes())

    def mark_eof(mut self):
        self.eof_seen = True

    def clear(mut self):
        self._buf.clear()
        self._pos = 0
        self.eof_seen = False

    @inline(.never)
    def try_pop_frame(mut self) -> Optional[TransportReadResult]:
        """Extract the next complete frame if buffered, or return `None` when awaiting more bytes."""
        var unread_len = len(self._buf) - self._pos
        if unread_len == 0:
            if self.eof_seen:
                return TransportReadResult.eof_msg()
            return None

        var unread = ImmSpan(self._buf)[self._pos : len(self._buf)]
        var hdr = find_header_end_simd(unread)
        var hdr_end = hdr[0]
        var body_start = hdr[1]
        if hdr_end < 0:
            if unread_len > self.max_header_bytes:
                self._buf.clear()
                self._pos = 0
                return TransportReadResult.err_msg(
                    String("LSP header exceeds maximum size")
                )
            if self.eof_seen:
                self._buf.clear()
                self._pos = 0
                return TransportReadResult.err_msg(
                    String("incomplete LSP header before EOF")
                )
            return None

        if hdr_end > self.max_header_bytes:
            self._pos += body_start
            _compact_buffer(self._buf, self._pos)
            return TransportReadResult.err_msg(
                String("LSP header exceeds maximum size")
            )

        var parsed = parse_header_block(
            unread[0:hdr_end], self.max_content_length
        )
        if parsed[0] < 0:
            self._pos += body_start
            _compact_buffer(self._buf, self._pos)
            return TransportReadResult.err_msg(parsed[1])

        var clen = parsed[0]
        if unread_len < body_start + clen:
            if self.eof_seen:
                self._buf.clear()
                self._pos = 0
                return TransportReadResult.err_msg(
                    String("truncated LSP body before Content-Length bytes")
                )
            return None

        var payload = bytes_to_lossy_utf8(unread[body_start : body_start + clen])
        self._pos += body_start + clen
        _compact_buffer(self._buf, self._pos)
        return TransportReadResult.ok_msg(payload^)


struct AsyncFrameReader[S: AsyncRead & Movable & Deinitable](Movable):
    """Non-blocking `perno` LSP frame reader parameterized over `AsyncRead` (`AsyncPipe` or `MemStream`)."""

    var stream: Self.S
    var decoder: LspFrameDecoder
    var _read_buf: List[UInt8]

    def __init__(
        out self,
        var stream: Self.S,
        read_chunk_size: Int = DEFAULT_READ_CHUNK_SIZE,
        max_content_length: Int = MAX_LSP_CONTENT_LENGTH,
        max_header_bytes: Int = MAX_LSP_HEADER_BYTES,
    ):
        var chunk = read_chunk_size if read_chunk_size > 0 else DEFAULT_READ_CHUNK_SIZE
        self.stream = stream^
        self.decoder = LspFrameDecoder(
            max_content_length=max_content_length,
            max_header_bytes=max_header_bytes,
            initial_capacity=chunk,
        )
        self._read_buf = List[UInt8](length=chunk, fill=UInt8(0))

    @inline(.never)
    def read_message[I: Io](mut self, mut io: I) raises IoError -> TransportReadResult:
        """Read one `Content-Length`-framed LSP message via `io` (handles short reads & clean EOF)."""
        while True:
            if case .some(res) = self.decoder.try_pop_frame():
                return res.copy()
            if self.decoder.eof_seen:
                return TransportReadResult.eof_msg()
            var n: Int
            try:
                n = self.stream.read(io, Span(self._read_buf))
            except err:
                if err == IoError.INTR:
                    continue
                if err == IoError.AGAIN:
                    io.io_yield()
                    continue
                if err == IoError.EOF:
                    self.decoder.mark_eof()
                    continue
                raise err
            if n == 0:
                self.decoder.mark_eof()
                continue
            self.decoder.push_bytes(ImmSpan(self._read_buf)[0:n])

    def pump_to_channel[
        I: Io
    ](
        mut self,
        mut io: I,
        mut ch: LspMessageChannel,
        stop: StopToken = StopToken(),
    ):
        """Read framed messages into `ch` until EOF, `stop`, channel close, or I/O error."""
        while not stop.stop_requested():
            var msg: TransportReadResult
            try:
                msg = self.read_message(io)
            except err:
                var emsg = String("transport read error: ", err)
                try:
                    io.async_op(ch.send(TransportReadResult.err_msg(emsg)))
                except send_err:
                    if (
                        send_err != IoError.EOF
                        and send_err != IoError.STOPPED
                        and send_err != IoError.PIPE
                    ):
                        _log_transport_err(
                            "pump_to_channel.send_err", String(send_err)
                        )
                break
            var is_eof = msg.status == TransportStatus.eof
            if is_eof:
                break
            var is_err = msg.status == TransportStatus.error
            try:
                io.async_op(ch.send(msg^))
            except send_err:
                if (
                    send_err != IoError.EOF
                    and send_err != IoError.STOPPED
                    and send_err != IoError.PIPE
                ):
                    _log_transport_err(
                        "pump_to_channel.send", String(send_err)
                    )
                break
            if is_err:
                break
        ch.close()

    def into_inner(deinit self) -> Self.S:
        return self.stream^


struct AsyncFrameWriter[S: AsyncWrite & Movable & Deinitable](Movable):
    """Non-blocking `perno` LSP frame writer parameterized over `AsyncWrite` (`AsyncPipe` or `MemStream`)."""

    var stream: Self.S

    def __init__(out self, var stream: Self.S):
        self.stream = stream^

    def _write_all_bytes[
        I: Io
    ](mut self, mut io: I, data: ImmSpan[UInt8, _]) raises IoError:
        var total = len(data)
        var off = 0
        while off < total:
            var n: Int
            try:
                n = self.stream.write(io, data[off:total])
            except err:
                if err == IoError.INTR:
                    continue
                if err == IoError.AGAIN:
                    io.io_yield()
                    continue
                raise err
            if n <= 0:
                raise IoError.PIPE
            off += n

    def write_frame_bytes[
        I: Io
    ](mut self, mut io: I, payload: ImmSpan[UInt8, _]) raises IoError:
        var frame = encode_lsp_frame_bytes(payload)
        self._write_all_bytes(io, ImmSpan(frame))

    def write_message[I: Io](mut self, mut io: I, payload: String) raises IoError:
        self.write_frame_bytes(io, payload.as_bytes())

    def drain_from_channel[
        I: Io
    ](
        mut self,
        mut io: I,
        mut ch: LspMessageChannel,
        stop: StopToken = StopToken(),
    ):
        """Drain framed outbound payloads from `ch` to `self.stream` until channel EOF, `stop`, or write error."""
        while not stop.stop_requested():
            var msg: TransportReadResult
            try:
                msg = io.async_op(ch.recv())
            except recv_err:
                if recv_err == IoError.EOF or recv_err == IoError.STOPPED:
                    break
                if recv_err != IoError.PIPE:
                    _log_transport_err(
                        "drain_from_channel.recv", String(recv_err)
                    )
                break
            if msg.status == TransportStatus.eof:
                break
            if msg.status != TransportStatus.ok:
                continue
            try:
                self.write_message(io, msg.payload)
            except write_err:
                if (
                    write_err != IoError.EOF
                    and write_err != IoError.STOPPED
                    and write_err != IoError.PIPE
                ):
                    _log_transport_err(
                        "drain_from_channel.write", String(write_err)
                    )
                break

    def into_inner(deinit self) -> Self.S:
        return self.stream^


def open_async_stdio() raises IoError -> Tuple[
    AsyncFrameReader[AsyncPipe], AsyncFrameWriter[AsyncPipe]
]:
    """Wrap process `stdin`/`stdout` in non-blocking `perno` `AsyncPipe` frame adapters."""
    var p_in = async_stdin()
    var p_out = async_stdout()
    return (AsyncFrameReader(p_in^), AsyncFrameWriter(p_out^))


struct MemoryTransport(Copyable, Movable):
    """Synchronous in-memory byte-stream transport for quick deterministic framing tests."""

    var decoder: LspFrameDecoder
    var _out_frames: List[String]

    def __init__(out self):
        self.decoder = LspFrameDecoder()
        self._out_frames = List[String]()

    def feed_str(mut self, data: String):
        self.decoder.push_str(data)

    def feed_bytes(mut self, data: ImmSpan[UInt8, _]):
        self.decoder.push_bytes(data)

    def feed_eof(mut self):
        self.decoder.mark_eof()

    @inline(.never)
    def read_message(mut self) -> TransportReadResult:
        if case .some(res) = self.decoder.try_pop_frame():
            return res.copy()
        if self.decoder.buffered_len() == 0:
            return TransportReadResult.eof_msg()
        return TransportReadResult.err_msg(
            String("incomplete LSP frame in MemoryTransport")
        )

    def write_message(mut self, payload: String) -> Bool:
        self._out_frames.append(encode_lsp_frame(payload))
        return True
