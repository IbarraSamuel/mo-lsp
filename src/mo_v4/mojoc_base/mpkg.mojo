"""MPKG v1/v2 container header parser, MojoVersion ordering, compatibility gate, and zstd FFI."""

from std.collections import ImmSpan, List, Optional, Set, Span
from std.ffi import OwnedDLHandle, c_char, c_int, c_size_t, c_uint, external_call
from std.memory import ImmOpaquePointer
from std.os import getenv, listdir
from std.os.path import (
    dirname,
    exists,
    is_absolute,
    isdir,
    isfile,
    join,
    realpath,
)
from std.pathlib import cwd as os_cwd
from std.sys import inlined_assembly
from std.sys.info import CompilationTarget

from mo_v4.base import (
    AnalysisResult,
    CancelToken,
    DiagId,
    FrozenArc,
    IndeterminateReason,
)


comptime ZSTD_CONTENTSIZE_UNKNOWN: UInt64 = ~UInt64(0)
comptime ZSTD_CONTENTSIZE_ERROR: UInt64 = ~UInt64(1)
comptime MAX_MLIR_BUFFER_BYTES: UInt64 = UInt64(
    1
) << 31  # 2 GiB cap matching 31-bit region_offset
comptime ZSTD_SINGLE_SHOT_MAX_PREALLOC: UInt64 = UInt64(64 * 1024 * 1024)
comptime ZSTD_STREAM_CHUNK_BYTES: Int = 65536


enum ABRCKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Pre-release qualifier kind in a MojoVersion label."""

    case alpha
    case beta
    case rc
    case none


def _abrc_rank(k: ABRCKind) -> Int:
    if k == .alpha:
        return 0
    if k == .beta:
        return 1
    if k == .rc:
        return 2
    return 3


def _parse_uint_prefix(bytes: ImmSpan[UInt8, _], mut idx: Int) -> Optional[Int]:
    if idx >= len(bytes):
        return None
    var d0 = bytes[idx]
    if d0 < UInt8(ord("0")) or d0 > UInt8(ord("9")):
        return None
    var acc = 0
    while idx < len(bytes):
        var b = bytes[idx]
        if b < UInt8(ord("0")) or b > UInt8(ord("9")):
            break
        var digit = Int(b - UInt8(ord("0")))
        if acc > (0x7FFF_FFFF - digit) // 10:
            return None
        acc = acc * 10 + digit
        idx += 1
    return acc


def _starts_with_bytes(
    bytes: ImmSpan[UInt8, _], idx: Int, prefix: StaticString
) -> Bool:
    var p = prefix.as_bytes()
    if idx + len(p) > len(bytes):
        return False
    for i in range(len(p)):
        if bytes[idx + i] != p[i]:
            return False
    return True


struct MojoVersion(Copyable, Equatable, Movable, Writable):
    """Semantic version with PEP-440-style ABRC/.post/.dev ordering."""

    var major: UInt8
    var minor: UInt8
    var patch: UInt16
    var label: String
    var has_valid_label: Bool
    var abrc: ABRCKind
    var n_abrc: Optional[Int]
    var post_n: Optional[Int]
    var dev_n: Optional[Int]

    def __init__(
        out self,
        major: UInt8,
        minor: UInt8,
        patch: UInt16,
        var label: String = "",
    ):
        self.major = major
        self.minor = minor
        self.patch = patch
        self.label = label^
        self.abrc = .none
        self.n_abrc = None
        self.post_n = None
        self.dev_n = None
        self.has_valid_label = True
        self.has_valid_label = self._parse_label()
        if not self.has_valid_label:
            self.abrc = .none
            self.n_abrc = None
            self.post_n = None
            self.dev_n = None

    @staticmethod
    def zero() -> Self:
        return Self(0, 0, 0, "")

    def _parse_label(mut self) -> Bool:
        var bytes = self.label.as_bytes()
        var idx = 0
        if _starts_with_bytes(bytes, idx, "alpha"):
            self.abrc = .alpha
            idx += 5
        elif _starts_with_bytes(bytes, idx, "a"):
            self.abrc = .alpha
            idx += 1
        elif _starts_with_bytes(bytes, idx, "beta"):
            self.abrc = .beta
            idx += 4
        elif _starts_with_bytes(bytes, idx, "b"):
            self.abrc = .beta
            idx += 1
        elif _starts_with_bytes(bytes, idx, "rc"):
            self.abrc = .rc
            idx += 2
        elif _starts_with_bytes(bytes, idx, "c"):
            self.abrc = .rc
            idx += 1

        if self.abrc != .none:
            if case .some(n) = _parse_uint_prefix(bytes, idx):
                self.n_abrc = n
            else:
                return False

        if _starts_with_bytes(bytes, idx, ".post"):
            idx += 5
            if idx == len(bytes) or bytes[idx] == UInt8(ord(".")):
                self.post_n = 0
            elif case .some(n) = _parse_uint_prefix(bytes, idx):
                self.post_n = n
            else:
                return False

        if _starts_with_bytes(bytes, idx, ".dev"):
            idx += 4
            if idx == len(bytes):
                self.dev_n = 0
            elif case .some(n) = _parse_uint_prefix(bytes, idx):
                self.dev_n = n
            else:
                return False

        return idx == len(bytes)

    def cmp_key(self) -> Tuple[Int, Int, Int, Int, Int, Int, Int]:
        var pre_class: Int
        if self.abrc == .none and not self.post_n and self.dev_n:
            pre_class = -1
        else:
            pre_class = _abrc_rank(self.abrc)
        return (
            Int(self.major),
            Int(self.minor),
            Int(self.patch),
            pre_class,
            self.n_abrc.or_else(0x7FFF_FFFF),
            self.post_n.or_else(-0x7FFF_FFFF - 1),
            self.dev_n.or_else(0x7FFF_FFFF),
        )

    def __lt__(self, other: Self) -> Bool:
        return self.cmp_key() < other.cmp_key()

    def __gt__(self, other: Self) -> Bool:
        return self.cmp_key() > other.cmp_key()

    def __le__(self, other: Self) -> Bool:
        return self.cmp_key() <= other.cmp_key()

    def __ge__(self, other: Self) -> Bool:
        return self.cmp_key() >= other.cmp_key()

    def __eq__(self, other: Self) -> Bool:
        return (
            self.major == other.major
            and self.minor == other.minor
            and self.patch == other.patch
            and self.abrc == other.abrc
            and self.n_abrc == other.n_abrc
            and self.post_n == other.post_n
            and self.dev_n == other.dev_n
        )

    def is_non_zero(self) -> Bool:
        return (
            self.major != 0
            or self.minor != 0
            or self.patch != 0
            or self.label.byte_length() > 0
        )

    def display(self) -> String:
        return String(self.major, ".", self.minor, ".", self.patch, self.label)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.major, ".", self.minor, ".", self.patch, self.label)


@fieldwise_init
struct MPKGHeader(Copyable, Movable):
    """Parsed 8-byte-aligned MPKG v1/v2 header."""

    var format_version: UInt8
    var mojo_version: MojoVersion
    var modular_version: MojoVersion
    var mlir_checksum: String
    var uncompressed_size: UInt64
    var header_size: Int


@fieldwise_init
struct FrozenMPKGBuffer(Copyable, Movable):
    """Immutable ref-counted MPKG header + decompressed MLIR bytecode payload.
    """

    var header: MPKGHeader
    var payload: FrozenArc[List[UInt8]]


def _read_u8(s: ImmSpan[UInt8, _], mut p: Int) raises -> UInt8:
    if p >= len(s):
        raise Error("read past end of buffer")
    var v = s[p]
    p += 1
    return v


def _read_u16_le(s: ImmSpan[UInt8, _], mut p: Int) raises -> UInt16:
    if p + 2 > len(s):
        raise Error("read past end of buffer")
    var v = UInt16(s[p]) | (UInt16(s[p + 1]) << 8)
    p += 2
    return v


def _read_u64_le(s: ImmSpan[UInt8, _], mut p: Int) raises -> UInt64:
    if p + 8 > len(s):
        raise Error("read past end of buffer")
    var v = UInt64(0)
    for i in range(8):
        v |= UInt64(s[p + i]) << UInt64(i * 8)
    p += 8
    return v


def _read_cstr(
    s: ImmSpan[UInt8, _], mut p: Int, err_msg: StaticString
) raises -> String:
    var start = p
    while p < len(s) and s[p] != 0:
        p += 1
    if p >= len(s):
        raise Error(err_msg)
    var out = String(from_utf8=s[start:p])
    p += 1
    return out^


def parse_mpkg_header(
    raw: ImmSpan[UInt8, _], path: String = ""
) raises -> MPKGHeader:
    """Parse an MPKG v1/v2 container header without decompressing the payload.
    """
    if len(raw) < 4 or (
        raw[0] != UInt8(ord("M"))
        or raw[1] != UInt8(ord("P"))
        or raw[2] != UInt8(ord("K"))
        or raw[3] != UInt8(ord("G"))
    ):
        raise Error(
            t"invalid Mojo precompiled file '{path}': invalid magic bytes"
        )
    if len(raw) < 8:
        raise Error(
            t"invalid Mojo precompiled file '{path}': invalid header size"
        )

    var pos = 4
    try:
        var fmt_ver = _read_u8(raw, pos)
        if fmt_ver != 1 and fmt_ver != 2:
            raise Error("invalid header size")
        pos += 3  # skip reserved[3] ("...")
        var maj1 = _read_u8(raw, pos)
        var min1 = _read_u8(raw, pos)
        var pat1 = _read_u16_le(raw, pos)
        var lbl1 = _read_cstr(raw, pos, "invalid version encoding")
        var mojo_ver = MojoVersion(maj1, min1, pat1, lbl1^)

        var maj2 = _read_u8(raw, pos)
        var min2 = _read_u8(raw, pos)
        var pat2 = _read_u16_le(raw, pos)
        var lbl2 = _read_cstr(raw, pos, "invalid version encoding")
        var mod_ver = MojoVersion(maj2, min2, pat2, lbl2^)

        var checksum = _read_cstr(raw, pos, "invalid checksum encoding")
        var uncomp_size = UInt64(0)
        if fmt_ver == 2:
            uncomp_size = _read_u64_le(raw, pos)
        elif fmt_ver != 1:
            raise Error("invalid header size")

        var hdr_size = (pos + 7) & ~7
        if len(raw) < hdr_size:
            raise Error("invalid header size")
        if fmt_ver == 1:
            uncomp_size = UInt64(len(raw) - hdr_size)

        return MPKGHeader(
            fmt_ver,
            mojo_ver^,
            mod_ver^,
            checksum^,
            uncomp_size,
            hdr_size,
        )
    except err:
        var msg = String(err.copy())
        raise Error(t"invalid Mojo precompiled file '{path}': {msg}")


def validate_mpkg_compatibility(
    header: MPKGHeader,
    path: String,
    expected_mojo_version: MojoVersion,
    expected_mlir_checksum: String,
    ignore_incompatible_errors: Bool = False,
) raises:
    """Apply checksum-first compatibility check matching MojoPrecompiledFile.cpp.
    """
    var skip_validate = (
        ignore_incompatible_errors
        or getenv("MOJO_NO_VALIDATE_MOJOPKG").byte_length() > 0
    )
    if skip_validate:
        return
    if header.mlir_checksum == expected_mlir_checksum:
        return

    var base = String(
        "Mojo precompiled file is incompatible with the current version of"
        " the Mojo compiler"
    )
    var suffix = String(
        ". To proceed, recreate the precompiled file with `mojo"
        " precompile`, or use the version of the compiler it was created"
        " with."
    )
    var pkg_ref = String(t" '{path}'") if path.byte_length() > 0 else String("")
    if (
        expected_mojo_version.is_non_zero()
        and header.mojo_version.is_non_zero()
    ):
        if header.mojo_version != expected_mojo_version:
            var cmp = (
                "newer" if header.mojo_version
                > expected_mojo_version else "older"
            )
            raise Error(
                t"{base}. Precompiled file{pkg_ref} version"
                t" {header.mojo_version.display()} is {cmp} than compiler"
                t" version {expected_mojo_version.display()}{suffix}"
            )
        raise Error(
            t"{base}. Precompiled file{pkg_ref} version"
            t" {header.mojo_version.display()} matches the compiler version,"
            t" but has incompatible MLIR bytecode{suffix}"
        )
    if expected_mojo_version.is_non_zero():
        raise Error(
            t"{base} ({expected_mojo_version.display()}). Precompiled"
            t" file{pkg_ref} is missing version information{suffix}"
        )
    raise Error(
        t"{base}. Precompiled file{pkg_ref} was built with version"
        t" {header.mojo_version.display()} but the compiler is missing version"
        t" information{suffix}"
    )


def _open_zstd_handle() raises -> OwnedDLHandle:
    """Open libzstd probing CONDA_PREFIX/lib before system paths."""
    var candidates = List[String]()
    var conda_prefix = getenv("CONDA_PREFIX")
    comptime if CompilationTarget.is_macos():
        if conda_prefix.byte_length() > 0:
            candidates.append(join(conda_prefix, "lib", "libzstd.dylib"))
        candidates.append("/opt/homebrew/lib/libzstd.dylib")
        candidates.append("/usr/local/lib/libzstd.dylib")
        candidates.append("libzstd.dylib")
    else:
        if conda_prefix.byte_length() > 0:
            candidates.append(join(conda_prefix, "lib", "libzstd.so.1"))
            candidates.append(join(conda_prefix, "lib", "libzstd.so"))
        candidates.append("libzstd.so.1")
        candidates.append("libzstd.so")

    for i in range(len(candidates)):
        try:
            return OwnedDLHandle(candidates[i])
        except:
            pass

    raise Error("failed to load libzstd shared library")


def _read_zstd_error_name(
    var zstd: OwnedDLHandle, res: c_size_t
) raises -> String:
    """Copy ZSTD_getErrorName C-string while keeping libzstd dlopen handle alive.
    """
    var zstd_err_name = zstd.get_function[UInt]("ZSTD_getErrorName")
    var err_addr = zstd_err_name(res)
    var msg = String("")
    if err_addr != 0:
        var ptr = Pointer[c_char, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(err_addr)
        )
        msg = String(unsafe_from_utf8_ptr=ptr)
    # Prevent Mojo ASAP destruction from running dlclose() before ptr is read.
    _ = zstd^
    return msg^


@fieldwise_init
struct _ZstdInBuffer(TrivialRegisterPassable):
    var src: UInt
    var size: c_size_t
    var pos: c_size_t


@fieldwise_init
struct _ZstdOutBuffer(TrivialRegisterPassable):
    var dst: UInt
    var size: c_size_t
    var pos: c_size_t


def _decompress_zstd_streamed(
    var zstd: OwnedDLHandle,
    expected_size: UInt64,
    payload: ImmSpan[UInt8, _],
    path: String,
    cancel: CancelToken = CancelToken.none(),
) raises -> List[UInt8]:
    """Stream-decompress zstd payload in bounded chunks with cooperative cancellation.
    """
    var zstd_create = zstd.get_function[UInt]("ZSTD_createDStream")
    var zstd_init = zstd.get_function[c_size_t]("ZSTD_initDStream")
    var zstd_step = zstd.get_function[c_size_t]("ZSTD_decompressStream")
    var zstd_free = zstd.get_function[c_size_t]("ZSTD_freeDStream")
    var zstd_is_error = zstd.get_function[c_uint]("ZSTD_isError")

    var dstream = zstd_create()
    if dstream == 0:
        raise Error(
            String(
                "failed to decompress Mojo precompiled file '",
                path,
                "': ZSTD_createDStream returned null",
            )
        )

    var init_rc = zstd_init(dstream)
    if zstd_is_error(init_rc) != 0:
        _ = zstd_free(dstream)
        var msg = _read_zstd_error_name(zstd^, init_rc)
        if msg.byte_length() > 0:
            raise Error(
                String(
                    "failed to decompress Mojo precompiled file '",
                    path,
                    "': ",
                    msg,
                )
            )
        raise Error(
            String(
                "failed to decompress Mojo precompiled file '",
                path,
                "': zstd init error ",
                init_rc,
            )
        )

    var init_cap = Int(expected_size)
    if init_cap > ZSTD_STREAM_CHUNK_BYTES:
        init_cap = ZSTD_STREAM_CHUNK_BYTES
    if init_cap < 0:
        init_cap = 0
    var out = List[UInt8](capacity=init_cap)
    var chunk = List[UInt8](unsafe_uninit_length=ZSTD_STREAM_CHUNK_BYTES)
    var in_buf = _ZstdInBuffer(
        UInt(Int(payload.unsafe_ptr())), c_size_t(len(payload)), c_size_t(0)
    )
    var out_buf = _ZstdOutBuffer(
        UInt(Int(Span(chunk).unsafe_ptr())),
        c_size_t(ZSTD_STREAM_CHUNK_BYTES),
        c_size_t(0),
    )

    while True:
        if cancel.is_cancelled():
            _ = payload
            _ = chunk
            _ = zstd_free(dstream)
            _ = zstd^
            raise Error("MPKG decompression cancelled")
        out_buf.pos = c_size_t(0)
        var prev_in_pos = in_buf.pos
        var last_rc = zstd_step(
            dstream, Pointer(to=out_buf), Pointer(to=in_buf)
        )
        if zstd_is_error(last_rc) != 0:
            _ = payload
            _ = chunk
            _ = zstd_free(dstream)
            var msg = _read_zstd_error_name(zstd^, last_rc)
            if msg.byte_length() > 0:
                raise Error(
                    String(
                        "failed to decompress Mojo precompiled file '",
                        path,
                        "': ",
                        msg,
                    )
                )
            raise Error(
                String(
                    "failed to decompress Mojo precompiled file '",
                    path,
                    "': zstd stream error ",
                    last_rc,
                )
            )
        var produced = Int(out_buf.pos)
        if produced > 0:
            if UInt64(produced) > expected_size or UInt64(
                len(out)
            ) > expected_size - UInt64(produced):
                _ = payload
                _ = chunk
                _ = zstd_free(dstream)
                raise Error(
                    String(
                        "failed to decompress Mojo precompiled file '",
                        path,
                        "': decompressed stream exceeds expected ",
                        expected_size,
                    )
                )
            for i in range(produced):
                out.append(chunk[i])
        if last_rc == 0:
            break
        if in_buf.pos == prev_in_pos and produced == 0:
            _ = payload
            _ = chunk
            _ = zstd_free(dstream)
            raise Error(
                String(
                    "failed to decompress Mojo precompiled file '",
                    path,
                    "': truncated or stalled zstd stream",
                )
            )

    # Keep payload & chunk storage alive across the raw-address FFI loop.
    _ = payload
    _ = chunk
    _ = zstd_free(dstream)
    _ = zstd^
    if UInt64(len(out)) != expected_size:
        raise Error(
            String(
                "failed to decompress Mojo precompiled file '",
                path,
                "': decompressed size ",
                len(out),
                " != expected ",
                expected_size,
            )
        )
    return out^


def decompress_mpkg_payload(
    header: MPKGHeader,
    payload: ImmSpan[UInt8, _],
    path: String = "",
    cancel: CancelToken = CancelToken.none(),
) raises -> List[UInt8]:
    """Decompress V2 zstd payload or copy V1 raw MLIR payload."""
    if cancel.is_cancelled():
        raise Error("MPKG decompression cancelled")
    if header.format_version == 1:
        var out = List[UInt8](capacity=len(payload))
        for i in range(len(payload)):
            out.append(payload[i])
        return out^

    if header.uncompressed_size > MAX_MLIR_BUFFER_BYTES:
        raise Error(
            t"failed to decompress Mojo precompiled file '{path}': uncompressed"
            t" size {header.uncompressed_size} exceeds 2 GiB limit"
        )

    var zstd = _open_zstd_handle()
    var zstd_frame_size = zstd.get_function[UInt64]("ZSTD_getFrameContentSize")
    var frame_size = zstd_frame_size(
        payload.unsafe_ptr(), c_size_t(len(payload))
    )
    if frame_size == ZSTD_CONTENTSIZE_ERROR:
        raise Error(
            t"failed to decompress Mojo precompiled file '{path}': invalid zstd"
            t" frame header"
        )
    if (
        frame_size != ZSTD_CONTENTSIZE_UNKNOWN
        and frame_size != header.uncompressed_size
    ):
        raise Error(
            t"failed to decompress Mojo precompiled file '{path}': zstd frame"
            t" content size {frame_size} != header uncompressed_size"
            t" {header.uncompressed_size}"
        )

    if (
        frame_size == ZSTD_CONTENTSIZE_UNKNOWN
        or header.uncompressed_size > ZSTD_SINGLE_SHOT_MAX_PREALLOC
    ):
        return _decompress_zstd_streamed(
            zstd^, header.uncompressed_size, payload, path, cancel
        )

    var alloc_len = (
        Int(header.uncompressed_size) if header.uncompressed_size > 0 else 1
    )
    var mlir_bytes = List[UInt8](unsafe_uninit_length=alloc_len)
    var zstd_decompress = zstd.get_function[c_size_t]("ZSTD_decompress")
    var zstd_is_error = zstd.get_function[c_uint]("ZSTD_isError")
    var res = zstd_decompress(
        Span(mlir_bytes).unsafe_ptr(),
        c_size_t(header.uncompressed_size),
        payload.unsafe_ptr(),
        c_size_t(len(payload)),
    )
    if zstd_is_error(res) != 0:
        var msg = _read_zstd_error_name(zstd^, res)
        if msg.byte_length() > 0:
            raise Error(
                t"failed to decompress Mojo precompiled file '{path}': {msg}"
            )
        raise Error(
            t"failed to decompress Mojo precompiled file '{path}': zstd error"
            t" code {res}"
        )
    if UInt64(res) != header.uncompressed_size:
        raise Error(
            t"failed to decompress Mojo precompiled file '{path}': decompressed"
            t" size {res} != expected {header.uncompressed_size}"
        )
    if header.uncompressed_size == 0:
        return List[UInt8]()
    return mlir_bytes^


def load_mpkg_mlir_buffer(
    path: String,
    expected_mojo_version: MojoVersion = MojoVersion.zero(),
    expected_mlir_checksum: String = "",
    ignore_incompatible_errors: Bool = True,
    cancel: CancelToken = CancelToken.none(),
) raises -> Tuple[MPKGHeader, List[UInt8]]:
    """Read, validate, and decompress an MPKG v1/v2 `.mojoc` archive."""
    if cancel.is_cancelled():
        raise Error("MPKG load cancelled")
    var raw: List[UInt8]
    with open(path, "r") as f:
        raw = f.read_bytes()

    var span = ImmSpan(raw)
    var header = parse_mpkg_header(span, path)
    validate_mpkg_compatibility(
        header,
        path,
        expected_mojo_version,
        expected_mlir_checksum,
        ignore_incompatible_errors,
    )
    var payload = span[header.header_size :]
    var mlir_bytes = decompress_mpkg_payload(header, payload, path, cancel)
    return (header^, mlir_bytes^)


def load_mpkg_frozen(
    path: String,
    expected_mojo_version: MojoVersion = MojoVersion.zero(),
    expected_mlir_checksum: String = "",
    ignore_incompatible_errors: Bool = True,
    cancel: CancelToken = CancelToken.none(),
) -> AnalysisResult[FrozenMPKGBuffer]:
    """Load an MPKG archive into an immutable `FrozenArc`-backed payload."""
    if cancel.is_cancelled():
        return AnalysisResult[FrozenMPKGBuffer].indeterminate(
            IndeterminateReason.CANCELLED
        )
    try:
        var loaded = load_mpkg_mlir_buffer(
            path,
            expected_mojo_version,
            expected_mlir_checksum,
            ignore_incompatible_errors,
            cancel,
        )
        var hdr = loaded[0].copy()
        var buf = loaded[1].copy()
        var frozen = FrozenMPKGBuffer(hdr^, FrozenArc(buf^))
        return AnalysisResult[FrozenMPKGBuffer].known(frozen^)
    except:
        if cancel.is_cancelled():
            return AnalysisResult[FrozenMPKGBuffer].indeterminate(
                IndeterminateReason.CANCELLED
            )
        return AnalysisResult[FrozenMPKGBuffer].failed(DiagId.INVALID)


def reload_mpkg_mlir_buffer(
    path: String,
    expected_uncompressed_size: UInt64 = 0,
    cancel: CancelToken = CancelToken.none(),
) raises -> List[UInt8]:
    """Re-decompress an already-validated MPKG v1/v2 `.mojoc` archive on cold reload.
    """
    if cancel.is_cancelled():
        raise Error("MPKG reload cancelled")
    var raw: List[UInt8]
    with open(path, "r") as f:
        raw = f.read_bytes()

    var span = ImmSpan(raw)
    var header = parse_mpkg_header(span, path)
    if (
        expected_uncompressed_size > 0
        and header.uncompressed_size != expected_uncompressed_size
    ):
        raise Error(
            t"failed to reload Mojo precompiled file '{path}': uncompressed"
            t" size {header.uncompressed_size} != expected"
            t" {expected_uncompressed_size}"
        )
    var payload = span[header.header_size :]
    return decompress_mpkg_payload(header, payload, path, cancel)


def safe_normpath(path: String) -> String:
    """Byte-level POSIX normpath avoiding Mojo 1.3.0 UTF-8 `StringSpan` slice crashes.
    """
    var bs = path.as_bytes()
    var n = len(bs)
    if n == 0:
        return String(".")
    comptime _SLASH: UInt8 = UInt8(ord("/"))
    comptime _DOT: UInt8 = UInt8(ord("."))
    var slash_count = 0
    while slash_count < n and bs[slash_count] == _SLASH:
        slash_count += 1
    var initial_slashes = 2 if slash_count == 2 else (
        1 if slash_count > 0 else 0
    )
    var seg_starts = List[Int]()
    var seg_ends = List[Int]()
    var i = slash_count
    while i < n:
        while i < n and bs[i] == _SLASH:
            i += 1
        var s = i
        while i < n and bs[i] != _SLASH:
            i += 1
        var seg_len = i - s
        if seg_len == 0:
            continue
        if seg_len == 1 and bs[s] == _DOT:
            continue
        if seg_len == 2 and bs[s] == _DOT and bs[s + 1] == _DOT:
            var m = len(seg_starts)
            if m > 0:
                var ps = seg_starts[m - 1]
                var pe = seg_ends[m - 1]
                var prev_is_dd = (
                    pe - ps == 2 and bs[ps] == _DOT and bs[ps + 1] == _DOT
                )
                if not prev_is_dd:
                    _ = seg_starts.pop()
                    _ = seg_ends.pop()
                    continue
            if initial_slashes == 0:
                seg_starts.append(s)
                seg_ends.append(i)
            continue
        seg_starts.append(s)
        seg_ends.append(i)
    if initial_slashes == 0 and len(seg_starts) == 0:
        return String(".")
    var total_cap = initial_slashes
    for k in range(len(seg_starts)):
        if k > 0:
            total_cap += 1
        total_cap += seg_ends[k] - seg_starts[k]
    var out = List[UInt8](capacity=total_cap)
    for _ in range(initial_slashes):
        out.append(_SLASH)
    for k in range(len(seg_starts)):
        if k > 0:
            out.append(_SLASH)
        var s = seg_starts[k]
        var e = seg_ends[k]
        for j in range(s, e):
            out.append(bs[j])
    return String(StringSpan(unsafe_from_utf8=ImmSpan(out)))


@inline(.always)
def _mpkg_keep_alive_imm(p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


def _mpkg_is_executable_file(path: String) -> Bool:
    if path.byte_length() == 0 or not isfile(path):
        return False
    var p = path.copy()
    var rc = external_call["access", c_int](p.as_c_string_span(), c_int(1))
    _mpkg_keep_alive_imm(
        ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(p.as_bytes().unsafe_ptr())
        )
    )
    return rc == 0


def _mpkg_std_from_mojo_bin(mojo_bin: String) -> Optional[String]:
    if mojo_bin.byte_length() == 0:
        return None
    var real_bin = safe_normpath(mojo_bin)
    try:
        real_bin = safe_normpath(realpath(mojo_bin))
    except err:
        _ = err
    var bin_dir = dirname(real_bin)
    if bin_dir.byte_length() == 0:
        return None
    var cand = safe_normpath(join(bin_dir, "..", "lib"))
    cand = join(cand, "mojo", "std.mojoc")
    if isfile(cand):
        return cand^
    return None


def find_default_std_mojoc_path() -> Optional[String]:
    """Locate active environment std.mojoc via CONDA_PREFIX, local pixi env, or PATH `mojo`.
    """
    var conda_prefix = getenv("CONDA_PREFIX")
    if conda_prefix.byte_length() > 0:
        var candidate = join(conda_prefix, "lib", "mojo", "std.mojoc")
        if isfile(candidate):
            return candidate^
    var local_pixi = ".pixi/envs/default/lib/mojo/std.mojoc"
    if isfile(local_pixi):
        return String(local_pixi)
    var path_env = getenv("PATH")
    if path_env.byte_length() > 0:
        var bs = path_env.as_bytes()
        var n = len(bs)
        var s = 0
        while s <= n:
            var e = s
            while e < n and bs[e] != UInt8(ord(":")):
                e += 1
            if e > s:
                var dir_str = String(StringSpan(unsafe_from_utf8=bs[s:e]))
                var mojo_bin = join(dir_str, "mojo")
                if _mpkg_is_executable_file(mojo_bin):
                    if case .some(std_path) = _mpkg_std_from_mojo_bin(
                        mojo_bin
                    ):
                        return std_path.copy()
            s = e + 1
    return None


def find_std_mojoc_in_roots(roots: List[String]) -> Optional[String]:
    """Locate `std.mojoc` inside workspace `.pixi`/`.magic` environments deterministically.
    """
    for i in range(len(roots)):
        var raw = roots[i]
        if raw.byte_length() == 0:
            continue
        var root = safe_normpath(raw)
        if root.byte_length() == 0:
            continue
        var pixi_envs = join(root, ".pixi", "envs")
        var pixi_default = join(pixi_envs, "default", "lib")
        pixi_default = join(pixi_default, "mojo", "std.mojoc")
        if isfile(pixi_default):
            return pixi_default^
        if isdir(pixi_envs):
            try:
                var envs = listdir(pixi_envs)
                sort(envs)
                for j in range(len(envs)):
                    var env_name = envs[j]
                    if env_name == "default" or env_name.byte_length() == 0:
                        continue
                    var cand = join(pixi_envs, env_name, "lib")
                    cand = join(cand, "mojo", "std.mojoc")
                    if isfile(cand):
                        return cand^
            except err:
                _ = err
        var magic_envs = join(root, ".magic", "envs")
        if isdir(magic_envs):
            try:
                var envs = listdir(magic_envs)
                sort(envs)
                for j in range(len(envs)):
                    var env_name = envs[j]
                    if env_name.byte_length() == 0:
                        continue
                    var cand = join(magic_envs, env_name, "lib")
                    cand = join(cand, "mojo", "std.mojoc")
                    if isfile(cand):
                        return cand^
            except err:
                _ = err
    return None


def _to_lower_ascii_bytes(s: String) -> String:
    var bs = s.as_bytes()
    var out = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        var c = bs[i]
        if c >= UInt8(ord("A")) and c <= UInt8(ord("Z")):
            out.append(c + UInt8(32))
        else:
            out.append(c)
    return String(StringSpan(unsafe_from_utf8=ImmSpan(out)))


def _mojoc_stem(name: String) -> String:
    """Extract package stem from a `<stem>.mojoc` filename using byte slicing."""
    if not name.endswith(".mojoc"):
        return String("")
    var bs = name.as_bytes()
    if len(bs) <= 6:
        return String("")
    var out = List[UInt8](capacity=len(bs) - 6)
    for i in range(len(bs) - 6):
        out.append(bs[i])
    return String(StringSpan(unsafe_from_utf8=ImmSpan(out)))


def _sort_stem_path_pairs(mut stems: List[String], mut paths: List[String]):
    """Sort parallel `(stem, path)` lists lexicographically by `(stem, path)`."""
    var n = len(stems)
    for i in range(1, n):
        var key_s = stems[i].copy()
        var key_p = paths[i].copy()
        var j = i - 1
        while j >= 0 and (
            stems[j] > key_s or (stems[j] == key_s and paths[j] > key_p)
        ):
            stems[j + 1] = stems[j].copy()
            paths[j + 1] = paths[j].copy()
            j -= 1
        stems[j + 1] = key_s^
        paths[j + 1] = key_p^


def read_mpkg_header_for_path(path: String) -> Optional[MPKGHeader]:
    """Read MPKG header using a 4 KB head read (full read only for v1)."""
    try:
        var head_bytes: List[UInt8]
        with open(path, "r") as f:
            head_bytes = f.read_bytes(4096)
        var hdr = parse_mpkg_header(ImmSpan(head_bytes), path)
        if hdr.format_version == 1:
            var full_bytes: List[UInt8]
            with open(path, "r") as f2:
                full_bytes = f2.read_bytes()
            return parse_mpkg_header(ImmSpan(full_bytes), path)
        return hdr^
    except:
        return None


def canonicalize_mojoc_path(path: String) -> String:
    """Normalize a `.mojoc` path to an absolute/canonical path when possible.

    Existing paths resolve via `realpath` (eliminating `./x`, `x`, `<cwd>/x`,
    and symlinked-prefix duplicate `.moimg` cache entries). Non-existent
    relative paths are normalized with `safe_normpath` and joined with `cwd`.
    """
    if path.byte_length() == 0:
        return String("")
    var norm = safe_normpath(path)
    if exists(norm):
        try:
            return safe_normpath(realpath(norm))
        except:
            pass
    if not is_absolute(norm):
        try:
            var cwd_s = os_cwd().path
            if cwd_s.byte_length() > 0:
                return safe_normpath(join(cwd_s, norm))
        except:
            pass
    return norm^


def discover_extra_mojoc_paths(
    std_mojoc_path: String,
    include_roots: List[String] = List[String](),
    expected_mlir_checksum: String = "",
    ignore_incompatible: Bool = False,
) -> List[String]:
    """Discover compatible non-`std` `.mojoc` archives in `include_roots` and `dirname(std_mojoc_path)`.

    Earlier entries in `include_roots` take precedence over later ones and over
    `dirname(std_mojoc_path)` when deduplicating by package stem. Results are
    sorted deterministically by `(stem, path)`. Unreadable archives and archives
    whose MLIR checksum mismatches are skipped (unless `ignore_incompatible=True`).
    Fails closed (returns empty list) when `ignore_incompatible=False` and no
    reference MLIR checksum is available.
    """
    var scan_dirs = List[String]()
    var seen_dirs = Set[String]()
    for i in range(len(include_roots)):
        var raw = include_roots[i]
        if raw.byte_length() == 0:
            continue
        var norm = safe_normpath(raw)
        if norm.byte_length() > 0 and norm not in seen_dirs:
            seen_dirs.add(norm.copy())
            scan_dirs.append(norm^)
    var norm_std_path = safe_normpath(std_mojoc_path)
    var canon_std_path = canonicalize_mojoc_path(std_mojoc_path)
    var std_dir = dirname(std_mojoc_path)
    if std_dir.byte_length() == 0:
        std_dir = String(".")
    var norm_std_dir = safe_normpath(std_dir)
    if norm_std_dir.byte_length() > 0 and norm_std_dir not in seen_dirs:
        seen_dirs.add(norm_std_dir.copy())
        scan_dirs.append(norm_std_dir^)

    var eff_expected = _to_lower_ascii_bytes(expected_mlir_checksum)
    if not ignore_incompatible and eff_expected.byte_length() == 0:
        if case .some(std_hdr) = read_mpkg_header_for_path(std_mojoc_path):
            eff_expected = _to_lower_ascii_bytes(std_hdr.mlir_checksum)
        if eff_expected.byte_length() == 0:
            # Fail closed: cannot verify compatibility without a reference checksum.
            return List[String]()

    var seen_stems = Set[String]()
    var out_stems = List[String]()
    var out_paths = List[String]()

    for di in range(len(scan_dirs)):
        ref d = scan_dirs[di]
        if not isdir(d):
            continue
        var entries: List[String]
        try:
            entries = listdir(d)
        except:
            continue
        sort(entries)
        for ei in range(len(entries)):
            var name = entries[ei]
            if name == "std.mojoc" or not name.endswith(".mojoc"):
                continue
            var full_path = safe_normpath(join(d, name))
            if (
                full_path == norm_std_path
                or canonicalize_mojoc_path(full_path) == canon_std_path
            ):
                continue
            var stem = _mojoc_stem(name)
            if stem.byte_length() == 0 or stem in seen_stems:
                continue
            if not isfile(full_path):
                continue
            var hdr_opt = read_mpkg_header_for_path(full_path)
            if not hdr_opt:
                continue
            if not ignore_incompatible and eff_expected.byte_length() > 0:
                var got = _to_lower_ascii_bytes(
                    hdr_opt.value().mlir_checksum
                )
                if got != eff_expected:
                    continue
            seen_stems.add(stem.copy())
            out_stems.append(stem^)
            out_paths.append(full_path^)

    _sort_stem_path_pairs(out_stems, out_paths)
    return out_paths^


def detect_active_std_mojoc_header() -> Optional[MPKGHeader]:
    """Read MPKG header of active environment std.mojoc without full decompression.
    """
    var path_opt = find_default_std_mojoc_path()
    if not path_opt:
        return None
    return read_mpkg_header_for_path(path_opt.value())
