"""Unit tests for mo_check.mojoc.mpkg (MPKG v1/v2, MojoVersion, compatibility gate, zstd FFI)."""

from std.collections import ImmSpan, List
from std.os import setenv, unsetenv
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    parse_filter_arg,
)
from mo_check.mojoc.mpkg import (
    ABRCKind,
    MPKGHeader,
    MojoVersion,
    decompress_mpkg_payload,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
    load_mpkg_mlir_buffer,
    parse_mpkg_header,
    validate_mpkg_compatibility,
)


def _append_str(mut buf: List[UInt8], s: String):
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        buf.append(bytes[i])
    buf.append(0)


def _append_u16_le(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


def _append_u64_le(mut buf: List[UInt8], v: UInt64):
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def _make_synthetic_mpkg(
    fmt_ver: UInt8,
    mojo_ver: MojoVersion,
    mod_ver: MojoVersion,
    checksum: String,
    uncomp_size: UInt64,
    payload: List[UInt8],
) -> List[UInt8]:
    var buf = List[UInt8]()
    buf.append(UInt8(ord("M")))
    buf.append(UInt8(ord("P")))
    buf.append(UInt8(ord("K")))
    buf.append(UInt8(ord("G")))
    buf.append(fmt_ver)
    buf.append(UInt8(ord(".")))
    buf.append(UInt8(ord(".")))
    buf.append(UInt8(ord(".")))

    buf.append(mojo_ver.major)
    buf.append(mojo_ver.minor)
    _append_u16_le(buf, mojo_ver.patch)
    _append_str(buf, mojo_ver.label)

    buf.append(mod_ver.major)
    buf.append(mod_ver.minor)
    _append_u16_le(buf, mod_ver.patch)
    _append_str(buf, mod_ver.label)

    _append_str(buf, checksum)
    if fmt_ver == 2:
        _append_u64_le(buf, uncomp_size)
    while (len(buf) % 8) != 0:
        buf.append(0)
    for i in range(len(payload)):
        buf.append(payload[i])
    return buf^


def test_mojo_version_label_parsing_and_ordering() raises:
    var v_dev = MojoVersion(1, 3, 0, ".dev0")
    var v_dev2 = MojoVersion(1, 3, 0, ".dev2026112105")
    var v_a = MojoVersion(1, 3, 0, "a1")
    var v_alpha = MojoVersion(1, 3, 0, "alpha2")
    var v_b = MojoVersion(1, 3, 0, "b1")
    var v_rc = MojoVersion(1, 3, 0, "rc1")
    var v_rel = MojoVersion(1, 3, 0, "")
    var v_post = MojoVersion(1, 3, 0, ".post")
    var v_post2 = MojoVersion(1, 3, 0, ".post2")
    var v_bad = MojoVersion(1, 3, 0, "alpha_bad")

    assert_true(v_dev.has_valid_label)
    assert_true(v_alpha.has_valid_label)
    assert_true(v_post.has_valid_label)
    assert_false(v_bad.has_valid_label)
    assert_true(v_bad.abrc == ABRCKind.none)

    assert_true(v_dev < v_dev2)
    assert_true(v_dev2 < v_a)
    assert_true(v_a < v_alpha)
    assert_true(v_alpha < v_b)
    assert_true(v_b < v_rc)
    assert_true(v_rc < v_rel)
    assert_true(v_rel < v_post)
    assert_true(v_post < v_post2)
    assert_equal(v_dev.display(), "1.3.0.dev0")
    assert_true(v_dev.is_non_zero())
    assert_false(MojoVersion.zero().is_non_zero())


def test_mpkg_v1_and_v2_headers_and_alignment() raises:
    var payload: List[UInt8] = [0x4D, 0x4C, 0xEF, 0x52, 0x06]
    var v1_buf = _make_synthetic_mpkg(
        1,
        MojoVersion(1, 3, 0, ".dev0"),
        MojoVersion(26, 8, 0, ".dev0"),
        "abc123",
        0,
        payload,
    )
    var h1 = parse_mpkg_header(ImmSpan(v1_buf), "v1.mojoc")
    assert_equal(h1.format_version, UInt8(1))
    assert_equal(h1.header_size % 8, 0)
    assert_equal(h1.uncompressed_size, UInt64(len(payload)))
    var v1_out = decompress_mpkg_payload(
        h1, ImmSpan(v1_buf)[h1.header_size :], "v1.mojoc"
    )
    assert_equal(len(v1_out), len(payload))
    assert_equal(v1_out[0], UInt8(0x4D))

    var cksum_64 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var v2_dev0 = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ".dev0"),
        MojoVersion(26, 8, 0, ".dev0"),
        cksum_64,
        12345,
        payload,
    )
    var h2_dev0 = parse_mpkg_header(ImmSpan(v2_dev0), "max.mojoc")
    assert_equal(h2_dev0.header_size, 104)
    assert_equal(h2_dev0.uncompressed_size, UInt64(12345))

    var v2_nightly = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ".dev2026112105"),
        MojoVersion(26, 8, 0, ".dev2026112105"),
        cksum_64,
        9000000,
        payload,
    )
    var h2_nightly = parse_mpkg_header(ImmSpan(v2_nightly), "std.mojoc")
    assert_equal(h2_nightly.header_size, 120)

    var v2_release = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        cksum_64,
        9000000,
        payload,
    )
    var h2_release = parse_mpkg_header(ImmSpan(v2_release), "pkg.mojoc")
    assert_equal(h2_release.header_size, 96)


def test_mpkg_header_error_strings_and_2gib_cap() raises:
    var bad_magic: List[UInt8] = [0x4D, 0x4B, 0x50, 0x47, 2, 0, 0, 0]
    with assert_raises(contains="invalid magic bytes"):
        _ = parse_mpkg_header(ImmSpan(bad_magic), "bad.mojoc")

    var short_hdr: List[UInt8] = [0x4D, 0x50, 0x4B, 0x47, 2, 0]
    with assert_raises(contains="invalid header size"):
        _ = parse_mpkg_header(ImmSpan(short_hdr), "short.mojoc")

    var bad_fmt: List[UInt8] = [
        0x4D,
        0x50,
        0x4B,
        0x47,
        3,
        0,
        0,
        0,
        1,
        3,
        0,
        0,
        0,
        26,
        8,
        0,
        0,
        0,
        0x61,
        0,
    ]
    with assert_raises(contains="invalid header size"):
        _ = parse_mpkg_header(ImmSpan(bad_fmt), "v3.mojoc")

    var no_nul_ver: List[UInt8] = [
        0x4D,
        0x50,
        0x4B,
        0x47,
        2,
        0,
        0,
        0,
        1,
        3,
        0,
        0,
        0x61,
    ]
    with assert_raises(contains="invalid version encoding"):
        _ = parse_mpkg_header(ImmSpan(no_nul_ver), "nover.mojoc")

    var huge = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "abc",
        (UInt64(1) << 31) + 1,
        List[UInt8](),
    )
    var huge_hdr = parse_mpkg_header(ImmSpan(huge), "huge.mojoc")
    with assert_raises(contains="exceeds 2 GiB limit"):
        _ = decompress_mpkg_payload(
            huge_hdr, ImmSpan(huge)[huge_hdr.header_size :], "huge.mojoc"
        )


def test_compatibility_gate_and_bypass() raises:
    var cksum = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var hdr_dev0 = MPKGHeader(
        2,
        MojoVersion(1, 3, 0, ".dev0"),
        MojoVersion(26, 8, 0, ".dev0"),
        cksum,
        100,
        104,
    )
    var cur_ver = MojoVersion(1, 3, 0, ".dev2026112105")
    # Matching checksum short-circuits across .dev0 vs .dev2026112105
    validate_mpkg_compatibility(hdr_dev0, "max.mojoc", cur_ver, cksum, False)

    var hdr_old = MPKGHeader(
        2,
        MojoVersion(1, 3, 0, ".dev2026111905"),
        MojoVersion(26, 8, 0, ".dev2026111905"),
        "b94ef23773b89db24757f91766052b9e500c176788573fe8fd4e0a4fc640e7a5",
        100,
        120,
    )
    with assert_raises(contains="is older than compiler version"):
        validate_mpkg_compatibility(
            hdr_old, "strata.mojoc", cur_ver, cksum, False
        )

    # Explicit bypass flag succeeds
    validate_mpkg_compatibility(hdr_old, "strata.mojoc", cur_ver, cksum, True)

    # Env var bypass succeeds
    _ = setenv("MOJO_NO_VALIDATE_MOJOPKG", "1", True)
    validate_mpkg_compatibility(hdr_old, "strata.mojoc", cur_ver, cksum, False)
    _ = unsetenv("MOJO_NO_VALIDATE_MOJOPKG")


def test_active_env_std_mojoc_header_and_load() raises:
    var path_opt = find_default_std_mojoc_path()
    assert_true(path_opt is not None)
    var hdr_opt = detect_active_std_mojoc_header()
    assert_true(hdr_opt is not None)
    var hdr = hdr_opt.value().copy()
    assert_equal(hdr.format_version, UInt8(2))
    assert_true(hdr.header_size >= 96 and hdr.header_size % 8 == 0)
    assert_true(hdr.mlir_checksum.byte_length() == 64)

    var loaded = load_mpkg_mlir_buffer(
        path_opt.value(), hdr.mojo_version, hdr.mlir_checksum, False
    )
    assert_equal(UInt64(len(loaded[1])), hdr.uncompressed_size)
    assert_equal(loaded[1][0], UInt8(ord("M")))
    assert_equal(loaded[1][1], UInt8(ord("L")))
    assert_equal(loaded[1][2], UInt8(0xEF))
    assert_equal(loaded[1][3], UInt8(ord("R")))


def test_zstd_corrupt_payload_raises_clean_error_no_sigsegv() raises:
    var corrupt_payload: List[UInt8] = [
        0x28,
        0xB5,
        0x2F,
        0xFD,
        0xFF,
        0xFF,
        0xFF,
        0xFF,
    ]
    var v2_corrupt = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "abc",
        16,
        corrupt_payload,
    )
    var hdr = parse_mpkg_header(ImmSpan(v2_corrupt), "corrupt.mojoc")
    with assert_raises(contains="failed to decompress Mojo precompiled file"):
        _ = decompress_mpkg_payload(
            hdr, ImmSpan(v2_corrupt)[hdr.header_size :], "corrupt.mojoc"
        )

    # Valid zstd frame header with declared content size (16) + corrupted compressed block
    # exercises ZSTD_decompress -> ZSTD_isError -> ZSTD_getErrorName (no SIGSEGV).
    var valid_hdr_corrupt_block: List[UInt8] = [
        0x28,
        0xB5,
        0x2F,
        0xFD,
        0x20,
        0x10,
        0x25,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0xFF,
    ]
    var v2_corrupt_block = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "abc",
        16,
        valid_hdr_corrupt_block,
    )
    var hdr_block = parse_mpkg_header(
        ImmSpan(v2_corrupt_block), "corrupt_block.mojoc"
    )
    var caught_block_err = False
    try:
        _ = decompress_mpkg_payload(
            hdr_block,
            ImmSpan(v2_corrupt_block)[hdr_block.header_size :],
            "corrupt_block.mojoc",
        )
    except err:
        var msg = String(err)
        assert_true("failed to decompress Mojo precompiled file" in msg)
        assert_false("zstd error code" in msg)
        caught_block_err = True
    assert_true(caught_block_err)

    # Mutate compressed payload of an in-memory copy of active std.mojoc mid-stream
    var std_path = find_default_std_mojoc_path().value()
    var raw_std: List[UInt8]
    with open(std_path, "r") as f:
        raw_std = f.read_bytes()
    var std_hdr = parse_mpkg_header(ImmSpan(raw_std), std_path)
    var mid = std_hdr.header_size + (len(raw_std) - std_hdr.header_size) // 2
    for i in range(32):
        raw_std[std_hdr.header_size + 16 + i] ^= 0xFF
        raw_std[mid + i] ^= 0xFF
    var caught_std_err = False
    try:
        _ = decompress_mpkg_payload(
            std_hdr,
            ImmSpan(raw_std)[std_hdr.header_size :],
            "corrupt_std.mojoc",
        )
    except err:
        var msg = String(err)
        assert_true("failed to decompress Mojo precompiled file" in msg)
        assert_false("zstd error code" in msg)
        caught_std_err = True
    assert_true(caught_std_err)


def test_zero_uncompressed_size_corrupt_streaming_raises() raises:
    var garbage_payload: List[UInt8] = [0xDE, 0xAD, 0xBE, 0xEF]
    var v2_bad_zero = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "abc",
        0,
        garbage_payload,
    )
    var hdr_bad = parse_mpkg_header(ImmSpan(v2_bad_zero), "zero_bad.mojoc")
    with assert_raises(contains="failed to decompress Mojo precompiled file"):
        _ = decompress_mpkg_payload(
            hdr_bad,
            ImmSpan(v2_bad_zero)[hdr_bad.header_size :],
            "zero_bad.mojoc",
        )

    # Corrupt streaming zstd frame (uncompressed_size=0, ZSTD_CONTENTSIZE_UNKNOWN)
    # exercises ZSTD_decompress -> ZSTD_isError -> ZSTD_getErrorName cleanly.
    var corrupt_streaming: List[UInt8] = [
        0x28,
        0xB5,
        0x2F,
        0xFD,
        0x00,
        0x58,
        0xFF,
        0xFF,
        0xFF,
        0xFF,
    ]
    var v2_bad_stream = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "abc",
        0,
        corrupt_streaming,
    )
    var hdr_stream = parse_mpkg_header(
        ImmSpan(v2_bad_stream), "zero_stream_bad.mojoc"
    )
    var caught_stream_err = False
    try:
        _ = decompress_mpkg_payload(
            hdr_stream,
            ImmSpan(v2_bad_stream)[hdr_stream.header_size :],
            "zero_stream_bad.mojoc",
        )
    except err:
        var msg = String(err)
        assert_true("failed to decompress Mojo precompiled file" in msg)
        assert_false("zstd error code" in msg)
        caught_stream_err = True
    assert_true(caught_stream_err)

    # Valid empty zstd frame (uncompressed size 0) still succeeds cleanly
    var valid_empty_zstd: List[UInt8] = [
        0x28,
        0xB5,
        0x2F,
        0xFD,
        0x20,
        0x00,
        0x01,
        0x00,
        0x00,
    ]
    var v2_ok_zero = _make_synthetic_mpkg(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "abc",
        0,
        valid_empty_zstd,
    )
    var hdr_ok = parse_mpkg_header(ImmSpan(v2_ok_zero), "zero_ok.mojoc")
    var empty_out = decompress_mpkg_payload(
        hdr_ok, ImmSpan(v2_ok_zero)[hdr_ok.header_size :], "zero_ok.mojoc"
    )
    assert_equal(len(empty_out), 0)


def test_8byte_header_with_invalid_fmt_ver_reports_invalid_header_size() raises:
    var buf_8b: List[UInt8] = [0x4D, 0x50, 0x4B, 0x47, 9, 0x2E, 0x2E, 0x2E]
    with assert_raises(contains="invalid header size"):
        _ = parse_mpkg_header(ImmSpan(buf_8b), "bad_fmt8b.mojoc")


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_mojoc_mpkg", filter)
    runner.run(
        "test_mojo_version_label_parsing_and_ordering",
        test_mojo_version_label_parsing_and_ordering,
    )
    runner.run(
        "test_mpkg_v1_and_v2_headers_and_alignment",
        test_mpkg_v1_and_v2_headers_and_alignment,
    )
    runner.run(
        "test_mpkg_header_error_strings_and_2gib_cap",
        test_mpkg_header_error_strings_and_2gib_cap,
    )
    runner.run(
        "test_compatibility_gate_and_bypass", test_compatibility_gate_and_bypass
    )
    runner.run(
        "test_active_env_std_mojoc_header_and_load",
        test_active_env_std_mojoc_header_and_load,
    )
    runner.run(
        "test_zstd_corrupt_payload_raises_clean_error_no_sigsegv",
        test_zstd_corrupt_payload_raises_clean_error_no_sigsegv,
    )
    runner.run(
        "test_zero_uncompressed_size_corrupt_streaming_raises",
        test_zero_uncompressed_size_corrupt_streaming_raises,
    )
    runner.run(
        "test_8byte_header_with_invalid_fmt_ver_reports_invalid_header_size",
        test_8byte_header_with_invalid_fmt_ver_reports_invalid_header_size,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
