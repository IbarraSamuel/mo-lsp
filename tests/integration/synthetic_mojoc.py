#!/usr/bin/env python3
"""Deterministic runtime builders for synthetic MPKG v2 + MLIR24 `.mojoc` test fixtures.

Python 3.9.6 compatible, bytecode-free, and strictly self-contained. Generated
`.mojoc` artifacts are ALWAYS written inside caller-owned temporary directories
and NEVER committed into the repository.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import fcntl
import hashlib
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

DEFAULT_ENV_CHECKSUM = (
    b"2ef41474f5cd2051bb61ffdfd1c318f8b7b09938b4a1870a28352629b890ce9d"
)
DEFAULT_ENV_MOJO_VERSION: Tuple[int, int, int, bytes] = (1, 3, 0, b"")
DEFAULT_ENV_MAX_VERSION: Tuple[int, int, int, bytes] = (26, 8, 0, b"")


def _parse_version_record(
    data: bytes, offset: int
) -> Optional[Tuple[Tuple[int, int, int, bytes], int]]:
    if offset + 4 >= len(data):
        return None
    major, minor, patch, _ = data[offset : offset + 4]
    nul_pos = data.find(b"\x00", offset + 4)
    if nul_pos == -1:
        return None
    suffix = data[offset + 4 : nul_pos]
    return (major, minor, patch, suffix), nul_pos + 1


def read_mpkg_header_info(
    mojoc_path: Path,
) -> Optional[
    Tuple[Tuple[int, int, int, bytes], Tuple[int, int, int, bytes], bytes]
]:
    """Parse (mojo_version, max_version, 64-byte hex checksum) from an MPKG `.mojoc` file."""
    if not mojoc_path.is_file():
        return None
    try:
        with mojoc_path.open("rb") as fh:
            hdr = fh.read(256)
        if hdr.startswith(b"MPKG") and len(hdr) >= 16:
            v1 = _parse_version_record(hdr, 8)
            if v1 is not None:
                mojo_ver, next_off = v1
                v2 = _parse_version_record(hdr, next_off)
                if v2 is not None:
                    max_ver, chk_off = v2
                    chk_nul = hdr.find(b"\x00", chk_off)
                    if chk_nul != -1 and chk_nul - chk_off == 64:
                        checksum = hdr[chk_off:chk_nul]
                        if re.fullmatch(rb"[0-9a-f]{64}", checksum):
                            return mojo_ver, max_ver, checksum
    except OSError:
        return None
    return None


def read_active_env_mpkg_info(
    repo_root: Path,
) -> Tuple[Tuple[int, int, int, bytes], Tuple[int, int, int, bytes], bytes]:
    """Read active `.pixi/envs/default/lib/mojo/std.mojoc` metadata with safe fallback."""
    std_mojoc = repo_root / ".pixi" / "envs" / "default" / "lib" / "mojo" / "std.mojoc"
    parsed = read_mpkg_header_info(std_mojoc)
    if parsed is not None:
        return parsed
    return DEFAULT_ENV_MOJO_VERSION, DEFAULT_ENV_MAX_VERSION, DEFAULT_ENV_CHECKSUM

# Skewed pre-20261121 strata.mojoc header metadata (120-byte 8-byte-aligned MPKG v2).
SKEWED_STRATA_MOJO_VERSION: Tuple[int, int, int, bytes] = (1, 3, 0, b".dev2026111905")
SKEWED_STRATA_MAX_VERSION: Tuple[int, int, int, bytes] = (1, 3, 0, b".dev2026111905")
SKEWED_STRATA_CHECKSUM = (
    b"b94ef23700000000000000000000000000000000000000000000000000000000"
)

# MLIR 24.0.0git bytecode section IDs and operation encoding mask bits.
SEC_STRING = 0
SEC_DIALECT = 1
SEC_ATTR_TYPE = 2
SEC_ATTR_TYPE_OFFSET = 3
SEC_IR = 4
SEC_PROPERTIES = 8
ALIGN_PAD_BYTE = 0xCB

OP_HAS_INLINE_REGIONS = 0x10
OP_HAS_PROPERTIES = 0x40


def build_mpkg_header(
    magic: bytes = b"MPKG",
    fmt_ver: int = 2,
    mojo_ver: Tuple[int, int, int, bytes] = DEFAULT_ENV_MOJO_VERSION,
    max_ver: Tuple[int, int, int, bytes] = DEFAULT_ENV_MAX_VERSION,
    checksum: bytes = DEFAULT_ENV_CHECKSUM,
    uncompressed_size: int = 64,
    pad_to_8: bool = True,
) -> bytes:
    """Build an MPKG v1/v2 container header matching MojoPrecompiledFile.cpp."""
    hdr = bytearray()
    hdr.extend(magic)
    hdr.extend(bytes([fmt_ver, 0x2E, 0x2E, 0x2E]))
    hdr.extend(bytes([mojo_ver[0], mojo_ver[1], mojo_ver[2], 0]) + mojo_ver[3] + b"\x00")
    hdr.extend(bytes([max_ver[0], max_ver[1], max_ver[2], 0]) + max_ver[3] + b"\x00")
    hdr.extend(checksum + b"\x00")
    hdr.extend(struct.pack("<Q", uncompressed_size))
    if pad_to_8:
        pad = (8 - (len(hdr) % 8)) % 8
        hdr.extend(b"\x00" * pad)
    return bytes(hdr)


def zstd_raw_frame(payload: bytes) -> bytes:
    """Zero-dependency pure-Python RFC 8878 uncompressed raw zstd frame."""
    if len(payload) >= (1 << 17):
        raise ValueError("raw zstd fallback supports payloads < 128 KiB")
    # Magic (4B LE 0xFD2FB528) + FHD (0x00) + Window_Descriptor (0x38 = 128 KiB)
    frame = bytearray(b"\x28\xb5\x2f\xfd\x00\x38")
    # 3-byte LE block header: bit0=Last_Block(1), bits1..2=Block_Type(0=Raw), bits3..23=size
    block_hdr = struct.pack("<I", (len(payload) << 3) | 1)[:3]
    frame.extend(block_hdr)
    frame.extend(payload)
    return bytes(frame)


def compress_zstd_payload(payload: bytes, force_python_fallback: bool = False) -> bytes:
    """Compress payload into a valid zstd frame (CLI `zstd` with RFC 8878 fallback)."""
    if not force_python_fallback:
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            proc = subprocess.run(
                [zstd_bin, "-q", "-c"],
                input=payload,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.startswith(b"\x28\xb5\x2f\xfd"):
                return proc.stdout
    return zstd_raw_frame(payload)


def encode_prefix_varint(val: int) -> bytes:
    """Encode an unsigned integer using MLIR bytecode PrefixVarInt."""
    if val < 0:
        raise ValueError(f"PrefixVarInt requires non-negative value, got {val}")
    if val < 128:
        return bytes([(val << 1) | 1])
    if val < (1 << 14):
        raw = (val << 2) | 2
        return bytes([raw & 0xFF, (raw >> 8) & 0xFF])
    if val < (1 << 21):
        raw = (val << 3) | 4
        return bytes([raw & 0xFF, (raw >> 8) & 0xFF, (raw >> 16) & 0xFF])
    return b"\x00" + struct.pack("<Q", val)


def encode_prefix_varint_with_flag(val: int, flag: bool) -> bytes:
    """Encode a (value, low-bit flag) pair as MLIR bytecode PrefixVarInt."""
    return encode_prefix_varint((val << 1) | (1 if flag else 0))


def _append_mlir_section(
    stream: bytearray, sec_id: int, payload: bytes, align: int = 0
) -> None:
    if align > 0:
        stream.append(sec_id | 0x80)
        stream.extend(encode_prefix_varint(len(payload)))
        stream.extend(encode_prefix_varint(align))
        while (len(stream) % align) != 0:
            stream.append(ALIGN_PAD_BYTE)
    else:
        stream.append(sec_id)
        stream.extend(encode_prefix_varint(len(payload)))
    stream.extend(payload)


def build_skewed_strata_mlir_payload(pkg_name: bytes = b"strata") -> bytes:
    """Build a valid MLIR 24.0.0git payload with skewed `lit.package` ODS schema.

    Container & root IR framing decode cleanly:
      - Header: ML\\xefR, version=6 (PrefixVarInt 0x0d), producer='MLIR24.0.0git'
      - Valid kString, kDialect, kAttrType, kAttrTypeOffset, kProperties, kIR
      - Root block contains 1 isolated `builtin.module` op with exact framing
    Schema decode under bypass catches the dialect/ODS skew cleanly:
      - Nested `lit.package` op carries a 7-field skewed ODS property record
        (modeling pre-20261121 dialect schema drift), so both
        `decode_mojoc_corpus` and `MojocMaterializer.validate_and_mount_package`
        raise an ODS schema mismatch (`mlir-decode-error`) cleanly with zero
        crashes or `import-not-found` cascades.
    """
    stream = bytearray()
    stream.extend(b"ML\xefR")
    stream.extend(encode_prefix_varint(6))
    stream.extend(b"MLIR24.0.0git\x00")

    # Section 0: kString (reverse-ordered NUL-inclusive lengths, then NUL strings)
    strings = (b"builtin", b"module", b"lit", b"package", pkg_name)
    s0 = bytearray()
    s0.extend(encode_prefix_varint(len(strings)))
    for s in reversed(strings):
        s0.extend(encode_prefix_varint(len(s) + 1))
    for s in strings:
        s0.extend(s + b"\x00")
    _append_mlir_section(stream, SEC_STRING, bytes(s0), align=8)

    # Section 1: kDialect (builtin.module + lit.package, both registered)
    s1 = bytearray()
    s1.extend(encode_prefix_varint(2))  # 2 dialects
    s1.extend(encode_prefix_varint_with_flag(0, False))  # "builtin", no version
    s1.extend(encode_prefix_varint_with_flag(2, False))  # "lit", no version
    s1.extend(encode_prefix_varint(2))  # 2 ops total
    s1.extend(encode_prefix_varint(0))  # dialect 0 ("builtin")
    s1.extend(encode_prefix_varint(1))  # 1 op
    s1.extend(encode_prefix_varint_with_flag(1, True))  # "module", registered=True
    s1.extend(encode_prefix_varint(1))  # dialect 1 ("lit")
    s1.extend(encode_prefix_varint(1))  # 1 op
    s1.extend(encode_prefix_varint_with_flag(3, True))  # "package", registered=True
    _append_mlir_section(stream, SEC_DIALECT, bytes(s1))

    # Section 2 (kAttrType) & Section 3 (kAttrTypeOffset)
    # attr 0: builtin UnknownLoc (tag 15)
    # attr 1: builtin StringAttr (tag 2, str_idx=4 -> "strata")
    attr0 = encode_prefix_varint(15)
    attr1 = encode_prefix_varint(2) + encode_prefix_varint(4)
    s2 = attr0 + attr1
    _append_mlir_section(stream, SEC_ATTR_TYPE, s2)

    s3 = bytearray()
    s3.extend(encode_prefix_varint(2))  # 2 attrs
    s3.extend(encode_prefix_varint(0))  # 0 types
    s3.extend(encode_prefix_varint(0))  # dialect 0 ("builtin")
    s3.extend(encode_prefix_varint(2))  # 2 attrs
    s3.extend(encode_prefix_varint_with_flag(len(attr0), True))
    s3.extend(encode_prefix_varint_with_flag(len(attr1), True))
    _append_mlir_section(stream, SEC_ATTR_TYPE_OFFSET, bytes(s3))

    # Section 8: kProperties
    # Prop 0: skewed lit.package ODS property record (6 expected fields + 1 extra
    # trailing skewed field from 1.3.0.dev2026111905 schema -> ODS schema mismatch)
    prop0 = bytearray()
    prop0.extend(encode_prefix_varint_with_flag(0, False))  # dependencies (absent)
    prop0.extend(encode_prefix_varint_with_flag(0, False))  # doc_string (absent)
    prop0.extend(encode_prefix_varint_with_flag(0, False))  # extern_llvm_bitcode_modules (absent)
    prop0.extend(encode_prefix_varint_with_flag(0, False))  # is_namespace (absent)
    prop0.extend(encode_prefix_varint(1))  # sym_name = attr 1 ("strata")
    prop0.extend(encode_prefix_varint_with_flag(0, False))  # sym_visibility (absent)
    prop0.extend(encode_prefix_varint_with_flag(0, False))  # skewed extra legacy ODS field

    s8 = bytearray()
    s8.extend(encode_prefix_varint(1))  # 1 property record
    s8.extend(encode_prefix_varint(len(prop0)))
    s8.extend(prop0)
    _append_mlir_section(stream, SEC_PROPERTIES, bytes(s8))

    # Section 4: kIR
    # Isolated region inside builtin.module containing 1 registered lit.package op
    mod_iso_reg = bytearray()
    mod_iso_reg.extend(encode_prefix_varint(1))  # num_blocks = 1
    mod_iso_reg.extend(encode_prefix_varint(0))  # num_values = 0
    mod_iso_reg.extend(encode_prefix_varint_with_flag(1, False))  # 1 op, has_args=False
    mod_iso_reg.extend(encode_prefix_varint(1))  # op 1 (lit.package)
    mod_iso_reg.append(OP_HAS_PROPERTIES)
    mod_iso_reg.extend(encode_prefix_varint(0))  # loc_attr_idx = 0 (UnknownLoc)
    mod_iso_reg.extend(encode_prefix_varint(0))  # prop_idx = 0 (skewed LitPackageProps)

    # Root block: 1 op (builtin.module) with 1 isolated region
    s4 = bytearray()
    s4.extend(encode_prefix_varint_with_flag(1, False))  # 1 op, has_args=False
    s4.extend(encode_prefix_varint(0))  # op 0 (builtin.module)
    s4.append(OP_HAS_INLINE_REGIONS)
    s4.extend(encode_prefix_varint(0))  # loc_attr_idx = 0 (UnknownLoc)
    s4.extend(encode_prefix_varint_with_flag(1, True))  # 1 region, is_isolated=True
    _append_mlir_section(s4, SEC_IR, bytes(mod_iso_reg))
    _append_mlir_section(stream, SEC_IR, bytes(s4))

    return bytes(stream)


def build_skewed_strata_mojoc_bytes(
    force_python_zstd_fallback: bool = False,
    pkg_name: bytes = b"strata",
) -> bytes:
    """Build a complete 120B-header MPKG v2 + zstd-compressed skewed `.mojoc`."""
    mlir_payload = build_skewed_strata_mlir_payload(pkg_name=pkg_name)
    header = build_mpkg_header(
        magic=b"MPKG",
        fmt_ver=2,
        mojo_ver=SKEWED_STRATA_MOJO_VERSION,
        max_ver=SKEWED_STRATA_MAX_VERSION,
        checksum=SKEWED_STRATA_CHECKSUM,
        uncompressed_size=len(mlir_payload),
        pad_to_8=True,
    )
    if len(header) != 120:
        raise AssertionError(
            f"expected 120-byte 8-byte-aligned MPKG v2 header, got {len(header)}"
        )
    compressed = compress_zstd_payload(
        mlir_payload, force_python_fallback=force_python_zstd_fallback
    )
    return header + compressed


def write_skewed_strata_mojoc(
    dest: Path,
    force_python_zstd_fallback: bool = False,
    pkg_name: bytes = b"strata",
) -> Path:
    """Materialize a runtime skewed `.mojoc` inside a temporary directory."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(
        build_skewed_strata_mojoc_bytes(
            force_python_zstd_fallback=force_python_zstd_fallback,
            pkg_name=pkg_name,
        )
    )
    return dest


def ensure_cached_precompiled_package(
    pkg_name: str,
    src_dir: Path,
    mojo_bin: Union[str, Sequence[str]],
    env: Dict[str, str],
    cache_root: Path = Path("/tmp/mo_check_bin_cache"),
) -> Path:
    """Precompile a read-only sibling package into a content-hashed `/tmp` cache dir.

    Never writes inside `src_dir` or the repository tree. Returns the directory
    containing `<pkg_name>.mojoc` so callers can pass `-I <dir>`.
    """
    if not src_dir.is_dir():
        raise FileNotFoundError(f"missing package source directory: {src_dir}")
    cmd_prefix = [mojo_bin] if isinstance(mojo_bin, str) else list(mojo_bin)
    ver_proc = subprocess.run(
        cmd_prefix + ["--version"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    mojo_ver = ver_proc.stdout.strip() if ver_proc.returncode == 0 else "unknown"
    h = hashlib.sha256()
    h.update(f"pkg={pkg_name}\nmojo={mojo_ver}\n".encode("utf-8"))
    rel_files = []
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".pixi", "__pycache__"))
        rp = Path(root)
        for name in sorted(files):
            if name.endswith((".mojo", ".🔥")):
                p = rp / name
                rel_files.append((p.relative_to(src_dir).as_posix(), p))
    rel_files.sort(key=lambda item: item[0])
    for rel_posix, p in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    key = h.hexdigest()[:16]

    pkg_cache_dir = cache_root / "ext_pkgs" / f"{pkg_name}-{key}"
    mojoc_path = pkg_cache_dir / f"{pkg_name}.mojoc"
    if mojoc_path.is_file() and mojoc_path.stat().st_size > 0:
        return pkg_cache_dir

    pkg_cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / "ext_pkgs" / f".{pkg_name}.lock"
    with lock_path.open("w", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        if mojoc_path.is_file() and mojoc_path.stat().st_size > 0:
            return pkg_cache_dir
        # Output filename MUST be `<pkg_name>.mojoc` so Mojo embeds the exact package name.
        tmp_work = pkg_cache_dir / f".precompile.{os.getpid()}"
        tmp_mojoc = tmp_work / f"{pkg_name}.mojoc"
        try:
            shutil.rmtree(tmp_work, ignore_errors=True)
            tmp_work.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                cmd_prefix + ["precompile", str(src_dir), "-o", str(tmp_mojoc)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not tmp_mojoc.is_file():
                raise RuntimeError(
                    f"mojo precompile failed for {pkg_name} ({src_dir}):\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )
            os.replace(tmp_mojoc, mojoc_path)
        finally:
            shutil.rmtree(tmp_work, ignore_errors=True)
    return pkg_cache_dir
