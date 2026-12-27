"""Fast deterministic content hashing (`fnv1a_64`, `hash128`, `mix64`)."""


comptime FNV1A_64_OFFSET_BASIS: UInt64 = 14695981039346656037
comptime FNV1A_64_PRIME: UInt64 = 1099511628211

comptime _HASH128_SEED0: UInt64 = 0x9E37_79B9_7F4A_7C15
comptime _HASH128_SEED1: UInt64 = 0xBF58_476D_1CE4_E5B9
comptime _HASH128_PRIME0: UInt64 = 0x94D0_49BB_1331_11EB
comptime _HASH128_PRIME1: UInt64 = 0xD6E8_FEB8_6659_FD93


@always_inline
def mix64(x: UInt64) -> UInt64:
    """SplitMix64 finalizer providing full 64-bit avalanche."""
    var z = x
    z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58_476D_1CE4_E5B9)
    z = (z ^ (z >> UInt64(27))) * UInt64(0x94D0_49BB_1331_11EB)
    return z ^ (z >> UInt64(31))


@always_inline
def fnv1a_64_extend(h: UInt64, bytes: Span[UInt8, _]) -> UInt64:
    """Extend an existing FNV-1a 64-bit hash with additional raw bytes."""
    var acc = h
    var n = len(bytes)
    for i in range(n):
        acc ^= UInt64(bytes[i])
        acc *= FNV1A_64_PRIME
    return acc


@always_inline
def fnv1a_64_u32(h: UInt64, value: UInt32) -> UInt64:
    """Fold a little-endian `UInt32` into an FNV-1a 64-bit hash."""
    var acc = h
    acc ^= UInt64(value & UInt32(0xFF))
    acc *= FNV1A_64_PRIME
    acc ^= UInt64((value >> UInt32(8)) & UInt32(0xFF))
    acc *= FNV1A_64_PRIME
    acc ^= UInt64((value >> UInt32(16)) & UInt32(0xFF))
    acc *= FNV1A_64_PRIME
    acc ^= UInt64((value >> UInt32(24)) & UInt32(0xFF))
    acc *= FNV1A_64_PRIME
    return acc


@always_inline
def fnv1a_64_u64(h: UInt64, value: UInt64) -> UInt64:
    """Fold a little-endian `UInt64` into an FNV-1a 64-bit hash."""
    var acc = fnv1a_64_u32(h, UInt32(value & UInt64(0xFFFF_FFFF)))
    return fnv1a_64_u32(acc, UInt32(value >> UInt64(32)))


def fnv1a_64(bytes: Span[UInt8, _]) -> UInt64:
    """Compute the deterministic FNV-1a 64-bit hash of `bytes`."""
    return fnv1a_64_extend(FNV1A_64_OFFSET_BASIS, bytes)


def fnv1a_64_str(text: StringSpan[_]) -> UInt64:
    """Compute the deterministic FNV-1a 64-bit hash of a UTF-8 string span."""
    return fnv1a_64(text.as_bytes())


@always_inline
def _read_le_u64(bytes: Span[UInt8, _], offset: Int) -> UInt64:
    return (
        UInt64(bytes[offset])
        | (UInt64(bytes[offset + 1]) << UInt64(8))
        | (UInt64(bytes[offset + 2]) << UInt64(16))
        | (UInt64(bytes[offset + 3]) << UInt64(24))
        | (UInt64(bytes[offset + 4]) << UInt64(32))
        | (UInt64(bytes[offset + 5]) << UInt64(40))
        | (UInt64(bytes[offset + 6]) << UInt64(48))
        | (UInt64(bytes[offset + 7]) << UInt64(56))
    )


def hash128(bytes: Span[UInt8, _]) -> Tuple[UInt64, UInt64]:
    """Compute a fast deterministic 128-bit content hash `(lo, hi)`.

    Uses two independent 64-bit striped lanes with cross-lane mixing and a
    SplitMix64 finalizer so any single-bit or length change avalanches across
    both halves.
    """
    var n = len(bytes)
    var h0 = _HASH128_SEED0 ^ (UInt64(n) * _HASH128_PRIME0)
    var h1 = _HASH128_SEED1 ^ (UInt64(n) * _HASH128_PRIME1)

    var i = 0
    while i + 16 <= n:
        var w0 = _read_le_u64(bytes, i)
        var w1 = _read_le_u64(bytes, i + 8)
        h0 = (h0 ^ w0) * _HASH128_PRIME0
        h0 = (h0 << UInt64(27)) | (h0 >> UInt64(37))
        h0 += h1
        h1 = (h1 ^ w1) * _HASH128_PRIME1
        h1 = (h1 << UInt64(31)) | (h1 >> UInt64(33))
        h1 += h0
        i += 16

    if i + 8 <= n:
        var w = _read_le_u64(bytes, i)
        h0 = (h0 ^ w) * _HASH128_PRIME0
        h1 = (h1 ^ ((w << UInt64(13)) | (w >> UInt64(51)))) * _HASH128_PRIME1
        i += 8

    var tail0: UInt64 = 0
    var tail1: UInt64 = 0
    var shift: UInt64 = 0
    while i < n:
        var b = UInt64(bytes[i])
        tail0 |= b << shift
        tail1 = (tail1 ^ b) * FNV1A_64_PRIME
        shift += UInt64(8)
        i += 1

    h0 ^= tail0
    h1 ^= tail1
    h0 = mix64(h0 ^ (h1 * UInt64(0x9E37_79B9_7F4A_7C15)))
    h1 = mix64(h1 ^ (h0 * UInt64(0xBF58_476D_1CE4_E5B9)) ^ UInt64(n))
    return (h0, h1)


def hash128_str(text: StringSpan[_]) -> Tuple[UInt64, UInt64]:
    """Compute the deterministic 128-bit content hash of a UTF-8 string span."""
    return hash128(text.as_bytes())
