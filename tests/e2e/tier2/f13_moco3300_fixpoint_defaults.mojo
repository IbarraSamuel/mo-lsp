def store2[
    dt: DType,
    w: Int = 1,
    val: SIMD[dt, w] = SIMD[dt, w](0),
]():
    _ = val


def main():
    store2[val=SIMD[DType.float32, 4](1.0)]()
