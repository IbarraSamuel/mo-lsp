def bad[x: SIMD[DType.float32, N], N: Int]() -> Int:
    return N


def main():
    _ = bad[SIMD[DType.float32, 4](1.0), 4]()
