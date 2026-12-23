comptime A = 2 + 3 * 4
comptime B = (10 // 3) + (10 % 3)
comptime C = A == 14 and True


def main():
    var v = SIMD[DType.float32, A - 10](1.0)
    _ = v
    _ = B
    _ = C
