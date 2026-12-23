from std.utils import Variant


def main():
    var opt: Optional[Variant[Int, String]] = Optional(Variant[Int, String](42))
    var v = SIMD[DType.float32, 4](1.0, 2.0, 3.0, 4.0)
    var xs = [1, 2, 3]
    var sp = Span(xs)
    _ = opt
    _ = v
    _ = len(sp)
