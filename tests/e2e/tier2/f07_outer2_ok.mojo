@fieldwise_init
struct PairBox[A: Copyable & Deinitable, B: Copyable & Deinitable](
    Copyable, Movable
):
    var a: Self.A
    var b: Self.B


@fieldwise_init
struct BoxWrap[T: Copyable & Deinitable](Copyable, Movable):
    var inner: Self.T


struct Outer2[T: Copyable & Deinitable]:
    comptime M[U: Copyable & Deinitable = String] = BoxWrap[PairBox[Self.T, U]]


def main():
    var b: Outer2[Int].M = BoxWrap(PairBox[Int, String](1, "ok"))
    _ = b.inner.a
