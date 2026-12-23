trait HasElem:
    comptime Elem: AnyType


@fieldwise_init
struct Mini[X: AnyType](Copyable, Deinitable):
    var dummy: Int


struct NestedBox10[
    Elem: AnyType,
    A: AnyType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    F: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
](HasElem, Movable):
    var inner: Mini[Self.Elem]

    def __init__(out self):
        self.inner = Mini[Self.Elem](1)


def read_elem[T: HasElem](v: T) -> Int:
    return 1


def probe_nested_rev[
    X: AnyType, Y: AnyType
]() -> Int where X == String and Y == Float64:
    var nb = NestedBox10[Int, X, Y, X, Y, X, Y, Int, Int, Int]()
    return read_elem(nb) + nb.inner.dummy


def main():
    _ = probe_nested_rev[String, Float64]()
