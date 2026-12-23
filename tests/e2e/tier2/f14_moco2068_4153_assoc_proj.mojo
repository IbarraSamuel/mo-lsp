trait HasElem:
    comptime Elem: AnyType


@fieldwise_init
struct Box[Elem: AnyType](Copyable, Deinitable, HasElem):
    pass


trait BoxLike:
    pass


@fieldwise_init
struct MyBox[N: Int](BoxLike, Copyable, Deinitable):
    var v: Int


def get_n[T: BoxLike, k: Int](x: T) -> Int where T == MyBox[k]:
    return T.N + x.N


def need_has_elem[T: HasElem]():
    pass


def main():
    need_has_elem[Box[Int]]()
    _ = get_n[MyBox[4], 4](MyBox[4](1))
