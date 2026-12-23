trait ParentTag:
    def tag_id(self) -> Int:
        ...


trait ChildTag(ParentTag):
    pass


struct Big10[
    A: AnyType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    F: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    J: AnyType,
](ChildTag where J == Int, Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x

    def tag_id(self) -> Int:
        return self.x


def accept_parent[T: ParentTag](v: T) -> Int:
    return v.tag_id()


def probe_rev[
    X: AnyType, Y: AnyType
]() -> Int where X == String and Y == Float64:
    var b = Big10[X, Y, X, Y, X, Y, X, Y, Int, Int](77)
    return accept_parent(b)


def main():
    _ = probe_rev[String, Float64]()
