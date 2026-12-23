from std.collections import Dict


trait Weighable:
    def weight(self) -> Int:
        ...


struct Entry(Copyable, Movable, Weighable):
    var w: Int

    def __init__(out self, w: Int):
        self.w = w

    def weight(self) -> Int:
        return self.w


def score[T: Weighable](x: T) -> Int where conforms_to(T, Copyable):
    return x.weight() + 10


def score(x: Int) -> Int:
    return x + 1


def main() raises:
    var d = Dict[Float64, Int]()
    d[1.5] = 42
    var e = Entry(5)
    _ = score(e) + score(3) + d[1.5]
