from std.memory import Pointer


struct PairBox:
    var x: Int
    var y: Int

    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


def bump_two(mut a: Int, mut b: Int):
    a += 1
    b += 2


def read_imm[o: ImmOrigin](s: Span[Int, o]) -> Int:
    return len(s)


def main():
    var p = PairBox(1, 2)
    bump_two(p.x, p.y)

    var xs: List[Int] = [10, 20, 30]
    var n = read_imm(Span(xs))

    var v = 5
    var ptr = Pointer(to=v)
    var seen = ptr[]
    v = 9
    _ = (p.x, p.y, n, seen, v)
