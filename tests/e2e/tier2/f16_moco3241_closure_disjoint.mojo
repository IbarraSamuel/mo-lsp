@fieldwise_init
struct PairS(Movable):
    var x: Int
    var y: Int


def foo[F: def() -> Int](mut y: Int, f: F):
    y += f()


def main():
    var a = PairS(1, 2)
    ref rx = a.x

    def cls() {imm rx} -> Int:
        return rx

    foo(a.y, cls)
