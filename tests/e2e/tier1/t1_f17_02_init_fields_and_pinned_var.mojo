struct Pinned(Deinitable, not Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


struct PairInit(Copyable, Deinitable):
    var a: Int
    var b: String

    def __init__(out self):
        self.a = 1
        self.b = String("ok")


def take_pinned(var p: Pinned) -> Int:
    return p.x


def main():
    var pi = PairInit()
    var p = Pinned(9)
    _ = pi.a + take_pinned(p^)
