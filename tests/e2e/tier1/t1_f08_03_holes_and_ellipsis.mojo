struct Pair[A: Copyable & Deinitable, B: Copyable & Deinitable](
    Copyable, Deinitable
):
    var a: Self.A
    var b: Self.B

    def __init__(out self, var a: Self.A, var b: Self.B):
        self.a = a^
        self.b = b^


comptime WithInt = Pair[Int, _]
comptime WithEllipsis = Pair[Int, ...]


def accept_any_second(p: Pair[Int, _]) -> Int:
    return p.a


def main():
    var p1 = WithInt(1, "hi")
    var p2 = WithEllipsis(2, 3.0)
    _ = accept_any_second(p1) + accept_any_second(p2)
