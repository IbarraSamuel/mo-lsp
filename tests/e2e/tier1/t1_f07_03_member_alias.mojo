struct Pair[A: Copyable & Deinitable, B: Copyable & Deinitable](
    Copyable, Deinitable
):
    comptime First = Self.A
    var a: Self.A
    var b: Self.B

    def __init__(out self, var a: Self.A, var b: Self.B):
        self.a = a^
        self.b = b^


def main():
    var x: Pair[Int, String].First = 42
    _ = x
