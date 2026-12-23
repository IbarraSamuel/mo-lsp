struct Pair[A: AnyType, B: AnyType]:
    comptime Second = Self.B


def main():
    comptime X = Pair[Int].Second
