trait TrA:
    def a(self) -> Int:
        ...


trait TrB:
    def b(self) -> Int:
        ...


comptime Both = TrA & TrB


struct AB(Both, Copyable, Deinitable):
    def __init__(out self):
        pass

    def a(self) -> Int:
        return 1

    def b(self) -> Int:
        return 2


def use_both[T: Both](x: T) -> Int:
    return x.a() + x.b()


def read_some(x: Some[TrA]) -> Int:
    return x.a()


def main():
    var ab = AB()
    _ = use_both(ab) + read_some(ab)
