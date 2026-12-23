@fieldwise_init
struct Outer[A: Copyable & Deinitable](Copyable, Movable):
    var a: Self.A

    def combine[
        B: Copyable & Deinitable
    ](self, b: B, flag: Bool) -> Tuple[Self.A, B]:
        var shadow = 10
        if flag:
            var shadow = 20
            _ = shadow
        _ = shadow
        return (self.a.copy(), b.copy())


def main():
    var o = Outer(42)
    var res = o.combine("hi", True)
    _ = res[0]
