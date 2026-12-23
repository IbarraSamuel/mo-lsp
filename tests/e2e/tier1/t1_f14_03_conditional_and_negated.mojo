struct NoCopy(not Copyable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


struct Wrap[T: Movable & Deinitable](
    Copyable where conforms_to(T, Copyable), Deinitable, Movable
):
    var val: Self.T

    def __init__(out self, var val: Self.T):
        self.val = val^


def copy_it[T: Copyable](x: T) -> T:
    return x.copy()


def main():
    var w1 = Wrap(42)
    var w2 = copy_it(w1)
    var nc = Wrap(NoCopy(7))
    _ = w2.val + nc.val.v
