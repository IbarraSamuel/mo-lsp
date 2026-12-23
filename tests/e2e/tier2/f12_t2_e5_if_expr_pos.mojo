struct MoveOnly(Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


def pick_ref(c: Bool, mut a: MoveOnly, mut b: MoveOnly) -> Int:
    ref r = a if c else b
    return r.v


def main():
    var x: Optional[Int] = 1 if True else None
    var a = MoveOnly(10)
    var b = MoveOnly(20)
    var v = pick_ref(True, a, b)
    _ = x
    _ = v
