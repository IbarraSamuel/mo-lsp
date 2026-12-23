struct Sized[n: Int](Copyable, Deinitable):
    def __init__(out self):
        pass


def calc[
    scale: Int, //, a: Int, /, b: Int = 2
](x: Sized[scale], /, y: Int, *, z: Int = 1) -> Int:
    return scale * (a + b) + y + z


def main():
    var s4 = Sized[4]()
    var s2 = Sized[2]()
    var r1 = calc[10, b=3](s4, 2, z=4)
    var r2 = calc[scale=2, 10, 3](s2, y=2, z=4)
    _ = r1 + r2
