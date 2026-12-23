struct Src(Copyable, Deinitable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


struct Dst(Copyable, Deinitable):
    var v: Int

    @implicit
    def __init__(out self, s: Src):
        self.v = s.v


def pick(x: Src) -> Int:
    return 1


def pick(x: Dst) -> Int:
    return 2


def var_vs_exact(x: Int) -> Int:
    return 10


def var_vs_exact(*xs: Int) -> Int:
    return 20


def main():
    _ = pick(Src(1)) + var_vs_exact(5)
