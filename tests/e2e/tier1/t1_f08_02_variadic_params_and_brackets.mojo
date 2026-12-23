struct Config[size: Int = 8](Copyable, Deinitable):
    var n: Int

    def __init__(out self):
        self.n = Self.size


def sum_vals[*vals: Int]() -> Int:
    var total = 0
    comptime for i in range(vals.length):
        total += vals[i]
    return total


struct TagBag[*Ts: Movable](Deinitable, Movable):
    var count: Int

    def __init__(out self):
        self.count = Self.Ts.length


def main():
    var c: Config[] = Config[]()
    var b = TagBag[Int, String]()
    _ = c.n + b.count + sum_vals[1, 2, 3]()
