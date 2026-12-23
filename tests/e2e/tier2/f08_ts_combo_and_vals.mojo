trait TrA:
    def a(self) -> Int:
        ...


trait TrB:
    def b(self) -> Int:
        ...


comptime Combo = TrA & TrB


struct Item(TrA, TrB):
    def __init__(out self):
        pass

    def a(self) -> Int:
        return 1

    def b(self) -> Int:
        return 2


def sum_vals[*vals: Int]() -> Int:
    var acc = 0
    comptime for i in range(vals.length):
        acc += vals[i]
    return acc


def count_types[*Ts: Combo]() -> Int:
    return Ts.length


def main():
    var x = count_types[Item, Item]() + sum_vals[10, 20, 30]()
    _ = x
