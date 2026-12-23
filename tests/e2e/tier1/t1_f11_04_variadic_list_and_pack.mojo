def sum_ints(*xs: Int) -> Int:
    var total = 0
    for i in range(len(xs)):
        total += xs[i]
    return total


def count_pack[*Ts: Copyable](*args: *Ts) -> Int:
    var c = 0
    comptime for i in range(Ts.length):
        _ = args[i]
        c += 1
    return c


def main():
    _ = sum_ints(1, 2, 3) + count_pack(1, "hi", True)
