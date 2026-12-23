comptime A, B = (10, 20)


def f(rt: Int) -> Int:
    comptime C, D = (1, 2)
    comptime T = type_of(rt)
    var sum_ct: T = comptime (A + B + C + D)
    return rt + sum_ct


def main():
    _ = f(5)
