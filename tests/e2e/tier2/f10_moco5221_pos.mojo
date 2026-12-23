def f[N: Int]() -> Int:
    comptime assert N > 0, "N must be positive"
    comptime X = 10 // N
    return X


def main():
    var res = f[2]()
    comptime assert f[2]() == 5
    _ = res
