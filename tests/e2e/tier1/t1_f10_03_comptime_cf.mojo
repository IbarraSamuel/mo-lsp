def check_cf[N: Int]() -> Int:
    comptime __guard N > 0 else:
        return 0
    comptime assert N > 0, "N must be positive"
    var acc = 0
    comptime if N > 2:
        comptime for i in range(3):
            acc += i
    else:
        acc = 1
    return acc


def main():
    _ = check_cf[4]()
