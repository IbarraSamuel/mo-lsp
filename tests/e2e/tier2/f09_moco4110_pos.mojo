def pick[flag: Bool]() -> Int:
    comptime V = 1 if flag else (1 // 0)
    comptime assert V > 0
    return V


def main():
    var x = pick[True]()
    _ = x
