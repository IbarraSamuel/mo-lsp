def check_sop[a: Int, b: Int]() -> Int:
    comptime assert (a + b) * 2 == 2 * b + 2 * a
    return (a + b) * 2


def main():
    _ = check_sop[3, 5]()
