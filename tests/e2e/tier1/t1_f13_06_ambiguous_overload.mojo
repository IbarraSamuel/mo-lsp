def f(a: Int, b: Float64) -> Int:
    return 1


def f(a: Float64, b: Int) -> Int:
    return 2


def main():
    _ = f(1, 2)
