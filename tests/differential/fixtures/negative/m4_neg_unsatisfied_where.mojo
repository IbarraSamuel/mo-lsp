"""M4 negative fixture: unsatisfied compile-time where constraint."""


def needs_even[N: Int]() -> Int where N % 2 == 0:
    return N


def main():
    var x = needs_even[3]()
    _ = x
