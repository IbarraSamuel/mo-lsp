"""M4 negative fixture: uncaptured free variable in nested def without capture list."""


def outer(x: Int) -> Int:
    def inner() -> Int:
        return x

    return inner()


def main():
    _ = outer(5)
