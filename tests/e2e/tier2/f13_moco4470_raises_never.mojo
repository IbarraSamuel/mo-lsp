def no_raise() raises Never -> None:
    pass


def plain_fn() -> None:
    pass


def take_non_raising(f: def() thin -> None):
    f()


def take_raising(f: def() thin raises Error -> None) raises:
    f()


def main() raises:
    take_non_raising(no_raise)
    take_raising(plain_fn)
