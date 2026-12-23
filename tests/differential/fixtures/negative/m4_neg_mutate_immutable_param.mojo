"""M4 negative fixture: mutating an immutable (imm) parameter."""


def bad_mut(x: Int):
    x = 2


def main():
    bad_mut(1)
