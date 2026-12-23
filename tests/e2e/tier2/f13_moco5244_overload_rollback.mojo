enum C1:
    case only_c1


enum C2:
    case only_c2


def f(c: C1):
    _ = c


def f(c: C2, x: Int):
    _ = c
    _ = x


def main():
    f(.only_c1)
