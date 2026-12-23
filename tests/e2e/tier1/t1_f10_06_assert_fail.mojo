def f():
    comptime assert 1 == 2, "bad constant"


def main():
    f()
