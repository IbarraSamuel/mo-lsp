from std.sys import get_defined_int, is_defined


def main():
    comptime assert is_defined["FLAG"]()
    comptime assert get_defined_int["VAL", 0]() == 2
