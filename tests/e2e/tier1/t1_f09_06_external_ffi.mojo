from std.ffi import external_call


def call_c() -> Int32:
    return external_call["my_unknown_c_symbol", Int32]()


comptime X = call_c()


def main():
    comptime assert X == 0
