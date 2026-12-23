from std.reflection import reflect


def main():
    comptime bn = reflect[__mlir_type.index].base_name()
    comptime assert bn != "<unknown>"
