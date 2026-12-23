from std.sys.defines import get_defined_int, is_defined


comptime HAS_FLAG = is_defined["ENABLE_FLAG"]()
comptime TILE_W = get_defined_int["TILE_W", 4]()


def main():
    comptime assert HAS_FLAG
    comptime assert TILE_W == 8
