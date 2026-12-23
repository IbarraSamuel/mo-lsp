from std.sys.defines import get_defined_bool, get_defined_int, is_defined

comptime HAS_FLAG = is_defined["FLAG"]()
comptime WIDTH = get_defined_int["WIDTH", 4]()
comptime ENABLE = get_defined_bool["ENABLE", False]()


def main():
    comptime assert HAS_FLAG and WIDTH == 8 and ENABLE
