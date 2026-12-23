from std.memory import Pointer


def erase_origin[
    o: MutOrigin
](p: Pointer[Int, MutAnyOrigin], ref[o] anchor: Int) -> ref[o] Int:
    _ = anchor
    return p[]


def main():
    var x: Int = 5
    var p = Pointer[Int, MutAnyOrigin](to=x)
    ref r = erase_origin(p, x)
    _ = r
