from std.memory import Pointer


def take_ptr[o: ImmOrigin](p: Pointer[Int, o]):
    _ = p[]


def pass_ptr[o: ImmOrigin](p: Pointer[Int, origin_of(o)]):
    take_ptr[o](p)


def main():
    var x = 10
    comptime ox = ImmOrigin(origin_of(x))
    pass_ptr[ox](Pointer(to=x))
