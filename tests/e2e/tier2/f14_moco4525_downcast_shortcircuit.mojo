from std.builtin.rebind import downcast


struct NonMov(not Movable):
    var x: Int


comptime ok[T: AnyType]: Bool = conforms_to(T, Movable) and downcast[
    T, Movable
].__move_ctor_is_trivial


def main():
    comptime RES = ok[NonMov]
    comptime assert RES == False
