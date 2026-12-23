def count_types[*Ts: Movable]() -> Int:
    comptime assert Ts.all_conforms_to[Movable]()
    return Ts.length


def main():
    comptime Ts = TypeList.of[Trait=AnyType, Int, String]()
    comptime Ps = ParameterList.of[type=Int, 10, 20, 30]()
    comptime assert Ts.length == 2
    comptime assert Ps.length == 3
    comptime assert Ps[1] == 20
    _ = count_types[Int, String]()
