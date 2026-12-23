from std.builtin.variadics import TypeList


comptime IsInt[T: AnyType]: Bool = T == Int
comptime KeepEvenIdx[Elt: AnyType, idx: Int]: Bool = idx % 2 == 0


def main():
    comptime Empty = TypeList.of[Trait=AnyType]()
    comptime assert Empty.all[IsInt]() == True
    comptime assert Empty.any[IsInt]() == False
    comptime Ts = TypeList.of[Trait=AnyType, Int, String, Float64]()
    comptime assert Ts.slice[1, 2]().length == 1
    comptime assert Ts.slice[1, 2]().__getitem_param__[0] == String
    comptime assert Ts.filter_idx[KeepEvenIdx]().length == 2
    comptime assert Ts.reverse.__getitem_param__[0] == Float64
