from std.builtin.variadics import ParameterList, TypeList
from std.collections import Span
from std.utils import Variant


def check_variadics(s: Span[Int, _]) -> Int:
    var vec = SIMD[DType.float32, 4](1.0)
    comptime Ts = TypeList.of[Trait=Copyable, Int, String]()
    comptime Ps = ParameterList.of[type=Int, 1, 2, 3]()
    var v = Variant[Int, String](10)
    if v.isa[Int]():
        return Int(vec[0]) + len(s) + Ts.length + Ps.length
    return 0
