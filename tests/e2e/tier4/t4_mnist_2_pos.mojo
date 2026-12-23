from std.bit import next_power_of_two
from std.sys import get_defined_bool, has_accelerator
from std.sys.info import CompilationTarget

from data_traits import HasData, HasLabel, Loadable

comptime USE_GPU = has_accelerator() and get_defined_bool[
    "USE_GPU", not CompilationTarget.is_macos()
]()


struct Sample(HasData, HasLabel):
    comptime dtype = DType.float32
    comptime size = 4

    def __init__(out self):
        pass

    def get_data(self) -> SIMD[Self.dtype, next_power_of_two(Self.size)]:
        return SIMD[Self.dtype, next_power_of_two(Self.size)](1.0)

    def get_label(self) -> Int:
        return 7


def use_loadable[T: Loadable](x: T) -> Int:
    return x.get_label()


def main():
    var s = Sample()
    _ = use_loadable(s)
    comptime if USE_GPU:
        _ = 1
    else:
        _ = 0
