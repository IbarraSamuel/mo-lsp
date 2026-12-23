from std.memory import Pointer
from std.sys.defines import get_defined_bool


comptime USE_FAST = get_defined_bool["USE_FAST", False]()


def read_safe[o: ImmOrigin](p: Pointer[Int, o]) -> Int:
    return p[]


def check_branch() -> Int:
    var x = 9
    var p = Pointer(to=x)
    comptime if USE_FAST:
        comptime assert USE_FAST
        return read_safe(p)
    else:
        comptime assert False, "slow path pruned"


def main():
    _ = check_branch()
