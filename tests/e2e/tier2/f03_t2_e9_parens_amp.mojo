trait TrA:
    def a(self) -> Int:
        ...


trait TrB:
    def b(self) -> Int:
        ...


trait TrC:
    def c(self) -> Int:
        ...


comptime Joint = (TrA & TrB) & TrC


struct Impl(Joint):
    def __init__(out self):
        pass

    def a(self) -> Int:
        return 1

    def b(self) -> Int:
        return 2

    def c(self) -> Int:
        return 3


def use_joint[T: Joint](item: T) -> Int:
    var mask = 0xFF & 0x0F
    return item.a() + item.b() + item.c() + mask


def main():
    _ = use_joint(Impl())
