from std.builtin.variadics import TypeList


@fieldwise_init
struct Boxed[T: ImplicitlyCopyable & Deinitable](
    Deinitable, ImplicitlyCopyable
):
    var val: Self.T


comptime WrapBox[T: ImplicitlyCopyable & Deinitable] = Boxed[T]


@fieldwise_init
struct C1(Deinitable, ImplicitlyCopyable):
    var tag: Int
    comptime only_c1 = Self(1)
    comptime shared = Self(10)


@fieldwise_init
struct C2(Deinitable, ImplicitlyCopyable):
    var tag: Int
    comptime only_c2 = Self(2)
    comptime shared = Self(20)


def ov_pick(c: C1) -> Int:
    return c.tag


def ov_pick(c: C2, extra: Int) -> Int:
    return c.tag + extra


def map_first[
    *Args: ImplicitlyCopyable & Deinitable
](element: Args[0]) -> Boxed[Args[0]]:
    comptime Mapped = TypeList[Args.values].map[ToTrait=AnyType, WrapBox]
    comptime Idx0 = Mapped()[0]
    return rebind[Boxed[Args[0]]](rebind[Idx0](Boxed[Args[0]](element)))


def main():
    var b = map_first[Int, String](42)
    _ = b.val + ov_pick(.only_c1) + ov_pick(.shared, 5)
