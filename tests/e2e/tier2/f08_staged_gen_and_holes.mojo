def depends_on_a[a: Int]() -> Int:
    return a


@fieldwise_init
struct NestedDeps[a: Int, b: Int = depends_on_a[a]()](Copyable, Movable):
    var v: Int


@fieldwise_init
struct Nested3[a: Int, b: Int, c: Int](Copyable, Movable):
    var v: Int


@fieldwise_init
struct Gen3[a: Int, b: Int, *, c: Int = 30](Copyable, Movable):
    var v: Int


def take_opt_ptr(p: Optional[Pointer[Int, _]]) -> Int:
    if case .Some(ptr) = p:
        return ptr[]
    return 0


def main():
    var x = 7
    var p = Pointer(to=x)
    comptime P1 = NestedDeps[_]
    comptime P1Concrete = P1[3]
    comptime P2 = Nested3[5, _, _]
    comptime P2b = P2[7, _]
    comptime P2c = P2b[9]
    comptime P3 = Gen3[1, ..., c=30]
    comptime P3c = P3[2]
    var a = P1Concrete(1)
    var b = P2c(2)
    var c = P3c(3)
    var r = take_opt_ptr(Optional(p))
    _ = a.v + b.v + c.v + r
