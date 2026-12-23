@fieldwise_init
struct Inner(Movable):
    var x: Int


@fieldwise_init
struct Outer(Movable):
    var a: Inner
    var b: Inner


def g[o: MutOrigin](ref[o._subtree] sub_a: Inner, b: Inner):
    _ = sub_a.x
    _ = b.x


def main():
    var c = Outer(Inner(1), Inner(2))
    g[origin_of(c.a)](c.a, c.b)
