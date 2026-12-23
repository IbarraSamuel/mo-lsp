struct LinearBox(not Deinitable else "must consume"):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def consume(deinit self) -> Int:
        return self.v


def guard_fn[
    n: Int
](opt: Optional[Int]) -> Int where n > 0 else "n must be positive":
    comptime __guard n == 4 else:
        return 0
    return opt.or_else(n)


def conv_kw(imm x: Int, mut y: Int, out z: Int):
    z = x + y
    y += 1


def take_ref[o: ImmOrigin](ref[o] x: Int) -> ref[o] Int:
    return x


__async def async_id(x: Int) -> Int:
    return x


def call_thin[f: def(Int) thin -> Int](x: Int) -> Int:
    return f(x)


def main():
    var b = LinearBox(3)
    var total = b^.consume()
    var y = 2
    var z = conv_kw(total, y)
    var val = guard_fn[4](Optional(z))

    def inc(a: Int) -> Int:
        return a + 1

    var c_res = call_thin[inc](val)

    def closure(k: Int) {imm c_res} -> Int:
        return k + c_res

    _ = closure(1)
    _ = take_ref[origin_of(y)](y)
