from std.memory import Pointer, forget_deinit


struct LinVal(not Deinitable else "must consume", Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x

    def consume(deinit self) -> Int:
        return self.x


union TryUnion(not Deinitable else "must consume", Movable):
    case Empty()
    case Val(LinVal)

    def take_or_zero(deinit self) -> Int:
        if case .Empty() = self:
            forget_deinit(self^)
            return 0
        var v = Pointer(
            to=self._unsafe_get_enum_payload[1]()[0]
        ).unsafe_take_pointee()
        forget_deinit(self^)
        return v^.consume()


def maybe_raise(fail: Bool) raises:
    if fail:
        raise Error("err")


def main():
    var u = TryUnion.Val(LinVal(7))
    try:
        maybe_raise(False)
        _ = u^.take_or_zero()
    except _:
        _ = u^.take_or_zero()
    finally:
        pass
