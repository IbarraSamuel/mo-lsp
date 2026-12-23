from std.builtin.value import materialize


struct OnlyMove(Deinitable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


comptime VAL = OnlyMove(7)


def main():
    var x = materialize[VAL]()
    _ = x.v
