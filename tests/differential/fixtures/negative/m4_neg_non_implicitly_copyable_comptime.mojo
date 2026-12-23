"""M4 negative fixture: materializing non-ImplicitlyCopyable comptime alias."""


struct NonImp(Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


comptime C_VAL = NonImp(7)


def main():
    var runtime_v = C_VAL
    _ = runtime_v.x
