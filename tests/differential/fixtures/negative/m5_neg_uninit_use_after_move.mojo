struct MoveOnly(Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


def take_owned(var m: MoveOnly) -> Int:
    return m.x


def main():
    var m = MoveOnly(5)
    var a = take_owned(m^)
    var b = m.x
    _ = (a, b)
