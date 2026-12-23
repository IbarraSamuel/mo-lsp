struct PairInt(Movable):
    var x: Int
    var y: Int

    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


def mut_pack[*Ts: Movable](mut *args: *Ts):
    _ = args


def with_reader[F: def() -> Int](mut slot: Int, reader: F) -> Int:
    slot += 1
    return slot + reader()


def main():
    var a = PairInt(10, 20)
    var b = 5
    mut_pack(a.x, a.y)

    def reader() {imm b} -> Int:
        return b

    _ = with_reader(a.y, reader)
