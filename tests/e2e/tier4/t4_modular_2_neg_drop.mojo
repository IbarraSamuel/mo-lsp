struct Lin(not Deinitable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


def main():
    var t = Tuple[Lin](Lin(1))
    _ = len(t)
