struct PairStr(Deinitable, Movable):
    var a: String
    var b: String

    def __init__(out self, var a: String, var b: String):
        self.a = a^
        self.b = b^


def main():
    var p = PairStr("x", "y")
    var moved = p.a^
    _ = moved
