struct PairVal(Copyable):
    var a: Int
    var b: Int

    def __init__(out self, a: Int, b: Int):
        self.a = a
        self.b = b

    def sum(self) -> Int:
        return self.a + self.b
