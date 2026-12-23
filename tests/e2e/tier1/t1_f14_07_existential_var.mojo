trait TrA:
    def a(self) -> Int:
        ...


struct S(Copyable, Deinitable, TrA):
    def __init__(out self):
        pass

    def a(self) -> Int:
        return 1


def main():
    var x: Some[TrA] = S()
    _ = x
