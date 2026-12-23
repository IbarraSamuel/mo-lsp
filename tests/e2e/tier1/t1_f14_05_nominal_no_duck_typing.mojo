trait Greet:
    def hi(self) -> Int:
        ...


struct Plain(Copyable, Deinitable):
    def __init__(out self):
        pass

    def hi(self) -> Int:
        return 1


def call_greet[T: Greet](g: T) -> Int:
    return g.hi()


def main():
    _ = call_greet(Plain())
