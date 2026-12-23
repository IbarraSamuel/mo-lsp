trait Base:
    comptime N: Int

    def id(self) -> Int:
        return Self.N


trait Child(Base):
    def val(self) -> Int:
        ...


struct Item(Child, Copyable, Deinitable):
    comptime N = 5
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def val(self) -> Int:
        return self.v + self.id()


def main():
    var it = Item(3)
    _ = it.val()
