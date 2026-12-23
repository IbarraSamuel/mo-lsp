"""Positive differential fixture: struct with fieldwise_init and traits."""


@fieldwise_init
struct Point(Copyable, Movable):
    var x: Int
    var y: Int

    def sum(self) -> Int:
        return self.x + self.y


def main():
    var p = Point(x=2, y=3)
    print(p.sum())
