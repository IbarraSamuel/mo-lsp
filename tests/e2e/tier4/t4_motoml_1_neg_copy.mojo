from src.types.one_of import OneOf


struct NonCopy(Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


def main():
    var o = OneOf[Int, NonCopy](NonCopy(1))
    var o2 = o.copy()
    _ = o2
