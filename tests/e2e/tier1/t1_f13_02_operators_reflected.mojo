struct Box(Copyable, Deinitable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def __add__(self, rhs: Int) -> Int:
        return self.v + rhs

    def __radd__(self, lhs: Int) -> Int:
        return lhs + self.v

    def __gt__(self, rhs: Int) -> Bool:
        return self.v > rhs

    def __contains__(self, item: Int) -> Bool:
        return self.v == item


def main():
    var b = Box(10)
    _ = (b + 1) + (2 + b)
    _ = (0 < b) and (10 in b)
