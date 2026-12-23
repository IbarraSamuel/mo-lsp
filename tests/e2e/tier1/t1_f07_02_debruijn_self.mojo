struct Box[T: Copyable & Deinitable](Copyable, Deinitable):
    comptime Item = Self.T
    var val: Self.Item

    def __init__(out self, var val: Self.Item):
        self.val = val^


def make_plus[n: Int, m: Int = n + 1]() -> Int:
    return n + m


def main():
    var b = Box(10)
    _ = b.val + make_plus[3]()
