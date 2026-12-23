@fieldwise_init
struct Box(Copyable, Deinitable):
    var x: Int

    def __radd__(self, lhs: Int) -> Int:
        return lhs + self.x


def main():
    var v = 10 + Box(5)
    _ = v
