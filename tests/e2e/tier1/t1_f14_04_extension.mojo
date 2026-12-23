trait Tag:
    def tag(self) -> Int:
        ...


struct Pair(Copyable, Deinitable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


__extension Pair(Tag):
    def tag(self) -> Int:
        return self.x


def get_tag[T: Tag](v: T) -> Int:
    return v.tag()


def main():
    var p = Pair(9)
    _ = get_tag(p)
