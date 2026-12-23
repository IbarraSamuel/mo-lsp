"""M4 positive fixture: mutable Pointer/Span indexing and ref return projection."""


struct Boxed(Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x

    def mut_ref(mut self) -> ref[self] Self:
        return self


def main():
    var v = 10
    var p = Pointer(to=v)
    p[] = 20
    var lst: List[Int] = [1, 2, 3]
    var sp = Span(lst)
    sp[0] = 99
    var b = Boxed(1)
    b.mut_ref().x = 5
    _ = (v, lst[0], b.x)
