struct RefBox[mut: Bool, //, origin: Origin[mut=mut]](TrivialRegisterPassable):
    var ptr: Pointer[Int, Self.origin]

    def __init__(out self, ptr: Pointer[Int, Self.origin]):
        self.ptr = ptr

    def get(self) -> ref[self.origin] Int:
        return self.ptr[]


def read_ref[o: ImmOrigin](p: Pointer[Int, o]) -> Int:
    return p[]


def main():
    var x = 10
    var box = RefBox(Pointer(to=x))
    _ = read_ref(Pointer(to=x)) + box.get()
