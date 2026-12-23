from std.memory import Pointer


struct View[mut: Bool, //, origin: Origin[mut=mut]](TrivialRegisterPassable):
    var ptr: Pointer[Int, Self.origin]

    def __init__(out self, ptr: Pointer[Int, Self.origin]):
        self.ptr = ptr

    def get_ref(self) -> ref[self.origin] Int:
        return self.ptr[]


def main():
    var x = 7
    var v = View(Pointer(to=x))
    ref r = v.get_ref()
    _ = r
