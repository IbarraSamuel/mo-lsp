from std.memory import Pointer


trait HasVal:
    def get_val(self) -> Int:
        ...


trait HasStep:
    def step(self) -> Int:
        ...


comptime ValAndStep = HasVal & HasStep


struct OriginSlot[mut: Bool, //, origin: Origin[mut=mut]](
    HasStep, HasVal, Movable
):
    var ptr: Pointer[Int, Self.origin]

    def __init__(out self, ptr: Pointer[Int, Self.origin]):
        self.ptr = ptr

    def get_val(self) -> Int:
        return self.ptr[]

    def step(self) -> Int:
        comptime if Self.mut:
            return 2
        else:
            return 1

    def borrow_val(self) -> ref[self.origin] Int:
        return self.ptr[]


def check_same_origin[
    o1: ImmOrigin, o2: ImmOrigin, T: ValAndStep
](item: T) -> Int where o1.equals[o2]:
    return item.get_val() + item.step()


def main():
    var x = 40
    var p = Pointer(to=x)
    var slot = OriginSlot(p)
    comptime o = ImmOrigin(origin_of(x))
    var s = check_same_origin[o, o](slot)
    ref r = slot.borrow_val()
    _ = s + r
