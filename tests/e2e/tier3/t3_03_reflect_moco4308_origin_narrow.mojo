from std.memory import Pointer


trait TrA:
    def a_val(self) -> Int:
        ...


trait TrB:
    def b_val(self) -> Int:
        ...


struct Item(Copyable, Movable, TrA, TrB):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def a_val(self) -> Int:
        return self.v

    def b_val(self) -> Int:
        return self.v + 1


def need_both[T: TrA & TrB](x: T) -> Int:
    return x.a_val() + x.b_val()


def read_imm[o: ImmOrigin](p: Pointer[Int, o]) -> Int:
    return p[]


def call_with_reflect[
    T: TrA & Copyable
](x: T, p: Pointer[Int, _]) -> Int where conforms_to(T, TrB):
    comptime NAME = reflect[T].base_name()
    _ = NAME
    return need_both[T](x) + read_imm(p)


def main():
    var n = 7
    var p = Pointer(to=n)
    var item = Item(5)
    _ = call_with_reflect(item, p)
