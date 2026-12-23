trait TrA:
    def a(self) -> Int:
        ...


trait TrB:
    def b(self) -> Int:
        ...


trait TrC:
    def c(self) -> Int:
        ...


enum Mode(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case Fast
    case Safe


def take_mode(m: Mode) -> Int:
    if m == .Fast:
        return 1
    return 0


def run_ops[T: (TrA & TrB) & TrC](x: T) -> Int:
    var mask = (0xFF & 0x0F) // 3
    var base = 10

    def inner() {imm base, imm mask} -> Int:
        return base + mask

    return x.a() + x.b() + x.c() + inner() + take_mode(.Fast)
