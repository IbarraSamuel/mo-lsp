__enum Status(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case Ok
    case Err


__union MaybeBox(Movable):
    case Empty()
    case Val(Int)


struct LinearHandle(not Deinitable else "must call close()", Movable):
    var fd: Int

    def __init__(out self, fd: Int):
        self.fd = fd

    def close(deinit self):
        pass


def check_clauses(opt: Optional[Int], c1: Bool) -> Int:
    comptime N = 3
    comptime assert N > 0
    var acc = 0
    comptime for i in range(N):
        acc += i
    comptime if N == 3:
        acc += 1
    if c1; case .Some(x) = opt; x > 0:
        return acc + x
    var h = LinearHandle(1)
    h^.close()
    return acc
