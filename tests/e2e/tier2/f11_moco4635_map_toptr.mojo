from std.memory import Pointer


comptime ToPtr[T: AnyType]: ImplicitlyCopyable & Deinitable = Pointer[
    T, MutAnyOrigin
]


def take_ptr[T: AnyType](p: Pointer[T, MutAnyOrigin]):
    _ = p


def test[*Args: AnyType](ps: Tuple[*Args.map[ToPtr]()]):
    comptime for i in range(Args.length):
        take_ptr[Args[i]](ps[i])


def main():
    var a: Int = 1
    var b: Float64 = 2.0
    var p1 = Pointer(to=a).unsafe_origin_cast[MutAnyOrigin]()
    var p2 = Pointer(to=b).unsafe_origin_cast[MutAnyOrigin]()
    test[Int, Float64]((p1, p2))
