def eq_pval[T: AnyType, a: T, b: T]() -> Bool where conforms_to(T, Equatable):
    comptime R = (a == b)
    return R


def unwrap_if_int[T: AnyType](x: T) -> Int:
    comptime if T == Int:
        return x
    return 0


def main():
    _ = eq_pval[Int, 3, 3]()
    _ = unwrap_if_int[Int](7)
