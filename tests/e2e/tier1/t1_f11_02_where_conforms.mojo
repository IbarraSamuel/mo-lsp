def need_eq[U: Equatable]() -> Int:
    return 1


def forward_eq[T: AnyType]() -> Int where conforms_to(T, Equatable):
    return need_eq[T]()


def main():
    _ = forward_eq[Int]()
