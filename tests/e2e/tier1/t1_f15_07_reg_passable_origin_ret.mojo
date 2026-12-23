def bad_ret[T: Movable](a: T) -> Pointer[T, origin_of(a)]:
    return Pointer(to=a)


def main():
    pass
