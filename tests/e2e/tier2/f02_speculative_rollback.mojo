def pick[T: Copyable](x: T, y: Int) -> Int:
    return y


def pick[T: Copyable](x: T, y: String) -> Int:
    return y.byte_length()


def main():
    var res = pick(1, "hello")
    _ = res
