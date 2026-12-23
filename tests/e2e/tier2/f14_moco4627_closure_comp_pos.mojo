comptime Good = Movable & (def(Int) -> Int)


def take_good[F: Good](f: F) -> Int:
    return f(41)


def main():
    def inc(x: Int) -> Int:
        return x + 1

    _ = take_good(inc)
