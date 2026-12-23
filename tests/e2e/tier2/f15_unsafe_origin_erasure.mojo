def take_static(ref[ImmStaticOrigin] x: Int) -> Int:
    return x


def test_any(ref[MutAnyOrigin] r: Int) -> Int:
    return take_static(r)


def main():
    var v = 42
    _ = test_any(v)
