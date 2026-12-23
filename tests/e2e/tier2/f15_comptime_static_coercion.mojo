comptime ComptimeImmOrigin = Origin[
    _mlir_origin=__mlir_attr.`#lit.comptime.origin : !lit.origin<false>`
]()


def take_static(ref[ImmStaticOrigin] x: Int) -> Int:
    return x


def test_coercion(ref[ComptimeImmOrigin] r: Int) -> Int:
    return take_static(r)


def main():
    pass
