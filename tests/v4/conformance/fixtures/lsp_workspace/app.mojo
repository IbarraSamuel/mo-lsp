"""Consumer module exercising re-exports, aliases, extensions, overloads, and shadowing."""

from pkg import Alpha, Beta, Box, Circle, IntBox, Measurable, Pair, Point, format_val as fmt
from pkg.extensions import Tagged


def compute() -> Int:
    """Top-level function sharing name with Alpha.compute and Beta.compute."""
    return 99


def demo_features(a: Alpha, b: Beta) -> Int:
    var p = Point(3, 4)
    var total = p.sum_coords()
    var s1 = fmt(42)
    var s2 = fmt("hello")
    var s3 = fmt(7, "n=")
    var bx = Box[Int](10)
    var ib = IntBox(20)
    var ra = a.compute()
    var rb = b.compute()
    var top_c = compute()
    var val = 1
    if total > 0:
        var val = 2
        total += val
    _ = s1
    _ = s2
    _ = s3
    _ = bx
    _ = ib
    return total + ra + rb + top_c + val
