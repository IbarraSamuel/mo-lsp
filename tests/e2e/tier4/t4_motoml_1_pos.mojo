from src.types.one_of import OneOf


def main() raises:
    var o = OneOf[Int, String](42)
    var o2 = o.copy()
    if o == o2 and o.isa[Int]():
        ref r1 = o[Int]
        ref r2 = o[Int]
        _ = r1 + r2
