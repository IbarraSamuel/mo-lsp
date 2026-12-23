from motoml import KindTag, Mode, OneOf


def pick_tag[T: AnyType, //, expected: Int](tag: KindTag, _unused: T) -> Bool:
    return Int(tag._get_enum_discriminant()) == expected


def wrap_one[
    T: Copyable & Deinitable, //, mode: Mode
](var v: T) -> OneOf[Int, String] where conforms_to(T, Writable):
    comptime if mode == Mode.Eager:
        return OneOf[Int, String](1)
    return OneOf[Int, String]("ok")


def wrap_one(x: Int) -> Int:
    return x + 1


def main():
    var o = wrap_one[Mode.Eager](7)
    _ = o.isa[Int]()
    _ = wrap_one(2)
    _ = pick_tag[0](KindTag.String, 1)
