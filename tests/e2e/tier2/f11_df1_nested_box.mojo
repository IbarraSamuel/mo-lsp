def need_int[T: AnyType]() where T == Int:
    pass


def need_str[T: AnyType]() where T == String:
    pass


@fieldwise_init
struct TypeBox[T: AnyType](Copyable, Deinitable):
    pass


@fieldwise_init
struct OuterBox[T: AnyType](Copyable, Deinitable):
    pass


def check_nested_box_rev[
    pw: AnyType,
    da: AnyType,
    d1: AnyType,
    d2: AnyType,
    d3: AnyType,
    d4: AnyType,
    d5: AnyType,
    d6: AnyType,
    db: AnyType,
]():
    comptime if (
        da == (String if pw == Int8 else Int)
        and d1 == Int
        and d2 == Int
        and d3 == Int
        and d4 == Int
        and d5 == Int
        and d6 == Int
        and db == (Int if pw == Int16 else String)
        and pw == OuterBox[TypeBox[String]]
        and pw == OuterBox[TypeBox[db]]
        and pw == OuterBox[TypeBox[Int]]
        and pw == OuterBox[TypeBox[d6]]
        and pw == OuterBox[TypeBox[d5]]
        and pw == OuterBox[TypeBox[d4]]
        and pw == OuterBox[TypeBox[d3]]
        and pw == OuterBox[TypeBox[d2]]
        and pw == OuterBox[TypeBox[d1]]
        and pw == OuterBox[TypeBox[da]]
    ):
        need_int[da]()
        need_str[db]()


def check_nested_box_fwd[
    pw: AnyType,
    da: AnyType,
    d1: AnyType,
    d2: AnyType,
    d3: AnyType,
    d4: AnyType,
    d5: AnyType,
    d6: AnyType,
    db: AnyType,
]():
    comptime if (
        da == (String if pw == Int8 else Int)
        and d1 == Int
        and d2 == Int
        and d3 == Int
        and d4 == Int
        and d5 == Int
        and d6 == Int
        and db == (Int if pw == Int16 else String)
        and pw == OuterBox[TypeBox[da]]
        and pw == OuterBox[TypeBox[d1]]
        and pw == OuterBox[TypeBox[d2]]
        and pw == OuterBox[TypeBox[d3]]
        and pw == OuterBox[TypeBox[d4]]
        and pw == OuterBox[TypeBox[d5]]
        and pw == OuterBox[TypeBox[d6]]
        and pw == OuterBox[TypeBox[Int]]
        and pw == OuterBox[TypeBox[db]]
        and pw == OuterBox[TypeBox[String]]
    ):
        need_int[da]()
        need_str[db]()


def main():
    check_nested_box_rev[
        OuterBox[TypeBox[Int]], Int, Int, Int, Int, Int, Int, Int, String
    ]()
    check_nested_box_fwd[
        OuterBox[TypeBox[Int]], Int, Int, Int, Int, Int, Int, Int, String
    ]()
