@fieldwise_init
struct TypeBox[T: AnyType](Copyable, Deinitable):
    pass


@fieldwise_init
struct OuterBox[T: AnyType](Copyable, Deinitable):
    pass


def rt_d1_fntv_rev[
    pw: AnyType,
    da: AnyType,
    d1: AnyType,
    d2: AnyType,
    d3: AnyType,
    d4: AnyType,
    d5: AnyType,
    d6: AnyType,
    db: AnyType,
](x: da, y: db):
    comptime if (
        da == (String if pw == Int8 else Int)
        and d1 == Int
        and d2 == Int
        and d3 == Int
        and d4 == Int
        and d5 == Int
        and d6 == Int
        and db == (Int if pw == Int16 else String)
        and pw == (def[T: AnyType = String]() thin -> None)
        and pw == (def[T: AnyType = db]() thin -> None)
        and pw == (def[T: AnyType = Int]() thin -> None)
        and pw == (def[T: AnyType = d6]() thin -> None)
        and pw == (def[T: AnyType = d5]() thin -> None)
        and pw == (def[T: AnyType = d4]() thin -> None)
        and pw == (def[T: AnyType = d3]() thin -> None)
        and pw == (def[T: AnyType = d2]() thin -> None)
        and pw == (def[T: AnyType = d1]() thin -> None)
        and pw == (def[T: AnyType = da]() thin -> None)
    ):
        var ix: Int = x
        var sy: String = y
        _ = ix
        _ = sy


def rt_d1_nested_rev[
    pw: AnyType,
    da: AnyType,
    d1: AnyType,
    d2: AnyType,
    d3: AnyType,
    d4: AnyType,
    d5: AnyType,
    d6: AnyType,
    db: AnyType,
](x: da, y: db):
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
        var ix: Int = x
        var sy: String = y
        _ = ix
        _ = sy


def main():
    rt_d1_fntv_rev[
        def[
            T: AnyType = Int
        ]() thin -> None, Int, Int, Int, Int, Int, Int, Int, String,
    ](1, "ok")
    rt_d1_nested_rev[
        OuterBox[TypeBox[Int]], Int, Int, Int, Int, Int, Int, Int, String
    ](1, "ok")
