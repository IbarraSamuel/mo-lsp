def need_int[T: AnyType]() where T == Int:
    pass


def need_str[T: AnyType]() where T == String:
    pass


def check_fn_tv_rev[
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
        need_int[da]()
        need_str[db]()


def check_fn_tv_fwd[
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
        and pw == (def[T: AnyType = da]() thin -> None)
        and pw == (def[T: AnyType = d1]() thin -> None)
        and pw == (def[T: AnyType = d2]() thin -> None)
        and pw == (def[T: AnyType = d3]() thin -> None)
        and pw == (def[T: AnyType = d4]() thin -> None)
        and pw == (def[T: AnyType = d5]() thin -> None)
        and pw == (def[T: AnyType = d6]() thin -> None)
        and pw == (def[T: AnyType = Int]() thin -> None)
        and pw == (def[T: AnyType = db]() thin -> None)
        and pw == (def[T: AnyType = String]() thin -> None)
    ):
        need_int[da]()
        need_str[db]()


def main():
    check_fn_tv_rev[
        def[
            T: AnyType = Int
        ]() thin -> None, Int, Int, Int, Int, Int, Int, Int, String,
    ]()
    check_fn_tv_fwd[
        def[
            T: AnyType = Int
        ]() thin -> None, Int, Int, Int, Int, Int, Int, Int, String,
    ]()
