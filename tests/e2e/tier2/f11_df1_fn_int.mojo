def need_one[x: Int]() where x == 1:
    pass


def need_two[x: Int]() where x == 2:
    pass


def check_fn_int_rev[
    pw: AnyType,
    da: Int,
    d1: Int,
    d2: Int,
    d3: Int,
    d4: Int,
    d5: Int,
    d6: Int,
    db: Int,
]():
    comptime if (
        da == (2 if pw == Int8 else 1)
        and d1 == 1
        and d2 == 1
        and d3 == 1
        and d4 == 1
        and d5 == 1
        and d6 == 1
        and db == (1 if pw == Int16 else 2)
        and pw == (def[x: Int = 2]() thin -> None)
        and pw == (def[x: Int = db]() thin -> None)
        and pw == (def[x: Int = 1]() thin -> None)
        and pw == (def[x: Int = d6]() thin -> None)
        and pw == (def[x: Int = d5]() thin -> None)
        and pw == (def[x: Int = d4]() thin -> None)
        and pw == (def[x: Int = d3]() thin -> None)
        and pw == (def[x: Int = d2]() thin -> None)
        and pw == (def[x: Int = d1]() thin -> None)
        and pw == (def[x: Int = da]() thin -> None)
    ):
        need_one[da]()
        need_two[db]()


def check_fn_int_fwd[
    pw: AnyType,
    da: Int,
    d1: Int,
    d2: Int,
    d3: Int,
    d4: Int,
    d5: Int,
    d6: Int,
    db: Int,
]():
    comptime if (
        da == (2 if pw == Int8 else 1)
        and d1 == 1
        and d2 == 1
        and d3 == 1
        and d4 == 1
        and d5 == 1
        and d6 == 1
        and db == (1 if pw == Int16 else 2)
        and pw == (def[x: Int = da]() thin -> None)
        and pw == (def[x: Int = d1]() thin -> None)
        and pw == (def[x: Int = d2]() thin -> None)
        and pw == (def[x: Int = d3]() thin -> None)
        and pw == (def[x: Int = d4]() thin -> None)
        and pw == (def[x: Int = d5]() thin -> None)
        and pw == (def[x: Int = d6]() thin -> None)
        and pw == (def[x: Int = 1]() thin -> None)
        and pw == (def[x: Int = db]() thin -> None)
        and pw == (def[x: Int = 2]() thin -> None)
    ):
        need_one[da]()
        need_two[db]()


def main():
    check_fn_int_rev[def[x: Int = 1]() thin -> None, 1, 1, 1, 1, 1, 1, 1, 2]()
    check_fn_int_fwd[def[x: Int = 1]() thin -> None, 1, 1, 1, 1, 1, 1, 1, 2]()
