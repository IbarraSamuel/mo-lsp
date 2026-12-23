def need_one[x: Int]() where x == 1:
    pass


def need_two[x: Int]() where x == 2:
    pass


@fieldwise_init
struct IntBox[v: Int](Copyable, Deinitable):
    var dummy: Int


def check_struct_int_rev[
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
        and pw == IntBox[2]
        and pw == IntBox[db]
        and pw == IntBox[1]
        and pw == IntBox[d6]
        and pw == IntBox[d5]
        and pw == IntBox[d4]
        and pw == IntBox[d3]
        and pw == IntBox[d2]
        and pw == IntBox[d1]
        and pw == IntBox[da]
    ):
        need_one[da]()
        need_two[db]()


def check_struct_int_fwd[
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
        and pw == IntBox[da]
        and pw == IntBox[d1]
        and pw == IntBox[d2]
        and pw == IntBox[d3]
        and pw == IntBox[d4]
        and pw == IntBox[d5]
        and pw == IntBox[d6]
        and pw == IntBox[1]
        and pw == IntBox[db]
        and pw == IntBox[2]
    ):
        need_one[da]()
        need_two[db]()


def main():
    check_struct_int_rev[IntBox[1], 1, 1, 1, 1, 1, 1, 1, 2]()
    check_struct_int_fwd[IntBox[1], 1, 1, 1, 1, 1, 1, 1, 2]()
