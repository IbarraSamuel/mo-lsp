def need_one[x: Int]() where x == 1:
    pass


def need_two[x: Int]() where x == 2:
    pass


comptime GenInt[tag: Int, val: Int] = Tuple[Int, SIMD[DType.int8, val]]


def check_gen_def_rev[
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
        and pw == type_of(GenInt[_, 2])
        and pw == type_of(GenInt[_, db])
        and pw == type_of(GenInt[_, 1])
        and pw == type_of(GenInt[_, d6])
        and pw == type_of(GenInt[_, d5])
        and pw == type_of(GenInt[_, d4])
        and pw == type_of(GenInt[_, d3])
        and pw == type_of(GenInt[_, d2])
        and pw == type_of(GenInt[_, d1])
        and pw == type_of(GenInt[_, da])
    ):
        need_one[da]()
        need_two[db]()


def check_gen_def_fwd[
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
        and pw == type_of(GenInt[_, da])
        and pw == type_of(GenInt[_, d1])
        and pw == type_of(GenInt[_, d2])
        and pw == type_of(GenInt[_, d3])
        and pw == type_of(GenInt[_, d4])
        and pw == type_of(GenInt[_, d5])
        and pw == type_of(GenInt[_, d6])
        and pw == type_of(GenInt[_, 1])
        and pw == type_of(GenInt[_, db])
        and pw == type_of(GenInt[_, 2])
    ):
        need_one[da]()
        need_two[db]()


def main():
    check_gen_def_rev[type_of(GenInt[_, 1]), 1, 1, 1, 1, 1, 1, 1, 2]()
    check_gen_def_fwd[type_of(GenInt[_, 1]), 1, 1, 1, 1, 1, 1, 1, 2]()
