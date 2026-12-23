def need_int[T: AnyType]() where T == Int:
    pass


def need_str[T: AnyType]() where T == String:
    pass


struct GenType[tag: Int, T: AnyType](Copyable, Deinitable):
    pass


def check_typesig_def_rev[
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
        and pw == type_of(GenType[_, String])
        and pw == type_of(GenType[_, db])
        and pw == type_of(GenType[_, Int])
        and pw == type_of(GenType[_, d6])
        and pw == type_of(GenType[_, d5])
        and pw == type_of(GenType[_, d4])
        and pw == type_of(GenType[_, d3])
        and pw == type_of(GenType[_, d2])
        and pw == type_of(GenType[_, d1])
        and pw == type_of(GenType[_, da])
    ):
        need_int[da]()
        need_str[db]()


def check_typesig_def_fwd[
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
        and pw == type_of(GenType[_, da])
        and pw == type_of(GenType[_, d1])
        and pw == type_of(GenType[_, d2])
        and pw == type_of(GenType[_, d3])
        and pw == type_of(GenType[_, d4])
        and pw == type_of(GenType[_, d5])
        and pw == type_of(GenType[_, d6])
        and pw == type_of(GenType[_, Int])
        and pw == type_of(GenType[_, db])
        and pw == type_of(GenType[_, String])
    ):
        need_int[da]()
        need_str[db]()


def main():
    check_typesig_def_rev[
        type_of(GenType[_, Int]), Int, Int, Int, Int, Int, Int, Int, String
    ]()
    check_typesig_def_fwd[
        type_of(GenType[_, Int]), Int, Int, Int, Int, Int, Int, Int, String
    ]()
