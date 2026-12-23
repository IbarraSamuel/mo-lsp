trait Parent:
    pass


trait Child(Parent):
    pass


@fieldwise_init
struct S[T: AnyType](Child where T == Int, Copyable, Deinitable):
    var x: Int


def need_parent[T: Parent]():
    pass


def main():
    need_parent[S[Int]]()
