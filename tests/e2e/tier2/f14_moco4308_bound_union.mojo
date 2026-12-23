trait A:
    pass


trait B:
    pass


def needs_joint[T: A & B]():
    pass


def caller[T: A]() where conforms_to(T, B):
    needs_joint[T]()


@fieldwise_init
struct ImplAB(A, B, Copyable, Deinitable):
    var x: Int


def main():
    caller[ImplAB]()
