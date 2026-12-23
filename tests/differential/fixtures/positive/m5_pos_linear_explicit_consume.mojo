struct LinearHandle(
    not Deinitable else "call release() to destroy LinearHandle", Movable
):
    var fd: Int

    def __init__(out self, fd: Int):
        self.fd = fd

    def release(deinit self) -> Int:
        return self.fd


def destroy_handle[idx: Int](var elt: LinearHandle):
    _ = elt^.release()


def main():
    var h = LinearHandle(7)
    var code = h^.release()
    _ = code
    var tup = Tuple[LinearHandle](LinearHandle(9))
    tup^.deinit_with(destroy_handle)
