struct Handle(not Deinitable else "must close", Movable):
    var fd: Int

    def __init__(out self, fd: Int):
        self.fd = fd

    def close(deinit self):
        pass


def main():
    var h = Handle(1)
    h^.close()
