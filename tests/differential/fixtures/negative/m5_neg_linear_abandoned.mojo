struct MustClose(not Deinitable else "must call close()", Movable):
    var id: Int

    def __init__(out self, id: Int):
        self.id = id

    def close(deinit self):
        pass


def main():
    var res = MustClose(1)
    _ = res.id
