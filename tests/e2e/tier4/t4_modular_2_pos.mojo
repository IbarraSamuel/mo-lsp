struct NonCopy(Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


struct Lin(not Deinitable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def consume(deinit self):
        pass


def destroy_elem[idx: Int](var elt: Lin):
    elt^.consume()


def main():
    var t1 = Tuple[Int, String](1, "ok")
    var t1_copy = t1.copy()
    _ = t1_copy
    var t2 = Tuple[Int, NonCopy](1, NonCopy(2))
    _ = t2
    var t3 = Tuple[Lin](Lin(42))
    t3^.deinit_with(destroy_elem)
