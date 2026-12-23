struct Lin(not Deinitable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def consume(deinit self):
        pass


def destroy_elem[idx: Int](var elt: Lin):
    elt^.consume()


def main():
    var t = Tuple[Lin](Lin(1))
    t^.deinit_with(deinit_func=destroy_elem)
