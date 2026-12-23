from std.os import abort


struct Lin(not Deinitable else "must consume", Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def consume(deinit self):
        _ = self.v


def use_opt(var opt: Optional[Lin]):
    match opt^:
        case .Some(var x):
            x^.consume()
        case .None:
            abort()


def main():
    use_opt(Optional(Lin(1)))
