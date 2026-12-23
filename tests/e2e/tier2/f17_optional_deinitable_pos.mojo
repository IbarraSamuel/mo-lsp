struct BoxD(Deinitable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v


def take_val(var opt: Optional[BoxD]) -> Int:
    match opt^:
        case .Some(var x):
            return x.v
        case .None:
            return 0


def main():
    _ = take_val(Optional(BoxD(7)))
