struct MovOnly(Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


union U:
    case Case(MovOnly)


def take_u(var u: U) -> MovOnly:
    match u^:
        case .Case(var x):
            return x^


def main():
    var m = take_u(U.Case(MovOnly(5)))
    _ = m^
