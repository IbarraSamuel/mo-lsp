enum Color(Equatable, ImplicitlyCopyable):
    case Red
    case Blue


def pick_color(c: Color):
    match c:
        case .Red:
            pass


def main():
    pick_color(Color.Red)
