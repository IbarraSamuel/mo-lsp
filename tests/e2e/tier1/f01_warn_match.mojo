enum Color(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case Red
    case Green
    case Blue


def describe(c: Color) -> Int:
    match c:
        case .Red:
            return 1
        case .Green:
            return 2
    return 0
