enum E:
    case A
    case B


def pick(e: E, cond: Bool) -> Int:
    match e:
        case .A:
            return 1
        case _ if cond:
            return 2
    return 0


def main():
    _ = pick(E.A, True)
