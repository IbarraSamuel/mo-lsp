enum Tri:
    case A
    case B
    case C


def f(t: Tri) -> Int:
    match t:
        case .A:
            return 1
        case .B:
            return 2
    return 0


def main():
    _ = f(Tri.A)
