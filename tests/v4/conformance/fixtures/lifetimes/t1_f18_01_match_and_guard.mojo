__enum Light:
    case Red
    case Green


def to_int(l: Light) -> Int:
    match l:
        case .Red:
            return 1
        case .Green:
            return 2


def guard_opt(opt: Optional[Int]) -> Int:
    __guard case .Some(v) = opt else:
        return -1
    return v


def main():
    _ = to_int(Light.Red) + guard_opt(Optional(5))
