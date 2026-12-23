enum Color:
    case Red
    case Green
    case Blue


union Token:
    case Empty()
    case Num(Int)
    case Pair(Int, Int)


def color_code(c: Color) -> Int:
    match c:
        case .Red:
            return 1
        case .Green:
            return 2
        case .Blue:
            return 3


def token_sum(t: Token) -> Int:
    match t:
        case .Empty():
            return 0
        case .Num(n):
            return n
        case .Pair(a, b):
            return a + b


def guard_unwrap(opt: Optional[Int]) -> Int:
    guard case .some(v) = opt else:
        return -1
    return v


def might_fail(flag: Bool) raises -> Int:
    if flag:
        raise Error("boom")
    return 10


def main():
    var acc = color_code(Color.Green)
    acc += token_sum(Token.Pair(3, 4))
    acc += guard_unwrap(Optional(5))
    try:
        acc += might_fail(False)
    except _:
        acc += 0
    finally:
        acc += 1
    _ = acc
