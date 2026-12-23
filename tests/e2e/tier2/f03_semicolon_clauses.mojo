def opt_ok() -> Bool:
    return True


def check_opt(opt: Optional[Int]) -> Int:
    if opt_ok(); case .Some(x) = opt; x > 0:
        return x
    elif not opt_ok(); case .Some(y) = opt:
        return y
    return 0


def main():
    _ = check_opt(Optional(5))
