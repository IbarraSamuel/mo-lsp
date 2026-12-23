def repeat_pos[N: Int]() -> Int where N > 0:
    return N


def check_bool[A: Bool, B: Bool]() -> Bool where A and not B:
    return True


def main():
    _ = repeat_pos[4]()
    _ = check_bool[True, False]()
