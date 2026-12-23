def bad_break():
    break


def missing_ret(flag: Bool) -> Int:
    if flag:
        return 1


def bad_out(out res: Int):
    res = 7
    return res


def can_raise() raises:
    raise Error("err")


def unhandled_call():
    can_raise()


def main():
    bad_break()
    _ = missing_ret(True)
    _ = bad_out()
    unhandled_call()
