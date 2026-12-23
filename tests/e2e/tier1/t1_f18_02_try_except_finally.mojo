def might_raise(flag: Bool) raises -> Int:
    if flag:
        raise Error("fail")
    return 10


def caller() raises -> Int:
    var s = String("resource")
    var v = might_raise(True)
    return v + s.byte_length()


def main():
    var out = 0
    try:
        out = caller()
    except e:
        out = -1
    finally:
        out += 1
    _ = out
