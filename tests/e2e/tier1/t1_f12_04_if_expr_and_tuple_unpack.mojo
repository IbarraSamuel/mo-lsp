def pick(cond: Bool) -> Int:
    var opt: Optional[Int] = 1 if cond else None
    var a, b = (10, "ok")
    var x = 0
    var y = String("init")
    (x, y) = (20, "yes")
    if opt:
        return a + x + b.byte_length() + y.byte_length()
    return 0


def main():
    _ = pick(True)
