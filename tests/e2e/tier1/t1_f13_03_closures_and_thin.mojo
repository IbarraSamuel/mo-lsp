def apply_thin[f: def(Int) thin -> Int](x: Int) -> Int:
    return f(x)


def apply_closure(f: Some[def(Int) -> Int], x: Int) -> Int:
    return f(x)


def main():
    var offset = 10
    var lam = lambda (x: Int) -> Int: x + offset

    def add_one(x: Int) -> Int:
        return x + 1

    def add_off(x: Int) {imm offset} -> Int:
        return x + offset

    _ = apply_thin[add_one](1)
    _ = apply_closure(lam, 2)
    _ = apply_closure(add_one, 3)
    _ = apply_closure(add_off, 4)
    _ = offset
