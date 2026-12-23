struct Meter(Copyable, Deinitable):
    var n: Int

    @implicit
    def __init__(out self, n: Int):
        self.n = n


def take_meter(m: Meter) -> Int:
    return m.n


def invoke_cb(cb: Some[def(Int) -> Int], v: Int) -> Int:
    return cb(v)


def twice(x: Int) -> Int:
    return x * 2


def main():
    _ = take_meter(7) + invoke_cb(twice, 3)
