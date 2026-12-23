struct BoxVal(Copyable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def consume(deinit self):
        pass


def check_conventions[
    T: Copyable, //, N: Int, /, *vals: Int
](
    a: Int,
    /,
    imm b: Int,
    mut c: Int,
    var d: BoxVal,
    out res: Int,
    *,
    flag: Bool = False,
) raises:
    res = a + b + c + d.v
    if flag:
        raise Error("raised")


def use_ref(ref r: Int) -> Int:
    return r
