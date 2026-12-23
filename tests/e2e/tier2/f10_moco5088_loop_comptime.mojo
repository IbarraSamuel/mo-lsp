def test[*Ts: Defaultable & Deinitable]():
    comptime for i in range(Ts.length):
        comptime T = Ts[i]
        var f = lambda () -> T: T()
        var v = f()
        _ = v^


def main():
    test[Int, String]()
