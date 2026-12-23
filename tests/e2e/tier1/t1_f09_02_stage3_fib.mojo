def fib(n: Int) -> Int:
    if n <= 1:
        return n
    var a = 0
    var b = 1
    for _ in range(2, n + 1):
        var nxt = a + b
        a = b
        b = nxt
    return b


comptime FIB_10 = fib(10)


def main():
    comptime assert FIB_10 == 55
    var x = FIB_10
    _ = x
