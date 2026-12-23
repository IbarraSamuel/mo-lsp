def identity[T: Movable](var x: T) -> T:
    return x^


def main():
    var a = 42
    var b = 3.14
    var c = "hi"
    var u8: UInt8 = 42
    var g = identity(10)
    _ = a + Int(u8) + g
    _ = b
    _ = c
