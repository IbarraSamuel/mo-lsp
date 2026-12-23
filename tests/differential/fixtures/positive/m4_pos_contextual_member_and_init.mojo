"""M4 positive fixture: contextual .member, overload probing, if-expr, literal methods."""


enum Color(Copyable, Equatable, ImplicitlyCopyable, Movable):
    case red
    case green
    case blue


def take_color(c: Color) -> Int:
    if c == Color.red:
        return 1
    return 2


def ov_take(c: Color) -> Int:
    return 10


def ov_take(x: Int, y: Int) -> Int:
    return x + y


def main():
    var c: Color = .red
    var a = take_color(.green)
    var b = ov_take(.blue)
    var mag = abs(-42)
    var picked = a if b > 5 else mag
    _ = (c, picked)
