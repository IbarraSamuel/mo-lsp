__enum Dir:
    case North
    case South


__union Val:
    case Empty()
    case Num(Int)


def main():
    var d1 = Dir.North
    var d2 = Dir.South
    _ = d1 == d2
    var u = Val.Num(42)
    _ = u
