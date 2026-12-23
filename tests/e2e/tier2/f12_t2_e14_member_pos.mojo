enum Color:
    case red
    case blue


enum C1:
    case only_c1


enum C2:
    case only_c2


def takes_color(c: Color):
    _ = c


def ov_take(c: C1):
    _ = c


def ov_take(c: C2):
    _ = c


def main():
    var cond = True
    var c: Color = .red
    takes_color(.red if cond else .blue)
    ov_take(.only_c2)
    _ = c
