def two_mut(mut a: Int, mut b: Int):
    a += 1
    b += 2


def take_var(f: def(mut *Int) thin -> None):
    var x = 10
    var y = 20
    f(x, y)


def main():
    take_var(two_mut)
