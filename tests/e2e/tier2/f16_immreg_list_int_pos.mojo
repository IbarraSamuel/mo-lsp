def f_int(mut xs: List[Int], v: Int):
    xs.append(v)


def main():
    var xs: List[Int] = [1, 2]
    f_int(xs, xs[0])
