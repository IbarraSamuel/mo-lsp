from std.collections import List


def main():
    var xs: List[Int] = [10, 20]
    ref r = xs[0]
    var n = len(xs)
    _ = r + n
    xs.append(30)
