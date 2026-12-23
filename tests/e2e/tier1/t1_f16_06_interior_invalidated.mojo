from std.collections import List


def main():
    var xs: List[Int] = [10, 20]
    ref r = xs[0]
    xs.append(30)
    _ = r
