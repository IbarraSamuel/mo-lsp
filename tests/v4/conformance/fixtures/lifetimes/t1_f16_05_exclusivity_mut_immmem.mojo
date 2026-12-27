from std.collections import List


def take_list_and_str(mut xs: List[String], s: String):
    xs.append(s)


def main():
    var xs: List[String] = ["a"]
    take_list_and_str(xs, xs[0])
