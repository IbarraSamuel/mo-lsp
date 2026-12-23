from std.builtin.variadics import ParameterList


def take_ints(xs: ParameterList[type=Int, _]):
    _ = len(xs)


def main():
    take_ints(ParameterList.of[1, 2, 3]())
