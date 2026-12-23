"""M4 negative fixture: tuple destructuring arity mismatch."""


def main():
    var a, b = (1, 2, 3)
    _ = (a, b)
