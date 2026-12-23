def f[a: Int, /]() -> Int:
    return a


def main():
    _ = f[a=1]()
