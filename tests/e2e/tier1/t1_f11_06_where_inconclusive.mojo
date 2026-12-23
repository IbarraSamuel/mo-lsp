def pred(n: Int) -> Bool:
    return n > 0


def g[N: Int]() where pred(N):
    pass


def main():
    g[4]()
