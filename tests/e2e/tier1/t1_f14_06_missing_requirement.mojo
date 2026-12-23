trait NeedsFoo:
    def foo(self) -> Int:
        ...


struct Incomplete(NeedsFoo):
    pass


def main():
    pass
