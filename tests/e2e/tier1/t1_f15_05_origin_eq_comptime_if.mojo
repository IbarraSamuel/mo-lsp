def check[o1: ImmOrigin, o2: ImmOrigin]() -> Bool:
    comptime if o1.equals[o2]:
        return True
    return False


def main():
    _ = check[ImmStaticOrigin, ImmStaticOrigin]()
