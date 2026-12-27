def same_orig[o1: ImmOrigin, o2: ImmOrigin]() where o1.equals[o2]:
    pass


def main():
    same_orig[ImmStaticOrigin, ImmStaticOrigin]()
