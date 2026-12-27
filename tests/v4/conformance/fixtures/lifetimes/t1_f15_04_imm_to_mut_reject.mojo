def need_mut[o: MutOrigin]():
    pass


def main():
    need_mut[ImmStaticOrigin]()
