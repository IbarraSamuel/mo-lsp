def needs_even_size[n: Int]() where n % 2 == 0:
    pass


def caller[k: Int]():
    needs_even_size[2 * k]()


def need_gt1[n: Int]() where n > 1:
    pass


def check_interval[N: Int]() where N > 0 and N != 1:
    need_gt1[N]()


def main():
    caller[3]()
    check_interval[5]()
