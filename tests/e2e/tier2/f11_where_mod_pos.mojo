def needs_even_size[n: Int]() where n % 2 == 0:
    pass


def main():
    needs_even_size[4]()
