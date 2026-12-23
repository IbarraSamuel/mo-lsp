def g(c: Bool) -> List[Tuple[Int, Optional[Int]]]:
    return [(1, 1 if c else None)]


def main():
    _ = g(True)
