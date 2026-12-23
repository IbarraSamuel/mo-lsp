def require_pos[N: Int]() where N > 0 else "N must be positive":
    pass


def main():
    require_pos[0]()
