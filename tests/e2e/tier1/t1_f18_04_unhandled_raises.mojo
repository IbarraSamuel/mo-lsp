def risky() raises -> Int:
    raise Error("boom")


def main():
    try:
        _ = risky()
    finally:
        pass
