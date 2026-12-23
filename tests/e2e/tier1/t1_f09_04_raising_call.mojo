def risky() raises -> Int:
    raise Error("boom")


comptime X = risky()
