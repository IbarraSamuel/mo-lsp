def test_shadow(cond: Bool) -> String:
    var x = String("outer")
    if cond:
        var x = 42
        _ = x + 1
    return x


def main():
    _ = test_shadow(True)
