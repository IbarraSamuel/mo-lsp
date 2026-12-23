def main():
    comptime assert (def(mut Int) thin -> None) != (def(imm Int) thin -> None)
