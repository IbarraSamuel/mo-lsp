"""Positive differential fixture: comptime constant and conditional."""

comptime N: Int = 4


def main():
    comptime if N == 4:
        print("four")
