from std.reflection import reflect

from src import Mode


def main():
    _ = reflect[Mode].field["nonexistent"].name()
