"""Overloaded functions and same-name members across distinct structs."""


def format_val(x: Int) -> String:
    return String(x)


def format_val(x: String) -> String:
    return x


def format_val(x: Int, prefix: String) -> String:
    return prefix + String(x)


@fieldwise_init
struct Alpha(Copyable, Movable):
    var value: Int

    def compute(self) -> Int:
        return self.value + 1


@fieldwise_init
struct Beta(Copyable, Movable):
    var value: Int

    def compute(self) -> Int:
        return self.value * 2
