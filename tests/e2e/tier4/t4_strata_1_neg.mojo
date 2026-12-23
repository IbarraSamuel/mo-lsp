from src.pipeline.compt import F


def int_to_float(v: Int) -> Float32:
    return Float32(v)


def string_to_int(s: String) -> Int:
    return s.byte_length()


def main():
    var bad = F[int_to_float] | F[string_to_int]
    _ = bad(1)
