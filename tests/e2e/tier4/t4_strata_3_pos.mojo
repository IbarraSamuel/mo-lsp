from src.pipeline.async_fn import AF, AsyncFn, Sync, group, par_fn


def parse_int(s: String) -> Int:
    try:
        return Int(s)
    except:
        return 0


__async def async_mul[k: Int](v: Int) -> Int:
    return v * k


__async def async_itof(v: Int) -> Float32:
    return Float32(v)


def sum_two(v: Tuple[Int, Float32]) -> Float32:
    return Float32(v[0]) + v[1]


def main():
    comptime diamond = (
        Sync[parse_int] | (AF[async_mul[2]] & AF[async_itof]) | Sync[sum_two]
    )
    _ = diamond.run("10")
