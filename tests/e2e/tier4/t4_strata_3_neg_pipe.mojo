from src.pipeline.async_fn import AF


__async def async_itof(v: Int) -> Float32:
    return Float32(v)


__async def async_btoi(b: Bool) -> Int:
    return 1 if b else 0


def main():
    var bad = AF[async_itof] | AF[async_btoi]
    _ = bad(1)
