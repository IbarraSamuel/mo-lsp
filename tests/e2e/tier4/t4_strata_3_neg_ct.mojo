__async def async_id(v: Int) -> Int:
    return v


comptime BAD_ASYNC = async_id(1)
