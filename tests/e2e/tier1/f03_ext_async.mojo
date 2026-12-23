struct Counter(Copyable):
    var val: Int

    def __init__(out self, val: Int):
        self.val = val


trait HasVal:
    def get_val(self) -> Int:
        ...


__extension Counter(HasVal):
    def get_val(self) -> Int:
        return self.val


__async def async_inc(x: Int) -> Int:
    return x + 1
