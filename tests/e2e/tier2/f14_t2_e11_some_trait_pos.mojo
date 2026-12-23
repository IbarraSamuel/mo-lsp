trait ReadTrait:
    def read_val(self) -> Int:
        ...


@fieldwise_init
struct OnlyAB(Copyable, Deinitable, ReadTrait):
    var v: Int

    def read_val(self) -> Int:
        return self.v


def use_rd(x: Some[ReadTrait]) -> Int:
    return x.read_val()


def main():
    _ = use_rd(OnlyAB(42))
