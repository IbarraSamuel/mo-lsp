"""M4 positive fixture: generic inference, traits, where clause, tuple destructuring."""


trait Scorable:
    def score(self) -> Int:
        ...


@fieldwise_init
struct Item(Copyable, ImplicitlyCopyable, Movable, Scorable):
    var val: Int

    def score(self) -> Int:
        return self.val


def get_score[T: Scorable](x: T) -> Int:
    return x.score()


def needs_pos[N: Int]() -> Int where N > 0:
    return N


def pair_sum() -> Int:
    var p = (10, 32)
    var a, b = p
    return a + b


def main():
    var it = Item(7)
    var s = get_score(it)
    var e = needs_pos[4]()
    var ps = pair_sum()
    _ = s + e + ps
