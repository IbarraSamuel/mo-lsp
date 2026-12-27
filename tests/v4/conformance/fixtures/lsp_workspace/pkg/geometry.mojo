"""Geometry traits, generic structs, and parametric aliases."""

trait Measurable:
    def measure(self) -> Int:
        ...


trait NamedMeasurable(Measurable):
    def label(self) -> String:
        ...


@fieldwise_init
struct Point(Copyable, Movable):
    var x: Int
    var y: Int

    def sum_coords(self) -> Int:
        return self.x + self.y


@fieldwise_init
struct Circle(Measurable):
    var radius: Int

    def measure(self) -> Int:
        return self.radius


@fieldwise_init
struct Badge(NamedMeasurable):
    var score: Int

    def measure(self) -> Int:
        return self.score

    def label(self) -> String:
        return "badge"


@fieldwise_init
struct Box[T: Copyable](Copyable):
    var value: Self.T

    def get(self) -> Self.T:
        return self.value.copy()


comptime Pair[T: Copyable] = Tuple[T, T]
comptime IntBox = Box[Int]
