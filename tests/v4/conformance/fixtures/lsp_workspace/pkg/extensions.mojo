"""Cross-file `__extension` methods and trait conformances."""

from pkg.geometry import Measurable, Point


__extension Point:
    def manhattan(self) -> Int:
        return self.x + self.y


trait Describable:
    def describe(self) -> String:
        ...


@fieldwise_init
struct Tagged(Describable, Measurable):
    var weight: Int

    def describe(self) -> String:
        return "tagged"

    def measure(self) -> Int:
        return self.weight
