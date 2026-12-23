"""Positive differential fixture: library-only module without main()."""


struct Box(Copyable, Movable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value

    def get(self) -> Int:
        return self.value
