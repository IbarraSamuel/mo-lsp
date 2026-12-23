struct Owner:
    var label: String
    var count: Int

    def __init__(out self, var label: String, count: Int):
        self.label = label^
        self.count = count

    def __deinit__(deinit self):
        pass


def consume_str(var s: String) -> Int:
    return s.byte_length()


def main():
    var o = Owner(String("hello"), 3)
    var n = consume_str(o.label^)
    _ = n
