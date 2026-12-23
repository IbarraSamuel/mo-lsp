from std.memory import MaybeUninit


struct TwoFields:
    var a: Int
    var b: String

    def __init__(out self, flag: Bool):
        if flag:
            self.a = 1
            self.b = String("yes")
        else:
            self.a = 2
            self.b = String("no")


def main():
    var tf = TwoFields(True)
    var slot = MaybeUninit[Int]()
    slot.write(42)
    var v = slot^.unsafe_assume_init()
    _ = (tf.a, tf.b, v)
