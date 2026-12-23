struct TwoFields(Copyable, Deinitable):
    var a: Int
    var b: Int

    def __init__(out self, a: Int, b: Int):
        self.a = a
        self.b = b


def swap_two(mut x: Int, mut y: Int):
    var t = x
    x = y
    y = t


def main():
    var a = 1
    var b = 2
    swap_two(a, b)
    var tf = TwoFields(3, 4)
    swap_two(tf.a, tf.b)
