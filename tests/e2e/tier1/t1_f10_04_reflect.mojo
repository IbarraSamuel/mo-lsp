from std.reflection import reflect


struct Sample(Copyable, Deinitable):
    var a: Int
    var b: String


def main():
    comptime assert reflect[Sample].is_struct()
    comptime assert reflect[Sample].base_name() == "Sample"
    comptime assert reflect[Sample].field_count() == 2
