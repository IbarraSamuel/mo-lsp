from motoml import Kind, Mode, try_parse_toml


def parse_ok() raises:
    comptime RES = try_parse_toml[Mode.Eager]("x = 1")
    var res = materialize[RES]()
    var doc = res^.take()
    _ = doc["x"][Kind.Integer]
