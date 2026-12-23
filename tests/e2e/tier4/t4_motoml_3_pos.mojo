from std.reflection import reflect
from src import Date, Kind, Mode, Time, try_parse_toml

comptime TOML_SRC = 'string = "abcd"\nnum = 30\n'


def main() raises:
    comptime PARSED_RES = try_parse_toml[Mode.Eager](TOML_SRC)
    var res = materialize[PARSED_RES]()
    var doc = res^.take()
    var s: String = doc["string"][Kind.String]
    comptime BNAME = reflect[Mode].base_name()
    _ = s
    _ = BNAME
