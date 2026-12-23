from src import Mode, try_parse_toml

comptime PARSED_RES = try_parse_toml[Mode.Eager]("k = 1\n")


def main():
    var bad = PARSED_RES
    _ = bad^.unwrap_value()
