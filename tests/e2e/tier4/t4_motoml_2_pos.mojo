from src.result import Result


def _double(var x: Int) -> Int:
    return x * 2


def main() raises:
    var r1 = Result[Int, Error].Ok(21)
    var r2 = r1^.map(_double)
    var v = r2^.unsafe_take_value()
    var r3 = Result[Int, Error].Err(Error("boom"))
    r3^.forget()
    _ = v
