from src.result import Result


def may_fail(flag: Bool) raises:
    var r = Result[Int, Error].Ok(1)
    if flag:
        raise Error("boom")
    _ = r^.unsafe_take_value()
