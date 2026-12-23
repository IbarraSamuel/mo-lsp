from src.result import Result


struct Lin(not Deinitable, Movable):
    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def consume(deinit self):
        pass


def main():
    var r = Result[Lin, Error].Ok(Lin(1))
    r^.forget()
