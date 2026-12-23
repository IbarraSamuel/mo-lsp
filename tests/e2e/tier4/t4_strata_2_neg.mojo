from src import stateful


struct StepStage(Movable, stateful.MutStage):
    var count: Int

    def __init__(out self, count: Int = 0):
        self.count = count

    def __call__(mut self):
        self.count += 1


def main():
    var p1 = StepStage(0)
    var bad = p1 & p1
    bad()
