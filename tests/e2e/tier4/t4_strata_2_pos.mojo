from src import stateful


struct StepStage(Movable, stateful.MutStage):
    var count: Int

    def __init__(out self, count: Int = 0):
        self.count = count

    def __call__(mut self):
        self.count += 1


def main():
    var p1 = StepStage(0)
    var p2 = StepStage(0)
    var p3 = StepStage(0)
    var p4 = StepStage(0)
    var left = p1 & p2
    var right = p3 & p4
    var graph = (left^) & (right^)
    graph()
    var b1 = p1 | p2
    var b2 = (b1^) & (p3^)
    b2()
