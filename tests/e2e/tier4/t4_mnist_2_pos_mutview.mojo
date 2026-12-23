from cpu_ops import CPUMatrix


def main():
    var b = CPUMatrix(2, 2)
    b.mut_view().store(0, 0, Float32(1.0))
