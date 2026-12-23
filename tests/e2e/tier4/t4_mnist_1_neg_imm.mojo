from layout import MutTileTensor, row_major


def k(
    c: MutTileTensor[
        DType.float32, type_of(row_major[4, 4]()), MutUntrackedOrigin
    ],
):
    var x = 1

    def mutate() {imm x}:
        x = 2

    mutate()
    _ = c
