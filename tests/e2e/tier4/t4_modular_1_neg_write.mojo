from layout.tile_tensor import ImmTileTensor, row_major


def bad_write(
    t_imm: ImmTileTensor[
        DType.float32, type_of(row_major[2, 2]()), ImmUntrackedOrigin
    ],
):
    t_imm[0, 0] = 1.0
