from layout import ImmTileTensor, row_major
from max.gpu import WARP_SIZE, thread_idx


def check_sig(
    t: ImmTileTensor[
        DType.float32, type_of(row_major[4, 4]()), ImmUntrackedOrigin
    ],
) -> Int:
    _ = t
    return WARP_SIZE + Int(thread_idx.x)
