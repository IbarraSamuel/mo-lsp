from layout import row_major
from max.gpu import WARP_SIZE


def get_warp() -> Int:
    _ = row_major[4, 4]()
    return WARP_SIZE
