from layout import ImmTileTensor, MutTileTensor, row_major, stack_allocation
from max.gpu import block_idx, thread_idx


def k[
    dtype: DType
](
    a: ImmTileTensor[dtype, type_of(row_major[4, 4]()), ImmUntrackedOrigin],
    c: MutTileTensor[dtype, type_of(row_major[4, 4]()), MutUntrackedOrigin],
):
    var sa = stack_allocation[dtype, address_space=.SHARED](row_major[4, 4]())
    var r = thread_idx.y
    var col = thread_idx.x

    @inline(.always)
    def write_out(v: c.ElementType) {imm r, imm col, imm c}:
        c[r, col] = v

    sa[r, col] = a[r, col]
    write_out(sa[r, col])
