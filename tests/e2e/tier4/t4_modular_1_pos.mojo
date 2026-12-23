from layout.tile_tensor import (
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    _TileTensorLike,
    row_major,
)
from std.utils.coord import ComptimeInt, Coord, Idx


def inspect_like[T: _TileTensorLike]() -> DType:
    return T._dtype


def narrow_test(mut buf: List[Float32]):
    var L = row_major[4, 4]()
    comptime o_mut = origin_of(buf)
    var t_mut = MutTileTensor[DType.float32, type_of(L), o_mut](
        buf.unsafe_ptr().unsafe_origin_cast[o_mut](), L
    )
    t_mut[0, 0] = 1.0
    var sliced = t_mut.slice[0:2, 1:3]()
    _ = sliced[0, 0]
    var t_imm: ImmTileTensor[DType.float32, type_of(L), o_mut] = t_mut
    _ = t_imm[0, 0]
    _ = inspect_like[type_of(t_mut)]()


def main():
    var b = List[Float32](length=16, fill=0.0)
    narrow_test(b)
