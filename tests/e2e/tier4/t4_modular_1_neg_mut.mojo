from layout.tile_tensor import MutTileTensor, row_major


def bad_mut(ref[_] buf: List[Float32]):
    var L = row_major[2, 2]()
    comptime o_imm = origin_of(buf)
    var t_bad = MutTileTensor[DType.float32, type_of(L), o_imm](
        buf.unsafe_ptr().unsafe_origin_cast[o_imm](), L
    )
    _ = t_bad
