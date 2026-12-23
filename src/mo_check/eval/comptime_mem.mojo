"""Stage-3 4-segment virtual memory (`InterpreterState`), Two-Domain eligibility gate, and `materialize[v]()`."""

from std.collections import ImmSpan, List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.ids import (
    DiagId,
    FileSpan,
    OriginId,
    ParamExprId,
    TypeId,
)
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprStore,
)
from mo_check.ir.types import FnMetadata, TypeArena
from .assumptions import (
    EvalBudget,
    EvalContext,
    EvalResult,
    PendingDiag,
)
from .comptime_ffi import FFILibCache


def check_comptime_call_eligibility(
    fn_meta: FnMetadata,
    fn_name: String,
    has_runtime_var_operand: Bool,
    runtime_var_name: String,
    is_unevaluated_context: Bool,
    type_arena: TypeArena,
    mut origin_arena: OriginArena,
    mut ctx: EvalContext,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    existing_error_diag: DiagId = DiagId.INVALID,
) -> Tuple[Optional[DiagId], List[OriginId]]:
    """Two-Domain Comptime Call Eligibility Gate (03 §1.1)."""
    var bound_implicit_origins = List[OriginId]()
    if existing_error_diag.is_valid():
        return (existing_error_diag, bound_implicit_origins^)

    if fn_meta.is_raising:
        var err_canon = type_arena.resolve_canonical(fn_meta.error_type)
        var is_never = False
        if err_canon.is_valid() and Int(err_canon.raw) < Int(
            type_arena.count()
        ):
            if case .never_type() = type_arena.get(err_canon).kind:
                is_never = True
        if not is_never:
            var did = ctx._emit_diag(
                diag,
                "comptime-raising-call",
                span,
                String(
                    "cannot call raising function '",
                    fn_name,
                    "' in comptime context",
                ),
            )
            return (did, bound_implicit_origins^)

    if fn_meta.is_async:
        var did = ctx._emit_diag(
            diag,
            "comptime-async-call",
            span,
            String(
                "cannot call async function '",
                fn_name,
                "' in comptime context",
            ),
        )
        return (did, bound_implicit_origins^)

    if has_runtime_var_operand and not is_unevaluated_context:
        var did = ctx._emit_diag(
            diag,
            "non-comptime-value-in-comptime",
            span,
            String(
                "non-comptime value '",
                runtime_var_name,
                "' cannot be used in comptime expression",
            ),
        )
        return (did, bound_implicit_origins^)

    for _ in range(Int(fn_meta.num_implicit_origin_decls)):
        bound_implicit_origins.append(
            origin_arena.intern_comptime_origin(OriginMutability.mut())
        )

    return (None, bound_implicit_origins^)


enum MemoryKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case heap
    case stack
    case const_global
    case persistent


@fieldwise_init
struct MemoryRelocation(Equatable, Hashable, TrivialRegisterPassable):
    """Records a symbolic pointer or symbol address stored at `byte_offset`."""

    var byte_offset: UInt32
    var target_blob_idx: UInt32
    var target_offset: UInt32
    var ptr_width: UInt64


@fieldwise_init
struct MemoryBlob(Copyable, Deinitable):
    """Virtual memory block tracked by InterpreterState (03 §2.3 A)."""

    var blob_idx: UInt32
    var kind: MemoryKind
    var base_vaddr: UInt64
    var data: List[UInt8]
    var is_pointer_mask: List[UInt64]
    var is_symbol_mask: List[UInt64]
    var relocations: List[MemoryRelocation]
    var self_blob_idx: UInt32
    var is_freed: Bool

    def size(self) -> UInt64:
        return UInt64(len(self.data))

    def has_pointer_at(self, byte_offset: UInt64, width: UInt64) -> Bool:
        for b in range(Int(byte_offset), Int(byte_offset + width)):
            var word = b >> 6
            var bit = UInt64(1) << UInt64(b & 63)
            if (
                word < len(self.is_pointer_mask)
                and (self.is_pointer_mask[word] & bit) != 0
            ):
                return True
        return False


@fieldwise_init
struct ExternalizedBlob(Copyable, Deinitable):
    var orig_blob_idx: UInt32
    var data: List[UInt8]
    var relocations: List[MemoryRelocation]
    var self_blob_idx: UInt32


@fieldwise_init
struct ExternalizedMemRef(Copyable, Deinitable):
    var root_blob_idx: UInt32
    var root_offset: UInt64
    var blobs: List[ExternalizedBlob]


struct InterpreterState(Movable):
    """4-segment virtual memory + bounded execution state for Stage 3."""

    var pointer_bitwidth: UInt8
    var blobs: List[MemoryBlob]
    var next_vaddrs: Array[UInt64, 4]
    var ffi_cache: FFILibCache

    comptime K_TABLE_SIZE_64: UInt64 = 1_000_000_000
    comptime K_TABLE_SIZE_32: UInt64 = 250_000_000

    def __init__(out self, pointer_bitwidth: UInt8 = 64):
        self.pointer_bitwidth = pointer_bitwidth
        self.blobs = List[MemoryBlob]()
        if pointer_bitwidth == 32:
            self.next_vaddrs = [
                UInt64(250_000_000),
                UInt64(500_000_000),
                UInt64(750_000_000),
                UInt64(1_000_000_000),
            ]
        else:
            self.next_vaddrs = [
                UInt64(1_000_000_000),
                UInt64(2_000_000_000),
                UInt64(3_000_000_000),
                UInt64(4_000_000_000),
            ]
        self.ffi_cache = FFILibCache()

    def _segment_base(self, kind: MemoryKind) -> UInt64:
        var unit = (
            Self.K_TABLE_SIZE_32 if self.pointer_bitwidth
            == 32 else Self.K_TABLE_SIZE_64
        )
        if kind == MemoryKind.heap:
            return unit
        if kind == MemoryKind.stack:
            return unit * 2
        if kind == MemoryKind.const_global:
            return unit * 3
        return unit * 4

    def _table_size(self) -> UInt64:
        return (
            Self.K_TABLE_SIZE_32 if self.pointer_bitwidth
            == 32 else Self.K_TABLE_SIZE_64
        )

    def alloc_blob(
        mut self,
        mut budget: EvalBudget,
        kind: MemoryKind,
        byte_size: UInt64,
        span: FileSpan,
        mut diags: List[PendingDiag],
    ) -> Optional[UInt32]:
        var k_table = self._table_size()
        if (
            byte_size > UInt64.max - 15
            or byte_size > k_table
            or byte_size > UInt64(Int.max)
        ):
            diags.append(
                PendingDiag(
                    "comptime-segment-exhausted",
                    span,
                    (
                        "comptime allocation size exceeds virtual memory"
                        " segment limit"
                    ),
                )
            )
            return None

        if not budget.try_reserve_bytes(byte_size):
            diags.append(
                PendingDiag(
                    "comptime-memory-limit",
                    span,
                    "comptime interpreter exceeded virtual memory budget",
                )
            )
            return None

        var seg_idx = 0
        if kind == MemoryKind.stack:
            seg_idx = 1
        elif kind == MemoryKind.const_global:
            seg_idx = 2
        elif kind == MemoryKind.persistent:
            seg_idx = 3

        var base = self.next_vaddrs[seg_idx]
        var aligned: UInt64 = 16 if byte_size == 0 else (
            (byte_size + 15) & ~UInt64(15)
        )
        var seg_used = base - self._segment_base(kind)
        if aligned > k_table or seg_used > k_table - aligned:
            budget.vmem_bytes_used -= byte_size
            diags.append(
                PendingDiag(
                    "comptime-segment-exhausted",
                    span,
                    "comptime virtual memory segment exhausted aperture",
                )
            )
            return None
        self.next_vaddrs[seg_idx] = base + aligned

        var blob_idx = UInt32(len(self.blobs))
        var alloc_len = Int(byte_size)
        var data = List[UInt8](length=alloc_len, fill=UInt8(0))
        var mask_words = (alloc_len + 63) >> 6
        var ptr_mask = List[UInt64](length=mask_words, fill=UInt64(0))
        var sym_mask = List[UInt64](length=mask_words, fill=UInt64(0))
        self.blobs.append(
            MemoryBlob(
                blob_idx=blob_idx,
                kind=kind,
                base_vaddr=base,
                data=data^,
                is_pointer_mask=ptr_mask^,
                is_symbol_mask=sym_mask^,
                relocations=List[MemoryRelocation](),
                self_blob_idx=blob_idx,
                is_freed=False,
            )
        )
        return blob_idx

    def free_blob(
        mut self,
        blob_idx: UInt32,
        span: FileSpan,
        mut diags: List[PendingDiag],
    ) -> Bool:
        if (
            blob_idx == 0xFFFF_FFFF
            or Int(blob_idx) >= len(self.blobs)
            or self.blobs[Int(blob_idx)].is_freed
        ):
            diags.append(
                PendingDiag(
                    "comptime-use-after-free",
                    span,
                    "double free or free of invalid comptime memory blob",
                )
            )
            return False
        if self.blobs[Int(blob_idx)].kind != MemoryKind.heap:
            diags.append(
                PendingDiag(
                    "comptime-use-after-free",
                    span,
                    "cannot free non-heap comptime memory blob",
                )
            )
            return False
        self.blobs[Int(blob_idx)].is_freed = True
        return True

    def load_mem(
        self,
        blob_idx: UInt32,
        offset: UInt64,
        width: UInt64,
        span: FileSpan,
        mut diags: List[PendingDiag],
    ) -> Optional[List[UInt8]]:
        if blob_idx == 0xFFFF_FFFF:
            diags.append(
                PendingDiag(
                    "comptime-uninit-read",
                    span,
                    "comptime load from uninitialized memory reference",
                )
            )
            return None
        if (
            Int(blob_idx) >= len(self.blobs)
            or self.blobs[Int(blob_idx)].is_freed
        ):
            diags.append(
                PendingDiag(
                    "comptime-use-after-free",
                    span,
                    "comptime load from freed or invalid memory blob",
                )
            )
            return None
        ref blob = self.blobs[Int(blob_idx)]
        var sz = blob.size()
        if width == 0 or offset > sz or width > sz - offset:
            diags.append(
                PendingDiag(
                    "comptime-oob-access",
                    span,
                    "comptime memory load out of bounds",
                )
            )
            return None
        var out = List[UInt8](capacity=Int(width))
        for i in range(Int(width)):
            out.append(blob.data[Int(offset) + i])
        return out^

    def store_mem(
        mut self,
        blob_idx: UInt32,
        offset: UInt64,
        bytes: ImmSpan[UInt8, _],
        ptr_reloc: Optional[Tuple[UInt32, UInt32]],
        span: FileSpan,
        mut diags: List[PendingDiag],
    ) -> Bool:
        if blob_idx == 0xFFFF_FFFF:
            diags.append(
                PendingDiag(
                    "comptime-uninit-read",
                    span,
                    "comptime store to uninitialized memory reference",
                )
            )
            return False
        if (
            Int(blob_idx) >= len(self.blobs)
            or self.blobs[Int(blob_idx)].is_freed
        ):
            diags.append(
                PendingDiag(
                    "comptime-use-after-free",
                    span,
                    "comptime store to freed or invalid memory blob",
                )
            )
            return False
        ref blob = self.blobs[Int(blob_idx)]
        if blob.kind == MemoryKind.const_global:
            diags.append(
                PendingDiag(
                    "comptime-const-write",
                    span,
                    "cannot write to read-only const_global comptime memory",
                )
            )
            return False
        var width = UInt64(len(bytes))
        var sz = blob.size()
        if width == 0 or offset > sz or width > sz - offset:
            diags.append(
                PendingDiag(
                    "comptime-oob-access",
                    span,
                    "comptime memory store out of bounds",
                )
            )
            return False
        for i in range(len(bytes)):
            blob.data[Int(offset) + i] = bytes[i]

        # Clear any overlapping prior relocations and pointer mask bits
        var end_off = offset + width
        var kept_relocs = List[MemoryRelocation]()
        for ri in range(len(blob.relocations)):
            var rel = blob.relocations[ri]
            var r_start = UInt64(rel.byte_offset)
            var r_end = r_start + rel.ptr_width
            if r_end <= offset or r_start >= end_off:
                kept_relocs.append(rel)
        blob.relocations = kept_relocs^
        for b in range(Int(offset), Int(end_off)):
            var word = b >> 6
            var bit = UInt64(1) << UInt64(b & 63)
            if word < len(blob.is_pointer_mask):
                if ptr_reloc:
                    blob.is_pointer_mask[word] |= bit
                else:
                    blob.is_pointer_mask[word] &= ~bit

        if case .some(pr) = ptr_reloc:
            blob.relocations.append(
                MemoryRelocation(
                    byte_offset=UInt32(offset),
                    target_blob_idx=pr[0],
                    target_offset=pr[1],
                    ptr_width=width,
                )
            )
        return True

    def externalize_mem_ref(
        self,
        root_blob_idx: UInt32,
        root_offset: UInt64,
        self_storage_blob: UInt32,
        self_storage_offset: UInt64,
        span: FileSpan,
        mut diags: List[PendingDiag],
    ) -> Optional[ExternalizedMemRef]:
        """Externalizes MemRefVal via transitive relocation closure (03 §5.2).
        """
        if root_blob_idx == 0xFFFF_FFFF or Int(root_blob_idx) >= len(
            self.blobs
        ):
            diags.append(
                PendingDiag(
                    "comptime-dangling-memref",
                    span,
                    (
                        "cannot materialize comptime value containing pointer"
                        " to invalid memory"
                    ),
                )
            )
            return None

        var visited = Set[UInt32]()
        var work: List[UInt32] = [root_blob_idx]
        var ext_blobs = List[ExternalizedBlob]()

        while len(work) > 0:
            var cur = work.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if Int(cur) >= len(self.blobs):
                diags.append(
                    PendingDiag(
                        "comptime-dangling-memref",
                        span,
                        (
                            "cannot materialize comptime value containing"
                            " invalid memory reference"
                        ),
                    )
                )
                return None
            ref blob = self.blobs[Int(cur)]
            if blob.is_freed:
                diags.append(
                    PendingDiag(
                        "comptime-dangling-memref",
                        span,
                        (
                            "cannot materialize comptime value containing"
                            " pointer to freed or stack memory"
                        ),
                    )
                )
                return None
            if blob.kind == MemoryKind.stack:
                var allowed_self = (
                    cur == self_storage_blob
                    and cur == root_blob_idx
                    and self_storage_offset == 0
                )
                if not allowed_self:
                    diags.append(
                        PendingDiag(
                            "comptime-dangling-memref",
                            span,
                            (
                                "cannot materialize comptime value containing"
                                " pointer to freed or stack memory"
                            ),
                        )
                    )
                    return None
            for ri in range(len(blob.relocations)):
                var tgt = blob.relocations[ri].target_blob_idx
                if tgt not in visited:
                    work.append(tgt)
            ext_blobs.append(
                ExternalizedBlob(
                    orig_blob_idx=cur,
                    data=blob.data.copy(),
                    relocations=blob.relocations.copy(),
                    self_blob_idx=blob.self_blob_idx,
                )
            )

        return ExternalizedMemRef(root_blob_idx, root_offset, ext_blobs^)


def _flush_pending_diags(
    pending: List[PendingDiag],
    mut ctx: EvalContext,
    mut diag: DiagnosticEngine,
) -> DiagId:
    var first = DiagId.INVALID
    for i in range(len(pending)):
        var d = ctx._emit_diag(
            diag, pending[i].code, pending[i].span, pending[i].message
        )
        if not first.is_valid():
            first = d
    return first


def _origin_contains_comptime(
    origin_arena: OriginArena, start_oid: OriginId
) -> Bool:
    if not start_oid.is_valid() or Int(start_oid.raw) >= Int(
        origin_arena.count()
    ):
        return False
    var stack: List[OriginId] = [start_oid]
    var seen = Set[OriginId]()
    while len(stack) > 0:
        var cur = stack.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= Int(origin_arena.count())
            or cur in seen
        ):
            continue
        seen.add(cur)
        match origin_arena.get(cur):
            case .comptime_origin(_):
                return True
            case .origin_mut_cast(_, inner):
                stack.append(inner)
            case .origin_subtree(base, _):
                stack.append(base)
            case .origin_field(base, _, _, _):
                stack.append(base)
            case .origin_element(base, _, _):
                stack.append(base)
            case .interior_origin(base, _, _):
                stack.append(base)
            case .origin_union(span, _):
                var end = Int(span.start) + Int(span.count)
                if end <= len(origin_arena._union_id_pool):
                    for i in range(Int(span.start), end):
                        stack.append(origin_arena._union_id_pool[i])
            case _:
                pass
    return False


def _type_contains_comptime_origin(
    type_arena: TypeArena, origin_arena: OriginArena, start_tid: TypeId
) -> Bool:
    var empty_exprs = ParamExprStore()
    return _type_contains_comptime_origin(
        type_arena, origin_arena, empty_exprs, start_tid
    )


def _type_contains_comptime_origin(
    type_arena: TypeArena,
    origin_arena: OriginArena,
    expr_store: ParamExprStore,
    start_tid: TypeId,
) -> Bool:
    if not start_tid.is_valid() or Int(start_tid.raw) >= Int(
        type_arena.count()
    ):
        return False
    var type_stack: List[TypeId] = [start_tid]
    var expr_stack = List[ParamExprId]()
    var seen_types = Set[TypeId]()
    var seen_exprs = Set[ParamExprId]()
    while len(type_stack) > 0 or len(expr_stack) > 0:
        if len(type_stack) > 0:
            var cur = type_arena.resolve_canonical(type_stack.pop())
            if (
                not cur.is_valid()
                or Int(cur.raw) >= Int(type_arena.count())
                or cur in seen_types
            ):
                continue
            seen_types.add(cur)
            match type_arena.get(cur).kind:
                case .ref_type(inner, oid, _):
                    if _origin_contains_comptime(origin_arena, oid):
                        return True
                    type_stack.append(inner)
                case .ref_pack(pack_e, oid, _):
                    if _origin_contains_comptime(origin_arena, oid):
                        return True
                    expr_stack.append(pack_e)
                case .origin_type(m):
                    if case .parametric(pe) = m:
                        expr_stack.append(pe)
                case .pointer_type(inner, _, _) | .meta_type(
                    inner
                ) | .some_trait(inner) | .param_list_type(inner):
                    type_stack.append(inner)
                case .tuple_type(tspan):
                    var tv = type_arena.type_slice_view(tspan)
                    for i in range(len(tv)):
                        type_stack.append(tv[i])
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = type_arena.param_slice_view(pspan)
                    for i in range(len(pv)):
                        expr_stack.append(pv[i])
                case .fn_type(pspan, aspan, rtid, meta_idx):
                    type_stack.append(rtid)
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        type_stack.append(pv[i].type_id)
                        if pv[i].default_expr.is_valid():
                            expr_stack.append(pv[i].default_expr)
                    var av = type_arena.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        type_stack.append(av[i].type_id)
                        if av[i].default_expr.is_valid():
                            expr_stack.append(av[i].default_expr)
                    if type_arena.has_fn_metadata(meta_idx):
                        var fm = type_arena.fn_metadata(meta_idx)
                        if fm.error_type.is_valid():
                            type_stack.append(fm.error_type)
                        if not fm.capture_origins.is_empty():
                            var cv = type_arena.param_slice_view(
                                fm.capture_origins
                            )
                            for i in range(len(cv)):
                                expr_stack.append(cv[i])
                        if not fm.arg_attrs_span.is_empty():
                            var av2 = type_arena.param_slice_view(
                                fm.arg_attrs_span
                            )
                            for i in range(len(av2)):
                                expr_stack.append(av2[i])
                case .generator_type(pspan, btid, _):
                    type_stack.append(btid)
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        type_stack.append(pv[i].type_id)
                        if pv[i].default_expr.is_valid():
                            expr_stack.append(pv[i].default_expr)
                case .type_signature(pspan):
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        type_stack.append(pv[i].type_id)
                        if pv[i].default_expr.is_valid():
                            expr_stack.append(pv[i].default_expr)
                case .func_gen_type_builder(e0, e1, e2, e3, e4, e5):
                    expr_stack.append(e0)
                    expr_stack.append(e1)
                    expr_stack.append(e2)
                    expr_stack.append(e3)
                    expr_stack.append(e4)
                    expr_stack.append(e5)
                case .type_projection(base_tid, _, arg_eid):
                    type_stack.append(base_tid)
                    if arg_eid.is_valid():
                        expr_stack.append(arg_eid)
                case .kgen_struct_type(e0, e1, e2, _):
                    if e0.is_valid():
                        expr_stack.append(e0)
                    if e1.is_valid():
                        expr_stack.append(e1)
                    if e2.is_valid():
                        expr_stack.append(e2)
                case .simd_type(de, se):
                    expr_stack.append(de)
                    expr_stack.append(se)
                case .variant_type(e) | .untagged_union_type(
                    e
                ) | .pop_union_type(e):
                    expr_stack.append(e)
                case .pop_array_type(se, elt_tid):
                    expr_stack.append(se)
                    type_stack.append(elt_tid)
                case _:
                    pass
        else:
            var cur_e = expr_stack.pop()
            if (
                not cur_e.is_valid()
                or Int(cur_e.raw) >= len(expr_store.nodes)
                or cur_e in seen_exprs
            ):
                continue
            seen_exprs.add(cur_e)
            match expr_store.nodes[Int(cur_e.raw)]:
                case .value(pv):
                    match pv:
                        case .origin_val(oid):
                            if _origin_contains_comptime(origin_arena, oid):
                                return True
                        case .ref_pack_val(set_span, oid):
                            if _origin_contains_comptime(origin_arena, oid):
                                return True
                            var elems = origin_arena.snapshot_origin_set(
                                set_span
                            )
                            for i in range(len(elems)):
                                if _origin_contains_comptime(
                                    origin_arena, elems[i].origin
                                ):
                                    return True
                        case .origin_set_val(set_span):
                            var elems = origin_arena.snapshot_origin_set(
                                set_span
                            )
                            for i in range(len(elems)):
                                if _origin_contains_comptime(
                                    origin_arena, elems[i].origin
                                ):
                                    return True
                        case .type_val(tv) | .int_val(_, tv) | .bigint_val(
                            _, _, tv
                        ) | .float_val(_, tv) | .mem_ref_val(
                            _, tv
                        ) | .singleton_val(
                            tv
                        ):
                            type_stack.append(tv)
                        case .symbolic_param_expr(se):
                            expr_stack.append(se)
                        case .param_list_val(tv, sspan) | .struct_val(
                            tv, sspan
                        ) | .enum_val(tv, _, sspan) | .simd_val(sspan, tv):
                            type_stack.append(tv)
                            var args = expr_store._snapshot_args(sspan)
                            for i in range(len(args)):
                                expr_stack.append(args[i])
                        case .generator_val(_, sspan):
                            var args = expr_store._snapshot_args(sspan)
                            for i in range(len(args)):
                                expr_stack.append(args[i])
                        case _:
                            pass
                case .param_index_ref(_, _, ptid) | .param_decl_ref(_, ptid):
                    type_stack.append(ptid)
                case .quote_node(inner) | .origin_set_union(inner) | .unpacked(
                    inner
                ):
                    expr_stack.append(inner)
                case .param_op(_, args_span, rtid):
                    type_stack.append(rtid)
                    var args = expr_store._snapshot_args(args_span)
                    for i in range(len(args)):
                        expr_stack.append(args[i])
                case .param_identical(args_span):
                    var args = expr_store._snapshot_args(args_span)
                    for i in range(len(args)):
                        expr_stack.append(args[i])
                case .apply(fn_e, args_span, rtid):
                    expr_stack.append(fn_e)
                    type_stack.append(rtid)
                    var args = expr_store._snapshot_args(args_span)
                    for i in range(len(args)):
                        expr_stack.append(args[i])
                case .type_conforms_to_trait(te, _) | .upcast(
                    te, _
                ) | .downcast(te, _) | .is_refined_type(te, _):
                    expr_stack.append(te)
                case .type_param(t0, t1):
                    type_stack.append(t0)
                    type_stack.append(t1)
                case .origin_eq(oa, ob):
                    if _origin_contains_comptime(
                        origin_arena, oa
                    ) or _origin_contains_comptime(origin_arena, ob):
                        return True
                case .struct_extract(b, _, rtid) | .struct_extract_named(
                    b, _, rtid
                ) | .get_witness(b, _, _, rtid):
                    expr_stack.append(b)
                    type_stack.append(rtid)
                case .reflect_query(_, b, _, aux_e, rtid):
                    expr_stack.append(b)
                    if aux_e.is_valid():
                        expr_stack.append(aux_e)
                    type_stack.append(rtid)
                case .bind_params(fn_e, aspan, bspan):
                    expr_stack.append(fn_e)
                    var aargs = expr_store._snapshot_args(aspan)
                    for i in range(len(aargs)):
                        expr_stack.append(aargs[i])
                    var bargs = expr_store._snapshot_args(bspan)
                    for i in range(len(bargs)):
                        expr_stack.append(bargs[i])
                case .param_list_size(le):
                    expr_stack.append(le)
                case .param_list_get(le, ie, rtid):
                    expr_stack.append(le)
                    expr_stack.append(ie)
                    type_stack.append(rtid)
                case .param_list_tabulate(ce, me, rtid):
                    expr_stack.append(ce)
                    expr_stack.append(me)
                    type_stack.append(rtid)
                case .param_list_reduce(le, ie, me, rtid):
                    expr_stack.append(le)
                    expr_stack.append(ie)
                    expr_stack.append(me)
                    type_stack.append(rtid)
                case .param_list_concat(aspan, rtid):
                    type_stack.append(rtid)
                    var args = expr_store._snapshot_args(aspan)
                    for i in range(len(args)):
                        expr_stack.append(args[i])
    return False


def materialize_pvalue(
    pval: PValue,
    val_type: TypeId,
    is_explicit_materialize: Bool,
    is_implicitly_copyable: Bool,
    type_name: String,
    val_name: String,
    state: InterpreterState,
    self_storage_blob: UInt32,
    self_storage_offset: UInt64,
    mut ctx: EvalContext,
    type_arena: TypeArena,
    origin_arena: OriginArena,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    var empty_exprs = ParamExprStore()
    return materialize_pvalue(
        pval,
        val_type,
        is_explicit_materialize,
        is_implicitly_copyable,
        type_name,
        val_name,
        state,
        self_storage_blob,
        self_storage_offset,
        ctx,
        type_arena,
        origin_arena,
        empty_exprs,
        diag,
        span,
    )


def materialize_pvalue(
    pval: PValue,
    val_type: TypeId,
    is_explicit_materialize: Bool,
    is_implicitly_copyable: Bool,
    type_name: String,
    val_name: String,
    state: InterpreterState,
    self_storage_blob: UInt32,
    self_storage_offset: UInt64,
    mut ctx: EvalContext,
    type_arena: TypeArena,
    origin_arena: OriginArena,
    expr_store: ParamExprStore,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    """Comptime -> Runtime SSA materialization gate (03 §5.2):
    - Implicit materialization requires ImplicitlyCopyable (else [comptime-non-implicitly-copyable] + materialize[v]() note).
    - Explicit materialize[v]() succeeds on Movable & Deinitable values (e.g., materialize[PARSED_RES]()).
    - Rejects ComptimeOrigin with [comptime-unmaterializable-origin] recursively across composite PValues/Types.
    - Externalizes MemRefVal via InterpreterState.externalize_mem_ref recursively across composite PValues.
    """
    if case .error_pval(_) = pval:
        return EvalResult.ok(pval)
    if type_arena.is_error_type(val_type):
        if case .error_type(edid) = type_arena.get(val_type).kind:
            return EvalResult.failed(edid)

    if not is_explicit_materialize and not is_implicitly_copyable:
        var did = ctx._emit_diag(
            diag,
            "comptime-non-implicitly-copyable",
            span,
            String(
                "cannot materialize comptime value of type '",
                type_name,
                "' to runtime because it is not 'ImplicitlyCopyable'",
            ),
        )
        diag.add_note(
            did,
            span,
            String(
                "use 'materialize[",
                val_name,
                (
                    "]()' to explicitly materialize a single owned runtime"
                    " copy, or 'comptime(...)' in comptime position"
                ),
            ),
        )
        return EvalResult.failed(did)

    if _type_contains_comptime_origin(
        type_arena, origin_arena, expr_store, val_type
    ):
        var did = ctx._emit_diag(
            diag,
            "comptime-unmaterializable-origin",
            span,
            "value with comptime-only origin cannot be materialized to runtime",
        )
        return EvalResult.failed(did)

    var pval_stack: List[PValue] = [pval]
    var seen_exprs = Set[ParamExprId]()
    while len(pval_stack) > 0:
        var cur_pv = pval_stack.pop()
        match cur_pv:
            case .origin_val(oid):
                if _origin_contains_comptime(origin_arena, oid):
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-unmaterializable-origin",
                        span,
                        (
                            "value with comptime-only origin cannot be"
                            " materialized to runtime"
                        ),
                    )
                    return EvalResult.failed(did)
            case .ref_pack_val(set_span, oid):
                var has_co = _origin_contains_comptime(origin_arena, oid)
                if not has_co:
                    var elems = origin_arena.snapshot_origin_set(set_span)
                    for i in range(len(elems)):
                        if _origin_contains_comptime(
                            origin_arena, elems[i].origin
                        ):
                            has_co = True
                            break
                if has_co:
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-unmaterializable-origin",
                        span,
                        (
                            "value with comptime-only origin cannot be"
                            " materialized to runtime"
                        ),
                    )
                    return EvalResult.failed(did)
            case .origin_set_val(set_span):
                var elems = origin_arena.snapshot_origin_set(set_span)
                for i in range(len(elems)):
                    if _origin_contains_comptime(origin_arena, elems[i].origin):
                        var did = ctx._emit_diag(
                            diag,
                            "comptime-unmaterializable-origin",
                            span,
                            (
                                "value with comptime-only origin cannot be"
                                " materialized to runtime"
                            ),
                        )
                        return EvalResult.failed(did)
            case .type_val(tv):
                if _type_contains_comptime_origin(
                    type_arena, origin_arena, expr_store, tv
                ):
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-unmaterializable-origin",
                        span,
                        (
                            "value with comptime-only origin cannot be"
                            " materialized to runtime"
                        ),
                    )
                    return EvalResult.failed(did)
            case .mem_ref_val(blob_idx, m_tid):
                if _type_contains_comptime_origin(
                    type_arena, origin_arena, expr_store, m_tid
                ):
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-unmaterializable-origin",
                        span,
                        (
                            "value with comptime-only origin cannot be"
                            " materialized to runtime"
                        ),
                    )
                    return EvalResult.failed(did)
                if (blob_idx & UInt32(0x4000_0000)) != 0:
                    continue
                var pending = List[PendingDiag]()
                var ext_opt = state.externalize_mem_ref(
                    blob_idx,
                    0,
                    self_storage_blob,
                    self_storage_offset,
                    span,
                    pending,
                )
                if not ext_opt:
                    var did = _flush_pending_diags(pending, ctx, diag)
                    return EvalResult.failed(did)
            case .struct_val(sv_tid, fspan) | .enum_val(
                sv_tid, _, fspan
            ) | .param_list_val(sv_tid, fspan) | .simd_val(fspan, sv_tid):
                if _type_contains_comptime_origin(
                    type_arena, origin_arena, expr_store, sv_tid
                ):
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-unmaterializable-origin",
                        span,
                        (
                            "value with comptime-only origin cannot be"
                            " materialized to runtime"
                        ),
                    )
                    return EvalResult.failed(did)
                var fargs = expr_store._snapshot_args(fspan)
                for i in range(len(fargs)):
                    var fe = fargs[i]
                    if (
                        fe.is_valid()
                        and Int(fe.raw) < len(expr_store.nodes)
                        and not (fe in seen_exprs)
                    ):
                        seen_exprs.add(fe)
                        if case .value(fpv) = expr_store.nodes[Int(fe.raw)]:
                            pval_stack.append(fpv)
            case .generator_val(_, gspan):
                var gargs = expr_store._snapshot_args(gspan)
                for i in range(len(gargs)):
                    var ge = gargs[i]
                    if (
                        ge.is_valid()
                        and Int(ge.raw) < len(expr_store.nodes)
                        and not (ge in seen_exprs)
                    ):
                        seen_exprs.add(ge)
                        if case .value(gpv) = expr_store.nodes[Int(ge.raw)]:
                            pval_stack.append(gpv)
            case .symbolic_param_expr(se):
                if (
                    se.is_valid()
                    and Int(se.raw) < len(expr_store.nodes)
                    and not (se in seen_exprs)
                ):
                    seen_exprs.add(se)
                    if case .value(spv) = expr_store.nodes[Int(se.raw)]:
                        pval_stack.append(spv)
            case _:
                pass

    return EvalResult.ok(pval)
