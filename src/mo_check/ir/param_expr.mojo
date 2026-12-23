"""Comptime PValue, ParamOpCode, ReflectOpKind, ParamExprNode, Layer 1 ParamExprStore, and DAG tree size helper."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import Hashable, hash
from std.memory import bitcast
from std.os import abort
from std.sys.defines import get_defined_bool
from .ids import (
    DeclId,
    DiagId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TAG_BASE,
    TAG_MASK,
    TraitRefId,
    TypeId,
    make_tagged_raw,
)
from .types import TypeNode


union PValue(Equatable, Hashable, ImplicitlyCopyable):
    # Scalar & primitive compile-time values
    case int_val(Int64, TypeId)
    case bigint_val(SliceSpan, Bool, TypeId)
    case bool_val(Bool)
    case float_val(UInt64, TypeId)
    case simd_val(SliceSpan, TypeId)
    case string_val(UInt32)
    case dtype_val(UInt16)

    # First-class type & origin values
    case type_val(TypeId)
    case origin_val(OriginId)
    case origin_set_val(SliceSpan)

    # Composite parameter values
    case param_list_val(TypeId, SliceSpan)
    case struct_val(TypeId, SliceSpan)
    case enum_val(TypeId, UInt32, SliceSpan)
    case ref_pack_val(SliceSpan, OriginId)

    # Callables, generators & compile-time memory
    case generator_val(DeclId, SliceSpan)
    case mem_ref_val(UInt32, TypeId)

    # Symbolic / unevaluated parameter expression DAG
    case symbolic_param_expr(ParamExprId)

    # Unit / special & target constants
    case none_val()
    case singleton_val(TypeId)
    case ellipsis_val()
    case target_val(UInt32)
    case build_info_val(UInt32)

    # Strictly post-diagnostic poison sentinel (Rule E1)
    case error_pval(DiagId)


enum ParamOpCode(Equatable, Hashable, ImplicitlyCopyable, Writable):
    # Arithmetic, bitwise & logical ops (#kgen.param.expr<POC, ...>)
    case add
    case add_no_wrap
    case sub
    case sub_no_wrap
    case mul
    case mul_no_wrap
    case min
    case max
    case div
    case div_s
    case div_u
    case mod
    case floordiv
    case ceildiv
    case ceil_div_s
    case ceil_div_u
    case floor_div_s
    case rem_s
    case rem_u
    case bit_and
    case bit_or
    case bit_xor
    case shl
    case shr
    case eq
    case ne
    case lt
    case le
    case gt
    case ge
    case lt_u
    case le_u
    case gt_u
    case ge_u
    case logical_and
    case logical_or
    case logical_not
    case neg
    case select
    # Target, environment, layout & string/ptr ops
    case current_target
    case target_has_feature
    case target_get_field
    case accelerator_arch
    case cross_compilation
    case get_env
    case get_sizeof
    case get_alignof
    case apply
    case apply_result_slot
    case rebind
    case ptr_bitcast
    case load_from_mem
    case variadic_ptr_map
    case variadic_ptrremove_map
    case attr_to_str
    case data_to_str
    case string_address
    case str_concat
    case function_get_arg_types
    case float_literal_isa
    case enclosing_struct_ctx


enum ReflectOpKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case type_name
    case base_type_name
    case struct_field_types
    case struct_field_names
    case struct_field_index_by_name
    case struct_field_type_by_name
    case struct_field_offset_by_index
    case struct_field_offset_by_name
    case is_struct_type
    case fn_is_c_abi
    case fn_param_count
    case fn_param_names
    case fn_is_raising
    case num_annotations
    case annotation_value
    case annotation_type
    case linkage_name
    case source_name


union ParamExprNode(Equatable, Hashable, ImplicitlyCopyable):
    case value(PValue)
    case param_index_ref(UInt16, UInt16, TypeId)
    case param_decl_ref(DeclId, TypeId)
    case quote_node(ParamExprId)
    case param_op(ParamOpCode, SliceSpan, TypeId)
    case param_identical(SliceSpan)
    case type_conforms_to_trait(ParamExprId, TraitRefId)
    case upcast(ParamExprId, TraitRefId)
    case downcast(ParamExprId, TraitRefId)
    case type_param(TypeId, TypeId)
    case origin_eq(OriginId, OriginId)
    case origin_set_union(ParamExprId)
    case unpacked(ParamExprId)
    case is_refined_type(ParamExprId, TraitRefId)
    case apply(ParamExprId, SliceSpan, TypeId)
    case struct_extract(ParamExprId, UInt32, TypeId)
    case struct_extract_named(ParamExprId, UInt32, TypeId)
    case get_witness(ParamExprId, TraitRefId, DeclId, TypeId)
    case bind_params(ParamExprId, SliceSpan, SliceSpan)
    case param_list_concat(SliceSpan, TypeId)
    case param_list_size(ParamExprId)
    case param_list_get(ParamExprId, ParamExprId, TypeId)
    case param_list_tabulate(ParamExprId, ParamExprId, TypeId)
    case param_list_reduce(ParamExprId, ParamExprId, ParamExprId, TypeId)
    case reflect_query(ReflectOpKind, ParamExprId, UInt32, ParamExprId, TypeId)


comptime INT64_MIN_VAL: Int64 = Int64(-9223372036854775807) - 1
comptime INT64_MAX_VAL: Int64 = 9223372036854775807
comptime CANONICAL_NAN_BITS: UInt64 = 0x7FF8_0000_0000_0000
comptime MAX_SOP_TERMS: Int = 64


def _canonicalize_float64_bits(bits: UInt64) -> UInt64:
    comptime EXP_MASK: UInt64 = 0x7FF0_0000_0000_0000
    comptime MANT_MASK: UInt64 = 0x000F_FFFF_FFFF_FFFF
    if (bits & EXP_MASK) == EXP_MASK and (bits & MANT_MASK) != 0:
        return CANONICAL_NAN_BITS
    return bits


def _checked_neg(a: Int64) -> Optional[Int64]:
    if a == INT64_MIN_VAL:
        return None
    return -a


def _checked_add(a: Int64, b: Int64) -> Optional[Int64]:
    if b > 0 and a > INT64_MAX_VAL - b:
        return None
    if b < 0 and a < INT64_MIN_VAL - b:
        return None
    return a + b


def _checked_sub(a: Int64, b: Int64) -> Optional[Int64]:
    if b < 0 and a > INT64_MAX_VAL + b:
        return None
    if b > 0 and a < INT64_MIN_VAL + b:
        return None
    return a - b


def _checked_mul(a: Int64, b: Int64) -> Optional[Int64]:
    if a == 0 or b == 0:
        return Int64(0)
    var neg = (a < 0) != (b < 0)
    var ua = UInt64(INT64_MAX_VAL) + 1 if a == INT64_MIN_VAL else UInt64(
        -a if a < 0 else a
    )
    var ub = UInt64(INT64_MAX_VAL) + 1 if b == INT64_MIN_VAL else UInt64(
        -b if b < 0 else b
    )
    var limit = UInt64(INT64_MAX_VAL) + (UInt64(1) if neg else UInt64(0))
    if ua > limit // ub:
        return None
    var prod = ua * ub
    if neg:
        if prod == UInt64(INT64_MAX_VAL) + 1:
            return INT64_MIN_VAL
        return -Int64(prod)
    return Int64(prod)


def _checked_floordiv(a: Int64, b: Int64) -> Optional[Int64]:
    if b == 0:
        return None
    if a == INT64_MIN_VAL and b == -1:
        return None
    return a // b


def _checked_mod(a: Int64, b: Int64) -> Optional[Int64]:
    if b == 0:
        return None
    if a == INT64_MIN_VAL and b == -1:
        return Int64(0)
    return a % b


def _checked_rem_s(a: Int64, b: Int64) -> Optional[Int64]:
    """C/LLVM signed truncating remainder (srem); sign matches dividend `a`."""
    if b == 0:
        return None
    if a == INT64_MIN_VAL and b == -1:
        return Int64(0)
    var ua = UInt64(INT64_MAX_VAL) + 1 if a == INT64_MIN_VAL else UInt64(
        -a if a < 0 else a
    )
    var ub = UInt64(INT64_MAX_VAL) + 1 if b == INT64_MIN_VAL else UInt64(
        -b if b < 0 else b
    )
    var r = ua % ub
    if r == 0:
        return Int64(0)
    return -Int64(r) if a < 0 else Int64(r)


def _checked_div_s(a: Int64, b: Int64) -> Optional[Int64]:
    """C/LLVM signed truncating division (sdiv)."""
    if b == 0:
        return None
    if a == INT64_MIN_VAL and b == -1:
        return None
    var neg = (a < 0) != (b < 0)
    var ua = UInt64(INT64_MAX_VAL) + 1 if a == INT64_MIN_VAL else UInt64(
        -a if a < 0 else a
    )
    var ub = UInt64(INT64_MAX_VAL) + 1 if b == INT64_MIN_VAL else UInt64(
        -b if b < 0 else b
    )
    var q = ua // ub
    if q == 0:
        return Int64(0)
    if neg:
        if q == UInt64(INT64_MAX_VAL) + 1:
            return INT64_MIN_VAL
        return -Int64(q)
    return Int64(q)


def _checked_div_u(a: Int64, b: Int64) -> Optional[Int64]:
    """Unsigned UInt64 division; stays symbolic if result exceeds INT64_MAX."""
    if b == 0:
        return None
    var q = UInt64(a) // UInt64(b)
    if q > UInt64(INT64_MAX_VAL):
        return None
    return Int64(q)


def _checked_rem_u(a: Int64, b: Int64) -> Optional[Int64]:
    """Unsigned UInt64 remainder; stays symbolic if result exceeds INT64_MAX."""
    if b == 0:
        return None
    var r = UInt64(a) % UInt64(b)
    if r > UInt64(INT64_MAX_VAL):
        return None
    return Int64(r)


def _checked_ceildiv(a: Int64, b: Int64) -> Optional[Int64]:
    if b == 0:
        return None
    if a == INT64_MIN_VAL and b == -1:
        return None
    var q = a // b
    var r = a % b
    if r != 0:
        if q == INT64_MAX_VAL:
            return None
        return q + 1
    return q


def _checked_ceil_div_u(a: Int64, b: Int64) -> Optional[Int64]:
    """Unsigned UInt64 ceiling division; stays symbolic if result > INT64_MAX.
    """
    if b == 0:
        return None
    var ua = UInt64(a)
    var ub = UInt64(b)
    var q = ua // ub
    var r = ua % ub
    var res = q + (UInt64(1) if r != 0 else UInt64(0))
    if res > UInt64(INT64_MAX_VAL):
        return None
    return Int64(res)


@fieldwise_init
struct _SopTerm(Equatable, TrivialRegisterPassable):
    var coeff: Int64
    var base: ParamExprId  # ParamExprId.INVALID represents constant term


struct ParamExprStore(Movable):
    """Layer 1 hash-consed ParamExprNode + SliceSpan arena with canonical SOP folding.
    """

    var nodes: List[ParamExprNode]
    var _intern: Dict[ParamExprNode, ParamExprId]
    var arg_pool: List[ParamExprId]
    var _arg_buckets: Dict[UInt64, List[SliceSpan]]
    var bigint_limb_pool: List[UInt32]
    var _bigint_limb_buckets: Dict[UInt64, List[SliceSpan]]
    var inline_generator_exprs: Set[ParamExprId]
    var _may_be_float_pids: Set[ParamExprId]
    var _may_be_float_tids: Set[TypeId]
    var _float_literal_tids: Set[TypeId]
    var _std_bool_tids: Set[TypeId]
    var _unsigned_int_tids: Set[TypeId]
    var has_internal_error: Bool
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self.nodes = List[ParamExprNode]()
        self._intern = Dict[ParamExprNode, ParamExprId]()
        self.arg_pool = List[ParamExprId]()
        self._arg_buckets = Dict[UInt64, List[SliceSpan]]()
        self.bigint_limb_pool = List[UInt32]()
        self._bigint_limb_buckets = Dict[UInt64, List[SliceSpan]]()
        self.inline_generator_exprs = Set[ParamExprId]()
        self._may_be_float_pids = Set[ParamExprId]()
        self._may_be_float_tids = Set[TypeId]()
        self._float_literal_tids = Set[TypeId]()
        self._std_bool_tids = Set[TypeId]()
        self._unsigned_int_tids = Set[TypeId]()
        self.has_internal_error = False
        self.tier_tag = tier_tag & TAG_MASK

    def mark_unsigned_int_type(mut self, tid: TypeId):
        if tid.is_valid():
            self._unsigned_int_tids.add(tid)

    def mark_std_bool_type(mut self, tid: TypeId):
        if tid.is_valid():
            self._std_bool_tids.add(tid)

    def mark_may_be_float(mut self, pid: ParamExprId):
        if pid.is_valid():
            self._may_be_float_pids.add(pid)

    def mark_may_be_float_type(mut self, tid: TypeId):
        if tid.is_valid():
            self._may_be_float_tids.add(tid)

    def mark_float_literal_type(mut self, tid: TypeId):
        if tid.is_valid():
            self._may_be_float_tids.add(tid)
            self._float_literal_tids.add(tid)

    @staticmethod
    def _hash_slice(elems: ImmSpan[ParamExprId, _]) -> UInt64:
        var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
        for i in range(len(elems)):
            h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
        return h

    @staticmethod
    def _hash_u32_slice(elems: ImmSpan[UInt32, _]) -> UInt64:
        var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
        for i in range(len(elems)):
            h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
        return h

    def count(self) -> UInt32:
        return UInt32(len(self.nodes))

    def is_valid_id(self, pid: ParamExprId) -> Bool:
        return (
            pid.is_valid()
            and pid.tier_tag() == self.tier_tag
            and Int(pid.local_index()) < len(self.nodes)
        )

    def get(
        ref self, pid: ParamExprId
    ) -> ref[
        List[ParamExprNode]._InteriorOrigin[origin_of(self.nodes)]
    ] ParamExprNode:
        return self.nodes[Int(pid.local_index())]

    def args_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        ParamExprId, List[ParamExprId]._InteriorOrigin[origin_of(self.arg_pool)]
    ]:
        return span.view(ImmSpan(self.arg_pool))

    def bigint_limbs_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        UInt32, List[UInt32]._InteriorOrigin[origin_of(self.bigint_limb_pool)]
    ]:
        return span.view(ImmSpan(self.bigint_limb_pool))

    def _snapshot_args(self, span: SliceSpan) -> List[ParamExprId]:
        var out = List[ParamExprId]()
        var end = Int(span.local_start()) + Int(span.count)
        if span.is_empty() or end > len(self.arg_pool):
            return out^
        var view = span.view(ImmSpan(self.arg_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def intern(mut self, node: ParamExprNode) -> ParamExprId:
        var eff_node = node
        if case .value(pv) = eff_node:
            if case .error_pval(diag_id) = pv:
                if not diag_id.is_valid():
                    comptime if get_defined_bool[
                        "MO_CHECK_STRICT_INVARIANTS", True
                    ]():
                        abort(
                            "PValue.error_pval requires a valid emitted DiagId"
                            " (Rule E1)"
                        )
                    else:
                        self.has_internal_error = True
                        eff_node = ParamExprNode.value(
                            PValue.error_pval(DiagId.INTERNAL_FALLBACK)
                        )
        if case .some(existing) = self._intern.find(eff_node):
            return existing
        var pid = ParamExprId(
            make_tagged_raw(self.tier_tag, UInt32(len(self.nodes)))
        )
        self.nodes.append(eff_node)
        self._intern[eff_node] = pid
        return pid

    def find_interned(self, node: ParamExprNode) -> ParamExprId:
        if case .some(existing) = self._intern.find(node):
            return existing
        return ParamExprId.INVALID

    def find_type(self, tid: TypeId) -> ParamExprId:
        return self.find_interned(ParamExprNode.value(PValue.type_val(tid)))

    def find_args(self, elems: ImmSpan[ParamExprId, _]) -> Optional[SliceSpan]:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = Self._hash_slice(elems)
        if case .some(bucket) = self._arg_buckets.find(h):
            var pool_span = ImmSpan(self.arg_pool)
            for i in range(len(bucket)):
                var existing = bucket[i]
                if existing.count != UInt32(len(elems)):
                    continue
                var view = existing.view(pool_span)
                var same = True
                for j in range(len(elems)):
                    if view[j] != elems[j]:
                        same = False
                        break
                if same:
                    return existing
        return None

    def intern_node(mut self, node: ParamExprNode) -> ParamExprId:
        return self.intern(node)

    def push_args(mut self, elems: ImmSpan[ParamExprId, _]) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = Self._hash_slice(elems)
        var pool_span = ImmSpan(self.arg_pool)
        ref bucket = self._arg_buckets.setdefault(h, List[SliceSpan]())
        for i in range(len(bucket)):
            var existing = bucket[i]
            if existing.count != UInt32(len(elems)):
                continue
            var view = existing.view(pool_span)
            var same = True
            for j in range(len(elems)):
                if view[j] != elems[j]:
                    same = False
                    break
            if same:
                return existing
        var start = make_tagged_raw(self.tier_tag, UInt32(len(self.arg_pool)))
        for i in range(len(elems)):
            self.arg_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def intern_args(mut self, elems: ImmSpan[ParamExprId, _]) -> SliceSpan:
        return self.push_args(elems)

    def push_bigint_limbs(mut self, limbs: ImmSpan[UInt32, _]) -> SliceSpan:
        if len(limbs) == 0:
            return SliceSpan.EMPTY
        var h = Self._hash_u32_slice(limbs)
        var pool_span = ImmSpan(self.bigint_limb_pool)
        ref bucket = self._bigint_limb_buckets.setdefault(h, List[SliceSpan]())
        for i in range(len(bucket)):
            var existing = bucket[i]
            if existing.count != UInt32(len(limbs)):
                continue
            var view = existing.view(pool_span)
            var same = True
            for j in range(len(limbs)):
                if view[j] != limbs[j]:
                    same = False
                    break
            if same:
                return existing
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self.bigint_limb_pool))
        )
        for i in range(len(limbs)):
            self.bigint_limb_pool.append(limbs[i])
        var span = SliceSpan(start, UInt32(len(limbs)))
        bucket.append(span)
        return span

    def make_error_pval(mut self, diag_id: DiagId) -> ParamExprId:
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort(
                    "ParamExprStore.make_error_pval requires a valid emitted"
                    " DiagId (Rule E1)"
                )
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        return self.intern(ParamExprNode.value(PValue.error_pval(eff_diag)))

    def make_int(mut self, val: Int64, tid: TypeId) -> ParamExprId:
        return self.intern(ParamExprNode.value(PValue.int_val(val, tid)))

    def make_bool(mut self, val: Bool) -> ParamExprId:
        return self.intern(ParamExprNode.value(PValue.bool_val(val)))

    def make_float(mut self, bits: UInt64, tid: TypeId) -> ParamExprId:
        return self.intern(
            ParamExprNode.value(
                PValue.float_val(_canonicalize_float64_bits(bits), tid)
            )
        )

    def make_type(mut self, tid: TypeId) -> ParamExprId:
        return self.intern(ParamExprNode.value(PValue.type_val(tid)))

    def make_enclosing_struct_ctx(mut self, outer_tid: TypeId) -> ParamExprId:
        var t_pe = self.make_type(outer_tid)
        var args: List[ParamExprId] = [t_pe]
        var sp = self.push_args(ImmSpan(args))
        return self.intern(
            ParamExprNode.param_op(
                ParamOpCode.enclosing_struct_ctx, sp, TypeId.INVALID
            )
        )

    def _is_valid_id(self, pid: ParamExprId) -> Bool:
        return self.is_valid_id(pid)

    def _is_error_pid(self, pid: ParamExprId) -> Bool:
        if not self._is_valid_id(pid):
            return False
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            if case .error_pval(_) = pv:
                return True
        return False

    def _as_int_val(self, pid: ParamExprId) -> Optional[Tuple[Int64, TypeId]]:
        if not self._is_valid_id(pid):
            return None
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            if case .int_val(v, tid) = pv:
                return (v, tid)
        return None

    def _as_bool_val(self, pid: ParamExprId) -> Optional[Bool]:
        if not self._is_valid_id(pid):
            return None
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            if case .bool_val(b) = pv:
                return b
            if case .struct_val(sv_tid, fspan) = pv:
                if (
                    sv_tid in self._std_bool_tids
                    and fspan.count == 1
                    and Int(fspan.local_start()) < len(self.arg_pool)
                ):
                    var fp = self.arg_pool[Int(fspan.local_start())]
                    if self._is_valid_id(fp):
                        if case .value(.bool_val(fb)) = self.nodes[
                            Int(fp.local_index())
                        ]:
                            return fb
        return None

    def _as_float_val(
        self, pid: ParamExprId
    ) -> Optional[Tuple[UInt64, TypeId]]:
        if not self._is_valid_id(pid):
            return None
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            if case .float_val(bits, tid) = pv:
                return (bits, tid)
        return None

    def _as_dtype_val(self, pid: ParamExprId) -> Optional[UInt16]:
        if not self._is_valid_id(pid):
            return None
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            if case .dtype_val(dt) = pv:
                return dt
        return None

    def _as_string_val(self, pid: ParamExprId) -> Optional[UInt32]:
        if not self._is_valid_id(pid):
            return None
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            if case .string_val(sym) = pv:
                return sym
        return None

    def _may_be_float(self, pid: ParamExprId) -> Bool:
        if not self._is_valid_id(pid):
            return False
        if pid in self._may_be_float_pids:
            return True
        match self.nodes[Int(pid.local_index())]:
            case .value(pv):
                match pv:
                    case .float_val(_, _):
                        return True
                    case .simd_val(_, tid):
                        if tid in self._may_be_float_tids:
                            return True
                        pass
                    case .int_val(_, tid):
                        return tid in self._may_be_float_tids
                    case (
                        .struct_val(_, _)
                        | .enum_val(_, _, _)
                        | .param_list_val(_, _)
                        | .symbolic_param_expr(_)
                    ):
                        pass
                    case _:
                        return False
            case (
                .param_op(_, _, _)
                | .quote_node(_)
                | .apply(_, _, _)
                | .struct_extract(_, _, _)
                | .struct_extract_named(_, _, _)
            ):
                pass
            case .param_decl_ref(_, tid) | .param_index_ref(_, _, tid):
                return tid in self._may_be_float_tids
            case _:
                return False

        var stack = List[ParamExprId]()
        var seen = Set[ParamExprId]()
        stack.append(pid)
        var steps = 0
        while len(stack) > 0 and steps < 64:
            var cur = stack.pop()
            if not self._is_valid_id(cur) or cur in seen:
                continue
            if cur in self._may_be_float_pids:
                return True
            seen.add(cur)
            steps += 1
            match self.nodes[Int(cur.local_index())]:
                case .value(pv):
                    match pv:
                        case .float_val(_, _):
                            return True
                        case .simd_val(fspan, tid):
                            if tid in self._may_be_float_tids:
                                return True
                            var end = Int(fspan.local_start()) + Int(
                                fspan.count
                            )
                            if not fspan.is_empty() and end <= len(
                                self.arg_pool
                            ):
                                var view = fspan.view(ImmSpan(self.arg_pool))
                                for i in range(len(view)):
                                    stack.append(view[i])
                        case .int_val(_, tid):
                            if tid in self._may_be_float_tids:
                                return True
                        case .struct_val(tid, fspan) | .enum_val(tid, _, fspan):
                            if tid in self._may_be_float_tids:
                                return True
                            var end = Int(fspan.local_start()) + Int(
                                fspan.count
                            )
                            if not fspan.is_empty() and end <= len(
                                self.arg_pool
                            ):
                                var view = fspan.view(ImmSpan(self.arg_pool))
                                for i in range(len(view)):
                                    stack.append(view[i])
                        case .param_list_val(tid, fspan):
                            if tid in self._may_be_float_tids:
                                return True
                            var end = Int(fspan.local_start()) + Int(
                                fspan.count
                            )
                            if not fspan.is_empty() and end <= len(
                                self.arg_pool
                            ):
                                var view = fspan.view(ImmSpan(self.arg_pool))
                                for i in range(len(view)):
                                    stack.append(view[i])
                        case .symbolic_param_expr(se):
                            stack.append(se)
                        case _:
                            pass
                case .quote_node(inner):
                    stack.append(inner)
                case .param_decl_ref(_, tid) | .param_index_ref(_, _, tid):
                    if tid in self._may_be_float_tids:
                        return True
                case .param_op(_, span, tid):
                    if tid in self._may_be_float_tids:
                        return True
                    var end = Int(span.local_start()) + Int(span.count)
                    if not span.is_empty() and end <= len(self.arg_pool):
                        var view = span.view(ImmSpan(self.arg_pool))
                        for i in range(len(view)):
                            stack.append(view[i])
                case .apply(fn_e, span, tid):
                    if tid in self._may_be_float_tids:
                        return True
                    stack.append(fn_e)
                    var end = Int(span.local_start()) + Int(span.count)
                    if not span.is_empty() and end <= len(self.arg_pool):
                        var view = span.view(ImmSpan(self.arg_pool))
                        for i in range(len(view)):
                            stack.append(view[i])
                case .struct_extract(base, _, tid) | .struct_extract_named(
                    base, _, tid
                ):
                    if tid in self._may_be_float_tids:
                        return True
                    stack.append(base)
                case _:
                    pass
        if len(stack) > 0:
            return True
        return False

    def _is_concrete_non_symbolic_for_identical(self, pid: ParamExprId) -> Bool:
        if not self._is_valid_id(pid):
            return False
        if case .value(pv) = self.nodes[Int(pid.local_index())]:
            match pv:
                case (
                    .int_val(_, _)
                    | .bool_val(_)
                    | .dtype_val(_)
                    | .string_val(_)
                ):
                    return True
                case _:
                    return False
        return False

    def _raw_param_op(
        mut self, op: ParamOpCode, args: List[ParamExprId], result_tid: TypeId
    ) -> ParamExprId:
        var span = self.push_args(ImmSpan(args))
        return self.intern(ParamExprNode.param_op(op, span, result_tid))

    def _collect_sop_terms(
        self,
        pid: ParamExprId,
        scale: Int64,
        mut terms: List[_SopTerm],
        mut const_tail: Int64,
    ) -> Bool:
        if not self._is_valid_id(pid):
            return False
        if len(terms) > MAX_SOP_TERMS:
            return False
        match self.nodes[Int(pid.local_index())]:
            case .value(pv):
                if case .int_val(v, _) = pv:
                    if case .some(prod) = _checked_mul(v, scale):
                        if case .some(sum) = _checked_add(const_tail, prod):
                            const_tail = sum
                            return True
                    return False
            case .param_op(op, span, _):
                if op == ParamOpCode.add or op == ParamOpCode.add_no_wrap:
                    var args = self._snapshot_args(span)
                    if len(args) == 2:
                        if not self._collect_sop_terms(
                            args[0], scale, terms, const_tail
                        ):
                            return False
                        return self._collect_sop_terms(
                            args[1], scale, terms, const_tail
                        )
                elif op == ParamOpCode.sub or op == ParamOpCode.sub_no_wrap:
                    var args = self._snapshot_args(span)
                    if len(args) == 2:
                        if case .some(neg_scale) = _checked_neg(scale):
                            if not self._collect_sop_terms(
                                args[0], scale, terms, const_tail
                            ):
                                return False
                            return self._collect_sop_terms(
                                args[1], neg_scale, terms, const_tail
                            )
                        return False
                elif op == ParamOpCode.neg:
                    var args = self._snapshot_args(span)
                    if len(args) == 1:
                        if case .some(neg_scale) = _checked_neg(scale):
                            return self._collect_sop_terms(
                                args[0], neg_scale, terms, const_tail
                            )
                        return False
                elif op == ParamOpCode.mul or op == ParamOpCode.mul_no_wrap:
                    var args = self._snapshot_args(span)
                    if len(args) == 2:
                        if case .some(iv0) = self._as_int_val(args[0]):
                            if case .some(new_scale) = _checked_mul(
                                scale, iv0[0]
                            ):
                                return self._collect_sop_terms(
                                    args[1], new_scale, terms, const_tail
                                )
                            return False
                        if case .some(iv1) = self._as_int_val(args[1]):
                            if case .some(new_scale) = _checked_mul(
                                scale, iv1[0]
                            ):
                                return self._collect_sop_terms(
                                    args[0], new_scale, terms, const_tail
                                )
                            return False
            case _:
                pass

        if scale != 0:
            terms.append(_SopTerm(scale, pid))
        return len(terms) <= MAX_SOP_TERMS

    def _emit_sop(
        mut self,
        terms: List[_SopTerm],
        const_tail: Int64,
        result_tid: TypeId,
    ) -> Optional[ParamExprId]:
        # Merge like bases
        var merged = List[_SopTerm]()
        for i in range(len(terms)):
            var t = terms[i]
            if t.coeff == 0:
                continue
            var found = False
            for j in range(len(merged)):
                if merged[j].base == t.base:
                    if case .some(sum_c) = _checked_add(
                        merged[j].coeff, t.coeff
                    ):
                        merged[j].coeff = sum_c
                        found = True
                        break
                    else:
                        return None
            if not found:
                merged.append(t)

        var nonzero = List[_SopTerm]()
        for i in range(len(merged)):
            if merged[i].coeff != 0:
                nonzero.append(merged[i])

        if len(nonzero) == 0:
            return self.make_int(const_tail, result_tid)

        # Sort canonically by base.raw ascending
        for i in range(1, len(nonzero)):
            var key = nonzero[i]
            var j = i
            while j > 0 and nonzero[j - 1].base.raw > key.base.raw:
                nonzero[j] = nonzero[j - 1]
                j -= 1
            nonzero[j] = key

        # Build each scaled term node
        var term_pids = List[ParamExprId]()
        for i in range(len(nonzero)):
            var c = nonzero[i].coeff
            var b = nonzero[i].base
            if c == 1:
                term_pids.append(b)
            elif c == -1:
                var neg_args: List[ParamExprId] = [b]
                term_pids.append(
                    self._raw_param_op(ParamOpCode.neg, neg_args, result_tid)
                )
            else:
                var k_pid = self.make_int(c, result_tid)
                var mul_args: List[ParamExprId] = [k_pid, b]
                term_pids.append(
                    self._raw_param_op(ParamOpCode.mul, mul_args, result_tid)
                )

        if const_tail != 0:
            term_pids.append(self.make_int(const_tail, result_tid))

        var acc = term_pids[0]
        for i in range(1, len(term_pids)):
            var add_args: List[ParamExprId] = [acc, term_pids[i]]
            acc = self._raw_param_op(ParamOpCode.add, add_args, result_tid)
        return acc

    def _simplify_add(
        mut self, lhs: ParamExprId, rhs: ParamExprId, result_tid: TypeId
    ) -> ParamExprId:
        var terms = List[_SopTerm]()
        var const_tail: Int64 = 0
        if self._collect_sop_terms(lhs, 1, terms, const_tail):
            if self._collect_sop_terms(rhs, 1, terms, const_tail):
                if case .some(res) = self._emit_sop(
                    terms, const_tail, result_tid
                ):
                    return res
        var raw_args: List[ParamExprId] = [lhs, rhs]
        return self._raw_param_op(ParamOpCode.add, raw_args, result_tid)

    def _simplify_neg(
        mut self, arg: ParamExprId, result_tid: TypeId
    ) -> ParamExprId:
        if case .some(fb) = self._as_float_val(arg):
            var neg_f = -bitcast[.float64](fb[0])
            return self.intern(
                ParamExprNode.value(
                    PValue.float_val(bitcast[.uint64](neg_f), fb[1])
                )
            )
        var terms = List[_SopTerm]()
        var const_tail: Int64 = 0
        if self._collect_sop_terms(arg, -1, terms, const_tail):
            if case .some(res) = self._emit_sop(terms, const_tail, result_tid):
                return res
        var raw_args: List[ParamExprId] = [arg]
        return self._raw_param_op(ParamOpCode.neg, raw_args, result_tid)

    def _simplify_mul(
        mut self, lhs: ParamExprId, rhs: ParamExprId, result_tid: TypeId
    ) -> ParamExprId:
        if case .some(iv0) = self._as_int_val(lhs):
            if iv0[0] == 0:
                return self.make_int(0, result_tid)
            if iv0[0] == 1:
                return rhs
        if case .some(iv1) = self._as_int_val(rhs):
            if iv1[0] == 0:
                return self.make_int(0, result_tid)
            if iv1[0] == 1:
                return lhs

        var l_terms = List[_SopTerm]()
        var l_const: Int64 = 0
        var r_terms = List[_SopTerm]()
        var r_const: Int64 = 0
        var ok_l = self._collect_sop_terms(lhs, 1, l_terms, l_const)
        var ok_r = self._collect_sop_terms(rhs, 1, r_terms, r_const)
        if ok_l and ok_r:
            var l_is_const = len(l_terms) == 0
            var r_is_const = len(r_terms) == 0
            if l_is_const and r_is_const:
                if case .some(prod) = _checked_mul(l_const, r_const):
                    return self.make_int(prod, result_tid)
            elif l_is_const:
                var scaled = List[_SopTerm]()
                for i in range(len(r_terms)):
                    if case .some(c) = _checked_mul(r_terms[i].coeff, l_const):
                        scaled.append(_SopTerm(c, r_terms[i].base))
                    else:
                        var raw_args: List[ParamExprId] = [lhs, rhs]
                        return self._raw_param_op(
                            ParamOpCode.mul, raw_args, result_tid
                        )
                if case .some(new_c) = _checked_mul(r_const, l_const):
                    if case .some(res) = self._emit_sop(
                        scaled, new_c, result_tid
                    ):
                        return res
            elif r_is_const:
                var scaled = List[_SopTerm]()
                for i in range(len(l_terms)):
                    if case .some(c) = _checked_mul(l_terms[i].coeff, r_const):
                        scaled.append(_SopTerm(c, l_terms[i].base))
                    else:
                        var raw_args: List[ParamExprId] = [lhs, rhs]
                        return self._raw_param_op(
                            ParamOpCode.mul, raw_args, result_tid
                        )
                if case .some(new_c) = _checked_mul(l_const, r_const):
                    if case .some(res) = self._emit_sop(
                        scaled, new_c, result_tid
                    ):
                        return res
            else:
                # Symbolic * symbolic: distribute if total term count stays bounded
                var l_count = len(l_terms) + (1 if l_const != 0 else 0)
                var r_count = len(r_terms) + (1 if r_const != 0 else 0)
                if l_count * r_count <= MAX_SOP_TERMS:
                    var out_terms = List[_SopTerm]()
                    var out_const: Int64 = 0
                    if l_const != 0 and r_const != 0:
                        if case .some(cc) = _checked_mul(l_const, r_const):
                            out_const = cc
                        else:
                            var raw_args: List[ParamExprId] = [lhs, rhs]
                            return self._raw_param_op(
                                ParamOpCode.mul, raw_args, result_tid
                            )
                    if l_const != 0:
                        for j in range(len(r_terms)):
                            if case .some(c) = _checked_mul(
                                l_const, r_terms[j].coeff
                            ):
                                out_terms.append(_SopTerm(c, r_terms[j].base))
                            else:
                                var raw_args: List[ParamExprId] = [lhs, rhs]
                                return self._raw_param_op(
                                    ParamOpCode.mul, raw_args, result_tid
                                )
                    if r_const != 0:
                        for i in range(len(l_terms)):
                            if case .some(c) = _checked_mul(
                                l_terms[i].coeff, r_const
                            ):
                                out_terms.append(_SopTerm(c, l_terms[i].base))
                            else:
                                var raw_args: List[ParamExprId] = [lhs, rhs]
                                return self._raw_param_op(
                                    ParamOpCode.mul, raw_args, result_tid
                                )
                    for i in range(len(l_terms)):
                        for j in range(len(r_terms)):
                            if case .some(c) = _checked_mul(
                                l_terms[i].coeff, r_terms[j].coeff
                            ):
                                var a_b = l_terms[i].base
                                var b_b = r_terms[j].base
                                var pair_args = List[ParamExprId]()
                                if a_b.raw <= b_b.raw:
                                    pair_args.append(a_b)
                                    pair_args.append(b_b)
                                else:
                                    pair_args.append(b_b)
                                    pair_args.append(a_b)
                                var prod_base = self._raw_param_op(
                                    ParamOpCode.mul, pair_args, result_tid
                                )
                                out_terms.append(_SopTerm(c, prod_base))
                            else:
                                var raw_args: List[ParamExprId] = [lhs, rhs]
                                return self._raw_param_op(
                                    ParamOpCode.mul, raw_args, result_tid
                                )
                    if case .some(res) = self._emit_sop(
                        out_terms, out_const, result_tid
                    ):
                        return res

        # Canonical commutative raw order when not simplified
        var raw_args = List[ParamExprId]()
        if lhs.raw <= rhs.raw:
            raw_args.append(lhs)
            raw_args.append(rhs)
        else:
            raw_args.append(rhs)
            raw_args.append(lhs)
        return self._raw_param_op(ParamOpCode.mul, raw_args, result_tid)

    def _extract_mul_factor(
        self, pid: ParamExprId, k: Int64
    ) -> Optional[ParamExprId]:
        """If pid is canonical (k * x) or (x * k) for exact k, return x."""
        if not self._is_valid_id(pid):
            return None
        if case .param_op(op, span, _) = self.nodes[Int(pid.local_index())]:
            if op == ParamOpCode.mul or op == ParamOpCode.mul_no_wrap:
                var args = self._snapshot_args(span)
                if len(args) == 2:
                    if case .some(iv0) = self._as_int_val(args[0]):
                        if iv0[0] == k:
                            return args[1]
                    if case .some(iv1) = self._as_int_val(args[1]):
                        if iv1[0] == k:
                            return args[0]
        return None

    def fold_canon(mut self, node: ParamExprNode) -> ParamExprId:
        match node:
            case .value(pv):
                if case .float_val(bits, tid) = pv:
                    return self.intern(
                        ParamExprNode.value(
                            PValue.float_val(
                                _canonicalize_float64_bits(bits), tid
                            )
                        )
                    )
                if case .error_pval(diag_id) = pv:
                    if not diag_id.is_valid():
                        comptime if get_defined_bool[
                            "MO_CHECK_STRICT_INVARIANTS", True
                        ]():
                            abort(
                                "PValue.error_pval requires a valid emitted"
                                " DiagId (Rule E1)"
                            )
                        else:
                            self.has_internal_error = True
                            return self.intern(
                                ParamExprNode.value(
                                    PValue.error_pval(DiagId.INTERNAL_FALLBACK)
                                )
                            )
                return self.intern(node)
            case .param_op(op, args_span, result_tid):
                return self.fold_param_op(op, args_span, result_tid)
            case .param_identical(args_span):
                var args = self._snapshot_args(args_span)
                if len(args) <= 1:
                    return self.make_bool(True)
                var first = args[0]
                var all_eq = True
                for i in range(1, len(args)):
                    if args[i] != first:
                        all_eq = False
                        break
                if all_eq:
                    return self.make_bool(True)
                for i in range(len(args)):
                    if self._is_error_pid(args[i]):
                        return args[i]
                for i in range(len(args)):
                    if self._is_concrete_non_symbolic_for_identical(args[i]):
                        for j in range(i + 1, len(args)):
                            if self._is_concrete_non_symbolic_for_identical(
                                args[j]
                            ):
                                if (
                                    self.nodes[Int(args[i].local_index())]
                                    != self.nodes[Int(args[j].local_index())]
                                ):
                                    return self.make_bool(False)
                # Sort and deduplicate by raw ParamExprId
                for i in range(1, len(args)):
                    var key = args[i]
                    var j = i
                    while j > 0 and args[j - 1].raw > key.raw:
                        args[j] = args[j - 1]
                        j -= 1
                    args[j] = key
                var dedup = List[ParamExprId]()
                for i in range(len(args)):
                    if len(dedup) == 0 or dedup[len(dedup) - 1] != args[i]:
                        dedup.append(args[i])
                if len(dedup) <= 1:
                    return self.make_bool(True)
                var span = self.push_args(ImmSpan(dedup))
                return self.intern(ParamExprNode.param_identical(span))
            case _:
                return self.intern(node)

    def _collect_bool_assoc(
        self,
        pid: ParamExprId,
        op: ParamOpCode,
        mut out: List[ParamExprId],
    ):
        if self._is_valid_id(pid):
            if case .param_op(inner_op, span, _) = self.nodes[
                Int(pid.local_index())
            ]:
                if inner_op == op:
                    var sub = self._snapshot_args(span)
                    for i in range(len(sub)):
                        self._collect_bool_assoc(sub[i], op, out)
                    return
        out.append(pid)

    def _fold_bool_assoc(
        mut self,
        op: ParamOpCode,
        args: List[ParamExprId],
        result_tid: TypeId,
    ) -> ParamExprId:
        var flat = List[ParamExprId]()
        for i in range(len(args)):
            self._collect_bool_assoc(args[i], op, flat)

        var short_val = False if op == ParamOpCode.logical_and else True
        var kept = List[ParamExprId]()
        var seen = Set[ParamExprId]()
        for i in range(len(flat)):
            var item = flat[i]
            if self._is_error_pid(item):
                if len(kept) == 0:
                    return item
                return self._raw_param_op(op, args, result_tid)
            if case .some(b) = self._as_bool_val(item):
                if b == short_val:
                    if len(kept) == 0:
                        return self.make_bool(short_val)
                    if not (item in seen):
                        seen.add(item)
                        kept.append(item)
                    break
                continue
            if not (item in seen):
                seen.add(item)
                kept.append(item)

        if len(kept) == 0:
            return self.make_bool(not short_val)
        if len(kept) == 1:
            return kept[0]

        var acc = kept[0]
        for i in range(1, len(kept)):
            var pair: List[ParamExprId] = [acc, kept[i]]
            acc = self._raw_param_op(op, pair, result_tid)
        return acc

    def fold_param_op(
        mut self, op: ParamOpCode, args_span: SliceSpan, result_tid: TypeId
    ) -> ParamExprId:
        var args = self._snapshot_args(args_span)

        # Short-circuiting & Rule E3 error propagation
        if (
            op == ParamOpCode.logical_and or op == ParamOpCode.logical_or
        ) and len(args) == 2:
            return self._fold_bool_assoc(op, args, result_tid)

        if op == ParamOpCode.select and len(args) == 3:
            if self._is_error_pid(args[0]):
                return args[0]
            if case .some(cond) = self._as_bool_val(args[0]):
                return args[1] if cond else args[2]
            if args[1] == args[2]:
                return args[1]
            return self._raw_param_op(op, args, result_tid)

        # Eager error propagation for all non-short-circuiting ops
        for i in range(len(args)):
            if self._is_error_pid(args[i]):
                return args[i]

        if op == ParamOpCode.logical_not and len(args) == 1:
            if case .some(b) = self._as_bool_val(args[0]):
                return self.make_bool(not b)
            if self._is_valid_id(args[0]):
                if case .param_op(inner_op, inner_span, _) = self.nodes[
                    Int(args[0].local_index())
                ]:
                    if inner_op == ParamOpCode.logical_not:
                        var inner_args = self._snapshot_args(inner_span)
                        if len(inner_args) == 1:
                            return inner_args[0]
            return self._raw_param_op(op, args, result_tid)

        if op == ParamOpCode.neg and len(args) == 1:
            return self._simplify_neg(args[0], result_tid)

        if len(args) == 2:
            var a = args[0]
            var b = args[1]
            var iv_a = self._as_int_val(a)
            var iv_b = self._as_int_val(b)

            if op == ParamOpCode.add or op == ParamOpCode.add_no_wrap:
                if case .some(fa_b) = self._as_float_val(a):
                    if case .some(fb_b) = self._as_float_val(b):
                        return self.make_float(
                            bitcast[.uint64](
                                bitcast[.float64](fa_b[0])
                                + bitcast[.float64](fb_b[0])
                            ),
                            result_tid,
                        )
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if case .some(res) = _checked_add(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                return self._simplify_add(a, b, result_tid)

            if op == ParamOpCode.sub or op == ParamOpCode.sub_no_wrap:
                if case .some(fa_b) = self._as_float_val(a):
                    if case .some(fb_b) = self._as_float_val(b):
                        return self.make_float(
                            bitcast[.uint64](
                                bitcast[.float64](fa_b[0])
                                - bitcast[.float64](fb_b[0])
                            ),
                            result_tid,
                        )
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if case .some(res) = _checked_sub(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                var neg_b = self._simplify_neg(b, result_tid)
                return self._simplify_add(a, neg_b, result_tid)

            if op == ParamOpCode.mul or op == ParamOpCode.mul_no_wrap:
                if case .some(fa_b) = self._as_float_val(a):
                    if case .some(fb_b) = self._as_float_val(b):
                        return self.make_float(
                            bitcast[.uint64](
                                bitcast[.float64](fa_b[0])
                                * bitcast[.float64](fb_b[0])
                            ),
                            result_tid,
                        )
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if case .some(res) = _checked_mul(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                return self._simplify_mul(a, b, result_tid)

            if op == ParamOpCode.min:
                if a == b:
                    return a
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_int(
                            va[0] if va[0] <= vb[0] else vb[0], result_tid
                        )
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.max:
                if a == b:
                    return a
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_int(
                            va[0] if va[0] >= vb[0] else vb[0], result_tid
                        )
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.floordiv or op == ParamOpCode.floor_div_s:
                if case .some(fa_b) = self._as_float_val(a):
                    if case .some(fb_b) = self._as_float_val(b):
                        var fa = bitcast[.float64](fa_b[0])
                        var fb = bitcast[.float64](fb_b[0])
                        if fb == 0.0 and (
                            result_tid in self._float_literal_tids
                            or fa_b[1] in self._float_literal_tids
                        ):
                            return self.make_float(
                                CANONICAL_NAN_BITS, result_tid
                            )
                        return self.make_float(
                            bitcast[.uint64](fa // fb), result_tid
                        )
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1:
                        return a
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_floordiv(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                    if case .some(inner_x) = self._extract_mul_factor(a, vb[0]):
                        return inner_x
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.ceildiv or op == ParamOpCode.ceil_div_s:
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1:
                        return a
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_ceildiv(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                    if vb[0] > 0:
                        if case .some(inner_x) = self._extract_mul_factor(
                            a, vb[0]
                        ):
                            return inner_x
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.ceil_div_u:
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_ceil_div_u(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1:
                        return a
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.mod:
                if case .some(fa_b) = self._as_float_val(a):
                    if case .some(fb_b) = self._as_float_val(b):
                        var fa = bitcast[.float64](fa_b[0])
                        var fb = bitcast[.float64](fb_b[0])
                        if fb == 0.0 and (
                            result_tid in self._float_literal_tids
                            or fa_b[1] in self._float_literal_tids
                        ):
                            return self.make_float(
                                CANONICAL_NAN_BITS, result_tid
                            )
                        return self.make_float(
                            bitcast[.uint64](fa % fb), result_tid
                        )
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1 or vb[0] == -1:
                        return self.make_int(0, result_tid)
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_mod(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                    if case .some(_) = self._extract_mul_factor(a, vb[0]):
                        return self.make_int(0, result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.rem_s:
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1 or vb[0] == -1:
                        return self.make_int(0, result_tid)
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_rem_s(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                    if case .some(_) = self._extract_mul_factor(a, vb[0]):
                        return self.make_int(0, result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.div_s:
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1:
                        return a
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_div_s(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.div_u:
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_div_u(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1:
                        return a
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.rem_u:
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                    if case .some(va) = iv_a:
                        if case .some(res) = _checked_rem_u(va[0], vb[0]):
                            return self.make_int(res, result_tid)
                        return self._raw_param_op(op, args, result_tid)
                    if vb[0] == 1:
                        return self.make_int(0, result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.div:
                if case .some(fa_b) = self._as_float_val(a):
                    if case .some(fb_b) = self._as_float_val(b):
                        var fb = bitcast[.float64](fb_b[0])
                        if fb == 0.0 and (
                            result_tid in self._float_literal_tids
                            or fa_b[1] in self._float_literal_tids
                        ):
                            return self.make_float(
                                CANONICAL_NAN_BITS, result_tid
                            )
                        return self.make_float(
                            bitcast[.uint64](bitcast[.float64](fa_b[0]) / fb),
                            result_tid,
                        )
                if case .some(vb) = iv_b:
                    if vb[0] == 0:
                        return self._raw_param_op(op, args, result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.bit_and:
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_int(va[0] & vb[0], result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.bit_or:
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_int(va[0] | vb[0], result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.bit_xor:
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_int(va[0] ^ vb[0], result_tid)
                if case .some(ba) = self._as_bool_val(a):
                    if case .some(bb) = self._as_bool_val(b):
                        return self.make_bool(ba != bb)
                    if case .some(vb) = iv_b:
                        if vb[0] == -1:
                            return self.make_bool(not ba)
                if case .some(bb) = self._as_bool_val(b):
                    if case .some(va) = iv_a:
                        if va[0] == -1:
                            return self.make_bool(not bb)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.shl:
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if vb[0] >= 0 and vb[0] < 64:
                            return self.make_int(va[0] << vb[0], result_tid)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.shr:
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if vb[0] >= 0 and vb[0] < 64:
                            return self.make_int(va[0] >> vb[0], result_tid)
                return self._raw_param_op(op, args, result_tid)

            if (
                op == ParamOpCode.eq
                or op == ParamOpCode.ne
                or op == ParamOpCode.lt
                or op == ParamOpCode.le
                or op == ParamOpCode.gt
                or op == ParamOpCode.ge
            ):
                if case .some(fa_bits) = self._as_float_val(a):
                    if case .some(fb_bits) = self._as_float_val(b):
                        var fa = bitcast[.float64](fa_bits[0])
                        var fb = bitcast[.float64](fb_bits[0])
                        if op == ParamOpCode.eq:
                            return self.make_bool(fa == fb)
                        if op == ParamOpCode.ne:
                            return self.make_bool(fa != fb)
                        if op == ParamOpCode.lt:
                            return self.make_bool(fa < fb)
                        if op == ParamOpCode.le:
                            return self.make_bool(fa <= fb)
                        if op == ParamOpCode.gt:
                            return self.make_bool(fa > fb)
                        return self.make_bool(fa >= fb)

            if op == ParamOpCode.eq:
                if a == b and not self._may_be_float(a):
                    return self.make_bool(True)
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_bool(va[0] == vb[0])
                if case .some(ba) = self._as_bool_val(a):
                    if case .some(bb) = self._as_bool_val(b):
                        return self.make_bool(ba == bb)
                if case .some(da) = self._as_dtype_val(a):
                    if case .some(db) = self._as_dtype_val(b):
                        return self.make_bool(da == db)
                if case .some(sa) = self._as_string_val(a):
                    if case .some(sb) = self._as_string_val(b):
                        return self.make_bool(sa == sb)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.ne:
                if a == b and not self._may_be_float(a):
                    return self.make_bool(False)
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        return self.make_bool(va[0] != vb[0])
                if case .some(ba) = self._as_bool_val(a):
                    if case .some(bb) = self._as_bool_val(b):
                        return self.make_bool(ba != bb)
                if case .some(da) = self._as_dtype_val(a):
                    if case .some(db) = self._as_dtype_val(b):
                        return self.make_bool(da != db)
                if case .some(sa) = self._as_string_val(a):
                    if case .some(sb) = self._as_string_val(b):
                        return self.make_bool(sa != sb)
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.lt or op == ParamOpCode.lt_u:
                if a == b and not self._may_be_float(a):
                    return self.make_bool(False)
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if (
                            op == ParamOpCode.lt_u
                            or va[1] in self._unsigned_int_tids
                            or vb[1] in self._unsigned_int_tids
                        ):
                            return self.make_bool(UInt64(va[0]) < UInt64(vb[0]))
                        return self.make_bool(va[0] < vb[0])
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.le or op == ParamOpCode.le_u:
                if a == b and not self._may_be_float(a):
                    return self.make_bool(True)
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if (
                            op == ParamOpCode.le_u
                            or va[1] in self._unsigned_int_tids
                            or vb[1] in self._unsigned_int_tids
                        ):
                            return self.make_bool(
                                UInt64(va[0]) <= UInt64(vb[0])
                            )
                        return self.make_bool(va[0] <= vb[0])
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.gt or op == ParamOpCode.gt_u:
                if a == b and not self._may_be_float(a):
                    return self.make_bool(False)
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if (
                            op == ParamOpCode.gt_u
                            or va[1] in self._unsigned_int_tids
                            or vb[1] in self._unsigned_int_tids
                        ):
                            return self.make_bool(UInt64(va[0]) > UInt64(vb[0]))
                        return self.make_bool(va[0] > vb[0])
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.ge or op == ParamOpCode.ge_u:
                if a == b and not self._may_be_float(a):
                    return self.make_bool(True)
                if case .some(va) = iv_a:
                    if case .some(vb) = iv_b:
                        if (
                            op == ParamOpCode.ge_u
                            or va[1] in self._unsigned_int_tids
                            or vb[1] in self._unsigned_int_tids
                        ):
                            return self.make_bool(
                                UInt64(va[0]) >= UInt64(vb[0])
                            )
                        return self.make_bool(va[0] >= vb[0])
                return self._raw_param_op(op, args, result_tid)

            if op == ParamOpCode.float_literal_isa:
                if case .some(fa_bits) = self._as_float_val(a):
                    if case .some(vk) = iv_b:
                        var bits = fa_bits[0]
                        var kind = vk[0]
                        var is_nan = (
                            bits & UInt64(0x7FF0_0000_0000_0000)
                        ) == UInt64(0x7FF0_0000_0000_0000) and (
                            bits & UInt64(0x000F_FFFF_FFFF_FFFF)
                        ) != 0
                        var is_pos_inf = bits == UInt64(0x7FF0_0000_0000_0000)
                        var is_neg_inf = bits == UInt64(0xFFF0_0000_0000_0000)
                        var is_neg_zero = bits == UInt64(0x8000_0000_0000_0000)
                        if kind == 0:
                            return self.make_bool(
                                not is_nan
                                and not is_pos_inf
                                and not is_neg_inf
                                and not is_neg_zero
                            )
                        if kind == 1:
                            return self.make_bool(is_neg_zero)
                        if kind == 2:
                            return self.make_bool(is_pos_inf)
                        if kind == 3:
                            return self.make_bool(is_neg_inf)
                        if kind == 4:
                            return self.make_bool(is_nan)
                return self._raw_param_op(op, args, result_tid)

        return self._raw_param_op(op, args, result_tid)


comptime ParamExprArena = ParamExprStore

comptime SHARED_DAG_WARN_THRESHOLD: UInt64 = UInt64(1) << 18
comptime SHARED_DAG_SATURATED_CAP: UInt64 = SHARED_DAG_WARN_THRESHOLD + 1


def saturating_add_capped(lhs: UInt64, rhs: UInt64, cap: UInt64) -> UInt64:
    """Overflow-safe saturating addition clamped to `cap` (never wraps UInt64).
    """
    if lhs >= cap or rhs >= cap - lhs:
        return cap
    return lhs + rhs


def compute_unfolded_tree_size(
    tid: TypeId,
    type_nodes: ImmSpan[TypeNode, _],
    param_pool: ImmSpan[ParamExprId, _],
    param_expr_nodes: ImmSpan[ParamExprNode, _],
    mut memo: Dict[TypeId, UInt64],
) -> UInt64:
    """Computes saturated unfolded tree size in O(|V|) over hash-consed TypeArena DAG.
    """
    var empty_tids = List[TypeId]()
    return compute_unfolded_tree_size(
        tid,
        type_nodes,
        param_pool,
        param_expr_nodes,
        ImmSpan(empty_tids),
        memo,
    )


def compute_unfolded_tree_size(
    tid: TypeId,
    type_nodes: ImmSpan[TypeNode, _],
    param_pool: ImmSpan[ParamExprId, _],
    param_expr_nodes: ImmSpan[ParamExprNode, _],
    type_id_pool: ImmSpan[TypeId, _],
    mut memo: Dict[TypeId, UInt64],
) -> UInt64:
    """Computes saturated unfolded tree size in O(|V|) over hash-consed TypeArena DAG,
    including recursive traversal of `tuple_type` element pools.
    """
    if case .some(cached) = memo.find(tid):
        return cached
    if not tid.is_valid() or Int(tid.raw) >= len(type_nodes):
        return 1

    var stack = List[Tuple[TypeId, Bool]]()
    var visiting = Set[TypeId]()
    stack.append((tid, False))

    while len(stack) > 0:
        var item = stack.pop()
        var cur_tid = item[0]
        var post = item[1]
        if not cur_tid.is_valid() or Int(cur_tid.raw) >= len(type_nodes):
            continue
        if cur_tid in memo:
            continue
        ref node = type_nodes[Int(cur_tid.raw)]
        if not post:
            if cur_tid in visiting:
                continue
            visiting.add(cur_tid)
            stack.append((cur_tid, True))
            if case .struct_type(_, param_span) = node.kind:
                var params = param_span.view(param_pool)
                for i in range(len(params)):
                    var p = params[i]
                    if p.is_valid() and Int(p.raw) < len(param_expr_nodes):
                        if case .value(pv) = param_expr_nodes[Int(p.raw)]:
                            if case .type_val(child_tid) = pv:
                                if (
                                    child_tid.is_valid()
                                    and Int(child_tid.raw) < len(type_nodes)
                                    and child_tid not in memo
                                    and child_tid not in visiting
                                ):
                                    stack.append((child_tid, False))
            elif case .tuple_type(elem_span) = node.kind:
                if not elem_span.is_empty() and Int(elem_span.start) + Int(
                    elem_span.count
                ) <= len(type_id_pool):
                    var elems = elem_span.view(type_id_pool)
                    for i in range(len(elems)):
                        var child_tid = elems[i]
                        if (
                            child_tid.is_valid()
                            and Int(child_tid.raw) < len(type_nodes)
                            and child_tid not in memo
                            and child_tid not in visiting
                        ):
                            stack.append((child_tid, False))
        else:
            visiting.discard(cur_tid)
            var total: UInt64 = 1
            if case .struct_type(_, param_span) = node.kind:
                var params = param_span.view(param_pool)
                for i in range(len(params)):
                    var p = params[i]
                    if p.is_valid() and Int(p.raw) < len(param_expr_nodes):
                        if case .value(pv) = param_expr_nodes[Int(p.raw)]:
                            if case .type_val(child_tid) = pv:
                                var child_sz: UInt64 = 1
                                if case .some(cached) = memo.find(child_tid):
                                    child_sz = cached
                                total = saturating_add_capped(
                                    total, child_sz, SHARED_DAG_SATURATED_CAP
                                )
            elif case .tuple_type(elem_span) = node.kind:
                if not elem_span.is_empty() and Int(elem_span.start) + Int(
                    elem_span.count
                ) <= len(type_id_pool):
                    var elems = elem_span.view(type_id_pool)
                    for i in range(len(elems)):
                        var child_tid = elems[i]
                        var child_sz: UInt64 = 1
                        if case .some(cached) = memo.find(child_tid):
                            child_sz = cached
                        total = saturating_add_capped(
                            total, child_sz, SHARED_DAG_SATURATED_CAP
                        )
                else:
                    total = saturating_add_capped(
                        total, UInt64(elem_span.count), SHARED_DAG_SATURATED_CAP
                    )
            elif case .kgen_struct_type(elems_expr, _, _, _) = node.kind:
                if elems_expr.is_valid():
                    total = saturating_add_capped(
                        total, 1, SHARED_DAG_SATURATED_CAP
                    )
            memo[cur_tid] = total

    if case .some(res) = memo.find(tid):
        return res
    return 1
