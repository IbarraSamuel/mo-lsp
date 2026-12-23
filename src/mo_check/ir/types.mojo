"""Canonical TypeKind, TypeNode, FnMetadata, and Layer 1 hash-consed TypeArena."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import Hashable, hash
from std.os import abort
from std.sys.defines import get_defined_bool
from .ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ModuleId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TAG_BASE,
    TAG_MASK,
    TraitRefId,
    TypeId,
    id_local_index,
    id_tier_tag,
    make_tagged_raw,
)
from .interner import StringInterner
from .origins import OriginMutability


enum ArgConvention(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case imm
    case mut
    case owned_var
    case out
    case deinit_arg
    case ref_arg
    case comptime_param
    case unresolved


enum LoweredArgConvention(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Phase 5 / KGEN::ArgConvention (0..13, KGENEnums.td:191-280)."""

    case imm_reg  # 0
    case imm_mem  # 1
    case owned_reg  # 2
    case owned_mem  # 3
    case deinit_mem  # 4
    case mut_mem  # 5
    case ref_param  # 6
    case mut_ref  # 7
    case by_ref_result  # 8
    case by_ref_error  # 9
    case pack_imm_mem  # 10
    case pack_mut  # 11
    case pack_owned_mem  # 12
    case unresolved  # 13

    def has_address(self) -> Bool:
        """False strictly for imm_reg and owned_reg."""
        match self:
            case .imm_reg | .owned_reg:
                return False
            case _:
                return True

    def is_mutable_borrow(self) -> Bool:
        """True for mutable borrow / output / pack_mut conventions."""
        match self:
            case (
                .mut_mem | .mut_ref | .by_ref_result | .by_ref_error | .pack_mut
            ):
                return True
            case _:
                return False

    def is_pack(self) -> Bool:
        match self:
            case .pack_imm_mem | .pack_mut | .pack_owned_mem:
                return True
            case _:
                return False

    def pack_elt_convention(self) -> Optional[Self]:
        """Unpacked element convention for variadic pack conventions."""
        match self:
            case .pack_imm_mem:
                return Self.imm_mem
            case .pack_mut:
                return Self.mut_mem
            case .pack_owned_mem:
                return Self.owned_mem
            case _:
                return None

    @staticmethod
    def from_kgen_code(code: UInt32) -> Optional[Self]:
        if code == 0:
            return Self.imm_reg
        if code == 1:
            return Self.imm_mem
        if code == 2:
            return Self.owned_reg
        if code == 3:
            return Self.owned_mem
        if code == 4:
            return Self.deinit_mem
        if code == 5:
            return Self.mut_mem
        if code == 6:
            return Self.ref_param
        if code == 7:
            return Self.mut_ref
        if code == 8:
            return Self.by_ref_result
        if code == 9:
            return Self.by_ref_error
        if code == 10:
            return Self.pack_imm_mem
        if code == 11:
            return Self.pack_mut
        if code == 12:
            return Self.pack_owned_mem
        if code == 13:
            return Self.unresolved
        return None


enum PassingKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case infer_only  # before `//` (keyword-passable)
    case implicit  # `(...)` auto-parameterized / compiler-synthesized
    case pos_only  # before `/`
    case pos_or_kw
    case kw_only  # after `*`
    case variadic_types  # `*Ts`
    case variadic_vals  # `*vals`
    case variadic_kw  # `**kwargs`


@fieldwise_init
struct FnParamSpec(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Parameter or argument descriptor inside FnType / TypeSignature."""

    var name_sym: UInt32
    var type_id: TypeId
    var convention: ArgConvention
    var passing: PassingKind
    var has_default: Bool
    var default_expr: ParamExprId  # ParamExprId.INVALID when none


enum AccessPerm(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Permission level in an `__accesses(...)` clause (`origin-access-refinement.md`).
    """

    case none
    case imm
    case mut

    def rank(self) -> UInt8:
        match self:
            case .none:
                return 0
            case .imm:
                return 1
            case .mut:
                return 2

    def le(self, other: Self) -> Bool:
        return self.rank() <= other.rank()

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .none:
                writer.write("none")
            case .imm:
                writer.write("imm")
            case .mut:
                writer.write("mut")

    @staticmethod
    def from_code(code: UInt8) -> Self:
        if code == 0:
            return Self.none
        if code == 1:
            return Self.imm
        return Self.mut


union OriginAccessRoot(Equatable, Hashable, ImplicitlyCopyable):
    """Canonical alpha-invariant root of an `OriginAccessSetEntry`.

    - `arg_storage(UInt16)`: positional runtime arg slot `i` (independent of
      embedded origins).
    - `origin_param(OriginId)`: explicit `[o: Origin]`, `Self.origin`, or
      implicit origin De Bruijn leaf.
    - `nested_all()`: forward-compat selector for `accesses(none|imm|mut nested)`.
    """

    case arg_storage(UInt16)
    case origin_param(OriginId)
    case nested_all()


@fieldwise_init
struct OriginAccessSetEntry(Equatable, Hashable, ImplicitlyCopyable):
    """One sparse access-set replacement entry matching `LIT::OriginAccessSetAttr`.

    `allowed` is a `SliceSpan[OriginId]` into `TypeArena._access_origin_pool`:
    empty `allowed` == `none`; `origin_mut_cast(..., .imm())` == `imm`;
    mutable origin == `mut`.
    """

    var root: OriginAccessRoot
    var allowed: SliceSpan


struct FnMetadata(Equatable, Hashable, ImplicitlyCopyable):
    """Function metadata participating in FnType hash-consing (MOCO-4022).

    `nested_origin_access` mirrors `LIT::NestedOriginAccess`
    (`NESTED_UNRESTRICTED` / `NESTED_READ_ONLY` / `NESTED_READ_NONE`) from
    `@__unsafe_nested_origins_read_{only,none}` or
    `__accesses("__unsafe_nested_origins_read_{only,none}")`.
    `access_sets` is a `SliceSpan[OriginAccessSetEntry]` into
    `TypeArena._access_set_pool` for refined `__accesses(none|imm|mut ...)`.
    """

    comptime NESTED_UNRESTRICTED: UInt8 = 0
    comptime NESTED_READ_ONLY: UInt8 = 1
    comptime NESTED_READ_NONE: UInt8 = 2

    var is_raising: Bool
    var error_type: TypeId
    var is_comptime_only: Bool
    var is_static: Bool
    var is_implicit: Bool
    var is_c_abi: Bool
    var is_thin: Bool
    var is_async: Bool
    var num_implicit_origin_decls: UInt16
    var capture_origins: SliceSpan
    var defines_interior_origins: Bool
    var named_out_arg_idx: Int16
    var allow_legacy_any_origin_fields: Bool
    var arg_attrs_span: SliceSpan
    var nested_origin_access: UInt8
    var access_sets: SliceSpan
    var effects_unresolved: Bool

    def __init__(
        out self,
        is_raising: Bool,
        error_type: TypeId,
        is_comptime_only: Bool,
        is_static: Bool,
        is_implicit: Bool,
        is_c_abi: Bool,
        is_thin: Bool,
        is_async: Bool,
        num_implicit_origin_decls: UInt16,
        capture_origins: SliceSpan,
        defines_interior_origins: Bool,
        named_out_arg_idx: Int16,
        allow_legacy_any_origin_fields: Bool,
        arg_attrs_span: SliceSpan,
        nested_origin_access: UInt8 = 0,
        access_sets: SliceSpan = SliceSpan.EMPTY,
        effects_unresolved: Bool = False,
    ):
        self.is_raising = is_raising
        self.error_type = error_type
        self.is_comptime_only = is_comptime_only
        self.is_static = is_static
        self.is_implicit = is_implicit
        self.is_c_abi = is_c_abi
        self.is_thin = is_thin
        self.is_async = is_async
        self.num_implicit_origin_decls = num_implicit_origin_decls
        self.capture_origins = capture_origins
        self.nested_origin_access = nested_origin_access
        self.defines_interior_origins = defines_interior_origins
        self.named_out_arg_idx = named_out_arg_idx
        self.allow_legacy_any_origin_fields = allow_legacy_any_origin_fields
        self.arg_attrs_span = arg_attrs_span
        self.access_sets = access_sets
        self.effects_unresolved = effects_unresolved

    def is_nested_ro(self) -> Bool:
        """True iff nested origins are not mutated (`ReadOnly` or `ReadNone`).
        """
        return self.nested_origin_access != Self.NESTED_UNRESTRICTED

    def is_nested_origins_read_none(self) -> Bool:
        """True iff nested origins are neither read nor written (`ReadNone`)."""
        return self.nested_origin_access == Self.NESTED_READ_NONE

    def has_refined_accesses(self) -> Bool:
        return not self.access_sets.is_empty()


enum KGENStructDomain(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """KGEN::StructDomain (KGENEnums.td:416-435)."""

    case unset
    case layout
    case value


union TypeKind(Equatable, Hashable, ImplicitlyCopyable):
    # Concrete nominal & trait types
    case struct_type(DeclId, SliceSpan)
    case trait_type(TraitRefId)
    case trait_intersection(SliceSpan)
    case some_trait(TypeId)

    # Function, generator & signature types
    case fn_type(SliceSpan, SliceSpan, TypeId, UInt32)
    case fn_literal(DeclId, SliceSpan)
    case generator_type(SliceSpan, TypeId, SliceSpan)
    case func_gen_type_builder(
        ParamExprId,
        ParamExprId,
        ParamExprId,
        ParamExprId,
        ParamExprId,
        ParamExprId,
    )
    case type_signature(SliceSpan)

    # Structural, memory & origin types
    case tuple_type(SliceSpan)
    case ref_type(TypeId, OriginId, UInt32)
    case ref_pack(ParamExprId, OriginId, UInt32)
    case meta_type(TypeId)
    case type_type()
    case non_struct_type()
    case origin_type(OriginMutability)
    case origin_set_type()

    # Parameter-dependent & symbolic projections
    case param_index_type(UInt16, UInt16)
    case param_decl_type(DeclId)
    case type_projection(TypeId, DeclId, ParamExprId)

    # Core builtin / KGEN structural types
    case kgen_struct_type(
        ParamExprId, ParamExprId, ParamExprId, KGENStructDomain
    )
    case simd_type(ParamExprId, ParamExprId)
    case pointer_type(TypeId, UInt32, Bool)
    case variant_type(ParamExprId)
    case untagged_union_type(ParamExprId)
    case param_list_type(TypeId)
    case module_type(ModuleId)
    case dtype_type()
    case string_type()
    case none_type()
    case never_type()
    case ellipsis_type()
    case target_type()
    case build_info_type()

    # Low-level stdlib __mlir_type / !pop.* / !kgen.deferred_type primitives
    case mlir_index_type()
    case mlir_int_type(UInt32, Bool)
    case pop_int_literal_type()
    case pop_float_literal_type()
    case pop_array_type(ParamExprId, TypeId)
    case pop_union_type(ParamExprId)
    case mlir_deferred_type(UInt32)
    case mlir_opaque_type(UInt32)

    # Strictly post-diagnostic poison sentinel (Rule E1: valid DiagId required)
    case error_type(DiagId)


@fieldwise_init
struct TypeNode(Equatable, Hashable, ImplicitlyCopyable):
    var kind: TypeKind
    var canonical_id: TypeId


def hash_param_slice(elems: ImmSpan[ParamExprId, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_fn_param_slice(elems: ImmSpan[FnParamSpec, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_constraint_slice(elems: ImmSpan[ConstraintId, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_type_slice(elems: ImmSpan[TypeId, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_access_set_slice(elems: ImmSpan[OriginAccessSetEntry, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_origin_id_slice(elems: ImmSpan[OriginId, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


def hash_trait_ref_slice(elems: ImmSpan[TraitRefId, _]) -> UInt64:
    var h = UInt64(len(elems)) * 0x9E37_79B9_7F4A_7C15
    for i in range(len(elems)):
        h = (h * 0xBF58_476D_1CE4_E5B9) ^ hash(elems[i])
    return h


struct TypeArena(Movable):
    """Hash-consed TypeId arena with O(1) bucketed SliceSpan deduplication."""

    var _nodes: List[TypeNode]
    var _intern: Dict[TypeKind, TypeId]
    var _param_id_pool: List[ParamExprId]
    var _param_id_buckets: Dict[UInt64, List[SliceSpan]]
    var _fn_param_pool: List[FnParamSpec]
    var _fn_param_buckets: Dict[UInt64, List[SliceSpan]]
    var _constraint_id_pool: List[ConstraintId]
    var _constraint_id_buckets: Dict[UInt64, List[SliceSpan]]
    var _type_id_pool: List[TypeId]
    var _type_id_buckets: Dict[UInt64, List[SliceSpan]]
    var _trait_ref_pool: List[TraitRefId]
    var _trait_ref_buckets: Dict[UInt64, List[SliceSpan]]
    var _fn_metadata_pool: List[FnMetadata]
    var _fn_metadata_intern: Dict[FnMetadata, UInt32]
    var _access_set_pool: List[OriginAccessSetEntry]
    var _access_set_buckets: Dict[UInt64, List[SliceSpan]]
    var _access_origin_pool: List[OriginId]
    var _access_origin_buckets: Dict[UInt64, List[SliceSpan]]
    var _std_float_literal_decls: Set[DeclId]
    var _std_bool_decls: Set[DeclId]
    var _std_int_or_simd_decls: Set[DeclId]
    var _std_dtype_decls: Set[DeclId]
    var _std_address_space_decls: Set[DeclId]
    var has_internal_error: Bool
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self._nodes = List[TypeNode]()
        self._intern = Dict[TypeKind, TypeId]()
        self._param_id_pool = List[ParamExprId]()
        self._param_id_buckets = Dict[UInt64, List[SliceSpan]]()
        self._fn_param_pool = List[FnParamSpec]()
        self._fn_param_buckets = Dict[UInt64, List[SliceSpan]]()
        self._constraint_id_pool = List[ConstraintId]()
        self._constraint_id_buckets = Dict[UInt64, List[SliceSpan]]()
        self._type_id_pool = List[TypeId]()
        self._type_id_buckets = Dict[UInt64, List[SliceSpan]]()
        self._trait_ref_pool = List[TraitRefId]()
        self._trait_ref_buckets = Dict[UInt64, List[SliceSpan]]()
        self._fn_metadata_pool = List[FnMetadata]()
        self._fn_metadata_intern = Dict[FnMetadata, UInt32]()
        self._access_set_pool = List[OriginAccessSetEntry]()
        self._access_set_buckets = Dict[UInt64, List[SliceSpan]]()
        self._access_origin_pool = List[OriginId]()
        self._access_origin_buckets = Dict[UInt64, List[SliceSpan]]()
        self._std_float_literal_decls = Set[DeclId]()
        self._std_bool_decls = Set[DeclId]()
        self._std_int_or_simd_decls = Set[DeclId]()
        self._std_dtype_decls = Set[DeclId]()
        self._std_address_space_decls = Set[DeclId]()
        self.has_internal_error = False
        self.tier_tag = tier_tag & TAG_MASK

    def is_valid_id(
        self, tid: TypeId
    ) -> Bool __accesses(imm self._nodes, imm self.tier_tag):
        return (
            tid.is_valid()
            and tid.tier_tag() == self.tier_tag
            and Int(tid.local_index()) < len(self._nodes)
        )

    def mark_std_float_literal_decl(mut self, decl: DeclId):
        if decl.is_valid():
            self._std_float_literal_decls.add(decl)

    def is_std_float_literal_decl(self, decl: DeclId) -> Bool:
        return decl in self._std_float_literal_decls

    def mark_std_bool_decl(mut self, decl: DeclId):
        if decl.is_valid():
            self._std_bool_decls.add(decl)

    def is_std_bool_decl(self, decl: DeclId) -> Bool:
        return decl in self._std_bool_decls

    def is_std_bool_type(self, tid: TypeId) -> Bool:
        var ct = self.resolve_canonical(tid)
        if not self.is_valid_id(ct):
            return False
        match self.get(ct).kind:
            case .mlir_int_type(1, _):
                return True
            case .struct_type(sd, _):
                return self.is_std_bool_decl(sd)
            case _:
                return False

    def mark_std_int_or_simd_decl(mut self, decl: DeclId):
        if decl.is_valid():
            self._std_int_or_simd_decls.add(decl)

    def is_std_int_or_simd_type(self, tid: TypeId) -> Bool:
        var ct = self.resolve_canonical(tid)
        if not self.is_valid_id(ct):
            return False
        match self.get(ct).kind:
            case (
                .mlir_index_type()
                | .mlir_int_type(_, _)
                | .pop_int_literal_type()
                | .simd_type(_, _)
            ):
                return True
            case .struct_type(sd, _):
                return sd in self._std_int_or_simd_decls
            case _:
                return False

    def mark_std_dtype_decl(mut self, decl: DeclId):
        if decl.is_valid():
            self._std_dtype_decls.add(decl)

    def is_std_dtype_type(self, tid: TypeId) -> Bool:
        var ct = self.resolve_canonical(tid)
        if not self.is_valid_id(ct):
            return False
        match self.get(ct).kind:
            case .dtype_type():
                return True
            case .struct_type(sd, _):
                return sd in self._std_dtype_decls
            case _:
                return False

    def mark_std_address_space_decl(mut self, decl: DeclId):
        if decl.is_valid():
            self._std_address_space_decls.add(decl)

    def is_std_address_space_type(self, tid: TypeId) -> Bool:
        var ct = self.resolve_canonical(tid)
        if not self.is_valid_id(ct):
            return False
        if case .struct_type(sd, _) = self.get(ct).kind:
            return sd in self._std_address_space_decls
        return False

    def count(self) -> UInt32:
        return UInt32(len(self._nodes))

    def get(
        ref self, tid: TypeId
    ) -> ref[List[TypeNode]._InteriorOrigin[origin_of(self._nodes)]] TypeNode:
        return self._nodes[Int(tid.local_index())]

    def resolve_canonical(self, tid: TypeId) -> TypeId:
        var curr = tid
        var steps = 0
        var max_steps = len(self._nodes)
        while steps < max_steps:
            if not self.is_valid_id(curr):
                return curr
            var canon = self._nodes[Int(curr.local_index())].canonical_id
            if not canon.is_valid() or canon == curr:
                return curr
            curr = canon
            steps += 1
        return curr

    def is_error_type(self, tid: TypeId) -> Bool:
        if not self.is_valid_id(tid):
            return False
        if case .error_type(_) = self._nodes[Int(tid.local_index())].kind:
            return True
        return False

    def find_param_slice(
        self, elems: ImmSpan[ParamExprId, _]
    ) -> Optional[SliceSpan]:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_param_slice(elems)
        if case .some(bucket) = self._param_id_buckets.find(h):
            var pool_span = ImmSpan(self._param_id_pool)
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

    def find_type_slice(self, elems: ImmSpan[TypeId, _]) -> Optional[SliceSpan]:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_type_slice(elems)
        if case .some(bucket) = self._type_id_buckets.find(h):
            var pool_span = ImmSpan(self._type_id_pool)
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

    def intern_param_slice(
        mut self, elems: ImmSpan[ParamExprId, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_param_slice(elems)
        var pool_span = ImmSpan(self._param_id_pool)
        ref bucket = self._param_id_buckets.setdefault(h, List[SliceSpan]())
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._param_id_pool))
        )
        for i in range(len(elems)):
            self._param_id_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def intern_fn_param_slice(
        mut self, elems: ImmSpan[FnParamSpec, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_fn_param_slice(elems)
        var pool_span = ImmSpan(self._fn_param_pool)
        ref bucket = self._fn_param_buckets.setdefault(h, List[SliceSpan]())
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._fn_param_pool))
        )
        for i in range(len(elems)):
            self._fn_param_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def intern_constraint_slice(
        mut self, elems: ImmSpan[ConstraintId, _]
    ) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_constraint_slice(elems)
        var pool_span = ImmSpan(self._constraint_id_pool)
        ref bucket = self._constraint_id_buckets.setdefault(
            h, List[SliceSpan]()
        )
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._constraint_id_pool))
        )
        for i in range(len(elems)):
            self._constraint_id_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def intern_type_slice(mut self, elems: ImmSpan[TypeId, _]) -> SliceSpan:
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_type_slice(elems)
        var pool_span = ImmSpan(self._type_id_pool)
        ref bucket = self._type_id_buckets.setdefault(h, List[SliceSpan]())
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._type_id_pool))
        )
        for i in range(len(elems)):
            self._type_id_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def intern_trait_ref_slice(
        mut self, elems: ImmSpan[TraitRefId, _]
    ) -> SliceSpan __accesses(
        mut self._trait_ref_pool, mut self._trait_ref_buckets, imm self.tier_tag
    ):
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_trait_ref_slice(elems)
        var pool_span = ImmSpan(self._trait_ref_pool)
        ref bucket = self._trait_ref_buckets.setdefault(h, List[SliceSpan]())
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._trait_ref_pool))
        )
        for i in range(len(elems)):
            self._trait_ref_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def param_slice_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        ParamExprId,
        List[ParamExprId]._InteriorOrigin[origin_of(self._param_id_pool)],
    ]:
        return span.view(ImmSpan(self._param_id_pool))

    def fn_param_slice_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        FnParamSpec,
        List[FnParamSpec]._InteriorOrigin[origin_of(self._fn_param_pool)],
    ]:
        return span.view(ImmSpan(self._fn_param_pool))

    def constraint_slice_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        ConstraintId,
        List[ConstraintId]._InteriorOrigin[origin_of(self._constraint_id_pool)],
    ]:
        return span.view(ImmSpan(self._constraint_id_pool))

    def type_slice_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        TypeId, List[TypeId]._InteriorOrigin[origin_of(self._type_id_pool)]
    ]:
        return span.view(ImmSpan(self._type_id_pool))

    def trait_ref_slice_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        TraitRefId,
        List[TraitRefId]._InteriorOrigin[origin_of(self._trait_ref_pool)],
    ]:
        return span.view(ImmSpan(self._trait_ref_pool))

    def intern_access_origins(
        mut self, elems: ImmSpan[OriginId, _]
    ) -> SliceSpan __accesses(
        mut self._access_origin_pool,
        mut self._access_origin_buckets,
        imm self.tier_tag,
    ):
        """Hash-conses an `OriginAccessSetEntry.allowed` slice (`SliceSpan[OriginId]`).
        """
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_origin_id_slice(elems)
        var pool_span = ImmSpan(self._access_origin_pool)
        ref bucket = self._access_origin_buckets.setdefault(
            h, List[SliceSpan]()
        )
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._access_origin_pool))
        )
        for i in range(len(elems)):
            self._access_origin_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def intern_access_sets(
        mut self, elems: ImmSpan[OriginAccessSetEntry, _]
    ) -> SliceSpan __accesses(
        mut self._access_set_pool,
        mut self._access_set_buckets,
        imm self.tier_tag,
    ):
        """Hash-conses a refined `__accesses(...)` list (`SliceSpan[OriginAccessSetEntry]`).
        """
        if len(elems) == 0:
            return SliceSpan.EMPTY
        var h = hash_access_set_slice(elems)
        var pool_span = ImmSpan(self._access_set_pool)
        ref bucket = self._access_set_buckets.setdefault(h, List[SliceSpan]())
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
        var start = make_tagged_raw(
            self.tier_tag, UInt32(len(self._access_set_pool))
        )
        for i in range(len(elems)):
            self._access_set_pool.append(elems[i])
        var span = SliceSpan(start, UInt32(len(elems)))
        bucket.append(span)
        return span

    def access_set_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        OriginAccessSetEntry,
        List[OriginAccessSetEntry]._InteriorOrigin[
            origin_of(self._access_set_pool)
        ],
    ]:
        return span.view(ImmSpan(self._access_set_pool))

    def access_origin_view(
        self, span: SliceSpan
    ) -> ImmSpan[
        OriginId,
        List[OriginId]._InteriorOrigin[origin_of(self._access_origin_pool)],
    ]:
        return span.view(ImmSpan(self._access_origin_pool))

    def find_fn_metadata(self, meta: FnMetadata) -> Optional[UInt32]:
        return self._fn_metadata_intern.find(meta)

    def intern_fn_metadata(mut self, meta: FnMetadata) -> UInt32:
        if case .some(existing) = self._fn_metadata_intern.find(meta):
            return existing
        var idx = make_tagged_raw(
            self.tier_tag, UInt32(len(self._fn_metadata_pool))
        )
        self._fn_metadata_pool.append(meta)
        self._fn_metadata_intern[meta] = idx
        return idx

    def has_fn_metadata(self, idx: UInt32) -> Bool:
        return id_tier_tag(idx) == self.tier_tag and Int(
            id_local_index(idx)
        ) < len(self._fn_metadata_pool)

    def fn_metadata(self, idx: UInt32) -> FnMetadata:
        return self._fn_metadata_pool[Int(id_local_index(idx))]

    def _meta_type_depth(
        self, tid: TypeId
    ) -> Int __accesses(imm self._nodes, imm self.tier_tag):
        var depth = 0
        var curr = tid
        var max_steps = len(self._nodes)
        while depth <= max_steps:
            if not self.is_valid_id(curr):
                break
            if case .meta_type(inner) = self._nodes[
                Int(curr.local_index())
            ].kind:
                depth += 1
                curr = inner
            else:
                break
        return depth

    def _canonicalize_trait_intersection_list(
        mut self, var sorted_ids: List[TraitRefId]
    ) -> TypeKind __accesses(
        mut self._trait_ref_pool,
        mut self._trait_ref_buckets,
        mut self.has_internal_error,
        imm self.tier_tag,
    ):
        if len(sorted_ids) == 0:
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort("trait_intersection requires at least one TraitRefId")
            else:
                self.has_internal_error = True
                return TypeKind.error_type(DiagId.INTERNAL_FALLBACK)
        for i in range(1, len(sorted_ids)):
            var key = sorted_ids[i]
            var j = i
            while j > 0 and sorted_ids[j - 1].raw > key.raw:
                sorted_ids[j] = sorted_ids[j - 1]
                j -= 1
            sorted_ids[j] = key
        var dedup = List[TraitRefId]()
        for i in range(len(sorted_ids)):
            if len(dedup) == 0 or dedup[len(dedup) - 1] != sorted_ids[i]:
                dedup.append(sorted_ids[i])
        if len(dedup) == 1:
            return TypeKind.trait_type(dedup[0])
        var span = self.intern_trait_ref_slice(ImmSpan(dedup))
        return TypeKind.trait_intersection(span)

    def _intern_primitive(
        mut self, kind: TypeKind
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        if case .some(existing) = self._intern.find(kind):
            return existing
        var tid = TypeId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._nodes)))
        )
        self._nodes.append(TypeNode(kind, tid))
        self._intern[kind] = tid
        return tid

    def intern(
        mut self, kind: TypeKind, canonical_id: TypeId = TypeId.INVALID
    ) -> TypeId __accesses(
        mut self._nodes,
        mut self._intern,
        mut self._trait_ref_pool,
        mut self._trait_ref_buckets,
        mut self.has_internal_error,
        imm self.tier_tag,
    ):
        var eff_kind = kind
        var eff_canon = canonical_id
        if case .error_type(diag_id) = eff_kind:
            if not diag_id.is_valid():
                comptime if get_defined_bool[
                    "MO_CHECK_STRICT_INVARIANTS", True
                ]():
                    abort(
                        "TypeKind.error_type requires a valid emitted DiagId"
                        " (Rule E1)"
                    )
                else:
                    self.has_internal_error = True
                    eff_kind = TypeKind.error_type(DiagId.INTERNAL_FALLBACK)
        elif case .meta_type(inner_tid) = eff_kind:
            var is_kind_type_or_non_struct = False
            if self.is_valid_id(inner_tid):
                match self._nodes[Int(inner_tid.local_index())].kind:
                    case .type_type() | .non_struct_type():
                        is_kind_type_or_non_struct = True
                    case _:
                        pass
            if is_kind_type_or_non_struct:
                eff_kind = TypeKind.non_struct_type()
                eff_canon = TypeId.INVALID
            elif self._meta_type_depth(inner_tid) >= 2:
                eff_kind = TypeKind.type_type()
                eff_canon = TypeId.INVALID
        elif case .trait_intersection(span) = eff_kind:
            if span.count == 0:
                comptime if get_defined_bool[
                    "MO_CHECK_STRICT_INVARIANTS", True
                ]():
                    abort("trait_intersection requires at least one TraitRefId")
                else:
                    self.has_internal_error = True
                    eff_kind = TypeKind.error_type(DiagId.INTERNAL_FALLBACK)
                    eff_canon = TypeId.INVALID
            elif span.count == 1 and Int(span.local_start()) < len(
                self._trait_ref_pool
            ):
                eff_kind = TypeKind.trait_type(
                    self._trait_ref_pool[Int(span.local_start())]
                )
            elif Int(span.local_start()) + Int(span.count) <= len(
                self._trait_ref_pool
            ):
                var members = List[TraitRefId]()
                var view = span.view(ImmSpan(self._trait_ref_pool))
                for i in range(len(view)):
                    members.append(view[i])
                eff_kind = self._canonicalize_trait_intersection_list(members^)

        if case .some(existing) = self._intern.find(eff_kind):
            return existing
        var tid = TypeId(
            make_tagged_raw(self.tier_tag, UInt32(len(self._nodes)))
        )
        var resolved_canon = eff_canon if eff_canon.is_valid() else tid
        self._nodes.append(TypeNode(eff_kind, resolved_canon))
        self._intern[eff_kind] = tid
        return tid

    def find_interned(self, kind: TypeKind) -> TypeId:
        if case .some(existing) = self._intern.find(kind):
            return existing
        return TypeId.INVALID

    def find_type_type(self) -> TypeId:
        return self.find_interned(TypeKind.type_type())

    def make_error_type(
        mut self, diag_id: DiagId
    ) -> TypeId __accesses(
        mut self._nodes,
        mut self._intern,
        mut self._trait_ref_pool,
        mut self._trait_ref_buckets,
        mut self.has_internal_error,
        imm self.tier_tag,
    ):
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort(
                    "TypeArena.make_error_type requires a valid emitted DiagId"
                    " (Rule E1)"
                )
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        return self.intern(TypeKind.error_type(eff_diag))

    def make_meta_type(
        mut self, inner: TypeId
    ) -> TypeId __accesses(
        mut self._nodes,
        mut self._intern,
        mut self._trait_ref_pool,
        mut self._trait_ref_buckets,
        mut self.has_internal_error,
        imm self.tier_tag,
    ):
        return self.intern(TypeKind.meta_type(inner))

    def make_trait_intersection(
        mut self, members: ImmSpan[TraitRefId, _]
    ) -> TypeId:
        if len(members) == 0:
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort("trait_intersection requires at least one TraitRefId")
            else:
                self.has_internal_error = True
                return self.intern(
                    TypeKind.error_type(DiagId.INTERNAL_FALLBACK)
                )
        var sorted_ids = List[TraitRefId]()
        for i in range(len(members)):
            sorted_ids.append(members[i])
        return self.intern(
            self._canonicalize_trait_intersection_list(sorted_ids^)
        )

    def type_type(
        mut self,
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        return self._intern_primitive(TypeKind.type_type())

    def non_struct_type(
        mut self,
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        return self._intern_primitive(TypeKind.non_struct_type())

    def none_type(
        mut self,
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        return self._intern_primitive(TypeKind.none_type())

    def never_type(
        mut self,
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        return self._intern_primitive(TypeKind.never_type())

    def dtype_type(
        mut self,
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        return self._intern_primitive(TypeKind.dtype_type())

    def string_type(
        mut self,
    ) -> TypeId __accesses(
        mut self._nodes, mut self._intern, imm self.tier_tag
    ):
        return self._intern_primitive(TypeKind.string_type())


def _parse_mlir_int_width(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Optional[UInt32]:
    if start >= end or end > len(bytes):
        return None
    var val: UInt64 = 0
    for i in range(start, end):
        var b = bytes[i]
        if b < UInt8(ord("0")) or b > UInt8(ord("9")):
            return None
        val = val * 10 + UInt64(b - UInt8(ord("0")))
        if val > 16777215:
            return None
    return UInt32(val)


def _is_valid_mlir_builtin_float(s: StringSpan[_]) -> Bool:
    return (
        s == "f16"
        or s == "f32"
        or s == "f64"
        or s == "bf16"
        or s == "f80"
        or s == "f128"
        or s == "tf32"
        or s == "f8E5M2"
        or s == "f8E4M3FN"
        or s == "f8E4M3FNUZ"
        or s == "f8E5M2FNUZ"
        or s == "f8E8M0FNU"
        or s == "f4E2M1FN"
        or s == "f6E2M3FN"
        or s == "f6E3M2FN"
    )


def _is_valid_mlir_scalar_elem(s: StringSpan[_]) -> Bool:
    if s == "index" or _is_valid_mlir_builtin_float(s):
        return True
    var bytes = s.as_bytes()
    var n = len(bytes)
    if (
        n >= 3
        and (bytes[0] == UInt8(ord("s")) or bytes[0] == UInt8(ord("u")))
        and bytes[1] == UInt8(ord("i"))
    ):
        return Bool(_parse_mlir_int_width(bytes, 2, n))
    if n >= 2 and bytes[0] == UInt8(ord("i")):
        return Bool(_parse_mlir_int_width(bytes, 1, n))
    return False


def _is_valid_mlir_vector_type(s: StringSpan[_]) -> Bool:
    var bytes = s.as_bytes()
    var n = len(bytes)
    if not s.startswith("vector<") or n < 10 or bytes[n - 1] != UInt8(ord(">")):
        return False
    var i = 7
    var end = n - 1
    var dim_count = 0
    while i < end:
        while i < end and (
            bytes[i] == UInt8(ord(" ")) or bytes[i] == UInt8(ord("\t"))
        ):
            i += 1
        if i >= end:
            return False
        var is_dim_start = bytes[i] == UInt8(ord("[")) or (
            bytes[i] >= UInt8(ord("0")) and bytes[i] <= UInt8(ord("9"))
        )
        if not is_dim_start:
            break
        var scalable = False
        if bytes[i] == UInt8(ord("[")):
            scalable = True
            i += 1
        var d_start = i
        var d_val: UInt64 = 0
        while (
            i < end
            and bytes[i] >= UInt8(ord("0"))
            and bytes[i] <= UInt8(ord("9"))
        ):
            d_val = d_val * 10 + UInt64(bytes[i] - UInt8(ord("0")))
            if d_val > 0x7FFF_FFFF:
                return False
            i += 1
        if i == d_start or d_val == 0:
            return False
        if scalable:
            if i >= end or bytes[i] != UInt8(ord("]")):
                return False
            i += 1
        while i < end and (
            bytes[i] == UInt8(ord(" ")) or bytes[i] == UInt8(ord("\t"))
        ):
            i += 1
        if i >= end or bytes[i] != UInt8(ord("x")):
            return False
        i += 1
        dim_count += 1
    if dim_count == 0 or i >= end:
        return False
    while end > i and (
        bytes[end - 1] == UInt8(ord(" ")) or bytes[end - 1] == UInt8(ord("\t"))
    ):
        end -= 1
    if i >= end:
        return False
    var elem = String(s[byte=i:end])
    return _is_valid_mlir_scalar_elem(elem)


def _has_balanced_angle_params(
    bytes: Span[UInt8, _], lt_pos: Int, n: Int
) -> Bool:
    if lt_pos < 0 or lt_pos + 1 >= n or bytes[n - 1] != UInt8(ord(">")):
        return False
    var depth = 0
    var in_str = False
    var escaped = False
    for i in range(lt_pos, n):
        var b = bytes[i]
        if in_str:
            if escaped:
                escaped = False
            elif b == UInt8(ord("\\")):
                escaped = True
            elif b == UInt8(ord('"')):
                in_str = False
            continue
        if b == UInt8(ord('"')):
            in_str = True
        elif b == UInt8(ord("<")):
            depth += 1
        elif b == UInt8(ord(">")):
            depth -= 1
            if depth < 0:
                return False
            if depth == 0 and i != n - 1:
                return False
    return depth == 0 and not in_str


def _is_valid_mlir_dialect_type_pair(
    dialect: StringSpan[_],
    type_name: StringSpan[_],
    has_params: Bool,
    inner_params: StringSpan[_],
) -> Bool:
    if dialect == "kgen":
        if type_name == "none":
            if not has_params:
                return True
            var ib = inner_params.as_bytes()
            return Bool(_parse_mlir_int_width(ib, 0, len(ib)))
        if (
            type_name == "never"
            or type_name == "dtype"
            or type_name == "type"
            or type_name == "string"
            or type_name == "target"
            or type_name == "build_info"
            or type_name == "non_struct_type"
            or type_name == "deferred"
            or type_name == "deferred_type"
        ):
            return not has_params
        if type_name == "pointer":
            if not has_params:
                return False
            var trimmed = String(inner_params.strip())
            var tb = trimmed.as_bytes()
            if len(tb) == 0:
                return False
            if (tb[0] >= UInt8(ord("0")) and tb[0] <= UInt8(ord("9"))) or tb[
                0
            ] == UInt8(ord("-")):
                return False
            return True
        if type_name == "struct":
            if not has_params:
                return False
            var inner_t = String(inner_params.strip())
            if inner_t.startswith(":"):
                return inner_t.startswith(":param_list<") and " " in inner_t
            return True
        if (
            type_name == "scalar"
            or type_name == "simd"
            or type_name == "param_list"
            or type_name == "variant"
            or type_name == "untagged_union"
        ):
            return has_params
        return False
    if dialect == "pop":
        if type_name == "int_literal" or type_name == "float_literal":
            return not has_params
        if type_name == "array" or type_name == "union":
            return has_params
        return False
    if dialect == "lit":
        if type_name == "ellipsis" or type_name == "origin.set":
            return not has_params
        if (
            type_name == "origin"
            or type_name == "ref"
            or type_name == "ref.pack"
            or type_name == "struct"
            or type_name == "trait"
            or type_name == "signature"
            or type_name == "type"
            or type_name == "module"
        ):
            return has_params
        return False
    if dialect == "co":
        return type_name == "routine" and not has_params
    if dialect == "llvm":
        if (
            type_name == "void"
            or type_name == "label"
            or type_name == "token"
            or type_name == "metadata"
            or type_name == "ppc_fp128"
        ):
            return not has_params
        if type_name == "ptr":
            if not has_params:
                return True
            var ib = inner_params.as_bytes()
            return Bool(_parse_mlir_int_width(ib, 0, len(ib)))
        if type_name == "struct" or type_name == "array" or type_name == "vec":
            return has_params
        return False
    return False


def is_valid_mlir_type_head(prefix: StringSpan[_]) -> Bool:
    """Validates the leading static string fragment of a dynamic `__mlir_type[prefix, ...]`.
    """
    var s = String(String(prefix).strip())
    if s.byte_length() == 0:
        return False
    if s.startswith("vector<"):
        return True
    var bytes = s.as_bytes()
    var n = len(bytes)
    if bytes[0] != UInt8(ord("!")):
        return False
    var dot_pos = -1
    var lt_pos = -1
    for i in range(1, n):
        var b = bytes[i]
        if b == UInt8(ord("<")):
            lt_pos = i
            break
        if b == UInt8(ord(".")) and dot_pos < 0:
            dot_pos = i
    if dot_pos <= 1:
        return False
    var name_end = lt_pos if lt_pos >= 0 else n
    if dot_pos + 1 >= name_end:
        return False
    var dialect = String(s[byte=1:dot_pos])
    var type_name = String(s[byte = dot_pos + 1 : name_end])
    if (
        dialect == "kgen" and (type_name == "none" or type_name == "pointer")
    ) or (dialect == "llvm" and type_name == "ptr"):
        return lt_pos >= 0
    return _is_valid_mlir_dialect_type_pair(
        dialect, type_name, True, StringSpan("")
    )


@fieldwise_init
struct DynamicMlirArgInfo(Copyable, Movable):
    var is_static: Bool
    var static_frag: String
    var resolved_type: Optional[TypeId]
    var is_non_type_val: Bool
    var int_val: Optional[Int64]
    var is_dtype: Bool
    var is_origin: Bool
    var is_param_list: Bool


def _mlir_arg_to_asm_str(
    arg: DynamicMlirArgInfo, types: TypeArena, interner: StringInterner
) -> Optional[String]:
    if arg.is_static:
        return arg.static_frag
    if arg.int_val:
        if arg.is_dtype or not arg.resolved_type:
            return None
        var ict = types.resolve_canonical(arg.resolved_type.value())
        if not ict.is_valid() or Int(ict.raw) >= Int(types.count()):
            return None
        match types.get(ict).kind:
            case .mlir_index_type() | .mlir_int_type(_, _):
                return String(arg.int_val.value())
            case _:
                return None
    if arg.is_non_type_val or not arg.resolved_type:
        return None
    var ct = types.resolve_canonical(arg.resolved_type.value())
    if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
        return None
    match types.get(ct).kind:
        case .mlir_index_type():
            return String("index")
        case .mlir_int_type(width, signed):
            var pfx = "si" if signed else "i"
            return pfx + String(width)
        case .mlir_opaque_type(sym):
            return String(interner.resolve_ref(sym))
        case .none_type():
            return String("!kgen.none")
        case .never_type():
            return String("!kgen.never")
        case .dtype_type():
            return String("!kgen.dtype")
        case .type_type():
            return None
        case _:
            return None


def _is_symbolic_mlir_arg(arg: DynamicMlirArgInfo, types: TypeArena) -> Bool:
    if arg.is_non_type_val:
        return False
    if not arg.resolved_type:
        return True
    var ct = types.resolve_canonical(arg.resolved_type.value())
    if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
        return True
    match types.get(ct).kind:
        case (
            .param_index_type(_, _)
            | .param_decl_type(_)
            | .type_projection(_, _, _)
            | .non_struct_type()
            | .type_type()
            | .error_type(_)
        ):
            return True
        case _:
            return False


def _is_mlir_scalar_elem_arg(
    arg: DynamicMlirArgInfo, types: TypeArena, interner: StringInterner
) -> Bool:
    if _is_symbolic_mlir_arg(arg, types):
        return True
    if arg.resolved_type:
        var ct = types.resolve_canonical(arg.resolved_type.value())
        if ct.is_valid() and Int(ct.raw) < Int(types.count()):
            match types.get(ct).kind:
                case .mlir_index_type() | .mlir_int_type(_, _):
                    return True
                case .mlir_opaque_type(sym):
                    return _is_valid_mlir_scalar_elem(interner.resolve_ref(sym))
                case _:
                    pass
    return False


def _is_mlir_int_or_symbolic_arg(
    arg: DynamicMlirArgInfo, types: TypeArena
) -> Bool:
    if arg.is_non_type_val:
        if arg.resolved_type:
            var ct_nt = types.resolve_canonical(arg.resolved_type.value())
            if ct_nt.is_valid() and Int(ct_nt.raw) < Int(types.count()):
                match types.get(ct_nt).kind:
                    case .mlir_index_type() | .mlir_int_type(_, _):
                        return True
                    case _:
                        pass
        return False
    if not arg.resolved_type:
        return True
    var ct = types.resolve_canonical(arg.resolved_type.value())
    if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
        return True
    match types.get(ct).kind:
        case (
            .mlir_index_type()
            | .mlir_int_type(_, _)
            | .param_index_type(_, _)
            | .param_decl_type(_)
            | .type_projection(_, _, _)
            | .non_struct_type()
            | .type_type()
            | .error_type(_)
        ):
            return True
        case _:
            return False


def _is_mlir_type_or_symbolic_arg(
    arg: DynamicMlirArgInfo, types: TypeArena
) -> Bool:
    if arg.is_non_type_val:
        return False
    if arg.resolved_type:
        return True
    return True


def validate_dynamic_mlir_type_fragments(
    args: List[DynamicMlirArgInfo],
    mut types: TypeArena,
    mut interner: StringInterner,
) -> Optional[String]:
    if len(args) == 0 or not args[0].is_static:
        return String("invalid MLIR type subscript expression")
    var head = args[0].static_frag
    if not is_valid_mlir_type_head(head):
        return String("invalid MLIR type: ") + head

    var placeholder = String("")
    for i in range(len(args)):
        if args[i].is_static:
            placeholder += args[i].static_frag
        else:
            placeholder += "_E_"

    var p_trimmed = String(placeholder.strip())
    var p_bytes = p_trimmed.as_bytes()
    var lt_pos = -1
    for i in range(len(p_bytes)):
        if p_bytes[i] == UInt8(ord("<")):
            lt_pos = i
            break
    if lt_pos >= 0:
        if not _has_balanced_angle_params(p_bytes, lt_pos, len(p_bytes)):
            return String("invalid MLIR type: ") + p_trimmed
    elif len(args) > 1:
        return String("invalid MLIR type: ") + p_trimmed

    var all_asm = True
    var asm_full = String("")
    for i in range(len(args)):
        if case .some(part) = _mlir_arg_to_asm_str(args[i], types, interner):
            asm_full += part
        else:
            all_asm = False
            break
    if all_asm:
        if resolve_mlir_primitive_type(asm_full, types, interner):
            return None
        return String("invalid MLIR type: ") + asm_full

    var head_trimmed = String(head.strip())
    if head_trimmed.startswith("vector<"):
        var seen_x = False
        var acc = String("")
        for i in range(len(args)):
            if args[i].is_static:
                acc += args[i].static_frag
                var ab = acc.as_bytes()
                for j in range(len(ab)):
                    if ab[j] == UInt8(ord("x")):
                        var prev_ok = (j > 0) and (
                            ab[j - 1] == UInt8(ord(" "))
                            or ab[j - 1] == UInt8(ord("\t"))
                            or (
                                ab[j - 1] >= UInt8(ord("0"))
                                and ab[j - 1] <= UInt8(ord("9"))
                            )
                            or ab[j - 1] == UInt8(ord("]"))
                            or ab[j - 1] == UInt8(ord("_"))
                        )
                        var next_ok = (j + 1 < len(ab)) and (
                            ab[j + 1] == UInt8(ord(" "))
                            or ab[j + 1] == UInt8(ord("\t"))
                            or ab[j + 1] == UInt8(ord("_"))
                            or (
                                ab[j + 1] >= UInt8(ord("a"))
                                and ab[j + 1] <= UInt8(ord("z"))
                            )
                        )
                        if prev_ok and next_ok:
                            seen_x = True
            else:
                if not seen_x:
                    if not _is_mlir_int_or_symbolic_arg(args[i], types):
                        return (
                            String("invalid MLIR vector dimension in ")
                            + p_trimmed
                        )
                    if args[i].int_val and args[i].int_val.value() <= 0:
                        return (
                            String("invalid MLIR vector dimension in ")
                            + p_trimmed
                        )
                else:
                    if not _is_mlir_scalar_elem_arg(args[i], types, interner):
                        return (
                            String("invalid MLIR vector element type in ")
                            + p_trimmed
                        )
        return None

    if head_trimmed.startswith("!kgen.scalar<"):
        for i in range(len(args)):
            if args[i].is_static:
                continue
            var ok = (
                _is_mlir_scalar_elem_arg(args[i], types, interner)
                or args[i].is_dtype
            )
            if not ok and args[i].resolved_type:
                var ct = types.resolve_canonical(args[i].resolved_type.value())
                if ct.is_valid() and Int(ct.raw) < Int(types.count()):
                    if case .mlir_opaque_type(osym) = types.get(ct).kind:
                        var os = interner.resolve_ref(osym)
                        if os == "bool" or os == "address":
                            ok = True
            if not ok:
                return String("invalid MLIR scalar type in ") + p_trimmed
        return None

    if head_trimmed.startswith("!kgen.simd<") or head_trimmed.startswith(
        "!pop.simd<"
    ):
        var comma_count = 0
        for i in range(len(args)):
            if args[i].is_static:
                var sb = args[i].static_frag.as_bytes()
                for j in range(len(sb)):
                    if sb[j] == UInt8(ord(",")):
                        comma_count += 1
            else:
                if comma_count == 0:
                    if not _is_mlir_int_or_symbolic_arg(args[i], types):
                        return String("invalid MLIR simd size in ") + p_trimmed
                else:
                    var ok = (
                        _is_mlir_scalar_elem_arg(args[i], types, interner)
                        or args[i].is_dtype
                    )
                    if not ok and args[i].resolved_type:
                        var ct = types.resolve_canonical(
                            args[i].resolved_type.value()
                        )
                        if ct.is_valid() and Int(ct.raw) < Int(types.count()):
                            if case .mlir_opaque_type(osym) = types.get(
                                ct
                            ).kind:
                                var os = interner.resolve_ref(osym)
                                if os == "bool" or os == "address":
                                    ok = True
                    if not ok:
                        return (
                            String("invalid MLIR simd element type in ")
                            + p_trimmed
                        )
        return None

    if head_trimmed.startswith("!pop.array<"):
        var comma_count = 0
        for i in range(len(args)):
            if args[i].is_static:
                var sb = args[i].static_frag.as_bytes()
                for j in range(len(sb)):
                    if sb[j] == UInt8(ord(",")):
                        comma_count += 1
            else:
                if comma_count == 0:
                    if not _is_mlir_int_or_symbolic_arg(args[i], types):
                        return String("invalid MLIR array size in ") + p_trimmed
                    if args[i].int_val and args[i].int_val.value() < 0:
                        return String("invalid MLIR array size in ") + p_trimmed
                else:
                    if not _is_mlir_type_or_symbolic_arg(args[i], types):
                        return (
                            String("invalid MLIR array element type in ")
                            + p_trimmed
                        )
        return None

    if head_trimmed.startswith("!kgen.pointer<"):
        var comma_count = 0
        for i in range(len(args)):
            if args[i].is_static:
                var sb = args[i].static_frag.as_bytes()
                for j in range(len(sb)):
                    if sb[j] == UInt8(ord(",")):
                        comma_count += 1
            else:
                if comma_count == 0:
                    if not _is_mlir_type_or_symbolic_arg(args[i], types):
                        return (
                            String("invalid MLIR pointer pointee type in ")
                            + p_trimmed
                        )
                else:
                    if not _is_mlir_int_or_symbolic_arg(args[i], types):
                        return (
                            String("invalid MLIR pointer address space in ")
                            + p_trimmed
                        )
        return None

    if head_trimmed.startswith("!lit.ref<"):
        var comma_count = 0
        for i in range(len(args)):
            if args[i].is_static:
                var sb = args[i].static_frag.as_bytes()
                for j in range(len(sb)):
                    if sb[j] == UInt8(ord(",")):
                        comma_count += 1
            else:
                if comma_count == 0:
                    if not _is_mlir_type_or_symbolic_arg(args[i], types):
                        return (
                            String("invalid MLIR ref pointee type in ")
                            + p_trimmed
                        )
                elif comma_count == 1:
                    if not args[i].is_origin and not _is_symbolic_mlir_arg(
                        args[i], types
                    ):
                        if args[i].resolved_type:
                            var ct = types.resolve_canonical(
                                args[i].resolved_type.value()
                            )
                            if ct.is_valid() and Int(ct.raw) < Int(
                                types.count()
                            ):
                                if case .origin_type(_) = types.get(ct).kind:
                                    continue
                        return String("invalid MLIR ref origin in ") + p_trimmed
                else:
                    if not _is_mlir_int_or_symbolic_arg(args[i], types):
                        return (
                            String("invalid MLIR ref address space in ")
                            + p_trimmed
                        )
        return None

    if head_trimmed.startswith("!kgen.none<"):
        for i in range(len(args)):
            if args[i].is_static:
                continue
            if not _is_mlir_int_or_symbolic_arg(args[i], types):
                return String("invalid MLIR none parameter in ") + p_trimmed
            if args[i].int_val and args[i].int_val.value() < 0:
                return String("invalid MLIR none parameter in ") + p_trimmed
        return None

    if head_trimmed.startswith("!kgen.struct<"):
        if head_trimmed.startswith("!kgen.struct<:"):
            # Packed variadic `!kgen.struct<:...>` must match either:
            # 1. `!kgen.struct<:` + `type_of(param_list)` + `param_list` + `>` (2 dynamic args)
            # 2. `!kgen.struct<:param_list<...> ` + `param_list` + `>` (1 dynamic arg)
            var has_inline_pl = head_trimmed != "!kgen.struct<:"
            if has_inline_pl and not head_trimmed.startswith(
                "!kgen.struct<:param_list<"
            ):
                return String("invalid MLIR struct parameter in ") + p_trimmed
            var dyn_idxs = List[Int]()
            for i in range(len(args)):
                if not args[i].is_static:
                    dyn_idxs.append(i)
            var expected_dyn = 1 if has_inline_pl else 2
            if len(dyn_idxs) != expected_dyn:
                return String("invalid MLIR struct parameter in ") + p_trimmed
            for di in range(len(dyn_idxs)):
                ref da = args[dyn_idxs[di]]
                var is_pl_ty = False
                if da.resolved_type:
                    var dact = types.resolve_canonical(da.resolved_type.value())
                    if dact.is_valid() and Int(dact.raw) < Int(types.count()):
                        match types.get(dact).kind:
                            case .param_list_type(_):
                                is_pl_ty = True
                            case .mlir_opaque_type(osym):
                                if interner.resolve_ref(osym).startswith(
                                    "!kgen.param_list<"
                                ):
                                    is_pl_ty = True
                            case .meta_type(inner_mt):
                                var ic = types.resolve_canonical(inner_mt)
                                if ic.is_valid() and Int(ic.raw) < Int(
                                    types.count()
                                ):
                                    match types.get(ic).kind:
                                        case .param_list_type(_):
                                            is_pl_ty = True
                                        case .mlir_opaque_type(osym):
                                            if interner.resolve_ref(
                                                osym
                                            ).startswith("!kgen.param_list<"):
                                                is_pl_ty = True
                                        case _:
                                            pass
                            case _:
                                pass
                if not (
                    da.is_param_list
                    or is_pl_ty
                    or _is_symbolic_mlir_arg(da, types)
                ):
                    return (
                        String("invalid MLIR struct parameter in ") + p_trimmed
                    )
            return None
        for i in range(len(args)):
            if args[i].is_static:
                continue
            if args[i].is_param_list or _is_symbolic_mlir_arg(args[i], types):
                continue
            if args[i].is_non_type_val:
                return String("invalid MLIR struct field in ") + p_trimmed
            if args[i].resolved_type:
                var ct = types.resolve_canonical(args[i].resolved_type.value())
                if ct.is_valid() and Int(ct.raw) < Int(types.count()):
                    match types.get(ct).kind:
                        case (
                            .struct_type(_, _)
                            | .tuple_type(_)
                            | .variant_type(_)
                            | .untagged_union_type(_)
                            | .pop_union_type(_)
                            | .fn_type(_, _, _, _)
                            | .trait_type(_)
                            | .trait_intersection(_)
                            | .none_type()
                            | .never_type()
                            | .pop_int_literal_type()
                            | .pop_float_literal_type()
                        ):
                            return (
                                String("invalid MLIR struct parameter in ")
                                + p_trimmed
                            )
                        case _:
                            pass
        return None

    return None


def resolve_mlir_primitive_type(
    attr_name: StringSpan[_], mut types: TypeArena
) -> Optional[TypeId]:
    """Resolves `__mlir_type.<prim>` (`index`, `iN`, `siN`, `uiN`, `none`, `!kgen.none`, ...) to a canonical TypeId.
    """
    var s = String(attr_name)
    if s == "index":
        return types.intern(TypeKind.mlir_index_type())
    if s == "none" or s == "!kgen.none":
        return types.none_type()
    if s == "!kgen.never":
        return types.never_type()
    if s == "!lit.ellipsis":
        return types.intern(TypeKind.ellipsis_type())
    if s == "!kgen.dtype":
        return types.dtype_type()
    if s == "!kgen.type":
        return types.type_type()
    var bytes = s.as_bytes()
    var n = len(bytes)
    if n >= 3 and bytes[0] == UInt8(ord("s")) and bytes[1] == UInt8(ord("i")):
        if case .some(w) = _parse_mlir_int_width(bytes, 2, n):
            return types.intern(TypeKind.mlir_int_type(w, True))
        return None
    if n >= 3 and bytes[0] == UInt8(ord("u")) and bytes[1] == UInt8(ord("i")):
        if case .some(w) = _parse_mlir_int_width(bytes, 2, n):
            return types.intern(TypeKind.mlir_int_type(w, False))
        return None
    if n >= 2 and bytes[0] == UInt8(ord("i")):
        if case .some(w) = _parse_mlir_int_width(bytes, 1, n):
            return types.intern(TypeKind.mlir_int_type(w, False))
        return None
    return None


def resolve_mlir_primitive_type(
    attr_name: StringSpan[_],
    mut types: TypeArena,
    mut interner: StringInterner,
) -> Optional[TypeId]:
    """Resolves `__mlir_type.<prim>` including builtin floats, vectors, and validated dialect types.
    """
    if case .some(tid) = resolve_mlir_primitive_type(attr_name, types):
        return tid
    var s = String(attr_name)
    if _is_valid_mlir_builtin_float(s) or _is_valid_mlir_vector_type(s):
        return types.intern(TypeKind.mlir_opaque_type(interner.intern(s)))
    var bytes = s.as_bytes()
    var n = len(bytes)
    if n >= 3 and bytes[0] == UInt8(ord("!")):
        var dot_pos = -1
        var lt_pos = -1
        for i in range(1, n):
            var b = bytes[i]
            if b == UInt8(ord("<")):
                lt_pos = i
                break
            if b == UInt8(ord(".")) and dot_pos < 0:
                dot_pos = i
        if dot_pos > 1:
            var name_end = lt_pos if lt_pos >= 0 else n
            if dot_pos + 1 < name_end:
                var has_params = lt_pos >= 0
                if not has_params or _has_balanced_angle_params(
                    bytes, lt_pos, n
                ):
                    var dialect = String(s[byte=1:dot_pos])
                    var type_name = String(s[byte = dot_pos + 1 : name_end])
                    var inner = String(
                        s[byte = lt_pos + 1 : n - 1]
                    ) if has_params else String("")
                    if _is_valid_mlir_dialect_type_pair(
                        dialect, type_name, has_params, inner
                    ):
                        if s == "!kgen.pointer<none>":
                            return types.intern(
                                TypeKind.pointer_type(
                                    types.none_type(), 0, False
                                )
                            )
                        if s == "!pop.int_literal":
                            return types.intern(TypeKind.pop_int_literal_type())
                        if s == "!pop.float_literal":
                            return types.intern(
                                TypeKind.pop_float_literal_type()
                            )
                        return types.intern(
                            TypeKind.mlir_opaque_type(interner.intern(s))
                        )
    return None


def parse_kgen_dtype_constant_code(name: StringSpan[_]) -> Optional[UInt16]:
    """Maps MLIR `#kgen.dtype.constant<NAME>` or Mojo `DType.<name>` to canonical KGEN DType code.
    """
    if name == "bool":
        return UInt16(1)
    if name == "index" or name == "int":
        return UInt16(3)
    if name == "uindex" or name == "uint":
        return UInt16(4)
    if name == "ui1" or name == "_uint1":
        return UInt16(128)
    if name == "ui2" or name == "_uint2":
        return UInt16(130)
    if name == "ui4" or name == "_uint4":
        return UInt16(132)
    if name == "ui8" or name == "uint8":
        return UInt16(134)
    if name == "si8" or name == "int8":
        return UInt16(135)
    if name == "ui16" or name == "uint16":
        return UInt16(136)
    if name == "si16" or name == "int16":
        return UInt16(137)
    if name == "ui32" or name == "uint32":
        return UInt16(138)
    if name == "si32" or name == "int32":
        return UInt16(139)
    if name == "ui64" or name == "uint64":
        return UInt16(140)
    if name == "si64" or name == "int64":
        return UInt16(141)
    if name == "ui128" or name == "uint128":
        return UInt16(142)
    if name == "si128" or name == "int128":
        return UInt16(143)
    if name == "ui256" or name == "uint256":
        return UInt16(144)
    if name == "si256" or name == "int256":
        return UInt16(145)
    if name == "f4e2m1fn" or name == "float4_e2m1fn":
        return UInt16(70)
    if name == "f6e2m3fn" or name == "float6_e2m3fn":
        return UInt16(71)
    if name == "f6e3m2fn" or name == "float6_e3m2fn":
        return UInt16(72)
    if name == "f8e8m0fnu" or name == "float8_e8m0fnu":
        return UInt16(73)
    if name == "f8e3m4" or name == "float8_e3m4":
        return UInt16(74)
    if name == "f8e4m3fn" or name == "float8_e4m3fn":
        return UInt16(75)
    if name == "f8e4m3fnuz" or name == "float8_e4m3fnuz":
        return UInt16(76)
    if name == "f8e5m2" or name == "float8_e5m2":
        return UInt16(77)
    if name == "f8e5m2fnuz" or name == "float8_e5m2fnuz":
        return UInt16(78)
    if name == "f16" or name == "float16":
        return UInt16(79)
    if name == "bf16" or name == "bfloat16":
        return UInt16(80)
    if name == "f32" or name == "float32":
        return UInt16(81)
    if name == "f64" or name == "float64":
        return UInt16(82)
    return None


def kgen_dtype_byte_size(dt: UInt16) -> Optional[Int64]:
    """Returns exact byte size of a concrete KGEN `DType` code on 64-bit host,
    or `None` if unknown/symbolic."""
    if dt == 1 or (dt >= 73 and dt <= 78) or dt == 134 or dt == 135:
        return Int64(1)
    if dt == 79 or dt == 80 or dt == 136 or dt == 137:
        return Int64(2)
    if dt == 81 or dt == 138 or dt == 139:
        return Int64(4)
    if dt == 3 or dt == 4 or dt == 13 or dt == 82 or dt == 140 or dt == 141:
        return Int64(8)
    if dt == 142 or dt == 143:
        return Int64(16)
    if dt == 144 or dt == 145:
        return Int64(32)
    return None


def _parse_signed_int64_str(s: StringSpan[_]) -> Optional[Int64]:
    var bytes = s.as_bytes()
    var n = len(bytes)
    var i = 0
    while i < n and (
        bytes[i] == UInt8(ord(" ")) or bytes[i] == UInt8(ord("\t"))
    ):
        i += 1
    var end = n
    while end > i and (
        bytes[end - 1] == UInt8(ord(" ")) or bytes[end - 1] == UInt8(ord("\t"))
    ):
        end -= 1
    if i >= end:
        return None
    var neg = False
    if bytes[i] == UInt8(ord("-")):
        neg = True
        i += 1
    elif bytes[i] == UInt8(ord("+")):
        i += 1
    if i >= end:
        return None
    var acc: Int64 = 0
    for k in range(i, end):
        var b = bytes[k]
        if b < UInt8(ord("0")) or b > UInt8(ord("9")):
            return None
        acc = acc * 10 + Int64(b - UInt8(ord("0")))
    return -acc if neg else acc


def parse_mlir_attr_struct_int_val(attr_text: StringSpan[_]) -> Optional[Int64]:
    """Extracts integer literal `N` from `#lit.struct<{_mlir_value = N}> : ` or similar single-field MLIR struct attrs.
    """
    var s = String(attr_text)
    var eq_pos = s.find("_mlir_value")
    if not eq_pos:
        eq_pos = s.find("=")
    if case .some(eq_i) = eq_pos:
        var bytes = s.as_bytes()
        var n = len(bytes)
        var p = eq_i
        while p < n and bytes[p] != UInt8(ord("=")):
            p += 1
        if p < n:
            p += 1
            while p < n and (
                bytes[p] == UInt8(ord(" ")) or bytes[p] == UInt8(ord("\t"))
            ):
                p += 1
            var start = p
            if p < n and (
                bytes[p] == UInt8(ord("-")) or bytes[p] == UInt8(ord("+"))
            ):
                p += 1
            while (
                p < n
                and bytes[p] >= UInt8(ord("0"))
                and bytes[p] <= UInt8(ord("9"))
            ):
                p += 1
            if p > start:
                return _parse_signed_int64_str(s[byte=start:p])
    return None


def parse_mlir_attr_type_and_val(
    attr_str: StringSpan[_], mut types: TypeArena, mut interner: StringInterner
) -> Tuple[TypeId, Int, Int64]:
    """Parses `__mlir_attr.<attr_str>` into `(type_id, val_tag, val_int)`.
    `val_tag`: 0 = none, 1 = dtype_val(UInt16), 2 = bool_val, 3 = int_val."""
    var s = String(attr_str)
    if case .some(sep) = s.rfind(" : "):
        var val_part = String(s[byte=0:sep]).strip()
        var type_part = String(s[byte = sep + 3 :]).strip()
        if val_part.startswith("#pop<int_literal_cmp<"):
            return (types.intern(TypeKind.mlir_int_type(1, False)), 0, 0)
        if type_part == "!kgen.dtype":
            var dt_tid = types.dtype_type()
            var pfx = String("#kgen.dtype.constant<")
            if val_part.startswith(pfx) and val_part.endswith(">"):
                var inner_nm = val_part[
                    byte = pfx.byte_length() : val_part.byte_length() - 1
                ]
                if case .some(code) = parse_kgen_dtype_constant_code(inner_nm):
                    return (dt_tid, 1, Int64(code))
            return (dt_tid, 0, 0)
        if case .some(res_tid) = resolve_mlir_primitive_type(
            type_part, types, interner
        ):
            if val_part == "#kgen.simd<true>" or val_part == "true":
                return (res_tid, 2, 1)
            if val_part == "#kgen.simd<false>" or val_part == "false":
                return (res_tid, 2, 0)
            var simd_pfx = String("#kgen.simd<")
            if val_part.startswith(simd_pfx) and val_part.endswith(">"):
                var inner_v = val_part[
                    byte = simd_pfx.byte_length() : val_part.byte_length() - 1
                ]
                if case .some(iv) = _parse_signed_int64_str(inner_v):
                    return (res_tid, 3, iv)
            if case .some(iv2) = _parse_signed_int64_str(val_part):
                return (res_tid, 3, iv2)
            return (res_tid, 0, 0)
    if s == "true":
        return (types.intern(TypeKind.mlir_int_type(1, False)), 2, 1)
    if s == "false":
        return (types.intern(TypeKind.mlir_int_type(1, False)), 2, 0)
    if s.startswith("#pop.float_literal<"):
        return (types.intern(TypeKind.pop_float_literal_type()), 0, 0)
    if s.startswith("#pop.int_literal<"):
        return (types.intern(TypeKind.pop_int_literal_type()), 0, 0)
    return (
        types.intern(
            TypeKind.mlir_opaque_type(interner.intern("!kgen.deferred"))
        ),
        0,
        0,
    )
