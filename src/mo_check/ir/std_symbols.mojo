"""Tier-B nominal stdlib symbol registry (`StdSymbols`) and `StdSymbolKind`.

This is the single canonical place in Layer L0 (`ir/`) that maps stdlib
declaration names (including Mojo 1.3.0 canonical names and legacy rename
aliases) onto `StdSymbolKind` and 64-bit trait masks.

Invariants:
- **Shadowing-safe**: When `std` is mounted (`mounted == True`), all queries
  match strictly by registered `DeclId` — a user-defined `struct Span`,
  `struct List`, or `trait Copyable` has a distinct `DeclId` and always
  resolves to `StdSymbolKind.none` / `trait_bit == 0`.
- **Rename-resilient**: Canonical Mojo 1.3.0 names (`StringSpan`, `Array`,
  `ImmAnyOrigin`, `Deinitable`, `EnumLike`, etc.) and legacy aliases
  (`StringSlice`, `InlineArray`, `ImmutAnyOrigin`, `ImplicitlyDestructible`,
  etc.) register under the same `StdSymbolKind`.
- **Unmounted-safe**: When `std` is not mounted (`--disable-prebuilt-packages`
  without `-I .../stdlib`), `mounted == False` and every `kind_of_*` /
  `trait_bit` / `is_std_*` query cleanly returns `.none` / `0` / `False`.
- **Read-only Phase 5**: Every query method takes `self` by `imm`.
"""

from std.collections import Dict, List, Optional
from .decls import DeclArena, DeclKind, ScopeArena
from .ids import DeclId, ScopeId, SliceSpan, TypeId
from .interner import StringInterner
from .param_expr import ParamExprStore
from .types import TypeArena, TypeKind


enum StdSymbolKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Canonical identity of well-known stdlib types, traits, and aliases."""

    case none

    # Numeric, DType & AddressSpace
    case int_type
    case uint_type
    case int_literal
    case float_literal
    case bool_type
    case simd
    case scalar
    case simd_length
    case dtype
    case address_space
    case int8
    case int16
    case int32
    case int64
    case int128
    case int256
    case uint8
    case uint16
    case uint32
    case uint64
    case uint128
    case uint256
    case float16
    case bfloat16
    case float32
    case float64
    case float8_e4m3fn
    case float8_e4m3fnuz
    case float8_e5m2
    case float8_e5m2fnuz
    case float8_e8m0fnu
    case float4_e2m1fn

    # Strings
    case string
    case string_literal
    case static_string
    case string_span

    # Pointers & Origins
    case pointer
    case mut_pointer
    case imm_pointer
    case unsafe_pointer
    case mut_unsafe_pointer
    case imm_unsafe_pointer
    case opaque_pointer
    case mut_opaque_pointer
    case imm_opaque_pointer
    case owned_pointer
    case arc_pointer
    case origin
    case mut_origin
    case imm_origin
    case origin_set
    case any_origin
    case mut_any_origin
    case imm_any_origin
    case untracked_origin
    case mut_untracked_origin
    case imm_untracked_origin
    case static_origin
    case mut_static_origin
    case imm_static_origin
    case external_origin
    case mut_external_origin
    case imm_external_origin

    # Containers & Views
    case tuple
    case list
    case dict
    case set
    case array
    case span
    case mut_span
    case imm_span
    case slice
    case contiguous_slice
    case optional
    case optional_reg
    case variant
    case maybe_uninit
    case deque
    case string_dict
    case kwargs_dict

    # Variadics
    case type_list
    case parameter_list
    case variadic_pack
    case variadic_list
    case variadic_list_mem
    case variadic

    # Traits
    case any_type
    case movable
    case copyable
    case implicitly_copyable
    case deinitable
    case register_passable
    case trivial_register_passable
    case defaultable
    case equatable
    case comparable
    case hashable
    case key_element
    case indexer
    case boolable
    case enum_like
    case sized
    case writable
    case unknown_destructibility

    # Meta / Control / Target / Reflection
    case none_type
    case never
    case some
    case error
    case compilation_target
    case reflected
    case coroutine
    case raising_coroutine
    case mlir_type_struct


struct StdNumericDecls(TrivialRegisterPassable):
    """Canonical stdlib numeric, boolean, DType, and AddressSpace decls/types.
    """

    var int_decl: DeclId
    var uint_decl: DeclId
    var int_literal_decl: DeclId
    var float_literal_decl: DeclId
    var bool_decl: DeclId
    var simd_decl: DeclId
    var scalar_decl: DeclId
    var simd_length_decl: DeclId
    var dtype_decl: DeclId
    var address_space_decl: DeclId
    var int8_decl: DeclId
    var int16_decl: DeclId
    var int32_decl: DeclId
    var int64_decl: DeclId
    var int128_decl: DeclId
    var int256_decl: DeclId
    var uint8_decl: DeclId
    var uint16_decl: DeclId
    var uint32_decl: DeclId
    var uint64_decl: DeclId
    var uint128_decl: DeclId
    var uint256_decl: DeclId
    var float16_decl: DeclId
    var bfloat16_decl: DeclId
    var float32_decl: DeclId
    var float64_decl: DeclId
    var bool_tid: TypeId
    var dtype_tid: TypeId
    var address_space_tid: TypeId
    var int_tid: TypeId
    var uint_tid: TypeId

    def __init__(out self):
        self.int_decl = DeclId.INVALID
        self.uint_decl = DeclId.INVALID
        self.int_literal_decl = DeclId.INVALID
        self.float_literal_decl = DeclId.INVALID
        self.bool_decl = DeclId.INVALID
        self.simd_decl = DeclId.INVALID
        self.scalar_decl = DeclId.INVALID
        self.simd_length_decl = DeclId.INVALID
        self.dtype_decl = DeclId.INVALID
        self.address_space_decl = DeclId.INVALID
        self.int8_decl = DeclId.INVALID
        self.int16_decl = DeclId.INVALID
        self.int32_decl = DeclId.INVALID
        self.int64_decl = DeclId.INVALID
        self.int128_decl = DeclId.INVALID
        self.int256_decl = DeclId.INVALID
        self.uint8_decl = DeclId.INVALID
        self.uint16_decl = DeclId.INVALID
        self.uint32_decl = DeclId.INVALID
        self.uint64_decl = DeclId.INVALID
        self.uint128_decl = DeclId.INVALID
        self.uint256_decl = DeclId.INVALID
        self.float16_decl = DeclId.INVALID
        self.bfloat16_decl = DeclId.INVALID
        self.float32_decl = DeclId.INVALID
        self.float64_decl = DeclId.INVALID
        self.bool_tid = TypeId.INVALID
        self.dtype_tid = TypeId.INVALID
        self.address_space_tid = TypeId.INVALID
        self.int_tid = TypeId.INVALID
        self.uint_tid = TypeId.INVALID


struct StdStringDecls(TrivialRegisterPassable):
    """Canonical stdlib string decls and 0-param canonical TypeIds."""

    var string_decl: DeclId
    var string_literal_decl: DeclId
    var static_string_decl: DeclId
    var string_span_decl: DeclId
    var string_tid: TypeId
    var static_string_tid: TypeId

    def __init__(out self):
        self.string_decl = DeclId.INVALID
        self.string_literal_decl = DeclId.INVALID
        self.static_string_decl = DeclId.INVALID
        self.string_span_decl = DeclId.INVALID
        self.string_tid = TypeId.INVALID
        self.static_string_tid = TypeId.INVALID


struct StdPointerOriginDecls(TrivialRegisterPassable):
    """Canonical stdlib pointer and origin decls."""

    var pointer_decl: DeclId
    var mut_pointer_decl: DeclId
    var imm_pointer_decl: DeclId
    var unsafe_pointer_decl: DeclId
    var mut_unsafe_pointer_decl: DeclId
    var imm_unsafe_pointer_decl: DeclId
    var opaque_pointer_decl: DeclId
    var mut_opaque_pointer_decl: DeclId
    var imm_opaque_pointer_decl: DeclId
    var owned_pointer_decl: DeclId
    var arc_pointer_decl: DeclId
    var origin_decl: DeclId
    var mut_origin_decl: DeclId
    var imm_origin_decl: DeclId
    var origin_set_decl: DeclId
    var any_origin_decl: DeclId
    var mut_any_origin_decl: DeclId
    var imm_any_origin_decl: DeclId
    var untracked_origin_decl: DeclId
    var mut_untracked_origin_decl: DeclId
    var imm_untracked_origin_decl: DeclId
    var static_origin_decl: DeclId
    var mut_static_origin_decl: DeclId
    var imm_static_origin_decl: DeclId
    var external_origin_decl: DeclId
    var mut_external_origin_decl: DeclId
    var imm_external_origin_decl: DeclId

    def __init__(out self):
        self.pointer_decl = DeclId.INVALID
        self.mut_pointer_decl = DeclId.INVALID
        self.imm_pointer_decl = DeclId.INVALID
        self.unsafe_pointer_decl = DeclId.INVALID
        self.mut_unsafe_pointer_decl = DeclId.INVALID
        self.imm_unsafe_pointer_decl = DeclId.INVALID
        self.opaque_pointer_decl = DeclId.INVALID
        self.mut_opaque_pointer_decl = DeclId.INVALID
        self.imm_opaque_pointer_decl = DeclId.INVALID
        self.owned_pointer_decl = DeclId.INVALID
        self.arc_pointer_decl = DeclId.INVALID
        self.origin_decl = DeclId.INVALID
        self.mut_origin_decl = DeclId.INVALID
        self.imm_origin_decl = DeclId.INVALID
        self.origin_set_decl = DeclId.INVALID
        self.any_origin_decl = DeclId.INVALID
        self.mut_any_origin_decl = DeclId.INVALID
        self.imm_any_origin_decl = DeclId.INVALID
        self.untracked_origin_decl = DeclId.INVALID
        self.mut_untracked_origin_decl = DeclId.INVALID
        self.imm_untracked_origin_decl = DeclId.INVALID
        self.static_origin_decl = DeclId.INVALID
        self.mut_static_origin_decl = DeclId.INVALID
        self.imm_static_origin_decl = DeclId.INVALID
        self.external_origin_decl = DeclId.INVALID
        self.mut_external_origin_decl = DeclId.INVALID
        self.imm_external_origin_decl = DeclId.INVALID


struct StdContainerDecls(TrivialRegisterPassable):
    """Canonical stdlib container, view, and sum-type decls."""

    var tuple_decl: DeclId
    var list_decl: DeclId
    var dict_decl: DeclId
    var set_decl: DeclId
    var array_decl: DeclId
    var span_decl: DeclId
    var mut_span_decl: DeclId
    var imm_span_decl: DeclId
    var slice_decl: DeclId
    var contiguous_slice_decl: DeclId
    var optional_decl: DeclId
    var optional_reg_decl: DeclId
    var variant_decl: DeclId
    var maybe_uninit_decl: DeclId
    var deque_decl: DeclId
    var string_dict_decl: DeclId
    var kwargs_dict_decl: DeclId

    def __init__(out self):
        self.tuple_decl = DeclId.INVALID
        self.list_decl = DeclId.INVALID
        self.dict_decl = DeclId.INVALID
        self.set_decl = DeclId.INVALID
        self.array_decl = DeclId.INVALID
        self.span_decl = DeclId.INVALID
        self.mut_span_decl = DeclId.INVALID
        self.imm_span_decl = DeclId.INVALID
        self.slice_decl = DeclId.INVALID
        self.contiguous_slice_decl = DeclId.INVALID
        self.optional_decl = DeclId.INVALID
        self.optional_reg_decl = DeclId.INVALID
        self.variant_decl = DeclId.INVALID
        self.maybe_uninit_decl = DeclId.INVALID
        self.deque_decl = DeclId.INVALID
        self.string_dict_decl = DeclId.INVALID
        self.kwargs_dict_decl = DeclId.INVALID


struct StdVariadicDecls(TrivialRegisterPassable):
    """Canonical stdlib variadic list/pack decls."""

    var type_list_decl: DeclId
    var parameter_list_decl: DeclId
    var variadic_pack_decl: DeclId
    var variadic_list_decl: DeclId
    var variadic_list_mem_decl: DeclId
    var variadic_decl: DeclId

    def __init__(out self):
        self.type_list_decl = DeclId.INVALID
        self.parameter_list_decl = DeclId.INVALID
        self.variadic_pack_decl = DeclId.INVALID
        self.variadic_list_decl = DeclId.INVALID
        self.variadic_list_mem_decl = DeclId.INVALID
        self.variadic_decl = DeclId.INVALID


struct StdTraitDecls(TrivialRegisterPassable):
    """Canonical stdlib core trait decls."""

    var any_type_decl: DeclId
    var movable_decl: DeclId
    var copyable_decl: DeclId
    var implicitly_copyable_decl: DeclId
    var deinitable_decl: DeclId
    var register_passable_decl: DeclId
    var trivial_register_passable_decl: DeclId
    var defaultable_decl: DeclId
    var equatable_decl: DeclId
    var comparable_decl: DeclId
    var hashable_decl: DeclId
    var key_element_decl: DeclId
    var indexer_decl: DeclId
    var boolable_decl: DeclId
    var enum_like_decl: DeclId
    var sized_decl: DeclId
    var writable_decl: DeclId
    var unknown_destructibility_decl: DeclId

    def __init__(out self):
        self.any_type_decl = DeclId.INVALID
        self.movable_decl = DeclId.INVALID
        self.copyable_decl = DeclId.INVALID
        self.implicitly_copyable_decl = DeclId.INVALID
        self.deinitable_decl = DeclId.INVALID
        self.register_passable_decl = DeclId.INVALID
        self.trivial_register_passable_decl = DeclId.INVALID
        self.defaultable_decl = DeclId.INVALID
        self.equatable_decl = DeclId.INVALID
        self.comparable_decl = DeclId.INVALID
        self.hashable_decl = DeclId.INVALID
        self.key_element_decl = DeclId.INVALID
        self.indexer_decl = DeclId.INVALID
        self.boolable_decl = DeclId.INVALID
        self.enum_like_decl = DeclId.INVALID
        self.sized_decl = DeclId.INVALID
        self.writable_decl = DeclId.INVALID
        self.unknown_destructibility_decl = DeclId.INVALID


struct StdMetaDecls(TrivialRegisterPassable):
    """Canonical stdlib meta, control-flow, target, and reflection decls."""

    var none_type_decl: DeclId
    var never_decl: DeclId
    var some_decl: DeclId
    var error_decl: DeclId
    var compilation_target_decl: DeclId
    var reflected_decl: DeclId
    var coroutine_decl: DeclId
    var raising_coroutine_decl: DeclId
    var mlir_type_struct_decl: DeclId
    var none_type_tid: TypeId
    var never_tid: TypeId
    var error_tid: TypeId
    var mlir_type_struct_tid: TypeId

    def __init__(out self):
        self.none_type_decl = DeclId.INVALID
        self.never_decl = DeclId.INVALID
        self.some_decl = DeclId.INVALID
        self.error_decl = DeclId.INVALID
        self.compilation_target_decl = DeclId.INVALID
        self.reflected_decl = DeclId.INVALID
        self.coroutine_decl = DeclId.INVALID
        self.raising_coroutine_decl = DeclId.INVALID
        self.mlir_type_struct_decl = DeclId.INVALID
        self.none_type_tid = TypeId.INVALID
        self.never_tid = TypeId.INVALID
        self.error_tid = TypeId.INVALID
        self.mlir_type_struct_tid = TypeId.INVALID


struct StdSymbols(Movable):
    """Nominal stdlib symbol table attached to `MojocArenas`.

    Populated identically when `std` mounts from either `std.mojoc` or
    `-I Mojo/stdlib`. All query methods take `self` by `imm` so Phase 5
    remains statically read-only.
    """

    comptime TRAIT_BIT_ANY_TYPE: UInt64 = 1 << 0
    comptime TRAIT_BIT_MOVABLE: UInt64 = 1 << 1
    comptime TRAIT_BIT_COPYABLE: UInt64 = 1 << 2
    comptime TRAIT_BIT_IMPLICITLY_COPYABLE: UInt64 = 1 << 3
    comptime TRAIT_BIT_DEINITABLE: UInt64 = 1 << 4
    comptime TRAIT_BIT_REGISTER_PASSABLE: UInt64 = 1 << 5
    comptime TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE: UInt64 = 1 << 6
    comptime TRAIT_BIT_DEFAULTABLE: UInt64 = 1 << 7
    comptime TRAIT_BIT_EQUATABLE: UInt64 = 1 << 8
    comptime TRAIT_BIT_COMPARABLE: UInt64 = 1 << 9
    comptime TRAIT_BIT_HASHABLE: UInt64 = 1 << 10
    comptime TRAIT_BIT_KEY_ELEMENT: UInt64 = 1 << 11
    comptime TRAIT_BIT_INDEXER: UInt64 = 1 << 12
    comptime TRAIT_BIT_BOOLABLE: UInt64 = 1 << 13
    comptime TRAIT_BIT_ENUM_LIKE: UInt64 = 1 << 14
    comptime TRAIT_BIT_SIZED: UInt64 = 1 << 15
    comptime TRAIT_BIT_WRITABLE: UInt64 = 1 << 16
    comptime TRAIT_BIT_UNKNOWN_DESTRUCTIBILITY: UInt64 = 1 << 17

    var mounted: Bool
    var numeric: StdNumericDecls
    var strings: StdStringDecls
    var pointers: StdPointerOriginDecls
    var containers: StdContainerDecls
    var variadics: StdVariadicDecls
    var traits: StdTraitDecls
    var meta: StdMetaDecls
    var _decl_to_kind: Dict[DeclId, StdSymbolKind]
    var _trait_bits: Dict[DeclId, UInt64]
    var _kind_priority: Dict[StdSymbolKind, UInt8]

    def __init__(out self):
        self.mounted = False
        self.numeric = StdNumericDecls()
        self.strings = StdStringDecls()
        self.pointers = StdPointerOriginDecls()
        self.containers = StdContainerDecls()
        self.variadics = StdVariadicDecls()
        self.traits = StdTraitDecls()
        self.meta = StdMetaDecls()
        self._decl_to_kind = Dict[DeclId, StdSymbolKind]()
        self._trait_bits = Dict[DeclId, UInt64]()
        self._kind_priority = Dict[StdSymbolKind, UInt8]()

    # ------------------------------------------------------------------
    # Static Name Classification (Single Source of Truth in Layer L0)
    # ------------------------------------------------------------------

    @staticmethod
    def classify_name(name: StringSpan[_]) -> Tuple[StdSymbolKind, Bool]:
        """Classify a stdlib symbol name -> `(StdSymbolKind, is_canonical)`.

        Collapses Mojo 1.3.0 canonical names (`is_canonical = True`) and legacy
        rename aliases (`is_canonical = False`) onto the same `StdSymbolKind`.
        """
        if name.byte_length() == 0:
            return (StdSymbolKind.none, False)
        var s = String(name)
        # Numeric, DType & AddressSpace
        if s == "Int":
            return (StdSymbolKind.int_type, True)
        if s == "UInt":
            return (StdSymbolKind.uint_type, True)
        if s == "IntLiteral":
            return (StdSymbolKind.int_literal, True)
        if s == "FloatLiteral":
            return (StdSymbolKind.float_literal, True)
        if s == "Bool":
            return (StdSymbolKind.bool_type, True)
        if s == "SIMD":
            return (StdSymbolKind.simd, True)
        if s == "Scalar":
            return (StdSymbolKind.scalar, True)
        if s == "SIMDLength":
            return (StdSymbolKind.simd_length, True)
        if s == "DType":
            return (StdSymbolKind.dtype, True)
        if s == "AddressSpace":
            return (StdSymbolKind.address_space, True)
        if s == "Int8":
            return (StdSymbolKind.int8, True)
        if s == "Int16":
            return (StdSymbolKind.int16, True)
        if s == "Int32":
            return (StdSymbolKind.int32, True)
        if s == "Int64":
            return (StdSymbolKind.int64, True)
        if s == "Int128":
            return (StdSymbolKind.int128, True)
        if s == "Int256":
            return (StdSymbolKind.int256, True)
        if s == "UInt8":
            return (StdSymbolKind.uint8, True)
        if s == "Byte":
            return (StdSymbolKind.uint8, False)
        if s == "UInt16":
            return (StdSymbolKind.uint16, True)
        if s == "UInt32":
            return (StdSymbolKind.uint32, True)
        if s == "UInt64":
            return (StdSymbolKind.uint64, True)
        if s == "UInt128":
            return (StdSymbolKind.uint128, True)
        if s == "UInt256":
            return (StdSymbolKind.uint256, True)
        if s == "Float16":
            return (StdSymbolKind.float16, True)
        if s == "BFloat16":
            return (StdSymbolKind.bfloat16, True)
        if s == "Float32":
            return (StdSymbolKind.float32, True)
        if s == "Float64":
            return (StdSymbolKind.float64, True)
        if s == "Float8_e4m3fn":
            return (StdSymbolKind.float8_e4m3fn, True)
        if s == "Float8_e4m3fnuz":
            return (StdSymbolKind.float8_e4m3fnuz, True)
        if s == "Float8_e5m2":
            return (StdSymbolKind.float8_e5m2, True)
        if s == "Float8_e5m2fnuz":
            return (StdSymbolKind.float8_e5m2fnuz, True)
        if s == "Float8_e8m0fnu":
            return (StdSymbolKind.float8_e8m0fnu, True)
        if s == "Float4_e2m1fn":
            return (StdSymbolKind.float4_e2m1fn, True)

        # Strings
        if s == "String":
            return (StdSymbolKind.string, True)
        if s == "StringLiteral":
            return (StdSymbolKind.string_literal, True)
        if s == "StaticString":
            return (StdSymbolKind.static_string, True)
        if s == "StringSpan":
            return (StdSymbolKind.string_span, True)
        if s == "StringSlice":
            return (StdSymbolKind.string_span, False)

        # Pointers & Origins
        if s == "Pointer":
            return (StdSymbolKind.pointer, True)
        if s == "MutPointer":
            return (StdSymbolKind.mut_pointer, True)
        if s == "ImmPointer":
            return (StdSymbolKind.imm_pointer, True)
        if s == "ImmutPointer":
            return (StdSymbolKind.imm_pointer, False)
        if s == "UnsafePointer":
            return (StdSymbolKind.unsafe_pointer, True)
        if s == "MutUnsafePointer":
            return (StdSymbolKind.mut_unsafe_pointer, True)
        if s == "ImmUnsafePointer":
            return (StdSymbolKind.imm_unsafe_pointer, True)
        if s == "ImmutUnsafePointer":
            return (StdSymbolKind.imm_unsafe_pointer, False)
        if s == "OpaquePointer":
            return (StdSymbolKind.opaque_pointer, True)
        if s == "MutOpaquePointer":
            return (StdSymbolKind.mut_opaque_pointer, True)
        if s == "ImmOpaquePointer":
            return (StdSymbolKind.imm_opaque_pointer, True)
        if s == "ImmutOpaquePointer":
            return (StdSymbolKind.imm_opaque_pointer, False)
        if s == "OwnedPointer":
            return (StdSymbolKind.owned_pointer, True)
        if s == "ArcPointer":
            return (StdSymbolKind.arc_pointer, True)
        if s == "Origin":
            return (StdSymbolKind.origin, True)
        if s == "_Origin":
            return (StdSymbolKind.origin, False)
        if s == "MutOrigin":
            return (StdSymbolKind.mut_origin, True)
        if s == "ImmOrigin":
            return (StdSymbolKind.imm_origin, True)
        if s == "ImmutOrigin":
            return (StdSymbolKind.imm_origin, False)
        if s == "OriginSet":
            return (StdSymbolKind.origin_set, True)
        if s == "AnyOrigin":
            return (StdSymbolKind.any_origin, True)
        if s == "UnsafeAnyOrigin":
            return (StdSymbolKind.any_origin, False)
        if s == "MutAnyOrigin":
            return (StdSymbolKind.mut_any_origin, True)
        if s == "MutUnsafeAnyOrigin":
            return (StdSymbolKind.mut_any_origin, False)
        if s == "ImmAnyOrigin":
            return (StdSymbolKind.imm_any_origin, True)
        if (
            s == "ImmutAnyOrigin"
            or s == "ImmUnsafeAnyOrigin"
            or s == "ImmutUnsafeAnyOrigin"
        ):
            return (StdSymbolKind.imm_any_origin, False)
        if s == "UnsafeUntrackedOrigin":
            return (StdSymbolKind.untracked_origin, True)
        if s == "UntrackedOrigin":
            return (StdSymbolKind.untracked_origin, False)
        if s == "MutUnsafeUntrackedOrigin":
            return (StdSymbolKind.mut_untracked_origin, True)
        if s == "MutUntrackedOrigin":
            return (StdSymbolKind.mut_untracked_origin, False)
        if s == "ImmUnsafeUntrackedOrigin":
            return (StdSymbolKind.imm_untracked_origin, True)
        if (
            s == "ImmutUnsafeUntrackedOrigin"
            or s == "ImmUntrackedOrigin"
            or s == "ImmutUntrackedOrigin"
        ):
            return (StdSymbolKind.imm_untracked_origin, False)
        if s == "StaticOrigin":
            return (StdSymbolKind.static_origin, True)
        if s == "MutStaticOrigin":
            return (StdSymbolKind.mut_static_origin, True)
        if s == "ImmStaticOrigin":
            return (StdSymbolKind.imm_static_origin, True)
        if s == "ImmutStaticOrigin" or s == "StaticConstantOrigin":
            return (StdSymbolKind.imm_static_origin, False)
        if s == "ExternalOrigin":
            return (StdSymbolKind.external_origin, True)
        if s == "MutExternalOrigin":
            return (StdSymbolKind.mut_external_origin, True)
        if s == "ImmExternalOrigin":
            return (StdSymbolKind.imm_external_origin, True)
        if s == "ImmutExternalOrigin":
            return (StdSymbolKind.imm_external_origin, False)

        # Containers & Views
        if s == "Tuple":
            return (StdSymbolKind.tuple, True)
        if s == "List":
            return (StdSymbolKind.list, True)
        if s == "Dict":
            return (StdSymbolKind.dict, True)
        if s == "Set":
            return (StdSymbolKind.set, True)
        if s == "Array":
            return (StdSymbolKind.array, True)
        if s == "InlineArray":
            return (StdSymbolKind.array, False)
        if s == "Span":
            return (StdSymbolKind.span, True)
        if s == "MutSpan":
            return (StdSymbolKind.mut_span, True)
        if s == "ImmSpan":
            return (StdSymbolKind.imm_span, True)
        if s == "ImmutSpan":
            return (StdSymbolKind.imm_span, False)
        if s == "Slice":
            return (StdSymbolKind.slice, True)
        if s == "ContiguousSlice":
            return (StdSymbolKind.contiguous_slice, True)
        if s == "Optional":
            return (StdSymbolKind.optional, True)
        if s == "OptionalReg":
            return (StdSymbolKind.optional_reg, True)
        if s == "Variant":
            return (StdSymbolKind.variant, True)
        if s == "MaybeUninit":
            return (StdSymbolKind.maybe_uninit, True)
        if s == "Deque":
            return (StdSymbolKind.deque, True)
        if s == "StringDict":
            return (StdSymbolKind.string_dict, True)
        if s == "OwnedKwargsDict":
            return (StdSymbolKind.kwargs_dict, True)
        if s == "KwargsDict" or s == "KeywordDict":
            return (StdSymbolKind.kwargs_dict, False)

        # Variadics
        if s == "TypeList":
            return (StdSymbolKind.type_list, True)
        if s == "ParameterList":
            return (StdSymbolKind.parameter_list, True)
        if s == "VariadicPack":
            return (StdSymbolKind.variadic_pack, True)
        if s == "VariadicList":
            return (StdSymbolKind.variadic_list, True)
        if s == "VariadicListMem":
            return (StdSymbolKind.variadic_list_mem, True)
        if s == "Variadic":
            return (StdSymbolKind.variadic, True)

        # Traits
        if s == "AnyType":
            return (StdSymbolKind.any_type, True)
        if s == "_AnyType":
            return (StdSymbolKind.any_type, False)
        if s == "Movable":
            return (StdSymbolKind.movable, True)
        if s == "Copyable":
            return (StdSymbolKind.copyable, True)
        if s == "ExplicitlyCopyable":
            return (StdSymbolKind.copyable, False)
        if s == "ImplicitlyCopyable":
            return (StdSymbolKind.implicitly_copyable, True)
        if s == "Deinitable":
            return (StdSymbolKind.deinitable, True)
        if s == "ImplicitlyDestructible":
            return (StdSymbolKind.deinitable, False)
        if s == "RegisterPassable":
            return (StdSymbolKind.register_passable, True)
        if s == "TrivialRegisterPassable":
            return (StdSymbolKind.trivial_register_passable, True)
        if s == "AnyTrivialRegType":
            return (StdSymbolKind.trivial_register_passable, False)
        if s == "Defaultable":
            return (StdSymbolKind.defaultable, True)
        if s == "Equatable":
            return (StdSymbolKind.equatable, True)
        if s == "Comparable":
            return (StdSymbolKind.comparable, True)
        if s == "Hashable":
            return (StdSymbolKind.hashable, True)
        if s == "KeyElement":
            return (StdSymbolKind.key_element, True)
        if s == "Indexer":
            return (StdSymbolKind.indexer, True)
        if s == "Boolable":
            return (StdSymbolKind.boolable, True)
        if s == "EnumLike":
            return (StdSymbolKind.enum_like, True)
        if s == "Sized":
            return (StdSymbolKind.sized, True)
        if s == "Writable":
            return (StdSymbolKind.writable, True)
        if s == "UnknownDestructibility":
            return (StdSymbolKind.unknown_destructibility, True)

        # Meta / Control / Target / Reflection
        if s == "NoneType":
            return (StdSymbolKind.none_type, True)
        if s == "_NoneType":
            return (StdSymbolKind.none_type, False)
        if s == "Never":
            return (StdSymbolKind.never, True)
        if s == "Some":
            return (StdSymbolKind.some, True)
        if s == "Error":
            return (StdSymbolKind.error, True)
        if s == "CompilationTarget":
            return (StdSymbolKind.compilation_target, True)
        if s == "Reflected":
            return (StdSymbolKind.reflected, True)
        if s == "Coroutine":
            return (StdSymbolKind.coroutine, True)
        if s == "RaisingCoroutine":
            return (StdSymbolKind.raising_coroutine, True)
        if s == "__MLIRType":
            return (StdSymbolKind.mlir_type_struct, True)

        return (StdSymbolKind.none, False)

    @staticmethod
    def classify_sym(
        sym: UInt32, interner: StringInterner
    ) -> Tuple[StdSymbolKind, Bool]:
        if sym == 0:
            return (StdSymbolKind.none, False)
        return Self.classify_name(interner.resolve_ref(sym))

    @staticmethod
    def canonical_name(kind: StdSymbolKind) -> String:
        """Canonical Mojo 1.3.0 spelling for a `StdSymbolKind` (for prelude lookup).
        """
        match kind:
            case .int_type:
                return "Int"
            case .uint_type:
                return "UInt"
            case .int_literal:
                return "IntLiteral"
            case .float_literal:
                return "FloatLiteral"
            case .bool_type:
                return "Bool"
            case .simd:
                return "SIMD"
            case .scalar:
                return "Scalar"
            case .simd_length:
                return "SIMDLength"
            case .dtype:
                return "DType"
            case .address_space:
                return "AddressSpace"
            case .int8:
                return "Int8"
            case .int16:
                return "Int16"
            case .int32:
                return "Int32"
            case .int64:
                return "Int64"
            case .int128:
                return "Int128"
            case .int256:
                return "Int256"
            case .uint8:
                return "UInt8"
            case .uint16:
                return "UInt16"
            case .uint32:
                return "UInt32"
            case .uint64:
                return "UInt64"
            case .uint128:
                return "UInt128"
            case .uint256:
                return "UInt256"
            case .float16:
                return "Float16"
            case .bfloat16:
                return "BFloat16"
            case .float32:
                return "Float32"
            case .float64:
                return "Float64"
            case .float8_e4m3fn:
                return "Float8_e4m3fn"
            case .float8_e4m3fnuz:
                return "Float8_e4m3fnuz"
            case .float8_e5m2:
                return "Float8_e5m2"
            case .float8_e5m2fnuz:
                return "Float8_e5m2fnuz"
            case .float8_e8m0fnu:
                return "Float8_e8m0fnu"
            case .float4_e2m1fn:
                return "Float4_e2m1fn"
            case .string:
                return "String"
            case .string_literal:
                return "StringLiteral"
            case .static_string:
                return "StaticString"
            case .string_span:
                return "StringSpan"
            case .pointer:
                return "Pointer"
            case .mut_pointer:
                return "MutPointer"
            case .imm_pointer:
                return "ImmPointer"
            case .unsafe_pointer:
                return "UnsafePointer"
            case .mut_unsafe_pointer:
                return "MutUnsafePointer"
            case .imm_unsafe_pointer:
                return "ImmUnsafePointer"
            case .opaque_pointer:
                return "OpaquePointer"
            case .mut_opaque_pointer:
                return "MutOpaquePointer"
            case .imm_opaque_pointer:
                return "ImmOpaquePointer"
            case .owned_pointer:
                return "OwnedPointer"
            case .arc_pointer:
                return "ArcPointer"
            case .origin:
                return "Origin"
            case .mut_origin:
                return "MutOrigin"
            case .imm_origin:
                return "ImmOrigin"
            case .origin_set:
                return "OriginSet"
            case .any_origin:
                return "AnyOrigin"
            case .mut_any_origin:
                return "MutAnyOrigin"
            case .imm_any_origin:
                return "ImmAnyOrigin"
            case .untracked_origin:
                return "UnsafeUntrackedOrigin"
            case .mut_untracked_origin:
                return "MutUnsafeUntrackedOrigin"
            case .imm_untracked_origin:
                return "ImmUnsafeUntrackedOrigin"
            case .static_origin:
                return "StaticOrigin"
            case .mut_static_origin:
                return "MutStaticOrigin"
            case .imm_static_origin:
                return "ImmStaticOrigin"
            case .external_origin:
                return "ExternalOrigin"
            case .mut_external_origin:
                return "MutExternalOrigin"
            case .imm_external_origin:
                return "ImmExternalOrigin"
            case .tuple:
                return "Tuple"
            case .list:
                return "List"
            case .dict:
                return "Dict"
            case .set:
                return "Set"
            case .array:
                return "Array"
            case .span:
                return "Span"
            case .mut_span:
                return "MutSpan"
            case .imm_span:
                return "ImmSpan"
            case .slice:
                return "Slice"
            case .contiguous_slice:
                return "ContiguousSlice"
            case .optional:
                return "Optional"
            case .optional_reg:
                return "OptionalReg"
            case .variant:
                return "Variant"
            case .maybe_uninit:
                return "MaybeUninit"
            case .deque:
                return "Deque"
            case .string_dict:
                return "StringDict"
            case .kwargs_dict:
                return "OwnedKwargsDict"
            case .type_list:
                return "TypeList"
            case .parameter_list:
                return "ParameterList"
            case .variadic_pack:
                return "VariadicPack"
            case .variadic_list:
                return "VariadicList"
            case .variadic_list_mem:
                return "VariadicListMem"
            case .variadic:
                return "Variadic"
            case .any_type:
                return "AnyType"
            case .movable:
                return "Movable"
            case .copyable:
                return "Copyable"
            case .implicitly_copyable:
                return "ImplicitlyCopyable"
            case .deinitable:
                return "Deinitable"
            case .register_passable:
                return "RegisterPassable"
            case .trivial_register_passable:
                return "TrivialRegisterPassable"
            case .defaultable:
                return "Defaultable"
            case .equatable:
                return "Equatable"
            case .comparable:
                return "Comparable"
            case .hashable:
                return "Hashable"
            case .key_element:
                return "KeyElement"
            case .indexer:
                return "Indexer"
            case .boolable:
                return "Boolable"
            case .enum_like:
                return "EnumLike"
            case .sized:
                return "Sized"
            case .writable:
                return "Writable"
            case .unknown_destructibility:
                return "UnknownDestructibility"
            case .none_type:
                return "NoneType"
            case .never:
                return "Never"
            case .some:
                return "Some"
            case .error:
                return "Error"
            case .compilation_target:
                return "CompilationTarget"
            case .reflected:
                return "Reflected"
            case .coroutine:
                return "Coroutine"
            case .raising_coroutine:
                return "RaisingCoroutine"
            case .mlir_type_struct:
                return "__MLIRType"
            case _:
                return ""

    @staticmethod
    def trait_bit_for_kind(kind: StdSymbolKind) -> UInt64:
        """Map a `StdSymbolKind` to its 64-bit trait mask (`0` if non-trait)."""
        match kind:
            case .any_type:
                return Self.TRAIT_BIT_ANY_TYPE
            case .movable:
                return Self.TRAIT_BIT_MOVABLE
            case .copyable:
                return Self.TRAIT_BIT_COPYABLE
            case .implicitly_copyable:
                return Self.TRAIT_BIT_IMPLICITLY_COPYABLE
            case .deinitable:
                return Self.TRAIT_BIT_DEINITABLE
            case .register_passable:
                return Self.TRAIT_BIT_REGISTER_PASSABLE
            case .trivial_register_passable:
                return Self.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
            case .defaultable:
                return Self.TRAIT_BIT_DEFAULTABLE
            case .equatable:
                return Self.TRAIT_BIT_EQUATABLE
            case .comparable:
                return Self.TRAIT_BIT_COMPARABLE
            case .hashable:
                return Self.TRAIT_BIT_HASHABLE
            case .key_element:
                return Self.TRAIT_BIT_KEY_ELEMENT
            case .indexer:
                return Self.TRAIT_BIT_INDEXER
            case .boolable:
                return Self.TRAIT_BIT_BOOLABLE
            case .enum_like:
                return Self.TRAIT_BIT_ENUM_LIKE
            case .sized:
                return Self.TRAIT_BIT_SIZED
            case .writable:
                return Self.TRAIT_BIT_WRITABLE
            case .unknown_destructibility:
                return Self.TRAIT_BIT_UNKNOWN_DESTRUCTIBILITY
            case _:
                return 0

    # ------------------------------------------------------------------
    # Dual-Mount Population (Identical for `std.mojoc` and `-I Mojo/stdlib`)
    # ------------------------------------------------------------------

    @staticmethod
    def _decl_priority(decl_kind: DeclKind, is_canonical: Bool) -> UInt8:
        if (
            decl_kind == DeclKind.struct_decl
            or decl_kind == DeclKind.trait_decl
            or decl_kind == DeclKind.enum_decl
            or decl_kind == DeclKind.union_decl
        ):
            return 4 if is_canonical else 3
        if decl_kind == DeclKind.alias_decl:
            return 2 if is_canonical else 1
        return 0

    def _assign_primary_decl(
        mut self,
        kind: StdSymbolKind,
        decl: DeclId,
        decl_kind: DeclKind,
        priority: UInt8,
        mut types: TypeArena,
    ):
        if priority == 0:
            return
        var prev = self._kind_priority.find(kind).or_else(0)
        var should_set = (kind not in self._kind_priority) or (priority > prev)
        if not should_set:
            return
        self._kind_priority[kind] = priority
        var is_struct = decl_kind == DeclKind.struct_decl
        match kind:
            # Numeric
            case .int_type:
                self.numeric.int_decl = decl
                if is_struct:
                    self.numeric.int_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .uint_type:
                self.numeric.uint_decl = decl
                if is_struct:
                    self.numeric.uint_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .int_literal:
                self.numeric.int_literal_decl = decl
            case .float_literal:
                self.numeric.float_literal_decl = decl
            case .bool_type:
                self.numeric.bool_decl = decl
                if is_struct:
                    self.numeric.bool_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .simd:
                self.numeric.simd_decl = decl
            case .scalar:
                self.numeric.scalar_decl = decl
            case .simd_length:
                self.numeric.simd_length_decl = decl
            case .dtype:
                self.numeric.dtype_decl = decl
                if is_struct:
                    self.numeric.dtype_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .address_space:
                self.numeric.address_space_decl = decl
                if is_struct:
                    self.numeric.address_space_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .int8:
                self.numeric.int8_decl = decl
            case .int16:
                self.numeric.int16_decl = decl
            case .int32:
                self.numeric.int32_decl = decl
            case .int64:
                self.numeric.int64_decl = decl
            case .int128:
                self.numeric.int128_decl = decl
            case .int256:
                self.numeric.int256_decl = decl
            case .uint8:
                self.numeric.uint8_decl = decl
            case .uint16:
                self.numeric.uint16_decl = decl
            case .uint32:
                self.numeric.uint32_decl = decl
            case .uint64:
                self.numeric.uint64_decl = decl
            case .uint128:
                self.numeric.uint128_decl = decl
            case .uint256:
                self.numeric.uint256_decl = decl
            case .float16:
                self.numeric.float16_decl = decl
            case .bfloat16:
                self.numeric.bfloat16_decl = decl
            case .float32:
                self.numeric.float32_decl = decl
            case .float64:
                self.numeric.float64_decl = decl
            # Strings
            case .string:
                self.strings.string_decl = decl
                if is_struct:
                    self.strings.string_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .string_literal:
                self.strings.string_literal_decl = decl
            case .static_string:
                self.strings.static_string_decl = decl
                if is_struct:
                    self.strings.static_string_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .string_span:
                self.strings.string_span_decl = decl
            # Pointers & Origins
            case .pointer:
                self.pointers.pointer_decl = decl
            case .mut_pointer:
                self.pointers.mut_pointer_decl = decl
            case .imm_pointer:
                self.pointers.imm_pointer_decl = decl
            case .unsafe_pointer:
                self.pointers.unsafe_pointer_decl = decl
            case .mut_unsafe_pointer:
                self.pointers.mut_unsafe_pointer_decl = decl
            case .imm_unsafe_pointer:
                self.pointers.imm_unsafe_pointer_decl = decl
            case .opaque_pointer:
                self.pointers.opaque_pointer_decl = decl
            case .mut_opaque_pointer:
                self.pointers.mut_opaque_pointer_decl = decl
            case .imm_opaque_pointer:
                self.pointers.imm_opaque_pointer_decl = decl
            case .owned_pointer:
                self.pointers.owned_pointer_decl = decl
            case .arc_pointer:
                self.pointers.arc_pointer_decl = decl
            case .origin:
                self.pointers.origin_decl = decl
            case .mut_origin:
                self.pointers.mut_origin_decl = decl
            case .imm_origin:
                self.pointers.imm_origin_decl = decl
            case .origin_set:
                self.pointers.origin_set_decl = decl
            case .any_origin:
                self.pointers.any_origin_decl = decl
            case .mut_any_origin:
                self.pointers.mut_any_origin_decl = decl
            case .imm_any_origin:
                self.pointers.imm_any_origin_decl = decl
            case .untracked_origin:
                self.pointers.untracked_origin_decl = decl
            case .mut_untracked_origin:
                self.pointers.mut_untracked_origin_decl = decl
            case .imm_untracked_origin:
                self.pointers.imm_untracked_origin_decl = decl
            case .static_origin:
                self.pointers.static_origin_decl = decl
            case .mut_static_origin:
                self.pointers.mut_static_origin_decl = decl
            case .imm_static_origin:
                self.pointers.imm_static_origin_decl = decl
            case .external_origin:
                self.pointers.external_origin_decl = decl
            case .mut_external_origin:
                self.pointers.mut_external_origin_decl = decl
            case .imm_external_origin:
                self.pointers.imm_external_origin_decl = decl
            # Containers
            case .tuple:
                self.containers.tuple_decl = decl
            case .list:
                self.containers.list_decl = decl
            case .dict:
                self.containers.dict_decl = decl
            case .set:
                self.containers.set_decl = decl
            case .array:
                self.containers.array_decl = decl
            case .span:
                self.containers.span_decl = decl
            case .mut_span:
                self.containers.mut_span_decl = decl
            case .imm_span:
                self.containers.imm_span_decl = decl
            case .slice:
                self.containers.slice_decl = decl
            case .contiguous_slice:
                self.containers.contiguous_slice_decl = decl
            case .optional:
                self.containers.optional_decl = decl
            case .optional_reg:
                self.containers.optional_reg_decl = decl
            case .variant:
                self.containers.variant_decl = decl
            case .maybe_uninit:
                self.containers.maybe_uninit_decl = decl
            case .deque:
                self.containers.deque_decl = decl
            case .string_dict:
                self.containers.string_dict_decl = decl
            case .kwargs_dict:
                self.containers.kwargs_dict_decl = decl
            # Variadics
            case .type_list:
                self.variadics.type_list_decl = decl
            case .parameter_list:
                self.variadics.parameter_list_decl = decl
            case .variadic_pack:
                self.variadics.variadic_pack_decl = decl
            case .variadic_list:
                self.variadics.variadic_list_decl = decl
            case .variadic_list_mem:
                self.variadics.variadic_list_mem_decl = decl
            case .variadic:
                self.variadics.variadic_decl = decl
            # Traits
            case .any_type:
                self.traits.any_type_decl = decl
            case .movable:
                self.traits.movable_decl = decl
            case .copyable:
                self.traits.copyable_decl = decl
            case .implicitly_copyable:
                self.traits.implicitly_copyable_decl = decl
            case .deinitable:
                self.traits.deinitable_decl = decl
            case .register_passable:
                self.traits.register_passable_decl = decl
            case .trivial_register_passable:
                self.traits.trivial_register_passable_decl = decl
            case .defaultable:
                self.traits.defaultable_decl = decl
            case .equatable:
                self.traits.equatable_decl = decl
            case .comparable:
                self.traits.comparable_decl = decl
            case .hashable:
                self.traits.hashable_decl = decl
            case .key_element:
                self.traits.key_element_decl = decl
            case .indexer:
                self.traits.indexer_decl = decl
            case .boolable:
                self.traits.boolable_decl = decl
            case .enum_like:
                self.traits.enum_like_decl = decl
            case .sized:
                self.traits.sized_decl = decl
            case .writable:
                self.traits.writable_decl = decl
            case .unknown_destructibility:
                self.traits.unknown_destructibility_decl = decl
            # Meta
            case .none_type:
                self.meta.none_type_decl = decl
                if is_struct:
                    self.meta.none_type_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .never:
                self.meta.never_decl = decl
                if is_struct:
                    self.meta.never_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .some:
                self.meta.some_decl = decl
            case .error:
                self.meta.error_decl = decl
                if is_struct:
                    self.meta.error_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case .compilation_target:
                self.meta.compilation_target_decl = decl
            case .reflected:
                self.meta.reflected_decl = decl
            case .coroutine:
                self.meta.coroutine_decl = decl
            case .raising_coroutine:
                self.meta.raising_coroutine_decl = decl
            case .mlir_type_struct:
                self.meta.mlir_type_struct_decl = decl
                if is_struct:
                    self.meta.mlir_type_struct_tid = types.intern(
                        TypeKind.struct_type(decl, SliceSpan.EMPTY)
                    )
            case _:
                pass

    def _forward_legacy_type_markers(
        self,
        decl: DeclId,
        decl_kind: DeclKind,
        kind: StdSymbolKind,
        mut types: TypeArena,
        mut param_exprs: ParamExprStore,
    ):
        """Keep `TypeArena.is_std_*` & `ParamExprStore._std_bool_tids` in sync.
        """
        if kind == StdSymbolKind.float_literal:
            types.mark_std_float_literal_decl(decl)
        elif kind == StdSymbolKind.bool_type:
            types.mark_std_bool_decl(decl)
            if decl_kind == DeclKind.struct_decl:
                param_exprs.mark_std_bool_type(
                    types.intern(TypeKind.struct_type(decl, SliceSpan.EMPTY))
                )
        elif kind == StdSymbolKind.dtype:
            types.mark_std_dtype_decl(decl)
        elif kind == StdSymbolKind.address_space:
            types.mark_std_address_space_decl(decl)
        elif Self.is_int_or_simd_kind(kind):
            types.mark_std_int_or_simd_decl(decl)

    def register_std_decl(
        mut self,
        decl: DeclId,
        decl_kind: DeclKind,
        name_sym: UInt32,
        interner: StringInterner,
        mut types: TypeArena,
        mut param_exprs: ParamExprStore,
    ):
        """Register a top-level declaration belonging to mounted `std`/`builtin`.
        """
        if not decl.is_valid() or name_sym == 0:
            return
        if (
            decl_kind != DeclKind.struct_decl
            and decl_kind != DeclKind.trait_decl
            and decl_kind != DeclKind.alias_decl
            and decl_kind != DeclKind.enum_decl
            and decl_kind != DeclKind.union_decl
            and decl_kind != DeclKind.import_decl
        ):
            return
        var classified = Self.classify_sym(name_sym, interner)
        var sym_kind = classified[0]
        var is_canonical = classified[1]
        if sym_kind == StdSymbolKind.none:
            return
        self.mounted = True
        self._decl_to_kind[decl] = sym_kind
        var tbit = Self.trait_bit_for_kind(sym_kind)
        if tbit != 0:
            self._trait_bits[decl] = tbit
        var prio = Self._decl_priority(decl_kind, is_canonical)
        self._assign_primary_decl(sym_kind, decl, decl_kind, prio, types)
        self._forward_legacy_type_markers(
            decl, decl_kind, sym_kind, types, param_exprs
        )

    def populate_from_scope(
        mut self,
        scope: ScopeId,
        scopes: ScopeArena,
        decls: DeclArena,
        interner: StringInterner,
        mut types: TypeArena,
        mut param_exprs: ParamExprStore,
    ):
        """Populate `StdSymbols` from all top-level bindings in a `std` scope.
        """
        if not scope.is_valid() or Int(scope.raw) >= Int(scopes.count()):
            return
        var node = scopes.get_node(scope)
        for item in node.bindings.items():
            var name_sym = item.key
            for i in range(len(item.value)):
                var d = item.value[i]
                if not decls.is_valid_id(d):
                    continue
                var entry = decls.get_entry(d).copy()
                self.register_std_decl(
                    d, entry.kind, name_sym, interner, types, param_exprs
                )

    # ------------------------------------------------------------------
    # Read-Only (`imm self`) Queries — Safe for Phase 5
    # ------------------------------------------------------------------

    def kind_of_decl(self, decl: DeclId) -> StdSymbolKind:
        """O(1) nominal `DeclId` -> `StdSymbolKind` (strict, shadowing-safe)."""
        if not self.mounted or not decl.is_valid():
            return StdSymbolKind.none
        return self._decl_to_kind.find(decl).or_else(StdSymbolKind.none)

    def kind_of_type(self, tid: TypeId, types: TypeArena) -> StdSymbolKind:
        """O(1) canonical `TypeId` -> `StdSymbolKind` (strict, shadowing-safe).
        """
        if not self.mounted or not tid.is_valid():
            return StdSymbolKind.none
        var ct = types.resolve_canonical(tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
            return StdSymbolKind.none
        match types.get(ct).kind:
            case .struct_type(sd, _):
                return self.kind_of_decl(sd)
            case .dtype_type():
                return StdSymbolKind.dtype
            case .none_type():
                return StdSymbolKind.none_type
            case .never_type():
                return StdSymbolKind.never
            case .pop_int_literal_type():
                return StdSymbolKind.int_literal
            case .pop_float_literal_type():
                return StdSymbolKind.float_literal
            case .simd_type(_, _):
                return StdSymbolKind.simd
            case _:
                return StdSymbolKind.none

    def is_kind(self, decl: DeclId, kind: StdSymbolKind) -> Bool:
        if kind == StdSymbolKind.none:
            return False
        return self.kind_of_decl(decl) == kind

    def is_type_kind(
        self, tid: TypeId, types: TypeArena, kind: StdSymbolKind
    ) -> Bool:
        if kind == StdSymbolKind.none:
            return False
        return self.kind_of_type(tid, types) == kind

    def is_std_decl(self, decl: DeclId) -> Bool:
        return self.kind_of_decl(decl) != StdSymbolKind.none

    def is_std_type(self, tid: TypeId, types: TypeArena) -> Bool:
        return self.kind_of_type(tid, types) != StdSymbolKind.none

    def trait_bit(self, decl: DeclId) -> UInt64:
        """O(1) nominal `DeclId` -> 64-bit stdlib trait mask (`0` if not a std trait).
        """
        if not self.mounted or not decl.is_valid():
            return 0
        return self._trait_bits.find(decl).or_else(0)

    def is_std_trait(self, decl: DeclId) -> Bool:
        return self.trait_bit(decl) != 0

    def has_trait_bit(self, decl: DeclId, bit: UInt64) -> Bool:
        return (self.trait_bit(decl) & bit) != 0

    def kind_of_decl_or_unmounted_mock(
        self, decl: DeclId, decls: DeclArena, interner: StringInterner
    ) -> StdSymbolKind:
        """Strict `DeclId` lookup when `std` is mounted; name-based fallback
        ONLY when `std` is completely unmounted (minimal no-std unit tests).
        """
        if not decl.is_valid():
            return StdSymbolKind.none
        if self.mounted:
            return self.kind_of_decl(decl)
        if not decls.is_valid_id(decl):
            return StdSymbolKind.none
        return Self.classify_sym(decls.get_entry(decl).name_sym, interner)[0]

    def kind_of_type_or_unmounted_mock(
        self,
        tid: TypeId,
        types: TypeArena,
        decls: DeclArena,
        interner: StringInterner,
    ) -> StdSymbolKind:
        """Strict `TypeId` lookup when `std` is mounted; name-based fallback
        ONLY when `std` is completely unmounted (minimal no-std unit tests).
        """
        if not tid.is_valid():
            return StdSymbolKind.none
        if self.mounted:
            return self.kind_of_type(tid, types)
        var ct = types.resolve_canonical(tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
            return StdSymbolKind.none
        match types.get(ct).kind:
            case .struct_type(sd, _):
                return self.kind_of_decl_or_unmounted_mock(sd, decls, interner)
            case .dtype_type():
                return StdSymbolKind.dtype
            case .none_type():
                return StdSymbolKind.none_type
            case .never_type():
                return StdSymbolKind.never
            case .pop_int_literal_type():
                return StdSymbolKind.int_literal
            case .pop_float_literal_type():
                return StdSymbolKind.float_literal
            case .simd_type(_, _):
                return StdSymbolKind.simd
            case _:
                return StdSymbolKind.none

    def trait_bit_or_unmounted_mock(
        self, decl: DeclId, decls: DeclArena, interner: StringInterner
    ) -> UInt64:
        """Strict trait bit when `std` is mounted; name-based fallback ONLY when
        `std` is completely unmounted (minimal no-std unit tests).
        """
        if not decl.is_valid():
            return 0
        if self.mounted:
            return self.trait_bit(decl)
        if not decls.is_valid_id(decl):
            return 0
        return Self.trait_bit_for_kind(
            Self.classify_sym(decls.get_entry(decl).name_sym, interner)[0]
        )

    def is_kind_or_unmounted_mock(
        self,
        decl: DeclId,
        decls: DeclArena,
        interner: StringInterner,
        kind: StdSymbolKind,
    ) -> Bool:
        if kind == StdSymbolKind.none:
            return False
        return (
            self.kind_of_decl_or_unmounted_mock(decl, decls, interner) == kind
        )

    def is_type_kind_or_unmounted_mock(
        self,
        tid: TypeId,
        types: TypeArena,
        decls: DeclArena,
        interner: StringInterner,
        kind: StdSymbolKind,
    ) -> Bool:
        if kind == StdSymbolKind.none:
            return False
        return (
            self.kind_of_type_or_unmounted_mock(tid, types, decls, interner)
            == kind
        )

    def has_trait_bit_or_unmounted_mock(
        self,
        decl: DeclId,
        decls: DeclArena,
        interner: StringInterner,
        bit: UInt64,
    ) -> Bool:
        return (
            self.trait_bit_or_unmounted_mock(decl, decls, interner) & bit
        ) != 0

    def primary_decl_for_kind(self, kind: StdSymbolKind) -> DeclId:
        """O(1) read-only lookup of the primary registered `DeclId` for `kind`.
        """
        if not self.mounted:
            return DeclId.INVALID
        match kind:
            # Numeric
            case .int_type:
                return self.numeric.int_decl
            case .uint_type:
                return self.numeric.uint_decl
            case .int_literal:
                return self.numeric.int_literal_decl
            case .float_literal:
                return self.numeric.float_literal_decl
            case .bool_type:
                return self.numeric.bool_decl
            case .simd:
                return self.numeric.simd_decl
            case .scalar:
                return self.numeric.scalar_decl
            case .simd_length:
                return self.numeric.simd_length_decl
            case .dtype:
                return self.numeric.dtype_decl
            case .address_space:
                return self.numeric.address_space_decl
            case .int8:
                return self.numeric.int8_decl
            case .int16:
                return self.numeric.int16_decl
            case .int32:
                return self.numeric.int32_decl
            case .int64:
                return self.numeric.int64_decl
            case .int128:
                return self.numeric.int128_decl
            case .int256:
                return self.numeric.int256_decl
            case .uint8:
                return self.numeric.uint8_decl
            case .uint16:
                return self.numeric.uint16_decl
            case .uint32:
                return self.numeric.uint32_decl
            case .uint64:
                return self.numeric.uint64_decl
            case .uint128:
                return self.numeric.uint128_decl
            case .uint256:
                return self.numeric.uint256_decl
            case .float16:
                return self.numeric.float16_decl
            case .bfloat16:
                return self.numeric.bfloat16_decl
            case .float32:
                return self.numeric.float32_decl
            case .float64:
                return self.numeric.float64_decl
            # Strings
            case .string:
                return self.strings.string_decl
            case .string_literal:
                return self.strings.string_literal_decl
            case .static_string:
                return self.strings.static_string_decl
            case .string_span:
                return self.strings.string_span_decl
            # Pointers & Origins
            case .pointer:
                return self.pointers.pointer_decl
            case .mut_pointer:
                return self.pointers.mut_pointer_decl
            case .imm_pointer:
                return self.pointers.imm_pointer_decl
            case .unsafe_pointer:
                return self.pointers.unsafe_pointer_decl
            case .mut_unsafe_pointer:
                return self.pointers.mut_unsafe_pointer_decl
            case .imm_unsafe_pointer:
                return self.pointers.imm_unsafe_pointer_decl
            case .opaque_pointer:
                return self.pointers.opaque_pointer_decl
            case .mut_opaque_pointer:
                return self.pointers.mut_opaque_pointer_decl
            case .imm_opaque_pointer:
                return self.pointers.imm_opaque_pointer_decl
            case .owned_pointer:
                return self.pointers.owned_pointer_decl
            case .arc_pointer:
                return self.pointers.arc_pointer_decl
            case .origin:
                return self.pointers.origin_decl
            case .mut_origin:
                return self.pointers.mut_origin_decl
            case .imm_origin:
                return self.pointers.imm_origin_decl
            case .origin_set:
                return self.pointers.origin_set_decl
            case .any_origin:
                return self.pointers.any_origin_decl
            case .mut_any_origin:
                return self.pointers.mut_any_origin_decl
            case .imm_any_origin:
                return self.pointers.imm_any_origin_decl
            case .untracked_origin:
                return self.pointers.untracked_origin_decl
            case .mut_untracked_origin:
                return self.pointers.mut_untracked_origin_decl
            case .imm_untracked_origin:
                return self.pointers.imm_untracked_origin_decl
            case .static_origin:
                return self.pointers.static_origin_decl
            case .mut_static_origin:
                return self.pointers.mut_static_origin_decl
            case .imm_static_origin:
                return self.pointers.imm_static_origin_decl
            case .external_origin:
                return self.pointers.external_origin_decl
            case .mut_external_origin:
                return self.pointers.mut_external_origin_decl
            case .imm_external_origin:
                return self.pointers.imm_external_origin_decl
            # Containers
            case .tuple:
                return self.containers.tuple_decl
            case .list:
                return self.containers.list_decl
            case .dict:
                return self.containers.dict_decl
            case .set:
                return self.containers.set_decl
            case .array:
                return self.containers.array_decl
            case .span:
                return self.containers.span_decl
            case .mut_span:
                return self.containers.mut_span_decl
            case .imm_span:
                return self.containers.imm_span_decl
            case .slice:
                return self.containers.slice_decl
            case .contiguous_slice:
                return self.containers.contiguous_slice_decl
            case .optional:
                return self.containers.optional_decl
            case .optional_reg:
                return self.containers.optional_reg_decl
            case .variant:
                return self.containers.variant_decl
            case .maybe_uninit:
                return self.containers.maybe_uninit_decl
            case .deque:
                return self.containers.deque_decl
            case .string_dict:
                return self.containers.string_dict_decl
            case .kwargs_dict:
                return self.containers.kwargs_dict_decl
            # Variadics
            case .type_list:
                return self.variadics.type_list_decl
            case .parameter_list:
                return self.variadics.parameter_list_decl
            case .variadic_pack:
                return self.variadics.variadic_pack_decl
            case .variadic_list:
                return self.variadics.variadic_list_decl
            case .variadic_list_mem:
                return self.variadics.variadic_list_mem_decl
            case .variadic:
                return self.variadics.variadic_decl
            # Traits
            case .any_type:
                return self.traits.any_type_decl
            case .movable:
                return self.traits.movable_decl
            case .copyable:
                return self.traits.copyable_decl
            case .implicitly_copyable:
                return self.traits.implicitly_copyable_decl
            case .deinitable:
                return self.traits.deinitable_decl
            case .register_passable:
                return self.traits.register_passable_decl
            case .trivial_register_passable:
                return self.traits.trivial_register_passable_decl
            case .defaultable:
                return self.traits.defaultable_decl
            case .equatable:
                return self.traits.equatable_decl
            case .comparable:
                return self.traits.comparable_decl
            case .hashable:
                return self.traits.hashable_decl
            case .key_element:
                return self.traits.key_element_decl
            case .indexer:
                return self.traits.indexer_decl
            case .boolable:
                return self.traits.boolable_decl
            case .enum_like:
                return self.traits.enum_like_decl
            case .sized:
                return self.traits.sized_decl
            case .writable:
                return self.traits.writable_decl
            case .unknown_destructibility:
                return self.traits.unknown_destructibility_decl
            # Meta
            case .none_type:
                return self.meta.none_type_decl
            case .never:
                return self.meta.never_decl
            case .some:
                return self.meta.some_decl
            case .error:
                return self.meta.error_decl
            case .compilation_target:
                return self.meta.compilation_target_decl
            case .reflected:
                return self.meta.reflected_decl
            case .coroutine:
                return self.meta.coroutine_decl
            case .raising_coroutine:
                return self.meta.raising_coroutine_decl
            case .mlir_type_struct:
                return self.meta.mlir_type_struct_decl
            case _:
                return DeclId.INVALID

    # ------------------------------------------------------------------
    # Static Category Predicates on `StdSymbolKind`
    # ------------------------------------------------------------------

    @staticmethod
    def is_parametric_origin_kind(kind: StdSymbolKind) -> Bool:
        """Origin constructors parameterized by `mut: Bool`."""
        return (
            kind == StdSymbolKind.origin
            or kind == StdSymbolKind.any_origin
            or kind == StdSymbolKind.untracked_origin
            or kind == StdSymbolKind.static_origin
            or kind == StdSymbolKind.external_origin
        )

    @staticmethod
    def is_mut_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.mut_origin
            or kind == StdSymbolKind.mut_any_origin
            or kind == StdSymbolKind.mut_untracked_origin
            or kind == StdSymbolKind.mut_static_origin
            or kind == StdSymbolKind.mut_external_origin
        )

    @staticmethod
    def is_imm_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.imm_origin
            or kind == StdSymbolKind.imm_any_origin
            or kind == StdSymbolKind.imm_untracked_origin
            or kind == StdSymbolKind.imm_static_origin
            or kind == StdSymbolKind.imm_external_origin
        )

    @staticmethod
    def is_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            Self.is_parametric_origin_kind(kind)
            or Self.is_mut_origin_kind(kind)
            or Self.is_imm_origin_kind(kind)
            or kind == StdSymbolKind.origin_set
        )

    @staticmethod
    def is_any_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.any_origin
            or kind == StdSymbolKind.mut_any_origin
            or kind == StdSymbolKind.imm_any_origin
        )

    @staticmethod
    def is_untracked_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.untracked_origin
            or kind == StdSymbolKind.mut_untracked_origin
            or kind == StdSymbolKind.imm_untracked_origin
        )

    @staticmethod
    def is_static_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.static_origin
            or kind == StdSymbolKind.mut_static_origin
            or kind == StdSymbolKind.imm_static_origin
        )

    @staticmethod
    def is_external_origin_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.external_origin
            or kind == StdSymbolKind.mut_external_origin
            or kind == StdSymbolKind.imm_external_origin
        )

    @staticmethod
    def is_signed_int_scalar_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.int_type
            or kind == StdSymbolKind.int8
            or kind == StdSymbolKind.int16
            or kind == StdSymbolKind.int32
            or kind == StdSymbolKind.int64
            or kind == StdSymbolKind.int128
            or kind == StdSymbolKind.int256
        )

    @staticmethod
    def is_unsigned_int_scalar_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.uint_type
            or kind == StdSymbolKind.uint8
            or kind == StdSymbolKind.uint16
            or kind == StdSymbolKind.uint32
            or kind == StdSymbolKind.uint64
            or kind == StdSymbolKind.uint128
            or kind == StdSymbolKind.uint256
        )

    @staticmethod
    def is_int_scalar_kind(kind: StdSymbolKind) -> Bool:
        return Self.is_signed_int_scalar_kind(
            kind
        ) or Self.is_unsigned_int_scalar_kind(kind)

    @staticmethod
    def is_float_scalar_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.float16
            or kind == StdSymbolKind.bfloat16
            or kind == StdSymbolKind.float32
            or kind == StdSymbolKind.float64
            or kind == StdSymbolKind.float8_e4m3fn
            or kind == StdSymbolKind.float8_e4m3fnuz
            or kind == StdSymbolKind.float8_e5m2
            or kind == StdSymbolKind.float8_e5m2fnuz
            or kind == StdSymbolKind.float8_e8m0fnu
            or kind == StdSymbolKind.float4_e2m1fn
        )

    @staticmethod
    def is_int_or_simd_kind(kind: StdSymbolKind) -> Bool:
        return (
            Self.is_int_scalar_kind(kind)
            or kind == StdSymbolKind.int_literal
            or kind == StdSymbolKind.simd
            or kind == StdSymbolKind.scalar
            or kind == StdSymbolKind.simd_length
        )

    @staticmethod
    def is_pointer_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.pointer
            or kind == StdSymbolKind.mut_pointer
            or kind == StdSymbolKind.imm_pointer
            or kind == StdSymbolKind.unsafe_pointer
            or kind == StdSymbolKind.mut_unsafe_pointer
            or kind == StdSymbolKind.imm_unsafe_pointer
            or kind == StdSymbolKind.opaque_pointer
            or kind == StdSymbolKind.mut_opaque_pointer
            or kind == StdSymbolKind.imm_opaque_pointer
        )

    @staticmethod
    def is_mut_pointer_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.mut_pointer
            or kind == StdSymbolKind.mut_unsafe_pointer
            or kind == StdSymbolKind.mut_opaque_pointer
        )

    @staticmethod
    def is_imm_pointer_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.imm_pointer
            or kind == StdSymbolKind.imm_unsafe_pointer
            or kind == StdSymbolKind.imm_opaque_pointer
        )

    @staticmethod
    def is_span_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.span
            or kind == StdSymbolKind.mut_span
            or kind == StdSymbolKind.imm_span
        )

    @staticmethod
    def is_variadic_list_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.type_list
            or kind == StdSymbolKind.parameter_list
            or kind == StdSymbolKind.variadic_pack
            or kind == StdSymbolKind.variadic_list
            or kind == StdSymbolKind.variadic_list_mem
            or kind == StdSymbolKind.variadic
        )

    @staticmethod
    def is_kwargs_dict_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.string_dict
            or kind == StdSymbolKind.kwargs_dict
        )

    @staticmethod
    def is_string_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.string
            or kind == StdSymbolKind.string_literal
            or kind == StdSymbolKind.static_string
            or kind == StdSymbolKind.string_span
        )

    @staticmethod
    def is_optional_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.optional or kind == StdSymbolKind.optional_reg
        )

    @staticmethod
    def is_tuple_or_optional_kind(kind: StdSymbolKind) -> Bool:
        return kind == StdSymbolKind.tuple or Self.is_optional_kind(kind)

    @staticmethod
    def is_numeric_scalar_kind(kind: StdSymbolKind) -> Bool:
        return Self.is_int_scalar_kind(kind) or Self.is_float_scalar_kind(kind)

    @staticmethod
    def is_simd_or_scalar_kind(kind: StdSymbolKind) -> Bool:
        return kind == StdSymbolKind.simd or kind == StdSymbolKind.scalar

    @staticmethod
    def is_any_int_kind(kind: StdSymbolKind) -> Bool:
        return (
            Self.is_int_scalar_kind(kind) or kind == StdSymbolKind.int_literal
        )

    @staticmethod
    def is_any_float_kind(kind: StdSymbolKind) -> Bool:
        return (
            Self.is_float_scalar_kind(kind)
            or kind == StdSymbolKind.float_literal
        )

    @staticmethod
    def is_int_or_bool_scalar_kind(kind: StdSymbolKind) -> Bool:
        return Self.is_int_scalar_kind(kind) or kind == StdSymbolKind.bool_type

    @staticmethod
    def is_copy_or_impcopy_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.copyable
            or kind == StdSymbolKind.implicitly_copyable
        )

    @staticmethod
    def is_reg_passable_kind(kind: StdSymbolKind) -> Bool:
        return (
            kind == StdSymbolKind.register_passable
            or kind == StdSymbolKind.trivial_register_passable
        )

    @staticmethod
    def is_pointer_or_span_kind(kind: StdSymbolKind) -> Bool:
        return Self.is_pointer_kind(kind) or Self.is_span_kind(kind)

    @staticmethod
    def dtype_name_for_scalar_kind(kind: StdSymbolKind) -> String:
        """Map a scalar `StdSymbolKind` to its `DType` member name."""
        match kind:
            case .bool_type:
                return "bool"
            case .int_type:
                return "int"
            case .uint_type:
                return "uint"
            case .int8:
                return "int8"
            case .int16:
                return "int16"
            case .int32:
                return "int32"
            case .int64:
                return "int64"
            case .int128:
                return "int128"
            case .int256:
                return "int256"
            case .uint8:
                return "uint8"
            case .uint16:
                return "uint16"
            case .uint32:
                return "uint32"
            case .uint64:
                return "uint64"
            case .uint128:
                return "uint128"
            case .uint256:
                return "uint256"
            case .float16:
                return "float16"
            case .bfloat16:
                return "bfloat16"
            case .float32:
                return "float32"
            case .float64:
                return "float64"
            case .float8_e4m3fn:
                return "float8_e4m3fn"
            case .float8_e4m3fnuz:
                return "float8_e4m3fnuz"
            case .float8_e5m2:
                return "float8_e5m2"
            case .float8_e5m2fnuz:
                return "float8_e5m2fnuz"
            case .float8_e8m0fnu:
                return "float8_e8m0fnu"
            case .float4_e2m1fn:
                return "float4_e2m1fn"
            case _:
                return ""
