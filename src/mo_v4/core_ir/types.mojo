"""Canonical alias-preserving `CoreTypeStore` and out-of-band `ErrorProvenanceTable`.

Guarantees:
1. `ALIAS_REF(alias_decl, name_sym, expanded)` preserves the alias name so
   `Int` prints as `Int`, NOT `SIMD[DType.int64, 1]`.
2. `ERROR_TYPE_ID = TypeId(0)` is interned strictly once; error provenance
   (`NodeId`/`TypeId` -> `DiagId`) lives out-of-band in `ErrorProvenanceTable`.
"""

from std.collections import Dict, List, Optional
from std.os import abort

from mo_v4.base.hash import FNV1A_64_OFFSET_BASIS, fnv1a_64_u32
from mo_v4.base.ids import DeclId, DiagId, INVALID_RAW_ID, NodeId, SymId, TypeId
from mo_v4.base.interner import StringInterner
from mo_v4.core_ir.origins import OriginRef
from mo_v4.core_ir.param_expr import ParamExprId


comptime ERROR_TYPE_ID: TypeId = TypeId(0)

comptime TYPE_FLAG_NONE: UInt16 = UInt16(0)
comptime TYPE_FLAG_RAISES: UInt16 = UInt16(1 << 0)
comptime TYPE_FLAG_MUT: UInt16 = UInt16(1 << 1)
comptime TYPE_FLAG_HAS_SELF: UInt16 = UInt16(1 << 2)
comptime TYPE_FLAG_ASYNC: UInt16 = UInt16(1 << 3)
comptime TYPE_FLAG_VARIADIC: UInt16 = UInt16(1 << 4)
comptime TYPE_FLAG_COMPTIME: UInt16 = UInt16(1 << 5)
comptime TYPE_FLAG_UNSIGNED: UInt16 = UInt16(1 << 6)


@fieldwise_init
struct CoreTypeKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical type discriminant shared identically by `.mojoc` and `.mojo` IR."""

    var code: UInt16

    comptime ERROR_TYPE = Self(0)
    comptime VOID = Self(1)
    comptime NEVER = Self(2)
    comptime INT_LITERAL = Self(3)
    comptime FLOAT_LITERAL = Self(4)
    comptime STRING_LITERAL = Self(5)
    comptime BOOL = Self(6)
    comptime INT = Self(7)
    comptime SIMD = Self(8)
    comptime FLOAT = Self(9)
    comptime DTYPE = Self(10)
    comptime STRUCT = Self(11)
    comptime TRAIT = Self(12)
    comptime ALIAS_REF = Self(13)
    comptime FN = Self(14)
    comptime REF = Self(15)
    comptime REF_PACK = Self(16)
    comptime POINTER = Self(17)
    comptime TUPLE = Self(18)
    comptime ARRAY = Self(19)
    comptime LIST_TYPE = Self(20)
    comptime UNION = Self(21)
    comptime ENUM = Self(22)
    comptime META_TYPE = Self(23)
    comptime ORIGIN = Self(24)
    comptime ORIGIN_SET = Self(25)
    comptime MODULE = Self(26)
    comptime TYPE_PARAM = Self(27)
    comptime VARIADIC_PACK = Self(28)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "error_type"
        if c == 1:
            return "void"
        if c == 2:
            return "never"
        if c == 3:
            return "int_literal"
        if c == 4:
            return "float_literal"
        if c == 5:
            return "string_literal"
        if c == 6:
            return "bool"
        if c == 7:
            return "int"
        if c == 8:
            return "simd"
        if c == 9:
            return "float"
        if c == 10:
            return "dtype"
        if c == 11:
            return "struct"
        if c == 12:
            return "trait"
        if c == 13:
            return "alias_ref"
        if c == 14:
            return "fn"
        if c == 15:
            return "ref"
        if c == 16:
            return "ref_pack"
        if c == 17:
            return "pointer"
        if c == 18:
            return "tuple"
        if c == 19:
            return "array"
        if c == 20:
            return "list_type"
        if c == 21:
            return "union"
        if c == 22:
            return "enum"
        if c == 23:
            return "meta_type"
        if c == 24:
            return "origin"
        if c == 25:
            return "origin_set"
        if c == 26:
            return "module"
        if c == 27:
            return "type_param"
        if c == 28:
            return "variadic_pack"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct ErrorProvenanceTable(Copyable, Movable):
    """Out-of-band provenance linking errors to their primary `DiagId`.

    Keeping diagnostic provenance outside `CoreTypeStore` guarantees that a
    single canonical `ERROR_TYPE_ID = TypeId(0)` represents all type errors
    without polluting the type interner.
    """

    var _by_node: Dict[UInt32, DiagId]
    var _by_type: Dict[UInt32, DiagId]

    def __init__(out self):
        self._by_node = Dict[UInt32, DiagId]()
        self._by_type = Dict[UInt32, DiagId]()

    def record_node(mut self, node: NodeId, diag: DiagId):
        if node.is_valid() and diag.is_valid():
            self._by_node[node.raw] = diag

    def record_type(mut self, ty: TypeId, diag: DiagId):
        if ty.is_valid() and diag.is_valid():
            self._by_type[ty.raw] = diag

    def error_type_for_node(mut self, node: NodeId, diag: DiagId) -> TypeId:
        """Record `node -> diag` out-of-band and return canonical `ERROR_TYPE_ID`."""
        self.record_node(node, diag)
        return ERROR_TYPE_ID

    def lookup_node(self, node: NodeId) -> Optional[DiagId]:
        if not node.is_valid():
            return None
        return self._by_node.find(node.raw)

    def lookup_type(self, ty: TypeId) -> Optional[DiagId]:
        if not ty.is_valid():
            return None
        return self._by_type.find(ty.raw)

    @always_inline
    def node_count(self) -> Int:
        return len(self._by_node)

    @always_inline
    def type_count(self) -> Int:
        return len(self._by_type)

    def clear(mut self):
        self._by_node.clear()
        self._by_type.clear()


@fieldwise_init
struct CoreTypeRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """Fixed 48-byte POD canonical type record (1:1 with `FlatTypeRecord`)."""

    var kind: CoreTypeKind  # @0
    var flags: UInt16  # @2
    var decl_id: UInt32  # @4 (STRUCT/TRAIT/ALIAS_REF/UNION/ENUM/MODULE/TYPE_PARAM)
    var name_sym: UInt32  # @8 (ALIAS_REF name preserved for display)
    var primary_type: UInt32  # @12 (ALIAS_REF.expanded, elem, or FN return type)
    var origin: OriginRef  # @16
    var param_expr: UInt32  # @20 (ParamExprId for SIMD width / ARRAY len)
    var child_start: UInt32  # @24 (into CoreTypeStore.children)
    var child_count: UInt32  # @28
    var param_start: UInt32  # @32 (into CoreTypeStore.param_args)
    var param_count: UInt32  # @36
    var aux: UInt32  # @40 (bitwidth, dtype id, or FN raises_type)
    var reserved: UInt32  # @44 (TYPE_PARAM depth<<16|index, etc.)

    def __init__(out self):
        self.kind = CoreTypeKind.ERROR_TYPE
        self.flags = TYPE_FLAG_NONE
        self.decl_id = INVALID_RAW_ID
        self.name_sym = INVALID_RAW_ID
        self.primary_type = INVALID_RAW_ID
        self.origin = OriginRef.INVALID
        self.param_expr = INVALID_RAW_ID
        self.child_start = UInt32(0)
        self.child_count = UInt32(0)
        self.param_start = UInt32(0)
        self.param_count = UInt32(0)
        self.aux = UInt32(0)
        self.reserved = UInt32(0)

    def hash64(
        self,
        children: Span[TypeId, _],
        param_args: Span[ParamExprId, _],
    ) -> UInt64:
        var h = fnv1a_64_u32(
            FNV1A_64_OFFSET_BASIS,
            UInt32(self.kind.code) | (UInt32(self.flags) << UInt32(16)),
        )
        h = fnv1a_64_u32(h, self.decl_id)
        h = fnv1a_64_u32(h, self.name_sym)
        h = fnv1a_64_u32(h, self.primary_type)
        h = fnv1a_64_u32(h, self.origin.raw)
        h = fnv1a_64_u32(h, self.param_expr)
        h = fnv1a_64_u32(h, self.aux)
        h = fnv1a_64_u32(h, self.reserved)
        h = fnv1a_64_u32(h, UInt32(len(children)))
        for i in range(len(children)):
            h = fnv1a_64_u32(h, children[i].raw)
        h = fnv1a_64_u32(h, UInt32(len(param_args)))
        for i in range(len(param_args)):
            h = fnv1a_64_u32(h, param_args[i].raw)
        return h


struct CoreTypeStore(Copyable, Movable, Sized):
    """Hash-consed type interner preserving alias identities and single `ERROR_TYPE_ID`."""

    var records: List[CoreTypeRecord]
    var children: List[TypeId]
    var param_args: List[ParamExprId]
    var _intern: Dict[UInt64, List[TypeId]]

    def __init__(out self):
        self.records = List[CoreTypeRecord]()
        self.children = List[TypeId]()
        self.param_args = List[ParamExprId]()
        self._intern = Dict[UInt64, List[TypeId]]()
        # Slot 0 is permanently the single canonical ERROR_TYPE.
        self.records.append(CoreTypeRecord())

    @always_inline
    def __len__(self) -> Int:
        return len(self.records)

    @always_inline
    def error_type(self) -> TypeId:
        return ERROR_TYPE_ID

    @always_inline
    def is_error(self, ty: TypeId) -> Bool:
        return ty == ERROR_TYPE_ID or (
            ty.is_valid()
            and Int(ty.raw) < len(self.records)
            and self.records[Int(ty.raw)].kind == CoreTypeKind.ERROR_TYPE
        )

    @always_inline
    def is_alias(self, ty: TypeId) -> Bool:
        if not ty.is_valid() or Int(ty.raw) >= len(self.records):
            return False
        return self.records[Int(ty.raw)].kind == CoreTypeKind.ALIAS_REF

    def get(self, ty: TypeId) -> CoreTypeRecord:
        if not ty.is_valid() or Int(ty.raw) >= len(self.records):
            return self.records[0]
        return self.records[Int(ty.raw)]

    def get_children(self, ty: TypeId) -> List[TypeId]:
        var rec = self.get(ty)
        var out = List[TypeId](capacity=Int(rec.child_count))
        var start = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            out.append(self.children[start + i])
        return out^

    def get_param_args(self, ty: TypeId) -> List[ParamExprId]:
        var rec = self.get(ty)
        var out = List[ParamExprId](capacity=Int(rec.param_count))
        var start = Int(rec.param_start)
        for i in range(Int(rec.param_count)):
            out.append(self.param_args[start + i])
        return out^

    def _rec_eq(
        self,
        a: CoreTypeRecord,
        b: CoreTypeRecord,
        b_children: Span[TypeId, _],
        b_params: Span[ParamExprId, _],
    ) -> Bool:
        if (
            a.kind != b.kind
            or a.flags != b.flags
            or a.decl_id != b.decl_id
            or a.name_sym != b.name_sym
            or a.primary_type != b.primary_type
            or a.origin != b.origin
            or a.param_expr != b.param_expr
            or a.aux != b.aux
            or a.reserved != b.reserved
            or Int(a.child_count) != len(b_children)
            or Int(a.param_count) != len(b_params)
        ):
            return False
        var cstart = Int(a.child_start)
        for i in range(len(b_children)):
            if self.children[cstart + i] != b_children[i]:
                return False
        var pstart = Int(a.param_start)
        for i in range(len(b_params)):
            if self.param_args[pstart + i] != b_params[i]:
                return False
        return True

    def intern(mut self, rec_in: CoreTypeRecord) -> TypeId:
        var no_children = List[TypeId]()
        var no_params = List[ParamExprId]()
        return self.intern(rec_in, no_children, no_params)

    def intern(
        mut self,
        rec_in: CoreTypeRecord,
        child_types: Span[TypeId, _],
        params: Span[ParamExprId, _],
    ) -> TypeId:
        # Never intern duplicate ERROR_TYPE records regardless of metadata.
        if rec_in.kind == CoreTypeKind.ERROR_TYPE:
            return ERROR_TYPE_ID
        var h = rec_in.hash64(child_types, params)
        if case .some(ref bucket) = self._intern.find(h):
            for i in range(len(bucket)):
                var cand = bucket[i]
                if self._rec_eq(
                    self.records[Int(cand.raw)], rec_in, child_types, params
                ):
                    return cand
        var cstart = UInt32(len(self.children))
        for i in range(len(child_types)):
            self.children.append(child_types[i])
        var pstart = UInt32(len(self.param_args))
        for i in range(len(params)):
            self.param_args.append(params[i])
        var rec = rec_in
        rec.child_start = cstart
        rec.child_count = UInt32(len(child_types))
        rec.param_start = pstart
        rec.param_count = UInt32(len(params))
        var idx = len(self.records)
        if idx >= Int(UInt32.max):
            abort("CoreTypeStore exhausted UInt32 TypeId space")
        var id = TypeId(UInt32(idx))
        self.records.append(rec)
        if case .some(ref bucket) = self._intern.find(h):
            var nb = bucket.copy()
            nb.append(id)
            self._intern[h] = nb^
        else:
            var nb = List[TypeId]()
            nb.append(id)
            self._intern[h] = nb^
        return id

    # ===-------------------------------------------------------------------===#
    # Typed constructors
    # ===-------------------------------------------------------------------===#

    def _simple(
        mut self, kind: CoreTypeKind, decl_id: DeclId = DeclId.INVALID
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = kind
        r.decl_id = decl_id.raw
        return self.intern(r)

    def void_type(mut self) -> TypeId:
        return self._simple(CoreTypeKind.VOID)

    def never_type(mut self) -> TypeId:
        return self._simple(CoreTypeKind.NEVER)

    def bool_type(mut self, decl_id: DeclId = DeclId.INVALID) -> TypeId:
        return self._simple(CoreTypeKind.BOOL, decl_id)

    def int_literal_type(mut self, decl_id: DeclId = DeclId.INVALID) -> TypeId:
        return self._simple(CoreTypeKind.INT_LITERAL, decl_id)

    def float_literal_type(
        mut self, decl_id: DeclId = DeclId.INVALID
    ) -> TypeId:
        return self._simple(CoreTypeKind.FLOAT_LITERAL, decl_id)

    def string_literal_type(
        mut self, decl_id: DeclId = DeclId.INVALID
    ) -> TypeId:
        return self._simple(CoreTypeKind.STRING_LITERAL, decl_id)

    def int_type(
        mut self,
        bitwidth: UInt32,
        unsigned: Bool = False,
        decl_id: DeclId = DeclId.INVALID,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.INT
        r.decl_id = decl_id.raw
        r.aux = bitwidth
        if unsigned:
            r.flags |= TYPE_FLAG_UNSIGNED
        return self.intern(r)

    def float_type(
        mut self, bitwidth: UInt32, decl_id: DeclId = DeclId.INVALID
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.FLOAT
        r.decl_id = decl_id.raw
        r.aux = bitwidth
        return self.intern(r)

    def dtype_type(mut self, name_sym: SymId, code: UInt32 = UInt32(0)) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.DTYPE
        r.name_sym = name_sym.raw
        r.aux = code
        return self.intern(r)

    def simd_type(
        mut self,
        elem_dtype: TypeId,
        width_expr: ParamExprId = ParamExprId.INVALID,
        name_sym: SymId = SymId.INVALID,
        decl_id: DeclId = DeclId.INVALID,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.SIMD
        r.decl_id = decl_id.raw
        r.primary_type = elem_dtype.raw
        r.param_expr = width_expr.raw
        r.name_sym = name_sym.raw
        return self.intern(r)

    def struct_type(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.STRUCT
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r)

    def struct_type(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
        type_args: Span[TypeId, _],
        params: Span[ParamExprId, _],
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.STRUCT
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r, type_args, params)

    def trait_type(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.TRAIT
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r)

    def trait_type(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
        type_args: Span[TypeId, _],
        params: Span[ParamExprId, _],
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.TRAIT
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r, type_args, params)

    def alias_ref(
        mut self,
        alias_decl: DeclId,
        name_sym: SymId,
        expanded: TypeId,
    ) -> TypeId:
        """Intern an alias-preserving type reference (`Int` stays distinct from `SIMD[...]`)."""
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ALIAS_REF
        r.decl_id = alias_decl.raw
        r.name_sym = name_sym.raw
        r.primary_type = expanded.raw
        return self.intern(r)

    def alias_ref(
        mut self,
        alias_decl: DeclId,
        name_sym: SymId,
        expanded: TypeId,
        type_args: Span[TypeId, _],
        params: Span[ParamExprId, _],
    ) -> TypeId:
        """Intern a parameterized alias-preserving type reference."""
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ALIAS_REF
        r.decl_id = alias_decl.raw
        r.name_sym = name_sym.raw
        r.primary_type = expanded.raw
        return self.intern(r, type_args, params)

    def fn_type(
        mut self,
        arg_types: Span[TypeId, _],
        ret_type: TypeId,
        raises: Bool = False,
        raises_type: TypeId = TypeId.INVALID,
        is_async: Bool = False,
    ) -> TypeId:
        var no_params = List[ParamExprId]()
        return self.fn_type(
            arg_types, ret_type, raises, raises_type, is_async, no_params
        )

    def fn_type(
        mut self,
        arg_types: Span[TypeId, _],
        ret_type: TypeId,
        raises: Bool,
        raises_type: TypeId,
        is_async: Bool,
        params: Span[ParamExprId, _],
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.FN
        r.primary_type = ret_type.raw
        r.aux = raises_type.raw
        if raises:
            r.flags |= TYPE_FLAG_RAISES
        if is_async:
            r.flags |= TYPE_FLAG_ASYNC
        return self.intern(r, arg_types, params)

    def ref_type(
        mut self,
        elem: TypeId,
        origin: OriginRef,
        is_mut: Bool = False,
        origin_expr: ParamExprId = ParamExprId.INVALID,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.REF
        r.primary_type = elem.raw
        r.origin = origin
        r.param_expr = origin_expr.raw
        if is_mut:
            r.flags |= TYPE_FLAG_MUT
        return self.intern(r)

    def ref_pack_type(
        mut self, elems: Span[TypeId, _], origin: OriginRef
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.REF_PACK
        r.origin = origin
        var no_params = List[ParamExprId]()
        return self.intern(r, elems, no_params)

    def pointer_type(
        mut self,
        elem: TypeId,
        origin: OriginRef = OriginRef.INVALID,
        is_mut: Bool = False,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.POINTER
        r.primary_type = elem.raw
        r.origin = origin
        if is_mut:
            r.flags |= TYPE_FLAG_MUT
        return self.intern(r)

    def tuple_type(
        mut self, elems: Span[TypeId, _], decl_id: DeclId = DeclId.INVALID
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.TUPLE
        r.decl_id = decl_id.raw
        var no_params = List[ParamExprId]()
        return self.intern(r, elems, no_params)

    def array_type(
        mut self,
        elem: TypeId,
        len_expr: ParamExprId = ParamExprId.INVALID,
        decl_id: DeclId = DeclId.INVALID,
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ARRAY
        r.decl_id = decl_id.raw
        r.primary_type = elem.raw
        r.param_expr = len_expr.raw
        return self.intern(r)

    def list_type(
        mut self, elem: TypeId, decl_id: DeclId = DeclId.INVALID
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.LIST_TYPE
        r.decl_id = decl_id.raw
        r.primary_type = elem.raw
        return self.intern(r)

    def union_type(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
        variants: Span[TypeId, _],
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.UNION
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        var no_params = List[ParamExprId]()
        return self.intern(r, variants, no_params)

    def union_type(mut self, decl_id: DeclId, name_sym: SymId) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.UNION
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r)

    def enum_type(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
        variants: Span[TypeId, _],
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ENUM
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        var no_params = List[ParamExprId]()
        return self.intern(r, variants, no_params)

    def enum_type(mut self, decl_id: DeclId, name_sym: SymId) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ENUM
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r)

    def meta_type(mut self, inner: TypeId) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.META_TYPE
        r.primary_type = inner.raw
        return self.intern(r)

    def origin_type(mut self, origin: OriginRef) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ORIGIN
        r.origin = origin
        return self.intern(r)

    def origin_set_type(
        mut self, origin: OriginRef, members: Span[TypeId, _]
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ORIGIN_SET
        r.origin = origin
        var no_params = List[ParamExprId]()
        return self.intern(r, members, no_params)

    def origin_set_type(mut self, origin: OriginRef) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.ORIGIN_SET
        r.origin = origin
        return self.intern(r)

    def module_type(mut self, decl_id: DeclId, name_sym: SymId) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.MODULE
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        return self.intern(r)

    def type_param(
        mut self,
        decl_id: DeclId,
        name_sym: SymId,
        depth: UInt16 = UInt16(0),
        index: UInt16 = UInt16(0),
    ) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.TYPE_PARAM
        r.decl_id = decl_id.raw
        r.name_sym = name_sym.raw
        r.reserved = (UInt32(depth) << UInt32(16)) | UInt32(index)
        return self.intern(r)

    def variadic_pack(mut self, elem: TypeId) -> TypeId:
        var r = CoreTypeRecord()
        r.kind = CoreTypeKind.VARIADIC_PACK
        r.primary_type = elem.raw
        return self.intern(r)

    # ===-------------------------------------------------------------------===#
    # Alias resolution, equivalence, and display formatting
    # ===-------------------------------------------------------------------===#

    def unwrap_alias(self, ty: TypeId, max_hops: Int = 32) -> TypeId:
        """Follow `ALIAS_REF.expanded` links while guarding against cycles."""
        var cur = ty
        for _ in range(max_hops):
            if not cur.is_valid() or Int(cur.raw) >= len(self.records):
                return ERROR_TYPE_ID
            var rec = self.records[Int(cur.raw)]
            if rec.kind != CoreTypeKind.ALIAS_REF:
                return cur
            var next = TypeId(rec.primary_type)
            if not next.is_valid():
                return cur
            cur = next
        return cur

    def types_equivalent_expanded(self, a: TypeId, b: TypeId) -> Bool:
        """Compare two types after peeling `ALIAS_REF` wrappers."""
        var ua = self.unwrap_alias(a)
        var ub = self.unwrap_alias(b)
        if ua == ub:
            return True
        var ra = self.get(ua)
        var rb = self.get(ub)
        if (
            ra.kind != rb.kind
            or ra.flags != rb.flags
            or ra.decl_id != rb.decl_id
            or ra.origin != rb.origin
            or ra.param_expr != rb.param_expr
            or ra.aux != rb.aux
            or ra.reserved != rb.reserved
            or ra.child_count != rb.child_count
            or ra.param_count != rb.param_count
        ):
            return False
        if ra.primary_type != INVALID_RAW_ID or rb.primary_type != INVALID_RAW_ID:
            if not self.types_equivalent_expanded(
                TypeId(ra.primary_type), TypeId(rb.primary_type)
            ):
                return False
        var ca = Int(ra.child_start)
        var cb = Int(rb.child_start)
        for i in range(Int(ra.child_count)):
            if not self.types_equivalent_expanded(
                self.children[ca + i], self.children[cb + i]
            ):
                return False
        var pa = Int(ra.param_start)
        var pb = Int(rb.param_start)
        for i in range(Int(ra.param_count)):
            if self.param_args[pa + i] != self.param_args[pb + i]:
                return False
        return True

    def format_type(
        self, ty: TypeId, strings: StringInterner, depth: Int = 0
    ) -> String:
        """Format a `CoreType` for display, preserving `ALIAS_REF` names."""
        if depth > 16:
            return String("...")
        if not ty.is_valid() or Int(ty.raw) >= len(self.records):
            return String("<error>")
        var rec = self.records[Int(ty.raw)]
        var k = rec.kind
        if k == CoreTypeKind.ERROR_TYPE:
            return String("<error>")
        if k == CoreTypeKind.VOID:
            return String("None")
        if k == CoreTypeKind.NEVER:
            return String("Never")
        if k == CoreTypeKind.BOOL:
            return String("Bool")
        if k == CoreTypeKind.INT_LITERAL:
            return String("IntLiteral")
        if k == CoreTypeKind.FLOAT_LITERAL:
            return String("FloatLiteral")
        if k == CoreTypeKind.STRING_LITERAL:
            return String("StringLiteral")
        if k == CoreTypeKind.INT:
            var prefix = "UInt" if (rec.flags & TYPE_FLAG_UNSIGNED) != 0 else "Int"
            if rec.aux > 0:
                return String(t"{prefix}{rec.aux}")
            return String(prefix)
        if k == CoreTypeKind.FLOAT:
            if rec.aux > 0:
                return String(t"Float{rec.aux}")
            return String("Float")
        if k == CoreTypeKind.DTYPE:
            if rec.name_sym != INVALID_RAW_ID:
                return strings.resolve(SymId(rec.name_sym))
            return String("DType")
        if k == CoreTypeKind.ALIAS_REF:
            # Always display the alias name (e.g. "Int"), never its expanded SIMD form.
            var base_name = strings.resolve(SymId(rec.name_sym))
            if rec.child_count == 0:
                return base_name
            var out = base_name
            out += "["
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                if i > 0:
                    out += ", "
                out += self.format_type(
                    self.children[cstart + i], strings, depth + 1
                )
            out += "]"
            return out
        if (
            k == CoreTypeKind.STRUCT
            or k == CoreTypeKind.TRAIT
            or k == CoreTypeKind.UNION
            or k == CoreTypeKind.ENUM
            or k == CoreTypeKind.MODULE
            or k == CoreTypeKind.TYPE_PARAM
        ):
            var name = strings.resolve(SymId(rec.name_sym))
            if rec.child_count == 0:
                return name
            var out = name
            out += "["
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                if i > 0:
                    out += ", "
                out += self.format_type(
                    self.children[cstart + i], strings, depth + 1
                )
            out += "]"
            return out
        if k == CoreTypeKind.SIMD:
            var elem_s = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            if rec.param_expr != INVALID_RAW_ID:
                return String(t"SIMD[{elem_s}, #{rec.param_expr}]")
            return String(t"SIMD[{elem_s}]")
        if k == CoreTypeKind.FN:
            var out = String("fn(")
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                if i > 0:
                    out += ", "
                out += self.format_type(
                    self.children[cstart + i], strings, depth + 1
                )
            out += ")"
            if (rec.flags & TYPE_FLAG_RAISES) != 0:
                out += " raises"
            if rec.primary_type != INVALID_RAW_ID:
                out += " -> "
                out += self.format_type(
                    TypeId(rec.primary_type), strings, depth + 1
                )
            return out
        if k == CoreTypeKind.REF:
            var kw = "mut " if (rec.flags & TYPE_FLAG_MUT) != 0 else ""
            var inner = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            return String(t"ref {kw}{inner}")
        if k == CoreTypeKind.POINTER:
            var inner = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            return String(t"Pointer[{inner}]")
        if k == CoreTypeKind.TUPLE:
            var out = String("Tuple[")
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                if i > 0:
                    out += ", "
                out += self.format_type(
                    self.children[cstart + i], strings, depth + 1
                )
            out += "]"
            return out
        if k == CoreTypeKind.LIST_TYPE:
            var inner = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            return String(t"List[{inner}]")
        if k == CoreTypeKind.ARRAY:
            var inner = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            return String(t"InlineArray[{inner}]")
        if k == CoreTypeKind.META_TYPE:
            var inner = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            return String(t"type[{inner}]")
        if k == CoreTypeKind.VARIADIC_PACK:
            var inner = self.format_type(
                TypeId(rec.primary_type), strings, depth + 1
            )
            return String(t"*{inner}")
        return String(k.as_str())
