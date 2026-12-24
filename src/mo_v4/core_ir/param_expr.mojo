"""Canonicalized flat interned parameter expression DAG (`ParamExprStore`).

Supports constant folding, canonical sum-of-products (SOP) normalization for
additive/multiplicative linear terms, De Bruijn bound-parameter indexing,
structural hash-consing, and clause-level proposition folding.

# upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
# upstream: Mojo/include/Mojo/KGENDialect/PropositionFold.h
"""

from std.collections import Dict, List, Optional
from std.hash import Hashable, Hasher
from std.os import abort

from mo_v4.base.hash import FNV1A_64_OFFSET_BASIS, fnv1a_64_u32, fnv1a_64_u64
from mo_v4.base.ids import DeclId, INVALID_RAW_ID, SymId


comptime MAX_SOP_TERMS: Int = 64

comptime PARAM_FLAG_NONE: UInt16 = UInt16(0)
comptime PARAM_FLAG_CONCRETE: UInt16 = UInt16(1 << 0)
comptime PARAM_FLAG_HAS_DEBRUIJN: UInt16 = UInt16(1 << 1)
comptime PARAM_FLAG_HAS_PARAM_REF: UInt16 = UInt16(1 << 2)
comptime PARAM_FLAG_HAS_UNKNOWN: UInt16 = UInt16(1 << 3)
comptime PARAM_FLAG_UNSIGNED: UInt16 = UInt16(1 << 4)


@fieldwise_init
struct ParamExprId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Canonical `UInt32` handle into a `ParamExprStore`."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID

    def write_to(self, mut writer: Some[Writer]):
        if not self.is_valid():
            writer.write("ParamExprId(INVALID)")
        else:
            writer.write("ParamExprId(", self.raw, ")")


@fieldwise_init
struct ParamOpKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Opcode for a flat `ParamExprNode`."""

    var code: UInt16

    # Literals / constants
    comptime INT_CONST = Self(0)
    comptime BOOL_CONST = Self(1)
    comptime FLOAT_CONST = Self(2)
    comptime DTYPE_CONST = Self(3)
    comptime STRING_CONST = Self(4)
    comptime UNIT_CONST = Self(5)

    # Aggregates
    comptime TUPLE = Self(10)
    comptime LIST = Self(11)
    comptime STRUCT = Self(12)

    # Parameter references
    comptime PARAM_REF = Self(20)
    comptime DEBRUIJN = Self(21)

    # Arithmetic binary
    comptime ADD = Self(30)
    comptime SUB = Self(31)
    comptime MUL = Self(32)
    comptime DIV = Self(33)
    comptime FLOOR_DIV = Self(34)
    comptime MOD = Self(35)
    comptime POW = Self(36)

    # Bitwise binary
    comptime BIT_AND = Self(40)
    comptime BIT_OR = Self(41)
    comptime BIT_XOR = Self(42)
    comptime SHL = Self(43)
    comptime SHR = Self(44)

    # Logical binary
    comptime LOG_AND = Self(50)
    comptime LOG_OR = Self(51)

    # Unary
    comptime NEG = Self(60)
    comptime NOT = Self(61)
    comptime BIT_NOT = Self(62)
    comptime POS = Self(63)

    # Comparisons
    comptime EQ = Self(70)
    comptime NE = Self(71)
    comptime LT = Self(72)
    comptime LE = Self(73)
    comptime GT = Self(74)
    comptime GE = Self(75)

    # Control / calls
    comptime SELECT = Self(80)
    comptime APPLY = Self(81)

    # Opaque fallback
    comptime UNKNOWN_SYMBOLIC = Self(255)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "int_const"
        if c == 1:
            return "bool_const"
        if c == 2:
            return "float_const"
        if c == 3:
            return "dtype_const"
        if c == 4:
            return "string_const"
        if c == 5:
            return "unit_const"
        if c == 10:
            return "tuple"
        if c == 11:
            return "list"
        if c == 12:
            return "struct"
        if c == 20:
            return "param_ref"
        if c == 21:
            return "debruijn"
        if c == 30:
            return "add"
        if c == 31:
            return "sub"
        if c == 32:
            return "mul"
        if c == 33:
            return "div"
        if c == 34:
            return "floor_div"
        if c == 35:
            return "mod"
        if c == 36:
            return "pow"
        if c == 40:
            return "bit_and"
        if c == 41:
            return "bit_or"
        if c == 42:
            return "bit_xor"
        if c == 43:
            return "shl"
        if c == 44:
            return "shr"
        if c == 50:
            return "log_and"
        if c == 51:
            return "log_or"
        if c == 60:
            return "neg"
        if c == 61:
            return "not"
        if c == 62:
            return "bit_not"
        if c == 63:
            return "pos"
        if c == 70:
            return "eq"
        if c == 71:
            return "ne"
        if c == 72:
            return "lt"
        if c == 73:
            return "le"
        if c == 74:
            return "gt"
        if c == 75:
            return "ge"
        if c == 80:
            return "select"
        if c == 81:
            return "apply"
        return "unknown_symbolic"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct ClauseInsertResult(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Result of inserting a proposition into a conjunction.

    # upstream: Mojo/include/Mojo/KGENDialect/PropositionFold.h
    """

    var code: UInt8

    comptime REDUNDANT = Self(0)
    comptime ADDED = Self(1)
    comptime CONTRADICTION = Self(2)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "redundant"
        if self.code == 1:
            return "added"
        return "contradiction"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct ParamExprNode(Defaultable, Equatable, TrivialRegisterPassable):
    """Compact 32-byte POD parameter expression node (1:1 with `FlatParamExprRecord`)."""

    var op: ParamOpKind  # @0
    var flags: UInt16  # @2
    var sym_id: UInt32  # @4
    var decl_id: UInt32  # @8
    var arg_start: UInt32  # @12
    var arg_count: UInt32  # @16
    var aux: UInt32  # @20 (type/dtype tag or De Bruijn index mirror)
    var payload: UInt64  # @24 (int bits, float bits, bool 0/1, or (depth<<32)|index)

    def __init__(out self):
        self.op = ParamOpKind.UNIT_CONST
        self.flags = PARAM_FLAG_CONCRETE
        self.sym_id = INVALID_RAW_ID
        self.decl_id = INVALID_RAW_ID
        self.arg_start = UInt32(0)
        self.arg_count = UInt32(0)
        self.aux = UInt32(0)
        self.payload = UInt64(0)

    @always_inline
    def as_int(self) -> Int64:
        return Int64(self.payload)

    @always_inline
    def as_bool(self) -> Bool:
        return self.payload != UInt64(0)

    @always_inline
    def debruijn_depth(self) -> UInt32:
        return UInt32(self.payload >> UInt64(32))

    @always_inline
    def debruijn_index(self) -> UInt32:
        return UInt32(self.payload & UInt64(0xFFFF_FFFF))

    @always_inline
    def is_concrete(self) -> Bool:
        return (self.flags & PARAM_FLAG_CONCRETE) != UInt16(0)

    @always_inline
    def has_unknown(self) -> Bool:
        return (self.flags & PARAM_FLAG_HAS_UNKNOWN) != UInt16(0)

    @always_inline
    def has_debruijn(self) -> Bool:
        return (self.flags & PARAM_FLAG_HAS_DEBRUIJN) != UInt16(0)

    def hash64(self, args: Span[ParamExprId, _]) -> UInt64:
        var h = fnv1a_64_u32(
            FNV1A_64_OFFSET_BASIS,
            UInt32(self.op.code) | (UInt32(self.flags) << UInt32(16)),
        )
        h = fnv1a_64_u32(h, self.sym_id)
        h = fnv1a_64_u32(h, self.decl_id)
        h = fnv1a_64_u32(h, self.aux)
        h = fnv1a_64_u64(h, self.payload)
        h = fnv1a_64_u32(h, UInt32(len(args)))
        for i in range(len(args)):
            h = fnv1a_64_u32(h, args[i].raw)
        return h


struct _Monomial(Copyable, Movable):
    var coeff: Int64
    var factors: List[ParamExprId]

    def __init__(out self, coeff: Int64):
        self.coeff = coeff
        self.factors = List[ParamExprId]()

    def __init__(out self, coeff: Int64, var factors: List[ParamExprId]):
        self.coeff = coeff
        self.factors = factors^


def _sort_param_ids(mut ids: List[ParamExprId]):
    var n = len(ids)
    if n <= 1:
        return
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var key = ids[i]
            var j = i
            while j >= gap and ids[j - gap].raw > key.raw:
                ids[j] = ids[j - gap]
                j -= gap
            ids[j] = key
        gap //= 2


def _factors_eq(a: List[ParamExprId], b: List[ParamExprId]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _compare_factors(a: List[ParamExprId], b: List[ParamExprId]) -> Int:
    # Constant term (empty factors) sorts last so variable terms come first.
    var la = len(a)
    var lb = len(b)
    if la == 0 and lb == 0:
        return 0
    if la == 0:
        return 1
    if lb == 0:
        return -1
    var n = la if la < lb else lb
    for i in range(n):
        if a[i].raw < b[i].raw:
            return -1
        if a[i].raw > b[i].raw:
            return 1
    if la < lb:
        return -1
    if la > lb:
        return 1
    return 0


def _merge_monomial(mut terms: List[_Monomial], var m: _Monomial):
    if m.coeff == 0:
        return
    for i in range(len(terms)):
        if _factors_eq(terms[i].factors, m.factors):
            terms[i].coeff += m.coeff
            if terms[i].coeff == 0:
                _ = terms.pop(i)
            return
    terms.append(m^)


def _sort_monomials(mut terms: List[_Monomial]):
    var n = len(terms)
    if n <= 1:
        return
    for i in range(1, n):
        var key = terms[i].copy()
        var j = i - 1
        while j >= 0 and _compare_factors(terms[j].factors, key.factors) > 0:
            terms[j + 1] = terms[j].copy()
            j -= 1
        terms[j + 1] = key^


def _floor_div_i64(a: Int64, b: Int64) -> Int64:
    var q = a // b
    var r = a % b
    if r != 0 and ((r < 0) != (b < 0)):
        q -= 1
    return q


def _floor_mod_i64(a: Int64, b: Int64) -> Int64:
    var r = a % b
    if r != 0 and ((r < 0) != (b < 0)):
        r += b
    return r


def _pow_i64_checked(base: Int64, exp: Int64) -> Optional[Int64]:
    if exp < 0 or exp > 62:
        return None
    var acc: Int64 = 1
    var b = base
    var e = exp
    while e > 0:
        if (e & 1) != 0:
            if b != 0 and acc != 0:
                var max_abs: Int64 = 0x7FFF_FFFF_FFFF_FFFF
                var ab = -b if b < 0 else b
                var aa = -acc if acc < 0 else acc
                if aa > max_abs // ab:
                    return None
            acc *= b
        e >>= 1
        if e > 0:
            var max_abs: Int64 = 0x7FFF_FFFF_FFFF_FFFF
            var ab = -b if b < 0 else b
            if ab > 0 and ab > max_abs // ab:
                return None
            b *= b
    return Optional(acc)


def _negate_cmp_op(op: ParamOpKind) -> Optional[ParamOpKind]:
    if op == ParamOpKind.EQ:
        return Optional(ParamOpKind.NE)
    if op == ParamOpKind.NE:
        return Optional(ParamOpKind.EQ)
    if op == ParamOpKind.LT:
        return Optional(ParamOpKind.GE)
    if op == ParamOpKind.LE:
        return Optional(ParamOpKind.GT)
    if op == ParamOpKind.GT:
        return Optional(ParamOpKind.LE)
    if op == ParamOpKind.GE:
        return Optional(ParamOpKind.LT)
    return None


def _swap_cmp_op(op: ParamOpKind) -> ParamOpKind:
    if op == ParamOpKind.LT:
        return ParamOpKind.GT
    if op == ParamOpKind.LE:
        return ParamOpKind.GE
    if op == ParamOpKind.GT:
        return ParamOpKind.LT
    if op == ParamOpKind.GE:
        return ParamOpKind.LE
    return op


def _int_interval_relation(
    op_a: ParamOpKind, ca: Int64, op_b: ParamOpKind, cb: Int64
) -> Optional[ClauseInsertResult]:
    """Compare two integer bounds `(x op_a ca)` and `(x op_b cb)` on the same `x`."""
    # Check contradiction / redundancy for exact equality constraints.
    if op_a == ParamOpKind.EQ:
        var holds = False
        if op_b == ParamOpKind.EQ:
            holds = ca == cb
        elif op_b == ParamOpKind.NE:
            holds = ca != cb
        elif op_b == ParamOpKind.LT:
            holds = ca < cb
        elif op_b == ParamOpKind.LE:
            holds = ca <= cb
        elif op_b == ParamOpKind.GT:
            holds = ca > cb
        elif op_b == ParamOpKind.GE:
            holds = ca >= cb
        return Optional(
            ClauseInsertResult.REDUNDANT
            if holds
            else ClauseInsertResult.CONTRADICTION
        )

    if op_b == ParamOpKind.EQ:
        var violated = False
        if op_a == ParamOpKind.NE:
            violated = cb == ca
        elif op_a == ParamOpKind.LT:
            violated = cb >= ca
        elif op_a == ParamOpKind.LE:
            violated = cb > ca
        elif op_a == ParamOpKind.GT:
            violated = cb <= ca
        elif op_a == ParamOpKind.GE:
            violated = cb < ca
        if violated:
            return Optional(ClauseInsertResult.CONTRADICTION)
        return None

    # Upper vs upper, lower vs lower, upper vs lower bounds.
    if op_a == ParamOpKind.LT and op_b == ParamOpKind.LT:
        if ca <= cb:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.LE and op_b == ParamOpKind.LE:
        if ca <= cb:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.LT and op_b == ParamOpKind.LE:
        if ca <= cb + 1:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.LE and op_b == ParamOpKind.LT:
        if ca < cb:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.GT and op_b == ParamOpKind.GT:
        if ca >= cb:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.GE and op_b == ParamOpKind.GE:
        if ca >= cb:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.GT and op_b == ParamOpKind.GE:
        if ca >= cb - 1:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.GE and op_b == ParamOpKind.GT:
        if ca > cb:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.LT and op_b == ParamOpKind.GE:
        if ca <= cb:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.LT and op_b == ParamOpKind.GT:
        if ca <= cb + 1:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.LE and op_b == ParamOpKind.GT:
        if ca <= cb:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.LE and op_b == ParamOpKind.GE:
        if ca < cb:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.GT and op_b == ParamOpKind.LE:
        if ca >= cb:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.GT and op_b == ParamOpKind.LT:
        if ca >= cb - 1:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.GE and op_b == ParamOpKind.LT:
        if ca >= cb:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.GE and op_b == ParamOpKind.LE:
        if ca > cb:
            return Optional(ClauseInsertResult.CONTRADICTION)
    elif op_a == ParamOpKind.LT and op_b == ParamOpKind.NE:
        if cb >= ca:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.LE and op_b == ParamOpKind.NE:
        if cb > ca:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.GT and op_b == ParamOpKind.NE:
        if cb <= ca:
            return Optional(ClauseInsertResult.REDUNDANT)
    elif op_a == ParamOpKind.GE and op_b == ParamOpKind.NE:
        if cb < ca:
            return Optional(ClauseInsertResult.REDUNDANT)
    return None


struct ParamExprStore(Copyable, Movable, Sized):
    """Flat hash-consed DAG of canonical parameter expressions.

    Canonicalization includes constant folding, SOP linear/polynomial
    normalization, commutative operand ordering, De Bruijn indexing utilities,
    and clause-level proposition folding.

    # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
    # upstream: Mojo/include/Mojo/KGENDialect/PropositionFold.h
    """

    var nodes: List[ParamExprNode]
    var args: List[ParamExprId]
    var _intern: Dict[UInt64, List[ParamExprId]]
    var false_id: ParamExprId
    var true_id: ParamExprId
    var zero_id: ParamExprId
    var one_id: ParamExprId

    def __init__(out self):
        self.nodes = List[ParamExprNode]()
        self.args = List[ParamExprId]()
        self._intern = Dict[UInt64, List[ParamExprId]]()
        self.false_id = ParamExprId.INVALID
        self.true_id = ParamExprId.INVALID
        self.zero_id = ParamExprId.INVALID
        self.one_id = ParamExprId.INVALID
        self.false_id = self.bool_const(False)
        self.true_id = self.bool_const(True)
        self.zero_id = self.int_const(Int64(0))
        self.one_id = self.int_const(Int64(1))

    @always_inline
    def __len__(self) -> Int:
        return len(self.nodes)

    def get(self, id: ParamExprId) -> ParamExprNode:
        return self.nodes[Int(id.raw)]

    def get_args(self, id: ParamExprId) -> List[ParamExprId]:
        var node = self.nodes[Int(id.raw)]
        var out = List[ParamExprId](capacity=Int(node.arg_count))
        var start = Int(node.arg_start)
        for i in range(Int(node.arg_count)):
            out.append(self.args[start + i])
        return out^

    def _compute_flags(
        self, op: ParamOpKind, arg_ids: Span[ParamExprId, _], base: UInt16
    ) -> UInt16:
        var f = base
        if op == ParamOpKind.DEBRUIJN:
            f |= PARAM_FLAG_HAS_DEBRUIJN
            f &= ~PARAM_FLAG_CONCRETE
        elif op == ParamOpKind.PARAM_REF:
            f |= PARAM_FLAG_HAS_PARAM_REF
            f &= ~PARAM_FLAG_CONCRETE
        elif op == ParamOpKind.UNKNOWN_SYMBOLIC:
            f |= PARAM_FLAG_HAS_UNKNOWN
            f &= ~PARAM_FLAG_CONCRETE
        elif op == ParamOpKind.APPLY:
            f &= ~PARAM_FLAG_CONCRETE

        var is_lit = (
            op == ParamOpKind.INT_CONST
            or op == ParamOpKind.BOOL_CONST
            or op == ParamOpKind.FLOAT_CONST
            or op == ParamOpKind.DTYPE_CONST
            or op == ParamOpKind.STRING_CONST
            or op == ParamOpKind.UNIT_CONST
        )
        var all_concrete = (
            is_lit
            or op == ParamOpKind.TUPLE
            or op == ParamOpKind.LIST
            or op == ParamOpKind.STRUCT
        )
        for i in range(len(arg_ids)):
            var child = self.nodes[Int(arg_ids[i].raw)]
            f |= child.flags & (
                PARAM_FLAG_HAS_DEBRUIJN
                | PARAM_FLAG_HAS_PARAM_REF
                | PARAM_FLAG_HAS_UNKNOWN
            )
            if not child.is_concrete():
                all_concrete = False
        if all_concrete and (f & PARAM_FLAG_HAS_UNKNOWN) == UInt16(0):
            f |= PARAM_FLAG_CONCRETE
        else:
            f &= ~PARAM_FLAG_CONCRETE
        return f

    def _node_eq(
        self,
        a: ParamExprNode,
        b: ParamExprNode,
        b_args: Span[ParamExprId, _],
    ) -> Bool:
        if (
            a.op != b.op
            or a.flags != b.flags
            or a.sym_id != b.sym_id
            or a.decl_id != b.decl_id
            or a.aux != b.aux
            or a.payload != b.payload
            or Int(a.arg_count) != len(b_args)
        ):
            return False
        var start = Int(a.arg_start)
        for i in range(len(b_args)):
            if self.args[start + i] != b_args[i]:
                return False
        return True

    def _intern_node(
        mut self,
        node_in: ParamExprNode,
        arg_ids: Span[ParamExprId, _],
    ) -> ParamExprId:
        var node = node_in
        node.flags = self._compute_flags(node.op, arg_ids, node.flags)
        var h = node.hash64(arg_ids)
        if case .some(ref bucket) = self._intern.find(h):
            for i in range(len(bucket)):
                var cand = bucket[i]
                if self._node_eq(self.nodes[Int(cand.raw)], node, arg_ids):
                    return cand
        var arg_start = UInt32(len(self.args))
        for i in range(len(arg_ids)):
            self.args.append(arg_ids[i])
        node.arg_start = arg_start
        node.arg_count = UInt32(len(arg_ids))
        var idx = len(self.nodes)
        if idx >= Int(UInt32.max):
            abort("ParamExprStore exhausted UInt32 ParamExprId space")
        var id = ParamExprId(UInt32(idx))
        self.nodes.append(node)
        if case .some(ref bucket) = self._intern.find(h):
            var nb = bucket.copy()
            nb.append(id)
            self._intern[h] = nb^
        else:
            var nb = List[ParamExprId]()
            nb.append(id)
            self._intern[h] = nb^
        return id

    # ===-------------------------------------------------------------------===#
    # Leaf constructors
    # ===-------------------------------------------------------------------===#

    def int_const(
        mut self,
        value: Int64,
        dtype_tag: UInt32 = UInt32(0),
        unsigned: Bool = False,
    ) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.INT_CONST
        node.flags = PARAM_FLAG_CONCRETE | (
            PARAM_FLAG_UNSIGNED if unsigned else PARAM_FLAG_NONE
        )
        node.aux = dtype_tag
        node.payload = UInt64(value)
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def bool_const(mut self, value: Bool) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.BOOL_CONST
        node.flags = PARAM_FLAG_CONCRETE
        node.payload = UInt64(1 if value else 0)
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def float_const_bits(
        mut self, bits: UInt64, dtype_tag: UInt32 = UInt32(0)
    ) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.FLOAT_CONST
        node.flags = PARAM_FLAG_CONCRETE
        node.aux = dtype_tag
        node.payload = bits
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def dtype_const(mut self, dtype_code: UInt64, name_sym: SymId) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.DTYPE_CONST
        node.flags = PARAM_FLAG_CONCRETE
        node.sym_id = name_sym.raw
        node.payload = dtype_code
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def string_const(mut self, sym_id: SymId) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.STRING_CONST
        node.flags = PARAM_FLAG_CONCRETE
        node.sym_id = sym_id.raw
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def unit_const(mut self) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.UNIT_CONST
        node.flags = PARAM_FLAG_CONCRETE
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def param_ref(
        mut self, decl_id: DeclId, name_sym: SymId, type_tag: UInt32 = UInt32(0)
    ) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.PARAM_REF
        node.flags = PARAM_FLAG_HAS_PARAM_REF
        node.decl_id = decl_id.raw
        node.sym_id = name_sym.raw
        node.aux = type_tag
        var empty = List[ParamExprId]()
        return self._intern_node(node, empty)

    def debruijn(
        mut self, depth: UInt32, index: UInt32, type_tag: UInt32 = UInt32(0)
    ) -> ParamExprId:
        """Construct a De Bruijn bound-parameter reference `(depth, index)`.

        # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
        """
        var node = ParamExprNode()
        node.op = ParamOpKind.DEBRUIJN
        node.flags = PARAM_FLAG_HAS_DEBRUIJN
        node.aux = index
        node.payload = (UInt64(depth) << UInt64(32)) | UInt64(index)
        var empty = List[ParamExprId]()
        _ = type_tag
        return self._intern_node(node, empty)

    def unknown_symbolic(mut self, sym_id: SymId) -> ParamExprId:
        var empty = List[ParamExprId]()
        return self.unknown_symbolic(sym_id, empty)

    def unknown_symbolic(
        mut self, sym_id: SymId, args: Span[ParamExprId, _]
    ) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.UNKNOWN_SYMBOLIC
        node.flags = PARAM_FLAG_HAS_UNKNOWN
        node.sym_id = sym_id.raw
        return self._intern_node(node, args)

    # ===-------------------------------------------------------------------===#
    # Aggregate / call constructors
    # ===-------------------------------------------------------------------===#

    def tuple_expr(mut self, elems: Span[ParamExprId, _]) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.TUPLE
        return self._intern_node(node, elems)

    def list_expr(mut self, elems: Span[ParamExprId, _]) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.LIST
        return self._intern_node(node, elems)

    def struct_expr(
        mut self, decl_id: DeclId, fields: Span[ParamExprId, _]
    ) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.STRUCT
        node.decl_id = decl_id.raw
        return self._intern_node(node, fields)

    def apply(
        mut self,
        callee_decl: DeclId,
        callee_sym: SymId,
        args: Span[ParamExprId, _],
    ) -> ParamExprId:
        var node = ParamExprNode()
        node.op = ParamOpKind.APPLY
        node.decl_id = callee_decl.raw
        node.sym_id = callee_sym.raw
        return self._intern_node(node, args)

    def select(
        mut self, cond: ParamExprId, when_true: ParamExprId, when_false: ParamExprId
    ) -> ParamExprId:
        var cn = self.nodes[Int(cond.raw)]
        if cn.op == ParamOpKind.BOOL_CONST:
            return when_true if cn.as_bool() else when_false
        if when_true == when_false:
            return when_true
        var a = List[ParamExprId](capacity=3)
        a.append(cond)
        a.append(when_true)
        a.append(when_false)
        var node = ParamExprNode()
        node.op = ParamOpKind.SELECT
        return self._intern_node(node, a)

    # ===-------------------------------------------------------------------===#
    # Canonical SOP expansion for additive/multiplicative linear terms
    # ===-------------------------------------------------------------------===#

    def _to_sop(self, id: ParamExprId) -> Optional[List[_Monomial]]:
        var node = self.nodes[Int(id.raw)]
        if node.op == ParamOpKind.INT_CONST:
            var out = List[_Monomial]()
            var v = node.as_int()
            if v != 0:
                out.append(_Monomial(v))
            return Optional(out^)
        if node.op == ParamOpKind.NEG:
            var inner = self.args[Int(node.arg_start)]
            if case .some(sub) = self._to_sop(inner):
                var out = List[_Monomial](capacity=len(sub))
                for i in range(len(sub)):
                    out.append(_Monomial(-sub[i].coeff, sub[i].factors.copy()))
                return Optional(out^)
            return None
        if node.op == ParamOpKind.ADD:
            var out = List[_Monomial]()
            var start = Int(node.arg_start)
            for i in range(Int(node.arg_count)):
                if case .some(part) = self._to_sop(self.args[start + i]):
                    for j in range(len(part)):
                        _merge_monomial(
                            out,
                            _Monomial(part[j].coeff, part[j].factors.copy()),
                        )
                        if len(out) > MAX_SOP_TERMS:
                            return None
                else:
                    return None
            return Optional(out^)
        if node.op == ParamOpKind.SUB:
            var start = Int(node.arg_start)
            if node.arg_count != UInt32(2):
                return None
            var lhs_opt = self._to_sop(self.args[start])
            var rhs_opt = self._to_sop(self.args[start + 1])
            if case .some(ref lhs_sop) = lhs_opt:
                if case .some(ref rhs_sop) = rhs_opt:
                    var out = lhs_sop.copy()
                    for j in range(len(rhs_sop)):
                        _merge_monomial(
                            out,
                            _Monomial(-rhs_sop[j].coeff, rhs_sop[j].factors.copy()),
                        )
                        if len(out) > MAX_SOP_TERMS:
                            return None
                    return Optional(out^)
            return None
        if node.op == ParamOpKind.MUL:
            var acc = List[_Monomial]()
            acc.append(_Monomial(Int64(1)))
            var start = Int(node.arg_start)
            for i in range(Int(node.arg_count)):
                var part_opt = self._to_sop(self.args[start + i])
                if case .some(ref part) = part_opt:
                    var prod = List[_Monomial]()
                    for a_idx in range(len(acc)):
                        for b_idx in range(len(part)):
                            var factors = acc[a_idx].factors.copy()
                            for f_idx in range(len(part[b_idx].factors)):
                                factors.append(part[b_idx].factors[f_idx])
                            _sort_param_ids(factors)
                            _merge_monomial(
                                prod,
                                _Monomial(
                                    acc[a_idx].coeff * part[b_idx].coeff, factors^
                                ),
                            )
                            if len(prod) > MAX_SOP_TERMS:
                                return None
                    acc = prod^
                else:
                    return None
            return Optional(acc^)
        # Treat any other expression as an atomic factor.
        var atom = List[_Monomial]()
        var fs = List[ParamExprId]()
        fs.append(id)
        atom.append(_Monomial(Int64(1), fs^))
        return Optional(atom^)

    def _from_sop(mut self, mut terms: List[_Monomial]) -> ParamExprId:
        var filtered = List[_Monomial]()
        for i in range(len(terms)):
            if terms[i].coeff != 0:
                var fs = terms[i].factors.copy()
                _sort_param_ids(fs)
                _merge_monomial(filtered, _Monomial(terms[i].coeff, fs^))
        if len(filtered) == 0:
            return self.zero_id
        _sort_monomials(filtered)

        var sum_args = List[ParamExprId](capacity=len(filtered))
        for i in range(len(filtered)):
            var coeff = filtered[i].coeff
            ref fs = filtered[i].factors
            if len(fs) == 0:
                sum_args.append(self.int_const(coeff))
            elif coeff == 1 and len(fs) == 1:
                sum_args.append(fs[0])
            else:
                var mul_args = List[ParamExprId](capacity=len(fs) + 1)
                if coeff != 1:
                    mul_args.append(self.int_const(coeff))
                for j in range(len(fs)):
                    mul_args.append(fs[j])
                var mnode = ParamExprNode()
                mnode.op = ParamOpKind.MUL
                sum_args.append(self._intern_node(mnode, mul_args))
        if len(sum_args) == 1:
            return sum_args[0]
        var snode = ParamExprNode()
        snode.op = ParamOpKind.ADD
        return self._intern_node(snode, sum_args)

    # ===-------------------------------------------------------------------===#
    # Unary / binary / comparison canonical constructors
    # ===-------------------------------------------------------------------===#

    def unary(mut self, op: ParamOpKind, operand: ParamExprId) -> ParamExprId:
        var n = self.nodes[Int(operand.raw)]
        if op == ParamOpKind.POS:
            return operand
        if op == ParamOpKind.NEG:
            if n.op == ParamOpKind.INT_CONST:
                return self.int_const(-n.as_int())
            if n.op == ParamOpKind.NEG:
                return self.args[Int(n.arg_start)]
            if case .some(sop) = self._to_sop(operand):
                var negated = List[_Monomial](capacity=len(sop))
                for i in range(len(sop)):
                    negated.append(
                        _Monomial(-sop[i].coeff, sop[i].factors.copy())
                    )
                return self._from_sop(negated)
        if op == ParamOpKind.BIT_NOT:
            if n.op == ParamOpKind.INT_CONST:
                return self.int_const(~n.as_int())
            if n.op == ParamOpKind.BIT_NOT:
                return self.args[Int(n.arg_start)]
        if op == ParamOpKind.NOT:
            if n.op == ParamOpKind.BOOL_CONST:
                return self.bool_const(not n.as_bool())
            if n.op == ParamOpKind.NOT:
                return self.args[Int(n.arg_start)]
            if case .some(neg_cmp) = _negate_cmp_op(n.op):
                var start = Int(n.arg_start)
                if n.arg_count == UInt32(2):
                    return self.binary(
                        neg_cmp, self.args[start], self.args[start + 1]
                    )
        var args = List[ParamExprId](capacity=1)
        args.append(operand)
        var node = ParamExprNode()
        node.op = op
        return self._intern_node(node, args)

    def _flatten_assoc(
        self, op: ParamOpKind, lhs: ParamExprId, rhs: ParamExprId
    ) -> List[ParamExprId]:
        var out = List[ParamExprId]()
        var ln = self.nodes[Int(lhs.raw)]
        if ln.op == op:
            var s = Int(ln.arg_start)
            for i in range(Int(ln.arg_count)):
                out.append(self.args[s + i])
        else:
            out.append(lhs)
        var rn = self.nodes[Int(rhs.raw)]
        if rn.op == op:
            var s = Int(rn.arg_start)
            for i in range(Int(rn.arg_count)):
                out.append(self.args[s + i])
        else:
            out.append(rhs)
        return out^

    def _is_negation_of(self, a: ParamExprId, b: ParamExprId) -> Bool:
        var an = self.nodes[Int(a.raw)]
        if an.op == ParamOpKind.NOT and self.args[Int(an.arg_start)] == b:
            return True
        var bn = self.nodes[Int(b.raw)]
        if bn.op == ParamOpKind.NOT and self.args[Int(bn.arg_start)] == a:
            return True
        if an.arg_count == UInt32(2) and bn.arg_count == UInt32(2):
            if case .some(neg) = _negate_cmp_op(an.op):
                if (
                    neg == bn.op
                    and self.args[Int(an.arg_start)]
                    == self.args[Int(bn.arg_start)]
                    and self.args[Int(an.arg_start) + 1]
                    == self.args[Int(bn.arg_start) + 1]
                ):
                    return True
        return False

    def binary(
        mut self, op: ParamOpKind, lhs: ParamExprId, rhs: ParamExprId
    ) -> ParamExprId:
        var ln = self.nodes[Int(lhs.raw)]
        var rn = self.nodes[Int(rhs.raw)]

        # Additive/multiplicative SOP canonicalization.
        if op == ParamOpKind.ADD or op == ParamOpKind.SUB or op == ParamOpKind.MUL:
            var lhs_sop = self._to_sop(lhs)
            var rhs_sop = self._to_sop(rhs)
            if case .some(ref ls) = lhs_sop:
                if case .some(ref rs) = rhs_sop:
                    if op == ParamOpKind.ADD:
                        var out = ls.copy()
                        var ok = True
                        for i in range(len(rs)):
                            _merge_monomial(
                                out, _Monomial(rs[i].coeff, rs[i].factors.copy())
                            )
                            if len(out) > MAX_SOP_TERMS:
                                ok = False
                                break
                        if ok:
                            return self._from_sop(out)
                    elif op == ParamOpKind.SUB:
                        var out = ls.copy()
                        var ok = True
                        for i in range(len(rs)):
                            _merge_monomial(
                                out, _Monomial(-rs[i].coeff, rs[i].factors.copy())
                            )
                            if len(out) > MAX_SOP_TERMS:
                                ok = False
                                break
                        if ok:
                            return self._from_sop(out)
                    else:
                        var prod = List[_Monomial]()
                        var ok = True
                        for a_idx in range(len(ls)):
                            for b_idx in range(len(rs)):
                                var fs = ls[a_idx].factors.copy()
                                for f_idx in range(len(rs[b_idx].factors)):
                                    fs.append(rs[b_idx].factors[f_idx])
                                _sort_param_ids(fs)
                                _merge_monomial(
                                    prod,
                                    _Monomial(
                                        ls[a_idx].coeff * rs[b_idx].coeff, fs^
                                    ),
                                )
                                if len(prod) > MAX_SOP_TERMS:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            return self._from_sop(prod)

        # Integer constant folding for non-SOP binary ops.
        if ln.op == ParamOpKind.INT_CONST and rn.op == ParamOpKind.INT_CONST:
            var lv = ln.as_int()
            var rv = rn.as_int()
            if op == ParamOpKind.DIV and rv != 0:
                return self.int_const(lv // rv)
            if op == ParamOpKind.FLOOR_DIV and rv != 0:
                return self.int_const(_floor_div_i64(lv, rv))
            if op == ParamOpKind.MOD and rv != 0:
                return self.int_const(_floor_mod_i64(lv, rv))
            if op == ParamOpKind.POW:
                if case .some(p) = _pow_i64_checked(lv, rv):
                    return self.int_const(p)
            if op == ParamOpKind.BIT_AND:
                return self.int_const(lv & rv)
            if op == ParamOpKind.BIT_OR:
                return self.int_const(lv | rv)
            if op == ParamOpKind.BIT_XOR:
                return self.int_const(lv ^ rv)
            if op == ParamOpKind.SHL and rv >= 0 and rv < 64:
                return self.int_const(lv << rv)
            if op == ParamOpKind.SHR and rv >= 0 and rv < 64:
                return self.int_const(lv >> rv)
            if op == ParamOpKind.EQ:
                return self.bool_const(lv == rv)
            if op == ParamOpKind.NE:
                return self.bool_const(lv != rv)
            if op == ParamOpKind.LT:
                return self.bool_const(lv < rv)
            if op == ParamOpKind.LE:
                return self.bool_const(lv <= rv)
            if op == ParamOpKind.GT:
                return self.bool_const(lv > rv)
            if op == ParamOpKind.GE:
                return self.bool_const(lv >= rv)

        # Boolean / string / dtype constant comparison folding.
        if ln.op == ParamOpKind.BOOL_CONST and rn.op == ParamOpKind.BOOL_CONST:
            if op == ParamOpKind.EQ:
                return self.bool_const(ln.as_bool() == rn.as_bool())
            if op == ParamOpKind.NE:
                return self.bool_const(ln.as_bool() != rn.as_bool())

        if (
            ln.op == ParamOpKind.STRING_CONST
            and rn.op == ParamOpKind.STRING_CONST
        ):
            if op == ParamOpKind.EQ:
                return self.bool_const(ln.sym_id == rn.sym_id)
            if op == ParamOpKind.NE:
                return self.bool_const(ln.sym_id != rn.sym_id)

        if ln.op == ParamOpKind.DTYPE_CONST and rn.op == ParamOpKind.DTYPE_CONST:
            if op == ParamOpKind.EQ:
                return self.bool_const(ln.payload == rn.payload)
            if op == ParamOpKind.NE:
                return self.bool_const(ln.payload != rn.payload)

        # Logical AND / OR flattening & proposition simplification.
        if op == ParamOpKind.LOG_AND or op == ParamOpKind.LOG_OR:
            var absorbing = self.false_id if op == ParamOpKind.LOG_AND else self.true_id
            var identity = self.true_id if op == ParamOpKind.LOG_AND else self.false_id
            var flat = self._flatten_assoc(op, lhs, rhs)
            var kept = List[ParamExprId]()
            for i in range(len(flat)):
                var item = flat[i]
                if item == absorbing:
                    return absorbing
                if item == identity:
                    continue
                var dup = False
                for j in range(len(kept)):
                    if kept[j] == item:
                        dup = True
                        break
                    if self._is_negation_of(kept[j], item):
                        return absorbing
                if not dup:
                    kept.append(item)
            if len(kept) == 0:
                return identity
            if len(kept) == 1:
                return kept[0]
            _sort_param_ids(kept)
            var lnode = ParamExprNode()
            lnode.op = op
            return self._intern_node(lnode, kept)

        # Reflexive comparisons on pure expressions.
        if (
            lhs == rhs
            and not ln.has_unknown()
            and (
                op == ParamOpKind.EQ
                or op == ParamOpKind.LE
                or op == ParamOpKind.GE
            )
        ):
            return self.true_id
        if (
            lhs == rhs
            and not ln.has_unknown()
            and (
                op == ParamOpKind.NE
                or op == ParamOpKind.LT
                or op == ParamOpKind.GT
            )
        ):
            return self.false_id

        # Canonical commutative operand ordering.
        var a = lhs
        var b = rhs
        var eff_op = op
        if (
            op == ParamOpKind.EQ
            or op == ParamOpKind.NE
            or op == ParamOpKind.BIT_AND
            or op == ParamOpKind.BIT_OR
            or op == ParamOpKind.BIT_XOR
            or op == ParamOpKind.ADD
            or op == ParamOpKind.MUL
        ):
            if b.raw < a.raw:
                var tmp = a
                a = b
                b = tmp
        elif (
            op == ParamOpKind.LT
            or op == ParamOpKind.LE
            or op == ParamOpKind.GT
            or op == ParamOpKind.GE
        ):
            # Place non-const on left when comparing with INT_CONST for PropositionFold.
            if (
                self.nodes[Int(a.raw)].op == ParamOpKind.INT_CONST
                and self.nodes[Int(b.raw)].op != ParamOpKind.INT_CONST
            ):
                var tmp = a
                a = b
                b = tmp
                eff_op = _swap_cmp_op(op)

        var args = List[ParamExprId](capacity=2)
        args.append(a)
        args.append(b)
        var node = ParamExprNode()
        node.op = eff_op
        return self._intern_node(node, args)

    # ===-------------------------------------------------------------------===#
    # De Bruijn indexing utilities (KGENParameters.h)
    # ===-------------------------------------------------------------------===#

    def has_escaping_ref(
        self, id: ParamExprId, current_depth: UInt32 = UInt32(0)
    ) -> Bool:
        """Return True iff `id` contains a De Bruijn ref with `depth >= current_depth`.

        # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
        """
        var node = self.nodes[Int(id.raw)]
        if not node.has_debruijn():
            return False
        if node.op == ParamOpKind.DEBRUIJN:
            return node.debruijn_depth() >= current_depth
        var start = Int(node.arg_start)
        for i in range(Int(node.arg_count)):
            if self.has_escaping_ref(self.args[start + i], current_depth):
                return True
        return False

    def _rebuild_with_args(
        mut self, node: ParamExprNode, new_args: Span[ParamExprId, _]
    ) -> ParamExprId:
        var op = node.op
        if op == ParamOpKind.NEG or op == ParamOpKind.NOT or op == ParamOpKind.BIT_NOT or op == ParamOpKind.POS:
            if len(new_args) == 1:
                return self.unary(op, new_args[0])
        if op == ParamOpKind.SELECT and len(new_args) == 3:
            return self.select(new_args[0], new_args[1], new_args[2])
        if (
            op == ParamOpKind.ADD
            or op == ParamOpKind.MUL
            or op == ParamOpKind.LOG_AND
            or op == ParamOpKind.LOG_OR
        ):
            if len(new_args) == 0:
                return self.zero_id
            var acc = new_args[0]
            for i in range(1, len(new_args)):
                acc = self.binary(op, acc, new_args[i])
            return acc
        if len(new_args) == 2 and (
            op == ParamOpKind.SUB
            or op == ParamOpKind.DIV
            or op == ParamOpKind.FLOOR_DIV
            or op == ParamOpKind.MOD
            or op == ParamOpKind.POW
            or op == ParamOpKind.BIT_AND
            or op == ParamOpKind.BIT_OR
            or op == ParamOpKind.BIT_XOR
            or op == ParamOpKind.SHL
            or op == ParamOpKind.SHR
            or op == ParamOpKind.EQ
            or op == ParamOpKind.NE
            or op == ParamOpKind.LT
            or op == ParamOpKind.LE
            or op == ParamOpKind.GT
            or op == ParamOpKind.GE
        ):
            return self.binary(op, new_args[0], new_args[1])
        return self._intern_node(node, new_args)

    def adjust_depth(
        mut self,
        id: ParamExprId,
        delta: Int32,
        min_depth: UInt32 = UInt32(0),
    ) -> ParamExprId:
        """Shift De Bruijn depths >= `min_depth` by `delta`.

        # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
        """
        var node = self.nodes[Int(id.raw)]
        if not node.has_debruijn() or delta == 0:
            return id
        if node.op == ParamOpKind.DEBRUIJN:
            var d = node.debruijn_depth()
            if d < min_depth:
                return id
            var next = Int64(d) + Int64(delta)
            if next < 0:
                next = 0
            return self.debruijn(UInt32(next), node.debruijn_index())
        var old_args = self.get_args(id)
        var new_args = List[ParamExprId](capacity=len(old_args))
        var changed = False
        for i in range(len(old_args)):
            var mapped = self.adjust_depth(old_args[i], delta, min_depth)
            if mapped != old_args[i]:
                changed = True
            new_args.append(mapped)
        if not changed:
            return id
        return self._rebuild_with_args(node, new_args)

    def substitute_debruijn(
        mut self,
        id: ParamExprId,
        target_depth: UInt32,
        bindings: Span[ParamExprId, _],
    ) -> ParamExprId:
        """Replace `DEBRUIJN(target_depth, i)` with `bindings[i]` and re-canonicalize."""
        var node = self.nodes[Int(id.raw)]
        if not node.has_debruijn():
            return id
        if node.op == ParamOpKind.DEBRUIJN:
            if node.debruijn_depth() == target_depth:
                var idx = Int(node.debruijn_index())
                if idx < len(bindings):
                    return bindings[idx]
            return id
        var old_args = self.get_args(id)
        var new_args = List[ParamExprId](capacity=len(old_args))
        var changed = False
        for i in range(len(old_args)):
            var mapped = self.substitute_debruijn(
                old_args[i], target_depth, bindings
            )
            if mapped != old_args[i]:
                changed = True
            new_args.append(mapped)
        if not changed:
            return id
        return self._rebuild_with_args(node, new_args)

    def abstract_param_ref(
        mut self,
        id: ParamExprId,
        decl_id: DeclId,
        sym_id: SymId,
        target_depth: UInt32,
        index: UInt32,
    ) -> ParamExprId:
        """Replace matching named `PARAM_REF` with `DEBRUIJN(target_depth, index)`.

        # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
        """
        var node = self.nodes[Int(id.raw)]
        if node.op == ParamOpKind.PARAM_REF:
            var decl_match = (
                decl_id.is_valid() and node.decl_id == decl_id.raw
            ) or (not decl_id.is_valid() and node.sym_id == sym_id.raw)
            if decl_match and node.sym_id == sym_id.raw:
                return self.debruijn(target_depth, index)
            return id
        if (node.flags & PARAM_FLAG_HAS_PARAM_REF) == UInt16(0):
            return id
        var old_args = self.get_args(id)
        var new_args = List[ParamExprId](capacity=len(old_args))
        var changed = False
        for i in range(len(old_args)):
            var mapped = self.abstract_param_ref(
                old_args[i], decl_id, sym_id, target_depth, index
            )
            if mapped != old_args[i]:
                changed = True
            new_args.append(mapped)
        if not changed:
            return id
        return self._rebuild_with_args(node, new_args)

    def remap_debruijn_to_named(
        mut self,
        id: ParamExprId,
        target_depth: UInt32,
        names: Span[SymId, _],
        decls: Span[DeclId, _],
    ) -> ParamExprId:
        """Reverse of `abstract_param_ref` (matches `ParamRefRemapper`).

        # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
        """
        var node = self.nodes[Int(id.raw)]
        if not node.has_debruijn():
            return id
        if node.op == ParamOpKind.DEBRUIJN:
            if node.debruijn_depth() == target_depth:
                var idx = Int(node.debruijn_index())
                if idx < len(names):
                    var d = decls[idx] if idx < len(decls) else DeclId.INVALID
                    return self.param_ref(d, names[idx])
            return id
        var old_args = self.get_args(id)
        var new_args = List[ParamExprId](capacity=len(old_args))
        var changed = False
        for i in range(len(old_args)):
            var mapped = self.remap_debruijn_to_named(
                old_args[i], target_depth, names, decls
            )
            if mapped != old_args[i]:
                changed = True
            new_args.append(mapped)
        if not changed:
            return id
        return self._rebuild_with_args(node, new_args)

    # ===-------------------------------------------------------------------===#
    # Proposition fold (PropositionFold.h)
    # ===-------------------------------------------------------------------===#

    def _compare_clause_pair(
        self, a: ParamExprId, b: ParamExprId
    ) -> Optional[ClauseInsertResult]:
        if a == b:
            return Optional(ClauseInsertResult.REDUNDANT)
        if self._is_negation_of(a, b):
            return Optional(ClauseInsertResult.CONTRADICTION)
        var an = self.nodes[Int(a.raw)]
        var bn = self.nodes[Int(b.raw)]
        if an.arg_count == UInt32(2) and bn.arg_count == UInt32(2):
            var alhs = self.args[Int(an.arg_start)]
            var arhs = self.args[Int(an.arg_start) + 1]
            var blhs = self.args[Int(bn.arg_start)]
            var brhs = self.args[Int(bn.arg_start) + 1]
            if (
                alhs == blhs
                and self.nodes[Int(arhs.raw)].op == ParamOpKind.INT_CONST
                and self.nodes[Int(brhs.raw)].op == ParamOpKind.INT_CONST
            ):
                return _int_interval_relation(
                    an.op,
                    self.nodes[Int(arhs.raw)].as_int(),
                    bn.op,
                    self.nodes[Int(brhs.raw)].as_int(),
                )
        return None

    def insert_clause(
        mut self, mut clauses: List[ParamExprId], prop: ParamExprId
    ) -> ClauseInsertResult:
        """Insert a canonical proposition into a folded conjunction.

        # upstream: Mojo/include/Mojo/KGENDialect/PropositionFold.h
        """
        if prop == self.true_id:
            return ClauseInsertResult.REDUNDANT
        if prop == self.false_id:
            return ClauseInsertResult.CONTRADICTION
        var pn = self.nodes[Int(prop.raw)]
        if pn.op == ParamOpKind.LOG_AND:
            var added = False
            var children = self.get_args(prop)
            for i in range(len(children)):
                var res = self.insert_clause(clauses, children[i])
                if res == ClauseInsertResult.CONTRADICTION:
                    return ClauseInsertResult.CONTRADICTION
                if res == ClauseInsertResult.ADDED:
                    added = True
            return (
                ClauseInsertResult.ADDED
                if added
                else ClauseInsertResult.REDUNDANT
            )
        for i in range(len(clauses)):
            if case .some(rel) = self._compare_clause_pair(clauses[i], prop):
                return rel
        clauses.append(prop)
        return ClauseInsertResult.ADDED

    def test_clause(
        mut self, assumption: ParamExprId, goal: ParamExprId
    ) -> ClauseInsertResult:
        """Test inserting `goal` into `assumption` without building the conjunction.

        A `False` assumption entails every goal and returns `REDUNDANT`.

        # upstream: Mojo/include/Mojo/KGENDialect/PropositionFold.h
        """
        if assumption == self.false_id:
            return ClauseInsertResult.REDUNDANT
        var clauses = List[ParamExprId]()
        var init = self.insert_clause(clauses, assumption)
        if init == ClauseInsertResult.CONTRADICTION:
            return ClauseInsertResult.REDUNDANT
        return self.insert_clause(clauses, goal)
