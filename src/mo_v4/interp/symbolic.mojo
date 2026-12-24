"""First-class symbolic `ParamExpr` partial evaluation for `mo_v4.interp`.

Bridges `mo_v4.core_ir.ParamExprStore` (canonical sum-of-products (SOP)
normalization, constant folding, De Bruijn indexing) and `ComptimeValue`.
Concrete expressions fold to concrete `ComptimeValue`s; undecided symbolic
expressions return `Indeterminate(SYMBOLIC_PARAM)` (or preserve a canonical
`ParamExprId` through the `*_expr` helpers for multi-step partial folding).

# upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
# upstream: Mojo/lib/Interpreter/ParametricInterpreterState.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import List
from std.memory.unsafe import bitcast

from mo_v4.base import DeclId, INVALID_RAW_ID, IndeterminateReason, SymId
from mo_v4.core_ir import (
    ParamExprId,
    ParamExprNode,
    ParamExprStore,
    ParamOpKind,
    PARAM_FLAG_UNSIGNED,
)
from mo_v4.interp.value import (
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
)


def _float64_from_bits(bits: UInt64) -> Float64:
    return bitcast[DType.float64](bits)


def _bits_from_float64(v: Float64) -> UInt64:
    return bitcast[DType.uint64](v)


def _value_to_param_expr(
    val: ComptimeValue,
    mut expr_store: ParamExprStore,
    val_store: ComptimeValueStore,
) -> Optional[ParamExprId]:
    """Lift a `ComptimeValue` into `ParamExprStore` when representable."""
    var k = val.kind
    if k == ComptimeValueKind.UNIT:
        return Optional(expr_store.unit_const())
    if k == ComptimeValueKind.BOOL:
        return Optional(expr_store.bool_const(val.as_bool()))
    if k == ComptimeValueKind.INT:
        return Optional(
            expr_store.int_const(val.as_int(), UInt32(val.bitwidth), False)
        )
    if k == ComptimeValueKind.UINT:
        return Optional(
            expr_store.int_const(
                Int64(val.as_uint()), UInt32(val.bitwidth), True
            )
        )
    if k == ComptimeValueKind.FLOAT:
        return Optional(
            expr_store.float_const_bits(
                _bits_from_float64(val.as_float()), UInt32(val.bitwidth)
            )
        )
    if k == ComptimeValueKind.DTYPE:
        return Optional(
            expr_store.dtype_const(val.as_dtype_code(), SymId.INVALID)
        )
    if k == ComptimeValueKind.STRING:
        return Optional(expr_store.string_const(SymId(val.aux)))
    if k == ComptimeValueKind.TUPLE:
        var elems = val_store.get_tuple(val)
        var ids = List[ParamExprId](capacity=len(elems))
        for i in range(len(elems)):
            if case .some(eid) = _value_to_param_expr(
                elems[i], expr_store, val_store
            ):
                ids.append(eid)
            else:
                return None
        return Optional(expr_store.tuple_expr(ids))
    if k == ComptimeValueKind.ARRAY:
        var elems = val_store.get_array(val)
        var ids = List[ParamExprId](capacity=len(elems))
        for i in range(len(elems)):
            if case .some(eid) = _value_to_param_expr(
                elems[i], expr_store, val_store
            ):
                ids.append(eid)
            else:
                return None
        return Optional(expr_store.list_expr(ids))
    if k == ComptimeValueKind.SYMBOLIC:
        var eid = val.as_param_expr()
        if eid.is_valid() and Int(eid.raw) < len(expr_store):
            return Optional(eid)
        return None
    return None


def param_expr_to_value(
    expr_store: ParamExprStore,
    expr_id: ParamExprId,
    mut val_store: ComptimeValueStore,
) -> ComptimeValue:
    """Convert a concrete `ParamExprNode` to `ComptimeValue`.

    Returns `ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)`
    for any non-concrete or invalid expression.
    """
    if not expr_id.is_valid() or Int(expr_id.raw) >= len(expr_store):
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    var node = expr_store.get(expr_id)
    var op = node.op

    if op == ParamOpKind.UNIT_CONST:
        return ComptimeValue.unit()
    if op == ParamOpKind.BOOL_CONST:
        return ComptimeValue.bool_val(node.as_bool())
    if op == ParamOpKind.INT_CONST:
        var bw = UInt16(node.aux) if node.aux != UInt32(0) else UInt16(64)
        if (node.flags & PARAM_FLAG_UNSIGNED) != UInt16(0):
            return ComptimeValue.uint_val(node.payload, bw)
        return ComptimeValue.int_val(node.as_int(), bw)
    if op == ParamOpKind.FLOAT_CONST:
        var bw = UInt16(node.aux) if node.aux != UInt32(0) else UInt16(64)
        return ComptimeValue.float_val(_float64_from_bits(node.payload), bw)
    if op == ParamOpKind.DTYPE_CONST:
        return ComptimeValue.dtype_val(node.payload, node.sym_id)
    if op == ParamOpKind.STRING_CONST:
        return val_store.intern_string(String("sym#", node.sym_id))
    if op == ParamOpKind.TUPLE:
        var arg_ids = expr_store.get_args(expr_id)
        var elems = List[ComptimeValue](capacity=len(arg_ids))
        for i in range(len(arg_ids)):
            var ev = param_expr_to_value(expr_store, arg_ids[i], val_store)
            if ev.is_indeterminate() or ev.is_symbolic():
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            elems.append(ev)
        return val_store.intern_tuple(elems)
    if op == ParamOpKind.LIST:
        var arg_ids = expr_store.get_args(expr_id)
        var elems = List[ComptimeValue](capacity=len(arg_ids))
        for i in range(len(arg_ids)):
            var ev = param_expr_to_value(expr_store, arg_ids[i], val_store)
            if ev.is_indeterminate() or ev.is_symbolic():
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            elems.append(ev)
        return val_store.intern_array(elems)

    return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)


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
    var max_abs: Int64 = 0x7FFF_FFFF_FFFF_FFFF
    while e > 0:
        if (e & 1) != 0:
            if b != 0 and acc != 0:
                if b == Int64.min or acc == Int64.min:
                    if not (b == 1 or acc == 1):
                        return None
                else:
                    var ab = -b if b < 0 else b
                    var aa = -acc if acc < 0 else acc
                    if aa > max_abs // ab:
                        return None
            acc *= b
        e >>= 1
        if e > 0:
            if b == Int64.min:
                return None
            var ab = -b if b < 0 else b
            if ab > 0 and ab > max_abs // ab:
                return None
            b *= b
    return Optional(acc)


def _eval_unary_value(op: ParamOpKind, v: ComptimeValue) -> ComptimeValue:
    if v.is_indeterminate() or v.is_symbolic():
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    if op == ParamOpKind.POS:
        return v
    if op == ParamOpKind.NEG:
        if v.kind == ComptimeValueKind.INT:
            return ComptimeValue.int_val(-v.as_int(), v.bitwidth)
        if v.kind == ComptimeValueKind.FLOAT:
            return ComptimeValue.float_val(-v.as_float(), v.bitwidth)
    if op == ParamOpKind.NOT:
        if v.kind == ComptimeValueKind.BOOL:
            return ComptimeValue.bool_val(not v.as_bool())
    if op == ParamOpKind.BIT_NOT:
        if v.kind == ComptimeValueKind.INT:
            return ComptimeValue.int_val(~v.as_int(), v.bitwidth)
        if v.kind == ComptimeValueKind.UINT:
            return ComptimeValue.uint_val(~v.as_uint(), v.bitwidth)
    return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)


def _eval_binary_concrete(
    op: ParamOpKind, lhs: ComptimeValue, rhs: ComptimeValue
) -> ComptimeValue:
    # Short-circuit absorbing boolean identities even when the other side is symbolic.
    if op == ParamOpKind.LOG_AND:
        if lhs.kind == ComptimeValueKind.BOOL and not lhs.as_bool():
            return ComptimeValue.bool_val(False)
        if rhs.kind == ComptimeValueKind.BOOL and not rhs.as_bool():
            return ComptimeValue.bool_val(False)
        if (
            lhs.kind == ComptimeValueKind.BOOL
            and rhs.kind == ComptimeValueKind.BOOL
        ):
            return ComptimeValue.bool_val(lhs.as_bool() and rhs.as_bool())
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    if op == ParamOpKind.LOG_OR:
        if lhs.kind == ComptimeValueKind.BOOL and lhs.as_bool():
            return ComptimeValue.bool_val(True)
        if rhs.kind == ComptimeValueKind.BOOL and rhs.as_bool():
            return ComptimeValue.bool_val(True)
        if (
            lhs.kind == ComptimeValueKind.BOOL
            and rhs.kind == ComptimeValueKind.BOOL
        ):
            return ComptimeValue.bool_val(lhs.as_bool() or rhs.as_bool())
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    if (
        lhs.is_indeterminate()
        or rhs.is_indeterminate()
        or lhs.is_symbolic()
        or rhs.is_symbolic()
    ):
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    if (
        lhs.kind == ComptimeValueKind.INT
        and rhs.kind == ComptimeValueKind.INT
    ):
        var a = lhs.as_int()
        var b = rhs.as_int()
        var bw = lhs.bitwidth
        if op == ParamOpKind.ADD:
            return ComptimeValue.int_val(a + b, bw)
        if op == ParamOpKind.SUB:
            return ComptimeValue.int_val(a - b, bw)
        if op == ParamOpKind.MUL:
            return ComptimeValue.int_val(a * b, bw)
        if op == ParamOpKind.DIV:
            if b == 0 or (a == Int64.min and b == -1):
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            return ComptimeValue.int_val(a // b, bw)
        if op == ParamOpKind.FLOOR_DIV:
            if b == 0 or (a == Int64.min and b == -1):
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            return ComptimeValue.int_val(_floor_div_i64(a, b), bw)
        if op == ParamOpKind.MOD:
            if b == 0 or (a == Int64.min and b == -1):
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            return ComptimeValue.int_val(_floor_mod_i64(a, b), bw)
        if op == ParamOpKind.POW:
            if case .some(p) = _pow_i64_checked(a, b):
                return ComptimeValue.int_val(p, bw)
            return ComptimeValue.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if op == ParamOpKind.BIT_AND:
            return ComptimeValue.int_val(a & b, bw)
        if op == ParamOpKind.BIT_OR:
            return ComptimeValue.int_val(a | b, bw)
        if op == ParamOpKind.BIT_XOR:
            return ComptimeValue.int_val(a ^ b, bw)
        if op == ParamOpKind.SHL:
            if b < 0 or b >= 64:
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            return ComptimeValue.int_val(a << b, bw)
        if op == ParamOpKind.SHR:
            if b < 0 or b >= 64:
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            return ComptimeValue.int_val(a >> b, bw)
        if op == ParamOpKind.EQ:
            return ComptimeValue.bool_val(a == b)
        if op == ParamOpKind.NE:
            return ComptimeValue.bool_val(a != b)
        if op == ParamOpKind.LT:
            return ComptimeValue.bool_val(a < b)
        if op == ParamOpKind.LE:
            return ComptimeValue.bool_val(a <= b)
        if op == ParamOpKind.GT:
            return ComptimeValue.bool_val(a > b)
        if op == ParamOpKind.GE:
            return ComptimeValue.bool_val(a >= b)

    if (
        lhs.kind == ComptimeValueKind.BOOL
        and rhs.kind == ComptimeValueKind.BOOL
    ):
        if op == ParamOpKind.EQ:
            return ComptimeValue.bool_val(lhs.as_bool() == rhs.as_bool())
        if op == ParamOpKind.NE:
            return ComptimeValue.bool_val(lhs.as_bool() != rhs.as_bool())

    if (
        lhs.kind == ComptimeValueKind.DTYPE
        and rhs.kind == ComptimeValueKind.DTYPE
    ):
        if op == ParamOpKind.EQ:
            return ComptimeValue.bool_val(
                lhs.as_dtype_code() == rhs.as_dtype_code()
            )
        if op == ParamOpKind.NE:
            return ComptimeValue.bool_val(
                lhs.as_dtype_code() != rhs.as_dtype_code()
            )

    return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)


def eval_param_expr(
    expr_store: ParamExprStore,
    expr_id: ParamExprId,
    env: Span[ComptimeValue, _],
    mut val_store: ComptimeValueStore,
) -> ComptimeValue:
    """Evaluate `expr_id` against De Bruijn `env` without mutating `expr_store`.

    Handles literal nodes, `DEBRUIJN(depth=0, index)` substitution via `env`,
    aggregates, unary/binary/comparison/select ops, and short-circuit boolean
    identities. Undecided symbolic expressions (unbound `PARAM_REF`,
    out-of-range `DEBRUIJN`, `APPLY`, `UNKNOWN_SYMBOLIC`, or symbolic ops that
    do not simplify to a concrete value) return
    `ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)`.
    """
    if not expr_id.is_valid() or Int(expr_id.raw) >= len(expr_store):
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    var node = expr_store.get(expr_id)
    var op = node.op

    if (
        op == ParamOpKind.UNIT_CONST
        or op == ParamOpKind.BOOL_CONST
        or op == ParamOpKind.INT_CONST
        or op == ParamOpKind.FLOAT_CONST
        or op == ParamOpKind.DTYPE_CONST
        or op == ParamOpKind.STRING_CONST
    ):
        return param_expr_to_value(expr_store, expr_id, val_store)

    if op == ParamOpKind.DEBRUIJN:
        if node.debruijn_depth() == UInt32(0):
            var idx = Int(node.debruijn_index())
            if idx >= 0 and idx < len(env):
                var bound = env[idx]
                if bound.is_concrete():
                    return bound
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    if (
        op == ParamOpKind.PARAM_REF
        or op == ParamOpKind.UNKNOWN_SYMBOLIC
        or op == ParamOpKind.APPLY
    ):
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    var arg_ids = expr_store.get_args(expr_id)

    if op == ParamOpKind.TUPLE:
        var elems = List[ComptimeValue](capacity=len(arg_ids))
        for i in range(len(arg_ids)):
            var ev = eval_param_expr(expr_store, arg_ids[i], env, val_store)
            if not ev.is_concrete():
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            elems.append(ev)
        return val_store.intern_tuple(elems)

    if op == ParamOpKind.LIST:
        var elems = List[ComptimeValue](capacity=len(arg_ids))
        for i in range(len(arg_ids)):
            var ev = eval_param_expr(expr_store, arg_ids[i], env, val_store)
            if not ev.is_concrete():
                return ComptimeValue.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            elems.append(ev)
        return val_store.intern_array(elems)

    if (
        op == ParamOpKind.NEG
        or op == ParamOpKind.NOT
        or op == ParamOpKind.BIT_NOT
        or op == ParamOpKind.POS
    ):
        if len(arg_ids) != 1:
            return ComptimeValue.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        var operand = eval_param_expr(expr_store, arg_ids[0], env, val_store)
        return _eval_unary_value(op, operand)

    if op == ParamOpKind.SELECT:
        if len(arg_ids) != 3:
            return ComptimeValue.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        var cond = eval_param_expr(expr_store, arg_ids[0], env, val_store)
        if cond.kind == ComptimeValueKind.BOOL:
            var branch = arg_ids[1] if cond.as_bool() else arg_ids[2]
            return eval_param_expr(expr_store, branch, env, val_store)
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    # N-ary associative ops (ADD, MUL, LOG_AND, LOG_OR) and binary ops.
    if len(arg_ids) == 0:
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    # Reflexive comparison on identical expression DAG nodes (pure only).
    if (
        len(arg_ids) == 2
        and arg_ids[0] == arg_ids[1]
        and not expr_store.get(arg_ids[0]).has_unknown()
    ):
        if (
            op == ParamOpKind.EQ
            or op == ParamOpKind.LE
            or op == ParamOpKind.GE
        ):
            return ComptimeValue.bool_val(True)
        if (
            op == ParamOpKind.NE
            or op == ParamOpKind.LT
            or op == ParamOpKind.GT
        ):
            return ComptimeValue.bool_val(False)

    var acc = eval_param_expr(expr_store, arg_ids[0], env, val_store)
    for i in range(1, len(arg_ids)):
        var rhs = eval_param_expr(expr_store, arg_ids[i], env, val_store)
        acc = _eval_binary_concrete(op, acc, rhs)
    return acc


def partial_eval_param_expr(
    mut expr_store: ParamExprStore,
    expr_id: ParamExprId,
    bindings: Span[ParamExprId, _],
    target_depth: UInt32 = UInt32(0),
) -> ParamExprId:
    """Partially evaluate `expr_id` via De Bruijn substitution and SOP folding.

    # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
    """
    if not expr_id.is_valid() or Int(expr_id.raw) >= len(expr_store):
        return ParamExprId.INVALID
    var substituted = expr_store.substitute_debruijn(
        expr_id, target_depth, bindings
    )
    var node = expr_store.get(substituted)
    # Re-run canonical constructor for non-leaf expressions so SOP / folding fires.
    var op = node.op
    var args = expr_store.get_args(substituted)
    if (
        op == ParamOpKind.NEG
        or op == ParamOpKind.NOT
        or op == ParamOpKind.BIT_NOT
        or op == ParamOpKind.POS
    ):
        if len(args) == 1:
            return expr_store.unary(op, args[0])
    if op == ParamOpKind.SELECT and len(args) == 3:
        return expr_store.select(args[0], args[1], args[2])
    if len(args) >= 2 and (
        op == ParamOpKind.ADD
        or op == ParamOpKind.MUL
        or op == ParamOpKind.LOG_AND
        or op == ParamOpKind.LOG_OR
    ):
        var acc = args[0]
        for i in range(1, len(args)):
            acc = expr_store.binary(op, acc, args[i])
        return acc
    if len(args) == 2 and (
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
        return expr_store.binary(op, args[0], args[1])
    return substituted


def fold_binary_symbolic_expr(
    op: ParamOpKind,
    lhs: ComptimeValue,
    rhs: ComptimeValue,
    mut expr_store: ParamExprStore,
    val_store: ComptimeValueStore,
) -> ParamExprId:
    """Fold a binary op into a canonical SOP `ParamExprId` (returns INVALID if non-liftable)."""
    var l_opt = _value_to_param_expr(lhs, expr_store, val_store)
    var r_opt = _value_to_param_expr(rhs, expr_store, val_store)
    if case .some(l_id) = l_opt:
        if case .some(r_id) = r_opt:
            return expr_store.binary(op, l_id, r_id)
    return ParamExprId.INVALID


def fold_binary_symbolic(
    op: ParamOpKind,
    lhs: ComptimeValue,
    rhs: ComptimeValue,
    mut expr_store: ParamExprStore,
    mut val_store: ComptimeValueStore,
) -> ComptimeValue:
    """Fold a binary operation via `ParamExprStore` SOP canonicalization.

    Algebraic identities that eliminate symbols (e.g. `x - x -> 0`,
    `x == x -> True`, `x and False -> False`, `x or True -> True`) return a
    concrete `ComptimeValue`. Any expression that remains symbolic or undecided
    returns `ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)`.

    # upstream: Mojo/include/Mojo/KGENDialect/KGENParameters.h
    # upstream: Mojo/include/Mojo/KGENDialect/PropositionFold.h
    """
    # Short-circuit boolean absorption even when the symbolic operand is INDETERMINATE.
    if op == ParamOpKind.LOG_AND:
        if (lhs.kind == ComptimeValueKind.BOOL and not lhs.as_bool()) or (
            rhs.kind == ComptimeValueKind.BOOL and not rhs.as_bool()
        ):
            return ComptimeValue.bool_val(False)
    if op == ParamOpKind.LOG_OR:
        if (lhs.kind == ComptimeValueKind.BOOL and lhs.as_bool()) or (
            rhs.kind == ComptimeValueKind.BOOL and rhs.as_bool()
        ):
            return ComptimeValue.bool_val(True)

    var folded = fold_binary_symbolic_expr(op, lhs, rhs, expr_store, val_store)
    if not folded.is_valid():
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    if expr_store.get(folded).is_concrete():
        return param_expr_to_value(expr_store, folded, val_store)
    return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
