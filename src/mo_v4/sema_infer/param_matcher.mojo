"""Parameter & type matching, binding, substitution, and specialization for `mo_v4.sema_infer`.

Mirrors upstream `ParamMatcher`, `InferenceState::setInferredValue`, and
`SpecializeInf` while preserving `ALIAS_REF` identities (e.g. `Int` never
collapses to `SIMD[DType.int64, 1]`). Speculation is pure over immutable
`InferenceState` values — losers are simply dropped with zero undo logs.

# upstream: Mojo/lib/MojoParser/ParamMatcher.h
# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp
# upstream: Mojo/lib/MojoParser/InferenceState.cpp
# upstream: Mojo/lib/MojoParser/SpecializeInf.cpp
"""

from std.collections import List, Optional

from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    DiagId,
    Diagnostic,
    FNV1A_64_OFFSET_BASIS,
    INVALID_RAW_ID,
    IndeterminateReason,
    SymId,
    StringInterner,
    TextSpan,
    TypeId,
    fnv1a_64_u32,
)
from mo_v4.core_ir import (
    CoreTypeKind,
    CoreTypeRecord,
    CoreTypeStore,
    PARAM_FLAG_HAS_DEBRUIJN,
    PARAM_FLAG_HAS_PARAM_REF,
    PARAM_FLAG_HAS_UNKNOWN,
    ParamExprId,
    ParamExprNode,
    ParamExprStore,
    ParamOpKind,
    TYPE_FLAG_ASYNC,
    TYPE_FLAG_MUT,
    TYPE_FLAG_RAISES,
)
from mo_v4.sema_infer.state import (
    DEFAULT_INFERENCE_FUEL,
    E_PARAM_CYCLE,
    E_PARAM_FN_MISMATCH,
    E_PARAM_TYPE_CONFLICT,
    E_PARAM_UNBOUND_INFERRABLE,
    E_PARAM_VALUE_CONFLICT,
    FuelCounter,
    InferenceState,
    MatchFailureKind,
    MatchOutcome,
    ParamBinding,
    ParamBindingKind,
    TrialResult,
)


# ===-----------------------------------------------------------------------===#
# Substitution result types
# ===-----------------------------------------------------------------------===#


struct TypeSubstResult(Copyable, Movable):
    """Result of substituting bound parameters into a `TypeId`."""

    var type_id: TypeId
    var state: InferenceState
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var diag_id: DiagId
    var diags: List[Diagnostic]

    def __init__(
        out self,
        type_id: TypeId,
        var state: InferenceState,
        status: AnalysisStatus = AnalysisStatus.KNOWN,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        diag_id: DiagId = DiagId.INVALID,
        var diags: List[Diagnostic] = List[Diagnostic](),
    ):
        self.type_id = type_id
        self.state = state^
        self.status = status
        self.reason = reason
        self.diag_id = diag_id
        self.diags = diags^

    @always_inline
    def is_known(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE


struct ExprSubstResult(Copyable, Movable):
    """Result of substituting bound parameters into a `ParamExprId`."""

    var expr_id: ParamExprId
    var state: InferenceState
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var diag_id: DiagId
    var diags: List[Diagnostic]

    def __init__(
        out self,
        expr_id: ParamExprId,
        var state: InferenceState,
        status: AnalysisStatus = AnalysisStatus.KNOWN,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        diag_id: DiagId = DiagId.INVALID,
        var diags: List[Diagnostic] = List[Diagnostic](),
    ):
        self.expr_id = expr_id
        self.state = state^
        self.status = status
        self.reason = reason
        self.diag_id = diag_id
        self.diags = diags^

    @always_inline
    def is_known(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE


# ===-----------------------------------------------------------------------===#
# Key encoding for immutable cycle detection
# ===-----------------------------------------------------------------------===#


@always_inline
def _active_key(tag: UInt32, depth: UInt32, a: UInt32, b: UInt32) -> UInt64:
    var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, tag)
    h = fnv1a_64_u32(h, depth)
    h = fnv1a_64_u32(h, a)
    return fnv1a_64_u32(h, b)


@always_inline
def _type_param_depth(rec: CoreTypeRecord) -> UInt32:
    return rec.reserved >> UInt32(16)


@always_inline
def _type_param_index(rec: CoreTypeRecord) -> UInt32:
    return rec.reserved & UInt32(0xFFFF)


def _is_valid_type(types: CoreTypeStore, ty: TypeId) -> Bool:
    return ty.is_valid() and Int(ty.raw) < len(types)


def _is_valid_expr(exprs: ParamExprStore, id: ParamExprId) -> Bool:
    return id.is_valid() and Int(id.raw) < len(exprs)


def _alias_contains_same_decl(
    types: CoreTypeStore, ty: TypeId, decl_raw: UInt32
) -> Bool:
    return (
        _is_valid_type(types, ty)
        and types.records[Int(ty.raw)].kind == CoreTypeKind.ALIAS_REF
        and types.records[Int(ty.raw)].decl_id == decl_raw
    )


def _make_cycle_trial(
    state: InferenceState,
    start_diags: Int,
    message: String,
    span: TextSpan,
) -> TrialResult:
    var ind = state.with_indeterminate(IndeterminateReason.CYCLE)
    var err_res = ind.with_error(E_PARAM_CYCLE, message, span)
    var next_state = err_res[0].copy()
    var diag_id = err_res[1]
    var new_diags = next_state.collect_diags_since(start_diags)
    return TrialResult(
        next_state^,
        new_diags^,
        MatchOutcome.indeterminate(
            IndeterminateReason.CYCLE,
            diag_id=diag_id,
            message=message,
            failure_kind=MatchFailureKind.CYCLE,
        ),
    )


def _make_fuel_trial(
    state: InferenceState,
    start_diags: Int,
    diag_id: DiagId,
    context: StaticString,
) -> TrialResult:
    var new_diags = state.collect_diags_since(start_diags)
    return TrialResult(
        state.copy(),
        new_diags^,
        MatchOutcome.indeterminate(
            IndeterminateReason.FUEL_EXHAUSTED,
            diag_id=diag_id,
            message=String(t"inference fuel exhausted during {context}"),
            failure_kind=MatchFailureKind.FUEL_EXHAUSTED,
        ),
    )


def _make_mismatch_trial(
    state: InferenceState,
    start_diags: Int,
    code: StaticString,
    failure_kind: MatchFailureKind,
    message: String,
    span: TextSpan,
    param_idx: UInt32 = UInt32(0),
) -> TrialResult:
    var err_res = state.with_error(code, message, span)
    var next_state = err_res[0].copy()
    var diag_id = err_res[1]
    var new_diags = next_state.collect_diags_since(start_diags)
    return TrialResult(
        next_state^,
        new_diags^,
        MatchOutcome.mismatch(
            diag_id=diag_id,
            failure_kind=failure_kind,
            message=message,
            param_idx=param_idx,
        ),
    )


# ===-----------------------------------------------------------------------===#
# Lookup and literal materialization
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/InferenceState.h:InferenceState
def lookup_param(state: InferenceState, name: SymId) -> Optional[ParamBinding]:
    """Look up a parameter binding by interned symbol name."""
    return state.get_binding(name)


# upstream: Mojo/lib/MojoParser/ParamInf.h:ParamInf::getInferredValue
def lookup_param_by_index(
    state: InferenceState, param_idx: UInt32
) -> Optional[ParamBinding]:
    """Look up a parameter binding by positional parameter index."""
    return state.get_binding_by_index(param_idx)


def _lookup_binding_for_type_param(
    state: InferenceState, rec: CoreTypeRecord
) -> Optional[ParamBinding]:
    var idx = _type_param_index(rec)
    if case .some(b) = state.get_binding_by_index(idx):
        if rec.name_sym == INVALID_RAW_ID or not b.name.is_valid() or b.name.raw == rec.name_sym:
            return Optional(b.copy())
    if rec.name_sym != INVALID_RAW_ID:
        return state.get_binding(SymId(rec.name_sym))
    return None


def _lookup_binding_for_expr_param(
    state: InferenceState, node: ParamExprNode
) -> Optional[ParamBinding]:
    if node.op == ParamOpKind.DEBRUIJN:
        return state.get_binding_by_index(node.debruijn_index())
    if node.op == ParamOpKind.PARAM_REF and node.sym_id != INVALID_RAW_ID:
        return state.get_binding(SymId(node.sym_id))
    return None


# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:ParamMatcher::preAlignParam
def pre_align_param_type(types: CoreTypeStore, ty: TypeId) -> TypeId:
    """Return `ty` unchanged for `ALIAS_REF` so alias names are never stripped."""
    if not _is_valid_type(types, ty):
        return ty
    return ty


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:InferenceState::setInferredValue
def materialize_literal_type(
    mut types: CoreTypeStore,
    ty: TypeId,
    int_alias_type: TypeId = TypeId.INVALID,
    float_alias_type: TypeId = TypeId.INVALID,
) -> Tuple[TypeId, Bool]:
    """Materialize nonmaterializable literal types (`IntLiteral` -> `Int`).

    Preserves `int_alias_type` / `float_alias_type` when provided so alias
    names such as `Int` are retained instead of expanding to `SIMD`.
    """
    if not _is_valid_type(types, ty):
        return (ty, False)
    var kind = types.records[Int(ty.raw)].kind
    if kind == CoreTypeKind.INT_LITERAL:
        if int_alias_type.is_valid():
            return (int_alias_type, True)
        return (types.int_type(UInt32(64)), True)
    if kind == CoreTypeKind.FLOAT_LITERAL:
        if float_alias_type.is_valid():
            return (float_alias_type, True)
        return (types.float_type(UInt32(64)), True)
    return (ty, False)


# ===-----------------------------------------------------------------------===#
# Parameter reference discovery & concreteness checks
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/InferenceState.h:InferenceState::findOneReference
def find_param_ref_in_expr(
    exprs: ParamExprStore,
    expr_id: ParamExprId,
    target_depth: UInt32 = UInt32(0),
) -> Optional[UInt32]:
    """Find the first De Bruijn parameter index referenced at `target_depth`."""
    if not _is_valid_expr(exprs, expr_id):
        return None
    var fuel = DEFAULT_INFERENCE_FUEL
    var stack = List[ParamExprId]()
    stack.append(expr_id)
    while len(stack) > 0 and fuel > UInt32(0):
        fuel -= UInt32(1)
        var cur = stack.pop()
        var node = exprs.nodes[Int(cur.raw)]
        if node.op == ParamOpKind.DEBRUIJN:
            if node.debruijn_depth() == target_depth:
                return Optional(node.debruijn_index())
            continue
        if node.op == ParamOpKind.PARAM_REF:
            if node.aux != INVALID_RAW_ID:
                return Optional(node.aux)
            return Optional(UInt32(0))
        if (
            node.flags
            & (PARAM_FLAG_HAS_DEBRUIJN | PARAM_FLAG_HAS_PARAM_REF)
        ) == UInt16(0):
            continue
        var start = Int(node.arg_start)
        for i in range(Int(node.arg_count)):
            stack.append(exprs.args[start + i])
    return None


# upstream: Mojo/lib/MojoParser/InferenceState.h:InferenceState::findOneReference
def find_param_ref_in_type(
    types: CoreTypeStore,
    exprs: ParamExprStore,
    ty: TypeId,
    target_depth: UInt32 = UInt32(0),
) -> Optional[UInt32]:
    """Find the first parameter index referenced in `ty` at `target_depth`."""
    if not _is_valid_type(types, ty):
        return None
    var fuel = DEFAULT_INFERENCE_FUEL
    var stack_ty = List[TypeId]()
    var stack_depth = List[UInt32]()
    stack_ty.append(ty)
    stack_depth.append(target_depth)
    while len(stack_ty) > 0 and fuel > UInt32(0):
        fuel -= UInt32(1)
        var cur = stack_ty.pop()
        var depth = stack_depth.pop()
        if not _is_valid_type(types, cur):
            continue
        var rec = types.records[Int(cur.raw)]
        if rec.kind == CoreTypeKind.TYPE_PARAM:
            if _type_param_depth(rec) == depth:
                return Optional(_type_param_index(rec))
            continue
        var next_depth = depth + UInt32(1) if rec.kind == CoreTypeKind.FN else depth
        if rec.param_expr != INVALID_RAW_ID:
            if case .some(idx) = find_param_ref_in_expr(
                exprs, ParamExprId(rec.param_expr), next_depth
            ):
                return Optional(idx)
        var pstart = Int(rec.param_start)
        for i in range(Int(rec.param_count)):
            if case .some(idx) = find_param_ref_in_expr(
                exprs, types.param_args[pstart + i], next_depth
            ):
                return Optional(idx)
        if rec.primary_type != INVALID_RAW_ID:
            stack_ty.append(TypeId(rec.primary_type))
            stack_depth.append(next_depth)
        var cstart = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            stack_ty.append(types.children[cstart + i])
            stack_depth.append(next_depth)
    return None


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:ConcretenessChecker
def has_unbound_param_refs_expr(
    state: InferenceState,
    exprs: ParamExprStore,
    expr_id: ParamExprId,
    target_depth: UInt32 = UInt32(0),
) -> Bool:
    """Return True iff `expr_id` references any parameter not yet bound in `state`."""
    if not _is_valid_expr(exprs, expr_id):
        return False
    var fuel = state.fuel.remaining if state.fuel.remaining > UInt32(0) else UInt32(1)
    var stack = List[ParamExprId]()
    stack.append(expr_id)
    while len(stack) > 0 and fuel > UInt32(0):
        fuel -= UInt32(1)
        var cur = stack.pop()
        var node = exprs.nodes[Int(cur.raw)]
        if node.op == ParamOpKind.DEBRUIJN:
            if node.debruijn_depth() == target_depth:
                if case .some(b) = state.get_binding_by_index(node.debruijn_index()):
                    if not b.is_bound:
                        return True
                else:
                    return True
            continue
        if node.op == ParamOpKind.PARAM_REF:
            if case .some(b) = _lookup_binding_for_expr_param(state, node):
                if not b.is_bound:
                    return True
            else:
                return True
            continue
        if (
            node.flags
            & (PARAM_FLAG_HAS_DEBRUIJN | PARAM_FLAG_HAS_PARAM_REF)
        ) == UInt16(0):
            continue
        var start = Int(node.arg_start)
        for i in range(Int(node.arg_count)):
            stack.append(exprs.args[start + i])
    return False


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:ConcretenessChecker
def has_unbound_param_refs_type(
    state: InferenceState,
    types: CoreTypeStore,
    exprs: ParamExprStore,
    ty: TypeId,
    target_depth: UInt32 = UInt32(0),
) -> Bool:
    """Return True iff `ty` references any parameter not yet bound in `state`."""
    if not _is_valid_type(types, ty):
        return False
    var fuel = state.fuel.remaining if state.fuel.remaining > UInt32(0) else UInt32(1)
    var stack_ty = List[TypeId]()
    var stack_depth = List[UInt32]()
    stack_ty.append(ty)
    stack_depth.append(target_depth)
    while len(stack_ty) > 0 and fuel > UInt32(0):
        fuel -= UInt32(1)
        var cur = stack_ty.pop()
        var depth = stack_depth.pop()
        if not _is_valid_type(types, cur):
            continue
        var rec = types.records[Int(cur.raw)]
        if rec.kind == CoreTypeKind.TYPE_PARAM:
            if _type_param_depth(rec) == depth:
                if case .some(b) = _lookup_binding_for_type_param(state, rec):
                    if not b.is_bound:
                        return True
                else:
                    return True
            continue
        var next_depth = depth + UInt32(1) if rec.kind == CoreTypeKind.FN else depth
        if rec.param_expr != INVALID_RAW_ID:
            if has_unbound_param_refs_expr(
                state, exprs, ParamExprId(rec.param_expr), next_depth
            ):
                return True
        var pstart = Int(rec.param_start)
        for i in range(Int(rec.param_count)):
            if has_unbound_param_refs_expr(
                state, exprs, types.param_args[pstart + i], next_depth
            ):
                return True
        if rec.primary_type != INVALID_RAW_ID:
            stack_ty.append(TypeId(rec.primary_type))
            stack_depth.append(next_depth)
        var cstart = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            stack_ty.append(types.children[cstart + i])
            stack_depth.append(next_depth)
    return False


# ===-----------------------------------------------------------------------===#
# Parameter binding
# ===-----------------------------------------------------------------------===#


def _param_display_name(
    name: SymId, param_idx: UInt32, strings: StringInterner
) -> String:
    if name.is_valid():
        var resolved = strings.resolve(name)
        if resolved.byte_length() > 0:
            return resolved
    return String(t"#{param_idx}")


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:InferenceState::setInferredValue
# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:ParamMatcher::matchParams
def bind_param(
    state: InferenceState,
    param_idx: UInt32,
    name: SymId,
    kind: ParamBindingKind,
    value_expr: ParamExprId,
    type_id: TypeId,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    is_defaulted: Bool = False,
    materialize_literals: Bool = False,
    int_alias_type: TypeId = TypeId.INVALID,
    float_alias_type: TypeId = TypeId.INVALID,
    span: TextSpan = TextSpan.unknown(),
) -> TrialResult:
    """Bind parameter `(param_idx, name)` persistently without mutating `state`.

    Preserves `ALIAS_REF` identities (e.g. `Int`) and rejects conflicting
    bindings or overwriting explicitly unbound (`_`) slots.
    """
    var start_diags = state.diag_count()
    var next_state = state.copy()
    var eff_type = type_id

    # Materialize nonmaterializable literal types when inferring from a value.
    if materialize_literals and not is_defaulted and eff_type.is_valid():
        var mat = materialize_literal_type(
            types, eff_type, int_alias_type, float_alias_type
        )
        eff_type = mat[0]
        if mat[1]:
            next_state = next_state.with_implicit_conversion(UInt32(1))

    var existing_opt = next_state.get_binding_by_index(param_idx)
    if not existing_opt and name.is_valid():
        existing_opt = next_state.get_binding(name)

    if case .some(existing) = existing_opt:
        if existing.is_explicitly_unbound:
            var pname = _param_display_name(name, param_idx, strings)
            return _make_mismatch_trial(
                next_state,
                start_diags,
                E_PARAM_UNBOUND_INFERRABLE,
                MatchFailureKind.UNBOUND_BUT_INFERRABLE,
                String(
                    t"parameter '{pname}' overwrites an explicitly unbound parameter '_'"
                ),
                span,
                param_idx,
            )
        if existing.is_indeterminate:
            var reason = (
                existing.indeterminate_reason
                if not existing.indeterminate_reason.is_none()
                else IndeterminateReason.SYMBOLIC_PARAM
            )
            return TrialResult(
                next_state.copy(),
                List[Diagnostic](),
                MatchOutcome.indeterminate(reason),
            )
        if existing.is_bound:
            var type_ok = True
            if existing.type_id.is_valid() and eff_type.is_valid():
                type_ok = types.types_equivalent_expanded(
                    existing.type_id, eff_type
                )
            var expr_ok = True
            if existing.value_expr.is_valid() and value_expr.is_valid():
                expr_ok = existing.value_expr == value_expr
            if type_ok and expr_ok:
                # Preserve ALIAS_REF wrapper when upgrading an unwrapped binding.
                var keep_type = existing.type_id
                var changed = False
                if (
                    eff_type.is_valid()
                    and (
                        not keep_type.is_valid()
                        or (
                            not types.is_alias(keep_type)
                            and types.is_alias(eff_type)
                        )
                    )
                ):
                    keep_type = eff_type
                    changed = True
                var keep_expr = existing.value_expr
                if not keep_expr.is_valid() and value_expr.is_valid():
                    keep_expr = value_expr
                    changed = True
                if changed:
                    var upgraded = existing.copy()
                    upgraded.type_id = keep_type
                    upgraded.value_expr = keep_expr
                    return TrialResult.matched(
                        next_state.with_binding(upgraded)
                    )
                return TrialResult.matched(next_state^)
            var pname = _param_display_name(name, param_idx, strings)
            var prev_s = (
                types.format_type(existing.type_id, strings)
                if existing.type_id.is_valid()
                else String(t"expr#{existing.value_expr.raw}")
            )
            var new_s = (
                types.format_type(eff_type, strings)
                if eff_type.is_valid()
                else String(t"expr#{value_expr.raw}")
            )
            return _make_mismatch_trial(
                next_state,
                start_diags,
                E_PARAM_VALUE_CONFLICT,
                MatchFailureKind.VALUE_CONFLICT,
                String(
                    t"parameter '{pname}' inferred to conflicting values: '{prev_s}' and '{new_s}'"
                ),
                span,
                param_idx,
            )

    var binding = ParamBinding(
        param_idx=param_idx,
        name=name,
        kind=kind,
        value_expr=value_expr,
        type_id=eff_type,
        is_bound=True,
        is_indeterminate=False,
        is_explicitly_unbound=False,
        is_defaulted=is_defaulted,
        indeterminate_reason=IndeterminateReason.NONE,
    )
    return TrialResult.matched(next_state.with_binding(binding))


# ===-----------------------------------------------------------------------===#
# Parameter expression & type substitution (fuel-tracked, alias-preserving)
# ===-----------------------------------------------------------------------===#


def _rebuild_expr_node(
    mut exprs: ParamExprStore,
    node: ParamExprNode,
    new_args: Span[ParamExprId, _],
) -> ParamExprId:
    var op = node.op
    if (
        op == ParamOpKind.NEG
        or op == ParamOpKind.NOT
        or op == ParamOpKind.BIT_NOT
        or op == ParamOpKind.POS
    ):
        if len(new_args) == 1:
            return exprs.unary(op, new_args[0])
    if op == ParamOpKind.SELECT and len(new_args) == 3:
        return exprs.select(new_args[0], new_args[1], new_args[2])
    if op == ParamOpKind.TUPLE:
        return exprs.tuple_expr(new_args)
    if op == ParamOpKind.LIST:
        return exprs.list_expr(new_args)
    if op == ParamOpKind.STRUCT:
        return exprs.struct_expr(DeclId(node.decl_id), new_args)
    if op == ParamOpKind.APPLY:
        return exprs.apply(
            DeclId(node.decl_id), SymId(node.sym_id), new_args
        )
    if op == ParamOpKind.UNKNOWN_SYMBOLIC:
        return exprs.unknown_symbolic(SymId(node.sym_id), new_args)
    if (
        op == ParamOpKind.ADD
        or op == ParamOpKind.MUL
        or op == ParamOpKind.LOG_AND
        or op == ParamOpKind.LOG_OR
    ):
        if len(new_args) == 0:
            return exprs.zero_id
        var acc = new_args[0]
        for i in range(1, len(new_args)):
            acc = exprs.binary(op, acc, new_args[i])
        return acc
    if len(new_args) == 2:
        return exprs.binary(op, new_args[0], new_args[1])
    return exprs.unknown_symbolic(SymId(node.sym_id), new_args)


def _apply_subst_expr_impl(
    state: InferenceState,
    expr_id: ParamExprId,
    mut exprs: ParamExprStore,
    depth: UInt32,
    span: TextSpan,
    start_diags: Int,
) -> ExprSubstResult:
    if not _is_valid_expr(exprs, expr_id):
        return ExprSubstResult(expr_id, state.copy())
    var f_res = state.consume_fuel(UInt32(1), span, "expression substitution")
    if not f_res[1]:
        var ns = f_res[0].copy()
        return ExprSubstResult(
            expr_id,
            ns.copy(),
            AnalysisStatus.INDETERMINATE,
            IndeterminateReason.FUEL_EXHAUSTED,
            f_res[2],
            ns.collect_diags_since(start_diags),
        )
    var cur_state = f_res[0].copy()
    var node = exprs.nodes[Int(expr_id.raw)]

    if node.op == ParamOpKind.DEBRUIJN:
        if node.debruijn_depth() == depth:
            if case .some(b) = cur_state.get_binding_by_index(
                node.debruijn_index()
            ):
                if b.is_bound and b.value_expr.is_valid() and b.value_expr != expr_id:
                    var key = _active_key(UInt32(1), depth, expr_id.raw, UInt32(0))
                    if cur_state.is_key_active(key):
                        var cyc_state = cur_state.with_indeterminate(
                            IndeterminateReason.CYCLE
                        )
                        var err = cyc_state.with_error(
                            E_PARAM_CYCLE,
                            String(
                                t"cycle detected while substituting parameter #{node.debruijn_index()}"
                            ),
                            span,
                        )
                        var es = err[0].copy()
                        return ExprSubstResult(
                            expr_id,
                            es.copy(),
                            AnalysisStatus.INDETERMINATE,
                            IndeterminateReason.CYCLE,
                            err[1],
                            es.collect_diags_since(start_diags),
                        )
                    var sub = _apply_subst_expr_impl(
                        cur_state.with_active_key(key),
                        b.value_expr,
                        exprs,
                        depth,
                        span,
                        start_diags,
                    )
                    var clean_state = sub.state.without_active_key(key)
                    return ExprSubstResult(
                        sub.expr_id,
                        clean_state^,
                        sub.status,
                        sub.reason,
                        sub.diag_id,
                        sub.diags.copy(),
                    )
        return ExprSubstResult(expr_id, cur_state^)

    if node.op == ParamOpKind.PARAM_REF:
        if case .some(b) = _lookup_binding_for_expr_param(cur_state, node):
            if b.is_bound and b.value_expr.is_valid() and b.value_expr != expr_id:
                var key = _active_key(UInt32(2), depth, expr_id.raw, UInt32(0))
                if cur_state.is_key_active(key):
                    var cyc_state = cur_state.with_indeterminate(
                        IndeterminateReason.CYCLE
                    )
                    var err = cyc_state.with_error(
                        E_PARAM_CYCLE,
                        String("cycle detected while substituting named parameter"),
                        span,
                    )
                    var es = err[0].copy()
                    return ExprSubstResult(
                        expr_id,
                        es.copy(),
                        AnalysisStatus.INDETERMINATE,
                        IndeterminateReason.CYCLE,
                        err[1],
                        es.collect_diags_since(start_diags),
                    )
                var sub = _apply_subst_expr_impl(
                    cur_state.with_active_key(key),
                    b.value_expr,
                    exprs,
                    depth,
                    span,
                    start_diags,
                )
                var clean_state = sub.state.without_active_key(key)
                return ExprSubstResult(
                    sub.expr_id,
                    clean_state^,
                    sub.status,
                    sub.reason,
                    sub.diag_id,
                    sub.diags.copy(),
                )
        return ExprSubstResult(expr_id, cur_state^)

    if (
        node.flags & (PARAM_FLAG_HAS_DEBRUIJN | PARAM_FLAG_HAS_PARAM_REF)
    ) == UInt16(0) or node.arg_count == UInt32(0):
        return ExprSubstResult(expr_id, cur_state^)

    var old_args = exprs.get_args(expr_id)
    var new_args = List[ParamExprId](capacity=len(old_args))
    var changed = False
    for i in range(len(old_args)):
        var sub = _apply_subst_expr_impl(
            cur_state, old_args[i], exprs, depth, span, start_diags
        )
        cur_state = sub.state.copy()
        if not sub.is_known():
            return ExprSubstResult(
                expr_id,
                cur_state^,
                sub.status,
                sub.reason,
                sub.diag_id,
                sub.diags.copy(),
            )
        if sub.expr_id != old_args[i]:
            changed = True
        new_args.append(sub.expr_id)
    if not changed:
        return ExprSubstResult(expr_id, cur_state^)
    return ExprSubstResult(_rebuild_expr_node(exprs, node, new_args), cur_state^)


# upstream: Mojo/lib/MojoParser/InferenceState.h:DepthAwareEvaluator::getReboundAttribute
def apply_substitutions_expr(
    state: InferenceState,
    expr_id: ParamExprId,
    mut exprs: ParamExprStore,
    span: TextSpan = TextSpan.unknown(),
) -> ExprSubstResult:
    """Substitute all bound parameters into `expr_id` and re-canonicalize."""
    return _apply_subst_expr_impl(
        state, expr_id, exprs, state.scope_depth, span, state.diag_count()
    )


def _apply_subst_type_impl(
    state: InferenceState,
    ty: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    depth: UInt32,
    span: TextSpan,
    start_diags: Int,
) -> TypeSubstResult:
    if not _is_valid_type(types, ty):
        return TypeSubstResult(ty, state.copy())
    var f_res = state.consume_fuel(UInt32(1), span, "type substitution")
    if not f_res[1]:
        var ns = f_res[0].copy()
        return TypeSubstResult(
            ty,
            ns.copy(),
            AnalysisStatus.INDETERMINATE,
            IndeterminateReason.FUEL_EXHAUSTED,
            f_res[2],
            ns.collect_diags_since(start_diags),
        )
    var cur_state = f_res[0].copy()
    var rec = types.records[Int(ty.raw)]

    if rec.kind == CoreTypeKind.ERROR_TYPE:
        return TypeSubstResult(ty, cur_state^)

    if rec.kind == CoreTypeKind.TYPE_PARAM:
        var pdepth = _type_param_depth(rec)
        if pdepth == depth:
            if case .some(b) = _lookup_binding_for_type_param(cur_state, rec):
                if b.is_indeterminate:
                    var reason = (
                        b.indeterminate_reason
                        if not b.indeterminate_reason.is_none()
                        else IndeterminateReason.SYMBOLIC_PARAM
                    )
                    return TypeSubstResult(
                        ty,
                        cur_state.with_indeterminate(reason),
                        AnalysisStatus.INDETERMINATE,
                        reason,
                    )
                if b.is_bound and b.type_id.is_valid():
                    if b.type_id == ty:
                        return TypeSubstResult(ty, cur_state^)
                    var key = _active_key(UInt32(3), depth, ty.raw, b.type_id.raw)
                    if cur_state.is_key_active(key):
                        var cyc_state = cur_state.with_indeterminate(
                            IndeterminateReason.CYCLE
                        )
                        var err = cyc_state.with_error(
                            E_PARAM_CYCLE,
                            String(
                                t"cycle detected while substituting type parameter #{_type_param_index(rec)}"
                            ),
                            span,
                        )
                        var es = err[0].copy()
                        return TypeSubstResult(
                            ty,
                            es.copy(),
                            AnalysisStatus.INDETERMINATE,
                            IndeterminateReason.CYCLE,
                            err[1],
                            es.collect_diags_since(start_diags),
                        )
                    var sub = _apply_subst_type_impl(
                        cur_state.with_active_key(key),
                        b.type_id,
                        types,
                        exprs,
                        depth,
                        span,
                        start_diags,
                    )
                    var clean_state = sub.state.without_active_key(key)
                    return TypeSubstResult(
                        sub.type_id,
                        clean_state^,
                        sub.status,
                        sub.reason,
                        sub.diag_id,
                        sub.diags.copy(),
                    )
        return TypeSubstResult(ty, cur_state^)

    var next_depth = depth + UInt32(1) if rec.kind == CoreTypeKind.FN else depth
    var changed = False
    var new_primary = rec.primary_type
    var new_param_expr = rec.param_expr
    var new_aux = rec.aux

    # Guard recursive ALIAS_REF cycles while keeping the alias wrapper intact!
    var alias_key: UInt64 = UInt64(0)
    var has_alias_key = False
    if rec.kind == CoreTypeKind.ALIAS_REF:
        alias_key = _active_key(UInt32(4), depth, ty.raw, rec.decl_id)
        if cur_state.is_key_active(alias_key):
            var cyc_state = cur_state.with_indeterminate(
                IndeterminateReason.CYCLE
            )
            var err = cyc_state.with_error(
                E_PARAM_CYCLE,
                String("cycle detected while substituting alias type"),
                span,
            )
            var es = err[0].copy()
            return TypeSubstResult(
                ty,
                es.copy(),
                AnalysisStatus.INDETERMINATE,
                IndeterminateReason.CYCLE,
                err[1],
                es.collect_diags_since(start_diags),
            )
        cur_state = cur_state.with_active_key(alias_key)
        has_alias_key = True

    if rec.primary_type != INVALID_RAW_ID:
        var sub_p = _apply_subst_type_impl(
            cur_state,
            TypeId(rec.primary_type),
            types,
            exprs,
            next_depth,
            span,
            start_diags,
        )
        cur_state = sub_p.state.copy()
        if not sub_p.is_known():
            if has_alias_key:
                cur_state = cur_state.without_active_key(alias_key)
            return TypeSubstResult(
                ty,
                cur_state^,
                sub_p.status,
                sub_p.reason,
                sub_p.diag_id,
                sub_p.diags.copy(),
            )
        if sub_p.type_id.raw != rec.primary_type:
            new_primary = sub_p.type_id.raw
            changed = True

    if rec.kind == CoreTypeKind.FN and rec.aux != INVALID_RAW_ID and rec.aux != UInt32(0):
        var sub_r = _apply_subst_type_impl(
            cur_state,
            TypeId(rec.aux),
            types,
            exprs,
            next_depth,
            span,
            start_diags,
        )
        cur_state = sub_r.state.copy()
        if not sub_r.is_known():
            if has_alias_key:
                cur_state = cur_state.without_active_key(alias_key)
            return TypeSubstResult(
                ty,
                cur_state^,
                sub_r.status,
                sub_r.reason,
                sub_r.diag_id,
                sub_r.diags.copy(),
            )
        if sub_r.type_id.raw != rec.aux:
            new_aux = sub_r.type_id.raw
            changed = True

    if rec.param_expr != INVALID_RAW_ID:
        var sub_e = _apply_subst_expr_impl(
            cur_state,
            ParamExprId(rec.param_expr),
            exprs,
            next_depth,
            span,
            start_diags,
        )
        cur_state = sub_e.state.copy()
        if not sub_e.is_known():
            if has_alias_key:
                cur_state = cur_state.without_active_key(alias_key)
            return TypeSubstResult(
                ty,
                cur_state^,
                sub_e.status,
                sub_e.reason,
                sub_e.diag_id,
                sub_e.diags.copy(),
            )
        if sub_e.expr_id.raw != rec.param_expr:
            new_param_expr = sub_e.expr_id.raw
            changed = True

    var old_children = types.get_children(ty)
    var new_children = List[TypeId](capacity=len(old_children))
    for i in range(len(old_children)):
        var sub_c = _apply_subst_type_impl(
            cur_state,
            old_children[i],
            types,
            exprs,
            next_depth,
            span,
            start_diags,
        )
        cur_state = sub_c.state.copy()
        if not sub_c.is_known():
            if has_alias_key:
                cur_state = cur_state.without_active_key(alias_key)
            return TypeSubstResult(
                ty,
                cur_state^,
                sub_c.status,
                sub_c.reason,
                sub_c.diag_id,
                sub_c.diags.copy(),
            )
        if sub_c.type_id != old_children[i]:
            changed = True
        new_children.append(sub_c.type_id)

    var old_params = types.get_param_args(ty)
    var new_params = List[ParamExprId](capacity=len(old_params))
    for i in range(len(old_params)):
        var sub_pa = _apply_subst_expr_impl(
            cur_state, old_params[i], exprs, next_depth, span, start_diags
        )
        cur_state = sub_pa.state.copy()
        if not sub_pa.is_known():
            if has_alias_key:
                cur_state = cur_state.without_active_key(alias_key)
            return TypeSubstResult(
                ty,
                cur_state^,
                sub_pa.status,
                sub_pa.reason,
                sub_pa.diag_id,
                sub_pa.diags.copy(),
            )
        if sub_pa.expr_id != old_params[i]:
            changed = True
        new_params.append(sub_pa.expr_id)

    if has_alias_key:
        cur_state = cur_state.without_active_key(alias_key)

    if not changed:
        return TypeSubstResult(ty, cur_state^)

    # Preserve kind, decl_id, and name_sym (so ALIAS_REF like `Int` never collapses!).
    var updated = rec
    updated.primary_type = new_primary
    updated.param_expr = new_param_expr
    updated.aux = new_aux
    return TypeSubstResult(
        types.intern(updated, new_children, new_params), cur_state^
    )


# upstream: Mojo/lib/MojoParser/InferenceState.h:DepthAwareEvaluator::getReboundType
def apply_substitutions(
    state: InferenceState,
    type_id: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    span: TextSpan = TextSpan.unknown(),
) -> TypeSubstResult:
    """Substitute all bound parameters into `type_id`, preserving `ALIAS_REF`."""
    return _apply_subst_type_impl(
        state, type_id, types, exprs, state.scope_depth, span, state.diag_count()
    )


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:VerifiedParamBindings::specializeGeneratorType
def specialize_type(
    state: InferenceState,
    generic_type: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    span: TextSpan = TextSpan.unknown(),
) -> TypeSubstResult:
    """Specialize `generic_type` using `state`'s bound parameters while keeping aliases."""
    return apply_substitutions(state, generic_type, types, exprs, span)


# upstream: Mojo/lib/MojoParser/SpecializeInf.cpp:SpecializeInf::inferSpecialization
def specialize_type_for_params(
    state: InferenceState,
    generic_type: TypeId,
    param_names: Span[SymId, _],
    param_decls: Span[DeclId, _],
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    span: TextSpan = TextSpan.unknown(),
) -> TypeSubstResult:
    """Specialize `generic_type`, aligning indexed and named bindings to `param_names`."""
    var seeded = state.copy()
    for i in range(len(param_names)):
        var pname = param_names[i]
        var idx_opt = seeded.get_binding_by_index(UInt32(i))
        var name_opt = seeded.get_binding(pname)
        if case .some(b) = idx_opt:
            if not name_opt and pname.is_valid():
                var named = b.copy()
                named.name = pname
                seeded = seeded.with_binding(named)
        elif case .some(b) = name_opt:
            var indexed = b.copy()
            indexed.param_idx = UInt32(i)
            seeded = seeded.with_binding(indexed)
    _ = param_decls
    return apply_substitutions(seeded, generic_type, types, exprs, span)


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:VerifiedParamBindings::specializeStructType
def specialize_type_with_args(
    generic_type: TypeId,
    type_args: Span[TypeId, _],
    expr_args: Span[ParamExprId, _],
    param_names: Span[SymId, _],
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    fuel_limit: UInt32 = DEFAULT_INFERENCE_FUEL,
    span: TextSpan = TextSpan.unknown(),
) -> TypeSubstResult:
    """Convenience helper specializing `generic_type` directly from parallel arg arrays."""
    var st = InferenceState(fuel_limit=fuel_limit)
    for i in range(len(param_names)):
        var ty = type_args[i] if i < len(type_args) else TypeId.INVALID
        var ex = expr_args[i] if i < len(expr_args) else ParamExprId.INVALID
        if ty.is_valid() or ex.is_valid():
            var kind = (
                ParamBindingKind.TYPE_PARAM
                if ty.is_valid()
                else ParamBindingKind.VALUE_PARAM
            )
            st = st.with_binding(
                ParamBinding(
                    param_idx=UInt32(i),
                    name=param_names[i],
                    kind=kind,
                    value_expr=ex,
                    type_id=ty,
                    is_bound=True,
                )
            )
    return apply_substitutions(st, generic_type, types, exprs, span)


# ===-----------------------------------------------------------------------===#
# Parameter expression matching
# ===-----------------------------------------------------------------------===#


def _exprs_const_equal(
    exprs: ParamExprStore, actual: ParamExprId, expected: ParamExprId
) -> Optional[Bool]:
    var an = exprs.nodes[Int(actual.raw)]
    var en = exprs.nodes[Int(expected.raw)]
    if an.op != en.op:
        return None
    if an.op == ParamOpKind.INT_CONST:
        return Optional(an.payload == en.payload)
    if an.op == ParamOpKind.BOOL_CONST:
        return Optional(an.as_bool() == en.as_bool())
    if an.op == ParamOpKind.FLOAT_CONST:
        return Optional(an.payload == en.payload)
    if an.op == ParamOpKind.DTYPE_CONST:
        return Optional(an.payload == en.payload)
    if an.op == ParamOpKind.STRING_CONST:
        return Optional(an.sym_id == en.sym_id)
    if an.op == ParamOpKind.UNIT_CONST:
        return Optional(True)
    return None


def _match_param_expr_impl(
    state: InferenceState,
    actual: ParamExprId,
    expected_in: ParamExprId,
    mut exprs: ParamExprStore,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    span: TextSpan,
    start_diags: Int,
) -> TrialResult:
    if not _is_valid_expr(exprs, actual) or not _is_valid_expr(exprs, expected_in):
        return TrialResult.matched(state.copy())

    var f_res = state.consume_fuel(UInt32(1), span, "parameter expr matching")
    if not f_res[1]:
        return _make_fuel_trial(
            f_res[0], start_diags, f_res[2], "parameter expr matching"
        )
    var cur_state = f_res[0].copy()

    # Rebind expected expression against already-inferred parameters.
    var sub_res = _apply_subst_expr_impl(
        cur_state, expected_in, exprs, cur_state.scope_depth, span, start_diags
    )
    cur_state = sub_res.state.copy()
    if not sub_res.is_known():
        return TrialResult(
            cur_state^,
            sub_res.diags.copy(),
            MatchOutcome.indeterminate(sub_res.reason, diag_id=sub_res.diag_id),
        )
    var expected = sub_res.expr_id

    if actual == expected:
        return TrialResult.matched(cur_state^)

    var key = _active_key(UInt32(5), cur_state.scope_depth, actual.raw, expected.raw)
    if cur_state.is_key_active(key):
        return _make_cycle_trial(
            cur_state,
            start_diags,
            String("cycle detected while matching parameter expressions"),
            span,
        )
    cur_state = cur_state.with_active_key(key)

    var an = exprs.nodes[Int(actual.raw)]
    var en = exprs.nodes[Int(expected.raw)]

    # Bindable De Bruijn parameter reference at current scope depth.
    if en.op == ParamOpKind.DEBRUIJN:
        var edepth = en.debruijn_depth()
        if edepth == cur_state.scope_depth:
            var idx = en.debruijn_index()
            var bound = bind_param(
                cur_state.without_active_key(key),
                idx,
                SymId.INVALID,
                ParamBindingKind.VALUE_PARAM,
                actual,
                TypeId.INVALID,
                types,
                strings,
                span=span,
            )
            return bound^
        if edepth < cur_state.scope_depth:
            return _make_mismatch_trial(
                cur_state.without_active_key(key),
                start_diags,
                E_PARAM_VALUE_CONFLICT,
                MatchFailureKind.UNCLASSIFIED,
                String("outer-scope parameter expression mismatch"),
                span,
            )
        # Inner-scope parameter reference — leave for inner check.
        return TrialResult.matched(cur_state.without_active_key(key))

    # Bindable named PARAM_REF.
    if en.op == ParamOpKind.PARAM_REF:
        var idx = en.aux if en.aux != INVALID_RAW_ID else UInt32(0)
        var sym = SymId(en.sym_id)
        if case .some(existing) = cur_state.get_binding(sym):
            idx = existing.param_idx
        var bound = bind_param(
            cur_state.without_active_key(key),
            idx,
            sym,
            ParamBindingKind.VALUE_PARAM,
            actual,
            TypeId.INVALID,
            types,
            strings,
            span=span,
        )
        return bound^

    # Symbolic / unknown expressions must not trigger false mismatches.
    if (an.flags & PARAM_FLAG_HAS_UNKNOWN) != UInt16(0) or (
        en.flags & PARAM_FLAG_HAS_UNKNOWN
    ) != UInt16(0):
        return TrialResult(
            cur_state.without_active_key(key).with_indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            ),
            List[Diagnostic](),
            MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
        )

    # Constant comparison.
    if case .some(eq) = _exprs_const_equal(exprs, actual, expected):
        if eq:
            return TrialResult.matched(cur_state.without_active_key(key))
        return _make_mismatch_trial(
            cur_state.without_active_key(key),
            start_diags,
            E_PARAM_VALUE_CONFLICT,
            MatchFailureKind.VALUE_CONFLICT,
            String("parameter constant expressions do not match"),
            span,
        )

    # Structural match for matching operators/aggregates/applies.
    if an.op == en.op and an.arg_count == en.arg_count:
        var meta_ok = True
        if an.op == ParamOpKind.STRUCT or an.op == ParamOpKind.APPLY:
            meta_ok = an.decl_id == en.decl_id and an.sym_id == en.sym_id
        if meta_ok and an.arg_count > UInt32(0):
            var a_args = exprs.get_args(actual)
            var e_args = exprs.get_args(expected)
            var trial_state = cur_state.copy()
            for i in range(len(a_args)):
                var elem = _match_param_expr_impl(
                    trial_state,
                    a_args[i],
                    e_args[i],
                    exprs,
                    types,
                    strings,
                    span,
                    start_diags,
                )
                if not elem.is_matched():
                    return TrialResult(
                        elem.state.without_active_key(key),
                        elem.diags.copy(),
                        elem.outcome.copy(),
                    )
                trial_state = elem.state.copy()
            return TrialResult.matched(trial_state.without_active_key(key))

    var clean = cur_state.without_active_key(key)
    # Upstream: report DependsOnUnresolved so caller can defer & retry (e.g. v+1 vs 2).
    if has_unbound_param_refs_expr(clean, exprs, expected, clean.scope_depth):
        var dep_idx = UInt32(0)
        if case .some(idx) = find_param_ref_in_expr(
            exprs, expected, clean.scope_depth
        ):
            dep_idx = idx
        return TrialResult(
            clean^,
            List[Diagnostic](),
            MatchOutcome.mismatch(
                DiagId.INVALID,
                MatchFailureKind.DEPENDS_ON_UNRESOLVED,
                String(
                    t"expression depends on unresolved parameter #{dep_idx}"
                ),
                dep_idx,
            ),
        )

    # Caller-side symbolic PARAM_REF / DEBRUIJN vs concrete -> indeterminate.
    if an.op == ParamOpKind.PARAM_REF or an.op == ParamOpKind.DEBRUIJN:
        return TrialResult(
            clean.with_indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
            List[Diagnostic](),
            MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
        )

    return _make_mismatch_trial(
        clean,
        start_diags,
        E_PARAM_VALUE_CONFLICT,
        MatchFailureKind.VALUE_CONFLICT,
        String("parameter expressions do not match"),
        span,
    )


# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:ParamMatcher::matchParams
def match_param_expr(
    state: InferenceState,
    actual: ParamExprId,
    expected: ParamExprId,
    mut exprs: ParamExprStore,
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    span: TextSpan = TextSpan.unknown(),
) -> TrialResult:
    """Match `actual` parameter expression against `expected` without mutating `state`."""
    return _match_param_expr_impl(
        state, actual, expected, exprs, types, strings, span, state.diag_count()
    )


# ===-----------------------------------------------------------------------===#
# Function type matching & parameter type matching
# ===-----------------------------------------------------------------------===#


def _match_fn_types_impl(
    state: InferenceState,
    actual: TypeId,
    expected: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    allow_implicit_conversions: Bool,
    span: TextSpan,
    start_diags: Int,
) -> TrialResult:
    var ar = types.records[Int(actual.raw)]
    var er = types.records[Int(expected.raw)]
    if ar.child_count != er.child_count:
        return _make_mismatch_trial(
            state,
            start_diags,
            E_PARAM_FN_MISMATCH,
            MatchFailureKind.FN_TYPE_MISMATCH,
            String(
                t"expected {er.child_count} arguments, found {ar.child_count}"
            ),
            span,
        )

    var a_raises = (ar.flags & TYPE_FLAG_RAISES) != UInt16(0)
    var e_raises = (er.flags & TYPE_FLAG_RAISES) != UInt16(0)
    var a_async = (ar.flags & TYPE_FLAG_ASYNC) != UInt16(0)
    var e_async = (er.flags & TYPE_FLAG_ASYNC) != UInt16(0)
    if a_async != e_async:
        return _make_mismatch_trial(
            state,
            start_diags,
            E_PARAM_FN_MISMATCH,
            MatchFailureKind.FN_TYPE_MISMATCH,
            String("function async effects differ"),
            span,
        )

    # Enter signature scope matching DepthAwareEvaluator::enterSignatureScope.
    var outer_depth = state.scope_depth
    var trial = state.enter_signature_scope()
    if a_raises and not e_raises:
        return _make_mismatch_trial(
            state,
            start_diags,
            E_PARAM_FN_MISMATCH,
            MatchFailureKind.FN_TYPE_MISMATCH,
            String("function must not be 'raises'"),
            span,
        )
    if not a_raises and e_raises:
        if not allow_implicit_conversions:
            return _make_mismatch_trial(
                state,
                start_diags,
                E_PARAM_FN_MISMATCH,
                MatchFailureKind.FN_TYPE_MISMATCH,
                String("function must be 'raises'"),
                span,
            )
        trial = trial.with_implicit_conversion(UInt32(1))

    # Match argument types.
    var a_args = types.get_children(actual)
    var e_args = types.get_children(expected)
    for i in range(len(a_args)):
        var res = _match_param_type_impl(
            trial,
            a_args[i],
            e_args[i],
            types,
            exprs,
            strings,
            allow_implicit_conversions,
            False,
            TypeId.INVALID,
            TypeId.INVALID,
            span,
            start_diags,
        )
        if not res.is_matched():
            return TrialResult(
                res.state.at_scope_depth(outer_depth),
                res.diags.copy(),
                res.outcome.copy(),
            )
        trial = res.state.copy()

    # Match raises type when both raise.
    if a_raises and e_raises and ar.aux != INVALID_RAW_ID and er.aux != INVALID_RAW_ID:
        var rr = _match_param_type_impl(
            trial,
            TypeId(ar.aux),
            TypeId(er.aux),
            types,
            exprs,
            strings,
            allow_implicit_conversions,
            False,
            TypeId.INVALID,
            TypeId.INVALID,
            span,
            start_diags,
        )
        if not rr.is_matched():
            return TrialResult(
                rr.state.at_scope_depth(outer_depth),
                rr.diags.copy(),
                rr.outcome.copy(),
            )
        trial = rr.state.copy()

    # Match return type.
    if ar.primary_type != INVALID_RAW_ID or er.primary_type != INVALID_RAW_ID:
        var ret_res = _match_param_type_impl(
            trial,
            TypeId(ar.primary_type),
            TypeId(er.primary_type),
            types,
            exprs,
            strings,
            allow_implicit_conversions,
            False,
            TypeId.INVALID,
            TypeId.INVALID,
            span,
            start_diags,
        )
        if not ret_res.is_matched():
            return TrialResult(
                ret_res.state.at_scope_depth(outer_depth),
                ret_res.diags.copy(),
                ret_res.outcome.copy(),
            )
        trial = ret_res.state.copy()

    return TrialResult.matched(trial.at_scope_depth(outer_depth))


# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:ParamMatcher::matchFunctionTypes
def match_function_types(
    state: InferenceState,
    actual: TypeId,
    expected: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    allow_implicit_conversions: Bool = False,
    span: TextSpan = TextSpan.unknown(),
) -> TrialResult:
    """Match two function types in a nested signature parameter scope."""
    if not _is_valid_type(types, actual) or not _is_valid_type(types, expected):
        return _make_mismatch_trial(
            state,
            state.diag_count(),
            E_PARAM_FN_MISMATCH,
            MatchFailureKind.FN_TYPE_MISMATCH,
            String("invalid function type"),
            span,
        )
    return _match_fn_types_impl(
        state,
        actual,
        expected,
        types,
        exprs,
        strings,
        allow_implicit_conversions,
        span,
        state.diag_count(),
    )


def _match_param_type_impl(
    state: InferenceState,
    actual: TypeId,
    expected_in: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    allow_implicit_conversions: Bool,
    materialize_literals: Bool,
    int_alias_type: TypeId,
    float_alias_type: TypeId,
    span: TextSpan,
    start_diags: Int,
) -> TrialResult:
    var f_res = state.consume_fuel(UInt32(1), span, "parameter type matching")
    if not f_res[1]:
        return _make_fuel_trial(
            f_res[0], start_diags, f_res[2], "parameter type matching"
        )
    var cur_state = f_res[0].copy()

    # Propagate upstream errors as INDETERMINATE to suppress cascade noise.
    if types.is_error(actual) or types.is_error(expected_in):
        return TrialResult(
            cur_state.with_indeterminate(IndeterminateReason.UPSTREAM_ERROR),
            List[Diagnostic](),
            MatchOutcome.indeterminate(IndeterminateReason.UPSTREAM_ERROR),
        )

    # Rebind expected type using bindings inferred so far.
    var sub_res = _apply_subst_type_impl(
        cur_state,
        expected_in,
        types,
        exprs,
        cur_state.scope_depth,
        span,
        start_diags,
    )
    cur_state = sub_res.state.copy()
    if not sub_res.is_known():
        return TrialResult(
            cur_state^,
            sub_res.diags.copy(),
            MatchOutcome.indeterminate(sub_res.reason, diag_id=sub_res.diag_id),
        )
    var expected = sub_res.type_id

    # Fast path: identical or canonically equivalent (peeling ALIAS_REF for check only).
    if actual == expected or types.types_equivalent_expanded(actual, expected):
        return TrialResult.matched(cur_state^)

    var key = _active_key(UInt32(6), cur_state.scope_depth, actual.raw, expected.raw)
    if cur_state.is_key_active(key):
        return _make_cycle_trial(
            cur_state,
            start_diags,
            String("cycle detected while matching parameter types"),
            span,
        )
    cur_state = cur_state.with_active_key(key)

    if (
        not actual.is_valid()
        or not expected.is_valid()
        or Int(actual.raw) >= len(types.records)
        or Int(expected.raw) >= len(types.records)
    ):
        var next_state = cur_state.without_active_key(key)
        var new_diags = next_state.collect_diags_since(start_diags)
        return TrialResult(
            next_state^,
            new_diags^,
            MatchOutcome.indeterminate(IndeterminateReason.UPSTREAM_ERROR),
        )
    var ar = types.records[Int(actual.raw)]
    var er = types.records[Int(expected.raw)]

    # Expected is a TYPE_PARAM — bind `actual` directly (preserving ALIAS_REF!).
    if er.kind == CoreTypeKind.TYPE_PARAM:
        var edepth = _type_param_depth(er)
        if edepth == cur_state.scope_depth:
            var idx = _type_param_index(er)
            var sym = SymId(er.name_sym)
            var bound = bind_param(
                cur_state.without_active_key(key),
                idx,
                sym,
                ParamBindingKind.TYPE_PARAM,
                ParamExprId.INVALID,
                actual,
                types,
                strings,
                is_defaulted=False,
                materialize_literals=materialize_literals,
                int_alias_type=int_alias_type,
                float_alias_type=float_alias_type,
                span=span,
            )
            return bound^
        if edepth < cur_state.scope_depth:
            var act_s = types.format_type(actual, strings)
            var exp_s = types.format_type(expected, strings)
            return _make_mismatch_trial(
                cur_state.without_active_key(key),
                start_diags,
                E_PARAM_TYPE_CONFLICT,
                MatchFailureKind.TYPE_CONFLICT,
                String(
                    t"outer-scope type parameter mismatch: '{act_s}' vs '{exp_s}'"
                ),
                span,
            )
        return TrialResult.matched(cur_state.without_active_key(key))

    # ALIAS_REF: match type/param args directly when both reference the same alias;
    # otherwise peel ONLY for structural comparison (never discarding alias name on bindings).
    if ar.kind == CoreTypeKind.ALIAS_REF and er.kind == CoreTypeKind.ALIAS_REF:
        if (
            ar.decl_id == er.decl_id
            and ar.child_count == er.child_count
            and ar.param_count == er.param_count
        ):
            var trial_state = cur_state.copy()
            var a_ch = types.get_children(actual)
            var e_ch = types.get_children(expected)
            for i in range(len(a_ch)):
                var cr = _match_param_type_impl(
                    trial_state,
                    a_ch[i],
                    e_ch[i],
                    types,
                    exprs,
                    strings,
                    allow_implicit_conversions,
                    False,
                    int_alias_type,
                    float_alias_type,
                    span,
                    start_diags,
                )
                if not cr.is_matched():
                    return TrialResult(
                        cr.state.without_active_key(key),
                        cr.diags.copy(),
                        cr.outcome.copy(),
                    )
                trial_state = cr.state.copy()
            var a_pa = types.get_param_args(actual)
            var e_pa = types.get_param_args(expected)
            for i in range(len(a_pa)):
                var pr = _match_param_expr_impl(
                    trial_state,
                    a_pa[i],
                    e_pa[i],
                    exprs,
                    types,
                    strings,
                    span,
                    start_diags,
                )
                if not pr.is_matched():
                    return TrialResult(
                        pr.state.without_active_key(key),
                        pr.diags.copy(),
                        pr.outcome.copy(),
                    )
                trial_state = pr.state.copy()
            return TrialResult.matched(trial_state.without_active_key(key))

    if ar.kind == CoreTypeKind.ALIAS_REF and ar.primary_type != INVALID_RAW_ID:
        var res = _match_param_type_impl(
            cur_state,
            TypeId(ar.primary_type),
            expected,
            types,
            exprs,
            strings,
            allow_implicit_conversions,
            materialize_literals,
            int_alias_type,
            float_alias_type,
            span,
            start_diags,
        )
        return TrialResult(
            res.state.without_active_key(key), res.diags.copy(), res.outcome.copy()
        )
    if er.kind == CoreTypeKind.ALIAS_REF and er.primary_type != INVALID_RAW_ID:
        var res = _match_param_type_impl(
            cur_state,
            actual,
            TypeId(er.primary_type),
            types,
            exprs,
            strings,
            allow_implicit_conversions,
            materialize_literals,
            int_alias_type,
            float_alias_type,
            span,
            start_diags,
        )
        return TrialResult(
            res.state.without_active_key(key), res.diags.copy(), res.outcome.copy()
        )

    # Structural matching for matching CoreTypeKinds.
    if ar.kind == er.kind:
        var k = ar.kind
        if k == CoreTypeKind.FN:
            var fr = _match_fn_types_impl(
                cur_state,
                actual,
                expected,
                types,
                exprs,
                strings,
                allow_implicit_conversions,
                span,
                start_diags,
            )
            return TrialResult(
                fr.state.without_active_key(key), fr.diags.copy(), fr.outcome.copy()
            )

        if (
            k == CoreTypeKind.STRUCT
            or k == CoreTypeKind.TRAIT
            or k == CoreTypeKind.UNION
            or k == CoreTypeKind.ENUM
        ):
            if (
                ar.decl_id == er.decl_id
                and ar.child_count == er.child_count
                and ar.param_count == er.param_count
            ):
                var trial_state = cur_state.copy()
                var a_ch = types.get_children(actual)
                var e_ch = types.get_children(expected)
                for i in range(len(a_ch)):
                    var cr = _match_param_type_impl(
                        trial_state,
                        a_ch[i],
                        e_ch[i],
                        types,
                        exprs,
                        strings,
                        allow_implicit_conversions,
                        False,
                        int_alias_type,
                        float_alias_type,
                        span,
                        start_diags,
                    )
                    if not cr.is_matched():
                        return TrialResult(
                            cr.state.without_active_key(key),
                            cr.diags.copy(),
                            cr.outcome.copy(),
                        )
                    trial_state = cr.state.copy()
                var a_pa = types.get_param_args(actual)
                var e_pa = types.get_param_args(expected)
                for i in range(len(a_pa)):
                    var pr = _match_param_expr_impl(
                        trial_state,
                        a_pa[i],
                        e_pa[i],
                        exprs,
                        types,
                        strings,
                        span,
                        start_diags,
                    )
                    if not pr.is_matched():
                        return TrialResult(
                            pr.state.without_active_key(key),
                            pr.diags.copy(),
                            pr.outcome.copy(),
                        )
                    trial_state = pr.state.copy()
                return TrialResult.matched(trial_state.without_active_key(key))

        elif k == CoreTypeKind.SIMD or k == CoreTypeKind.ARRAY:
            var trial_state = cur_state.copy()
            if ar.param_expr != INVALID_RAW_ID and er.param_expr != INVALID_RAW_ID:
                var pr = _match_param_expr_impl(
                    trial_state,
                    ParamExprId(ar.param_expr),
                    ParamExprId(er.param_expr),
                    exprs,
                    types,
                    strings,
                    span,
                    start_diags,
                )
                if not pr.is_matched():
                    return TrialResult(
                        pr.state.without_active_key(key),
                        pr.diags.copy(),
                        pr.outcome.copy(),
                    )
                trial_state = pr.state.copy()
            elif ar.param_expr != er.param_expr:
                var clean = trial_state.without_active_key(key)
                var act_s = types.format_type(actual, strings)
                var exp_s = types.format_type(expected, strings)
                return _make_mismatch_trial(
                    clean,
                    start_diags,
                    E_PARAM_TYPE_CONFLICT,
                    MatchFailureKind.TYPE_CONFLICT,
                    String(
                        t"parameterized type '{act_s}' does not match '{exp_s}'"
                    ),
                    span,
                )
            var tr = _match_param_type_impl(
                trial_state,
                TypeId(ar.primary_type),
                TypeId(er.primary_type),
                types,
                exprs,
                strings,
                allow_implicit_conversions,
                False,
                int_alias_type,
                float_alias_type,
                span,
                start_diags,
            )
            return TrialResult(
                tr.state.without_active_key(key), tr.diags.copy(), tr.outcome.copy()
            )

        elif (
            k == CoreTypeKind.TUPLE
            or k == CoreTypeKind.REF_PACK
            or k == CoreTypeKind.ORIGIN_SET
        ):
            if ar.child_count == er.child_count:
                var trial_state = cur_state.copy()
                var a_ch = types.get_children(actual)
                var e_ch = types.get_children(expected)
                for i in range(len(a_ch)):
                    var cr = _match_param_type_impl(
                        trial_state,
                        a_ch[i],
                        e_ch[i],
                        types,
                        exprs,
                        strings,
                        allow_implicit_conversions,
                        False,
                        int_alias_type,
                        float_alias_type,
                        span,
                        start_diags,
                    )
                    if not cr.is_matched():
                        return TrialResult(
                            cr.state.without_active_key(key),
                            cr.diags.copy(),
                            cr.outcome.copy(),
                        )
                    trial_state = cr.state.copy()
                return TrialResult.matched(trial_state.without_active_key(key))

        elif (
            k == CoreTypeKind.LIST_TYPE
            or k == CoreTypeKind.META_TYPE
            or k == CoreTypeKind.VARIADIC_PACK
        ):
            var tr = _match_param_type_impl(
                cur_state,
                TypeId(ar.primary_type),
                TypeId(er.primary_type),
                types,
                exprs,
                strings,
                allow_implicit_conversions,
                False,
                int_alias_type,
                float_alias_type,
                span,
                start_diags,
            )
            return TrialResult(
                tr.state.without_active_key(key), tr.diags.copy(), tr.outcome.copy()
            )

        elif k == CoreTypeKind.REF or k == CoreTypeKind.POINTER:
            var a_mut = (ar.flags & TYPE_FLAG_MUT) != UInt16(0)
            var e_mut = (er.flags & TYPE_FLAG_MUT) != UInt16(0)
            if e_mut and not a_mut:
                var act_s = types.format_type(actual, strings)
                var exp_s = types.format_type(expected, strings)
                return _make_mismatch_trial(
                    cur_state.without_active_key(key),
                    start_diags,
                    E_PARAM_TYPE_CONFLICT,
                    MatchFailureKind.TYPE_CONFLICT,
                    String(
                        t"immutable '{act_s}' cannot match mutable '{exp_s}'"
                    ),
                    span,
                )
            var tr = _match_param_type_impl(
                cur_state,
                TypeId(ar.primary_type),
                TypeId(er.primary_type),
                types,
                exprs,
                strings,
                allow_implicit_conversions,
                False,
                int_alias_type,
                float_alias_type,
                span,
                start_diags,
            )
            return TrialResult(
                tr.state.without_active_key(key), tr.diags.copy(), tr.outcome.copy()
            )

    var clean = cur_state.without_active_key(key)

    # Caller-side symbolic TYPE_PARAM compared against a concrete type -> indeterminate.
    if ar.kind == CoreTypeKind.TYPE_PARAM:
        return TrialResult(
            clean.with_indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
            List[Diagnostic](),
            MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
        )

    # Upstream: report DependsOnUnresolved so caller can defer & retry once other args resolve.
    if has_unbound_param_refs_type(
        clean, types, exprs, expected, clean.scope_depth
    ):
        var dep_idx = UInt32(0)
        if case .some(idx) = find_param_ref_in_type(
            types, exprs, expected, clean.scope_depth
        ):
            dep_idx = idx
        return TrialResult(
            clean^,
            List[Diagnostic](),
            MatchOutcome.mismatch(
                DiagId.INVALID,
                MatchFailureKind.DEPENDS_ON_UNRESOLVED,
                String(
                    t"type depends on unresolved parameter #{dep_idx}"
                ),
                dep_idx,
            ),
        )

    var act_s = types.format_type(actual, strings)
    var exp_s = types.format_type(expected, strings)
    return _make_mismatch_trial(
        clean,
        start_diags,
        E_PARAM_TYPE_CONFLICT,
        MatchFailureKind.TYPE_CONFLICT,
        String(t"cannot match type '{act_s}' against '{exp_s}'"),
        span,
    )


# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:ParamMatcher::matchTypes
def match_param_type(
    state: InferenceState,
    actual: TypeId,
    expected: TypeId,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    allow_implicit_conversions: Bool = False,
    materialize_literals: Bool = True,
    int_alias_type: TypeId = TypeId.INVALID,
    float_alias_type: TypeId = TypeId.INVALID,
    span: TextSpan = TextSpan.unknown(),
) -> TrialResult:
    """Match `actual` type against `expected` without mutating `state`.

    Preserves `ALIAS_REF` wrappers (e.g. `Int`) when binding type parameters.
    """
    if not _is_valid_type(types, actual) or not _is_valid_type(types, expected):
        return TrialResult(
            state.with_indeterminate(IndeterminateReason.UPSTREAM_ERROR),
            List[Diagnostic](),
            MatchOutcome.indeterminate(IndeterminateReason.UPSTREAM_ERROR),
        )
    return _match_param_type_impl(
        state,
        actual,
        expected,
        types,
        exprs,
        strings,
        allow_implicit_conversions,
        materialize_literals,
        int_alias_type,
        float_alias_type,
        span,
        state.diag_count(),
    )
