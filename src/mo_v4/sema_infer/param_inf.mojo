"""Call/struct parameter inference and fuel-tracked deferred obligation solver.

Mirrors upstream `ParamInf`, `CallParamInf`, and `DeferredTypingContext` using
immutable `InferenceState` branching, explicit `FuelCounter` budgets (emitting
`E_FUEL_EXHAUSTED` + `Indeterminate(FUEL_EXHAUSTED)` — zero silent depth caps),
and cycle detection.

# upstream: Mojo/lib/MojoParser/ParamInf.h
# upstream: Mojo/lib/MojoParser/ParamInf.cpp
# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h
# upstream: Mojo/lib/MojoParser/InferenceState.cpp
"""

from std.collections import List, Optional

from mo_v4.base import (
    DiagId,
    Diagnostic,
    IndeterminateReason,
    PersistentVec,
    StringInterner,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    CONSTRAINT_CONFORMS,
    CONSTRAINT_EQ,
    CONSTRAINT_GE,
    CONSTRAINT_GT,
    CONSTRAINT_LE,
    CONSTRAINT_LT,
    CONSTRAINT_NE,
    CONSTRAINT_PROP,
    ConstraintSpec,
    CoreTypeStore,
    PARAM_FLAG_HAS_UNKNOWN,
    PARAM_SPEC_HAS_DEFAULT,
    PARAM_SPEC_INFERRED,
    PARAM_SPEC_KWONLY,
    PARAM_SPEC_ORIGIN_PARAM,
    PARAM_SPEC_TYPE_PARAM,
    PARAM_SPEC_VARIADIC,
    ParamExprId,
    ParamExprStore,
    ParamOpKind,
    ParamSpec,
)
from mo_v4.interp import (
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
    eval_param_expr,
)
from mo_v4.sema_infer.param_matcher import (
    apply_substitutions,
    apply_substitutions_expr,
    bind_param,
    has_unbound_param_refs_expr,
    has_unbound_param_refs_type,
    match_param_expr,
    match_param_type,
)
from mo_v4.sema_infer.state import (
    DeferredObligation,
    DeferredObligationKind,
    E_PARAM_INFER_FAILED,
    E_PARAM_MISSING_KWONLY,
    E_PARAM_UNPROVEN_CONSTRAINT,
    E_PARAM_VALUE_CONFLICT,
    InferenceState,
    MatchFailureKind,
    MatchOutcome,
    ParamBinding,
    ParamBindingKind,
    ParamListBindingKind,
    TrialResult,
    VerifiedParamBindings,
)


# ===-----------------------------------------------------------------------===#
# Public call/parameter input & result types
# ===-----------------------------------------------------------------------===#


struct ExplicitParamArg(Copyable, Movable):
    """Explicit parameter argument in `[T, N=4, _]` syntax."""

    var name: SymId
    var type_id: TypeId
    var value_expr: ParamExprId
    var is_explicitly_unbound: Bool
    var span: TextSpan

    def __init__(
        out self,
        name: SymId = SymId.INVALID,
        type_id: TypeId = TypeId.INVALID,
        value_expr: ParamExprId = ParamExprId.INVALID,
        is_explicitly_unbound: Bool = False,
        span: TextSpan = TextSpan.unknown(),
    ):
        self.name = name
        self.type_id = type_id
        self.value_expr = value_expr
        self.is_explicitly_unbound = is_explicitly_unbound
        self.span = span.copy()


struct CallArgType(Copyable, Movable):
    """Actual call-site argument type paired with basic convention metadata."""

    var type_id: TypeId
    var is_mut: Bool
    var is_variadic: Bool
    var span: TextSpan

    def __init__(
        out self,
        type_id: TypeId,
        is_mut: Bool = False,
        is_variadic: Bool = False,
        span: TextSpan = TextSpan.unknown(),
    ):
        self.type_id = type_id
        self.is_mut = is_mut
        self.is_variadic = is_variadic
        self.span = span.copy()


struct InferCallResult(Copyable, Movable):
    """Outcome of `infer_call_params` or `infer_struct_params`."""

    var verified: VerifiedParamBindings
    var state: InferenceState
    var diags: List[Diagnostic]
    var outcome: MatchOutcome

    def __init__(
        out self,
        var verified: VerifiedParamBindings,
        var state: InferenceState,
        var diags: List[Diagnostic],
        var outcome: MatchOutcome,
    ):
        self.verified = verified^
        self.state = state^
        self.diags = diags^
        self.outcome = outcome^

    @always_inline
    def is_matched(self) -> Bool:
        return self.outcome.is_matched()

    @always_inline
    def is_mismatch(self) -> Bool:
        return self.outcome.is_mismatch()

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.outcome.is_indeterminate()


# ===-----------------------------------------------------------------------===#
# Helpers
# ===-----------------------------------------------------------------------===#


def _binding_kind_for_spec(spec: ParamSpec) -> ParamBindingKind:
    if (spec.flags & PARAM_SPEC_TYPE_PARAM) != UInt32(0):
        return ParamBindingKind.TYPE_PARAM
    if (spec.flags & PARAM_SPEC_ORIGIN_PARAM) != UInt32(0):
        return ParamBindingKind.ORIGIN_PARAM
    if (spec.flags & PARAM_SPEC_VARIADIC) != UInt32(0):
        return ParamBindingKind.VARIADIC_PARAM
    if (spec.flags & PARAM_SPEC_INFERRED) != UInt32(0):
        return ParamBindingKind.INFERRED_PARAM
    return ParamBindingKind.VALUE_PARAM


def _constraint_cmp_op(kind: UInt8) -> Optional[ParamOpKind]:
    if kind == CONSTRAINT_EQ:
        return Optional(ParamOpKind.EQ)
    if kind == CONSTRAINT_NE:
        return Optional(ParamOpKind.NE)
    if kind == CONSTRAINT_LT:
        return Optional(ParamOpKind.LT)
    if kind == CONSTRAINT_LE:
        return Optional(ParamOpKind.LE)
    if kind == CONSTRAINT_GT:
        return Optional(ParamOpKind.GT)
    if kind == CONSTRAINT_GE:
        return Optional(ParamOpKind.GE)
    return None


def _is_expr_param_open(
    state: InferenceState, exprs: ParamExprStore, id: ParamExprId
) -> Bool:
    if not id.is_valid() or Int(id.raw) >= len(exprs):
        return False
    return has_unbound_param_refs_expr(state, exprs, id, state.scope_depth)


def _is_type_param_open(
    state: InferenceState,
    types: CoreTypeStore,
    exprs: ParamExprStore,
    ty: TypeId,
) -> Bool:
    if not ty.is_valid() or Int(ty.raw) >= len(types):
        return False
    return has_unbound_param_refs_type(
        state, types, exprs, ty, state.scope_depth
    )


def _fuel_exhausted_trial(
    state: InferenceState,
    start_diags: Int,
    diag_id: DiagId,
    context: StaticString,
) -> TrialResult:
    var diags = state.collect_diags_since(start_diags)
    return TrialResult(
        state.copy(),
        diags^,
        MatchOutcome.indeterminate(
            IndeterminateReason.FUEL_EXHAUSTED,
            diag_id=diag_id,
            message=String(t"inference fuel exhausted during {context}"),
            failure_kind=MatchFailureKind.FUEL_EXHAUSTED,
        ),
    )


def _eval_constraint_obligation(
    state: InferenceState,
    ob: DeferredObligation,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    start_diags: Int,
) -> Tuple[InferenceState, UInt8, MatchOutcome, Bool]:
    """Evaluate one deferred obligation.

    Returns `(next_state, status, outcome, made_progress)` where `status` is:
    - `0`: resolved (drop from remaining queue)
    - `1`: still deferred (re-queue for next sweep)
    - `2`: hard failure or fatal fuel/cycle indeterminate (stop immediately)
    """
    var ckind = ob.kind
    if (
        ckind == DeferredObligationKind.ORIGIN
        or ckind == DeferredObligationKind.RE_EMISSION
    ):
        return (state.copy(), UInt8(1), MatchOutcome.matched(), False)

    if ckind == DeferredObligationKind.PARAM_BINDING:
        var trial = state.copy()
        if ob.lhs_type.is_valid() and ob.rhs_type.is_valid():
            var m = match_param_type(
                trial,
                ob.lhs_type,
                ob.rhs_type,
                types,
                exprs,
                strings,
                span=ob.deferral_span,
            )
            if m.is_matched():
                return (m.state.copy(), UInt8(0), MatchOutcome.matched(), True)
            if m.outcome.is_depends_on_unresolved():
                return (m.state.copy(), UInt8(1), m.outcome.copy(), False)
            if m.is_indeterminate():
                if (
                    m.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
                    or m.outcome.reason == IndeterminateReason.CYCLE
                ):
                    return (m.state.copy(), UInt8(2), m.outcome.copy(), False)
                return (
                    m.state.with_indeterminate(m.outcome.reason),
                    UInt8(1),
                    m.outcome.copy(),
                    False,
                )
            return (m.state.copy(), UInt8(2), m.outcome.copy(), False)
        if ob.lhs_expr.is_valid() and ob.rhs_expr.is_valid():
            var m = match_param_expr(
                trial,
                ob.lhs_expr,
                ob.rhs_expr,
                exprs,
                types,
                strings,
                span=ob.deferral_span,
            )
            if m.is_matched():
                return (m.state.copy(), UInt8(0), MatchOutcome.matched(), True)
            if m.outcome.is_depends_on_unresolved():
                return (m.state.copy(), UInt8(1), m.outcome.copy(), False)
            if m.is_indeterminate():
                if (
                    m.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
                    or m.outcome.reason == IndeterminateReason.CYCLE
                ):
                    return (m.state.copy(), UInt8(2), m.outcome.copy(), False)
                return (
                    m.state.with_indeterminate(m.outcome.reason),
                    UInt8(1),
                    m.outcome.copy(),
                    False,
                )
            return (m.state.copy(), UInt8(2), m.outcome.copy(), False)
        return (state.copy(), UInt8(0), MatchOutcome.matched(), True)

    if ckind == DeferredObligationKind.EQUALITY:
        # Type equality obligation.
        if ob.lhs_type.is_valid() and ob.rhs_type.is_valid():
            var ls = apply_substitutions(
                state, ob.lhs_type, types, exprs, ob.deferral_span
            )
            if not ls.is_known():
                return (
                    ls.state.copy(),
                    UInt8(2),
                    MatchOutcome.indeterminate(ls.reason, diag_id=ls.diag_id),
                    False,
                )
            var rs = apply_substitutions(
                ls.state, ob.rhs_type, types, exprs, ob.deferral_span
            )
            if not rs.is_known():
                return (
                    rs.state.copy(),
                    UInt8(2),
                    MatchOutcome.indeterminate(rs.reason, diag_id=rs.diag_id),
                    False,
                )
            var lhs_open = _is_type_param_open(rs.state, types, exprs, ls.type_id)
            var rhs_open = _is_type_param_open(rs.state, types, exprs, rs.type_id)
            if lhs_open and rhs_open:
                return (
                    rs.state.copy(),
                    UInt8(1),
                    MatchOutcome.indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    ),
                    False,
                )
            if lhs_open != rhs_open:
                var det = rs.type_id if lhs_open else ls.type_id
                var unb = ls.type_id if lhs_open else rs.type_id
                var m = match_param_type(
                    rs.state,
                    det,
                    unb,
                    types,
                    exprs,
                    strings,
                    span=ob.deferral_span,
                )
                if m.is_matched():
                    return (
                        m.state.with_discharged_constraint(ob.id, True),
                        UInt8(0),
                        MatchOutcome.matched(),
                        True,
                    )
                if m.is_indeterminate() and (
                    m.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
                    or m.outcome.reason == IndeterminateReason.CYCLE
                ):
                    return (m.state.copy(), UInt8(2), m.outcome.copy(), False)
                # Mirror ParamInf::inferFromBodyConstraints: drop tentative bindings.
                return (
                    rs.state.copy(),
                    UInt8(1),
                    MatchOutcome.indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    ),
                    False,
                )
            # Both concrete: verify canonical equality (preserving alias display).
            if types.types_equivalent_expanded(ls.type_id, rs.type_id):
                return (
                    rs.state.with_discharged_constraint(ob.id, True),
                    UInt8(0),
                    MatchOutcome.matched(),
                    True,
                )
            var ls_s = types.format_type(ls.type_id, strings)
            var rs_s = types.format_type(rs.type_id, strings)
            var err = rs.state.with_error(
                E_PARAM_UNPROVEN_CONSTRAINT,
                String(
                    t"constraint failed: type '{ls_s}' is not equal to '{rs_s}'"
                ),
                ob.deferral_span,
            )
            _ = start_diags
            return (
                err[0].copy(),
                UInt8(2),
                MatchOutcome.mismatch(
                    err[1],
                    MatchFailureKind.VALUE_CONFLICT,
                    String(t"type '{ls_s}' != '{rs_s}'"),
                ),
                False,
            )

        # Expression equality obligation (upstream inferFromBodyConstraints).
        if ob.lhs_expr.is_valid() and ob.rhs_expr.is_valid():
            var ls = apply_substitutions_expr(
                state, ob.lhs_expr, exprs, ob.deferral_span
            )
            if not ls.is_known():
                return (
                    ls.state.copy(),
                    UInt8(2),
                    MatchOutcome.indeterminate(ls.reason, diag_id=ls.diag_id),
                    False,
                )
            var rs = apply_substitutions_expr(
                ls.state, ob.rhs_expr, exprs, ob.deferral_span
            )
            if not rs.is_known():
                return (
                    rs.state.copy(),
                    UInt8(2),
                    MatchOutcome.indeterminate(rs.reason, diag_id=rs.diag_id),
                    False,
                )
            var lhs_open = _is_expr_param_open(rs.state, exprs, ls.expr_id)
            var rhs_open = _is_expr_param_open(rs.state, exprs, rs.expr_id)
            if lhs_open and rhs_open:
                return (
                    rs.state.copy(),
                    UInt8(1),
                    MatchOutcome.indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    ),
                    False,
                )
            if lhs_open != rhs_open:
                var det = rs.expr_id if lhs_open else ls.expr_id
                var unb = ls.expr_id if lhs_open else rs.expr_id
                var m = match_param_expr(
                    rs.state,
                    det,
                    unb,
                    exprs,
                    types,
                    strings,
                    span=ob.deferral_span,
                )
                if m.is_matched():
                    return (
                        m.state.with_discharged_constraint(ob.id, True),
                        UInt8(0),
                        MatchOutcome.matched(),
                        True,
                    )
                if m.is_indeterminate() and (
                    m.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
                    or m.outcome.reason == IndeterminateReason.CYCLE
                ):
                    return (m.state.copy(), UInt8(2), m.outcome.copy(), False)
                return (
                    rs.state.copy(),
                    UInt8(1),
                    MatchOutcome.indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    ),
                    False,
                )
            var eq_node = exprs.binary(ParamOpKind.EQ, ls.expr_id, rs.expr_id)
            var en = exprs.nodes[Int(eq_node.raw)]
            if en.op == ParamOpKind.BOOL_CONST:
                if en.as_bool():
                    return (
                        rs.state.with_discharged_constraint(ob.id, True),
                        UInt8(0),
                        MatchOutcome.matched(),
                        True,
                    )
                var err = rs.state.with_error(
                    E_PARAM_UNPROVEN_CONSTRAINT,
                    String("equality constraint evaluated to False"),
                    ob.deferral_span,
                )
                return (
                    err[0].copy(),
                    UInt8(2),
                    MatchOutcome.mismatch(
                        err[1],
                        MatchFailureKind.VALUE_CONFLICT,
                        String("equality constraint evaluated to False"),
                    ),
                    False,
                )
            if (
                (en.flags & PARAM_FLAG_HAS_UNKNOWN) == UInt16(0)
                and not _is_expr_param_open(rs.state, exprs, eq_node)
            ):
                var empty_env = List[ComptimeValue]()
                var tmp_store = ComptimeValueStore()
                var cv = eval_param_expr(exprs, eq_node, empty_env, tmp_store)
                var verdict: Int = -1
                if cv.kind == ComptimeValueKind.BOOL:
                    verdict = 1 if cv.as_bool() else 0
                if verdict == 1:
                    return (
                        rs.state.with_discharged_constraint(ob.id, True),
                        UInt8(0),
                        MatchOutcome.matched(),
                        True,
                    )
                if verdict == 0:
                    var err = rs.state.with_error(
                        E_PARAM_UNPROVEN_CONSTRAINT,
                        String("equality constraint evaluated to False"),
                        ob.deferral_span,
                    )
                    return (
                        err[0].copy(),
                        UInt8(2),
                        MatchOutcome.mismatch(
                            err[1],
                            MatchFailureKind.VALUE_CONFLICT,
                            String("equality constraint evaluated to False"),
                        ),
                        False,
                    )
            return (
                rs.state.copy(),
                UInt8(1),
                MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
                False,
            )

        return (state.copy(), UInt8(0), MatchOutcome.matched(), True)

    # DeferredObligationKind.CONSTRAINT
    var spec = ob.constraint
    if spec.kind == CONSTRAINT_CONFORMS:
        # Trait conformance is resolved by mo_v4.sema_traits (higher layer).
        return (
            state.copy(),
            UInt8(1),
            MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
            False,
        )

    if spec.prop_expr.is_valid() and Int(spec.prop_expr.raw) < len(exprs):
        var ps = apply_substitutions_expr(
            state, spec.prop_expr, exprs, ob.deferral_span
        )
        if not ps.is_known():
            return (
                ps.state.copy(),
                UInt8(2),
                MatchOutcome.indeterminate(ps.reason, diag_id=ps.diag_id),
                False,
            )
        var pn = exprs.nodes[Int(ps.expr_id.raw)]
        if pn.op == ParamOpKind.BOOL_CONST:
            if pn.as_bool():
                return (
                    ps.state.with_discharged_constraint(ob.id, True),
                    UInt8(0),
                    MatchOutcome.matched(),
                    True,
                )
            var err = ps.state.with_error(
                E_PARAM_UNPROVEN_CONSTRAINT,
                String("constraint evaluated to False"),
                ob.deferral_span,
            )
            return (
                err[0].copy(),
                UInt8(2),
                MatchOutcome.mismatch(
                    err[1],
                    MatchFailureKind.UNCLASSIFIED,
                    String("constraint evaluated to False"),
                ),
                False,
            )
        if (pn.flags & PARAM_FLAG_HAS_UNKNOWN) != UInt16(0) or _is_expr_param_open(
            ps.state, exprs, ps.expr_id
        ):
            return (
                ps.state.copy(),
                UInt8(1),
                MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
                False,
            )
        var empty_env = List[ComptimeValue]()
        var tmp_store = ComptimeValueStore()
        var cv = eval_param_expr(exprs, ps.expr_id, empty_env, tmp_store)
        var verdict: Int = -1
        if cv.kind == ComptimeValueKind.BOOL:
            verdict = 1 if cv.as_bool() else 0
        if verdict == 1:
            return (
                ps.state.with_discharged_constraint(ob.id, True),
                UInt8(0),
                MatchOutcome.matched(),
                True,
            )
        if verdict == 0:
            var err = ps.state.with_error(
                E_PARAM_UNPROVEN_CONSTRAINT,
                String("constraint evaluated to False"),
                ob.deferral_span,
            )
            return (
                err[0].copy(),
                UInt8(2),
                MatchOutcome.mismatch(
                    err[1],
                    MatchFailureKind.UNCLASSIFIED,
                    String("constraint evaluated to False"),
                ),
                False,
            )
        return (
            ps.state.copy(),
            UInt8(1),
            MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
            False,
        )

    if ob.lhs_expr.is_valid() and ob.rhs_expr.is_valid():
        if case .some(cmp_op) = _constraint_cmp_op(spec.kind):
            var prop = exprs.binary(cmp_op, ob.lhs_expr, ob.rhs_expr)
            var synth = ob.copy()
            synth.constraint.prop_expr = prop
            return _eval_constraint_obligation(
                state, synth, types, exprs, strings, start_diags
            )

    if spec.kind == CONSTRAINT_PROP:
        return (
            state.copy(),
            UInt8(1),
            MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
            False,
        )

    return (
        state.copy(),
        UInt8(1),
        MatchOutcome.indeterminate(IndeterminateReason.SYMBOLIC_PARAM),
        False,
    )


# ===-----------------------------------------------------------------------===#
# Fixed-point fuel-tracked deferred obligation solver
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:ParamInf::inferFromBodyConstraints
# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h:DeferredTypingContext
def solve_deferred_obligations(
    state: InferenceState,
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    span: TextSpan = TextSpan.unknown(),
) -> TrialResult:
    """Resolve deferred parameter obligations to a fixed point with fuel tracking.

    Never applies silent `depth > N` caps: depleting `state.fuel` emits
    `E_FUEL_EXHAUSTED` and returns `MatchOutcome.indeterminate(FUEL_EXHAUSTED)`.
    """
    var start_diags = state.diag_count()
    var cur_state = state.copy()
    if len(cur_state.deferred) == 0:
        return TrialResult.matched(cur_state^)

    var work = List[DeferredObligation](capacity=len(cur_state.deferred))
    for i in range(len(cur_state.deferred)):
        if case .some(ob) = cur_state.deferred.get(i):
            if not ob.is_resolved:
                work.append(ob.copy())

    if len(work) == 0:
        return TrialResult.matched(
            cur_state.with_deferred_vec(PersistentVec[DeferredObligation]())
        )

    while len(work) > 0:
        var next_work = List[DeferredObligation]()
        var made_progress = False
        var last_indet_reason = IndeterminateReason.NONE

        for i in range(len(work)):
            var f_res = cur_state.consume_fuel(
                UInt32(1), span, "deferred obligation solving"
            )
            if not f_res[1]:
                var rem_vec = PersistentVec[DeferredObligation]()
                for j in range(len(next_work)):
                    rem_vec = rem_vec.push(next_work[j].copy())
                for j in range(i, len(work)):
                    rem_vec = rem_vec.push(
                        work[j].marked_indeterminate(
                            IndeterminateReason.FUEL_EXHAUSTED
                        )
                    )
                var exhausted = f_res[0].with_deferred_vec(rem_vec)
                return _fuel_exhausted_trial(
                    exhausted,
                    start_diags,
                    f_res[2],
                    "deferred obligation solving",
                )
            cur_state = f_res[0].copy()

            var ob = work[i].with_attempt()
            var eval_res = _eval_constraint_obligation(
                cur_state, ob, types, exprs, strings, start_diags
            )
            cur_state = eval_res[0].copy()
            var status = eval_res[1]
            var outcome = eval_res[2].copy()
            var progressed = eval_res[3]

            if status == UInt8(0):
                made_progress = True
                continue
            if status == UInt8(2):
                var rem_vec = PersistentVec[DeferredObligation]()
                for j in range(len(next_work)):
                    rem_vec = rem_vec.push(next_work[j].copy())
                for j in range(i, len(work)):
                    rem_vec = rem_vec.push(work[j].copy())
                var stopped = cur_state.with_deferred_vec(rem_vec)
                var diags = stopped.collect_diags_since(start_diags)
                return TrialResult(stopped^, diags^, outcome^)
            if progressed:
                made_progress = True
            if outcome.is_indeterminate() and last_indet_reason.is_none():
                last_indet_reason = outcome.reason
            next_work.append(ob^)

        if not made_progress:
            # Fixed point reached: retain unprovable obligations without false errors.
            var has_semantic_pending = False
            var rem_vec = PersistentVec[DeferredObligation]()
            for i in range(len(next_work)):
                var ob = next_work[i].copy()
                if (
                    ob.kind != DeferredObligationKind.ORIGIN
                    and ob.kind != DeferredObligationKind.RE_EMISSION
                ):
                    has_semantic_pending = True
                    var r = (
                        last_indet_reason
                        if not last_indet_reason.is_none()
                        else IndeterminateReason.SYMBOLIC_PARAM
                    )
                    ob = ob.marked_indeterminate(r)
                rem_vec = rem_vec.push(ob^)
            cur_state = cur_state.with_deferred_vec(rem_vec)
            if has_semantic_pending:
                var final_reason = (
                    last_indet_reason
                    if not last_indet_reason.is_none()
                    else IndeterminateReason.SYMBOLIC_PARAM
                )
                cur_state = cur_state.with_indeterminate(final_reason)
                var diags = cur_state.collect_diags_since(start_diags)
                return TrialResult(
                    cur_state^,
                    diags^,
                    MatchOutcome.indeterminate(final_reason),
                )
            var diags = cur_state.collect_diags_since(start_diags)
            return TrialResult(cur_state^, diags^, MatchOutcome.matched())

        work = next_work^

    var diags = cur_state.collect_diags_since(start_diags)
    return TrialResult(
        cur_state.with_deferred_vec(PersistentVec[DeferredObligation]()),
        diags^,
        MatchOutcome.matched(),
    )


# ===-----------------------------------------------------------------------===#
# Body constraint checking
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:InferenceState::checkBodyConstraints
def check_body_constraints(
    state: InferenceState,
    constraints: Span[ConstraintSpec, _],
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    span: TextSpan = TextSpan.unknown(),
) -> TrialResult:
    """Check or defer `where` constraints against the current `InferenceState`."""
    var cur = state.copy()
    for i in range(len(constraints)):
        var c = constraints[i]
        if c.kind == CONSTRAINT_EQ and (
            c.lhs_type.is_valid() and c.rhs_type.is_valid()
        ):
            cur = cur.with_deferred(
                DeferredObligation.for_type_equality(
                    cur.next_obligation_id, c.lhs_type, c.rhs_type, span
                )
            )
        else:
            cur = cur.with_deferred(
                DeferredObligation.for_constraint(
                    cur.next_obligation_id, c, span
                )
            )
    return solve_deferred_obligations(cur, types, exprs, strings, span)


# ===-----------------------------------------------------------------------===#
# Call & struct parameter inference
# ===-----------------------------------------------------------------------===#


def _find_param_index(params: Span[ParamSpec, _], name: SymId) -> Optional[Int]:
    for i in range(len(params)):
        if params[i].name == name:
            return Optional(i)
    return None


def _fail_infer_call(
    state: InferenceState,
    param_count: UInt32,
    start_diags: Int,
    outcome: MatchOutcome,
) -> InferCallResult:
    var is_indet = outcome.is_indeterminate()
    var verified = VerifiedParamBindings.from_state(
        state,
        param_count,
        is_valid=False,
        is_indeterminate=is_indet,
        indeterminate_reason=outcome.reason,
    )
    var diags = state.collect_diags_since(start_diags)
    return InferCallResult(verified^, state.copy(), diags^, outcome.copy())


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:CallParamInf::inferForCall
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:ParamInf::inferFromParamList
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:ParamInf::inferFromDefaults
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:ParamInf::finalizeWithUnbound
def infer_call_params(
    state: InferenceState,
    params: Span[ParamSpec, _],
    explicit_params: Span[ExplicitParamArg, _],
    expected_arg_types: Span[TypeId, _],
    call_args: Span[CallArgType, _],
    constraints: Span[ConstraintSpec, _],
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    allow_implicit_conversions: Bool = False,
    int_alias_type: TypeId = TypeId.INVALID,
    float_alias_type: TypeId = TypeId.INVALID,
    span: TextSpan = TextSpan.unknown(),
) -> InferCallResult:
    """Infer verified parameter bindings for a call or struct specialization.

    Phases mirror upstream `CallParamInf::inferForCall`:
    1. Apply explicit parameter bindings (deferring dependent ones).
    2. Match call argument types against expected types (deferring
       `DEPENDS_ON_UNRESOLVED` arguments for retry after other args bind).
    3. Enqueue body `where` constraints and solve deferred obligations.
    4. Install default values for still-unbound parameters (unless `_` or `...`).
    5. Re-solve deferred obligations unlocked by defaults.
    6. Finalize: require all params bound in call mode unless indeterminate.
    """
    var start_diags = state.diag_count()
    var cur = state.copy()
    var param_count = UInt32(len(params))

    # Phase 1: explicit parameter list bindings.
    var next_pos_idx = 0
    for i in range(len(explicit_params)):
        ref ep = explicit_params[i]
        var target_idx: Int
        if ep.name.is_valid():
            if case .some(found) = _find_param_index(params, ep.name):
                target_idx = found
            else:
                var pname = strings.resolve(ep.name)
                var err = cur.with_error(
                    E_PARAM_INFER_FAILED,
                    String(t"unknown parameter name '{pname}'"),
                    ep.span,
                )
                return _fail_infer_call(
                    err[0],
                    param_count,
                    start_diags,
                    MatchOutcome.mismatch(
                        err[1],
                        MatchFailureKind.UNCLASSIFIED,
                        String(t"unknown parameter name '{pname}'"),
                    ),
                )
        else:
            if next_pos_idx >= len(params):
                var err = cur.with_error(
                    E_PARAM_INFER_FAILED,
                    String("too many positional parameter arguments"),
                    ep.span,
                )
                return _fail_infer_call(
                    err[0],
                    param_count,
                    start_diags,
                    MatchOutcome.mismatch(
                        err[1],
                        MatchFailureKind.UNCLASSIFIED,
                        String("too many positional parameter arguments"),
                    ),
                )
            target_idx = next_pos_idx
            next_pos_idx += 1

        var pspec = params[target_idx]
        var pkind = _binding_kind_for_spec(pspec)
        if ep.is_explicitly_unbound:
            cur = cur.with_binding(
                ParamBinding.explicitly_unbound(
                    UInt32(target_idx), pspec.name, pkind, pspec.type_id
                )
            )
            continue

        # Defer if explicit binding's expected type references unbound params.
        if (
            pspec.type_id.is_valid()
            and pkind != ParamBindingKind.TYPE_PARAM
            and _is_type_param_open(cur, types, exprs, pspec.type_id)
        ):
            cur = cur.with_deferred(
                DeferredObligation.for_param_binding(
                    cur.next_obligation_id,
                    UInt32(target_idx),
                    pspec.name,
                    ep.type_id,
                    pspec.type_id,
                    ep.value_expr,
                    ParamExprId.INVALID,
                    ep.span,
                )
            )
            continue

        var bres = bind_param(
            cur,
            UInt32(target_idx),
            pspec.name,
            pkind,
            ep.value_expr,
            ep.type_id,
            types,
            strings,
            is_defaulted=False,
            materialize_literals=False,
            int_alias_type=int_alias_type,
            float_alias_type=float_alias_type,
            span=ep.span,
        )
        if bres.is_mismatch():
            return _fail_infer_call(
                bres.state, param_count, start_diags, bres.outcome
            )
        if bres.is_indeterminate():
            if (
                bres.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
                or bres.outcome.reason == IndeterminateReason.CYCLE
            ):
                return _fail_infer_call(
                    bres.state, param_count, start_diags, bres.outcome
                )
            cur = bres.state.with_indeterminate(bres.outcome.reason)
            continue
        cur = bres.state.copy()

    # Phase 2: infer parameters from call argument types.
    var arg_limit = len(call_args)
    if len(expected_arg_types) < arg_limit:
        arg_limit = len(expected_arg_types)
    for i in range(arg_limit):
        ref actual_arg = call_args[i]
        var expected_ty = expected_arg_types[i]
        if actual_arg.is_variadic:
            cur = cur.with_vararg_argument(True)
        var mres = match_param_type(
            cur,
            actual_arg.type_id,
            expected_ty,
            types,
            exprs,
            strings,
            allow_implicit_conversions=allow_implicit_conversions,
            materialize_literals=True,
            int_alias_type=int_alias_type,
            float_alias_type=float_alias_type,
            span=actual_arg.span,
        )
        if mres.is_matched():
            cur = mres.state.copy()
            continue
        if mres.outcome.is_depends_on_unresolved():
            cur = mres.state.with_deferred(
                DeferredObligation.for_param_binding(
                    mres.state.next_obligation_id,
                    mres.outcome.param_idx,
                    SymId.INVALID,
                    actual_arg.type_id,
                    expected_ty,
                    span=actual_arg.span,
                )
            )
            continue
        if mres.is_indeterminate():
            if (
                mres.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
                or mres.outcome.reason == IndeterminateReason.CYCLE
            ):
                return _fail_infer_call(
                    mres.state, param_count, start_diags, mres.outcome
                )
            cur = mres.state.with_indeterminate(mres.outcome.reason)
            continue
        return _fail_infer_call(
            mres.state, param_count, start_diags, mres.outcome
        )

    # Phase 3: enqueue body constraints and run deferred obligation solver.
    for i in range(len(constraints)):
        var c = constraints[i]
        if c.kind == CONSTRAINT_EQ and (
            c.lhs_type.is_valid() and c.rhs_type.is_valid()
        ):
            cur = cur.with_deferred(
                DeferredObligation.for_type_equality(
                    cur.next_obligation_id, c.lhs_type, c.rhs_type, span
                )
            )
        else:
            cur = cur.with_deferred(
                DeferredObligation.for_constraint(
                    cur.next_obligation_id, c, span
                )
            )

    var sres1 = solve_deferred_obligations(cur, types, exprs, strings, span)
    if sres1.is_mismatch():
        return _fail_infer_call(
            sres1.state, param_count, start_diags, sres1.outcome
        )
    if sres1.is_indeterminate() and (
        sres1.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
        or sres1.outcome.reason == IndeterminateReason.CYCLE
    ):
        return _fail_infer_call(
            sres1.state, param_count, start_diags, sres1.outcome
        )
    cur = sres1.state.copy()

    # Phase 4: install default values for still-unbound parameters.
    var installed_default = False
    if cur.binding_kind != ParamListBindingKind.WITH_ELLIPSIS:
        for i in range(len(params)):
            var pspec = params[i]
            if case .some(existing) = cur.get_binding_by_index(UInt32(i)):
                if existing.is_bound or existing.is_explicitly_unbound:
                    continue
            if (pspec.flags & PARAM_SPEC_HAS_DEFAULT) == UInt32(0):
                continue
            if not pspec.default_expr.is_valid():
                continue
            var def_sub = apply_substitutions_expr(
                cur, pspec.default_expr, exprs, span
            )
            if not def_sub.is_known():
                return _fail_infer_call(
                    def_sub.state,
                    param_count,
                    start_diags,
                    MatchOutcome.indeterminate(
                        def_sub.reason, diag_id=def_sub.diag_id
                    ),
                )
            cur = def_sub.state.copy()
            if _is_expr_param_open(cur, exprs, def_sub.expr_id):
                continue
            var db = bind_param(
                cur,
                UInt32(i),
                pspec.name,
                _binding_kind_for_spec(pspec),
                def_sub.expr_id,
                pspec.type_id
                if _binding_kind_for_spec(pspec) != ParamBindingKind.TYPE_PARAM
                else TypeId.INVALID,
                types,
                strings,
                is_defaulted=True,
                materialize_literals=False,
                int_alias_type=int_alias_type,
                float_alias_type=float_alias_type,
                span=span,
            )
            if db.is_mismatch():
                return _fail_infer_call(
                    db.state, param_count, start_diags, db.outcome
                )
            cur = db.state.copy()
            installed_default = True

    # Phase 5: re-solve deferred obligations unlocked by defaults.
    if installed_default and len(cur.deferred) > 0:
        var sres2 = solve_deferred_obligations(cur, types, exprs, strings, span)
        if sres2.is_mismatch():
            return _fail_infer_call(
                sres2.state, param_count, start_diags, sres2.outcome
            )
        if sres2.is_indeterminate() and (
            sres2.outcome.reason == IndeterminateReason.FUEL_EXHAUSTED
            or sres2.outcome.reason == IndeterminateReason.CYCLE
        ):
            return _fail_infer_call(
                sres2.state, param_count, start_diags, sres2.outcome
            )
        cur = sres2.state.copy()

    # Phase 6: finalize unbound parameters.
    var allow_partial = (
        cur.is_infer_for_struct
        and cur.binding_kind != ParamListBindingKind.STANDARD
    )
    for i in range(len(params)):
        var pspec = params[i]
        var is_bound = False
        var is_exp_unbound = False
        if case .some(existing) = cur.get_binding_by_index(UInt32(i)):
            is_bound = existing.is_bound
            is_exp_unbound = existing.is_explicitly_unbound
            if is_bound and not existing.name.is_valid() and pspec.name.is_valid():
                var named = existing.copy()
                named.name = pspec.name
                cur = cur.with_binding(named)
        elif pspec.name.is_valid():
            if case .some(by_name) = cur.get_binding(pspec.name):
                is_bound = by_name.is_bound
                is_exp_unbound = by_name.is_explicitly_unbound
                if is_bound:
                    var indexed = by_name.copy()
                    indexed.param_idx = UInt32(i)
                    cur = cur.with_binding(indexed)
        if is_bound:
            continue
        if cur.is_infer_for_struct and (
            is_exp_unbound
            or (pspec.flags & PARAM_SPEC_INFERRED) != UInt32(0)
            or allow_partial
        ):
            continue
        if cur.has_indeterminate:
            var reason = (
                cur.indeterminate_reason
                if not cur.indeterminate_reason.is_none()
                else IndeterminateReason.SYMBOLIC_PARAM
            )
            var verified = VerifiedParamBindings.from_state(
                cur,
                param_count,
                is_valid=False,
                is_indeterminate=True,
                indeterminate_reason=reason,
            )
            var diags = cur.collect_diags_since(start_diags)
            return InferCallResult(
                verified^, cur^, diags^, MatchOutcome.indeterminate(reason)
            )
        var pname = (
            strings.resolve(pspec.name)
            if pspec.name.is_valid()
            else String(t"#{i}")
        )
        var is_kwonly = (pspec.flags & PARAM_SPEC_KWONLY) != UInt32(0)
        var code = E_PARAM_MISSING_KWONLY if is_kwonly else E_PARAM_INFER_FAILED
        var msg = (
            String(t"missing required keyword-only parameter: '{pname}'")
            if is_kwonly
            else String(t"failed to infer parameter '{pname}'")
        )
        var err = cur.with_error(code, msg, span)
        return _fail_infer_call(
            err[0],
            param_count,
            start_diags,
            MatchOutcome.mismatch(
                err[1], MatchFailureKind.UNCLASSIFIED, msg, UInt32(i)
            ),
        )

    if cur.has_indeterminate:
        var reason = (
            cur.indeterminate_reason
            if not cur.indeterminate_reason.is_none()
            else IndeterminateReason.SYMBOLIC_PARAM
        )
        var verified = VerifiedParamBindings.from_state(
            cur,
            param_count,
            is_valid=True,
            is_indeterminate=True,
            indeterminate_reason=reason,
        )
        var diags = cur.collect_diags_since(start_diags)
        return InferCallResult(
            verified^, cur^, diags^, MatchOutcome.indeterminate(reason)
        )

    var verified = VerifiedParamBindings.from_state(cur, param_count, is_valid=True)
    var diags = cur.collect_diags_since(start_diags)
    return InferCallResult(verified^, cur^, diags^, MatchOutcome.matched())


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:ParamInf::inferForStruct
def infer_struct_params(
    state: InferenceState,
    params: Span[ParamSpec, _],
    explicit_params: Span[ExplicitParamArg, _],
    constraints: Span[ConstraintSpec, _],
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
    int_alias_type: TypeId = TypeId.INVALID,
    float_alias_type: TypeId = TypeId.INVALID,
    span: TextSpan = TextSpan.unknown(),
) -> InferCallResult:
    """Infer verified parameter bindings for a struct/type specialization."""
    var empty_expected = List[TypeId]()
    var empty_args = List[CallArgType]()
    return infer_call_params(
        state.with_struct_mode(True),
        params,
        explicit_params,
        empty_expected,
        empty_args,
        constraints,
        types,
        exprs,
        strings,
        allow_implicit_conversions=False,
        int_alias_type=int_alias_type,
        float_alias_type=float_alias_type,
        span=span,
    )
