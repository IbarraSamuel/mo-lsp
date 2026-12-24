"""Immutable persistent speculative inference state for `mo_v4.sema_infer`.

Mirrors upstream `InferenceState`, `ParamBindings`, and `DeferredTypingContext`
without undo logs or global mutable state. Every update returns a new
`InferenceState` sharing unmodified HAMT/trie subtrees via `PersistentMap` and
`PersistentVec`.

# upstream: Mojo/lib/MojoParser/InferenceState.h
# upstream: Mojo/lib/MojoParser/InferenceState.cpp
# upstream: Mojo/lib/MojoParser/ParamBindings.h
# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h
"""

from std.collections import List, Optional
from std.hash import Hasher

from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    DiagId,
    Diagnostic,
    IndeterminateReason,
    PersistentMap,
    PersistentVec,
    Severity,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import ConstraintSpec, ParamExprId


# ===-----------------------------------------------------------------------===#
# Diagnostic codes and defaults
# ===-----------------------------------------------------------------------===#

comptime DEFAULT_INFERENCE_FUEL: UInt32 = UInt32(1024)

comptime E_FUEL_EXHAUSTED: StaticString = "E_FUEL_EXHAUSTED"
comptime E_PARAM_VALUE_CONFLICT: StaticString = "E_PARAM_VALUE_CONFLICT"
comptime E_PARAM_TYPE_CONFLICT: StaticString = "E_PARAM_TYPE_CONFLICT"
comptime E_PARAM_UNBOUND_INFERRABLE: StaticString = "E_PARAM_UNBOUND_INFERRABLE"
comptime E_PARAM_DEPENDS_UNRESOLVED: StaticString = "E_PARAM_DEPENDS_UNRESOLVED"
comptime E_PARAM_INFER_FAILED: StaticString = "E_PARAM_INFER_FAILED"
comptime E_PARAM_MISSING_KWONLY: StaticString = "E_PARAM_MISSING_KWONLY"
comptime E_PARAM_CYCLE: StaticString = "E_PARAM_CYCLE"
comptime E_PARAM_FN_MISMATCH: StaticString = "E_PARAM_FN_MISMATCH"
comptime E_PARAM_UNPROVEN_CONSTRAINT: StaticString = "E_PARAM_UNPROVEN_CONSTRAINT"
comptime E_PARAM_CONFORMANCE_FAILED: StaticString = "E_PARAM_CONFORMANCE_FAILED"


# ===-----------------------------------------------------------------------===#
# Enums
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ParamBindings.h:BindingKind
@fieldwise_init
struct ParamListBindingKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Parameter-list binding mode mirroring `ParamBindings::BindingKind`."""

    var code: UInt8

    comptime STANDARD = Self(0)
    comptime CONTEXTUAL = Self(1)
    comptime WITH_ELLIPSIS = Self(2)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "standard"
        if self.code == 1:
            return "contextual"
        return "with_ellipsis"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:InferenceState
@fieldwise_init
struct ParamBindingKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Kind of parameter slot represented by a `ParamBinding`."""

    var code: UInt8

    comptime TYPE_PARAM = Self(0)
    comptime VALUE_PARAM = Self(1)
    comptime ORIGIN_PARAM = Self(2)
    comptime VARIADIC_PARAM = Self(3)
    comptime INFERRED_PARAM = Self(4)
    comptime UNSPECIFIED = Self(5)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "type_param"
        if self.code == 1:
            return "value_param"
        if self.code == 2:
            return "origin_param"
        if self.code == 3:
            return "variadic_param"
        if self.code == 4:
            return "inferred_param"
        return "unspecified"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/ParamMatcher.h:MatchFailure
@fieldwise_init
struct MatchFailureKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Categorized failure reason mirroring upstream `MatchFailure`."""

    var code: UInt8

    comptime NONE = Self(0)
    comptime TYPE_CONFLICT = Self(1)
    comptime VALUE_CONFLICT = Self(2)
    comptime UNBOUND_BUT_INFERRABLE = Self(3)
    comptime DEPENDS_ON_UNRESOLVED = Self(4)
    comptime FN_TYPE_MISMATCH = Self(5)
    comptime CYCLE = Self(6)
    comptime FUEL_EXHAUSTED = Self(7)
    comptime UNCLASSIFIED = Self(8)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "none"
        if self.code == 1:
            return "type_conflict"
        if self.code == 2:
            return "value_conflict"
        if self.code == 3:
            return "unbound_but_inferrable"
        if self.code == 4:
            return "depends_on_unresolved"
        if self.code == 5:
            return "fn_type_mismatch"
        if self.code == 6:
            return "cycle"
        if self.code == 7:
            return "fuel_exhausted"
        return "unclassified"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h:DeferredConstraint
@fieldwise_init
struct DeferredObligationKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Kind of deferred obligation tracked on `InferenceState`."""

    var code: UInt8

    comptime CONSTRAINT = Self(0)
    comptime PARAM_BINDING = Self(1)
    comptime EQUALITY = Self(2)
    comptime RE_EMISSION = Self(3)
    comptime ORIGIN = Self(4)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "constraint"
        if self.code == 1:
            return "param_binding"
        if self.code == 2:
            return "equality"
        if self.code == 3:
            return "re_emission"
        return "origin"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct MatchOutcomeKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Tri-state discriminant for `MatchOutcome`."""

    var code: UInt8

    comptime MATCHED = Self(0)
    comptime MISMATCH = Self(1)
    comptime INDETERMINATE = Self(2)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "matched"
        if self.code == 1:
            return "mismatch"
        return "indeterminate"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# ===-----------------------------------------------------------------------===#
# Immutable fuel counter
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct FuelCounter(Equatable, TrivialRegisterPassable, Writable):
    """Explicit immutable fuel budget replacing silent `depth > N` caps."""

    var remaining: UInt32
    var limit: UInt32
    var used: UInt32

    def __init__(out self, limit: UInt32 = DEFAULT_INFERENCE_FUEL):
        self.remaining = limit
        self.limit = limit
        self.used = UInt32(0)

    @always_inline
    def is_exhausted(self) -> Bool:
        return self.remaining == UInt32(0)

    def consume(self, amount: UInt32 = UInt32(1)) -> Tuple[Self, Bool]:
        """Return `(next_fuel, ok)`; `ok` is False if fuel is exhausted."""
        if self.remaining < amount:
            return (
                Self(UInt32(0), self.limit, self.limit),
                False,
            )
        return (
            Self(self.remaining - amount, self.limit, self.used + amount),
            True,
        )

    def with_limit(self, new_limit: UInt32) -> Self:
        return Self(new_limit)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "FuelCounter(remaining=",
            self.remaining,
            ", limit=",
            self.limit,
            ", used=",
            self.used,
            ")",
        )


# ===-----------------------------------------------------------------------===#
# Parameter bindings, metavariables, and deferred obligations
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:InferenceState::setInferredValue
struct ParamBinding(Copyable, Equatable, Movable):
    """Immutable binding record for a single parameter slot."""

    var param_idx: UInt32
    var name: SymId
    var kind: ParamBindingKind
    var value_expr: ParamExprId
    var type_id: TypeId
    var is_bound: Bool
    var is_indeterminate: Bool
    var is_explicitly_unbound: Bool
    var is_defaulted: Bool
    var indeterminate_reason: IndeterminateReason

    def __init__(
        out self,
        param_idx: UInt32,
        name: SymId,
        kind: ParamBindingKind = ParamBindingKind.UNSPECIFIED,
        value_expr: ParamExprId = ParamExprId.INVALID,
        type_id: TypeId = TypeId.INVALID,
        is_bound: Bool = True,
        is_indeterminate: Bool = False,
        is_explicitly_unbound: Bool = False,
        is_defaulted: Bool = False,
        indeterminate_reason: IndeterminateReason = IndeterminateReason.NONE,
    ):
        self.param_idx = param_idx
        self.name = name
        self.kind = kind
        self.value_expr = value_expr
        self.type_id = type_id
        self.is_bound = is_bound
        self.is_indeterminate = is_indeterminate
        self.is_explicitly_unbound = is_explicitly_unbound
        self.is_defaulted = is_defaulted
        self.indeterminate_reason = indeterminate_reason

    @staticmethod
    def explicitly_unbound(
        param_idx: UInt32,
        name: SymId,
        kind: ParamBindingKind = ParamBindingKind.UNSPECIFIED,
        expected_type: TypeId = TypeId.INVALID,
    ) -> Self:
        return Self(
            param_idx=param_idx,
            name=name,
            kind=kind,
            value_expr=ParamExprId.INVALID,
            type_id=expected_type,
            is_bound=False,
            is_indeterminate=False,
            is_explicitly_unbound=True,
            is_defaulted=False,
            indeterminate_reason=IndeterminateReason.NONE,
        )

    @staticmethod
    def indeterminate(
        param_idx: UInt32,
        name: SymId,
        reason: IndeterminateReason,
        kind: ParamBindingKind = ParamBindingKind.UNSPECIFIED,
        type_id: TypeId = TypeId.INVALID,
    ) -> Self:
        return Self(
            param_idx=param_idx,
            name=name,
            kind=kind,
            value_expr=ParamExprId.INVALID,
            type_id=type_id,
            is_bound=False,
            is_indeterminate=True,
            is_explicitly_unbound=False,
            is_defaulted=False,
            indeterminate_reason=reason,
        )

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.param_idx == rhs.param_idx
            and self.name == rhs.name
            and self.kind == rhs.kind
            and self.value_expr == rhs.value_expr
            and self.type_id == rhs.type_id
            and self.is_bound == rhs.is_bound
            and self.is_indeterminate == rhs.is_indeterminate
            and self.is_explicitly_unbound == rhs.is_explicitly_unbound
            and self.is_defaulted == rhs.is_defaulted
            and self.indeterminate_reason == rhs.indeterminate_reason
        )


struct MetaVar(Copyable, Equatable, Movable):
    """Immutable metadata for an inference metavariable ID."""

    var id: UInt32
    var name: SymId
    var type_id: TypeId
    var expected_type: TypeId
    var value_expr: ParamExprId
    var is_solved: Bool
    var is_indeterminate: Bool
    var reason: IndeterminateReason

    def __init__(
        out self,
        id: UInt32,
        name: SymId = SymId.INVALID,
        type_id: TypeId = TypeId.INVALID,
        expected_type: TypeId = TypeId.INVALID,
        value_expr: ParamExprId = ParamExprId.INVALID,
        is_solved: Bool = False,
        is_indeterminate: Bool = False,
        reason: IndeterminateReason = IndeterminateReason.NONE,
    ):
        self.id = id
        self.name = name
        self.type_id = type_id
        self.expected_type = expected_type
        self.value_expr = value_expr
        self.is_solved = is_solved
        self.is_indeterminate = is_indeterminate
        self.reason = reason

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.id == rhs.id
            and self.name == rhs.name
            and self.type_id == rhs.type_id
            and self.expected_type == rhs.expected_type
            and self.value_expr == rhs.value_expr
            and self.is_solved == rhs.is_solved
            and self.is_indeterminate == rhs.is_indeterminate
            and self.reason == rhs.reason
        )


# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h:DeferredTypingContext
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:ParamInf::inferFromBodyConstraints
struct DeferredObligation(Copyable, Equatable, Movable):
    """Deferred constraint, binding, equality, origin, or re-emission obligation."""

    var id: UInt32
    var kind: DeferredObligationKind
    var param_idx: UInt32
    var param_name: SymId
    var lhs_type: TypeId
    var rhs_type: TypeId
    var lhs_expr: ParamExprId
    var rhs_expr: ParamExprId
    var constraint: ConstraintSpec
    var deferral_span: TextSpan
    var attempts: UInt32
    var is_resolved: Bool
    var is_indeterminate: Bool
    var reason: IndeterminateReason

    def __init__(
        out self,
        id: UInt32,
        kind: DeferredObligationKind,
        param_idx: UInt32 = UInt32(0),
        param_name: SymId = SymId.INVALID,
        lhs_type: TypeId = TypeId.INVALID,
        rhs_type: TypeId = TypeId.INVALID,
        lhs_expr: ParamExprId = ParamExprId.INVALID,
        rhs_expr: ParamExprId = ParamExprId.INVALID,
        constraint: ConstraintSpec = ConstraintSpec(),
        deferral_span: TextSpan = TextSpan.unknown(),
        attempts: UInt32 = UInt32(0),
        is_resolved: Bool = False,
        is_indeterminate: Bool = False,
        reason: IndeterminateReason = IndeterminateReason.NONE,
    ):
        self.id = id
        self.kind = kind
        self.param_idx = param_idx
        self.param_name = param_name
        self.lhs_type = lhs_type
        self.rhs_type = rhs_type
        self.lhs_expr = lhs_expr
        self.rhs_expr = rhs_expr
        self.constraint = constraint
        self.deferral_span = deferral_span.copy()
        self.attempts = attempts
        self.is_resolved = is_resolved
        self.is_indeterminate = is_indeterminate
        self.reason = reason

    @staticmethod
    def for_constraint(
        id: UInt32,
        constraint: ConstraintSpec,
        span: TextSpan = TextSpan.unknown(),
    ) -> Self:
        return Self(
            id=id,
            kind=DeferredObligationKind.CONSTRAINT,
            lhs_type=constraint.lhs_type,
            rhs_type=constraint.rhs_type,
            lhs_expr=constraint.prop_expr,
            constraint=constraint,
            deferral_span=span,
        )

    @staticmethod
    def for_param_binding(
        id: UInt32,
        param_idx: UInt32,
        param_name: SymId,
        actual_type: TypeId,
        expected_type: TypeId,
        actual_expr: ParamExprId = ParamExprId.INVALID,
        expected_expr: ParamExprId = ParamExprId.INVALID,
        span: TextSpan = TextSpan.unknown(),
    ) -> Self:
        return Self(
            id=id,
            kind=DeferredObligationKind.PARAM_BINDING,
            param_idx=param_idx,
            param_name=param_name,
            lhs_type=actual_type,
            rhs_type=expected_type,
            lhs_expr=actual_expr,
            rhs_expr=expected_expr,
            deferral_span=span,
        )

    @staticmethod
    def for_equality(
        id: UInt32,
        lhs_expr: ParamExprId,
        rhs_expr: ParamExprId,
        span: TextSpan = TextSpan.unknown(),
    ) -> Self:
        return Self(
            id=id,
            kind=DeferredObligationKind.EQUALITY,
            lhs_expr=lhs_expr,
            rhs_expr=rhs_expr,
            deferral_span=span,
        )

    @staticmethod
    def for_type_equality(
        id: UInt32,
        lhs_type: TypeId,
        rhs_type: TypeId,
        span: TextSpan = TextSpan.unknown(),
    ) -> Self:
        return Self(
            id=id,
            kind=DeferredObligationKind.EQUALITY,
            lhs_type=lhs_type,
            rhs_type=rhs_type,
            deferral_span=span,
        )

    @staticmethod
    def for_origin(
        id: UInt32,
        param_idx: UInt32,
        param_name: SymId,
        origin_type: TypeId,
        span: TextSpan = TextSpan.unknown(),
    ) -> Self:
        return Self(
            id=id,
            kind=DeferredObligationKind.ORIGIN,
            param_idx=param_idx,
            param_name=param_name,
            rhs_type=origin_type,
            deferral_span=span,
        )

    @staticmethod
    def for_re_emission(
        id: UInt32,
        param_idx: UInt32,
        expected_type: TypeId,
        span: TextSpan = TextSpan.unknown(),
    ) -> Self:
        return Self(
            id=id,
            kind=DeferredObligationKind.RE_EMISSION,
            param_idx=param_idx,
            rhs_type=expected_type,
            deferral_span=span,
        )

    def with_attempt(self) -> Self:
        var out = self.copy()
        out.attempts += UInt32(1)
        return out^

    def resolved(self) -> Self:
        var out = self.copy()
        out.is_resolved = True
        out.is_indeterminate = False
        out.reason = IndeterminateReason.NONE
        return out^

    def marked_indeterminate(self, reason: IndeterminateReason) -> Self:
        var out = self.copy()
        out.is_indeterminate = True
        out.reason = reason
        return out^

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.id == rhs.id
            and self.kind == rhs.kind
            and self.param_idx == rhs.param_idx
            and self.param_name == rhs.param_name
            and self.lhs_type == rhs.lhs_type
            and self.rhs_type == rhs.rhs_type
            and self.lhs_expr == rhs.lhs_expr
            and self.rhs_expr == rhs.rhs_expr
            and self.constraint == rhs.constraint
            and self.deferral_span == rhs.deferral_span
            and self.attempts == rhs.attempts
            and self.is_resolved == rhs.is_resolved
            and self.is_indeterminate == rhs.is_indeterminate
            and self.reason == rhs.reason
        )


# ===-----------------------------------------------------------------------===#
# Match outcome and trial result
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ParamMatcher.h:MatchFailure
struct MatchOutcome(Copyable, Equatable, Movable, Writable):
    """Outcome of a single match, bind, substitution, or solver step."""

    var kind: MatchOutcomeKind
    var diag_id: DiagId
    var reason: IndeterminateReason
    var failure_kind: MatchFailureKind
    var message: String
    var param_idx: UInt32

    def __init__(
        out self,
        kind: MatchOutcomeKind,
        diag_id: DiagId = DiagId.INVALID,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        failure_kind: MatchFailureKind = MatchFailureKind.NONE,
        message: String = "",
        param_idx: UInt32 = UInt32(0),
    ):
        self.kind = kind
        self.diag_id = diag_id
        self.reason = reason
        self.failure_kind = failure_kind
        self.message = message
        self.param_idx = param_idx

    @staticmethod
    def matched() -> Self:
        return Self(MatchOutcomeKind.MATCHED)

    @staticmethod
    def mismatch(
        diag_id: DiagId = DiagId.INVALID,
        failure_kind: MatchFailureKind = MatchFailureKind.UNCLASSIFIED,
        message: String = "",
        param_idx: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=MatchOutcomeKind.MISMATCH,
            diag_id=diag_id,
            reason=IndeterminateReason.NONE,
            failure_kind=failure_kind,
            message=message,
            param_idx=param_idx,
        )

    @staticmethod
    def indeterminate(
        reason: IndeterminateReason,
        diag_id: DiagId = DiagId.INVALID,
        message: String = "",
        failure_kind: MatchFailureKind = MatchFailureKind.NONE,
    ) -> Self:
        return Self(
            kind=MatchOutcomeKind.INDETERMINATE,
            diag_id=diag_id,
            reason=reason,
            failure_kind=failure_kind,
            message=message,
        )

    @always_inline
    def is_matched(self) -> Bool:
        return self.kind == MatchOutcomeKind.MATCHED

    @always_inline
    def is_mismatch(self) -> Bool:
        return self.kind == MatchOutcomeKind.MISMATCH

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.kind == MatchOutcomeKind.INDETERMINATE

    @always_inline
    def is_depends_on_unresolved(self) -> Bool:
        return (
            self.kind == MatchOutcomeKind.MISMATCH
            and self.failure_kind == MatchFailureKind.DEPENDS_ON_UNRESOLVED
        )

    def analysis_status(self) -> AnalysisStatus:
        if self.kind == MatchOutcomeKind.MATCHED:
            return AnalysisStatus.KNOWN
        if self.kind == MatchOutcomeKind.MISMATCH:
            return AnalysisStatus.FAILED
        return AnalysisStatus.INDETERMINATE

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.kind == rhs.kind
            and self.diag_id == rhs.diag_id
            and self.reason == rhs.reason
            and self.failure_kind == rhs.failure_kind
            and self.message == rhs.message
            and self.param_idx == rhs.param_idx
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.kind.as_str())
        if self.kind == MatchOutcomeKind.MISMATCH:
            writer.write("(", self.failure_kind.as_str())
            if self.message.byte_length() > 0:
                writer.write(": ", self.message)
            writer.write(")")
        elif self.kind == MatchOutcomeKind.INDETERMINATE:
            writer.write("(", self.reason.as_str())
            if self.message.byte_length() > 0:
                writer.write(": ", self.message)
            writer.write(")")


# ===-----------------------------------------------------------------------===#
# Immutable persistent InferenceState
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/InferenceState.h:InferenceState
# upstream: Mojo/lib/MojoParser/InferenceState.cpp:InferenceState
struct InferenceState(Copyable, Movable):
    """Immutable structurally shared speculative parameter inference state.

    Every update method leaves `self` completely unchanged and returns a new
    `InferenceState` sharing untouched HAMT/vector-trie subtrees. Speculative
    overload trials simply pass an `InferenceState`, keep the winner, and drop
    losers with zero undo logs or global side effects.
    """

    var bindings: PersistentMap[SymId, ParamBinding]
    var bindings_by_index: PersistentMap[UInt32, ParamBinding]
    var metavars: PersistentMap[UInt32, TypeId]
    var metavar_info: PersistentMap[UInt32, MetaVar]
    var next_metavar_id: UInt32
    var deferred: PersistentVec[DeferredObligation]
    var next_obligation_id: UInt32
    var diagnostics: PersistentVec[Diagnostic]
    var diag_ids: PersistentVec[DiagId]
    var next_diag_id: UInt32
    var fuel: FuelCounter
    var scope_depth: UInt32
    var binding_kind: ParamListBindingKind
    var num_implicit_conversions: UInt32
    var num_mismatched_conventions: UInt32
    var passes_vararg_argument: Bool
    var discharged_constraints: PersistentMap[UInt32, Bool]
    var active_keys: PersistentMap[UInt64, Bool]
    var decl_id: DeclId
    var discard_errors: Bool
    var is_infer_for_struct: Bool
    var has_indeterminate: Bool
    var indeterminate_reason: IndeterminateReason

    def __init__(
        out self,
        fuel_limit: UInt32 = DEFAULT_INFERENCE_FUEL,
        decl_id: DeclId = DeclId.INVALID,
        discard_errors: Bool = False,
        binding_kind: ParamListBindingKind = ParamListBindingKind.STANDARD,
        is_infer_for_struct: Bool = False,
    ):
        self.bindings = PersistentMap[SymId, ParamBinding]()
        self.bindings_by_index = PersistentMap[UInt32, ParamBinding]()
        self.metavars = PersistentMap[UInt32, TypeId]()
        self.metavar_info = PersistentMap[UInt32, MetaVar]()
        self.next_metavar_id = UInt32(0)
        self.deferred = PersistentVec[DeferredObligation]()
        self.next_obligation_id = UInt32(0)
        self.diagnostics = PersistentVec[Diagnostic]()
        self.diag_ids = PersistentVec[DiagId]()
        self.next_diag_id = UInt32(0)
        self.fuel = FuelCounter(fuel_limit)
        self.scope_depth = UInt32(0)
        self.binding_kind = binding_kind
        self.num_implicit_conversions = UInt32(0)
        self.num_mismatched_conventions = UInt32(0)
        self.passes_vararg_argument = False
        self.discharged_constraints = PersistentMap[UInt32, Bool]()
        self.active_keys = PersistentMap[UInt64, Bool]()
        self.decl_id = decl_id
        self.discard_errors = discard_errors
        self.is_infer_for_struct = is_infer_for_struct
        self.has_indeterminate = False
        self.indeterminate_reason = IndeterminateReason.NONE

    # -- Structural-sharing inspection helpers --

    def shares_bindings_root(self, other: Self) -> Bool:
        return self.bindings.shares_root(other.bindings)

    def shares_index_bindings_root(self, other: Self) -> Bool:
        return self.bindings_by_index.shares_root(other.bindings_by_index)

    def shares_metavars_root(self, other: Self) -> Bool:
        return self.metavars.shares_root(other.metavars)

    def shares_deferred_root(self, other: Self) -> Bool:
        return self.deferred.shares_root(other.deferred)

    # -- Lookup helpers --

    def get_binding(self, name: SymId) -> Optional[ParamBinding]:
        if not name.is_valid():
            return None
        return self.bindings.get(name)

    def get_binding_by_index(self, param_idx: UInt32) -> Optional[ParamBinding]:
        return self.bindings_by_index.get(param_idx)

    def get_metavar(self, id: UInt32) -> Optional[TypeId]:
        return self.metavars.get(id)

    def get_metavar_info(self, id: UInt32) -> Optional[MetaVar]:
        return self.metavar_info.get(id)

    def is_constraint_discharged(self, idx: UInt32) -> Bool:
        if case .some(val) = self.discharged_constraints.get(idx):
            return val
        return False

    def is_key_active(self, key: UInt64) -> Bool:
        if case .some(val) = self.active_keys.get(key):
            return val
        return False

    def diag_count(self) -> Int:
        return len(self.diagnostics)

    def collect_diags_since(self, start_idx: Int) -> List[Diagnostic]:
        var n = len(self.diagnostics)
        if start_idx >= n:
            return List[Diagnostic]()
        var start = start_idx if start_idx > 0 else 0
        var out = List[Diagnostic](capacity=n - start)
        for i in range(start, n):
            if case .some(d) = self.diagnostics.get(i):
                out.append(d.copy())
        return out^

    # -- Pure functional updates (never mutate `self`) --

    def with_binding(self, binding: ParamBinding) -> Self:
        var out = self.copy()
        if binding.name.is_valid():
            out.bindings = self.bindings.insert(binding.name, binding.copy())
        out.bindings_by_index = self.bindings_by_index.insert(
            binding.param_idx, binding.copy()
        )
        return out^

    def with_metavar_solution(self, id: UInt32, type_id: TypeId) -> Self:
        var out = self.copy()
        out.metavars = self.metavars.insert(id, type_id)
        if case .some(info) = self.metavar_info.get(id):
            var updated = info.copy()
            updated.type_id = type_id
            updated.is_solved = True
            updated.is_indeterminate = False
            updated.reason = IndeterminateReason.NONE
            out.metavar_info = self.metavar_info.insert(id, updated^)
        else:
            out.metavar_info = self.metavar_info.insert(
                id,
                MetaVar(id=id, type_id=type_id, is_solved=True),
            )
        return out^

    def with_fresh_metavar(
        self,
        name: SymId = SymId.INVALID,
        expected_type: TypeId = TypeId.INVALID,
    ) -> Tuple[Self, UInt32]:
        var id = self.next_metavar_id
        var out = self.copy()
        out.next_metavar_id = id + UInt32(1)
        out.metavars = self.metavars.insert(id, TypeId.INVALID)
        out.metavar_info = self.metavar_info.insert(
            id,
            MetaVar(id=id, name=name, expected_type=expected_type),
        )
        return (out^, id)

    def with_deferred(self, var obligation: DeferredObligation) -> Self:
        var out = self.copy()
        var ob = obligation^
        if ob.id == UInt32(0) and len(self.deferred) > 0:
            ob.id = self.next_obligation_id
        elif ob.id == self.next_obligation_id or ob.id == UInt32(0):
            ob.id = self.next_obligation_id
        out.next_obligation_id = (
            ob.id + UInt32(1)
            if ob.id >= self.next_obligation_id
            else self.next_obligation_id
        )
        out.deferred = self.deferred.push(ob^)
        return out^

    def with_deferred_vec(
        self, obligations: PersistentVec[DeferredObligation]
    ) -> Self:
        var out = self.copy()
        out.deferred = obligations
        return out^

    def with_diagnostic(self, var diag: Diagnostic) -> Tuple[Self, DiagId]:
        """Append a diagnostic unless `discard_errors` suppresses it.

        # upstream: Mojo/lib/MojoParser/InferenceState.cpp:OptionalDiag
        """
        if self.discard_errors:
            return (self.copy(), DiagId.INVALID)
        var out = self.copy()
        var d = diag^
        var assigned: DiagId
        if d.id.is_valid():
            assigned = d.id
            if d.id.raw >= out.next_diag_id:
                out.next_diag_id = d.id.raw + UInt32(1)
        else:
            assigned = DiagId(out.next_diag_id)
            out.next_diag_id += UInt32(1)
            d.id = assigned
        out.diagnostics = self.diagnostics.push(d^)
        out.diag_ids = self.diag_ids.push(assigned)
        return (out^, assigned)

    def with_error(
        self,
        code: StaticString,
        message: String,
        span: TextSpan = TextSpan.unknown(),
        depends_on_indeterminate: Bool = False,
    ) -> Tuple[Self, DiagId]:
        """Record an error diagnostic on a new state copy.

        # upstream: Mojo/lib/MojoParser/InferenceState.cpp:OptionalDiag
        """
        if self.discard_errors:
            return (self.copy(), DiagId.INVALID)
        if depends_on_indeterminate:
            return (self.copy(), DiagId.INVALID)
        return self.with_diagnostic(
            Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                String(code),
                message,
                span,
                depends_on_indeterminate=False,
            )
        )

    def with_fuel(self, fuel: FuelCounter) -> Self:
        var out = self.copy()
        out.fuel = fuel
        return out^

    def consume_fuel(
        self,
        amount: UInt32 = UInt32(1),
        span: TextSpan = TextSpan.unknown(),
        context: StaticString = "parameter inference",
    ) -> Tuple[Self, Bool, DiagId]:
        """Consume `amount` units of fuel; emit `E_FUEL_EXHAUSTED` on depletion."""
        var res = self.fuel.consume(amount)
        if res[1]:
            var out = self.copy()
            out.fuel = res[0]
            return (out^, True, DiagId.INVALID)
        var depleted = self.copy()
        depleted.fuel = res[0]
        depleted.has_indeterminate = True
        depleted.indeterminate_reason = IndeterminateReason.FUEL_EXHAUSTED
        var err_res = depleted.with_error(
            E_FUEL_EXHAUSTED,
            String(
                t"inference fuel exhausted ({self.fuel.limit}) during {context}"
            ),
            span,
            depends_on_indeterminate=False,
        )
        return (err_res[0].copy(), False, err_res[1])

    # upstream: Mojo/lib/MojoParser/InferenceState.h:DepthAwareEvaluator::enterSignatureScope
    def enter_signature_scope(self) -> Self:
        var out = self.copy()
        out.scope_depth = self.scope_depth + UInt32(1)
        return out^

    # upstream: Mojo/lib/MojoParser/InferenceState.h:DepthAwareEvaluator::enterDeclScope
    def enter_decl_scope(self) -> Self:
        var out = self.copy()
        out.scope_depth = UInt32(0)
        return out^

    def at_scope_depth(self, depth: UInt32) -> Self:
        var out = self.copy()
        out.scope_depth = depth
        return out^

    def with_implicit_conversion(self, weight: UInt32 = UInt32(2)) -> Self:
        """Increment `num_implicit_conversions` (1 for literal, 2 for general).

        # upstream: Mojo/lib/MojoParser/InferenceState.h:numImplicitConversions
        """
        var out = self.copy()
        out.num_implicit_conversions = self.num_implicit_conversions + weight
        return out^

    def with_mismatched_convention(self, weight: UInt32 = UInt32(1)) -> Self:
        """Increment `num_mismatched_conventions`.

        # upstream: Mojo/lib/MojoParser/ParamInf.h:numMismatchedConventions
        """
        var out = self.copy()
        out.num_mismatched_conventions = (
            self.num_mismatched_conventions + weight
        )
        return out^

    def with_vararg_argument(self, flag: Bool = True) -> Self:
        """Record whether a non-empty variadic argument was passed.

        # upstream: Mojo/lib/MojoParser/ParamInf.h:passesVarArgArgument
        """
        var out = self.copy()
        out.passes_vararg_argument = flag
        return out^

    def with_discharged_constraint(
        self, idx: UInt32, discharged: Bool = True
    ) -> Self:
        var out = self.copy()
        out.discharged_constraints = self.discharged_constraints.insert(
            idx, discharged
        )
        return out^

    def with_active_key(self, key: UInt64) -> Self:
        var out = self.copy()
        out.active_keys = self.active_keys.insert(key, True)
        return out^

    def without_active_key(self, key: UInt64) -> Self:
        var out = self.copy()
        out.active_keys = self.active_keys.remove(key)
        return out^

    def with_discard_errors(self, discard: Bool) -> Self:
        var out = self.copy()
        out.discard_errors = discard
        return out^

    def with_binding_kind(self, kind: ParamListBindingKind) -> Self:
        var out = self.copy()
        out.binding_kind = kind
        return out^

    def with_struct_mode(self, enabled: Bool) -> Self:
        var out = self.copy()
        out.is_infer_for_struct = enabled
        return out^

    def with_indeterminate(self, reason: IndeterminateReason) -> Self:
        var out = self.copy()
        out.has_indeterminate = True
        if out.indeterminate_reason.is_none():
            out.indeterminate_reason = reason
        return out^

    def with_decl_id(self, decl_id: DeclId) -> Self:
        var out = self.copy()
        out.decl_id = decl_id
        return out^


struct TrialResult(Copyable, Movable):
    """Result of an immutable speculative inference step."""

    var state: InferenceState
    var diags: List[Diagnostic]
    var outcome: MatchOutcome

    def __init__(
        out self,
        var state: InferenceState,
        var diags: List[Diagnostic],
        var outcome: MatchOutcome,
    ):
        self.state = state^
        self.diags = diags^
        self.outcome = outcome^

    @staticmethod
    def matched(var state: InferenceState) -> Self:
        return Self(state^, List[Diagnostic](), MatchOutcome.matched())

    @always_inline
    def is_matched(self) -> Bool:
        return self.outcome.is_matched()

    @always_inline
    def is_mismatch(self) -> Bool:
        return self.outcome.is_mismatch()

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.outcome.is_indeterminate()


# upstream: Mojo/lib/MojoParser/InferenceState.h:VerifiedParamBindings
struct VerifiedParamBindings(Copyable, Movable):
    """Verified immutable parameter bindings produced by `infer_call_params`."""

    var bindings: PersistentMap[SymId, ParamBinding]
    var bindings_by_index: PersistentMap[UInt32, ParamBinding]
    var param_count: UInt32
    var discharged_constraints: PersistentMap[UInt32, Bool]
    var deferred: PersistentVec[DeferredObligation]
    var is_valid: Bool
    var is_indeterminate: Bool
    var indeterminate_reason: IndeterminateReason
    var num_implicit_conversions: UInt32
    var num_mismatched_conventions: UInt32
    var passes_vararg_argument: Bool

    def __init__(
        out self,
        bindings: PersistentMap[SymId, ParamBinding] = PersistentMap[
            SymId, ParamBinding
        ](),
        bindings_by_index: PersistentMap[UInt32, ParamBinding] = PersistentMap[
            UInt32, ParamBinding
        ](),
        param_count: UInt32 = UInt32(0),
        discharged_constraints: PersistentMap[UInt32, Bool] = PersistentMap[
            UInt32, Bool
        ](),
        deferred: PersistentVec[DeferredObligation] = PersistentVec[
            DeferredObligation
        ](),
        is_valid: Bool = False,
        is_indeterminate: Bool = False,
        indeterminate_reason: IndeterminateReason = IndeterminateReason.NONE,
        num_implicit_conversions: UInt32 = UInt32(0),
        num_mismatched_conventions: UInt32 = UInt32(0),
        passes_vararg_argument: Bool = False,
    ):
        self.bindings = bindings
        self.bindings_by_index = bindings_by_index
        self.param_count = param_count
        self.discharged_constraints = discharged_constraints
        self.deferred = deferred
        self.is_valid = is_valid
        self.is_indeterminate = is_indeterminate
        self.indeterminate_reason = indeterminate_reason
        self.num_implicit_conversions = num_implicit_conversions
        self.num_mismatched_conventions = num_mismatched_conventions
        self.passes_vararg_argument = passes_vararg_argument

    @staticmethod
    def from_state(
        state: InferenceState,
        param_count: UInt32,
        is_valid: Bool,
        is_indeterminate: Bool = False,
        indeterminate_reason: IndeterminateReason = IndeterminateReason.NONE,
    ) -> Self:
        return Self(
            bindings=state.bindings,
            bindings_by_index=state.bindings_by_index,
            param_count=param_count,
            discharged_constraints=state.discharged_constraints,
            deferred=state.deferred,
            is_valid=is_valid,
            is_indeterminate=is_indeterminate,
            indeterminate_reason=indeterminate_reason,
            num_implicit_conversions=state.num_implicit_conversions,
            num_mismatched_conventions=state.num_mismatched_conventions,
            passes_vararg_argument=state.passes_vararg_argument,
        )

    def lookup_name(self, name: SymId) -> Optional[ParamBinding]:
        return self.bindings.get(name)

    def lookup_index(self, idx: UInt32) -> Optional[ParamBinding]:
        return self.bindings_by_index.get(idx)

    def is_fully_bound(self) -> Bool:
        if not self.is_valid:
            return False
        for i in range(Int(self.param_count)):
            if case .some(b) = self.bindings_by_index.get(UInt32(i)):
                if not b.is_bound:
                    return False
            else:
                return False
        return True

    def dense_binding_types(self) -> List[TypeId]:
        var out = List[TypeId](capacity=Int(self.param_count))
        for i in range(Int(self.param_count)):
            if case .some(b) = self.bindings_by_index.get(UInt32(i)):
                if b.is_bound:
                    out.append(b.type_id)
                else:
                    out.append(TypeId.INVALID)
            else:
                out.append(TypeId.INVALID)
        return out^

    def dense_binding_exprs(self) -> List[ParamExprId]:
        var out = List[ParamExprId](capacity=Int(self.param_count))
        for i in range(Int(self.param_count)):
            if case .some(b) = self.bindings_by_index.get(UInt32(i)):
                if b.is_bound:
                    out.append(b.value_expr)
                else:
                    out.append(ParamExprId.INVALID)
            else:
                out.append(ParamExprId.INVALID)
        return out^
