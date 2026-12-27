"""Overload candidate evaluation and resolution for `mo_v4.sema_overload`.

1:1 port of upstream `Mojo/lib/MojoParser/OverloadSet.cpp` and
`OverloadSet.h`.

Speculative candidate trials run strictly against an immutable
`InferenceState` (structurally shared via `mo_v4.base.PersistentMap`).
Winners return their branched state; losers are simply dropped with zero undo
logs and zero global side effects.

# upstream: Mojo/lib/MojoParser/OverloadSet.cpp
# upstream: Mojo/lib/MojoParser/OverloadSet.h
"""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    DiagId,
    DiagNote,
    Diagnostic,
    IndeterminateReason,
    Severity,
    StringInterner,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    CoreTypeKind,
    CoreTypeStore,
    ERROR_TYPE_ID,
    ParamExprId,
    ParamExprStore,
)
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_infer import (
    InferenceState,
    MatchOutcome,
    ParamBinding,
    ParamBindingKind,
    bind_param,
    lookup_param,
    match_param_type,
    specialize_type,
)
from mo_v4.sema_traits import (
    ConformanceResult,
    TraitBound,
    WhereClause,
    check_where_clause,
    format_where_proposition_for_diag,
    satisfies_trait_bound,
)
from mo_v4.sig import DeclSignature, ParamSig, PassingKind, VariadicKind

from .fitness import (
    FitnessValidity,
    IMPLICIT_CONVERSION_WEIGHT_EMPTY_VARARG,
    IMPLICIT_CONVERSION_WEIGHT_EXACT,
    IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE,
    IMPLICIT_CONVERSION_WEIGHT_NONMAT_SELF,
    IMPLICIT_CONVERSION_WEIGHT_NORMAL,
    NAME_CONV_EXACT,
    NAME_CONV_INDETERMINATE,
    NAME_CONV_NEVER,
    NAME_CONV_REJECT,
    NAME_CONV_ZERO_COST_ALIAS,
    OverloadFitness,
    classify_builtin_conversion_names,
    convention_mismatch_penalty,
    format_wrong_type_diag,
    is_implicit_conversion_ctor_allowed,
    is_nonmaterializable_conversion,
    is_optional_type_name,
    is_pointer_type_name,
    is_span_type_name,
    is_symbolic_type_expr,
    name_conv_weight,
    strip_type_params,
    unwrap_alias_type,
)
from .operands import (
    ASSIGN_DEFAULT,
    ASSIGN_UNSPECIFIED,
    ASSIGN_VARIADIC,
    CallOperand,
    CallSyntax,
    OperandAssignment,
    match_call_operands,
)


# ===-----------------------------------------------------------------------===#
# OverloadCandidate
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:isNeverCallableSynthesizedCandidate
struct OverloadCandidate(Copyable, Movable):
    """Single declaration candidate inside an `OverloadSet`."""

    var decl_id: DeclId
    var signature: DeclSignature
    var is_static: Bool
    var is_implicit: Bool
    var is_deprecated_implicit: Bool
    var is_never_callable_synthetic: Bool
    var has_unprovable_where: Bool
    var unprovable_reason: IndeterminateReason
    var unprovable_description: String
    var param_sym_ids: List[SymId]
    var implicit_convertible_from: List[TypeId]
    var arg_implicit_from: List[Tuple[Int, TypeId]]
    var decl_span: TextSpan
    # Extra convention penalty for stripped `self` (e.g. +2 for copying out of a
    # non-default address space, `ParamInf.cpp:1769-1774`).
    var extra_convention_penalty: Int

    def __init__(
        out self,
        var signature: DeclSignature,
        decl_id: DeclId = DeclId.INVALID,
        is_static: Bool = False,
        is_implicit: Bool = False,
        is_deprecated_implicit: Bool = False,
        is_never_callable_synthetic: Bool = False,
        has_unprovable_where: Bool = False,
        unprovable_reason: IndeterminateReason = IndeterminateReason.NONE,
        unprovable_description: String = "",
        param_sym_ids: List[SymId] = List[SymId](),
        implicit_convertible_from: List[TypeId] = List[TypeId](),
        arg_implicit_from: List[Tuple[Int, TypeId]] = List[Tuple[Int, TypeId]](),
        decl_span: TextSpan = TextSpan(),
        extra_convention_penalty: Int = 0,
    ):
        var eff_decl = decl_id if decl_id.is_valid() else signature.decl_id
        self.decl_id = eff_decl
        self.is_static = is_static or signature.is_static
        self.is_implicit = is_implicit or signature.is_implicit_conversion
        self.is_deprecated_implicit = is_deprecated_implicit
        self.is_never_callable_synthetic = is_never_callable_synthetic
        self.has_unprovable_where = has_unprovable_where
        self.unprovable_reason = unprovable_reason
        self.unprovable_description = unprovable_description
        self.param_sym_ids = param_sym_ids.copy()
        self.implicit_convertible_from = implicit_convertible_from.copy()
        self.arg_implicit_from = arg_implicit_from.copy()
        self.decl_span = decl_span.copy()
        self.extra_convention_penalty = extra_convention_penalty
        self.signature = signature^

    def __init__(out self, *, copy: Self):
        self.decl_id = copy.decl_id
        self.signature = copy.signature.copy()
        self.is_static = copy.is_static
        self.is_implicit = copy.is_implicit
        self.is_deprecated_implicit = copy.is_deprecated_implicit
        self.is_never_callable_synthetic = copy.is_never_callable_synthetic
        self.has_unprovable_where = copy.has_unprovable_where
        self.unprovable_reason = copy.unprovable_reason
        self.unprovable_description = copy.unprovable_description
        self.param_sym_ids = copy.param_sym_ids.copy()
        self.implicit_convertible_from = copy.implicit_convertible_from.copy()
        self.arg_implicit_from = copy.arg_implicit_from.copy()
        self.decl_span = copy.decl_span.copy()
        self.extra_convention_penalty = copy.extra_convention_penalty


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:isNeverCallableSynthesizedCandidate
@always_inline
def is_never_callable_synthesized_candidate(
    candidate: OverloadCandidate,
) -> Bool:
    """Return True if a synthesized candidate has an unsatisfiable where clause."""
    return candidate.is_never_callable_synthetic


# ===-----------------------------------------------------------------------===#
# CandidateResult & OverloadResolution
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:filterDecls
struct CandidateResult(Copyable, Movable):
    """Outcome of speculatively evaluating one candidate against an immutable `InferenceState`."""

    var decl_id: DeclId
    var callee_name: String
    var fitness: OverloadFitness
    var state: InferenceState
    var diags: List[Diagnostic]
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var assignment: OperandAssignment
    var is_static: Bool
    var is_implicit: Bool
    var return_type_id: TypeId
    var candidate_decl_span: TextSpan
    var unprovable_clauses: List[WhereClause]

    def __init__(
        out self,
        decl_id: DeclId,
        var fitness: OverloadFitness,
        var state: InferenceState,
        var diags: List[Diagnostic],
        status: AnalysisStatus,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        var assignment: OperandAssignment = OperandAssignment(),
        is_static: Bool = False,
        is_implicit: Bool = False,
        return_type_id: TypeId = TypeId.INVALID,
        callee_name: String = "",
        candidate_decl_span: TextSpan = TextSpan(),
        unprovable_clauses: List[WhereClause] = List[WhereClause](),
    ):
        self.decl_id = decl_id
        self.callee_name = callee_name
        self.fitness = fitness^
        self.state = state^
        self.diags = diags^
        self.status = status
        self.reason = reason
        self.assignment = assignment^
        self.is_static = is_static
        self.is_implicit = is_implicit
        self.return_type_id = return_type_id
        self.candidate_decl_span = candidate_decl_span.copy()
        self.unprovable_clauses = unprovable_clauses.copy()

    def __init__(out self, *, copy: Self):
        self.decl_id = copy.decl_id
        self.callee_name = copy.callee_name
        self.fitness = copy.fitness.copy()
        self.state = copy.state.copy()
        self.diags = copy.diags.copy()
        self.status = copy.status
        self.reason = copy.reason
        self.assignment = copy.assignment.copy()
        self.is_static = copy.is_static
        self.is_implicit = copy.is_implicit
        self.return_type_id = copy.return_type_id
        self.candidate_decl_span = copy.candidate_decl_span.copy()
        self.unprovable_clauses = copy.unprovable_clauses.copy()

    @always_inline
    def is_viable(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE

    @always_inline
    def is_failed(self) -> Bool:
        return self.status == AnalysisStatus.FAILED


@fieldwise_init
struct OverloadResolutionKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Discriminant for `OverloadResolution`."""

    var code: UInt8

    comptime SELECTED = Self(0)
    comptime AMBIGUOUS = Self(1)
    comptime NO_VIABLE = Self(2)
    comptime INDETERMINATE = Self(3)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "selected"
        if self.code == 1:
            return "ambiguous"
        if self.code == 2:
            return "no_viable"
        if self.code == 3:
            return "indeterminate"
        return "no_viable"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:OverloadSet::filterDecls
struct OverloadResolution(Copyable, Movable):
    """Final result of resolving an overload set against a call site."""

    var kind: OverloadResolutionKind
    var selected: Optional[CandidateResult]
    var candidates: List[CandidateResult]
    var indeterminate_reason: IndeterminateReason
    var diags: List[Diagnostic]

    def __init__(
        out self,
        kind: OverloadResolutionKind,
        var selected: Optional[CandidateResult],
        var candidates: List[CandidateResult],
        indeterminate_reason: IndeterminateReason,
        var diags: List[Diagnostic],
    ):
        self.kind = kind
        self.selected = selected^
        self.candidates = candidates^
        self.indeterminate_reason = indeterminate_reason
        self.diags = diags^

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.selected = copy.selected.copy()
        self.candidates = copy.candidates.copy()
        self.indeterminate_reason = copy.indeterminate_reason
        self.diags = copy.diags.copy()

    @staticmethod
    def make_selected(var winner: CandidateResult) -> Self:
        return Self(
            OverloadResolutionKind.SELECTED,
            Optional[CandidateResult](winner^),
            List[CandidateResult](),
            IndeterminateReason.NONE,
            List[Diagnostic](),
        )

    @staticmethod
    def make_ambiguous(
        var tied: List[CandidateResult],
        var diags: List[Diagnostic],
    ) -> Self:
        return Self(
            OverloadResolutionKind.AMBIGUOUS,
            None,
            tied^,
            IndeterminateReason.NONE,
            diags^,
        )

    @staticmethod
    def make_no_viable(
        var rejected: List[CandidateResult],
        var diags: List[Diagnostic],
    ) -> Self:
        return Self(
            OverloadResolutionKind.NO_VIABLE,
            None,
            rejected^,
            IndeterminateReason.NONE,
            diags^,
        )

    @staticmethod
    def make_indeterminate(
        reason: IndeterminateReason,
        var candidates: List[CandidateResult],
        var diags: List[Diagnostic],
    ) -> Self:
        return Self(
            OverloadResolutionKind.INDETERMINATE,
            None,
            candidates^,
            reason,
            diags^,
        )

    @always_inline
    def is_selected(self) -> Bool:
        return self.kind == OverloadResolutionKind.SELECTED

    @always_inline
    def is_ambiguous(self) -> Bool:
        return self.kind == OverloadResolutionKind.AMBIGUOUS

    @always_inline
    def is_no_viable(self) -> Bool:
        return self.kind == OverloadResolutionKind.NO_VIABLE

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.kind == OverloadResolutionKind.INDETERMINATE

    def selected_decl(self) -> DeclId:
        if case .some(ref w) = self.selected:
            return w.decl_id
        return DeclId.INVALID

    def selected_return_type(self) -> TypeId:
        if case .some(ref w) = self.selected:
            return w.return_type_id
        return TypeId.INVALID


# ===-----------------------------------------------------------------------===#
# Candidate trial helpers
# ===-----------------------------------------------------------------------===#


def _param_sym_for_index(
    candidate: OverloadCandidate,
    idx: Int,
    mut strings: StringInterner,
) -> SymId:
    if idx < len(candidate.param_sym_ids) and candidate.param_sym_ids[idx].is_valid():
        return candidate.param_sym_ids[idx]
    return strings.intern(candidate.signature.params[idx].name)


def _types_match_direct(
    types: CoreTypeStore,
    lhs: TypeId,
    rhs: TypeId,
) -> Bool:
    if lhs == rhs:
        return True
    var lu = unwrap_alias_type(types, lhs)
    var ru = unwrap_alias_type(types, rhs)
    if lu == ru:
        return True
    var lr = types.get(lu)
    var rr = types.get(ru)
    if lr.kind != rr.kind:
        return False
    if lr.kind == CoreTypeKind.INT or lr.kind == CoreTypeKind.FLOAT:
        return lr.aux == rr.aux and lr.flags == rr.flags
    if lr.kind == CoreTypeKind.STRUCT or lr.kind == CoreTypeKind.TRAIT:
        if lr.decl_id != rr.decl_id or lr.child_count != rr.child_count:
            return False
        var lc = types.get_children(lu)
        var rc = types.get_children(ru)
        for i in range(len(lc)):
            if not _types_match_direct(types, lc[i], rc[i]):
                return False
        return True
    return False


def _allows_explicit_implicit_conversion(
    candidate: OverloadCandidate,
    arg_idx: Int,
    operand_type: TypeId,
    expected_type: TypeId,
    types: CoreTypeStore,
) -> Bool:
    """Check whether candidate metadata declares an implicit conversion from `operand_type`."""
    for i in range(len(candidate.implicit_convertible_from)):
        if _types_match_direct(
            types, candidate.implicit_convertible_from[i], operand_type
        ):
            return True
    for i in range(len(candidate.arg_implicit_from)):
        if candidate.arg_implicit_from[i][0] == arg_idx and _types_match_direct(
            types, candidate.arg_implicit_from[i][1], operand_type
        ):
            return True
    return False


def _is_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _mentions_candidate_param(
    type_name: String, params: List[ParamSig]
) -> Bool:
    """Return True if `type_name` references any generic parameter declared on `params`."""
    if len(params) == 0 or type_name.byte_length() == 0:
        return False
    var bs = type_name.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        if not _is_ident_byte(bs[i]):
            i += 1
            continue
        var preceded_by_dot = i > 0 and bs[i - 1] == UInt8(ord("."))
        var start = i
        while i < n and _is_ident_byte(bs[i]):
            i += 1
        if preceded_by_dot:
            continue
        var tok = String(type_name[byte=start:i])
        for p_idx in range(len(params)):
            if params[p_idx].name.byte_length() > 0 and tok == params[p_idx].name:
                return True
    return False


def _should_treat_name_indeterminate(
    src_name: String,
    dst_name: String,
    expected_ty: TypeId,
    types: CoreTypeStore,
    params: List[ParamSig],
) -> Bool:
    """Only treat `NAME_CONV_INDETERMINATE` as inconclusive for symbolic/generic patterns.

    Prevents unrelated nominal structs (e.g. `Int` vs `CustomStruct`) from tying
    with concrete exact overloads when `candidate.implicit_convertible_from` is empty.
    """
    var src_base = strip_type_params(src_name)
    var dst_base = strip_type_params(dst_name)
    if src_base == dst_base:
        return True
    if is_symbolic_type_expr(src_name) or is_symbolic_type_expr(dst_name):
        return True
    if dst_base == "Some" or dst_base == "Variant":
        return True
    if is_pointer_type_name(src_base) and is_pointer_type_name(dst_base):
        return True
    if (
        types.get(expected_ty).kind == CoreTypeKind.STRUCT
        and _mentions_candidate_param(dst_name, params)
    ):
        return True
    if src_base == "SIMD" or src_base == "Scalar" or dst_base == "SIMD" or dst_base == "Scalar":
        return True
    if is_optional_type_name(src_base) or is_optional_type_name(dst_base):
        return True
    if (
        src_base == "List"
        or src_base == "Array"
        or is_span_type_name(src_base)
    ) and is_span_type_name(dst_base):
        return True
    return False


def _make_failed_result(
    candidate: OverloadCandidate,
    var base_state: InferenceState,
    var diag: Diagnostic,
    var assignment: OperandAssignment = OperandAssignment(),
) -> CandidateResult:
    var diags = List[Diagnostic]()
    diags.append(diag.copy())
    return CandidateResult(
        decl_id=candidate.decl_id,
        fitness=OverloadFitness.invalid(diag),
        state=base_state^,
        diags=diags^,
        status=AnalysisStatus.FAILED,
        reason=IndeterminateReason.NONE,
        assignment=assignment^,
        is_static=candidate.is_static,
        is_implicit=candidate.is_implicit,
        return_type_id=TypeId.INVALID,
        callee_name=candidate.signature.name,
    )


def _format_type_or_fallback(
    ty: TypeId,
    fallback_name: String,
    types: CoreTypeStore,
    strings: StringInterner,
) -> String:
    if ty.is_valid() and not types.is_error(ty):
        return types.format_type(ty, strings)
    if fallback_name.byte_length() > 0:
        return fallback_name
    return String("<unknown>")


def _count_candidate_param_bindings(
    candidate: OverloadCandidate,
    trial_state: InferenceState,
    base_state: InferenceState,
) -> Int:
    """Mirror `OverloadFitness.cpp:250` (`paramBindings.size()`)."""
    var count = len(candidate.signature.params)
    # If the caller pre-populated extra bindings in `trial_state` beyond `base_state`,
    # count any newly bound params as well.
    if count == 0:
        var diff = len(trial_state.bindings_by_index) - len(
            base_state.bindings_by_index
        )
        if diff > 0:
            return diff
    return count


def _strip_ref_prefix_overload(raw: String) -> String:
    """Strip leading `ref[...] ` or `ref ` qualifier from a return type name."""
    var s = raw.strip()
    var bs = s.as_bytes()
    if (
        len(bs) >= 4
        and bs[0] == UInt8(ord("r"))
        and bs[1] == UInt8(ord("e"))
        and bs[2] == UInt8(ord("f"))
    ):
        var j = 3
        while j < len(bs) and (
            bs[j] == UInt8(ord(" ")) or bs[j] == UInt8(ord("\t"))
        ):
            j += 1
        if j < len(bs) and bs[j] == UInt8(ord("[")):
            var nest = 0
            for i in range(j, len(bs)):
                if bs[i] == UInt8(ord("[")):
                    nest += 1
                elif bs[i] == UInt8(ord("]")):
                    nest -= 1
                    if nest == 0:
                        var rest = String(s[byte = i + 1 : len(bs)]).strip()
                        if rest.byte_length() > 0:
                            return String(rest)
                        break
        elif j > 3 and j < len(bs):
            var rest = String(s[byte = j : len(bs)]).strip()
            if rest.byte_length() > 0:
                return String(rest)
    return String(s)


def _evaluate_candidate_impl(
    candidate: OverloadCandidate,
    operands: List[CallOperand],
    base_state: InferenceState,
    mut types: CoreTypeStore,
    mut params: ParamExprStore,
    mut strings: StringInterner,
    call_span: TextSpan,
    syntax: CallSyntax,
    explicit_type_args: List[TypeId],
    has_self_operand: Bool,
) -> CandidateResult:
    """Core immutable-state candidate evaluation shared by standalone and resolver entrypoints."""
    # Never mutate `base_state`: O(1) structurally shared branch.
    var trial_state = base_state.copy()
    var base_diag_idx = base_state.diag_count()

    # Step 1: Implicit conversions may only use constructors marked `@implicit`.
    # upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:294-307
    if not is_implicit_conversion_ctor_allowed(
        syntax == CallSyntax.IMPLICIT_CONVERT, candidate.is_implicit
    ):
        var src_name = String("<value>")
        if len(operands) > 0:
            src_name = _format_type_or_fallback(
                operands[0].type_id, String(""), types, strings
            )
        var dst_name = _strip_ref_prefix_overload(candidate.signature.return_type)
        if dst_name.byte_length() == 0:
            dst_name = candidate.signature.owner_name
        if dst_name.byte_length() == 0:
            dst_name = candidate.signature.name
        var diag = Diagnostic(
            DiagId.INVALID,
            Severity.ERROR,
            String("E_IMPLICIT_CONVERT"),
            String(
                t"cannot implicitly convert '{src_name}' value to '{dst_name}'"
            ),
            call_span,
        )
        return _make_failed_result(candidate, base_state.copy(), diag^)

    # Step 2: Match operands against signature `ArgSig` list (`CallOperands::assignToPogs`).
    # upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:409-411
    var needs_interner = False
    for oi in range(len(operands)):
        if Bool(operands[oi].name) and operands[oi].name_str.byte_length() == 0:
            needs_interner = True
            break
    var opt_strings: Optional[StringInterner] = None
    if needs_interner:
        opt_strings = Optional[StringInterner](strings.copy())
    var assignment = match_call_operands(
        candidate.signature.args,
        operands,
        call_span,
        syntax=syntax,
        is_static_method=candidate.is_static,
        has_self_operand=has_self_operand,
        is_parameter_list=False,
        strings=opt_strings,
    )
    if not assignment.ok:
        var err_diag = (
            assignment.error_diag.value().copy()
            if Bool(assignment.error_diag)
            else Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                String("E_NO_MATCHING_CALL"),
                String(
                    t"invalid call to '{candidate.signature.name}': operand"
                    t" mismatch"
                ),
                call_span,
            )
        )
        return _make_failed_result(
            candidate, base_state.copy(), err_diag^, assignment^
        )

    # Step 3: Bind explicit type arguments (`foo[Int](...)`).
    var num_params = len(candidate.signature.params)
    for p_idx in range(len(explicit_type_args)):
        if p_idx >= num_params:
            break
        var p_sym = _param_sym_for_index(candidate, p_idx, strings)
        var bind_res = bind_param(
            trial_state,
            UInt32(p_idx),
            p_sym,
            ParamBindingKind.TYPE_PARAM,
            ParamExprId.INVALID,
            explicit_type_args[p_idx],
            types,
            strings,
            span=call_span,
        )
        trial_state = bind_res.state.copy()
        if bind_res.is_mismatch():
            var b_diag = (
                bind_res.diags[0].copy()
                if len(bind_res.diags) > 0
                else Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_PARAM_CONFLICT"),
                    String(
                        t"invalid explicit parameter binding for"
                        t" '{candidate.signature.name}'"
                    ),
                    call_span,
                )
            )
            return _make_failed_result(
                candidate, base_state.copy(), b_diag^, assignment^
            )
        if bind_res.is_indeterminate():
            trial_state = trial_state.with_indeterminate(
                bind_res.outcome.reason
            )

    # Step 4: Match each assigned runtime argument type against its expected `ArgSig.type_id`.
    # upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:415-435
    var allow_implicit = syntax.allows_implicit_conversions()
    var num_implicit_conversions = 0
    var passes_var_arg = False
    var num_mismatched_conventions = candidate.extra_convention_penalty
    if candidate.extra_convention_penalty > 0:
        trial_state = trial_state.with_mismatched_convention(
            UInt32(candidate.extra_convention_penalty)
        )
    var is_inconclusive = False
    var inc_reason = IndeterminateReason.NONE
    var inc_desc = String("")

    for arg_idx in range(len(candidate.signature.args)):
        ref arg = candidate.signature.args[arg_idx]
        var mapped = assignment.arg_to_operand[arg_idx]

        if mapped == ASSIGN_UNSPECIFIED or mapped == ASSIGN_DEFAULT:
            continue

        # Handle variadic ranking metrics verbatim per `ParamInf.cpp:2030-2038`.
        if mapped == ASSIGN_VARIADIC:
            var is_kw = arg.variadic_kind == VariadicKind.KW_VARARG
            var var_count = (
                len(assignment.kw_variadic_idxs)
                if is_kw
                else len(assignment.pos_variadic_idxs)
            )
            if var_count > 0:
                passes_var_arg = True
                trial_state = trial_state.with_vararg_argument(True)
            else:
                num_implicit_conversions += (
                    IMPLICIT_CONVERSION_WEIGHT_EMPTY_VARARG
                )
                trial_state = trial_state.with_implicit_conversion(
                    UInt32(IMPLICIT_CONVERSION_WEIGHT_EMPTY_VARARG)
                )

            # Check each variadic element against the variadic element type if known.
            if arg.type_id.is_valid():
                for v_i in range(var_count):
                    var op_idx = (
                        assignment.kw_variadic_idxs[v_i]
                        if is_kw
                        else assignment.pos_variadic_idxs[v_i]
                    )
                    ref op = operands[op_idx]
                    if not op.type_id.is_valid() or types.is_error(op.type_id):
                        is_inconclusive = True
                        inc_reason = IndeterminateReason.UPSTREAM_ERROR
                        continue
                    var match_res = match_param_type(
                        trial_state,
                        op.type_id,
                        arg.type_id,
                        types,
                        params,
                        strings,
                        allow_implicit_conversions=False,
                        materialize_literals=False,
                        span=op.span,
                    )
                    trial_state = match_res.state.copy()
                    if match_res.is_indeterminate():
                        is_inconclusive = True
                        inc_reason = match_res.outcome.reason
                        continue
                    if match_res.is_mismatch():
                        if is_nonmaterializable_conversion(
                            types, op.type_id, arg.type_id, strings
                        ):
                            num_implicit_conversions += (
                                IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE
                            )
                            trial_state = trial_state.with_implicit_conversion(
                                UInt32(
                                    IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE
                                )
                            )
                        elif allow_implicit and _allows_explicit_implicit_conversion(
                            candidate, arg_idx, op.type_id, arg.type_id, types
                        ):
                            num_implicit_conversions += (
                                IMPLICIT_CONVERSION_WEIGHT_NORMAL
                            )
                            trial_state = trial_state.with_implicit_conversion(
                                UInt32(IMPLICIT_CONVERSION_WEIGHT_NORMAL)
                            )
                        else:
                            var src_s = _format_type_or_fallback(
                                op.type_id, String(""), types, strings
                            )
                            var dst_s = _format_type_or_fallback(
                                arg.type_id, arg.type_name, types, strings
                            )
                            var ncode = classify_builtin_conversion_names(
                                src_s, dst_s
                            )
                            var nweight = name_conv_weight(ncode)
                            if (
                                nweight >= 0
                                and (
                                    allow_implicit
                                    or nweight
                                    < IMPLICIT_CONVERSION_WEIGHT_NORMAL
                                )
                            ):
                                if nweight > 0:
                                    num_implicit_conversions += nweight
                                    trial_state = (
                                        trial_state.with_implicit_conversion(
                                            UInt32(nweight)
                                        )
                                    )
                            elif (
                                ncode == NAME_CONV_INDETERMINATE
                                and _should_treat_name_indeterminate(
                                    src_s,
                                    dst_s,
                                    arg.type_id,
                                    types,
                                    candidate.signature.params,
                                )
                            ):
                                is_inconclusive = True
                                inc_reason = IndeterminateReason.SYMBOLIC_PARAM
                            elif (
                                types.get(arg.type_id).kind
                                == CoreTypeKind.STRUCT
                                and _mentions_candidate_param(
                                    dst_s, candidate.signature.params
                                )
                            ):
                                is_inconclusive = True
                                inc_reason = IndeterminateReason.SYMBOLIC_PARAM
                            else:
                                var diag = format_wrong_type_diag(
                                    arg.name,
                                    src_s,
                                    dst_s,
                                    syntax == CallSyntax.IMPLICIT_CONVERT,
                                    False,
                                    op.span,
                                )
                                return _make_failed_result(
                                    candidate,
                                    base_state.copy(),
                                    diag^,
                                    assignment^,
                                )
            continue

        # Single non-variadic argument match.
        ref op = operands[mapped]
        var expected_ty = arg.type_id
        var actual_ty = op.type_id

        # Guard upstream error types to prevent cascading false rejections.
        # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:1314
        if actual_ty.is_valid() and types.is_error(actual_ty):
            is_inconclusive = True
            inc_reason = IndeterminateReason.UPSTREAM_ERROR
            continue

        var exact_type_match = False
        if not expected_ty.is_valid() or not actual_ty.is_valid():
            is_inconclusive = True
            if inc_reason == IndeterminateReason.NONE:
                inc_reason = IndeterminateReason.UPSTREAM_ERROR
        else:
            exact_type_match = True
            var match_res = match_param_type(
                trial_state,
                actual_ty,
                expected_ty,
                types,
                params,
                strings,
                allow_implicit_conversions=False,
                materialize_literals=False,
                span=op.span,
            )
            trial_state = match_res.state.copy()
            if match_res.is_indeterminate():
                is_inconclusive = True
                inc_reason = match_res.outcome.reason
                exact_type_match = False
            elif match_res.is_mismatch():
                exact_type_match = False
                if is_nonmaterializable_conversion(
                    types, actual_ty, expected_ty, strings
                ):
                    var w = (
                        IMPLICIT_CONVERSION_WEIGHT_NONMAT_SELF
                        if arg.is_self
                        else IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE
                    )
                    num_implicit_conversions += w
                    trial_state = trial_state.with_implicit_conversion(UInt32(w))
                elif allow_implicit and _allows_explicit_implicit_conversion(
                    candidate, arg_idx, actual_ty, expected_ty, types
                ):
                    num_implicit_conversions += IMPLICIT_CONVERSION_WEIGHT_NORMAL
                    trial_state = trial_state.with_implicit_conversion(
                        UInt32(IMPLICIT_CONVERSION_WEIGHT_NORMAL)
                    )
                else:
                    var src_s = _format_type_or_fallback(
                        actual_ty, String(""), types, strings
                    )
                    var dst_s = _format_type_or_fallback(
                        expected_ty, arg.type_name, types, strings
                    )
                    var ncode = classify_builtin_conversion_names(src_s, dst_s)
                    var nweight = name_conv_weight(ncode)
                    if (
                        nweight >= 0
                        and (
                            allow_implicit
                            or nweight < IMPLICIT_CONVERSION_WEIGHT_NORMAL
                        )
                    ):
                        if (
                            ncode == NAME_CONV_EXACT
                            or ncode == NAME_CONV_ZERO_COST_ALIAS
                            or ncode == NAME_CONV_NEVER
                        ):
                            exact_type_match = True
                        else:
                            var w = (
                                IMPLICIT_CONVERSION_WEIGHT_NONMAT_SELF
                                if (
                                    arg.is_self
                                    and nweight
                                    == IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE
                                )
                                else nweight
                            )
                            num_implicit_conversions += w
                            trial_state = trial_state.with_implicit_conversion(
                                UInt32(w)
                            )
                    elif (
                        ncode == NAME_CONV_INDETERMINATE
                        and _should_treat_name_indeterminate(
                            src_s,
                            dst_s,
                            expected_ty,
                            types,
                            candidate.signature.params,
                        )
                    ):
                        is_inconclusive = True
                        inc_reason = IndeterminateReason.SYMBOLIC_PARAM
                    elif (
                        types.get(expected_ty).kind == CoreTypeKind.STRUCT
                        and _mentions_candidate_param(
                            dst_s, candidate.signature.params
                        )
                    ):
                        is_inconclusive = True
                        inc_reason = IndeterminateReason.SYMBOLIC_PARAM
                    else:
                        var is_meta = (
                            types.get(actual_ty).kind == CoreTypeKind.META_TYPE
                        )
                        var diag = format_wrong_type_diag(
                            arg.name,
                            src_s,
                            dst_s,
                            syntax == CallSyntax.IMPLICIT_CONVERT,
                            is_meta,
                            op.span,
                        )
                        return _make_failed_result(
                            candidate, base_state.copy(), diag^, assignment^
                        )

        # Apply exact upstream convention mismatch penalty (`ParamInf.cpp:1765-1797`).
        var conv_pen = convention_mismatch_penalty(
            arg.convention,
            op.is_rvalue,
            op.is_mvalue,
            exact_type_match,
            op.is_register_passable,
            op.copies_addr_space,
        )
        if conv_pen > 0:
            num_mismatched_conventions += conv_pen
            trial_state = trial_state.with_mismatched_convention(UInt32(conv_pen))

    # Step 5: Check parameter trait bounds & `where` clauses.
    if candidate.has_unprovable_where:
        is_inconclusive = True
        inc_reason = (
            candidate.unprovable_reason
            if not candidate.unprovable_reason.is_none()
            else IndeterminateReason.SYMBOLIC_PARAM
        )
        inc_desc = candidate.unprovable_description

    # Check if inference itself ran out of fuel or flagged indeterminacy.
    if trial_state.has_indeterminate:
        is_inconclusive = True
        if inc_reason.is_none():
            inc_reason = trial_state.indeterminate_reason

    # Step 6: Compute fitness & specialize return type in `trial_state`.
    var num_bindings = _count_candidate_param_bindings(
        candidate, trial_state, base_state
    )
    var ret_ty = candidate.signature.return_type_id
    if ret_ty.is_valid():
        var spec = specialize_type(
            trial_state, ret_ty, types, params, call_span
        )
        trial_state = spec.state.copy()
        if spec.is_indeterminate():
            is_inconclusive = True
            if inc_reason.is_none():
                inc_reason = spec.reason
        else:
            ret_ty = spec.type_id

    var collected_diags = trial_state.collect_diags_since(base_diag_idx)
    if is_inconclusive:
        var fitness = OverloadFitness.constraint_inconclusive(
            reason=inc_reason,
            description=inc_desc,
            num_implicit_conversions=num_implicit_conversions,
            passes_var_arg_argument=passes_var_arg,
            num_mismatched_conventions=num_mismatched_conventions,
            num_param_bindings=num_bindings,
            operands_needing_origin=assignment.needs_origin_idxs,
        )
        return CandidateResult(
            decl_id=candidate.decl_id,
            fitness=fitness^,
            state=trial_state^,
            diags=collected_diags^,
            status=AnalysisStatus.INDETERMINATE,
            reason=inc_reason,
            assignment=assignment^,
            is_static=candidate.is_static,
            is_implicit=candidate.is_implicit,
            return_type_id=ret_ty,
            callee_name=candidate.signature.name,
        )

    var fitness = OverloadFitness.valid(
        num_implicit_conversions=num_implicit_conversions,
        passes_var_arg_argument=passes_var_arg,
        num_mismatched_conventions=num_mismatched_conventions,
        num_param_bindings=num_bindings,
        operands_needing_origin=assignment.needs_origin_idxs,
    )
    return CandidateResult(
        decl_id=candidate.decl_id,
        fitness=fitness^,
        state=trial_state^,
        diags=collected_diags^,
        status=AnalysisStatus.KNOWN,
        reason=IndeterminateReason.NONE,
        assignment=assignment^,
        is_static=candidate.is_static,
        is_implicit=candidate.is_implicit,
        return_type_id=ret_ty,
        callee_name=candidate.signature.name,
    )


# ===-----------------------------------------------------------------------===#
# Public API: evaluate_candidate, filter_best_candidates, resolve_overload_set
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::evaluateDirectCall
def evaluate_candidate(
    candidate: OverloadCandidate,
    operands: List[CallOperand],
    base_state: InferenceState,
    mut types: CoreTypeStore,
    mut params: ParamExprStore,
    mut strings: StringInterner,
    call_span: TextSpan = TextSpan(),
    syntax: CallSyntax = CallSyntax.DIRECT_CALL,
    explicit_type_args: List[TypeId] = List[TypeId](),
    has_self_operand: Bool = False,
) -> CandidateResult:
    """Evaluate a single overload candidate purely against an immutable `InferenceState`."""
    return _evaluate_candidate_impl(
        candidate,
        operands,
        base_state,
        types,
        params,
        strings,
        call_span,
        syntax,
        explicit_type_args,
        has_self_operand,
    )


def _apply_trait_and_where_checks(
    candidate: OverloadCandidate,
    base_state: InferenceState,
    mut res: CandidateResult,
    mut ctx: ResolverContext,
    mut strings: StringInterner,
    call_span: TextSpan,
    assumptions: List[WhereClause] = List[WhereClause](),
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
):
    """Evaluate parameter trait bounds and trailing `where` clauses via `mo_v4.sema_traits`."""
    if res.is_failed():
        return
    var is_inc = res.is_indeterminate()
    var inc_reason = res.reason

    # Check parameter trait bounds.
    for p_idx in range(len(candidate.signature.params)):
        ref p = candidate.signature.params[p_idx]
        if len(p.traits) == 0:
            continue
        var p_sym = _param_sym_for_index(candidate, p_idx, strings)
        var bound_opt = lookup_param(res.state, p_sym)
        if case .some(ref binding) = bound_opt:
            if not binding.is_bound or not binding.type_id.is_valid():
                continue
            for t_idx in range(len(p.traits)):
                var tb = TraitBound.from_sig(p.traits[t_idx])
                var conf = satisfies_trait_bound(
                    ctx,
                    res.state,
                    binding.type_id,
                    tb,
                    scope=scope,
                    assumptions=assumptions,
                )
                if conf.is_indeterminate():
                    is_inc = True
                    inc_reason = conf.indeterminate_reason
                elif conf.is_does_not_conform():
                    var diag = Diagnostic(
                        DiagId.INVALID,
                        Severity.ERROR,
                        String("E_TRAIT_CONFORMANCE"),
                        conf.reason,
                        call_span,
                    )
                    res = _make_failed_result(
                        candidate,
                        base_state.copy(),
                        diag^,
                        res.assignment.copy(),
                    )
                    return

    # Check trailing `where` clauses.
    var cand_span = (
        candidate.decl_span.copy()
        if candidate.decl_span.end_byte > candidate.decl_span.start_byte
        else call_span.copy()
    )
    res.candidate_decl_span = cand_span.copy()
    var type_param_names = List[String]()
    for p_i in range(len(candidate.signature.params)):
        ref tp = candidate.signature.params[p_i]
        var tpn = tp.type_name
        if tpn == "AnyType" or tpn == "type_of(AnyType)" or len(tp.traits) > 0:
            type_param_names.append(tp.name)
    for w_idx in range(len(candidate.signature.where_clauses)):
        var wc = WhereClause.from_sig(
            candidate.signature.where_clauses[w_idx]
        )
        var conf = check_where_clause(
            ctx, res.state, wc, scope=scope, assumptions=assumptions
        )
        var wc_span = (
            wc.decl_span.copy()
            if wc.decl_span.end_byte > wc.decl_span.start_byte
            else cand_span.copy()
        )
        if conf.is_indeterminate():
            is_inc = True
            inc_reason = conf.indeterminate_reason
            var wc_inc = wc.copy()
            wc_inc.orig_text = format_where_proposition_for_diag(
                wc.orig_text, type_param_names
            )
            wc_inc.decl_span = wc_span.copy()
            res.unprovable_clauses.append(wc_inc^)
        elif conf.is_does_not_conform():
            var fmt_orig = format_where_proposition_for_diag(
                wc.orig_text, type_param_names
            )
            var wmsg = candidate.signature.where_clauses[w_idx].message
            var note_msg = String(
                "constraint declared here evaluated to False, expected '",
                fmt_orig,
                "'",
            )
            if wmsg.byte_length() > 0:
                note_msg.write(": ", wmsg)
            var notes = List[DiagNote]()
            notes.append(DiagNote(String("function declared here"), cand_span))
            notes.append(DiagNote(note_msg, wc_span))
            var diag = Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                String("E_WHERE_CLAUSE"),
                String("violated constraint"),
                call_span,
                notes,
                custom_else_message=(
                    Optional[String](wmsg)
                    if wmsg.byte_length() > 0
                    else None
                ),
            )
            res = _make_failed_result(
                candidate, base_state.copy(), diag^, res.assignment.copy()
            )
            return

    if is_inc and not res.is_indeterminate():
        res.status = AnalysisStatus.INDETERMINATE
        res.reason = inc_reason
        res.fitness = OverloadFitness.constraint_inconclusive(
            reason=inc_reason,
            description=candidate.unprovable_description,
            num_implicit_conversions=res.fitness.num_implicit_conversions,
            passes_var_arg_argument=res.fitness.passes_var_arg_argument,
            num_mismatched_conventions=res.fitness.num_mismatched_conventions,
            num_param_bindings=res.fitness.num_param_bindings,
            operands_needing_origin=res.fitness.operands_needing_origin,
        )


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::evaluateDirectCall
def evaluate_candidate_with_ctx(
    candidate: OverloadCandidate,
    operands: List[CallOperand],
    base_state: InferenceState,
    mut types: CoreTypeStore,
    mut params: ParamExprStore,
    mut strings: StringInterner,
    mut ctx: ResolverContext,
    call_span: TextSpan = TextSpan(),
    syntax: CallSyntax = CallSyntax.DIRECT_CALL,
    explicit_type_args: List[TypeId] = List[TypeId](),
    has_self_operand: Bool = False,
    assumptions: List[WhereClause] = List[WhereClause](),
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
) -> CandidateResult:
    """Evaluate a candidate with `ResolverContext`-backed trait/where checking."""
    var res = evaluate_candidate(
        candidate,
        operands,
        base_state,
        types,
        params,
        strings,
        call_span=call_span,
        syntax=syntax,
        explicit_type_args=explicit_type_args,
        has_self_operand=has_self_operand,
    )
    _apply_trait_and_where_checks(
        candidate,
        base_state,
        res,
        ctx,
        strings,
        call_span,
        assumptions=assumptions,
        scope=scope,
    )
    return res^


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:filterForBestCandidates
def filter_best_candidates(
    evaluations: List[CandidateResult],
) -> Tuple[List[CandidateResult], Bool]:
    """Filter viable/inconclusive candidates down to those with maximal fitness.

    Tiebreakers verbatim from `OverloadSet.cpp:filterForBestCandidates`:
      - Strictly better `OverloadFitness` clears all prior best candidates
        (including any worse inconclusive candidate!).
      - Non-static methods beat static methods.
      - Explicit (non-`@implicit`) constructors beat `@implicit` constructors.
      - Returns `(best_candidates, has_inconclusive_candidate)`.
    """
    var first_valid = -1
    for i in range(len(evaluations)):
        if evaluations[i].fitness.is_valid_or_inconclusive():
            first_valid = i
            break
    if first_valid < 0:
        return (List[CandidateResult](), False)

    var best = List[CandidateResult]()
    var are_best_static = True
    var are_best_implicit = True
    var has_inconclusive = False
    var best_fitness = evaluations[first_valid].fitness.copy()

    for i in range(first_valid, len(evaluations)):
        ref eval_res = evaluations[i]
        if not eval_res.fitness.is_valid_or_inconclusive():
            continue
        if len(best) > 0 and best_fitness.is_better(eval_res.fitness):
            continue

        if len(best) > 0 and eval_res.fitness.is_better(best_fitness):
            best.clear()
            are_best_static = True
            are_best_implicit = True
            has_inconclusive = False

        # Non-static beats static when fitness is tied.
        if not are_best_static and eval_res.is_static:
            continue
        # Explicit beats @implicit when fitness is tied.
        if not are_best_implicit and eval_res.is_implicit:
            continue

        if are_best_static and not eval_res.is_static:
            best.clear()
            are_best_static = False
            has_inconclusive = False

        if are_best_implicit and not eval_res.is_implicit:
            best.clear()
            are_best_implicit = False
            has_inconclusive = False

        if eval_res.fitness.is_inconclusive():
            has_inconclusive = True

        best_fitness = eval_res.fitness.copy()
        best.append(eval_res.copy())

    return (best^, has_inconclusive)


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:explainInconclusiveCandidates
def _build_inconclusive_diag(
    base_name: String,
    best: List[CandidateResult],
    call_span: TextSpan,
    is_call: Bool = True,
    deferral_attempted: Bool = False,
) -> Diagnostic:
    var num_remaining = len(best)
    var msg = String()
    if num_remaining == 1:
        msg += "invalid "
    else:
        msg += "ambiguous "
    if base_name.byte_length() > 0:
        msg += "call to '" if is_call else "reference to '"
        msg += base_name
        msg += "'"
    else:
        msg += "indirect call" if is_call else "indirect reference"
    msg += ": lacking evidence to "
    msg += "prove correctness" if num_remaining == 1 else "select candidate"

    var min_convs = 0
    if len(best) > 0:
        min_convs = best[0].fitness.num_implicit_conversions // 2
    if min_convs > 0:
        var s = "s" if min_convs != 1 else ""
        msg += String(
            t", each candidate requires {min_convs} implicit conversion{s},"
            t" disambiguate with an explicit cast"
        )

    var notes = List[DiagNote]()
    for i in range(len(best)):
        ref c = best[i]
        var c_span = (
            c.candidate_decl_span.copy()
            if c.candidate_decl_span.end_byte > c.candidate_decl_span.start_byte
            else call_span.copy()
        )
        if c.fitness.is_valid():
            notes.append(
                DiagNote(
                    String(
                        "candidate is valid but cannot be selected until other"
                        " candidates are disproved"
                    ),
                    c_span,
                )
            )
        elif len(c.unprovable_clauses) > 0:
            var hdr_note = (
                String("cannot prove constraint for candidate")
                if len(c.unprovable_clauses) == 1
                else String("cannot prove or disprove constraints for candidate")
            )
            notes.append(DiagNote(hdr_note, c_span))
            for ui in range(len(c.unprovable_clauses)):
                ref uc = c.unprovable_clauses[ui]
                var u_span = (
                    uc.decl_span.copy()
                    if uc.decl_span.end_byte > uc.decl_span.start_byte
                    else c_span.copy()
                )
                var prop = (
                    uc.orig_text
                    if uc.orig_text.byte_length() > 0
                    else uc.raw_text
                )
                var unote = String(
                    "constraint declared here needs evidence for '", prop, "'"
                )
                if uc.message.byte_length() > 0:
                    unote.write(": ", uc.message)
                notes.append(DiagNote(unote, u_span))
        else:
            var desc = (
                c.fitness.unprovable_descriptions[0]
                if len(c.fitness.unprovable_descriptions) > 0
                else String(c.reason.as_str())
            )
            notes.append(
                DiagNote(
                    String(
                        t"cannot prove or disprove constraint for candidate"
                        t" ({desc})"
                    ),
                    c_span,
                )
            )
    var action_note = (
        String(
            "provide evidence for the constraint here to aid in candidate"
            " selection"
        )
        if num_remaining == 1
        else String(
            "provide evidence for or against the constraints here to aid in"
            " candidate selection"
        )
    )
    notes.append(DiagNote(action_note, call_span))
    if deferral_attempted and num_remaining > 1:
        # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:454-460
        notes.append(
            DiagNote(
                String(
                    "body constraints cannot be deferred because more than one"
                    " candidate is inconclusive"
                ),
                call_span,
            )
        )
    return Diagnostic(
        DiagId.INVALID,
        Severity.ERROR,
        String("E_OVERLOAD_INDETERMINATE"),
        msg,
        call_span,
        notes,
        depends_on_indeterminate=True,
    )


def _candidates_are_identical(
    a: OverloadCandidate, b: OverloadCandidate
) -> Bool:
    """Return True if two candidates represent the exact same declaration."""
    if a.decl_id.is_valid() and b.decl_id.is_valid():
        return a.decl_id == b.decl_id
    if a.is_static != b.is_static or a.is_implicit != b.is_implicit:
        return False
    if a.has_unprovable_where != b.has_unprovable_where:
        return False
    if a.signature.name != b.signature.name:
        return False
    if a.signature.owner_name != b.signature.owner_name:
        return False
    if a.signature.raises != b.signature.raises:
        return False
    if a.signature.return_type != b.signature.return_type:
        return False
    if len(a.signature.params) != len(b.signature.params):
        return False
    for i in range(len(a.signature.params)):
        ref pa = a.signature.params[i]
        ref pb = b.signature.params[i]
        if (
            pa.name != pb.name
            or pa.type_name != pb.type_name
            or pa.default_expr != pb.default_expr
            or pa.passing_kind != pb.passing_kind
            or pa.variadic_kind != pb.variadic_kind
            or len(pa.traits) != len(pb.traits)
        ):
            return False
        for ti in range(len(pa.traits)):
            if pa.traits[ti].name != pb.traits[ti].name:
                return False
    if len(a.signature.args) != len(b.signature.args):
        return False
    for i in range(len(a.signature.args)):
        ref aa = a.signature.args[i]
        ref ab = b.signature.args[i]
        if (
            aa.name != ab.name
            or aa.type_name != ab.type_name
            or aa.convention != ab.convention
            or aa.default_expr != ab.default_expr
            or aa.passing_kind != ab.passing_kind
            or aa.variadic_kind != ab.variadic_kind
        ):
            return False
    if len(a.signature.where_clauses) != len(b.signature.where_clauses):
        return False
    for i in range(len(a.signature.where_clauses)):
        if a.signature.where_clauses[i].text != b.signature.where_clauses[i].text:
            return False
    return True


def _deduplicate_candidates(
    candidates: List[OverloadCandidate],
) -> List[OverloadCandidate]:
    """Drop duplicate identical candidates (e.g. re-exports or Pass 1+2 local sigs)."""
    var out = List[OverloadCandidate](capacity=len(candidates))
    for i in range(len(candidates)):
        var dup_idx = -1
        for j in range(len(out)):
            if _candidates_are_identical(out[j], candidates[i]):
                dup_idx = j
                break
        if dup_idx < 0:
            out.append(candidates[i].copy())
        elif not out[dup_idx].decl_id.is_valid() and candidates[i].decl_id.is_valid():
            out[dup_idx] = candidates[i].copy()
    return out^


def _params_sig_equal(a: OverloadCandidate, b: OverloadCandidate) -> Bool:
    if len(a.signature.params) != len(b.signature.params):
        return False
    for i in range(len(a.signature.params)):
        ref pa = a.signature.params[i]
        ref pb = b.signature.params[i]
        if (
            pa.name != pb.name
            or pa.type_name != pb.type_name
            or pa.passing_kind != pb.passing_kind
            or pa.variadic_kind != pb.variadic_kind
        ):
            return False
    return True


def _runtime_args_sig_equal(a: OverloadCandidate, b: OverloadCandidate) -> Bool:
    if len(a.signature.args) != len(b.signature.args):
        return False
    for i in range(len(a.signature.args)):
        ref aa = a.signature.args[i]
        ref ab = b.signature.args[i]
        if (
            aa.type_name != ab.type_name
            or aa.passing_kind != ab.passing_kind
            or aa.variadic_kind != ab.variadic_kind
        ):
            return False
    return True


def _tied_only_on_missing_comptime_params(
    candidates: List[OverloadCandidate],
    evaluations: List[CandidateResult],
    best: List[CandidateResult],
    explicit_type_args_len: Int,
) -> Bool:
    """Return True if tied best candidates have identical runtime args and differ only in omitted `[...]` params."""
    if explicit_type_args_len > 0 or len(best) < 2:
        return False
    var tied_idxs = List[Int](capacity=len(best))
    ref ref_res = best[0]
    for i in range(len(evaluations)):
        ref ev = evaluations[i]
        if (
            ev.fitness == ref_res.fitness
            and ev.is_static == ref_res.is_static
            and ev.is_implicit == ref_res.is_implicit
        ):
            tied_idxs.append(i)
    if len(tied_idxs) < 2:
        return False
    ref first_cand = candidates[tied_idxs[0]]
    if len(first_cand.signature.params) == 0:
        return False
    var params_differ = False
    for k in range(1, len(tied_idxs)):
        ref cur_cand = candidates[tied_idxs[k]]
        if len(cur_cand.signature.params) == 0:
            return False
        if not _runtime_args_sig_equal(first_cand, cur_cand):
            return False
        if not _params_sig_equal(first_cand, cur_cand):
            params_differ = True
    return params_differ


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:filterDecls
def _finalize_overload_resolution(
    base_name: String,
    candidates: List[OverloadCandidate],
    var evaluations: List[CandidateResult],
    call_span: TextSpan,
    syntax: CallSyntax,
    explicit_type_args_len: Int = 0,
    deferral_attempted: Bool = False,
) -> OverloadResolution:
    """Shared final selection, ambiguity, no-viable, and indeterminate logic."""
    var all_invalid = True
    for i in range(len(evaluations)):
        if evaluations[i].fitness.is_valid_or_inconclusive():
            all_invalid = False
            break

    # Case 1: No viable or inconclusive candidates.
    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:814-938
    if all_invalid:
        var real_idxs = List[Int]()
        for i in range(len(candidates)):
            if not is_never_callable_synthesized_candidate(candidates[i]):
                real_idxs.append(i)

        var diags = List[Diagnostic]()
        if len(candidates) == 0 or len(real_idxs) == 0:
            diags.append(
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_NO_MATCHING_CALL"),
                    String(t"invalid call to '{base_name}': no candidates found"),
                    call_span,
                )
            )
            return OverloadResolution.make_no_viable(evaluations^, diags^)

        if len(real_idxs) == 1:
            var idx = real_idxs[0]
            var reason_msg = String("candidate not viable")
            var notes = List[DiagNote]()
            if len(evaluations[idx].diags) > 0:
                reason_msg = evaluations[idx].diags[0].message
                for n_i in range(len(evaluations[idx].diags[0].notes)):
                    notes.append(evaluations[idx].diags[0].notes[n_i].copy())
            var call_label = String(t"call to '{base_name}'")
            if syntax == CallSyntax.TYPE_CALL:
                call_label = String("initialization")
            elif syntax == CallSyntax.IMPLICIT_CONVERT:
                call_label = String("implicit conversion")
            elif syntax == CallSyntax.IMPLICIT_COPY_CTOR:
                call_label = String("implicit copy")
            elif syntax == CallSyntax.IMPLICIT_MOVE_CTOR:
                call_label = String("implicit move")
            diags.append(
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_NO_MATCHING_CALL"),
                    String(t"invalid {call_label}: {reason_msg}"),
                    call_span,
                    notes,
                )
            )
            return OverloadResolution.make_no_viable(evaluations^, diags^)

        var notes = List[DiagNote]()
        for r_i in range(len(real_idxs)):
            var idx = real_idxs[r_i]
            var reason_msg = (
                evaluations[idx].diags[0].message
                if len(evaluations[idx].diags) > 0
                else String("arguments do not match")
            )
            notes.append(
                DiagNote(
                    String(t"candidate not viable: {reason_msg}"),
                    call_span,
                )
            )
        var kind_str = syntax.callee_kind()
        var call_label = String(t"call to '{base_name}'")
        if syntax == CallSyntax.TYPE_CALL:
            call_label = String("initialization")
        elif syntax == CallSyntax.IMPLICIT_CONVERT:
            call_label = String("implicit conversion")
        diags.append(
            Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                String("E_NO_MATCHING_CALL"),
                String(t"no matching {kind_str} in {call_label}"),
                call_span,
                notes,
            )
        )
        return OverloadResolution.make_no_viable(evaluations^, diags^)

    # Case 2: Filter to maximal fitness candidates.
    var filtered = filter_best_candidates(evaluations)
    var best = filtered[0].copy()
    var has_inconclusive = filtered[1]

    # Case 3: Surviving inconclusive candidate with no strictly better concrete match.
    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:959-978
    if has_inconclusive:
        var inc_reason = IndeterminateReason.SYMBOLIC_PARAM
        for i in range(len(best)):
            if best[i].fitness.is_inconclusive():
                inc_reason = best[i].fitness.primary_indeterminate_reason()
                break
        var diags = List[Diagnostic]()
        diags.append(
            _build_inconclusive_diag(
                base_name,
                best,
                call_span,
                deferral_attempted=deferral_attempted,
            )
        )
        return OverloadResolution.make_indeterminate(
            inc_reason, best^, diags^
        )

    # Case 4: Unique winner! Losing trial states are dropped automatically.
    if len(best) == 1:
        var winner = best[0].copy()
        return OverloadResolution.make_selected(winner^)

    # Case 4b: Caller omitted explicit `[...]` comptime arguments and the tied
    # candidates have identical runtime argument shapes while differing only in
    # comptime parameters (e.g. `size_of[T: AnyType]` vs `size_of[dtype: DType]`).
    if _tied_only_on_missing_comptime_params(
        candidates, evaluations, best, explicit_type_args_len
    ):
        var diags = List[Diagnostic]()
        diags.append(_build_inconclusive_diag(base_name, best, call_span))
        return OverloadResolution.make_indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM, best^, diags^
        )

    # Case 5: Ambiguous tie among multiple concrete best candidates.
    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:1060-1074
    var msg = String(t"ambiguous call to '{base_name}'")
    var min_convs = best[0].fitness.num_implicit_conversions // 2
    if min_convs > 0:
        var s = "s" if min_convs != 1 else ""
        msg += String(
            t", each candidate requires {min_convs} implicit conversion{s},"
            t" disambiguate with an explicit cast"
        )
    var notes = List[DiagNote]()
    for _ in range(len(best)):
        notes.append(DiagNote(String("candidate declared here"), call_span))
    var diags = List[Diagnostic]()
    diags.append(
        Diagnostic(
            DiagId.INVALID,
            Severity.ERROR,
            String("E_AMBIGUOUS_CALL"),
            msg,
            call_span,
            notes,
        )
    )
    return OverloadResolution.make_ambiguous(best^, diags^)


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:OverloadSet::filterDecls
def resolve_overload_set(
    base_name: String,
    candidates: List[OverloadCandidate],
    operands: List[CallOperand],
    base_state: InferenceState,
    mut types: CoreTypeStore,
    mut params: ParamExprStore,
    mut strings: StringInterner,
    call_span: TextSpan = TextSpan(),
    syntax: CallSyntax = CallSyntax.DIRECT_CALL,
    explicit_type_args: List[TypeId] = List[TypeId](),
    has_self_operand: Bool = False,
) -> OverloadResolution:
    """Resolve an overload set by running isolated immutable trials per candidate."""
    var dedup = _deduplicate_candidates(candidates)
    var evaluations = List[CandidateResult](capacity=len(dedup))
    for i in range(len(dedup)):
        evaluations.append(
            evaluate_candidate(
                dedup[i],
                operands,
                base_state,
                types,
                params,
                strings,
                call_span=call_span,
                syntax=syntax,
                explicit_type_args=explicit_type_args,
                has_self_operand=has_self_operand,
            )
        )
    return _finalize_overload_resolution(
        base_name,
        dedup,
        evaluations^,
        call_span,
        syntax,
        explicit_type_args_len=len(explicit_type_args),
    )


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:OverloadSet::filterDecls
def resolve_overload_set_with_ctx(
    base_name: String,
    candidates: List[OverloadCandidate],
    operands: List[CallOperand],
    base_state: InferenceState,
    mut types: CoreTypeStore,
    mut params: ParamExprStore,
    mut strings: StringInterner,
    mut ctx: ResolverContext,
    call_span: TextSpan = TextSpan(),
    syntax: CallSyntax = CallSyntax.DIRECT_CALL,
    explicit_type_args: List[TypeId] = List[TypeId](),
    has_self_operand: Bool = False,
    assumptions: List[WhereClause] = List[WhereClause](),
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    deferral_attempted: Bool = False,
) -> OverloadResolution:
    """Resolve an overload set with `ResolverContext`-backed trait/where checking."""
    var dedup = _deduplicate_candidates(candidates)
    var evaluations = List[CandidateResult](capacity=len(dedup))
    for i in range(len(dedup)):
        evaluations.append(
            evaluate_candidate_with_ctx(
                dedup[i],
                operands,
                base_state,
                types,
                params,
                strings,
                ctx,
                call_span=call_span,
                syntax=syntax,
                explicit_type_args=explicit_type_args,
                has_self_operand=has_self_operand,
                assumptions=assumptions,
                scope=scope,
            )
        )
    return _finalize_overload_resolution(
        base_name,
        dedup,
        evaluations^,
        call_span,
        syntax,
        explicit_type_args_len=len(explicit_type_args),
        deferral_attempted=deferral_attempted,
    )
