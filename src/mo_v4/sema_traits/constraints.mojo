"""`where` clause and trait-bound constraint solving for `mo_v4.sema_traits`.

Ports upstream `Constraints.cpp` verbatim:
- `prove_constraint` (assumptions, `cond(c, t, e)`, short-circuit `and`/`or`/`not`)
- `check_where_clause` / `check_all_constraints`
- `satisfies_trait_bound`
- `attach_constraint_notes` / `emit_constraint_inconclusive_note`
- `build_branch_assumption` / `de_short_circuit_cond`
- `get_trait_bound_from_assumptions` / `attr_conforms_to_trait_under_assumptions`

Never silently drops unknown symbolic parameters — always returns
`ConformanceResult.indeterminate(IndeterminateReason.SYMBOLIC_PARAM, ...)`.

# upstream: Mojo/lib/MojoParser/Constraints.cpp
# upstream: Mojo/lib/MojoParser/Traits.cpp
"""

from std.collections import List, Optional

from mo_v4.base import DeclId, IndeterminateReason, TypeId
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_infer import InferenceState
from mo_v4.sig import TraitBoundSig, WhereClauseSig

from .conformance import (
    ConformanceResult,
    _append_unique,
    _conforms_by_name_impl,
    _eval_simple_comparison,
    _find_top_level_char,
    _find_top_level_keyword,
    _is_ident_char,
    _parse_int_literal,
    _split_top_level_char,
    _split_trait_composition,
    _starts_with,
    _strip_outer_parens,
    _substitute_param_name,
    _trim,
    _unquote_string_literal,
    conforms,
    is_subtrait_by_name,
)


# ===-----------------------------------------------------------------------===#
# Constraint / TraitBound models
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Signatures.h:ParsedConstraint
struct WhereClause(Copyable, Movable):
    """Structured `where` constraint with optional `else "..."` message."""

    var raw_text: String
    var message: String
    var is_negated: Bool
    var is_conforms_to: Bool
    var subject_name: String
    var trait_name: String
    var subject_type_id: TypeId
    var trait_type_id: TypeId
    var subject_decl: DeclId
    var trait_decl: DeclId

    def __init__(
        out self,
        raw_text: String,
        message: String = "",
        is_negated: Bool = False,
        is_conforms_to: Bool = False,
        subject_name: String = "",
        trait_name: String = "",
        subject_type_id: TypeId = TypeId.INVALID,
        trait_type_id: TypeId = TypeId.INVALID,
        subject_decl: DeclId = DeclId.INVALID,
        trait_decl: DeclId = DeclId.INVALID,
    ):
        self.raw_text = raw_text
        self.message = message
        self.is_negated = is_negated
        self.is_conforms_to = is_conforms_to
        self.subject_name = subject_name
        self.trait_name = trait_name
        self.subject_type_id = subject_type_id
        self.trait_type_id = trait_type_id
        self.subject_decl = subject_decl
        self.trait_decl = trait_decl

    def __init__(out self, *, copy: Self):
        self.raw_text = copy.raw_text
        self.message = copy.message
        self.is_negated = copy.is_negated
        self.is_conforms_to = copy.is_conforms_to
        self.subject_name = copy.subject_name
        self.trait_name = copy.trait_name
        self.subject_type_id = copy.subject_type_id
        self.trait_type_id = copy.trait_type_id
        self.subject_decl = copy.subject_decl
        self.trait_decl = copy.trait_decl

    @staticmethod
    def from_sig(sig: WhereClauseSig) -> Self:
        var parsed = parse_where_clause(sig.text, sig.message)
        if sig.is_conforms_to and not parsed.is_conforms_to:
            parsed.is_conforms_to = True
            parsed.subject_name = sig.subject_name
            parsed.trait_name = sig.trait_name
        return parsed^

    @staticmethod
    def conforms_to(
        subject_name: String,
        trait_name: String,
        message: String = "",
        is_negated: Bool = False,
    ) -> Self:
        var prefix = String("not ") if is_negated else String("")
        return Self(
            raw_text=String(prefix, "conforms_to(", subject_name, ", ", trait_name, ")"),
            message=message,
            is_negated=is_negated,
            is_conforms_to=True,
            subject_name=subject_name,
            trait_name=trait_name,
        )


struct TraitBound(Copyable, Movable):
    """Trait bound attached to a generic parameter, alias, or existential."""

    var text: String
    var trait_type_id: TypeId
    var trait_decl: DeclId
    var is_negated: Bool
    var else_message: String

    def __init__(
        out self,
        text: String,
        trait_type_id: TypeId = TypeId.INVALID,
        trait_decl: DeclId = DeclId.INVALID,
        is_negated: Bool = False,
        else_message: String = "",
    ):
        self.text = text
        self.trait_type_id = trait_type_id
        self.trait_decl = trait_decl
        self.is_negated = is_negated
        self.else_message = else_message

    def __init__(out self, *, copy: Self):
        self.text = copy.text
        self.trait_type_id = copy.trait_type_id
        self.trait_decl = copy.trait_decl
        self.is_negated = copy.is_negated
        self.else_message = copy.else_message

    @staticmethod
    def from_sig(sig: TraitBoundSig) -> Self:
        return Self(
            text=sig.name,
            trait_type_id=sig.type_id,
            trait_decl=sig.trait_decl,
        )


# ===-----------------------------------------------------------------------===#
# Constraint parsing & rewriting helpers
# ===-----------------------------------------------------------------------===#


def parse_where_clause(raw_text: String, message: String = "") -> WhereClause:
    """Parse a raw `where` clause text (including optional trailing `else "..."`)."""
    var s = _trim(raw_text)
    var msg = message
    var else_pos = _find_top_level_keyword(s, "else")
    if else_pos >= 0:
        var mraw = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[else_pos + 4 :]))
        if msg.byte_length() == 0:
            msg = _unquote_string_literal(mraw)
        var _t1 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:else_pos]))
        s = _t1^
    var orig = s
    s = _strip_outer_parens(s)

    var is_neg = False
    var inner = s
    if _starts_with(inner, "not ") or _starts_with(inner, "not\t"):
        is_neg = True
        inner = _strip_outer_parens(
            String(StringSpan(unsafe_from_utf8=inner.as_bytes()[3:]))
        )

    if _starts_with(inner, "conforms_to"):
        var lp = _find_top_level_char(inner, UInt8(ord("(")))
        var rp = _find_top_level_char(inner, UInt8(ord(")")))
        if lp >= 0 and rp > lp:
            var body = _trim(
                StringSpan(unsafe_from_utf8=inner.as_bytes()[lp + 1 : rp])
            )
            var args = _split_top_level_char(body, UInt8(ord(",")))
            if len(args) == 2:
                return WhereClause(
                    raw_text=orig,
                    message=msg,
                    is_negated=is_neg,
                    is_conforms_to=True,
                    subject_name=_trim(args[0]),
                    trait_name=_trim(args[1]),
                )

    return WhereClause(raw_text=orig, message=msg, is_negated=is_neg)


def _looks_like_non_builtin_call(raw: String) -> Bool:
    """Detect calls like `foo(T)` (excluding `conforms_to` and `cond`)."""
    var s = _strip_outer_parens(raw)
    var lp = _find_top_level_char(s, UInt8(ord("(")))
    if lp <= 0:
        return False
    var b = s.as_bytes()
    var rp = _find_top_level_char(s, UInt8(ord(")")))
    if rp != len(b) - 1:
        return False
    var head = _trim(StringSpan(unsafe_from_utf8=b[:lp]))
    if head == "conforms_to" or head == "cond":
        return False
    var hb = head.as_bytes()
    if len(hb) == 0:
        return False
    for i in range(len(hb)):
        if not _is_ident_char(hb[i]) and hb[i] != UInt8(ord(".")):
            return False
    return True


def _extract_cond_arms(raw: String) -> Optional[Tuple[String, String, String]]:
    """Recognize `cond(c, then_expr, else_expr)` (`Constraints.cpp:100-122`)."""
    var s = _strip_outer_parens(raw)
    if not _starts_with(s, "cond"):
        return None
    var lp = _find_top_level_char(s, UInt8(ord("(")))
    var rp = _find_top_level_char(s, UInt8(ord(")")))
    if lp != 4 or rp != len(s.as_bytes()) - 1:
        return None
    var inner = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[lp + 1 : rp]))
    var args = _split_top_level_char(inner, UInt8(ord(",")))
    if len(args) != 3:
        return None
    return Optional((_trim(args[0]), _trim(args[1]), _trim(args[2])))


# upstream: Mojo/lib/MojoParser/Constraints.cpp:deShortCircuitCond
def de_short_circuit_cond(raw: String) -> String:
    """Rewrite `cond(a, b, a)` -> `a and b` and `cond(a, a, b)` -> `a or b`."""
    var arms_opt = _extract_cond_arms(raw)
    if not arms_opt:
        return raw
    var arms = arms_opt.value()
    var c = _strip_outer_parens(arms[0])
    var t = _strip_outer_parens(arms[1])
    var e = _strip_outer_parens(arms[2])
    if c == e:
        var rt = de_short_circuit_cond(t)
        var re = de_short_circuit_cond(e)
        return String("(", re, " and ", rt, ")")
    if c == t:
        var rt = de_short_circuit_cond(t)
        var re = de_short_circuit_cond(e)
        return String("(", rt, " or ", re, ")")
    return raw


# upstream: Mojo/lib/MojoParser/Constraints.cpp:buildBranchAssumption
def build_branch_assumption(
    cond_text: String, invert_condition: Bool, message: String = ""
) -> WhereClause:
    """Build a scope assumption from a branch condition (`comptime if` / `if`)."""
    var rewritten = de_short_circuit_cond(cond_text)
    if invert_condition:
        rewritten = String("not (", rewritten, ")")
    return parse_where_clause(rewritten, message)


# ===-----------------------------------------------------------------------===#
# Diagnostic note helpers (`Constraints.cpp:43-90`)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Constraints.cpp:attachConstraintNotes
def attach_constraint_notes(
    result: ConformanceResult, kind: String = ""
) -> List[String]:
    """Format diagnostic notes mirroring upstream `attachConstraintNotes`."""
    var out = List[String]()
    var label = kind
    if label.byte_length() == 0:
        if result.is_does_not_conform():
            label = String("failed")
        elif result.is_indeterminate():
            label = String("unproven")
        else:
            return out^
    if len(result.notes) > 0:
        for i in range(len(result.notes)):
            out.append(result.notes[i])
        return out^
    if result.reason.byte_length() > 0:
        out.append(String(label, " constraint: ", result.reason))
    return out^


# upstream: Mojo/lib/MojoParser/Constraints.cpp:emitConstraintInconclusive
def emit_constraint_inconclusive_note(clause: WhereClause) -> String:
    """Build the upstream-style inconclusive note explaining what evidence is needed."""
    var note = String(
        "constraint needs evidence for ", clause.raw_text
    )
    if clause.message.byte_length() > 0:
        note.write(": ", clause.message)
    if _looks_like_non_builtin_call(clause.raw_text):
        note.write(" (cannot evaluate call to non-builtin function)")
    return note^


# ===-----------------------------------------------------------------------===#
# Assumption-based trait bound extraction (`Traits.cpp:1439`)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Traits.cpp:getTraitBoundFromAssumptions
def get_trait_bound_from_assumptions(
    type_name: String, assumptions: List[WhereClause]
) -> List[String]:
    """Collect all trait names implied for `type_name` by `conforms_to(...)` assumptions."""
    var target = _trim(type_name)
    var out = List[String]()
    for i in range(len(assumptions)):
        var a = assumptions[i].copy()
        if a.is_negated or not a.is_conforms_to:
            continue
        if a.subject_name == target and a.trait_name.byte_length() > 0:
            var parts = _split_trait_composition(a.trait_name)
            for j in range(len(parts)):
                _append_unique(out, _trim(parts[j]))
    return out^


def _assumption_texts(assumptions: List[WhereClause]) -> List[String]:
    var out = List[String](capacity=len(assumptions))
    for i in range(len(assumptions)):
        var t = _trim(assumptions[i].raw_text)
        if t.byte_length() > 0:
            out.append(t^)
    return out^


# ===-----------------------------------------------------------------------===#
# Core prover (`Constraints.cpp:124-234`)
# ===-----------------------------------------------------------------------===#


def _is_proposition_implied(
    prop_text: String, assumptions: List[WhereClause]
) -> Optional[ConformanceResult]:
    var p = _strip_outer_parens(prop_text)
    for i in range(len(assumptions)):
        var a = _strip_outer_parens(assumptions[i].raw_text)
        if a == p:
            return Optional(ConformanceResult.conforms())
        if _starts_with(a, "not ") or _starts_with(a, "not\t"):
            var inner = _strip_outer_parens(
                String(StringSpan(unsafe_from_utf8=a.as_bytes()[3:]))
            )
            if inner == p:
                return Optional(
                    ConformanceResult.does_not_conform(
                        String("constraint '", p, "' contradicted by '", a, "'")
                    )
                )
        if _starts_with(p, "not ") or _starts_with(p, "not\t"):
            var inner_p = _strip_outer_parens(
                String(StringSpan(unsafe_from_utf8=p.as_bytes()[3:]))
            )
            if a == inner_p:
                return Optional(
                    ConformanceResult.does_not_conform(
                        String("constraint '", p, "' contradicted by '", a, "'")
                    )
                )
    return None


# upstream: Mojo/lib/MojoParser/Constraints.cpp:proveConstraint
def _prove_proposition(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    state: InferenceState,
    raw_prop: String,
    message: String,
    assumptions: List[WhereClause],
    mut visited: List[String],
) -> ConformanceResult:
    var s = _strip_outer_parens(de_short_circuit_cond(raw_prop))
    if s.byte_length() == 0 or s == "True":
        return ConformanceResult.conforms()
    if s == "False":
        var msg = message if message.byte_length() > 0 else String(
            "constraint evaluated to False"
        )
        return ConformanceResult.does_not_conform(msg)

    # 1. Direct implication / contradiction from scope assumptions.
    var implied = _is_proposition_implied(s, assumptions)
    if implied:
        var r = implied.value().copy()
        if r.is_does_not_conform() and message.byte_length() > 0:
            return ConformanceResult.does_not_conform(message).with_note(r.reason)
        return r^

    # 2. Conditional arm selection (`Constraints.cpp:131-137`).
    var cond_arms = _extract_cond_arms(s)
    if cond_arms:
        var arms = cond_arms.value()
        var cond_r = _prove_proposition(
            ctx, scope, state, arms[0], "", assumptions, visited
        )
        if cond_r.is_conforms():
            return _prove_proposition(
                ctx, scope, state, arms[1], message, assumptions, visited
            )
        if cond_r.is_does_not_conform():
            return _prove_proposition(
                ctx, scope, state, arms[2], message, assumptions, visited
            )
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            String("unproven conditional constraint: ", s),
        )

    # 3. Short-circuit `or` (`Constraints.cpp:141-153`).
    var or_pos = _find_top_level_keyword(s, "or")
    if or_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:or_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[or_pos + 2 :]))
        var lr = _prove_proposition(
            ctx, scope, state, lhs, message, assumptions, visited
        )
        if lr.is_conforms():
            return lr^
        var rr = _prove_proposition(
            ctx, scope, state, rhs, message, assumptions, visited
        )
        if rr.is_conforms():
            return rr^
        if lr.is_indeterminate() or rr.is_indeterminate():
            return ConformanceResult.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM,
                String("unproven constraint: ", s),
            )
        return lr.conjoin(rr)

    # 4. Short-circuit `and` (`Constraints.cpp:141-153`).
    var and_pos = _find_top_level_keyword(s, "and")
    if and_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:and_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[and_pos + 3 :]))
        var lr = _prove_proposition(
            ctx, scope, state, lhs, message, assumptions, visited
        )
        if lr.is_does_not_conform():
            return lr^
        var rr = _prove_proposition(
            ctx, scope, state, rhs, message, assumptions, visited
        )
        return lr.conjoin(rr)

    # 5. Logical negation `not <expr>`.
    if _starts_with(s, "not ") or _starts_with(s, "not\t"):
        var inner = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[3:]))
        var ir = _prove_proposition(
            ctx, scope, state, inner, "", assumptions, visited
        )
        if ir.is_conforms():
            var msg = message if message.byte_length() > 0 else String(
                "constraint '", s, "' evaluated to False"
            )
            return ConformanceResult.does_not_conform(msg)
        if ir.is_does_not_conform():
            return ConformanceResult.conforms()
        return ir^

    # 6. `conforms_to(T, Trait)`.
    var parsed = parse_where_clause(s, message)
    if parsed.is_conforms_to:
        var atexts = _assumption_texts(assumptions)
        var subj = _substitute_param_name(ctx, state, parsed.subject_name)
        var tr = _substitute_param_name(ctx, state, parsed.trait_name)
        var cr = _conforms_by_name_impl(
            ctx, scope, subj, tr, state, atexts, visited
        )
        if cr.is_does_not_conform() and message.byte_length() > 0:
            return ConformanceResult.does_not_conform(message).with_note(cr.reason)
        if cr.is_indeterminate() and message.byte_length() > 0:
            return cr.with_note(
                String("unproven constraint: ", s, ": ", message)
            )
        return cr^

    # 7. Constant / symbolic comparisons (`==`, `!=`, `<=`, `>=`, `<`, `>`).
    var cmp_opt = _eval_simple_comparison(ctx, state, s, message)
    if cmp_opt:
        return cmp_opt.value().copy()

    # 8. Non-builtin function call -> `INDETERMINATE(UNSUPPORTED_OP)` (`Constraints.cpp:80-86`).
    if _looks_like_non_builtin_call(s):
        return ConformanceResult.indeterminate(
            IndeterminateReason.UNSUPPORTED_OP,
            String("cannot evaluate call to non-builtin function in '", s, "'"),
        )

    # 9. Bare identifier bound via `InferenceState` (e.g. `where Flag`).
    var sym_val = _substitute_param_name(ctx, state, s)
    if sym_val == "True":
        return ConformanceResult.conforms()
    if sym_val == "False":
        var msg = message if message.byte_length() > 0 else String(
            "constraint '", s, "' evaluated to False"
        )
        return ConformanceResult.does_not_conform(msg)
    if _parse_int_literal(sym_val):
        if _parse_int_literal(sym_val).value() != 0:
            return ConformanceResult.conforms()
        var msg = message if message.byte_length() > 0 else String(
            "constraint '", s, "' evaluated to False"
        )
        return ConformanceResult.does_not_conform(msg)

    # Never silently pass or fail unknown symbolic parameters.
    return ConformanceResult.indeterminate(
        IndeterminateReason.SYMBOLIC_PARAM,
        String("unproven symbolic constraint: ", s),
    )


# ===-----------------------------------------------------------------------===#
# Public `where` & Trait-Bound Checking API
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Constraints.cpp:canDischargeConstraintsInScope
def check_where_clause(
    mut ctx: ResolverContext,
    state: InferenceState,
    clause: WhereClause,
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    assumptions: List[WhereClause] = List[WhereClause](),
) -> ConformanceResult:
    """Evaluate a single `where` clause under `state` and optional scope `assumptions`."""
    var visited = List[String]()
    # Fast path when direct `DeclId` or `TypeId` handles are attached.
    if (
        clause.is_conforms_to
        and clause.subject_decl.is_valid()
        and clause.trait_decl.is_valid()
        and len(assumptions) == 0
    ):
        var res = conforms(ctx, clause.subject_decl, clause.trait_decl)
        if clause.is_negated:
            if res.is_conforms():
                var msg = clause.message if clause.message.byte_length() > 0 else String(
                    "constraint '", clause.raw_text, "' evaluated to False"
                )
                return ConformanceResult.does_not_conform(msg)
            if res.is_does_not_conform():
                return ConformanceResult.conforms()
            return res^
        if res.is_does_not_conform() and clause.message.byte_length() > 0:
            return ConformanceResult.does_not_conform(clause.message).with_note(
                res.reason
            )
        return res^

    if (
        clause.is_conforms_to
        and clause.subject_type_id.is_valid()
        and clause.trait_type_id.is_valid()
        and len(assumptions) == 0
    ):
        var res = conforms(ctx, clause.subject_type_id, clause.trait_type_id)
        if clause.is_negated:
            if res.is_conforms():
                var msg = clause.message if clause.message.byte_length() > 0 else String(
                    "constraint '", clause.raw_text, "' evaluated to False"
                )
                return ConformanceResult.does_not_conform(msg)
            if res.is_does_not_conform():
                return ConformanceResult.conforms()
            return res^
        if res.is_does_not_conform() and clause.message.byte_length() > 0:
            return ConformanceResult.does_not_conform(clause.message).with_note(
                res.reason
            )
        return res^

    var prop_text = clause.raw_text
    if clause.is_conforms_to and prop_text.byte_length() == 0:
        prop_text = String(
            "not " if clause.is_negated else "",
            "conforms_to(",
            clause.subject_name,
            ", ",
            clause.trait_name,
            ")",
        )
    return _prove_proposition(
        ctx, scope, state, prop_text, clause.message, assumptions, visited
    )


def check_where_clause(
    mut ctx: ResolverContext,
    state: InferenceState,
    clause_text: String,
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    message: String = "",
    assumptions: List[WhereClause] = List[WhereClause](),
) -> ConformanceResult:
    """Convenience overload parsing `clause_text` into a `WhereClause` first."""
    return check_where_clause(
        ctx, state, parse_where_clause(clause_text, message), scope, assumptions
    )


# upstream: Mojo/lib/MojoParser/Traits.cpp:IREmitter::emitMetaTypeToTraitConversion
def satisfies_trait_bound(
    mut ctx: ResolverContext,
    state: InferenceState,
    type_id: TypeId,
    bound: TraitBound,
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    assumptions: List[WhereClause] = List[WhereClause](),
) -> ConformanceResult:
    """Check whether `type_id` satisfies `bound` under `state` and `assumptions`."""
    var res: ConformanceResult
    if type_id.is_valid() and bound.trait_type_id.is_valid() and len(assumptions) == 0:
        res = conforms(ctx, type_id, bound.trait_type_id)
    else:
        var type_name = String("")
        if ctx.state.base_image and type_id.is_valid():
            type_name = ctx.state.base_image.value().format_type(type_id.raw)
        if type_name.byte_length() == 0:
            return ConformanceResult.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM,
                String("symbolic or unknown type id for bound '", bound.text, "'"),
            )
        var atexts = _assumption_texts(assumptions)
        var visited = List[String]()
        res = _conforms_by_name_impl(
            ctx, scope, type_name, bound.text, state, atexts, visited
        )

    if bound.is_negated:
        if res.is_conforms():
            var msg = bound.else_message if bound.else_message.byte_length() > 0 else String(
                "type violates negated bound 'not ", bound.text, "'"
            )
            return ConformanceResult.does_not_conform(msg)
        if res.is_does_not_conform():
            return ConformanceResult.conforms()
        return res^
    if res.is_does_not_conform() and bound.else_message.byte_length() > 0:
        return ConformanceResult.does_not_conform(bound.else_message).with_note(
            res.reason
        )
    return res^


def satisfies_trait_bound_by_name(
    mut ctx: ResolverContext,
    state: InferenceState,
    scope: ModuleScope,
    type_name: String,
    bound: TraitBound,
    assumptions: List[WhereClause] = List[WhereClause](),
) -> ConformanceResult:
    """Check whether `type_name` satisfies `bound` (supports `A & B`, `Some[T]`, `not T`)."""
    var resolved_type = _substitute_param_name(ctx, state, type_name)
    var atexts = _assumption_texts(assumptions)
    var visited = List[String]()
    var res = _conforms_by_name_impl(
        ctx, scope, resolved_type, bound.text, state, atexts, visited
    )
    if bound.is_negated:
        if res.is_conforms():
            var msg = bound.else_message if bound.else_message.byte_length() > 0 else String(
                "'", resolved_type, "' violates negated bound 'not ", bound.text, "'"
            )
            return ConformanceResult.does_not_conform(msg)
        if res.is_does_not_conform():
            return ConformanceResult.conforms()
        return res^
    if res.is_does_not_conform() and bound.else_message.byte_length() > 0:
        return ConformanceResult.does_not_conform(bound.else_message).with_note(
            res.reason
        )
    return res^


# upstream: Mojo/lib/MojoParser/Constraints.cpp:canDischargeConstraintsInScope
def check_all_constraints(
    mut ctx: ResolverContext,
    state: InferenceState,
    clauses: List[WhereClause],
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    assumptions: List[WhereClause] = List[WhereClause](),
) -> ConformanceResult:
    """Evaluate every clause in `clauses`; `DOES_NOT_CONFORM` dominates `INDETERMINATE` dominates `CONFORMS`."""
    if len(clauses) == 0:
        return ConformanceResult.conforms()

    var agg = ConformanceResult.conforms()
    var fail_notes = List[String]()
    var unproven_notes = List[String]()

    for i in range(len(clauses)):
        var cr = check_where_clause(ctx, state, clauses[i], scope, assumptions)
        if cr.is_conforms():
            continue
        if cr.is_does_not_conform():
            var note = String(
                "constraint '", clauses[i].raw_text, "' evaluated to False"
            )
            if clauses[i].message.byte_length() > 0:
                note.write(": ", clauses[i].message)
            elif cr.reason.byte_length() > 0:
                note.write(": ", cr.reason)
            _append_unique(fail_notes, note)
            agg = agg.conjoin(cr)
        else:
            var note = emit_constraint_inconclusive_note(clauses[i])
            _append_unique(unproven_notes, note)
            agg = agg.conjoin(cr)

    if agg.is_does_not_conform():
        var msg = agg.reason
        if msg.byte_length() == 0 and len(fail_notes) > 0:
            msg = fail_notes[0]
        return ConformanceResult.does_not_conform_with_notes(msg, fail_notes^)
    if agg.is_indeterminate():
        var msg = agg.reason
        if msg.byte_length() == 0 and len(unproven_notes) > 0:
            msg = unproven_notes[0]
        return ConformanceResult.indeterminate_with_notes(
            agg.indeterminate_reason, msg, unproven_notes^
        )
    return ConformanceResult.conforms()


# upstream: Mojo/lib/MojoParser/Constraints.cpp:attrConformsToTraitUnderAssumptions
def attr_conforms_to_trait_under_assumptions(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    type_name: String,
    expected_trait: String,
    state: InferenceState,
    assumptions: List[WhereClause],
) -> Bool:
    """Return `True` if `type_name` conforms to `expected_trait` directly or via `assumptions`."""
    var atexts = _assumption_texts(assumptions)
    var visited = List[String]()
    if _conforms_by_name_impl(
        ctx, scope, type_name, expected_trait, state, atexts, visited
    ).is_conforms():
        return True
    var implied_bounds = get_trait_bound_from_assumptions(type_name, assumptions)
    for i in range(len(implied_bounds)):
        if is_subtrait_by_name(ctx, scope, implied_bounds[i], expected_trait):
            return True
    return False
