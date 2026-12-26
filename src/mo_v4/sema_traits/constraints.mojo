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

from mo_v4.base import DeclId, IndeterminateReason, TextSpan, TypeId
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_infer import InferenceState
from mo_v4.sig import TraitBoundSig, WhereClauseSig, parse_where_constraint_text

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
    var orig_text: String
    var message: String
    var has_message: Bool
    var parse_error: String
    var decl_span: TextSpan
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
        orig_text: String = "",
        decl_span: TextSpan = TextSpan(),
        has_message: Bool = False,
        parse_error: String = "",
    ):
        self.raw_text = raw_text
        self.orig_text = orig_text if orig_text.byte_length() > 0 else raw_text
        self.message = message
        self.has_message = has_message or message.byte_length() > 0
        self.parse_error = parse_error
        self.decl_span = decl_span.copy()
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
        self.orig_text = copy.orig_text
        self.message = copy.message
        self.has_message = copy.has_message
        self.parse_error = copy.parse_error
        self.decl_span = copy.decl_span.copy()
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
        if sig.orig_text.byte_length() > 0:
            parsed.orig_text = sig.orig_text
        parsed.decl_span = TextSpan(
            start_byte=sig.span_start, end_byte=sig.span_end
        )
        parsed.has_message = sig.has_message or parsed.has_message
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
    """Parse a raw `where` clause text (including `(cond, "msg")` and `else "msg"`)."""
    var pw = parse_where_constraint_text(raw_text)
    var s = _trim(pw.cond_text)
    var msg = message
    var has_msg = pw.has_message or message.byte_length() > 0
    if msg.byte_length() == 0 and pw.has_message:
        msg = pw.message
    var orig = s
    s = _strip_outer_parens(s)

    var is_neg = False
    var inner = s
    while _starts_with(inner, "not ") or _starts_with(inner, "not\t"):
        var after_not = _trim(StringSpan(unsafe_from_utf8=inner.as_bytes()[3:]))
        if (
            _find_top_level_keyword(after_not, "and") >= 0
            or _find_top_level_keyword(after_not, "or") >= 0
            or _find_top_level_keyword(after_not, "if") >= 0
            or _find_top_level_keyword(after_not, "else") >= 0
        ):
            break
        is_neg = not is_neg
        inner = _strip_outer_parens(after_not)
    inner = _strip_bool_call_suffix(inner)
    if not is_neg and (_starts_with(s, "not ") or _starts_with(s, "not\t")):
        orig = inner

    if _starts_with(inner, "conforms_to"):
        var lp = _find_top_level_char(inner, UInt8(ord("(")))
        var rp = _find_top_level_char(inner, UInt8(ord(")")))
        if lp >= 0 and rp > lp and rp == len(inner.as_bytes()) - 1:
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
                    orig_text=orig,
                    has_message=has_msg,
                    parse_error=pw.error_msg,
                )

    return WhereClause(
        raw_text=orig,
        message=msg,
        is_negated=is_neg,
        orig_text=orig,
        has_message=has_msg,
        parse_error=pw.error_msg,
    )


def _strip_bool_call_suffix(raw: String) -> String:
    var s = _trim(raw)
    var suf = String(".__bool__()")
    if s.byte_length() > suf.byte_length() and s.endswith(suf):
        return _trim(
            StringSpan(
                unsafe_from_utf8=s.as_bytes()[: s.byte_length() - suf.byte_length()]
            )
        )
    return s


def _looks_like_non_builtin_call(raw: String) -> Bool:
    """Detect calls like `foo(T)` (excluding `conforms_to`, `cond`, `identical`, `Bool`)."""
    var s = _strip_outer_parens(raw)
    var lp = _find_top_level_char(s, UInt8(ord("(")))
    if lp <= 0:
        return False
    var b = s.as_bytes()
    var rp = _find_top_level_char(s, UInt8(ord(")")))
    if rp != len(b) - 1:
        return False
    var head = _trim(StringSpan(unsafe_from_utf8=b[:lp]))
    if head == "conforms_to" or head == "cond" or head == "identical" or head == "Bool":
        return False
    var hb = head.as_bytes()
    if len(hb) == 0:
        return False
    for i in range(len(hb)):
        if not _is_ident_char(hb[i]) and hb[i] != UInt8(ord(".")):
            return False
    return True


def _extract_ternary_arms(raw: String) -> Optional[Tuple[String, String, String]]:
    """Recognize Pythonic `then_expr if cond else else_expr` returning `(cond, then, else)`."""
    var s = _strip_outer_parens(raw)
    var bs = s.as_bytes()
    var n = len(bs)
    var pd = 0
    var bd = 0
    var cd = 0
    var if_pos = -1
    var if_depth = 0
    var else_pos = -1
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q = c
            i += 1
            while i < n:
                if bs[i] == UInt8(ord("\\")) and i + 1 < n:
                    i += 2
                    continue
                if bs[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0 and _is_ident_char(c):
            var ks = i
            while i < n and _is_ident_char(bs[i]):
                i += 1
            var prev_dot = ks > 0 and bs[ks - 1] == UInt8(ord("."))
            if not prev_dot:
                var kw = StringSpan(unsafe_from_utf8=bs[ks:i])
                if kw == "if":
                    if if_pos < 0:
                        if_pos = ks
                    else:
                        if_depth += 1
                elif kw == "else" and if_pos >= 0:
                    if if_depth == 0:
                        else_pos = ks
                        break
                    else:
                        if_depth -= 1
            continue
        i += 1
    if if_pos <= 0 or else_pos <= if_pos + 2:
        return None
    var then_e = _trim(StringSpan(unsafe_from_utf8=bs[:if_pos]))
    var cond_e = _trim(StringSpan(unsafe_from_utf8=bs[if_pos + 2 : else_pos]))
    var else_e = _trim(StringSpan(unsafe_from_utf8=bs[else_pos + 4 :]))
    if (
        then_e.byte_length() == 0
        or cond_e.byte_length() == 0
        or else_e.byte_length() == 0
    ):
        return None
    return Optional((cond_e^, then_e^, else_e^))


def _extract_cond_arms(raw: String) -> Optional[Tuple[String, String, String]]:
    """Recognize `cond(c, then_expr, else_expr)` and `then_expr if c else else_expr` (`Constraints.cpp:100-122`)."""
    var s = _strip_outer_parens(raw)
    if _starts_with(s, "cond"):
        var lp = _find_top_level_char(s, UInt8(ord("(")))
        var rp = _find_top_level_char(s, UInt8(ord(")")))
        if lp == 4 and rp == len(s.as_bytes()) - 1:
            var inner = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[lp + 1 : rp]))
            var args = _split_top_level_char(inner, UInt8(ord(",")))
            if len(args) == 3:
                return Optional((_trim(args[0]), _trim(args[1]), _trim(args[2])))
    return _extract_ternary_arms(s)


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


def _unwrap_double_negation(raw: String) -> String:
    """Eliminate leading `not (not X)` pairs when `not` scopes over the whole expression."""
    var cur = _strip_outer_parens(raw)
    while _starts_with(cur, "not ") or _starts_with(cur, "not\t"):
        var after1 = _trim(StringSpan(unsafe_from_utf8=cur.as_bytes()[3:]))
        if (
            _find_top_level_keyword(after1, "and") >= 0
            or _find_top_level_keyword(after1, "or") >= 0
            or _find_top_level_keyword(after1, "if") >= 0
            or _find_top_level_keyword(after1, "else") >= 0
        ):
            break
        var inner1 = _strip_outer_parens(after1)
        if not (_starts_with(inner1, "not ") or _starts_with(inner1, "not\t")):
            break
        var after2 = _trim(StringSpan(unsafe_from_utf8=inner1.as_bytes()[3:]))
        if (
            _find_top_level_keyword(after2, "and") >= 0
            or _find_top_level_keyword(after2, "or") >= 0
            or _find_top_level_keyword(after2, "if") >= 0
            or _find_top_level_keyword(after2, "else") >= 0
        ):
            break
        cur = _strip_outer_parens(after2)
    return cur^


# upstream: Mojo/lib/MojoParser/Constraints.cpp:buildBranchAssumption
def build_branch_assumption(
    cond_text: String, invert_condition: Bool, message: String = ""
) -> WhereClause:
    """Build a scope assumption from a branch condition (`comptime if` / `if`)."""
    var rewritten = _unwrap_double_negation(de_short_circuit_cond(cond_text))
    if invert_condition:
        rewritten = _unwrap_double_negation(String("not (", rewritten, ")"))
    return parse_where_clause(rewritten, message)


def _parse_const_int64(raw: String) -> Optional[Int64]:
    var s = _trim(raw)
    var b = s.as_bytes()
    if len(b) == 0:
        return None
    var neg = False
    var i = 0
    if b[0] == UInt8(ord("-")):
        neg = True
        i = 1
    elif b[0] == UInt8(ord("+")):
        i = 1
    if i >= len(b):
        return None
    var acc: Int64 = 0
    var max_div10: Int64 = Int64.max // 10
    var saw_digit = False
    var is_min = False
    while i < len(b):
        var ch = b[i]
        if ch == UInt8(ord("_")):
            i += 1
            continue
        if ch < UInt8(ord("0")) or ch > UInt8(ord("9")):
            return None
        if is_min:
            return None
        var d = Int64(ch - UInt8(ord("0")))
        if acc > max_div10 or (acc == max_div10 and d > Int64(7)):
            if neg and acc == max_div10 and d == Int64(8):
                is_min = True
                saw_digit = True
                i += 1
                continue
            return None
        acc = acc * 10 + d
        saw_digit = True
        i += 1
    if not saw_digit:
        return None
    if is_min:
        return Optional(Int64.min)
    return Optional(-acc if neg else acc)


def _eval_const_int_cmp(raw: String) -> Optional[Bool]:
    """Evaluate a constant integer comparison (e.g. `1 > 0`, `not (0 == 1)`)."""
    var s = _strip_outer_parens(raw)
    var neg = False
    while _starts_with(s, "not ") or _starts_with(s, "not\t"):
        var rest = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[3:]))
        if (
            _find_top_level_keyword(rest, "and") >= 0
            or _find_top_level_keyword(rest, "or") >= 0
        ):
            return None
        neg = not neg
        s = _strip_outer_parens(rest)
    var bs = s.as_bytes()
    var n = len(bs)
    var depth = 0
    var op_pos = -1
    var op_len = 0
    var op_code = 0  # 1:==, 2:!=, 3:<=, 4:>=, 5:<, 6:>
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("(")) or c == UInt8(ord("[")) or c == UInt8(ord("{")):
            depth += 1
        elif (c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}"))) and depth > 0:
            depth -= 1
        elif depth == 0:
            if i + 1 < n and c == UInt8(ord("=")) and bs[i + 1] == UInt8(ord("=")):
                if op_pos >= 0:
                    return None
                op_pos = i
                op_len = 2
                op_code = 1
                i += 2
                continue
            elif i + 1 < n and c == UInt8(ord("!")) and bs[i + 1] == UInt8(ord("=")):
                if op_pos >= 0:
                    return None
                op_pos = i
                op_len = 2
                op_code = 2
                i += 2
                continue
            elif i + 1 < n and c == UInt8(ord("<")) and bs[i + 1] == UInt8(ord("=")):
                if op_pos >= 0:
                    return None
                op_pos = i
                op_len = 2
                op_code = 3
                i += 2
                continue
            elif i + 1 < n and c == UInt8(ord(">")) and bs[i + 1] == UInt8(ord("=")):
                if op_pos >= 0:
                    return None
                op_pos = i
                op_len = 2
                op_code = 4
                i += 2
                continue
            elif c == UInt8(ord("<")):
                if op_pos >= 0:
                    return None
                op_pos = i
                op_len = 1
                op_code = 5
            elif c == UInt8(ord(">")):
                if op_pos >= 0:
                    return None
                op_pos = i
                op_len = 1
                op_code = 6
        i += 1
    if op_pos <= 0:
        return None
    var lhs_s = _strip_outer_parens(String(StringSpan(unsafe_from_utf8=bs[:op_pos])))
    var rhs_s = _strip_outer_parens(String(StringSpan(unsafe_from_utf8=bs[op_pos + op_len :])))
    var lhs_opt = _parse_const_int64(lhs_s)
    var rhs_opt = _parse_const_int64(rhs_s)
    if not lhs_opt or not rhs_opt:
        return None
    var lv = lhs_opt.value()
    var rv = rhs_opt.value()
    var res = False
    if op_code == 1:
        res = lv == rv
    elif op_code == 2:
        res = lv != rv
    elif op_code == 3:
        res = lv <= rv
    elif op_code == 4:
        res = lv >= rv
    elif op_code == 5:
        res = lv < rv
    elif op_code == 6:
        res = lv > rv
    return Optional(not res if neg else res)


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1107-1138
def select_cond_type_arm(
    ty_text: String, assumptions: List[WhereClause]
) -> Tuple[String, Bool]:
    """Select an arm of a conditional type `A if c else B` when `c` is implied.

    Returns `(selected_or_original_type, was_refined)`.
    """
    var cur = _strip_outer_parens(ty_text)
    var refined = False
    for _ in range(16):
        var arms_opt = _extract_cond_arms(cur)
        if not arms_opt:
            break
        var arms = arms_opt.value()
        var cond_txt = _trim(arms[0])
        var then_ty = _trim(arms[1])
        var else_ty = _trim(arms[2])
        if cond_txt == "True":
            cur = _strip_outer_parens(then_ty)
            refined = True
            continue
        if cond_txt == "False":
            cur = _strip_outer_parens(else_ty)
            refined = True
            continue
        var cmp_val = _eval_const_int_cmp(cond_txt)
        if cmp_val:
            cur = _strip_outer_parens(then_ty if cmp_val.value() else else_ty)
            refined = True
            continue
        var imp = _is_proposition_implied(cond_txt, assumptions)
        if imp:
            if imp.value().is_conforms():
                cur = _strip_outer_parens(then_ty)
                refined = True
                continue
            if imp.value().is_does_not_conform():
                cur = _strip_outer_parens(else_ty)
                refined = True
                continue
        break
    if refined:
        return (cur^, True)
    return (ty_text, False)


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1107-1138
# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:1275-1285
def maybe_refine_cond_type_with_assumptions(
    ty_text: String, assumptions: List[WhereClause]
) -> String:
    """Refine conditional type `A if c else B` using in-scope assumptions."""
    return select_cond_type_arm(ty_text, assumptions)[0]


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
    var prop = clause.orig_text if clause.orig_text.byte_length() > 0 else clause.raw_text
    var note = String(
        "constraint declared here needs evidence for '", prop, "'"
    )
    if clause.message.byte_length() > 0:
        note.write(": ", clause.message)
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
    var target_values = String(target, ".values")
    var out = List[String]()
    for i in range(len(assumptions)):
        var a = assumptions[i].copy()
        if a.is_negated or not a.is_conforms_to:
            continue
        if (
            a.subject_name == target or a.subject_name == target_values
        ) and a.trait_name.byte_length() > 0:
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


# ===-----------------------------------------------------------------------===#
# Conjunctive splitting, equivalence normalization & diagnostic formatting
# ===-----------------------------------------------------------------------===#


def _split_top_level_and_list(raw: String) -> List[String]:
    var out = List[String]()
    var s = _strip_outer_parens(raw)
    # `or` and ternary `if ... else ...` bind looser than `and`, so never split across them.
    if (
        _find_top_level_keyword(s, "or") >= 0
        or _find_top_level_keyword(s, "if") >= 0
        or _find_top_level_keyword(s, "else") >= 0
    ):
        if s.byte_length() > 0:
            out.append(s^)
        return out^
    var and_pos = _find_top_level_keyword(s, "and")
    if and_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:and_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[and_pos + 3 :]))
        var lparts = _split_top_level_and_list(lhs)
        var rparts = _split_top_level_and_list(rhs)
        for i in range(len(lparts)):
            out.append(lparts[i])
        for i in range(len(rparts)):
            out.append(rparts[i])
        return out^
    if s.byte_length() > 0:
        out.append(s^)
    return out^


def split_conjunctive_assumptions(
    clauses: List[WhereClause],
) -> List[WhereClause]:
    """Expand conjunctive `a and b` assumptions into conjuncts (NEVER splits `or`!)."""
    var out = List[WhereClause]()
    for i in range(len(clauses)):
        ref c = clauses[i]
        out.append(c.copy())
        var parts = _split_top_level_and_list(c.raw_text)
        if len(parts) > 1:
            for pi in range(len(parts)):
                var pc = parse_where_clause(parts[pi])
                pc.decl_span = c.decl_span.copy()
                out.append(pc^)
    return out^


def _find_top_level_cmp_op(raw: String) -> Tuple[Int, String]:
    """Find a top-level comparison operator (`==`, `!=`, `<=`, `>=`, `<`, `>`)."""
    var s = _strip_outer_parens(raw)
    var bs = s.as_bytes()
    var n = len(bs)
    var pd = 0
    var bd = 0
    var cd = 0
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q = c
            i += 1
            while i < n:
                if bs[i] == UInt8(ord("\\")) and i + 1 < n:
                    i += 2
                    continue
                if bs[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0:
            if i + 1 < n:
                var c2 = bs[i + 1]
                if c == UInt8(ord("=")) and c2 == UInt8(ord("=")):
                    return (i, String("=="))
                if c == UInt8(ord("!")) and c2 == UInt8(ord("=")):
                    return (i, String("!="))
                if c == UInt8(ord("<")) and c2 == UInt8(ord("=")):
                    return (i, String("<="))
                if c == UInt8(ord(">")) and c2 == UInt8(ord("=")):
                    return (i, String(">="))
            if c == UInt8(ord("<")):
                return (i, String("<"))
            if c == UInt8(ord(">")):
                return (i, String(">"))
        i += 1
    return (-1, String(""))


def _extract_identical_pair(raw: String) -> Optional[Tuple[String, String]]:
    var s = _strip_outer_parens(raw)
    if _starts_with(s, "Bool(") and s.endswith(")"):
        s = _strip_outer_parens(
            String(StringSpan(unsafe_from_utf8=s.as_bytes()[5 : s.byte_length() - 1]))
        )
    if _starts_with(s, "identical(") and s.endswith(")"):
        var inner = _trim(
            StringSpan(unsafe_from_utf8=s.as_bytes()[10 : s.byte_length() - 1])
        )
        var args = _split_top_level_char(inner, UInt8(ord(",")))
        if len(args) == 2:
            return Optional((_trim(args[0]), _trim(args[1])))
    return None


def _normalize_prop_for_equiv(raw: String) -> String:
    """Canonicalize proposition text for sound assumption/goal equivalence."""
    var s = _strip_bool_call_suffix(_strip_outer_parens(raw))
    var id_pair = _extract_identical_pair(s)
    if id_pair:
        var a = id_pair.value()[0]
        var b = id_pair.value()[1]
        if b < a:
            return String("eq(", b, ",", a, ")")
        return String("eq(", a, ",", b, ")")
    var cmp = _find_top_level_cmp_op(s)
    if cmp[0] >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[: cmp[0]]))
        var rhs = _trim(
            StringSpan(unsafe_from_utf8=s.as_bytes()[cmp[0] + cmp[1].byte_length() :])
        )
        if cmp[1] == "==":
            if rhs < lhs:
                return String("eq(", rhs, ",", lhs, ")")
            return String("eq(", lhs, ",", rhs, ")")
        if cmp[1] == "!=":
            if rhs < lhs:
                return String("ne(", rhs, ",", lhs, ")")
            return String("ne(", lhs, ",", rhs, ")")
        return String(lhs, " ", cmp[1], " ", rhs)
    if _starts_with(s, "conforms_to(") and s.endswith(")"):
        var inner = _trim(
            StringSpan(unsafe_from_utf8=s.as_bytes()[12 : s.byte_length() - 1])
        )
        var args = _split_top_level_char(inner, UInt8(ord(",")))
        if len(args) == 2:
            return String("conforms_to(", _trim(args[0]), ", ", _trim(args[1]), ")")
    return s


def _is_bare_int_lit_text(raw: String) -> Bool:
    var s = _trim(raw)
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    var i = 1 if (len(bs) > 1 and bs[0] == UInt8(ord("-"))) else 0
    if i >= len(bs):
        return False
    while i < len(bs):
        if bs[i] < UInt8(ord("0")) or bs[i] > UInt8(ord("9")):
            return False
        i += 1
    return True


def _is_in_str_list(items: List[String], target: String) -> Bool:
    for i in range(len(items)):
        if items[i] == target:
            return True
    return False


def format_where_proposition_for_diag(
    raw_prop: String,
    type_param_names: List[String] = List[String](),
) -> String:
    """Format a `where` proposition to match upstream Modular's `LIT` printer.

    - Wraps bare integer literals in comparisons/calls as `Int(n)`.
    - Parenthesizes binary comparisons `(lhs op rhs)`.
    - Formats type-parameter equality `A == B` as `Bool(identical(A, B))`.
    - Formats conjunctions of comparison/identity predicates as `Y if X else X`
      while preserving bare `Bool` conjunctions as `a and b`.
    - Appends `.__bool__()` to negated `conforms_to(...)`.

    # upstream: Mojo/lib/MojoParser/Constraints.cpp:64-90, 207-219
    """
    var s = _strip_outer_parens(raw_prop)
    if s.byte_length() == 0:
        return s

    # Disjunction binds looser than conjunction (`a or b and c` == `a or (b and c)`).
    var or_pos = _find_top_level_keyword(s, "or")
    if or_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:or_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[or_pos + 2 :]))
        return String(
            format_where_proposition_for_diag(lhs, type_param_names),
            " or ",
            format_where_proposition_for_diag(rhs, type_param_names),
        )

    # Conjunction: `X and Y`
    var and_pos = _find_top_level_keyword(s, "and")
    if and_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:and_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[and_pos + 3 :]))
        var fl = format_where_proposition_for_diag(lhs, type_param_names)
        var fr = format_where_proposition_for_diag(rhs, type_param_names)
        var lhs_is_cmp = (
            _find_top_level_cmp_op(lhs)[0] >= 0
            or _starts_with(fl, "Bool(identical(")
            or _starts_with(fl, "conforms_to(")
        )
        var rhs_is_cmp = (
            _find_top_level_cmp_op(rhs)[0] >= 0
            or _starts_with(fr, "Bool(identical(")
            or _starts_with(fr, "conforms_to(")
        )
        if lhs_is_cmp or rhs_is_cmp:
            return String(fr, " if ", fl, " else ", fl)
        return String(fl, " and ", fr)

    # Negation: `not conforms_to(T, Tr)` -> `not conforms_to(T, Tr).__bool__()`.
    if _starts_with(s, "not ") or _starts_with(s, "not\t"):
        var inner = _strip_outer_parens(
            String(StringSpan(unsafe_from_utf8=s.as_bytes()[3:]))
        )
        var inner_no_bool = _strip_bool_call_suffix(inner)
        if _starts_with(inner_no_bool, "conforms_to("):
            return String("not ", inner_no_bool, ".__bool__()")
        return String("not ", inner)

    # Comparison / type identity.
    var cmp = _find_top_level_cmp_op(s)
    if cmp[0] >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[: cmp[0]]))
        var rhs = _trim(
            StringSpan(unsafe_from_utf8=s.as_bytes()[cmp[0] + cmp[1].byte_length() :])
        )
        if cmp[1] == "==" and (
            _is_in_str_list(type_param_names, lhs)
            and _is_in_str_list(type_param_names, rhs)
        ):
            return String("Bool(identical(", lhs, ", ", rhs, "))")
        var fl = String("Int(", lhs, ")") if _is_bare_int_lit_text(lhs) else lhs
        var fr = String("Int(", rhs, ")") if _is_bare_int_lit_text(rhs) else rhs
        return String("(", fl, " ", cmp[1], " ", fr, ")")

    # Non-builtin call: wrap bare integer literal args as `Int(n)`.
    if _looks_like_non_builtin_call(s):
        var lp = _find_top_level_char(s, UInt8(ord("(")))
        var rp = _find_top_level_char(s, UInt8(ord(")")))
        if lp > 0 and rp == s.byte_length() - 1:
            var head = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:lp]))
            var inner = _trim(
                StringSpan(unsafe_from_utf8=s.as_bytes()[lp + 1 : rp])
            )
            var args = _split_top_level_char(inner, UInt8(ord(",")))
            var out = String(head, "(")
            for ai in range(len(args)):
                if ai > 0:
                    out.write(", ")
                var a = _trim(args[ai])
                if _is_bare_int_lit_text(a):
                    out.write("Int(", a, ")")
                else:
                    out.write(a)
            out.write(")")
            return out^

    # Normalize `conforms_to(T, A&B)` -> `conforms_to(T, A & B)`.
    if _starts_with(s, "conforms_to(") and s.endswith(")"):
        var inner_c = _trim(
            StringSpan(unsafe_from_utf8=s.as_bytes()[12 : s.byte_length() - 1])
        )
        var cargs = _split_top_level_char(inner_c, UInt8(ord(",")))
        if len(cargs) == 2:
            var tr_parts = _split_trait_composition(_trim(cargs[1]))
            var tr_fmt = String("")
            for pi in range(len(tr_parts)):
                if pi > 0:
                    tr_fmt.write(" & ")
                tr_fmt.write(_trim(tr_parts[pi]))
            return String("conforms_to(", _trim(cargs[0]), ", ", tr_fmt, ")")

    return s


# upstream: Mojo/lib/MojoParser/InferenceState.cpp:162-223
def is_constraint_concrete(clause: WhereClause, state: InferenceState) -> Bool:
    """Return True if all identifiers in `clause` are concrete (or no unresolved placeholders `_`)."""
    var s = _strip_outer_parens(clause.raw_text)
    if s.byte_length() == 0:
        return False
    if s == "True" or s == "False":
        return True
    # Check for standalone `_` placeholder hole.
    var bs = s.as_bytes()
    var i = 0
    while i < len(bs):
        if _is_ident_char(bs[i]):
            var st = i
            while i < len(bs) and _is_ident_char(bs[i]):
                i += 1
            if i - st == 1 and bs[st] == UInt8(ord("_")):
                return False
            continue
        i += 1
    _ = state
    return True


def _is_known_distinct_concrete_atom(s: String) -> Bool:
    if (
        s == "Int"
        or s == "Bool"
        or s == "String"
        or s == "StaticString"
        or s == "Float16"
        or s == "Float32"
        or s == "Float64"
        or s == "BFloat16"
        or s == "UInt"
        or s == "UInt8"
        or s == "UInt16"
        or s == "UInt32"
        or s == "UInt64"
        or s == "Int8"
        or s == "Int16"
        or s == "Int32"
        or s == "Int64"
        or s == "NoneType"
        or s == "True"
        or s == "False"
    ):
        return True
    if _starts_with(s, "AddressSpace.") and s.byte_length() > 13:
        return True
    if _starts_with(s, "DType.") and s.byte_length() > 6:
        return True
    return _is_bare_int_lit_text(s)


def _same_distinct_enum_domain(a: String, b: String) -> Bool:
    if _starts_with(a, "AddressSpace.") and _starts_with(b, "AddressSpace."):
        return a != b
    if _starts_with(a, "DType.") and _starts_with(b, "DType."):
        if a == b:
            return False
        # Platform-dependent aliases (`DType.int` / `DType.uint`) may equal int32/int64.
        if (a == "DType.int" and (b == "DType.int64" or b == "DType.int32")) or (
            b == "DType.int" and (a == "DType.int64" or a == "DType.int32")
        ):
            return False
        if (a == "DType.uint" and (b == "DType.uint64" or b == "DType.uint32")) or (
            b == "DType.uint" and (a == "DType.uint64" or a == "DType.uint32")
        ):
            return False
        return True
    return False


def _uf_find(mut parent: List[Int], x: Int) -> Int:
    var r = x
    while parent[r] != r:
        r = parent[r]
    var c = x
    while parent[c] != r:
        var nxt = parent[c]
        parent[c] = r
        c = nxt
    return r


def _uf_index_of(mut nodes: List[String], mut parent: List[Int], name: String) -> Int:
    for i in range(len(nodes)):
        if nodes[i] == name:
            return i
    var idx = len(nodes)
    nodes.append(name)
    parent.append(idx)
    return idx


def _is_proposition_implied(
    prop_text: String, assumptions: List[WhereClause]
) -> Optional[ConformanceResult]:
    var expanded = split_conjunctive_assumptions(assumptions)
    # Build equivalence classes over positive `eq(a, b)` assumptions (transitivity + ex-falso).
    var uf_nodes = List[String]()
    var uf_parent = List[Int]()
    for i in range(len(expanded)):
        var ae = _normalize_prop_for_equiv(expanded[i].raw_text)
        if _starts_with(ae, "eq(") and ae.endswith(")"):
            var inner = String(StringSpan(unsafe_from_utf8=ae.as_bytes()[3 : ae.byte_length() - 1]))
            var comma = _find_top_level_char(inner, UInt8(ord(",")))
            if comma > 0:
                var lhs = _trim(StringSpan(unsafe_from_utf8=inner.as_bytes()[:comma]))
                var rhs = _trim(StringSpan(unsafe_from_utf8=inner.as_bytes()[comma + 1 :]))
                var li = _uf_index_of(uf_nodes, uf_parent, lhs)
                var ri = _uf_index_of(uf_nodes, uf_parent, rhs)
                var rl = _uf_find(uf_parent, li)
                var rr = _uf_find(uf_parent, ri)
                if rl != rr:
                    uf_parent[rr] = rl
    # Ex-falso: two distinct concrete builtin types or int literals in one class => unsat.
    for i in range(len(uf_nodes)):
        if not _is_known_distinct_concrete_atom(uf_nodes[i]):
            continue
        var ri = _uf_find(uf_parent, i)
        for j in range(i + 1, len(uf_nodes)):
            if not _is_known_distinct_concrete_atom(uf_nodes[j]):
                continue
            if uf_nodes[i] != uf_nodes[j] and _uf_find(uf_parent, j) == ri:
                return Optional(ConformanceResult.conforms())

    var p = _strip_bool_call_suffix(_strip_outer_parens(prop_text))
    var p_norm = _normalize_prop_for_equiv(p)
    # Transitive equality goal `eq(a, b)`.
    if _starts_with(p_norm, "eq(") and p_norm.endswith(")"):
        var inner_p = String(StringSpan(unsafe_from_utf8=p_norm.as_bytes()[3 : p_norm.byte_length() - 1]))
        var cp = _find_top_level_char(inner_p, UInt8(ord(",")))
        if cp > 0:
            var pl = _trim(StringSpan(unsafe_from_utf8=inner_p.as_bytes()[:cp]))
            var pr = _trim(StringSpan(unsafe_from_utf8=inner_p.as_bytes()[cp + 1 :]))
            var pli = -1
            var pri = -1
            for ni in range(len(uf_nodes)):
                if uf_nodes[ni] == pl:
                    pli = ni
                if uf_nodes[ni] == pr:
                    pri = ni
            if pli >= 0 and pri >= 0 and _uf_find(uf_parent, pli) == _uf_find(uf_parent, pri):
                return Optional(ConformanceResult.conforms())
            # Refute `eq(pl, pr)` when `pl` and `pr` (or members of their equivalence classes)
            # are distinct concrete literals, builtin types, or `AddressSpace.*`/`DType.*` constants.
            var pl_root = _uf_find(uf_parent, pli) if pli >= 0 else -1
            var pr_root = _uf_find(uf_parent, pri) if pri >= 0 else -1
            var l_atoms = List[String]()
            var r_atoms = List[String]()
            if _is_known_distinct_concrete_atom(pl):
                l_atoms.append(pl)
            if pl_root >= 0:
                for ni in range(len(uf_nodes)):
                    if _uf_find(uf_parent, ni) == pl_root and _is_known_distinct_concrete_atom(uf_nodes[ni]):
                        l_atoms.append(uf_nodes[ni])
            if _is_known_distinct_concrete_atom(pr):
                r_atoms.append(pr)
            if pr_root >= 0:
                for ni in range(len(uf_nodes)):
                    if _uf_find(uf_parent, ni) == pr_root and _is_known_distinct_concrete_atom(uf_nodes[ni]):
                        r_atoms.append(uf_nodes[ni])
            for lai in range(len(l_atoms)):
                for rai in range(len(r_atoms)):
                    if l_atoms[lai] != r_atoms[rai] and (
                        _same_distinct_enum_domain(l_atoms[lai], r_atoms[rai])
                        or (
                            _is_bare_int_lit_text(l_atoms[lai])
                            and _is_bare_int_lit_text(r_atoms[rai])
                        )
                    ):
                        return Optional(
                            ConformanceResult.does_not_conform(
                                String(
                                    "constraint '",
                                    p,
                                    "' contradicted by '",
                                    l_atoms[lai],
                                    " != ",
                                    r_atoms[rai],
                                    "'",
                                )
                            )
                        )

    var p_is_neg = _starts_with(p, "not ") or _starts_with(p, "not\t")
    var p_inner = (
        _strip_bool_call_suffix(
            _strip_outer_parens(
                String(StringSpan(unsafe_from_utf8=p.as_bytes()[3:]))
            )
        )
        if p_is_neg
        else String("")
    )
    var p_inner_norm = _normalize_prop_for_equiv(p_inner) if p_is_neg else String("")
    for i in range(len(expanded)):
        var a = _unwrap_double_negation(
            _strip_bool_call_suffix(_strip_outer_parens(expanded[i].raw_text))
        )
        var a_norm = _normalize_prop_for_equiv(a)
        if a == p or a_norm == p_norm:
            return Optional(ConformanceResult.conforms())
        var a_is_neg = _starts_with(a, "not ") or _starts_with(a, "not\t")
        if a_is_neg:
            var a_inner = _strip_bool_call_suffix(
                _strip_outer_parens(
                    String(StringSpan(unsafe_from_utf8=a.as_bytes()[3:]))
                )
            )
            var a_inner_norm = _normalize_prop_for_equiv(a_inner)
            if p_is_neg and (a_inner == p_inner or a_inner_norm == p_inner_norm):
                return Optional(ConformanceResult.conforms())
            if a_inner == p or a_inner_norm == p_norm:
                return Optional(
                    ConformanceResult.does_not_conform(
                        String("constraint '", p, "' contradicted by '", a, "'")
                    )
                )
            # `not (a == b)` implies `a != b`
            if _starts_with(a_inner_norm, "eq(") and _starts_with(p_norm, "ne("):
                if StringSpan(unsafe_from_utf8=a_inner_norm.as_bytes()[3:]) == StringSpan(unsafe_from_utf8=p_norm.as_bytes()[3:]):
                    return Optional(ConformanceResult.conforms())
        if p_is_neg:
            if a == p_inner or a_norm == p_inner_norm:
                return Optional(
                    ConformanceResult.does_not_conform(
                        String("constraint '", p, "' contradicted by '", a, "'")
                    )
                )
            if _starts_with(a_norm, "ne(") and _starts_with(p_inner_norm, "eq("):
                if StringSpan(unsafe_from_utf8=a_norm.as_bytes()[3:]) == StringSpan(unsafe_from_utf8=p_inner_norm.as_bytes()[3:]):
                    return Optional(ConformanceResult.conforms())
        # `a != b` contradicts `a == b` and vice versa
        if (
            _starts_with(a_norm, "ne(") and _starts_with(p_norm, "eq(")
            and StringSpan(unsafe_from_utf8=a_norm.as_bytes()[3:]) == StringSpan(unsafe_from_utf8=p_norm.as_bytes()[3:])
        ) or (
            _starts_with(a_norm, "eq(") and _starts_with(p_norm, "ne(")
            and StringSpan(unsafe_from_utf8=a_norm.as_bytes()[3:]) == StringSpan(unsafe_from_utf8=p_norm.as_bytes()[3:])
        ):
            return Optional(
                ConformanceResult.does_not_conform(
                    String("constraint '", p, "' contradicted by '", a, "'")
                )
            )
    return None


# upstream: Mojo/lib/MojoParser/Constraints.cpp:proveConstraint
def is_implication_proven(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    state: InferenceState,
    ancestor: WhereClause,
    derived: WhereClause,
) -> Bool:
    """Return True iff assumption `derived` proves constraint `ancestor` (never splits `or`)."""
    var assumptions = List[WhereClause]()
    assumptions.append(derived.copy())
    var res = check_where_clause(ctx, state, ancestor, scope, assumptions)
    return res.is_conforms()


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
    var s = _strip_bool_call_suffix(
        _strip_outer_parens(de_short_circuit_cond(raw_prop))
    )
    if s.byte_length() == 0 or s == "True":
        return ConformanceResult.conforms()
    if s == "False":
        var msg = message if message.byte_length() > 0 else String(
            "constraint evaluated to False"
        )
        return ConformanceResult.does_not_conform(msg)

    # 1. Direct implication / contradiction from (conjunction-expanded) scope assumptions.
    var implied = _is_proposition_implied(s, assumptions)
    if implied:
        var r = implied.value().copy()
        if r.is_does_not_conform() and message.byte_length() > 0:
            return ConformanceResult.does_not_conform(message).with_note(r.reason)
        return r^

    # 2. Conditional arm selection (`Constraints.cpp:131-137`, incl. Pythonic ternary).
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
        var inner = _strip_bool_call_suffix(
            _strip_outer_parens(
                String(StringSpan(unsafe_from_utf8=s.as_bytes()[3:]))
            )
        )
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

    # 6. `conforms_to(T, Trait)` (decomposes `A & B` compositions).
    var parsed = parse_where_clause(s, message)
    if parsed.is_conforms_to:
        var expanded = split_conjunctive_assumptions(assumptions)
        var atexts = _assumption_texts(expanded)
        var subj = _substitute_param_name(ctx, state, parsed.subject_name)
        var tr = _substitute_param_name(ctx, state, parsed.trait_name)
        var tr_parts = _split_trait_composition(tr)
        var cr = ConformanceResult.conforms()
        for pi in range(len(tr_parts)):
            var part_r = _conforms_by_name_impl(
                ctx, scope, subj, _trim(tr_parts[pi]), state, atexts, visited
            )
            if part_r.is_does_not_conform():
                cr = part_r^
                break
            cr = cr.conjoin(part_r)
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

    # Reflexive `.equals[...]` predicate (e.g. `ImmStaticOrigin.equals[ImmStaticOrigin]`).
    var eq_pos = s.find(".equals[")
    if eq_pos and eq_pos.value() > 0 and s.endswith("]"):
        var eq_lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[: eq_pos.value()]))
        var eq_rhs = _trim(
            StringSpan(unsafe_from_utf8=s.as_bytes()[eq_pos.value() + 8 : s.byte_length() - 1])
        )
        if eq_lhs.byte_length() > 0 and eq_lhs == eq_rhs:
            return ConformanceResult.conforms()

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
