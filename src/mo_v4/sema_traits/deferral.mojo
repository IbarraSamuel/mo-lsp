"""Deferred signature body-constraint collection & discharge, generator-type
`where`-shedding checks, and inline function-type `where` validation for
`mo_v4.sema_traits`.

Keeps `check_body.mojo` thin by concentrating D4c deferral semantics grounded
directly in upstream Modular C++:
- `DeferredTypingContext.h:39-127` (`DeferredConstraint`, `DeferredTypingContext`)
- `InferenceState.cpp:162-223` (`checkBodyConstraints` concreteness & discharge)
- `Signatures.cpp:404-437` (inline `where` inside fn-type `[...]` / `(...)`)
- `Signatures.cpp:1360-1419` (`TypeCheckedParamList::emitBodyConstraints`)
- `ExprConversions.cpp:137-195` (`canProveBodyConstraints` / shedding check)

# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h
# upstream: Mojo/lib/MojoParser/InferenceState.cpp
# upstream: Mojo/lib/MojoParser/Signatures.cpp
# upstream: Mojo/lib/MojoParser/ExprConversions.cpp
# upstream: Mojo/lib/MojoParser/Constraints.cpp
"""

from std.collections import List, Optional, Set

from mo_v4.base import Severity
from mo_v4.resolve import ModuleScope, ResolverContext
from mo_v4.sema_infer import InferenceState
from mo_v4.sig import WhereClauseSig, parse_where_constraint_text

from .conformance import (
    _find_top_level_char,
    _is_ident_char,
    _is_ws,
    _starts_with,
    _strip_outer_parens,
    _trim,
)
from .constraint_checks import TraitDiagItem, TraitDiagNote
from .constraints import (
    WhereClause,
    check_where_clause,
    format_where_proposition_for_diag,
    is_constraint_concrete,
    parse_where_clause,
    split_conjunctive_assumptions,
)


# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h:39-56
struct DeferredConstraint(Copyable, Movable):
    """A single unprovable signature body constraint or trait-slot obligation."""

    var prop_text: String
    var orig_text: String
    var alt_prop_text: String
    var message: String
    var decl_start: UInt32
    var decl_end: UInt32
    var site_start: UInt32
    var site_end: UInt32
    var is_slot_obligation: Bool
    var is_auto_param_hole: Bool

    def __init__(
        out self,
        prop_text: String,
        orig_text: String,
        decl_start: UInt32,
        decl_end: UInt32,
        site_start: UInt32,
        site_end: UInt32,
        message: String = "",
        alt_prop_text: String = "",
        is_slot_obligation: Bool = False,
        is_auto_param_hole: Bool = False,
    ):
        self.prop_text = prop_text
        self.orig_text = orig_text if orig_text.byte_length() > 0 else prop_text
        self.alt_prop_text = alt_prop_text
        self.message = message
        self.decl_start = decl_start
        self.decl_end = decl_end
        self.site_start = site_start
        self.site_end = site_end
        self.is_slot_obligation = is_slot_obligation
        self.is_auto_param_hole = is_auto_param_hole

    def __init__(out self, *, copy: Self):
        self.prop_text = copy.prop_text
        self.orig_text = copy.orig_text
        self.alt_prop_text = copy.alt_prop_text
        self.message = copy.message
        self.decl_start = copy.decl_start
        self.decl_end = copy.decl_end
        self.site_start = copy.site_start
        self.site_end = copy.site_end
        self.is_slot_obligation = copy.is_slot_obligation
        self.is_auto_param_hole = copy.is_auto_param_hole


# upstream: Mojo/lib/MojoParser/DeferredTypingContext.h:58-127
struct DeferredTypingContext(Copyable, Movable):
    """Collects unprovable signature body constraints and discharges them against trailing `where`."""

    var constraints: List[DeferredConstraint]
    var auto_param_assumptions: List[WhereClause]

    def __init__(out self):
        self.constraints = List[DeferredConstraint]()
        self.auto_param_assumptions = List[WhereClause]()

    def __init__(out self, *, copy: Self):
        self.constraints = copy.constraints.copy()
        self.auto_param_assumptions = copy.auto_param_assumptions.copy()

    def get_checkpoint(self) -> Int:
        return len(self.constraints)

    def rollback(mut self, checkpoint: Int):
        while len(self.constraints) > checkpoint:
            _ = self.constraints.pop()

    def add_constraint(mut self, var item: DeferredConstraint):
        self.constraints.append(item^)

    def add_auto_param_assumption(mut self, clause_text: String):
        var t = _trim(clause_text)
        if t.byte_length() > 0:
            self.auto_param_assumptions.append(parse_where_clause(t))

    # upstream: Mojo/lib/MojoParser/Signatures.cpp:1360-1419
    # upstream: Mojo/lib/MojoParser/InferenceState.cpp:162-223
    def discharge(
        self,
        mut ctx: ResolverContext,
        scope: ModuleScope,
        trailing_assumptions: List[WhereClause],
        type_pnames: List[String],
        header_start: UInt32,
        header_end: UInt32,
    ) -> List[TraitDiagItem]:
        """Discharge every deferred constraint against `trailing_assumptions` and `_`-hole assumptions."""
        var out = List[TraitDiagItem]()
        if len(self.constraints) == 0:
            return out^

        var all_assumps = List[WhereClause]()
        for i in range(len(trailing_assumptions)):
            all_assumps.append(trailing_assumptions[i].copy())
        for i in range(len(self.auto_param_assumptions)):
            all_assumps.append(self.auto_param_assumptions[i].copy())
        var expanded = split_conjunctive_assumptions(all_assumps)

        var base_state = InferenceState(fuel_limit=UInt32(256))
        var seen_emitted = Set[String]()

        for ci in range(len(self.constraints)):
            ref dc = self.constraints[ci]
            if dc.is_auto_param_hole:
                continue
            var wc = parse_where_clause(dc.prop_text, dc.message)
            if not is_constraint_concrete(wc, base_state):
                continue
            var res = check_where_clause(ctx, base_state, wc, scope, expanded)
            if res.is_conforms():
                continue
            # Also accept discharging a compound conditional conformance by naming
            # the compound receiver itself (`where conforms_to(CondCopyable[U], Copyable)`).
            if dc.alt_prop_text.byte_length() > 0:
                var alt_wc = parse_where_clause(dc.alt_prop_text, dc.message)
                var alt_res = check_where_clause(
                    ctx, base_state, alt_wc, scope, expanded
                )
                if alt_res.is_conforms():
                    continue
            var fmt_prop = format_where_proposition_for_diag(
                dc.prop_text, type_pnames
            )
            var dedup_key = (
                String(dc.site_start, "::", fmt_prop)
                if dc.is_slot_obligation
                else String(dc.decl_start, "::", fmt_prop)
            )
            if dedup_key in seen_emitted:
                continue
            seen_emitted.add(dedup_key)

            var notes = List[TraitDiagNote]()
            if res.is_does_not_conform():
                if _starts_with(dc.message, "__SLOT_CONCRETE__:"):
                    var tail = String(dc.message[byte=18:])
                    var parts = List[String]()
                    var tb = tail.as_bytes()
                    var ps = 0
                    for ti in range(len(tb)):
                        if tb[ti] == UInt8(ord(":")):
                            parts.append(String(StringSpan(unsafe_from_utf8=tb[ps:ti])))
                            ps = ti + 1
                    parts.append(String(StringSpan(unsafe_from_utf8=tb[ps:])))
                    if len(parts) == 4:
                        notes.append(
                            TraitDiagNote(
                                String("'", parts[0], "' declared here"),
                                dc.decl_start,
                                dc.decl_end,
                            )
                        )
                        out.append(
                            TraitDiagItem(
                                Severity.ERROR,
                                String("E_TYPE_MISMATCH"),
                                String(
                                    "'",
                                    parts[0],
                                    "' parameter '",
                                    parts[1],
                                    "' has '",
                                    parts[2],
                                    "' type, but value has type 'AnyStruct[",
                                    parts[3],
                                    "]'",
                                ),
                                dc.site_start,
                                dc.site_end,
                                notes,
                            )
                        )
                        continue
                var orig_fmt = format_where_proposition_for_diag(
                    dc.orig_text, type_pnames
                )
                var fmsg = String(
                    "constraint declared here evaluated to False, expected '",
                    orig_fmt,
                    "'",
                )
                if dc.message.byte_length() > 0:
                    fmsg.write(": ", dc.message)
                notes.append(TraitDiagNote(fmsg, dc.decl_start, dc.decl_end))
                out.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_WHERE_CLAUSE"),
                        String("violated constraint"),
                        dc.site_start,
                        dc.site_end,
                        notes,
                    )
                )
                continue

            var nmsg = String(
                "constraint declared here needs evidence for '", fmt_prop, "'"
            )
            if dc.message.byte_length() > 0:
                nmsg.write(": ", dc.message)
            notes.append(TraitDiagNote(nmsg, dc.decl_start, dc.decl_end))
            notes.append(
                TraitDiagNote(
                    String(
                        "add a trailing 'where' clause that requires '",
                        fmt_prop,
                        "'",
                    ),
                    header_start,
                    header_end,
                )
            )
            out.append(
                TraitDiagItem(
                    Severity.ERROR,
                    String("E_OVERLOAD_INDETERMINATE"),
                    String(
                        "invalid bindings in signature: lacking evidence to prove"
                        " correctness"
                    ),
                    dc.site_start,
                    dc.site_end,
                    notes,
                )
            )
        return out^


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:137-195
def can_shed_generator_body_constraints(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    src_where_clauses: List[WhereClauseSig],
    dst_where_clauses: List[WhereClauseSig],
    caller_assumptions: List[WhereClause],
) -> Tuple[Bool, String]:
    """Return `(True, '')` iff every body `where` clause on `src` is implied by `dst` + caller scope."""
    if len(src_where_clauses) == 0:
        return (True, String(""))
    var avail = List[WhereClause]()
    for i in range(len(caller_assumptions)):
        avail.append(caller_assumptions[i].copy())
    for i in range(len(dst_where_clauses)):
        var dt = _trim(dst_where_clauses[i].text)
        if dt.byte_length() > 0:
            avail.append(parse_where_clause(dt, dst_where_clauses[i].message))
    var expanded = split_conjunctive_assumptions(avail)
    var base_state = InferenceState(fuel_limit=UInt32(256))
    for i in range(len(src_where_clauses)):
        var st = _trim(src_where_clauses[i].text)
        if st.byte_length() == 0:
            continue
        var swc = parse_where_clause(st, src_where_clauses[i].message)
        var res = check_where_clause(ctx, base_state, swc, scope, expanded)
        if not res.is_conforms():
            return (False, st)
    return (True, String(""))


def _skip_quoted_d4c(bs: Span[UInt8, _], pos: Int, end: Int) -> Int:
    var q = bs[pos]
    var is_triple = pos + 2 < end and bs[pos + 1] == q and bs[pos + 2] == q
    var i = pos + (3 if is_triple else 1)
    while i < end:
        if bs[i] == UInt8(ord("\\")) and i + 1 < end:
            i += 2
            continue
        if is_triple:
            if i + 2 < end and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
        elif bs[i] == q:
            return i + 1
        i += 1
    return end


def _find_top_level_where_in_slice(
    bs: Span[UInt8, _], start: Int, end: Int
) -> Int:
    var pd = 0
    var bd = 0
    var cd = 0
    var i = start
    while i < end:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < end and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_d4c(bs, i, end)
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
        elif pd == 0 and bd == 0 and cd == 0 and i + 5 <= end:
            var prev_ok = i == start or not _is_ident_char(bs[i - 1])
            var next_ok = i + 5 < end and (
                _is_ws(bs[i + 5]) or bs[i + 5] == UInt8(ord("("))
            )
            if (
                prev_ok
                and next_ok
                and StringSpan(unsafe_from_utf8=bs[i : i + 5]) == "where"
            ):
                return i
        i += 1
    return -1


def _find_matching_delim_d4c(
    bs: Span[UInt8, _], open_pos: Int, open_b: UInt8, close_b: UInt8
) -> Int:
    var d = 0
    var i = open_pos
    var n = len(bs)
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("#")):
            while i < n and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_d4c(bs, i, n)
            continue
        if c == open_b:
            d += 1
        elif c == close_b:
            d -= 1
            if d == 0:
                return i
        i += 1
    return -1


# upstream: Mojo/lib/MojoParser/Signatures.cpp:404-437
def validate_fn_type_inline_where(
    fn_type_text: String, abs_start: UInt32, abs_end: UInt32
) -> List[TraitDiagItem]:
    """Reject inline `where` inside a `def`/`fn` type's `[...]` parameter list or `(...)` arg list."""
    var out = List[TraitDiagItem]()
    var bs = fn_type_text.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n and _is_ws(bs[i]):
        i += 1
    if i + 3 <= n and (
        StringSpan(unsafe_from_utf8=bs[i : i + 3]) == "def"
    ):
        i += 3
    elif i + 2 <= n and StringSpan(unsafe_from_utf8=bs[i : i + 2]) == "fn":
        i += 2
    else:
        return out^
    while i < n and _is_ws(bs[i]):
        i += 1
    # Optional `[params]` list.
    if i < n and bs[i] == UInt8(ord("[")):
        var rb = _find_matching_delim_d4c(
            bs, i, UInt8(ord("[")), UInt8(ord("]"))
        )
        if rb > i:
            var wp = _find_top_level_where_in_slice(bs, i + 1, rb)
            if wp >= 0:
                var notes = List[TraitDiagNote]()
                notes.append(
                    TraitDiagNote(
                        String(
                            "use a trailing 'where' clause after the result type"
                            " of a 'thin' function type instead"
                        ),
                        abs_start,
                        abs_end,
                    )
                )
                out.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_FN_TYPE_INLINE_WHERE"),
                        String(
                            "'where' clauses inside parameter lists are no"
                            " longer supported"
                        ),
                        abs_start,
                        abs_end,
                        notes,
                    )
                )
            i = rb + 1
            while i < n and _is_ws(bs[i]):
                i += 1
    # Argument list `(...)`.
    if i < n and bs[i] == UInt8(ord("(")):
        var rp = _find_matching_delim_d4c(
            bs, i, UInt8(ord("(")), UInt8(ord(")"))
        )
        if rp > i:
            var wp = _find_top_level_where_in_slice(bs, i + 1, rp)
            if wp >= 0:
                out.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_FN_TYPE_ARG_WHERE"),
                        String(
                            "'where' clauses must be used with parameters and"
                            " cannot be used with arguments"
                        ),
                        abs_start,
                        abs_end,
                    )
                )
    return out^


# upstream: Mojo/lib/MojoParser/Signatures.cpp:404-437
# upstream: Mojo/lib/MojoParser/Signatures.cpp:1438-1538
def extract_fn_type_trailing_where(
    fn_type_text: String,
) -> List[WhereClauseSig]:
    """Extract trailing `where ...` clauses from a `def[...] (...) [thin] -> Ret where ...` type string."""
    var out = List[WhereClauseSig]()
    var bs = fn_type_text.as_bytes()
    var n = len(bs)
    var wp = _find_top_level_where_in_slice(bs, 0, n)
    if wp < 0:
        return out^
    var cur = wp + 5
    while cur <= n:
        var nxt = _find_top_level_where_in_slice(bs, cur, n)
        var seg_end = nxt if nxt >= 0 else n
        var raw = _trim(StringSpan(unsafe_from_utf8=bs[cur:seg_end]))
        if raw.byte_length() > 0:
            var pw = parse_where_constraint_text(raw)
            var cond = _trim(pw.cond_text)
            if cond.byte_length() > 0:
                out.append(
                    WhereClauseSig(
                        text=cond,
                        message=pw.message,
                        has_message=pw.has_message,
                        orig_text=cond,
                    )
                )
        if nxt < 0:
            break
        cur = nxt + 5
    return out^
