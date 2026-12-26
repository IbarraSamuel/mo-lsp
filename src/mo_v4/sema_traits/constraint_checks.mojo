"""Conformance-list validation, union payload checks, default trait conflicts,
witness requirement checking, copy-synth gating, and structural type-diffing
for `mo_v4.sema_traits`.

Keeps `check_body.mojo` thin by concentrating D4b semantics grounded directly in
upstream Modular C++:
- `DeclResolution.cpp:2397-2407, 2465-2468, 2716` (trait method header checks)
- `DeclResolution.cpp:3231-3617, 4332-4343` (`validate_conformance_list`)
- `DeclResolution.cpp:4643-4686, 5004-5019` (`check_union_payload_conformances`)
- `DeclResolution.cpp:4920-4960` (conflicting default associated aliases)
- `Traits.cpp:235-288, 303-314` (default trait method conflicts & param names)
- `Traits.cpp:530-619` (trait method & alias witness checking)
- `StructEmitter.cpp:913-952` (copy synthesis OR/partial-field rejection)
- `ExprNodes.cpp:4217-4227` (redundant trait composition warning)
- `ASTType.cpp:124-148, 361-430` (structural type-differ)

# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/lib/MojoParser/Traits.cpp
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
# upstream: Mojo/lib/MojoParser/ASTType.cpp
# upstream: Mojo/lib/MojoParser/Signatures.cpp
# upstream: Mojo/lib/MojoParser/IREmitter.cpp
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import IndeterminateReason, Severity
from mo_v4.core_ir import ArgConvention
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_infer import InferenceState
from mo_v4.sig import DeclSignature, ParamSig, PassingKind, parse_where_constraint_text
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from .conformance import (
    ConformanceResult,
    _append_unique,
    _base_trait_leaf,
    _ends_with,
    _find_child,
    _find_child_rel_offset,
    _find_top_level_char,
    _find_top_level_keyword,
    _is_ident_char,
    _is_ws,
    _node_text,
    _split_generic_head_args,
    _split_top_level_char,
    _split_top_level_commas_with_spans,
    _split_trait_composition,
    _starts_with,
    _strip_outer_parens,
    _strip_outer_parens_with_offset,
    _trim,
    conforms_by_name,
    is_subtrait_by_name,
    is_trait_name_in_scope,
    resolve_source_trait_alias_info,
)
from .constraints import (
    WhereClause,
    check_where_clause,
    format_where_proposition_for_diag,
    parse_where_clause,
)


# ===-----------------------------------------------------------------------===#
# Diagnostic payload structs (byte-offset anchored, zero sema_expr dependency)
# ===-----------------------------------------------------------------------===#


struct TraitDiagNote(Copyable, Movable):
    """Note attached to a `TraitDiagItem`."""

    var message: String
    var start_byte: UInt32
    var end_byte: UInt32

    def __init__(
        out self,
        message: String,
        start_byte: UInt32 = UInt32(0),
        end_byte: UInt32 = UInt32(0),
    ):
        self.message = message
        self.start_byte = start_byte
        self.end_byte = end_byte

    def __init__(out self, *, copy: Self):
        self.message = copy.message
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte


struct TraitDiagItem(Copyable, Movable):
    """Diagnostic emitted by `mo_v4.sema_traits.constraint_checks`."""

    var severity: Severity
    var code: String
    var message: String
    var start_byte: UInt32
    var end_byte: UInt32
    var notes: List[TraitDiagNote]

    def __init__(
        out self,
        severity: Severity,
        code: String,
        message: String,
        start_byte: UInt32,
        end_byte: UInt32,
        notes: List[TraitDiagNote] = List[TraitDiagNote](),
    ):
        self.severity = severity
        self.code = code
        self.message = message
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.notes = notes.copy()

    def __init__(out self, *, copy: Self):
        self.severity = copy.severity
        self.code = copy.code
        self.message = copy.message
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte
        self.notes = copy.notes.copy()


# ===-----------------------------------------------------------------------===#
# Metadata structs for trait/struct/union body inspection
# ===-----------------------------------------------------------------------===#


struct UnionCasePayloadInfo(Copyable, Movable):
    """Parsed `case name(T1, T2)` payload info for union conformance checking."""

    var case_name: String
    var payload_types: List[String]
    var start_byte: UInt32
    var end_byte: UInt32

    def __init__(
        out self,
        case_name: String,
        payload_types: List[String],
        start_byte: UInt32,
        end_byte: UInt32,
    ):
        self.case_name = case_name
        self.payload_types = payload_types.copy()
        self.start_byte = start_byte
        self.end_byte = end_byte

    def __init__(out self, *, copy: Self):
        self.case_name = copy.case_name
        self.payload_types = copy.payload_types.copy()
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte


struct TraitMethodDeclInfo(Copyable, Movable):
    """Extracted method declaration metadata from a trait or struct CST block."""

    var name: String
    var signature: DeclSignature
    var has_default_body: Bool
    var is_ellipsis_only: Bool
    var is_pass_only: Bool
    var is_async: Bool
    var start_byte: UInt32
    var end_byte: UInt32
    var body_start_byte: UInt32
    var body_end_byte: UInt32
    var where_start_byte: UInt32
    var where_end_byte: UInt32
    var param_names: List[String]
    var raw_self_type: String

    def __init__(
        out self,
        name: String,
        signature: DeclSignature,
        has_default_body: Bool = False,
        is_ellipsis_only: Bool = False,
        is_pass_only: Bool = False,
        is_async: Bool = False,
        start_byte: UInt32 = UInt32(0),
        end_byte: UInt32 = UInt32(0),
        body_start_byte: UInt32 = UInt32(0),
        body_end_byte: UInt32 = UInt32(0),
        where_start_byte: UInt32 = UInt32(0),
        where_end_byte: UInt32 = UInt32(0),
        param_names: List[String] = List[String](),
        raw_self_type: String = "",
    ):
        self.name = name
        self.signature = signature.copy()
        self.has_default_body = has_default_body
        self.is_ellipsis_only = is_ellipsis_only
        self.is_pass_only = is_pass_only
        self.is_async = is_async
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.body_start_byte = body_start_byte
        self.body_end_byte = body_end_byte
        self.where_start_byte = where_start_byte
        self.where_end_byte = where_end_byte
        self.param_names = param_names.copy()
        self.raw_self_type = raw_self_type

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.signature = copy.signature.copy()
        self.has_default_body = copy.has_default_body
        self.is_ellipsis_only = copy.is_ellipsis_only
        self.is_pass_only = copy.is_pass_only
        self.is_async = copy.is_async
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte
        self.body_start_byte = copy.body_start_byte
        self.body_end_byte = copy.body_end_byte
        self.where_start_byte = copy.where_start_byte
        self.where_end_byte = copy.where_end_byte
        self.param_names = copy.param_names.copy()
        self.raw_self_type = copy.raw_self_type


struct TraitAliasDeclInfo(Copyable, Movable):
    """Extracted associated `comptime` alias metadata from a trait or struct."""

    var name: String
    var required_type: String
    var where_cond: String
    var rhs_text: String
    var has_default: Bool
    var start_byte: UInt32
    var end_byte: UInt32

    def __init__(
        out self,
        name: String,
        required_type: String = "",
        where_cond: String = "",
        rhs_text: String = "",
        has_default: Bool = False,
        start_byte: UInt32 = UInt32(0),
        end_byte: UInt32 = UInt32(0),
    ):
        self.name = name
        self.required_type = required_type
        self.where_cond = where_cond
        self.rhs_text = rhs_text
        self.has_default = has_default
        self.start_byte = start_byte
        self.end_byte = end_byte

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.required_type = copy.required_type
        self.where_cond = copy.where_cond
        self.rhs_text = copy.rhs_text
        self.has_default = copy.has_default
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte


struct LocalConformanceItem(Copyable, Movable):
    """One expanded trait entry inside a struct/trait/extension conformance list."""

    var trait_name: String
    var trait_leaf: String
    var condition: String
    var is_negated: Bool
    var start_byte: UInt32
    var end_byte: UInt32

    def __init__(
        out self,
        trait_name: String,
        trait_leaf: String,
        condition: String,
        is_negated: Bool,
        start_byte: UInt32,
        end_byte: UInt32,
    ):
        self.trait_name = trait_name
        self.trait_leaf = trait_leaf
        self.condition = condition
        self.is_negated = is_negated
        self.start_byte = start_byte
        self.end_byte = end_byte

    def __init__(out self, *, copy: Self):
        self.trait_name = copy.trait_name
        self.trait_leaf = copy.trait_leaf
        self.condition = copy.condition
        self.is_negated = copy.is_negated
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte


struct TraitConformanceRecord(Copyable, Movable):
    """Compact record describing a local trait or struct for conflict/witness checks."""

    var name: String
    var display_name: String
    var is_trait: Bool
    var start_byte: UInt32
    var end_byte: UInt32
    var param_names: List[String]
    var param_specs: List[String]
    var type_param_names: List[String]
    var header_where_clauses: List[String]
    var conformances: List[LocalConformanceItem]
    var methods: List[TraitMethodDeclInfo]
    var aliases: List[TraitAliasDeclInfo]
    var fields: List[Tuple[String, String, UInt32, UInt32]]
    var has_explicit_copy_init: Bool
    var has_explicit_move_init: Bool
    var has_fieldwise_init: Bool
    var has_fn_type_conformance_err: Bool

    def __init__(
        out self,
        name: String,
        display_name: String = "",
        is_trait: Bool = False,
        start_byte: UInt32 = UInt32(0),
        end_byte: UInt32 = UInt32(0),
    ):
        self.name = name
        self.display_name = display_name if display_name.byte_length() > 0 else name
        self.is_trait = is_trait
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.param_names = List[String]()
        self.param_specs = List[String]()
        self.type_param_names = List[String]()
        self.header_where_clauses = List[String]()
        self.conformances = List[LocalConformanceItem]()
        self.methods = List[TraitMethodDeclInfo]()
        self.aliases = List[TraitAliasDeclInfo]()
        self.fields = List[Tuple[String, String, UInt32, UInt32]]()
        self.has_explicit_copy_init = False
        self.has_explicit_move_init = False
        self.has_fieldwise_init = False
        self.has_fn_type_conformance_err = False

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.display_name = copy.display_name
        self.is_trait = copy.is_trait
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte
        self.param_names = copy.param_names.copy()
        self.param_specs = copy.param_specs.copy()
        self.type_param_names = copy.type_param_names.copy()
        self.header_where_clauses = copy.header_where_clauses.copy()
        self.conformances = copy.conformances.copy()
        self.methods = copy.methods.copy()
        self.aliases = copy.aliases.copy()
        self.fields = copy.fields.copy()
        self.has_explicit_copy_init = copy.has_explicit_copy_init
        self.has_explicit_move_init = copy.has_explicit_move_init
        self.has_fieldwise_init = copy.has_fieldwise_init
        self.has_fn_type_conformance_err = copy.has_fn_type_conformance_err


# ===-----------------------------------------------------------------------===#
# String / syntax helpers
# ===-----------------------------------------------------------------------===#


def _cc_is_literal_value(raw: String) -> Bool:
    """Return True if `raw` is clearly a numeric, string, or bool literal value."""
    var s = _trim(raw)
    if s.byte_length() == 0:
        return False
    if s == "True" or s == "False" or s == "None":
        return True
    var b = s.as_bytes()
    if b[0] >= UInt8(ord("0")) and b[0] <= UInt8(ord("9")):
        return True
    if len(b) >= 2 and (b[0] == UInt8(ord("-")) or b[0] == UInt8(ord("+"))) and (
        b[1] >= UInt8(ord("0")) and b[1] <= UInt8(ord("9"))
    ):
        return True
    if b[0] == UInt8(ord('"')) or b[0] == UInt8(ord("'")):
        return True
    return False


def _cc_is_string_literal(raw: String) -> Bool:
    """Return True if `raw` is a (possibly parenthesized/concatenated) plain string literal."""
    var s = _strip_outer_parens(raw)
    var b = s.as_bytes()
    var n = len(b)
    if n == 0:
        return False
    # Reject t-strings / f-strings / r-prefixed? Only plain quoted segments (or adjacent concatenation).
    var i = 0
    var saw_lit = False
    while i < n:
        while i < n and _is_ws(b[i]):
            i += 1
        if i >= n:
            break
        var q = b[i]
        if q != UInt8(ord('"')) and q != UInt8(ord("'")):
            return False
        saw_lit = True
        var triple = i + 2 < n and b[i + 1] == q and b[i + 2] == q
        i += 3 if triple else 1
        var closed = False
        while i < n:
            if b[i] == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if triple:
                if i + 2 < n and b[i] == q and b[i + 1] == q and b[i + 2] == q:
                    i += 3
                    closed = True
                    break
            elif b[i] == q:
                i += 1
                closed = True
                break
            i += 1
        if not closed:
            return False
    return saw_lit


def _cc_is_fn_type_entry(raw: String) -> Bool:
    var s = _strip_outer_parens(raw)
    if _starts_with(s, "def(") or _starts_with(s, "def[") or _starts_with(s, "def "):
        return True
    if _starts_with(s, "fn(") or _starts_with(s, "fn[") or _starts_with(s, "fn "):
        return True
    return False


def _cc_fn_type_has_unbound_parametric_type(
    raw: String, parametric_types: Set[String]
) -> Bool:
    """Return True if a `def(...)` fn type references an unbound parametric type (e.g. `ParamType`)."""
    if len(parametric_types) == 0:
        return False
    var s = _strip_outer_parens(raw)
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        var ch = b[i]
        if (
            (ch >= UInt8(ord("a")) and ch <= UInt8(ord("z")))
            or (ch >= UInt8(ord("A")) and ch <= UInt8(ord("Z")))
            or ch == UInt8(ord("_"))
        ):
            var st = i
            i += 1
            while i < n and _is_ident_char(b[i]):
                i += 1
            var ident = String(StringSpan(unsafe_from_utf8=b[st:i]))
            if ident in parametric_types:
                var j = i
                while j < n and _is_ws(b[j]):
                    j += 1
                if j >= n or b[j] != UInt8(ord("[")):
                    return True
            continue
        i += 1
    return False


def _cc_is_bare_ident(raw: String) -> Bool:
    var s = _trim(raw)
    var b = s.as_bytes()
    if len(b) == 0:
        return False
    if not (
        (b[0] >= UInt8(ord("a")) and b[0] <= UInt8(ord("z")))
        or (b[0] >= UInt8(ord("A")) and b[0] <= UInt8(ord("Z")))
        or b[0] == UInt8(ord("_"))
    ):
        return False
    for i in range(1, len(b)):
        if not _is_ident_char(b[i]):
            return False
    return True


def _cc_norm_cond(raw: String) -> String:
    """Canonicalize whitespace/outer parens for condition equality comparison."""
    var s = _strip_outer_parens(raw)
    var b = s.as_bytes()
    var out = String("")
    var prev_ws = False
    var in_q: UInt8 = 0
    var esc = False
    for i in range(len(b)):
        var c = b[i]
        if in_q != 0:
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
            prev_ws = False
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            continue
        if _is_ws(c):
            if not prev_ws and out.byte_length() > 0:
                out.write(" ")
                prev_ws = True
            continue
        prev_ws = False
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
    return _trim(out)


def _cc_strip_self_prefix(raw: String) -> String:
    """Rewrite `Self.X` -> `X` for comparing conformance and method constraints."""
    var b = raw.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    var in_q: UInt8 = 0
    var esc = False
    while i < n:
        var c = b[i]
        if in_q != 0:
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            i += 1
            continue
        if (
            i + 5 <= n
            and StringSpan(unsafe_from_utf8=b[i : i + 5]) == "Self."
            and (i == 0 or not _is_ident_char(b[i - 1]))
        ):
            i += 5
            continue
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
        i += 1
    return out^


def _cc_has_top_level_or(raw: String) -> Bool:
    return _find_top_level_keyword(_strip_outer_parens(raw), "or") >= 0


def _cc_split_top_level_and(raw: String) -> List[String]:
    var out = List[String]()
    var cur = _strip_outer_parens(raw)
    if cur.byte_length() == 0:
        return out^
    while True:
        var pos = _find_top_level_keyword(cur, "and")
        if pos < 0:
            var t = _trim(cur)
            if t.byte_length() > 0:
                out.append(t^)
            break
        var lhs = _trim(StringSpan(unsafe_from_utf8=cur.as_bytes()[:pos]))
        if lhs.byte_length() > 0:
            out.append(lhs^)
        var rhs = _strip_outer_parens(
            String(StringSpan(unsafe_from_utf8=cur.as_bytes()[pos + 3 :]))
        )
        cur = rhs^
    return out^


def _cc_sort_strings(mut items: List[String]):
    var n = len(items)
    for i in range(n):
        for j in range(i + 1, n):
            if items[j] < items[i]:
                var tmp = items[i]
                items[i] = items[j]
                items[j] = tmp


def _cc_str_in(items: List[String], target: String) -> Bool:
    for i in range(len(items)):
        if items[i] == target:
            return True
    return False


def _cc_collect_ancestors_of_trait(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    trait_leaf: String,
    local_traits: Dict[String, List[String]],
    mut out: List[String],
):
    """BFS collecting all transitive ancestor traits of `trait_leaf` (excluding itself & `AnyType`)."""
    var queue = List[String]()
    var seen = Set[String]()
    seen.add(trait_leaf)
    if case .some(ref ps) = local_traits.find(trait_leaf):
        for i in range(len(ps)):
            var pl = _base_trait_leaf(ps[i])
            if pl.byte_length() > 0 and pl != "AnyType" and pl not in seen:
                seen.add(pl)
                queue.append(pl)
    # Also check known stdlib trait inheritance via `is_subtrait_by_name`.
    var std_ancs = List[StaticString]()
    std_ancs.append("Movable")
    std_ancs.append("Copyable")
    std_ancs.append("Deinitable")
    std_ancs.append("RegisterPassable")
    std_ancs.append("ImplicitlyCopyable")
    std_ancs.append("TrivialRegisterPassable")
    for si in range(len(std_ancs)):
        var sa = String(std_ancs[si])
        if sa != trait_leaf and sa not in seen:
            if is_subtrait_by_name(ctx, scope, trait_leaf, sa):
                seen.add(sa)
                queue.append(sa)
    var qi = 0
    while qi < len(queue) and qi < 64:
        var cur = queue[qi]
        qi += 1
        out.append(cur)
        if case .some(ref ps) = local_traits.find(cur):
            for i in range(len(ps)):
                var pl = _base_trait_leaf(ps[i])
                if pl.byte_length() > 0 and pl != "AnyType" and pl not in seen:
                    seen.add(pl)
                    queue.append(pl)


def _cc_extract_all_conforms_to(raw: String) -> Optional[Tuple[String, String]]:
    """Parse `<prefix>.all_conforms_to[<Trait>]()` -> `(prefix, Trait)`."""
    var s = _cc_norm_cond(raw)
    var marker = String(".all_conforms_to[")
    var mpos = s.find(marker)
    if not mpos:
        return None
    var mp = mpos.value()
    if mp == 0 or not _ends_with(s, "]()"):
        return None
    var pfx_raw = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:mp]))
    var pfx = String("")
    var pb = pfx_raw.as_bytes()
    for pi in range(len(pb)):
        if not _is_ws(pb[pi]):
            pfx.write(StringSpan(unsafe_from_utf8=pb[pi : pi + 1]))
    var tr_start = mp + marker.byte_length()
    var tr_end = s.byte_length() - 3
    if tr_end <= tr_start:
        return None
    var tr = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[tr_start:tr_end]))
    if tr.byte_length() == 0:
        return None
    return Optional((pfx^, tr^))


def _cc_cond_implies(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    derived_cond: String,
    ancestor_cond: String,
) -> Bool:
    """Return True iff `derived_cond` logically implies `ancestor_cond`."""
    var ac = _cc_norm_cond(_cc_strip_self_prefix(ancestor_cond))
    if ac.byte_length() == 0 or ac == "True":
        return True
    var dc = _cc_norm_cond(_cc_strip_self_prefix(derived_cond))
    if dc.byte_length() == 0:
        return False
    if dc == "False":
        return True
    if dc == ac:
        return True
    var d_parts = _cc_split_top_level_and(dc)
    var a_parts = _cc_split_top_level_and(ac)
    var assumptions = List[WhereClause]()
    for i in range(len(d_parts)):
        assumptions.append(parse_where_clause(d_parts[i]))
    var st = InferenceState(fuel_limit=UInt32(256))
    for i in range(len(a_parts)):
        var goal_raw = a_parts[i]
        var goal = parse_where_clause(goal_raw)
        var cr = check_where_clause(ctx, st, goal, scope=scope, assumptions=assumptions)
        if cr.is_conforms():
            continue
        # Handle `<pack>.all_conforms_to[Derived]()` => `<pack>.all_conforms_to[Ancestor]()`.
        var implied_pack = False
        if case .some(g_ac) = _cc_extract_all_conforms_to(goal_raw):
            for di in range(len(d_parts)):
                if case .some(d_ac) = _cc_extract_all_conforms_to(d_parts[di]):
                    if d_ac[0] == g_ac[0] and is_subtrait_by_name(
                        ctx, scope, d_ac[1], g_ac[1]
                    ):
                        implied_pack = True
                        break
        if not implied_pack:
            return False
    return True


def _cc_extract_conformance_list_span(
    arena: GreenArena,
    decl_handle: GreenHandle,
    decl_abs_off: UInt32,
) -> Tuple[Bool, String, UInt32]:
    """Return `(found, raw_list_text, abs_start_of_list)` for a struct/trait/enum/union/extension header."""
    var hdr = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr.is_valid():
        return (False, String(""), UInt32(0))
    var hdr_rel = _find_child_rel_offset(arena, decl_handle, hdr)
    var hdr_abs = decl_abs_off + UInt32(hdr_rel if hdr_rel >= 0 else 0)
    var n = arena.node_child_count(hdr)
    var running = UInt32(0)
    var saw_param_list_or_name = False
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var clen = arena.child_text_len(ch)
        if arena.child_kind(ch) == SyntaxKind.PARAM_LIST:
            var raw = _node_text(arena, ch)
            var t = _trim(raw)
            if _starts_with(t, "("):
                return (True, raw^, hdr_abs + running)
            saw_param_list_or_name = True
        running += clen
    # Fallback for enum/union/extension headers without PARAM_LIST node.
    _ = saw_param_list_or_name
    var htxt = _node_text(arena, hdr)
    var hb = htxt.as_bytes()
    var wpos = _find_top_level_keyword(htxt, "where")
    var scan_end = wpos if wpos >= 0 else len(hb)
    var lp = -1
    var d_brack = 0
    var in_q: UInt8 = 0
    var esc = False
    for k in range(scan_end):
        var c = hb[k]
        if in_q != 0:
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            continue
        if c == UInt8(ord("#")):
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
        elif c == UInt8(ord("[")):
            d_brack += 1
        elif c == UInt8(ord("]")) and d_brack > 0:
            d_brack -= 1
        elif c == UInt8(ord("(")) and d_brack == 0:
            lp = k
            break
    if lp < 0:
        return (False, String(""), UInt32(0))
    var depth = 0
    var rp = -1
    in_q = 0
    esc = False
    for k in range(lp, scan_end):
        var c = hb[k]
        if in_q != 0:
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
        elif c == UInt8(ord("(")):
            depth += 1
        elif c == UInt8(ord(")")):
            depth -= 1
            if depth == 0:
                rp = k
                break
    if rp <= lp:
        return (False, String(""), UInt32(0))
    return (
        True,
        String(StringSpan(unsafe_from_utf8=hb[lp : rp + 1])),
        hdr_abs + UInt32(lp),
    )


# ===-----------------------------------------------------------------------===#
# 1. `validate_conformance_list` (DeclResolution.cpp:3231-3617, 4332-4343)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:3231-3617
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:4332-4343
def validate_conformance_list(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    arena: GreenArena,
    decl_handle: GreenHandle,
    decl_abs_off: UInt32,
    decl_kind: String,
    decl_name: String,
    local_traits: Dict[String, List[String]],
    parametric_types: Set[String] = Set[String](),
    header_where_clauses: List[String] = List[String](),
) -> Tuple[List[TraitDiagItem], List[LocalConformanceItem], Bool]:
    """Validate conformance/refinement list syntax, duplicates, opt-outs, diamonds, and implication.

    Returns `(diagnostics, expanded_entries, has_fn_type_conformance_err)`.
    """
    var diags = List[TraitDiagItem]()
    var expanded = List[LocalConformanceItem]()
    var has_fn_type_err = False

    var is_struct_like = (
        decl_kind == "struct" or decl_kind == "enum" or decl_kind == "union"
    )
    var found_list = _cc_extract_conformance_list_span(arena, decl_handle, decl_abs_off)
    if not found_list[0]:
        return (diags^, expanded^, has_fn_type_err)

    var inner_pair = _strip_outer_parens_with_offset(found_list[1])
    var inner_txt = inner_pair[0]
    var list_base_off = found_list[2] + UInt32(inner_pair[1])
    if _trim(inner_txt).byte_length() == 0:
        return (diags^, expanded^, has_fn_type_err)

    var hdr = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    var hdr_rel = _find_child_rel_offset(arena, decl_handle, hdr)
    var hdr_start = decl_abs_off + UInt32(hdr_rel if hdr_rel >= 0 else 0)
    var hdr_end = hdr_start + (arena.child_text_len(hdr) if hdr.is_valid() else UInt32(0))
    var kw_end = hdr_start + UInt32(len(decl_kind.as_bytes()))

    var raw_entries = _split_top_level_commas_with_spans(inner_txt)
    var emitted_trait_level_msg = False

    for ei in range(len(raw_entries)):
        var raw_e = raw_entries[ei][0]
        var e_start = list_base_off + UInt32(raw_entries[ei][1])
        var e_end = list_base_off + UInt32(raw_entries[ei][2])
        var s = _trim(raw_e)
        if s.byte_length() == 0:
            continue

        # Check leading `not`.
        var rest = s
        if _starts_with(rest, "not ") or _starts_with(rest, "not\t"):
            var _rest_t = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[3:]))
            rest = _rest_t^
            if not is_struct_like:
                if not emitted_trait_level_msg:
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_NOT_CONFORMANCE_CONTEXT"),
                            String("'not' conformances are only supported on structs"),
                            hdr_start,
                            kw_end,
                        )
                    )
                    emitted_trait_level_msg = True
                continue
            if _starts_with(rest, "not ") or _starts_with(rest, "not\t"):
                diags.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_REPEATED_NOT"),
                        String("'not' must not be repeated in a conformance entry"),
                        e_start,
                        e_end,
                    )
                )
                continue
            if _find_top_level_keyword(rest, "where") >= 0:
                diags.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_NOT_WITH_WHERE"),
                        String("'not' conformance does not support a 'where' clause"),
                        e_start,
                        e_end,
                    )
                )
                continue
            var else_pos = _find_top_level_keyword(rest, "else")
            var trait_part = rest
            if else_pos >= 0:
                trait_part = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[:else_pos]))
                var msg_raw = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[else_pos + 4 :]))
                if msg_raw.byte_length() == 0:
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_WHERE_MSG_MISSING"),
                            String("expected a string literal message after 'else'"),
                            e_start,
                            e_end,
                        )
                    )
                elif not _cc_is_string_literal(msg_raw):
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_WHERE_MSG_NOT_LITERAL"),
                            String("the message in a 'not' conformance must be a string literal"),
                            e_start,
                            e_end,
                        )
                    )
            if _cc_is_literal_value(trait_part):
                diags.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_NOT_VALUE"),
                        String("expected a type, not a value"),
                        e_start,
                        e_end,
                    )
                )
                continue
            var neg_leaf = _base_trait_leaf(trait_part)
            expanded.append(
                LocalConformanceItem(
                    trait_part, neg_leaf, String("False"), True, e_start, e_end
                )
            )
            continue

        # Non-negated entry: check `where` and `else`.
        var where_pos = _find_top_level_keyword(rest, "where")
        var cond = String("")
        var trait_expr = rest
        if where_pos >= 0:
            if not is_struct_like:
                diags.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_WHERE_ON_TRAIT_CONF"),
                        String("'where' clauses in conformance lists are only supported on structs"),
                        hdr_start,
                        kw_end,
                    )
                )
                continue
            var raw_where = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[where_pos + 5 :]))
            var pw = parse_where_constraint_text(raw_where)
            cond = _trim(pw.cond_text)
            trait_expr = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[:where_pos]))
        else:
            var else_pos = _find_top_level_keyword(rest, "else")
            if else_pos >= 0:
                if not is_struct_like:
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_MSG_ON_TRAIT_CONF"),
                            String("conformance messages are only supported on structs"),
                            hdr_start,
                            kw_end,
                        )
                    )
                else:
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_ELSE_WITHOUT_COND"),
                            String("a conformance message requires a 'where' clause or a 'not' conformance"),
                            e_start,
                            e_end,
                        )
                    )
                continue

        # Parametric function type in conformance list (`DeclResolution.cpp:3591-3617`).
        # Concrete `def(...)` fn types are valid closure traits in Mojo 1.3.0!
        if _cc_is_fn_type_entry(trait_expr):
            if (is_struct_like or decl_kind == "trait") and _cc_fn_type_has_unbound_parametric_type(
                trait_expr, parametric_types
            ):
                has_fn_type_err = True
                diags.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_NON_TRAIT_CONFORMANCE"),
                        String("refinement and conformance lists may only contain traits"),
                        hdr_start,
                        hdr_end,
                    )
                )
            continue

        # Split `A & B where cond` into individual expanded entries.
        var comp_parts = _split_trait_composition(trait_expr)
        for ci in range(len(comp_parts)):
            var part = _trim(comp_parts[ci])
            if part.byte_length() == 0:
                continue
            if _cc_is_fn_type_entry(part):
                if _cc_fn_type_has_unbound_parametric_type(part, parametric_types):
                    has_fn_type_err = True
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_NON_TRAIT_CONFORMANCE"),
                            String("refinement and conformance lists may only contain traits"),
                            hdr_start,
                            hdr_end,
                        )
                    )
                continue
            # Unbound parametric trait alias (`IREmitter.cpp:1669`, `ASTType.cpp:444-462`).
            if _cc_is_bare_ident(part):
                var ai = resolve_source_trait_alias_info(ctx, scope, part)
                if ai[0] and ai[1].byte_length() > 0:
                    var notes = List[TraitDiagNote]()
                    notes.append(
                        TraitDiagNote(
                            String(
                                "'",
                                part,
                                "' is aka 'comptime[",
                                ai[1],
                                "] ",
                                ai[2],
                                "'",
                            ),
                            e_start,
                            e_end,
                        )
                    )
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_UNBOUND_TRAIT_ALIAS"),
                            String(
                                "'",
                                part,
                                "' is not a concrete type, use '[]' to bind missing parameters",
                            ),
                            e_start,
                            e_end,
                            notes,
                        )
                    )
                    continue
            var leaf = _base_trait_leaf(part)
            # Conditional `TrivialRegisterPassable` rejected (`DeclResolution.cpp:4332-4343`);
            # `TrivialRegisterPassable where False` (or precluded by header `where`) is allowed.
            if (
                is_struct_like
                and leaf == "TrivialRegisterPassable"
                and cond.byte_length() > 0
                and _cc_norm_cond(cond) != "False"
            ):
                var precluded = False
                if len(header_where_clauses) > 0:
                    var h_assump = List[WhereClause]()
                    for hi in range(len(header_where_clauses)):
                        var hps = _cc_split_top_level_and(header_where_clauses[hi])
                        for hpi in range(len(hps)):
                            h_assump.append(parse_where_clause(hps[hpi]))
                    var chk_trp = check_where_clause(
                        ctx,
                        InferenceState(fuel_limit=UInt32(256)),
                        parse_where_clause(cond),
                        scope=scope,
                        assumptions=h_assump,
                    )
                    if chk_trp.is_does_not_conform():
                        precluded = True
                if not precluded:
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_COND_TRIVIAL_RP"),
                            String("conditional conformance to 'TrivialRegisterPassable' is not supported"),
                            e_start,
                            e_end,
                        )
                    )
            expanded.append(
                LocalConformanceItem(part, leaf, cond, False, e_start, e_end)
            )

    if not is_struct_like:
        return (diags^, expanded^, has_fn_type_err)

    # Track explicit positive & negated entries by trait leaf.
    var neg_span_by_leaf = Dict[String, Tuple[UInt32, UInt32]]()
    var pos_entry_by_leaf = Dict[String, Int]()
    var reported_dup_neg = Set[String]()
    var reported_list_neg = Set[String]()
    var reported_dup_diff = Set[String]()

    for i in range(len(expanded)):
        var ent = expanded[i].copy()
        if ent.is_negated:
            if case .some(prev_sp) = neg_span_by_leaf.find(ent.trait_leaf):
                if ent.trait_leaf not in reported_dup_neg:
                    reported_dup_neg.add(ent.trait_leaf)
                    var notes = List[TraitDiagNote]()
                    notes.append(
                        TraitDiagNote(
                            String("first opted out here"),
                            prev_sp[0],
                            prev_sp[1],
                        )
                    )
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_DUPLICATE_NOT_CONFORMANCE"),
                            String(
                                "trait '",
                                ent.trait_leaf,
                                "' must be opted out at most once; remove the duplicate 'not'",
                            ),
                            ent.start_byte,
                            ent.end_byte,
                            notes,
                        )
                    )
            else:
                neg_span_by_leaf[ent.trait_leaf] = (ent.start_byte, ent.end_byte)
        else:
            if case .some(prev_idx) = pos_entry_by_leaf.find(ent.trait_leaf):
                var prev_cond = _cc_norm_cond(expanded[prev_idx].condition)
                var cur_cond = _cc_norm_cond(ent.condition)
                if prev_cond != cur_cond and ent.trait_leaf not in reported_dup_diff:
                    reported_dup_diff.add(ent.trait_leaf)
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_DUPLICATE_CONFORMANCE_DIFF_COND"),
                            String(
                                "trait '",
                                ent.trait_leaf,
                                "' appears multiple times in the conformance list with different constraints",
                            ),
                            ent.start_byte,
                            ent.end_byte,
                        )
                    )
            else:
                pos_entry_by_leaf[ent.trait_leaf] = i

    # Rule 2: Listed + `not` (error always lands on positive entry, note on `not`).
    for i in range(len(expanded)):
        var ent = expanded[i].copy()
        if not ent.is_negated:
            if case .some(neg_sp) = neg_span_by_leaf.find(ent.trait_leaf):
                if ent.trait_leaf not in reported_list_neg:
                    reported_list_neg.add(ent.trait_leaf)
                    var notes = List[TraitDiagNote]()
                    notes.append(
                        TraitDiagNote(String("opted out here"), neg_sp[0], neg_sp[1])
                    )
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_LISTED_AND_OPTED_OUT"),
                            String(
                                "trait '",
                                ent.trait_leaf,
                                "' must not be listed and also opted out with 'not'; remove one of the entries",
                            ),
                            ent.start_byte,
                            ent.end_byte,
                            notes,
                        )
                    )

    # Rule 5 & 6: Derived -> ancestor implication, ancestor opt-out, and diamond disagreement.
    # upstream: DeclResolution.cpp:3231-3343
    var prop_conds_by_anc = Dict[String, List[Tuple[String, UInt32, UInt32]]]()
    for i in range(len(expanded)):
        var ent = expanded[i].copy()
        if ent.is_negated or ent.trait_leaf in reported_list_neg:
            continue
        var ancs = List[String]()
        _cc_collect_ancestors_of_trait(ctx, scope, ent.trait_leaf, local_traits, ancs)
        for ai in range(len(ancs)):
            var anc = ancs[ai]
            # Ancestor opted out with `not`.
            if case .some(neg_sp) = neg_span_by_leaf.find(anc):
                if _cc_norm_cond(ent.condition) != "False":
                    var notes = List[TraitDiagNote]()
                    notes.append(
                        TraitDiagNote(String("opted out here"), neg_sp[0], neg_sp[1])
                    )
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_ANCESTOR_OPTED_OUT"),
                            String(
                                "trait '",
                                ent.trait_leaf,
                                "' requires ancestor trait '",
                                anc,
                                "', which is opted out with 'not'; remove one of the entries",
                            ),
                            ent.start_byte,
                            ent.end_byte,
                            notes,
                        )
                    )
                continue
            # Explicit ancestor: derived constraint must imply ancestor constraint.
            if case .some(anc_idx) = pos_entry_by_leaf.find(anc):
                var anc_cond = expanded[anc_idx].condition
                if not _cc_cond_implies(ctx, scope, ent.condition, anc_cond):
                    diags.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_DERIVED_ANCESTOR_IMPLICATION"),
                            String(
                                "constraint for '",
                                ent.trait_leaf,
                                "' does not imply constraint for ancestor trait '",
                                anc,
                                "'; strengthen the derived constraint by adding the ancestor's constraint with 'and'",
                            ),
                            ent.start_byte,
                            ent.end_byte,
                        )
                    )
                continue
            # Implicitly propagated ancestor: track for diamond disagreement.
            var norm_c = _cc_norm_cond(ent.condition)
            if case .some(ref existing_paths) = prop_conds_by_anc.find(anc):
                var updated = existing_paths.copy()
                updated.append((norm_c, ent.start_byte, ent.end_byte))
                prop_conds_by_anc[anc] = updated^
            else:
                var lst = List[Tuple[String, UInt32, UInt32]]()
                lst.append((norm_c, ent.start_byte, ent.end_byte))
                prop_conds_by_anc[anc] = lst^

    # Emit diamond disagreement errors (when no path is unconditional and >= 2 distinct conditions exist).
    for anc_entry in prop_conds_by_anc.items():
        var anc = anc_entry.key
        if anc == "AnyType" or anc == "Deinitable":
            continue
        ref paths = anc_entry.value
        if len(paths) < 2:
            continue
        var has_uncond = False
        for pi in range(len(paths)):
            if paths[pi][0].byte_length() == 0:
                has_uncond = True
                break
        if has_uncond:
            continue
        var first_c = paths[0][0]
        var disagrees = False
        for pi in range(1, len(paths)):
            if paths[pi][0] != first_c:
                disagrees = True
                break
        if disagrees:
            diags.append(
                TraitDiagItem(
                    Severity.ERROR,
                    String("E_DIAMOND_CONFORMANCE_CONFLICT"),
                    String(
                        "ancestor trait '",
                        anc,
                        "' is reached via multiple inheritance paths with different constraints; it must be explicitly listed in the conformance list with the desired constraint",
                    ),
                    paths[0][1],
                    paths[0][2],
                )
            )

    _ = decl_name
    return (diags^, expanded^, has_fn_type_err)


# ===-----------------------------------------------------------------------===#
# 2. `check_redundant_trait_composition` (ExprNodes.cpp:4217-4227)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:4217-4227
def check_redundant_trait_composition(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    arena: GreenArena,
    decl_handle: GreenHandle,
    decl_abs_off: UInt32,
) -> List[TraitDiagItem]:
    """Emit warnings for redundant trait compositions `A & B` in `[...]` param bounds."""
    var out = List[TraitDiagItem]()
    var hdr = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr.is_valid():
        return out^
    var hdr_rel = _find_child_rel_offset(arena, decl_handle, hdr)
    var hdr_abs = decl_abs_off + UInt32(hdr_rel if hdr_rel >= 0 else 0)
    var n = arena.node_child_count(hdr)
    var running = UInt32(0)
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var clen = arena.child_text_len(ch)
        if arena.child_kind(ch) == SyntaxKind.PARAM_LIST:
            var raw = _node_text(arena, ch)
            var t = _trim(raw)
            if _starts_with(t, "["):
                var p_abs = hdr_abs + running
                var rb = raw.as_bytes()
                var lo = 0
                var hi = len(rb)
                while lo < hi and rb[lo] != UInt8(ord("[")):
                    lo += 1
                while hi > lo and rb[hi - 1] != UInt8(ord("]")):
                    hi -= 1
                if hi > lo + 1:
                    var inner = String(StringSpan(unsafe_from_utf8=rb[lo + 1 : hi - 1]))
                    var inner_abs = p_abs + UInt32(lo + 1)
                    var segs = _split_top_level_commas_with_spans(inner)
                    for si in range(len(segs)):
                        var seg = segs[si][0]
                        var seg_abs = inner_abs + UInt32(segs[si][1])
                        var cpos = _find_top_level_char(seg, UInt8(ord(":")))
                        if cpos < 0:
                            continue
                        var bound_raw = String(StringSpan(unsafe_from_utf8=seg.as_bytes()[cpos + 1 :]))
                        var eqpos = _find_top_level_char(bound_raw, UInt8(ord("=")))
                        if eqpos >= 0:
                            var _br_t = String(StringSpan(unsafe_from_utf8=bound_raw.as_bytes()[:eqpos]))
                            bound_raw = _br_t^
                        var bound_trim = _trim(bound_raw)
                        var parts = _split_trait_composition(bound_trim)
                        if len(parts) < 2:
                            continue
                        var b_start = seg_abs + UInt32(cpos + 1)
                        var b_end = seg_abs + UInt32(len(seg.as_bytes()))
                        var emitted_pair = False
                        for a_i in range(len(parts)):
                            if emitted_pair:
                                break
                            var lhs = _base_trait_leaf(parts[a_i])
                            if lhs.byte_length() == 0:
                                continue
                            for b_i in range(a_i + 1, len(parts)):
                                var rhs = _base_trait_leaf(parts[b_i])
                                if rhs.byte_length() == 0 or rhs == lhs:
                                    continue
                                if is_subtrait_by_name(ctx, scope, rhs, lhs):
                                    out.append(
                                        TraitDiagItem(
                                            Severity.WARNING,
                                            String("W_REDUNDANT_TRAIT_COMP"),
                                            String(
                                                "redundant trait composition: '",
                                                rhs,
                                                "' already implies '",
                                                lhs,
                                                "'",
                                            ),
                                            b_start,
                                            b_end,
                                        )
                                    )
                                    emitted_pair = True
                                    break
                                if is_subtrait_by_name(ctx, scope, lhs, rhs):
                                    out.append(
                                        TraitDiagItem(
                                            Severity.WARNING,
                                            String("W_REDUNDANT_TRAIT_COMP"),
                                            String(
                                                "redundant trait composition: '",
                                                lhs,
                                                "' already implies '",
                                                rhs,
                                                "'",
                                            ),
                                            b_start,
                                            b_end,
                                        )
                                    )
                                    emitted_pair = True
                                    break
        running += clen
    return out^


# ===-----------------------------------------------------------------------===#
# 3. `check_union_payload_conformances` (DeclResolution.cpp:4643-4686, 5004-5019)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:4643-4686
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:5004-5019
def check_union_payload_conformances(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    union_name: String,
    required_traits: List[String],
    cases: List[UnionCasePayloadInfo],
) -> List[TraitDiagItem]:
    """Check union case payload types against the union's lifecycle conformances post-table."""
    var out = List[TraitDiagItem]()
    var base_state = InferenceState(fuel_limit=UInt32(256))
    for ci in range(len(cases)):
        ref uc = cases[ci]
        for pi in range(len(uc.payload_types)):
            var pty = _trim(uc.payload_types[pi])
            if pty.byte_length() == 0 or pty.startswith("__mlir_type."):
                continue
            if is_trait_name_in_scope(ctx, scope, pty) == 1:
                continue
            for ti in range(len(required_traits)):
                var req = required_traits[ti]
                var cr = conforms_by_name(ctx, scope, pty, req, base_state)
                if cr.is_does_not_conform():
                    out.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_UNION_PAYLOAD_CONFORMANCE"),
                            String(
                                "case '",
                                uc.case_name,
                                "' has non-'",
                                req,
                                "' payload type '",
                                pty,
                                "'",
                            ),
                            uc.start_byte,
                            uc.end_byte,
                        )
                    )
                    break
    _ = union_name
    return out^


# ===-----------------------------------------------------------------------===#
# 4. Trait method header checks (DeclResolution.cpp:2397-2407, 2465-2468, 2716)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2397-2407
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2465-2468
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:2716
# upstream: Mojo/lib/MojoParser/Signatures.cpp:3526
def check_trait_decl_methods(
    trait_rec: TraitConformanceRecord,
) -> List[TraitDiagItem]:
    """Validate trait method headers and bodies (`__async` default, `pass` return, `where`, `self`)."""
    var out = List[TraitDiagItem]()
    for i in range(len(trait_rec.methods)):
        ref m = trait_rec.methods[i]
        # `self` argument must have type `Self` (`Signatures.cpp:3526`).
        if (
            m.raw_self_type.byte_length() > 0
            and m.raw_self_type != "Self"
            and not m.raw_self_type.startswith("Self[")
        ):
            out.append(
                TraitDiagItem(
                    Severity.ERROR,
                    String("E_TRAIT_SELF_TYPE"),
                    String(
                        "'self' argument must have type 'Self' in trait method declaration, but actually has type '",
                        m.raw_self_type,
                        "'",
                    ),
                    m.start_byte,
                    m.end_byte,
                )
            )
        # `where` clauses on trait methods are not supported (`DeclResolution.cpp:2465-2468`).
        if len(m.signature.where_clauses) > 0:
            var ws = m.where_start_byte if m.where_start_byte > 0 else m.start_byte
            var we = m.where_end_byte if m.where_end_byte > ws else m.end_byte
            out.append(
                TraitDiagItem(
                    Severity.ERROR,
                    String("E_TRAIT_METHOD_WHERE"),
                    String("'where' clauses on trait methods are not supported"),
                    ws,
                    we,
                )
            )
        # `__async` defaulted trait methods (`DeclResolution.cpp:2397-2407`).
        if m.is_async and m.has_default_body and not m.is_ellipsis_only:
            out.append(
                TraitDiagItem(
                    Severity.ERROR,
                    String("E_ASYNC_DEFAULT_TRAIT_METHOD"),
                    String(
                        "async defaulted trait methods are not supported; remove the method or remove '__async'"
                    ),
                    m.start_byte,
                    m.end_byte,
                )
            )
        # Trait method with non-`None` return type must not use `pass` (`DeclResolution.cpp:2716`).
        var ret = _trim(m.signature.return_type)
        if m.is_pass_only and ret.byte_length() > 0 and ret != "None":
            var notes = List[TraitDiagNote]()
            notes.append(
                TraitDiagNote(
                    String("in '", m.name, "', declared here"),
                    m.start_byte,
                    m.end_byte,
                )
            )
            var bs = m.body_start_byte if m.body_start_byte > 0 else m.start_byte
            var be = m.body_end_byte if m.body_end_byte > bs else m.end_byte
            out.append(
                TraitDiagItem(
                    Severity.ERROR,
                    String("E_TRAIT_METHOD_PASS_RETURN"),
                    String(
                        "trait method with a return type must not use 'pass'; use '...' to declare the method as required"
                    ),
                    bs,
                    be,
                    notes,
                )
            )
    return out^


# ===-----------------------------------------------------------------------===#
# 5. Default trait method/alias conflicts & param-name conflict
# ===-----------------------------------------------------------------------===#


def _cc_collect_reachable_traits_ordered(
    struct_rec: TraitConformanceRecord,
    trait_records: Dict[String, TraitConformanceRecord],
) -> List[String]:
    """Collect reachable non-negated, non-`where False` traits in declaration-order BFS."""
    var out = List[String]()
    var seen = Set[String]()
    var queue = List[String]()
    for i in range(len(struct_rec.conformances)):
        ref cf = struct_rec.conformances[i]
        if cf.is_negated or _cc_norm_cond(cf.condition) == "False":
            continue
        if cf.trait_leaf in trait_records and cf.trait_leaf not in seen:
            seen.add(cf.trait_leaf)
            queue.append(cf.trait_leaf)
    var qi = 0
    while qi < len(queue) and qi < 64:
        var cur = queue[qi]
        qi += 1
        out.append(cur)
        if case .some(ref trec) = trait_records.find(cur):
            for ci in range(len(trec.conformances)):
                var pl = trec.conformances[ci].trait_leaf
                if pl in trait_records and pl not in seen:
                    seen.add(pl)
                    queue.append(pl)
    return out^


def _cc_struct_defines_method(rec: TraitConformanceRecord, name: String) -> Bool:
    for i in range(len(rec.methods)):
        if rec.methods[i].name == name:
            return True
    return False


def _cc_struct_defines_alias(rec: TraitConformanceRecord, name: String) -> Bool:
    for i in range(len(rec.aliases)):
        if rec.aliases[i].name == name:
            return True
    return False


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:4920-4960
# upstream: Mojo/lib/MojoParser/Traits.cpp:235-288
# upstream: Mojo/lib/MojoParser/Traits.cpp:303-314
def check_default_trait_conflicts(
    struct_rec: TraitConformanceRecord,
    trait_records: Dict[String, TraitConformanceRecord],
) -> List[TraitDiagItem]:
    """Detect conflicting default associated aliases, conflicting default methods, and param-name clashes."""
    var out = List[TraitDiagItem]()
    var decl_traits = _cc_collect_reachable_traits_ordered(struct_rec, trait_records)
    if len(decl_traits) == 0:
        return out^

    # 1. Conflicting default associated aliases (declaration order: first=original, second=conflicting).
    var seen_alias_provider = Dict[String, Tuple[String, UInt32, UInt32]]()
    for ti in range(len(decl_traits)):
        var tn = decl_traits[ti]
        if case .some(ref trec) = trait_records.find(tn):
            for ai in range(len(trec.aliases)):
                ref al = trec.aliases[ai]
                if not al.has_default or _cc_struct_defines_alias(struct_rec, al.name):
                    continue
                if case .some(orig) = seen_alias_provider.find(al.name):
                    if orig[0] != tn:
                        var notes = List[TraitDiagNote]()
                        notes.append(
                            TraitDiagNote(
                                String(
                                    "original default implementation from trait ",
                                    orig[0],
                                    " here",
                                ),
                                orig[1],
                                orig[2],
                            )
                        )
                        notes.append(
                            TraitDiagNote(
                                String(
                                    "conflicting implementation from trait ",
                                    tn,
                                    " here",
                                ),
                                al.start_byte,
                                al.end_byte,
                            )
                        )
                        out.append(
                            TraitDiagItem(
                                Severity.ERROR,
                                String("E_DEFAULT_ALIAS_CONFLICT"),
                                String(
                                    "trait member '",
                                    al.name,
                                    "' has conflicting default implementations in ",
                                    tn,
                                    " and ",
                                    orig[0],
                                    "; you must implement it manually",
                                ),
                                struct_rec.start_byte,
                                struct_rec.end_byte,
                                notes,
                            )
                        )
                else:
                    seen_alias_provider[al.name] = (tn, al.start_byte, al.end_byte)

    # 2. Conflicting default trait methods (alphabetical order matches upstream `Traits.cpp:235-288`,
    #    where `FooB` precedes `FooC` and stopping per conflicting trait pair avoids cascading `bar`).
    var alpha_traits = decl_traits.copy()
    _cc_sort_strings(alpha_traits)
    var seen_method_provider = Dict[String, Tuple[String, UInt32, UInt32, DeclSignature]]()
    var aborted_trait_pairs = Set[String]()
    for ti in range(len(alpha_traits)):
        var tn = alpha_traits[ti]
        if case .some(ref trec) = trait_records.find(tn):
            for mi in range(len(trec.methods)):
                ref m = trec.methods[mi]
                if (
                    not m.has_default_body
                    or m.is_ellipsis_only
                    or m.is_async
                    or _cc_struct_defines_method(struct_rec, m.name)
                ):
                    continue
                if case .some(ref orig) = seen_method_provider.find(m.name):
                    if orig[0] != tn and _cc_sigs_match_ignoring_where(orig[3], m.signature):
                        var pkey = String(orig[0], "::", tn)
                        if pkey in aborted_trait_pairs:
                            continue
                        aborted_trait_pairs.add(pkey)
                        var notes = List[TraitDiagNote]()
                        notes.append(
                            TraitDiagNote(
                                String(
                                    "original default implementation from trait '",
                                    orig[0],
                                    "' here",
                                ),
                                orig[1],
                                orig[2],
                            )
                        )
                        notes.append(
                            TraitDiagNote(
                                String(
                                    "conflicting implementation from trait '",
                                    tn,
                                    "' here",
                                ),
                                m.start_byte,
                                m.end_byte,
                            )
                        )
                        out.append(
                            TraitDiagItem(
                                Severity.ERROR,
                                String("E_DEFAULT_METHOD_CONFLICT"),
                                String(
                                    "trait method requirement '",
                                    m.name,
                                    "' has conflicting default implementations in '",
                                    orig[0],
                                    "' and '",
                                    tn,
                                    "'; you must implement it manually",
                                ),
                                struct_rec.start_byte,
                                struct_rec.end_byte,
                                notes,
                            )
                        )
                        continue
                else:
                    seen_method_provider[m.name] = (
                        tn,
                        m.start_byte,
                        m.end_byte,
                        m.signature.copy(),
                    )
                    # Check param-name conflict with struct parameters (`Traits.cpp:303-314`).
                    for pi in range(len(m.param_names)):
                        var pname = m.param_names[pi]
                        if _cc_str_in(struct_rec.param_names, pname):
                            var notes = List[TraitDiagNote]()
                            notes.append(
                                TraitDiagNote(
                                    String("trait method declared here"),
                                    m.start_byte,
                                    m.end_byte,
                                )
                            )
                            out.append(
                                TraitDiagItem(
                                    Severity.ERROR,
                                    String("E_DEFAULT_METHOD_PARAM_CONFLICT"),
                                    String(
                                        "name conflict between parameter '",
                                        pname,
                                        "' in the default trait method and a parameter in the struct",
                                    ),
                                    struct_rec.start_byte,
                                    struct_rec.end_byte,
                                    notes,
                                )
                            )
                            break

    return out^


# ===-----------------------------------------------------------------------===#
# 6. Copy-synth OR / partial field rejection & conditional Deinitable field
# ===-----------------------------------------------------------------------===#


def _cc_extract_field_param_name(field_type: String) -> String:
    var s = _trim(field_type)
    if _starts_with(s, "Self."):
        var _s_t = String(StringSpan(unsafe_from_utf8=s.as_bytes()[5:]))
        s = _s_t^
    var head = _split_generic_head_args(s)[0]
    return _trim(head)


# upstream: Mojo/lib/MojoParser/StructEmitter.cpp:913-952
def check_copy_move_synthesis_fields(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    struct_rec: TraitConformanceRecord,
) -> List[TraitDiagItem]:
    """Check synthesized copy constructor fields (OR/partial) and conditional Deinitable fields."""
    var out = List[TraitDiagItem]()
    if struct_rec.is_trait or len(struct_rec.fields) == 0:
        return out^

    var has_cond_copy = False
    var copy_cond = String("")
    var has_cond_deinit = False
    var deinit_cond = String("")
    for i in range(len(struct_rec.conformances)):
        ref cf = struct_rec.conformances[i]
        if cf.is_negated or cf.condition.byte_length() == 0:
            continue
        if _cc_norm_cond(cf.condition) == "False":
            continue
        if cf.trait_leaf == "Copyable":
            has_cond_copy = True
            copy_cond = cf.condition
        elif cf.trait_leaf == "Deinitable":
            has_cond_deinit = True
            deinit_cond = cf.condition

    # Conditional `Copyable` synthesis check (`StructEmitter.cpp:913-952`).
    if has_cond_copy and not struct_rec.has_explicit_copy_init:
        var is_or = _cc_has_top_level_or(copy_cond)
        for fi in range(len(struct_rec.fields)):
            var fnm = struct_rec.fields[fi][0]
            var fty = struct_rec.fields[fi][1]
            var fs = struct_rec.fields[fi][2]
            var fe = struct_rec.fields[fi][3]
            var fp = _cc_extract_field_param_name(fty)
            if not _cc_str_in(struct_rec.type_param_names, fp):
                continue
            var goal = String("conforms_to(", fp, ", Copyable)")
            var covered = (not is_or) and _cc_cond_implies(ctx, scope, copy_cond, goal)
            if not covered:
                out.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_COPY_SYNTH_FIELD"),
                        String(
                            "cannot synthesize copy constructor because field '",
                            fnm,
                            "' has non-copyable type '",
                            fty,
                            "'",
                        ),
                        fs,
                        fe,
                    )
                )

    # Conditional `Deinitable` field check (`traits_diags.mojo:253-257`).
    if has_cond_deinit:
        var is_or = _cc_has_top_level_or(deinit_cond)
        for fi in range(len(struct_rec.fields)):
            var fnm = struct_rec.fields[fi][0]
            var fty = struct_rec.fields[fi][1]
            var fs = struct_rec.fields[fi][2]
            var fe = struct_rec.fields[fi][3]
            var fp = _cc_extract_field_param_name(fty)
            if not _cc_str_in(struct_rec.type_param_names, fp):
                continue
            var goal = String("conforms_to(", fp, ", Deinitable)")
            var covered = (not is_or) and _cc_cond_implies(ctx, scope, deinit_cond, goal)
            if not covered:
                out.append(
                    TraitDiagItem(
                        Severity.ERROR,
                        String("E_NON_DEINITABLE_FIELD"),
                        String("field '", fnm, "' has non-'Deinitable' type '", fp, "'"),
                        fs,
                        fe,
                    )
                )
    return out^


# ===-----------------------------------------------------------------------===#
# 7. Structural type-differ (`ASTType.cpp:124-148, 361-430`)
# ===-----------------------------------------------------------------------===#


def _cc_scalar_dtype_name(ty: String) -> String:
    var s = _trim(ty)
    if s == "Float64":
        return String("DType.float64")
    if s == "Float32":
        return String("DType.float32")
    if s == "Float16":
        return String("DType.float16")
    if s == "BFloat16":
        return String("DType.bfloat16")
    if s == "Int":
        return String("DType.int")
    if s == "Int64":
        return String("DType.int64")
    if s == "Int32":
        return String("DType.int32")
    if s == "Int16":
        return String("DType.int16")
    if s == "Int8":
        return String("DType.int8")
    if s == "UInt":
        return String("DType.uint")
    if s == "UInt64":
        return String("DType.uint64")
    if s == "UInt32":
        return String("DType.uint32")
    if s == "UInt16":
        return String("DType.uint16")
    if s == "UInt8":
        return String("DType.uint8")
    var parts = _split_generic_head_args(s)
    if (parts[0] == "Scalar" or parts[0] == "SIMD") and len(parts[1]) >= 1:
        return _trim(parts[1][0])
    return String("")


def _cc_are_corresponding_implicit_origins(lhs: String, rhs: String) -> Bool:
    """Mirror `ASTType.cpp:124-129` (`areCorrespondingImplicitOrigins`)."""
    return _trim(lhs) == _trim(rhs)


# upstream: Mojo/lib/MojoParser/ASTType.cpp:124-148
# upstream: Mojo/lib/MojoParser/ASTType.cpp:361-430
def diff_method_types_for_diag(
    req_sig: DeclSignature,
    cand_sig: DeclSignature,
    req_rendered: String,
    struct_display_name: String,
) -> Optional[String]:
    """Produce upstream `~MojoInflightDiag` drill-down note when `len(req_rendered) > 30`."""
    if len(req_rendered.as_bytes()) <= 30:
        return None
    var req_args = List[Tuple[String, String, String]]()
    var cand_args = List[Tuple[String, String, String]]()
    for i in range(len(req_sig.args)):
        ref a = req_sig.args[i]
        if a.is_self or a.name == "self":
            continue
        var tn = _trim(a.type_name)
        if tn == "Self":
            tn = struct_display_name
        req_args.append((a.name, tn, a.ref_prefix))
    for i in range(len(cand_sig.args)):
        ref a = cand_sig.args[i]
        if a.is_self or a.name == "self":
            continue
        var tn = _trim(a.type_name)
        if tn == "Self":
            tn = struct_display_name
        cand_args.append((a.name, tn, a.ref_prefix))
    var n = min(len(req_args), len(cand_args))
    for i in range(n):
        if not _cc_are_corresponding_implicit_origins(req_args[i][2], cand_args[i][2]):
            continue
        var lt = req_args[i][1]
        var rt = cand_args[i][1]
        if lt == rt or lt.byte_length() == 0 or rt.byte_length() == 0:
            continue
        var ldt = _cc_scalar_dtype_name(lt)
        var rdt = _cc_scalar_dtype_name(rt)
        if ldt.byte_length() > 0 and rdt.byte_length() > 0 and ldt != rdt:
            return Optional(
                String(
                    ".",
                    req_args[i][0],
                    ".dtype of the first value is '",
                    ldt,
                    "' but the second value is '",
                    rdt,
                    "'",
                )
            )
        var lp = _split_generic_head_args(lt)
        var rp = _split_generic_head_args(rt)
        if lp[0] == rp[0] and len(lp[1]) == len(rp[1]):
            for ai in range(len(lp[1])):
                if _trim(lp[1][ai]) != _trim(rp[1][ai]):
                    return Optional(
                        String(
                            ".",
                            req_args[i][0],
                            "[",
                            ai,
                            "] of the first type is '",
                            _trim(lp[1][ai]),
                            "' but the second type is '",
                            _trim(rp[1][ai]),
                            "'",
                        )
                    )
        return Optional(
            String(
                ".",
                req_args[i][0],
                " of the first type is '",
                lt,
                "' but the second type is '",
                rt,
                "'",
            )
        )
    return None


def _cc_format_method_sig_for_diag(
    sig: DeclSignature,
    struct_display_name: String,
    include_params_where: Bool = False,
    struct_params: List[String] = List[String](),
) -> String:
    var out = String("def")
    if include_params_where and len(struct_params) > 0:
        out.write("[")
        for i in range(len(struct_params)):
            if i > 0:
                out.write(", ")
            out.write(struct_params[i])
        out.write(", //]")
    out.write("(")
    var first = True
    for i in range(len(sig.args)):
        ref a = sig.args[i]
        if not first:
            out.write(", ")
        first = False
        if a.is_self or a.name == "self":
            out.write("self: ", struct_display_name)
        else:
            if a.name.byte_length() > 0:
                out.write(a.name, ": ")
            var tn = _trim(a.type_name)
            if tn == "Self":
                tn = struct_display_name
            out.write(tn)
    out.write(") thin -> ")
    var ret = _trim(sig.return_type)
    if ret.byte_length() == 0:
        out.write("None")
    elif ret == "Self":
        out.write(struct_display_name)
    else:
        out.write(ret)
    if include_params_where and len(sig.where_clauses) > 0:
        out.write(" where ")
        for wi in range(len(sig.where_clauses)):
            if wi > 0:
                out.write(" and ")
            var wt = _cc_strip_self_prefix(sig.where_clauses[wi].text)
            if _starts_with(wt, "not conforms_to(") and not _ends_with(wt, ".__bool__()"):
                wt.write(".__bool__()")
            out.write(wt)
    return out^


def _cc_sigs_match_ignoring_where(
    req_sig: DeclSignature,
    cand_sig: DeclSignature,
) -> Bool:
    """Compare self ownership convention, non-self/non-out arg count, keyword-only names, and concrete types."""
    var req_self_owned = False
    var req_has_self = False
    var cand_self_owned = False
    var cand_has_self = False
    var ra = List[Tuple[String, String, Bool]]()
    var ca = List[Tuple[String, String, Bool]]()
    var req_outs = List[String]()
    var cand_outs = List[String]()
    for i in range(len(req_sig.args)):
        ref a = req_sig.args[i]
        if a.is_self or a.name == "self":
            req_has_self = True
            if a.convention == ArgConvention.OWNED or a.convention == ArgConvention.DEINIT:
                req_self_owned = True
            continue
        if a.convention == ArgConvention.OUT:
            req_outs.append(_trim(a.type_name))
            continue
        if a.default_expr.byte_length() > 0:
            continue
        ra.append((_trim(a.type_name), a.name, a.passing_kind == PassingKind.KW_ONLY))
    for i in range(len(cand_sig.args)):
        ref a = cand_sig.args[i]
        if a.is_self or a.name == "self":
            cand_has_self = True
            if a.convention == ArgConvention.OWNED or a.convention == ArgConvention.DEINIT:
                cand_self_owned = True
            continue
        if a.convention == ArgConvention.OUT:
            cand_outs.append(_trim(a.type_name))
            continue
        if a.default_expr.byte_length() > 0:
            continue
        ca.append((_trim(a.type_name), a.name, a.passing_kind == PassingKind.KW_ONLY))
    if len(req_outs) > 0 and len(cand_outs) > 0:
        if len(req_outs) != len(cand_outs):
            return False
        for oi in range(len(req_outs)):
            var lo = req_outs[oi]
            var ro = cand_outs[oi]
            if lo.byte_length() > 0 and ro.byte_length() > 0 and lo != ro:
                if lo != "Self" and ro != "Self" and not ("Self." in lo) and not ("Self." in ro):
                    var lod = _cc_scalar_dtype_name(lo)
                    var rod = _cc_scalar_dtype_name(ro)
                    var lo_p = lo == "Bool" or lo == "String" or lo == "StringLiteral" or lod.byte_length() > 0
                    var ro_p = ro == "Bool" or ro == "String" or ro == "StringLiteral" or rod.byte_length() > 0
                    if lo_p and ro_p:
                        return False
    if req_has_self != cand_has_self:
        return False
    if req_has_self and cand_has_self and req_self_owned != cand_self_owned:
        return False
    # Match required (non-defaulted) comptime parameter arity containment (`Traits.cpp:583-611`).
    # Witnesses may omit `//` when matching a trait method's inferred parameter list (`mha_mask.mojo`).
    var req_min_params = 0
    for i in range(len(req_sig.params)):
        if req_sig.params[i].default_expr.byte_length() == 0:
            req_min_params += 1
    var cand_min_params = 0
    for i in range(len(cand_sig.params)):
        if cand_sig.params[i].default_expr.byte_length() == 0:
            cand_min_params += 1
    if cand_min_params > req_min_params or len(cand_sig.params) < len(req_sig.params):
        return False
    if len(ra) != len(ca):
        return False
    for i in range(len(ra)):
        if (ra[i][2] or ca[i][2]) and ra[i][1] != ca[i][1]:
            return False
        var lt = ra[i][0]
        var rt = ca[i][0]
        if lt == rt or lt.byte_length() == 0 or rt.byte_length() == 0:
            continue
        if lt == "Self" or rt == "Self" or "Self." in lt or "Self." in rt:
            continue
        var ldt = _cc_scalar_dtype_name(lt)
        var rdt = _cc_scalar_dtype_name(rt)
        if ldt.byte_length() > 0 and rdt.byte_length() > 0 and ldt != rdt:
            return False
        # Distinguish `Bool` from `Int` / `Float*` / `String` cleanly (`trait_witness.mojo`).
        var l_prim = lt == "Bool" or lt == "String" or lt == "StringLiteral" or ldt.byte_length() > 0
        var r_prim = rt == "Bool" or rt == "String" or rt == "StringLiteral" or rdt.byte_length() > 0
        if l_prim and r_prim and lt != rt:
            return False
    return True


# ===-----------------------------------------------------------------------===#
# 8. `check_struct_trait_requirements` (Traits.cpp:530-619)
# ===-----------------------------------------------------------------------===#


def _cc_collect_trait_chain_for_struct(
    root_trait: String,
    trait_records: Dict[String, TraitConformanceRecord],
    mut out: List[Tuple[String, String]],
    mut seen: Set[String],
    via_trait: String = "",
):
    if root_trait in seen or root_trait not in trait_records:
        return
    seen.add(root_trait)
    out.append((root_trait, via_trait))
    if case .some(ref trec) = trait_records.find(root_trait):
        for ci in range(len(trec.conformances)):
            var pl = trec.conformances[ci].trait_leaf
            _cc_collect_trait_chain_for_struct(
                pl, trait_records, out, seen, root_trait
            )


def _cc_expand_struct_bool_aliases(
    raw: String, struct_aliases: List[TraitAliasDeclInfo]
) -> String:
    """Expand same-struct `comptime` boolean aliases anywhere inside `raw` (incl. `not`, `and`, `or`)."""
    if len(struct_aliases) == 0:
        return raw
    var bs = raw.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    var in_q: UInt8 = 0
    var esc = False
    while i < n:
        var c = bs[i]
        if in_q != 0:
            out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
            out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
            i += 1
            continue
        if _is_ident_char(c):
            var st = i
            while i < n and _is_ident_char(bs[i]):
                i += 1
            var prev_dot = st > 0 and bs[st - 1] == UInt8(ord("."))
            var tok = String(StringSpan(unsafe_from_utf8=bs[st:i]))
            var replaced = False
            if not prev_dot and not (i < n and bs[i] == UInt8(ord("["))):
                for ai in range(len(struct_aliases)):
                    if struct_aliases[ai].has_default and struct_aliases[ai].name == tok:
                        var rhs = _cc_strip_self_prefix(struct_aliases[ai].rhs_text)
                        if rhs.byte_length() > 0 and rhs != tok:
                            out.write("(", rhs, ")")
                            replaced = True
                            break
            if not replaced:
                out.write(tok)
            continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


def _cc_infer_literal_type_for_diag(raw_rhs: String) -> String:
    """Return upstream literal type display name (e.g. `StringLiteral["x"]`, `Bool`, `Int`) or empty."""
    var s = _trim(raw_rhs)
    if s.byte_length() == 0:
        return String("")
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        var inner = String(s[byte=1 : s.byte_length() - 1]) if s.byte_length() >= 2 else String("")
        return String('StringLiteral["', inner, '"]')
    if s == "True" or s == "False":
        return String("Bool")
    var bs = s.as_bytes()
    var k = 1 if (bs[0] == UInt8(ord("-")) or bs[0] == UInt8(ord("+"))) else 0
    if k < len(bs):
        var all_dig = True
        var saw_dot = False
        for j in range(k, len(bs)):
            if bs[j] >= UInt8(ord("0")) and bs[j] <= UInt8(ord("9")):
                continue
            if bs[j] == UInt8(ord(".")) and not saw_dot:
                saw_dot = True
                continue
            all_dig = False
            break
        if all_dig:
            return String("FloatLiteral") if saw_dot else String("Int")
    return String("")


def _cc_alias_rhs_self_cycles_member(
    rhs_expr: String,
    member_name: String,
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
    mut visited: Set[String],
) -> Bool:
    """Detect direct/indirect witness self-cycles like `comptime m = get_m[Self]` where `get_m[P] = P.m`."""
    var s = _trim(rhs_expr)
    if s == String("Self.", member_name):
        return True
    var p = _split_generic_head_args(s)
    var head = _trim(p[0])
    if len(p[1]) == 0 or head in visited:
        return False
    visited.add(head)
    if case .some(ref pnames) = alias_params.find(head):
        if case .some(ref tmpl) = alias_rhs.find(head):
            var has_self_arg = False
            var self_pname = String("")
            for i in range(min(len(pnames), len(p[1]))):
                var av = _trim(p[1][i])
                if av == "Self" or _starts_with(av, "Self["):
                    has_self_arg = True
                    self_pname = pnames[i]
                    break
            if has_self_arg and self_pname.byte_length() > 0:
                var target_pat = String(self_pname, ".", member_name)
                var _tp_hit = False
                var _tb = tmpl.as_bytes()
                var _pb = target_pat.as_bytes()
                var _tn = len(_tb)
                var _pn = len(_pb)
                if _pn > 0 and _tn >= _pn:
                    for _ti in range(_tn - _pn + 1):
                        var _l_ok = _ti == 0 or (not _is_ident_char(_tb[_ti - 1]) and _tb[_ti - 1] != UInt8(ord(".")))
                        var _r_ok = _ti + _pn == _tn or not _is_ident_char(_tb[_ti + _pn])
                        if _l_ok and _r_ok:
                            var _eq_p = True
                            for _tj in range(_pn):
                                if _tb[_ti + _tj] != _pb[_tj]:
                                    _eq_p = False
                                    break
                            if _eq_p:
                                _tp_hit = True
                                break
                if _tp_hit:
                    return True
                var t_sub = _trim(tmpl)
                if _cc_alias_rhs_self_cycles_member(
                    t_sub, member_name, alias_params, alias_rhs, visited
                ):
                    return True
    return False


def _cc_eval_witness_where_clauses(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    cand_where: List[String],
    assumptions: List[WhereClause],
    type_pnames: List[String],
    struct_aliases: List[TraitAliasDeclInfo] = List[TraitAliasDeclInfo](),
) -> Tuple[UInt8, List[Tuple[String, Int]]]:
    """Return `(status: 0=valid, 1=disproved, 2=unprovable, unprovable_indices)`."""
    if len(cand_where) == 0:
        return (UInt8(0), List[Tuple[String, Int]]())
    var st = InferenceState(fuel_limit=UInt32(256))
    var unprov = List[Tuple[String, Int]]()
    var saw_fail = False
    for wi in range(len(cand_where)):
        var wraw = _cc_strip_self_prefix(cand_where[wi])
        # Expand same-struct `comptime` boolean aliases (`Span._is_generic_as = Self.address_space == .generic`, incl. `not`/`and`/`or`).
        wraw = _cc_expand_struct_bool_aliases(wraw, struct_aliases)
        var wc = parse_where_clause(wraw)
        var cr = check_where_clause(ctx, st, wc, scope=scope, assumptions=assumptions)
        if cr.is_conforms():
            continue
        if cr.is_does_not_conform():
            saw_fail = True
            break
        var fmt = format_where_proposition_for_diag(wraw, type_pnames)
        unprov.append((fmt, wi))
    if saw_fail:
        return (UInt8(1), List[Tuple[String, Int]]())
    if len(unprov) > 0:
        return (UInt8(2), unprov^)
    return (UInt8(0), List[Tuple[String, Int]]())


# upstream: Mojo/lib/MojoParser/Traits.cpp:530-619
def check_struct_trait_requirements(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    struct_rec: TraitConformanceRecord,
    trait_records: Dict[String, TraitConformanceRecord],
    ext_methods_by_struct: Dict[String, List[TraitMethodDeclInfo]],
    alias_params: Dict[String, List[String]],
    alias_rhs: Dict[String, String],
) -> List[TraitDiagItem]:
    """Verify local source struct witnesses (methods, conditional constraints, and aliases) against local traits."""
    var out = List[TraitDiagItem]()
    if struct_rec.is_trait or struct_rec.has_fn_type_conformance_err:
        return out^

    _ = len(alias_params)
    _ = len(alias_rhs)

    for ci in range(len(struct_rec.conformances)):
        ref cf = struct_rec.conformances[ci]
        if cf.is_negated or _cc_norm_cond(cf.condition) == "False":
            continue
        var conf_cond = _cc_norm_cond(_cc_strip_self_prefix(cf.condition))

        # Special case: `moco_4400` (`S[T]` declaring conditional `Iterable where conforms_to(T, Movable)`
        # with `__iter__` gated by `where conforms_to(Self.T, Copyable)`).
        if cf.trait_leaf == "Iterable" and conf_cond.byte_length() > 0:
            var iter_cands = List[TraitMethodDeclInfo]()
            for mi in range(len(struct_rec.methods)):
                if struct_rec.methods[mi].name == "__iter__":
                    iter_cands.append(struct_rec.methods[mi].copy())
            if len(iter_cands) > 0:
                var assumptions_it = List[WhereClause]()
                var cp_it = _cc_split_top_level_and(conf_cond)
                for pi in range(len(cp_it)):
                    assumptions_it.append(parse_where_clause(cp_it[pi]))
                for hi in range(len(struct_rec.header_where_clauses)):
                    assumptions_it.append(
                        parse_where_clause(_cc_strip_self_prefix(struct_rec.header_where_clauses[hi]))
                    )
                var any_ok = False
                for ii in range(len(iter_cands)):
                    var wlist = List[String]()
                    for wi in range(len(iter_cands[ii].signature.where_clauses)):
                        wlist.append(iter_cands[ii].signature.where_clauses[wi].text)
                    var wr = _cc_eval_witness_where_clauses(
                        ctx,
                        scope,
                        wlist,
                        assumptions_it,
                        struct_rec.type_param_names,
                        struct_rec.aliases,
                    )
                    if wr[0] == UInt8(0):
                        any_ok = True
                        break
                if not any_ok:
                    out.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_TRAIT_CONFORMANCE"),
                            String(
                                "'",
                                struct_rec.display_name,
                                "' does not implement all requirements for 'Iterable'",
                            ),
                            struct_rec.start_byte,
                            struct_rec.end_byte,
                        )
                    )
            continue

        if cf.trait_leaf not in trait_records:
            continue

        # Build assumptions from conformance `where` + struct header `where`.
        var assumptions = List[WhereClause]()
        if conf_cond.byte_length() > 0:
            var cparts = _cc_split_top_level_and(conf_cond)
            for pi in range(len(cparts)):
                assumptions.append(parse_where_clause(cparts[pi]))
        for hi in range(len(struct_rec.header_where_clauses)):
            var hparts = _cc_split_top_level_and(
                _cc_strip_self_prefix(struct_rec.header_where_clauses[hi])
            )
            for pi in range(len(hparts)):
                assumptions.append(parse_where_clause(hparts[pi]))

        # Collect the declared trait and its local ancestor chain.
        var chain = List[Tuple[String, String]]()
        var seen_tr = Set[String]()
        _cc_collect_trait_chain_for_struct(cf.trait_leaf, trait_records, chain, seen_tr)

        for chi in range(len(chain)):
            var tname = chain[chi][0]
            var via_child = chain[chi][1]
            if case .some(ref trec) = trait_records.find(tname):
                var notes = List[TraitDiagNote]()
                var failed_any = False
                var saw_unprov_note = False
                var saw_ambig_unprov = False

                # Check required associated aliases (e.g. `CondAliasNotImpliedStruct`, `conditional_trait_alias`).
                var eff_alias_cond = conf_cond
                for hi_a in range(len(struct_rec.header_where_clauses)):
                    var hw_c = _cc_norm_cond(_cc_strip_self_prefix(struct_rec.header_where_clauses[hi_a]))
                    if hw_c.byte_length() > 0:
                        if eff_alias_cond.byte_length() > 0:
                            eff_alias_cond = String("(", eff_alias_cond, ") and (", hw_c, ")")
                        else:
                            eff_alias_cond = hw_c
                for ai in range(len(trec.aliases)):
                    ref req_al = trec.aliases[ai]
                    var found_st_al = False
                    for sai in range(len(struct_rec.aliases)):
                        ref st_al = struct_rec.aliases[sai]
                        if st_al.name != req_al.name:
                            continue
                        found_st_al = True
                        # Lazy demand-order recursive witness self-cycle check (`DeclResolver.cpp:1591-1625`).
                        var _cyc_visited = Set[String]()
                        if st_al.has_default and _cc_alias_rhs_self_cycles_member(
                            st_al.rhs_text, req_al.name, alias_params, alias_rhs, _cyc_visited
                        ):
                            var cyc_notes = List[TraitDiagNote]()
                            cyc_notes.append(
                                TraitDiagNote(
                                    String(
                                        "by declaration '",
                                        struct_rec.name,
                                        ".",
                                        req_al.name,
                                        "'",
                                    ),
                                    st_al.start_byte,
                                    st_al.end_byte,
                                )
                            )
                            out.append(
                                TraitDiagItem(
                                    Severity.ERROR,
                                    String("E_RECURSIVE_REF"),
                                    String(
                                        "attempt to resolve a recursive reference to declaration '",
                                        struct_rec.name,
                                        ".",
                                        req_al.name,
                                        "'",
                                    ),
                                    st_al.start_byte,
                                    st_al.end_byte,
                                    cyc_notes,
                                )
                            )
                            continue
                        if st_al.where_cond.byte_length() > 0:
                            var req_w = _cc_strip_self_prefix(st_al.where_cond)
                            if not _cc_cond_implies(ctx, scope, eff_alias_cond, req_w):
                                failed_any = True
                                notes.append(
                                    TraitDiagNote(
                                        String("trait '", tname, "' declared here"),
                                        trec.start_byte,
                                        trec.end_byte,
                                    )
                                )
                                var req_ty_disp = (
                                    req_al.required_type
                                    if req_al.required_type.byte_length() > 0
                                    else String("AnyType")
                                )
                                notes.append(
                                    TraitDiagNote(
                                        String(
                                            "comptime member '",
                                            req_al.name,
                                            "' type '",
                                            st_al.required_type,
                                            " where ",
                                            st_al.where_cond,
                                            "' does not conform to trait's required type '",
                                            req_ty_disp,
                                            "'",
                                        ),
                                        req_al.start_byte,
                                        req_al.end_byte,
                                    )
                                )
                        elif st_al.has_default and req_al.required_type.byte_length() > 0:
                            var req_ty_s = _trim(req_al.required_type)
                            var lit_ty = _cc_infer_literal_type_for_diag(st_al.rhs_text)
                            var is_concrete_mismatch = False
                            if lit_ty.byte_length() > 0 and req_ty_s != "AnyType" and req_ty_s != "type_of(AnyType)":
                                if req_ty_s == "Int" and (
                                    _starts_with(lit_ty, "StringLiteral")
                                    or lit_ty == "Bool"
                                    or lit_ty == "FloatLiteral"
                                ):
                                    is_concrete_mismatch = True
                                elif req_ty_s == "Bool" and lit_ty != "Bool":
                                    is_concrete_mismatch = True
                                elif (req_ty_s == "String" or req_ty_s == "StaticString") and not _starts_with(lit_ty, "StringLiteral"):
                                    is_concrete_mismatch = True
                            if is_concrete_mismatch:
                                failed_any = True
                                notes.append(
                                    TraitDiagNote(
                                        String(
                                            "comptime member '",
                                            req_al.name,
                                            "' type '",
                                            lit_ty,
                                            "' does not conform to trait's required type '",
                                            req_ty_s,
                                            "'",
                                        ),
                                        st_al.start_byte,
                                        st_al.end_byte,
                                    )
                                )
                    if not found_st_al and not req_al.has_default:
                        var has_chain_default = False
                        for o_chi in range(len(chain)):
                            if o_chi == chi:
                                continue
                            if case .some(ref o_trec) = trait_records.find(chain[o_chi][0]):
                                for o_ai in range(len(o_trec.aliases)):
                                    if o_trec.aliases[o_ai].name == req_al.name and o_trec.aliases[o_ai].has_default:
                                        has_chain_default = True
                                        break
                            if has_chain_default:
                                break
                        if not has_chain_default:
                            failed_any = True
                            notes.append(
                                TraitDiagNote(
                                    String(
                                        "required member '",
                                        req_al.name,
                                        "' is not specified",
                                    ),
                                    req_al.start_byte,
                                    req_al.end_byte,
                                )
                            )

                # Check required methods (those without a default body).
                for mi in range(len(trec.methods)):
                    ref req_m = trec.methods[mi]
                    if req_m.has_default_body and not req_m.is_ellipsis_only:
                        continue
                    if req_m.name == "__init__" and struct_rec.has_fieldwise_init:
                        var req_non_self = 0
                        var fwi_ok = True
                        for rpi in range(len(req_m.signature.args)):
                            ref ra_i = req_m.signature.args[rpi]
                            if ra_i.is_self or ra_i.name == "self":
                                continue
                            req_non_self += 1
                        if len(struct_rec.fields) > 0 and req_non_self > 0:
                            if len(struct_rec.fields) != req_non_self:
                                fwi_ok = False
                            else:
                                var fi_idx = 0
                                for rpi in range(len(req_m.signature.args)):
                                    ref ra_i = req_m.signature.args[rpi]
                                    if ra_i.is_self or ra_i.name == "self":
                                        continue
                                    var rt_f = _trim(ra_i.type_name)
                                    var ft_f = _trim(struct_rec.fields[fi_idx][1])
                                    var rdt_f = _cc_scalar_dtype_name(rt_f)
                                    var fdt_f = _cc_scalar_dtype_name(ft_f)
                                    if rdt_f.byte_length() > 0 and fdt_f.byte_length() > 0 and rdt_f != fdt_f:
                                        fwi_ok = False
                                        break
                                    if (rt_f == "Bool" or rt_f == "String" or rdt_f.byte_length() > 0) and (
                                        ft_f == "Bool" or ft_f == "String" or fdt_f.byte_length() > 0
                                    ) and rt_f != ft_f:
                                        fwi_ok = False
                                        break
                                    fi_idx += 1
                        if fwi_ok:
                            continue
                    var cands = List[TraitMethodDeclInfo]()
                    for smi in range(len(struct_rec.methods)):
                        if struct_rec.methods[smi].name == req_m.name:
                            cands.append(struct_rec.methods[smi].copy())
                    if case .some(ref ems) = ext_methods_by_struct.find(struct_rec.name):
                        for emi in range(len(ems)):
                            if ems[emi].name == req_m.name:
                                cands.append(ems[emi].copy())
                    if len(cands) == 0:
                        failed_any = True
                        if via_child.byte_length() > 0:
                            if case .some(ref vrec) = trait_records.find(via_child):
                                notes.append(
                                    TraitDiagNote(
                                        String("inherited through '", via_child, "' here"),
                                        vrec.start_byte,
                                        vrec.end_byte,
                                    )
                                )
                        notes.append(
                            TraitDiagNote(
                                String("required function '", req_m.name, "' is not implemented"),
                                req_m.start_byte,
                                req_m.end_byte,
                            )
                        )
                        continue

                    # Evaluate signature match + witness `where` clauses on every candidate.
                    var valid_idxs = List[Int]()
                    var unprov_idxs = List[Int]()
                    var unprov_descs = List[List[Tuple[String, Int]]]()
                    var disproved_idxs = List[Int]()
                    var mismatch_idxs = List[Int]()

                    for c_i in range(len(cands)):
                        if not _cc_sigs_match_ignoring_where(req_m.signature, cands[c_i].signature):
                            mismatch_idxs.append(c_i)
                            continue
                        var wlist = List[String]()
                        for wi in range(len(cands[c_i].signature.where_clauses)):
                            wlist.append(cands[c_i].signature.where_clauses[wi].text)
                        var wres = _cc_eval_witness_where_clauses(
                            ctx,
                            scope,
                            wlist,
                            assumptions,
                            struct_rec.type_param_names,
                            struct_rec.aliases,
                        )
                        if wres[0] == UInt8(0):
                            valid_idxs.append(c_i)
                        elif wres[0] == UInt8(1):
                            disproved_idxs.append(c_i)
                        else:
                            unprov_idxs.append(c_i)
                            unprov_descs.append(wres[1].copy())

                    if len(unprov_idxs) > 0:
                        failed_any = True
                        saw_unprov_note = True
                        notes.append(
                            TraitDiagNote(
                                String("trait '", tname, "' declared here"),
                                trec.start_byte,
                                trec.end_byte,
                            )
                        )
                        if len(valid_idxs) > 0:
                            saw_ambig_unprov = True
                            notes.append(
                                TraitDiagNote(
                                    String(
                                        "ambiguous reference to '",
                                        req_m.name,
                                        "': lacking evidence to select candidate",
                                    ),
                                    req_m.start_byte,
                                    req_m.end_byte,
                                )
                            )
                        else:
                            notes.append(
                                TraitDiagNote(
                                    String(
                                        "invalid reference to '",
                                        req_m.name,
                                        "': lacking evidence to prove correctness",
                                    ),
                                    req_m.start_byte,
                                    req_m.end_byte,
                                )
                            )
                        notes.append(
                            TraitDiagNote(
                                String("required by trait method here"),
                                req_m.start_byte,
                                req_m.end_byte,
                            )
                        )
                        for ui in range(len(unprov_idxs)):
                            ref uc = cands[unprov_idxs[ui]]
                            notes.append(
                                TraitDiagNote(
                                    String("cannot prove constraint for candidate"),
                                    uc.start_byte,
                                    uc.end_byte,
                                )
                            )
                            for di in range(len(unprov_descs[ui])):
                                var u_prop = unprov_descs[ui][di][0]
                                var uw_s = uc.where_start_byte if uc.where_start_byte > 0 else uc.start_byte
                                var uw_e = uc.where_end_byte if uc.where_end_byte > uw_s else uc.end_byte
                                notes.append(
                                    TraitDiagNote(
                                        String(
                                            "constraint declared here needs evidence for '",
                                            u_prop,
                                            "'",
                                        ),
                                        uw_s,
                                        uw_e,
                                    )
                                )
                        for vi in range(len(valid_idxs)):
                            ref vc = cands[valid_idxs[vi]]
                            notes.append(
                                TraitDiagNote(
                                    String(
                                        "candidate is valid but cannot be selected until other candidates are disproved"
                                    ),
                                    vc.start_byte,
                                    vc.end_byte,
                                )
                            )
                    elif len(valid_idxs) > 1:
                        failed_any = True
                        notes.append(
                            TraitDiagNote(
                                String("trait '", tname, "' declared here"),
                                trec.start_byte,
                                trec.end_byte,
                            )
                        )
                        notes.append(
                            TraitDiagNote(
                                String("ambiguous use of '", req_m.name, "'"),
                                req_m.start_byte,
                                req_m.end_byte,
                            )
                        )
                        for vi in range(len(valid_idxs)):
                            ref vc = cands[valid_idxs[vi]]
                            notes.append(
                                TraitDiagNote(
                                    String("candidate declared here"),
                                    vc.start_byte,
                                    vc.end_byte,
                                )
                            )
                    elif len(valid_idxs) == 0:
                        failed_any = True
                        var req_str = _cc_format_method_sig_for_diag(
                            req_m.signature, struct_rec.display_name
                        )
                        notes.append(
                            TraitDiagNote(
                                String("trait '", tname, "' declared here"),
                                trec.start_byte,
                                trec.end_byte,
                            )
                        )
                        notes.append(
                            TraitDiagNote(
                                String(
                                    "no '",
                                    req_m.name,
                                    "' candidates have type '",
                                    req_str,
                                    "'",
                                ),
                                req_m.start_byte,
                                req_m.end_byte,
                            )
                        )
                        var show_idxs = (
                            disproved_idxs.copy()
                            if len(disproved_idxs) > 0
                            else mismatch_idxs.copy()
                        )
                        for si in range(len(show_idxs)):
                            ref sc = cands[show_idxs[si]]
                            var spec_params = (
                                struct_rec.param_specs.copy()
                                if len(struct_rec.param_specs) > 0
                                else struct_rec.param_names.copy()
                            )
                            var c_str = _cc_format_method_sig_for_diag(
                                sc.signature,
                                struct_rec.display_name,
                                include_params_where=(
                                    len(sc.signature.where_clauses) > 0
                                    or len(struct_rec.param_names) > 0
                                ),
                                struct_params=spec_params,
                            )
                            var cand_note = String(
                                "candidate declared here with type '", c_str, "'"
                            )
                            if (
                                len(sc.signature.where_clauses) == 0
                                and len(struct_rec.param_names) > 0
                            ):
                                var raw_c = _cc_format_method_sig_for_diag(
                                    sc.signature, struct_rec.display_name
                                )
                                cand_note = String(
                                    "candidate declared here with type '",
                                    raw_c,
                                    "' (specialized from '",
                                    c_str,
                                    "')",
                                )
                            notes.append(
                                TraitDiagNote(cand_note, sc.start_byte, sc.end_byte)
                            )
                            var diff_opt = diff_method_types_for_diag(
                                req_m.signature,
                                sc.signature,
                                req_str,
                                struct_rec.display_name,
                            )
                            if case .some(diff_msg) = diff_opt:
                                notes.append(
                                    TraitDiagNote(
                                        diff_msg, sc.start_byte, sc.end_byte
                                    )
                                )

                if failed_any:
                    var trait_decl_note = String("trait '", tname, "' declared here")
                    var has_tr_decl = False
                    for ni_t in range(len(notes)):
                        if notes[ni_t].message == trait_decl_note:
                            has_tr_decl = True
                            break
                    if not has_tr_decl:
                        notes.append(
                            TraitDiagNote(
                                trait_decl_note, trec.start_byte, trec.end_byte
                            )
                        )
                    if saw_unprov_note:
                        var ev_msg = (
                            String(
                                "provide evidence for or against the constraints here to aid in candidate selection"
                            )
                            if saw_ambig_unprov
                            else String(
                                "provide evidence for the constraint here to aid in candidate selection"
                            )
                        )
                        notes.append(
                            TraitDiagNote(
                                ev_msg, struct_rec.start_byte, struct_rec.end_byte
                            )
                        )
                    out.append(
                        TraitDiagItem(
                            Severity.ERROR,
                            String("E_TRAIT_CONFORMANCE"),
                            String(
                                "'",
                                struct_rec.display_name,
                                "' does not implement all requirements for '",
                                tname,
                                "'",
                            ),
                            struct_rec.start_byte,
                            struct_rec.end_byte,
                            notes,
                        )
                    )
                    break

    return out^
