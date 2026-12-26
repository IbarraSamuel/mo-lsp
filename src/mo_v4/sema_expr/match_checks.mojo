"""Match pattern legality, binding agreement, and case-name validation helpers.

Layer: `mo_v4.sema_expr`. Pure CST/token helpers keeping `check_body.mojo`
modular with zero retained per-match heap state.

# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:529-580, 1895-1904, 2415-2547
# upstream: Mojo/lib/MojoParser/ExprPatterns.h:261, 439
# upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:207-227, 291-325, 446-545, 715-809
# upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:884-918, 1081-1137, 1395-1433
# upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:1627-1669, 1722-1739, 1881-1924, 2316-2439
# upstream: Mojo/lib/MojoParser/IREmitter.cpp:840-848, 1251-1255
"""

from std.collections import Dict, List, Optional

from mo_v4.base import Severity
from mo_v4.syntax import GreenArena, GreenHandle, SyntaxKind

from mo_v4.sema_expr.linear_checks import LinearDiagSpec


comptime MATCH_BIND_BARE: UInt8 = UInt8(0)
comptime MATCH_BIND_VAR: UInt8 = UInt8(1)
comptime MATCH_BIND_REF: UInt8 = UInt8(2)

comptime EXHAUSTIVE_FALSE: UInt8 = UInt8(0)
comptime EXHAUSTIVE_TRUE: UInt8 = UInt8(1)
comptime EXHAUSTIVE_UNKNOWN: UInt8 = UInt8(2)


@fieldwise_init
struct MatchTok(Copyable, Movable):
    """Non-trivia CST child handle paired with its absolute file byte span."""

    var handle: GreenHandle
    var kind: SyntaxKind
    var abs_start: UInt32
    var abs_end: UInt32


struct MatchEnumInfo(Copyable, Movable):
    """Lightweight enum/union metadata snapshot for one `match` / `guard case`."""

    var name: String
    var variants: List[String]
    var variant_arities: List[Int]
    var variant_payloads: List[String]
    var is_union: Bool
    var exhaustive_state: UInt8

    def __init__(
        out self,
        name: String,
        variants: List[String] = List[String](),
        variant_arities: List[Int] = List[Int](),
        variant_payloads: List[String] = List[String](),
        is_union: Bool = False,
        exhaustive_state: UInt8 = EXHAUSTIVE_TRUE,
    ):
        self.name = name
        self.variants = variants.copy()
        self.variant_arities = variant_arities.copy()
        self.variant_payloads = variant_payloads.copy()
        self.is_union = is_union
        self.exhaustive_state = exhaustive_state


struct MatchStructInfo(Copyable, Movable):
    """Lightweight struct field snapshot for one `match` statement."""

    var name: String
    var fields: List[Tuple[String, String]]

    def __init__(
        out self,
        name: String,
        fields: List[Tuple[String, String]] = List[Tuple[String, String]](),
    ):
        self.name = name
        self.fields = fields.copy()


struct MatchTypeEnv(Copyable, Movable):
    """Stack-local type metadata for only the types touched by a single `match`."""

    var enums: Dict[String, MatchEnumInfo]
    var structs: Dict[String, MatchStructInfo]
    var type_aliases: Dict[String, String]
    var known_types: List[String]
    var scalar_types: List[String]
    var non_enum_parametric_types: List[String]
    var errored_case_names_types: List[String]
    var non_sized_types: List[String]
    var non_subscriptable_types: List[String]

    def __init__(out self):
        self.enums = Dict[String, MatchEnumInfo]()
        self.structs = Dict[String, MatchStructInfo]()
        self.type_aliases = Dict[String, String]()
        self.known_types = List[String]()
        self.scalar_types = List[String]()
        self.non_enum_parametric_types = List[String]()
        self.errored_case_names_types = List[String]()
        self.non_sized_types = List[String]()
        self.non_subscriptable_types = List[String]()

    def has_known_type(self, name: String) -> Bool:
        for i in range(len(self.known_types)):
            if self.known_types[i] == name:
                return True
        return False

    def add_known_type(mut self, name: String):
        if name.byte_length() > 0 and not self.has_known_type(name):
            self.known_types.append(name)

    def has_errored_case_names(self, base: String) -> Bool:
        for i in range(len(self.errored_case_names_types)):
            if self.errored_case_names_types[i] == base:
                return True
        return False

    def add_errored_case_names(mut self, base: String):
        if base.byte_length() > 0 and not self.has_errored_case_names(base):
            self.errored_case_names_types.append(base)

    def has_non_sized(self, base: String) -> Bool:
        for i in range(len(self.non_sized_types)):
            if self.non_sized_types[i] == base:
                return True
        return False

    def add_non_sized(mut self, base: String):
        if base.byte_length() > 0 and not self.has_non_sized(base):
            self.non_sized_types.append(base)

    def has_non_subscriptable(self, base: String) -> Bool:
        for i in range(len(self.non_subscriptable_types)):
            if self.non_subscriptable_types[i] == base:
                return True
        return False

    def add_non_subscriptable(mut self, base: String):
        if base.byte_length() > 0 and not self.has_non_subscriptable(base):
            self.non_subscriptable_types.append(base)


struct MatchPatBinding(Copyable, Movable):
    """One bound variable extracted from a match case pattern."""

    var name: String
    var kind: UInt8
    var type_name: String
    var abs_start: UInt32
    var abs_end: UInt32
    var is_indet: Bool
    var is_top_level: Bool

    def __init__(
        out self,
        name: String,
        kind: UInt8,
        type_name: String,
        abs_start: UInt32,
        abs_end: UInt32,
        is_indet: Bool = False,
        is_top_level: Bool = False,
    ):
        self.name = name
        self.kind = kind
        self.type_name = type_name
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.is_indet = is_indet
        self.is_top_level = is_top_level


struct MatchPatCheckResult(Copyable, Movable):
    """Validation outcome for a single `case` arm (discarded right after emit)."""

    var add_to_covering: Bool
    var had_error: Bool
    var is_irrefutable: Bool
    var has_var: Bool
    var has_ref_or_bind: Bool
    var has_empty_struct_warn: Bool
    var bindings: List[MatchPatBinding]
    var diags: List[LinearDiagSpec]

    def __init__(out self):
        self.add_to_covering = True
        self.had_error = False
        self.is_irrefutable = False
        self.has_var = False
        self.has_ref_or_bind = False
        self.has_empty_struct_warn = False
        self.bindings = List[MatchPatBinding]()
        self.diags = List[LinearDiagSpec]()

    def push_err(
        mut self,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
        kills_covering: Bool = True,
        note_message: String = "",
        note_start: UInt32 = UInt32(0),
        note_end: UInt32 = UInt32(0),
    ):
        self.had_error = True
        if kills_covering:
            self.add_to_covering = False
        self.diags.append(
            LinearDiagSpec(
                Severity.ERROR,
                code,
                message,
                abs_start,
                abs_end,
                note_message,
                note_start,
                note_end,
            )
        )

    def push_warn(
        mut self,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
    ):
        self.diags.append(
            LinearDiagSpec(Severity.WARNING, code, message, abs_start, abs_end)
        )


# ===-----------------------------------------------------------------------===#
# Small string / token helpers (self-contained, zero deps on check_body.mojo)
# ===-----------------------------------------------------------------------===#


def _mc_render_handle(arena: GreenArena, h: GreenHandle, mut out: String):
    if h.is_token():
        out += arena.token_text(h)
        return
    if not h.is_node():
        return
    for i in range(arena.node_child_count(h)):
        _mc_render_handle(arena, arena.node_child_at(h, i), out)


def _mc_text(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    _mc_render_handle(arena, h, out)
    return out^


def _mc_strip_backticks(s: String) -> String:
    var bs = s.as_bytes()
    if len(bs) >= 2 and bs[0] == UInt8(ord("`")) and bs[len(bs) - 1] == UInt8(ord("`")):
        return String(s[byte = 1 : len(bs) - 1])
    return s


def _mc_is_ws(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


def _mc_trim(s: String) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and _mc_is_ws(bs[lo]):
        lo += 1
    while hi > lo and _mc_is_ws(bs[hi - 1]):
        hi -= 1
    if lo == 0 and hi == len(bs):
        return s
    if hi <= lo:
        return String("")
    return String(s[byte=lo:hi])


def _mc_strip_outer_parens(raw: String) -> String:
    var cur = _mc_trim(raw)
    while True:
        var bs = cur.as_bytes()
        var n = len(bs)
        if n < 2 or bs[0] != UInt8(ord("(")) or bs[n - 1] != UInt8(ord(")")):
            break
        var depth = 0
        var wraps = True
        for i in range(n):
            if bs[i] == UInt8(ord("(")):
                depth += 1
            elif bs[i] == UInt8(ord(")")):
                depth -= 1
                if depth == 0 and i + 1 < n:
                    wraps = False
                    break
        if wraps and depth == 0:
            cur = _mc_trim(String(cur[byte = 1 : n - 1]))
        else:
            break
    return cur^


def _mc_strip_type_params(name: String) -> String:
    var bs = name.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("[")):
            return String(name[byte=0:i])
    return name


def _mc_split_type_args(raw_type: String) -> List[String]:
    var out = List[String]()
    var clean = _mc_strip_outer_parens(raw_type)
    var bs = clean.as_bytes()
    var n = len(bs)
    var open_i = -1
    for i in range(n):
        if bs[i] == UInt8(ord("[")):
            open_i = i
            break
    if open_i < 0 or n == 0 or bs[n - 1] != UInt8(ord("]")):
        return out^
    var depth = 0
    var seg_s = open_i + 1
    var in_q = UInt8(0)
    for i in range(open_i + 1, n - 1):
        var b = bs[i]
        if in_q != UInt8(0):
            if b == in_q and bs[i - 1] != UInt8(ord("\\")):
                in_q = UInt8(0)
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_q = b
            continue
        if b == UInt8(ord("[")) or b == UInt8(ord("(")) or b == UInt8(ord("{")):
            depth += 1
        elif b == UInt8(ord("]")) or b == UInt8(ord(")")) or b == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
        elif b == UInt8(ord(",")) and depth == 0:
            var seg = _mc_trim(String(clean[byte=seg_s:i]))
            if seg.byte_length() > 0:
                out.append(seg^)
            seg_s = i + 1
    var last = _mc_trim(String(clean[byte = seg_s : n - 1]))
    if last.byte_length() > 0:
        out.append(last^)
    return out^


def _mc_canon_type(name: String) -> String:
    var cur = _mc_strip_outer_parens(name)
    var bs = cur.as_bytes()
    var out = String(capacity_bytes=len(bs))
    for i in range(len(bs)):
        if not _mc_is_ws(bs[i]):
            out += String(cur[byte = i : i + 1])
    return out^


def _mc_is_ident_kind(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.TOK_IDENT
        or k == SyntaxKind.TOK_BACKTICK
        or k == SyntaxKind.KW_UNDERSCORE
    )


def _mc_collect_children(
    arena: GreenArena, node: GreenHandle, base_abs: UInt32
) -> List[MatchTok]:
    var out = List[MatchTok]()
    if not node.is_node():
        return out^
    var off = base_abs
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var tlen = arena.child_text_len(ch)
        var k = arena.child_kind(ch)
        if not k.is_trivia() and k != SyntaxKind.TOK_EOF:
            out.append(MatchTok(ch, k, off, off + tlen))
        off += tlen
    return out^


def _mc_find_matching(toks: List[MatchTok], open_i: Int, end: Int) -> Int:
    if open_i < 0 or open_i >= end:
        return -1
    var depth = 0
    for i in range(open_i, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim():
            depth -= 1
            if depth == 0:
                return i
    return -1


def _mc_split_top_level(
    toks: List[MatchTok], start: Int, end: Int, sep: SyntaxKind
) -> List[Tuple[Int, Int]]:
    var out = List[Tuple[Int, Int]]()
    var depth = 0
    var seg_s = start
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif k == sep and depth == 0:
            out.append((seg_s, i))
            seg_s = i + 1
    out.append((seg_s, end))
    return out^


def _mc_find_top_level(
    toks: List[MatchTok], start: Int, end: Int, target: SyntaxKind
) -> Int:
    var depth = 0
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif k == target and depth == 0:
            return i
    return -1


def _mc_find_last_top_level(
    toks: List[MatchTok], start: Int, end: Int, target: SyntaxKind
) -> Int:
    var depth = 0
    var found = -1
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif k == target and depth == 0:
            found = i
    return found


def _mc_plural(n: Int) -> StaticString:
    return "" if n == 1 else "s"


def _mc_is_simple_literal(toks: List[MatchTok], start: Int, end: Int) -> Bool:
    if start >= end:
        return False
    var s = start
    var e = end
    while s + 1 < e and toks[s].kind == SyntaxKind.L_PAREN and _mc_find_matching(toks, s, e) == e - 1:
        s += 1
        e -= 1
    if s + 1 == e:
        var k = toks[s].kind
        return (
            k == SyntaxKind.TOK_INT
            or k == SyntaxKind.TOK_FLOAT
            or k.is_string_literal()
            or k == SyntaxKind.KW_TRUE
            or k == SyntaxKind.KW_FALSE
        )
    if s + 2 == e and toks[s].kind == SyntaxKind.MINUS:
        var k1 = toks[s + 1].kind
        return k1 == SyntaxKind.TOK_INT or k1 == SyntaxKind.TOK_FLOAT
    return False


def _mc_is_neg_num_lit(toks: List[MatchTok], start: Int, end: Int) -> Bool:
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:207-210
    return (
        start + 2 == end
        and toks[start].kind == SyntaxKind.MINUS
        and (
            toks[start + 1].kind == SyntaxKind.TOK_INT
            or toks[start + 1].kind == SyntaxKind.TOK_FLOAT
        )
    )


def _mc_is_tuple_type(type_name: String) -> Bool:
    var clean = _mc_strip_outer_parens(type_name)
    return _mc_strip_type_params(clean) == "Tuple"


def _mc_is_pack_tuple(type_name: String) -> Bool:
    var args = _mc_split_type_args(type_name)
    for i in range(len(args)):
        var a = _mc_trim(args[i])
        if a.startswith("*"):
            return True
    return False


def _mc_tuple_elem_types(type_name: String) -> List[String]:
    if not _mc_is_tuple_type(type_name) or _mc_is_pack_tuple(type_name):
        return List[String]()
    return _mc_split_type_args(type_name)


# ===-----------------------------------------------------------------------===#
# Public helpers for enum exhaustiveness & synthetic `Optional` metadata
# ===-----------------------------------------------------------------------===#


def parse_enum_exhaustive_state(rhs_text: String) -> UInt8:
    """Classify `_enum_is_exhaustive = <rhs>` as False (0), True (1), or Unknown (2)."""
    var t = _mc_trim(rhs_text)
    if t == "True":
        return EXHAUSTIVE_TRUE
    if t == "False":
        return EXHAUSTIVE_FALSE
    return EXHAUSTIVE_UNKNOWN


def build_optional_enum_info(type_name: String) -> Optional[MatchEnumInfo]:
    """Synthesize `MatchEnumInfo` for `Optional[T]` and `OptionalReg[T]`."""
    var clean = _mc_strip_outer_parens(type_name)
    var base = _mc_strip_type_params(clean)
    if base != "Optional" and base != "OptionalReg":
        return None
    var variants = List[String]()
    variants.append(String("none"))
    variants.append(String("some"))
    var arities = List[Int]()
    arities.append(0)
    arities.append(1)
    var payloads = List[String]()
    payloads.append(String(""))
    var args = _mc_split_type_args(clean)
    payloads.append(args[0] if len(args) > 0 else String(""))
    return MatchEnumInfo(
        name=clean,
        variants=variants,
        variant_arities=arities,
        variant_payloads=payloads,
        is_union=False,
        exhaustive_state=EXHAUSTIVE_TRUE,
    )


def format_match_outside_fn_error(stmt_spelling: String) -> String:
    """Format upstream non-function scope error (`ParserStmts.cpp:531`)."""
    return String(t"'{stmt_spelling}' must be contained in a function")


def is_parametric_enum_existential(type_name: String) -> Bool:
    """True for `Some[EnumLike]` existential subjects (`ExprPatterns.cpp:893`)."""
    var compact = _mc_canon_type(type_name)
    return compact == "Some[EnumLike]" or compact == "Some[builtin._enum.EnumLike]"


# ===-----------------------------------------------------------------------===#
# Recursive pattern legality & binding validator
# ===-----------------------------------------------------------------------===#


def _resolve_alias_name(env: MatchTypeEnv, name: String) -> String:
    var cur = name
    for _ in range(16):
        if case .some(ref nxt) = env.type_aliases.find(cur):
            if nxt.byte_length() > 0 and nxt != cur:
                cur = nxt
                continue
        break
    return cur


def _lookup_enum(env: MatchTypeEnv, type_name: String) -> Optional[MatchEnumInfo]:
    var clean = _mc_strip_outer_parens(type_name)
    var base = _mc_strip_type_params(clean)
    if case .some(ref opt_ei) = build_optional_enum_info(clean):
        return opt_ei.copy()
    if case .some(ref ei) = env.enums.find(base):
        var copy = ei.copy()
        if clean.byte_length() > 0:
            copy.name = clean
        return copy^
    var canon = _resolve_alias_name(env, base)
    if canon != base:
        if case .some(ref ei) = env.enums.find(canon):
            var copy = ei.copy()
            if clean.byte_length() > 0:
                copy.name = clean
            return copy^
    return None


def _lookup_struct(env: MatchTypeEnv, type_name: String) -> Optional[MatchStructInfo]:
    var base = _mc_strip_type_params(_mc_strip_outer_parens(type_name))
    if case .some(ref si) = env.structs.find(base):
        return si.copy()
    var canon = _resolve_alias_name(env, base)
    if canon != base:
        if case .some(ref si) = env.structs.find(canon):
            return si.copy()
    return None


def _find_variant_idx(info: MatchEnumInfo, name: String) -> Tuple[Int, String]:
    var ci_match = String("")
    for i in range(len(info.variants)):
        if info.variants[i] == name:
            return (i, String(""))
        if ci_match.byte_length() == 0 and info.variants[i].lower() == name.lower():
            ci_match = info.variants[i]
    return (-1, ci_match^)


def _find_field_type(info: MatchStructInfo, field_name: String) -> Tuple[Bool, String]:
    for i in range(len(info.fields)):
        if info.fields[i][0] == field_name:
            return (True, info.fields[i][1])
    return (False, String(""))


def _record_binding(
    mut res: MatchPatCheckResult,
    name: String,
    kind: UInt8,
    type_name: String,
    abs_start: UInt32,
    abs_end: UInt32,
    is_indet: Bool,
    is_top_level: Bool,
    is_comptime: Bool,
    check_dups: Bool,
):
    if name.byte_length() == 0 or name == "_":
        return
    if is_comptime and (kind == MATCH_BIND_VAR or kind == MATCH_BIND_REF):
        # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:1724-1732
        var kw_str = String("'var'") if kind == MATCH_BIND_VAR else String("'ref'")
        res.push_err(
            String("E_COMPTIME_MATCH_BINDING"),
            String(t"{kw_str} bindings are not supported in 'comptime match'"),
            abs_start,
            abs_end,
            kills_covering=True,
        )
        return
    if kind == MATCH_BIND_VAR:
        res.has_var = True
    else:
        res.has_ref_or_bind = True
    if check_dups:
        for i in range(len(res.bindings)):
            if res.bindings[i].name == name:
                # Emit `invalid redefinition` with note, keeping arm in covering (`match_diags:141-145`).
                res.push_err(
                    String("E_REDEFINITION"),
                    String(t"invalid redefinition of '{name}'"),
                    abs_start,
                    abs_end,
                    kills_covering=False,
                    note_message=String("previous definition here"),
                    note_start=res.bindings[i].abs_start,
                    note_end=res.bindings[i].abs_end,
                )
                return
    res.bindings.append(
        MatchPatBinding(
            name=name,
            kind=kind,
            type_name=type_name,
            abs_start=abs_start,
            abs_end=abs_end,
            is_indet=is_indet,
            is_top_level=is_top_level,
        )
    )


def _check_or_bindings(
    mut res: MatchPatCheckResult,
    alt_results: List[MatchPatCheckResult],
    or_abs_start: UInt32,
    or_abs_end: UInt32,
):
    """Verify all OR alternatives agree on names, var/ref kind, and concrete types.

    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:1628-1669, 1881-1924
    """
    if len(alt_results) < 2:
        return
    ref first = alt_results[0].bindings
    for ai in range(1, len(alt_results)):
        ref cur = alt_results[ai].bindings
        var matched = List[Bool](capacity=len(cur))
        for _ in range(len(cur)):
            matched.append(False)
        for fi in range(len(first)):
            ref fb = first[fi]
            var found = -1
            for ci in range(len(cur)):
                if cur[ci].name == fb.name:
                    found = ci
                    break
            if found < 0:
                res.push_err(
                    String("E_OR_PAT_BINDING"),
                    String(
                        t"or-pattern alternatives must bind the same names; '{fb.name}' is bound in one alternative but not the other"
                    ),
                    or_abs_start,
                    or_abs_end,
                    kills_covering=False,
                )
                return
            matched[found] = True
            ref cb = cur[found]
            if fb.kind != cb.kind:
                res.push_err(
                    String("E_OR_PAT_BINDING_KIND"),
                    String(
                        t"or-pattern binding '{fb.name}' must use the same 'var'/'ref' kind in each alternative"
                    ),
                    or_abs_start,
                    or_abs_end,
                    kills_covering=False,
                )
                return
            if (
                not fb.is_indet
                and not cb.is_indet
                and fb.type_name.byte_length() > 0
                and cb.type_name.byte_length() > 0
                and _mc_canon_type(fb.type_name) != _mc_canon_type(cb.type_name)
            ):
                var note_msg = String(
                    t"first alternative has type '{fb.type_name}', this alternative has type '{cb.type_name}'"
                )
                res.push_err(
                    String("E_OR_PAT_BINDING_TYPE"),
                    String(
                        t"or-pattern binding '{fb.name}' has incompatible types across alternatives"
                    ),
                    or_abs_start,
                    or_abs_end,
                    kills_covering=False,
                    note_message=note_msg,
                    note_start=or_abs_start,
                    note_end=or_abs_end,
                )
                return
        for ci in range(len(cur)):
            if not matched[ci]:
                res.push_err(
                    String("E_OR_PAT_BINDING"),
                    String(
                        t"or-pattern alternatives must bind the same names; '{cur[ci].name}' is bound in one alternative but not the other"
                    ),
                    or_abs_start,
                    or_abs_end,
                    kills_covering=False,
                )
                return


def _validate_enum_or_union_case(
    arena: GreenArena,
    env: MatchTypeEnv,
    einfo: MatchEnumInfo,
    case_name: String,
    cv_start: UInt32,
    cv_end: UInt32,
    has_parens: Bool,
    arg_toks: List[MatchTok],
    arg_lo: Int,
    arg_hi: Int,
    paren_start: UInt32,
    paren_end: UInt32,
    is_comptime: Bool,
    in_pattern_bind_kind: UInt8,
    mut res: MatchPatCheckResult,
):
    """Validate one `.case` / `Type.case` / `.case(...)` / `Type.case(...)` pattern.

    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:884-918, 1081-1137
    """
    var subj_base = _mc_strip_type_params(_mc_strip_outer_parens(einfo.name))
    if env.has_errored_case_names(subj_base):
        # `ErroredCaseNames`: `_enum_case_names` already reported an error (`match_diags:349-369`).
        res.add_to_covering = False
        return
    if is_parametric_enum_existential(einfo.name):
        res.push_err(
            String("E_PARAMETRIC_ENUM_MATCH"),
            String("cannot match on a parametric enum type"),
            cv_start,
            cv_end,
        )
        return
    if len(einfo.variants) == 0:
        return
    var found = _find_variant_idx(einfo, case_name)
    var matched_vi = found[0]
    var ci_match = found[1]
    if matched_vi < 0:
        if ci_match.byte_length() > 0:
            res.push_err(
                String("E_UNKNOWN_CASE"),
                String(
                    t"'{case_name}' is not a case of '{einfo.name}'; did you mean '{ci_match}'?"
                ),
                cv_start,
                cv_end,
            )
        else:
            res.push_err(
                String("E_UNKNOWN_CASE"),
                String(t"'{case_name}' is not a case of '{einfo.name}'"),
                cv_start,
                cv_end,
            )
        return

    var arity = (
        einfo.variant_arities[matched_vi]
        if matched_vi < len(einfo.variant_arities)
        else -1
    )
    if einfo.is_union and not has_parens:
        var var_arity = arity if arity >= 0 else 0
        var wlist = String("(")
        for wi in range(var_arity):
            if wi > 0:
                wlist += ", "
            wlist += "_"
        wlist += ")"
        var pmsg = (
            String(
                t"pattern for union case '{case_name}' must have parentheses; add '()' for a case without a payload"
            )
            if var_arity == 0
            else String(
                t"pattern for union case '{case_name}' must have parentheses; add '{wlist}' to match any payload"
            )
        )
        # Keep in covering per `match_diags:378-390` ("The pattern still tests the case").
        res.push_err(
            String("E_UNION_CASE_PARENS"),
            pmsg,
            cv_start,
            cv_end,
            kills_covering=False,
        )
        return

    if not has_parens:
        return

    var asegs = List[Tuple[Int, Int]]()
    if arg_lo < arg_hi:
        var raw_segs = _mc_split_top_level(arg_toks, arg_lo, arg_hi, SyntaxKind.COMMA)
        for si in range(len(raw_segs)):
            if raw_segs[si][0] < raw_segs[si][1]:
                asegs.append(raw_segs[si])

    if not einfo.is_union:
        if arity == 0:
            res.push_err(
                String("E_ENUM_NO_PAYLOAD"),
                String(t"enum case '{case_name}' has no associated value"),
                paren_start,
                paren_end,
            )
            return
        if len(asegs) == 0:
            res.push_err(
                String("E_ENUM_EMPTY_PARENS"),
                String(
                    t"enum case '{case_name}' requires a payload pattern inside the parentheses"
                ),
                paren_start,
                paren_end,
            )
            return

    var kind_word = String("union") if einfo.is_union else String("enum")
    for si in range(len(asegs)):
        var s = asegs[si][0]
        var e = asegs[si][1]
        var eq_i = _mc_find_top_level(arg_toks, s, e, SyntaxKind.EQUAL)
        if eq_i >= 0:
            res.push_err(
                String("E_CASE_PAT_KWARG"),
                String(
                    t"{kind_word} case patterns do not support keyword arguments"
                ),
                arg_toks[s].abs_start,
                arg_toks[e - 1].abs_end,
            )
            return
        if arg_toks[s].kind == SyntaxKind.STAR or arg_toks[s].kind == SyntaxKind.STAR_STAR:
            res.push_err(
                String("E_CASE_PAT_UNPACK"),
                String(
                    t"{kind_word} case patterns do not support unpacked arguments"
                ),
                arg_toks[s].abs_start,
                arg_toks[e - 1].abs_end,
            )
            return

    var payload_raw = (
        einfo.variant_payloads[matched_vi]
        if matched_vi < len(einfo.variant_payloads)
        else String("")
    )
    if (
        not einfo.is_union
        and subj_base != "Optional"
        and subj_base != "OptionalReg"
        and len(asegs) > 0
        and payload_raw.byte_length() > 0
    ):
        var p_trim = _mc_strip_outer_parens(payload_raw)
        if not p_trim.startswith("Tuple[") and p_trim != "Tuple[]":
            res.push_err(
                String("E_ENUM_PAYLOAD_TYPE"),
                String(
                    t"payload type for case '{case_name}' must be a 'Tuple', found '{p_trim}'"
                ),
                cv_start,
                paren_end,
            )
            return
        if p_trim.startswith("Tuple[") and "*" in p_trim:
            var p_targs = _mc_split_type_args(p_trim)
            for pti in range(len(p_targs)):
                if _mc_strip_outer_parens(p_targs[pti]).startswith("*"):
                    res.push_err(
                        String("E_ENUM_PAYLOAD_VARIADIC"),
                        String(
                            t"cannot match the payload of case '{case_name}': its element count is a compile-time parameter"
                        ),
                        cv_start,
                        paren_end,
                    )
                    return

    if arity >= 0 and len(asegs) != arity:
        res.push_err(
            String("E_CASE_PAT_ARITY"),
            String(
                t"expected {arity} subpattern{_mc_plural(arity)} for {kind_word} case '{case_name}', found {len(asegs)}"
            ),
            cv_start,
            cv_end,
        )
        return

    # Recurse into payload subpatterns.
    var payload_elems = List[String]()
    if payload_raw.byte_length() > 0:
        var p_trim = _mc_strip_outer_parens(payload_raw)
        if (
            not einfo.is_union
            and subj_base != "Optional"
            and subj_base != "OptionalReg"
            and p_trim.startswith("Tuple[")
        ):
            payload_elems = _mc_split_type_args(p_trim)
        elif arity == 1:
            payload_elems.append(payload_raw)
        elif arity > 1:
            # Split top-level comma-separated payload element types.
            var wrap = String("Tuple[") + payload_raw + String("]")
            payload_elems = _mc_split_type_args(wrap)
    for si in range(len(asegs)):
        var sub_ty = (
            payload_elems[si] if si < len(payload_elems) else String("")
        )
        var sub_indet = sub_ty.byte_length() == 0
        _check_pattern_node(
            arena,
            env,
            arg_toks,
            asegs[si][0],
            asegs[si][1],
            sub_ty,
            sub_indet,
            is_comptime,
            in_pattern_bind_kind,
            False,
            True,
            res,
        )


def _check_pattern_node(
    arena: GreenArena,
    env: MatchTypeEnv,
    toks: List[MatchTok],
    start: Int,
    end: Int,
    subj_type: String,
    subj_indet: Bool,
    is_comptime: Bool,
    bind_kind: UInt8,
    is_top_level: Bool,
    check_dups: Bool,
    mut res: MatchPatCheckResult,
):
    if start >= end:
        return

    # 1. Or-pattern `p1 | p2` (lowest precedence).
    var pipe_segs = _mc_split_top_level(toks, start, end, SyntaxKind.PIPE)
    if len(pipe_segs) > 1:
        var alt_results = List[MatchPatCheckResult](capacity=len(pipe_segs))
        var any_irref = False
        var any_kill = False
        for ai in range(len(pipe_segs)):
            var ar = MatchPatCheckResult()
            _check_pattern_node(
                arena,
                env,
                toks,
                pipe_segs[ai][0],
                pipe_segs[ai][1],
                subj_type,
                subj_indet,
                is_comptime,
                bind_kind,
                is_top_level,
                True,
                ar,
            )
            if ar.is_irrefutable:
                any_irref = True
            if not ar.add_to_covering:
                any_kill = True
            if ar.has_var:
                res.has_var = True
            if ar.has_ref_or_bind:
                res.has_ref_or_bind = True
            if ar.had_error:
                res.had_error = True
            for di in range(len(ar.diags)):
                res.diags.append(ar.diags[di].copy())
            alt_results.append(ar^)
        if any_irref:
            res.is_irrefutable = True
        if any_kill:
            res.add_to_covering = False
        # Check binding agreement across alternatives (names, kind, concrete types).
        _check_or_bindings(
            res, alt_results, toks[start].abs_start, toks[end - 1].abs_end
        )
        # Propagate first alternative's bindings upward (for enclosing `or` / duplicate checks).
        if len(alt_results) > 0:
            for bi in range(len(alt_results[0].bindings)):
                res.bindings.append(alt_results[0].bindings[bi].copy())
        return

    # 2. Comma-separated tuple pattern `a, b` (unparenthesized).
    var comma_segs = _mc_split_top_level(toks, start, end, SyntaxKind.COMMA)
    if len(comma_segs) > 1:
        var elem_segs = List[Tuple[Int, Int]]()
        for si in range(len(comma_segs)):
            if comma_segs[si][0] < comma_segs[si][1]:
                elem_segs.append(comma_segs[si])
        _check_tuple_pattern(
            arena,
            env,
            toks,
            elem_segs,
            toks[start].abs_start,
            toks[end - 1].abs_end,
            subj_type,
            subj_indet,
            is_comptime,
            is_top_level,
            check_dups,
            res,
        )
        return

    # 3. `pattern as name` (upstream `ExprPatterns.cpp:446-466`).
    var as_i = _mc_find_last_top_level(toks, start, end, SyntaxKind.KW_AS)
    if as_i > start:
        var rhs_s = as_i + 1
        if rhs_s + 1 != end or not _mc_is_ident_kind(toks[rhs_s].kind):
            var err_s = toks[rhs_s].abs_start if rhs_s < end else toks[as_i].abs_end
            var err_e = toks[end - 1].abs_end if rhs_s < end else toks[as_i].abs_end
            res.push_err(
                String("E_INVALID_AS_PATTERN"),
                String("expected a name after 'as'"),
                err_s,
                err_e,
            )
            return
        var alias_nm = _mc_strip_backticks(_mc_text(arena, toks[rhs_s].handle))
        _record_binding(
            res,
            alias_nm,
            MATCH_BIND_BARE,
            subj_type,
            toks[rhs_s].abs_start,
            toks[rhs_s].abs_end,
            subj_indet,
            is_top_level,
            is_comptime,
            check_dups,
        )
        _check_pattern_node(
            arena,
            env,
            toks,
            start,
            as_i,
            subj_type,
            subj_indet,
            is_comptime,
            bind_kind,
            is_top_level,
            check_dups,
            res,
        )
        return

    # 4. Leading `var` / `ref` / `ref[...]` binding prefix (`ExprPatterns.cpp:490-503`).
    var k0 = toks[start].kind
    if k0 == SyntaxKind.KW_VAR or k0 == SyntaxKind.KW_REF:
        var new_kind = MATCH_BIND_VAR if k0 == SyntaxKind.KW_VAR else MATCH_BIND_REF
        if bind_kind == MATCH_BIND_VAR or bind_kind == MATCH_BIND_REF:
            res.push_warn(
                String("W_REDUNDANT_PATTERN_BIND"),
                String(
                    "nested 'var' or 'ref' patterns are redundant, remove the outer pattern"
                ),
                toks[start].abs_start,
                toks[start].abs_end,
            )
        var next_s = start + 1
        if k0 == SyntaxKind.KW_REF and next_s < end and toks[next_s].kind == SyntaxKind.SUBSCRIPT_LIST:
            next_s += 1
        if next_s >= end:
            res.push_err(
                String("E_INVALID_PATTERN"),
                String(
                    "expression is not a valid match pattern; use '==' to compare against its value"
                ),
                toks[start].abs_start,
                toks[end - 1].abs_end,
            )
            return
        _check_pattern_node(
            arena,
            env,
            toks,
            next_s,
            end,
            subj_type,
            subj_indet,
            is_comptime,
            new_kind,
            is_top_level,
            check_dups,
            res,
        )
        return

    # 5. Explicit equality pattern `== expr` (`ExprPatterns.cpp:472-483`).
    if k0 == SyntaxKind.EQ_EQ:
        if start + 1 < end and _mc_is_simple_literal(toks, start + 1, end):
            res.push_warn(
                String("W_REDUNDANT_EQ_PATTERN"),
                String("'==' is redundant when matching a literal; remove it"),
                toks[start].abs_start,
                toks[start].abs_end,
            )
        return

    # 6. Parenthesized pattern `( ... )` or tuple `(a, b)` or unit `()`.
    if k0 == SyntaxKind.L_PAREN:
        var close_i = _mc_find_matching(toks, start, end)
        if close_i == end - 1:
            if close_i == start + 1:
                _check_tuple_pattern(
                    arena,
                    env,
                    toks,
                    List[Tuple[Int, Int]](),
                    toks[start].abs_start,
                    toks[close_i].abs_end,
                    subj_type,
                    subj_indet,
                    is_comptime,
                    is_top_level,
                    check_dups,
                    res,
                )
                return
            var inner_segs = _mc_split_top_level(
                toks, start + 1, close_i, SyntaxKind.COMMA
            )
            if len(inner_segs) > 1:
                var elem_segs = List[Tuple[Int, Int]]()
                for si in range(len(inner_segs)):
                    if inner_segs[si][0] < inner_segs[si][1]:
                        elem_segs.append(inner_segs[si])
                _check_tuple_pattern(
                    arena,
                    env,
                    toks,
                    elem_segs,
                    toks[start].abs_start,
                    toks[close_i].abs_end,
                    subj_type,
                    subj_indet,
                    is_comptime,
                    is_top_level,
                    check_dups,
                    res,
                )
                return
            _check_pattern_node(
                arena,
                env,
                toks,
                start + 1,
                close_i,
                subj_type,
                subj_indet,
                is_comptime,
                bind_kind,
                is_top_level,
                check_dups,
                res,
            )
            return

    # 7. Initializer-list pattern `{field = pat, ...}` (`ExprPatterns.cpp:291-325`).
    if k0 == SyntaxKind.L_BRACE:
        var close_i = _mc_find_matching(toks, start, end)
        if close_i == end - 1:
            if close_i == start + 1:
                res.push_err(
                    String("E_INVALID_PATTERN"),
                    String(
                        "expression is not a valid match pattern; use '==' to compare against its value"
                    ),
                    toks[start].abs_start,
                    toks[close_i].abs_end,
                )
                return
            var fsegs = _mc_split_top_level(
                toks, start + 1, close_i, SyntaxKind.COMMA
            )
            var has_pos = False
            for fi in range(len(fsegs)):
                if fsegs[fi][0] >= fsegs[fi][1]:
                    continue
                if _mc_find_top_level(
                    toks, fsegs[fi][0], fsegs[fi][1], SyntaxKind.EQUAL
                ) < 0:
                    has_pos = True
                    break
            if has_pos:
                res.push_err(
                    String("E_INIT_PATTERN_FIELD_NAME"),
                    String("initializer-list patterns require field names"),
                    toks[start].abs_start,
                    toks[close_i].abs_end,
                )
                return
            var sinfo_opt = _lookup_struct(env, subj_type) if subj_type.byte_length() > 0 else None
            for fi in range(len(fsegs)):
                var fs = fsegs[fi][0]
                var fe = fsegs[fi][1]
                if fs >= fe:
                    continue
                var eq_i = _mc_find_top_level(toks, fs, fe, SyntaxKind.EQUAL)
                if eq_i > fs and eq_i + 1 < fe:
                    var fty = String("")
                    var f_indet = True
                    if case .some(ref si) = sinfo_opt:
                        var fnm = _mc_strip_backticks(_mc_text(arena, toks[fs].handle))
                        var fpair = _find_field_type(si, fnm)
                        if fpair[0]:
                            fty = fpair[1]
                            f_indet = fty.byte_length() == 0
                    _check_pattern_node(
                        arena,
                        env,
                        toks,
                        eq_i + 1,
                        fe,
                        fty,
                        f_indet,
                        is_comptime,
                        MATCH_BIND_BARE,
                        False,
                        check_dups,
                        res,
                    )
            return

    # 8. List pattern `[a, b]` (structural sequence pattern — validate Sized / subscriptable & recurse).
    if k0 == SyntaxKind.SUBSCRIPT_LIST and start + 1 == end:
        var skids = _mc_collect_children(arena, toks[start].handle, toks[start].abs_start)
        var slo = 1 if (len(skids) > 0 and skids[0].kind == SyntaxKind.L_BRACKET) else 0
        var shi = len(skids) - 1 if (len(skids) > 0 and skids[len(skids) - 1].kind == SyntaxKind.R_BRACKET) else len(skids)
        var lsegs = _mc_split_top_level(skids, slo, shi, SyntaxKind.COMMA) if slo < shi else List[Tuple[Int, Int]]()
        if subj_type.byte_length() > 0 and not subj_indet:
            var s_clean = _mc_strip_outer_parens(subj_type)
            var s_base = _mc_strip_type_params(s_clean)
            if env.has_non_sized(s_base):
                res.push_err(
                    String("E_NOT_SIZED"),
                    String(t"value of type '{s_clean}' does not conform to 'Sized'"),
                    toks[start].abs_start,
                    toks[start].abs_end,
                )
                return
            if env.has_non_subscriptable(s_base):
                var inspects_elem = False
                for li in range(len(lsegs)):
                    var ls = lsegs[li][0]
                    var le = lsegs[li][1]
                    if ls < le and skids[ls].kind == SyntaxKind.STAR:
                        ls += 1
                    if ls < le and not (ls + 1 == le and _mc_text(arena, skids[ls].handle) == "_"):
                        inspects_elem = True
                        break
                if inspects_elem:
                    res.push_err(
                        String("E_NOT_SUBSCRIPTABLE"),
                        String(t"'{s_clean}' is not subscriptable"),
                        toks[start].abs_start,
                        toks[start].abs_end,
                    )
                    return
        for li in range(len(lsegs)):
            var ls = lsegs[li][0]
            var le = lsegs[li][1]
            if ls < le and skids[ls].kind == SyntaxKind.STAR:
                ls += 1
            _check_pattern_node(
                arena,
                env,
                skids,
                ls,
                le,
                String(""),
                True,
                is_comptime,
                MATCH_BIND_BARE,
                False,
                check_dups,
                res,
            )
        return
    if k0 == SyntaxKind.L_BRACKET and _mc_find_matching(toks, start, end) == end - 1:
        var lsegs = _mc_split_top_level(toks, start + 1, end - 1, SyntaxKind.COMMA)
        if subj_type.byte_length() > 0 and not subj_indet:
            var s_clean = _mc_strip_outer_parens(subj_type)
            var s_base = _mc_strip_type_params(s_clean)
            if env.has_non_sized(s_base):
                res.push_err(
                    String("E_NOT_SIZED"),
                    String(t"value of type '{s_clean}' does not conform to 'Sized'"),
                    toks[start].abs_start,
                    toks[end - 1].abs_end,
                )
                return
            if env.has_non_subscriptable(s_base):
                var inspects_elem = False
                for li in range(len(lsegs)):
                    var ls = lsegs[li][0]
                    var le = lsegs[li][1]
                    if ls < le and toks[ls].kind == SyntaxKind.STAR:
                        ls += 1
                    if ls < le and not (ls + 1 == le and _mc_text(arena, toks[ls].handle) == "_"):
                        inspects_elem = True
                        break
                if inspects_elem:
                    res.push_err(
                        String("E_NOT_SUBSCRIPTABLE"),
                        String(t"'{s_clean}' is not subscriptable"),
                        toks[start].abs_start,
                        toks[end - 1].abs_end,
                    )
                    return
        for li in range(len(lsegs)):
            var ls = lsegs[li][0]
            var le = lsegs[li][1]
            if ls < le and toks[ls].kind == SyntaxKind.STAR:
                ls += 1
            _check_pattern_node(
                arena,
                env,
                toks,
                ls,
                le,
                String(""),
                True,
                is_comptime,
                MATCH_BIND_BARE,
                False,
                check_dups,
                res,
            )
        return

    # 9. Discard `_`, bare identifier binding, or single literal.
    if start + 1 == end:
        if k0 == SyntaxKind.KW_UNDERSCORE or (
            _mc_is_ident_kind(k0) and _mc_text(arena, toks[start].handle) == "_"
        ):
            res.is_irrefutable = True
            return
        if (
            k0 == SyntaxKind.TOK_INT
            or k0 == SyntaxKind.TOK_FLOAT
            or k0.is_string_literal()
            or k0 == SyntaxKind.KW_TRUE
            or k0 == SyntaxKind.KW_FALSE
        ):
            return
        if _mc_is_ident_kind(k0):
            var nm = _mc_strip_backticks(_mc_text(arena, toks[start].handle))
            if nm != "None":
                res.is_irrefutable = True
                _record_binding(
                    res,
                    nm,
                    bind_kind,
                    subj_type,
                    toks[start].abs_start,
                    toks[start].abs_end,
                    subj_indet,
                    is_top_level,
                    is_comptime,
                    check_dups,
                )
            return

    # 10. Negated numeric literal `-1`, `-0x1`, `-2.5` (`ExprPatterns.cpp:207-210`).
    if _mc_is_neg_num_lit(toks, start, end):
        return

    # 11. Reject invalid unary/binary/subscript expressions (`-(2)`, `-value`, `pair[0]`, `pair[1]+1`).
    if (
        k0 == SyntaxKind.MINUS
        or k0 == SyntaxKind.PLUS
        or k0 == SyntaxKind.TILDE
    ):
        res.push_err(
            String("E_INVALID_PATTERN"),
            String(
                "expression is not a valid match pattern; use '==' to compare against its value"
            ),
            toks[start].abs_start,
            toks[end - 1].abs_end,
        )
        return

    # 12. Leading-dot enum/union case pattern: `.case` or `.case(...)`.
    if k0 == SyntaxKind.DOT and start + 1 < end:
        var cv_tok = toks[start + 1].copy()
        var cv_name = String("")
        var cv_start = cv_tok.abs_start
        var cv_end = cv_tok.abs_end
        var has_parens = False
        var arg_toks = List[MatchTok]()
        var arg_lo = 0
        var arg_hi = 0
        var p_start = cv_end
        var p_end = cv_end
        if cv_tok.kind == SyntaxKind.CALL_EXPR and start + 2 == end:
            var ckids = _mc_collect_children(arena, cv_tok.handle, cv_tok.abs_start)
            if len(ckids) > 0 and _mc_is_ident_kind(ckids[0].kind):
                cv_name = _mc_strip_backticks(_mc_text(arena, ckids[0].handle))
                cv_start = ckids[0].abs_start
                cv_end = ckids[0].abs_end
                if len(ckids) >= 2 and ckids[len(ckids) - 1].kind == SyntaxKind.ARG_LIST:
                    has_parens = True
                    p_start = ckids[len(ckids) - 1].abs_start
                    p_end = ckids[len(ckids) - 1].abs_end
                    arg_toks = _mc_collect_children(
                        arena,
                        ckids[len(ckids) - 1].handle,
                        ckids[len(ckids) - 1].abs_start,
                    )
                    arg_lo = 1 if (len(arg_toks) > 0 and arg_toks[0].kind == SyntaxKind.L_PAREN) else 0
                    arg_hi = len(arg_toks) - 1 if (len(arg_toks) > 0 and arg_toks[len(arg_toks) - 1].kind == SyntaxKind.R_PAREN) else len(arg_toks)
        elif _mc_is_ident_kind(cv_tok.kind):
            cv_name = _mc_strip_backticks(_mc_text(arena, cv_tok.handle))
            if start + 2 < end:
                if toks[start + 2].kind == SyntaxKind.ARG_LIST and start + 3 == end:
                    has_parens = True
                    p_start = toks[start + 2].abs_start
                    p_end = toks[start + 2].abs_end
                    arg_toks = _mc_collect_children(
                        arena, toks[start + 2].handle, toks[start + 2].abs_start
                    )
                    arg_lo = 1 if (len(arg_toks) > 0 and arg_toks[0].kind == SyntaxKind.L_PAREN) else 0
                    arg_hi = len(arg_toks) - 1 if (len(arg_toks) > 0 and arg_toks[len(arg_toks) - 1].kind == SyntaxKind.R_PAREN) else len(arg_toks)
                elif toks[start + 2].kind == SyntaxKind.L_PAREN and _mc_find_matching(toks, start + 2, end) == end - 1:
                    has_parens = True
                    p_start = toks[start + 2].abs_start
                    p_end = toks[end - 1].abs_end
                    arg_toks = toks.copy()
                    arg_lo = start + 3
                    arg_hi = end - 1
                else:
                    return
        if cv_name.byte_length() > 0:
            if is_parametric_enum_existential(subj_type):
                res.push_err(
                    String("E_PARAMETRIC_ENUM_MATCH"),
                    String("cannot match on a parametric enum type"),
                    cv_start,
                    cv_end,
                )
                return
            if case .some(ref einfo) = _lookup_enum(env, subj_type):
                _validate_enum_or_union_case(
                    arena,
                    env,
                    einfo,
                    cv_name,
                    cv_start,
                    cv_end,
                    has_parens,
                    arg_toks,
                    arg_lo,
                    arg_hi,
                    p_start,
                    p_end,
                    is_comptime,
                    bind_kind,
                    res,
                )
                return
            if env.has_errored_case_names(_mc_strip_type_params(_mc_strip_outer_parens(subj_type))):
                res.add_to_covering = False
        return

    # 13. Qualified enum/union case pattern: `Type.case` or `Type.case(...)`.
    if (
        start + 2 < end
        and _mc_is_ident_kind(k0)
        and toks[start + 1].kind == SyntaxKind.DOT
    ):
        var qtype = _mc_strip_backticks(_mc_text(arena, toks[start].handle))
        var cv_tok = toks[start + 2].copy()
        var cv_name = String("")
        var cv_start = cv_tok.abs_start
        var cv_end = cv_tok.abs_end
        var has_parens = False
        var arg_toks = List[MatchTok]()
        var arg_lo = 0
        var arg_hi = 0
        var p_start = cv_end
        var p_end = cv_end
        if cv_tok.kind == SyntaxKind.CALL_EXPR and start + 3 == end:
            var ckids = _mc_collect_children(arena, cv_tok.handle, cv_tok.abs_start)
            if len(ckids) > 0 and _mc_is_ident_kind(ckids[0].kind):
                cv_name = _mc_strip_backticks(_mc_text(arena, ckids[0].handle))
                cv_start = ckids[0].abs_start
                cv_end = ckids[0].abs_end
                if len(ckids) >= 2 and ckids[len(ckids) - 1].kind == SyntaxKind.ARG_LIST:
                    has_parens = True
                    p_start = ckids[len(ckids) - 1].abs_start
                    p_end = ckids[len(ckids) - 1].abs_end
                    arg_toks = _mc_collect_children(
                        arena,
                        ckids[len(ckids) - 1].handle,
                        ckids[len(ckids) - 1].abs_start,
                    )
                    arg_lo = 1 if (len(arg_toks) > 0 and arg_toks[0].kind == SyntaxKind.L_PAREN) else 0
                    arg_hi = len(arg_toks) - 1 if (len(arg_toks) > 0 and arg_toks[len(arg_toks) - 1].kind == SyntaxKind.R_PAREN) else len(arg_toks)
        elif _mc_is_ident_kind(cv_tok.kind):
            cv_name = _mc_strip_backticks(_mc_text(arena, cv_tok.handle))
            if start + 3 < end:
                if toks[start + 3].kind == SyntaxKind.ARG_LIST and start + 4 == end:
                    has_parens = True
                    p_start = toks[start + 3].abs_start
                    p_end = toks[start + 3].abs_end
                    arg_toks = _mc_collect_children(
                        arena, toks[start + 3].handle, toks[start + 3].abs_start
                    )
                    arg_lo = 1 if (len(arg_toks) > 0 and arg_toks[0].kind == SyntaxKind.L_PAREN) else 0
                    arg_hi = len(arg_toks) - 1 if (len(arg_toks) > 0 and arg_toks[len(arg_toks) - 1].kind == SyntaxKind.R_PAREN) else len(arg_toks)
                elif toks[start + 3].kind == SyntaxKind.L_PAREN and _mc_find_matching(toks, start + 3, end) == end - 1:
                    has_parens = True
                    p_start = toks[start + 3].abs_start
                    p_end = toks[end - 1].abs_end
                    arg_toks = toks.copy()
                    arg_lo = start + 4
                    arg_hi = end - 1
                else:
                    return
        if cv_name.byte_length() > 0:
            var einfo_opt = _lookup_enum(env, subj_type)
            if not einfo_opt:
                einfo_opt = _lookup_enum(env, qtype)
            if case .some(ref einfo) = einfo_opt:
                var subj_base = _mc_strip_type_params(_mc_strip_outer_parens(subj_type))
                if qtype == _mc_strip_type_params(einfo.name) or qtype == subj_base:
                    _validate_enum_or_union_case(
                        arena,
                        env,
                        einfo,
                        cv_name,
                        cv_start,
                        cv_end,
                        has_parens,
                        arg_toks,
                        arg_lo,
                        arg_hi,
                        p_start,
                        p_end,
                        is_comptime,
                        bind_kind,
                        res,
                    )
                    return
        return

    # 14. Struct pattern `Type(...)` (or unknown callee `foo()`).
    if k0 == SyntaxKind.CALL_EXPR and start + 1 == end:
        var ckids = _mc_collect_children(arena, toks[start].handle, toks[start].abs_start)
        if len(ckids) >= 2 and ckids[len(ckids) - 1].kind == SyntaxKind.ARG_LIST:
            var callee_end = len(ckids) - 1
            if callee_end == 1 and _mc_is_ident_kind(ckids[0].kind):
                var cname = _mc_strip_backticks(_mc_text(arena, ckids[0].handle))
                var akids = _mc_collect_children(
                    arena,
                    ckids[callee_end].handle,
                    ckids[callee_end].abs_start,
                )
                var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                _check_struct_pattern(
                    arena,
                    env,
                    cname,
                    ckids[0].abs_start,
                    ckids[0].abs_end,
                    toks[start].abs_start,
                    toks[start].abs_end,
                    akids,
                    alo,
                    ahi,
                    subj_type,
                    subj_indet,
                    is_comptime,
                    check_dups,
                    res,
                )
                return
            # Dotted callee inside CALL_EXPR (e.g. `ATTR_EXPR` `Optional.some(...)`).
            if callee_end == 1 and ckids[0].kind == SyntaxKind.ATTR_EXPR:
                var ak = _mc_collect_children(arena, ckids[0].handle, ckids[0].abs_start)
                if len(ak) == 3 and _mc_is_ident_kind(ak[0].kind) and ak[1].kind == SyntaxKind.DOT and _mc_is_ident_kind(ak[2].kind):
                    var qtype = _mc_strip_backticks(_mc_text(arena, ak[0].handle))
                    var cv_name = _mc_strip_backticks(_mc_text(arena, ak[2].handle))
                    var einfo_opt = _lookup_enum(env, subj_type)
                    if not einfo_opt:
                        einfo_opt = _lookup_enum(env, qtype)
                    if case .some(ref einfo) = einfo_opt:
                        var args = _mc_collect_children(
                            arena,
                            ckids[callee_end].handle,
                            ckids[callee_end].abs_start,
                        )
                        var alo = 1 if (len(args) > 0 and args[0].kind == SyntaxKind.L_PAREN) else 0
                        var ahi = len(args) - 1 if (len(args) > 0 and args[len(args) - 1].kind == SyntaxKind.R_PAREN) else len(args)
                        _validate_enum_or_union_case(
                            arena,
                            env,
                            einfo,
                            cv_name,
                            ak[2].abs_start,
                            ak[2].abs_end,
                            True,
                            args,
                            alo,
                            ahi,
                            ckids[callee_end].abs_start,
                            ckids[callee_end].abs_end,
                            is_comptime,
                            bind_kind,
                            res,
                        )
                        return
        return

    # 15. Dotted `ATTR_EXPR` (e.g. `Optional.Nope`).
    if k0 == SyntaxKind.ATTR_EXPR and start + 1 == end:
        var ak = _mc_collect_children(arena, toks[start].handle, toks[start].abs_start)
        if len(ak) == 3 and _mc_is_ident_kind(ak[0].kind) and ak[1].kind == SyntaxKind.DOT and _mc_is_ident_kind(ak[2].kind):
            var qtype = _mc_strip_backticks(_mc_text(arena, ak[0].handle))
            var cv_name = _mc_strip_backticks(_mc_text(arena, ak[2].handle))
            var einfo_opt = _lookup_enum(env, subj_type)
            if not einfo_opt:
                einfo_opt = _lookup_enum(env, qtype)
            if case .some(ref einfo) = einfo_opt:
                _validate_enum_or_union_case(
                    arena,
                    env,
                    einfo,
                    cv_name,
                    ak[2].abs_start,
                    ak[2].abs_end,
                    False,
                    List[MatchTok](),
                    0,
                    0,
                    ak[2].abs_end,
                    ak[2].abs_end,
                    is_comptime,
                    bind_kind,
                    res,
                )
        return

    # 16. Reject remaining non-pattern expressions (e.g. `pair[0]`, `pair[1] + 1`).
    if _mc_is_invalid_expr_pattern(toks, start, end):
        res.push_err(
            String("E_INVALID_PATTERN"),
            String(
                "expression is not a valid match pattern; use '==' to compare against its value"
            ),
            toks[start].abs_start,
            toks[end - 1].abs_end,
        )


def _mc_is_invalid_expr_pattern(
    toks: List[MatchTok], start: Int, end: Int
) -> Bool:
    if start + 1 < end:
        for i in range(start, end):
            var k = toks[i].kind
            if (
                k == SyntaxKind.SUBSCRIPT_LIST
                or k == SyntaxKind.L_BRACKET
                or k == SyntaxKind.PLUS
                or k == SyntaxKind.MINUS
                or k == SyntaxKind.STAR
                or k == SyntaxKind.SLASH
                or k == SyntaxKind.SLASH_SLASH
                or k == SyntaxKind.PERCENT
                or k == SyntaxKind.STAR_STAR
                or k == SyntaxKind.AMP
                or k == SyntaxKind.CARET
                or k == SyntaxKind.LSHIFT
                or k == SyntaxKind.RSHIFT
                or k == SyntaxKind.LESS
                or k == SyntaxKind.LEQ
                or k == SyntaxKind.GREATER
                or k == SyntaxKind.GEQ
                or k == SyntaxKind.NEQ
                or k == SyntaxKind.EQ_EQ
            ):
                return True
    return False


def _check_tuple_pattern(
    arena: GreenArena,
    env: MatchTypeEnv,
    toks: List[MatchTok],
    elem_segs: List[Tuple[Int, Int]],
    span_start: UInt32,
    span_end: UInt32,
    subj_type: String,
    subj_indet: Bool,
    is_comptime: Bool,
    is_top_level: Bool,
    check_dups: Bool,
    mut res: MatchPatCheckResult,
):
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:506-545
    var n_pat = len(elem_segs)
    var has_concrete_subj = subj_type.byte_length() > 0 and not subj_indet
    # Allow `comptime match` parametric tuple subjects (`Tuple[Int, Int]`, `Tuple[*Ts]`).
    if subj_type.byte_length() > 0 and _mc_is_tuple_type(subj_type):
        if _mc_is_pack_tuple(subj_type):
            res.push_err(
                String("E_TUPLE_PAT_PARAMETRIC"),
                String(
                    t"cannot match value of parametric tuple type '{subj_type}' against a pattern with {n_pat} element{_mc_plural(n_pat)}"
                ),
                span_start,
                span_end,
            )
            return
        var elem_types = _mc_tuple_elem_types(subj_type)
        if len(elem_types) > 0 and len(elem_types) != n_pat:
            res.push_err(
                String("E_TUPLE_PAT_ARITY"),
                String(
                    t"cannot match value of '{subj_type}' of {len(elem_types)} element{_mc_plural(len(elem_types))} against a pattern with {n_pat} element{_mc_plural(n_pat)}"
                ),
                span_start,
                span_end,
            )
            return
        var all_irref = True
        for i in range(n_pat):
            var ety = elem_types[i] if i < len(elem_types) else String("")
            var e_indet = ety.byte_length() == 0
            var sub = MatchPatCheckResult()
            _check_pattern_node(
                arena,
                env,
                toks,
                elem_segs[i][0],
                elem_segs[i][1],
                ety,
                e_indet,
                is_comptime,
                MATCH_BIND_BARE,
                False,
                False,
                sub,
            )
            if not sub.is_irrefutable:
                all_irref = False
            if not sub.add_to_covering:
                res.add_to_covering = False
            if sub.had_error:
                res.had_error = True
            if sub.has_var:
                res.has_var = True
            if sub.has_ref_or_bind:
                res.has_ref_or_bind = True
            for di in range(len(sub.diags)):
                res.diags.append(sub.diags[di].copy())
            for bi in range(len(sub.bindings)):
                ref b = sub.bindings[bi]
                _record_binding(
                    res,
                    b.name,
                    b.kind,
                    b.type_name,
                    b.abs_start,
                    b.abs_end,
                    b.is_indet,
                    False,
                    is_comptime,
                    check_dups,
                )
        res.is_irrefutable = all_irref
        return

    if has_concrete_subj and not _mc_is_tuple_type(subj_type):
        var clean_subj = _mc_strip_outer_parens(subj_type)
        var subj_base = _mc_strip_type_params(clean_subj)
        if env.has_known_type(subj_base):
            res.push_err(
                String("E_TUPLE_PAT_SUBJECT"),
                String(
                    t"expected a tuple type to match against, got '{clean_subj}'"
                ),
                span_start,
                span_end,
            )
            return

    # Unknown/indeterminate subject: still validate elements & duplicate bindings.
    var all_irref = True
    for i in range(n_pat):
        var sub = MatchPatCheckResult()
        _check_pattern_node(
            arena,
            env,
            toks,
            elem_segs[i][0],
            elem_segs[i][1],
            String(""),
            True,
            is_comptime,
            MATCH_BIND_BARE,
            False,
            False,
            sub,
        )
        if not sub.is_irrefutable:
            all_irref = False
        if not sub.add_to_covering:
            res.add_to_covering = False
        if sub.had_error:
            res.had_error = True
        if sub.has_var:
            res.has_var = True
        if sub.has_ref_or_bind:
            res.has_ref_or_bind = True
        for di in range(len(sub.diags)):
            res.diags.append(sub.diags[di].copy())
        for bi in range(len(sub.bindings)):
            ref b = sub.bindings[bi]
            _record_binding(
                res,
                b.name,
                b.kind,
                b.type_name,
                b.abs_start,
                b.abs_end,
                b.is_indet,
                False,
                is_comptime,
                check_dups,
            )
    res.is_irrefutable = all_irref


def _check_struct_pattern(
    arena: GreenArena,
    env: MatchTypeEnv,
    callee_name: String,
    callee_start: UInt32,
    callee_end: UInt32,
    full_start: UInt32,
    full_end: UInt32,
    arg_toks: List[MatchTok],
    arg_lo: Int,
    arg_hi: Int,
    subj_type: String,
    subj_indet: Bool,
    is_comptime: Bool,
    check_dups: Bool,
    mut res: MatchPatCheckResult,
):
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:717-809
    if not env.has_known_type(callee_name):
        res.push_err(
            String("E_UNKNOWN_DECL"),
            String(t"use of unknown declaration '{callee_name}'"),
            callee_start,
            callee_end,
        )
        return
    var clean_subj = _mc_strip_outer_parens(subj_type)
    var subj_base = _mc_strip_type_params(clean_subj)
    var callee_canon = _resolve_alias_name(env, _mc_strip_type_params(callee_name))
    var subj_canon = _resolve_alias_name(env, subj_base)
    if (
        not subj_indet
        and subj_base.byte_length() > 0
        and callee_canon != subj_canon
    ):
        res.push_err(
            String("E_STRUCT_PAT_TYPE"),
            String(
                t"cannot match value of type '{clean_subj}' against pattern type '{callee_name}'"
            ),
            callee_start,
            callee_end,
        )
        return

    var asegs = List[Tuple[Int, Int]]()
    if arg_lo < arg_hi:
        var raw_segs = _mc_split_top_level(arg_toks, arg_lo, arg_hi, SyntaxKind.COMMA)
        for si in range(len(raw_segs)):
            if raw_segs[si][0] < raw_segs[si][1]:
                asegs.append(raw_segs[si])

    if len(asegs) == 0:
        res.push_warn(
            String("W_EMPTY_STRUCT_PATTERN"),
            String(
                "struct pattern without subpatterns does not test anything; replace it with '_'"
            ),
            full_start,
            full_end,
        )
        res.is_irrefutable = True
        res.has_empty_struct_warn = True
        return

    var sinfo_opt = _lookup_struct(env, clean_subj) if clean_subj.byte_length() > 0 else None
    var seen_fields = List[String]()
    var seen_starts = List[UInt32]()
    var seen_ends = List[UInt32]()

    for si in range(len(asegs)):
        var s = asegs[si][0]
        var e = asegs[si][1]
        if arg_toks[s].kind == SyntaxKind.STAR or arg_toks[s].kind == SyntaxKind.STAR_STAR:
            res.push_err(
                String("E_STRUCT_PAT_POS_OR_UNPACK"),
                String(
                    "struct patterns do not support positional or unpacked arguments"
                ),
                arg_toks[s].abs_start,
                arg_toks[e - 1].abs_end,
            )
            return
        var eq_i = _mc_find_top_level(arg_toks, s, e, SyntaxKind.EQUAL)
        if eq_i != s + 1 or not _mc_is_ident_kind(arg_toks[s].kind) or eq_i + 1 >= e:
            res.push_err(
                String("E_STRUCT_PAT_POS_OR_UNPACK"),
                String(
                    "struct patterns do not support positional or unpacked arguments"
                ),
                arg_toks[s].abs_start,
                arg_toks[e - 1].abs_end,
            )
            return
        var fname = _mc_strip_backticks(_mc_text(arena, arg_toks[s].handle))
        var fty = String("")
        var f_indet = True
        if case .some(ref si_info) = sinfo_opt:
            var fpair = _find_field_type(si_info, fname)
            if not fpair[0]:
                res.push_err(
                    String("E_STRUCT_PAT_FIELD"),
                    String(t"'{fname}' is not a field of '{clean_subj}'"),
                    arg_toks[s].abs_start,
                    arg_toks[s].abs_end,
                )
                return
            fty = fpair[1]
            f_indet = fty.byte_length() == 0
        for prev_i in range(len(seen_fields)):
            if seen_fields[prev_i] == fname:
                # Match Mojo 1.3.0 oracle wording (`match_diags.mojo:266`).
                res.push_err(
                    String("E_DUP_KWARG"),
                    String(
                        t"keyword argument '{fname}' was already used; remove the duplicate"
                    ),
                    arg_toks[s].abs_start,
                    arg_toks[s].abs_end,
                    note_message=String("previously specified here"),
                    note_start=seen_starts[prev_i],
                    note_end=seen_ends[prev_i],
                )
                return
        seen_fields.append(fname)
        seen_starts.append(arg_toks[s].abs_start)
        seen_ends.append(arg_toks[s].abs_end)
        _check_pattern_node(
            arena,
            env,
            arg_toks,
            eq_i + 1,
            e,
            fty,
            f_indet,
            is_comptime,
            MATCH_BIND_BARE,
            False,
            check_dups,
            res,
        )


def check_match_pattern(
    arena: GreenArena,
    env: MatchTypeEnv,
    toks: List[MatchTok],
    start: Int,
    end: Int,
    subj_type: String,
    subj_indet: Bool,
    is_comptime: Bool,
    subj_is_rvalue: Bool,
    subj_is_consumed: Bool,
    subj_is_scalar_rvalue: Bool,
    has_guard: Bool,
) -> MatchPatCheckResult:
    """Validate one `case <pattern>:` arm and collect bindings & diagnostics."""
    var res = MatchPatCheckResult()
    if start >= end:
        return res^
    _check_pattern_node(
        arena,
        env,
        toks,
        start,
        end,
        subj_type,
        subj_indet,
        is_comptime,
        MATCH_BIND_BARE,
        True,
        True,
        res,
    )
    # Top-level `ref` on a non-memory scalar rvalue (`match Int(): case ref z:`).
    # Mojo 1.3.0 rejects this (`IREmitter.cpp:842-846`); do NOT trigger inside
    # aggregate/MRValue tuples such as `match make_linear_pair(): case (var v, ref r):`.
    if subj_is_rvalue and subj_is_scalar_rvalue and not is_comptime:
        for bi in range(len(res.bindings)):
            ref b = res.bindings[bi]
            if b.kind == MATCH_BIND_REF and b.is_top_level:
                var clean_bty = _mc_strip_outer_parens(b.type_name)
                if clean_bty.byte_length() == 0:
                    clean_bty = _mc_strip_outer_parens(subj_type)
                res.push_err(
                    String("E_NO_MEMORY_ORIGIN"),
                    String(
                        t"value of type '{clean_bty}' doesn't have a memory origin in 'ref' binding"
                    ),
                    b.abs_start,
                    b.abs_end,
                    kills_covering=False,
                )
    return res^


def needs_var_binding_implicit_copy(
    is_top_level_binding: Bool,
    subj_is_consumed: Bool,
    has_guard: Bool,
    is_tuple_subject: Bool,
    has_ref_or_bind: Bool,
) -> Bool:
    """True when a `var` binding must implicitly copy instead of transferring.

    # upstream: Mojo/lib/MojoParser/ParserStmts.cpp:553-578
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:1395-1433
    """
    if has_guard:
        return True
    if not subj_is_consumed:
        return True
    if not is_top_level_binding and is_tuple_subject and has_ref_or_bind:
        return True
    return False


def format_implicit_copy_error(type_name: String) -> String:
    """Format upstream implicit-copy error (`IREmitter.cpp:1251-1254`)."""
    var clean = _mc_strip_outer_parens(type_name)
    return String(
        t"value of type '{clean}' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'"
    )


def check_case_pattern_enum_name(
    arena: GreenArena,
    einfo: MatchEnumInfo,
    toks: List[MatchTok],
    start: Int,
    end: Int,
) -> List[LinearDiagSpec]:
    """Validate `.Case` / `Type.Case` name spelling in `if case` / `guard case` / `__guard case`.

    # upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1895-1904, 2103-2110
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:884-918
    """
    var out = List[LinearDiagSpec]()
    if start >= end or len(einfo.variants) == 0:
        return out^
    var env = MatchTypeEnv()
    var base = _mc_strip_type_params(_mc_strip_outer_parens(einfo.name))
    if base.byte_length() > 0:
        env.enums[base] = einfo.copy()
    var res = MatchPatCheckResult()
    _check_pattern_node(
        arena,
        env,
        toks,
        start,
        end,
        einfo.name,
        False,
        False,
        MATCH_BIND_BARE,
        True,
        False,
        res,
    )
    for i in range(len(res.diags)):
        if res.diags[i].code == "E_UNKNOWN_CASE":
            out.append(res.diags[i].copy())
    return out^
