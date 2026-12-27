"""Origin interning, embedded-origin extraction, and subscript `__getitem__` resolution.

Layer: `mo_v4.sema_expr` (depends on `base`, `core_ir`, `sig`).

Centralizes two-tier `OriginTable` emission for `check_body.mojo` so local
bindings, parameters, field projections, owned container interiors, tuple
elements, `ref[...]` mutability, embedded pointer/span/struct origins, and
subscript projections are emitted cleanly without bloating `check_body.mojo`.

# upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:193-380
# upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1475-1802
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2040-2185,3011-3045,3267-3305
# upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:1433-1447
"""

from std.collections import Dict, List, Optional

from mo_v4.base import AnalysisResult, IndeterminateReason, SymId
from mo_v4.core_ir import (
    ORIGIN_FLAG_FIELD_PROJECTION,
    OriginKind,
    OriginMutability,
    OriginRecord,
    OriginRef,
    OriginTable,
)
from mo_v4.sig import ParamSig


# ===-----------------------------------------------------------------------===#
# Small string & type-argument helpers
# ===-----------------------------------------------------------------------===#


def _trim_str(s: StringSpan[_]) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and (
        bs[lo] == UInt8(ord(" "))
        or bs[lo] == UInt8(ord("\t"))
        or bs[lo] == UInt8(ord("\n"))
        or bs[lo] == UInt8(ord("\r"))
    ):
        lo += 1
    while hi > lo and (
        bs[hi - 1] == UInt8(ord(" "))
        or bs[hi - 1] == UInt8(ord("\t"))
        or bs[hi - 1] == UInt8(ord("\n"))
        or bs[hi - 1] == UInt8(ord("\r"))
    ):
        hi -= 1
    if hi <= lo:
        return String("")
    return String(StringSpan(unsafe_from_utf8=bs[lo:hi]))


def _norm_ws(raw: String) -> String:
    var bs = raw.as_bytes()
    var out = String("")
    for i in range(len(bs)):
        var b = bs[i]
        if (
            b == UInt8(ord(" "))
            or b == UInt8(ord("\t"))
            or b == UInt8(ord("\n"))
            or b == UInt8(ord("\r"))
        ):
            continue
        out += String(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
    return out^


def _strip_outer_parens_oe(raw: String) -> String:
    var cur = _trim_str(raw)
    while cur.byte_length() >= 2:
        var bs = cur.as_bytes()
        if bs[0] != UInt8(ord("(")) or bs[len(bs) - 1] != UInt8(ord(")")):
            break
        var d = 0
        var wraps_all = True
        for i in range(len(bs) - 1):
            var c = bs[i]
            if c == UInt8(ord("(")) or c == UInt8(ord("[")) or c == UInt8(ord("{")):
                d += 1
            elif c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}")):
                d -= 1
                if d == 0 and i < len(bs) - 1:
                    wraps_all = False
                    break
        if not wraps_all:
            break
        var next_cur = _trim_str(StringSpan(unsafe_from_utf8=bs[1 : len(bs) - 1]))
        cur = next_cur^
    return cur^


def _strip_ref_qualifier(raw: String) -> String:
    var s = _trim_str(raw)
    var bs = s.as_bytes()
    if len(bs) >= 4 and StringSpan(unsafe_from_utf8=bs[0:4]) == "ref ":
        return _trim_str(StringSpan(unsafe_from_utf8=bs[4 : len(bs)]))
    if len(bs) >= 4 and StringSpan(unsafe_from_utf8=bs[0:4]) == "ref[":
        var d = 0
        var end_b = -1
        for i in range(3, len(bs)):
            var c = bs[i]
            if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
                d += 1
            elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
                d -= 1
                if d == 0:
                    end_b = i
                    break
        if end_b > 3 and end_b + 1 < len(bs):
            return _trim_str(StringSpan(unsafe_from_utf8=bs[end_b + 1 : len(bs)]))
    return s^


def strip_type_head(type_name: String) -> String:
    """Return base type name before `[...]` (stripping any leading `ref[...]`)."""
    var s = _strip_ref_qualifier(type_name)
    var bs = s.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("[")):
            return _trim_str(StringSpan(unsafe_from_utf8=bs[0:i]))
    return s^


def split_type_args_balanced(type_name: String) -> List[String]:
    """Split top-level generic arguments inside `Head[A, B, ...]`."""
    var out = List[String]()
    var s = _strip_ref_qualifier(type_name)
    var bs = s.as_bytes()
    var n = len(bs)
    var lb = -1
    var d = 0
    for i in range(n):
        var c = bs[i]
        if c == UInt8(ord("(")) or c == UInt8(ord("{")):
            d += 1
        elif c == UInt8(ord(")")) or c == UInt8(ord("}")):
            if d > 0:
                d -= 1
        elif c == UInt8(ord("[")) and d == 0:
            lb = i
            break
    if lb < 0:
        return out^
    var rb = -1
    d = 0
    for i in range(lb, n):
        var c = bs[i]
        if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
            d += 1
        elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
            d -= 1
            if d == 0:
                rb = i
                break
    if rb <= lb + 1:
        return out^
    var start = lb + 1
    d = 0
    var in_q = UInt8(0)
    for i in range(lb + 1, rb):
        var c = bs[i]
        if in_q != UInt8(0):
            if c == UInt8(ord("\\")) and i + 1 < rb:
                continue
            if c == in_q:
                in_q = UInt8(0)
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
            continue
        if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
            d += 1
        elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
            if d > 0:
                d -= 1
        elif c == UInt8(ord(",")) and d == 0:
            var seg = _trim_str(StringSpan(unsafe_from_utf8=bs[start:i]))
            if seg.byte_length() > 0:
                out.append(seg^)
            start = i + 1
    var last = _trim_str(StringSpan(unsafe_from_utf8=bs[start:rb]))
    if last.byte_length() > 0:
        out.append(last^)
    return out^


def _split_top_commas(inner: String) -> List[String]:
    var out = List[String]()
    var bs = inner.as_bytes()
    var n = len(bs)
    var start = 0
    var d = 0
    var in_q = UInt8(0)
    for i in range(n):
        var c = bs[i]
        if in_q != UInt8(0):
            if c == in_q:
                in_q = UInt8(0)
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
            continue
        if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
            d += 1
        elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
            if d > 0:
                d -= 1
        elif c == UInt8(ord(",")) and d == 0:
            var seg = _trim_str(StringSpan(unsafe_from_utf8=bs[start:i]))
            if seg.byte_length() > 0:
                out.append(seg^)
            start = i + 1
    var last = _trim_str(StringSpan(unsafe_from_utf8=bs[start:n]))
    if last.byte_length() > 0:
        out.append(last^)
    return out^


def parse_const_uint_index(seg_text: String) -> Int:
    """Parse a non-negative integer literal subscript index, else return -1."""
    var s = _strip_outer_parens_oe(seg_text)
    var bs = s.as_bytes()
    if len(bs) == 0:
        return -1
    var val = 0
    for i in range(len(bs)):
        var b = bs[i]
        if b == UInt8(ord("_")):
            continue
        if b < UInt8(ord("0")) or b > UInt8(ord("9")):
            return -1
        val = val * 10 + Int(b - UInt8(ord("0")))
        if val > 1_000_000:
            return -1
    return val


def _extract_quoted_interior_label(text: String, marker_end: Int) -> String:
    var bs = text.as_bytes()
    var n = len(bs)
    var i = marker_end
    while i < n and (bs[i] == UInt8(ord(" ")) or bs[i] == UInt8(ord("\t"))):
        i += 1
    if i >= n or bs[i] != UInt8(ord("[")):
        return String("element")
    i += 1
    while i < n and (bs[i] == UInt8(ord(" ")) or bs[i] == UInt8(ord("\t"))):
        i += 1
    if i >= n or (bs[i] != UInt8(ord('"')) and bs[i] != UInt8(ord("'"))):
        return String("element")
    var q = bs[i]
    var start = i + 1
    var j = start
    while j < n and bs[j] != q:
        j += 1
    if j > start and j < n:
        return String(StringSpan(unsafe_from_utf8=bs[start:j]))
    return String("element")


def parse_interior_origin_marker(ret_type_name: String) -> Tuple[Bool, String]:
    """Detect `_get_owned_interior["lbl"]` or `_get_ref_with_unsafe_interior_origin["lbl"]`."""
    var m1 = String("_get_owned_interior")
    if case .some(p1) = ret_type_name.find(m1):
        var lbl = _extract_quoted_interior_label(ret_type_name, p1 + m1.byte_length())
        return (True, lbl^)
    var m2 = String("_get_ref_with_unsafe_interior_origin")
    if case .some(p2) = ret_type_name.find(m2):
        var lbl = _extract_quoted_interior_label(ret_type_name, p2 + m2.byte_length())
        return (True, lbl^)
    return (False, String(""))


def extract_return_ref_origin_expr(ret_type_name: String) -> Tuple[Bool, String]:
    """Extract `(is_ref_ret, origin_expr)` from `ref[origin_expr] T` or `ref T`."""
    var s = _trim_str(ret_type_name)
    var bs = s.as_bytes()
    if len(bs) >= 4 and StringSpan(unsafe_from_utf8=bs[0:4]) == "ref[":
        var d = 0
        for i in range(3, len(bs)):
            var c = bs[i]
            if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
                d += 1
            elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
                d -= 1
                if d == 0:
                    var oexpr = _trim_str(StringSpan(unsafe_from_utf8=bs[4:i]))
                    return (True, oexpr^)
        return (True, String(""))
    if len(bs) >= 4 and StringSpan(unsafe_from_utf8=bs[0:4]) == "ref ":
        return (True, String(""))
    return (False, String(""))


def substitute_self_type_params(
    ret_elem_type: String,
    base_type_name: String,
    struct_params: List[ParamSig],
) -> String:
    """Substitute `Self.T` / `T` inside a member return type using `base_type_name` args."""
    var cur = _trim_str(ret_elem_type)
    if cur.byte_length() == 0 or len(struct_params) == 0:
        return cur^
    var targs = split_type_args_balanced(base_type_name)
    if len(targs) == 0:
        return cur^
    var stripped = cur
    if stripped.startswith("Self."):
        var tail_s = String(stripped[byte=5 : stripped.byte_length()])
        stripped = tail_s^
    for pi in range(len(struct_params)):
        if pi >= len(targs):
            break
        if struct_params[pi].name == stripped:
            return targs[pi]
    return cur^


# ===-----------------------------------------------------------------------===#
# Two-tier OriginTable initialization & interning helpers
# ===-----------------------------------------------------------------------===#


def fork_origin_table_empty() -> OriginTable:
    """Create a fresh body-local `OriginTable` backed by an empty frozen base."""
    var base = OriginTable()
    base.freeze_base()
    return base.fork_local()


def fork_origin_table_from_base(base: OriginTable) -> OriginTable:
    """Fork a body-local `OriginTable` from `base`, freezing fallback if empty."""
    if base.is_base_frozen():
        return base.fork_local()
    return fork_origin_table_empty()


def intern_binding_origin(
    mut table: OriginTable,
    sym: SymId,
    slot: UInt32,
    is_mut: Bool,
) -> OriginRef:
    """Intern a local variable storage origin tagged `OriginKind.BINDING`."""
    var mutab = OriginMutability.MUT if is_mut else OriginMutability.IMM
    return table.intern_local(OriginRecord.binding(mutab, sym.raw, slot))


def intern_param_origin(
    mut table: OriginTable,
    decl_id: UInt32,
    sym: SymId,
    index: UInt32,
    is_mut: Bool,
) -> OriginRef:
    """Intern a parameter origin tagged `OriginKind.PARAM` (never triggers escaping-local)."""
    var mutab = OriginMutability.MUT if is_mut else OriginMutability.IMM
    return table.intern_local(OriginRecord.param(mutab, decl_id, sym.raw, index))


def intern_field_projection_origin(
    mut table: OriginTable,
    parent: OriginRef,
    field_sym: SymId,
    field_index: UInt32 = UInt32(0),
    mutability: Optional[OriginMutability] = None,
) -> OriginRef:
    """Intern a struct field projection origin (`ORIGIN_FLAG_FIELD_PROJECTION`).

    Participates in upward exclusivity walks (`s.a` vs `s.b` disjoint, `s.a` vs
    `s` conflicts) without being mistaken for an invalidatable dynamic interior.

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1628-1632
    """
    if not parent.is_valid():
        return OriginRef.INVALID
    var eff_mut = OriginMutability.IMM
    if case .some(m) = mutability:
        eff_mut = m
    elif case .some(pr) = table.get(parent):
        eff_mut = pr.mutability
    var rec = OriginRecord.interior(eff_mut, parent, field_sym.raw, field_index)
    rec.flags = ORIGIN_FLAG_FIELD_PROJECTION
    return table.intern_local(rec)


def intern_interior_origin(
    mut table: OriginTable,
    parent: OriginRef,
    field_sym: SymId,
    field_index: UInt32 = UInt32(0),
    mutability: Optional[OriginMutability] = None,
) -> OriginRef:
    """Intern a dynamic/owned container interior origin (`xs["element"]`, `owner.first()`).

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1634-1638
    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2142-2165
    """
    if not parent.is_valid():
        return OriginRef.INVALID
    var eff_mut = OriginMutability.IMM
    if case .some(m) = mutability:
        eff_mut = m
    elif case .some(pr) = table.get(parent):
        eff_mut = pr.mutability
    var rec = OriginRecord.interior(eff_mut, parent, field_sym.raw, field_index)
    rec.flags = UInt16(0)
    return table.intern_local(rec)


def intern_element_origin(
    mut table: OriginTable,
    parent: OriginRef,
    elem_index: UInt32,
    mutability: Optional[OriginMutability] = None,
) -> OriginRef:
    """Intern a concrete tuple element projection origin (`tuple[0]` vs `tuple[1]`).

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1628-1632
    """
    if not parent.is_valid():
        return OriginRef.INVALID
    var eff_mut = OriginMutability.IMM
    if case .some(m) = mutability:
        eff_mut = m
    elif case .some(pr) = table.get(parent):
        eff_mut = pr.mutability
    return table.intern_local(
        OriginRecord.origin_element(eff_mut, parent, elem_index)
    )


def intern_union_origin(
    mut table: OriginTable,
    members: Span[OriginRef, _],
    is_mut: Bool,
) -> OriginRef:
    """Flatten, deduplicate, and intern a body-local origin union."""
    var mutab = OriginMutability.MUT if is_mut else OriginMutability.IMM
    return table.intern_local_union(mutab, members)


# ===-----------------------------------------------------------------------===#
# Origin mutability & type-spec classification
# ===-----------------------------------------------------------------------===#


def is_origin_type_spec(raw: String) -> Bool:
    """Return True if `raw` denotes an `Origin` / `MutOrigin` / `ImmOrigin` parameter bound."""
    var s = _norm_ws(raw)
    if (
        s == "Origin"
        or s == "MutOrigin"
        or s == "ImmOrigin"
        or s == "ImmutOrigin"
        or s == "AnyOrigin"
        or s == "MutAnyOrigin"
        or s == "ImmAnyOrigin"
        or s == "ImmutAnyOrigin"
        or s == "MutUnsafeOrigin"
        or s == "ImmUnsafeOrigin"
        or s == "MutExternalOrigin"
        or s == "ImmExternalOrigin"
        or s == "MutStaticOrigin"
        or s == "ImmStaticOrigin"
        or s == "StaticOrigin"
        or s == "StaticConstantOrigin"
        or s == "ExternalOrigin"
        or s == "UntrackedOrigin"
        or s == "UnboundOrigin"
    ):
        return True
    if (
        s.startswith("Origin[")
        or s.startswith("AnyOrigin[")
        or s.startswith("UntrackedOrigin[")
        or s.startswith("ExternalOrigin[")
        or s.startswith("UnsafeOrigin[")
    ):
        return True
    return False


def _origin_mut_flag_from_expr(raw: String) -> Int:
    """Return 1 if definitely mutable, 0 if definitely immutable, -1 if unknown."""
    var s = _norm_ws(raw)
    if (
        s == "MutOrigin"
        or s == "MutAnyOrigin"
        or s == "MutUnsafeOrigin"
        or s == "MutExternalOrigin"
        or s == "MutStaticOrigin"
        or s == "MutUnsafeAnyOrigin"
        or s == "MutUnsafeUntrackedOrigin"
        or s == "Origin[mut=True]"
        or s == "Origin[True]"
        or s == "Origin[mut=Bool(True)]"
        or s == "AnyOrigin[mut=True]"
        or s == "AnyOrigin[True]"
        or s == "UntrackedOrigin[mut=True]"
        or s == "UntrackedOrigin[True]"
        or s == "ExternalOrigin[mut=True]"
    ):
        return 1
    if (
        s == "ImmOrigin"
        or s == "ImmutOrigin"
        or s == "ImmAnyOrigin"
        or s == "ImmutAnyOrigin"
        or s == "ImmUnsafeOrigin"
        or s == "ImmutUnsafeOrigin"
        or s == "ImmExternalOrigin"
        or s == "ImmutExternalOrigin"
        or s == "ImmStaticOrigin"
        or s == "StaticOrigin"
        or s == "StaticConstantOrigin"
        or s == "ExternalOrigin"
        or s == "UnboundOrigin"
        or s == "Origin[]"
        or s == "Origin[mut=False]"
        or s == "Origin[False]"
        or s == "Origin[mut=Bool(False)]"
        or s == "AnyOrigin[mut=False]"
        or s == "AnyOrigin[False]"
        or s == "UntrackedOrigin[mut=False]"
        or s == "UntrackedOrigin[False]"
        or s == "ExternalOrigin[mut=False]"
    ):
        return 0
    if s.startswith("Origin[") or s.startswith("AnyOrigin[") or s.startswith("UntrackedOrigin["):
        if "mut=True" in s or "mut=Bool(True)" in s:
            return 1
        if "mut=False" in s or "mut=Bool(False)" in s:
            return 0
    return -1


def resolve_ref_param_mutability(
    raw_origin_expr: String,
    sig_params: List[ParamSig],
    caller_origin_mut: Dict[String, Bool],
) -> Int:
    """Resolve `ref[...]` parameter mutability: 1=MUT_REF, 0=IMM_REF, -1=unknown.

    Handles `AnyOrigin[mut=True]`, `MutOrigin`, `ImmOrigin`, `Origin[mut=...]`,
    callee origin parameters (`O: MutOrigin`), and in-scope caller origin params.

    # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:347-357
    """
    var trimmed = _trim_str(raw_origin_expr)
    if trimmed.byte_length() == 0:
        return -1
    var direct = _origin_mut_flag_from_expr(trimmed)
    if direct >= 0:
        return direct
    for pi in range(len(sig_params)):
        if sig_params[pi].name == trimmed:
            var bound_res = _origin_mut_flag_from_expr(sig_params[pi].type_name)
            if bound_res >= 0:
                return bound_res
            break
    if case .some(is_m) = caller_origin_mut.find(trimmed):
        return 1 if is_m else 0
    return -1


# ===-----------------------------------------------------------------------===#
# Embedded origin extraction (Pointer / Span / StringSpan / user structs)
# ===-----------------------------------------------------------------------===#


struct EmbeddedOriginEntry(Copyable, Movable):
    """One origin embedded inside a value's type (`Pointer[T, O]`, `Span[T, O]`, ...).

    # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:359-372
    """

    var origin: OriginRef
    var is_mut: Bool
    var origin_label: String
    var formal_origin_param: String

    def __init__(
        out self,
        origin: OriginRef,
        is_mut: Bool,
        origin_label: String = "",
        formal_origin_param: String = "",
    ):
        self.origin = origin
        self.is_mut = is_mut
        self.origin_label = origin_label
        self.formal_origin_param = formal_origin_param


def _resolve_single_origin_atom(
    raw: String,
    mut table: OriginTable,
    named_origins: Dict[String, OriginRef],
    named_mut: Dict[String, Bool],
) -> Tuple[OriginRef, Bool, String]:
    var s = _trim_str(raw)
    if s.byte_length() == 0:
        return (OriginRef.INVALID, False, String(""))
    var ns = _norm_ws(s)
    if (
        ns == "MutAnyOrigin"
        or ns == "AnyOrigin[mut=True]"
        or ns == "AnyOrigin[True]"
        or ns == "MutUnsafeAnyOrigin"
    ):
        return (table.intern_local(OriginRecord.any_origin(OriginMutability.MUT)), True, s)
    if (
        ns == "ImmAnyOrigin"
        or ns == "ImmutAnyOrigin"
        or ns == "AnyOrigin[mut=False]"
        or ns == "AnyOrigin[False]"
    ):
        return (table.intern_local(OriginRecord.any_origin(OriginMutability.IMM)), False, s)
    if (
        ns == "StaticConstantOrigin"
        or ns == "StaticOrigin"
        or ns == "ImmStaticOrigin"
        or ns == "ExternalOrigin"
        or ns == "ImmExternalOrigin"
    ):
        return (
            table.intern_local(OriginRecord.static_origin(OriginMutability.IMM)),
            False,
            s,
        )
    if ns.startswith("UntrackedOrigin"):
        var m = _origin_mut_flag_from_expr(ns) == 1
        var mutab = OriginMutability.MUT if m else OriginMutability.IMM
        return (table.intern_local(OriginRecord.untracked(mutab)), m, s)
    if case .some(o) = named_origins.find(s):
        var is_m = table.is_mutable(o)
        if case .some(nm) = named_mut.find(s):
            is_m = nm
        var lbl = s
        if not s.startswith("origin_of("):
            lbl = String(t"origin_of({s})")
        return (o, is_m, lbl^)
    return (OriginRef.INVALID, False, String(""))


def resolve_origin_expr_to_ref(
    expr: String,
    mut table: OriginTable,
    named_origins: Dict[String, OriginRef],
    named_mut: Dict[String, Bool],
) -> Tuple[OriginRef, Bool, String]:
    """Resolve an origin expression (`origin_of(a, b)`, `spanlife`, `AnyOrigin[...]`) to `OriginRef`."""
    var s = _trim_str(expr)
    if s.byte_length() == 0:
        return (OriginRef.INVALID, False, String(""))
    if s.startswith("origin_of(") and s.endswith(")"):
        var bs = s.as_bytes()
        var inner = _trim_str(StringSpan(unsafe_from_utf8=bs[10 : len(bs) - 1]))
        var parts = _split_top_commas(inner)
        if len(parts) == 0:
            return (OriginRef.INVALID, False, String(""))
        if len(parts) == 1:
            var single = _resolve_single_origin_atom(
                parts[0], table, named_origins, named_mut
            )
            if single[0].is_valid():
                return (single[0], single[1], s)
            return (OriginRef.INVALID, False, String(""))
        var members = List[OriginRef]()
        var any_mut = False
        for i in range(len(parts)):
            var r = _resolve_single_origin_atom(
                parts[i], table, named_origins, named_mut
            )
            if r[0].is_valid():
                members.append(r[0])
                if r[1]:
                    any_mut = True
        if len(members) == 0:
            return (OriginRef.INVALID, False, String(""))
        var u = intern_union_origin(table, members, any_mut)
        return (u, any_mut, s)
    return _resolve_single_origin_atom(s, table, named_origins, named_mut)


def extract_embedded_origins_from_type(
    type_name: String,
    mut table: OriginTable,
    named_origins: Dict[String, OriginRef],
    named_mut: Dict[String, Bool],
    struct_params: List[ParamSig],
    formal_type_name: String = "",
    depth: Int = 0,
) -> AnalysisResult[List[EmbeddedOriginEntry]]:
    """Extract embedded origins from `Pointer`, `Span`, `StringSpan`, and generic user structs.

    Uses `struct_params` to locate origin-typed parameters on arbitrary user
    structs (no hardcoded struct names) and pairs each extracted origin with
    its formal origin parameter name (from `formal_type_name` if supplied) so
    callee `__accesses(none origin)` overrides only that embedded origin.

    # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:238-245,359-372
    """
    var out = List[EmbeddedOriginEntry]()
    if depth > 6:
        return AnalysisResult[List[EmbeddedOriginEntry]].indeterminate(
            IndeterminateReason.FUEL_EXHAUSTED
        )
    if type_name.byte_length() == 0:
        return AnalysisResult[List[EmbeddedOriginEntry]].known(out^)
    var head = strip_type_head(type_name)
    var args = split_type_args_balanced(type_name)
    var formal_args = split_type_args_balanced(formal_type_name)
    if len(args) == 0:
        return AnalysisResult[List[EmbeddedOriginEntry]].known(out^)

    if head == "Pointer" or head == "MutPointer" or head == "ImmPointer" or head == "Span" or head == "MutSpan" or head == "ImmSpan":
        var forced_mut = (
            1
            if (head == "MutPointer" or head == "MutSpan")
            else (0 if (head == "ImmPointer" or head == "ImmSpan") else -1)
        )
        var orig_idx = 1
        if len(args) > orig_idx:
            var res = resolve_origin_expr_to_ref(
                args[orig_idx], table, named_origins, named_mut
            )
            if res[0].is_valid():
                var eff_mut = res[1]
                if forced_mut == 1:
                    eff_mut = True
                elif forced_mut == 0:
                    eff_mut = False
                var fp = (
                    formal_args[orig_idx]
                    if orig_idx < len(formal_args)
                    else String("")
                )
                out.append(EmbeddedOriginEntry(res[0], eff_mut, res[2], fp))
        # Also recurse into element type `T` for nested wrappers like `Pointer[Pointer[Int, O2], O1]`.
        if len(args) > 0:
            var inner_formal = formal_args[0] if len(formal_args) > 0 else String("")
            var nested_res = extract_embedded_origins_from_type(
                args[0],
                table,
                named_origins,
                named_mut,
                List[ParamSig](),
                inner_formal,
                depth + 1,
            )
            if nested_res.is_indeterminate():
                return AnalysisResult[List[EmbeddedOriginEntry]].indeterminate(
                    nested_res.reason
                )
            if case .some(ref nested) = nested_res.value:
                for ni in range(len(nested)):
                    out.append(nested[ni].copy())
        return AnalysisResult[List[EmbeddedOriginEntry]].known(out^)

    if head == "StringSpan" or head == "MutStringSpan" or head == "ImmStringSpan":
        var res = resolve_origin_expr_to_ref(
            args[0], table, named_origins, named_mut
        )
        if res[0].is_valid():
            var eff_mut = res[1]
            if head == "MutStringSpan":
                eff_mut = True
            elif head == "ImmStringSpan":
                eff_mut = False
            var fp = formal_args[0] if len(formal_args) > 0 else String("")
            out.append(EmbeddedOriginEntry(res[0], eff_mut, res[2], fp))
        return AnalysisResult[List[EmbeddedOriginEntry]].known(out^)

    if head == "Tuple":
        for ti in range(len(args)):
            var tf = formal_args[ti] if ti < len(formal_args) else String("")
            var nested_res = extract_embedded_origins_from_type(
                args[ti],
                table,
                named_origins,
                named_mut,
                List[ParamSig](),
                tf,
                depth + 1,
            )
            if nested_res.is_indeterminate():
                return AnalysisResult[List[EmbeddedOriginEntry]].indeterminate(
                    nested_res.reason
                )
            if case .some(ref nested) = nested_res.value:
                for ni in range(len(nested)):
                    out.append(nested[ni].copy())
        return AnalysisResult[List[EmbeddedOriginEntry]].known(out^)

    # General user struct with declared origin parameters (`origin: Origin[mut=True]`, `O: MutOrigin`, etc.).
    for pi in range(len(struct_params)):
        if pi >= len(args):
            break
        if not is_origin_type_spec(struct_params[pi].type_name):
            continue
        var p_mut_flag = _origin_mut_flag_from_expr(struct_params[pi].type_name)
        var res = resolve_origin_expr_to_ref(
            args[pi], table, named_origins, named_mut
        )
        if res[0].is_valid():
            var eff_mut = res[1]
            if p_mut_flag == 1:
                eff_mut = True
            elif p_mut_flag == 0:
                eff_mut = False
            var fp = formal_args[pi] if pi < len(formal_args) else String("")
            out.append(EmbeddedOriginEntry(res[0], eff_mut, res[2], fp))
    return AnalysisResult[List[EmbeddedOriginEntry]].known(out^)


# ===-----------------------------------------------------------------------===#
# Subscript `__getitem__` origin & element type resolution
# ===-----------------------------------------------------------------------===#


struct SubscriptOriginInfo(Copyable, Movable):
    """Result of resolving a subscript expression's element type & origin."""

    var resolved: Bool
    var elem_type_name: String
    var elem_origin: OriginRef
    var elem_is_mut: Bool
    var is_owned_interior: Bool
    var interior_label: String
    var is_tuple_elem: Bool
    var elem_idx: Int
    var place_full_path: String
    var emit_call_op: Bool

    def __init__(
        out self,
        resolved: Bool = False,
        elem_type_name: String = "",
        elem_origin: OriginRef = OriginRef.INVALID,
        elem_is_mut: Bool = False,
        is_owned_interior: Bool = False,
        interior_label: String = "",
        is_tuple_elem: Bool = False,
        elem_idx: Int = -1,
        place_full_path: String = "",
        emit_call_op: Bool = False,
    ):
        self.resolved = resolved
        self.elem_type_name = elem_type_name
        self.elem_origin = elem_origin
        self.elem_is_mut = elem_is_mut
        self.is_owned_interior = is_owned_interior
        self.interior_label = interior_label
        self.is_tuple_elem = is_tuple_elem
        self.elem_idx = elem_idx
        self.place_full_path = place_full_path
        self.emit_call_op = emit_call_op


def resolve_subscript_origin_and_type(
    mut table: OriginTable,
    base_type_name: String,
    base_origin: OriginRef,
    base_embedded_origin: OriginRef,
    base_embedded_mut: Bool,
    base_is_mut: Bool,
    base_place_path: String,
    seg_count: Int,
    first_seg_is_slice: Bool,
    const_idx: Int,
    elem_sym: SymId,
    is_variadic_pack: Bool = False,
    user_has_ref_getitem: Bool = False,
    user_getitem_ret_type: String = "",
    user_getitem_is_mut_self: Bool = False,
    user_struct_params: List[ParamSig] = List[ParamSig](),
) -> SubscriptOriginInfo:
    """Resolve element type and CoreIR origin for subscript expressions.

    Returns `resolved=False` for unknown/unresolvable subscripts so callers
    preserve `IndeterminateReason.UNSUPPORTED_OP` instead of fabricating `MUT`.

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1628-1638
    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2142-2165
    """
    var head = strip_type_head(base_type_name)
    var args = split_type_args_balanced(base_type_name)

    # 1. Pointer dereference `ptr[]`.
    if seg_count == 0 and (
        head == "Pointer"
        or head == "MutPointer"
        or head == "ImmPointer"
        or head == "ArcPointer"
        or head == "UnsafePointer"
    ):
        if len(args) > 0:
            var eff_orig = base_embedded_origin
            var eff_mut = head != "ImmPointer"
            if eff_orig.is_valid():
                eff_mut = base_embedded_mut and (head != "ImmPointer")
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=args[0],
                elem_origin=eff_orig,
                elem_is_mut=eff_mut,
                is_owned_interior=False,
                interior_label=String(""),
                is_tuple_elem=False,
                elem_idx=-1,
                place_full_path=base_place_path,
                emit_call_op=eff_orig.is_valid(),
            )
        return SubscriptOriginInfo()

    # 2. Slice syntax (`xs[a:b]`) — do not claim element interior ref.
    if first_seg_is_slice:
        return SubscriptOriginInfo()

    # 3. Builtin container / aggregate subscript rules (single index).
    if seg_count == 1:
        if head == "List" or head == "InlineArray":
            var elem_ty = args[0] if len(args) > 0 else String("")
            var parent_o = base_origin
            var i_mut = base_is_mut
            var m = OriginMutability.MUT if i_mut else OriginMutability.IMM
            var iorig = (
                intern_interior_origin(table, parent_o, elem_sym, UInt32(0), Optional(m))
                if parent_o.is_valid()
                else OriginRef.INVALID
            )
            var pp = (
                String(t'{base_place_path}["element"]')
                if base_place_path.byte_length() > 0
                else String("")
            )
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=elem_ty,
                elem_origin=iorig,
                elem_is_mut=i_mut,
                is_owned_interior=True,
                interior_label=String("element"),
                is_tuple_elem=False,
                elem_idx=const_idx,
                place_full_path=pp,
                emit_call_op=True,
            )

        if head == "Span" or head == "MutSpan" or head == "ImmSpan":
            var elem_ty = args[0] if len(args) > 0 else String("")
            var parent_o = (
                base_embedded_origin if base_embedded_origin.is_valid() else base_origin
            )
            var i_mut = (
                base_embedded_mut
                if base_embedded_origin.is_valid()
                else base_is_mut
            )
            if head == "MutSpan":
                i_mut = True
            elif head == "ImmSpan":
                i_mut = False
            var m = OriginMutability.MUT if i_mut else OriginMutability.IMM
            var iorig = (
                intern_interior_origin(table, parent_o, elem_sym, UInt32(0), Optional(m))
                if parent_o.is_valid()
                else OriginRef.INVALID
            )
            var pp = (
                String(t'{base_place_path}["element"]')
                if base_place_path.byte_length() > 0
                else String("")
            )
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=elem_ty,
                elem_origin=iorig,
                elem_is_mut=i_mut,
                is_owned_interior=True,
                interior_label=String("element"),
                is_tuple_elem=False,
                elem_idx=const_idx,
                place_full_path=pp,
                emit_call_op=True,
            )

        if head == "Dict":
            var elem_ty = args[1] if len(args) > 1 else String("")
            var m = OriginMutability.MUT if base_is_mut else OriginMutability.IMM
            var iorig = (
                intern_interior_origin(table, base_origin, elem_sym, UInt32(0), Optional(m))
                if base_origin.is_valid()
                else OriginRef.INVALID
            )
            var pp = (
                String(t'{base_place_path}["element"]')
                if base_place_path.byte_length() > 0
                else String("")
            )
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=elem_ty,
                elem_origin=iorig,
                elem_is_mut=base_is_mut,
                is_owned_interior=True,
                interior_label=String("element"),
                is_tuple_elem=False,
                elem_idx=-1,
                place_full_path=pp,
                emit_call_op=True,
            )

        if head == "String" or head == "StringSpan":
            var parent_o = (
                base_embedded_origin
                if (head == "StringSpan" and base_embedded_origin.is_valid())
                else base_origin
            )
            var iorig = (
                intern_interior_origin(
                    table,
                    parent_o,
                    elem_sym,
                    UInt32(0),
                    Optional(OriginMutability.IMM),
                )
                if parent_o.is_valid()
                else OriginRef.INVALID
            )
            var pp = (
                String(t'{base_place_path}["element"]')
                if base_place_path.byte_length() > 0
                else String("")
            )
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=String("String"),
                elem_origin=iorig,
                elem_is_mut=False,
                is_owned_interior=True,
                interior_label=String("element"),
                is_tuple_elem=False,
                elem_idx=const_idx,
                place_full_path=pp,
                emit_call_op=True,
            )

        if head == "Tuple" or is_variadic_pack:
            var elem_ty = String("")
            if head == "Tuple" and const_idx >= 0 and const_idx < len(args):
                elem_ty = args[const_idx]
            var m = OriginMutability.MUT if base_is_mut else OriginMutability.IMM
            if const_idx >= 0:
                var eorig = (
                    intern_element_origin(
                        table, base_origin, UInt32(const_idx), Optional(m)
                    )
                    if base_origin.is_valid()
                    else OriginRef.INVALID
                )
                var pp = (
                    String(t"{base_place_path}[{const_idx}]")
                    if base_place_path.byte_length() > 0
                    else String("")
                )
                return SubscriptOriginInfo(
                    resolved=True,
                    elem_type_name=elem_ty,
                    elem_origin=eorig,
                    elem_is_mut=base_is_mut,
                    is_owned_interior=False,
                    interior_label=String(""),
                    is_tuple_elem=True,
                    elem_idx=const_idx,
                    place_full_path=pp,
                    emit_call_op=True,
                )
            var iorig = (
                intern_interior_origin(table, base_origin, elem_sym, UInt32(0), Optional(m))
                if base_origin.is_valid()
                else OriginRef.INVALID
            )
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=elem_ty,
                elem_origin=iorig,
                elem_is_mut=base_is_mut,
                is_owned_interior=True,
                interior_label=String("element"),
                is_tuple_elem=False,
                elem_idx=-1,
                place_full_path=base_place_path,
                emit_call_op=True,
            )

    # 4. User struct declaring a `ref`-returning `__getitem__` (0 or 1+ subscript args).
    if user_has_ref_getitem:
        var ref_info = extract_return_ref_origin_expr(user_getitem_ret_type)
        if ref_info[0]:
            var raw_elem = _strip_ref_qualifier(user_getitem_ret_type)
            var elem_ty = substitute_self_type_params(
                raw_elem, base_type_name, user_struct_params
            )
            var int_info = parse_interior_origin_marker(ref_info[1])
            var lbl = int_info[1] if int_info[0] else String("element")
            var i_mut = base_is_mut or user_getitem_is_mut_self
            var m = OriginMutability.MUT if i_mut else OriginMutability.IMM
            var iorig = (
                intern_interior_origin(table, base_origin, elem_sym, UInt32(0), Optional(m))
                if base_origin.is_valid()
                else OriginRef.INVALID
            )
            var pp = (
                String(t'{base_place_path}["{lbl}"]')
                if base_place_path.byte_length() > 0
                else String("")
            )
            return SubscriptOriginInfo(
                resolved=True,
                elem_type_name=elem_ty,
                elem_origin=iorig,
                elem_is_mut=i_mut,
                is_owned_interior=True,
                interior_label=lbl,
                is_tuple_elem=False,
                elem_idx=const_idx,
                place_full_path=pp,
                emit_call_op=True,
            )

    return SubscriptOriginInfo()
