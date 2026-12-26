"""Origin subtyping, generic return-origin substitution, and AnyOrigin capture checks.

Cohesive helper module keeping `check_body.mojo` modular within `mo_v4.sema_expr`.

# upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2139-2180
# upstream: Mojo/lib/MojoParser/MojoUtils.cpp:166-173
# upstream: Mojo/lib/MojoParser/ParamInf.cpp:1806-1855
# upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1170-1207
"""

from std.collections import Dict, List, Set

from mo_v4.core_ir import ArgConvention
from mo_v4.sig import ArgSig, ParamSig, PassingKind


# upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2176-2179
comptime ANY_ORIGIN_CAPTURE_NOTE = "add '@__allow_legacy_any_origin_fields' to the closure's 'def' or to an enclosing function if the lifetime is managed explicitly"


# ===-----------------------------------------------------------------------===#
# Byte / token scanning helpers
# ===-----------------------------------------------------------------------===#


@always_inline
def _is_ident_byte(b: Byte) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


@always_inline
def _is_ws_byte(b: Byte) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


def _trim_str(s: String) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and _is_ws_byte(bs[lo]):
        lo += 1
    while hi > lo and _is_ws_byte(bs[hi - 1]):
        hi -= 1
    if lo == 0 and hi == len(bs):
        return s
    if hi <= lo:
        return String("")
    return String(StringSpan(unsafe_from_utf8=bs[lo:hi]))


def _norm_ws_compact(s: String) -> String:
    var bs = s.as_bytes()
    var out = String(capacity_bytes=len(bs))
    for i in range(len(bs)):
        if not _is_ws_byte(bs[i]):
            out += String(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
    return out^


def _strip_backticks_oc(s: String) -> String:
    var t = _trim_str(s)
    var bs = t.as_bytes()
    if len(bs) >= 2 and bs[0] == UInt8(ord("`")) and bs[len(bs) - 1] == UInt8(ord("`")):
        return String(StringSpan(unsafe_from_utf8=bs[1 : len(bs) - 1]))
    return t^


def _is_plain_ident(s: String) -> Bool:
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    var b0 = bs[0]
    if b0 >= UInt8(ord("0")) and b0 <= UInt8(ord("9")):
        return False
    for i in range(len(bs)):
        if not _is_ident_byte(bs[i]):
            return False
    return True


def _split_top_level_commas_str(s: String) -> List[String]:
    var out = List[String]()
    var bs = s.as_bytes()
    var n = len(bs)
    var depth = 0
    var in_quote = UInt8(0)
    var start = 0
    var i = 0
    while i < n:
        var b = bs[i]
        if in_quote != UInt8(0):
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == in_quote:
                in_quote = UInt8(0)
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_quote = b
            i += 1
            continue
        if (
            b == UInt8(ord("["))
            or b == UInt8(ord("("))
            or b == UInt8(ord("{"))
        ):
            depth += 1
        elif (
            (
                b == UInt8(ord("]"))
                or b == UInt8(ord(")"))
                or b == UInt8(ord("}"))
            )
            and depth > 0
        ):
            depth -= 1
        elif depth == 0 and b == UInt8(ord(",")):
            var seg = _trim_str(String(StringSpan(unsafe_from_utf8=bs[start:i])))
            if seg.byte_length() > 0:
                out.append(seg^)
            start = i + 1
        i += 1
    var tail = _trim_str(String(StringSpan(unsafe_from_utf8=bs[start:n])))
    if tail.byte_length() > 0:
        out.append(tail^)
    return out^


def _split_head_and_args(type_name: String) -> Tuple[String, List[String]]:
    """Split `Head[A, B]` into `('Head', ['A', 'B'])` preserving inner brackets."""
    var t = _trim_str(type_name)
    var bs = t.as_bytes()
    var n = len(bs)
    var lb = -1
    var depth = 0
    for i in range(n):
        var b = bs[i]
        if b == UInt8(ord("[")) and depth == 0:
            lb = i
            break
        if b == UInt8(ord("(")):
            depth += 1
        elif b == UInt8(ord(")")) and depth > 0:
            depth -= 1
    if lb < 0:
        return (t, List[String]())
    var bdepth = 0
    var rb = -1
    for i in range(lb, n):
        var b = bs[i]
        if b == UInt8(ord("[")):
            bdepth += 1
        elif b == UInt8(ord("]")):
            bdepth -= 1
            if bdepth == 0:
                rb = i
                break
    if rb != n - 1:
        return (t, List[String]())
    var head = _trim_str(String(StringSpan(unsafe_from_utf8=bs[0:lb])))
    var inner = String(StringSpan(unsafe_from_utf8=bs[lb + 1 : rb]))
    return (head^, _split_top_level_commas_str(inner))


# ===-----------------------------------------------------------------------===#
# AnyOrigin closure capture detection & diagnostics (Slice 2)
# ===-----------------------------------------------------------------------===#


def _is_any_origin_ident(tok: String) -> Bool:
    return (
        tok == "MutAnyOrigin"
        or tok == "ImmAnyOrigin"
        or tok == "MutUnsafeAnyOrigin"
        or tok == "ImmUnsafeAnyOrigin"
        or tok == "AnyOrigin"
    )


def type_contains_any_origin(type_name: String) -> Bool:
    """Return True if `type_name` contains an `AnyOrigin` alias or `AnyOrigin[...]`.

    Ignores tracked origins (`Origin[mut=...]`, `origin_of(...)`, `StaticOrigin`,
    `ExternalOrigin`, `UntrackedOrigin`) and string literals.

    # upstream: Mojo/lib/MojoParser/MojoUtils.cpp:166-173
    """
    var bs = type_name.as_bytes()
    var n = len(bs)
    var i = 0
    var in_quote = UInt8(0)
    while i < n:
        var b = bs[i]
        if in_quote != UInt8(0):
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == in_quote:
                in_quote = UInt8(0)
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_quote = b
            i += 1
            continue
        if _is_ident_byte(b):
            var s = i
            while i < n and _is_ident_byte(bs[i]):
                i += 1
            var tok = String(StringSpan(unsafe_from_utf8=bs[s:i]))
            if _is_any_origin_ident(tok):
                return True
            continue
        i += 1
    return False


def normalize_any_origin_display(type_name: String) -> String:
    """Normalize `AnyOrigin[mut=False/True]` to upstream `Imm/MutUnsafeAnyOrigin` spelling.

    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2166-2175
    """
    if "AnyOrigin[" not in type_name:
        return type_name
    var bs = type_name.as_bytes()
    var n = len(bs)
    var out = String(capacity_bytes=n)
    var i = 0
    while i < n:
        if _is_ident_byte(bs[i]):
            var s = i
            while i < n and _is_ident_byte(bs[i]):
                i += 1
            var tok = String(StringSpan(unsafe_from_utf8=bs[s:i]))
            if tok == "AnyOrigin" and i < n and bs[i] == UInt8(ord("[")):
                var depth = 0
                var rb = -1
                for j in range(i, n):
                    if bs[j] == UInt8(ord("[")):
                        depth += 1
                    elif bs[j] == UInt8(ord("]")):
                        depth -= 1
                        if depth == 0:
                            rb = j
                            break
                if rb > i:
                    var inner = _norm_ws_compact(
                        String(StringSpan(unsafe_from_utf8=bs[i + 1 : rb]))
                    )
                    if inner == "mut=False":
                        out += "ImmUnsafeAnyOrigin"
                        i = rb + 1
                        continue
                    if inner == "mut=True":
                        out += "MutUnsafeAnyOrigin"
                        i = rb + 1
                        continue
            out += tok
            continue
        out += String(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


def format_any_origin_capture_warning(
    cap_name: String, type_name: String
) -> String:
    """Format the upstream Mojo 1.3.0 warning for capturing an `AnyOrigin` value.

    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2170-2175
    """
    var disp = normalize_any_origin_display(type_name)
    return String(
        t"capture '{cap_name}' of type '{disp}' has AnyOrigin, which the closure does not track; the value it refers to can be destroyed before the closure runs"
    )


def parse_capture_list_explicit_names(cap_text: String) -> List[String]:
    """Parse explicit capture names from the interior of `{...}` on a closure/lambda.

    Handles `{p}`, `{var p}`, `{q^}`, `{mut q}`, `{n, p}`, `{read p}`, `{ref p}`
    while ignoring bare default-capture mode words (`{var}`, `{imm}`, `{mut}`).

    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:2139-2180
    """
    var out = List[String]()
    var segs = _split_top_level_commas_str(cap_text)
    for si in range(len(segs)):
        var item = _trim_str(segs[si])
        if item.byte_length() == 0:
            continue
        # Strip optional alias `lhs = rhs` (inspect the captured outer identifier `rhs`).
        var eq_pos = -1
        var ibs = item.as_bytes()
        var edepth = 0
        for ei in range(len(ibs)):
            var eb = ibs[ei]
            if (
                eb == UInt8(ord("["))
                or eb == UInt8(ord("("))
                or eb == UInt8(ord("{"))
            ):
                edepth += 1
            elif (
                (
                    eb == UInt8(ord("]"))
                    or eb == UInt8(ord(")"))
                    or eb == UInt8(ord("}"))
                )
                and edepth > 0
            ):
                edepth -= 1
            elif edepth == 0 and eb == UInt8(ord("=")):
                eq_pos = ei
                break
        if eq_pos >= 0:
            item = _trim_str(
                String(StringSpan(unsafe_from_utf8=ibs[eq_pos + 1 : len(ibs)]))
            )
            ibs = item.as_bytes()
        # Split off optional leading convention keyword.
        var sp = -1
        for ki in range(len(ibs)):
            if _is_ws_byte(ibs[ki]):
                sp = ki
                break
        if sp >= 0:
            var head = String(StringSpan(unsafe_from_utf8=ibs[0:sp]))
            if (
                head == "var"
                or head == "mut"
                or head == "imm"
                or head == "read"
                or head == "ref"
                or head == "owned"
                or head == "take"
                or head == "out"
            ):
                item = _trim_str(
                    String(StringSpan(unsafe_from_utf8=ibs[sp : len(ibs)]))
                )
        else:
            if (
                item == "var"
                or item == "mut"
                or item == "imm"
                or item == "read"
                or item == "ref"
                or item == "owned"
                or item == "take"
                or item == "out"
            ):
                continue
        # Strip trailing move sigil `^`.
        ibs = item.as_bytes()
        if len(ibs) > 0 and ibs[len(ibs) - 1] == UInt8(ord("^")):
            item = _trim_str(
                String(StringSpan(unsafe_from_utf8=ibs[0 : len(ibs) - 1]))
            )
        item = _strip_backticks_oc(item)
        if _is_plain_ident(item):
            out.append(item^)
    return out^


# ===-----------------------------------------------------------------------===#
# Same-head origin argument subtyping (Slice 3)
# ===-----------------------------------------------------------------------===#


def _is_untracked_origin_name(name: String) -> Bool:
    return name == "ImmUntrackedOrigin" or name == "MutUntrackedOrigin"


def _is_opaque_origin_expr(expr: String) -> Bool:
    return (
        "_mlir_origin" in expr
        or "AnyOrigin" in expr
        or "StaticConstantOrigin" in expr
        or "StaticOrigin" in expr
        or "ExternalOrigin" in expr
        or "Origin.external" in expr
        or "rebind" in expr
        or "mut=" in expr
        or "if " in expr
        or " else " in expr
        or "." in expr
        or "[" in expr
    )


def _expand_origin_atoms(
    expr: String,
    ref_origin_aliases: Dict[String, String],
    known_origin_params: Set[String],
    known_runtime_vars: Set[String],
    mut visited_aliases: Set[String],
    mut out_atoms: List[String],
) -> Bool:
    """Expand an origin expression into canonical tracked atoms.

    Uses `visited_aliases` to detect alias cycles soundly without imposing an
    arbitrary recursion-depth cap. Returns False (indeterminate) if a cycle is
    encountered or any constituent cannot be soundly proven tracked.
    """
    var t = _trim_str(expr)
    if t.byte_length() == 0:
        return False
    if _is_opaque_origin_expr(t):
        return False
    if t.startswith("origin_of(") and t.endswith(")"):
        var bs = t.as_bytes()
        var inner = String(StringSpan(unsafe_from_utf8=bs[10 : len(bs) - 1]))
        var parts = _split_top_level_commas_str(inner)
        if len(parts) == 0:
            return False
        for pi in range(len(parts)):
            var part = _trim_str(parts[pi])
            if not _is_plain_ident(part):
                return False
            if case .some(mapped) = ref_origin_aliases.find(part):
                if part in visited_aliases:
                    return False
                visited_aliases.add(part)
                var ok = _expand_origin_atoms(
                    mapped,
                    ref_origin_aliases,
                    known_origin_params,
                    known_runtime_vars,
                    visited_aliases,
                    out_atoms,
                )
                visited_aliases.discard(part)
                if not ok:
                    return False
                continue
            if part in known_origin_params:
                out_atoms.append(part)
                continue
            if part in known_runtime_vars:
                out_atoms.append(String(t"origin_of({part})"))
                continue
            return False
        return True
    if not _is_plain_ident(t):
        return False
    if t in known_origin_params:
        out_atoms.append(t)
        return True
    return False


def _atom_in_list(atom: String, atoms: List[String]) -> Bool:
    for i in range(len(atoms)):
        if atoms[i] == atom:
            return True
    return False


def check_origin_arg_subtype(
    src_orig: String,
    dst_orig: String,
    ref_origin_aliases: Dict[String, String],
    known_origin_params: Set[String],
    known_runtime_vars: Set[String],
) -> Int:
    """Compare two origin expressions at the same type-head argument slot.

    Returns:
      `1`  = compatible (equal or valid widening, e.g. `a <: origin_of(a, b)`)
      `-1` = definitely incompatible (narrowing or tracked -> untracked)
      `0`  = indeterminate / unknown (conservative: avoids false positives)

    # upstream: Mojo/lib/MojoParser/ParamInf.cpp:1806-1855.
    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1170-1207.
    """
    var s = _trim_str(src_orig)
    var d = _trim_str(dst_orig)
    if s.byte_length() == 0 or d.byte_length() == 0:
        return 0
    var sc = _norm_ws_compact(s)
    var dc = _norm_ws_compact(d)
    if sc == dc:
        return 1
    var s_def_imm = (
        sc == "ImmOrigin"
        or sc == "ImmStaticOrigin"
        or sc == "ImmAnyOrigin"
        or sc == "ImmExternalOrigin"
        or sc == "ImmUnsafeOrigin"
        or sc == "ImmutOrigin"
        or sc == "ImmutAnyOrigin"
        or sc == "ImmutExternalOrigin"
        or sc == "ImmutUnsafeOrigin"
        or sc == "StaticConstantOrigin"
        or sc == "StaticOrigin"
        or sc == "Origin[False]"
        or sc == "Origin[mut=False]"
    )
    var d_def_mut = (
        dc == "MutOrigin"
        or dc == "MutStaticOrigin"
        or dc == "MutAnyOrigin"
        or dc == "MutExternalOrigin"
        or dc == "MutUnsafeOrigin"
        or dc == "Origin[True]"
        or dc == "Origin[mut=True]"
    )
    if s_def_imm and d_def_mut:
        return -1
    var s_def_imm_static = (
        sc == "ImmStaticOrigin"
        or sc == "StaticConstantOrigin"
        or sc == "StaticOrigin"
    )
    var d_def_imm_any = (
        dc == "ImmAnyOrigin"
        or dc == "ImmUnsafeAnyOrigin"
        or dc == "ImmutAnyOrigin"
    )
    if (
        s_def_imm_static
        and d_def_imm_any
        and not (sc in known_origin_params)
        and not (dc in known_origin_params)
    ):
        return 1
    if _is_opaque_origin_expr(s) or _is_opaque_origin_expr(d):
        return 0
    var s_atoms = List[String]()
    var s_visited = Set[String]()
    var s_ok = _expand_origin_atoms(
        s, ref_origin_aliases, known_origin_params, known_runtime_vars, s_visited, s_atoms
    )
    if not s_ok or len(s_atoms) == 0:
        return 0
    # Tracked origin (e.g. `origin_of(x)` or named `o: ImmOrigin`) cannot convert to untracked.
    if _is_untracked_origin_name(d):
        return -1
    var d_atoms = List[String]()
    var d_visited = Set[String]()
    var d_ok = _expand_origin_atoms(
        d, ref_origin_aliases, known_origin_params, known_runtime_vars, d_visited, d_atoms
    )
    if not d_ok or len(d_atoms) == 0:
        return 0
    # Subset check: `src` is a subtype of `dst` iff every origin atom in `src` is in `dst`.
    for si in range(len(s_atoms)):
        if not _atom_in_list(s_atoms[si], d_atoms):
            return -1
    return 1


def check_same_head_origin_conversion(
    src_type: String,
    dst_type: String,
    ref_origin_aliases: Dict[String, String],
    known_origin_params: Set[String],
    known_runtime_vars: Set[String],
) -> Int:
    """Check origin-argument compatibility for two instantiations of the same type head.

    Handles both `View[origin_of(x)]` -> `View[ImmUntrackedOrigin]` and
    `T.IteratorType[origin_of(a)]` -> `T.IteratorType[b]`.

    Returns `1` (compatible), `-1` (definitely incompatible), or `0` (indeterminate).

    # upstream: Mojo/lib/MojoParser/ParamInf.cpp:1806-1855
    """
    var s_parts = _split_head_and_args(src_type)
    var d_parts = _split_head_and_args(dst_type)
    if (
        len(s_parts[1]) == 0
        or len(s_parts[1]) != len(d_parts[1])
        or _norm_ws_compact(s_parts[0]) != _norm_ws_compact(d_parts[0])
    ):
        return 0
    var saw_origin_diff = False
    var saw_unknown_diff = False
    for i in range(len(s_parts[1])):
        var sa = _trim_str(s_parts[1][i])
        var da = _trim_str(d_parts[1][i])
        if _norm_ws_compact(sa) == _norm_ws_compact(da):
            continue
        var cmp = check_origin_arg_subtype(
            sa, da, ref_origin_aliases, known_origin_params, known_runtime_vars
        )
        if cmp == -1:
            return -1
        if cmp == 1:
            saw_origin_diff = True
        else:
            saw_unknown_diff = True
    if saw_unknown_diff:
        return 0
    if saw_origin_diff:
        return 1
    return 0


def canonicalize_type_origin_display(
    type_name: String,
    ref_origin_aliases: Dict[String, String],
    known_origin_params: Set[String],
) -> String:
    """Rewrite `origin_of(param)` -> `origin_of(named)` when `param` is `ref[named]`."""
    var parts = _split_head_and_args(type_name)
    if len(parts[1]) == 0:
        return type_name
    var changed = False
    var new_args = List[String]()
    for i in range(len(parts[1])):
        var a = _trim_str(parts[1][i])
        if a.startswith("origin_of(") and a.endswith(")"):
            var bs = a.as_bytes()
            var inner = _trim_str(
                String(StringSpan(unsafe_from_utf8=bs[10 : len(bs) - 1]))
            )
            if _is_plain_ident(inner):
                if case .some(mapped) = ref_origin_aliases.find(inner):
                    if mapped in known_origin_params:
                        new_args.append(String(t"origin_of({mapped})"))
                        changed = True
                        continue
        new_args.append(a^)
    if not changed:
        return type_name
    var out = parts[0] + "["
    for i in range(len(new_args)):
        if i > 0:
            out += ", "
        out += new_args[i]
    out += "]"
    return out^


# ===-----------------------------------------------------------------------===#
# Generic identity & associated-alias return substitution (Slice 3)
# ===-----------------------------------------------------------------------===#


def _expr_mentions_ident_in_set(expr: String, forbidden: Set[String]) -> Bool:
    """Return True if any non-attribute identifier token in `expr` is in `forbidden`.

    Skips string/char literals (with backslash escapes), numeric literal tails
    (e.g., `1e5`, `0xdead`), and qualified attribute segments following `.`
    (e.g., `.Assoc` in `T.Assoc`). Treats backtick-quoted names as identifiers.
    """
    var bs = expr.as_bytes()
    var n = len(bs)
    var i = 0
    var in_quote = UInt8(0)
    var prev_non_ws = UInt8(0)
    while i < n:
        var b = bs[i]
        if in_quote != UInt8(0):
            if b == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if b == in_quote:
                in_quote = UInt8(0)
                prev_non_ws = b
            i += 1
            continue
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            in_quote = b
            i += 1
            continue
        if _is_ws_byte(b):
            i += 1
            continue
        if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
            var j = i + 1
            while j < n and _is_ident_byte(bs[j]):
                j += 1
            prev_non_ws = bs[j - 1]
            i = j
            continue
        if b == UInt8(ord("`")):
            var start = i + 1
            var j = start
            while j < n and bs[j] != UInt8(ord("`")):
                j += 1
            if j < n:
                var is_attr = prev_non_ws == UInt8(ord("."))
                if not is_attr and j > start:
                    var tok = String(StringSpan(unsafe_from_utf8=bs[start:j]))
                    if tok in forbidden:
                        return True
                prev_non_ws = UInt8(ord("a"))
                i = j + 1
                continue
            prev_non_ws = b
            i += 1
            continue
        var is_ident_start = (
            (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
            or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
            or b == UInt8(ord("_"))
        )
        if is_ident_start:
            var start = i
            var j = i + 1
            while j < n and _is_ident_byte(bs[j]):
                j += 1
            var is_attr = prev_non_ws == UInt8(ord("."))
            if not is_attr:
                var tok = String(StringSpan(unsafe_from_utf8=bs[start:j]))
                if tok in forbidden:
                    return True
            prev_non_ws = bs[j - 1]
            i = j
            continue
        prev_non_ws = b
        i += 1
    return False


def substitute_generic_call_return(
    ret_name: String,
    params: List[ParamSig],
    sig_args: List[ArgSig],
    arg_type_names: List[String],
    arg_is_indet: List[Bool],
    is_bound_method: Bool,
    recv_type_name: String,
    recv_place_name: String,
    recv_ref_origin: String,
    arg_names: List[String] = List[String](),
    has_star_arg: Bool = False,
) -> Tuple[Bool, String]:
    """Substitute direct type-param pass-through and `Self.<Alias>[...]` return types.

    Handles:
    1. `def f[T: ...](x: T) -> T`: binds `T` to the concrete non-indeterminate argument type
       (matching keyword arguments by name, rejecting starred/variadic/non-`self` `out`
       signatures, and preserving origin arguments such as `View[origin_of(x)]`).
    2. `def m(ref self) -> Self.Assoc[origin_of(self)]` or
       `def m[o: ImmOrigin](ref[o] self) -> Self.Assoc[o]` called on `recv: T`:
       rewrites `Self.` -> `<recv_type>.` and `origin_of(self)` / `o` -> `origin_of(<recv>)`
       (or `<recv_ref_origin>`), verifying `sig_args[0]` carries `ref[o]` and never
       leaking unsubstituted callee parameters.

    # upstream: Mojo/lib/MojoParser/ParamInf.cpp:1806-1855
    """
    var r = _trim_str(ret_name)
    if r.byte_length() == 0:
        return (False, String(""))

    # Case 1: Direct pass-through of a declared type parameter `T`.
    if _is_plain_ident(r):
        var is_declared_param = False
        for pi in range(len(params)):
            if params[pi].name == r:
                is_declared_param = True
                break
        if is_declared_param:
            if has_star_arg:
                return (False, String(""))
            var bindable_sig_idxs = List[Int]()
            for si in range(len(sig_args)):
                if (
                    si == 0
                    and is_bound_method
                    and (sig_args[si].name == "self" or sig_args[si].is_self)
                ):
                    continue
                if (
                    sig_args[si].is_synthetic
                    or sig_args[si].passing_kind == PassingKind.IMPLICIT
                ):
                    continue
                if (
                    sig_args[si].convention == ArgConvention.OUT
                    and sig_args[si].name != "self"
                ):
                    return (False, String(""))
                if sig_args[si].is_variadic:
                    return (False, String(""))
                bindable_sig_idxs.append(si)
            var matched_ty = String("")
            var conflict = False
            var bound_sig = Set[Int]()
            var pos_cursor = 0
            var seen_kw = False
            for ai in range(len(arg_type_names)):
                var kw = (
                    _strip_backticks_oc(_trim_str(arg_names[ai]))
                    if ai < len(arg_names)
                    else String("")
                )
                var si = -1
                if kw.byte_length() > 0:
                    seen_kw = True
                    var match_count = 0
                    for bi in range(len(bindable_sig_idxs)):
                        var cand_si = bindable_sig_idxs[bi]
                        if (
                            sig_args[cand_si].passing_kind
                            != PassingKind.POS_ONLY
                            and _strip_backticks_oc(
                                _trim_str(sig_args[cand_si].name)
                            )
                            == kw
                        ):
                            si = cand_si
                            match_count += 1
                    if match_count != 1 or si in bound_sig:
                        return (False, String(""))
                else:
                    if seen_kw:
                        return (False, String(""))
                    if pos_cursor >= len(bindable_sig_idxs):
                        return (False, String(""))
                    var cand_si = bindable_sig_idxs[pos_cursor]
                    if (
                        cand_si in bound_sig
                        or sig_args[cand_si].passing_kind == PassingKind.KW_ONLY
                    ):
                        return (False, String(""))
                    si = cand_si
                    pos_cursor += 1
                bound_sig.add(si)
                if _trim_str(sig_args[si].type_name) != r:
                    continue
                if ai < len(arg_is_indet) and arg_is_indet[ai]:
                    return (False, String(""))
                var aty = _trim_str(arg_type_names[ai])
                if aty.byte_length() == 0 or aty == "<error>":
                    return (False, String(""))
                if matched_ty.byte_length() == 0:
                    matched_ty = aty
                elif _norm_ws_compact(matched_ty) != _norm_ws_compact(aty):
                    conflict = True
                    break
            if matched_ty.byte_length() > 0 and not conflict:
                return (True, matched_ty^)

    # Case 2: Trait-bounded / receiver method returning `Self.<AssocAlias>[...]`.
    if (
        is_bound_method
        and r.startswith("Self.")
        and recv_type_name.byte_length() > 0
        and _is_plain_ident(recv_type_name)
    ):
        var parts = _split_head_and_args(r)
        if len(parts[1]) == 0:
            return (False, String(""))
        var head_rest = String(StringSpan(unsafe_from_utf8=parts[0].as_bytes()[5 : parts[0].byte_length()]))
        var new_head = String(t"{recv_type_name}.{head_rest}")
        # Determine whether `self` actually carries a parametric origin `[o]` in `sig_args[0]`.
        var self_orig_param = String("")
        if (
            len(sig_args) > 0
            and (sig_args[0].name == "self" or sig_args[0].is_self)
            and sig_args[0].convention == ArgConvention.REF
        ):
            var rp = _trim_str(sig_args[0].ref_prefix)
            if rp.startswith("[") and rp.endswith("]"):
                var rp_bs = rp.as_bytes()
                var inner = _strip_backticks_oc(
                    _trim_str(
                        String(StringSpan(unsafe_from_utf8=rp_bs[1 : len(rp_bs) - 1]))
                    )
                )
                if _is_plain_ident(inner):
                    for pi in range(len(params)):
                        if (
                            params[pi].is_origin
                            and _strip_backticks_oc(_trim_str(params[pi].name))
                            == inner
                        ):
                            self_orig_param = inner
                            break
        var target_orig = (
            recv_ref_origin
            if recv_ref_origin.byte_length() > 0
            else (
                String(t"origin_of({recv_place_name})")
                if recv_place_name.byte_length() > 0
                else String("")
            )
        )
        if target_orig.byte_length() == 0:
            return (False, String(""))
        var forbidden = Set[String]()
        forbidden.add(String("self"))
        forbidden.add(String("Self"))
        for pi in range(len(params)):
            var pn = _strip_backticks_oc(_trim_str(params[pi].name))
            if pn.byte_length() > 0:
                forbidden.add(pn^)
        for si in range(len(sig_args)):
            var an = _strip_backticks_oc(_trim_str(sig_args[si].name))
            if an.byte_length() > 0:
                forbidden.add(an^)
        var out_args = List[String]()
        for i in range(len(parts[1])):
            var a = _trim_str(parts[1][i])
            var a_norm = _norm_ws_compact(a)
            if a_norm == "origin_of(self)":
                out_args.append(
                    String(t"origin_of({recv_place_name})")
                    if recv_place_name.byte_length() > 0
                    else target_orig
                )
            elif (
                self_orig_param.byte_length() > 0
                and _strip_backticks_oc(a) == self_orig_param
            ):
                out_args.append(target_orig)
            elif _expr_mentions_ident_in_set(a, forbidden):
                return (False, String(""))
            else:
                out_args.append(a^)
        var out = new_head + "["
        for i in range(len(out_args)):
            if i > 0:
                out += ", "
            out += out_args[i]
        out += "]"
        return (True, out^)

    return (False, String(""))
