"""Exact `DeclSignaturePrinter` matching `mojo 1.3.0`.

Preserves alias names (`Int`, NOT `SIMD[DType.int, 1]`; `StringLiteral["hi"]`,
NOT `StringLiteral`), handles `Scalar[dtype]`, `Self`, and `def[...](...) raises -> ...`,
elides compiler-synthetic closure/origin parameters (`*.T`, `##__mojo_closure_*##`,
trailing ABI `ref Error`/`ref None`), prints passing-kind transitions (`//`, `/`, `*`, `?`),
conventions (`read`/`mut`/`var`/`out`/`deinit`/`ref`), variadics (`*args`, `**kwargs`),
defaults (unquoted `None`, quoted string defaults), `raises`, `where`, and `-> None`.

# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp
# upstream: Mojo/lib/KGENDialect/KGENPogUtils.cpp:PassingKindPrinter
"""

from std.collections import List

from mo_v4.base import INVALID_RAW_ID, StringInterner, SymId, TypeId
from mo_v4.core_ir import (
    ArgConvention,
    CoreDeclKind,
    CoreTypeKind,
    CoreTypeStore,
    ParamExprId,
    ParamExprStore,
    ParamOpKind,
    TYPE_FLAG_ASYNC,
    TYPE_FLAG_MUT,
    TYPE_FLAG_RAISES,
    TYPE_FLAG_UNSIGNED,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.sig.model import (
    ABI_C,
    ArgSig,
    CLOSURE_CONV_DEINIT,
    CLOSURE_CONV_IMM,
    CLOSURE_CONV_MUT,
    CLOSURE_CONV_NONE,
    DeclSignature,
    FnTypeSig,
    ParamSig,
    PassingKind,
    StructLayout,
    VariadicKind,
    WhereClauseSig,
)


# ===-----------------------------------------------------------------------===#
# Byte/string helpers (allocation-light, zero abort)
# ===-----------------------------------------------------------------------===#


def _bytes_eq(a: Span[UInt8, _], b: Span[UInt8, _]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _starts_with(s: StringSpan[_], prefix: StaticString) -> Bool:
    var sb = s.as_bytes()
    var pb = prefix.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _ends_with(s: StringSpan[_], suffix: StaticString) -> Bool:
    var sb = s.as_bytes()
    var xb = suffix.as_bytes()
    if len(sb) < len(xb):
        return False
    var off = len(sb) - len(xb)
    for i in range(len(xb)):
        if sb[off + i] != xb[i]:
            return False
    return True


def _contains_substr(s: StringSpan[_], needle: StaticString) -> Bool:
    var sb = s.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(sb) < len(nb):
        return False
    var limit = len(sb) - len(nb) + 1
    for i in range(limit):
        var ok = True
        for j in range(len(nb)):
            if sb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _contains_byte(s: StringSpan[_], ch: UInt8) -> Bool:
    var sb = s.as_bytes()
    for i in range(len(sb)):
        if sb[i] == ch:
            return True
    return False


def _trim_ws(s: StringSpan[_]) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (
        b[lo] == UInt8(ord(" "))
        or b[lo] == UInt8(ord("\t"))
        or b[lo] == UInt8(ord("\r"))
        or b[lo] == UInt8(ord("\n"))
    ):
        lo += 1
    while hi > lo and (
        b[hi - 1] == UInt8(ord(" "))
        or b[hi - 1] == UInt8(ord("\t"))
        or b[hi - 1] == UInt8(ord("\r"))
        or b[hi - 1] == UInt8(ord("\n"))
    ):
        hi -= 1
    var out = String("")
    if lo < hi:
        out.write(StringSpan(unsafe_from_utf8=b[lo:hi]))
    return out^


def _slice_str(s: String, lo: Int, hi: Int) -> String:
    var b = s.as_bytes()
    var start = max(0, lo)
    var end = min(len(b), hi)
    if end <= start:
        return String("")
    var out = String("")
    out.write(StringSpan(unsafe_from_utf8=b[start:end]))
    return out^


def _is_ident_start(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
    )


def _is_ident_char(b: UInt8) -> Bool:
    return _is_ident_start(b) or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:isMojoIdentifier
def _is_mojo_identifier(s: StringSpan[_]) -> Bool:
    var b = s.as_bytes()
    if len(b) == 0 or not _is_ident_start(b[0]):
        return False
    for i in range(1, len(b)):
        if not _is_ident_char(b[i]):
            return False
    return True


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:isMemberAccessOn
def _is_member_access_on(param_str: String, arg_name: String) -> Bool:
    var trimmed = _trim_ws(param_str)
    var tb = trimmed.as_bytes()
    var ab = arg_name.as_bytes()
    if len(ab) == 0 or len(tb) <= len(ab) + 1:
        return False
    for i in range(len(ab)):
        if tb[i] != ab[i]:
            return False
    if tb[len(ab)] != UInt8(ord(".")):
        return False
    var start = len(ab) + 1
    var n = len(tb)
    while start <= n:
        var dot = start
        while dot < n and tb[dot] != UInt8(ord(".")):
            dot += 1
        var seg = StringSpan(unsafe_from_utf8=tb[start:dot])
        if not _is_mojo_identifier(seg):
            return False
        if dot == n:
            return True
        start = dot + 1
    return False


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:stripImplicitArgParams
def strip_implicit_arg_params(type_str: String, arg_name: String) -> String:
    """Strip compiler-inferred `arg.member` auto-params from generic brackets."""
    if arg_name.byte_length() == 0:
        return type_str
    var b = type_str.as_bytes()
    var n = len(b)
    var result = String("")
    var i = 0
    while i < n:
        if b[i] != UInt8(ord("[")):
            result.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            i += 1
            continue
        var depth = 1
        var j = i + 1
        var commas = List[Int]()
        while j < n and depth > 0:
            var c = b[j]
            if c == UInt8(ord("[")):
                depth += 1
            elif c == UInt8(ord("]")):
                depth -= 1
                if depth == 0:
                    break
            elif c == UInt8(ord(",")) and depth == 1:
                commas.append(j)
            j += 1
        if depth != 0:
            # Release-build fallback: emit remainder verbatim.
            result.write(StringSpan(unsafe_from_utf8=b[i:n]))
            return result^
        var kept = List[String]()
        var prev = i + 1
        for ci in range(len(commas)):
            var part = _slice_str(type_str, prev, commas[ci])
            if not _is_member_access_on(part, arg_name):
                kept.append(
                    strip_implicit_arg_params(_trim_ws(part), arg_name)
                )
            prev = commas[ci] + 1
        var last = _slice_str(type_str, prev, j)
        if not _is_member_access_on(last, arg_name):
            kept.append(strip_implicit_arg_params(_trim_ws(last), arg_name))
        if len(kept) > 0:
            result.write("[")
            for ki in range(len(kept)):
                if ki > 0:
                    result.write(", ")
                result.write(kept[ki])
            result.write("]")
        i = j + 1
    return result^


# ===-----------------------------------------------------------------------===#
# Hidden/synthetic parameter & trailing ABI argument elision
# ===-----------------------------------------------------------------------===#


def is_string_like_type_name(type_name: StringSpan[_]) -> Bool:
    return (
        _starts_with(type_name, "String")
        or _starts_with(type_name, "StaticString")
        or _starts_with(type_name, "StringSpan")
        or _starts_with(type_name, "StringSlice")
        or _starts_with(type_name, "StringLiteral")
    )


def _strip_strict_ref_prefix(type_name: String) -> Tuple[Bool, String]:
    """Return `(was_ref, inner_type)` stripping only `ref ` or `ref[...] `."""
    var trimmed = _trim_ws(type_name)
    if _starts_with(trimmed, "ref["):
        var b = trimmed.as_bytes()
        var depth = 0
        for i in range(3, len(b)):
            if b[i] == UInt8(ord("[")):
                depth += 1
            elif b[i] == UInt8(ord("]")):
                depth -= 1
                if depth == 0:
                    var rest = _trim_ws(_slice_str(trimmed, i + 1, len(b)))
                    return (True, rest^)
    if _starts_with(trimmed, "ref "):
        return (True, _trim_ws(_slice_str(trimmed, 4, trimmed.byte_length())))
    return (False, trimmed^)


def _strip_ref_prefix(type_name: String) -> Tuple[Bool, String]:
    """Return `(was_ref, inner_type)` stripping leading `ref `, `ref[...] `, or `mut `."""
    var strict = _strip_strict_ref_prefix(type_name)
    if strict[0]:
        return strict^
    var trimmed = _trim_ws(type_name)
    if _starts_with(trimmed, "mut ") and not _starts_with(trimmed, "mut_"):
        return (True, _trim_ws(_slice_str(trimmed, 4, trimmed.byte_length())))
    return (False, trimmed^)


def _is_abi_error_arg(arg: ArgSig) -> Bool:
    if arg.name == "__error__":
        return True
    var pair = _strip_strict_ref_prefix(arg.type_name)
    var is_ref = (
        pair[0]
        or arg.convention == ArgConvention.REF
        or arg.convention == ArgConvention.MUT_REF
    )
    var inner = pair[1]
    if is_ref and inner == "Error" and (
        arg.name.byte_length() == 0
        or arg.name == "__error__"
        or _starts_with(arg.name, "##")
    ):
        return True
    return False


def _is_abi_result_arg(arg: ArgSig) -> Tuple[Bool, String]:
    var pair = _strip_strict_ref_prefix(arg.type_name)
    var is_ref = (
        pair[0]
        or arg.convention == ArgConvention.REF
        or arg.convention == ArgConvention.MUT_REF
        or arg.convention == ArgConvention.OUT
    )
    var inner = pair[1]
    if arg.name == "__result__":
        return (True, inner^)
    if is_ref and (
        arg.name.byte_length() == 0
        or _starts_with(arg.name, "##")
        or inner == "None"
    ):
        if inner.byte_length() == 0:
            return (True, String("None"))
        return (True, inner^)
    return (False, String(""))


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:populateRenderedParameters
def is_synthetic_param_sig(p: ParamSig) -> Bool:
    """Return True for hidden compiler-synthesized closure/origin/ABI params."""
    if p.is_synthetic:
        return True
    if _contains_byte(p.name, UInt8(ord("."))):
        return True
    if _starts_with(p.name, "##"):
        return True
    if p.name == "__error__" or p.name == "__result__":
        return True
    if _ends_with(p.name, "._mlir_origin"):
        return True
    if _contains_substr(p.type_name, "##__mojo_closure_"):
        return True
    if p.is_origin and (p.name.byte_length() == 0 or _starts_with(p.name, "##")):
        return True
    return False


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:getRenderedArguments
def _filter_and_unwrap_args(
    args: List[ArgSig],
    raises: Bool,
    return_type: String,
    is_init: Bool,
) -> Tuple[List[ArgSig], String, Bool]:
    """Elide synthetic/`__error__`/`__result__`/trailing ABI `(ref Error, ref R)` args.

    Returns `(rendered_args, effective_return_type, has_hoisted_out_self)`.
    """
    var kept = List[ArgSig]()
    var eff_ret = return_type
    for i in range(len(args)):
        var a = args[i].copy()
        if a.is_synthetic:
            continue
        if a.name == "__error__" or _starts_with(a.name, "##"):
            continue
        if a.name == "__result__":
            continue
        # Elide non-self `ByRefResult` (`out result`/`out dest`/`out res`) slots;
        # keep hoisted `__init__` `out self` (SignatureModel.cpp:735-738).
        if (
            a.passing_kind == PassingKind.IMPLICIT
            and a.convention == ArgConvention.OUT
            and not (a.is_self or a.name == "self")
        ):
            if (
                eff_ret.byte_length() == 0 or eff_ret == "None"
            ) and a.type_name.byte_length() > 0:
                eff_ret = a.type_name.copy()
            continue
        kept.append(a^)

    # Strip MLIR trailing raises ABI pair `(ref Error, ref R) -> Bool`.
    if raises and len(kept) >= 2:
        var n = len(kept)
        var err_arg = kept[n - 2].copy()
        var res_arg = kept[n - 1].copy()
        var err_pair = _strip_strict_ref_prefix(err_arg.type_name)
        var res_info = _is_abi_result_arg(res_arg)
        var err_is_ref_error = (
            (
                err_pair[0]
                or err_arg.convention == ArgConvention.REF
                or err_arg.convention == ArgConvention.MUT_REF
            )
            and err_pair[1] == "Error"
            and (
                err_arg.name.byte_length() == 0
                or err_arg.name == "__error__"
                or _starts_with(err_arg.name, "##")
                or err_pair[0]
            )
        )
        if err_is_ref_error and res_info[0]:
            _ = kept.pop()
            _ = kept.pop()
            if (
                eff_ret.byte_length() == 0
                or eff_ret == "Bool"
                or eff_ret == "None"
            ):
                eff_ret = res_info[1]
    elif len(kept) >= 1 and _is_abi_error_arg(kept[len(kept) - 1]):
        _ = kept.pop()

    # Hoist trailing `out self` initializer result to index 0 (SignatureModel.cpp:735-738).
    var has_out_self = False
    if len(kept) > 0:
        var last = kept[len(kept) - 1].copy()
        if last.convention == ArgConvention.OUT and (
            last.is_self or last.name == "self"
        ):
            has_out_self = True
            if is_init and len(kept) > 1:
                _ = kept.pop()
                var rotated = List[ArgSig](capacity=len(kept) + 1)
                rotated.append(last^)
                for i in range(len(kept)):
                    rotated.append(kept[i].copy())
                kept = rotated^
    if not has_out_self and len(kept) > 0:
        var first = kept[0].copy()
        if first.convention == ArgConvention.OUT and (
            first.is_self or first.name == "self"
        ):
            has_out_self = True

    return (kept^, eff_ret^, has_out_self)


# ===-----------------------------------------------------------------------===#
# Default value normalization
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:getDefaultValueString
def normalize_default_value(default_expr: String, type_name: String) -> String:
    """Normalize defaults: unquote `\"None\"` on non-string types, keep string defaults quoted."""
    if default_expr.byte_length() == 0:
        return String("")
    var trimmed = _trim_ws(default_expr)
    if trimmed == '"None"' and not is_string_like_type_name(type_name):
        return String("None")
    if trimmed == "'None'" and not is_string_like_type_name(type_name):
        return String("None")
    return trimmed^


# ===-----------------------------------------------------------------------===#
# PassingKindPrinter (1:1 port of KGENPogUtils.cpp:548-629)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/KGENDialect/KGENPogUtils.cpp:PassingKindPrinter
struct _PassingKindPrinter:
    var num_items: Int
    var prev: PassingKind
    var suppress_slash_after_self: Bool

    def __init__(out self, num_items: Int, suppress_slash_after_self: Bool):
        self.num_items = num_items
        self.prev = PassingKind.INFERRED
        self.suppress_slash_after_self = suppress_slash_after_self

    def emit_before(mut self, mut out: String, idx: Int, cur: PassingKind):
        if self.num_items == 0 or self.prev == cur:
            return
        if self.prev == PassingKind.INFERRED:
            if idx != 0:
                out.write("//, ")
            if cur == PassingKind.KW_ONLY:
                out.write("*, ")
            elif cur == PassingKind.IMPLICIT:
                out.write("?, ")
        elif self.prev == PassingKind.POS_ONLY:
            if not self.suppress_slash_after_self or idx != 1:
                out.write("/, ")
            if cur == PassingKind.KW_ONLY:
                out.write("*, ")
            elif cur == PassingKind.IMPLICIT:
                out.write("?, ")
        elif self.prev == PassingKind.POS_OR_KW:
            if cur == PassingKind.KW_ONLY:
                out.write("*, ")
            elif cur == PassingKind.IMPLICIT:
                out.write("?, ")
        elif self.prev == PassingKind.KW_ONLY:
            if cur == PassingKind.IMPLICIT:
                out.write("?, ")
        self.prev = cur

    def emit_trailing(self, mut out: String, idx: Int):
        if self.suppress_slash_after_self and idx == 0:
            return
        if idx == self.num_items - 1:
            if self.prev == PassingKind.POS_ONLY:
                out.write(", /")
            elif self.prev == PassingKind.INFERRED:
                out.write(", //")


# ===-----------------------------------------------------------------------===#
# Constraint merging (`conforms_to(T, Trait)` -> `T: ... & Trait`)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:parseConformsToString
def _parse_conforms_to_string(
    printed: String,
) -> Tuple[Bool, String, String]:
    var trimmed = _trim_ws(printed)
    if not _starts_with(trimmed, "conforms_to(") or not _ends_with(trimmed, ")"):
        return (False, String(""), String(""))
    var inner = _slice_str(trimmed, 12, trimmed.byte_length() - 1)
    var b = inner.as_bytes()
    var comma_pos = -1
    for i in range(len(b)):
        if b[i] == UInt8(ord(",")):
            comma_pos = i
            break
    if comma_pos <= 0:
        return (False, String(""), String(""))
    var lhs = _trim_ws(_slice_str(inner, 0, comma_pos))
    var rhs = _trim_ws(_slice_str(inner, comma_pos + 1, len(b)))
    if (
        rhs.byte_length() == 0
        or _contains_byte(lhs, UInt8(ord(",")))
        or _contains_byte(rhs, UInt8(ord(",")))
        or _contains_byte(lhs, UInt8(ord(".")))
    ):
        return (False, String(""), String(""))
    return (True, lhs^, rhs^)


def _trait_already_present(type_str: String, trait_name: String) -> Bool:
    var b = type_str.as_bytes()
    var start = 0
    var n = len(b)
    for i in range(n + 1):
        if i == n or b[i] == UInt8(ord("&")):
            var seg = _trim_ws(StringSpan(unsafe_from_utf8=b[start:i]))
            if seg == trait_name:
                return True
            start = i + 1
    return False


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:mergeConformsToConstraints
def _merge_conforms_to_constraints(
    where_clauses: List[WhereClauseSig],
    mut params: List[ParamSig],
) -> List[WhereClauseSig]:
    var remaining = List[WhereClauseSig]()
    for i in range(len(where_clauses)):
        var wc = where_clauses[i].copy()
        var subj = wc.subject_name
        var tr = wc.trait_name
        var matched_conforms = wc.is_conforms_to and subj.byte_length() > 0 and tr.byte_length() > 0
        if not matched_conforms:
            var parsed = _parse_conforms_to_string(wc.text)
            if parsed[0]:
                matched_conforms = True
                subj = parsed[1]
                tr = parsed[2]
        if matched_conforms and wc.message.byte_length() == 0:
            var found_idx = -1
            for pi in range(len(params)):
                if params[pi].name == subj:
                    found_idx = pi
                    break
            if found_idx >= 0:
                var pb = tr.as_bytes()
                var start = 0
                for j in range(len(pb) + 1):
                    if j == len(pb) or pb[j] == UInt8(ord("&")):
                        var part = _trim_ws(
                            StringSpan(unsafe_from_utf8=pb[start:j])
                        )
                        if (
                            part.byte_length() > 0
                            and part != "AnyType"
                            and not _trait_already_present(
                                params[found_idx].type_name, part
                            )
                        ):
                            if params[found_idx].type_name.byte_length() == 0 or (
                                params[found_idx].type_name == "AnyType"
                            ):
                                params[found_idx].type_name = part
                            else:
                                params[found_idx].type_name.write(" & ", part)
                        start = j + 1
                continue
        remaining.append(wc^)
    return remaining^


# ===-----------------------------------------------------------------------===#
# Convention & variadic formatting
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:getConventionString
def _convention_keyword(conv: ArgConvention, show_read: Bool) -> StaticString:
    if conv == ArgConvention.READ or conv == ArgConvention.IMM_REF:
        return "read" if show_read else ""
    if conv == ArgConvention.MUT:
        return "mut"
    if conv == ArgConvention.VAR or conv == ArgConvention.OWNED:
        return "var"
    if conv == ArgConvention.OUT:
        return "out"
    if conv == ArgConvention.DEINIT:
        return "deinit"
    if conv == ArgConvention.REF or conv == ArgConvention.MUT_REF:
        return "ref"
    return ""


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:dumpIdentifierWithType
def _write_ident_with_type(
    mut out: String,
    name: String,
    type_name: String,
    var_kind: VariadicKind,
    elide_type: Bool = False,
):
    if var_kind == VariadicKind.POS_VARARG or var_kind == VariadicKind.PACK_VARARG:
        out.write("*")
    elif var_kind == VariadicKind.KW_VARARG:
        out.write("**")
    out.write(name)
    if type_name.byte_length() > 0 and not elide_type:
        out.write(": ", type_name)


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:renderParameter
def _render_param(mut out: String, p: ParamSig):
    _write_ident_with_type(out, p.name, p.type_name, p.variadic_kind, False)
    var def_val = normalize_default_value(p.default_expr, p.type_name)
    if def_val.byte_length() > 0:
        out.write(" = ", def_val)


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:renderArgument
def _render_arg(mut out: String, a: ArgSig, show_read: Bool):
    var conv_kw = _convention_keyword(a.convention, show_read)
    if conv_kw.byte_length() > 0:
        out.write(conv_kw)
        if (
            a.convention == ArgConvention.REF
            or a.convention == ArgConvention.MUT_REF
        ) and a.ref_prefix.byte_length() > 0:
            out.write(a.ref_prefix)
            if not _ends_with(a.ref_prefix, " "):
                out.write(" ")
        else:
            out.write(" ")
    var display_name = a.name
    if a.is_self and display_name.byte_length() == 0:
        display_name = String("self")
    var pair = _strip_ref_prefix(a.type_name)
    var clean_type = pair[1] if (
        a.convention == ArgConvention.REF
        or a.convention == ArgConvention.MUT_REF
        or a.convention == ArgConvention.IMM_REF
        or a.convention == ArgConvention.MUT
        or a.convention == ArgConvention.OUT
    ) and pair[0] else a.type_name
    clean_type = strip_implicit_arg_params(clean_type, display_name)
    var elide_type = a.is_self and clean_type == "Self"
    _write_ident_with_type(
        out, display_name, clean_type, a.variadic_kind, elide_type
    )
    var def_val = normalize_default_value(a.default_expr, clean_type)
    if def_val.byte_length() > 0:
        out.write(" = ", def_val)


def _write_param_list(mut out: String, params: List[ParamSig]):
    if len(params) == 0:
        return
    out.write("[")
    var pkp = _PassingKindPrinter(len(params), False)
    for i in range(len(params)):
        if i > 0:
            out.write(", ")
        pkp.emit_before(out, i, params[i].passing_kind)
        _render_param(out, params[i])
        pkp.emit_trailing(out, i)
    out.write("]")


def _write_arg_list(
    mut out: String,
    args: List[ArgSig],
    suppress_slash_after_self: Bool,
    show_read: Bool,
):
    out.write("(")
    var pkp = _PassingKindPrinter(len(args), suppress_slash_after_self)
    for i in range(len(args)):
        if i > 0:
            out.write(", ")
        var eff_pk = args[i].passing_kind
        # SignatureModel.cpp:687-702: hoisted out self preserves leading pos-only marker.
        if (
            args[i].convention == ArgConvention.OUT
            and args[i].is_self
            and i == 0
        ):
            if len(args) > 1 and args[1].passing_kind == PassingKind.POS_ONLY:
                eff_pk = PassingKind.POS_ONLY
            else:
                eff_pk = PassingKind.POS_OR_KW
        elif i > 0 and args[0].convention == ArgConvention.OUT and args[0].is_self:
            if eff_pk == PassingKind.IMPLICIT:
                eff_pk = args[i - 1].passing_kind
        pkp.emit_before(out, i, eff_pk)
        _render_arg(out, args[i], show_read)
        pkp.emit_trailing(out, i)
    out.write(")")


def _write_where_clauses(mut out: String, clauses: List[WhereClauseSig]):
    for i in range(len(clauses)):
        var wc = clauses[i].copy()
        if wc.text.byte_length() == 0:
            continue
        out.write(" where ", wc.text)
        if wc.message.byte_length() > 0:
            out.write(' else "', wc.message, '"')


# ===-----------------------------------------------------------------------===#
# Public formatting entrypoints
# ===-----------------------------------------------------------------------===#


def _quote_string_literal_arg(raw: String) -> String:
    if raw.byte_length() == 0:
        return String("")
    var trimmed = _trim_ws(raw)
    if (
        _starts_with(trimmed, '"') and _ends_with(trimmed, '"')
    ) or (
        _starts_with(trimmed, "'") and _ends_with(trimmed, "'")
    ):
        return trimmed^
    return String('"', trimmed, '"')


def _format_param_expr_core(
    expr_store: ParamExprStore,
    expr_id: ParamExprId,
    strings: StringInterner,
    quote_strings: Bool = True,
    depth: Int = 0,
) -> String:
    if depth > 16 or not expr_id.is_valid():
        return String("")
    var idx = Int(expr_id.raw)
    if idx < 0 or idx >= len(expr_store.nodes):
        return String("")
    var node = expr_store.nodes[idx]
    var op = node.op
    if op == ParamOpKind.INT_CONST:
        return String(Int64(node.payload))
    if op == ParamOpKind.BOOL_CONST:
        return String("True" if node.payload != 0 else "False")
    if op == ParamOpKind.STRING_CONST:
        if node.sym_id != INVALID_RAW_ID:
            var s = strings.resolve(SymId(node.sym_id))
            if quote_strings:
                return _quote_string_literal_arg(s)
            return s^
        return String('""' if quote_strings else "")
    if op == ParamOpKind.DTYPE_CONST:
        if node.sym_id != INVALID_RAW_ID:
            return strings.resolve(SymId(node.sym_id))
        return String("DType")
    if op == ParamOpKind.UNIT_CONST:
        return String("None")
    if op == ParamOpKind.PARAM_REF or op == ParamOpKind.UNKNOWN_SYMBOLIC:
        if node.sym_id != INVALID_RAW_ID:
            return strings.resolve(SymId(node.sym_id))
        return String("")
    if op == ParamOpKind.DEBRUIJN:
        var d = node.payload >> UInt64(32)
        var ix = node.payload & UInt64(0xFFFF_FFFF)
        return String(t"#{d}.{ix}")
    if node.arg_count == 2:
        var a0 = expr_store.args[Int(node.arg_start)]
        var a1 = expr_store.args[Int(node.arg_start) + 1]
        var lhs = _format_param_expr_core(expr_store, a0, strings, quote_strings, depth + 1)
        var rhs = _format_param_expr_core(expr_store, a1, strings, quote_strings, depth + 1)
        if op == ParamOpKind.ADD:
            return String(t"{lhs} + {rhs}")
        if op == ParamOpKind.SUB:
            return String(t"{lhs} - {rhs}")
        if op == ParamOpKind.MUL:
            return String(t"{lhs} * {rhs}")
        if op == ParamOpKind.DIV:
            return String(t"{lhs} / {rhs}")
        if op == ParamOpKind.FLOOR_DIV:
            return String(t"{lhs} // {rhs}")
        if op == ParamOpKind.MOD:
            return String(t"{lhs} % {rhs}")
        if op == ParamOpKind.EQ:
            return String(t"{lhs} == {rhs}")
        if op == ParamOpKind.NE:
            return String(t"{lhs} != {rhs}")
        if op == ParamOpKind.LT:
            return String(t"{lhs} < {rhs}")
        if op == ParamOpKind.LE:
            return String(t"{lhs} <= {rhs}")
        if op == ParamOpKind.GT:
            return String(t"{lhs} > {rhs}")
        if op == ParamOpKind.GE:
            return String(t"{lhs} >= {rhs}")
        if op == ParamOpKind.LOG_AND:
            return String(t"{lhs} and {rhs}")
        if op == ParamOpKind.LOG_OR:
            return String(t"{lhs} or {rhs}")
    if node.sym_id != INVALID_RAW_ID:
        return strings.resolve(SymId(node.sym_id))
    return String(op.as_str())


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp:ASTType::printParam
def print_type_name(
    store: CoreTypeStore,
    ty: TypeId,
    strings: StringInterner,
    depth: Int = 0,
) -> String:
    """Format a `CoreType` from `CoreTypeStore`, preserving aliases and `StringLiteral["..."]`."""
    if depth > 16:
        return String("...")
    if not ty.is_valid() or Int(ty.raw) >= len(store.records):
        return String("<error>")
    var rec = store.records[Int(ty.raw)]
    var k = rec.kind
    if k == CoreTypeKind.ERROR_TYPE:
        return String("<error>")
    if k == CoreTypeKind.VOID:
        return String("None")
    if k == CoreTypeKind.NEVER:
        return String("Never")
    if k == CoreTypeKind.BOOL:
        return String("Bool")
    if k == CoreTypeKind.INT_LITERAL:
        return String("IntLiteral")
    if k == CoreTypeKind.FLOAT_LITERAL:
        return String("FloatLiteral")
    if k == CoreTypeKind.STRING_LITERAL:
        if rec.name_sym != INVALID_RAW_ID:
            var lit_val = strings.resolve(SymId(rec.name_sym))
            if lit_val.byte_length() > 0 and lit_val != "StringLiteral":
                return String(
                    "StringLiteral[", _quote_string_literal_arg(lit_val), "]"
                )
        return String("StringLiteral")
    if k == CoreTypeKind.INT:
        var prefix = "UInt" if (rec.flags & TYPE_FLAG_UNSIGNED) != 0 else "Int"
        if rec.aux > 0:
            return String(t"{prefix}{rec.aux}")
        return String(prefix)
    if k == CoreTypeKind.FLOAT:
        if rec.aux > 0:
            return String(t"Float{rec.aux}")
        return String("Float")
    if k == CoreTypeKind.DTYPE:
        if rec.name_sym != INVALID_RAW_ID:
            return strings.resolve(SymId(rec.name_sym))
        return String("DType")
    if k == CoreTypeKind.ALIAS_REF:
        # Preserve alias name verbatim (e.g. `Int`, NOT `SIMD[DType.int, 1]`).
        var alias_name = strings.resolve(SymId(rec.name_sym))
        if rec.child_count == 0:
            return alias_name^
        var out = alias_name^
        out.write("[")
        var cstart = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            if i > 0:
                out.write(", ")
            out.write(
                print_type_name(
                    store, store.children[cstart + i], strings, depth + 1
                )
            )
        out.write("]")
        return out^
    if (
        k == CoreTypeKind.STRUCT
        or k == CoreTypeKind.TRAIT
        or k == CoreTypeKind.UNION
        or k == CoreTypeKind.ENUM
        or k == CoreTypeKind.MODULE
        or k == CoreTypeKind.TYPE_PARAM
    ):
        var nm = strings.resolve(SymId(rec.name_sym))
        if rec.child_count == 0:
            return nm^
        var out = nm^
        out.write("[")
        var cstart = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            if i > 0:
                out.write(", ")
            out.write(
                print_type_name(
                    store, store.children[cstart + i], strings, depth + 1
                )
            )
        out.write("]")
        return out^
    if k == CoreTypeKind.SIMD:
        # If an alias name is stamped directly on the SIMD node, prefer it.
        if rec.name_sym != INVALID_RAW_ID:
            var direct_alias = strings.resolve(SymId(rec.name_sym))
            if (
                direct_alias.byte_length() > 0
                and direct_alias != "SIMD"
            ):
                return direct_alias^
        var elem_s = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        if rec.param_expr != INVALID_RAW_ID:
            return String(t"SIMD[{elem_s}, #{rec.param_expr}]")
        return String(t"SIMD[{elem_s}]")
    if k == CoreTypeKind.FN:
        var is_raises = (rec.flags & TYPE_FLAG_RAISES) != 0
        var cstart = Int(rec.child_start)
        var ccount = Int(rec.child_count)
        var ret_id = TypeId(rec.primary_type)
        var ret_str = (
            print_type_name(store, ret_id, strings, depth + 1)
            if ret_id.is_valid()
            else String("None")
        )
        # Strip trailing MLIR raises ABI `(ref Error, ref R) -> Bool` in fn types.
        if is_raises and ccount >= 2:
            var arg_err = print_type_name(
                store, store.children[cstart + ccount - 2], strings, depth + 1
            )
            var arg_res = print_type_name(
                store, store.children[cstart + ccount - 1], strings, depth + 1
            )
            var ep = _strip_ref_prefix(arg_err)
            var rp = _strip_ref_prefix(arg_res)
            if ep[0] and ep[1] == "Error" and rp[0]:
                ccount -= 2
                if ret_str == "Bool" or ret_str.byte_length() == 0:
                    ret_str = rp[1]
        var out = String("def(")
        if (rec.flags & TYPE_FLAG_ASYNC) != 0:
            out = String("async def(")
        for i in range(ccount):
            if i > 0:
                out.write(", ")
            var arg_s = print_type_name(
                store, store.children[cstart + i], strings, depth + 1
            )
            var ap = _strip_ref_prefix(arg_s)
            out.write(ap[1] if ap[0] else arg_s)
        out.write(")")
        if is_raises:
            out.write(" raises")
        if ret_str.byte_length() > 0:
            out.write(" -> ", ret_str)
        return out^
    if k == CoreTypeKind.REF:
        var kw = "mut " if (rec.flags & TYPE_FLAG_MUT) != 0 else ""
        var inner = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        return String(t"ref {kw}{inner}")
    if k == CoreTypeKind.POINTER:
        var inner = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        return String(t"Pointer[{inner}]")
    if k == CoreTypeKind.TUPLE:
        var out = String("Tuple[")
        var cstart = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            if i > 0:
                out.write(", ")
            out.write(
                print_type_name(
                    store, store.children[cstart + i], strings, depth + 1
                )
            )
        out.write("]")
        return out^
    if k == CoreTypeKind.LIST_TYPE:
        var inner = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        return String(t"List[{inner}]")
    if k == CoreTypeKind.ARRAY:
        var inner = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        return String(t"InlineArray[{inner}]")
    if k == CoreTypeKind.META_TYPE:
        var inner = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        return String(t"type[{inner}]")
    if k == CoreTypeKind.VARIADIC_PACK:
        var inner = print_type_name(
            store, TypeId(rec.primary_type), strings, depth + 1
        )
        return String(t"*{inner}")
    return String(k.as_str())


def print_type_name(
    store: CoreTypeStore,
    ty: TypeId,
    strings: StringInterner,
    expr_store: ParamExprStore,
    depth: Int = 0,
) -> String:
    """Format a `CoreType` resolving `param_expr` nodes (e.g. `StringLiteral[\"hi\"]`, `SIMD[dtype, 4]`)."""
    if depth > 16:
        return String("...")
    if not ty.is_valid() or Int(ty.raw) >= len(store.records):
        return String("<error>")
    var rec = store.records[Int(ty.raw)]
    var k = rec.kind
    if k == CoreTypeKind.STRING_LITERAL:
        if rec.param_expr != INVALID_RAW_ID:
            var pv = _format_param_expr_core(
                expr_store, ParamExprId(rec.param_expr), strings, True, depth + 1
            )
            if pv.byte_length() > 0:
                return String("StringLiteral[", _quote_string_literal_arg(pv), "]")
        if rec.param_count > 0:
            var p0 = store.param_args[Int(rec.param_start)]
            var pv = _format_param_expr_core(
                expr_store, p0, strings, True, depth + 1
            )
            if pv.byte_length() > 0:
                return String("StringLiteral[", _quote_string_literal_arg(pv), "]")
        return print_type_name(store, ty, strings, depth)
    if k == CoreTypeKind.ALIAS_REF:
        var alias_name = strings.resolve(SymId(rec.name_sym))
        if rec.child_count == 0 and rec.param_count == 0:
            return alias_name^
        var out = alias_name^
        out.write("[")
        var emitted = 0
        var cstart = Int(rec.child_start)
        for i in range(Int(rec.child_count)):
            if emitted > 0:
                out.write(", ")
            out.write(
                print_type_name(
                    store,
                    store.children[cstart + i],
                    strings,
                    expr_store,
                    depth + 1,
                )
            )
            emitted += 1
        var pstart = Int(rec.param_start)
        for i in range(Int(rec.param_count)):
            if emitted > 0:
                out.write(", ")
            out.write(
                _format_param_expr_core(
                    expr_store,
                    store.param_args[pstart + i],
                    strings,
                    True,
                    depth + 1,
                )
            )
            emitted += 1
        out.write("]")
        return out^
    if k == CoreTypeKind.SIMD:
        if rec.name_sym != INVALID_RAW_ID:
            var direct_alias = strings.resolve(SymId(rec.name_sym))
            if direct_alias.byte_length() > 0 and direct_alias != "SIMD":
                return direct_alias^
        var elem_s = print_type_name(
            store, TypeId(rec.primary_type), strings, expr_store, depth + 1
        )
        if rec.param_expr != INVALID_RAW_ID:
            var w = _format_param_expr_core(
                expr_store, ParamExprId(rec.param_expr), strings, False, depth + 1
            )
            if w.byte_length() > 0:
                return String(t"SIMD[{elem_s}, {w}]")
        return String(t"SIMD[{elem_s}]")
    return print_type_name(store, ty, strings, depth)


def print_type_name(
    img: FrozenBaseImage, type_id: UInt32, depth: Int = 0
) -> String:
    """Format a `FlatTypeRecord` from `FrozenBaseImage`, preserving aliases & `StringLiteral[\"...\"]`."""
    if depth > 16 or type_id == INVALID_RAW_ID:
        return String("")
    var opt = img.type_record(type_id)
    if not opt:
        return String("")
    var rec = opt.unsafe_value()
    var k = CoreTypeKind(rec.kind)
    if k == CoreTypeKind.STRING_LITERAL:
        if rec.param_expr != INVALID_RAW_ID:
            var pv = img.format_param_expr(
                rec.param_expr, depth + 1, quote_strings=True
            )
            if pv.byte_length() > 0:
                return String("StringLiteral[", _quote_string_literal_arg(pv), "]")
        var p_args = img.type_param_args_slice(rec)
        if len(p_args) > 0:
            var pv = img.format_param_expr(
                p_args[0], depth + 1, quote_strings=True
            )
            if pv.byte_length() > 0:
                return String("StringLiteral[", _quote_string_literal_arg(pv), "]")
        if rec.name_sym != INVALID_RAW_ID:
            var nm = String(img.get_str(rec.name_sym))
            if nm.byte_length() > 0 and nm != "StringLiteral":
                return String("StringLiteral[", _quote_string_literal_arg(nm), "]")
        return String("StringLiteral")
    if k == CoreTypeKind.ALIAS_REF:
        var alias_name = String(img.get_str(rec.name_sym))
        var children = img.type_children_slice(rec)
        var p_args = img.type_param_args_slice(rec)
        if len(children) == 0 and len(p_args) == 0:
            return alias_name^
        var out = alias_name^
        out.write("[")
        var emitted = 0
        for i in range(len(children)):
            if emitted > 0:
                out.write(", ")
            out.write(print_type_name(img, children[i], depth + 1))
            emitted += 1
        for i in range(len(p_args)):
            if emitted > 0:
                out.write(", ")
            out.write(
                img.format_param_expr(
                    p_args[i], depth + 1, quote_strings=False
                )
            )
            emitted += 1
        out.write("]")
        return out^
    if k == CoreTypeKind.SIMD:
        if rec.name_sym != INVALID_RAW_ID:
            var direct = String(img.get_str(rec.name_sym))
            if direct.byte_length() > 0 and direct != "SIMD":
                return direct^
        var elem_s = print_type_name(img, rec.primary_type, depth + 1)
        if rec.param_expr != INVALID_RAW_ID:
            var w = img.format_param_expr(
                rec.param_expr, depth + 1, quote_strings=False
            )
            if w.byte_length() > 0:
                return String(t"SIMD[{elem_s}, {w}]")
        return String(t"SIMD[{elem_s}]")
    if k == CoreTypeKind.FN:
        var is_raises = (rec.flags & TYPE_FLAG_RAISES) != 0
        var children = img.type_children_slice(rec)
        var ccount = len(children)
        var ret_str = (
            print_type_name(img, rec.primary_type, depth + 1)
            if rec.primary_type != INVALID_RAW_ID
            else String("None")
        )
        if is_raises and ccount >= 2:
            var arg_err = print_type_name(img, children[ccount - 2], depth + 1)
            var arg_res = print_type_name(img, children[ccount - 1], depth + 1)
            var ep = _strip_ref_prefix(arg_err)
            var rp = _strip_ref_prefix(arg_res)
            if ep[0] and ep[1] == "Error" and rp[0]:
                ccount -= 2
                if ret_str == "Bool" or ret_str.byte_length() == 0:
                    ret_str = rp[1]
        var out = String("def(")
        if (rec.flags & TYPE_FLAG_ASYNC) != 0:
            out = String("async def(")
        for i in range(ccount):
            if i > 0:
                out.write(", ")
            var arg_s = print_type_name(img, children[i], depth + 1)
            var ap = _strip_ref_prefix(arg_s)
            out.write(ap[1] if ap[0] else arg_s)
        out.write(")")
        if is_raises:
            out.write(" raises")
        if ret_str.byte_length() > 0:
            out.write(" -> ", ret_str)
        return out^
    if (
        k == CoreTypeKind.STRUCT
        or k == CoreTypeKind.TRAIT
        or k == CoreTypeKind.UNION
        or k == CoreTypeKind.ENUM
        or k == CoreTypeKind.MODULE
        or k == CoreTypeKind.TYPE_PARAM
    ):
        var nm = String(img.get_str(rec.name_sym))
        var children = img.type_children_slice(rec)
        var p_args = img.type_param_args_slice(rec)
        if len(children) == 0 and len(p_args) == 0:
            return nm^
        var out = nm^
        out.write("[")
        var emitted = 0
        for i in range(len(children)):
            if emitted > 0:
                out.write(", ")
            out.write(print_type_name(img, children[i], depth + 1))
            emitted += 1
        for i in range(len(p_args)):
            if emitted > 0:
                out.write(", ")
            out.write(
                img.format_param_expr(
                    p_args[i], depth + 1, quote_strings=False
                )
            )
            emitted += 1
        out.write("]")
        return out^
    if k == CoreTypeKind.REF:
        var inner = print_type_name(img, rec.primary_type, depth + 1)
        if rec.param_expr != INVALID_RAW_ID:
            var orig = img.format_param_expr(
                rec.param_expr, depth + 1, quote_strings=False
            )
            if orig.byte_length() > 0:
                return String(t"ref[{orig}] {inner}")
        return String(t"ref {inner}")
    return img.format_type(type_id, depth)


def print_type_name(img: FrozenBaseImage, ty: TypeId) -> String:
    return print_type_name(img, ty.raw)


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp:synthesizeDeclSignature
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:printFunctionSignature
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:printStructSignature
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:printAliasSignature
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:printTraitSignature
def print_decl_signature(
    sig: DeclSignature,
    show_read: Bool = False,
    elide_void_return: Bool = True,
    include_synthetic: Bool = False,
) -> String:
    """Render a `DeclSignature` matching upstream `mojo 1.3.0` display rules."""
    var visible_params = List[ParamSig]()
    for i in range(len(sig.params)):
        if include_synthetic or not is_synthetic_param_sig(sig.params[i]):
            visible_params.append(sig.params[i].copy())
    var remaining_where = _merge_conforms_to_constraints(
        sig.where_clauses, visible_params
    )

    if sig.kind == CoreDeclKind.STRUCT:
        var out = String("struct ", sig.name)
        _write_param_list(out, visible_params)
        _write_where_clauses(out, remaining_where)
        return out^

    if sig.kind == CoreDeclKind.ENUM:
        var out = String("enum ", sig.name)
        _write_param_list(out, visible_params)
        _write_where_clauses(out, remaining_where)
        return out^

    if sig.kind == CoreDeclKind.UNION:
        var out = String("union ", sig.name)
        _write_param_list(out, visible_params)
        _write_where_clauses(out, remaining_where)
        return out^

    if sig.kind == CoreDeclKind.TRAIT:
        var out = String("trait ", sig.name)
        _write_param_list(out, visible_params)
        _write_where_clauses(out, remaining_where)
        return out^

    if sig.kind == CoreDeclKind.ALIAS:
        var out = String("comptime ", sig.name)
        _write_param_list(out, visible_params)
        if sig.alias_type.byte_length() > 0:
            out.write(": ", sig.alias_type)
        if sig.alias_value.byte_length() > 0:
            out.write(" = ", sig.alias_value)
        _write_where_clauses(out, remaining_where)
        return out^

    if sig.kind == CoreDeclKind.FIELD or sig.kind == CoreDeclKind.GLOBAL:
        var prefix = String("case ") if sig.is_enum_case else String("var ")
        var out = String(prefix, sig.name)
        if sig.return_type.byte_length() > 0:
            out.write(": ", sig.return_type)
        if sig.alias_value.byte_length() > 0:
            out.write(" = ", sig.alias_value)
        return out^

    # Function / method signature.
    var filtered = _filter_and_unwrap_args(
        sig.args, sig.raises, sig.return_type, sig.is_init
    )
    var visible_args = filtered[0].copy()
    var eff_ret = filtered[1]
    var has_out_self = filtered[2] or sig.has_out_self_result

    var out = String("")
    if sig.is_async:
        out.write("async ")
    out.write("def ", sig.name)
    _write_param_list(out, visible_params)
    _write_arg_list(
        out,
        visible_args,
        suppress_slash_after_self=sig.is_method and not sig.is_static,
        show_read=show_read,
    )
    if sig.raises:
        out.write(" raises")
        if (
            sig.raises_type.byte_length() > 0
            and sig.raises_type != "Error"
        ):
            out.write(" ", sig.raises_type)
    if len(sig.accesses) > 0:
        out.write(" __accesses(")
        for i in range(len(sig.accesses)):
            if i > 0:
                out.write(", ")
            out.write(sig.accesses[i].as_str())
        out.write(")")
    var suppress_ret = has_out_self and (eff_ret == "Self" or eff_ret == "None" or eff_ret.byte_length() == 0)
    if not suppress_ret and eff_ret.byte_length() > 0:
        var is_void = eff_ret == "None"
        var keep_void = (not elide_void_return) or sig.has_explicit_return
        if not is_void or keep_void:
            out.write(" -> ", eff_ret)
    _write_where_clauses(out, remaining_where)
    return out^


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp
def print_struct_summary(layout: StructLayout) -> String:
    """Render a multi-line human-readable summary of a `StructLayout`."""
    var sig = DeclSignature(layout.name, layout.kind, layout.decl_id, layout.qualified_name)
    sig.params = layout.params.copy()
    sig.where_clauses = layout.where_clauses.copy()
    var out = print_decl_signature(sig)
    out.write(" (", layout.convention.as_str(), ")")
    if len(layout.conformances) > 0:
        out.write("\n  conformances: ")
        for i in range(len(layout.conformances)):
            if i > 0:
                out.write(", ")
            out.write(layout.conformances[i].trait_name)
            if layout.conformances[i].condition.byte_length() > 0:
                out.write(" where ", layout.conformances[i].condition)
    if len(layout.fields) > 0:
        out.write("\n  fields:")
        for i in range(len(layout.fields)):
            ref f = layout.fields[i]
            out.write("\n    var ", f.name)
            if f.type_name.byte_length() > 0:
                out.write(": ", f.type_name)
            if f.has_default and f.default_expr.byte_length() > 0:
                out.write(" = ", f.default_expr)
    if len(layout.synthesized_methods) > 0:
        out.write("\n  synthesized:")
        for i in range(len(layout.synthesized_methods)):
            ref sm = layout.synthesized_methods[i]
            out.write("\n    ", print_decl_signature(sm.signature))
            if sm.is_implicit:
                out.write(" # implicit")
    return out^


# upstream: Mojo/lib/MojoParser/ASTPrinter.cpp:1559-1771
def format_variadic_elem_type(elem_type: String) -> String:
    """Render metatype variadic bounds `type_of(S)` as `AnyStruct[S]`."""
    var trimmed = _trim_ws(elem_type)
    if _starts_with(trimmed, "type_of(") and _ends_with(trimmed, ")"):
        var inner = _trim_ws(_slice_str(trimmed, 8, trimmed.byte_length() - 1))
        if inner.byte_length() > 0:
            return String("AnyStruct[", inner, "]")
    return trimmed^


def _fn_type_conv_keyword(conv: ArgConvention) -> StaticString:
    if conv == ArgConvention.MUT:
        return "mut"
    if conv == ArgConvention.VAR or conv == ArgConvention.OWNED:
        return "var"
    if conv == ArgConvention.OUT:
        return "out"
    if conv == ArgConvention.DEINIT:
        return "deinit"
    if conv == ArgConvention.REF or conv == ArgConvention.MUT_REF:
        return "ref"
    return ""


# upstream: Mojo/lib/MojoParser/ASTPrinter.cpp:1559-1771
def print_fn_type_sig(
    sig: FnTypeSig,
    include_name: Bool = True,
    include_arg_names: Bool = True,
) -> String:
    """Render a `FnTypeSig` matching upstream ASTPrinter (`thin ->` vs `->`, `abi(\"C\")`, `__accesses`)."""
    var out = String("")
    if sig.is_async:
        out.write("async ")
    out.write("def")
    if include_name and sig.name.byte_length() > 0:
        out.write(" ", sig.name)
    if len(sig.params) > 0:
        _write_param_list(out, sig.params)
    out.write("(")
    var saw_kw_only = False
    for i in range(len(sig.args)):
        ref a = sig.args[i]
        if i > 0:
            out.write(", ")
        if (
            a.passing_kind == PassingKind.KW_ONLY
            and not saw_kw_only
            and a.variadic_kind != VariadicKind.KW_VARARG
        ):
            out.write("*, ")
            saw_kw_only = True
        var ck = _fn_type_conv_keyword(a.convention)
        if ck.byte_length() > 0:
            out.write(ck)
            if (
                a.convention == ArgConvention.REF
                or a.convention == ArgConvention.MUT_REF
            ) and a.ref_prefix.byte_length() > 0:
                out.write(a.ref_prefix)
                if not _ends_with(a.ref_prefix, " "):
                    out.write(" ")
            else:
                out.write(" ")
        if a.variadic_kind == VariadicKind.POS_VARARG or a.variadic_kind == VariadicKind.PACK_VARARG:
            out.write("*")
        elif a.variadic_kind == VariadicKind.KW_VARARG:
            out.write("**")
        var disp_ty = a.type_name
        if _starts_with(disp_ty, "* "):
            disp_ty = String("*", _trim_ws(_slice_str(disp_ty, 2, disp_ty.byte_length())))
        elif _starts_with(disp_ty, "** "):
            disp_ty = String("**", _trim_ws(_slice_str(disp_ty, 3, disp_ty.byte_length())))
        var display_name = a.name
        if display_name.byte_length() > 0 and include_arg_names:
            out.write(display_name)
            if disp_ty.byte_length() > 0:
                out.write(": ", disp_ty)
        elif disp_ty.byte_length() > 0:
            out.write(disp_ty)
        elif display_name.byte_length() > 0:
            out.write(display_name)
    out.write(")")
    if sig.raises:
        out.write(" raises")
        if sig.raises_type.byte_length() > 0 and sig.raises_type != "Error":
            out.write(" ", sig.raises_type)
    if sig.abi_kind == ABI_C:
        out.write(' abi("C")')
    if sig.is_thin:
        out.write(" thin")
    elif sig.closure_convention == CLOSURE_CONV_IMM:
        out.write(" imm")
    elif sig.closure_convention == CLOSURE_CONV_DEINIT:
        out.write(" deinit")
    # Default/MUT closure convention is elided (`def() -> Int`, not `def() mut -> Int`).
    var ret = sig.return_type if sig.return_type.byte_length() > 0 else String("None")
    out.write(" -> ", ret)
    if len(sig.accesses) > 0:
        out.write(" __accesses(")
        for i in range(len(sig.accesses)):
            if i > 0:
                out.write(", ")
            out.write(sig.accesses[i].upstream_str())
        out.write(")")
    return out^
