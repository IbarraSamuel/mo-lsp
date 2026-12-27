"""Canonical `mojodoc_golden.py` v1 JSON exporter for `FrozenBaseImage`.

Emits normalized JSON matching `tools/v4_oracles/mojodoc_golden.py` schema v1
(`schema_version`, `root_package`, `stats`, `packages`, `modules`, `structs`,
`traits`, `functions`, `aliases`, `fields`, with `parameters`, `args`,
`return_type`, `raises`, `constraints`, `parent_traits`) so the coordinator
can run:

    python3 tools/v4_oracles/mojodoc_golden.py compare \\
        --golden .cache/std_golden.json --candidate <out.json>

# upstream: Mojo/lib/MojoParser/SignatureModel.cpp
"""

from std.collections import Dict, List

from mo_v4.base import INVALID_RAW_ID, write_json_escaped
from mo_v4.core_ir import (
    ARG_SPEC_IMPLICIT,
    ARG_SPEC_KWONLY,
    ARG_SPEC_POSONLY,
    ARG_SPEC_SELF,
    ARG_SPEC_VARIADIC,
    ArgConvention,
    CONSTRAINT_CONFORMS,
    CONSTRAINT_EQ,
    CONSTRAINT_GE,
    CONSTRAINT_GT,
    CONSTRAINT_LE,
    CONSTRAINT_LT,
    CONSTRAINT_NE,
    CONSTRAINT_PROP,
    CoreDeclKind,
    DECL_FLAG_ASYNC,
    DECL_FLAG_COPYABLE,
    DECL_FLAG_DEFAULTED_TRAIT_FN,
    DECL_FLAG_IMPLICIT,
    DECL_FLAG_RAISES,
    DECL_FLAG_REGISTER_PASSABLE,
    DECL_FLAG_STATIC,
    FlatArgRecord,
    FlatConformanceRecord,
    FlatConstraintRecord,
    FlatDeclRecord,
    FlatFieldRecord,
    FlatParamRecord,
    PARAM_SPEC_IMPLICIT,
    PARAM_SPEC_INFERRED,
    PARAM_SPEC_KWONLY,
    PARAM_SPEC_VARIADIC,
)
from mo_v4.mojoc_base.base_image import BaseImageError, FrozenBaseImage
from mo_v4.mojoc_base.mmap import atomic_write_file


comptime GOLDEN_SCHEMA_VERSION: Int = 1

# Stability/deprecation/synthetic bits set by `mo_v4.mojoc_base.lower`.
comptime _DECL_FLAG_STABILITY_TRACKED: UInt32 = UInt32(1 << 12)
comptime _DECL_FLAG_STABLE: UInt32 = UInt32(1 << 13)
comptime _DECL_FLAG_SYNTHETIC: UInt32 = UInt32(1 << 15)
comptime _DECL_FLAG_REGISTER_PASSABLE_TRIVIAL: UInt32 = UInt32(1 << 16)
comptime _PARAM_SPEC_SYNTHETIC: UInt32 = UInt32(1 << 6)
comptime _PARAM_SPEC_POSONLY: UInt32 = UInt32(1 << 7)
comptime _ARG_SPEC_KW_VARIADIC: UInt8 = UInt8(1 << 6)


# ===-----------------------------------------------------------------------===#
# Sorting & string helpers
# ===-----------------------------------------------------------------------===#


def _sort_strings(mut items: List[String]):
    """Deterministic in-place heapsort over strings."""
    var n = len(items)
    if n <= 1:
        return
    for start in range((n - 2) // 2, -1, -1):
        var root = start
        while True:
            var child = root * 2 + 1
            if child >= n:
                break
            if child + 1 < n and items[child] < items[child + 1]:
                child += 1
            if items[root] < items[child]:
                var tmp = items[root]
                items[root] = items[child]
                items[child] = tmp
                root = child
            else:
                break
    for end in range(n - 1, 0, -1):
        var tmp = items[0]
        items[0] = items[end]
        items[end] = tmp
        var root = 0
        while True:
            var child = root * 2 + 1
            if child >= end:
                break
            if child + 1 < end and items[child] < items[child + 1]:
                child += 1
            if items[root] < items[child]:
                var t2 = items[root]
                items[root] = items[child]
                items[child] = t2
                root = child
            else:
                break


def _dedup_sorted_strings(mut items: List[String]):
    _sort_strings(items)
    var w = 0
    for r in range(len(items)):
        if w == 0 or items[r] != items[w - 1]:
            if w != r:
                items[w] = items[r]
            w += 1
    while len(items) > w:
        _ = items.pop()


def _sort_indices_by_key(mut idxs: List[Int], keys: List[String]):
    """Sort `idxs` ascending by `keys[idx]` (deterministic heapsort)."""
    var n = len(idxs)
    if n <= 1:
        return
    for start in range((n - 2) // 2, -1, -1):
        var root = start
        while True:
            var child = root * 2 + 1
            if child >= n:
                break
            if child + 1 < n and keys[idxs[child]] < keys[idxs[child + 1]]:
                child += 1
            if keys[idxs[root]] < keys[idxs[child]]:
                var tmp = idxs[root]
                idxs[root] = idxs[child]
                idxs[child] = tmp
                root = child
            else:
                break
    for end in range(n - 1, 0, -1):
        var tmp = idxs[0]
        idxs[0] = idxs[end]
        idxs[end] = tmp
        var root = 0
        while True:
            var child = root * 2 + 1
            if child >= end:
                break
            if child + 1 < end and keys[idxs[child]] < keys[idxs[child + 1]]:
                child += 1
            if keys[idxs[root]] < keys[idxs[child]]:
                var t2 = idxs[root]
                idxs[root] = idxs[child]
                idxs[child] = t2
                root = child
            else:
                break


def _write_json_str(mut out: String, s: String):
    out.write('"')
    write_json_escaped(out, s)
    out.write('"')


def _write_json_str_list(mut out: String, items: List[String]):
    out.write("[")
    for i in range(len(items)):
        if i > 0:
            out.write(",")
        _write_json_str(out, items[i])
    out.write("]")


def _fq_to_doc_path(fq: String) -> String:
    if fq.byte_length() == 0:
        return String("")
    var raw = fq.as_bytes()
    var out = String("")
    var start = 0
    var n = len(raw)
    var init_bytes = "__init__".as_bytes()
    for i in range(n + 1):
        if i == n or raw[i] == UInt8(ord(".")):
            var seg_len = i - start
            var is_init = seg_len == len(init_bytes)
            if is_init:
                for k in range(seg_len):
                    if raw[start + k] != init_bytes[k]:
                        is_init = False
                        break
            if seg_len > 0 and not is_init:
                out.write("/")
                out.write(StringSpan(unsafe_from_utf8=raw[start:i]))
            start = i + 1
    return out^


def _parent_prefix(fq: String) -> String:
    var raw = fq.as_bytes()
    var last_dot = -1
    for i in range(len(raw)):
        if raw[i] == UInt8(ord(".")):
            last_dot = i
    if last_dot <= 0:
        return String("")
    var out = String()
    out.write(StringSpan(unsafe_from_utf8=raw[0:last_dot]))
    return out^


def _join_fq(parent: String, name: String) -> String:
    if parent.byte_length() == 0:
        return name
    if name.byte_length() == 0:
        return parent
    return String(parent, ".", name)


def _is_private_segment(seg: StringSpan[_]) -> Bool:
    """Return True for private (`_foo`) or compiler-internal segments."""
    var b = seg.as_bytes()
    var n = len(b)
    if n == 0:
        return True
    # Compiler-synthesized markers (`##__mojo_closure_mut__##`, `` `lambda_0 ``).
    if b[0] == UInt8(ord("#")) or b[0] == UInt8(ord("`")):
        return True
    # Check internal markers anywhere in segment: `$`, `::`, `extension:`.
    for i in range(n):
        if b[i] == UInt8(ord("$")):
            return True
        if b[i] == UInt8(ord(":")) and i + 1 < n and b[i + 1] == UInt8(ord(":")):
            return True
    if n >= 10:
        var pfx = "extension:".as_bytes()
        var match_ext = True
        for i in range(10):
            if b[i] != pfx[i]:
                match_ext = False
                break
        if match_ext:
            return True
    # Single leading underscore (not a dunder `__...__`) is private.
    if b[0] == UInt8(ord("_")):
        var is_dunder = (
            n >= 4
            and b[1] == UInt8(ord("_"))
            and b[n - 2] == UInt8(ord("_"))
            and b[n - 1] == UInt8(ord("_"))
        )
        if not is_dunder:
            return True
    return False


def _is_private_fq(fq: String) -> Bool:
    """Return True iff any `.`-separated component of `fq` is private/internal."""
    var b = fq.as_bytes()
    var n = len(b)
    if n == 0:
        return True
    var start = 0
    for i in range(n):
        if b[i] == UInt8(ord(".")):
            if _is_private_segment(StringSpan(unsafe_from_utf8=b[start:i])):
                return True
            start = i + 1
    return _is_private_segment(StringSpan(unsafe_from_utf8=b[start:n]))


def _arg_convention_str(conv: UInt8) -> StaticString:
    if conv == ArgConvention.READ.code or conv == ArgConvention.IMM_REF.code:
        return "imm"
    if conv == ArgConvention.MUT.code:
        return "mut"
    if conv == ArgConvention.VAR.code or conv == ArgConvention.OWNED.code:
        return "var"
    if conv == ArgConvention.OUT.code:
        return "out"
    if conv == ArgConvention.DEINIT.code:
        return "deinit"
    if conv == ArgConvention.REF.code or conv == ArgConvention.MUT_REF.code:
        return "ref"
    return "imm"


def _arg_passing_kind(flags: UInt8) -> StaticString:
    if (flags & ARG_SPEC_IMPLICIT) != 0:
        return "implicit"
    if (flags & ARG_SPEC_KWONLY) != 0:
        return "kw"
    if (flags & ARG_SPEC_POSONLY) != 0:
        return "pos"
    return "pos_or_kw"


def _param_passing_kind(flags: UInt32) -> StaticString:
    if (flags & PARAM_SPEC_IMPLICIT) != 0:
        return "implicit"
    if (flags & PARAM_SPEC_INFERRED) != 0:
        return "inferred"
    if (flags & PARAM_SPEC_KWONLY) != 0:
        return "kw"
    if (flags & _PARAM_SPEC_POSONLY) != 0:
        return "pos"
    return "pos_or_kw"


def _struct_convention(flags: UInt32) -> StaticString:
    if (flags & _DECL_FLAG_REGISTER_PASSABLE_TRIVIAL) != 0:
        return "register_passable_trivial"
    if (flags & DECL_FLAG_REGISTER_PASSABLE) != 0:
        if (flags & DECL_FLAG_COPYABLE) != 0:
            return "register_passable_trivial"
        return "register_passable"
    return "memory_only"


# ===-----------------------------------------------------------------------===#
# Formatting helpers over FrozenBaseImage
# ===-----------------------------------------------------------------------===#


def _decl_name(img: FrozenBaseImage, decl_id: UInt32) -> String:
    if case .some(d) = img.decl_record(decl_id):
        if d.name_sym != INVALID_RAW_ID:
            return String(img.get_str(d.name_sym))
    return String("")


def _decl_fq_resolved(
    img: FrozenBaseImage,
    d: FlatDeclRecord,
    mod_fqs: List[String],
    decl_fqs: List[String],
) -> String:
    if d.qualified_name_sym != INVALID_RAW_ID:
        var q = String(img.get_str(d.qualified_name_sym))
        if q.byte_length() > 0:
            return q^
    var name = String(img.get_str(d.name_sym))
    if d.parent_decl != INVALID_RAW_ID and Int(d.parent_decl) < len(decl_fqs):
        var p = decl_fqs[Int(d.parent_decl)]
        if p.byte_length() > 0:
            return _join_fq(p, name)
    if d.module_id != INVALID_RAW_ID and Int(d.module_id) < len(mod_fqs):
        var m = mod_fqs[Int(d.module_id)]
        if m.byte_length() > 0:
            return _join_fq(m, name)
    return name^


def _format_constraint(
    img: FrozenBaseImage, c: FlatConstraintRecord
) -> String:
    if c.kind == CONSTRAINT_CONFORMS:
        if (
            c.prop_expr != INVALID_RAW_ID
            and c.lhs_type == INVALID_RAW_ID
            and c.rhs_type == INVALID_RAW_ID
        ):
            var cond = img.format_param_expr(c.prop_expr, quote_strings=False)
            if cond.byte_length() > 0:
                return cond^
        var lhs = img.format_type(c.lhs_type)
        if lhs.byte_length() == 0 and c.subject_decl != INVALID_RAW_ID:
            lhs = _decl_name(img, c.subject_decl)
        var rhs = img.format_type(c.rhs_type)
        if rhs.byte_length() == 0 and c.trait_decl != INVALID_RAW_ID:
            rhs = _decl_name(img, c.trait_decl)
        if lhs.byte_length() > 0 and rhs.byte_length() > 0:
            return String(t"{lhs}: {rhs}")
        return rhs if rhs.byte_length() > 0 else lhs
    if c.kind == CONSTRAINT_PROP:
        return img.format_param_expr(c.prop_expr, quote_strings=False)
    var lhs = img.format_type(c.lhs_type)
    var rhs = img.format_type(c.rhs_type)
    if rhs.byte_length() == 0 and c.prop_expr != INVALID_RAW_ID:
        rhs = img.format_param_expr(c.prop_expr)
    var op = "=="
    if c.kind == CONSTRAINT_EQ:
        op = "=="
    elif c.kind == CONSTRAINT_NE:
        op = "!="
    elif c.kind == CONSTRAINT_LT:
        op = "<"
    elif c.kind == CONSTRAINT_LE:
        op = "<="
    elif c.kind == CONSTRAINT_GT:
        op = ">"
    elif c.kind == CONSTRAINT_GE:
        op = ">="
    if lhs.byte_length() > 0 and rhs.byte_length() > 0:
        return String(t"{lhs} {op} {rhs}")
    return img.format_param_expr(c.prop_expr)


def _format_constraints_list(
    img: FrozenBaseImage, cs: Span[FlatConstraintRecord, _]
) -> String:
    var out = String()
    for i in range(len(cs)):
        var part = _format_constraint(img, cs[i])
        if part.byte_length() == 0:
            continue
        if out.byte_length() > 0:
            out.write(" and ")
        out.write(part)
    return out^


struct _TraitRef(Copyable, Movable):
    var type_name: String
    var path: String

    def __init__(out self, type_name: String, path: String):
        self.type_name = type_name
        self.path = path


def _sort_trait_refs(mut items: List[_TraitRef]):
    var n = len(items)
    if n <= 1:
        return
    for i in range(1, n):
        var key = items[i].copy()
        var j = i - 1
        while j >= 0 and (
            items[j].type_name > key.type_name
            or (
                items[j].type_name == key.type_name
                and items[j].path > key.path
            )
        ):
            items[j + 1] = items[j].copy()
            j -= 1
        items[j + 1] = key^


struct _ParentTraitEntry(Copyable, Movable):
    var name: String
    var path: String
    var condition: String

    def __init__(out self, name: String, path: String, condition: String):
        self.name = name
        self.path = path
        self.condition = condition


def _sort_parent_traits(mut items: List[_ParentTraitEntry]):
    var n = len(items)
    if n <= 1:
        return
    for i in range(1, n):
        var key = items[i].copy()
        var j = i - 1
        while j >= 0:
            var swap: Bool
            if items[j].name != key.name:
                swap = items[j].name > key.name
            elif items[j].path != key.path:
                swap = items[j].path > key.path
            else:
                swap = items[j].condition > key.condition
            if not swap:
                break
            items[j + 1] = items[j].copy()
            j -= 1
        items[j + 1] = key^


def _collect_parent_traits(
    img: FrozenBaseImage,
    d: FlatDeclRecord,
    decl_fqs: List[String],
) -> List[_ParentTraitEntry]:
    var out = List[_ParentTraitEntry]()
    var direct = img.decl_conformances(d.decl_id)
    if len(direct) > 0:
        for i in range(len(direct)):
            out.append(_make_parent_trait_entry(img, direct[i], decl_fqs))
    else:
        var idx_slice = img.conformances_for_subject(d.decl_id)
        for i in range(len(idx_slice)):
            if case .some(cf) = img.conformance_record(
                idx_slice[i].conformance_idx
            ):
                out.append(_make_parent_trait_entry(img, cf, decl_fqs))
    _sort_parent_traits(out)
    return out^


def _make_parent_trait_entry(
    img: FrozenBaseImage,
    cf: FlatConformanceRecord,
    decl_fqs: List[String],
) -> _ParentTraitEntry:
    var name = String("")
    var path = String("")
    if cf.trait_decl != INVALID_RAW_ID:
        name = _decl_name(img, cf.trait_decl)
        if Int(cf.trait_decl) < len(decl_fqs):
            var tfq = decl_fqs[Int(cf.trait_decl)]
            if (
                tfq != "std.builtin._enum.__Union"
                and tfq != "std.builtin._enum.__Enum"
            ):
                path = _fq_to_doc_path(tfq)
    if name.byte_length() == 0:
        name = img.format_type(cf.trait_type)
    var cond = _format_constraints_list(img, img.conformance_constraints(cf))
    return _ParentTraitEntry(name, path, cond)


def _write_parent_traits_json(
    mut out: String, pts: List[_ParentTraitEntry]
):
    out.write("[")
    for i in range(len(pts)):
        if i > 0:
            out.write(",")
        out.write('{"condition":')
        _write_json_str(out, pts[i].condition)
        out.write(',"name":')
        _write_json_str(out, pts[i].name)
        out.write(',"path":')
        _write_json_str(out, pts[i].path)
        out.write("}")
    out.write("]")


def _is_synthetic_param(
    pname: String, ptype: String, pflags: UInt32 = UInt32(0)
) -> Bool:
    """Return True for compiler-synthesized closure/origin/dotted params."""
    if (pflags & _PARAM_SPEC_SYNTHETIC) != 0:
        return True
    # upstream: Mojo/include/Mojo/KGENDialect/KGENPogUtils.h:50-52
    if (pflags & PARAM_SPEC_IMPLICIT) != 0:
        return True
    if "." in pname:
        return True
    if ptype == "origin":
        return True
    if "##__mojo_closure_" in ptype:
        return True
    return False


def _write_params_json(
    mut out: String,
    img: FrozenBaseImage,
    params: Span[FlatParamRecord, _],
    decl_fqs: List[String],
    mut total_params: Int,
    mut params_with_default: Int,
    include_private: Bool = False,
):
    out.write("[")
    var emitted = 0
    for i in range(len(params)):
        var p = params[i]
        var pname = String(img.get_str(p.name_sym))
        var ptype = img.format_type(p.type_id)
        if not include_private and _is_synthetic_param(pname, ptype, p.flags):
            continue
        if (p.flags & PARAM_SPEC_VARIADIC) != 0 and not pname.startswith("*"):
            pname = String("*", pname)
        if emitted > 0:
            out.write(",")
        emitted += 1
        total_params += 1
        var pdef = _normalize_golden_default(
            img.format_param_expr(p.default_expr), ptype
        )
        if pdef.byte_length() > 0:
            params_with_default += 1
        var traits = List[_TraitRef]()
        if " & " in ptype:
            var raw_traits = List[_TraitRef]()
            var has_non_anytype = False
            var pcs = img.param_constraints(p)
            for j in range(len(pcs)):
                var c = pcs[j]
                if c.kind == CONSTRAINT_CONFORMS:
                    var tname = String("")
                    var tpath = String("")
                    if c.trait_decl != INVALID_RAW_ID:
                        tname = _decl_name(img, c.trait_decl)
                        if Int(c.trait_decl) < len(decl_fqs):
                            tpath = _fq_to_doc_path(decl_fqs[Int(c.trait_decl)])
                    if tname.byte_length() == 0:
                        tname = img.format_type(c.rhs_type)
                    if tname != "AnyType":
                        has_non_anytype = True
                    raw_traits.append(_TraitRef(tname, tpath))
            for j in range(len(raw_traits)):
                if has_non_anytype and raw_traits[j].type_name == "AnyType":
                    continue
                traits.append(raw_traits[j].copy())
            _sort_trait_refs(traits)
        out.write('{"default":')
        _write_json_str(out, pdef)
        out.write(',"name":')
        _write_json_str(out, pname)
        out.write(',"passing_kind":')
        _write_json_str(out, String(_param_passing_kind(p.flags)))
        out.write(',"traits":[')
        for j in range(len(traits)):
            if j > 0:
                out.write(",")
            out.write('{"path":')
            _write_json_str(out, traits[j].path)
            out.write(',"type":')
            _write_json_str(out, traits[j].type_name)
            out.write("}")
        out.write('],"type":')
        _write_json_str(out, ptype)
        out.write("}")
    out.write("]")


def _is_int_type_name(t: String) -> Bool:
    return (
        t == "Int"
        or t == "Int8"
        or t == "Int16"
        or t == "Int32"
        or t == "Int64"
        or t == "Int128"
        or t == "Int256"
        or t == "UInt"
        or t == "UInt8"
        or t == "UInt16"
        or t == "UInt32"
        or t == "UInt64"
        or t == "UInt128"
        or t == "UInt256"
    )


def _is_int_literal_str(s: String) -> Bool:
    var b = s.as_bytes()
    var n = len(b)
    if n == 0:
        return False
    var i = 0
    if b[0] == UInt8(ord("-")):
        if n == 1:
            return False
        i = 1
    while i < n:
        var ch = b[i]
        if ch < UInt8(ord("0")) or ch > UInt8(ord("9")):
            return False
        i += 1
    return True


def _is_string_like_type_name(t: String) -> Bool:
    return (
        t == "String"
        or t == "StaticString"
        or t.startswith("StringLiteral")
        or t.startswith("StringSpan")
    )


def _normalize_golden_default(def_str: String, type_str: String) -> String:
    # upstream: Mojo/lib/MojoParser/SignatureModel.cpp:getDefaultValueString
    if def_str.byte_length() == 0:
        return def_str
    if def_str == '"None"' and not _is_string_like_type_name(type_str):
        return String("None")
    if def_str == '"NoneType"' and not _is_string_like_type_name(type_str):
        return String("NoneType")
    if def_str == "0" and type_str == "CompilationTarget":
        return String("CompilationTarget()")
    if (
        def_str == "StringLiteral"
        and not type_str.startswith("Unit")
        and type_str != "Unit"
    ):
        return String('""')
    if (
        def_str.startswith("StringLiteral[")
        and def_str.endswith("]")
        and not type_str.startswith("Unit")
        and type_str != "Unit"
    ):
        var inner = String(def_str[byte = 14 : def_str.byte_length() - 1])
        var q = String('"')
        write_json_escaped(q, inner)
        q.write('"')
        return q^
    if _is_int_type_name(type_str) and _is_int_literal_str(def_str):
        return String(type_str, "(", def_str, ")")
    return def_str


def _split_top_level_commas(inner: StringSpan[_]) -> List[String]:
    var out = List[String]()
    var b = inner.as_bytes()
    var n = len(b)
    var depth = 0
    var start = 0
    for i in range(n + 1):
        if i == n or (depth == 0 and b[i] == UInt8(ord(","))):
            var s = start
            var e = i
            while s < e and (b[s] == UInt8(ord(" ")) or b[s] == UInt8(ord("\t"))):
                s += 1
            while e > s and (b[e - 1] == UInt8(ord(" ")) or b[e - 1] == UInt8(ord("\t"))):
                e -= 1
            out.append(String(StringSpan(unsafe_from_utf8=b[s:e])))
            start = i + 1
        elif b[i] == UInt8(ord("[")) or b[i] == UInt8(ord("(")) or b[i] == UInt8(ord("{")):
            depth += 1
        elif b[i] == UInt8(ord("]")) or b[i] == UInt8(ord(")")) or b[i] == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
    return out^


def _unwrap_variadic_arg_type(atype: String) -> String:
    if atype.startswith("VariadicList[") and atype.endswith("]"):
        var inner = StringSpan(
            unsafe_from_utf8=atype.as_bytes()[13 : atype.byte_length() - 1]
        )
        var parts = _split_top_level_commas(inner)
        if len(parts) == 5:
            return parts[3]
    elif atype.startswith("VariadicPack[") and atype.endswith("]"):
        var inner = StringSpan(
            unsafe_from_utf8=atype.as_bytes()[13 : atype.byte_length() - 1]
        )
        var parts = _split_top_level_commas(inner)
        if len(parts) == 7:
            return String("*", parts[6], ".", parts[4])
    return atype


def _write_args_json(
    mut out: String,
    img: FrozenBaseImage,
    args: Span[FlatArgRecord, _],
    mut total_args: Int,
    mut args_with_default: Int,
):
    out.write("[")
    for i in range(len(args)):
        if i > 0:
            out.write(",")
        var a = args[i]
        total_args += 1
        var aname = String(img.get_str(a.name_sym))
        var atype = img.format_type(a.type_id)
        if (a.flags & ARG_SPEC_VARIADIC) != 0:
            if not aname.startswith("*"):
                var star_pfx = "**" if (a.flags & _ARG_SPEC_KW_VARIADIC) != 0 else "*"
                aname = String(star_pfx, aname)
            atype = _unwrap_variadic_arg_type(atype)
        var adef = _normalize_golden_default(
            img.format_param_expr(a.default_expr), atype
        )
        if adef.byte_length() > 0:
            args_with_default += 1
        out.write('{"convention":')
        _write_json_str(out, String(_arg_convention_str(a.convention)))
        out.write(',"default":')
        _write_json_str(out, adef)
        out.write(',"name":')
        _write_json_str(out, aname)
        out.write(',"passing_kind":')
        _write_json_str(out, String(_arg_passing_kind(a.flags)))
        out.write(',"type":')
        _write_json_str(out, atype)
        out.write("}")
    out.write("]")


def _write_sig_params(
    mut out: String,
    img: FrozenBaseImage,
    params: Span[FlatParamRecord, _],
    include_private: Bool,
):
    var pbuf = String("")
    var emitted = 0
    var prev_inferred = False
    var prev_posonly = False
    var emitted_kw_sep = False
    for i in range(len(params)):
        var p = params[i]
        var pname = String(img.get_str(p.name_sym))
        var pt = img.format_type(p.type_id)
        if not include_private and _is_synthetic_param(
            pname, pt, p.flags
        ):
            continue
        var is_inf = (p.flags & PARAM_SPEC_INFERRED) != 0
        var is_pos = (p.flags & _PARAM_SPEC_POSONLY) != 0
        var is_kw = (p.flags & PARAM_SPEC_KWONLY) != 0
        var is_var = (p.flags & PARAM_SPEC_VARIADIC) != 0
        if prev_inferred and not is_inf:
            if emitted > 0:
                pbuf.write(", ")
            pbuf.write("//")
            emitted += 1
        if prev_posonly and not is_pos:
            if emitted > 0:
                pbuf.write(", ")
            pbuf.write("/")
            emitted += 1
        if is_kw and not emitted_kw_sep:
            if emitted > 0:
                pbuf.write(", ")
            pbuf.write("*")
            emitted += 1
            emitted_kw_sep = True
        if emitted > 0:
            pbuf.write(", ")
        emitted += 1
        if is_var and not pname.startswith("*"):
            pname = String("*", pname)
        pbuf.write(pname)
        if pt.byte_length() > 0:
            pbuf.write(": ", pt)
        var pd = _normalize_golden_default(
            img.format_param_expr(p.default_expr), pt
        )
        if pd.byte_length() > 0:
            pbuf.write(" = ", pd)
        prev_inferred = is_inf
        prev_posonly = is_pos
    if prev_inferred:
        if emitted > 0:
            pbuf.write(", ")
        pbuf.write("//")
    elif prev_posonly:
        if emitted > 0:
            pbuf.write(", ")
        pbuf.write("/")
    if emitted > 0:
        out.write("[", pbuf, "]")


def _format_fn_signature(
    img: FrozenBaseImage,
    d: FlatDeclRecord,
    name: String,
    params: Span[FlatParamRecord, _],
    args: Span[FlatArgRecord, _],
    ret_type: String,
    raises: Bool,
    constraints: String,
    include_private: Bool = False,
) -> String:
    _ = raises  # `mojo doc` golden signature strings omit top-level `raises`.
    var out = String("def ", name)
    _write_sig_params(out, img, params, include_private)
    out.write("(")
    var init_out_self_idx = -1
    if name == "__init__":
        for i in range(len(args)):
            if (args[i].flags & ARG_SPEC_SELF) != 0 and _arg_convention_str(
                args[i].convention
            ) == "out":
                init_out_self_idx = i
                break
    var emitted = 0
    if init_out_self_idx >= 0:
        var s_at = img.format_type(args[init_out_self_idx].type_id)
        out.write("out self")
        if s_at.byte_length() > 0 and s_at != "Self":
            out.write(": ", s_at)
        emitted = 1
    var prev_posonly = False
    var emitted_kw_sep = False
    for i in range(len(args)):
        if i == init_out_self_idx:
            continue
        var a = args[i]
        var is_pos = (a.flags & ARG_SPEC_POSONLY) != 0
        var is_kw = (a.flags & ARG_SPEC_KWONLY) != 0
        var is_var = (a.flags & ARG_SPEC_VARIADIC) != 0
        if prev_posonly and not is_pos:
            if emitted > 0:
                out.write(", ")
            out.write("/")
            emitted += 1
        if is_kw and not emitted_kw_sep:
            if emitted > 0:
                out.write(", ")
            out.write("*")
            emitted += 1
            emitted_kw_sep = True
        if emitted > 0:
            out.write(", ")
        emitted += 1
        var conv = _arg_convention_str(a.convention)
        if conv != "imm":
            out.write(conv, " ")
        var aname = String(img.get_str(a.name_sym))
        var at = img.format_type(a.type_id)
        if is_var:
            if not aname.startswith("*"):
                var star_pfx = "**" if (a.flags & _ARG_SPEC_KW_VARIADIC) != 0 else "*"
                aname = String(star_pfx, aname)
            at = _unwrap_variadic_arg_type(at)
        out.write(aname)
        var is_self = (a.flags & ARG_SPEC_SELF) != 0 or aname == "self"
        if at.byte_length() > 0 and not (is_self and at == "Self"):
            out.write(": ", at)
        var ad = _normalize_golden_default(
            img.format_param_expr(a.default_expr), at
        )
        if ad.byte_length() > 0:
            out.write(" = ", ad)
        prev_posonly = is_pos
    if prev_posonly:
        if emitted > 0:
            out.write(", ")
        out.write("/")
    out.write(")")
    if ret_type.byte_length() > 0 and not (
        init_out_self_idx >= 0 and ret_type == "Self"
    ):
        out.write(" -> ", ret_type)
    if constraints.byte_length() > 0:
        out.write(" where ", constraints)
    return out^


def _format_struct_signature(
    img: FrozenBaseImage,
    name: String,
    params: Span[FlatParamRecord, _],
    constraints: String,
    include_private: Bool = False,
) -> String:
    var out = String("struct ", name)
    _write_sig_params(out, img, params, include_private)
    if constraints.byte_length() > 0:
        out.write(" where ", constraints)
    return out^


# ===-----------------------------------------------------------------------===#
# Main exporter
# ===-----------------------------------------------------------------------===#


struct _PkgRec(Copyable, Movable):
    var name: String
    var parent: String
    var modules: List[String]
    var packages: List[String]

    def __init__(out self, name: String, parent: String):
        self.name = name
        self.parent = parent
        self.modules = List[String]()
        self.packages = List[String]()


struct _ModRec(Copyable, Movable):
    var name: String
    var package: String
    var structs: List[String]
    var traits: List[String]
    var functions: List[String]
    var aliases: List[String]

    def __init__(out self, name: String, package: String):
        self.name = name
        self.package = package
        self.structs = List[String]()
        self.traits = List[String]()
        self.functions = List[String]()
        self.aliases = List[String]()


struct _FieldFlatRec(Copyable, Movable):
    var name: String
    var owner: String
    var owner_kind: String
    var index: Int
    var type_str: String

    def __init__(
        out self,
        name: String,
        owner: String,
        owner_kind: String,
        index: Int,
        type_str: String,
    ):
        self.name = name
        self.owner = owner
        self.owner_kind = owner_kind
        self.index = index
        self.type_str = type_str


def _owner_kind_str(
    img: FrozenBaseImage, d: FlatDeclRecord
) -> StaticString:
    if d.parent_decl != INVALID_RAW_ID:
        if case .some(p) = img.decl_record(d.parent_decl):
            if (
                p.kind == CoreDeclKind.STRUCT.code
                or p.kind == CoreDeclKind.ENUM.code
                or p.kind == CoreDeclKind.UNION.code
            ):
                return "struct"
            if p.kind == CoreDeclKind.TRAIT.code:
                return "trait"
    return "module"


def _owner_fq(
    img: FrozenBaseImage,
    d: FlatDeclRecord,
    mod_fqs: List[String],
    decl_fqs: List[String],
) -> String:
    if d.parent_decl != INVALID_RAW_ID and Int(d.parent_decl) < len(decl_fqs):
        var pfq = decl_fqs[Int(d.parent_decl)]
        if pfq.byte_length() > 0:
            return pfq
    if d.module_id != INVALID_RAW_ID and Int(d.module_id) < len(mod_fqs):
        return mod_fqs[Int(d.module_id)]
    return String("")


def dump_base_image_golden_json(
    img: FrozenBaseImage,
    source: String = "",
    mojo_version: String = "",
    doc_version: String = "",
    include_private: Bool = False,
) -> String:
    """Serialize `img` into canonical `mojodoc_golden.py` v1 JSON."""
    var mods_span = img.modules()
    var decls_span = img.decls()

    # Pass 1: resolve module qualified names.
    var mod_fqs = List[String](capacity=len(mods_span))
    for i in range(len(mods_span)):
        var m = mods_span[i]
        var q = String("")
        if m.qualified_name_sym != INVALID_RAW_ID:
            q = String(img.get_str(m.qualified_name_sym))
        if q.byte_length() == 0 and m.name_sym != INVALID_RAW_ID:
            q = String(img.get_str(m.name_sym))
        mod_fqs.append(q^)

    # Pass 2: resolve declaration qualified names (two passes handle parent_decl ordering).
    var decl_fqs = List[String](capacity=len(decls_span))
    for _ in range(len(decls_span)):
        decl_fqs.append(String(""))
    for _pass in range(2):
        for i in range(len(decls_span)):
            var resolved_fq = _decl_fq_resolved(
                img, decls_span[i], mod_fqs, decl_fqs
            )
            decl_fqs[i] = resolved_fq^

    # Pass 3: collect packages, modules, structs, traits, fn groups, aliases, fields.
    var pkg_keys = List[String]()
    var pkg_map = Dict[String, Int]()
    var pkgs = List[_PkgRec]()

    var mod_keys = List[String]()
    var mod_map = Dict[String, Int]()
    var mods = List[_ModRec]()

    var struct_keys = List[String]()
    var struct_ids = List[Int]()

    var trait_keys = List[String]()
    var trait_ids = List[Int]()

    var fn_group_keys = List[String]()
    var fn_group_map = Dict[String, Int]()
    var fn_groups = List[List[Int]]()

    var alias_keys = List[String]()
    var alias_ids = List[Int]()

    var field_keys = List[String]()
    var field_recs = List[_FieldFlatRec]()
    var field_seen = Dict[String, Bool]()

    var root_package = String("")

    # Track ALL package names (incl. private) so package entries never leak into `modules`.
    var all_pkg_names = Dict[String, Bool]()
    for i in range(len(decls_span)):
        var d = decls_span[i]
        if d.kind == CoreDeclKind.PACKAGE.code:
            var fq = decl_fqs[i]
            if fq.byte_length() == 0:
                continue
            all_pkg_names[fq] = True
            if not include_private and _is_private_fq(fq):
                continue
            var name = String(img.get_str(d.name_sym))
            var parent = _parent_prefix(fq)
            if root_package.byte_length() == 0 and parent.byte_length() == 0:
                root_package = fq
            if not pkg_map.find(fq):
                pkg_map[fq] = len(pkgs)
                pkg_keys.append(fq)
                pkgs.append(_PkgRec(name, parent))

    # Also treat any strict prefix of a module name as a package.
    for i in range(len(mods_span)):
        var mfq = mod_fqs[i]
        if mfq.byte_length() == 0:
            continue
        var cur = _parent_prefix(mfq)
        while cur.byte_length() > 0:
            all_pkg_names[cur] = True
            cur = _parent_prefix(cur)

    # Register non-package modules and ensure public parent packages exist.
    for i in range(len(mods_span)):
        var m = mods_span[i]
        var mfq = mod_fqs[i]
        if mfq.byte_length() == 0:
            continue
        if all_pkg_names.find(mfq):
            continue
        if not include_private and _is_private_fq(mfq):
            continue
        var mname = String(img.get_str(m.name_sym))
        var mpkg = _parent_prefix(mfq)
        if not mod_map.find(mfq):
            mod_map[mfq] = len(mods)
            mod_keys.append(mfq)
            mods.append(_ModRec(mname, mpkg))
        if mpkg.byte_length() > 0:
            var cur = mpkg
            while cur.byte_length() > 0:
                var par = _parent_prefix(cur)
                if not pkg_map.find(cur):
                    var pname = cur
                    if par.byte_length() > 0 and cur.byte_length() > par.byte_length() + 1:
                        var cb = cur.as_bytes()
                        pname = String()
                        pname.write(
                            StringSpan(
                                unsafe_from_utf8=cb[par.byte_length() + 1 : len(cb)]
                            )
                        )
                    pkg_map[cur] = len(pkgs)
                    pkg_keys.append(cur)
                    pkgs.append(_PkgRec(pname, par))
                if root_package.byte_length() == 0 and par.byte_length() == 0:
                    root_package = cur
                cur = par

    # Link packages -> direct child packages and modules.
    for i in range(len(pkgs)):
        if pkgs[i].parent.byte_length() > 0:
            if case .some(pidx) = pkg_map.find(pkgs[i].parent):
                pkgs[pidx].packages.append(pkg_keys[i])
    for i in range(len(mods)):
        if mods[i].package.byte_length() > 0:
            if case .some(pidx) = pkg_map.find(mods[i].package):
                pkgs[pidx].modules.append(mod_keys[i])

    # Track enum/union decls so their variant FIELD children aren't emitted as struct fields.
    var enum_union_fqs = Dict[String, Bool]()
    for i in range(len(decls_span)):
        var d = decls_span[i]
        if (
            d.kind == CoreDeclKind.ENUM.code
            or d.kind == CoreDeclKind.UNION.code
        ):
            var fq = decl_fqs[i]
            if fq.byte_length() > 0:
                enum_union_fqs[fq] = True

    # Classify non-package/module decls.
    var struct_fields_map = Dict[String, List[Int]]()

    for i in range(len(decls_span)):
        var d = decls_span[i]
        var fq = decl_fqs[i]
        if fq.byte_length() == 0:
            continue
        if not include_private and (
            _is_private_fq(fq) or (d.flags & _DECL_FLAG_SYNTHETIC) != 0
        ):
            continue
        var owner = _owner_fq(img, d, mod_fqs, decl_fqs)
        if (
            d.kind == CoreDeclKind.STRUCT.code
            or d.kind == CoreDeclKind.ENUM.code
            or d.kind == CoreDeclKind.UNION.code
        ):
            struct_keys.append(fq)
            struct_ids.append(i)
            if case .some(midx) = mod_map.find(owner):
                mods[midx].structs.append(fq)
            var f_idxs = List[Int]()
            if d.kind == CoreDeclKind.STRUCT.code:
                var fs = img.decl_fields(d.decl_id)
                for fi in range(len(fs)):
                    var fname = String(img.get_str(fs[fi].name_sym))
                    if not include_private and (
                        _is_private_segment(fname)
                        or (fs[fi].flags & _DECL_FLAG_SYNTHETIC) != 0
                    ):
                        continue
                    var ftype = img.format_type(fs[fi].type_id)
                    var ffq = _join_fq(fq, fname)
                    if not field_seen.find(ffq):
                        field_seen[ffq] = True
                        var ridx = len(field_recs)
                        field_keys.append(ffq)
                        field_recs.append(
                            _FieldFlatRec(fname, fq, "struct", len(f_idxs), ftype)
                        )
                        f_idxs.append(ridx)
            struct_fields_map[fq] = f_idxs^
        elif d.kind == CoreDeclKind.TRAIT.code:
            trait_keys.append(fq)
            trait_ids.append(i)
            if case .some(midx) = mod_map.find(owner):
                mods[midx].traits.append(fq)
            var fs = img.decl_fields(d.decl_id)
            var f_idxs = List[Int]()
            for fi in range(len(fs)):
                var fname = String(img.get_str(fs[fi].name_sym))
                if not include_private and (
                    _is_private_segment(fname)
                    or (fs[fi].flags & _DECL_FLAG_SYNTHETIC) != 0
                ):
                    continue
                var ftype = img.format_type(fs[fi].type_id)
                var ffq = _join_fq(fq, fname)
                if not field_seen.find(ffq):
                    field_seen[ffq] = True
                    var ridx = len(field_recs)
                    field_keys.append(ffq)
                    field_recs.append(
                        _FieldFlatRec(fname, fq, "trait", len(f_idxs), ftype)
                    )
                    f_idxs.append(ridx)
            struct_fields_map[fq] = f_idxs^
        elif d.kind == CoreDeclKind.FN.code:
            if case .some(gidx) = fn_group_map.find(fq):
                fn_groups[gidx].append(i)
            else:
                var gidx = len(fn_groups)
                fn_group_map[fq] = gidx
                fn_group_keys.append(fq)
                var grp = List[Int]()
                grp.append(i)
                fn_groups.append(grp^)
            if case .some(midx) = mod_map.find(owner):
                mods[midx].functions.append(fq)
        elif d.kind == CoreDeclKind.ALIAS.code:
            alias_keys.append(fq)
            alias_ids.append(i)
            if case .some(midx) = mod_map.find(owner):
                mods[midx].aliases.append(fq)
        elif d.kind == CoreDeclKind.FIELD.code:
            if enum_union_fqs.find(owner):
                continue
            if not field_seen.find(fq):
                var fname = String(img.get_str(d.name_sym))
                var ok = String(_owner_kind_str(img, d))
                var ftype = img.format_type(d.type_id)
                var idx = 0
                if case .some(ref existing) = struct_fields_map.find(owner):
                    idx = len(existing)
                    var cp = existing.copy()
                    var ridx = len(field_recs)
                    field_seen[fq] = True
                    field_keys.append(fq)
                    field_recs.append(_FieldFlatRec(fname, owner, ok, idx, ftype))
                    cp.append(ridx)
                    struct_fields_map[owner] = cp^
                else:
                    var ridx = len(field_recs)
                    field_seen[fq] = True
                    field_keys.append(fq)
                    field_recs.append(_FieldFlatRec(fname, owner, ok, idx, ftype))
                    var lst = List[Int]()
                    lst.append(ridx)
                    struct_fields_map[owner] = lst^

    # Map owner -> sorted member fn/alias refs for structs & traits.
    var owner_fns = Dict[String, List[String]]()
    var owner_aliases = Dict[String, List[String]]()
    for gi in range(len(fn_group_keys)):
        var fq = fn_group_keys[gi]
        var first_d = decls_span[fn_groups[gi][0]]
        var owner = _owner_fq(img, first_d, mod_fqs, decl_fqs)
        if case .some(ref existing) = owner_fns.find(owner):
            var cp = existing.copy()
            cp.append(fq)
            owner_fns[owner] = cp^
        else:
            var lst = List[String]()
            lst.append(fq)
            owner_fns[owner] = lst^
    for ai in range(len(alias_keys)):
        var fq = alias_keys[ai]
        var d = decls_span[alias_ids[ai]]
        var owner = _owner_fq(img, d, mod_fqs, decl_fqs)
        if case .some(ref existing) = owner_aliases.find(owner):
            var cp = existing.copy()
            cp.append(fq)
            owner_aliases[owner] = cp^
        else:
            var lst = List[String]()
            lst.append(fq)
            owner_aliases[owner] = lst^

    # Render each section into strings so stats can be tallied accurately before header emission.
    var total_params = 0
    var params_with_default = 0
    var total_args = 0
    var args_with_default = 0
    var total_fns = 0
    var overloaded_groups = 0
    var raising_fns = 0
    var constrained_fns = 0
    var constrained_structs = 0
    var struct_conformances = 0
    var conditional_conformances = 0
    var trait_parents = 0

    # Packages JSON
    var pkg_order = List[Int](capacity=len(pkg_keys))
    for i in range(len(pkg_keys)):
        pkg_order.append(i)
    _sort_indices_by_key(pkg_order, pkg_keys)
    var packages_json = String("{")
    for k in range(len(pkg_order)):
        if k > 0:
            packages_json.write(",")
        var i = pkg_order[k]
        _dedup_sorted_strings(pkgs[i].modules)
        _dedup_sorted_strings(pkgs[i].packages)
        _write_json_str(packages_json, pkg_keys[i])
        packages_json.write(':{"modules":')
        _write_json_str_list(packages_json, pkgs[i].modules)
        packages_json.write(',"name":')
        _write_json_str(packages_json, pkgs[i].name)
        packages_json.write(',"packages":')
        _write_json_str_list(packages_json, pkgs[i].packages)
        packages_json.write(',"parent":')
        _write_json_str(packages_json, pkgs[i].parent)
        packages_json.write("}")
    packages_json.write("}")

    # Modules JSON
    var mod_order = List[Int](capacity=len(mod_keys))
    for i in range(len(mod_keys)):
        mod_order.append(i)
    _sort_indices_by_key(mod_order, mod_keys)
    var modules_json = String("{")
    for k in range(len(mod_order)):
        if k > 0:
            modules_json.write(",")
        var i = mod_order[k]
        _dedup_sorted_strings(mods[i].aliases)
        _dedup_sorted_strings(mods[i].functions)
        _dedup_sorted_strings(mods[i].structs)
        _dedup_sorted_strings(mods[i].traits)
        _write_json_str(modules_json, mod_keys[i])
        modules_json.write(':{"aliases":')
        _write_json_str_list(modules_json, mods[i].aliases)
        modules_json.write(',"functions":')
        _write_json_str_list(modules_json, mods[i].functions)
        modules_json.write(',"name":')
        _write_json_str(modules_json, mods[i].name)
        modules_json.write(',"package":')
        _write_json_str(modules_json, mods[i].package)
        modules_json.write(',"structs":')
        _write_json_str_list(modules_json, mods[i].structs)
        modules_json.write(',"traits":')
        _write_json_str_list(modules_json, mods[i].traits)
        modules_json.write("}")
    modules_json.write("}")

    # Structs JSON
    var struct_order = List[Int](capacity=len(struct_keys))
    for i in range(len(struct_keys)):
        struct_order.append(i)
    _sort_indices_by_key(struct_order, struct_keys)
    var structs_json = String("{")
    for k in range(len(struct_order)):
        if k > 0:
            structs_json.write(",")
        var i = struct_order[k]
        var fq = struct_keys[i]
        var d = decls_span[struct_ids[i]]
        var name = String(img.get_str(d.name_sym))
        var mod_name = String("")
        if d.module_id != INVALID_RAW_ID and Int(d.module_id) < len(mod_fqs):
            mod_name = mod_fqs[Int(d.module_id)]
        var params = img.decl_params(d.decl_id)
        var cons_str = _format_constraints_list(
            img, img.decl_constraints(d.decl_id)
        )
        if cons_str.byte_length() > 0:
            constrained_structs += 1
        var pts = _collect_parent_traits(img, d, decl_fqs)
        struct_conformances += len(pts)
        for pi in range(len(pts)):
            if pts[pi].condition.byte_length() > 0:
                conditional_conformances += 1
        var sig = _format_struct_signature(
            img, name, params, cons_str, include_private
        )
        var fn_refs = List[String]()
        if case .some(ref fns) = owner_fns.find(fq):
            fn_refs = fns.copy()
            _dedup_sorted_strings(fn_refs)
        var al_refs = List[String]()
        if case .some(ref als) = owner_aliases.find(fq):
            al_refs = als.copy()
            _dedup_sorted_strings(al_refs)

        var dep_s = String("")
        var since_s = String("")
        if case .some(dm) = img.decl_meta(d.decl_id):
            if dm.deprecated_sym != INVALID_RAW_ID:
                dep_s = String(img.get_str(dm.deprecated_sym))
            if dm.since_version_sym != INVALID_RAW_ID:
                since_s = String(img.get_str(dm.since_version_sym))
        _write_json_str(structs_json, fq)
        structs_json.write(':{"aliases":')
        _write_json_str_list(structs_json, al_refs)
        structs_json.write(',"constraints":')
        _write_json_str(structs_json, cons_str)
        structs_json.write(',"convention":')
        _write_json_str(structs_json, String(_struct_convention(d.flags)))
        structs_json.write(',"deprecated":')
        _write_json_str(structs_json, dep_s)
        structs_json.write(',"fields":[')
        if case .some(ref fidxs) = struct_fields_map.find(fq):
            for fi in range(len(fidxs)):
                if fi > 0:
                    structs_json.write(",")
                ref fr = field_recs[fidxs[fi]]
                structs_json.write('{"name":')
                _write_json_str(structs_json, fr.name)
                structs_json.write(',"type":')
                _write_json_str(structs_json, fr.type_str)
                structs_json.write("}")
        structs_json.write('],"functions":')
        _write_json_str_list(structs_json, fn_refs)
        structs_json.write(',"is_stability_tracked":')
        structs_json.write(
            "true" if (d.flags & _DECL_FLAG_STABILITY_TRACKED) != 0 else "false"
        )
        structs_json.write(',"is_stable":')
        structs_json.write(
            "true" if (d.flags & _DECL_FLAG_STABLE) != 0 else "false"
        )
        structs_json.write(',"module":')
        _write_json_str(structs_json, mod_name)
        structs_json.write(',"name":')
        _write_json_str(structs_json, name)
        structs_json.write(',"parameters":')
        _write_params_json(
            structs_json,
            img,
            params,
            decl_fqs,
            total_params,
            params_with_default,
            include_private,
        )
        structs_json.write(',"parent_traits":')
        _write_parent_traits_json(structs_json, pts)
        structs_json.write(',"signature":')
        _write_json_str(structs_json, sig)
        structs_json.write(',"since_version":')
        _write_json_str(structs_json, since_s)
        structs_json.write("}")
    structs_json.write("}")

    # Traits JSON
    var trait_order = List[Int](capacity=len(trait_keys))
    for i in range(len(trait_keys)):
        trait_order.append(i)
    _sort_indices_by_key(trait_order, trait_keys)
    var traits_json = String("{")
    for k in range(len(trait_order)):
        if k > 0:
            traits_json.write(",")
        var i = trait_order[k]
        var fq = trait_keys[i]
        var d = decls_span[trait_ids[i]]
        var name = String(img.get_str(d.name_sym))
        var mod_name = String("")
        if d.module_id != INVALID_RAW_ID and Int(d.module_id) < len(mod_fqs):
            mod_name = mod_fqs[Int(d.module_id)]
        var pts = _collect_parent_traits(img, d, decl_fqs)
        trait_parents += len(pts)
        var fn_refs = List[String]()
        if case .some(ref fns) = owner_fns.find(fq):
            fn_refs = fns.copy()
            _dedup_sorted_strings(fn_refs)
        var al_refs = List[String]()
        if case .some(ref als) = owner_aliases.find(fq):
            al_refs = als.copy()
            _dedup_sorted_strings(al_refs)

        var dep_s = String("")
        var since_s = String("")
        if case .some(dm) = img.decl_meta(d.decl_id):
            if dm.deprecated_sym != INVALID_RAW_ID:
                dep_s = String(img.get_str(dm.deprecated_sym))
            if dm.since_version_sym != INVALID_RAW_ID:
                since_s = String(img.get_str(dm.since_version_sym))
        _write_json_str(traits_json, fq)
        traits_json.write(':{"aliases":')
        _write_json_str_list(traits_json, al_refs)
        traits_json.write(',"deprecated":')
        _write_json_str(traits_json, dep_s)
        traits_json.write(',"fields":[')
        if case .some(ref fidxs) = struct_fields_map.find(fq):
            for fi in range(len(fidxs)):
                if fi > 0:
                    traits_json.write(",")
                ref fr = field_recs[fidxs[fi]]
                traits_json.write('{"name":')
                _write_json_str(traits_json, fr.name)
                traits_json.write(',"type":')
                _write_json_str(traits_json, fr.type_str)
                traits_json.write("}")
        traits_json.write('],"functions":')
        _write_json_str_list(traits_json, fn_refs)
        traits_json.write(',"is_stability_tracked":')
        traits_json.write(
            "true" if (d.flags & _DECL_FLAG_STABILITY_TRACKED) != 0 else "false"
        )
        traits_json.write(',"is_stable":')
        traits_json.write(
            "true" if (d.flags & _DECL_FLAG_STABLE) != 0 else "false"
        )
        traits_json.write(',"module":')
        _write_json_str(traits_json, mod_name)
        traits_json.write(',"name":')
        _write_json_str(traits_json, name)
        traits_json.write(',"parent_traits":')
        _write_parent_traits_json(traits_json, pts)
        traits_json.write(',"since_version":')
        _write_json_str(traits_json, since_s)
        traits_json.write("}")
    traits_json.write("}")

    # Functions JSON
    var fn_order = List[Int](capacity=len(fn_group_keys))
    for i in range(len(fn_group_keys)):
        fn_order.append(i)
    _sort_indices_by_key(fn_order, fn_group_keys)
    var functions_json = String("{")
    for k in range(len(fn_order)):
        if k > 0:
            functions_json.write(",")
        var gi = fn_order[k]
        var fq = fn_group_keys[gi]
        ref grp = fn_groups[gi]
        if len(grp) > 1:
            overloaded_groups += 1
        _write_json_str(functions_json, fq)
        functions_json.write(":[")
        var rendered_ovs = List[String](capacity=len(grp))
        for oi in range(len(grp)):
            total_fns += 1
            var d = decls_span[grp[oi]]
            var name = String(img.get_str(d.name_sym))
            var owner = _owner_fq(img, d, mod_fqs, decl_fqs)
            var ok = String(_owner_kind_str(img, d))
            var params = img.decl_params(d.decl_id)
            var args = img.decl_args(d.decl_id)
            var ret_type = img.format_type(d.return_type)
            if ret_type == "None":
                ret_type = String("")
            var raises = (d.flags & DECL_FLAG_RAISES) != 0
            if raises:
                raising_fns += 1
            var is_async = (d.flags & DECL_FLAG_ASYNC) != 0
            var is_static = (d.flags & DECL_FLAG_STATIC) != 0
            var is_implicit = (d.flags & DECL_FLAG_IMPLICIT) != 0
            var cons_str = _format_constraints_list(
                img, img.decl_constraints(d.decl_id)
            )
            if cons_str.byte_length() > 0:
                constrained_fns += 1
            var sig = _format_fn_signature(
                img,
                d,
                name,
                params,
                args,
                ret_type,
                raises,
                cons_str,
                include_private,
            )
            var ov = String('{"args":')
            _write_args_json(
                ov, img, args, total_args, args_with_default
            )
            ov.write(',"constraints":')
            _write_json_str(ov, cons_str)
            var dep_s = String("")
            var since_s = String("")
            if case .some(dm) = img.decl_meta(d.decl_id):
                if dm.deprecated_sym != INVALID_RAW_ID:
                    dep_s = String(img.get_str(dm.deprecated_sym))
                if dm.since_version_sym != INVALID_RAW_ID:
                    since_s = String(img.get_str(dm.since_version_sym))
            ov.write(',"deprecated":')
            _write_json_str(ov, dep_s)
            ov.write(',"has_default_implementation":')
            ov.write(
                "true"
                if (d.flags & DECL_FLAG_DEFAULTED_TRAIT_FN) != 0
                else "false"
            )
            ov.write(',"is_async":')
            ov.write("true" if is_async else "false")
            ov.write(',"is_implicit_conversion":')
            ov.write("true" if is_implicit else "false")
            ov.write(',"is_stability_tracked":')
            ov.write(
                "true"
                if (d.flags & _DECL_FLAG_STABILITY_TRACKED) != 0
                else "false"
            )
            ov.write(',"is_stable":')
            ov.write(
                "true" if (d.flags & _DECL_FLAG_STABLE) != 0 else "false"
            )
            ov.write(',"is_static":')
            ov.write("true" if is_static else "false")
            ov.write(',"name":')
            _write_json_str(ov, name)
            ov.write(',"owner":')
            _write_json_str(ov, owner)
            ov.write(',"owner_kind":')
            _write_json_str(ov, ok)
            ov.write(',"parameters":')
            _write_params_json(
                ov,
                img,
                params,
                decl_fqs,
                total_params,
                params_with_default,
                include_private,
            )
            ov.write(',"raises":')
            ov.write("true" if raises else "false")
            ov.write(',"return_type":')
            _write_json_str(ov, ret_type)
            ov.write(',"signature":')
            _write_json_str(ov, sig)
            ov.write(',"since_version":')
            _write_json_str(ov, since_s)
            ov.write("}")
            rendered_ovs.append(ov^)
        _sort_strings(rendered_ovs)
        for oi in range(len(rendered_ovs)):
            if oi > 0:
                functions_json.write(",")
            functions_json.write(rendered_ovs[oi])
        functions_json.write("]")
    functions_json.write("}")

    # Aliases JSON
    var alias_order = List[Int](capacity=len(alias_keys))
    for i in range(len(alias_keys)):
        alias_order.append(i)
    _sort_indices_by_key(alias_order, alias_keys)
    var aliases_json = String("{")
    for k in range(len(alias_order)):
        if k > 0:
            aliases_json.write(",")
        var i = alias_order[k]
        var fq = alias_keys[i]
        var d = decls_span[alias_ids[i]]
        var name = String(img.get_str(d.name_sym))
        var owner = _owner_fq(img, d, mod_fqs, decl_fqs)
        var ok = String(_owner_kind_str(img, d))
        var params = img.decl_params(d.decl_id)
        var atype = img.format_type(d.type_id)
        var aval = img.format_param_expr(d.value_expr, quote_strings=False)
        if not include_private and aval.byte_length() > 0:
            atype = String("")
        var sig = String("comptime ", name)
        _write_sig_params(sig, img, params, include_private)
        var dep_s = String("")
        var since_s = String("")
        if case .some(dm) = img.decl_meta(d.decl_id):
            if dm.deprecated_sym != INVALID_RAW_ID:
                dep_s = String(img.get_str(dm.deprecated_sym))
            if dm.since_version_sym != INVALID_RAW_ID:
                since_s = String(img.get_str(dm.since_version_sym))
        _write_json_str(aliases_json, fq)
        aliases_json.write(':{"deprecated":')
        _write_json_str(aliases_json, dep_s)
        aliases_json.write(',"is_stability_tracked":')
        aliases_json.write(
            "true" if (d.flags & _DECL_FLAG_STABILITY_TRACKED) != 0 else "false"
        )
        aliases_json.write(',"is_stable":')
        aliases_json.write(
            "true" if (d.flags & _DECL_FLAG_STABLE) != 0 else "false"
        )
        aliases_json.write(',"name":')
        _write_json_str(aliases_json, name)
        aliases_json.write(',"owner":')
        _write_json_str(aliases_json, owner)
        aliases_json.write(',"owner_kind":')
        _write_json_str(aliases_json, ok)
        aliases_json.write(',"parameters":')
        _write_params_json(
            aliases_json,
            img,
            params,
            decl_fqs,
            total_params,
            params_with_default,
            include_private,
        )
        aliases_json.write(',"signature":')
        _write_json_str(aliases_json, sig)
        aliases_json.write(',"since_version":')
        _write_json_str(aliases_json, since_s)
        aliases_json.write(',"type":')
        _write_json_str(aliases_json, atype)
        aliases_json.write(',"value":')
        _write_json_str(aliases_json, aval)
        aliases_json.write("}")
    aliases_json.write("}")

    # Fields JSON
    var field_order = List[Int](capacity=len(field_keys))
    for i in range(len(field_keys)):
        field_order.append(i)
    _sort_indices_by_key(field_order, field_keys)
    var fields_json = String("{")
    for k in range(len(field_order)):
        if k > 0:
            fields_json.write(",")
        var i = field_order[k]
        ref fr = field_recs[i]
        _write_json_str(fields_json, field_keys[i])
        fields_json.write(':{"index":')
        fields_json.write(fr.index)
        fields_json.write(',"name":')
        _write_json_str(fields_json, fr.name)
        fields_json.write(',"owner":')
        _write_json_str(fields_json, fr.owner)
        fields_json.write(',"owner_kind":')
        _write_json_str(fields_json, fr.owner_kind)
        fields_json.write(',"type":')
        _write_json_str(fields_json, fr.type_str)
        fields_json.write("}")
    fields_json.write("}")

    # Final canonical envelope
    var out = String('{"aliases":')
    out.write(aliases_json)
    out.write(',"doc_version":')
    _write_json_str(out, doc_version)
    out.write(',"fields":')
    out.write(fields_json)
    out.write(',"functions":')
    out.write(functions_json)
    out.write(
        ',"generator":"mo_v4.mojoc_base.dump_golden","keep_docs":false,"modules":'
    )
    out.write(modules_json)
    out.write(',"mojo_version":')
    _write_json_str(out, mojo_version)
    out.write(',"packages":')
    out.write(packages_json)
    out.write(',"root_package":')
    _write_json_str(out, root_package)
    out.write(',"schema_version":')
    out.write(GOLDEN_SCHEMA_VERSION)
    out.write(',"source":')
    _write_json_str(out, source)
    out.write(',"stats":{"aliases":')
    out.write(len(alias_keys))
    out.write(',"args_with_default":')
    out.write(args_with_default)
    out.write(',"arguments":')
    out.write(total_args)
    out.write(',"conditional_conformances":')
    out.write(conditional_conformances)
    out.write(',"constrained_functions":')
    out.write(constrained_fns)
    out.write(',"constrained_structs":')
    out.write(constrained_structs)
    out.write(',"fields":')
    out.write(len(field_keys))
    out.write(',"function_groups":')
    out.write(len(fn_group_keys))
    out.write(',"functions":')
    out.write(total_fns)
    out.write(',"modules":')
    out.write(len(mod_keys))
    out.write(',"overloaded_groups":')
    out.write(overloaded_groups)
    out.write(',"packages":')
    out.write(len(pkg_keys))
    out.write(',"parameters":')
    out.write(total_params)
    out.write(',"params_with_default":')
    out.write(params_with_default)
    out.write(',"raising_functions":')
    out.write(raising_fns)
    out.write(',"struct_conformances":')
    out.write(struct_conformances)
    out.write(',"structs":')
    out.write(len(struct_keys))
    out.write(',"trait_parents":')
    out.write(trait_parents)
    out.write(',"traits":')
    out.write(len(trait_keys))
    out.write('},"structs":')
    out.write(structs_json)
    out.write(',"traits":')
    out.write(traits_json)
    out.write("}")
    return out^


def write_base_image_golden_json(
    img: FrozenBaseImage,
    out_path: String,
    source: String = "",
    mojo_version: String = "",
    doc_version: String = "",
    include_private: Bool = False,
) raises BaseImageError:
    """Dump canonical golden JSON for `img` and write atomically to `out_path`."""
    var json_text = dump_base_image_golden_json(
        img,
        source=source,
        mojo_version=mojo_version,
        doc_version=doc_version,
        include_private=include_private,
    )
    json_text.write("\n")
    try:
        atomic_write_file(out_path, json_text.as_bytes())
    except err:
        raise BaseImageError.from_mmap(err)
