"""Signature construction and struct layout synthesis for `mo_v4.sig`.

Builds unified `DeclSignature` and `StructLayout` models from either:
- `FrozenBaseImage` declarations (via zero-copy mmap records), or
- Source CST `ItemTree` / `HEADER` nodes parsed via `mo_v4.syntax.ast_views`.

# upstream: Mojo/lib/MojoParser/Signatures.cpp
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:StructDecorators
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisResult,
    DeclId,
    FileId,
    INVALID_RAW_ID,
    IndeterminateReason,
    StringInterner,
    TypeId,
)
from mo_v4.core_ir import (
    ARG_SPEC_IMPLICIT,
    ARG_SPEC_KWONLY,
    ARG_SPEC_POSONLY,
    ARG_SPEC_SELF,
    ARG_SPEC_VARIADIC,
    ArgConvention,
    CONSTRAINT_CONFORMS,
    CONSTRAINT_GE,
    CONSTRAINT_GT,
    CONSTRAINT_LE,
    CONSTRAINT_LT,
    CONSTRAINT_NE,
    CONSTRAINT_PROP,
    CoreDeclKind,
    DECL_FLAG_ASYNC,
    DECL_FLAG_COPYABLE,
    DECL_FLAG_IMPLICIT,
    DECL_FLAG_METHOD,
    DECL_FLAG_MOVABLE,
    DECL_FLAG_RAISES,
    DECL_FLAG_REGISTER_PASSABLE,
    DECL_FLAG_STATIC,
    FIELD_SPEC_COMPTIME,
    FIELD_SPEC_HAS_DEFAULT,
    FIELD_SPEC_IMPLICIT,
    FIELD_SPEC_PUBLIC,
    FIELD_SPEC_VAR,
    FlatConstraintRecord,
    FlatDeclRecord,
    PARAM_SPEC_IMPLICIT,
    PARAM_SPEC_INFERRED,
    PARAM_SPEC_KWONLY,
    PARAM_SPEC_ORIGIN_PARAM,
    PARAM_SPEC_VARIADIC,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.query_db import (
    QUERY_KIND_ITEM_TREE,
    QUERY_KIND_SIGNATURE,
    QUERY_KIND_USER_BASE,
    QueryKey,
)
from mo_v4.resolve import (
    ResolverContext,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_MODULE,
    SYMBOL_ORIGIN_SOURCE,
)
from mo_v4.sig.model import (
    ABI_C,
    ABI_MOJO,
    ACCESS_IMMUTABLE,
    ACCESS_MUTABLE,
    ACCESS_NONE_SPEC,
    ACCESS_STRING,
    AccessSig,
    ArgSig,
    CLOSURE_CONV_DEINIT,
    CLOSURE_CONV_IMM,
    CLOSURE_CONV_MUT,
    CLOSURE_CONV_NONE,
    ConformanceSummarySig,
    DeclSignature,
    FieldSig,
    FnTypeSig,
    NESTED_ORIGINS_READ_NONE,
    NESTED_ORIGINS_READ_ONLY,
    ParamSig,
    PassingKind,
    StructConvention,
    StructLayout,
    SynthesizedMethodKind,
    SynthesizedMethodSig,
    TraitBoundSig,
    VariadicKind,
    WhereClauseSig,
)
from mo_v4.sig.printer import (
    is_synthetic_param_sig,
    normalize_default_value,
    print_type_name,
)
from mo_v4.sig.where_parse import (
    parse_where_constraint_text,
)
from mo_v4.syntax import (
    AliasDef,
    EnumDef,
    FnDef,
    GreenArena,
    GreenHandle,
    ItemEntry,
    ItemKind,
    ItemTree,
    StructDef,
    SyntaxKind,
    TraitDef,
    UnionDef,
    VarDef,
)


# Upper bits on `CoreDecl.flags` / `ParamSpec.flags` stamped by `mo_v4.mojoc_base.lower`.
comptime _DECL_FLAG_STABILITY_TRACKED: UInt32 = UInt32(1 << 12)
comptime _DECL_FLAG_STABLE: UInt32 = UInt32(1 << 13)
comptime _DECL_FLAG_DEPRECATED: UInt32 = UInt32(1 << 14)
comptime _DECL_FLAG_SYNTHETIC: UInt32 = UInt32(1 << 15)
comptime _DECL_FLAG_REGISTER_PASSABLE_TRIVIAL: UInt32 = UInt32(1 << 16)
comptime _PARAM_SPEC_SYNTHETIC: UInt32 = UInt32(1 << 6)
comptime _PARAM_SPEC_POSONLY: UInt32 = UInt32(1 << 7)


# ===-----------------------------------------------------------------------===#
# Tiny byte/string utilities
# ===-----------------------------------------------------------------------===#


def _trim(s: StringSpan[_]) -> String:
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


def _starts_with(s: StringSpan[_], pfx: StaticString) -> Bool:
    var sb = s.as_bytes()
    var pb = pfx.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _contains(s: StringSpan[_], needle: StaticString) -> Bool:
    var sb = s.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(sb) < len(nb):
        return False
    for i in range(len(sb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if sb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _find_child(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> GreenHandle:
    if not node.is_node():
        return GreenHandle.INVALID
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == target:
            return ch
    return GreenHandle.INVALID


def _render_handle_text(arena: GreenArena, h: GreenHandle, mut out: String):
    if h.is_token():
        var k = arena.child_kind(h)
        if k == SyntaxKind.TOK_SKIPPED_BODY or k == SyntaxKind.TOK_EOF:
            return
        out.write(arena.token_text(h))
        return
    var n = arena.node_child_count(h)
    for i in range(n):
        _render_handle_text(arena, arena.node_child_at(h, i), out)


def _node_text(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    if h.is_valid():
        _render_handle_text(arena, h, out)
    return out^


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


# ===-----------------------------------------------------------------------===#
# Struct lifecycle / @fieldwise_init synthesis
# ===-----------------------------------------------------------------------===#


def _has_method_named(sig_names: List[String], target: StaticString) -> Bool:
    var tb = target.as_bytes()
    for i in range(len(sig_names)):
        if sig_names[i].as_bytes() == tb:
            return True
    return False


# upstream: Mojo/lib/MojoParser/StructEmitter.cpp:synthesizeFieldwiseInit
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp:synthesizeEmptyMoveOrCopyInit
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp:synthesizeEmptyDtor
def synthesize_struct_methods(mut layout: StructLayout):
    """Populate `layout.synthesized_methods` according to Mojo 1.3.0 struct rules.
    """
    layout.synthesized_methods.clear()
    if (
        layout.kind != CoreDeclKind.STRUCT
        and layout.kind != CoreDeclKind.ENUM
        and layout.kind != CoreDeclKind.UNION
    ):
        return

    # 1. `@fieldwise_init` (only for structs, never enums/unions).
    if (
        layout.kind == CoreDeclKind.STRUCT
        and layout.has_fieldwise_init_decorator
        and not layout.has_explicit_init
    ):
        var init_sig = DeclSignature(
            "__init__",
            CoreDeclKind.FN,
            layout.decl_id,
            layout.qualified_name,
            layout.name,
        )
        init_sig.is_method = True
        init_sig.is_init = True
        init_sig.is_synthetic = True
        init_sig.is_implicit_conversion = layout.fieldwise_init_implicit
        var is_rp = layout.convention != StructConvention.MEMORY_ONLY
        if not is_rp:
            init_sig.has_out_self_result = True
            init_sig.args.append(
                ArgSig(
                    "self",
                    "Self",
                    convention=ArgConvention.OUT,
                    passing_kind=PassingKind.IMPLICIT,
                    is_self=True,
                )
            )
        else:
            init_sig.return_type = String("Self")
        for i in range(len(layout.fields)):
            ref f = layout.fields[i]
            if f.is_comptime or f.is_synthetic:
                continue
            # StructEmitter.cpp:554-565: trivial fields are `imm`/`read`, others `var`.
            var conv = ArgConvention.VAR
            init_sig.args.append(
                ArgSig(
                    f.name,
                    f.type_name,
                    type_id=f.type_id,
                    default_expr=f.default_expr if f.has_default else "",
                    convention=conv,
                    passing_kind=PassingKind.POS_OR_KW,
                )
            )
        layout.synthesized_methods.append(
            SynthesizedMethodSig(
                SynthesizedMethodKind.FIELDWISE_INIT,
                init_sig^,
                layout.fieldwise_init_implicit,
            )
        )
    elif (
        layout.kind == CoreDeclKind.STRUCT
        and not layout.has_explicit_init
        and len(layout.fields) == 0
    ):
        var dinit = DeclSignature(
            "__init__",
            CoreDeclKind.FN,
            layout.decl_id,
            layout.qualified_name,
            layout.name,
        )
        dinit.is_method = True
        dinit.is_init = True
        dinit.is_synthetic = True
        if layout.convention == StructConvention.MEMORY_ONLY:
            dinit.has_out_self_result = True
            dinit.args.append(
                ArgSig(
                    "self",
                    "Self",
                    convention=ArgConvention.OUT,
                    passing_kind=PassingKind.IMPLICIT,
                    is_self=True,
                )
            )
        else:
            dinit.return_type = String("Self")
        layout.synthesized_methods.append(
            SynthesizedMethodSig(SynthesizedMethodKind.DEFAULT_INIT, dinit^)
        )

    # 2. `__copyinit__` synthesis for `Copyable` / `ImplicitlyCopyable` / `TrivialRegisterPassable`.
    var wants_copy = (
        layout.is_copyable
        or layout.convention == StructConvention.REGISTER_PASSABLE_TRIVIAL
        or layout.conforms_to("Copyable")
        or layout.conforms_to("ImplicitlyCopyable")
        or layout.conforms_to("TrivialRegisterPassable")
    )
    if wants_copy and not layout.has_explicit_copyinit:
        var copy_sig = DeclSignature(
            "__copyinit__",
            CoreDeclKind.FN,
            layout.decl_id,
            layout.qualified_name,
            layout.name,
        )
        copy_sig.is_method = True
        copy_sig.is_synthetic = True
        copy_sig.has_out_self_result = True
        copy_sig.args.append(
            ArgSig(
                "self",
                "Self",
                convention=ArgConvention.OUT,
                passing_kind=PassingKind.POS_ONLY,
                is_self=True,
            )
        )
        copy_sig.args.append(
            ArgSig(
                "copy",
                "Self",
                convention=ArgConvention.READ,
                passing_kind=PassingKind.KW_ONLY,
            )
        )
        layout.synthesized_methods.append(
            SynthesizedMethodSig(SynthesizedMethodKind.COPYINIT, copy_sig^)
        )

    # 3. `__moveinit__` synthesis for `Movable` / `TrivialRegisterPassable`.
    var wants_move = (
        layout.is_movable
        or layout.convention == StructConvention.REGISTER_PASSABLE_TRIVIAL
        or layout.conforms_to("Movable")
        or layout.conforms_to("TrivialRegisterPassable")
    )
    if wants_move and not layout.has_explicit_moveinit:
        var move_sig = DeclSignature(
            "__moveinit__",
            CoreDeclKind.FN,
            layout.decl_id,
            layout.qualified_name,
            layout.name,
        )
        move_sig.is_method = True
        move_sig.is_synthetic = True
        move_sig.has_out_self_result = True
        move_sig.args.append(
            ArgSig(
                "self",
                "Self",
                convention=ArgConvention.OUT,
                passing_kind=PassingKind.POS_ONLY,
                is_self=True,
            )
        )
        move_sig.args.append(
            ArgSig(
                "move",
                "Self",
                convention=ArgConvention.DEINIT,
                passing_kind=PassingKind.KW_ONLY,
            )
        )
        layout.synthesized_methods.append(
            SynthesizedMethodSig(SynthesizedMethodKind.MOVEINIT, move_sig^)
        )

    # 4. `__deinit__` synthesis (unless `@explicit_destroy` or explicitly defined).
    if not layout.is_explicit_destroy and not layout.has_explicit_deinit:
        var dtor_sig = DeclSignature(
            "__deinit__",
            CoreDeclKind.FN,
            layout.decl_id,
            layout.qualified_name,
            layout.name,
        )
        dtor_sig.is_method = True
        dtor_sig.is_synthetic = True
        dtor_sig.args.append(
            ArgSig(
                "self",
                "Self",
                convention=ArgConvention.DEINIT,
                passing_kind=PassingKind.POS_ONLY,
                is_self=True,
            )
        )
        layout.synthesized_methods.append(
            SynthesizedMethodSig(SynthesizedMethodKind.DEINIT, dtor_sig^)
        )


# ===-----------------------------------------------------------------------===#
# FrozenBaseImage builders
# ===-----------------------------------------------------------------------===#


def _param_passing_kind_from_flags(flags: UInt32) -> PassingKind:
    if (flags & PARAM_SPEC_IMPLICIT) != 0:
        return PassingKind.IMPLICIT
    if (flags & PARAM_SPEC_INFERRED) != 0:
        return PassingKind.INFERRED
    if (flags & PARAM_SPEC_KWONLY) != 0:
        return PassingKind.KW_ONLY
    if (flags & _PARAM_SPEC_POSONLY) != 0:
        return PassingKind.POS_ONLY
    return PassingKind.POS_OR_KW


def _arg_passing_kind_from_flags(flags: UInt8) -> PassingKind:
    if (flags & ARG_SPEC_IMPLICIT) != 0:
        return PassingKind.IMPLICIT
    if (flags & ARG_SPEC_KWONLY) != 0:
        return PassingKind.KW_ONLY
    if (flags & ARG_SPEC_POSONLY) != 0:
        return PassingKind.POS_ONLY
    return PassingKind.POS_OR_KW


def _struct_convention_from_flags(flags: UInt32) -> StructConvention:
    if (flags & _DECL_FLAG_REGISTER_PASSABLE_TRIVIAL) != 0:
        return StructConvention.REGISTER_PASSABLE_TRIVIAL
    if (flags & DECL_FLAG_REGISTER_PASSABLE) != 0:
        if (flags & DECL_FLAG_COPYABLE) != 0:
            return StructConvention.REGISTER_PASSABLE_TRIVIAL
        return StructConvention.REGISTER_PASSABLE
    return StructConvention.MEMORY_ONLY


def _base_decl_name(img: FrozenBaseImage, decl_raw: UInt32) -> String:
    if case .some(d) = img.decl_record(decl_raw):
        if d.name_sym != INVALID_RAW_ID:
            return String(img.get_str(d.name_sym))
    return String("")


def _base_decl_fq(img: FrozenBaseImage, d: FlatDeclRecord) -> String:
    if d.qualified_name_sym != INVALID_RAW_ID:
        var q = String(img.get_str(d.qualified_name_sym))
        if q.byte_length() > 0:
            return q^
    return String(img.get_str(d.name_sym))


def _base_format_constraint(
    img: FrozenBaseImage, c: FlatConstraintRecord
) -> WhereClauseSig:
    if c.kind == CONSTRAINT_CONFORMS:
        if (
            c.prop_expr != INVALID_RAW_ID
            and c.lhs_type == INVALID_RAW_ID
            and c.rhs_type == INVALID_RAW_ID
        ):
            var cond = img.format_param_expr(c.prop_expr, quote_strings=False)
            if cond.byte_length() > 0:
                return WhereClauseSig(cond)
        var lhs = print_type_name(img, c.lhs_type)
        if lhs.byte_length() == 0 and c.subject_decl != INVALID_RAW_ID:
            lhs = _base_decl_name(img, c.subject_decl)
        var rhs = print_type_name(img, c.rhs_type)
        if rhs.byte_length() == 0 and c.trait_decl != INVALID_RAW_ID:
            rhs = _base_decl_name(img, c.trait_decl)
        if lhs.byte_length() > 0 and rhs.byte_length() > 0:
            return WhereClauseSig(
                String("conforms_to(", lhs, ", ", rhs, ")"),
                "",
                True,
                lhs,
                rhs,
            )
        var txt = rhs if rhs.byte_length() > 0 else lhs
        return WhereClauseSig(txt)
    if c.kind == CONSTRAINT_PROP:
        return WhereClauseSig(
            img.format_param_expr(c.prop_expr, quote_strings=False)
        )
    var lhs = print_type_name(img, c.lhs_type)
    var rhs = print_type_name(img, c.rhs_type)
    if rhs.byte_length() == 0 and c.prop_expr != INVALID_RAW_ID:
        rhs = img.format_param_expr(c.prop_expr, quote_strings=True)
    var op = "=="
    if c.kind == CONSTRAINT_NE:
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
        return WhereClauseSig(String(t"{lhs} {op} {rhs}"))
    return WhereClauseSig(
        img.format_param_expr(c.prop_expr, quote_strings=True)
    )


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:populateRenderedParameters
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:getRenderedArguments
def build_decl_signature_from_base_image(
    img: FrozenBaseImage, decl_id: DeclId
) -> AnalysisResult[DeclSignature]:
    """Construct a `DeclSignature` from a `FrozenBaseImage` declaration record.
    """
    if not decl_id.is_valid():
        return AnalysisResult[DeclSignature].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var opt = img.decl_record(decl_id.raw)
    if not opt:
        return AnalysisResult[DeclSignature].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var d = opt.unsafe_value()
    var name = String(img.get_str(d.name_sym))
    var fq = _base_decl_fq(img, d)
    var owner = String("")
    var parent_is_enum_or_union = False
    if d.parent_decl != INVALID_RAW_ID:
        owner = _base_decl_name(img, d.parent_decl)
        if case .some(prec) = img.decl_record(d.parent_decl):
            parent_is_enum_or_union = (
                prec.kind == CoreDeclKind.ENUM.code
                or prec.kind == CoreDeclKind.UNION.code
            )
    var kind = CoreDeclKind(d.kind)
    var sig = DeclSignature(name, kind, decl_id, fq, owner)
    sig.is_static = (d.flags & DECL_FLAG_STATIC) != 0
    sig.is_async = (d.flags & DECL_FLAG_ASYNC) != 0
    sig.is_implicit_conversion = (d.flags & DECL_FLAG_IMPLICIT) != 0
    sig.is_method = (d.flags & DECL_FLAG_METHOD) != 0 or owner.byte_length() > 0
    sig.is_init = name == "__init__"
    sig.is_synthetic = (d.flags & _DECL_FLAG_SYNTHETIC) != 0
    sig.is_deprecated = (d.flags & _DECL_FLAG_DEPRECATED) != 0
    sig.is_stability_tracked = (d.flags & _DECL_FLAG_STABILITY_TRACKED) != 0
    sig.is_stable = (d.flags & _DECL_FLAG_STABLE) != 0
    if case .some(dm) = img.decl_meta(d.decl_id):
        if dm.deprecated_sym != INVALID_RAW_ID:
            sig.deprecated_message = String(img.get_str(dm.deprecated_sym))
            sig.is_deprecated = True
        if dm.replacement_sym != INVALID_RAW_ID:
            sig.deprecated_replacement = String(img.get_str(dm.replacement_sym))
        if dm.since_version_sym != INVALID_RAW_ID:
            sig.since_version = String(img.get_str(dm.since_version_sym))
    sig.raises = (d.flags & DECL_FLAG_RAISES) != 0
    if d.raises_type != INVALID_RAW_ID:
        sig.raises_type_id = TypeId(d.raises_type)
        sig.raises_type = print_type_name(img, d.raises_type)

    # Parameters
    var params = img.decl_params(d.decl_id)
    for i in range(len(params)):
        var p = params[i]
        var pname = String(img.get_str(p.name_sym))
        var ptype = print_type_name(img, p.type_id)
        var pdef = normalize_default_value(
            img.format_param_expr(p.default_expr, quote_strings=True), ptype
        )
        var pk = _param_passing_kind_from_flags(p.flags)
        var vk = (
            VariadicKind.POS_VARARG if (p.flags & PARAM_SPEC_VARIADIC)
            != 0 else VariadicKind.NONE
        )
        var is_synth = (p.flags & _PARAM_SPEC_SYNTHETIC) != 0
        var is_orig = (p.flags & PARAM_SPEC_ORIGIN_PARAM) != 0
        var ps = ParamSig(
            pname,
            ptype,
            TypeId(p.type_id),
            pdef,
            ArgConvention.READ,
            pk,
            vk,
            (p.flags & PARAM_SPEC_INFERRED) != 0,
            vk.is_variadic(),
            is_synth,
            is_orig,
        )
        # Filter implicit `AnyType` when more specific trait bounds exist.
        var pcs = img.param_constraints(p)
        var has_non_any = False
        var raw_bounds = List[TraitBoundSig]()
        for j in range(len(pcs)):
            var c = pcs[j]
            if c.kind == CONSTRAINT_CONFORMS:
                var tname = String("")
                var tpath = String("")
                if c.trait_decl != INVALID_RAW_ID:
                    tname = _base_decl_name(img, c.trait_decl)
                    if case .some(td) = img.decl_record(c.trait_decl):
                        tpath = _fq_to_doc_path(_base_decl_fq(img, td))
                if tname.byte_length() == 0:
                    tname = print_type_name(img, c.rhs_type)
                if tname != "AnyType":
                    has_non_any = True
                raw_bounds.append(
                    TraitBoundSig(
                        tname, tpath, TypeId(c.rhs_type), DeclId(c.trait_decl)
                    )
                )
        for j in range(len(raw_bounds)):
            if has_non_any and raw_bounds[j].name == "AnyType":
                continue
            ps.traits.append(raw_bounds[j].copy())
        if is_synthetic_param_sig(ps):
            ps.is_synthetic = True
        sig.params.append(ps^)

    # Aliases & fields
    if kind == CoreDeclKind.ALIAS:
        var aval = img.format_param_expr(d.value_expr, quote_strings=False)
        var atype = print_type_name(img, d.type_id)
        sig.alias_value = aval
        sig.alias_type = String("") if aval.byte_length() > 0 else atype
    elif kind == CoreDeclKind.FIELD or kind == CoreDeclKind.GLOBAL:
        sig.return_type_id = TypeId(d.type_id)
        sig.return_type = print_type_name(img, d.type_id)
        if parent_is_enum_or_union:
            sig.is_enum_case = True
            if (
                sig.return_type.byte_length() == 0
                or sig.return_type == "None"
            ):
                sig.return_type = owner.copy()
        if d.value_expr != INVALID_RAW_ID:
            sig.alias_value = img.format_param_expr(
                d.value_expr, quote_strings=True
            )
    else:
        # Args & return type
        var args = img.decl_args(d.decl_id)
        for i in range(len(args)):
            var a = args[i]
            var aname = String(img.get_str(a.name_sym))
            var atype = print_type_name(img, a.type_id)
            var adef = normalize_default_value(
                img.format_param_expr(a.default_expr, quote_strings=True), atype
            )
            var conv = ArgConvention(a.convention)
            var pk = _arg_passing_kind_from_flags(a.flags)
            var vk = (
                VariadicKind.POS_VARARG if (a.flags & ARG_SPEC_VARIADIC)
                != 0 else VariadicKind.NONE
            )
            var is_self = (a.flags & ARG_SPEC_SELF) != 0 or (
                sig.is_method
                and not sig.is_static
                and i == 0
                and aname == "self"
            )
            if sig.is_init and conv == ArgConvention.OUT and aname == "self":
                is_self = True
                sig.has_out_self_result = True
            sig.args.append(
                ArgSig(
                    aname,
                    atype,
                    TypeId(a.type_id),
                    adef,
                    conv,
                    "",
                    pk,
                    vk,
                    vk.is_variadic(),
                    is_self,
                    False,
                )
            )
        if d.return_type != INVALID_RAW_ID:
            sig.return_type_id = TypeId(d.return_type)
            sig.return_type = print_type_name(img, d.return_type)
            if sig.return_type == "None":
                sig.has_explicit_return = False

    # Where clauses
    var cs = img.decl_constraints(d.decl_id)
    for i in range(len(cs)):
        var wc = _base_format_constraint(img, cs[i])
        if wc.text.byte_length() > 0:
            sig.where_clauses.append(wc^)

    return AnalysisResult[DeclSignature].known(sig^)


# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
def build_struct_layout_from_base_image(
    img: FrozenBaseImage, decl_id: DeclId
) -> AnalysisResult[StructLayout]:
    """Construct a `StructLayout` with synthesized methods from a `FrozenBaseImage` decl.
    """
    if not decl_id.is_valid():
        return AnalysisResult[StructLayout].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var opt = img.decl_record(decl_id.raw)
    if not opt:
        return AnalysisResult[StructLayout].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var d = opt.unsafe_value()
    var kind = CoreDeclKind(d.kind)
    var name = String(img.get_str(d.name_sym))
    var fq = _base_decl_fq(img, d)
    var layout = StructLayout(name, kind, decl_id, fq)
    layout.convention = _struct_convention_from_flags(d.flags)
    layout.is_copyable = (d.flags & DECL_FLAG_COPYABLE) != 0
    layout.is_movable = (d.flags & DECL_FLAG_MOVABLE) != 0

    var sig_res = build_decl_signature_from_base_image(img, decl_id)
    if sig_res.is_known():
        var s = sig_res.value.value().copy()
        layout.params = s.params.copy()
        layout.where_clauses = s.where_clauses.copy()

    # Fields
    var fs = img.decl_fields(d.decl_id)
    for i in range(len(fs)):
        var f = fs[i]
        var fname = String(img.get_str(f.name_sym))
        var ftype = print_type_name(img, f.type_id)
        var fdef = normalize_default_value(
            img.format_param_expr(f.default_expr, quote_strings=True), ftype
        )
        layout.fields.append(
            FieldSig(
                fname,
                ftype,
                f.offset_index,
                TypeId(f.type_id),
                (f.flags & FIELD_SPEC_HAS_DEFAULT) != 0,
                fdef,
                (f.flags & FIELD_SPEC_VAR) != 0,
                (f.flags & FIELD_SPEC_COMPTIME) != 0,
                (f.flags & FIELD_SPEC_IMPLICIT) != 0,
                (f.flags & FIELD_SPEC_PUBLIC) != 0,
                (f.flags & _DECL_FLAG_SYNTHETIC) != 0,
            )
        )

    # Conformances
    var cfs = img.decl_conformances(d.decl_id)
    for i in range(len(cfs)):
        var cf = cfs[i]
        var tname = String("")
        var tpath = String("")
        if cf.trait_decl != INVALID_RAW_ID:
            tname = _base_decl_name(img, cf.trait_decl)
            if case .some(td) = img.decl_record(cf.trait_decl):
                tpath = _fq_to_doc_path(_base_decl_fq(img, td))
        if tname.byte_length() == 0:
            tname = print_type_name(img, cf.trait_type)
        var cond_str = String("")
        var ccs = img.conformance_constraints(cf)
        for j in range(len(ccs)):
            var part = _base_format_constraint(img, ccs[j])
            if part.text.byte_length() > 0:
                if cond_str.byte_length() > 0:
                    cond_str.write(" and ")
                cond_str.write(part.text)
        if tname == "Copyable" or tname == "ImplicitlyCopyable":
            layout.is_copyable = True
        if tname == "Movable":
            layout.is_movable = True
        if tname == "TrivialRegisterPassable":
            layout.convention = StructConvention.REGISTER_PASSABLE_TRIVIAL
            layout.is_copyable = True
            layout.is_movable = True
        elif (
            tname == "RegisterPassable"
            and layout.convention == StructConvention.MEMORY_ONLY
        ):
            layout.convention = StructConvention.REGISTER_PASSABLE
        layout.conformances.append(
            ConformanceSummarySig(tname, DeclId(cf.trait_decl), tpath, cond_str)
        )

    # Detect explicit lifecycle methods owned by this struct in the BaseImage.
    var all_decls = img.decls()
    for i in range(len(all_decls)):
        var cd = all_decls[i]
        if cd.parent_decl != d.decl_id or cd.kind != CoreDeclKind.FN.code:
            continue
        if (cd.flags & _DECL_FLAG_SYNTHETIC) != 0:
            continue
        var cname = String(img.get_str(cd.name_sym))
        if cname == "__init__":
            layout.has_explicit_init = True
        elif cname == "__copyinit__":
            layout.has_explicit_copyinit = True
        elif cname == "__moveinit__":
            layout.has_explicit_moveinit = True
        elif cname == "__deinit__" or cname == "__del__":
            layout.has_explicit_deinit = True

    synthesize_struct_methods(layout)
    return AnalysisResult[StructLayout].known(layout^)


# ===-----------------------------------------------------------------------===#
# Source CST / ItemTree header parsing (via `mo_v4.syntax.ast_views`)
# ===-----------------------------------------------------------------------===#


def _split_top_level(text: String, sep: UInt8) -> List[String]:
    var out = List[String]()
    var b = text.as_bytes()
    var n = len(b)
    var paren = 0
    var bracket = 0
    var brace = 0
    var start = 0
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_bytes(b, i)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while (
                i < n
                and b[i] != UInt8(ord("`"))
                and b[i] != UInt8(ord("\n"))
                and b[i] != UInt8(ord("\r"))
            ):
                i += 1
            if i < n and b[i] == UInt8(ord("`")):
                i += 1
            continue
        if c == UInt8(ord("(")):
            paren += 1
        elif c == UInt8(ord(")")) and paren > 0:
            paren -= 1
        elif c == UInt8(ord("[")):
            bracket += 1
        elif c == UInt8(ord("]")) and bracket > 0:
            bracket -= 1
        elif c == UInt8(ord("{")):
            brace += 1
        elif c == UInt8(ord("}")) and brace > 0:
            brace -= 1
        elif c == sep and paren == 0 and bracket == 0 and brace == 0:
            out.append(_trim(StringSpan(unsafe_from_utf8=b[start:i])))
            start = i + 1
        i += 1
    var tail = _trim(StringSpan(unsafe_from_utf8=b[start:n]))
    if tail.byte_length() > 0 or len(out) > 0:
        out.append(tail^)
    return out^


def _find_top_level_char(text: String, target: UInt8) -> Int:
    var b = text.as_bytes()
    var n = len(b)
    var paren = 0
    var bracket = 0
    var brace = 0
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_bytes(b, i)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while (
                i < n
                and b[i] != UInt8(ord("`"))
                and b[i] != UInt8(ord("\n"))
                and b[i] != UInt8(ord("\r"))
            ):
                i += 1
            if i < n and b[i] == UInt8(ord("`")):
                i += 1
            continue
        if c == UInt8(ord("(")):
            paren += 1
        elif c == UInt8(ord(")")) and paren > 0:
            paren -= 1
        elif c == UInt8(ord("[")):
            bracket += 1
        elif c == UInt8(ord("]")) and bracket > 0:
            bracket -= 1
        elif c == UInt8(ord("{")):
            brace += 1
        elif c == UInt8(ord("}")) and brace > 0:
            brace -= 1
        elif c == target and paren == 0 and bracket == 0 and brace == 0:
            return i
        i += 1
    return -1


def _find_top_level_assign_eq(text: String) -> Int:
    """Find top-level assignment `=` skipping `==`, `<=`, `>=`, `!=`."""
    var b = text.as_bytes()
    var n = len(b)
    var paren = 0
    var bracket = 0
    var brace = 0
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_bytes(b, i)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while (
                i < n
                and b[i] != UInt8(ord("`"))
                and b[i] != UInt8(ord("\n"))
                and b[i] != UInt8(ord("\r"))
            ):
                i += 1
            if i < n and b[i] == UInt8(ord("`")):
                i += 1
            continue
        if c == UInt8(ord("(")):
            paren += 1
        elif c == UInt8(ord(")")) and paren > 0:
            paren -= 1
        elif c == UInt8(ord("[")):
            bracket += 1
        elif c == UInt8(ord("]")) and bracket > 0:
            bracket -= 1
        elif c == UInt8(ord("{")):
            brace += 1
        elif c == UInt8(ord("}")) and brace > 0:
            brace -= 1
        elif (
            c == UInt8(ord("=")) and paren == 0 and bracket == 0 and brace == 0
        ):
            var prev = b[i - 1] if i > 0 else UInt8(0)
            var next = b[i + 1] if i + 1 < n else UInt8(0)
            if (
                prev == UInt8(ord("<"))
                or prev == UInt8(ord(">"))
                or prev == UInt8(ord("!"))
                or prev == UInt8(ord("="))
                or next == UInt8(ord("="))
            ):
                i += 1
                continue
            return i
        i += 1
    return -1


def _strip_outer_delims(text: String, open_b: UInt8, close_b: UInt8) -> String:
    var t = _trim(text)
    var b = t.as_bytes()
    if len(b) >= 2 and b[0] == open_b and b[len(b) - 1] == close_b:
        return _trim(StringSpan(unsafe_from_utf8=b[1 : len(b) - 1]))
    return t^


def _parse_single_entry(
    raw_in: String,
    cur_pk: PassingKind,
    is_param: Bool,
) -> Tuple[Bool, PassingKind, ArgSig, ParamSig]:
    """Parse one item inside `[...]` or `(...)`, handling markers `//`, `/`, `*`.
    """
    var item = _trim(raw_in)
    if item.byte_length() == 0:
        return (False, cur_pk, ArgSig(""), ParamSig(""))
    if item == "//":
        return (False, PassingKind.POS_OR_KW, ArgSig(""), ParamSig(""))
    if item == "/":
        return (False, PassingKind.POS_OR_KW, ArgSig(""), ParamSig(""))
    if item == "*":
        return (False, PassingKind.KW_ONLY, ArgSig(""), ParamSig(""))

    var conv = ArgConvention.READ
    var ref_prefix = String("")
    var rest = item

    if not is_param:
        if _starts_with(rest, "read "):
            conv = ArgConvention.READ
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[5:]))
            rest = tmp^
        elif _starts_with(rest, "imm "):
            conv = ArgConvention.READ
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[4:]))
            rest = tmp^
        elif _starts_with(rest, "borrowed "):
            conv = ArgConvention.READ
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[9:]))
            rest = tmp^
        elif _starts_with(rest, "mut "):
            conv = ArgConvention.MUT
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[4:]))
            rest = tmp^
        elif _starts_with(rest, "inout "):
            conv = ArgConvention.MUT
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[6:]))
            rest = tmp^
        elif _starts_with(rest, "var "):
            conv = ArgConvention.VAR
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[4:]))
            rest = tmp^
        elif _starts_with(rest, "owned "):
            conv = ArgConvention.VAR
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[6:]))
            rest = tmp^
        elif _starts_with(rest, "out["):
            conv = ArgConvention.OUT
            var ob = rest.as_bytes()
            var odepth = 0
            var onext = String("")
            var ofound = False
            for oi in range(3, len(ob)):
                if ob[oi] == UInt8(ord("[")):
                    odepth += 1
                elif ob[oi] == UInt8(ord("]")):
                    odepth -= 1
                    if odepth == 0:
                        onext = _trim(StringSpan(unsafe_from_utf8=ob[oi + 1 :]))
                        ofound = True
                        break
            if ofound:
                rest = onext^
        elif _starts_with(rest, "out "):
            conv = ArgConvention.OUT
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[4:]))
            rest = tmp^
        elif _starts_with(rest, "deinit "):
            conv = ArgConvention.DEINIT
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[7:]))
            rest = tmp^
        elif _starts_with(rest, "ref["):
            conv = ArgConvention.REF
            var rb = rest.as_bytes()
            var depth = 0
            var next_rest = String("")
            var found_close = False
            for ri in range(3, len(rb)):
                if rb[ri] == UInt8(ord("[")):
                    depth += 1
                elif rb[ri] == UInt8(ord("]")):
                    depth -= 1
                    if depth == 0:
                        ref_prefix = String(
                            StringSpan(unsafe_from_utf8=rb[3 : ri + 1]), " "
                        )
                        next_rest = _trim(
                            StringSpan(unsafe_from_utf8=rb[ri + 1 :])
                        )
                        found_close = True
                        break
            if found_close:
                rest = next_rest^
        elif _starts_with(rest, "ref "):
            conv = ArgConvention.REF
            var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[4:]))
            rest = tmp^
        else:
            var pre_colon = _find_top_level_char(rest, UInt8(ord(":")))
            if pre_colon > 0:
                var kw = _trim(
                    StringSpan(unsafe_from_utf8=rest.as_bytes()[:pre_colon])
                )
                var matched_kw = False
                if kw == "read" or kw == "imm" or kw == "borrowed":
                    conv = ArgConvention.READ
                    matched_kw = True
                elif kw == "mut" or kw == "inout":
                    conv = ArgConvention.MUT
                    matched_kw = True
                elif kw == "var" or kw == "owned":
                    conv = ArgConvention.VAR
                    matched_kw = True
                elif kw == "out":
                    conv = ArgConvention.OUT
                    matched_kw = True
                elif kw == "deinit":
                    conv = ArgConvention.DEINIT
                    matched_kw = True
                elif kw == "ref":
                    conv = ArgConvention.REF
                    matched_kw = True
                if matched_kw:
                    var tmp = _trim(
                        StringSpan(unsafe_from_utf8=rest.as_bytes()[pre_colon:])
                    )
                    rest = tmp^

    var vk = VariadicKind.NONE
    if _starts_with(rest, "**"):
        vk = VariadicKind.KW_VARARG
        var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[2:]))
        rest = tmp^
    elif _starts_with(rest, "*"):
        vk = VariadicKind.POS_VARARG
        var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[1:]))
        rest = tmp^

    var def_expr = String("")
    var eq_pos = _find_top_level_assign_eq(rest)
    if eq_pos >= 0:
        def_expr = _strip_trailing_top_level_comment(
            String(StringSpan(unsafe_from_utf8=rest.as_bytes()[eq_pos + 1 :]))
        )
        var tmp = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[:eq_pos]))
        rest = tmp^

    var name = rest
    var type_name = String("")
    var colon_pos = _find_top_level_char(rest, UInt8(ord(":")))
    if colon_pos >= 0:
        name = _trim(StringSpan(unsafe_from_utf8=rest.as_bytes()[:colon_pos]))
        type_name = _trim(
            StringSpan(unsafe_from_utf8=rest.as_bytes()[colon_pos + 1 :])
        )
    def_expr = normalize_default_value(def_expr, type_name)

    var arg = ArgSig(
        name,
        type_name,
        TypeId.INVALID,
        def_expr,
        conv,
        ref_prefix,
        cur_pk,
        vk,
        vk.is_variadic(),
        name == "self",
        False,
    )
    var param = ParamSig(
        name,
        type_name,
        TypeId.INVALID,
        def_expr,
        ArgConvention.READ,
        cur_pk,
        vk,
        cur_pk == PassingKind.INFERRED,
        vk.is_variadic(),
        False,
        _contains(type_name, "Origin"),
    )
    return (True, cur_pk, arg^, param^)


def _parse_entry_list(
    raw_list: String, is_param: Bool
) -> Tuple[List[ArgSig], List[ParamSig]]:
    var inner = _strip_outer_delims(
        raw_list,
        UInt8(ord("[")) if is_param else UInt8(ord("(")),
        UInt8(ord("]")) if is_param else UInt8(ord(")")),
    )
    var args = List[ArgSig]()
    var params = List[ParamSig]()
    if inner.byte_length() == 0:
        return (args^, params^)
    var parts = _split_top_level(inner, UInt8(ord(",")))
    # Pre-scan for `//` and `/` markers to assign passing kinds accurately.
    var slash_slash_idx = -1
    var slash_idx = -1
    var star_idx = -1
    for i in range(len(parts)):
        if parts[i] == "//":
            slash_slash_idx = i
        elif parts[i] == "/":
            slash_idx = i
        elif parts[i] == "*" or (
            _starts_with(parts[i], "*")
            and not _starts_with(parts[i], "**")
            and star_idx < 0
        ):
            star_idx = i
    for i in range(len(parts)):
        var pk = PassingKind.POS_OR_KW
        if slash_slash_idx >= 0 and i < slash_slash_idx:
            pk = PassingKind.INFERRED
        elif slash_idx >= 0 and i < slash_idx:
            pk = PassingKind.POS_ONLY
        elif star_idx >= 0 and i > star_idx:
            pk = PassingKind.KW_ONLY
        var res = _parse_single_entry(parts[i], pk, is_param)
        if not res[0]:
            continue
        if is_param:
            params.append(res[3].copy())
        else:
            args.append(res[2].copy())
    return (args^, params^)


def _skip_quoted_bytes(b: Span[UInt8, _], start: Int) -> Int:
    var n = len(b)
    var q = b[start]
    if start + 2 < n and b[start + 1] == q and b[start + 2] == q:
        var i = start + 3
        while i < n:
            var c = b[i]
            if c == UInt8(ord("\\")) and i + 1 < n:
                i += 2
                continue
            if i + 2 < n and c == q and b[i + 1] == q and b[i + 2] == q:
                return i + 3
            i += 1
        return n
    var i = start + 1
    while i < n:
        var c = b[i]
        if c == UInt8(ord("\\")) and i + 1 < n:
            i += 2
            continue
        if c == q:
            return i + 1
        i += 1
    return n


def _find_matching_delim_bytes(
    b: Span[UInt8, _], start: Int, open_c: UInt8, close_c: UInt8
) -> Int:
    var n = len(b)
    var depth = 0
    var i = start
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_bytes(b, i)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while (
                i < n
                and b[i] != UInt8(ord("`"))
                and b[i] != UInt8(ord("\n"))
                and b[i] != UInt8(ord("\r"))
            ):
                i += 1
            if i < n and b[i] == UInt8(ord("`")):
                i += 1
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _skip_ws_and_comments_bytes(b: Span[UInt8, _], start: Int) -> Int:
    var n = len(b)
    var i = start
    while i < n:
        var c = b[i]
        if (
            c == UInt8(ord(" "))
            or c == UInt8(ord("\t"))
            or c == UInt8(ord("\r"))
            or c == UInt8(ord("\n"))
        ):
            i += 1
            continue
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        break
    return i


@always_inline
def _is_ws_byte(c: UInt8) -> Bool:
    return (
        c == UInt8(ord(" "))
        or c == UInt8(ord("\t"))
        or c == UInt8(ord("\r"))
        or c == UInt8(ord("\n"))
    )


def _starts_with_kw_ws(s: StringSpan[_], kw: StaticString) -> Bool:
    var sb = s.as_bytes()
    var kb = kw.as_bytes()
    if len(sb) <= len(kb):
        return False
    for i in range(len(kb)):
        if sb[i] != kb[i]:
            return False
    return _is_ws_byte(sb[len(kb)])


def _strip_comments_preserve_quotes(raw: String) -> String:
    """Strip `#...` line comments while preserving quoted strings and backtick identifiers.
    """
    var b = raw.as_bytes()
    var n = len(b)
    var out = List[UInt8](capacity=n)
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var end_q = _skip_quoted_bytes(b, i)
            for k in range(i, end_q):
                out.append(b[k])
            i = end_q
            continue
        if c == UInt8(ord("`")):
            var j = i + 1
            while (
                j < n
                and b[j] != UInt8(ord("`"))
                and b[j] != UInt8(ord("\n"))
                and b[j] != UInt8(ord("\r"))
            ):
                j += 1
            if j < n and b[j] == UInt8(ord("`")):
                j += 1
            for k in range(i, j):
                out.append(b[k])
            i = j
            continue
        out.append(c)
        i += 1
    return String(unsafe_from_utf8=out)


def _is_ident_byte(c: UInt8) -> Bool:
    return (
        (c >= UInt8(ord("a")) and c <= UInt8(ord("z")))
        or (c >= UInt8(ord("A")) and c <= UInt8(ord("Z")))
        or (c >= UInt8(ord("0")) and c <= UInt8(ord("9")))
        or c == UInt8(ord("_"))
    )


def _norm_where_text(raw: String) -> String:
    """Canonicalize whitespace in a `where` clause to match `_join_cond_text`.
    """
    var b = raw.as_bytes()
    var n = len(b)
    var toks = List[String]()
    var kinds = List[
        UInt8
    ]()  # 0=other, 1=kw, 2=cmp, 3=comma, 4=colon, 5=lp, 6=rp, 7=lb, 8=rb, 9=dot, 10=arrow
    var i = 0
    while i < n:
        var c = b[i]
        if (
            c == UInt8(ord(" "))
            or c == UInt8(ord("\t"))
            or c == UInt8(ord("\r"))
            or c == UInt8(ord("\n"))
        ):
            i += 1
            continue
        if c == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var end_q = _skip_quoted_bytes(b, i)
            toks.append(String(StringSpan(unsafe_from_utf8=b[i:end_q])))
            kinds.append(UInt8(0))
            i = end_q
            continue
        if _is_ident_byte(c):
            var s = i
            while i < n and _is_ident_byte(b[i]):
                i += 1
            var t = String(StringSpan(unsafe_from_utf8=b[s:i]))
            var k = UInt8(0)
            if (
                t == "not"
                or t == "and"
                or t == "or"
                or t == "in"
                or t == "is"
                or t == "if"
                or t == "else"
                or t == "where"
            ):
                k = UInt8(1)
            toks.append(t^)
            kinds.append(k)
            continue
        if i + 1 < n:
            var c2 = b[i + 1]
            if c == UInt8(ord("-")) and c2 == UInt8(ord(">")):
                toks.append(String("->"))
                kinds.append(UInt8(10))
                i += 2
                continue
            if (
                (c == UInt8(ord("=")) and c2 == UInt8(ord("=")))
                or (c == UInt8(ord("!")) and c2 == UInt8(ord("=")))
                or (c == UInt8(ord("<")) and c2 == UInt8(ord("=")))
                or (c == UInt8(ord(">")) and c2 == UInt8(ord("=")))
            ):
                toks.append(String(StringSpan(unsafe_from_utf8=b[i : i + 2])))
                kinds.append(UInt8(2))
                i += 2
                continue
            if (
                (c == UInt8(ord("<")) and c2 == UInt8(ord("<")))
                or (c == UInt8(ord(">")) and c2 == UInt8(ord(">")))
                or (c == UInt8(ord("*")) and c2 == UInt8(ord("*")))
                or (c == UInt8(ord("/")) and c2 == UInt8(ord("/")))
            ):
                toks.append(String(StringSpan(unsafe_from_utf8=b[i : i + 2])))
                kinds.append(UInt8(0))
                i += 2
                continue
        var k1 = UInt8(0)
        if c == UInt8(ord("<")) or c == UInt8(ord(">")):
            k1 = UInt8(2)
        elif c == UInt8(ord(",")):
            k1 = UInt8(3)
        elif c == UInt8(ord(":")):
            k1 = UInt8(4)
        elif c == UInt8(ord("(")):
            k1 = UInt8(5)
        elif c == UInt8(ord(")")):
            k1 = UInt8(6)
        elif c == UInt8(ord("[")):
            k1 = UInt8(7)
        elif c == UInt8(ord("]")):
            k1 = UInt8(8)
        elif c == UInt8(ord(".")):
            k1 = UInt8(9)
        toks.append(String(StringSpan(unsafe_from_utf8=b[i : i + 1])))
        kinds.append(k1)
        i += 1
    var out = String("")
    for ti in range(len(toks)):
        if ti > 0:
            var pk = kinds[ti - 1]
            var ck = kinds[ti]
            var need_space = (
                pk == UInt8(3)
                or pk == UInt8(4)
                or pk == UInt8(10)
                or pk == UInt8(1)
                or ck == UInt8(1)
                or pk == UInt8(2)
                or ck == UInt8(2)
            )
            if (
                pk == UInt8(5)
                or pk == UInt8(7)
                or pk == UInt8(9)
                or ck == UInt8(6)
                or ck == UInt8(8)
                or ck == UInt8(5)
                or ck == UInt8(7)
                or ck == UInt8(9)
                or ck == UInt8(3)
            ):
                need_space = (pk == UInt8(1) or pk == UInt8(3)) and ck == UInt8(
                    5
                )
            if need_space:
                out += " "
        out += toks[ti]
    return _trim(out)


def _starts_with_fn_type_head(rb: Span[UInt8, _], start: Int, rn: Int) -> Bool:
    """Return True if the type segment at `start` begins with a `fn`/`def` function type.
    """
    var i = _skip_ws_and_comments_bytes(rb, start)
    while i < rn:
        var s = i
        if not _is_ident_byte(rb[i]):
            return False
        while i < rn and _is_ident_byte(rb[i]):
            i += 1
        var kw = StringSpan(unsafe_from_utf8=rb[s:i])
        if kw == "async":
            i = _skip_ws_and_comments_bytes(rb, i)
            continue
        if kw == "fn" or kw == "def":
            if i < rn and (
                rb[i] == UInt8(ord("("))
                or rb[i] == UInt8(ord("["))
                or rb[i] == UInt8(ord(" "))
                or rb[i] == UInt8(ord("\t"))
                or rb[i] == UInt8(ord("\r"))
                or rb[i] == UInt8(ord("\n"))
            ):
                return True
        return False
    return False


def _has_top_level_arrow_after(rb: Span[UInt8, _], start: Int, rn: Int) -> Bool:
    """Return True if a top-level `->` appears after `start` before an outer `raises` boundary.
    """
    var pd = 0
    var bd = 0
    var cd = 0
    var i = start
    while i < rn:
        var c = rb[i]
        if c == UInt8(ord("#")):
            while i < rn and rb[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_bytes(rb, i)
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
            if (
                i + 1 < rn
                and c == UInt8(ord("-"))
                and rb[i + 1] == UInt8(ord(">"))
            ):
                return True
            if (
                i + 11 <= rn
                and (i == 0 or not _is_ident_byte(rb[i - 1]))
                and StringSpan(unsafe_from_utf8=rb[i : i + 11]) == "__accesses("
            ):
                var end_p = _find_matching_delim_bytes(
                    rb, i + 10, UInt8(ord("(")), UInt8(ord(")"))
                )
                if end_p < 0:
                    return False
                i = end_p + 1
                continue
            if (
                i + 6 <= rn
                and (i == 0 or not _is_ident_byte(rb[i - 1]))
                and (i + 6 == rn or not _is_ident_byte(rb[i + 6]))
                and StringSpan(unsafe_from_utf8=rb[i : i + 6]) == "raises"
            ):
                return False
        i += 1
    return False


def _skip_leading_decorators_bytes(b: Span[UInt8, _], start: Int = 0) -> Int:
    """Skip leading whitespace/comments and `@decorator` lines (matching `ParserStmts.cpp:172`).
    """
    var n = len(b)
    var i = _skip_ws_and_comments_bytes(b, start)
    while i < n and b[i] == UInt8(ord("@")):
        i += 1
        var paren = 0
        var bracket = 0
        var brace = 0
        while i < n:
            var c = b[i]
            if c == UInt8(ord("#")):
                while i < n and b[i] != UInt8(ord("\n")):
                    i += 1
                continue
            if c == UInt8(ord('"')) or c == UInt8(ord("'")):
                i = _skip_quoted_bytes(b, i)
                continue
            if c == UInt8(ord("`")):
                i += 1
                while (
                    i < n
                    and b[i] != UInt8(ord("`"))
                    and b[i] != UInt8(ord("\n"))
                    and b[i] != UInt8(ord("\r"))
                ):
                    i += 1
                if i < n and b[i] == UInt8(ord("`")):
                    i += 1
                continue
            if (
                c == UInt8(ord("\\"))
                and i + 1 < n
                and b[i + 1] == UInt8(ord("\n"))
            ):
                i += 2
                continue
            if (
                c == UInt8(ord("\\"))
                and i + 2 < n
                and b[i + 1] == UInt8(ord("\r"))
                and b[i + 2] == UInt8(ord("\n"))
            ):
                i += 3
                continue
            if c == UInt8(ord("(")):
                paren += 1
            elif c == UInt8(ord(")")) and paren > 0:
                paren -= 1
            elif c == UInt8(ord("[")):
                bracket += 1
            elif c == UInt8(ord("]")) and bracket > 0:
                bracket -= 1
            elif c == UInt8(ord("{")):
                brace += 1
            elif c == UInt8(ord("}")) and brace > 0:
                brace -= 1
            elif (
                c == UInt8(ord("\n"))
                and paren == 0
                and bracket == 0
                and brace == 0
            ):
                break
            i += 1
        i = _skip_ws_and_comments_bytes(b, i)
    return i


def _strip_trailing_top_level_comment(text: String) -> String:
    """Strip a trailing `# ...` comment at depth 0 while preserving quoted/backtick tokens and interior comments.
    """
    var b = text.as_bytes()
    var n = len(b)
    var paren = 0
    var bracket = 0
    var brace = 0
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            i = _skip_quoted_bytes(b, i)
            continue
        if c == UInt8(ord("`")):
            i += 1
            while (
                i < n
                and b[i] != UInt8(ord("`"))
                and b[i] != UInt8(ord("\n"))
                and b[i] != UInt8(ord("\r"))
            ):
                i += 1
            if i < n and b[i] == UInt8(ord("`")):
                i += 1
            continue
        if c == UInt8(ord("#")):
            var c_start = i
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            if (
                paren == 0
                and bracket == 0
                and brace == 0
                and _skip_ws_and_comments_bytes(b, i) >= n
            ):
                return _trim(StringSpan(unsafe_from_utf8=b[:c_start]))
            continue
        if c == UInt8(ord("(")):
            paren += 1
        elif c == UInt8(ord(")")) and paren > 0:
            paren -= 1
        elif c == UInt8(ord("[")):
            bracket += 1
        elif c == UInt8(ord("]")) and bracket > 0:
            bracket -= 1
        elif c == UInt8(ord("{")):
            brace += 1
        elif c == UInt8(ord("}")) and brace > 0:
            brace -= 1
        i += 1
    return _trim(text)


def _parse_header_effects(hdr_text: String, mut sig: DeclSignature):
    """Extract `raises`, return type (`-> ...`), and `where ...` clauses from a def header.
    """
    # Find matching `)` of the function's own argument list (never `last_close_paren`,
    # which swallows `where fn(X):` and inline suites like `where P: return x`).
    var b = hdr_text.as_bytes()
    var n = len(b)
    var i = _skip_leading_decorators_bytes(b, 0)
    while i < n:
        var s = i
        if _is_ident_byte(b[i]):
            while i < n and _is_ident_byte(b[i]):
                i += 1
            var kw = StringSpan(unsafe_from_utf8=b[s:i])
            if kw == "async" or kw == "def" or kw == "fn":
                i = _skip_ws_and_comments_bytes(b, i)
                continue
            i = s
            break
        break
    # Skip function name (identifier or backtick-quoted name).
    if i < n and b[i] == UInt8(ord("`")):
        i += 1
        while i < n and b[i] != UInt8(ord("`")):
            i += 1
        if i < n:
            i += 1
    else:
        while i < n and _is_ident_byte(b[i]):
            i += 1
    i = _skip_ws_and_comments_bytes(b, i)
    # Skip optional `[params]` and `{...}`.
    if i < n and b[i] == UInt8(ord("[")):
        var cb = _find_matching_delim_bytes(
            b, i, UInt8(ord("[")), UInt8(ord("]"))
        )
        if cb >= 0:
            i = _skip_ws_and_comments_bytes(b, cb + 1)
    if i < n and b[i] == UInt8(ord("{")):
        var cc = _find_matching_delim_bytes(
            b, i, UInt8(ord("{")), UInt8(ord("}"))
        )
        if cc >= 0:
            i = _skip_ws_and_comments_bytes(b, cc + 1)
    var arg_close_paren = -1
    if i < n and b[i] == UInt8(ord("(")):
        arg_close_paren = _find_matching_delim_bytes(
            b, i, UInt8(ord("(")), UInt8(ord(")"))
        )
    if arg_close_paren < 0 or arg_close_paren + 1 >= n:
        return

    # Stop tail cleanly at the first top-level `:` (excludes single-line suites).
    var tail_start = arg_close_paren + 1
    var tail_end = n
    var pd = 0
    var bd = 0
    var cd = 0
    var ti = tail_start
    while ti < n:
        var c = b[ti]
        if c == UInt8(ord("#")):
            while ti < n and b[ti] != UInt8(ord("\n")):
                ti += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            ti = _skip_quoted_bytes(b, ti)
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
        elif c == UInt8(ord(":")) and pd == 0 and bd == 0 and cd == 0:
            tail_end = ti
            break
        ti += 1
    var tail = _trim(StringSpan(unsafe_from_utf8=b[tail_start:tail_end]))

    # Split off one or more depth-0 `where ...` clauses.
    var wb = tail.as_bytes()
    var wn = len(wb)
    var w_starts = List[Int]()
    var w_ends = List[Int]()
    var first_where = -1
    var cur_ws = -1
    pd = 0
    bd = 0
    cd = 0
    var wi = 0
    while wi < wn:
        var c = wb[wi]
        if c == UInt8(ord("#")):
            while wi < wn and wb[wi] != UInt8(ord("\n")):
                wi += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            wi = _skip_quoted_bytes(wb, wi)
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
        elif pd == 0 and bd == 0 and cd == 0 and wi + 5 <= wn:
            var prev_ok = (wi == 0) or not _is_ident_byte(wb[wi - 1])
            var next_ok = (wi + 5 < wn) and (
                wb[wi + 5] == UInt8(ord(" "))
                or wb[wi + 5] == UInt8(ord("\t"))
                or wb[wi + 5] == UInt8(ord("\r"))
                or wb[wi + 5] == UInt8(ord("\n"))
                or wb[wi + 5] == UInt8(ord("("))
            )
            if (
                prev_ok
                and next_ok
                and StringSpan(unsafe_from_utf8=wb[wi : wi + 5]) == "where"
            ):
                if first_where < 0:
                    first_where = wi
                if cur_ws >= 0:
                    w_ends.append(wi)
                w_starts.append(wi + 5)
                cur_ws = wi + 5
                wi += 5
                continue
        wi += 1
    if cur_ws >= 0:
        w_ends.append(wn)
    var before_where = tail
    if first_where >= 0:
        var cand_before = _trim(StringSpan(unsafe_from_utf8=wb[:first_where]))
        var attach_where_to_ret = False
        var cb_b = cand_before.as_bytes()
        var cb_n = len(cb_b)
        var cb_pd = 0
        var cb_bd = 0
        var cb_cd = 0
        for cb_i in range(cb_n - 1):
            var cc = cb_b[cb_i]
            if cc == UInt8(ord("(")):
                cb_pd += 1
            elif cc == UInt8(ord(")")) and cb_pd > 0:
                cb_pd -= 1
            elif cc == UInt8(ord("[")):
                cb_bd += 1
            elif cc == UInt8(ord("]")) and cb_bd > 0:
                cb_bd -= 1
            elif cc == UInt8(ord("{")):
                cb_cd += 1
            elif cc == UInt8(ord("}")) and cb_cd > 0:
                cb_cd -= 1
            elif (
                cb_pd == 0
                and cb_bd == 0
                and cb_cd == 0
                and cc == UInt8(ord("-"))
                and cb_b[cb_i + 1] == UInt8(ord(">"))
            ):
                var r_s = _skip_ws_and_comments_bytes(cb_b, cb_i + 2)
                if r_s < cb_n and _starts_with_fn_type_head(cb_b, r_s, cb_n):
                    attach_where_to_ret = True
                break
        if not attach_where_to_ret:
            before_where = cand_before
            for wsi in range(len(w_starts)):
                var raw_w = _trim(
                    StringSpan(unsafe_from_utf8=wb[w_starts[wsi] : w_ends[wsi]])
                )
                var pw = parse_where_constraint_text(raw_w)
                var wtext = _norm_where_text(pw.cond_text)
                if wtext.byte_length() > 0:
                    sig.where_clauses.append(
                        WhereClauseSig(
                            text=wtext,
                            message=pw.message,
                            has_message=pw.has_message,
                            orig_text=wtext,
                        )
                    )

    # Extract `-> <return_type>` (Mojo 1.3.0 allows trailing `raises` / `__accesses(...)` after `-> T`).
    var arrow_pos = -1
    var ab = before_where.as_bytes()
    var an = len(ab)
    pd = 0
    bd = 0
    cd = 0
    var ai = 0
    while ai < an:
        var ac = ab[ai]
        if ac == UInt8(ord("#")):
            while ai < an and ab[ai] != UInt8(ord("\n")):
                ai += 1
            continue
        if ac == UInt8(ord('"')) or ac == UInt8(ord("'")):
            ai = _skip_quoted_bytes(ab, ai)
            continue
        if ac == UInt8(ord("(")):
            pd += 1
        elif ac == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif ac == UInt8(ord("[")):
            bd += 1
        elif ac == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif ac == UInt8(ord("{")):
            cd += 1
        elif ac == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif (
            pd == 0
            and bd == 0
            and cd == 0
            and ai + 1 < an
            and ac == UInt8(ord("-"))
            and ab[ai + 1] == UInt8(ord(">"))
        ):
            arrow_pos = ai
            break
        ai += 1
    var effects_part = before_where
    if arrow_pos >= 0:
        effects_part = _trim(StringSpan(unsafe_from_utf8=ab[:arrow_pos]))
        var rtype = _trim(StringSpan(unsafe_from_utf8=ab[arrow_pos + 2 :]))
        # Split off any top-level trailing `__accesses(...)` or `raises` following `rtype`,
        # preserving effects that belong to a `fn(...) raises [Err] -> Ret` return type.
        var rb = rtype.as_bytes()
        var rn = len(rb)
        var rt_end = rn
        pd = 0
        bd = 0
        cd = 0
        var seg_is_fn_type = _starts_with_fn_type_head(rb, 0, rn)
        var ri = 0
        while ri < rn:
            var rc = rb[ri]
            if rc == UInt8(ord("#")):
                while ri < rn and rb[ri] != UInt8(ord("\n")):
                    ri += 1
                continue
            if rc == UInt8(ord('"')) or rc == UInt8(ord("'")):
                ri = _skip_quoted_bytes(rb, ri)
                continue
            if rc == UInt8(ord("(")):
                pd += 1
            elif rc == UInt8(ord(")")) and pd > 0:
                pd -= 1
            elif rc == UInt8(ord("[")):
                bd += 1
            elif rc == UInt8(ord("]")) and bd > 0:
                bd -= 1
            elif rc == UInt8(ord("{")):
                cd += 1
            elif rc == UInt8(ord("}")) and cd > 0:
                cd -= 1
            elif pd == 0 and bd == 0 and cd == 0:
                if (
                    ri + 1 < rn
                    and rc == UInt8(ord("-"))
                    and rb[ri + 1] == UInt8(ord(">"))
                ):
                    seg_is_fn_type = _starts_with_fn_type_head(rb, ri + 2, rn)
                    ri += 2
                    continue
                if (
                    ri + 11 <= rn
                    and (ri == 0 or not _is_ident_byte(rb[ri - 1]))
                    and StringSpan(unsafe_from_utf8=rb[ri : ri + 11])
                    == "__accesses("
                ):
                    if seg_is_fn_type:
                        var end_p = _find_matching_delim_bytes(
                            rb, ri + 10, UInt8(ord("(")), UInt8(ord(")"))
                        )
                        if end_p >= 0 and _has_top_level_arrow_after(
                            rb, end_p + 1, rn
                        ):
                            ri = end_p + 1
                            continue
                    rt_end = ri
                    break
                if (
                    ri + 4 <= rn
                    and ri > 0
                    and not _is_ident_byte(rb[ri - 1])
                    and StringSpan(unsafe_from_utf8=rb[ri : ri + 4]) == "abi("
                ):
                    if seg_is_fn_type:
                        var end_p = _find_matching_delim_bytes(
                            rb, ri + 3, UInt8(ord("(")), UInt8(ord(")"))
                        )
                        if end_p >= 0 and _has_top_level_arrow_after(
                            rb, end_p + 1, rn
                        ):
                            ri = end_p + 1
                            continue
                    rt_end = ri
                    break
                if (
                    ri + 6 <= rn
                    and ri > 0
                    and not _is_ident_byte(rb[ri - 1])
                    and (ri + 6 == rn or not _is_ident_byte(rb[ri + 6]))
                    and StringSpan(unsafe_from_utf8=rb[ri : ri + 6]) == "raises"
                ):
                    if seg_is_fn_type and _has_top_level_arrow_after(
                        rb, ri + 6, rn
                    ):
                        ri += 6
                        continue
                    rt_end = ri
                    break
            ri += 1
        if rt_end < rn:
            var tail_eff = _trim(StringSpan(unsafe_from_utf8=rb[rt_end:]))
            if tail_eff.byte_length() > 0:
                effects_part = String(effects_part, "\n", tail_eff)
            var tmp_rt = _trim(StringSpan(unsafe_from_utf8=rb[:rt_end]))
            rtype = tmp_rt^
        if rtype.byte_length() > 0:
            sig.return_type = rtype
            sig.has_explicit_return = True

    var eb = effects_part.as_bytes()
    var en = len(eb)
    var ei = 0
    while ei < en:
        var ec = eb[ei]
        if ec == UInt8(ord("#")):
            while ei < en and eb[ei] != UInt8(ord("\n")):
                ei += 1
            continue
        if ec == UInt8(ord('"')) or ec == UInt8(ord("'")):
            ei = _skip_quoted_bytes(eb, ei)
            continue
        var prev_ident = ei > 0 and _is_ident_byte(eb[ei - 1])
        if (
            not prev_ident
            and ei + 11 <= en
            and StringSpan(unsafe_from_utf8=eb[ei : ei + 11]) == "__accesses("
        ):
            var end_p = _find_matching_delim_bytes(
                eb, ei + 10, UInt8(ord("(")), UInt8(ord(")"))
            )
            if end_p < 0:
                break
            var raw_inner = _trim(
                StringSpan(unsafe_from_utf8=eb[ei + 11 : end_p])
            )
            var inner = _trim(_strip_comments_preserve_quotes(raw_inner))
            var acc_parts = _split_top_level(inner, UInt8(ord(",")))
            for ai in range(len(acc_parts)):
                var ap = acc_parts[ai]
                if _starts_with_kw_ws(ap, "mut"):
                    sig.accesses.append(
                        AccessSig(
                            ACCESS_MUTABLE,
                            _trim(
                                StringSpan(unsafe_from_utf8=ap.as_bytes()[4:])
                            ),
                        )
                    )
                elif _starts_with_kw_ws(ap, "read"):
                    sig.accesses.append(
                        AccessSig(
                            ACCESS_IMMUTABLE,
                            _trim(
                                StringSpan(unsafe_from_utf8=ap.as_bytes()[5:])
                            ),
                        )
                    )
                elif _starts_with_kw_ws(ap, "imm"):
                    sig.accesses.append(
                        AccessSig(
                            ACCESS_IMMUTABLE,
                            _trim(
                                StringSpan(unsafe_from_utf8=ap.as_bytes()[4:])
                            ),
                        )
                    )
                elif _starts_with_kw_ws(ap, "none"):
                    sig.accesses.append(
                        AccessSig(
                            ACCESS_NONE_SPEC,
                            _trim(
                                StringSpan(unsafe_from_utf8=ap.as_bytes()[5:])
                            ),
                        )
                    )
                elif _starts_with(ap, '"') or _starts_with(ap, "'"):
                    sig.accesses.append(AccessSig(ACCESS_STRING, ap))
                    if _contains(ap, "__unsafe_nested_origins_read_only"):
                        sig.nested_origin_access = NESTED_ORIGINS_READ_ONLY
                    elif _contains(ap, "__unsafe_nested_origins_read_none"):
                        sig.nested_origin_access = NESTED_ORIGINS_READ_NONE
                elif ap.byte_length() > 0:
                    sig.accesses.append(AccessSig(ACCESS_IMMUTABLE, ap))
            ei = end_p + 1
            continue
        if (
            not prev_ident
            and ei + 4 <= en
            and StringSpan(unsafe_from_utf8=eb[ei : ei + 4]) == "abi("
        ):
            var end_ap = _find_matching_delim_bytes(
                eb, ei + 3, UInt8(ord("(")), UInt8(ord(")"))
            )
            if end_ap < 0:
                break
            var abi_arg = _trim(
                StringSpan(unsafe_from_utf8=eb[ei + 4 : end_ap])
            )
            if (
                abi_arg == ".c"
                or abi_arg == "CallingConvention.c"
                or abi_arg == '"C"'
                or abi_arg == "'C'"
                or abi_arg == '"c"'
                or abi_arg == "'c'"
            ):
                sig.abi_kind = ABI_C
            ei = end_ap + 1
            continue
        if not prev_ident and _is_ident_byte(eb[ei]):
            var kw_end = ei
            while kw_end < en and _is_ident_byte(eb[kw_end]):
                kw_end += 1
            var kw = StringSpan(unsafe_from_utf8=eb[ei:kw_end])
            if kw == "thin":
                sig.is_thin = True
                ei = kw_end
                continue
            if kw == "capturing":
                sig.has_capturing = True
                ei = kw_end
                continue
            if kw == "escaping":
                sig.has_escaping = True
                ei = kw_end
                continue
        if (
            not prev_ident
            and ei + 6 <= en
            and (ei + 6 == en or not _is_ident_byte(eb[ei + 6]))
            and StringSpan(unsafe_from_utf8=eb[ei : ei + 6]) == "raises"
        ):
            sig.raises = True
            var ri = _skip_ws_and_comments_bytes(eb, ei + 6)
            var rt_s = ri
            var pd_r = 0
            var bd_r = 0
            var cd_r = 0
            while ri < en:
                var rc = eb[ri]
                if rc == UInt8(ord("#")):
                    while ri < en and eb[ri] != UInt8(ord("\n")):
                        ri += 1
                    continue
                if rc == UInt8(ord('"')) or rc == UInt8(ord("'")):
                    ri = _skip_quoted_bytes(eb, ri)
                    continue
                if rc == UInt8(ord("`")):
                    ri += 1
                    while ri < en and eb[ri] != UInt8(ord("`")):
                        ri += 1
                    if ri < en:
                        ri += 1
                    continue
                if rc == UInt8(ord("(")):
                    pd_r += 1
                elif rc == UInt8(ord(")")) and pd_r > 0:
                    pd_r -= 1
                elif rc == UInt8(ord("[")):
                    bd_r += 1
                elif rc == UInt8(ord("]")) and bd_r > 0:
                    bd_r -= 1
                elif rc == UInt8(ord("{")):
                    cd_r += 1
                elif rc == UInt8(ord("}")) and cd_r > 0:
                    cd_r -= 1
                elif pd_r == 0 and bd_r == 0 and cd_r == 0:
                    var prev_r_ident = ri > rt_s and _is_ident_byte(eb[ri - 1])
                    if (
                        not prev_r_ident
                        and ri + 11 <= en
                        and StringSpan(unsafe_from_utf8=eb[ri : ri + 11])
                        == "__accesses("
                    ):
                        break
                    if (
                        not prev_r_ident
                        and ri + 4 <= en
                        and StringSpan(unsafe_from_utf8=eb[ri : ri + 4])
                        == "abi("
                    ):
                        break
                    if (
                        not prev_r_ident
                        and ri + 5 <= en
                        and (ri + 5 == en or not _is_ident_byte(eb[ri + 5]))
                        and StringSpan(unsafe_from_utf8=eb[ri : ri + 5])
                        == "where"
                    ):
                        break
                    if not prev_r_ident and _is_ident_byte(rc):
                        var ek = ri
                        while ek < en and _is_ident_byte(eb[ek]):
                            ek += 1
                        var rkw = StringSpan(unsafe_from_utf8=eb[ri:ek])
                        if (
                            rkw == "imm"
                            or rkw == "mut"
                            or rkw == "deinit"
                            or rkw == "var"
                            or rkw == "ref"
                            or rkw == "thin"
                            or rkw == "capturing"
                            or rkw == "escaping"
                            or rkw == "register_passable"
                        ):
                            break
                    if (
                        rc == UInt8(ord("-"))
                        and ri + 1 < en
                        and eb[ri + 1] == UInt8(ord(">"))
                    ):
                        break
                    if rc == UInt8(ord(":")):
                        break
                ri += 1
            var rty_s = _trim(StringSpan(unsafe_from_utf8=eb[rt_s:ri]))
            if rty_s.byte_length() > 0:
                sig.raises_type = rty_s
            else:
                sig.raises_type = String("Error")
            ei = ri
            continue
        ei += 1


def _is_effect_keyword(kw: StringSpan[_]) -> Bool:
    return (
        kw == "imm"
        or kw == "mut"
        or kw == "deinit"
        or kw == "var"
        or kw == "ref"
        or kw == "thin"
        or kw == "capturing"
        or kw == "escaping"
        or kw == "register_passable"
        or kw == "raises"
        or kw == "where"
    )


def _parse_accesses_into_fn_type(inner: String, mut out: FnTypeSig):
    out.raw_accesses_text = inner
    var cleaned = _trim(_strip_comments_preserve_quotes(inner))
    var acc_parts = _split_top_level(cleaned, UInt8(ord(",")))
    for ai in range(len(acc_parts)):
        var ap = acc_parts[ai]
        if _starts_with_kw_ws(ap, "mut"):
            out.accesses.append(
                AccessSig(
                    ACCESS_MUTABLE,
                    _trim(StringSpan(unsafe_from_utf8=ap.as_bytes()[4:])),
                )
            )
        elif _starts_with_kw_ws(ap, "read"):
            out.accesses.append(
                AccessSig(
                    ACCESS_IMMUTABLE,
                    _trim(StringSpan(unsafe_from_utf8=ap.as_bytes()[5:])),
                )
            )
        elif _starts_with_kw_ws(ap, "imm"):
            out.accesses.append(
                AccessSig(
                    ACCESS_IMMUTABLE,
                    _trim(StringSpan(unsafe_from_utf8=ap.as_bytes()[4:])),
                )
            )
        elif _starts_with_kw_ws(ap, "none"):
            out.accesses.append(
                AccessSig(
                    ACCESS_NONE_SPEC,
                    _trim(StringSpan(unsafe_from_utf8=ap.as_bytes()[5:])),
                )
            )
        elif _starts_with(ap, '"') or _starts_with(ap, "'"):
            out.accesses.append(AccessSig(ACCESS_STRING, ap))
            if _contains(ap, "__unsafe_nested_origins_read_only"):
                out.nested_origin_access = NESTED_ORIGINS_READ_ONLY
            elif _contains(ap, "__unsafe_nested_origins_read_none"):
                out.nested_origin_access = NESTED_ORIGINS_READ_NONE
        elif ap.byte_length() > 0:
            out.accesses.append(AccessSig(ACCESS_IMMUTABLE, ap))


# upstream: Mojo/lib/MojoParser/Signatures.cpp:1719-1865
# upstream: Mojo/lib/MojoParser/Signatures.cpp:1926-1995
def parse_fn_type_sig(raw_text: String) -> Optional[FnTypeSig]:
    """Parse a `def[...](...) [effects/conv] [-> Ret] [__accesses(...)]` or `Some[...]` type.
    """
    var text = _trim(raw_text)
    if text.byte_length() == 0:
        return None
    var is_some = False
    var extras = List[String]()
    # Unwrap `Some[...]` and strip trait intersection `& RegisterPassable` etc.
    if _starts_with(text, "Some["):
        var tb0 = text.as_bytes()
        var close_b = _find_matching_delim_bytes(
            tb0, 4, UInt8(ord("[")), UInt8(ord("]"))
        )
        if close_b == len(tb0) - 1:
            is_some = True
            var inner_some = _trim(StringSpan(unsafe_from_utf8=tb0[5:close_b]))
            text = inner_some^
    # Split top-level `&` intersections (e.g. `RegisterPassable & def() -> None`).
    var amp_parts = _split_top_level(text, UInt8(ord("&")))
    if len(amp_parts) > 1:
        var found_def = -1
        for ai in range(len(amp_parts)):
            var p = _trim(amp_parts[ai])
            if _starts_with_fn_type_head(p.as_bytes(), 0, p.byte_length()):
                found_def = ai
            elif p.byte_length() > 0:
                extras.append(p^)
        if found_def < 0:
            return None
        text = _trim(amp_parts[found_def])

    var b = text.as_bytes()
    var n = len(b)
    var i = _skip_ws_and_comments_bytes(b, 0)
    var out = FnTypeSig()
    out.is_some_wrapped = is_some
    out.extra_intersection_traits = extras^
    var saw_def = False
    while i < n and _is_ident_byte(b[i]):
        var s = i
        while i < n and _is_ident_byte(b[i]):
            i += 1
        var kw = StringSpan(unsafe_from_utf8=b[s:i])
        if kw == "async":
            out.is_async = True
            i = _skip_ws_and_comments_bytes(b, i)
            continue
        if kw == "def" or kw == "fn":
            saw_def = True
            i = _skip_ws_and_comments_bytes(b, i)
            break
        return None
    if not saw_def:
        return None

    # Optional named function type (`def foo(...)`).
    if i < n and _is_ident_byte(b[i]):
        var ns = i
        while i < n and _is_ident_byte(b[i]):
            i += 1
        out.name = String(StringSpan(unsafe_from_utf8=b[ns:i]))
        i = _skip_ws_and_comments_bytes(b, i)

    # Optional `[params]`.
    if i < n and b[i] == UInt8(ord("[")):
        var cb = _find_matching_delim_bytes(
            b, i, UInt8(ord("[")), UInt8(ord("]"))
        )
        if cb < 0:
            return None
        var p_raw = String(StringSpan(unsafe_from_utf8=b[i : cb + 1]))
        var parsed_p = _parse_entry_list(p_raw, is_param=True)
        out.params = parsed_p[1].copy()
        # Mark `*Ts` pack params accurately.
        i = _skip_ws_and_comments_bytes(b, cb + 1)

    # Optional `{captures}` (rare in header-derived strings).
    if i < n and b[i] == UInt8(ord("{")):
        var cc = _find_matching_delim_bytes(
            b, i, UInt8(ord("{")), UInt8(ord("}"))
        )
        if cc < 0:
            return None
        out.has_explicit_capture_list = True
        i = _skip_ws_and_comments_bytes(b, cc + 1)

    # Required `(args)`.
    if i >= n or b[i] != UInt8(ord("(")):
        return None
    var cp = _find_matching_delim_bytes(b, i, UInt8(ord("(")), UInt8(ord(")")))
    if cp < 0:
        return None
    var a_raw = String(StringSpan(unsafe_from_utf8=b[i : cp + 1]))
    var parsed_a = _parse_entry_list(a_raw, is_param=False)
    out.args = parsed_a[0].copy()
    # Mark pack variadics (`*args: *Ts`).
    for ai in range(len(out.args)):
        if out.args[
            ai
        ].variadic_kind == VariadicKind.POS_VARARG and _starts_with(
            _trim(out.args[ai].type_name), "*"
        ):
            out.args[ai].variadic_kind = VariadicKind.PACK_VARARG
    i = _skip_ws_and_comments_bytes(b, cp + 1)

    # Scan effects before and after optional `-> RetType`.
    var tail_end = n
    var pd = 0
    var bd = 0
    var cd = 0
    var ti = i
    while ti < n:
        var c = b[ti]
        if c == UInt8(ord("#")):
            while ti < n and b[ti] != UInt8(ord("\n")):
                ti += 1
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            ti = _skip_quoted_bytes(b, ti)
            continue
        if c == UInt8(ord("`")):
            ti += 1
            while (
                ti < n
                and b[ti] != UInt8(ord("`"))
                and b[ti] != UInt8(ord("\n"))
            ):
                ti += 1
            if ti < n and b[ti] == UInt8(ord("`")):
                ti += 1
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
        elif c == UInt8(ord(":")) and pd == 0 and bd == 0 and cd == 0:
            tail_end = ti
            break
        ti += 1

    # Walk effects from `i` to `tail_end`.
    var saw_arrow = False
    var ei = i
    while ei < tail_end:
        ei = _skip_ws_and_comments_bytes(b, ei)
        if ei >= tail_end:
            break
        var ec = b[ei]
        if ec == UInt8(ord("{")):
            var cc = _find_matching_delim_bytes(
                b[0:tail_end], ei, UInt8(ord("{")), UInt8(ord("}"))
            )
            if cc < 0:
                break
            out.has_explicit_capture_list = True
            ei = cc + 1
            continue
        if (
            ec == UInt8(ord("-"))
            and ei + 1 < tail_end
            and b[ei + 1] == UInt8(ord(">"))
        ):
            saw_arrow = True
            ei = _skip_ws_and_comments_bytes(b, ei + 2)
            var rs = ei
            var r_pd = 0
            var r_bd = 0
            var r_cd = 0
            var seg_fn = _starts_with_fn_type_head(b, rs, tail_end)
            if _starts_with(StringSpan(unsafe_from_utf8=b[rs:tail_end]), "ref"):
                var r3 = rs + 3
                if r3 < tail_end and (
                    b[r3] == UInt8(ord("["))
                    or b[r3] == UInt8(ord("#"))
                    or _is_ws_byte(b[r3])
                ):
                    out.is_ref_result = True
            while ei < tail_end:
                var rc = b[ei]
                if rc == UInt8(ord("#")):
                    while ei < tail_end and b[ei] != UInt8(ord("\n")):
                        ei += 1
                    continue
                if rc == UInt8(ord('"')) or rc == UInt8(ord("'")):
                    ei = _skip_quoted_bytes(b, ei)
                    continue
                if rc == UInt8(ord("`")):
                    ei += 1
                    while (
                        ei < tail_end
                        and b[ei] != UInt8(ord("`"))
                        and b[ei] != UInt8(ord("\n"))
                    ):
                        ei += 1
                    if ei < tail_end and b[ei] == UInt8(ord("`")):
                        ei += 1
                    continue
                if rc == UInt8(ord("(")):
                    r_pd += 1
                elif rc == UInt8(ord(")")) and r_pd > 0:
                    r_pd -= 1
                elif rc == UInt8(ord("[")):
                    r_bd += 1
                elif rc == UInt8(ord("]")) and r_bd > 0:
                    r_bd -= 1
                elif rc == UInt8(ord("{")):
                    r_cd += 1
                elif rc == UInt8(ord("}")) and r_cd > 0:
                    r_cd -= 1
                elif r_pd == 0 and r_bd == 0 and r_cd == 0:
                    if (
                        ei + 1 < tail_end
                        and rc == UInt8(ord("-"))
                        and b[ei + 1] == UInt8(ord(">"))
                    ):
                        seg_fn = _starts_with_fn_type_head(b, ei + 2, tail_end)
                        ei += 2
                        continue
                    var prev_id = ei > rs and _is_ident_byte(b[ei - 1])
                    if (
                        not prev_id
                        and ei + 11 <= tail_end
                        and StringSpan(unsafe_from_utf8=b[ei : ei + 11])
                        == "__accesses("
                    ):
                        if seg_fn:
                            var ep = _find_matching_delim_bytes(
                                b[0:tail_end],
                                ei + 10,
                                UInt8(ord("(")),
                                UInt8(ord(")")),
                            )
                            if ep >= 0 and _has_top_level_arrow_after(
                                b, ep + 1, tail_end
                            ):
                                ei = ep + 1
                                continue
                        break
                    if (
                        not prev_id
                        and ei + 4 <= tail_end
                        and StringSpan(unsafe_from_utf8=b[ei : ei + 4])
                        == "abi("
                    ):
                        if seg_fn:
                            var ep = _find_matching_delim_bytes(
                                b[0:tail_end],
                                ei + 3,
                                UInt8(ord("(")),
                                UInt8(ord(")")),
                            )
                            if ep >= 0 and _has_top_level_arrow_after(
                                b, ep + 1, tail_end
                            ):
                                ei = ep + 1
                                continue
                        break
                    if (
                        not prev_id
                        and ei + 5 <= tail_end
                        and (
                            ei + 5 == tail_end or not _is_ident_byte(b[ei + 5])
                        )
                        and StringSpan(unsafe_from_utf8=b[ei : ei + 5])
                        == "where"
                    ):
                        break
                ei += 1
            var ret_s = _trim(
                _strip_comments_preserve_quotes(
                    String(StringSpan(unsafe_from_utf8=b[rs:ei]))
                )
            )
            if ret_s.byte_length() > 0:
                out.return_type = ret_s^
                out.has_explicit_return = True
            continue
        if (
            ei + 11 <= tail_end
            and StringSpan(unsafe_from_utf8=b[ei : ei + 11]) == "__accesses("
        ):
            var end_ac = _find_matching_delim_bytes(
                b[0:tail_end], ei + 10, UInt8(ord("(")), UInt8(ord(")"))
            )
            if end_ac < 0:
                break
            var inner_ac = _trim(
                StringSpan(unsafe_from_utf8=b[ei + 11 : end_ac])
            )
            _parse_accesses_into_fn_type(inner_ac, out)
            ei = end_ac + 1
            continue
        if (
            ei + 4 <= tail_end
            and StringSpan(unsafe_from_utf8=b[ei : ei + 4]) == "abi("
        ):
            var end_ab = _find_matching_delim_bytes(
                b[0:tail_end], ei + 3, UInt8(ord("(")), UInt8(ord(")"))
            )
            if end_ab < 0:
                break
            var abi_arg = _trim(StringSpan(unsafe_from_utf8=b[ei + 4 : end_ab]))
            if (
                abi_arg == ".c"
                or abi_arg == "CallingConvention.c"
                or abi_arg == '"C"'
                or abi_arg == "'C'"
                or abi_arg == '"c"'
                or abi_arg == "'c'"
            ):
                out.abi_kind = ABI_C
            ei = end_ab + 1
            continue
        if _is_ident_byte(ec):
            var ks = ei
            while ei < tail_end and _is_ident_byte(b[ei]):
                ei += 1
            var kw = StringSpan(unsafe_from_utf8=b[ks:ei])
            if kw == "thin":
                if out.is_thin:
                    out.dup_thin = True
                if out.closure_convention != CLOSURE_CONV_NONE:
                    out.thin_conv_conflict = True
                out.is_thin = True
            elif kw == "capturing":
                out.has_capturing = True
            elif kw == "escaping":
                out.has_escaping = True
            elif kw == "register_passable":
                out.has_register_passable = True
            elif kw == "imm":
                if out.is_thin:
                    out.thin_conv_conflict = True
                if out.closure_convention != CLOSURE_CONV_NONE:
                    out.dup_closure_conv = True
                out.closure_convention = CLOSURE_CONV_IMM
            elif kw == "mut":
                if out.is_thin:
                    out.thin_conv_conflict = True
                if out.closure_convention != CLOSURE_CONV_NONE:
                    out.dup_closure_conv = True
                out.closure_convention = CLOSURE_CONV_MUT
            elif kw == "deinit":
                if out.is_thin:
                    out.thin_conv_conflict = True
                if out.closure_convention != CLOSURE_CONV_NONE:
                    out.dup_closure_conv = True
                out.closure_convention = CLOSURE_CONV_DEINIT
            elif kw == "var" or kw == "ref":
                out.invalid_closure_conv_kw = String(kw)
            elif kw == "raises":
                out.raises = True
                var r_next = _skip_ws_and_comments_bytes(b, ei)
                if r_next < tail_end and _is_ident_byte(b[r_next]):
                    var re = r_next
                    while re < tail_end and _is_ident_byte(b[re]):
                        re += 1
                    var maybe_err = StringSpan(unsafe_from_utf8=b[r_next:re])
                    if not _is_effect_keyword(maybe_err) and maybe_err != "abi":
                        # Include optional `[...]` on thrown type.
                        var r_after = _skip_ws_and_comments_bytes(b, re)
                        if r_after < tail_end and b[r_after] == UInt8(ord("[")):
                            var rc = _find_matching_delim_bytes(
                                b[0:tail_end],
                                r_after,
                                UInt8(ord("[")),
                                UInt8(ord("]")),
                            )
                            if rc >= 0:
                                re = rc + 1
                        out.raises_type = String(
                            StringSpan(unsafe_from_utf8=b[r_next:re])
                        )
                        ei = re
                    else:
                        out.raises_type = String("Error")
                else:
                    out.raises_type = String("Error")
            elif kw == "where":
                var raw_w = _trim(StringSpan(unsafe_from_utf8=b[ei:tail_end]))
                var pw = parse_where_constraint_text(raw_w)
                var wtxt = _norm_where_text(pw.cond_text)
                if wtxt.byte_length() > 0:
                    out.where_clauses.append(
                        WhereClauseSig(
                            text=wtxt,
                            message=pw.message,
                            has_message=pw.has_message,
                            orig_text=wtxt,
                        )
                    )
                ei = tail_end
            continue
        ei += 1
    _ = saw_arrow
    out.is_closure_trait = not out.is_thin and out.abi_kind == ABI_MOJO
    return out^


def _item_kind_to_core_decl_kind(ik: ItemKind) -> CoreDeclKind:
    if ik == ItemKind.FUNC:
        return CoreDeclKind.FN
    if ik == ItemKind.STRUCT:
        return CoreDeclKind.STRUCT
    if ik == ItemKind.TRAIT:
        return CoreDeclKind.TRAIT
    if ik == ItemKind.ENUM:
        return CoreDeclKind.ENUM
    if ik == ItemKind.UNION:
        return CoreDeclKind.UNION
    if ik == ItemKind.EXTENSION:
        return CoreDeclKind.EXTENSION
    if ik == ItemKind.ALIAS or ik == ItemKind.COMPTIME:
        return CoreDeclKind.ALIAS
    if ik == ItemKind.VAR or ik == ItemKind.VARIANT:
        return CoreDeclKind.FIELD
    return CoreDeclKind.MODULE


def _infer_opted_in_package_name(file_path: String) -> String:
    var bs = file_path.as_bytes()
    var n = len(bs)
    var end = n
    # Skip trailing filename component; walk parent directory segments.
    while end > 0 and bs[end - 1] != UInt8(ord("/")):
        end -= 1
    while end > 0:
        while end > 0 and bs[end - 1] == UInt8(ord("/")):
            end -= 1
        var seg_end = end
        while end > 0 and bs[end - 1] != UInt8(ord("/")):
            end -= 1
        var seg = StringSpan(unsafe_from_utf8=bs[end:seg_end])
        if seg == "std":
            return String("std")
        if seg == "test_std_mock":
            return String("test_std_mock")
    return String("")


def _unescape_dec_str(raw: String) -> String:
    var bs = raw.as_bytes()
    var n = len(bs)
    if n == 0:
        return String("")
    var out = String("")
    var i = 0
    while i < n:
        if bs[i] == UInt8(ord("\\")) and i + 1 < n:
            var nx = bs[i + 1]
            if nx == UInt8(ord("n")):
                out += "\n"
            elif nx == UInt8(ord("t")):
                out += "\t"
            elif nx == UInt8(ord("r")):
                out += "\r"
            else:
                out += String(raw[byte = i + 1 : i + 2])
            i += 2
            continue
        out += String(raw[byte = i : i + 1])
        i += 1
    return out^


def _parse_dec_string_at(
    bs: Span[UInt8, _], start: Int
) -> Tuple[Bool, String, Int]:
    var n = len(bs)
    var p = _skip_ws_and_comments_bytes(bs, start)
    if p >= n:
        return (False, String(""), p)
    var q = bs[p]
    if q != UInt8(ord('"')) and q != UInt8(ord("'")):
        return (False, String(""), p)
    var triple = p + 2 < n and bs[p + 1] == q and bs[p + 2] == q
    var body_start = p + 3 if triple else p + 1
    var i = body_start
    while i < n:
        if bs[i] == UInt8(ord("\\")) and i + 1 < n:
            i += 2
            continue
        if triple:
            if i + 2 < n and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                var inner = String(
                    StringSpan(unsafe_from_utf8=bs[body_start:i])
                )
                return (True, _unescape_dec_str(inner), i + 3)
        elif bs[i] == q:
            var inner = String(StringSpan(unsafe_from_utf8=bs[body_start:i]))
            return (True, _unescape_dec_str(inner), i + 1)
        i += 1
    return (False, String(""), n)


def _parse_dec_single_arg(tail: String) -> Tuple[String, String]:
    """Return `(arg_kind_or_kw, value)` for a single-arg stability decorator."""
    var bs = tail.as_bytes()
    var n = len(bs)
    var p = _skip_ws_and_comments_bytes(bs, 0)
    if p >= n or bs[p] != UInt8(ord("(")):
        return (String(""), String(""))
    p = _skip_ws_and_comments_bytes(bs, p + 1)
    if p >= n or bs[p] == UInt8(ord(")")):
        return (String(""), String(""))
    # Check keyword form: ident '=' value
    if _is_ident_byte(bs[p]) and not (
        bs[p] >= UInt8(ord("0")) and bs[p] <= UInt8(ord("9"))
    ):
        var ks = p
        while p < n and _is_ident_byte(bs[p]):
            p += 1
        var kw = String(StringSpan(unsafe_from_utf8=bs[ks:p]))
        var q = _skip_ws_and_comments_bytes(bs, p)
        if q < n and bs[q] == UInt8(ord("=")):
            var vs = _skip_ws_and_comments_bytes(bs, q + 1)
            if kw == "use":
                var id_s = vs
                if (
                    id_s + 2 < n
                    and bs[id_s] == UInt8(ord("`"))
                    and _is_ident_byte(bs[id_s + 1])
                    and not (
                        bs[id_s + 1] >= UInt8(ord("0"))
                        and bs[id_s + 1] <= UInt8(ord("9"))
                    )
                ):
                    var id_e = id_s + 1
                    while id_e < n and _is_ident_byte(bs[id_e]):
                        id_e += 1
                    if id_e < n and bs[id_e] == UInt8(ord("`")):
                        var after = _skip_ws_and_comments_bytes(bs, id_e + 1)
                        if after < n and (
                            bs[after] == UInt8(ord(")"))
                            or bs[after] == UInt8(ord(","))
                        ):
                            return (
                                String("use"),
                                String(
                                    StringSpan(
                                        unsafe_from_utf8=bs[id_s + 1 : id_e]
                                    )
                                ),
                            )
                    return (String(""), String(""))
                if (
                    id_s < n
                    and _is_ident_byte(bs[id_s])
                    and not (
                        bs[id_s] >= UInt8(ord("0"))
                        and bs[id_s] <= UInt8(ord("9"))
                    )
                ):
                    var id_e = id_s
                    while id_e < n and _is_ident_byte(bs[id_e]):
                        id_e += 1
                    var after = _skip_ws_and_comments_bytes(bs, id_e)
                    if after < n and (
                        bs[after] == UInt8(ord(")"))
                        or bs[after] == UInt8(ord(","))
                    ):
                        return (
                            String("use"),
                            String(StringSpan(unsafe_from_utf8=bs[id_s:id_e])),
                        )
                return (String(""), String(""))
            var sp = _parse_dec_string_at(bs, vs)
            if sp[0]:
                var after = _skip_ws_and_comments_bytes(bs, sp[2])
                if after < n and (
                    bs[after] == UInt8(ord(")")) or bs[after] == UInt8(ord(","))
                ):
                    return (kw^, sp[1].copy())
            return (String(""), String(""))
    # Positional string literal
    var pos_sp = _parse_dec_string_at(bs, p)
    if pos_sp[0]:
        var after = _skip_ws_and_comments_bytes(bs, pos_sp[2])
        if after < n and (
            bs[after] == UInt8(ord(")")) or bs[after] == UInt8(ord(","))
        ):
            return (String("reason"), pos_sp[1].copy())
    return (String(""), String(""))


def _item_node_start_byte(
    arena: GreenArena, root: GreenHandle, it: ItemTree, item_idx: Int
) -> Optional[UInt32]:
    """Resolve the absolute `start_byte` of `it.items[item_idx].node_handle` under `root`.
    """
    if item_idx < 0 or item_idx >= len(it.items) or not root.is_node():
        return None
    var chain = List[Int]()
    var cur = item_idx
    var steps = 0
    while cur >= 0 and cur < len(it.items) and steps <= len(it.items):
        chain.append(cur)
        var p = Int(it.items[cur].parent_idx)
        if p < 0:
            break
        cur = p
        steps += 1
    if steps > len(it.items):
        return None
    var scope = root
    var off: UInt32 = 0
    var depth = len(chain)
    for k in range(depth):
        var ci = chain[depth - 1 - k]
        var target = it.items[ci].node_handle
        if not scope.is_node():
            return None
        var nc = arena.node_child_count(scope)
        var found = False
        for i in range(nc):
            var ch = arena.node_child_at(scope, i)
            if ch == target:
                found = True
                break
            off += arena.child_text_len(ch)
        if not found:
            return None
        if ci != item_idx:
            if not target.is_node():
                return None
            var tnc = arena.node_child_count(target)
            var found_blk = False
            for j in range(tnc):
                var tch = arena.node_child_at(target, j)
                if arena.child_kind(tch) == SyntaxKind.BLOCK:
                    scope = tch
                    found_blk = True
                    break
                off += arena.child_text_len(tch)
            if not found_blk:
                return None
    return Optional(off)


def _decl_keyword_offset(
    arena: GreenArena, node: GreenHandle, item_anchor: UInt32
) -> Tuple[UInt32, UInt32]:
    """Return `(abs_offset, byte_len)` pointing at the declaration header keyword (skipping decorators/trivia).
    """
    if not node.is_node():
        return (item_anchor, UInt32(0))
    var off = item_anchor
    var nc = arena.node_child_count(node)
    for i in range(nc):
        var ch = arena.node_child_at(node, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.HEADER and ch.is_node():
            var hc = arena.node_child_count(ch)
            var hoff = off
            for j in range(hc):
                var hch = arena.node_child_at(ch, j)
                var hck = arena.child_kind(hch)
                var hlen = arena.child_text_len(hch)
                if (
                    hck != SyntaxKind.DECORATOR
                    and hck != SyntaxKind.TRIVIA_GROUP
                    and not hck.is_trivia()
                ):
                    return (hoff, hlen)
                hoff += hlen
            return (off, arena.child_text_len(ch))
        if (
            ck != SyntaxKind.DECORATOR
            and ck != SyntaxKind.TRIVIA_GROUP
            and not ck.is_trivia()
        ):
            return (off, arena.child_text_len(ch))
        off += arena.child_text_len(ch)
    return (item_anchor, arena.child_text_len(node))


def _apply_decorators(
    arena: GreenArena, hdr: GreenHandle, mut sig: DeclSignature
):
    var n = arena.node_child_count(hdr)
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        if arena.child_kind(ch) != SyntaxKind.DECORATOR:
            continue
        var dtext = _trim(_node_text(arena, ch))
        var bs = dtext.as_bytes()
        var s = 0
        while s < len(bs) and (
            bs[s] == UInt8(ord(" "))
            or bs[s] == UInt8(ord("\t"))
            or bs[s] == UInt8(ord("@"))
        ):
            s += 1
        var e = s
        while e < len(bs) and _is_ident_byte(bs[e]):
            e += 1
        var dname = String(StringSpan(unsafe_from_utf8=bs[s:e]))
        var tail = String(StringSpan(unsafe_from_utf8=bs[e:]))
        if dname == "staticmethod":
            sig.is_static = True
        elif dname == "implicit":
            sig.is_implicit_conversion = True
        elif dname == "doc_hidden":
            sig.has_doc_hidden = True
        elif dname == "stable":
            sig.is_stable = True
            sig.is_stability_tracked = True
            var arg = _parse_dec_single_arg(tail)
            if arg[0] == "since" and arg[1].byte_length() > 0:
                sig.stable_since = arg[1].copy()
                sig.since_version = arg[1].copy()
        elif dname == "deprecated":
            sig.is_deprecated = True
            var arg = _parse_dec_single_arg(tail)
            if arg[0] == "reason":
                sig.deprecated_message = arg[1].copy()
            elif arg[0] == "use" and arg[1].byte_length() > 0:
                sig.deprecated_replacement = arg[1].copy()
                sig.deprecated_message = String(
                    t"'{sig.name}' is deprecated, use '{arg[1]}' instead"
                )
        elif dname == "unavailable":
            sig.is_unavailable = True
            var arg = _parse_dec_single_arg(tail)
            if arg[0] == "reason":
                sig.unavailable_reason = arg[1].copy()
            elif arg[0] == "use" and arg[1].byte_length() > 0:
                sig.unavailable_replacement = arg[1].copy()
                sig.unavailable_reason = String(
                    t"'{sig.name}' is unavailable, use '{arg[1]}' instead"
                )


# upstream: Mojo/lib/MojoParser/Signatures.cpp:TypeCheckedFnSignature
def _build_decl_signature_from_cst_named(
    arena: GreenArena,
    item: ItemEntry,
    name: String,
    decl_id: DeclId = DeclId.INVALID,
    owner_name: String = "",
    is_method: Bool = False,
) -> AnalysisResult[DeclSignature]:
    """Build a `DeclSignature` from a CST `ItemEntry` via `ast_views` (`FnDef`, `StructDef`, etc.).
    """
    var kind = _item_kind_to_core_decl_kind(item.kind)
    var sig = DeclSignature(name, kind, decl_id, name, owner_name)
    sig.is_method = is_method or owner_name.byte_length() > 0

    var hdr = GreenHandle.INVALID
    if case .some(fn_view) = FnDef.cast(arena, item.node_handle):
        sig.is_async = fn_view.is_async(arena)
        if not _find_child(
            arena, item.node_handle, SyntaxKind.HEADER
        ).is_valid():
            sig.raises = fn_view.has_raises(arena)
        var pls = fn_view.param_lists(arena)
        for i in range(len(pls)):
            var raw_pl = _node_text(arena, pls[i].handle)
            if pls[i].is_type_params(arena):
                var parsed_p = _parse_entry_list(raw_pl, True)
                sig.params = parsed_p[1].copy()
            else:
                var parsed_a = _parse_entry_list(raw_pl, False)
                sig.args = parsed_a[0].copy()
        if case .some(h) = fn_view.header(arena):
            hdr = h
    elif case .some(st_view) = StructDef.cast(arena, item.node_handle):
        var pls = st_view.param_lists(arena)
        for i in range(len(pls)):
            if pls[i].is_type_params(arena):
                var parsed_p = _parse_entry_list(
                    _node_text(arena, pls[i].handle), True
                )
                sig.params = parsed_p[1].copy()
        if case .some(h) = st_view.header(arena):
            hdr = h
    elif case .some(tr_view) = TraitDef.cast(arena, item.node_handle):
        var pls = tr_view.param_lists(arena)
        for i in range(len(pls)):
            if pls[i].is_type_params(arena):
                var parsed_p = _parse_entry_list(
                    _node_text(arena, pls[i].handle), True
                )
                sig.params = parsed_p[1].copy()
        if case .some(h) = tr_view.header(arena):
            hdr = h
    elif case .some(en_view) = EnumDef.cast(arena, item.node_handle):
        if case .some(h) = en_view.header(arena):
            hdr = h
    elif case .some(un_view) = UnionDef.cast(arena, item.node_handle):
        if case .some(h) = un_view.header(arena):
            hdr = h
    elif case .some(al_view) = AliasDef.cast(arena, item.node_handle):
        if case .some(h) = al_view.header(arena):
            hdr = h
    elif case .some(var_view) = VarDef.cast(arena, item.node_handle):
        if case .some(h) = var_view.header(arena):
            hdr = h
    else:
        hdr = _find_child(arena, item.node_handle, SyntaxKind.HEADER)

    if not hdr.is_valid():
        return AnalysisResult[DeclSignature].known(sig^)

    _apply_decorators(arena, hdr, sig)

    var hdr_text = _node_text(arena, hdr)
    if kind == CoreDeclKind.FN:
        _parse_header_effects(hdr_text, sig)
        for i in range(len(sig.args)):
            if (
                sig.is_init
                and sig.args[i].convention == ArgConvention.OUT
                and sig.args[i].name == "self"
            ):
                sig.args[i].is_self = True
                sig.has_out_self_result = True
    elif kind == CoreDeclKind.STRUCT:
        var s_hdr = hdr_text
        var sb = s_hdr.as_bytes()
        var s_tail_end = len(sb)
        var spd = 0
        var sbd = 0
        var scd = 0
        var si = 0
        while si < len(sb):
            var sc = sb[si]
            if sc == UInt8(ord("#")):
                while si < len(sb) and sb[si] != UInt8(ord("\n")):
                    si += 1
                continue
            if sc == UInt8(ord('"')) or sc == UInt8(ord("'")):
                si = _skip_quoted_bytes(sb, si)
                continue
            if sc == UInt8(ord("(")):
                spd += 1
            elif sc == UInt8(ord(")")) and spd > 0:
                spd -= 1
            elif sc == UInt8(ord("[")):
                sbd += 1
            elif sc == UInt8(ord("]")) and sbd > 0:
                sbd -= 1
            elif sc == UInt8(ord("{")):
                scd += 1
            elif sc == UInt8(ord("}")) and scd > 0:
                scd -= 1
            elif sc == UInt8(ord(":")) and spd == 0 and sbd == 0 and scd == 0:
                s_tail_end = si
                break
            si += 1
        var sw_starts = List[Int]()
        var sw_ends = List[Int]()
        var scur = -1
        spd = 0
        sbd = 0
        scd = 0
        si = 0
        while si < s_tail_end:
            var sc = sb[si]
            if sc == UInt8(ord("#")):
                while si < s_tail_end and sb[si] != UInt8(ord("\n")):
                    si += 1
                continue
            if sc == UInt8(ord('"')) or sc == UInt8(ord("'")):
                si = _skip_quoted_bytes(sb, si)
                continue
            if sc == UInt8(ord("(")):
                spd += 1
            elif sc == UInt8(ord(")")) and spd > 0:
                spd -= 1
            elif sc == UInt8(ord("[")):
                sbd += 1
            elif sc == UInt8(ord("]")) and sbd > 0:
                sbd -= 1
            elif sc == UInt8(ord("{")):
                scd += 1
            elif sc == UInt8(ord("}")) and scd > 0:
                scd -= 1
            elif spd == 0 and sbd == 0 and scd == 0 and si + 5 <= s_tail_end:
                var prev_ok = si == 0 or not _is_ident_byte(sb[si - 1])
                var next_ok = si + 5 < s_tail_end and (
                    sb[si + 5] == UInt8(ord(" "))
                    or sb[si + 5] == UInt8(ord("\t"))
                    or sb[si + 5] == UInt8(ord("\r"))
                    or sb[si + 5] == UInt8(ord("\n"))
                    or sb[si + 5] == UInt8(ord("("))
                )
                if (
                    prev_ok
                    and next_ok
                    and StringSpan(unsafe_from_utf8=sb[si : si + 5]) == "where"
                ):
                    if scur >= 0:
                        sw_ends.append(si)
                    sw_starts.append(si + 5)
                    scur = si + 5
                    si += 5
                    continue
            si += 1
        if scur >= 0:
            sw_ends.append(s_tail_end)
            for swi in range(len(sw_starts)):
                var raw_sw = _trim(
                    StringSpan(
                        unsafe_from_utf8=sb[sw_starts[swi] : sw_ends[swi]]
                    )
                )
                var pw_s = parse_where_constraint_text(raw_sw)
                var sw_txt = _norm_where_text(pw_s.cond_text)
                if sw_txt.byte_length() > 0:
                    sig.where_clauses.append(
                        WhereClauseSig(
                            text=sw_txt,
                            message=pw_s.message,
                            has_message=pw_s.has_message,
                            orig_text=sw_txt,
                        )
                    )
    elif kind == CoreDeclKind.ALIAS:
        var alias_off = _skip_leading_decorators_bytes(hdr_text.as_bytes(), 0)
        var alias_hdr = _trim(
            StringSpan(unsafe_from_utf8=hdr_text.as_bytes()[alias_off:])
        )
        var eq_pos = _find_top_level_assign_eq(alias_hdr)
        if eq_pos >= 0:
            sig.alias_value = _strip_trailing_top_level_comment(
                String(
                    StringSpan(
                        unsafe_from_utf8=alias_hdr.as_bytes()[eq_pos + 1 :]
                    )
                )
            )
            var lhs = _trim(
                StringSpan(unsafe_from_utf8=alias_hdr.as_bytes()[:eq_pos])
            )
            var lb_bytes = lhs.as_bytes()
            var lb_pos = -1
            var lp_d = 0
            var br_d = 0
            var bk_d = 0
            var li_p = _skip_ws_and_comments_bytes(lb_bytes, 0)
            if li_p < len(lb_bytes) and _is_ident_byte(lb_bytes[li_p]):
                var ks = li_p
                while li_p < len(lb_bytes) and _is_ident_byte(lb_bytes[li_p]):
                    li_p += 1
                var kw = StringSpan(unsafe_from_utf8=lb_bytes[ks:li_p])
                if kw == "comptime" or kw == "alias":
                    li_p = _skip_ws_and_comments_bytes(lb_bytes, li_p)
                else:
                    li_p = ks
            while li_p < len(lb_bytes):
                var lc = lb_bytes[li_p]
                if lc == UInt8(ord("#")):
                    while li_p < len(lb_bytes) and lb_bytes[li_p] != UInt8(
                        ord("\n")
                    ):
                        li_p += 1
                    continue
                if lc == UInt8(ord('"')) or lc == UInt8(ord("'")):
                    li_p = _skip_quoted_bytes(lb_bytes, li_p)
                    continue
                if lc == UInt8(ord("`")):
                    li_p += 1
                    while (
                        li_p < len(lb_bytes)
                        and lb_bytes[li_p] != UInt8(ord("`"))
                        and lb_bytes[li_p] != UInt8(ord("\n"))
                        and lb_bytes[li_p] != UInt8(ord("\r"))
                    ):
                        li_p += 1
                    if li_p < len(lb_bytes) and lb_bytes[li_p] == UInt8(
                        ord("`")
                    ):
                        li_p += 1
                    continue
                if lc == UInt8(ord("(")):
                    lp_d += 1
                elif lc == UInt8(ord(")")) and lp_d > 0:
                    lp_d -= 1
                elif lc == UInt8(ord("{")):
                    br_d += 1
                elif lc == UInt8(ord("}")) and br_d > 0:
                    br_d -= 1
                elif lc == UInt8(ord("[")):
                    if lp_d == 0 and br_d == 0 and bk_d == 0:
                        lb_pos = li_p
                        break
                    bk_d += 1
                elif lc == UInt8(ord("]")) and bk_d > 0:
                    bk_d -= 1
                elif (
                    lc == UInt8(ord(":"))
                    and lp_d == 0
                    and br_d == 0
                    and bk_d == 0
                ):
                    break
                li_p += 1
            if lb_pos >= 0:
                var rb_pos = _find_matching_delim_bytes(
                    lb_bytes, lb_pos, UInt8(ord("[")), UInt8(ord("]"))
                )
                if rb_pos > lb_pos:
                    var parsed_ap = _parse_entry_list(
                        String(
                            StringSpan(
                                unsafe_from_utf8=lb_bytes[lb_pos : rb_pos + 1]
                            )
                        ),
                        True,
                    )
                    sig.params = parsed_ap[1].copy()
            var cp = _find_top_level_char(lhs, UInt8(ord(":")))
            if cp >= 0:
                sig.alias_type = _strip_trailing_top_level_comment(
                    String(
                        StringSpan(unsafe_from_utf8=lhs.as_bytes()[cp + 1 :])
                    )
                )
            # Extract trailing `where` clauses on `comptime Alias[N: Int] where ... = ...`.
            var al_b = lhs.as_bytes()
            var al_n = len(al_b)
            var apd = 0
            var abd = 0
            var acd = 0
            var aw_starts = List[Int]()
            var aw_ends = List[Int]()
            var acur = -1
            var awi = 0
            while awi < al_n:
                var ac = al_b[awi]
                if ac == UInt8(ord("#")):
                    while awi < al_n and al_b[awi] != UInt8(ord("\n")):
                        awi += 1
                    continue
                if ac == UInt8(ord('"')) or ac == UInt8(ord("'")):
                    awi = _skip_quoted_bytes(al_b, awi)
                    continue
                if ac == UInt8(ord("(")):
                    apd += 1
                elif ac == UInt8(ord(")")) and apd > 0:
                    apd -= 1
                elif ac == UInt8(ord("[")):
                    abd += 1
                elif ac == UInt8(ord("]")) and abd > 0:
                    abd -= 1
                elif ac == UInt8(ord("{")):
                    acd += 1
                elif ac == UInt8(ord("}")) and acd > 0:
                    acd -= 1
                elif apd == 0 and abd == 0 and acd == 0 and awi + 5 <= al_n:
                    var prev_ok = awi == 0 or not _is_ident_byte(al_b[awi - 1])
                    var next_ok = awi + 5 < al_n and (
                        al_b[awi + 5] == UInt8(ord(" "))
                        or al_b[awi + 5] == UInt8(ord("\t"))
                        or al_b[awi + 5] == UInt8(ord("\r"))
                        or al_b[awi + 5] == UInt8(ord("\n"))
                        or al_b[awi + 5] == UInt8(ord("("))
                    )
                    if (
                        prev_ok
                        and next_ok
                        and StringSpan(unsafe_from_utf8=al_b[awi : awi + 5])
                        == "where"
                    ):
                        if acur >= 0:
                            aw_ends.append(awi)
                        aw_starts.append(awi + 5)
                        acur = awi + 5
                        awi += 5
                        continue
                awi += 1
            if acur >= 0:
                aw_ends.append(al_n)
                for aw_i in range(len(aw_starts)):
                    var raw_aw = _trim(
                        StringSpan(
                            unsafe_from_utf8=al_b[
                                aw_starts[aw_i] : aw_ends[aw_i]
                            ]
                        )
                    )
                    var pw_a = parse_where_constraint_text(raw_aw)
                    var aw_txt = _norm_where_text(pw_a.cond_text)
                    if aw_txt.byte_length() > 0:
                        sig.where_clauses.append(
                            WhereClauseSig(
                                text=aw_txt,
                                message=pw_a.message,
                                has_message=pw_a.has_message,
                                orig_text=aw_txt,
                            )
                        )
        else:
            var cp = _find_top_level_char(alias_hdr, UInt8(ord(":")))
            if cp >= 0:
                sig.alias_type = _strip_trailing_top_level_comment(
                    String(
                        StringSpan(
                            unsafe_from_utf8=alias_hdr.as_bytes()[cp + 1 :]
                        )
                    )
                )
    elif kind == CoreDeclKind.FIELD or kind == CoreDeclKind.GLOBAL:
        var trimmed_hdr = _trim(hdr_text)
        var is_case = _starts_with(trimmed_hdr, "case ")
        var eq_pos = _find_top_level_char(hdr_text, UInt8(ord("=")))
        var lhs = hdr_text
        if eq_pos >= 0:
            sig.alias_value = _trim(
                StringSpan(unsafe_from_utf8=hdr_text.as_bytes()[eq_pos + 1 :])
            )
            lhs = _trim(
                StringSpan(unsafe_from_utf8=hdr_text.as_bytes()[:eq_pos])
            )
        var cp = _find_top_level_char(lhs, UInt8(ord(":")))
        if cp >= 0:
            sig.return_type = _trim(
                StringSpan(unsafe_from_utf8=lhs.as_bytes()[cp + 1 :])
            )
        if is_case:
            sig.is_enum_case = True
            if (
                sig.return_type.byte_length() == 0
                and owner_name.byte_length() > 0
            ):
                sig.return_type = owner_name.copy()

    return AnalysisResult[DeclSignature].known(sig^)


def build_decl_signature_from_cst(
    arena: GreenArena,
    item: ItemEntry,
    interner: StringInterner,
    decl_id: DeclId = DeclId.INVALID,
    owner_name: String = "",
    is_method: Bool = False,
) -> AnalysisResult[DeclSignature]:
    """Build a `DeclSignature` from a source CST `ItemEntry` via `ast_views` / `HEADER`.
    """
    var name = interner.resolve(item.name)
    return _build_decl_signature_from_cst_named(
        arena, item, name, decl_id, owner_name, is_method
    )


def _apply_struct_decorators(
    arena: GreenArena,
    decs: List[GreenHandle],
    mut layout: StructLayout,
):
    for i in range(len(decs)):
        var dt = _trim(_node_text(arena, decs[i]))
        if _starts_with(dt, "@fieldwise_init"):
            layout.has_fieldwise_init_decorator = True
            if _contains(dt, '"implicit"') or _contains(dt, "'implicit'"):
                layout.fieldwise_init_implicit = True
        elif _starts_with(dt, "@register_passable"):
            if _contains(dt, '"trivial"') or _contains(dt, "'trivial'"):
                layout.convention = StructConvention.REGISTER_PASSABLE_TRIVIAL
                layout.is_copyable = True
                layout.is_movable = True
            elif layout.convention == StructConvention.MEMORY_ONLY:
                layout.convention = StructConvention.REGISTER_PASSABLE
        elif _starts_with(dt, "@explicit_destroy"):
            layout.is_explicit_destroy = True
        elif _starts_with(dt, "@__transparent_wrapper"):
            layout.is_transparent_wrapper = True


def _apply_struct_conformances(raw_paren: String, mut layout: StructLayout):
    var inner = _strip_outer_delims(raw_paren, UInt8(ord("(")), UInt8(ord(")")))
    var parts = _split_top_level(inner, UInt8(ord(",")))
    for pi in range(len(parts)):
        var tr = _trim(parts[pi])
        if tr.byte_length() == 0:
            continue
        if tr == "Copyable" or tr == "ImplicitlyCopyable":
            layout.is_copyable = True
        elif tr == "Movable":
            layout.is_movable = True
        elif tr == "TrivialRegisterPassable":
            layout.convention = StructConvention.REGISTER_PASSABLE_TRIVIAL
            layout.is_copyable = True
            layout.is_movable = True
        elif (
            tr == "RegisterPassable"
            and layout.convention == StructConvention.MEMORY_ONLY
        ):
            layout.convention = StructConvention.REGISTER_PASSABLE
        layout.conformances.append(ConformanceSummarySig(tr))


def _record_explicit_method(name: String, mut layout: StructLayout):
    if name == "__init__":
        layout.has_explicit_init = True
    elif name == "__copyinit__":
        layout.has_explicit_copyinit = True
    elif name == "__moveinit__":
        layout.has_explicit_moveinit = True
    elif name == "__deinit__" or name == "__del__":
        layout.has_explicit_deinit = True


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:processFieldwiseInitDecorator
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
def _build_struct_layout_from_cst_named(
    arena: GreenArena,
    item: ItemEntry,
    name: String,
    decl_id: DeclId = DeclId.INVALID,
) -> AnalysisResult[StructLayout]:
    """Build a `StructLayout` with synthesized lifecycle methods via `ast_views`.
    """
    var kind = _item_kind_to_core_decl_kind(item.kind)
    var layout = StructLayout(name, kind, decl_id, name)

    if case .some(sv) = StructDef.cast(arena, item.node_handle):
        _apply_struct_decorators(arena, sv.decorators(arena), layout)
        var pls = sv.param_lists(arena)
        for i in range(len(pls)):
            var raw = _trim(_node_text(arena, pls[i].handle))
            if pls[i].is_type_params(arena):
                var parsed_p = _parse_entry_list(raw, True)
                layout.params = parsed_p[1].copy()
            elif _starts_with(raw, "("):
                _apply_struct_conformances(raw, layout)
        var fdefs = sv.fields(arena)
        for fi in range(len(fdefs)):
            var fhdr_opt = fdefs[fi].header(arena)
            if not fhdr_opt:
                continue
            var ft = _trim(_node_text(arena, fhdr_opt.value()))
            if _starts_with(ft, "var "):
                var tmp_ft = _trim(
                    StringSpan(unsafe_from_utf8=ft.as_bytes()[4:])
                )
                ft = tmp_ft^
            var eq_pos = _find_top_level_char(ft, UInt8(ord("=")))
            var fdef = String("")
            var lhs = ft
            if eq_pos >= 0:
                fdef = _trim(
                    StringSpan(unsafe_from_utf8=ft.as_bytes()[eq_pos + 1 :])
                )
                lhs = _trim(StringSpan(unsafe_from_utf8=ft.as_bytes()[:eq_pos]))
            var cp = _find_top_level_char(lhs, UInt8(ord(":")))
            var fname = lhs
            var ftype = String("")
            if cp >= 0:
                fname = _trim(StringSpan(unsafe_from_utf8=lhs.as_bytes()[:cp]))
                ftype = _trim(
                    StringSpan(unsafe_from_utf8=lhs.as_bytes()[cp + 1 :])
                )
            layout.fields.append(
                FieldSig(
                    fname,
                    ftype,
                    UInt32(fi),
                    TypeId.INVALID,
                    eq_pos >= 0,
                    fdef,
                    True,
                    False,
                    False,
                    not _starts_with(fname, "_"),
                    False,
                )
            )
        var mdefs = sv.methods(arena)
        for mi in range(len(mdefs)):
            _record_explicit_method(mdefs[mi].name(arena), layout)
    elif case .some(tv) = TraitDef.cast(arena, item.node_handle):
        _apply_struct_decorators(arena, tv.decorators(arena), layout)
        var mdefs = tv.methods(arena)
        for mi in range(len(mdefs)):
            _record_explicit_method(mdefs[mi].name(arena), layout)
    elif case .some(ev) = EnumDef.cast(arena, item.node_handle):
        _apply_struct_decorators(arena, ev.decorators(arena), layout)
        var mdefs = ev.methods(arena)
        for mi in range(len(mdefs)):
            _record_explicit_method(mdefs[mi].name(arena), layout)
    elif case .some(uv) = UnionDef.cast(arena, item.node_handle):
        _apply_struct_decorators(arena, uv.decorators(arena), layout)
        var mdefs = uv.methods(arena)
        for mi in range(len(mdefs)):
            _record_explicit_method(mdefs[mi].name(arena), layout)

    synthesize_struct_methods(layout)
    return AnalysisResult[StructLayout].known(layout^)


def build_struct_layout_from_cst(
    arena: GreenArena,
    item: ItemEntry,
    interner: StringInterner,
    decl_id: DeclId = DeclId.INVALID,
) -> AnalysisResult[StructLayout]:
    """Build a `StructLayout` with synthesized lifecycle methods from a CST struct/enum/union.
    """
    var name = interner.resolve(item.name)
    return _build_struct_layout_from_cst_named(arena, item, name, decl_id)


# ===-----------------------------------------------------------------------===#
# Demand-driven QueryDb-backed queries over `mo_v4.resolve.ResolverContext`
# ===-----------------------------------------------------------------------===#

comptime QUERY_KIND_STRUCT_LAYOUT: UInt16 = QUERY_KIND_USER_BASE + UInt16(10)


def _sig_query_key(decl_id: DeclId) -> QueryKey:
    return QueryKey.make(QUERY_KIND_SIGNATURE, UInt64(decl_id.raw), UInt64(0))


def _layout_query_key(decl_id: DeclId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_STRUCT_LAYOUT, UInt64(decl_id.raw), UInt64(0)
    )


def _build_base_field_sig(
    img: FrozenBaseImage,
    decl_id: DeclId,
    owner_base_decl_idx: UInt32,
    field_name: String,
) -> AnalysisResult[DeclSignature]:
    var owner_opt = img.decl_record(owner_base_decl_idx)
    if not owner_opt:
        return AnalysisResult[DeclSignature].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var owner_name = String(img.get_str(owner_opt.unsafe_value().name_sym))
    var fs = img.decl_fields(owner_base_decl_idx)
    for i in range(len(fs)):
        var fnm = String(img.get_str(fs[i].name_sym))
        if fnm == field_name:
            var sig = DeclSignature(
                fnm,
                CoreDeclKind.FIELD,
                decl_id,
                String(owner_name, ".", fnm),
                owner_name,
            )
            sig.return_type_id = TypeId(fs[i].type_id)
            sig.return_type = print_type_name(img, fs[i].type_id)
            if fs[i].default_expr != INVALID_RAW_ID:
                sig.alias_value = normalize_default_value(
                    img.format_param_expr(
                        fs[i].default_expr, quote_strings=True
                    ),
                    sig.return_type,
                )
            return AnalysisResult[DeclSignature].known(sig^)
    return AnalysisResult[DeclSignature].indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT
    )


def _ensure_source_item_tree(
    mut ctx: ResolverContext, file_id: FileId
) -> AnalysisResult[Bool]:
    """Ensure `file_id` is parsed and memoized in `ctx.state._item_trees` without copying.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    ctx.state._sync_single_file_input(ctx.db, file_id)
    var qres = ctx.db.fetch(
        QueryKey.make(QUERY_KIND_ITEM_TREE, UInt64(file_id.raw), UInt64(0)),
        ctx.state,
    )
    if qres.is_indeterminate():
        return AnalysisResult[Bool].indeterminate(qres.reason, qres.diag_id)
    if qres.is_failed():
        return AnalysisResult[Bool].failed(qres.diag_id)
    if file_id not in ctx.state._item_trees:
        return AnalysisResult[Bool].indeterminate(
            IndeterminateReason.UPSTREAM_ERROR
        )
    return AnalysisResult[Bool].known(True)


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp:synthesizeDeclSignature
# upstream: Mojo/lib/MojoParser/Signatures.cpp
def decl_signature(
    mut ctx: ResolverContext, decl_id: DeclId
) -> AnalysisResult[DeclSignature]:
    """Demand-driven signature query unified over `FrozenBaseImage` and source `ItemTree`.
    """
    var qk = _sig_query_key(decl_id)
    var begin_r = ctx.db.begin_query(qk)
    if begin_r != IndeterminateReason.NONE:
        return AnalysisResult[DeclSignature].indeterminate(begin_r)

    var bind_opt = ctx.state._decl_bindings.find(decl_id)
    if not bind_opt:
        ctx.db.abort_query()
        return AnalysisResult[DeclSignature].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var bind = bind_opt.value().copy()
    var res: AnalysisResult[DeclSignature]
    if (
        bind.source_kind == SYMBOL_ORIGIN_BASE
        or bind.source_kind == SYMBOL_ORIGIN_MODULE
    ):
        if not ctx.state.base_image:
            res = AnalysisResult[DeclSignature].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        elif bind.base_decl_idx != INVALID_RAW_ID:
            res = build_decl_signature_from_base_image(
                ctx.state.base_image.value(), DeclId(bind.base_decl_idx)
            )
            if res.is_known():
                var s = res.value.value().copy()
                s.decl_id = decl_id
                res = AnalysisResult[DeclSignature].known(s^)
        elif (
            bind.decl_kind == CoreDeclKind.FIELD.code
            and bind.owner_decl_id.is_valid()
        ):
            var owner_bind_opt = ctx.state._decl_bindings.find(
                bind.owner_decl_id
            )
            if (
                owner_bind_opt
                and owner_bind_opt.value().base_decl_idx != INVALID_RAW_ID
            ):
                res = _build_base_field_sig(
                    ctx.state.base_image.value(),
                    decl_id,
                    owner_bind_opt.value().base_decl_idx,
                    ctx.state.sym_interner.resolve(bind.name_sym),
                )
            else:
                res = AnalysisResult[DeclSignature].indeterminate(
                    IndeterminateReason.UNRESOLVED_IMPORT
                )
        else:
            var mod_nm = (
                bind.module_name if bind.module_name.byte_length()
                > 0 else ctx.state.sym_interner.resolve(bind.name_sym)
            )
            res = AnalysisResult[DeclSignature].known(
                DeclSignature(mod_nm, CoreDeclKind.MODULE, decl_id, mod_nm)
            )
    elif bind.source_kind == SYMBOL_ORIGIN_SOURCE:
        var ensure_res = _ensure_source_item_tree(ctx, bind.file_id)
        if ensure_res.is_indeterminate():
            ctx.db.abort_query()
            return AnalysisResult[DeclSignature].indeterminate(
                ensure_res.reason, ensure_res.diag_id
            )
        if ensure_res.is_failed():
            ctx.db.abort_query()
            return AnalysisResult[DeclSignature].failed(ensure_res.diag_id)
        var idx = Int(bind.item_idx)
        if (
            bind.file_id not in ctx.state._item_trees
            or bind.file_id not in ctx.state._green_trees
        ):
            res = AnalysisResult[DeclSignature].indeterminate(
                IndeterminateReason.UPSTREAM_ERROR
            )
        else:
            try:
                ref it = ctx.state._item_trees[bind.file_id]
                ref gt = ctx.state._green_trees[bind.file_id]
                if idx < 0 or idx >= len(it.items):
                    res = AnalysisResult[DeclSignature].indeterminate(
                        IndeterminateReason.UPSTREAM_ERROR
                    )
                else:
                    var owner_nm = String("")
                    var is_method = False
                    if (
                        bind.owner_decl_id.is_valid()
                        and bind.owner_decl_id in ctx.state._decl_bindings
                    ):
                        ref ob = ctx.state._decl_bindings[bind.owner_decl_id]
                        owner_nm = ctx.state.sym_interner.resolve(ob.name_sym)
                        is_method = True
                    var nm = ctx.state.sym_interner.resolve(it.items[idx].name)
                    res = _build_decl_signature_from_cst_named(
                        gt.arena[],
                        it.items[idx],
                        nm,
                        decl_id,
                        owner_nm,
                        is_method,
                    )
                    if res.is_known():
                        var enriched = res.value.value().copy()
                        if case .some(fpath) = ctx.state.vfs.path_for_file_id(
                            bind.file_id
                        ):
                            enriched.decl_file_path = fpath
                            enriched.package_name = (
                                _infer_opted_in_package_name(fpath)
                            )
                        if case .some(item_abs_off) = _item_node_start_byte(
                            gt.arena[], gt.root, it, idx
                        ):
                            var loc_pair = _decl_keyword_offset(
                                gt.arena[],
                                it.items[idx].node_handle,
                                item_abs_off,
                            )
                            enriched.decl_byte_offset = loc_pair[0]
                            enriched.decl_byte_len = loc_pair[1]
                        if enriched.package_name.byte_length() > 0:
                            enriched.is_stability_tracked = True
                        res = AnalysisResult[DeclSignature].known(enriched^)
            except err:
                _ = err
                res = AnalysisResult[DeclSignature].indeterminate(
                    IndeterminateReason.UPSTREAM_ERROR
                )
    else:
        res = AnalysisResult[DeclSignature].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )

    ctx.db.abort_query()
    return res^


# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
def struct_layout(
    mut ctx: ResolverContext, decl_id: DeclId
) -> AnalysisResult[StructLayout]:
    """Demand-driven struct layout & lifecycle synthesis query over `ResolverContext`.
    """
    var qk = _layout_query_key(decl_id)
    var begin_r = ctx.db.begin_query(qk)
    if begin_r != IndeterminateReason.NONE:
        return AnalysisResult[StructLayout].indeterminate(begin_r)

    var bind_opt = ctx.state._decl_bindings.find(decl_id)
    if not bind_opt:
        ctx.db.abort_query()
        return AnalysisResult[StructLayout].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var bind = bind_opt.value().copy()
    var res: AnalysisResult[StructLayout]
    if bind.source_kind == SYMBOL_ORIGIN_BASE:
        if not ctx.state.base_image or bind.base_decl_idx == INVALID_RAW_ID:
            res = AnalysisResult[StructLayout].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        else:
            res = build_struct_layout_from_base_image(
                ctx.state.base_image.value(), DeclId(bind.base_decl_idx)
            )
            if res.is_known():
                var lay = res.value.value().copy()
                lay.decl_id = decl_id
                res = AnalysisResult[StructLayout].known(lay^)
    elif bind.source_kind == SYMBOL_ORIGIN_SOURCE:
        var ensure_res = _ensure_source_item_tree(ctx, bind.file_id)
        if ensure_res.is_indeterminate():
            ctx.db.abort_query()
            return AnalysisResult[StructLayout].indeterminate(
                ensure_res.reason, ensure_res.diag_id
            )
        if ensure_res.is_failed():
            ctx.db.abort_query()
            return AnalysisResult[StructLayout].failed(ensure_res.diag_id)
        var idx = Int(bind.item_idx)
        if (
            bind.file_id not in ctx.state._item_trees
            or bind.file_id not in ctx.state._green_trees
        ):
            res = AnalysisResult[StructLayout].indeterminate(
                IndeterminateReason.UPSTREAM_ERROR
            )
        else:
            try:
                ref it = ctx.state._item_trees[bind.file_id]
                ref gt = ctx.state._green_trees[bind.file_id]
                if idx < 0 or idx >= len(it.items):
                    res = AnalysisResult[StructLayout].indeterminate(
                        IndeterminateReason.UPSTREAM_ERROR
                    )
                else:
                    var nm = ctx.state.sym_interner.resolve(it.items[idx].name)
                    res = _build_struct_layout_from_cst_named(
                        gt.arena[],
                        it.items[idx],
                        nm,
                        decl_id,
                    )
            except err:
                _ = err
                res = AnalysisResult[StructLayout].indeterminate(
                    IndeterminateReason.UPSTREAM_ERROR
                )
    else:
        res = AnalysisResult[StructLayout].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )

    ctx.db.abort_query()
    return res^


# ===-----------------------------------------------------------------------===#
# Revision-scoped memo cache for zero-copy signature & layout queries
# ===-----------------------------------------------------------------------===#


def _is_transient_indeterminate(reason: IndeterminateReason) -> Bool:
    return (
        reason == IndeterminateReason.CANCELLED
        or reason == IndeterminateReason.FUEL_EXHAUSTED
        or reason == IndeterminateReason.CYCLE
    )


struct SigMemoCache(Copyable, Movable):
    """Per-revision cache storing `DeclSignature` and `StructLayout` results by `DeclId`.
    """

    var synced_rev: UInt64
    var sig_entries: List[AnalysisResult[DeclSignature]]
    var sig_idx: Dict[UInt32, Int]
    var layout_entries: List[AnalysisResult[StructLayout]]
    var layout_idx: Dict[UInt32, Int]

    def __init__(out self):
        self.synced_rev = UInt64(0)
        self.sig_entries = List[AnalysisResult[DeclSignature]]()
        self.sig_idx = Dict[UInt32, Int]()
        self.layout_entries = List[AnalysisResult[StructLayout]]()
        self.layout_idx = Dict[UInt32, Int]()

    def clear(mut self):
        self.sig_entries.clear()
        self.sig_idx.clear()
        self.layout_entries.clear()
        self.layout_idx.clear()

    def sync_revision(mut self, rev: UInt64):
        """Invalidate cached entries when `rev` changes or capacity caps are exceeded.
        """
        if (
            rev != self.synced_rev
            or len(self.sig_entries) > 8192
            or len(self.layout_entries) > 4096
        ):
            self.clear()
            self.synced_rev = rev


def decl_signature_cached_idx(
    mut ctx: ResolverContext,
    mut cache: SigMemoCache,
    decl_id: DeclId,
) -> Int:
    """Return index into `cache.sig_entries` for `decl_id` (zero-copy `ref` read).

    Note: callers should borrow `cache.sig_entries[idx]` immediately before the
    next `*_cached_idx` call, since `sync_revision` clears when over capacity or
    on revision change. Bypasses cache hits under `debug_reverify`/`bypass_memo`.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    cache.sync_revision(ctx.db.revision.value)
    var can_use_cache = (
        not ctx.db.debug_reverify
        and not ctx.db.bypass_memo
        and ctx.db.fuel.check_cancel() == IndeterminateReason.NONE
    )
    if can_use_cache:
        if case .some(existing_idx) = cache.sig_idx.find(decl_id.raw):
            if existing_idx >= 0 and existing_idx < len(cache.sig_entries):
                return existing_idx

    var res = decl_signature(ctx, decl_id)
    var cacheable = (
        can_use_cache
        and ctx.db.revision.value == cache.synced_rev
        and not (
            res.is_indeterminate() and _is_transient_indeterminate(res.reason)
        )
    )
    var new_idx = len(cache.sig_entries)
    cache.sig_entries.append(res^)
    if cacheable:
        cache.sig_idx[decl_id.raw] = new_idx
    return new_idx


def decl_signature_cached(
    mut ctx: ResolverContext,
    mut cache: SigMemoCache,
    decl_id: DeclId,
) -> AnalysisResult[DeclSignature]:
    """Return a cached (revision-validated) `DeclSignature` result for `decl_id`.
    """
    var idx = decl_signature_cached_idx(ctx, cache, decl_id)
    return cache.sig_entries[idx].copy()


def struct_layout_cached_idx(
    mut ctx: ResolverContext,
    mut cache: SigMemoCache,
    decl_id: DeclId,
) -> Int:
    """Return index into `cache.layout_entries` for `decl_id` (zero-copy `ref` read).

    Note: callers should borrow `cache.layout_entries[idx]` immediately before
    the next `*_cached_idx` call, since `sync_revision` clears when over
    capacity or on revision change. Bypasses cache hits under
    `debug_reverify`/`bypass_memo`.
    """
    ctx.state._sync_all_tracked_files(ctx.db)
    cache.sync_revision(ctx.db.revision.value)
    var can_use_cache = (
        not ctx.db.debug_reverify
        and not ctx.db.bypass_memo
        and ctx.db.fuel.check_cancel() == IndeterminateReason.NONE
    )
    if can_use_cache:
        if case .some(existing_idx) = cache.layout_idx.find(decl_id.raw):
            if existing_idx >= 0 and existing_idx < len(cache.layout_entries):
                return existing_idx

    var res = struct_layout(ctx, decl_id)
    var cacheable = (
        can_use_cache
        and ctx.db.revision.value == cache.synced_rev
        and not (
            res.is_indeterminate() and _is_transient_indeterminate(res.reason)
        )
    )
    var new_idx = len(cache.layout_entries)
    cache.layout_entries.append(res^)
    if cacheable:
        cache.layout_idx[decl_id.raw] = new_idx
    return new_idx


def struct_layout_cached(
    mut ctx: ResolverContext,
    mut cache: SigMemoCache,
    decl_id: DeclId,
) -> AnalysisResult[StructLayout]:
    """Return a cached (revision-validated) `StructLayout` result for `decl_id`.
    """
    var idx = struct_layout_cached_idx(ctx, cache, decl_id)
    return cache.layout_entries[idx].copy()
