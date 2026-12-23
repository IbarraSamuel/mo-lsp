"""Unified signature, type, origin, PValue, docstring, and `.mojoc` virtual stub formatting."""

from std.collections import List, Optional, Set
from std.memory import bitcast
from std.os.path import basename
from mo_check.eval.assumptions import (
    _unwrap_builtin_dtype_scalar,
    _unwrap_nested_single_int_field,
    _unwrap_param_expr_to_value,
)
from mo_check.ir.arenas import IrArenas
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
)
from mo_check.ir.ids import (
    DeclId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import PValue, ParamExprNode
from mo_check.ir.std_symbols import StdSymbolKind
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.lifetimes.origin_utils import format_origin
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.mojoc.dialect_props import (
    DIALECT_LIT,
    LitAliasDeclProps,
    LitEnumCaseProps,
    LitFileModuleProps,
    LitFnProps,
    LitPackageProps,
    LitStructDeclProps,
    LitStructFieldProps,
    LitTraitDeclProps,
)
from mo_check.mojoc.materializer import BytecodeHandleCodec
from mo_check.mojoc.mlir_bytecode import MojocOpKind
from mo_check.sema.param_inf import unwrap_import_decl_fast


def _trim_ws(s: String) -> String:
    var bs = s.as_bytes()
    var start = 0
    var end = len(bs)
    while start < end and (
        bs[start] == UInt8(0x20)
        or bs[start] == UInt8(0x09)
        or bs[start] == UInt8(0x0A)
        or bs[start] == UInt8(0x0D)
    ):
        start += 1
    while end > start and (
        bs[end - 1] == UInt8(0x20)
        or bs[end - 1] == UInt8(0x09)
        or bs[end - 1] == UInt8(0x0A)
        or bs[end - 1] == UInt8(0x0D)
    ):
        end -= 1
    if end <= start:
        return String("")
    return String(s[byte=start:end])


def _dtype_code_name(code: UInt16) -> String:
    if code == 1:
        return String("DType.bool")
    if code == 3:
        return String("DType.int")
    if code == 4:
        return String("DType.uint")
    if code == 79:
        return String("DType.float16")
    if code == 80:
        return String("DType.bfloat16")
    if code == 81:
        return String("DType.float32")
    if code == 82:
        return String("DType.float64")
    if code == 134:
        return String("DType.uint8")
    if code == 135:
        return String("DType.int8")
    if code == 136:
        return String("DType.uint16")
    if code == 137:
        return String("DType.int16")
    if code == 138:
        return String("DType.uint32")
    if code == 139:
        return String("DType.int32")
    if code == 140:
        return String("DType.uint64")
    if code == 141:
        return String("DType.int64")
    if code == 142:
        return String("DType.uint128")
    if code == 143:
        return String("DType.int128")
    if code == 144:
        return String("DType.uint256")
    if code == 145:
        return String("DType.int256")
    return String("DType(", code, ")")


def _scalar_dtype_alias_name(code: UInt16) -> Optional[String]:
    if code == 1:
        return String("Bool")
    if code == 3:
        return String("Int")
    if code == 4:
        return String("UInt")
    if code == 79:
        return String("Float16")
    if code == 80:
        return String("BFloat16")
    if code == 81:
        return String("Float32")
    if code == 82:
        return String("Float64")
    if code == 134:
        return String("UInt8")
    if code == 135:
        return String("Int8")
    if code == 136:
        return String("UInt16")
    if code == 137:
        return String("Int16")
    if code == 138:
        return String("UInt32")
    if code == 139:
        return String("Int32")
    if code == 140:
        return String("UInt64")
    if code == 141:
        return String("Int64")
    if code == 142:
        return String("UInt128")
    if code == 143:
        return String("Int128")
    if code == 144:
        return String("UInt256")
    if code == 145:
        return String("Int256")
    return None


def _try_format_simd_scalar_alias(
    dt_pe: ParamExprId, sz_pe: ParamExprId, arenas: IrArenas
) -> Optional[String]:
    var dt_pv_opt = _unwrap_param_expr_to_value(dt_pe, arenas.param_exprs)
    var sz_pv_opt = _unwrap_param_expr_to_value(sz_pe, arenas.param_exprs)
    if case .some(dt_pv) = dt_pv_opt:
        if case .some(sz_pv) = sz_pv_opt:
            var dt_code = _unwrap_builtin_dtype_scalar(
                dt_pv, arenas.types, arenas.param_exprs
            )
            var sz_val = _unwrap_nested_single_int_field(
                sz_pv, arenas.param_exprs
            )
            if case .some(dc) = dt_code:
                if case .some(sv) = sz_val:
                    if sv == 1:
                        return _scalar_dtype_alias_name(dc)
    return None


def _decl_name_str(decl_id: DeclId, arenas: IrArenas) -> String:
    if not decl_id.is_valid() or not arenas.decls.is_valid_id(decl_id):
        return String("<anon>")
    var sym = arenas.decls.get_entry(decl_id).name_sym
    if sym == 0:
        return String("<anon>")
    return String(arenas.interner.resolve_ref(sym))


def _format_trait_ref(
    tr: TraitRefId,
    dm: DeclMaterializer,
    depth: Int,
) -> String:
    ref arenas = dm.arenas
    if not tr.is_valid() or Int(tr.local_index()) >= Int(arenas.traits.count()):
        return String("<trait>")
    var node = arenas.traits.get(tr).copy()
    if node.is_closure_trait:
        return String("def(...)")
    var name = _decl_name_str(node.decl, arenas)
    if node.params.is_empty():
        return name^
    var pv = arenas.types.param_slice_view(node.params)
    var out = name + "["
    for i in range(len(pv)):
        if i > 0:
            out += ", "
        out += format_param_expr(pv[i], dm, depth + 1)
    out += "]"
    return out^


@inline(.never)
def format_pvalue(pv: PValue, dm: DeclMaterializer, depth: Int = 0) -> String:
    """Format a compile-time `PValue` for hover and signature rendering."""
    if depth > 12:
        return String("...")
    ref arenas = dm.arenas
    match pv:
        case .int_val(iv, _):
            return String(iv)
        case .bigint_val(_, is_neg, _):
            return String("-<bigint>") if is_neg else String("<bigint>")
        case .bool_val(bv):
            return String("True") if bv else String("False")
        case .float_val(bits, _):
            var f = bitcast[DType.float64, 1](bits)
            return String(f)
        case .string_val(sym):
            return String('"', arenas.interner.resolve_ref(sym), '"')
        case .dtype_val(code):
            return _dtype_code_name(code)
        case .type_val(tid):
            return format_type(tid, dm, depth + 1)
        case .origin_val(oid):
            return format_origin(oid, dm, depth + 1)
        case .enum_val(tid, tag_sym, _):
            var tname = format_type(tid, dm, depth + 1)
            var ename = String(
                arenas.interner.resolve_ref(tag_sym)
            ) if tag_sym != 0 else String("<case>")
            return String(tname, ".", ename)
        case .param_list_val(_, pspan):
            var pv_elems = arenas.types.param_slice_view(pspan)
            var out = String("[")
            for i in range(len(pv_elems)):
                if i > 0:
                    out += ", "
                out += format_param_expr(pv_elems[i], dm, depth + 1)
            out += "]"
            return out^
        case .struct_val(tid, _):
            if case .some(dt_code) = _unwrap_builtin_dtype_scalar(
                pv, arenas.types, arenas.param_exprs
            ):
                return _dtype_code_name(dt_code)
            if case .some(iv) = _unwrap_nested_single_int_field(
                pv, arenas.param_exprs
            ):
                return String(iv)
            return String(format_type(tid, dm, depth + 1), "(...)")
        case .generator_val(gd, _):
            return _decl_name_str(gd, arenas)
        case .symbolic_param_expr(pe):
            return format_param_expr(pe, dm, depth + 1)
        case .none_val():
            return String("None")
        case .singleton_val(tid):
            return format_type(tid, dm, depth + 1)
        case .ellipsis_val():
            return String("...")
        case .target_val(sym):
            return String(arenas.interner.resolve_ref(sym))
        case .build_info_val(sym):
            return String(arenas.interner.resolve_ref(sym))
        case .error_pval(_):
            return String("<error>")
        case _:
            return String("<comptime>")


@inline(.never)
def format_param_expr(
    pe: ParamExprId, dm: DeclMaterializer, depth: Int = 0
) -> String:
    """Format a `ParamExprId` node for generic parameter arguments & defaults.
    """
    ref arenas = dm.arenas
    if (
        depth > 12
        or not pe.is_valid()
        or Int(pe.local_index()) >= len(arenas.param_exprs.nodes)
    ):
        return String("_")
    match arenas.param_exprs.nodes[Int(pe.local_index())]:
        case .value(pv):
            return format_pvalue(pv, dm, depth + 1)
        case .param_decl_ref(pd, _):
            return _decl_name_str(pd, arenas)
        case .param_index_ref(_, idx, _):
            return String("param#", idx)
        case .type_param(tid, _):
            return format_type(tid, dm, depth + 1)
        case .upcast(inner, _):
            return format_param_expr(inner, dm, depth + 1)
        case .downcast(inner, _):
            return format_param_expr(inner, dm, depth + 1)
        case .quote_node(inner):
            return format_param_expr(inner, dm, depth + 1)
        case .unpacked(inner):
            return String("*", format_param_expr(inner, dm, depth + 1))
        case _:
            return String("_")


def _format_convention_prefix(conv: ArgConvention) -> StaticString:
    match conv:
        case .mut:
            return "mut "
        case .owned_var:
            return "var "
        case .out:
            return "out "
        case .deinit_arg:
            return "deinit "
        case .ref_arg:
            return "ref "
        case _:
            return ""


def _format_passing_star(p: PassingKind) -> StaticString:
    match p:
        case .variadic_types | .variadic_vals:
            return "*"
        case .variadic_kw:
            return "**"
        case _:
            return ""


@inline(.never)
def format_fn_param_spec(
    spec: FnParamSpec,
    dm: DeclMaterializer,
    is_comptime_param: Bool = False,
    depth: Int = 0,
) -> String:
    """Format a single `FnParamSpec` (both compile-time `[...]` and runtime `(...)`).
    """
    ref arenas = dm.arenas
    var out = String("")
    if not is_comptime_param:
        out += _format_convention_prefix(spec.convention)
    out += _format_passing_star(spec.passing)
    var nm = String(
        arenas.interner.resolve_ref(spec.name_sym)
    ) if spec.name_sym != 0 else String("_")
    out += nm
    var show_type = True
    if (
        not is_comptime_param
        and spec.name_sym == StringInterner.SYM_SELF
        and (
            spec.convention == ArgConvention.out
            or spec.convention == ArgConvention.imm
            or spec.convention == ArgConvention.mut
            or spec.convention == ArgConvention.deinit_arg
            or spec.convention == ArgConvention.owned_var
        )
    ):
        show_type = False
    if show_type and spec.type_id.is_valid():
        var ts = format_type(spec.type_id, dm, depth + 1)
        if ts.byte_length() > 0:
            out += ": "
            out += ts
    if spec.has_default:
        out += " = "
        if spec.default_expr.is_valid():
            var dv = format_param_expr(spec.default_expr, dm, depth + 1)
            out += dv if dv != "_" else String("...")
        else:
            out += "..."
    return out^


@inline(.never)
def _format_fn_type_sig(
    params_sp: SliceSpan,
    args_sp: SliceSpan,
    ret_tid: TypeId,
    meta_idx: UInt32,
    dm: DeclMaterializer,
    depth: Int,
) -> String:
    ref arenas = dm.arenas
    var out = String("def")
    var pv = arenas.types.fn_param_slice_view(params_sp)
    if len(pv) > 0:
        out += "["
        var prev_infer_only = False
        var added_p = 0
        for i in range(len(pv)):
            if pv[i].passing == PassingKind.implicit:
                continue
            if added_p > 0:
                if prev_infer_only and pv[i].passing != PassingKind.infer_only:
                    out += ", //, "
                else:
                    out += ", "
            out += format_fn_param_spec(pv[i], dm, True, depth + 1)
            prev_infer_only = pv[i].passing == PassingKind.infer_only
            added_p += 1
        out += "]"
    out += "("
    var av = arenas.types.fn_param_slice_view(args_sp)
    var saw_kw_star = False
    for i in range(len(av)):
        if i > 0:
            out += ", "
        if av[i].passing == PassingKind.kw_only and not saw_kw_star:
            out += "*, "
            saw_kw_star = True
        out += format_fn_param_spec(av[i], dm, False, depth + 1)
    out += ")"
    if Int(meta_idx) < len(arenas.types._fn_metadata_pool):
        var meta = arenas.types._fn_metadata_pool[Int(meta_idx)]
        if meta.is_raising:
            out += " raises"
            if meta.error_type.is_valid():
                var et = format_type(meta.error_type, dm, depth + 1)
                if et.byte_length() > 0:
                    out += " "
                    out += et
    if ret_tid.is_valid():
        var rc = arenas.types.resolve_canonical(ret_tid)
        var is_none = False
        if rc.is_valid() and Int(rc.local_index()) < Int(arenas.types.count()):
            if case .none_type() = arenas.types.get(rc).kind:
                is_none = True
        if not is_none:
            out += " -> "
            out += format_type(ret_tid, dm, depth + 1)
    return out^


@inline(.never)
def format_type(tid: TypeId, dm: DeclMaterializer, depth: Int = 0) -> String:
    """Format any canonical `TypeId` cleanly for both `.mojo` source and `.mojoc` decls.
    """
    ref arenas = dm.arenas
    if depth > 12 or not tid.is_valid():
        return String("<type>")
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.local_index()) >= Int(arenas.types.count()):
        return String("<type>")
    match arenas.types.get(ct).kind:
        case .struct_type(sd_raw, pspan):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if (
                arenas.std_symbols.kind_of_decl(sd) == StdSymbolKind.simd
                and pspan.count == 2
            ):
                var pv = arenas.types.param_slice_view(pspan)
                if case .some(alias_nm) = _try_format_simd_scalar_alias(
                    pv[0], pv[1], arenas
                ):
                    return alias_nm.copy()
            var name = _decl_name_str(sd, arenas)
            if pspan.is_empty():
                return name^
            var pv = arenas.types.param_slice_view(pspan)
            var out = name + "["
            for i in range(len(pv)):
                if i > 0:
                    out += ", "
                out += format_param_expr(pv[i], dm, depth + 1)
            out += "]"
            return out^
        case .trait_type(tr):
            return _format_trait_ref(tr, dm, depth)
        case .trait_intersection(tspan):
            var tv = arenas.types.trait_ref_slice_view(tspan)
            var out = String("")
            for i in range(len(tv)):
                if i > 0:
                    out += " & "
                out += _format_trait_ref(tv[i], dm, depth + 1)
            return out^
        case .some_trait(inner):
            return String("Some[", format_type(inner, dm, depth + 1), "]")
        case .fn_type(pspan, aspan, ret_t, meta_idx):
            return _format_fn_type_sig(
                pspan, aspan, ret_t, meta_idx, dm, depth + 1
            )
        case .fn_literal(fd, _):
            return _decl_name_str(fd, arenas)
        case .generator_type(_, body_t, _):
            return format_type(body_t, dm, depth + 1)
        case .tuple_type(tspan):
            var tv = arenas.types.type_slice_view(tspan)
            var out = String("Tuple[")
            for i in range(len(tv)):
                if i > 0:
                    out += ", "
                out += format_type(tv[i], dm, depth + 1)
            out += "]"
            return out^
        case .ref_type(inner, oid, _):
            var o_str = format_origin(oid, dm, depth + 1)
            return String(
                "ref[", o_str, "] ", format_type(inner, dm, depth + 1)
            )
        case .ref_pack(_, oid, _):
            return String("ref_pack[", format_origin(oid, dm, depth + 1), "]")
        case .meta_type(inner):
            return format_type(inner, dm, depth + 1)
        case .type_type():
            return String("AnyType")
        case .origin_type(mut_k):
            if mut_k == OriginMutability.mut():
                return String("MutOrigin")
            if mut_k == OriginMutability.imm():
                return String("ImmOrigin")
            return String("Origin")
        case .origin_set_type():
            return String("OriginSet")
        case .param_decl_type(pd):
            return _decl_name_str(pd, arenas)
        case .param_index_type(_, idx):
            return String("T#", idx)
        case .type_projection(base_t, member_d, _):
            return String(
                format_type(base_t, dm, depth + 1),
                ".",
                _decl_name_str(member_d, arenas),
            )
        case .simd_type(dt_pe, sz_pe):
            if case .some(alias_nm) = _try_format_simd_scalar_alias(
                dt_pe, sz_pe, arenas
            ):
                return alias_nm.copy()
            return String(
                "SIMD[",
                format_param_expr(dt_pe, dm, depth + 1),
                ", ",
                format_param_expr(sz_pe, dm, depth + 1),
                "]",
            )
        case .pointer_type(pt, _, _):
            return String("Pointer[", format_type(pt, dm, depth + 1), "]")
        case .param_list_type(et):
            return String("ParameterList[", format_type(et, dm, depth + 1), "]")
        case .module_type(mid):
            var mnt = dm.pg.module_mounts.find(mid).or_else(String("<module>"))
            return String("module ", mnt)
        case .dtype_type():
            return String("DType")
        case .string_type():
            return String("StringLiteral")
        case .none_type():
            return String("None")
        case .never_type():
            return String("Never")
        case .ellipsis_type():
            return String("...")
        case .mlir_index_type():
            return String("index")
        case .mlir_int_type(bits, is_signed):
            var pfx = String("si") if is_signed else String("i")
            return String(pfx, bits)
        case .pop_int_literal_type():
            return String("IntLiteral")
        case .pop_float_literal_type():
            return String("FloatLiteral")
        case .error_type(_):
            return String("<error>")
        case _:
            return String("<type>")


def _format_fn_decl_signature(decl_id: DeclId, dm: DeclMaterializer) -> String:
    ref arenas = dm.arenas
    var name = _decl_name_str(decl_id, arenas)
    if not arenas.decls.has_signature(decl_id):
        return String("def ", name, "(...)")
    var sig = arenas.decls.get_signature(decl_id).copy()
    var ct = arenas.types.resolve_canonical(sig.type_id)
    if ct.is_valid() and Int(ct.local_index()) < Int(arenas.types.count()):
        var tk = arenas.types.get(ct).kind
        if case .generator_type(_, inner_t, _) = tk:
            ct = arenas.types.resolve_canonical(inner_t)
            if ct.is_valid() and Int(ct.local_index()) < Int(
                arenas.types.count()
            ):
                tk = arenas.types.get(ct).kind
        if case .fn_type(pspan, aspan, ret_t, meta_idx) = tk:
            var raw_sig = _format_fn_type_sig(
                pspan, aspan, ret_t, meta_idx, dm, 0
            )
            # Replace leading `def` with `def <name>`
            if raw_sig.startswith("def"):
                return String("def ", name, raw_sig[byte=3:])
            return raw_sig^
    return String("def ", name, ": ", format_type(sig.type_id, dm))


def _format_nominal_decl_signature(
    decl_id: DeclId, kind: DeclKind, dm: DeclMaterializer
) -> String:
    ref arenas = dm.arenas
    var kw: StaticString = "struct"
    if kind == DeclKind.trait_decl:
        kw = "trait"
    elif kind == DeclKind.enum_decl:
        kw = "enum"
    elif kind == DeclKind.union_decl:
        kw = "union"
    elif kind == DeclKind.extension_decl:
        kw = "__extension"
    var name = _decl_name_str(decl_id, arenas)
    var out = String(kw, " ", name)

    var pspecs = arenas.decls.get_param_specs(decl_id)
    if pspecs.is_empty() and arenas.decls.has_signature(decl_id):
        var st = arenas.types.resolve_canonical(
            arenas.decls.get_signature(decl_id).type_id
        )
        if st.is_valid() and Int(st.local_index()) < Int(arenas.types.count()):
            if case .type_signature(ts) = arenas.types.get(st).kind:
                pspecs = ts
    var pv = arenas.types.fn_param_slice_view(pspecs)
    if len(pv) > 0:
        out += "["
        var added = 0
        var prev_infer = False
        for i in range(len(pv)):
            if pv[i].passing == PassingKind.implicit:
                continue
            if added > 0:
                if prev_infer and pv[i].passing != PassingKind.infer_only:
                    out += ", //, "
                else:
                    out += ", "
            out += format_fn_param_spec(pv[i], dm, True, 0)
            prev_infer = pv[i].passing == PassingKind.infer_only
            added += 1
        out += "]"
    elif arenas.decls.has_signature(decl_id):
        var pdecls = arenas.decls.decl_ids_view(
            arenas.decls.get_signature(decl_id).param_decls
        )
        if len(pdecls) > 0:
            out += "["
            for i in range(len(pdecls)):
                if i > 0:
                    out += ", "
                var pd = pdecls[i]
                out += _decl_name_str(pd, arenas)
                if arenas.decls.has_signature(pd):
                    out += ": "
                    out += format_type(
                        arenas.decls.get_signature(pd).type_id, dm, 0
                    )
            out += "]"

    if arenas.decls.has_signature(decl_id):
        var confs = arenas.decls.conformance_specs_view(
            arenas.decls.get_signature(decl_id).conformances
        )
        if len(confs) > 0:
            var shown = List[String]()
            for ci in range(len(confs)):
                if confs[ci].is_negated:
                    continue
                var tname = _format_trait_ref(confs[ci].trait_ref, dm, 0)
                var dup = False
                for si in range(len(shown)):
                    if shown[si] == tname:
                        dup = True
                        break
                if not dup:
                    shown.append(tname^)
            if len(shown) > 0:
                out += "("
                for si in range(len(shown)):
                    if si > 0:
                        out += ", "
                    out += shown[si]
                out += ")"
    return out^


@inline(.never)
def format_decl_signature(decl_id: DeclId, mut dm: DeclMaterializer) -> String:
    """Format a declaration's signature identically for `.mojo` source and `.mojoc` decls.
    """
    var eff = unwrap_import_decl_fast(dm, decl_id)
    if not eff.is_valid() or not dm.arenas.decls.is_valid_id(eff):
        return String("")
    var entry = dm.arenas.decls.get_entry(eff).copy()
    if (
        entry.source_kind == DeclOriginSource.mojoc_bytecode
        and not entry.resolvedness.at_least(DeclResolvedness.signature)
    ):
        try:
            dm.mojoc.resolve_mojoc_signature(eff, dm.arenas)
        except:
            pass
        entry = dm.arenas.decls.get_entry(eff).copy()

    var name = _decl_name_str(eff, dm.arenas)
    match entry.kind:
        case .fn_decl:
            return _format_fn_decl_signature(eff, dm)
        case (
            .struct_decl
            | .enum_decl
            | .union_decl
            | .trait_decl
            | .extension_decl
        ):
            return _format_nominal_decl_signature(eff, entry.kind, dm)
        case .field_decl | .var_decl:
            if dm.arenas.decls.has_signature(eff):
                var tid = dm.arenas.decls.get_signature(eff).type_id
                if tid.is_valid():
                    return String("var ", name, ": ", format_type(tid, dm, 0))
            return String("var ", name)
        case .param_decl:
            if dm.arenas.decls.has_signature(eff):
                var tid = dm.arenas.decls.get_signature(eff).type_id
                if tid.is_valid():
                    return String("param ", name, ": ", format_type(tid, dm, 0))
            return String("param ", name)
        case .alias_decl:
            var out = String("comptime ", name)
            if dm.arenas.decls.has_signature(eff):
                var tid = dm.arenas.decls.get_signature(eff).type_id
                if tid.is_valid():
                    var ts = format_type(tid, dm, 0)
                    if ts.byte_length() > 0 and ts != "<type>":
                        out += ": "
                        out += ts
            if dm.arenas.decls.has_body(eff):
                if case .some(cv) = dm.arenas.decls.get_body(
                    eff
                ).comptime_value:
                    out += " = "
                    out += format_pvalue(cv, dm, 0)
            return out^
        case .enum_case_decl:
            if dm.arenas.decls.has_signature(eff):
                var tid = dm.arenas.decls.get_signature(eff).type_id
                if tid.is_valid():
                    return String("case ", name, ": ", format_type(tid, dm, 0))
            return String("case ", name)
        case .module_decl | .package_decl | .file_module_decl:
            var mnt = dm.pg.module_mounts.find(entry.owner_module).or_else(
                name.copy()
            )
            return String("module ", mnt)
        case _:
            return name^


@inline(.never)
def _extract_mojoc_docstring(
    decl_id: DeclId, mut dm: DeclMaterializer
) -> Optional[String]:
    if not dm.arenas.decls.is_valid_id(decl_id):
        return None
    var entry = dm.arenas.decls.get_entry(decl_id).copy()
    if entry.bytecode_handle == 0:
        return None
    var arch_opt = dm.mojoc.decl_to_archive.find(decl_id)
    if not arch_opt:
        return None
    var arch_idx = Int(arch_opt.value())
    if arch_idx < 0 or arch_idx >= len(dm.mojoc.archives):
        return None
    try:
        dm.mojoc.archives[arch_idx].ensure_raw_loaded()
        var op_off = BytecodeHandleCodec.op_offset(entry.bytecode_handle)
        var bc_len = dm.mojoc.archives[arch_idx].bc.raw_len()
        if op_off >= bc_len:
            return None
        var cursor = dm.mojoc.archives[arch_idx].bc.cursor_at(op_off, bc_len)
        var op_hdr = dm.mojoc.archives[arch_idx].bc.read_op_header(cursor)
        var op_kind = dm.mojoc.archives[arch_idx].bc.op_kind(op_hdr)
        var pc = dm.mojoc.archives[arch_idx].bc.prop_cursor(op_hdr.prop_idx)
        var doc_attr: Int32 = -1
        if op_kind == MojocOpKind.lit_struct_decl:
            var p = LitStructDeclProps.read(
                pc, dm.mojoc.archives[arch_idx].cache.schema_profile
            )
            doc_attr = p.doc_string
        elif op_kind == MojocOpKind.lit_trait_decl:
            doc_attr = LitTraitDeclProps.read(pc).doc_string
        elif op_kind == MojocOpKind.lit_fn:
            doc_attr = LitFnProps.read(pc).doc_string
        elif op_kind == MojocOpKind.lit_alias_decl:
            doc_attr = LitAliasDeclProps.read(pc).doc_string
        elif op_kind == MojocOpKind.lit_struct_field:
            doc_attr = LitStructFieldProps.read(pc).doc_string
        elif op_kind == MojocOpKind.lit_enum_case:
            doc_attr = LitEnumCaseProps.read(pc).doc_string
        elif op_kind == MojocOpKind.lit_package:
            doc_attr = LitPackageProps.read(pc).doc_string
        elif op_kind == MojocOpKind.lit_file_module:
            doc_attr = LitFileModuleProps.read(pc).doc_string
        if doc_attr >= 0:
            dm.mojoc.archives[arch_idx].cache.decode_attr(
                dm.mojoc.archives[arch_idx].bc,
                Int(doc_attr),
                dm.arenas.interner,
            )
            var drec = (
                dm.mojoc.archives[arch_idx].cache.attrs[Int(doc_attr)].copy()
            )
            var str_attr_idx = Int(doc_attr)
            if drec.dialect_code == DIALECT_LIT and drec.attr_idx0 >= 0:
                str_attr_idx = Int(drec.attr_idx0)
            var sym = dm.mojoc.archives[arch_idx].cache.get_string_attr_sym(
                dm.mojoc.archives[arch_idx].bc,
                str_attr_idx,
                dm.arenas.interner,
            )
            if sym != 0:
                var trimmed = _trim_ws(
                    String(dm.arenas.interner.resolve_ref(sym))
                )
                if trimmed.byte_length() > 0:
                    return trimmed^
    except:
        pass
    return None


@inline(.never)
def extract_docstring(
    decl_id: DeclId, mut dm: DeclMaterializer
) -> Optional[String]:
    """Extract a declaration's docstring uniformly from `.mojo` AST or `.mojoc` ODS attrs.
    """
    var eff = unwrap_import_decl_fast(dm, decl_id)
    if not eff.is_valid() or not dm.arenas.decls.is_valid_id(eff):
        return None
    var entry = dm.arenas.decls.get_entry(eff).copy()
    if entry.source_kind == DeclOriginSource.mojoc_bytecode:
        return _extract_mojoc_docstring(eff, dm)

    if case .some(ast_ref) = dm.decl_ast_ref.find(eff):
        var fid = ast_ref[0]
        var sid = ast_ref[1]
        if dm.files.has_file(fid):
            var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
            if ast_idx != 0xFFFF_FFFF and Int(ast_idx) < len(dm.files.asts):
                ref ast = dm.files.asts[Int(ast_idx)]
                if sid.is_valid() and Int(sid.raw) < len(ast.stmts):
                    var doc_sym: UInt32 = 0
                    match ast.get_stmt(sid).kind:
                        case .def_decl(di):
                            doc_sym = ast.get_def_decl(di).docstring_sym
                        case .type_decl(ti):
                            doc_sym = ast.get_type_decl(ti).docstring_sym
                        case .comptime_decl(ci):
                            doc_sym = ast.get_comptime_decl(ci).docstring_sym
                        case .enum_case_decl(_, _, _, ds):
                            doc_sym = ds
                        case _:
                            pass
                    if doc_sym != 0:
                        var trimmed = _trim_ws(
                            String(dm.arenas.interner.resolve_ref(doc_sym))
                        )
                        if trimmed.byte_length() > 0:
                            return trimmed^
    return None


@inline(.never)
def build_mojoc_virtual_uri(decl_id: DeclId, dm: DeclMaterializer) -> String:
    """Build a deterministic virtual preview URI `mojoc://<archive_name>/<mount_path>/<decl_name>.mojo`.
    """
    var eff = unwrap_import_decl_fast(dm, decl_id)
    var archive_name = String("std.mojoc")
    if case .some(aidx) = dm.mojoc.decl_to_archive.find(eff):
        if Int(aidx) < len(dm.mojoc.archives):
            var b = basename(dm.mojoc.archives[Int(aidx)].path)
            if b.byte_length() > 0:
                archive_name = b^

    var entry = dm.arenas.decls.get_entry(eff).copy()
    var decl_name = _decl_name_str(eff, dm.arenas)
    var parts = List[String]()
    var cur = entry.parent_decl
    var steps = 0
    while cur.is_valid() and dm.arenas.decls.is_valid_id(cur) and steps < 16:
        var ce = dm.arenas.decls.get_entry(cur).copy()
        var nm = _decl_name_str(cur, dm.arenas)
        if nm.byte_length() > 0 and nm != "<anon>":
            parts.append(nm^)
        cur = ce.parent_decl
        steps += 1

    var mount_path = String("")
    if len(parts) > 0:
        for i in range(len(parts) - 1, -1, -1):
            if mount_path.byte_length() > 0:
                mount_path += "/"
            mount_path += parts[i]
    else:
        var mnt = dm.pg.module_mounts.find(entry.owner_module).or_else(
            String("std")
        )
        mount_path = mnt.replace(".", "/")

    return String(
        "mojoc://", archive_name, "/", mount_path, "/", decl_name, ".mojo"
    )


@inline(.never)
def synthesize_mojoc_stub(decl_id: DeclId, mut dm: DeclMaterializer) -> String:
    """Synthesize a clean read-only Mojo signature stub for a `.mojoc` declaration.
    """
    var eff = unwrap_import_decl_fast(dm, decl_id)
    if not eff.is_valid() or not dm.arenas.decls.is_valid_id(eff):
        return String("")
    var sig_str = format_decl_signature(eff, dm)
    var doc_opt = extract_docstring(eff, dm)
    var entry = dm.arenas.decls.get_entry(eff).copy()

    var out = String("# Read-only synthesized stub from .mojoc\n")
    if (
        entry.kind == DeclKind.struct_decl
        or entry.kind == DeclKind.trait_decl
        or entry.kind == DeclKind.enum_decl
        or entry.kind == DeclKind.union_decl
    ):
        out += sig_str
        out += ":\n"
        if case .some(doc) = doc_opt:
            out += '    """'
            out += doc
            out += '"""\n'
        try:
            dm.mojoc.materialize_mojoc_body(eff, dm.arenas)
        except:
            pass
        var member_count = 0
        if dm.arenas.decls.has_signature(eff):
            var mscope = dm.arenas.decls.get_signature(eff).members_scope
            if mscope.is_valid():
                var pairs = dm.arenas.scopes.binding_names_and_decls(mscope)
                var seen = Set[DeclId]()
                for i in range(len(pairs)):
                    if member_count >= 32:
                        out += "    # ...\n"
                        break
                    var md = pairs[i][1]
                    if md in seen or not dm.arenas.decls.is_valid_id(md):
                        continue
                    seen.add(md)
                    var me = dm.arenas.decls.get_entry(md).copy()
                    if (
                        me.kind == DeclKind.field_decl
                        or me.kind == DeclKind.fn_decl
                        or me.kind == DeclKind.alias_decl
                        or me.kind == DeclKind.enum_case_decl
                    ):
                        var msig = format_decl_signature(md, dm)
                        if msig.byte_length() > 0:
                            out += "    "
                            out += msig
                            if me.kind == DeclKind.fn_decl:
                                out += ": ..."
                            out += "\n"
                            member_count += 1
        if member_count == 0 and not doc_opt:
            out += "    ...\n"
        return out^

    if entry.kind == DeclKind.fn_decl:
        out += sig_str
        out += ":\n"
        if case .some(doc) = doc_opt:
            out += '    """'
            out += doc
            out += '"""\n'
        out += "    ...\n"
        return out^

    if case .some(doc) = doc_opt:
        out += '"""'
        out += doc
        out += '"""\n'
    out += sig_str
    out += "\n"
    return out^
