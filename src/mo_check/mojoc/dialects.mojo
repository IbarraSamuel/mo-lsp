"""MLIR 24 dialect IR arena lowering and public facade re-exporting dialect_props schemas."""

from std.collections import ImmSpan, List
from std.memory import bitcast
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    CANONICAL_NAN_BITS,
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    ReflectOpKind,
)
from mo_check.ir.traits_ir import (
    ConformanceSpec,
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    KGENStructDomain,
    OriginAccessRoot,
    OriginAccessSetEntry,
    PassingKind,
    TypeArena,
    TypeKind,
)
from .dialect_props import (
    DIALECT_ASM,
    DIALECT_BUILTIN,
    DIALECT_CO,
    DIALECT_DEBUGINFO,
    DIALECT_INTERP,
    DIALECT_KGEN,
    DIALECT_LIT,
    DIALECT_M,
    DIALECT_OTHER,
    DIALECT_POP,
    MOJOC_CHECKSUM_1_3_0_RELEASE,
    MOJOC_CHECKSUM_2026_11,
    MOJOC_CHECKSUM_2026_12_10_ACTIVE,
    MOJOC_CHECKSUM_2026_12_10_SYNTH,
    DecodedAttrRecord,
    DecodedTypeRecord,
    DialectDecoderCache,
    HlcfComptimeIfProps,
    KgenConformanceProps,
    KgenParamAssertProps,
    KgenParamConstantProps,
    KgenWitnessProps,
    LitAliasDeclProps,
    LitCallProps,
    LitEnumCaseProps,
    LitExtensionDeclProps,
    LitFileModuleProps,
    LitFnProps,
    LitImportProps,
    LitPackageProps,
    LitStructDeclProps,
    LitStructFieldProps,
    LitTraitDeclProps,
    LitUnresolvedImportProps,
    LitUnresolvedWildcardImportProps,
    LitVarDeclProps,
    MojocSchemaProfile,
    MojocSymbolResolver,
    NoopSymbolResolver,
    _parse_module_asm_parts,
    _split_top_level_angle_fields,
    map_lit_type_convention,
    map_lowered_arg_convention,
    map_passing_kind,
    map_poc_opcode,
    resolve_mojoc_schema_profile,
)
from .mlir_bytecode import MLIRBytecodeFile


# ==============================================================================
# 01 IR Arena Lowering (concrete TypeKind lowering)
# ==============================================================================


def _is_i1_type(
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    mut interner: StringInterner,
) raises -> Bool:
    if type_idx < 0:
        return False
    cache.decode_type(bc, type_idx, interner)
    ref trec = cache.types[type_idx]
    if (
        trec.dialect_code == DIALECT_BUILTIN
        and trec.tag == 0
        and trec.int_val0 == 1
    ):
        return True
    if trec.dialect_code == DIALECT_KGEN and trec.tag == 20:
        var sz_idx = Int(trec.attr_idx0)
        var dt_idx = Int(trec.attr_idx1)
        if sz_idx >= 0 and dt_idx >= 0:
            cache.decode_attr(bc, sz_idx, interner)
            cache.decode_attr(bc, dt_idx, interner)
            ref sz_rec = cache.attrs[sz_idx]
            ref dt_rec = cache.attrs[dt_idx]
            var is_scalar = (
                sz_rec.dialect_code == DIALECT_BUILTIN
                and sz_rec.tag == 8
                and sz_rec.int_val0 == 1
            ) or (
                sz_rec.dialect_code == DIALECT_POP
                and sz_rec.tag == 10
                and sz_rec.int_val0 == 1
            )
            var is_bool_dtype = (
                dt_rec.dialect_code == DIALECT_KGEN
                and dt_rec.tag == 18
                and dt_rec.int_val0 == 1
            )
            if is_scalar and is_bool_dtype:
                return True
    return False


def _is_type_level_param_type(
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    mut interner: StringInterner,
) raises -> Bool:
    if type_idx < 0:
        return False
    cache.decode_type(bc, type_idx, interner)
    var d_code = cache.types[type_idx].dialect_code
    var tag = cache.types[type_idx].tag
    var inner_idx = Int(cache.types[type_idx].type_idx0)
    if d_code == DIALECT_KGEN and tag == 10:
        if inner_idx >= 0:
            cache.decode_type(bc, inner_idx, interner)
            var in_dc = cache.types[inner_idx].dialect_code
            var in_tag = cache.types[inner_idx].tag
            if in_dc == DIALECT_KGEN and (in_tag == 3 or in_tag == 2):
                return True
            if in_dc == DIALECT_LIT and (in_tag == 5 or in_tag == 6):
                return True
    if d_code == DIALECT_KGEN and (tag == 3 or tag == 2):
        return True
    if d_code == DIALECT_LIT and (tag == 5 or tag == 6):
        return True
    return False


def _lower_origin_mutability_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> OriginMutability:
    if attr_idx < 0:
        return OriginMutability.imm()
    cache.decode_attr(bc, attr_idx, interner)
    ref rec = cache.attrs[attr_idx]
    if rec.dialect_code == DIALECT_BUILTIN and rec.tag == 8:
        return (
            OriginMutability.mut() if rec.int_val0
            != 0 else OriginMutability.imm()
        )
    var pid = _lower_attr_to_param_expr_impl(
        cache,
        bc,
        attr_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dependent,
    )
    if case .value(pv) = param_exprs.get(pid):
        if case .bool_val(b) = pv:
            return OriginMutability.mut() if b else OriginMutability.imm()
        if case .int_val(iv, _) = pv:
            return OriginMutability.mut() if iv != 0 else OriginMutability.imm()
    return OriginMutability.parametric(pid)


def _match_implicit_origin_arg_idx(
    types: TypeArena,
    origins: OriginArena,
    arg_specs_span: SliceSpan,
    depth: UInt16,
    idx: UInt16,
) -> Optional[UInt16]:
    """Matches an `ImplicitOriginRefAttr(depth, idx)` back to its positional
    runtime argument slot in `arg_specs_span` when the argument carries that
    outer `ref` origin.
    """
    var arg_specs = types.fn_param_slice_view(arg_specs_span)
    for i in range(len(arg_specs)):
        var sp = arg_specs[i]
        if not sp.type_id.is_valid() or Int(sp.type_id.raw) >= Int(
            types.count()
        ):
            continue
        if case .ref_type(_, oid, _) = types.get(sp.type_id).kind:
            var cur_oid = oid
            for _ in range(4):
                if not cur_oid.is_valid() or Int(cur_oid.raw) >= Int(
                    origins.count()
                ):
                    break
                match origins.get(cur_oid):
                    case .origin_mut_cast(_, inner):
                        cur_oid = inner
                    case .implicit_origin_ref(d, ix, _):
                        if d == depth and ix == idx:
                            return UInt16(i)
                        break
                    case _:
                        break
    return None


def _remap_implicit_storage_leaf(
    mut origins: OriginArena,
    oid: OriginId,
    from_idx: UInt16,
    to_slot: UInt16,
    depth: Int = 0,
) -> OriginId:
    """Rewrites `implicit_origin_ref(0, from_idx)` -> `implicit_origin_ref(0, to_slot)`
    inside a decoded `OriginAccessSetAttr` element so `.mojoc` and `.mojo_source`
    produce alpha-invariant `arg_storage(slot)` origins.
    """
    if (
        depth > 24
        or from_idx == to_slot
        or not oid.is_valid()
        or Int(oid.raw) >= Int(origins.count())
    ):
        return oid
    match origins.get(oid):
        case .implicit_origin_ref(d, ix, m):
            if d == 0 and ix == from_idx:
                return origins.intern_implicit_origin_ref(0, to_slot, m)
            return oid
        case .origin_mut_cast(m, inner):
            var ni = _remap_implicit_storage_leaf(
                origins, inner, from_idx, to_slot, depth + 1
            )
            if ni == inner:
                return oid
            return origins.intern_mut_cast(ni, m)
        case .origin_field(base, fsym, fdecl, m):
            var nb = _remap_implicit_storage_leaf(
                origins, base, from_idx, to_slot, depth + 1
            )
            if nb == base:
                return oid
            try:
                var nf = origins.intern_field(nb, fsym, fdecl)
                return origins.intern_mut_cast(nf, m)
            except:
                return oid
        case .origin_element(base, idx_pe, m):
            var nb = _remap_implicit_storage_leaf(
                origins, base, from_idx, to_slot, depth + 1
            )
            if nb == base:
                return oid
            try:
                var ne = origins.intern_element(nb, idx_pe)
                return origins.intern_mut_cast(ne, m)
            except:
                return oid
        case _:
            return oid


def _compare_access_root(
    origins: OriginArena, a: OriginAccessRoot, b: OriginAccessRoot
) -> Int:
    """Deterministic total order on `OriginAccessRoot` for canonical hash-consing.
    """
    match (a, b):
        case (.arg_storage(sa), .arg_storage(sb)):
            return -1 if sa < sb else (1 if sa > sb else 0)
        case (.arg_storage(_), _):
            return -1
        case (_, .arg_storage(_)):
            return 1
        case (.origin_param(oa), .origin_param(ob)):
            return origins._compare_canonical(oa, ob)
        case (.origin_param(_), .nested_all()):
            return -1
        case (.nested_all(), .origin_param(_)):
            return 1
        case (.nested_all(), .nested_all()):
            return 0


def lower_attr_to_origin[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> OriginId:
    var complete = True
    var scope_dep = False
    return _lower_attr_to_origin_impl(
        cache,
        bc,
        attr_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dep,
    )


def _lower_attr_to_origin_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
    depth: Int = 0,
) raises -> OriginId:
    if attr_idx < 0 or attr_idx >= len(cache.attrs) or depth > 64:
        if depth > 64:
            complete = False
        return origins.intern_untracked_origin(OriginMutability.imm())
    if case .some(cached) = cache.lowered_origins.find(attr_idx):
        return cached

    var my_complete = True
    var my_scope_dep = False
    cache.decode_attr(bc, attr_idx, interner)
    var d_code = cache.attrs[attr_idx].dialect_code
    var tag = cache.attrs[attr_idx].tag
    var otype_idx = Int(cache.attrs[attr_idx].type_idx)
    var mutability = OriginMutability.imm()
    if otype_idx >= 0:
        cache.decode_type(bc, otype_idx, interner)
        ref otrec = cache.types[otype_idx]
        if otrec.dialect_code == DIALECT_LIT and otrec.tag == 7:
            mutability = _lower_origin_mutability_impl(
                cache,
                bc,
                Int(otrec.attr_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )

    var oid: OriginId
    if d_code == DIALECT_LIT and tag == 9:
        oid = origins.intern_any_origin(mutability)
    elif d_code == DIALECT_LIT and tag == 25:
        oid = origins.intern_comptime_origin(mutability)
    elif d_code == DIALECT_LIT and tag == 26:
        oid = origins.intern_static_origin(mutability)
    elif d_code == DIALECT_LIT and tag == 11:
        var cspan = cache.attrs[attr_idx].child_attrs
        var ops = List[OriginId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            var sub_idx = Int(cache.u32_pool[Int(cspan.start) + i])
            ops.append(
                _lower_attr_to_origin_impl(
                    cache,
                    bc,
                    sub_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                    depth + 1,
                )
            )
        oid = origins.intern_union_typed(ops, mutability)
    elif d_code == DIALECT_LIT and tag == 12:
        var op_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var inner = _lower_attr_to_origin_impl(
            cache,
            bc,
            op_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
            depth + 1,
        )
        oid = origins.intern_mut_cast(inner, mutability)
    elif d_code == DIALECT_LIT and tag == 13:
        var base_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var field_attr = Int(cache.attrs[attr_idx].attr_idx1)
        var base = _lower_attr_to_origin_impl(
            cache,
            bc,
            base_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
            depth + 1,
        )
        var fsym = cache.get_string_attr_sym(bc, field_attr, interner)
        var f_oid = origins.intern_field(base, fsym, DeclId.INVALID)
        oid = origins.intern_mut_cast(f_oid, mutability)
    elif d_code == DIALECT_LIT and tag == 14:
        var depth_o = UInt16(cache.attrs[attr_idx].int_val0)
        var index = UInt16(cache.attrs[attr_idx].int_val1)
        oid = origins.intern_implicit_origin_ref(depth_o, index, mutability)
    elif d_code == DIALECT_LIT and tag == 27:
        var base_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var name_idx = Int(cache.attrs[attr_idx].attr_idx1)
        var base = _lower_attr_to_origin_impl(
            cache,
            bc,
            base_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
            depth + 1,
        )
        var tag_sym = interner.intern("__interior__")
        cache.decode_attr(bc, name_idx, interner)
        if (
            cache.attrs[name_idx].dialect_code == DIALECT_BUILTIN
            and cache.attrs[name_idx].tag == 2
        ):
            tag_sym = cache.attrs[name_idx].str_sym
        var iv_oid = origins.intern_interior(base, tag_sym)
        oid = origins.intern_mut_cast(iv_oid, mutability)
    elif d_code == DIALECT_LIT and tag == 28:
        var base_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var base = _lower_attr_to_origin_impl(
            cache,
            bc,
            base_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
            depth + 1,
        )
        var sub = origins.intern_subtree(base)
        oid = origins.intern_mut_cast(sub, mutability)
    elif d_code == DIALECT_LIT and tag == 31:
        # WrappedOriginElementAttr(base, index, OriginType)
        var base_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var index_idx = Int(cache.attrs[attr_idx].attr_idx1)
        var base = _lower_attr_to_origin_impl(
            cache,
            bc,
            base_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
            depth + 1,
        )
        var idx_pe = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            index_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var elem_oid: OriginId
        try:
            elem_oid = origins.intern_element(base, idx_pe)
        except:
            elem_oid = base
        oid = origins.intern_mut_cast(elem_oid, mutability)
    elif d_code == DIALECT_KGEN and tag == 13:
        var depth_k = UInt16(cache.attrs[attr_idx].int_val0)
        var index = UInt16(cache.attrs[attr_idx].int_val1)
        oid = origins.intern_param_index_ref(depth_k, index, mutability)
    elif d_code == DIALECT_KGEN and tag == 12:
        my_scope_dep = True
        var name_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var nsym = cache.get_string_attr_sym(bc, name_idx, interner)
        var decl_id = resolver.resolve_param_decl_ref(nsym)
        if not decl_id.is_valid():
            my_complete = False
        oid = origins.intern_param_decl_ref(decl_id, mutability)
    elif d_code == DIALECT_LIT and tag == 16:
        var set_idx = Int(cache.attrs[attr_idx].attr_idx0)
        cache.decode_attr(bc, set_idx, interner)
        if (
            cache.attrs[set_idx].dialect_code == DIALECT_LIT
            and cache.attrs[set_idx].tag == 15
        ):
            var cspan = cache.attrs[set_idx].child_attrs
            var ops = List[OriginId](capacity=Int(cspan.count))
            for i in range(Int(cspan.count)):
                var sub_idx = Int(cache.u32_pool[Int(cspan.start) + i])
                ops.append(
                    _lower_attr_to_origin_impl(
                        cache,
                        bc,
                        sub_idx,
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                        depth + 1,
                    )
                )
            var set_span = origins.intern_origin_set(ops)
            oid = origins.intern_origin_set_union(set_span, mutability)
        else:
            oid = origins.intern_untracked_origin(mutability)
    else:
        oid = origins.intern_untracked_origin(mutability)

    if my_complete and not my_scope_dep:
        cache.lowered_origins[attr_idx] = oid
    if not my_complete:
        complete = False
    if my_scope_dep:
        scope_dependent = True
    return oid


def lower_trait_symbol_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> TraitRefId:
    var complete = True
    var scope_dep = False
    return _lower_trait_symbol_attr_impl(
        cache,
        bc,
        attr_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dep,
    )


def _lower_trait_symbol_attr_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> TraitRefId:
    cache.decode_attr(bc, attr_idx, interner)
    var d_code = cache.attrs[attr_idx].dialect_code
    var tag = cache.attrs[attr_idx].tag
    if d_code != DIALECT_KGEN or tag != 76:
        return traits.intern_simple(DeclId.INVALID)

    var sym_idx = Int(cache.attrs[attr_idx].attr_idx0)
    var parts = cache.get_symbol_ref_parts(bc, sym_idx, interner)
    var trait_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
    if not trait_decl.is_valid():
        complete = False
    var pspan = cache.attrs[attr_idx].child_attrs
    var pids = List[ParamExprId](capacity=Int(pspan.count))
    for i in range(Int(pspan.count)):
        var sub_idx = Int(cache.u32_pool[Int(pspan.start) + i])
        pids.append(
            _lower_attr_to_param_expr_impl(
                cache,
                bc,
                sub_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                complete,
                scope_dependent,
            )
        )
    var param_slice = types.intern_param_slice(ImmSpan(pids))
    var is_closure = False
    if len(parts) > 0:
        var leaf = interner.resolve_ref(parts[len(parts) - 1])
        if (
            leaf == "##__mojo_closure__##"
            or leaf == "##__mojo_closure_imm__##"
            or leaf == "##__mojo_closure_mut__##"
            or leaf == "##__mojo_closure_deinit__##"
        ):
            is_closure = True

    var imm_parents = List[TraitRefId]()
    var canon_ancestors = List[TraitRefId]()
    if case .some(sig_tid) = resolver.lookup_trait_signature_type(trait_decl):
        var inner_tid = sig_tid
        if case .meta_type(m_inner) = types.get(sig_tid).kind:
            inner_tid = m_inner
        if case .trait_type(canon_tref) = types.get(inner_tid).kind:
            if traits.get(canon_tref).params == param_slice:
                return canon_tref
            imm_parents = traits.snapshot_immediate_parents(canon_tref)
            canon_ancestors = traits.snapshot_canonical_ancestors(canon_tref)
    elif resolver.is_unresolved_trait_decl(trait_decl):
        complete = False
        return traits.intern_simple(DeclId.INVALID)

    return traits.intern_trait_ref(
        trait_decl,
        param_slice,
        ImmSpan(imm_parents),
        ImmSpan(canon_ancestors),
        is_closure,
    )


def lower_constraint_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> ConstraintId:
    var complete = True
    var scope_dep = False
    return _lower_constraint_attr_impl(
        cache,
        bc,
        attr_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dep,
    )


def _lower_constraint_attr_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> ConstraintId:
    cache.decode_attr(bc, attr_idx, interner)
    var d_code = cache.attrs[attr_idx].dialect_code
    var tag = cache.attrs[attr_idx].tag
    if d_code != DIALECT_KGEN or tag != 0:
        return ConstraintId.INVALID
    var prop_idx = Int(cache.attrs[attr_idx].attr_idx0)
    var msg_idx = Int(cache.attrs[attr_idx].attr_idx2)
    var prop_pid = _lower_attr_to_param_expr_impl(
        cache,
        bc,
        prop_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dependent,
    )
    var msg_sym = UInt32(0)
    if msg_idx >= 0:
        msg_sym = cache.get_string_attr_sym(bc, msg_idx, interner)
    return constraints.intern(prop_pid, msg_sym, FileSpan.INVALID)


def _lower_pog_list_to_specs[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    pog_list_attr_idx: Int,
    type_idxs: ImmSpan[UInt32, _],
    convs: ImmSpan[UInt32, _],
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> Tuple[SliceSpan, SliceSpan, Int16]:
    var param_specs = List[FnParamSpec]()
    var body_constraints = List[ConstraintId]()
    var named_out_idx = Int16(-1)

    if pog_list_attr_idx >= 0:
        cache.decode_attr(bc, pog_list_attr_idx, interner)
        var d_code = cache.attrs[pog_list_attr_idx].dialect_code
        var tag = cache.attrs[pog_list_attr_idx].tag
        if d_code == DIALECT_KGEN and tag == 71:
            var pogs_span = cache.attrs[pog_list_attr_idx].child_attrs
            var bc_span = cache.attrs[pog_list_attr_idx].extra_u32
            for i in range(Int(pogs_span.count)):
                var pog_idx = Int(cache.u32_pool[Int(pogs_span.start) + i])
                cache.decode_attr(bc, pog_idx, interner)
                var name_sym = StringInterner.SYM_EMPTY
                var raw_passing = Int64(0)
                var raw_variadic = Int64(0)
                var def_idx = -1
                if (
                    cache.attrs[pog_idx].dialect_code == DIALECT_KGEN
                    and cache.attrs[pog_idx].tag == 70
                ):
                    name_sym = cache.get_string_attr_sym(
                        bc, Int(cache.attrs[pog_idx].attr_idx0), interner
                    )
                    raw_passing = cache.attrs[pog_idx].int_val0
                    raw_variadic = cache.attrs[pog_idx].int_val1
                    def_idx = Int(cache.attrs[pog_idx].attr_idx1)

                var tid = types.none_type()
                var is_type_var = False
                if i < len(type_idxs):
                    var pt_idx = Int(type_idxs[i])
                    is_type_var = _is_type_level_param_type(
                        cache, bc, pt_idx, interner
                    )
                    tid = _lower_type_to_type_id_impl(
                        cache,
                        bc,
                        pt_idx,
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        complete,
                        scope_dependent,
                    )

                var conv = ArgConvention.imm
                if i < len(convs):
                    var ccode = convs[i]
                    conv = map_lowered_arg_convention(ccode)
                    if ccode == 8 and named_out_idx < 0:
                        named_out_idx = Int16(i)

                var passing = map_passing_kind(
                    raw_passing, raw_variadic, is_type_var
                )
                var has_def = def_idx >= 0
                var def_pid = ParamExprId.INVALID
                if has_def:
                    def_pid = _lower_attr_to_param_expr_impl(
                        cache,
                        bc,
                        def_idx,
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        complete,
                        scope_dependent,
                    )
                param_specs.append(
                    FnParamSpec(name_sym, tid, conv, passing, has_def, def_pid)
                )

            for i in range(Int(bc_span.count)):
                var c_idx = Int(cache.u32_pool[Int(bc_span.start) + i])
                var cid = _lower_constraint_attr_impl(
                    cache,
                    bc,
                    c_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    complete,
                    scope_dependent,
                )
                if cid.is_valid():
                    body_constraints.append(cid)

    return (
        types.intern_fn_param_slice(ImmSpan(param_specs)),
        types.intern_constraint_slice(ImmSpan(body_constraints)),
        named_out_idx,
    )


def resolve_kgen_struct_instance_name(
    raw_name: String, mut interner: StringInterner
) -> List[UInt32]:
    var parts = raw_name.split("::")
    var out = List[UInt32](capacity=len(parts))
    for i in range(len(parts)):
        var p = String(parts[i].strip())
        if p.startswith("@"):
            var stripped = String(p[byte=1:])
            p = stripped^
        if p.byte_length() > 0:
            out.append(interner.intern(p))
    return out^


def _collect_pog_list_constraints[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    pog_list_attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut out: List[ConstraintId],
) raises:
    if pog_list_attr_idx < 0:
        return
    cache.decode_attr(bc, pog_list_attr_idx, interner)
    if (
        cache.attrs[pog_list_attr_idx].dialect_code != DIALECT_KGEN
        or cache.attrs[pog_list_attr_idx].tag != 71
    ):
        return
    var bc_span = cache.attrs[pog_list_attr_idx].extra_u32
    var dummy_complete = True
    var dummy_scope_dep = False
    for i in range(Int(bc_span.count)):
        var c_idx = Int(cache.u32_pool[Int(bc_span.start) + i])
        var cid = _lower_constraint_attr_impl(
            cache,
            bc,
            c_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            dummy_complete,
            dummy_scope_dep,
        )
        if cid.is_valid():
            out.append(cid)


def extract_type_signature_constraints[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    sig_type_attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> List[ConstraintId]:
    var out = List[ConstraintId]()
    if sig_type_attr_idx < 0:
        return out^
    cache.decode_attr(bc, sig_type_attr_idx, interner)
    var tidx = Int(cache.attrs[sig_type_attr_idx].type_idx)
    if tidx < 0:
        return out^
    cache.decode_type(bc, tidx, interner)
    if (
        cache.types[tidx].dialect_code == DIALECT_LIT
        and cache.types[tidx].tag == 3
    ):
        _collect_pog_list_constraints(
            cache,
            bc,
            Int(cache.types[tidx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            out,
        )
    return out^


def extract_func_type_body_constraints[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    func_type_attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> List[ConstraintId]:
    var out = List[ConstraintId]()
    if func_type_attr_idx < 0:
        return out^
    cache.decode_attr(bc, func_type_attr_idx, interner)
    var tidx = Int(cache.attrs[func_type_attr_idx].type_idx)
    if tidx < 0:
        return out^
    cache.decode_type(bc, tidx, interner)
    if (
        cache.types[tidx].dialect_code == DIALECT_KGEN
        and cache.types[tidx].tag == 6
    ):
        _collect_pog_list_constraints(
            cache,
            bc,
            Int(cache.types[tidx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            out,
        )
        var inner_tidx = Int(cache.types[tidx].type_idx0)
        if inner_tidx >= 0:
            cache.decode_type(bc, inner_tidx, interner)
            if (
                cache.types[inner_tidx].dialect_code == DIALECT_KGEN
                and cache.types[inner_tidx].tag == 7
            ):
                _collect_pog_list_constraints(
                    cache,
                    bc,
                    Int(cache.types[inner_tidx].attr_idx1),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    out,
                )
    elif (
        cache.types[tidx].dialect_code == DIALECT_KGEN
        and cache.types[tidx].tag == 7
    ):
        _collect_pog_list_constraints(
            cache,
            bc,
            Int(cache.types[tidx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            out,
        )
    return out^


def extract_trait_type_conformances[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    canonical_trait_attr_idx: Int,
    immediate_parents_attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> List[ConformanceSpec]:
    var out = List[ConformanceSpec]()
    var seen = List[TraitRefId]()

    if canonical_trait_attr_idx >= 0:
        cache.decode_attr(bc, canonical_trait_attr_idx, interner)
        var tidx = Int(cache.attrs[canonical_trait_attr_idx].type_idx)
        if tidx >= 0:
            cache.decode_type(bc, tidx, interner)
            if (
                cache.types[tidx].dialect_code == DIALECT_LIT
                and cache.types[tidx].tag == 5
            ):
                var syms_span = cache.types[tidx].child_attrs
                var cons_span = cache.types[tidx].extra_u32
                for i in range(Int(syms_span.count)):
                    var ts_idx = Int(cache.u32_pool[Int(syms_span.start) + i])
                    var tref = lower_trait_symbol_attr(
                        cache,
                        bc,
                        ts_idx,
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                    )
                    var cid = ConstraintId.INVALID
                    var msg_sym = StringInterner.SYM_EMPTY
                    if i < Int(cons_span.count):
                        var c_idx = Int(
                            cache.u32_pool[Int(cons_span.start) + i]
                        )
                        cid = lower_constraint_attr(
                            cache,
                            bc,
                            c_idx,
                            interner,
                            types,
                            param_exprs,
                            origins,
                            traits,
                            constraints,
                            resolver,
                        )
                        if cid.is_valid():
                            msg_sym = constraints.get(cid).else_message_sym
                    out.append(ConformanceSpec(tref, cid, False, msg_sym))
                    seen.append(tref)

    if immediate_parents_attr_idx >= 0:
        cache.decode_attr(bc, immediate_parents_attr_idx, interner)
        if (
            cache.attrs[immediate_parents_attr_idx].dialect_code == DIALECT_KGEN
            and cache.attrs[immediate_parents_attr_idx].tag == 77
        ):
            var pspan = cache.attrs[immediate_parents_attr_idx].child_attrs
            for i in range(Int(pspan.count)):
                var ts_idx = Int(cache.u32_pool[Int(pspan.start) + i])
                var tref = lower_trait_symbol_attr(
                    cache,
                    bc,
                    ts_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                )
                var already = False
                for si in range(len(seen)):
                    if seen[si] == tref:
                        already = True
                        break
                if not already:
                    out.append(
                        ConformanceSpec(
                            tref,
                            ConstraintId.INVALID,
                            False,
                            StringInterner.SYM_EMPTY,
                        )
                    )
                    seen.append(tref)

    return out^


def extract_trait_ref_ancestors[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    canonical_trait_attr_idx: Int,
    immediate_parents_attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    exclude_self_decl: DeclId = DeclId.INVALID,
) raises -> Tuple[List[TraitRefId], List[TraitRefId]]:
    var imm_parents = List[TraitRefId]()
    var all_ancestors = List[TraitRefId]()

    if immediate_parents_attr_idx >= 0:
        cache.decode_attr(bc, immediate_parents_attr_idx, interner)
        if (
            cache.attrs[immediate_parents_attr_idx].dialect_code == DIALECT_KGEN
            and cache.attrs[immediate_parents_attr_idx].tag == 77
        ):
            var pspan = cache.attrs[immediate_parents_attr_idx].child_attrs
            for i in range(Int(pspan.count)):
                var ts_idx = Int(cache.u32_pool[Int(pspan.start) + i])
                if exclude_self_decl.is_valid():
                    cache.decode_attr(bc, ts_idx, interner)
                    if (
                        cache.attrs[ts_idx].dialect_code == DIALECT_KGEN
                        and cache.attrs[ts_idx].tag == 76
                    ):
                        var parts = cache.get_symbol_ref_parts(
                            bc, Int(cache.attrs[ts_idx].attr_idx0), interner
                        )
                        if (
                            resolver.resolve_symbol_ref(ImmSpan(parts))
                            == exclude_self_decl
                        ):
                            continue
                imm_parents.append(
                    lower_trait_symbol_attr(
                        cache,
                        bc,
                        ts_idx,
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                    )
                )

    if canonical_trait_attr_idx >= 0:
        cache.decode_attr(bc, canonical_trait_attr_idx, interner)
        var tidx = Int(cache.attrs[canonical_trait_attr_idx].type_idx)
        if tidx >= 0:
            cache.decode_type(bc, tidx, interner)
            if (
                cache.types[tidx].dialect_code == DIALECT_LIT
                and cache.types[tidx].tag == 5
            ):
                var syms_span = cache.types[tidx].child_attrs
                for i in range(Int(syms_span.count)):
                    var ts_idx = Int(cache.u32_pool[Int(syms_span.start) + i])
                    if exclude_self_decl.is_valid():
                        cache.decode_attr(bc, ts_idx, interner)
                        if (
                            cache.attrs[ts_idx].dialect_code == DIALECT_KGEN
                            and cache.attrs[ts_idx].tag == 76
                        ):
                            var parts = cache.get_symbol_ref_parts(
                                bc, Int(cache.attrs[ts_idx].attr_idx0), interner
                            )
                            if (
                                resolver.resolve_symbol_ref(ImmSpan(parts))
                                == exclude_self_decl
                            ):
                                continue
                    all_ancestors.append(
                        lower_trait_symbol_attr(
                            cache,
                            bc,
                            ts_idx,
                            interner,
                            types,
                            param_exprs,
                            origins,
                            traits,
                            constraints,
                            resolver,
                        )
                    )

    for i in range(len(imm_parents)):
        var p_tr = imm_parents[i]
        if not p_tr.is_valid() or not traits.get(p_tr).decl.is_valid():
            continue
        if (
            exclude_self_decl.is_valid()
            and traits.get(p_tr).decl == exclude_self_decl
        ):
            continue
        var p_dup = False
        for ai in range(len(all_ancestors)):
            if all_ancestors[ai] == p_tr:
                p_dup = True
                break
        if not p_dup:
            all_ancestors.append(p_tr)
        var sub_anc = traits.snapshot_canonical_ancestors(p_tr)
        for si in range(len(sub_anc)):
            var s_tr = sub_anc[si]
            if not s_tr.is_valid() or not traits.get(s_tr).decl.is_valid():
                continue
            if (
                exclude_self_decl.is_valid()
                and traits.get(s_tr).decl == exclude_self_decl
            ):
                continue
            var s_dup = False
            for ai in range(len(all_ancestors)):
                if all_ancestors[ai] == s_tr:
                    s_dup = True
                    break
            if not s_dup:
                all_ancestors.append(s_tr)

    # Insertion sort + dedup all_ancestors by TraitRefId.raw (06 §1.1)
    for i in range(1, len(all_ancestors)):
        var key = all_ancestors[i]
        var j = i - 1
        while j >= 0 and all_ancestors[j].raw > key.raw:
            all_ancestors[j + 1] = all_ancestors[j]
            j -= 1
        all_ancestors[j + 1] = key
    var dedup_anc = List[TraitRefId](capacity=len(all_ancestors))
    for i in range(len(all_ancestors)):
        if (
            len(dedup_anc) == 0
            or dedup_anc[len(dedup_anc) - 1] != all_ancestors[i]
        ):
            dedup_anc.append(all_ancestors[i])

    return (imm_parents^, dedup_anc^)


def lower_type_attr_to_type_id[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> TypeId:
    var complete = True
    var scope_dep = False
    return _lower_type_attr_to_type_id_impl(
        cache,
        bc,
        attr_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dep,
    )


def _lower_type_attr_to_type_id_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> TypeId:
    if attr_idx < 0:
        return types.none_type()
    cache.decode_attr(bc, attr_idx, interner)
    var d_code = cache.attrs[attr_idx].dialect_code
    var tag = cache.attrs[attr_idx].tag
    var tidx = Int(cache.attrs[attr_idx].type_idx)
    if d_code == DIALECT_BUILTIN and tag == 6 and tidx >= 0:
        return _lower_type_to_type_id_impl(
            cache,
            bc,
            tidx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            complete,
            scope_dependent,
        )
    if tidx >= 0:
        return _lower_type_to_type_id_impl(
            cache,
            bc,
            tidx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            complete,
            scope_dependent,
        )
    return types.none_type()


def lower_type_to_type_id[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> TypeId:
    var complete = True
    var scope_dep = False
    return _lower_type_to_type_id_impl(
        cache,
        bc,
        type_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dep,
    )


def _extract_maximal_trait_refs_from_type(
    types: TypeArena, traits: TraitRefArena, tid: TypeId
) -> List[TraitRefId]:
    """Extract all maximal (non-ancestor) valid TraitRefIds from trait_type or trait_intersection.
    """
    var out = List[TraitRefId]()
    match types.get(tid).kind:
        case .trait_type(tr):
            if tr.is_valid():
                out.append(tr)
            return out^
        case .trait_intersection(span):
            var view = types.trait_ref_slice_view(span)
            for i in range(len(view)):
                var cand = view[i]
                if not cand.is_valid() or not traits.get(cand).decl.is_valid():
                    continue
                var is_ancestor_of_other = False
                for j in range(len(view)):
                    if i == j:
                        continue
                    var other = view[j]
                    if (
                        other == cand
                        or not other.is_valid()
                        or not traits.get(other).decl.is_valid()
                    ):
                        continue
                    var anc = traits.snapshot_canonical_ancestors(other)
                    for ai in range(len(anc)):
                        if anc[ai] == cand:
                            is_ancestor_of_other = True
                            break
                    if is_ancestor_of_other:
                        break
                    var imm = traits.snapshot_immediate_parents(other)
                    for ii in range(len(imm)):
                        if imm[ii] == cand:
                            is_ancestor_of_other = True
                            break
                    if is_ancestor_of_other:
                        break
                if not is_ancestor_of_other:
                    var dup = False
                    for oi in range(len(out)):
                        if out[oi] == cand:
                            dup = True
                            break
                    if not dup:
                        out.append(cand)
            if len(out) == 0:
                for i in range(len(view)):
                    if (
                        view[i].is_valid()
                        and traits.get(view[i]).decl.is_valid()
                    ):
                        out.append(view[i])
                        break
                if len(out) == 0 and len(view) > 0:
                    out.append(view[0])
            return out^
        case _:
            return out^


@inline(.never)
def _lower_asm_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    type_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut resolver: R,
) -> TypeId:
    var tid: TypeId
    var asm_sym = cache.types[type_idx].str_sym
    var asm_str = interner.resolve(asm_sym)
    if asm_str.startswith("!kgen.func_gen_type_builder<"):
        var fields_opt = _split_top_level_angle_fields(asm_str)
        if case .some(fields) = fields_opt:
            if len(fields) == 6:
                var p0 = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(interner.intern(fields[0]))
                    )
                )
                var p1 = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(interner.intern(fields[1]))
                    )
                )
                var p2 = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(interner.intern(fields[2]))
                    )
                )
                var p3 = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(interner.intern(fields[3]))
                    )
                )
                var p4 = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(interner.intern(fields[4]))
                    )
                )
                var p5 = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.string_val(interner.intern(fields[5]))
                    )
                )
                tid = types.intern(
                    TypeKind.func_gen_type_builder(p0, p1, p2, p3, p4, p5)
                )
                return tid
    elif asm_str.startswith("!lit.module<"):
        if case .some(parts) = _parse_module_asm_parts(asm_str, interner):
            var mid = resolver.resolve_module_ref(ImmSpan(parts))
            tid = types.intern(TypeKind.module_type(mid))
            return tid
    tid = types.intern(TypeKind.mlir_opaque_type(asm_sym))
    return tid


@inline(.never)
def _lower_builtin_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    if tag == 0:
        var w = UInt32(cache.types[type_idx].int_val0)
        var s = cache.types[type_idx].int_val1 == 1
        tid = types.intern(TypeKind.mlir_int_type(w, s))
    elif tag == 1:
        tid = types.intern(TypeKind.mlir_index_type())
    elif tag == 2:
        var in_span = cache.types[type_idx].child_types
        var res_span = cache.types[type_idx].extra_u32
        var params = List[FnParamSpec](capacity=Int(in_span.count))
        for i in range(Int(in_span.count)):
            var it_idx = Int(cache.u32_pool[Int(in_span.start) + i])
            var it_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                it_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            params.append(
                FnParamSpec(
                    StringInterner.SYM_EMPTY,
                    it_tid,
                    ArgConvention.imm,
                    PassingKind.pos_or_kw,
                    False,
                    ParamExprId.INVALID,
                )
            )
        var ret_tid = types.none_type()
        if res_span.count == 1:
            ret_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                Int(cache.u32_pool[Int(res_span.start)]),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
        elif res_span.count > 1:
            var rtids = List[TypeId](capacity=Int(res_span.count))
            for i in range(Int(res_span.count)):
                rtids.append(
                    _lower_type_to_type_id_impl(
                        cache,
                        bc,
                        Int(cache.u32_pool[Int(res_span.start) + i]),
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                    )
                )
            ret_tid = types.intern(
                TypeKind.tuple_type(types.intern_type_slice(ImmSpan(rtids)))
            )
        var meta = FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
        var meta_idx = types.intern_fn_metadata(meta)
        tid = types.intern(
            TypeKind.fn_type(
                SliceSpan.EMPTY,
                types.intern_fn_param_slice(ImmSpan(params)),
                ret_tid,
                meta_idx,
            )
        )
    elif tag == 12:
        tid = types.none_type()
    elif tag == 15:
        var elems = cache.types[type_idx].child_types
        var elem_tids = List[TypeId](capacity=Int(elems.count))
        for i in range(Int(elems.count)):
            var e_idx = Int(cache.u32_pool[Int(elems.start) + i])
            elem_tids.append(
                _lower_type_to_type_id_impl(
                    cache,
                    bc,
                    e_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        tid = types.intern(
            TypeKind.tuple_type(types.intern_type_slice(ImmSpan(elem_tids)))
        )
    elif tag == 3:
        tid = types.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_BF16))
    elif tag == 4:
        tid = types.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F16))
    elif tag == 5:
        tid = types.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F32))
    elif tag == 6:
        tid = types.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F64))
    elif tag == 7:
        tid = types.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F80))
    elif tag == 8:
        tid = types.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F128))
    else:
        tid = types.intern(
            TypeKind.mlir_opaque_type(
                interner.intern(String(t"!builtin.tag_{tag}"))
            )
        )

    return tid


@inline(.never)
def _lower_lit_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    if tag == 0:
        tid = types.intern(
            TypeKind.mlir_opaque_type(interner.intern("!lit.error"))
        )
    elif tag == 1:
        tid = types.intern(
            TypeKind.mlir_opaque_type(interner.intern("!lit.unresolved"))
        )
    elif tag == 2:
        tid = types.intern(TypeKind.ellipsis_type())
    elif tag == 3:
        var pt_span = cache.types[type_idx].child_types
        var pt_list = List[UInt32](capacity=Int(pt_span.count))
        for i in range(Int(pt_span.count)):
            pt_list.append(cache.u32_pool[Int(pt_span.start) + i])
        var pog_idx = Int(cache.types[type_idx].attr_idx0)
        var empty_convs = List[UInt32]()
        var sig_res = _lower_pog_list_to_specs(
            cache,
            bc,
            pog_idx,
            ImmSpan(pt_list),
            ImmSpan(empty_convs),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(TypeKind.type_signature(sig_res[0]))
    elif tag == 4:
        var sym_idx = Int(cache.types[type_idx].attr_idx0)
        var parts = cache.get_symbol_ref_parts(bc, sym_idx, interner)
        var decl_id = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not decl_id.is_valid():
            my_complete = False
        var pv_span = cache.types[type_idx].child_attrs
        var pids = List[ParamExprId](capacity=Int(pv_span.count))
        for i in range(Int(pv_span.count)):
            var pv_idx = Int(cache.u32_pool[Int(pv_span.start) + i])
            pids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    pv_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        tid = types.intern(
            TypeKind.struct_type(
                decl_id, types.intern_param_slice(ImmSpan(pids))
            )
        )
    elif tag == 5:
        var sym_span = cache.types[type_idx].child_attrs
        var trefs = List[TraitRefId](capacity=Int(sym_span.count))
        for i in range(Int(sym_span.count)):
            var ts_idx = Int(cache.u32_pool[Int(sym_span.start) + i])
            trefs.append(
                _lower_trait_symbol_attr_impl(
                    cache,
                    bc,
                    ts_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        if len(trefs) == 0:
            tid = types.intern(
                TypeKind.mlir_opaque_type(interner.intern("!lit.trait<>"))
            )
        elif len(trefs) == 1:
            tid = types.intern(TypeKind.trait_type(trefs[0]))
        else:
            tid = types.make_trait_intersection(ImmSpan(trefs))
    elif tag == 6:
        var inner = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.types[type_idx].type_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.make_meta_type(inner)
    elif tag == 7:
        var mutability = _lower_origin_mutability_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(TypeKind.origin_type(mutability))
    elif tag == 8:
        tid = types.intern(TypeKind.origin_set_type())
    elif tag == 9:
        var elem_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.types[type_idx].type_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var oid = _lower_attr_to_origin_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var as_idx = Int(cache.types[type_idx].attr_idx1)
        cache.decode_attr(bc, as_idx, interner)
        var addr_space = UInt32(cache.attrs[as_idx].int_val0)
        tid = types.intern(TypeKind.ref_type(elem_tid, oid, addr_space))
    elif tag == 10:
        var var_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var oid = _lower_attr_to_origin_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var as_idx = Int(cache.types[type_idx].attr_idx2)
        cache.decode_attr(bc, as_idx, interner)
        var addr_space = UInt32(cache.attrs[as_idx].int_val0)
        tid = types.intern(TypeKind.ref_pack(var_pid, oid, addr_space))
    else:
        tid = types.intern(
            TypeKind.mlir_opaque_type(
                interner.intern(String(t"!lit.tag_{tag}"))
            )
        )

    return tid


@inline(.never)
def _lower_kgen_type_lo[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    if tag == 0 or tag == 1:
        var pattr_idx = Int(cache.types[type_idx].attr_idx0)
        cache.decode_attr(bc, pattr_idx, interner)
        var pd_code = cache.attrs[pattr_idx].dialect_code
        var ptag = cache.attrs[pattr_idx].tag
        if pd_code == DIALECT_KGEN and ptag == 13:
            tid = types.intern(
                TypeKind.param_index_type(
                    UInt16(cache.attrs[pattr_idx].int_val0),
                    UInt16(cache.attrs[pattr_idx].int_val1),
                )
            )
        elif pd_code == DIALECT_KGEN and ptag == 12:
            my_scope_dep = True
            var nsym = cache.get_string_attr_sym(
                bc, Int(cache.attrs[pattr_idx].attr_idx0), interner
            )
            var d = resolver.resolve_param_decl_ref(nsym)
            if not d.is_valid():
                my_complete = False
            tid = types.intern(TypeKind.param_decl_type(d))
        elif pd_code == DIALECT_KGEN and ptag == 14:
            tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                Int(cache.attrs[pattr_idx].type_idx),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
        else:
            var pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                pattr_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            tid = types.intern(
                TypeKind.type_projection(types.type_type(), DeclId.INVALID, pid)
            )
    elif tag == 2:
        tid = types.non_struct_type()
    elif tag == 3:
        tid = types.type_type()
    elif tag == 4:
        tid = types.dtype_type()
    elif tag == 5:
        tid = types.string_type()
    elif tag == 6:
        var in_span = cache.types[type_idx].child_types
        var in_list = List[UInt32](capacity=Int(in_span.count))
        for i in range(Int(in_span.count)):
            in_list.append(cache.u32_pool[Int(in_span.start) + i])
        var body_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.types[type_idx].type_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var empty_convs = List[UInt32]()
        var pog_res = _lower_pog_list_to_specs(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            ImmSpan(in_list),
            ImmSpan(empty_convs),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(
            TypeKind.generator_type(pog_res[0], body_tid, pog_res[1])
        )
    else:
        tid = types.intern(
            TypeKind.mlir_opaque_type(
                interner.intern(String(t"!kgen.tag_{tag}"))
            )
        )
    return tid


@inline(.never)
def _lower_kgen_fn_access_sets[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    access_sets_span: SliceSpan,
    pog_params: SliceSpan,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> SliceSpan:
    var decoded_sets = List[OriginAccessSetEntry]()
    for asi in range(Int(access_sets_span.count)):
        var aset_idx = Int(cache.u32_pool[Int(access_sets_span.start) + asi])
        cache.decode_attr(bc, aset_idx, interner)
        if (
            cache.attrs[aset_idx].dialect_code == DIALECT_LIT
            and cache.attrs[aset_idx].tag == 2
        ):
            var root_idx = Int(cache.attrs[aset_idx].attr_idx0)
            var acc_span = cache.attrs[aset_idx].child_attrs
            var root_oid = _lower_attr_to_origin_impl(
                cache,
                bc,
                root_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var root_st = origins.strip_mut_cast(root_oid)
            var entry_root = OriginAccessRoot.origin_param(root_st)
            var remap_from_imp = Optional[UInt16](None)
            var remap_to_slot = UInt16(0)
            if root_st.is_valid() and Int(root_st.raw) < Int(origins.count()):
                if case .implicit_origin_ref(imp_d, imp_ix, _) = origins.get(
                    root_st
                ):
                    if imp_d == 0:
                        if case .some(arg_slot) = (
                            _match_implicit_origin_arg_idx(
                                types,
                                origins,
                                pog_params,
                                imp_d,
                                imp_ix,
                            )
                        ):
                            entry_root = OriginAccessRoot.arg_storage(arg_slot)
                            remap_from_imp = imp_ix
                            remap_to_slot = arg_slot
            var allowed_oids = List[OriginId](capacity=Int(acc_span.count))
            for aci in range(Int(acc_span.count)):
                var acc_idx = Int(cache.u32_pool[Int(acc_span.start) + aci])
                var a_oid = _lower_attr_to_origin_impl(
                    cache,
                    bc,
                    acc_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
                if case .some(fi_imp) = remap_from_imp:
                    a_oid = _remap_implicit_storage_leaf(
                        origins,
                        a_oid,
                        fi_imp,
                        remap_to_slot,
                    )
                allowed_oids.append(a_oid)
            for s_i in range(1, len(allowed_oids)):
                var s_key = allowed_oids[s_i]
                var s_j = s_i
                while (
                    s_j > 0
                    and origins._compare_canonical(allowed_oids[s_j - 1], s_key)
                    > 0
                ):
                    allowed_oids[s_j] = allowed_oids[s_j - 1]
                    s_j -= 1
                allowed_oids[s_j] = s_key
            var allowed_span = types.intern_access_origins(
                ImmSpan(allowed_oids)
            )
            decoded_sets.append(OriginAccessSetEntry(entry_root, allowed_span))
    for ds_i in range(1, len(decoded_sets)):
        var ds_key = decoded_sets[ds_i]
        var ds_j = ds_i
        while (
            ds_j > 0
            and _compare_access_root(
                origins,
                decoded_sets[ds_j - 1].root,
                ds_key.root,
            )
            > 0
        ):
            decoded_sets[ds_j] = decoded_sets[ds_j - 1]
            ds_j -= 1
        decoded_sets[ds_j] = ds_key
    return types.intern_access_sets(ImmSpan(decoded_sets))


@inline(.never)
def _lower_kgen_fn_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    var fn_ty_idx = Int(cache.types[type_idx].type_idx0)
    var meta_attr_idx = Int(cache.types[type_idx].attr_idx0)
    var arg_pogs_idx = Int(cache.types[type_idx].attr_idx1)

    cache.decode_type(bc, fn_ty_idx, interner)
    var in_span = cache.types[fn_ty_idx].child_types
    var res_span = cache.types[fn_ty_idx].extra_u32
    var in_list = List[UInt32](capacity=Int(in_span.count))
    for i in range(Int(in_span.count)):
        in_list.append(cache.u32_pool[Int(in_span.start) + i])

    cache.decode_attr(bc, meta_attr_idx, interner)
    var conv_span = cache.attrs[meta_attr_idx].extra_u32
    var conv_list = List[UInt32](capacity=Int(conv_span.count))
    for i in range(Int(conv_span.count)):
        conv_list.append(cache.u32_pool[Int(conv_span.start) + i])
    var fn_effects = UInt64(cache.attrs[meta_attr_idx].int_val0)
    var orig_meta_idx = Int(cache.attrs[meta_attr_idx].attr_idx0)

    var pog_res = _lower_pog_list_to_specs(
        cache,
        bc,
        arg_pogs_idx,
        ImmSpan(in_list),
        ImmSpan(conv_list),
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )

    var ret_tid = types.none_type()
    var err_tid = types.never_type()
    var is_raising = (fn_effects & 1) != 0
    if pog_res[2] >= 0 and Int(pog_res[2]) < len(in_list):
        var out_pt_idx = Int(in_list[Int(pog_res[2])])
        cache.decode_type(bc, out_pt_idx, interner)
        if (
            cache.types[out_pt_idx].dialect_code == DIALECT_LIT
            and cache.types[out_pt_idx].tag == 9
        ) or (
            cache.types[out_pt_idx].dialect_code == DIALECT_KGEN
            and cache.types[out_pt_idx].tag == 9
        ):
            ret_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                Int(cache.types[out_pt_idx].type_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
        else:
            ret_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                out_pt_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
    elif res_span.count >= 1:
        ret_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.u32_pool[Int(res_span.start)]),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    if is_raising:
        for ci in range(len(conv_list)):
            if conv_list[ci] == 9 and ci < len(in_list):
                var err_pt_idx = Int(in_list[ci])
                cache.decode_type(bc, err_pt_idx, interner)
                if (
                    cache.types[err_pt_idx].dialect_code == DIALECT_LIT
                    and cache.types[err_pt_idx].tag == 9
                ) or (
                    cache.types[err_pt_idx].dialect_code == DIALECT_KGEN
                    and cache.types[err_pt_idx].tag == 9
                ):
                    err_tid = _lower_type_to_type_id_impl(
                        cache,
                        bc,
                        Int(cache.types[err_pt_idx].type_idx0),
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                    )
                else:
                    err_tid = _lower_type_to_type_id_impl(
                        cache,
                        bc,
                        err_pt_idx,
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                    )

    var num_imp_origins = UInt16(0)
    var cap_origins_span = SliceSpan.EMPTY
    var is_thin = True
    var def_interior = False
    var nested_origin_access = FnMetadata.NESTED_UNRESTRICTED
    var access_sets_span_ir = SliceSpan.EMPTY
    if orig_meta_idx >= 0:
        cache.decode_attr(bc, orig_meta_idx, interner)
        if (
            cache.attrs[orig_meta_idx].dialect_code == DIALECT_LIT
            and cache.attrs[orig_meta_idx].tag == 4
        ):
            num_imp_origins = UInt16(cache.attrs[orig_meta_idx].int_val0)
            var raw_nested_ro_flag = (cache.attrs[orig_meta_idx].flags & 1) != 0
            def_interior = (cache.attrs[orig_meta_idx].flags & 2) != 0
            var raw_noa = cache.attrs[orig_meta_idx].int_val1
            if raw_noa == 2:
                nested_origin_access = FnMetadata.NESTED_READ_NONE
            elif raw_noa == 1 or raw_nested_ro_flag:
                nested_origin_access = FnMetadata.NESTED_READ_ONLY
            var cap_set_idx = Int(cache.attrs[orig_meta_idx].attr_idx0)
            var access_sets_span = cache.attrs[orig_meta_idx].child_attrs
            if cap_set_idx >= 0:
                cache.decode_attr(bc, cap_set_idx, interner)
                if (
                    cache.attrs[cap_set_idx].dialect_code == DIALECT_LIT
                    and cache.attrs[cap_set_idx].tag == 15
                ):
                    var cap_span = cache.attrs[cap_set_idx].child_attrs
                    if cap_span.count > 0:
                        var cap_ops = List[OriginId](
                            capacity=Int(cap_span.count)
                        )
                        for ci in range(Int(cap_span.count)):
                            cap_ops.append(
                                _lower_attr_to_origin_impl(
                                    cache,
                                    bc,
                                    Int(
                                        cache.u32_pool[Int(cap_span.start) + ci]
                                    ),
                                    interner,
                                    types,
                                    param_exprs,
                                    origins,
                                    traits,
                                    constraints,
                                    resolver,
                                    my_complete,
                                    my_scope_dep,
                                )
                            )
                        cap_origins_span = origins.intern_origin_set(cap_ops)
                        is_thin = False
            if access_sets_span.count > 0:
                access_sets_span_ir = _lower_kgen_fn_access_sets(
                    cache,
                    bc,
                    access_sets_span,
                    pog_res[0],
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
    var fn_meta = FnMetadata(
        is_raising,
        err_tid,
        False,
        False,
        False,
        (fn_effects & (1 << 9)) != 0,
        is_thin,
        (fn_effects & (1 << 1)) != 0,
        num_imp_origins,
        cap_origins_span,
        def_interior,
        pog_res[2],
        False,
        SliceSpan.EMPTY,
        nested_origin_access,
        access_sets_span_ir,
        (fn_effects & (1 << 10)) != 0,
    )
    var meta_idx = types.intern_fn_metadata(fn_meta)
    tid = types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, pog_res[0], ret_tid, meta_idx)
    )
    return tid


@inline(.never)
def _lower_kgen_type_mid[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    if tag == 8:
        var fl_idx = Int(cache.types[type_idx].attr_idx0)
        cache.decode_attr(bc, fl_idx, interner)
        var f_decl = DeclId.INVALID
        var f_params = SliceSpan.EMPTY
        if (
            cache.attrs[fl_idx].dialect_code == DIALECT_KGEN
            and cache.attrs[fl_idx].tag == 19
        ):
            var parts = cache.get_symbol_ref_parts(
                bc, Int(cache.attrs[fl_idx].attr_idx0), interner
            )
            f_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
            if not f_decl.is_valid():
                my_complete = False
            var pv_span = cache.attrs[fl_idx].child_attrs
            var pids = List[ParamExprId](capacity=Int(pv_span.count))
            for i in range(Int(pv_span.count)):
                pids.append(
                    _lower_attr_to_param_expr_impl(
                        cache,
                        bc,
                        Int(cache.u32_pool[Int(pv_span.start) + i]),
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                    )
                )
            f_params = types.intern_param_slice(ImmSpan(pids))
        tid = types.intern(TypeKind.fn_literal(f_decl, f_params))
    elif tag == 9:
        var elem_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.types[type_idx].type_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var as_idx = Int(cache.types[type_idx].attr_idx0)
        cache.decode_attr(bc, as_idx, interner)
        var addr_space = UInt32(cache.attrs[as_idx].int_val0)
        var is_nn = cache.types[type_idx].flags != 0
        tid = types.intern(TypeKind.pointer_type(elem_tid, addr_space, is_nn))
    elif tag == 10:
        var elem_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.types[type_idx].type_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(TypeKind.param_list_type(elem_tid))
    elif tag == 11:
        tid = types.none_type()
    elif tag == 12:
        tid = types.intern(TypeKind.target_type())
    elif tag == 13:
        tid = types.intern(TypeKind.build_info_type())
    else:
        tid = types.intern(
            TypeKind.mlir_opaque_type(
                interner.intern(String(t"!kgen.tag_{tag}"))
            )
        )
    return tid


@inline(.never)
def _lower_kgen_type_hi[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    if tag == 14:
        var elems_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var is_mem_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var min_align_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx2),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var d_raw = cache.types[type_idx].int_val0
        var domain = KGENStructDomain.unset
        if d_raw == 1:
            domain = KGENStructDomain.layout
        elif d_raw == 2:
            domain = KGENStructDomain.value
        tid = types.intern(
            TypeKind.kgen_struct_type(
                elems_pid, is_mem_pid, min_align_pid, domain
            )
        )
    elif tag == 15:
        var name_sym = cache.get_string_attr_sym(
            bc, Int(cache.types[type_idx].attr_idx0), interner
        )
        var parts = resolve_kgen_struct_instance_name(
            interner.resolve(name_sym), interner
        )
        var decl_id = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not decl_id.is_valid():
            my_complete = False
        var pv_span = cache.types[type_idx].child_attrs
        var pids = List[ParamExprId](capacity=Int(pv_span.count))
        for i in range(Int(pv_span.count)):
            var pv_idx = Int(cache.u32_pool[Int(pv_span.start) + i])
            pids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    pv_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        tid = types.intern(
            TypeKind.struct_type(
                decl_id, types.intern_param_slice(ImmSpan(pids))
            )
        )
    elif tag == 16:
        var v_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(TypeKind.variant_type(v_pid))
    elif tag == 17 or tag == 18:
        tid = types.intern(
            TypeKind.mlir_deferred_type(interner.intern("!kgen.deferred_type"))
        )
    elif tag == 19:
        tid = types.never_type()
    elif tag == 20:
        var sz_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var dt_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(TypeKind.simd_type(sz_pid, dt_pid))
    elif tag == 21:
        var v_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.types[type_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        tid = types.intern(TypeKind.untagged_union_type(v_pid))
    else:
        tid = types.intern(
            TypeKind.mlir_opaque_type(
                interner.intern(String(t"!kgen.tag_{tag}"))
            )
        )

    return tid


@inline(.never)
def _lower_kgen_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    if tag <= 6:
        return _lower_kgen_type_lo(
            cache,
            bc,
            type_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 7:
        return _lower_kgen_fn_type(
            cache,
            bc,
            type_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag <= 13:
        return _lower_kgen_type_mid(
            cache,
            bc,
            type_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_kgen_type_hi(
        cache,
        bc,
        type_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_pop_co_m_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    d_code: UInt8,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    var tid: TypeId
    if d_code == DIALECT_POP:
        if tag == 0:
            var sz_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                Int(cache.types[type_idx].attr_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var elem_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                Int(cache.types[type_idx].type_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            tid = types.intern(TypeKind.pop_array_type(sz_pid, elem_tid))
        elif tag == 1:
            var v_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                Int(cache.types[type_idx].attr_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            tid = types.intern(TypeKind.pop_union_type(v_pid))
        elif tag == 2:
            tid = types.intern(TypeKind.pop_int_literal_type())
        elif tag == 3:
            tid = types.intern(TypeKind.pop_float_literal_type())
            param_exprs.mark_float_literal_type(tid)
        else:
            tid = types.intern(
                TypeKind.mlir_opaque_type(
                    interner.intern(String(t"!pop.tag_{tag}"))
                )
            )

    elif d_code == DIALECT_CO:
        if tag == 0:
            tid = types.intern(
                TypeKind.mlir_opaque_type(interner.intern("!co.routine"))
            )
        else:
            tid = types.intern(
                TypeKind.mlir_opaque_type(
                    interner.intern(String(t"!co.tag_{tag}"))
                )
            )

    elif d_code == DIALECT_M:
        if tag == 0:
            var elem_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                Int(cache.types[type_idx].type_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var sz_pid = param_exprs.make_int(
                cache.types[type_idx].int_val0,
                types.intern(TypeKind.mlir_index_type()),
            )
            tid = types.intern(TypeKind.pop_array_type(sz_pid, elem_tid))
        elif tag == 1:
            tid = types.intern(
                TypeKind.mlir_opaque_type(interner.intern("!M.aligned_bytes"))
            )
        else:
            tid = types.intern(
                TypeKind.mlir_opaque_type(
                    interner.intern(String(t"!M.tag_{tag}"))
                )
            )

    else:
        tid = types.intern(
            TypeKind.mlir_opaque_type(
                interner.intern(String(t"!dialect_{d_code}_tag_{tag}"))
            )
        )
    return tid


@inline(.never)
def _lower_non_kgen_type[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    d_code: UInt8,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> TypeId:
    if d_code == DIALECT_BUILTIN:
        return _lower_builtin_type(
            cache,
            bc,
            type_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif d_code == DIALECT_LIT:
        return _lower_lit_type(
            cache,
            bc,
            type_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif d_code == DIALECT_POP or d_code == DIALECT_CO or d_code == DIALECT_M:
        return _lower_pop_co_m_type(
            cache,
            bc,
            type_idx,
            d_code,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return types.intern(
        TypeKind.mlir_opaque_type(
            interner.intern(String(t"!dialect_{d_code}_tag_{tag}"))
        )
    )


def _lower_type_to_type_id_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    type_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> TypeId:
    if type_idx < 0:
        return types.none_type()
    if case .some(cached) = cache.lowered_types.find(type_idx):
        return cached
    var my_complete = True
    var my_scope_dep = False
    cache.decode_type(bc, type_idx, interner)
    var d_code = cache.types[type_idx].dialect_code
    var tag = cache.types[type_idx].tag
    if d_code == DIALECT_ASM:
        var asm_tid = _lower_asm_type(
            cache, type_idx, interner, types, param_exprs, resolver
        )
        cache.lowered_types[type_idx] = asm_tid
        return asm_tid
    var tid: TypeId
    if d_code == DIALECT_KGEN:
        tid = _lower_kgen_type(
            cache,
            bc,
            type_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    else:
        tid = _lower_non_kgen_type(
            cache,
            bc,
            type_idx,
            d_code,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    if my_complete and not my_scope_dep:
        cache.lowered_types[type_idx] = tid
    if not my_complete:
        complete = False
    if my_scope_dep:
        scope_dependent = True
    return tid


def lower_attr_to_param_expr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
) raises -> ParamExprId:
    var complete = True
    var scope_dep = False
    return _lower_attr_to_param_expr_impl(
        cache,
        bc,
        attr_idx,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        complete,
        scope_dep,
    )


@inline(.never)
def _lower_asm_attr(
    cache: DialectDecoderCache,
    attr_idx: Int,
    mut interner: StringInterner,
    mut param_exprs: ParamExprStore,
) -> ParamExprId:
    var pid: ParamExprId
    var sym = cache.attrs[attr_idx].str_sym
    var s = interner.resolve(sym)
    if s.startswith("#kgen.is_refined_type<"):
        pid = param_exprs.intern(ParamExprNode.value(PValue.string_val(sym)))
    else:
        pid = param_exprs.intern(ParamExprNode.value(PValue.string_val(sym)))
    return pid


@inline(.never)
def _lower_builtin_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 0:
        var cspan = cache.attrs[attr_idx].child_attrs
        var items = List[ParamExprId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            items.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(),
                    param_exprs.push_args(ImmSpan(items)),
                )
            )
        )
    elif tag == 1:
        var pspan = cache.attrs[attr_idx].pair_span
        var kv_items = List[ParamExprId](capacity=Int(pspan.count))
        for i in range(Int(pspan.count)):
            kv_items.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(pspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(),
                    param_exprs.push_args(ImmSpan(kv_items)),
                )
            )
        )
    elif tag == 2 or tag == 3:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(cache.attrs[attr_idx].str_sym)
            )
        )
    elif tag == 6:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.make_type(tid)
    elif tag == 7:
        pid = param_exprs.make_bool(True)
    elif tag == 8:
        var tidx = Int(cache.attrs[attr_idx].type_idx)
        var bw = cache.attrs[attr_idx].flags
        if _is_i1_type(cache, bc, tidx, interner):
            pid = param_exprs.make_bool(cache.attrs[attr_idx].int_val0 != 0)
        else:
            var tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                tidx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            if bw <= 64:
                pid = param_exprs.make_int(cache.attrs[attr_idx].int_val0, tid)
            else:
                var wspan = cache.attrs[attr_idx].word_span
                var limbs = List[UInt32](capacity=Int(wspan.count) * 2)
                for i in range(Int(wspan.count)):
                    var w = cache.u64_pool[Int(wspan.start) + i]
                    limbs.append(UInt32(w & 0xFFFF_FFFF))
                    limbs.append(UInt32(w >> 32))
                var limb_span = param_exprs.push_bigint_limbs(ImmSpan(limbs))
                pid = param_exprs.intern(
                    ParamExprNode.value(
                        PValue.bigint_val(limb_span, False, tid)
                    )
                )
    elif tag == 9:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var bits = UInt64(cache.attrs[attr_idx].int_val0)
        pid = param_exprs.make_float(bits, tid)
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(
                    interner.intern(String(t"#builtin.tag_{tag}"))
                )
            )
        )

    return pid


@inline(.never)
def _lower_lit_attr_lo[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 1:
        var parts = cache.get_symbol_ref_parts(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        var s_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not s_decl.is_valid():
            my_complete = False
        pid = param_exprs.intern(
            ParamExprNode.value(PValue.generator_val(s_decl, SliceSpan.EMPTY))
        )
    elif tag == 2:
        # OriginAccessSetAttr(root, accesses)
        var root_oid = _lower_attr_to_origin_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var acc_span = cache.attrs[attr_idx].child_attrs
        var args = List[ParamExprId](capacity=1 + Int(acc_span.count))
        args.append(
            param_exprs.intern(ParamExprNode.value(PValue.origin_val(root_oid)))
        )
        for ai in range(Int(acc_span.count)):
            var a_oid = _lower_attr_to_origin_impl(
                cache,
                bc,
                Int(cache.u32_pool[Int(acc_span.start) + ai]),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            args.append(
                param_exprs.intern(
                    ParamExprNode.value(PValue.origin_val(a_oid))
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(),
                    param_exprs.push_args(ImmSpan(args)),
                )
            )
        )
    elif tag == 3:
        pid = param_exprs.intern(ParamExprNode.value(PValue.ellipsis_val()))
    elif tag == 4:
        var cap_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var cap_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            cap_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var num_imp_pid = param_exprs.make_int(
            cache.attrs[attr_idx].int_val0, types.none_type()
        )
        var args = List[ParamExprId](capacity=2)
        args.append(num_imp_pid)
        args.append(cap_pid)
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(),
                    param_exprs.push_args(ImmSpan(args)),
                )
            )
        )
    elif tag == 7:
        var inner = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.unpacked(inner))
    elif tag == 10:
        var lhs = _lower_attr_to_origin_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var rhs = _lower_attr_to_origin_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.origin_eq(lhs, rhs))
    elif tag == 15:
        var cspan = cache.attrs[attr_idx].child_attrs
        var ops = List[OriginId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            ops.append(
                _lower_attr_to_origin_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        var set_span = origins.intern_origin_set(ops)
        pid = param_exprs.intern(
            ParamExprNode.value(PValue.origin_set_val(set_span))
        )
    elif tag == 16:
        var inner = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.origin_set_union(inner))
    elif tag == 17:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.type_param(tid, tid))
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#lit.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_lit_attr_hi[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if (
        tag == 9
        or tag == 11
        or tag == 12
        or tag == 13
        or tag == 14
        or tag == 25
        or tag == 26
        or tag == 27
        or tag == 28
        or tag == 31
    ):
        var oid = _lower_attr_to_origin_impl(
            cache,
            bc,
            attr_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.value(PValue.origin_val(oid)))
    elif tag == 18:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var pspan = cache.attrs[attr_idx].pair_span
        var field_pids = List[ParamExprId](capacity=Int(pspan.count) // 2)
        var i = 0
        while i + 1 < Int(pspan.count):
            var val_idx = Int(cache.u32_pool[Int(pspan.start) + i + 1])
            field_pids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    val_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
            i += 2
        var args_span = param_exprs.push_args(ImmSpan(field_pids))
        pid = param_exprs.intern(
            ParamExprNode.value(PValue.struct_val(tid, args_span))
        )
    elif tag == 19:
        var sv_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var fsym = cache.get_string_attr_sym(
            bc, Int(cache.attrs[attr_idx].attr_idx1), interner
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.struct_extract_named(sv_pid, fsym, res_tid)
        )
    elif tag == 20:
        var cspan = cache.attrs[attr_idx].child_attrs
        var ops = List[OriginId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            ops.append(
                _lower_attr_to_origin_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        var set_span = origins.intern_origin_set(ops)
        var first_oid = ops[0] if len(
            ops
        ) > 0 else origins.intern_untracked_origin(OriginMutability.imm())
        pid = param_exprs.intern(
            ParamExprNode.value(PValue.ref_pack_val(set_span, first_oid))
        )
    elif tag == 23 or tag == 24:
        var rep_idx = Int(cache.attrs[attr_idx].attr_idx1)
        var target_idx = rep_idx if rep_idx >= 0 else Int(
            cache.attrs[attr_idx].attr_idx0
        )
        pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            target_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 21 or tag == 22 or tag == 29 or tag == 30:
        pid = param_exprs.make_int(
            cache.attrs[attr_idx].int_val0, types.none_type()
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#lit.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_lit_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if (
        tag == 1
        or tag == 2
        or tag == 3
        or tag == 4
        or tag == 7
        or tag == 10
        or tag == 15
        or tag == 16
        or tag == 17
    ):
        return _lower_lit_attr_lo(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_lit_attr_hi(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_kgen_attr_0_7[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 0:
        pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 1 or tag == 3 or tag == 33:
        var vspan = cache.attrs[attr_idx].child_attrs
        var vpids = List[ParamExprId](capacity=Int(vspan.count))
        for i in range(Int(vspan.count)):
            vpids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(vspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        var args_span = param_exprs.push_args(ImmSpan(vpids))
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(types.none_type(), args_span)
            )
        )
    elif tag == 2 or tag == 10:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.type_param(tid, tid))
    elif tag == 4:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var vspan = cache.attrs[attr_idx].child_attrs
        var vpids = List[ParamExprId](capacity=Int(vspan.count))
        for i in range(Int(vspan.count)):
            vpids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(vspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        var args_span = param_exprs.push_args(ImmSpan(vpids))
        pid = param_exprs.intern(
            ParamExprNode.value(PValue.param_list_val(tid, args_span))
        )
    elif tag == 5:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var b = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var pl = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var gen = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx2),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.param_list_reduce(b, pl, gen, tid)
        )
    elif tag == 6:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var cnt = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var gen = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.param_list_tabulate(cnt, gen, tid)
        )
    elif tag == 7:
        var pl = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.param_list_size(pl))
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_8_14[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 8:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var pl = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var idx_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.param_list_get(pl, idx_pid, tid))
    elif tag == 9:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var pls_idx = Int(cache.attrs[attr_idx].attr_idx0)
        cache.decode_attr(bc, pls_idx, interner)
        var args = List[ParamExprId]()
        if (
            cache.attrs[pls_idx].dialect_code == DIALECT_KGEN
            and cache.attrs[pls_idx].tag == 4
        ):
            var cspan = cache.attrs[pls_idx].child_attrs
            for i in range(Int(cspan.count)):
                args.append(
                    _lower_attr_to_param_expr_impl(
                        cache,
                        bc,
                        Int(cache.u32_pool[Int(cspan.start) + i]),
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                    )
                )
        else:
            args.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    pls_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.param_list_concat(
                param_exprs.push_args(ImmSpan(args)), tid
            )
        )
    elif tag == 11:
        pid = param_exprs.intern(ParamExprNode.value(PValue.none_val()))
    elif tag == 12:
        my_scope_dep = True
        var nsym = cache.get_string_attr_sym(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        var d = resolver.resolve_param_decl_ref(nsym)
        if not d.is_valid():
            my_complete = False
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.param_decl_ref(d, tid))
    elif tag == 13:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.param_index_ref(
                UInt16(cache.attrs[attr_idx].int_val0),
                UInt16(cache.attrs[attr_idx].int_val1),
                tid,
            )
        )
    elif tag == 14:
        var tv_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var mlir_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].int_val0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.type_param(tv_tid, mlir_tid))
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_15_22[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 15:
        var gen = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var pb_idx = Int(cache.attrs[attr_idx].attr_idx1)
        cache.decode_attr(bc, pb_idx, interner)
        var bvals = List[ParamExprId]()
        var mask_pids = List[ParamExprId]()
        if (
            cache.attrs[pb_idx].dialect_code == DIALECT_KGEN
            and cache.attrs[pb_idx].tag == 83
        ):
            var bv_span = cache.attrs[pb_idx].child_attrs
            for i in range(Int(bv_span.count)):
                bvals.append(
                    _lower_attr_to_param_expr_impl(
                        cache,
                        bc,
                        Int(cache.u32_pool[Int(bv_span.start) + i]),
                        interner,
                        types,
                        param_exprs,
                        origins,
                        traits,
                        constraints,
                        resolver,
                        my_complete,
                        my_scope_dep,
                    )
                )
            var mask_idx = Int(cache.attrs[pb_idx].attr_idx0)
            if mask_idx >= 0:
                cache.decode_attr(bc, mask_idx, interner)
                if (
                    cache.attrs[mask_idx].dialect_code == DIALECT_BUILTIN
                    and cache.attrs[mask_idx].tag == 17
                ):
                    var wspan = cache.attrs[mask_idx].word_span
                    var sz = Int(cache.attrs[mask_idx].int_val0)
                    var limit = sz if (
                        sz > 0 and sz <= Int(wspan.count)
                    ) else Int(wspan.count)
                    for mi in range(limit):
                        var bit = cache.u64_pool[Int(wspan.start) + mi] != 0
                        mask_pids.append(param_exprs.make_bool(bit))
        var discharged_idx = Int(cache.attrs[attr_idx].attr_idx2)
        if discharged_idx >= 0:
            var _dis_complete = True
            var _dis_scope_dep = False
            _ = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                discharged_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                _dis_complete,
                _dis_scope_dep,
            )
        pid = param_exprs.intern(
            ParamExprNode.bind_params(
                gen,
                param_exprs.push_args(ImmSpan(mask_pids)),
                param_exprs.push_args(ImmSpan(bvals)),
            )
        )
    elif tag == 16:
        var parts = cache.get_symbol_ref_parts(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        var t_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not t_decl.is_valid():
            my_complete = False
        var pspan = cache.attrs[attr_idx].child_attrs
        var pids = List[ParamExprId](capacity=Int(pspan.count))
        for i in range(Int(pspan.count)):
            pids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(pspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.generator_val(
                    t_decl, param_exprs.push_args(ImmSpan(pids))
                )
            )
        )
    elif tag == 17:
        var parts = cache.get_symbol_ref_parts(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        var t_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not t_decl.is_valid():
            my_complete = False
        var st_tid = types.intern(
            TypeKind.struct_type(t_decl, SliceSpan.EMPTY)
        ) if t_decl.is_valid() else _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.make_type(st_tid)
    elif tag == 18:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.dtype_val(UInt16(cache.attrs[attr_idx].int_val0))
            )
        )
    elif tag == 19:
        var parts = cache.get_symbol_ref_parts(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        var f_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not f_decl.is_valid():
            my_complete = False
        var pspan = cache.attrs[attr_idx].child_attrs
        var pids = List[ParamExprId](capacity=Int(pspan.count))
        for i in range(Int(pspan.count)):
            pids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(pspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.generator_val(
                    f_decl, param_exprs.push_args(ImmSpan(pids))
                )
            )
        )
    elif tag == 20:
        var inner = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.quote_node(inner))
    elif tag == 21:
        pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        param_exprs.inline_generator_exprs.add(pid)
    elif tag == 22:
        var tgt_idx = cache.attrs[attr_idx].attr_idx0
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.target_val(UInt32(tgt_idx if tgt_idx >= 0 else 0))
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_24_26[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 24 or tag == 82:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var vspan = cache.attrs[attr_idx].child_attrs
        var fpids = List[ParamExprId](capacity=Int(vspan.count))
        for i in range(Int(vspan.count)):
            fpids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(vspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.struct_val(tid, param_exprs.push_args(ImmSpan(fpids)))
            )
        )
    elif tag == 25:
        var sv_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var fn_idx = Int(cache.attrs[attr_idx].attr_idx1)
        cache.decode_attr(bc, fn_idx, interner)
        var field_val = UInt32(0)
        var is_named = False
        if (
            cache.attrs[fn_idx].dialect_code == DIALECT_BUILTIN
            and cache.attrs[fn_idx].tag == 8
        ):
            field_val = UInt32(cache.attrs[fn_idx].int_val0)
        elif (
            cache.attrs[fn_idx].dialect_code == DIALECT_BUILTIN
            and cache.attrs[fn_idx].tag == 2
        ):
            field_val = cache.attrs[fn_idx].str_sym
            is_named = True
        else:
            var fn_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                fn_idx,
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            if case .value(fpv) = param_exprs.get(fn_pid):
                if case .int_val(iv, _) = fpv:
                    field_val = UInt32(iv)
                elif case .string_val(ss) = fpv:
                    field_val = ss
                    is_named = True
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        if is_named:
            pid = param_exprs.intern(
                ParamExprNode.struct_extract_named(sv_pid, field_val, res_tid)
            )
        else:
            pid = param_exprs.intern(
                ParamExprNode.struct_extract(sv_pid, field_val, res_tid)
            )
    elif tag == 26 or tag == 45:
        var target_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var inp = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var is_trait_target = False
        match types.get(target_tid).kind:
            case .trait_type(_):
                is_trait_target = True
            case .trait_intersection(_):
                is_trait_target = True
            case _:
                pass
        if not is_trait_target:
            var is_raw_trait_type = (
                cache.attrs[attr_idx].type_idx >= 0
                and cache.types[
                    Int(cache.attrs[attr_idx].type_idx)
                ].dialect_code
                == DIALECT_LIT
                and cache.types[Int(cache.attrs[attr_idx].type_idx)].tag == 5
            )
            if is_raw_trait_type:
                my_complete = False
                var tref = traits.intern_simple(DeclId.INVALID)
                pid = param_exprs.intern(
                    ParamExprNode.upcast(inp, tref) if tag
                    == 26 else ParamExprNode.downcast(inp, tref)
                )
            else:
                var single_arg = List[ParamExprId](capacity=1)
                single_arg.append(inp)
                pid = param_exprs.intern(
                    ParamExprNode.param_op(
                        ParamOpCode.rebind,
                        param_exprs.push_args(ImmSpan(single_arg)),
                        target_tid,
                    )
                )
        else:
            var leaves = _extract_maximal_trait_refs_from_type(
                types, traits, target_tid
            )
            if len(leaves) == 0:
                my_complete = False
                var tref = traits.intern_simple(DeclId.INVALID)
                pid = param_exprs.intern(
                    ParamExprNode.upcast(inp, tref) if tag
                    == 26 else ParamExprNode.downcast(inp, tref)
                )
            elif len(leaves) == 1:
                var tref = leaves[0]
                if not traits.get(tref).decl.is_valid():
                    my_complete = False
                pid = param_exprs.intern(
                    ParamExprNode.upcast(inp, tref) if tag
                    == 26 else ParamExprNode.downcast(inp, tref)
                )
            else:
                for li in range(len(leaves)):
                    if not traits.get(leaves[li]).decl.is_valid():
                        my_complete = False
                var canon_intersection_tid = types.make_trait_intersection(
                    ImmSpan(leaves)
                )
                var single_arg = List[ParamExprId](capacity=1)
                single_arg.append(inp)
                pid = param_exprs.intern(
                    ParamExprNode.param_op(
                        ParamOpCode.rebind,
                        param_exprs.push_args(ImmSpan(single_arg)),
                        canon_intersection_tid,
                    )
                )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_27_41[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 27:
        var tv_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var tref = _lower_trait_symbol_attr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var wname_sym = cache.get_string_attr_sym(
            bc, Int(cache.attrs[attr_idx].attr_idx2), interner
        )
        var member_decl = resolver.resolve_trait_witness(
            traits.get(tref).decl, wname_sym
        )
        if traits.get(tref).decl.is_valid() and not member_decl.is_valid():
            my_complete = False
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.get_witness(tv_pid, tref, member_decl, res_tid)
        )
    elif tag == 28:
        var val_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var var_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var v_idx = UInt32(cache.attrs[attr_idx].int_val0)
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(val_pid)
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.enum_val(
                    var_tid,
                    v_idx,
                    param_exprs.push_args(ImmSpan(single_arg)),
                )
            )
        )
    elif tag == 30:
        var poc_raw = cache.attrs[attr_idx].int_val0
        var res_tidx = Int(cache.attrs[attr_idx].type_idx)
        var is_i1 = _is_i1_type(cache, bc, res_tidx, interner)
        var opc = map_poc_opcode(poc_raw, is_i1)
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            res_tidx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var ospan = cache.attrs[attr_idx].child_attrs
        var opids = List[ParamExprId](capacity=Int(ospan.count))
        for i in range(Int(ospan.count)):
            opids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(ospan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                opc, param_exprs.push_args(ImmSpan(opids)), res_tid
            )
        )
    elif tag == 34 or tag == 46 or tag == 63 or tag == 72:
        pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 40:
        var exp_idx = Int(cache.attrs[attr_idx].attr_idx2)
        var target_idx = exp_idx if exp_idx >= 0 else Int(
            cache.attrs[attr_idx].attr_idx1
        )
        pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            target_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 41:
        var parts = cache.get_symbol_ref_parts(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        var nested_sym = cache.get_string_attr_sym(
            bc, Int(cache.attrs[attr_idx].attr_idx1), interner
        )
        var full_parts = List[UInt32](capacity=len(parts) + 1)
        for pi in range(len(parts)):
            full_parts.append(parts[pi])
        if nested_sym != StringInterner.SYM_EMPTY:
            full_parts.append(nested_sym)
        var c_decl = resolver.resolve_symbol_ref(ImmSpan(full_parts))
        if not c_decl.is_valid() and len(parts) > 0:
            c_decl = resolver.resolve_symbol_ref(ImmSpan(parts))
        if not c_decl.is_valid():
            my_complete = False
        pid = param_exprs.intern(
            ParamExprNode.value(PValue.generator_val(c_decl, SliceSpan.EMPTY))
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_44[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 44:
        var tv = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var tt_idx = Int(cache.attrs[attr_idx].attr_idx1)
        if tt_idx >= 0:
            cache.decode_attr(bc, tt_idx, interner)
            if (
                cache.attrs[tt_idx].dialect_code == DIALECT_KGEN
                and cache.attrs[tt_idx].tag == 76
            ):
                var tref = _lower_trait_symbol_attr_impl(
                    cache,
                    bc,
                    tt_idx,
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
                if not traits.get(tref).decl.is_valid():
                    my_complete = False
                pid = param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(tv, tref)
                )
            elif (
                (
                    cache.attrs[tt_idx].dialect_code == DIALECT_KGEN
                    and cache.attrs[tt_idx].tag == 14
                )
                or (
                    cache.attrs[tt_idx].dialect_code == DIALECT_BUILTIN
                    and cache.attrs[tt_idx].tag == 6
                )
                or cache.attrs[tt_idx].type_idx >= 0
            ):
                var trait_tid = _lower_type_to_type_id_impl(
                    cache,
                    bc,
                    Int(cache.attrs[tt_idx].type_idx),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
                var leaves = _extract_maximal_trait_refs_from_type(
                    types, traits, trait_tid
                )
                if len(leaves) == 0:
                    my_complete = False
                    var bad_tr = traits.intern_simple(DeclId.INVALID)
                    pid = param_exprs.intern(
                        ParamExprNode.type_conforms_to_trait(tv, bad_tr)
                    )
                elif len(leaves) == 1:
                    var tref = leaves[0]
                    if not traits.get(tref).decl.is_valid():
                        my_complete = False
                    pid = param_exprs.intern(
                        ParamExprNode.type_conforms_to_trait(tv, tref)
                    )
                else:
                    var i1_tid = types.intern(TypeKind.mlir_int_type(1, False))
                    if not traits.get(leaves[0]).decl.is_valid():
                        my_complete = False
                    var acc = param_exprs.intern(
                        ParamExprNode.type_conforms_to_trait(tv, leaves[0])
                    )
                    for li in range(1, len(leaves)):
                        if not traits.get(leaves[li]).decl.is_valid():
                            my_complete = False
                        var rhs = param_exprs.intern(
                            ParamExprNode.type_conforms_to_trait(tv, leaves[li])
                        )
                        var pair_args = List[ParamExprId](capacity=2)
                        pair_args.append(acc)
                        pair_args.append(rhs)
                        acc = param_exprs.intern(
                            ParamExprNode.param_op(
                                ParamOpCode.logical_and,
                                param_exprs.push_args(ImmSpan(pair_args)),
                                i1_tid,
                            )
                        )
                    pid = acc
            else:
                my_complete = False
                var bad_tr = traits.intern_simple(DeclId.INVALID)
                pid = param_exprs.intern(
                    ParamExprNode.type_conforms_to_trait(tv, bad_tr)
                )
        else:
            my_complete = False
            var bad_tr = traits.intern_simple(DeclId.INVALID)
            pid = param_exprs.intern(
                ParamExprNode.type_conforms_to_trait(tv, bad_tr)
            )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_reflect[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if (
        (tag >= 47 and tag <= 51)
        or (tag >= 53 and tag <= 62)
        or (tag >= 79 and tag <= 81)
    ):
        var tgt_idx = Int(cache.attrs[attr_idx].attr_idx0)
        if tag == 47:
            tgt_idx = Int(cache.attrs[attr_idx].attr_idx1)
        var tgt_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            tgt_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        ) if cache.attrs[attr_idx].type_idx >= 0 else (
            types.string_type() if tag
            == 62 else (
                types.intern(TypeKind.mlir_index_type()) if (
                    tag == 58 or tag == 59 or tag == 79
                ) else types.none_type()
            )
        )
        var aux_idx = UInt32(0)
        var aux_expr = ParamExprId.INVALID
        var kind = ReflectOpKind.type_name
        if tag == 47:
            kind = ReflectOpKind.linkage_name
        elif tag == 48:
            kind = ReflectOpKind.source_name
        elif tag == 49:
            kind = ReflectOpKind.fn_param_count
        elif tag == 50:
            kind = ReflectOpKind.fn_param_names
        elif tag == 51:
            kind = ReflectOpKind.fn_is_raising
        elif tag == 53:
            kind = ReflectOpKind.type_name
            if cache.attrs[attr_idx].attr_idx1 >= 0:
                var qb_pid = _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.attrs[attr_idx].attr_idx1),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
                if case .value(qpv) = param_exprs.get(qb_pid):
                    if case .bool_val(qb) = qpv:
                        aux_idx = UInt32(1 if qb else 0)
        elif tag == 54:
            kind = ReflectOpKind.struct_field_types
        elif tag == 55:
            kind = ReflectOpKind.struct_field_names
        elif tag == 56 or tag == 57 or tag == 59:
            if tag == 56:
                kind = ReflectOpKind.struct_field_index_by_name
            elif tag == 57:
                kind = ReflectOpKind.struct_field_type_by_name
            else:
                kind = ReflectOpKind.struct_field_offset_by_name
            var fn_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                Int(cache.attrs[attr_idx].attr_idx1),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var got_fn_lit = False
            if case .value(fpv) = param_exprs.get(fn_pid):
                if case .string_val(fs) = fpv:
                    aux_idx = fs
                    got_fn_lit = True
            if not got_fn_lit and fn_pid.is_valid():
                aux_expr = fn_pid
        elif tag == 58:
            kind = ReflectOpKind.struct_field_offset_by_index
            var fi_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                Int(cache.attrs[attr_idx].attr_idx1),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var got_fi_lit = False
            if case .value(fipv) = param_exprs.get(fi_pid):
                if case .int_val(fiv, _) = fipv:
                    aux_idx = UInt32(fiv)
                    got_fi_lit = True
            if not got_fi_lit and fi_pid.is_valid():
                aux_expr = fi_pid
        elif tag == 60:
            kind = ReflectOpKind.is_struct_type
        elif tag == 61:
            kind = ReflectOpKind.fn_is_c_abi
        elif tag == 62:
            kind = ReflectOpKind.base_type_name
        elif tag == 79:
            kind = ReflectOpKind.num_annotations
            aux_idx = UInt32(0xFFFF_FFFF)
            if cache.attrs[attr_idx].attr_idx1 >= 0:
                var fi_pid = _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.attrs[attr_idx].attr_idx1),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
                if case .value(fipv) = param_exprs.get(fi_pid):
                    if case .int_val(fiv, _) = fipv:
                        aux_idx = UInt32(fiv)
        elif tag == 80 or tag == 81:
            kind = (
                ReflectOpKind.annotation_value if tag
                == 80 else ReflectOpKind.annotation_type
            )
            var ai_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                Int(cache.attrs[attr_idx].attr_idx1),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var aiv_u32 = UInt32(0)
            if case .value(aipv) = param_exprs.get(ai_pid):
                if case .int_val(aiv, _) = aipv:
                    aiv_u32 = UInt32(aiv) & 0xFFFF
            aux_idx = aiv_u32
            if cache.attrs[attr_idx].attr_idx2 >= 0:
                var fi_pid = _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.attrs[attr_idx].attr_idx2),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
                if case .value(fipv) = param_exprs.get(fi_pid):
                    if case .int_val(fiv, _) = fipv:
                        aux_idx = (
                            UInt32(0x4000_0000)
                            | ((UInt32(fiv) & 0x3FFF) << 16)
                            | aiv_u32
                        )
        pid = param_exprs.intern(
            ParamExprNode.reflect_query(
                kind, tgt_pid, aux_idx, aux_expr, res_tid
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_52_69[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 52:
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var cspan = cache.attrs[attr_idx].child_attrs
        var cpids = List[ParamExprId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            cpids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.attr_to_str,
                param_exprs.push_args(ImmSpan(cpids)),
                res_tid,
            )
        )
    elif tag == 66 or tag == 67:
        var arg_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(arg_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.rebind,
                param_exprs.push_args(ImmSpan(single_arg)),
                res_tid,
            )
        )
    elif tag == 68:
        var simd_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var kw_span = cache.attrs[attr_idx].extra_u32
        var val_span = cache.attrs[attr_idx].word_span
        var n_lanes = Int(val_span.count)
        var lanes = List[ParamExprId](capacity=n_lanes)
        var has_float_lane = False
        for li in range(n_lanes):
            var dkind = UInt32(0)
            var width = UInt32(64)
            if li * 2 + 1 < Int(kw_span.count):
                dkind = cache.u32_pool[Int(kw_span.start) + li * 2]
                width = cache.u32_pool[Int(kw_span.start) + li * 2 + 1]
            var raw_val = cache.u64_pool[Int(val_span.start) + li]
            var lane_tid = simd_tid if n_lanes == 1 else types.none_type()
            if dkind == 1:
                lanes.append(param_exprs.make_bool(raw_val != 0))
            elif (dkind & 0x40) != 0 or (dkind >= 6 and dkind <= 9):
                has_float_lane = True
                lanes.append(
                    param_exprs.make_float(
                        _widen_simd_float_lane_to_f64_bits(
                            raw_val, dkind, width
                        ),
                        lane_tid,
                    )
                )
            else:
                var v = raw_val
                var is_signed = (dkind == 3) or (
                    (dkind & 0x80) != 0 and (dkind & 1) != 0
                )
                if is_signed and width > 0 and width < 64:
                    var sign_bit = UInt64(1) << UInt64(width - 1)
                    if (v & sign_bit) != 0:
                        v |= ~((UInt64(1) << UInt64(width)) - 1)
                lanes.append(param_exprs.make_int(Int64(v), lane_tid))
        if has_float_lane:
            param_exprs.mark_may_be_float_type(simd_tid)
        if n_lanes == 1:
            pid = lanes[0]
        else:
            pid = param_exprs.intern(
                ParamExprNode.value(
                    PValue.simd_val(
                        param_exprs.push_args(ImmSpan(lanes)), simd_tid
                    )
                )
            )
    elif tag == 69:
        var simd_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var arg_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        if param_exprs._may_be_float(arg_pid):
            param_exprs.mark_may_be_float_type(simd_tid)
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(arg_pid)
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.simd_val(
                    param_exprs.push_args(ImmSpan(single_arg)), simd_tid
                )
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_70_end[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 70:
        var nsym = cache.get_string_attr_sym(
            bc, Int(cache.attrs[attr_idx].attr_idx0), interner
        )
        pid = param_exprs.intern(ParamExprNode.value(PValue.string_val(nsym)))
    elif tag == 71 or tag == 77 or tag == 83:
        var cspan = cache.attrs[attr_idx].child_attrs
        var cpids = List[ParamExprId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            cpids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(),
                    param_exprs.push_args(ImmSpan(cpids)),
                )
            )
        )
    elif tag == 73:
        var ospan = cache.attrs[attr_idx].child_attrs
        var opids = List[ParamExprId](capacity=Int(ospan.count))
        for i in range(Int(ospan.count)):
            opids.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(ospan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.param_identical(param_exprs.push_args(ImmSpan(opids)))
        )
    elif tag == 74:
        var tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(ParamExprNode.value(PValue.singleton_val(tid)))
    elif tag == 75:
        var eff_pid = param_exprs.make_int(
            cache.attrs[attr_idx].int_val0, types.none_type()
        )
        if cache.attrs[attr_idx].attr_idx0 >= 0:
            var orig_pid = _lower_attr_to_param_expr_impl(
                cache,
                bc,
                Int(cache.attrs[attr_idx].attr_idx0),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            var pair_args = List[ParamExprId](capacity=2)
            pair_args.append(eff_pid)
            pair_args.append(orig_pid)
            pid = param_exprs.intern(
                ParamExprNode.value(
                    PValue.param_list_val(
                        types.none_type(),
                        param_exprs.push_args(ImmSpan(pair_args)),
                    )
                )
            )
        else:
            pid = eff_pid
    elif tag == 76:
        var tref = _lower_trait_symbol_attr_impl(
            cache,
            bc,
            attr_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var tr_tid = types.intern(TypeKind.trait_type(tref))
        pid = param_exprs.make_type(tr_tid)
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#kgen.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_kgen_attr_lo[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if tag <= 7 or tag == 10 or tag == 33:
        return _lower_kgen_attr_0_7(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag <= 14:
        return _lower_kgen_attr_8_14(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_kgen_attr_15_22(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_kgen_attr_mid[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if tag == 24 or tag == 25 or tag == 26 or tag == 45 or tag == 82:
        return _lower_kgen_attr_24_26(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 44:
        return _lower_kgen_attr_44(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_kgen_attr_27_41(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_kgen_attr_hi[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if (
        (tag >= 47 and tag <= 51)
        or (tag >= 53 and tag <= 62)
        or (tag >= 79 and tag <= 81)
    ):
        return _lower_kgen_attr_reflect(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif tag == 52 or tag == 66 or tag == 67 or tag == 68 or tag == 69:
        return _lower_kgen_attr_52_69(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_kgen_attr_70_end(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_kgen_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if tag <= 22 or tag == 33:
        return _lower_kgen_attr_lo(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif (tag >= 24 and tag <= 46) or tag == 63 or tag == 72 or tag == 82:
        return _lower_kgen_attr_mid(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_kgen_attr_hi(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_pop_attr_lo[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 0 or tag == 1 or tag == 2 or (tag >= 5 and tag <= 9) or tag == 38:
        pid = param_exprs.make_int(
            cache.attrs[attr_idx].int_val0, types.none_type()
        )
    elif tag == 3:
        var val_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(val_pid)
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.enum_val(
                    res_tid, 0, param_exprs.push_args(ImmSpan(single_arg))
                )
            )
        )
    elif tag == 4:
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var cspan = cache.attrs[attr_idx].child_attrs
        var items = List[ParamExprId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            items.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    res_tid, param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 10:
        var tid = types.intern(TypeKind.pop_int_literal_type())
        pid = param_exprs.make_int(cache.attrs[attr_idx].int_val0, tid)
    elif tag == 11:
        var tid = types.intern(TypeKind.pop_float_literal_type())
        param_exprs.mark_float_literal_type(tid)
        var kind_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var kind_val = Int64(0)
        if kind_idx >= 0:
            cache.decode_attr(bc, kind_idx, interner)
            kind_val = cache.attrs[kind_idx].int_val0
        var bits = UInt64(0)
        if kind_val == 1:
            bits = UInt64(0x8000_0000_0000_0000)
        elif kind_val == 2:
            bits = UInt64(0x7FF0_0000_0000_0000)
        elif kind_val == 3:
            bits = UInt64(0xFFF0_0000_0000_0000)
        elif kind_val == 4:
            bits = CANONICAL_NAN_BITS
        elif cache.attrs[attr_idx].flags != 0:
            var nw = UInt32(cache.attrs[attr_idx].attr_idx1)
            var dw = UInt32(cache.attrs[attr_idx].attr_idx2)
            bits = _pop_rational_to_f64_bits(
                cache.u64_pool,
                cache.attrs[attr_idx].word_span,
                nw,
                cache.attrs[attr_idx].pair_span,
                dw,
            )
        pid = param_exprs.make_float(bits, tid)
    elif tag == 12 or tag == 13 or tag == 14:
        var lhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var rhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var opc = ParamOpCode.sub if tag == 12 else (
            ParamOpCode.shl if tag == 13 else ParamOpCode.shr
        )
        var args: List[ParamExprId] = [lhs_pid, rhs_pid]
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                opc, param_exprs.push_args(ImmSpan(args)), types.none_type()
            )
        )
    elif tag == 15 or tag == 27 or tag == 31:
        var arg_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(arg_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.rebind,
                param_exprs.push_args(ImmSpan(single_arg)),
                res_tid,
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#pop.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_pop_attr_mid[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 16 or tag == 17:
        var val_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = (
            types.intern(TypeKind.mlir_int_type(8, False)) if tag
            == 16 else types.dtype_type()
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(val_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.rebind,
                param_exprs.push_args(ImmSpan(single_arg)),
                res_tid,
            )
        )
    elif tag >= 18 and tag <= 23:
        var op_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var opc = ParamOpCode.neg if tag == 18 else ParamOpCode.apply
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(op_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                opc,
                param_exprs.push_args(ImmSpan(single_arg)),
                types.none_type(),
            )
        )
    elif tag == 24 or tag == 25:
        var vec_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var opc = ParamOpCode.bit_or if tag == 24 else ParamOpCode.bit_and
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(vec_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                opc, param_exprs.push_args(ImmSpan(single_arg)), res_tid
            )
        )
    elif tag == 26 or tag == 32 or tag == 33:
        var arg_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = types.none_type()
        if tag == 32:
            res_tid = types.intern(TypeKind.pop_float_literal_type())
            param_exprs.mark_float_literal_type(res_tid)
        elif tag == 33:
            res_tid = types.intern(TypeKind.pop_int_literal_type())
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(arg_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.rebind,
                param_exprs.push_args(ImmSpan(single_arg)),
                res_tid,
            )
        )
    elif tag == 28 or tag == 34:
        var lhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var rhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var op_idx = Int(cache.attrs[attr_idx].attr_idx2)
        var op_kind = Int64(0)
        if op_idx >= 0:
            cache.decode_attr(bc, op_idx, interner)
            op_kind = cache.attrs[op_idx].int_val0
        var opc = ParamOpCode.add
        if tag == 28:
            if op_kind == 1:
                opc = ParamOpCode.sub
            elif op_kind == 2:
                opc = ParamOpCode.mul
            elif op_kind == 3:
                opc = ParamOpCode.floordiv
            elif op_kind == 4:
                opc = ParamOpCode.mod
            elif op_kind == 5:
                opc = ParamOpCode.shl
            elif op_kind == 6:
                opc = ParamOpCode.shr
            elif op_kind == 7:
                opc = ParamOpCode.bit_and
            elif op_kind == 8:
                opc = ParamOpCode.bit_or
            elif op_kind == 9:
                opc = ParamOpCode.bit_xor
            elif op_kind != 0:
                opc = ParamOpCode.apply
        else:
            if op_kind == 1:
                opc = ParamOpCode.sub
            elif op_kind == 2:
                opc = ParamOpCode.mul
            elif op_kind == 3:
                opc = ParamOpCode.div
            elif op_kind == 4:
                opc = ParamOpCode.floordiv
            elif op_kind != 0:
                opc = ParamOpCode.apply
        var res_tid: TypeId
        if tag == 28:
            res_tid = types.intern(TypeKind.pop_int_literal_type())
        else:
            res_tid = types.intern(TypeKind.pop_float_literal_type())
            param_exprs.mark_float_literal_type(res_tid)
        var args: List[ParamExprId] = [lhs_pid, rhs_pid]
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                opc, param_exprs.push_args(ImmSpan(args)), res_tid
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#pop.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_pop_attr_hi[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 29 or tag == 35:
        var pred_idx = Int(cache.attrs[attr_idx].attr_idx0)
        var pred_kind = Int64(0)
        if pred_idx >= 0:
            cache.decode_attr(bc, pred_idx, interner)
            pred_kind = cache.attrs[pred_idx].int_val0
        var lhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var rhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx2),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var opc = ParamOpCode.eq
        if pred_kind == 1:
            opc = ParamOpCode.ne
        elif pred_kind == 2:
            opc = ParamOpCode.lt
        elif pred_kind == 3:
            opc = ParamOpCode.le
        elif pred_kind == 4:
            opc = ParamOpCode.gt
        elif pred_kind == 5:
            opc = ParamOpCode.ge
        var res_tid = types.intern(TypeKind.mlir_int_type(1, False))
        var args: List[ParamExprId] = [lhs_pid, rhs_pid]
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                opc, param_exprs.push_args(ImmSpan(args)), res_tid
            )
        )
    elif tag == 30:
        var kind_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var inp_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = types.intern(TypeKind.mlir_int_type(1, False))
        var args: List[ParamExprId] = [inp_pid, kind_pid]
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.float_literal_isa,
                param_exprs.push_args(ImmSpan(args)),
                res_tid,
            )
        )
    elif tag == 36:
        var str_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(str_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.apply,
                param_exprs.push_args(ImmSpan(single_arg)),
                types.intern(TypeKind.mlir_index_type()),
            )
        )
    elif tag == 37:
        var lhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var rhs_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var args: List[ParamExprId] = [lhs_pid, rhs_pid]
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.str_concat,
                param_exprs.push_args(ImmSpan(args)),
                types.string_type(),
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#pop.tag_{tag}")))
            )
        )

    return pid


@inline(.never)
def _lower_pop_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if tag <= 15 or tag == 27 or tag == 31 or tag == 38:
        return _lower_pop_attr_lo(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif (
        (tag >= 16 and tag <= 26)
        or tag == 28
        or tag == 32
        or tag == 33
        or tag == 34
    ):
        return _lower_pop_attr_mid(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_pop_attr_hi(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_interp_attr_lo[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 0:
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.mem_ref_val(
                    UInt32(cache.attrs[attr_idx].int_val0 & 0xFFFF_FFFF),
                    res_tid,
                )
            )
        )
    elif tag == 1:
        var items: List[ParamExprId] = [
            param_exprs.make_int(
                cache.attrs[attr_idx].int_val0, types.none_type()
            ),
            param_exprs.make_int(
                cache.attrs[attr_idx].int_val1, types.none_type()
            ),
            param_exprs.make_bool(cache.attrs[attr_idx].flags != 0),
        ]
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 2:
        var handle_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var items: List[ParamExprId] = [
            handle_pid,
            param_exprs.make_int(
                cache.attrs[attr_idx].int_val0, types.none_type()
            ),
            param_exprs.make_int(
                cache.attrs[attr_idx].int_val1, types.none_type()
            ),
        ]
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 3 or tag == 8:
        var cspan = cache.attrs[attr_idx].child_attrs
        var items = List[ParamExprId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            items.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 4:
        _ = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.mem_ref_val(
                    UInt32(cache.attrs[attr_idx].int_val0 & 0xFFFF_FFFF),
                    res_tid,
                )
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#interp.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_interp_attr_hi[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 5:
        var val_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var ptr_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(val_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.rebind,
                param_exprs.push_args(ImmSpan(single_arg)),
                ptr_tid,
            )
        )
    elif tag == 6:
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.mem_ref_val(UInt32(0xFFFF_FFFF), res_tid)
            )
        )
    elif tag == 7:
        var mem_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var syms_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx1),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var self_pid = param_exprs.make_int(
            cache.attrs[attr_idx].int_val0, types.none_type()
        )
        var items: List[ParamExprId] = [mem_pid, syms_pid, self_pid]
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 9:
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.mem_ref_val(
                    UInt32(cache.attrs[attr_idx].int_val1 & 0xFFFF_FFFF),
                    res_tid,
                )
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#interp.tag_{tag}")))
            )
        )

    return pid


@inline(.never)
def _lower_interp_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if tag <= 4 or tag == 8:
        return _lower_interp_attr_lo(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_interp_attr_hi(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_m_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    var pid: ParamExprId
    if tag == 0 or tag == 5 or tag == 7:
        var cspan = cache.attrs[attr_idx].child_attrs
        var items = List[ParamExprId](capacity=Int(cspan.count))
        for i in range(Int(cspan.count)):
            items.append(
                _lower_attr_to_param_expr_impl(
                    cache,
                    bc,
                    Int(cache.u32_pool[Int(cspan.start) + i]),
                    interner,
                    types,
                    param_exprs,
                    origins,
                    traits,
                    constraints,
                    resolver,
                    my_complete,
                    my_scope_dep,
                )
            )
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 1:
        var tspan = cache.attrs[attr_idx].child_types
        var items = List[ParamExprId](capacity=Int(tspan.count))
        for i in range(Int(tspan.count)):
            var elem_tid = _lower_type_to_type_id_impl(
                cache,
                bc,
                Int(cache.u32_pool[Int(tspan.start) + i]),
                interner,
                types,
                param_exprs,
                origins,
                traits,
                constraints,
                resolver,
                my_complete,
                my_scope_dep,
            )
            items.append(param_exprs.make_type(elem_tid))
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 2:
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        pid = param_exprs.make_int(cache.attrs[attr_idx].int_val0, res_tid)
    elif tag == 3:
        var val_pid = _lower_attr_to_param_expr_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].attr_idx0),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var res_tid = _lower_type_to_type_id_impl(
            cache,
            bc,
            Int(cache.attrs[attr_idx].type_idx),
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
        var single_arg = List[ParamExprId](capacity=1)
        single_arg.append(val_pid)
        pid = param_exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.rebind,
                param_exprs.push_args(ImmSpan(single_arg)),
                res_tid,
            )
        )
    elif tag == 4:
        var items: List[ParamExprId] = [
            param_exprs.make_int(
                cache.attrs[attr_idx].int_val0, types.none_type()
            ),
            param_exprs.make_int(
                cache.attrs[attr_idx].int_val1, types.none_type()
            ),
        ]
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.param_list_val(
                    types.none_type(), param_exprs.push_args(ImmSpan(items))
                )
            )
        )
    elif tag == 6:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.target_val(cache.attrs[attr_idx].str_sym)
            )
        )
    else:
        pid = param_exprs.intern(
            ParamExprNode.value(
                PValue.string_val(interner.intern(String(t"#M.tag_{tag}")))
            )
        )
    return pid


@inline(.never)
def _lower_asm_builtin_lit_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    d_code: UInt8,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if d_code == DIALECT_ASM:
        return _lower_asm_attr(cache, attr_idx, interner, param_exprs)
    elif d_code == DIALECT_BUILTIN:
        return _lower_builtin_attr(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_lit_attr(
        cache,
        bc,
        attr_idx,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


@inline(.never)
def _lower_pop_interp_m_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    d_code: UInt8,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if d_code == DIALECT_POP:
        return _lower_pop_attr(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif d_code == DIALECT_INTERP:
        return _lower_interp_attr(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    elif d_code == DIALECT_M:
        return _lower_m_attr(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return param_exprs.intern(
        ParamExprNode.value(
            PValue.string_val(
                interner.intern(String(t"#dialect_{d_code}_tag_{tag}"))
            )
        )
    )


@inline(.never)
def _lower_non_kgen_attr[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    d_code: UInt8,
    tag: UInt16,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut my_complete: Bool,
    mut my_scope_dep: Bool,
) raises -> ParamExprId:
    if (
        d_code == DIALECT_ASM
        or d_code == DIALECT_BUILTIN
        or d_code == DIALECT_LIT
    ):
        return _lower_asm_builtin_lit_attr(
            cache,
            bc,
            attr_idx,
            d_code,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    return _lower_pop_interp_m_attr(
        cache,
        bc,
        attr_idx,
        d_code,
        tag,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
        my_complete,
        my_scope_dep,
    )


def _lower_attr_to_param_expr_impl[
    R: MojocSymbolResolver
](
    mut cache: DialectDecoderCache,
    bc: MLIRBytecodeFile,
    attr_idx: Int,
    mut interner: StringInterner,
    mut types: TypeArena,
    mut param_exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut resolver: R,
    mut complete: Bool,
    mut scope_dependent: Bool,
) raises -> ParamExprId:
    if attr_idx < 0:
        return param_exprs.intern(ParamExprNode.value(PValue.none_val()))
    if case .some(cached) = cache.lowered_exprs.find(attr_idx):
        return cached
    var my_complete = True
    var my_scope_dep = False
    cache.decode_attr(bc, attr_idx, interner)
    var d_code = cache.attrs[attr_idx].dialect_code
    var tag = cache.attrs[attr_idx].tag
    var pid: ParamExprId
    if d_code == DIALECT_KGEN:
        pid = _lower_kgen_attr(
            cache,
            bc,
            attr_idx,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    else:
        pid = _lower_non_kgen_attr(
            cache,
            bc,
            attr_idx,
            d_code,
            tag,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
            my_complete,
            my_scope_dep,
        )
    if my_complete and not my_scope_dep:
        cache.lowered_exprs[attr_idx] = pid
    if not my_complete:
        complete = False
    if my_scope_dep:
        scope_dependent = True
    return pid


def _fp_to_f64_bits(
    sign: UInt64,
    exp: UInt64,
    mant: UInt64,
    mant_bits: Int,
    bias: Int,
) -> UInt64:
    if exp == 0 and mant == 0:
        return sign << 63
    if exp == 0:
        var m = mant
        var e_val = 1 - bias
        var implicit = UInt64(1) << UInt64(mant_bits)
        while (m & implicit) == 0:
            m <<= 1
            e_val -= 1
        var norm_mant = m & (implicit - 1)
        return (
            (sign << 63)
            | (UInt64(e_val + 1023) << 52)
            | (norm_mant << UInt64(52 - mant_bits))
        )
    var e_val = Int(exp) - bias
    return (
        (sign << 63)
        | (UInt64(e_val + 1023) << 52)
        | (mant << UInt64(52 - mant_bits))
    )


def _widen_simd_float_lane_to_f64_bits(
    raw_val: UInt64, dkind: UInt32, width: UInt32
) -> UInt64:
    if width == 64:
        return raw_val
    if width == 32:
        var f32 = bitcast[DType.float32](UInt32(raw_val & 0xFFFF_FFFF))
        return bitcast[DType.uint64](Float64(f32))
    if width == 16:
        var u16 = UInt16(raw_val & 0xFFFF)
        if dkind == 80:
            var f32 = bitcast[DType.float32](UInt32(u16) << 16)
            return bitcast[DType.uint64](Float64(f32))
        var f16 = bitcast[DType.float16](u16)
        return bitcast[DType.uint64](Float64(f16))
    if width == 8:
        var u = UInt8(raw_val & 0xFF)
        if dkind == 73:  # float8_e8m0fnu
            if u == 0xFF:
                return CANONICAL_NAN_BITS
            return UInt64(Int(u) + (1023 - 127)) << 52
        var sign = UInt64((u >> 7) & 1)
        if dkind == 74:  # float8_e3m4
            if (u & 0x7F) == 0x7F:
                return CANONICAL_NAN_BITS
            return _fp_to_f64_bits(
                sign, UInt64((u >> 4) & 7), UInt64(u & 0xF), 4, 3
            )
        if dkind == 75:  # float8_e4m3fn
            if (u & 0x7F) == 0x7F:
                return CANONICAL_NAN_BITS
            return _fp_to_f64_bits(
                sign, UInt64((u >> 3) & 0xF), UInt64(u & 7), 3, 7
            )
        if dkind == 76:  # float8_e4m3fnuz
            if u == 0x80:
                return CANONICAL_NAN_BITS
            return _fp_to_f64_bits(
                sign, UInt64((u >> 3) & 0xF), UInt64(u & 7), 3, 8
            )
        if dkind == 77:  # float8_e5m2
            if (u & 0x7F) > 0x7C:
                return CANONICAL_NAN_BITS
            if (u & 0x7F) == 0x7C:
                return (sign << 63) | UInt64(0x7FF0_0000_0000_0000)
            return _fp_to_f64_bits(
                sign, UInt64((u >> 2) & 0x1F), UInt64(u & 3), 2, 15
            )
        if dkind == 78:  # float8_e5m2fnuz
            if u == 0x80:
                return CANONICAL_NAN_BITS
            return _fp_to_f64_bits(
                sign, UInt64((u >> 2) & 0x1F), UInt64(u & 3), 2, 16
            )
    return raw_val


def _apint_top_u64_and_shift(words: List[UInt64]) -> Tuple[UInt64, Int]:
    var hi = len(words) - 1
    while hi >= 0 and words[hi] == 0:
        hi -= 1
    if hi < 0:
        return (0, 0)
    if hi == 0:
        return (words[0], 0)
    var w = words[hi]
    var b = 63
    while b > 0 and ((w >> UInt64(b)) & 1) == 0:
        b -= 1
    var lshift = 63 - b
    var top: UInt64
    if lshift == 0:
        top = w
    else:
        top = (w << UInt64(lshift)) | (words[hi - 1] >> UInt64(64 - lshift))
    var shift = hi * 64 - lshift
    return (top, shift)


def _pop_rational_to_f64_bits(
    u64_pool: List[UInt64],
    num_span: SliceSpan,
    nw: UInt32,
    den_span: SliceSpan,
    dw: UInt32,
) -> UInt64:
    var n_cnt = Int(num_span.count)
    var d_cnt = Int(den_span.count)
    if n_cnt <= 1 and d_cnt == 1:
        var num_u = u64_pool[Int(num_span.start)] if n_cnt == 1 else UInt64(0)
        if nw > 0 and nw < 64:
            var sign_bit = UInt64(1) << UInt64(nw - 1)
            if (num_u & sign_bit) != 0:
                num_u |= ~((UInt64(1) << UInt64(nw)) - 1)
        var den_u = u64_pool[Int(den_span.start)]
        if den_u == 0:
            var s_num = Int64(num_u)
            if s_num == 0:
                return CANONICAL_NAN_BITS
            if s_num > 0:
                return UInt64(0x7FF0_0000_0000_0000)
            return UInt64(0xFFF0_0000_0000_0000)
        var f = Float64(Int64(num_u)) / Float64(den_u)
        return bitcast[DType.uint64](f)

    var num_words = List[UInt64](capacity=n_cnt)
    for i in range(n_cnt):
        num_words.append(u64_pool[Int(num_span.start) + i])
    var den_words = List[UInt64](capacity=d_cnt)
    for i in range(d_cnt):
        den_words.append(u64_pool[Int(den_span.start) + i])

    var is_neg = False
    if nw > 0 and n_cnt > 0:
        var top_idx = (Int(nw) - 1) // 64
        var top_bit = (Int(nw) - 1) % 64
        if (
            top_idx < n_cnt
            and ((num_words[top_idx] >> UInt64(top_bit)) & 1) != 0
        ):
            is_neg = True
            var rem_bits = Int(nw) % 64
            var top_mask = UInt64(0xFFFF_FFFF_FFFF_FFFF) if rem_bits == 0 else (
                (UInt64(1) << UInt64(rem_bits)) - 1
            )
            var carry = UInt64(1)
            for i in range(n_cnt):
                var w = ~num_words[i]
                if i == top_idx:
                    w &= top_mask
                elif i > top_idx:
                    w = 0
                var sum = w + carry
                carry = UInt64(1) if sum < w else UInt64(0)
                num_words[i] = sum

    var nt = _apint_top_u64_and_shift(num_words)
    var dt = _apint_top_u64_and_shift(den_words)
    if dt[0] == 0:
        if nt[0] == 0:
            return CANONICAL_NAN_BITS
        return UInt64(0xFFF0_0000_0000_0000) if is_neg else UInt64(
            0x7FF0_0000_0000_0000
        )
    if nt[0] == 0:
        return UInt64(0x8000_0000_0000_0000) if is_neg else UInt64(0)

    var ratio = Float64(nt[0]) / Float64(dt[0])
    var exp2 = nt[1] - dt[1]
    if exp2 > 1100:
        return UInt64(0xFFF0_0000_0000_0000) if is_neg else UInt64(
            0x7FF0_0000_0000_0000
        )
    if exp2 < -1150:
        return UInt64(0x8000_0000_0000_0000) if is_neg else UInt64(0)
    var scale_pos_256 = bitcast[DType.float64](UInt64(1023 + 256) << 52)
    var scale_neg_256 = bitcast[DType.float64](UInt64(1023 - 256) << 52)
    while exp2 >= 256:
        ratio *= scale_pos_256
        exp2 -= 256
    while exp2 <= -256:
        ratio *= scale_neg_256
        exp2 += 256
    if exp2 != 0:
        ratio *= bitcast[DType.float64](UInt64(1023 + exp2) << 52)
    if is_neg:
        ratio = -ratio
    return bitcast[DType.uint64](ratio)
