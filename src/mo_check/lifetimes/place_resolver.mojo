"""Phase 5 Layer 2.5: Shared place, callee metadata, and call-site origin
resolution utilities shared by `access_contract.mojo`, `exclusivity.mojo`,
`interior.mojo`, and `access_check.mojo`.
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    OriginSetElem,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    LoweredArgConvention,
)
from mo_check.loader.bridge_origins import extract_origin_from_pvalue
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    Phase3Summary,
    ResolvedCallInfo,
    p3_expr_key,
)
from mo_check.sema.solver_ctx import ValueCategory
from mo_check.syntax.ast import AstUnaryOp
from .cfg import (
    SemanticCFG,
    resolve_expr_closure_capture_origins,
    resolve_expr_wrapper_closure_capture_origins,
)
from .origin_utils import (
    canonical_origin_key,
    collect_embedded_origins,
    is_statically_immut_view_type,
    lower_arg_convention,
)


@fieldwise_init
struct ResolvedPlace(Copyable, Movable):
    """Unified resolved place information for an AST expression inside a CFG."""

    var origin: OriginId
    var type_id: TypeId
    var decl_id: DeclId
    var root_sym: UInt32
    var is_explicit_transfer: Bool
    var is_rvalue_temp: Bool

    @staticmethod
    def empty() -> Self:
        return Self(
            OriginId.INVALID,
            TypeId.INVALID,
            DeclId.INVALID,
            0,
            False,
            True,
        )


@fieldwise_init
struct ResolvedCalleeMeta(Copyable, Movable):
    """Unified callee signature and access metadata extracted from a call site.
    """

    var param_specs: List[FnParamSpec]
    var arg_specs: List[FnParamSpec]
    var nested_origin_access: UInt8
    var capture_origins: SliceSpan
    var access_sets: SliceSpan
    var callee_decl: DeclId
    var callee_fn_type: TypeId

    def is_nested_ro(self) -> Bool:
        return self.nested_origin_access != FnMetadata.NESTED_UNRESTRICTED

    def is_nested_read_none(self) -> Bool:
        return self.nested_origin_access == FnMetadata.NESTED_READ_NONE


def is_untracked_or_invalid_origin(origins: OriginArena, oid: OriginId) -> Bool:
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return True
    var st = origins.strip_mut_cast(oid)
    if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
        return True
    if case .untracked_origin(_) = origins.get(st):
        return True
    return False


def decl_is_enclosing_or_eq(
    cur_decl: DeclId, candidate: DeclId, dm: DeclMaterializer
) -> Bool:
    """True if `candidate` equals `cur_decl` or lexically encloses `cur_decl`.
    """
    if not dm.arenas.decls.is_valid_id(candidate):
        return False
    var walk = cur_decl
    for _ in range(32):
        if not dm.arenas.decls.is_valid_id(walk):
            break
        if walk == candidate:
            return True
        walk = dm.arenas.decls.get_entry(walk).parent_decl
    return False


def anchor_foreign_struct_origin(
    oid: OriginId,
    base_oid: OriginId,
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    depth: Int = 0,
) -> OriginId:
    """Anchors an unsubstituted foreign struct `param_decl_ref` (leaked from a
    wildcard `_` parameter like `StaticMatrixView[M, K, _]`) to the argument's
    own base place origin (`base_oid.<param>`), keeping distinct parameters
    (`a.ptr` vs `c.ptr`) disjoint while still catching self-aliasing (`c.ptr`
    vs `c.ptr` or `c` vs `c.ptr`) and shared in-scope origin params (`[o: MutOrigin]`).
    """
    if depth > 16 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return oid
    var onode = origins.get(oid)
    match onode:
        case .param_decl_ref(pd, m):
            if dm.arenas.decls.is_valid_id(pd):
                var pe = dm.arenas.decls.get_entry(pd).copy()
                if (
                    pe.kind == DeclKind.param_decl
                    and dm.arenas.decls.is_valid_id(pe.parent_decl)
                ):
                    var pk = dm.arenas.decls.get_entry(pe.parent_decl).kind
                    var is_type_parent = (
                        pk == DeclKind.struct_decl
                        or pk == DeclKind.enum_decl
                        or pk == DeclKind.union_decl
                        or pk == DeclKind.trait_decl
                        or pk == DeclKind.extension_decl
                    )
                    if is_type_parent and not decl_is_enclosing_or_eq(
                        cfg.fn_decl, pe.parent_decl, dm
                    ):
                        if (
                            base_oid.is_valid()
                            and not is_untracked_or_invalid_origin(
                                origins, base_oid
                            )
                        ):
                            var psym = (
                                pe.name_sym if pe.name_sym
                                != 0 else dm.arenas.interner.lookup(
                                    "__wildcard_origin"
                                ).or_else(UInt32(0))
                            )
                            try:
                                var foid = origins.intern_field(
                                    base_oid, psym, pd
                                )
                                return origins.intern_mut_cast(foid, m)
                            except:
                                return origins.intern_mut_cast(base_oid, m)
                        return origins.intern_untracked_origin(m)
            return oid
        case .origin_mut_cast(m, inner):
            var ni = anchor_foreign_struct_origin(
                inner, base_oid, cfg, dm, origins, depth + 1
            )
            if ni == inner:
                return oid
            return origins.intern_mut_cast(ni, m)
        case .origin_field(b, fsym, fdecl, m):
            var nb = anchor_foreign_struct_origin(
                b, base_oid, cfg, dm, origins, depth + 1
            )
            if nb == b:
                return oid
            try:
                var nf = origins.intern_field(nb, fsym, fdecl)
                return origins.intern_mut_cast(nf, m)
            except:
                return origins.intern_mut_cast(nb, m)
        case .origin_element(b, idx_pe, m):
            var nb = anchor_foreign_struct_origin(
                b, base_oid, cfg, dm, origins, depth + 1
            )
            if nb == b:
                return oid
            try:
                var ne = origins.intern_element(nb, idx_pe)
                return origins.intern_mut_cast(ne, m)
            except:
                return origins.intern_mut_cast(nb, m)
        case .interior_origin(b, tag, m):
            var nb = anchor_foreign_struct_origin(
                b, base_oid, cfg, dm, origins, depth + 1
            )
            if nb == b:
                return oid
            try:
                var ni = origins.intern_interior(nb, tag)
                return origins.intern_mut_cast(ni, m)
            except:
                return origins.intern_mut_cast(nb, m)
        case .origin_subtree(b, m):
            var nb = anchor_foreign_struct_origin(
                b, base_oid, cfg, dm, origins, depth + 1
            )
            if nb == b:
                return oid
            var ns = origins.intern_subtree(nb)
            return origins.intern_mut_cast(ns, m)
        case .origin_union(span, m):
            var ops = origins.snapshot_union_ids(span)
            var changed = False
            for i in range(len(ops)):
                var no = anchor_foreign_struct_origin(
                    ops[i], base_oid, cfg, dm, origins, depth + 1
                )
                if no != ops[i]:
                    ops[i] = no
                    changed = True
            if not changed:
                return oid
            return origins.intern_union_typed(ops, m)
        case _:
            return oid


def resolve_place(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    depth: Int = 0,
) -> ResolvedPlace:
    """Resolves `ResolvedPlace` for an expression inside `cfg`, preserving
    `OriginField`, `OriginElement`, `InteriorOrigin`, `OriginSubtree`, and
    `param_decl_ref` origins recorded in Phase 3 (`R1`).
    """
    if (
        depth > 16
        or not expr_id.is_valid()
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return ResolvedPlace.empty()
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return ResolvedPlace.empty()

    var is_transfer = False
    var inner_u = u
    if case .unary_op(uop, operand) = dm.files.asts[ast_i].get_expr(u).kind:
        if uop == AstUnaryOp.transfer_caret:
            is_transfer = True
            inner_u = dm.files.asts[ast_i].unwrap_parens(operand)
            if not inner_u.is_valid():
                return ResolvedPlace(
                    OriginId.INVALID,
                    TypeId.INVALID,
                    DeclId.INVALID,
                    0,
                    True,
                    False,
                )

    var key = p3_expr_key(cfg.file_id, inner_u)
    var found_oid = OriginId.INVALID
    var found_tid = TypeId.INVALID
    var found_decl = phase3.typed_info.expr_ref_decls.find(key).or_else(
        DeclId.INVALID
    )
    var root_sym = UInt32(0)
    var is_rval = False
    if case .decl_ref(dsym, _) = dm.files.asts[ast_i].get_expr(inner_u).kind:
        root_sym = dsym
    if case .some(cv) = phase3.typed_info.expr_cvalues.find(key):
        found_oid = cv.origin
        found_tid = cv.type_id
        is_rval = (
            cv.category == ValueCategory.rvalue
            or cv.category == ValueCategory.pvalue
        )
    if is_transfer and not found_tid.is_valid():
        if case .some(ucv) = phase3.typed_info.expr_cvalues.find(
            p3_expr_key(cfg.file_id, u)
        ):
            found_tid = ucv.type_id
            if not found_oid.is_valid():
                found_oid = ucv.origin

    if found_oid.is_valid() and not is_untracked_or_invalid_origin(
        origins, found_oid
    ):
        return ResolvedPlace(
            found_oid,
            found_tid,
            found_decl,
            root_sym,
            is_transfer,
            is_rval and not is_transfer,
        )

    match dm.files.asts[ast_i].get_expr(inner_u).kind:
        case .decl_ref(sym, _):
            if found_decl.is_valid():
                for vi in range(len(cfg.values)):
                    if (
                        cfg.values[vi].decl_id == found_decl
                        and cfg.values[vi].origin_id.is_valid()
                    ):
                        return ResolvedPlace(
                            cfg.values[vi].origin_id,
                            found_tid if found_tid.is_valid() else cfg.values[
                                vi
                            ].type_id,
                            found_decl,
                            sym,
                            is_transfer,
                            False,
                        )
            if sym != 0:
                for vi in range(len(cfg.values) - 1, -1, -1):
                    if (
                        cfg.values[vi].name_sym == sym
                        and cfg.values[vi].origin_id.is_valid()
                    ):
                        return ResolvedPlace(
                            cfg.values[vi].origin_id,
                            found_tid if found_tid.is_valid() else cfg.values[
                                vi
                            ].type_id,
                            cfg.values[vi].decl_id,
                            sym,
                            is_transfer,
                            False,
                        )
            if found_decl.is_valid() and dm.arenas.decls.is_valid_id(
                found_decl
            ):
                if (
                    dm.arenas.decls.get_entry(found_decl).kind
                    == DeclKind.var_decl
                ):
                    return ResolvedPlace(
                        origins.intern_param_decl_ref(
                            found_decl, OriginMutability.mut()
                        ),
                        found_tid,
                        found_decl,
                        sym,
                        is_transfer,
                        False,
                    )
        case .attr_ref(base_e, msym, _):
            var b_e = base_e
            var m_sym = msym
            var b_res = resolve_place(cfg, b_e, dm, origins, phase3, depth + 1)
            if b_res.origin.is_valid() and not is_untracked_or_invalid_origin(
                origins, b_res.origin
            ):
                var bst = origins.strip_mut_cast(b_res.origin)
                if case .origin_subtree(_, _) = origins.get(bst):
                    return ResolvedPlace(
                        b_res.origin,
                        found_tid,
                        b_res.decl_id,
                        b_res.root_sym,
                        is_transfer,
                        False,
                    )
                try:
                    var foid = origins.intern_field(
                        b_res.origin, m_sym, found_decl
                    )
                    return ResolvedPlace(
                        foid,
                        found_tid,
                        b_res.decl_id,
                        b_res.root_sym,
                        is_transfer,
                        False,
                    )
                except:
                    return ResolvedPlace(
                        b_res.origin,
                        found_tid,
                        b_res.decl_id,
                        b_res.root_sym,
                        is_transfer,
                        False,
                    )
        case _:
            pass

    return ResolvedPlace(
        found_oid,
        found_tid,
        found_decl,
        root_sym,
        is_transfer,
        is_rval and not is_transfer,
    )


def _extract_fn_type_parts(
    fn_tid: TypeId,
    dm: DeclMaterializer,
    mut param_specs: List[FnParamSpec],
    mut arg_specs: List[FnParamSpec],
    mut nested_access: UInt8,
    mut caps: SliceSpan,
    mut access_sets: SliceSpan,
    fill_specs: Bool,
):
    if not fn_tid.is_valid() or Int(fn_tid.raw) >= Int(dm.arenas.types.count()):
        return
    var ft = dm.arenas.types.resolve_canonical(fn_tid)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return
    if case .generator_type(gp_sp, gb, _) = dm.arenas.types.get(ft).kind:
        if fill_specs and len(param_specs) == 0:
            var gpv = dm.arenas.types.fn_param_slice_view(gp_sp)
            for i in range(len(gpv)):
                param_specs.append(gpv[i])
        ft = dm.arenas.types.resolve_canonical(gb)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return
    if case .fn_type(p_sp, a_sp, _, midx) = dm.arenas.types.get(ft).kind:
        if fill_specs:
            if len(param_specs) == 0:
                var pv = dm.arenas.types.fn_param_slice_view(p_sp)
                for i in range(len(pv)):
                    param_specs.append(pv[i])
            if len(arg_specs) == 0:
                var sv = dm.arenas.types.fn_param_slice_view(a_sp)
                for i in range(len(sv)):
                    arg_specs.append(sv[i])
        if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
            var fm = dm.arenas.types.fn_metadata(midx)
            if fm.nested_origin_access > nested_access:
                nested_access = fm.nested_origin_access
            if caps.is_empty() and not fm.capture_origins.is_empty():
                caps = fm.capture_origins
            if access_sets.is_empty() and not fm.access_sets.is_empty():
                access_sets = fm.access_sets


def extract_callee_meta(
    ci: ResolvedCallInfo, dm: DeclMaterializer
) -> ResolvedCalleeMeta:
    """Extracts unified parameter specs, `nested_origin_access`, `capture_origins`,
    and `access_sets` from `ci`, `ci.callee_fn_type`, and `ci.callee_decl`.
    """
    var param_specs = List[FnParamSpec]()
    var arg_specs = List[FnParamSpec]()
    var nested_access = ci.nested_origin_access
    var caps = ci.capture_origins
    var access_sets = ci.access_sets

    var fn_tid = ci.callee_fn_type
    var decl_fn_tid = TypeId.INVALID
    if dm.arenas.decls.is_valid_id(
        ci.callee_decl
    ) and dm.arenas.decls.has_signature(ci.callee_decl):
        decl_fn_tid = dm.arenas.decls.get_signature(ci.callee_decl).type_id
        if not fn_tid.is_valid():
            fn_tid = decl_fn_tid

    if fn_tid.is_valid():
        _extract_fn_type_parts(
            fn_tid,
            dm,
            param_specs,
            arg_specs,
            nested_access,
            caps,
            access_sets,
            True,
        )
    if decl_fn_tid.is_valid() and decl_fn_tid != fn_tid:
        _extract_fn_type_parts(
            decl_fn_tid,
            dm,
            param_specs,
            arg_specs,
            nested_access,
            caps,
            access_sets,
            len(arg_specs) == 0,
        )

    # Stdlib origin-cast intrinsics without explicit refined access_sets never
    # mutate the pointee (preserve read-only nested semantics for interior/exclusivity).
    if (
        nested_access == FnMetadata.NESTED_UNRESTRICTED
        and access_sets.is_empty()
        and dm.arenas.decls.is_valid_id(ci.callee_decl)
    ):
        var cd_u = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, ci.callee_decl
        )
        if dm.arenas.decls.is_valid_id(cd_u) and dm.is_std_package_decl(cd_u):
            var cnm = dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(cd_u).name_sym
            )
            if (
                cnm == "unsafe_mut_cast"
                or cnm == "unsafe_origin_cast"
                or cnm == "as_immutable"
                or cnm == "as_imm"
            ):
                nested_access = FnMetadata.NESTED_READ_ONLY

    return ResolvedCalleeMeta(
        param_specs^,
        arg_specs^,
        nested_access,
        caps,
        access_sets,
        ci.callee_decl,
        fn_tid,
    )


def param_ref_is_mut_ref(
    ci: ResolvedCallInfo,
    param_idx: Int,
    param_tid: TypeId,
    dm: DeclMaterializer,
) -> Bool:
    """True strictly when a `ref_arg` parameter carries static `OriginMutability.mut()`
    (e.g. `ref[MutOrigin]` / `ref[s: MutOrigin]`).
    """
    if (
        lower_arg_convention(ArgConvention.ref_arg, param_tid, False, dm)
        == LoweredArgConvention.mut_ref
    ):
        return True
    if param_idx >= 0 and dm.arenas.decls.is_valid_id(ci.callee_decl):
        if case .some(aro) = dm.arg_ref_origins.find(
            (ci.callee_decl, UInt32(param_idx))
        ):
            if (
                aro.is_valid()
                and Int(aro.raw) < Int(dm.arenas.origins.count())
                and dm.arenas.origins.mutability_of(aro)
                == OriginMutability.mut()
            ):
                return True
    return False


def param_ref_is_known_imm(
    ci: ResolvedCallInfo,
    param_idx: Int,
    param_tid: TypeId,
    dm: DeclMaterializer,
) -> Bool:
    """True strictly when a `ref_arg` parameter is statically `OriginMutability.imm()`
    (`ref[ImmOrigin]` / `ref[o: ImmOrigin]`).
    """
    if param_tid.is_valid() and Int(param_tid.raw) < Int(
        dm.arenas.types.count()
    ):
        var ct = dm.arenas.types.resolve_canonical(param_tid)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(_, oid, _) = dm.arenas.types.get(ct).kind:
                if (
                    oid.is_valid()
                    and Int(oid.raw) < Int(dm.arenas.origins.count())
                    and not is_untracked_or_invalid_origin(
                        dm.arenas.origins, oid
                    )
                ):
                    return (
                        dm.arenas.origins.mutability_of(oid)
                        == OriginMutability.imm()
                    )
    if param_idx >= 0 and dm.arenas.decls.is_valid_id(ci.callee_decl):
        if case .some(aro) = dm.arg_ref_origins.find(
            (ci.callee_decl, UInt32(param_idx))
        ):
            if (
                aro.is_valid()
                and Int(aro.raw) < Int(dm.arenas.origins.count())
                and not is_untracked_or_invalid_origin(dm.arenas.origins, aro)
            ):
                return (
                    dm.arenas.origins.mutability_of(aro)
                    == OriginMutability.imm()
                )
    return False


def filter_embedded_origins_for_param(
    arg_tid: TypeId,
    param_tid: TypeId,
    base_oid: OriginId,
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut origins: OriginArena,
) -> List[OriginId]:
    """Extracts embedded origins from `arg_tid`, anchoring unsubstituted foreign
    struct wildcard origins to `base_oid`, applying `ImmOrigin` narrowing when
    either `arg_tid` or `param_tid` statically narrows mutable views (`ImmSpan`,
    `Span[mut=False, ...]`, `ImmPointer`, `Pointer[mut=False, ...]`), and
    skipping `untracked_origin`.
    """
    if not arg_tid.is_valid():
        return List[OriginId]()
    # Unwrap outer lvalue `ref_type(inner, ...)` — its origin is the argument's
    # own storage (`top_level_origin`), NOT an embedded origin inside the value!
    var val_tid = arg_tid
    for _ in range(8):
        var ct = dm.arenas.types.resolve_canonical(val_tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
            break
        if case .ref_type(inner, _, _) = dm.arenas.types.get(ct).kind:
            val_tid = inner
        else:
            break
    var raw_emb = collect_embedded_origins(val_tid, dm, origins)
    if len(raw_emb) == 0:
        return List[OriginId]()
    var narrow_imm = is_statically_immut_view_type(
        arg_tid, dm
    ) or is_statically_immut_view_type(param_tid, dm)
    var out = List[OriginId](capacity=len(raw_emb))
    for i in range(len(raw_emb)):
        var o = anchor_foreign_struct_origin(
            raw_emb[i], base_oid, cfg, dm, origins
        )
        if is_untracked_or_invalid_origin(origins, o):
            continue
        if narrow_imm:
            o = origins.intern_mut_cast(o, OriginMutability.imm())
        out.append(o)
    return out^


def resolve_arg_embedded_origins(
    cfg: SemanticCFG,
    arg_expr: ExprId,
    arg_tid: TypeId,
    param_tid: TypeId,
    base_oid: OriginId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
) -> List[OriginId]:
    """Resolves embedded origins for a call argument, honoring promoted/raw
    closure capture origins for higher-order closure/lambda arguments (`MOCO-3241`).
    """
    var cls_caps = resolve_expr_closure_capture_origins(
        cfg,
        arg_expr,
        dm,
        origins,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )
    if cls_caps[0]:
        var out = List[OriginId](capacity=len(cls_caps[1]))
        for ci in range(len(cls_caps[1])):
            var co = cls_caps[1][ci]
            if not is_untracked_or_invalid_origin(origins, co):
                out.append(co)
        return out^
    var out = filter_embedded_origins_for_param(
        arg_tid, param_tid, base_oid, cfg, dm, origins
    )
    var wrap_caps = resolve_expr_wrapper_closure_capture_origins(
        cfg,
        arg_expr,
        dm,
        origins,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )
    if len(wrap_caps) > 0:
        var narrow_imm = is_statically_immut_view_type(
            arg_tid, dm
        ) or is_statically_immut_view_type(param_tid, dm)
        var seen_w = Set[OriginId]()
        for oi in range(len(out)):
            seen_w.add(out[oi])
        for wi in range(len(wrap_caps)):
            var wo = wrap_caps[wi]
            if is_untracked_or_invalid_origin(origins, wo):
                continue
            if narrow_imm:
                wo = origins.intern_mut_cast(wo, OriginMutability.imm())
            if wo not in seen_w:
                seen_w.add(wo)
                out.append(wo)
    return out^


def resolve_call_capture_origins(
    ci: ResolvedCallInfo,
    cfg: SemanticCFG,
    op_expr: ExprId,
    base_caps: SliceSpan,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
) -> SliceSpan:
    """Resolves effective closure capture origins for a call site, honoring
    promoted capture sets across direct calls, lambdas, and indirect closure aliases.
    """
    if dm.arenas.decls.is_valid_id(ci.callee_decl):
        if case .some(p_span) = promoted_fn_captures.find(ci.callee_decl):
            return p_span
    if (
        op_expr.is_valid()
        and cfg.file_id.is_valid()
        and dm.files.has_file(cfg.file_id)
    ):
        var ast_i = Int(cfg.ast_idx)
        var u = dm.files.asts[ast_i].unwrap_parens(op_expr)
        if u.is_valid():
            if case .call(ce, _) = dm.files.asts[ast_i].get_expr(u).kind:
                var cu = dm.files.asts[ast_i].unwrap_parens(ce)
                if cu.is_valid():
                    var cls_res = resolve_expr_closure_capture_origins(
                        cfg,
                        cu,
                        dm,
                        origins,
                        phase3,
                        promoted_fn_captures,
                        promoted_lambda_captures,
                    )
                    if cls_res[0]:
                        var cap_oids = cls_res[1].copy()
                        if len(cap_oids) == 0:
                            return SliceSpan.EMPTY
                        var elems = List[OriginSetElem](capacity=len(cap_oids))
                        for i in range(len(cap_oids)):
                            var co = cap_oids[i]
                            if is_untracked_or_invalid_origin(origins, co):
                                continue
                            var om = origins.mutability_of(co)
                            elems.append(OriginSetElem(om, co))
                        if len(elems) == 0:
                            return SliceSpan.EMPTY
                        return origins.intern_origin_set_elems(elems)
    return base_caps


# ============================================================================
# Call-Site Formal-to-Actual Origin Substitution Alignment
# ============================================================================


def _bind_formal_origin(
    mut origins: OriginArena,
    formal_oid: OriginId,
    actual_oid: OriginId,
    mut subst: Dict[OriginId, OriginId],
):
    if (
        not formal_oid.is_valid()
        or Int(formal_oid.raw) >= Int(origins.count())
        or not actual_oid.is_valid()
        or Int(actual_oid.raw) >= Int(origins.count())
    ):
        return
    if is_untracked_or_invalid_origin(origins, actual_oid):
        return
    var fkey = canonical_origin_key(origins, formal_oid)
    if fkey.is_valid() and fkey not in subst:
        subst[fkey] = actual_oid


def _extract_pe_origin_opt(
    dm: DeclMaterializer, pe: ParamExprId
) -> Optional[OriginId]:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(pv):
            return extract_origin_from_pvalue(
                dm.arenas, dm.pg, dm.import_resolved_target, pv
            )
        case .upcast(inner, _) | .downcast(inner, _) | .unpacked(inner):
            return _extract_pe_origin_opt(dm, inner)
        case _:
            return None


def _align_param_expr_origins(
    formal_pe: ParamExprId,
    actual_pe: ParamExprId,
    arg_slot: Int,
    num_formal_args: Int,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut subst: Dict[OriginId, OriginId],
    depth: Int,
):
    if (
        depth > 12
        or not formal_pe.is_valid()
        or not actual_pe.is_valid()
        or Int(formal_pe.raw) >= len(dm.arenas.param_exprs.nodes)
        or Int(actual_pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return
    var fn_node = dm.arenas.param_exprs.nodes[Int(formal_pe.raw)]
    var an_node = dm.arenas.param_exprs.nodes[Int(actual_pe.raw)]

    # Formal wildcard `_` (`rhs: Pointer[T, _]`): map synthetic wildcard slot `num_args + arg_slot`
    if case .value(.ellipsis_val()) = fn_node:
        if case .some(ao) = _extract_pe_origin_opt(dm, actual_pe):
            var wc_oid = origins.intern_implicit_origin_ref(
                0, UInt16(num_formal_args + arg_slot), OriginMutability.imm()
            )
            _bind_formal_origin(origins, wc_oid, ao, subst)
        return

    # Direct origin value on formal side
    if case .some(fo) = _extract_pe_origin_opt(dm, formal_pe):
        if case .some(ao) = _extract_pe_origin_opt(dm, actual_pe):
            _bind_formal_origin(origins, fo, ao, subst)
            return

    # Formal param_decl_ref / param_index_ref whose actual value is an origin
    match fn_node:
        case .param_decl_ref(fpd, _):
            if case .some(ao) = _extract_pe_origin_opt(dm, actual_pe):
                var fo = origins.intern_param_decl_ref(
                    fpd, OriginMutability.imm()
                )
                _bind_formal_origin(origins, fo, ao, subst)
                return
        case .param_index_ref(fdep, fidx, _):
            if case .some(ao) = _extract_pe_origin_opt(dm, actual_pe):
                var fo = origins.intern_param_index_ref(
                    fdep, fidx, OriginMutability.imm()
                )
                _bind_formal_origin(origins, fo, ao, subst)
                return
        case (
            .value(.type_val(ft))
            | .value(.singleton_val(ft))
            | .type_param(ft, _)
        ):
            match an_node:
                case (
                    .value(.type_val(at))
                    | .value(.singleton_val(at))
                    | .type_param(at, _)
                ):
                    _align_type_origins(
                        ft,
                        at,
                        arg_slot,
                        num_formal_args,
                        dm,
                        origins,
                        subst,
                        depth + 1,
                    )
                case _:
                    pass
        case .upcast(fi, _) | .downcast(fi, _) | .unpacked(fi):
            _align_param_expr_origins(
                fi,
                actual_pe,
                arg_slot,
                num_formal_args,
                dm,
                origins,
                subst,
                depth + 1,
            )
        case _:
            pass


def _align_type_origins(
    formal_tid: TypeId,
    actual_tid: TypeId,
    arg_slot: Int,
    num_formal_args: Int,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut subst: Dict[OriginId, OriginId],
    depth: Int = 0,
):
    if (
        depth > 12
        or not formal_tid.is_valid()
        or not actual_tid.is_valid()
        or Int(formal_tid.raw) >= Int(dm.arenas.types.count())
        or Int(actual_tid.raw) >= Int(dm.arenas.types.count())
    ):
        return
    var ft = dm.arenas.types.resolve_canonical(formal_tid)
    var at = dm.arenas.types.resolve_canonical(actual_tid)
    if (
        not ft.is_valid()
        or not at.is_valid()
        or Int(ft.raw) >= Int(dm.arenas.types.count())
        or Int(at.raw) >= Int(dm.arenas.types.count())
    ):
        return
    if case .generator_type(_, fgb, _) = dm.arenas.types.get(ft).kind:
        ft = dm.arenas.types.resolve_canonical(fgb)
    if case .generator_type(_, agb, _) = dm.arenas.types.get(at).kind:
        at = dm.arenas.types.resolve_canonical(agb)
    if (
        not ft.is_valid()
        or not at.is_valid()
        or Int(ft.raw) >= Int(dm.arenas.types.count())
        or Int(at.raw) >= Int(dm.arenas.types.count())
    ):
        return

    match (dm.arenas.types.get(ft).kind, dm.arenas.types.get(at).kind):
        case (.ref_type(fi, fo, _), .ref_type(ai, ao, _)):
            _bind_formal_origin(origins, fo, ao, subst)
            _align_type_origins(
                fi, ai, arg_slot, num_formal_args, dm, origins, subst, depth + 1
            )
        case (.ref_type(fi, _, _), _):
            _align_type_origins(
                fi, at, arg_slot, num_formal_args, dm, origins, subst, depth + 1
            )
        case (_, .ref_type(ai, _, _)):
            _align_type_origins(
                ft, ai, arg_slot, num_formal_args, dm, origins, subst, depth + 1
            )
        case (.struct_type(fsd_r, fpspan), .struct_type(asd_r, apspan)):
            var fsd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, fsd_r
            )
            var asd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, asd_r
            )
            if fsd != asd:
                return
            var fpv = dm.arenas.types.param_slice_view(fpspan)
            var apv = dm.arenas.types.param_slice_view(apspan)
            var fp_copy = List[ParamExprId](capacity=len(fpv))
            var ap_copy = List[ParamExprId](capacity=len(apv))
            for i in range(len(fpv)):
                fp_copy.append(fpv[i])
            for i in range(len(apv)):
                ap_copy.append(apv[i])
            var lim = min(len(fp_copy), len(ap_copy))
            for i in range(lim):
                _align_param_expr_origins(
                    fp_copy[i],
                    ap_copy[i],
                    arg_slot,
                    num_formal_args,
                    dm,
                    origins,
                    subst,
                    depth + 1,
                )
            # For slot 0 (`self`), also map the owning struct's `param_decls[i]`
            # (`Self.origin`) directly when `ap_copy[i]` carries an origin.
            if (
                arg_slot == 0
                and dm.arenas.decls.is_valid_id(fsd)
                and dm.arenas.decls.has_signature(fsd)
            ):
                var pds_v = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(fsd).param_decls
                )
                var pds_copy = List[DeclId](capacity=len(pds_v))
                for i in range(len(pds_v)):
                    pds_copy.append(pds_v[i])
                var plim = min(len(pds_copy), len(ap_copy))
                for i in range(plim):
                    if case .some(ao) = _extract_pe_origin_opt(dm, ap_copy[i]):
                        var fo = origins.intern_param_decl_ref(
                            pds_copy[i], OriginMutability.imm()
                        )
                        _bind_formal_origin(origins, fo, ao, subst)
        case (.tuple_type(fe_sp), .tuple_type(ae_sp)):
            var fev = dm.arenas.types.type_slice_view(fe_sp)
            var aev = dm.arenas.types.type_slice_view(ae_sp)
            var fc = List[TypeId](capacity=len(fev))
            var ac = List[TypeId](capacity=len(aev))
            for i in range(len(fev)):
                fc.append(fev[i])
            for i in range(len(aev)):
                ac.append(aev[i])
            var lim = min(len(fc), len(ac))
            for i in range(lim):
                _align_type_origins(
                    fc[i],
                    ac[i],
                    arg_slot,
                    num_formal_args,
                    dm,
                    origins,
                    subst,
                    depth + 1,
                )
        case (.meta_type(fi), .meta_type(ai)):
            _align_type_origins(
                fi, ai, arg_slot, num_formal_args, dm, origins, subst, depth + 1
            )
        case _:
            pass


def build_call_origin_subst(
    ci: ResolvedCallInfo,
    callee_meta: ResolvedCalleeMeta,
    arg_actual_types: List[TypeId],
    arg_actual_origins: List[OriginId],
    arg_formal_slots: List[Int],
    dm: DeclMaterializer,
    mut origins: OriginArena,
) -> Dict[OriginId, OriginId]:
    """Builds a canonical-origin-keyed substitution map from callee formal origin
    parameters (`param_decl_ref`, `param_index_ref`, wildcard `implicit_origin_ref`)
    to actual caller origins at a call site.
    """
    var subst = Dict[OriginId, OriginId]()
    # Collect uninstantiated formal arg specs from `callee_decl` when available
    var decl_arg_specs = List[FnParamSpec]()
    if dm.arenas.decls.is_valid_id(
        ci.callee_decl
    ) and dm.arenas.decls.has_signature(ci.callee_decl):
        var dummy_p = List[FnParamSpec]()
        var dummy_na = UInt8(0)
        var dummy_caps = SliceSpan.EMPTY
        var dummy_as = SliceSpan.EMPTY
        _extract_fn_type_parts(
            dm.arenas.decls.get_signature(ci.callee_decl).type_id,
            dm,
            dummy_p,
            decl_arg_specs,
            dummy_na,
            dummy_caps,
            dummy_as,
            True,
        )

    var num_formal_args = len(decl_arg_specs) if len(
        decl_arg_specs
    ) > 0 else len(callee_meta.arg_specs)
    if num_formal_args == 0:
        num_formal_args = len(arg_actual_types)

    for i in range(len(arg_actual_types)):
        var slot = arg_formal_slots[i] if i < len(arg_formal_slots) else i
        if slot < 0:
            continue
        var actual_tid = arg_actual_types[i]
        if (
            slot < len(decl_arg_specs)
            and decl_arg_specs[slot].type_id.is_valid()
        ):
            _align_type_origins(
                decl_arg_specs[slot].type_id,
                actual_tid,
                slot,
                num_formal_args,
                dm,
                origins,
                subst,
            )
        if (
            slot < len(callee_meta.arg_specs)
            and callee_meta.arg_specs[slot].type_id.is_valid()
        ):
            _align_type_origins(
                callee_meta.arg_specs[slot].type_id,
                actual_tid,
                slot,
                num_formal_args,
                dm,
                origins,
                subst,
            )
        # Explicit `ref[o]` formal parameter origin binding
        if (
            i < len(arg_actual_origins)
            and arg_actual_origins[i].is_valid()
            and dm.arenas.decls.is_valid_id(ci.callee_decl)
        ):
            if case .some(aro) = dm.arg_ref_origins.find(
                (ci.callee_decl, UInt32(slot))
            ):
                _bind_formal_origin(origins, aro, arg_actual_origins[i], subst)

    # Alias `param_decl_ref(pd)` <-> `param_index_ref(0, k)` for `callee_decl`'s params
    if dm.arenas.decls.is_valid_id(
        ci.callee_decl
    ) and dm.arenas.decls.has_signature(ci.callee_decl):
        var pds_v = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_signature(ci.callee_decl).param_decls
        )
        var pds_copy = List[DeclId](capacity=len(pds_v))
        for i in range(len(pds_v)):
            pds_copy.append(pds_v[i])
        for k in range(len(pds_copy)):
            var pd_oid = origins.intern_param_decl_ref(
                pds_copy[k], OriginMutability.imm()
            )
            var idx_oid = origins.intern_param_index_ref(
                0, UInt16(k), OriginMutability.imm()
            )
            var pd_k = canonical_origin_key(origins, pd_oid)
            var idx_k = canonical_origin_key(origins, idx_oid)
            if case .some(ao) = subst.find(pd_k):
                if idx_k not in subst:
                    subst[idx_k] = ao
            elif case .some(ao) = subst.find(idx_k):
                if pd_k not in subst:
                    subst[pd_k] = ao

    return subst^
