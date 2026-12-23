"""Stage-1 parse-time folding, Stage-2 O(|V|) DAG passes, De Bruijn IndexParameterReplacer, passing kinds & holes."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import Hashable, Hasher, hash
from std.memory import Pointer, bitcast
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclEntry, DeclKind
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    OriginNode,
    OriginSetElem,
)
from mo_check.ir.param_expr import (
    CANONICAL_NAN_BITS,
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConstraintArena,
    ConstraintNode,
    TraitRefArena,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    OriginAccessRoot,
    OriginAccessSetEntry,
    PassingKind,
    TypeArena,
    TypeKind,
    kgen_dtype_byte_size,
)
from mo_check.ir.transform import (
    DAG_KIND_ORIGIN,
    DAG_KIND_PE,
    DAG_KIND_TYPE,
    DagMemo,
    IrRewriteHook,
    extract_origin_from_param_expr_with_types,
    extract_type_from_param_expr,
    run_ir_transform_origin,
    run_ir_transform_pe,
    run_ir_transform_with_memo,
)
from mo_check.loader.decl_bridge import DeclMaterializer, ParameterScopeKind
from .assumptions import (
    AssumptionGuard,
    DeferredBranchError,
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    SpecToken,
    WhereAssumptionSet,
    _compare_pvalues_eq_concrete,
    _is_concrete_type_id_for_eq,
    _unwrap_builtin_dtype_scalar,
    _unwrap_param_expr_to_value,
    _unwrap_std_float_literal_struct,
    materialize_decl_with_cycle_guard,
    prove_bool_expr,
    unify_origins,
    unify_types,
)


enum ParamPassingMode(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Distinguishes KGEN PassingKind::Inferred (`//`) from PassingKind::Implicit (`(...)`).
    """

    case infer_only
    case implicit_auto
    case pos_only
    case pos_or_kw
    case kw_only
    case variadic_types
    case variadic_vals

    def to_passing_kind(self) -> PassingKind:
        match self:
            case .infer_only:
                return PassingKind.infer_only
            case .implicit_auto:
                return PassingKind.implicit
            case .pos_only:
                return PassingKind.pos_only
            case .pos_or_kw:
                return PassingKind.pos_or_kw
            case .kw_only:
                return PassingKind.kw_only
            case .variadic_types:
                return PassingKind.variadic_types
            case .variadic_vals:
                return PassingKind.variadic_vals

    @staticmethod
    def from_passing_kind(p: PassingKind) -> Self:
        match p:
            case .infer_only:
                return Self.infer_only
            case .implicit:
                return Self.implicit_auto
            case .pos_only:
                return Self.pos_only
            case .pos_or_kw:
                return Self.pos_or_kw
            case .kw_only:
                return Self.kw_only
            case .variadic_types:
                return Self.variadic_types
            case .variadic_vals:
                return Self.variadic_vals
            case .variadic_kw:
                return Self.kw_only


@fieldwise_init
struct M3FnParamSpec(Equatable, Hashable, ImplicitlyCopyable):
    """Phase 2/3 wrapper preserving `implicit_auto` vs `infer_only` over frozen FnParamSpec.
    """

    var base: FnParamSpec
    var passing_mode: ParamPassingMode


enum ParamBindingMode(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Controls default filling and trailing ellipsis semantics (04 §2.2)."""

    case standard
    case contextual
    case with_ellipsis


def validate_param_or_arg_list(
    specs: ImmSpan[M3FnParamSpec, _],
    is_param_list: Bool,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    has_kwargs: Bool = False,
) -> Bool:
    """Validates passing-kind monotonic order, single-*, and **kwargs rejection in [...].
    """
    if is_param_list and has_kwargs:
        _ = diag.emit(
            "invalid-param-passing-kind",
            span,
            "variadic keyword parameters are not allowed in '[...]'",
        )
        return False
    var seen_pos_or_kw = False
    var seen_kw_only = False
    var seen_variadic = False
    for i in range(len(specs)):
        var pm = specs[i].passing_mode
        if (
            pm == ParamPassingMode.variadic_types
            or pm == ParamPassingMode.variadic_vals
        ):
            if seen_variadic or seen_kw_only:
                _ = diag.emit(
                    "param-two-star-markers",
                    span,
                    "cannot have two '*' markers in the same argument list",
                )
                return False
            seen_variadic = True
            seen_kw_only = True
        elif pm == ParamPassingMode.kw_only:
            seen_kw_only = True
        elif pm == ParamPassingMode.pos_or_kw:
            if seen_kw_only:
                _ = diag.emit(
                    "invalid-param-passing-kind",
                    span,
                    "positional-or-keyword parameter cannot follow '*'",
                )
                return False
            seen_pos_or_kw = True
        elif pm == ParamPassingMode.pos_only:
            if seen_pos_or_kw or seen_kw_only:
                _ = diag.emit(
                    "invalid-param-passing-kind",
                    span,
                    "positional-only parameter cannot follow non-positional",
                )
                return False
        elif pm == ParamPassingMode.infer_only:
            if not is_param_list:
                _ = diag.emit(
                    "invalid-param-passing-kind",
                    span,
                    "'//' is only allowed in parameter lists",
                )
                return False
            if seen_pos_or_kw or seen_kw_only:
                _ = diag.emit(
                    "invalid-param-passing-kind",
                    span,
                    "inferred parameter '//' must precede '/' and '*'",
                )
                return False
    return True


def check_struct_param_qualification(
    in_struct_body: Bool,
    name_sym: UInt32,
    is_qualified_self: Bool,
    span: FileSpan,
    mut diag: DiagnosticEngine,
    interner: StringInterner,
) -> Optional[DiagId]:
    """Enforces `Self.<param>` qualification inside struct/enum/union/trait bodies (04 §1.2).
    """
    if in_struct_body and not is_qualified_self:
        var pname = String(interner.resolve_ref(name_sym))
        return diag.emit(
            "unqualified-struct-param",
            span,
            String(
                "unqualified access to struct parameter '",
                pname,
                "'; use 'Self.",
                pname,
                "' instead",
            ),
        )
    return None


def validate_hole_usage(
    is_variadic_unpack: Bool,
    is_wildcard: Bool,
    after_ellipsis: Bool,
    is_keyword: Bool,
    span: FileSpan,
    mut diag: DiagnosticEngine,
) -> Optional[DiagId]:
    """Rejects `*_` / `**_` and positional args after `...` (04 §2.3)."""
    if is_variadic_unpack and is_wildcard:
        return diag.emit(
            "invalid-variadic-wildcard",
            span,
            "cannot use '_' as a variadic argument",
        )
    if after_ellipsis and not is_keyword:
        return diag.emit(
            "param-pos-after-ellipsis",
            span,
            "parameter after '...' must be passed by keyword",
        )
    return None


def _pvalue_to_param_expr(
    mut expr_store: ParamExprStore, pv: PValue
) -> ParamExprId:
    if case .symbolic_param_expr(se) = pv:
        return se
    return expr_store.intern(ParamExprNode.value(pv))


struct _IndexReplacerCfg(Movable):
    """Immutable configuration payload for IndexParameterReplacer (disjoint from DagMemo).
    """

    var bindings: List[ParamExprId]
    var local_bindings: Dict[UInt16, ParamExprId]
    var implicit_origin_bindings: List[OriginId]
    var substitute_explicit_params: Bool
    var substitute_implicit_origins: Bool
    var collapse_scope: Bool
    var preserve_partial_scope: Bool
    var underflow_diag: DiagId

    def __init__(
        out self,
        var bindings: List[ParamExprId],
        var local_bindings: Dict[UInt16, ParamExprId],
        var implicit_origin_bindings: List[OriginId],
        substitute_explicit_params: Bool,
        substitute_implicit_origins: Bool,
        collapse_scope: Bool,
        preserve_partial_scope: Bool,
        underflow_diag: DiagId,
    ):
        self.bindings = bindings^
        self.local_bindings = local_bindings^
        self.implicit_origin_bindings = implicit_origin_bindings^
        self.substitute_explicit_params = substitute_explicit_params
        self.substitute_implicit_origins = substitute_implicit_origins
        self.collapse_scope = collapse_scope
        self.preserve_partial_scope = preserve_partial_scope
        self.underflow_diag = underflow_diag

    def unbound_rank(self, index: UInt16) -> UInt16:
        var rank = UInt16(0)
        var limit = Int(index) if Int(index) < len(self.bindings) else len(
            self.bindings
        )
        for i in range(limit):
            if not self.bindings[i].is_valid() and not (
                UInt16(i) in self.local_bindings
            ):
                rank += 1
        return rank


struct _DeBruijnShiftHook[diag_o: MutOrigin](IrRewriteHook):
    """De Bruijn depth shifter (+delta) on `ir/transform.mojo`."""

    var delta: Int
    var underflow_diag: DiagId
    var span: FileSpan
    var diag: Pointer[DiagnosticEngine, Self.diag_o]

    def __init__(
        out self,
        delta: Int,
        underflow_diag: DiagId,
        span: FileSpan,
        diag: Pointer[DiagnosticEngine, Self.diag_o],
    ) __accesses(none Self.diag_o):
        self.delta = delta
        self.underflow_diag = underflow_diag
        self.span = span
        self.diag = diag

    def depth_sensitive(self) -> Bool __accesses(none Self.diag_o):
        return True

    def fold_param_ops(self) -> Bool __accesses(none Self.diag_o):
        return True

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        if case .param_index_type(d, idx) = types.get(tid).kind:
            if d >= depth:
                var new_d = Int(d) + self.delta
                if new_d < 0:
                    var did = self.underflow_diag if self.underflow_diag.is_valid() else self.diag[].emit(
                        "debruijn-depth-underflow",
                        self.span,
                        "De Bruijn type parameter depth underflow",
                    )
                    return types.make_error_type(did)
                return types.intern(
                    TypeKind.param_index_type(UInt16(new_d), idx)
                )
            return tid
        return None

    def post_pe(
        mut self,
        orig_pid: ParamExprId,
        rebuilt_pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> ParamExprId:
        if case .param_index_ref(d, idx, nptid) = exprs.nodes[
            Int(rebuilt_pid.raw)
        ]:
            if d >= depth:
                var new_d = Int(d) + self.delta
                if new_d < 0:
                    var did = self.underflow_diag if self.underflow_diag.is_valid() else self.diag[].emit(
                        "debruijn-depth-underflow",
                        self.span,
                        "De Bruijn parameter depth underflow",
                    )
                    return exprs.make_error_pval(did)
                return exprs.intern(
                    ParamExprNode.param_index_ref(UInt16(new_d), idx, nptid)
                )
        return rebuilt_pid

    def post_origin(
        mut self,
        orig_oid: OriginId,
        rebuilt_oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> OriginId:
        match origins.get(rebuilt_oid):
            case .param_index_ref(d, idx, new_m):
                if d >= depth:
                    var new_d = Int(d) + self.delta
                    if new_d < 0:
                        if not self.underflow_diag.is_valid():
                            _ = self.diag[].emit(
                                "debruijn-depth-underflow",
                                self.span,
                                "De Bruijn origin parameter depth underflow",
                            )
                        return origins.intern_any_origin(new_m)
                    return origins.intern_param_index_ref(
                        UInt16(new_d), idx, new_m
                    )
            case .implicit_origin_ref(d, idx, new_m):
                if d >= depth:
                    var new_d = Int(d) + self.delta
                    if new_d < 0:
                        if not self.underflow_diag.is_valid():
                            _ = self.diag[].emit(
                                "debruijn-depth-underflow",
                                self.span,
                                "De Bruijn implicit origin depth underflow",
                            )
                        return origins.intern_any_origin(new_m)
                    return origins.intern_implicit_origin_ref(
                        UInt16(new_d), idx, new_m
                    )
            case _:
                pass
        return rebuilt_oid


def _shift_pe_depth_helper(
    pid: ParamExprId,
    delta: Int,
    underflow_diag: DiagId,
    span: FileSpan,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut diag: DiagnosticEngine,
) -> ParamExprId:
    if delta == 0 or not pid.is_valid():
        return pid
    var hook = _DeBruijnShiftHook(delta, underflow_diag, span, Pointer(to=diag))
    return run_ir_transform_pe(
        pid, types, exprs, origins, traits, constraints, hook
    )


def _shift_origin_depth_helper(
    oid: OriginId,
    delta: Int,
    underflow_diag: DiagId,
    span: FileSpan,
    mut types: TypeArena,
    mut exprs: ParamExprStore,
    mut origins: OriginArena,
    mut traits: TraitRefArena,
    mut constraints: ConstraintArena,
    mut diag: DiagnosticEngine,
) -> OriginId:
    if delta == 0 or not oid.is_valid():
        return oid
    var hook = _DeBruijnShiftHook(delta, underflow_diag, span, Pointer(to=diag))
    return run_ir_transform_origin(
        oid, types, exprs, origins, traits, constraints, hook
    )


struct _DeBruijnReplaceHook[cfg_o: ImmOrigin, diag_o: MutOrigin](IrRewriteHook):
    """De Bruijn explicit-param & implicit-origin replacer on `ir/transform.mojo`.
    """

    var cfg: Pointer[_IndexReplacerCfg, Self.cfg_o]
    var diag: Pointer[DiagnosticEngine, Self.diag_o]
    var span: FileSpan

    def __init__(
        out self,
        cfg: Pointer[_IndexReplacerCfg, Self.cfg_o],
        diag: Pointer[DiagnosticEngine, Self.diag_o],
        span: FileSpan,
    ) __accesses(none Self.cfg_o, none Self.diag_o):
        self.cfg = cfg
        self.diag = diag
        self.span = span

    def depth_sensitive(
        self,
    ) -> Bool __accesses(none Self.cfg_o, none Self.diag_o):
        return True

    def fold_param_ops(
        self,
    ) -> Bool __accesses(none Self.cfg_o, none Self.diag_o):
        return True

    def pre_type(
        mut self,
        tid: TypeId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[TypeId]:
        if case .param_index_type(d, idx) = types.get(tid).kind:
            if not self.cfg[].substitute_explicit_params:
                return tid
            if d < depth:
                return tid
            if d == depth:
                var has_b = False
                var bpid = ParamExprId.INVALID
                var shift_by = Int(depth)
                if (
                    Int(idx) < len(self.cfg[].bindings)
                    and self.cfg[].bindings[Int(idx)].is_valid()
                ):
                    has_b = True
                    bpid = self.cfg[].bindings[Int(idx)]
                    shift_by = Int(depth) + 1 if (
                        not self.cfg[].collapse_scope
                        and self.cfg[].preserve_partial_scope
                    ) else Int(depth)
                elif case .some(loc_val) = self.cfg[].local_bindings.find(idx):
                    has_b = True
                    bpid = loc_val
                    shift_by = Int(depth)
                if has_b:
                    var sb = _shift_pe_depth_helper(
                        bpid,
                        shift_by,
                        self.cfg[].underflow_diag,
                        self.span,
                        types,
                        exprs,
                        origins,
                        traits,
                        constraints,
                        self.diag[],
                    )
                    if case .some(rt) = extract_type_from_param_expr(
                        sb, exprs, types, unwrap_upcast=True
                    ):
                        return rt
                    if sb.is_valid() and Int(sb.raw) < len(exprs.nodes):
                        match exprs.nodes[Int(sb.raw)]:
                            case (
                                .param_list_get(_, _, _)
                                | .get_witness(_, _, _, _)
                                | .apply(_, _, _)
                                | .struct_extract_named(_, _, _)
                            ):
                                return types.intern(
                                    TypeKind.type_projection(
                                        types.type_type(), DeclId.INVALID, sb
                                    )
                                )
                            case _:
                                pass
                    return tid
                if not self.cfg[].collapse_scope:
                    return types.intern(
                        TypeKind.param_index_type(
                            d, self.cfg[].unbound_rank(idx)
                        )
                    )
                return tid
            if self.cfg[].collapse_scope:
                return types.intern(TypeKind.param_index_type(d - 1, idx))
            return tid
        return None

    def post_pe(
        mut self,
        orig_pid: ParamExprId,
        rebuilt_pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> ParamExprId:
        if case .param_index_ref(d, idx, nptid) = exprs.nodes[
            Int(rebuilt_pid.raw)
        ]:
            if not self.cfg[].substitute_explicit_params:
                return rebuilt_pid
            if d < depth:
                return rebuilt_pid
            if d == depth:
                if (
                    Int(idx) < len(self.cfg[].bindings)
                    and self.cfg[].bindings[Int(idx)].is_valid()
                ):
                    var shift_by = Int(depth) + 1 if (
                        not self.cfg[].collapse_scope
                        and self.cfg[].preserve_partial_scope
                    ) else Int(depth)
                    return _shift_pe_depth_helper(
                        self.cfg[].bindings[Int(idx)],
                        shift_by,
                        self.cfg[].underflow_diag,
                        self.span,
                        types,
                        exprs,
                        origins,
                        traits,
                        constraints,
                        self.diag[],
                    )
                if case .some(loc_val) = self.cfg[].local_bindings.find(idx):
                    return _shift_pe_depth_helper(
                        loc_val,
                        Int(depth),
                        self.cfg[].underflow_diag,
                        self.span,
                        types,
                        exprs,
                        origins,
                        traits,
                        constraints,
                        self.diag[],
                    )
                if not self.cfg[].collapse_scope:
                    return exprs.intern(
                        ParamExprNode.param_index_ref(
                            d, self.cfg[].unbound_rank(idx), nptid
                        )
                    )
                return rebuilt_pid
            if self.cfg[].collapse_scope:
                return exprs.intern(
                    ParamExprNode.param_index_ref(d - 1, idx, nptid)
                )
        return rebuilt_pid

    def post_origin(
        mut self,
        orig_oid: OriginId,
        rebuilt_oid: OriginId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> OriginId:
        match origins.get(rebuilt_oid):
            case .implicit_origin_ref(d, idx, new_m):
                if self.cfg[].substitute_implicit_origins:
                    if (
                        d == depth
                        and Int(idx) < len(self.cfg[].implicit_origin_bindings)
                        and self.cfg[]
                        .implicit_origin_bindings[Int(idx)]
                        .is_valid()
                    ):
                        var shifted = _shift_origin_depth_helper(
                            self.cfg[].implicit_origin_bindings[Int(idx)],
                            Int(depth),
                            self.cfg[].underflow_diag,
                            self.span,
                            types,
                            exprs,
                            origins,
                            traits,
                            constraints,
                            self.diag[],
                        )
                        return origins.intern_mut_cast(shifted, new_m)
                    if d > depth and self.cfg[].collapse_scope:
                        return origins.intern_implicit_origin_ref(
                            d - 1, idx, new_m
                        )
            case .param_index_ref(d, idx, new_m):
                if self.cfg[].substitute_explicit_params:
                    if d < depth:
                        return rebuilt_oid
                    if d == depth:
                        var has_b = False
                        var bp = ParamExprId.INVALID
                        var shift_by = Int(depth)
                        if (
                            Int(idx) < len(self.cfg[].bindings)
                            and self.cfg[].bindings[Int(idx)].is_valid()
                        ):
                            has_b = True
                            bp = self.cfg[].bindings[Int(idx)]
                            shift_by = Int(depth) + 1 if (
                                not self.cfg[].collapse_scope
                                and self.cfg[].preserve_partial_scope
                            ) else Int(depth)
                        elif case .some(
                            loc_val
                        ) = self.cfg[].local_bindings.find(idx):
                            has_b = True
                            bp = loc_val
                            shift_by = Int(depth)
                        if has_b:
                            var sb = _shift_pe_depth_helper(
                                bp,
                                shift_by,
                                self.cfg[].underflow_diag,
                                self.span,
                                types,
                                exprs,
                                origins,
                                traits,
                                constraints,
                                self.diag[],
                            )
                            if case .some(
                                ro
                            ) = extract_origin_from_param_expr_with_types(
                                sb, exprs, types, origins, new_m
                            ):
                                return ro
                            return rebuilt_oid
                        if not self.cfg[].collapse_scope:
                            return origins.intern_param_index_ref(
                                d, self.cfg[].unbound_rank(idx), new_m
                            )
                    elif self.cfg[].collapse_scope:
                        return origins.intern_param_index_ref(d - 1, idx, new_m)
            case _:
                pass
        return rebuilt_oid


struct IndexParameterReplacer(Movable):
    """Iterative O(|V|) De Bruijn IndexParameterReplacer backed by `ir/transform.mojo`.
    Enforces DCRTODS / STCHDDDOS and QuoteNode scope incrementing (04 §1.1).
    """

    var cfg: _IndexReplacerCfg
    var memo: DagMemo

    def __init__(
        out self,
        var bindings: List[ParamExprId],
        var local_bindings: Dict[UInt16, ParamExprId],
        var implicit_origin_bindings: List[OriginId],
        substitute_explicit_params: Bool,
        substitute_implicit_origins: Bool,
        collapse_scope: Bool,
        preserve_partial_scope: Bool,
        underflow_diag: DiagId,
    ):
        self.cfg = _IndexReplacerCfg(
            bindings^,
            local_bindings^,
            implicit_origin_bindings^,
            substitute_explicit_params,
            substitute_implicit_origins,
            collapse_scope,
            preserve_partial_scope,
            underflow_diag,
        )
        self.memo = DagMemo()

    @staticmethod
    def full(
        bindings: ImmSpan[ParamExprId, _],
        underflow_diag: DiagId = DiagId.INVALID,
    ) -> Self:
        var b = List[ParamExprId](capacity=len(bindings))
        for i in range(len(bindings)):
            b.append(bindings[i])
        return Self(
            b^,
            Dict[UInt16, ParamExprId](),
            List[OriginId](),
            True,
            False,
            True,
            False,
            underflow_diag,
        )

    @staticmethod
    def partial(
        bindings: ImmSpan[ParamExprId, _],
        underflow_diag: DiagId = DiagId.INVALID,
    ) -> Self:
        var b = List[ParamExprId](capacity=len(bindings))
        for i in range(len(bindings)):
            b.append(bindings[i])
        return Self(
            b^,
            Dict[UInt16, ParamExprId](),
            List[OriginId](),
            True,
            False,
            False,
            True,
            underflow_diag,
        )

    @staticmethod
    def partial_with_locals(
        bindings: ImmSpan[ParamExprId, _],
        local_bindings: Dict[UInt16, ParamExprId],
        underflow_diag: DiagId = DiagId.INVALID,
    ) -> Self:
        var b = List[ParamExprId](capacity=len(bindings))
        for i in range(len(bindings)):
            b.append(bindings[i])
        return Self(
            b^,
            local_bindings.copy(),
            List[OriginId](),
            True,
            False,
            False,
            True,
            underflow_diag,
        )

    @staticmethod
    def for_implicit_origins(
        implicit_bindings: ImmSpan[OriginId, _],
        underflow_diag: DiagId = DiagId.INVALID,
    ) -> Self:
        var imp = List[OriginId](capacity=len(implicit_bindings))
        for i in range(len(implicit_bindings)):
            imp.append(implicit_bindings[i])
        return Self(
            List[ParamExprId](),
            Dict[UInt16, ParamExprId](),
            imp^,
            False,
            True,
            False,
            False,
            underflow_diag,
        )

    def _run_unified(
        mut self,
        start_kind: UInt8,
        start_raw: UInt32,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut trait_arena: TraitRefArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ):
        var hook = _DeBruijnReplaceHook(
            Pointer(to=self.cfg), Pointer(to=diag), span
        )
        run_ir_transform_with_memo(
            start_kind,
            start_raw,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            constraint_arena,
            hook,
            self.memo,
        )

    def replace_expr(
        mut self,
        pid: ParamExprId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> ParamExprId:
        var dummy_traits = TraitRefArena()
        var dummy_constraints = ConstraintArena()
        return self.replace_expr(
            pid,
            expr_store,
            type_arena,
            origin_arena,
            dummy_traits,
            dummy_constraints,
            diag,
            span,
        )

    def replace_expr(
        mut self,
        pid: ParamExprId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> ParamExprId:
        var dummy_traits = TraitRefArena()
        return self.replace_expr(
            pid,
            expr_store,
            type_arena,
            origin_arena,
            dummy_traits,
            constraint_arena,
            diag,
            span,
        )

    def replace_expr(
        mut self,
        pid: ParamExprId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut trait_arena: TraitRefArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> ParamExprId:
        if not pid.is_valid():
            return pid
        self._run_unified(
            DAG_KIND_PE,
            pid.raw,
            expr_store,
            type_arena,
            origin_arena,
            trait_arena,
            constraint_arena,
            diag,
            span,
        )
        return self.memo.lookup_pe(0, pid, True)

    def replace_type(
        mut self,
        tid: TypeId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> TypeId:
        var dummy_traits = TraitRefArena()
        var dummy_constraints = ConstraintArena()
        return self.replace_type(
            tid,
            expr_store,
            type_arena,
            origin_arena,
            dummy_traits,
            dummy_constraints,
            diag,
            span,
        )

    def replace_type(
        mut self,
        tid: TypeId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> TypeId:
        var dummy_traits = TraitRefArena()
        return self.replace_type(
            tid,
            expr_store,
            type_arena,
            origin_arena,
            dummy_traits,
            constraint_arena,
            diag,
            span,
        )

    def replace_type(
        mut self,
        tid: TypeId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut trait_arena: TraitRefArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> TypeId:
        if not tid.is_valid():
            return tid
        self._run_unified(
            DAG_KIND_TYPE,
            tid.raw,
            expr_store,
            type_arena,
            origin_arena,
            trait_arena,
            constraint_arena,
            diag,
            span,
        )
        return self.memo.lookup_type(type_arena, 0, tid, True)

    def replace_origin(
        mut self,
        oid: OriginId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> OriginId:
        var dummy_traits = TraitRefArena()
        var dummy_constraints = ConstraintArena()
        return self.replace_origin(
            oid,
            expr_store,
            type_arena,
            origin_arena,
            dummy_traits,
            dummy_constraints,
            diag,
            span,
        )

    def replace_origin(
        mut self,
        oid: OriginId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> OriginId:
        var dummy_traits = TraitRefArena()
        return self.replace_origin(
            oid,
            expr_store,
            type_arena,
            origin_arena,
            dummy_traits,
            constraint_arena,
            diag,
            span,
        )

    def replace_origin(
        mut self,
        oid: OriginId,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        mut trait_arena: TraitRefArena,
        mut constraint_arena: ConstraintArena,
        mut diag: DiagnosticEngine,
        span: FileSpan = FileSpan.INVALID,
    ) -> OriginId:
        if not oid.is_valid():
            return oid
        self._run_unified(
            DAG_KIND_ORIGIN,
            oid.raw,
            expr_store,
            type_arena,
            origin_arena,
            trait_arena,
            constraint_arena,
            diag,
            span,
        )
        return self.memo.lookup_origin(0, oid, True)


def substitute_implicit_origins(
    mut origin_arena: OriginArena,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut diag: DiagnosticEngine,
    fn_tid: TypeId,
    implicit_values: ImmSpan[OriginId, _],
    underflow_diag: DiagId = DiagId.INVALID,
) -> TypeId:
    """Specializes implicit_origin_ref slots inside `fn_tid` (unpacking fn_type at depth=0).
    """
    var repl = IndexParameterReplacer.for_implicit_origins(
        implicit_values, underflow_diag
    )
    var ctid = type_arena.resolve_canonical(fn_tid)
    if not ctid.is_valid() or Int(ctid.raw) >= Int(type_arena.count()):
        return fn_tid
    var ftkind = type_arena.get(ctid).kind
    if case .fn_type(pspan, aspan, rtid, meta_idx) = ftkind:
        var p_list = List[FnParamSpec]()
        var pv = type_arena.fn_param_slice_view(pspan)
        for i in range(len(pv)):
            p_list.append(pv[i])
        var a_list = List[FnParamSpec]()
        var av = type_arena.fn_param_slice_view(aspan)
        for i in range(len(av)):
            a_list.append(av[i])
        var nr = repl.replace_type(
            rtid, expr_store, type_arena, origin_arena, diag
        )
        var p_new = List[FnParamSpec](capacity=len(p_list))
        for i in range(len(p_list)):
            var fp = p_list[i]
            var nt = repl.replace_type(
                fp.type_id, expr_store, type_arena, origin_arena, diag
            )
            var nd = repl.replace_expr(
                fp.default_expr, expr_store, type_arena, origin_arena, diag
            ) if fp.default_expr.is_valid() else ParamExprId.INVALID
            p_new.append(
                FnParamSpec(
                    fp.name_sym,
                    nt,
                    fp.convention,
                    fp.passing,
                    fp.has_default,
                    nd,
                )
            )
        var a_new = List[FnParamSpec](capacity=len(a_list))
        for i in range(len(a_list)):
            var fp = a_list[i]
            var nt = repl.replace_type(
                fp.type_id, expr_store, type_arena, origin_arena, diag
            )
            var nd = repl.replace_expr(
                fp.default_expr, expr_store, type_arena, origin_arena, diag
            ) if fp.default_expr.is_valid() else ParamExprId.INVALID
            a_new.append(
                FnParamSpec(
                    fp.name_sym,
                    nt,
                    fp.convention,
                    fp.passing,
                    fp.has_default,
                    nd,
                )
            )
        var new_meta_idx = meta_idx
        if type_arena.has_fn_metadata(meta_idx):
            var fm = type_arena.fn_metadata(meta_idx)
            var new_err = repl.replace_type(
                fm.error_type, expr_store, type_arena, origin_arena, diag
            ) if fm.error_type.is_valid() else fm.error_type
            var new_cap = fm.capture_origins
            if not fm.capture_origins.is_empty():
                var cap_list = List[ParamExprId]()
                var cv = type_arena.param_slice_view(fm.capture_origins)
                for i in range(len(cv)):
                    cap_list.append(cv[i])
                var cap_new = List[ParamExprId](capacity=len(cap_list))
                for i in range(len(cap_list)):
                    cap_new.append(
                        repl.replace_expr(
                            cap_list[i],
                            expr_store,
                            type_arena,
                            origin_arena,
                            diag,
                        )
                    )
                new_cap = type_arena.intern_param_slice(ImmSpan(cap_new))
            var new_aa = fm.arg_attrs_span
            if not fm.arg_attrs_span.is_empty():
                var aa_list = List[ParamExprId]()
                var aav = type_arena.param_slice_view(fm.arg_attrs_span)
                for i in range(len(aav)):
                    aa_list.append(aav[i])
                var aa_new = List[ParamExprId](capacity=len(aa_list))
                for i in range(len(aa_list)):
                    aa_new.append(
                        repl.replace_expr(
                            aa_list[i],
                            expr_store,
                            type_arena,
                            origin_arena,
                            diag,
                        )
                    )
                new_aa = type_arena.intern_param_slice(ImmSpan(aa_new))
            var new_acc = fm.access_sets
            if not fm.access_sets.is_empty():
                var acc_v = type_arena.access_set_view(fm.access_sets)
                var acc_snap = List[OriginAccessSetEntry](capacity=len(acc_v))
                for i in range(len(acc_v)):
                    acc_snap.append(acc_v[i])
                var acc_new = List[OriginAccessSetEntry](capacity=len(acc_snap))
                for i in range(len(acc_snap)):
                    var ent = acc_snap[i]
                    var nroot = ent.root
                    if case .origin_param(ro) = ent.root:
                        nroot = OriginAccessRoot.origin_param(
                            repl.replace_origin(
                                ro,
                                expr_store,
                                type_arena,
                                origin_arena,
                                diag,
                            )
                        )
                    var ao_v = type_arena.access_origin_view(ent.allowed)
                    var ao_snap = List[OriginId](capacity=len(ao_v))
                    for j in range(len(ao_v)):
                        ao_snap.append(ao_v[j])
                    var ao_new = List[OriginId](capacity=len(ao_snap))
                    for j in range(len(ao_snap)):
                        ao_new.append(
                            repl.replace_origin(
                                ao_snap[j],
                                expr_store,
                                type_arena,
                                origin_arena,
                                diag,
                            )
                        )
                    acc_new.append(
                        OriginAccessSetEntry(
                            nroot,
                            type_arena.intern_access_origins(ImmSpan(ao_new)),
                        )
                    )
                new_acc = type_arena.intern_access_sets(ImmSpan(acc_new))
            new_meta_idx = type_arena.intern_fn_metadata(
                FnMetadata(
                    fm.is_raising,
                    new_err,
                    fm.is_comptime_only,
                    fm.is_static,
                    fm.is_implicit,
                    fm.is_c_abi,
                    fm.is_thin,
                    fm.is_async,
                    fm.num_implicit_origin_decls,
                    new_cap,
                    fm.defines_interior_origins,
                    fm.named_out_arg_idx,
                    fm.allow_legacy_any_origin_fields,
                    new_aa,
                    fm.nested_origin_access,
                    new_acc,
                )
            )
        return type_arena.intern(
            TypeKind.fn_type(
                type_arena.intern_fn_param_slice(ImmSpan(p_new)),
                type_arena.intern_fn_param_slice(ImmSpan(a_new)),
                nr,
                new_meta_idx,
            )
        )
    return repl.replace_type(fn_tid, expr_store, type_arena, origin_arena, diag)


@fieldwise_init
struct ImplicitParamManager(Copyable, Deinitable):
    """Synthesizes `ParamPassingMode.implicit_auto` slots for `_`/`...` holes (04 §2.3).
    """

    var implicit_param_decls: List[DeclId]
    var implicit_param_specs: List[M3FnParamSpec]

    @staticmethod
    def empty() -> Self:
        return Self(List[DeclId](), List[M3FnParamSpec]())

    def declare_implicit_param(
        mut self,
        name_sym: UInt32,
        type_id: TypeId,
        is_prepend_infer_only: Bool,
    ) -> UInt32:
        var idx = UInt32(len(self.implicit_param_specs))
        var mode = (
            ParamPassingMode.infer_only if is_prepend_infer_only else ParamPassingMode.implicit_auto
        )
        self.implicit_param_specs.append(
            M3FnParamSpec(
                FnParamSpec(
                    name_sym,
                    type_id,
                    ArgConvention.comptime_param,
                    mode.to_passing_kind(),
                    False,
                    ParamExprId.INVALID,
                ),
                mode,
            )
        )
        return idx


@fieldwise_init
struct GeneratorPartialState(Copyable, Deinitable):
    """Tracks staged partial specialization of `GeneratorType` (`NestedDeps[_]`, `TwoDepsRev[5, _]`, `Nested3[5, _, _][7, _]`).
    """

    var generator_decl: DeclId
    var body_tid: TypeId
    var param_specs: List[M3FnParamSpec]
    var explicitly_unbound: List[Bool]
    var generator_fixed_values: Dict[UInt32, PValue]
    var generator_quoted_slots: Set[UInt32]
    var generator_symbolic_defaults: Dict[UInt32, ParamExprId]
    var deferred_constraints: List[ConstraintId]


def _expr_has_unbound_at_depth(
    pid: ParamExprId,
    target_depth: UInt16,
    expr_store: ParamExprStore,
    type_arena: TypeArena,
    origin_arena: OriginArena,
    constraint_arena: ConstraintArena,
) -> Bool:
    if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
        return False
    var work = List[Tuple[UInt8, UInt16, UInt32]]()
    var seen = Set[Tuple[UInt8, UInt16, UInt32]]()
    work.append((UInt8(0), target_depth, pid.raw))

    while len(work) > 0:
        var item = work.pop()
        var k = item[0]
        var d_cur = item[1]
        var raw_id = item[2]
        if item in seen:
            continue
        seen.add(item)

        if k == 0:
            var cur = ParamExprId(raw_id)
            if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
                continue
            match expr_store.nodes[Int(cur.raw)]:
                case .param_index_ref(d, _, ptid):
                    if d == d_cur:
                        return True
                    work.append((UInt8(1), d_cur, ptid.raw))
                case .param_decl_ref(_, ptid):
                    work.append((UInt8(1), d_cur, ptid.raw))
                case .quote_node(inner):
                    work.append((UInt8(0), d_cur + 1, inner.raw))
                case .value(pv):
                    match pv:
                        case .type_val(tid) | .int_val(_, tid) | .bigint_val(
                            _, _, tid
                        ) | .float_val(_, tid) | .mem_ref_val(
                            _, tid
                        ) | .singleton_val(
                            tid
                        ):
                            work.append((UInt8(1), d_cur, tid.raw))
                        case .origin_val(oid):
                            work.append((UInt8(2), d_cur, oid.raw))
                        case .symbolic_param_expr(se):
                            work.append((UInt8(0), d_cur, se.raw))
                        case .origin_set_val(ss):
                            var elems = origin_arena.snapshot_origin_set(ss)
                            for i in range(len(elems)):
                                work.append(
                                    (UInt8(2), d_cur, elems[i].origin.raw)
                                )
                                if case .parametric(pe) = elems[i].mutability:
                                    work.append((UInt8(0), d_cur, pe.raw))
                        case .ref_pack_val(ss, oid):
                            work.append((UInt8(2), d_cur, oid.raw))
                            var elems = origin_arena.snapshot_origin_set(ss)
                            for i in range(len(elems)):
                                work.append(
                                    (UInt8(2), d_cur, elems[i].origin.raw)
                                )
                                if case .parametric(pe) = elems[i].mutability:
                                    work.append((UInt8(0), d_cur, pe.raw))
                        case .param_list_val(tid, ss) | .struct_val(
                            tid, ss
                        ) | .enum_val(tid, _, ss) | .simd_val(ss, tid):
                            work.append((UInt8(1), d_cur, tid.raw))
                            var args = expr_store._snapshot_args(ss)
                            for i in range(len(args)):
                                work.append((UInt8(0), d_cur, args[i].raw))
                        case .generator_val(_, ss):
                            var args = expr_store._snapshot_args(ss)
                            for i in range(len(args)):
                                work.append((UInt8(0), d_cur, args[i].raw))
                        case _:
                            pass
                case .param_op(_, span, rtid):
                    work.append((UInt8(1), d_cur, rtid.raw))
                    var args = expr_store._snapshot_args(span)
                    for i in range(len(args)):
                        work.append((UInt8(0), d_cur, args[i].raw))
                case .param_identical(span):
                    var args = expr_store._snapshot_args(span)
                    for i in range(len(args)):
                        work.append((UInt8(0), d_cur, args[i].raw))
                case .apply(fe, span, rtid):
                    work.append((UInt8(0), d_cur, fe.raw))
                    work.append((UInt8(1), d_cur, rtid.raw))
                    var args = expr_store._snapshot_args(span)
                    for i in range(len(args)):
                        work.append((UInt8(0), d_cur, args[i].raw))
                case .type_conforms_to_trait(te, _) | .upcast(
                    te, _
                ) | .downcast(te, _) | .is_refined_type(
                    te, _
                ) | .origin_set_union(
                    te
                ) | .unpacked(
                    te
                ):
                    work.append((UInt8(0), d_cur, te.raw))
                case .type_param(t0, t1):
                    work.append((UInt8(1), d_cur, t0.raw))
                    work.append((UInt8(1), d_cur, t1.raw))
                case .origin_eq(oa, ob):
                    work.append((UInt8(2), d_cur, oa.raw))
                    work.append((UInt8(2), d_cur, ob.raw))
                case .struct_extract(b, _, rtid) | .struct_extract_named(
                    b, _, rtid
                ) | .get_witness(b, _, _, rtid):
                    work.append((UInt8(0), d_cur, b.raw))
                    work.append((UInt8(1), d_cur, rtid.raw))
                case .reflect_query(_, b, _, aux_e, rtid):
                    work.append((UInt8(0), d_cur, b.raw))
                    if aux_e.is_valid():
                        work.append((UInt8(0), d_cur, aux_e.raw))
                    work.append((UInt8(1), d_cur, rtid.raw))
                case .bind_params(fe, aspan, bspan):
                    work.append((UInt8(0), d_cur, fe.raw))
                    var aargs = expr_store._snapshot_args(aspan)
                    for i in range(len(aargs)):
                        work.append((UInt8(0), d_cur, aargs[i].raw))
                    var bargs = expr_store._snapshot_args(bspan)
                    for i in range(len(bargs)):
                        work.append((UInt8(0), d_cur, bargs[i].raw))
                case .param_list_size(le):
                    work.append((UInt8(0), d_cur, le.raw))
                case .param_list_get(le, ie, rtid):
                    work.append((UInt8(0), d_cur, le.raw))
                    work.append((UInt8(0), d_cur, ie.raw))
                    work.append((UInt8(1), d_cur, rtid.raw))
                case .param_list_tabulate(ce, me, rtid):
                    var md = (
                        d_cur + 1 if me
                        in expr_store.inline_generator_exprs else d_cur
                    )
                    work.append((UInt8(0), d_cur, ce.raw))
                    work.append((UInt8(0), md, me.raw))
                    work.append((UInt8(1), d_cur, rtid.raw))
                case .param_list_reduce(le, ie, me, rtid):
                    var md = (
                        d_cur + 1 if me
                        in expr_store.inline_generator_exprs else d_cur
                    )
                    work.append((UInt8(0), d_cur, le.raw))
                    work.append((UInt8(0), d_cur, ie.raw))
                    work.append((UInt8(0), md, me.raw))
                    work.append((UInt8(1), d_cur, rtid.raw))
                case .param_list_concat(span, rtid):
                    work.append((UInt8(1), d_cur, rtid.raw))
                    var args = expr_store._snapshot_args(span)
                    for i in range(len(args)):
                        work.append((UInt8(0), d_cur, args[i].raw))

        elif k == 1:
            var cur = TypeId(raw_id)
            if not cur.is_valid() or Int(cur.raw) >= Int(type_arena.count()):
                continue
            match type_arena.get(cur).kind:
                case .param_index_type(d, _):
                    if d == d_cur:
                        return True
                case .struct_type(_, ps) | .fn_literal(_, ps):
                    var pv = type_arena.param_slice_view(ps)
                    for i in range(len(pv)):
                        work.append((UInt8(0), d_cur, pv[i].raw))
                case .tuple_type(ts):
                    var tv = type_arena.type_slice_view(ts)
                    for i in range(len(tv)):
                        work.append((UInt8(1), d_cur, tv[i].raw))
                case .some_trait(inner) | .meta_type(inner) | .param_list_type(
                    inner
                ) | .pointer_type(inner, _, _):
                    work.append((UInt8(1), d_cur, inner.raw))
                case .ref_type(inner, oid, _):
                    work.append((UInt8(1), d_cur, inner.raw))
                    work.append((UInt8(2), d_cur, oid.raw))
                case .ref_pack(pe, oid, _):
                    work.append((UInt8(0), d_cur, pe.raw))
                    work.append((UInt8(2), d_cur, oid.raw))
                case .fn_type(ps, aspan, rtid, meta_idx):
                    var nd = d_cur + 1
                    work.append((UInt8(1), nd, rtid.raw))
                    var pv = type_arena.fn_param_slice_view(ps)
                    for i in range(len(pv)):
                        work.append((UInt8(1), nd, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append((UInt8(0), nd, pv[i].default_expr.raw))
                    var av = type_arena.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(1), nd, av[i].type_id.raw))
                        if av[i].default_expr.is_valid():
                            work.append((UInt8(0), nd, av[i].default_expr.raw))
                    if type_arena.has_fn_metadata(meta_idx):
                        var fm = type_arena.fn_metadata(meta_idx)
                        if fm.error_type.is_valid():
                            work.append((UInt8(1), nd, fm.error_type.raw))
                        if not fm.capture_origins.is_empty():
                            var cv = type_arena.param_slice_view(
                                fm.capture_origins
                            )
                            for i in range(len(cv)):
                                work.append((UInt8(0), nd, cv[i].raw))
                        if not fm.arg_attrs_span.is_empty():
                            var av2 = type_arena.param_slice_view(
                                fm.arg_attrs_span
                            )
                            for i in range(len(av2)):
                                work.append((UInt8(0), nd, av2[i].raw))
                case .generator_type(ps, btid, cspan):
                    var nd = d_cur + 1
                    work.append((UInt8(1), nd, btid.raw))
                    var pv = type_arena.fn_param_slice_view(ps)
                    for i in range(len(pv)):
                        work.append((UInt8(1), nd, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append((UInt8(0), nd, pv[i].default_expr.raw))
                    var cv = type_arena.constraint_slice_view(cspan)
                    for i in range(len(cv)):
                        if constraint_arena.is_valid_id(cv[i]):
                            var prop = constraint_arena.get(cv[i]).proposition
                            work.append((UInt8(0), nd, prop.raw))
                case .type_signature(ps):
                    var nd = d_cur + 1
                    var pv = type_arena.fn_param_slice_view(ps)
                    for i in range(len(pv)):
                        work.append((UInt8(1), nd, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append((UInt8(0), nd, pv[i].default_expr.raw))
                case .func_gen_type_builder(e0, e1, e2, e3, e4, e5):
                    var nd = d_cur + 1
                    work.append((UInt8(0), nd, e0.raw))
                    work.append((UInt8(0), nd, e1.raw))
                    work.append((UInt8(0), nd, e2.raw))
                    work.append((UInt8(0), nd, e3.raw))
                    work.append((UInt8(0), nd, e4.raw))
                    work.append((UInt8(0), nd, e5.raw))
                case .type_projection(bt, _, ae):
                    work.append((UInt8(1), d_cur, bt.raw))
                    if ae.is_valid():
                        work.append((UInt8(0), d_cur, ae.raw))
                case .kgen_struct_type(e0, e1, e2, _):
                    if e0.is_valid():
                        work.append((UInt8(0), d_cur, e0.raw))
                    if e1.is_valid():
                        work.append((UInt8(0), d_cur, e1.raw))
                    if e2.is_valid():
                        work.append((UInt8(0), d_cur, e2.raw))
                case .simd_type(de, se):
                    work.append((UInt8(0), d_cur, de.raw))
                    work.append((UInt8(0), d_cur, se.raw))
                case .origin_type(m):
                    if case .parametric(pe) = m:
                        work.append((UInt8(0), d_cur, pe.raw))
                case .variant_type(e) | .untagged_union_type(
                    e
                ) | .pop_union_type(e):
                    work.append((UInt8(0), d_cur, e.raw))
                case .pop_array_type(se, et):
                    work.append((UInt8(0), d_cur, se.raw))
                    work.append((UInt8(1), d_cur, et.raw))
                case _:
                    pass

        elif k == 2:
            var cur = OriginId(raw_id)
            if not cur.is_valid() or Int(cur.raw) >= Int(origin_arena.count()):
                continue
            if case .parametric(pe) = origin_arena.mutability_of(cur):
                work.append((UInt8(0), d_cur, pe.raw))
            match origin_arena.get(cur):
                case .param_index_ref(d, _, _):
                    if d == d_cur:
                        return True
                case .origin_mut_cast(_, inner):
                    work.append((UInt8(2), d_cur, inner.raw))
                case .origin_subtree(b, _) | .origin_field(
                    b, _, _, _
                ) | .interior_origin(b, _, _):
                    work.append((UInt8(2), d_cur, b.raw))
                case .origin_element(b, idx_pe, _):
                    work.append((UInt8(2), d_cur, b.raw))
                    if idx_pe.is_valid():
                        work.append((UInt8(0), d_cur, idx_pe.raw))
                case .witness_origin(bt, _, _, _):
                    if bt.is_valid():
                        work.append((UInt8(1), d_cur, bt.raw))
                case .origin_union(span, _):
                    var members = origin_arena.snapshot_union_ids(span)
                    for i in range(len(members)):
                        work.append((UInt8(2), d_cur, members[i].raw))
                case _:
                    pass
    return False


def specialize_generator_staged(
    state: GeneratorPartialState,
    args: ImmSpan[ParamExprId, _],
    binding_mode: ParamBindingMode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut constraint_arena: ConstraintArena,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[EvalResult, Optional[GeneratorPartialState]]:
    """Staged partial/concrete specialization of GeneratorType (04 §2.3) with shrink-on-specialization at depth=0.
    """
    var empty_inliner = ApplyInlinerMemo()
    return specialize_generator_staged(
        state,
        args,
        binding_mode,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        constraint_arena,
        empty_inliner,
        diag,
        span,
    )


def specialize_generator_staged(
    state: GeneratorPartialState,
    args: ImmSpan[ParamExprId, _],
    binding_mode: ParamBindingMode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut constraint_arena: ConstraintArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Tuple[EvalResult, Optional[GeneratorPartialState]]:
    """Staged partial/concrete specialization of GeneratorType (04 §2.3) with ApplyInlinerMemo threading.
    """
    var n_slots = len(state.param_specs)
    var slot_bindings = List[ParamExprId](capacity=n_slots)
    var next_unbound = List[Bool](capacity=n_slots)
    var is_omitted_default = List[Bool](capacity=n_slots)

    var arg_pos = 0
    for i in range(n_slots):
        if arg_pos < len(args):
            var a = args[arg_pos]
            arg_pos += 1
            if a.is_valid():
                slot_bindings.append(a)
                next_unbound.append(False)
                is_omitted_default.append(False)
            else:
                slot_bindings.append(ParamExprId.INVALID)
                next_unbound.append(True)
                is_omitted_default.append(False)
        else:
            var spec = state.param_specs[i].base
            if (
                binding_mode != ParamBindingMode.with_ellipsis
                and spec.has_default
                and spec.default_expr.is_valid()
            ):
                slot_bindings.append(ParamExprId.INVALID)
                next_unbound.append(False)
                is_omitted_default.append(True)
            else:
                slot_bindings.append(ParamExprId.INVALID)
                next_unbound.append(True)
                is_omitted_default.append(False)

    var any_unbound = False
    for i in range(n_slots):
        if next_unbound[i]:
            any_unbound = True
            break

    # Step B: Fixpoint resolve defaulted slots
    var local_map = Dict[UInt16, ParamExprId]()
    for _ in range(n_slots + 1):
        var progress = False
        for i in range(n_slots):
            if not is_omitted_default[i]:
                continue
            var def_e = state.param_specs[i].base.default_expr
            var repl_b = IndexParameterReplacer.partial_with_locals(
                ImmSpan(slot_bindings), local_map
            )
            var eval_def = repl_b.replace_expr(
                def_e,
                expr_store,
                type_arena,
                origin_arena,
                constraint_arena,
                diag,
                span,
            )
            if not _expr_has_unbound_at_depth(
                eval_def,
                0,
                expr_store,
                type_arena,
                origin_arena,
                constraint_arena,
            ):
                var repl_caller = IndexParameterReplacer.full(
                    ImmSpan(slot_bindings)
                )
                var caller_def = repl_caller.replace_expr(
                    def_e,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                    diag,
                    span,
                )
                var ev = eval_param_expr_with_inliner(
                    caller_def,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error=True,
                )
                if ev.kind == EvalOutcomeKind.error_poisoned:
                    return (ev^, None)
                slot_bindings[i] = _pvalue_to_param_expr(expr_store, ev.value)
                is_omitted_default[i] = False
                _ = local_map.pop(UInt16(i), default=ParamExprId.INVALID)
                progress = True
            else:
                var prev_opt = local_map.find(UInt16(i))
                if not prev_opt or prev_opt.value() != eval_def:
                    local_map[UInt16(i)] = eval_def
                    progress = True
        if not progress:
            break

    for i in range(n_slots):
        if is_omitted_default[i] and not (UInt16(i) in local_map):
            next_unbound[i] = True
            any_unbound = True

    var step_repl = IndexParameterReplacer.partial_with_locals(
        ImmSpan(slot_bindings), local_map
    ) if any_unbound else IndexParameterReplacer.full(ImmSpan(slot_bindings))

    # Step C: Check / remap deferred constraints
    var still_deferred = List[ConstraintId]()
    for ci in range(len(state.deferred_constraints)):
        var cid = state.deferred_constraints[ci]
        if not constraint_arena.is_valid_id(cid):
            continue
        var cnode = constraint_arena.get(cid)
        var subst_prop = step_repl.replace_expr(
            cnode.proposition,
            expr_store,
            type_arena,
            origin_arena,
            constraint_arena,
            diag,
            cnode.loc,
        )
        if any_unbound and _expr_has_unbound_at_depth(
            subst_prop,
            0,
            expr_store,
            type_arena,
            origin_arena,
            constraint_arena,
        ):
            still_deferred.append(
                constraint_arena.intern(
                    subst_prop, cnode.else_message_sym, cnode.loc
                )
            )
        else:
            var check_prop = subst_prop
            if any_unbound:
                var repl_caller = IndexParameterReplacer.full(
                    ImmSpan(slot_bindings)
                )
                check_prop = repl_caller.replace_expr(
                    cnode.proposition,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                    diag,
                    cnode.loc,
                )
            var prop_ev = eval_param_expr_with_inliner(
                check_prop,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                cnode.loc,
                emit_div_zero_error=True,
            )
            if prop_ev.kind == EvalOutcomeKind.error_poisoned:
                return (prop_ev^, None)
            var pv_chk = prove_bool_expr(
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                prop_ev.value,
            )
            if pv_chk == TriBool.no:
                var did = ctx._emit_diag(
                    diag,
                    "where-violated",
                    span,
                    "where constraint failed during generator specialization",
                )
                return (EvalResult.failed(did), None)
            elif pv_chk == TriBool.unknown and any_unbound:
                still_deferred.append(
                    constraint_arena.intern(
                        subst_prop, cnode.else_message_sym, cnode.loc
                    )
                )

    if any_unbound:
        var next_body = step_repl.replace_type(
            state.body_tid,
            expr_store,
            type_arena,
            origin_arena,
            constraint_arena,
            diag,
            span,
        )
        var remaining_specs = List[FnParamSpec]()
        var next_m3_specs = List[M3FnParamSpec]()
        var next_explicit_unbound = List[Bool]()
        for i in range(n_slots):
            if next_unbound[i]:
                var fp = state.param_specs[i].base
                var new_ptid = step_repl.replace_type(
                    fp.type_id,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                    diag,
                    span,
                )
                var new_def = step_repl.replace_expr(
                    fp.default_expr,
                    expr_store,
                    type_arena,
                    origin_arena,
                    constraint_arena,
                    diag,
                    span,
                ) if fp.default_expr.is_valid() else ParamExprId.INVALID
                var new_fp = FnParamSpec(
                    fp.name_sym,
                    new_ptid,
                    fp.convention,
                    fp.passing,
                    fp.has_default,
                    new_def,
                )
                remaining_specs.append(new_fp)
                next_m3_specs.append(
                    M3FnParamSpec(new_fp, state.param_specs[i].passing_mode)
                )
                next_explicit_unbound.append(True)
        var gen_tid = type_arena.intern(
            TypeKind.generator_type(
                type_arena.intern_fn_param_slice(ImmSpan(remaining_specs)),
                next_body,
                type_arena.intern_constraint_slice(ImmSpan(still_deferred)),
            )
        )
        var next_state = GeneratorPartialState(
            state.generator_decl,
            next_body,
            next_m3_specs^,
            next_explicit_unbound^,
            Dict[UInt32, PValue](),
            Set[UInt32](),
            Dict[UInt32, ParamExprId](),
            still_deferred^,
        )
        return (EvalResult.ok(PValue.type_val(gen_tid)), next_state^)

    var concrete_tid = step_repl.replace_type(
        state.body_tid,
        expr_store,
        type_arena,
        origin_arena,
        constraint_arena,
        diag,
        span,
    )
    return (EvalResult.ok(PValue.type_val(concrete_tid)), None)


def resolve_partial_member_alias(
    outer_decl: DeclId,
    outer_param_decls: ImmSpan[DeclId, _],
    outer_bound_exprs: ImmSpan[ParamExprId, _],
    member_name_sym: UInt32,
    member_body_expr: ParamExprId,
    member_is_param_access: Bool,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut diag: DiagnosticEngine,
    interner: StringInterner,
    span: FileSpan,
) -> EvalResult:
    """Resolves `Outer[bound_subset].M` (`T2-E2` / `Outer2[Int].M`) without discarding bound params.
    """
    var outer_name = String(interner.resolve_ref(outer_decl.raw))
    var member_name = String(interner.resolve_ref(member_name_sym))
    if member_is_param_access:
        var did = ctx._emit_diag(
            diag,
            "unbound-member-param",
            span,
            String("'", member_name, "' refers to an unbound parameter"),
        )
        return EvalResult.failed(did)

    # Walk member_body_expr DAG for unbound outer ParamDeclRef / ParamIndexRef(depth=1)
    var unbound_outer_decls = Set[DeclId]()
    var bound_map = Dict[DeclId, ParamExprId]()
    for i in range(len(outer_param_decls)):
        if i < len(outer_bound_exprs) and outer_bound_exprs[i].is_valid():
            bound_map[outer_param_decls[i]] = outer_bound_exprs[i]
        else:
            unbound_outer_decls.add(outer_param_decls[i])

    var stack: List[ParamExprId] = [member_body_expr]
    var seen = Set[ParamExprId]()
    while len(stack) > 0:
        var cur = stack.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= len(expr_store.nodes)
            or cur in seen
        ):
            continue
        seen.add(cur)
        match expr_store.nodes[Int(cur.raw)]:
            case .param_decl_ref(pd, _):
                if pd in unbound_outer_decls:
                    var did = ctx._emit_diag(
                        diag,
                        "param-unbound-member-alias",
                        span,
                        String(
                            "cannot access comptime member '",
                            member_name,
                            "' with unbound parameter '",
                            outer_name,
                            "'",
                        ),
                    )
                    return EvalResult.failed(did)
            case .param_index_ref(d, idx, _):
                if d == 1 and Int(idx) < len(outer_param_decls):
                    if outer_param_decls[Int(idx)] in unbound_outer_decls:
                        var did = ctx._emit_diag(
                            diag,
                            "param-unbound-member-alias",
                            span,
                            String(
                                "cannot access comptime member '",
                                member_name,
                                "' with unbound parameter",
                            ),
                        )
                        return EvalResult.failed(did)
            case .param_op(_, args_span, _):
                var args = expr_store._snapshot_args(args_span)
                for i in range(len(args)):
                    stack.append(args[i])
            case .apply(fe, args_span, _):
                stack.append(fe)
                var args = expr_store._snapshot_args(args_span)
                for i in range(len(args)):
                    stack.append(args[i])
            case .quote_node(inner):
                stack.append(inner)
            case _:
                pass

    # Substitute outer bound parameters cleanly preserving Self.T = Int
    var bindings = List[ParamExprId](capacity=len(outer_param_decls))
    for i in range(len(outer_param_decls)):
        if i < len(outer_bound_exprs):
            bindings.append(outer_bound_exprs[i])
        else:
            bindings.append(ParamExprId.INVALID)
    var repl = IndexParameterReplacer.full(ImmSpan(bindings))
    var sub_eid = repl.replace_expr(
        member_body_expr, expr_store, type_arena, origin_arena, diag, span
    )
    return eval_param_expr(
        sub_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        diag,
        span,
    )


def check_partial_member_alias_mismatch(
    expected_tid: TypeId,
    actual_tid: TypeId,
    outer_name: String,
    member_name: String,
    param_name: String,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[DiagId]:
    """Emits `[type-mismatch]` + `[compiler-limitation-partial-member-alias]` note when
    `Outer2[Int].M` fails unification against mismatched value (04 §1.2 / T2-E2).
    """
    var memo = Dict[UInt64, Bool]()
    if unify_types(
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        expected_tid,
        actual_tid,
        memo,
    ):
        return None
    var did = ctx._emit_diag(
        diag,
        "type-mismatch",
        span,
        String(
            "cannot convert value to '",
            outer_name,
            ".",
            member_name,
            "' (bound parameter '",
            param_name,
            "' mismatch)",
        ),
    )
    diag.add_note(
        did,
        span,
        String(
            (
                "[compiler-limitation-partial-member-alias] Mojo 1.3 may"
                " silently override '"
            ),
            outer_name,
            ".",
            member_name,
            "'; write '",
            outer_name,
            ".",
            member_name,
            "[...]' to force explicit specialization",
        ),
    )
    return did


def is_float_type_id(
    type_arena: TypeArena, interner: StringInterner, tid: TypeId
) -> Bool:
    """Type-aware float predicate (M1 Caveat #1): catches symbolic float refs & canonical tags 3..8.
    """
    var ctid = type_arena.resolve_canonical(tid)
    if not ctid.is_valid() or Int(ctid.raw) >= Int(type_arena.count()):
        return False
    match type_arena.get(ctid).kind:
        case .pop_float_literal_type():
            return True
        case .mlir_opaque_type(sym):
            var s = String(interner.resolve_ref(sym))
            return (
                s == "bf16"
                or s == "f16"
                or s == "f32"
                or s == "f64"
                or s == "f80"
                or s == "f128"
            )
        case _:
            return False


def _add_bigint_limbs(
    a_limbs: ImmSpan[UInt32, _],
    b_limbs: ImmSpan[UInt32, _],
) -> List[UInt32]:
    var n = len(a_limbs) if len(a_limbs) >= len(b_limbs) else len(b_limbs)
    var out = List[UInt32](capacity=n + 1)
    var carry: UInt64 = 0
    for i in range(n):
        var av = UInt64(a_limbs[i]) if i < len(a_limbs) else UInt64(0)
        var bv = UInt64(b_limbs[i]) if i < len(b_limbs) else UInt64(0)
        var s = av + bv + carry
        out.append(UInt32(s & 0xFFFF_FFFF))
        carry = s >> 32
    if carry > 0:
        out.append(UInt32(carry))
    return out^


def _cmp_bigint_abs(
    a_limbs: ImmSpan[UInt32, _],
    b_limbs: ImmSpan[UInt32, _],
) -> Int:
    var la = len(a_limbs)
    while la > 0 and a_limbs[la - 1] == 0:
        la -= 1
    var lb = len(b_limbs)
    while lb > 0 and b_limbs[lb - 1] == 0:
        lb -= 1
    if la != lb:
        return -1 if la < lb else 1
    for i in range(la - 1, -1, -1):
        if a_limbs[i] != b_limbs[i]:
            return -1 if a_limbs[i] < b_limbs[i] else 1
    return 0


def _sub_bigint_abs(
    a_limbs: ImmSpan[UInt32, _],
    b_limbs: ImmSpan[UInt32, _],
) -> List[UInt32]:
    """Assumes |a| >= |b|."""
    var out = List[UInt32](capacity=len(a_limbs))
    var borrow: Int64 = 0
    for i in range(len(a_limbs)):
        var av = Int64(a_limbs[i])
        var bv = Int64(b_limbs[i]) if i < len(b_limbs) else Int64(0)
        var diff = av - bv - borrow
        if diff < 0:
            diff += Int64(1) << 32
            borrow = 1
        else:
            borrow = 0
        out.append(UInt32(diff))
    while len(out) > 1 and out[len(out) - 1] == 0:
        _ = out.pop()
    return out^


def _mul_bigint_limbs(
    a_limbs: ImmSpan[UInt32, _],
    b_limbs: ImmSpan[UInt32, _],
) -> List[UInt32]:
    if len(a_limbs) == 0 or len(b_limbs) == 0:
        return [UInt32(0)]
    var out = List[UInt32](length=len(a_limbs) + len(b_limbs), fill=UInt32(0))
    for i in range(len(a_limbs)):
        var carry: UInt64 = 0
        var av = UInt64(a_limbs[i])
        for j in range(len(b_limbs)):
            var prod = av * UInt64(b_limbs[j]) + UInt64(out[i + j]) + carry
            out[i + j] = UInt32(prod & 0xFFFF_FFFF)
            carry = prod >> 32
        out[i + len(b_limbs)] = UInt32(carry)
    while len(out) > 1 and out[len(out) - 1] == 0:
        _ = out.pop()
    return out^


def fold_bigint_op(
    op: ParamOpCode,
    a_span: SliceSpan,
    a_neg: Bool,
    b_span: SliceSpan,
    b_neg: Bool,
    result_tid: TypeId,
    mut expr_store: ParamExprStore,
) -> Optional[PValue]:
    """Folds multi-limb UInt32 bigint_val arithmetic (M1 Caveat #1)."""
    var al = expr_store.bigint_limbs_view(a_span)
    var bl = expr_store.bigint_limbs_view(b_span)
    if op == ParamOpCode.add or op == ParamOpCode.add_no_wrap:
        if a_neg == b_neg:
            var sum_l = _add_bigint_limbs(al, bl)
            return PValue.bigint_val(
                expr_store.push_bigint_limbs(ImmSpan(sum_l)), a_neg, result_tid
            )
        var c = _cmp_bigint_abs(al, bl)
        if c == 0:
            var z: List[UInt32] = [UInt32(0)]
            return PValue.bigint_val(
                expr_store.push_bigint_limbs(ImmSpan(z)), False, result_tid
            )
        if c > 0:
            var d = _sub_bigint_abs(al, bl)
            return PValue.bigint_val(
                expr_store.push_bigint_limbs(ImmSpan(d)), a_neg, result_tid
            )
        var d = _sub_bigint_abs(bl, al)
        return PValue.bigint_val(
            expr_store.push_bigint_limbs(ImmSpan(d)), b_neg, result_tid
        )
    if op == ParamOpCode.sub or op == ParamOpCode.sub_no_wrap:
        return fold_bigint_op(
            ParamOpCode.add,
            a_span,
            a_neg,
            b_span,
            not b_neg,
            result_tid,
            expr_store,
        )
    if op == ParamOpCode.mul or op == ParamOpCode.mul_no_wrap:
        var prod_l = _mul_bigint_limbs(al, bl)
        var is_zero = len(prod_l) == 1 and prod_l[0] == 0
        return PValue.bigint_val(
            expr_store.push_bigint_limbs(ImmSpan(prod_l)),
            (a_neg != b_neg) and not is_zero,
            result_tid,
        )
    if op == ParamOpCode.eq:
        var c = _cmp_bigint_abs(al, bl)
        if c != 0:
            return PValue.bool_val(False)
        var zero_a = len(al) == 1 and al[0] == 0
        return PValue.bool_val(True if zero_a else (a_neg == b_neg))
    if (
        op == ParamOpCode.lt
        or op == ParamOpCode.le
        or op == ParamOpCode.gt
        or op == ParamOpCode.ge
        or op == ParamOpCode.lt_u
        or op == ParamOpCode.le_u
        or op == ParamOpCode.gt_u
        or op == ParamOpCode.ge_u
    ):
        var cmp_s: Int
        if a_neg != b_neg:
            var both_zero = (len(al) == 1 and al[0] == 0) and (
                len(bl) == 1 and bl[0] == 0
            )
            cmp_s = 0 if both_zero else (-1 if a_neg else 1)
        else:
            var ac = _cmp_bigint_abs(al, bl)
            cmp_s = -ac if a_neg else ac
        if op == ParamOpCode.lt or op == ParamOpCode.lt_u:
            return PValue.bool_val(cmp_s < 0)
        if op == ParamOpCode.le or op == ParamOpCode.le_u:
            return PValue.bool_val(cmp_s <= 0)
        if op == ParamOpCode.gt or op == ParamOpCode.gt_u:
            return PValue.bool_val(cmp_s > 0)
        return PValue.bool_val(cmp_s >= 0)
    return None


def _eval_rebind_op(
    arg_pv: PValue,
    result_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    """M2 Caveat #2: handles ParamOpCode.rebind onto trait_intersection, trait_type, dtype_type, and mem_ref_val.
    """
    if case .error_pval(_) = arg_pv:
        return EvalResult.ok(arg_pv)
    var c_tid = type_arena.resolve_canonical(result_tid)
    if not c_tid.is_valid() or Int(c_tid.raw) >= Int(type_arena.count()):
        return EvalResult.ok(arg_pv)
    var rkind = type_arena.get(c_tid).kind

    if case .mem_ref_val(blob_idx, _) = arg_pv:
        return EvalResult.ok(PValue.mem_ref_val(blob_idx, c_tid))

    match rkind:
        case .trait_type(tref):
            var arg_eid = _pvalue_to_param_expr(expr_store, arg_pv)
            var conf = ctx.assumptions.conforms_under_assumptions(
                arg_eid, tref, trait_arena
            )
            if conf == TriBool.yes:
                return EvalResult.ok(arg_pv)
            if conf == TriBool.no:
                var did = ctx._emit_diag(
                    diag,
                    "rebind-trait-violation",
                    span,
                    "rebind target trait conformance check failed",
                )
                return EvalResult.failed(did)
            var r_args: List[ParamExprId] = [arg_eid]
            var r_span = expr_store.push_args(ImmSpan(r_args))
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(
                        ParamExprNode.param_op(
                            ParamOpCode.rebind, r_span, c_tid
                        )
                    )
                )
            )
        case .trait_intersection(tspan):
            var arg_eid = _pvalue_to_param_expr(expr_store, arg_pv)
            var tview = type_arena.trait_ref_slice_view(tspan)
            var all_yes = True
            for i in range(len(tview)):
                var c = ctx.assumptions.conforms_under_assumptions(
                    arg_eid, tview[i], trait_arena
                )
                if c == TriBool.no:
                    var did = ctx._emit_diag(
                        diag,
                        "rebind-trait-violation",
                        span,
                        "rebind target trait_intersection conformance failed",
                    )
                    return EvalResult.failed(did)
                if c == TriBool.unknown:
                    all_yes = False
            if all_yes:
                return EvalResult.ok(arg_pv)
            var r_args: List[ParamExprId] = [arg_eid]
            var r_span = expr_store.push_args(ImmSpan(r_args))
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(
                        ParamExprNode.param_op(
                            ParamOpCode.rebind, r_span, c_tid
                        )
                    )
                )
            )
        case .dtype_type():
            if case .int_val(iv, _) = arg_pv:
                return EvalResult.ok(PValue.dtype_val(UInt16(iv)))
            return EvalResult.ok(arg_pv)
        case .mlir_int_type(_, _):
            if case .int_val(iv, _) = arg_pv:
                return EvalResult.ok(PValue.int_val(iv, c_tid))
            if case .dtype_val(dt) = arg_pv:
                return EvalResult.ok(PValue.int_val(Int64(dt), c_tid))
            return EvalResult.ok(arg_pv)
        case _:
            if case .float_val(bits, _) = arg_pv:
                return EvalResult.ok(PValue.float_val(bits, c_tid))
            if case .int_val(iv, _) = arg_pv:
                return EvalResult.ok(PValue.int_val(iv, c_tid))
            return EvalResult.ok(arg_pv)


def _is_simple_constant_param_expr(
    pid: ParamExprId, expr_store: ParamExprStore
) -> Bool:
    if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
        return False
    match expr_store.nodes[Int(pid.raw)]:
        case .value(pv):
            match pv:
                case .symbolic_param_expr(se):
                    return _is_simple_constant_param_expr(se, expr_store)
                case .error_pval(_):
                    return False
                case _:
                    return True
        case _:
            return False


def eval_param_expr(
    pid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
    emit_div_zero_error: Bool = False,
) -> EvalResult:
    """Stage-1 symbolic & concrete evaluator with MOCO-4110 stack-threaded EvalResult and DeferredBranchError.
    """
    var empty_inliner = ApplyInlinerMemo()
    return eval_param_expr_with_inliner(
        pid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        empty_inliner,
        diag,
        span,
        emit_div_zero_error,
    )


@inline(.never)
def _eval_pe_leaves_and_refs(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .value(pv):
            match pv:
                case .symbolic_param_expr(inner):
                    return eval_param_expr_with_inliner(
                        inner,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                case .type_val(tv):
                    var tr = _eval_type_id_if_needed(
                        tv,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                    if tr[1]:
                        return tr[1].value().copy()
                    return EvalResult.ok(PValue.type_val(tr[0]))
                case .singleton_val(tv):
                    var tr = _eval_type_id_if_needed(
                        tv,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                    if tr[1]:
                        return tr[1].value().copy()
                    return EvalResult.ok(PValue.singleton_val(tr[0]))
                case (
                    .struct_val(_, _)
                    | .enum_val(_, _, _)
                    | .param_list_val(_, _)
                    | .simd_val(_, _)
                    | .generator_val(_, _)
                ):
                    return _eval_composite_pvalue_if_needed(
                        pv,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                case _:
                    return EvalResult.ok(pv)

        case .param_decl_ref(decl_id, _):
            if case .some(bound) = ctx.lookup_decl(decl_id):
                return EvalResult.ok(bound)
            if case .some(fv) = ctx.assumptions.fixed_values.find(pid):
                return EvalResult.ok(fv)
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case .param_index_ref(_, _, _):
            if case .some(fv) = ctx.assumptions.fixed_values.find(pid):
                return EvalResult.ok(fv)
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case .quote_node(_):
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case .type_param(tv_tid, _):
            var tr = _eval_type_id_if_needed(
                tv_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr[1]:
                return tr[1].value().copy()
            return EvalResult.ok(PValue.type_val(tr[0]))

        case .unpacked(unp_in):
            var ur = eval_param_expr_with_inliner(
                unp_in,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if ur.kind == EvalOutcomeKind.error_poisoned:
                return ur^
            if case .param_list_val(_, _) = ur.value:
                return ur^
            var tv_u = TypeId.INVALID
            if case .type_val(t_u) = ur.value:
                tv_u = t_u
            elif case .singleton_val(t_u) = ur.value:
                tv_u = t_u
            if tv_u.is_valid():
                var tuc = type_arena.resolve_canonical(tv_u)
                if tuc.is_valid() and Int(tuc.raw) < Int(type_arena.count()):
                    if case .struct_type(_, st_psp_u) = type_arena.get(
                        tuc
                    ).kind:
                        var st_pv_u = type_arena.param_slice_view(st_psp_u)
                        for spi_u in range(len(st_pv_u) - 1, -1, -1):
                            var spe_u = st_pv_u[spi_u]
                            if spe_u.is_valid() and Int(spe_u.raw) < len(
                                expr_store.nodes
                            ):
                                if case .value(
                                    .param_list_val(et_u, lsp_u)
                                ) = expr_store.nodes[Int(spe_u.raw)]:
                                    return EvalResult.ok(
                                        PValue.param_list_val(et_u, lsp_u)
                                    )
            var new_u = _pvalue_to_param_expr(expr_store, ur.value)
            if new_u != unp_in:
                return EvalResult.ok(
                    PValue.symbolic_param_expr(
                        expr_store.intern(ParamExprNode.unpacked(new_u))
                    )
                )
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case _:
            return EvalResult.ok(PValue.symbolic_param_expr(pid))


@inline(.never)
def _eval_pe_apply(
    fn_e: ParamExprId,
    args_span: SliceSpan,
    res_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    var fr = eval_param_expr_with_inliner(
        fn_e,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if fr.kind == EvalOutcomeKind.error_poisoned:
        return fr^
    var raw_args = expr_store._snapshot_args(args_span)
    var evaled_args = List[ParamExprId](capacity=len(raw_args))
    for i in range(len(raw_args)):
        var ar = eval_param_expr_with_inliner(
            raw_args[i],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
        if ar.kind == EvalOutcomeKind.error_poisoned:
            return ar^
        evaled_args.append(_pvalue_to_param_expr(expr_store, ar.value))
    var gen_decl = DeclId.INVALID
    var bound_g_span = SliceSpan.EMPTY
    if case .generator_val(gd, gsp_a) = fr.value:
        gen_decl = gd
        bound_g_span = gsp_a
    elif case .symbolic_param_expr(se) = fr.value:
        if se.is_valid() and Int(se.raw) < len(expr_store.nodes):
            if case .param_decl_ref(gd, _) = expr_store.nodes[Int(se.raw)]:
                gen_decl = gd
    if gen_decl.is_valid() and (gen_decl in inliner.body_templates):
        var call_args = evaled_args.copy()
        if not bound_g_span.is_empty():
            var bg_args = expr_store._snapshot_args(bound_g_span)
            var merged_ca = List[ParamExprId](
                capacity=len(bg_args) + len(evaled_args)
            )
            var eai = 0
            for bgi in range(len(bg_args)):
                var is_bg_hole = not bg_args[bgi].is_valid()
                if not is_bg_hole and Int(bg_args[bgi].raw) < len(
                    expr_store.nodes
                ):
                    if case .value(.ellipsis_val()) = expr_store.nodes[
                        Int(bg_args[bgi].raw)
                    ]:
                        is_bg_hole = True
                if is_bg_hole and eai < len(evaled_args):
                    merged_ca.append(evaled_args[eai])
                    eai += 1
                else:
                    merged_ca.append(bg_args[bgi])
            while eai < len(evaled_args):
                merged_ca.append(evaled_args[eai])
                eai += 1
            call_args = merged_ca^
        if gen_decl in inliner.call_graph.recursive_sccs:
            var all_simple = True
            for i in range(len(call_args)):
                if not _is_simple_constant_param_expr(call_args[i], expr_store):
                    all_simple = False
                    break
            if not all_simple:
                var sym_span = expr_store.push_args(ImmSpan(call_args))
                var fn_sym = _pvalue_to_param_expr(expr_store, fr.value)
                return EvalResult.ok(
                    PValue.symbolic_param_expr(
                        expr_store.intern(
                            ParamExprNode.apply(fn_sym, sym_span, res_tid)
                        )
                    )
                )
        return inliner.inline_apply(
            gen_decl,
            ImmSpan(call_args),
            ctx,
            expr_store,
            type_arena,
            origin_arena,
            trait_arena,
            diag,
            span,
            emit_div_zero_error=emit_div_zero_error,
        )
    var out_span = expr_store.push_args(ImmSpan(evaled_args))
    var fn_out = _pvalue_to_param_expr(expr_store, fr.value)
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(ParamExprNode.apply(fn_out, out_span, res_tid))
        )
    )


@inline(.never)
def _eval_pe_struct_extract_and_ident(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .struct_extract(base_eid, field_idx, res_tid):
            var b_res = eval_param_expr_with_inliner(
                base_eid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if b_res.kind == EvalOutcomeKind.error_poisoned:
                return b_res^
            if field_idx == 0:
                match b_res.value:
                    case .dtype_val(dt):
                        return EvalResult.ok(PValue.int_val(Int64(dt), res_tid))
                    case .int_val(iv, _):
                        return EvalResult.ok(PValue.int_val(iv, res_tid))
                    case .bool_val(bv):
                        return EvalResult.ok(PValue.bool_val(bv))
                    case .float_val(fbits, _):
                        return EvalResult.ok(PValue.float_val(fbits, res_tid))
                    case .simd_val(fspan, _):
                        var fargs = expr_store._snapshot_args(fspan)
                        if len(fargs) == 1:
                            return eval_param_expr_with_inliner(
                                fargs[0],
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                inliner,
                                diag,
                                span,
                                emit_div_zero_error,
                            )
                    case _:
                        pass
                if case .some(fl_bits) = _unwrap_std_float_literal_struct(
                    b_res.value, type_arena, expr_store
                ):
                    return EvalResult.ok(PValue.float_val(fl_bits, res_tid))
            if case .struct_val(sv_tid_e, fspan) = b_res.value:
                if (
                    fspan.is_empty()
                    and field_idx == 0
                    and type_arena.is_std_address_space_type(sv_tid_e)
                ):
                    return EvalResult.ok(PValue.int_val(Int64(0), res_tid))
                var fargs = expr_store._snapshot_args(fspan)
                if Int(field_idx) < len(fargs):
                    return eval_param_expr_with_inliner(
                        fargs[Int(field_idx)],
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
            var r_eid = expr_store.intern(
                ParamExprNode.struct_extract(
                    _pvalue_to_param_expr(expr_store, b_res.value),
                    field_idx,
                    res_tid,
                )
            )
            return EvalResult.ok(PValue.symbolic_param_expr(r_eid))

        case .struct_extract_named(base_eid, field_sym, res_tid):
            var b_res = eval_param_expr_with_inliner(
                base_eid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if b_res.kind == EvalOutcomeKind.error_poisoned:
                return b_res^
            match b_res.value:
                case .dtype_val(dt):
                    return EvalResult.ok(PValue.int_val(Int64(dt), res_tid))
                case .int_val(iv, _):
                    return EvalResult.ok(PValue.int_val(iv, res_tid))
                case .bool_val(bv):
                    return EvalResult.ok(PValue.bool_val(bv))
                case .float_val(fbits, _):
                    return EvalResult.ok(PValue.float_val(fbits, res_tid))
                case .simd_val(fspan, _):
                    var fargs = expr_store._snapshot_args(fspan)
                    if len(fargs) == 1:
                        return eval_param_expr_with_inliner(
                            fargs[0],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            inliner,
                            diag,
                            span,
                            emit_div_zero_error,
                        )
                case _:
                    pass
            if case .some(fl_bits) = _unwrap_std_float_literal_struct(
                b_res.value, type_arena, expr_store
            ):
                return EvalResult.ok(PValue.float_val(fl_bits, res_tid))
            if case .struct_val(sv_tid_e, fspan) = b_res.value:
                if fspan.is_empty() and type_arena.is_std_address_space_type(
                    sv_tid_e
                ):
                    return EvalResult.ok(PValue.int_val(Int64(0), res_tid))
                var fargs = expr_store._snapshot_args(fspan)
                if len(fargs) == 1:
                    var fr = eval_param_expr_with_inliner(
                        fargs[0],
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                    if fr.kind == EvalOutcomeKind.error_poisoned:
                        return fr^
                    if case .dtype_val(dt) = fr.value:
                        return EvalResult.ok(PValue.int_val(Int64(dt), res_tid))
                    return fr^
            # Symbolic until multi-field field_sym is mapped to positional index via DeclBody
            var r_eid = expr_store.intern(
                ParamExprNode.struct_extract_named(
                    _pvalue_to_param_expr(expr_store, b_res.value),
                    field_sym,
                    res_tid,
                )
            )
            return EvalResult.ok(PValue.symbolic_param_expr(r_eid))

        case .param_identical(args_span):
            var args = expr_store._snapshot_args(args_span)
            var evaled = List[ParamExprId](capacity=len(args))
            for i in range(len(args)):
                var ar = eval_param_expr_with_inliner(
                    args[i],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if ar.kind == EvalOutcomeKind.error_poisoned:
                    return ar^
                evaled.append(_pvalue_to_param_expr(expr_store, ar.value))
            if len(evaled) == 2:
                var a0 = evaled[0]
                var a1 = evaled[1]
                if a0 == a1 or ctx.assumptions.are_identical_under_assumptions(
                    a0, a1
                ):
                    return EvalResult.ok(PValue.bool_val(True))
                if ctx.assumptions.is_negated_identical(a0, a1):
                    return EvalResult.ok(PValue.bool_val(False))
                if case .value(pv0) = expr_store.nodes[Int(a0.raw)]:
                    if case .value(pv1) = expr_store.nodes[Int(a1.raw)]:
                        if case .mem_ref_val(s0, t0) = pv0:
                            if case .mem_ref_val(s1, t1) = pv1:
                                if s0 == 0xFFFF_FFFF or s1 == 0xFFFF_FFFF:
                                    return EvalResult.ok(PValue.bool_val(False))
                                return EvalResult.ok(
                                    PValue.bool_val(s0 == s1 and t0 == t1)
                                )
                        if case .type_val(t0) = pv0:
                            if case .type_val(t1) = pv1:
                                var t0_c = t0
                                var t1_c = t1
                                var memo = Dict[UInt64, Bool]()
                                if unify_types(
                                    ctx,
                                    type_arena,
                                    expr_store,
                                    origin_arena,
                                    t0_c,
                                    t1_c,
                                    memo,
                                ):
                                    return EvalResult.ok(PValue.bool_val(True))
                                if _is_concrete_type_id_for_eq(
                                    t0_c, type_arena, expr_store, origin_arena
                                ) and _is_concrete_type_id_for_eq(
                                    t1_c, type_arena, expr_store, origin_arena
                                ):
                                    return EvalResult.ok(PValue.bool_val(False))
            var nspan = expr_store.push_args(ImmSpan(evaled))
            var folded = expr_store.fold_canon(
                ParamExprNode.param_identical(nspan)
            )
            if case .value(fpv) = expr_store.nodes[Int(folded.raw)]:
                return EvalResult.ok(fpv)
            return EvalResult.ok(PValue.symbolic_param_expr(folded))

        case _:
            return EvalResult.ok(PValue.symbolic_param_expr(pid))


@inline(.never)
def _eval_pe_bind_and_witness(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .bind_params(fn_e, mask_span, bvals_span):
            var fr = eval_param_expr_with_inliner(
                fn_e,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if fr.kind == EvalOutcomeKind.error_poisoned:
                return fr^
            var raw_bvals = expr_store._snapshot_args(bvals_span)
            var ev_bvals = List[ParamExprId](capacity=len(raw_bvals))
            for i in range(len(raw_bvals)):
                var br = eval_param_expr_with_inliner(
                    raw_bvals[i],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if br.kind == EvalOutcomeKind.error_poisoned:
                    return br^
                ev_bvals.append(_pvalue_to_param_expr(expr_store, br.value))
            var bp_gd = DeclId.INVALID
            var bp_gspan = SliceSpan.EMPTY
            if case .generator_val(gd, gspan) = fr.value:
                bp_gd = gd
                bp_gspan = gspan
            elif case .symbolic_param_expr(se_bp) = fr.value:
                if se_bp.is_valid() and Int(se_bp.raw) < len(expr_store.nodes):
                    if case .param_decl_ref(gd_bp, _) = expr_store.nodes[
                        Int(se_bp.raw)
                    ]:
                        bp_gd = gd_bp
            if bp_gd.is_valid():
                var g_args = expr_store._snapshot_args(bp_gspan)
                var masks = expr_store._snapshot_args(mask_span)
                var merged = List[ParamExprId]()
                var bi = 0
                var ell_bp = expr_store.intern(
                    ParamExprNode.value(PValue.ellipsis_val())
                )
                if len(masks) > 0:
                    for mi in range(len(masks)):
                        var is_bound = False
                        if masks[mi].is_valid() and Int(masks[mi].raw) < len(
                            expr_store.nodes
                        ):
                            if case .value(mpv) = expr_store.nodes[
                                Int(masks[mi].raw)
                            ]:
                                if case .bool_val(mb) = mpv:
                                    is_bound = mb
                        if is_bound and bi < len(ev_bvals):
                            merged.append(ev_bvals[bi])
                            bi += 1
                        elif mi < len(g_args):
                            merged.append(g_args[mi])
                        else:
                            merged.append(ell_bp)
                else:
                    for gi in range(len(g_args)):
                        merged.append(g_args[gi])
                    for bi2 in range(len(ev_bvals)):
                        merged.append(ev_bvals[bi2])
                return EvalResult.ok(
                    PValue.generator_val(
                        bp_gd, expr_store.push_args(ImmSpan(merged))
                    )
                )
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case .get_witness(base_eid, _, mdecl, _):
            if len(inliner.witness_templates) == 0:
                return EvalResult.ok(PValue.symbolic_param_expr(pid))
            var b_res = eval_param_expr_with_inliner(
                base_eid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if b_res.kind == EvalOutcomeKind.error_poisoned:
                return b_res^
            var bt_w = TypeId.INVALID
            match b_res.value:
                case .type_val(t_w) | .singleton_val(t_w) | .struct_val(t_w, _):
                    bt_w = t_w
                case _:
                    pass
            if bt_w.is_valid() and mdecl.is_valid():
                var btc_w = type_arena.resolve_canonical(bt_w)
                if btc_w.is_valid() and Int(btc_w.raw) < Int(
                    type_arena.count()
                ):
                    if case .struct_type(sd_w, psp_w) = type_arena.get(
                        btc_w
                    ).kind:
                        var sd_wv = sd_w
                        var psp_wv = psp_w
                        var wkey = (UInt64(sd_wv.raw) << 32) | UInt64(mdecl.raw)
                        if case .some(wtmpl) = inliner.witness_templates.find(
                            wkey
                        ):
                            var inst_w = wtmpl
                            if not psp_wv.is_empty():
                                var pv_w = type_arena.param_slice_view(psp_wv)
                                var pv_wl = List[ParamExprId](
                                    capacity=len(pv_w)
                                )
                                for wi in range(len(pv_w)):
                                    pv_wl.append(pv_w[wi])
                                var repl_w = IndexParameterReplacer.full(
                                    ImmSpan(pv_wl)
                                )
                                var tmp_ca_w = ConstraintArena()
                                inst_w = repl_w.replace_expr(
                                    wtmpl,
                                    expr_store,
                                    type_arena,
                                    origin_arena,
                                    tmp_ca_w,
                                    diag,
                                    span,
                                )
                            return eval_param_expr_with_inliner(
                                inst_w,
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                inliner,
                                diag,
                                span,
                                emit_div_zero_error,
                            )
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case _:
            return EvalResult.ok(PValue.symbolic_param_expr(pid))


@inline(.never)
def _eval_pe_apply_extract(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .apply(fn_e, args_span, res_tid):
            return _eval_pe_apply(
                fn_e,
                args_span,
                res_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case .struct_extract(_, _, _) | .struct_extract_named(
            _, _, _
        ) | .param_identical(_):
            return _eval_pe_struct_extract_and_ident(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case _:
            return _eval_pe_bind_and_witness(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )


@inline(.never)
def _eval_pe_trait_and_origin(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .type_conforms_to_trait(target_e, tref):
            var tr = eval_param_expr_with_inliner(
                target_e,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr.kind == EvalOutcomeKind.error_poisoned:
                return tr^
            if case .param_list_val(_, elems_span) = tr.value:
                var elems = expr_store._snapshot_args(elems_span)
                var acc = TriBool.yes
                for ei in range(len(elems)):
                    var ev = ctx.assumptions.conforms_under_assumptions(
                        elems[ei], tref, trait_arena
                    )
                    acc = acc.logical_and(ev)
                    if acc == TriBool.no:
                        return EvalResult.ok(PValue.bool_val(False))
                if acc == TriBool.yes:
                    return EvalResult.ok(PValue.bool_val(True))
            var te = _pvalue_to_param_expr(expr_store, tr.value)
            var v = ctx.assumptions.conforms_under_assumptions(
                te, tref, trait_arena
            )
            if v == TriBool.yes:
                return EvalResult.ok(PValue.bool_val(True))
            if v == TriBool.no:
                return EvalResult.ok(PValue.bool_val(False))
            # Check if `tr.value` is a trait/intersection/`Some[...]` type that
            # structurally includes `tref` (or a subtrait whose canonical ancestors include `tref`).
            var sub_tid_cf = TypeId.INVALID
            if case .type_val(tv_cf) = tr.value:
                sub_tid_cf = tv_cf
            elif case .singleton_val(tv_cf) = tr.value:
                sub_tid_cf = tv_cf
            if sub_tid_cf.is_valid() and Int(sub_tid_cf.raw) < Int(
                type_arena.count()
            ):
                var sc_cf = type_arena.resolve_canonical(sub_tid_cf)
                var hops_cf = 0
                while (
                    hops_cf < 4
                    and sc_cf.is_valid()
                    and Int(sc_cf.raw) < Int(type_arena.count())
                ):
                    hops_cf += 1
                    var sk_cf = type_arena.get(sc_cf).kind
                    if case .some_trait(in_cf) = sk_cf:
                        sc_cf = type_arena.resolve_canonical(in_cf)
                    elif case .generator_type(_, gb_cf, _) = sk_cf:
                        sc_cf = type_arena.resolve_canonical(gb_cf)
                    elif case .meta_type(mi_cf) = sk_cf:
                        sc_cf = type_arena.resolve_canonical(mi_cf)
                    elif case .type_projection(_, _, proj_pe_cf) = sk_cf:
                        if proj_pe_cf.is_valid() and Int(proj_pe_cf.raw) < len(
                            expr_store.nodes
                        ):
                            if case .param_list_get(_, _, plg_rt_cf) = (
                                expr_store.nodes[Int(proj_pe_cf.raw)]
                            ):
                                if (
                                    plg_rt_cf.is_valid()
                                    and plg_rt_cf != type_arena.type_type()
                                ):
                                    sc_cf = type_arena.resolve_canonical(
                                        plg_rt_cf
                                    )
                                    continue
                        break
                    else:
                        break
                if sc_cf.is_valid() and Int(sc_cf.raw) < Int(
                    type_arena.count()
                ):
                    var cand_trs = List[TraitRefId]()
                    match type_arena.get(sc_cf).kind:
                        case .trait_type(tr0):
                            cand_trs.append(tr0)
                        case .trait_intersection(trsp):
                            var trv = type_arena.trait_ref_slice_view(trsp)
                            for ti in range(len(trv)):
                                cand_trs.append(trv[ti])
                        case _:
                            pass
                    if len(cand_trs) > 0 and tref.is_valid():
                        for ti in range(len(cand_trs)):
                            if cand_trs[ti] == tref:
                                return EvalResult.ok(PValue.bool_val(True))
                    if (
                        len(cand_trs) > 0
                        and tref.is_valid()
                        and Int(tref.raw) < Int(trait_arena.count())
                    ):
                        var target_tr_decl = trait_arena.get(tref).decl
                        for ti in range(len(cand_trs)):
                            var ctr = cand_trs[ti]
                            if ctr == tref:
                                return EvalResult.ok(PValue.bool_val(True))
                            if ctr.is_valid() and Int(ctr.raw) < Int(
                                trait_arena.count()
                            ):
                                if (
                                    target_tr_decl.is_valid()
                                    and trait_arena.get(ctr).decl
                                    == target_tr_decl
                                ):
                                    return EvalResult.ok(PValue.bool_val(True))
                                var ancs = (
                                    trait_arena.snapshot_canonical_ancestors(
                                        ctr
                                    )
                                )
                                for ai in range(len(ancs)):
                                    var atr = ancs[ai]
                                    if atr == tref or (
                                        target_tr_decl.is_valid()
                                        and atr.is_valid()
                                        and Int(atr.raw)
                                        < Int(trait_arena.count())
                                        and trait_arena.get(atr).decl
                                        == target_tr_decl
                                    ):
                                        return EvalResult.ok(
                                            PValue.bool_val(True)
                                        )
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(
                        ParamExprNode.type_conforms_to_trait(te, tref)
                    )
                )
            )

        case .downcast(target_e, tref):
            var tr = eval_param_expr_with_inliner(
                target_e,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr.kind == EvalOutcomeKind.error_poisoned:
                return tr^
            var te = _pvalue_to_param_expr(expr_store, tr.value)
            var v = ctx.assumptions.conforms_under_assumptions(
                te, tref, trait_arena
            )
            if v == TriBool.yes:
                return EvalResult.ok(tr.value)
            if v == TriBool.no:
                var did = ctx._emit_diag(
                    diag,
                    "downcast-trait-violation",
                    span,
                    "downcast target does not conform to trait",
                )
                return EvalResult.failed(did)
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(ParamExprNode.downcast(te, tref))
                )
            )

        case .origin_eq(oa, ob):
            var ov = unify_origins(ctx, origin_arena, expr_store, oa, ob)
            if ov == TriBool.yes:
                return EvalResult.ok(PValue.bool_val(True))
            if ov == TriBool.no:
                return EvalResult.ok(PValue.bool_val(False))
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case .origin_set_union(inner):
            var ir = eval_param_expr_with_inliner(
                inner,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if ir.kind == EvalOutcomeKind.error_poisoned:
                return ir^
            match ir.value:
                case .origin_set_val(sspan):
                    var elems = origin_arena.snapshot_origin_set(sspan)
                    var has_imm = False
                    var param_muts = List[ParamExprId]()
                    for ei in range(len(elems)):
                        match elems[ei].mutability:
                            case .imm():
                                has_imm = True
                                break
                            case .mut():
                                pass
                            case .parametric(mp):
                                param_muts.append(mp)
                    var target_mut = OriginMutability.mut()
                    if has_imm:
                        target_mut = OriginMutability.imm()
                    elif len(param_muts) > 0:
                        var acc = param_muts[0]
                        var bool_t = type_arena.intern(
                            TypeKind.mlir_int_type(1, False)
                        )
                        for pi in range(1, len(param_muts)):
                            var pair: List[ParamExprId] = [acc, param_muts[pi]]
                            acc = expr_store.fold_param_op(
                                ParamOpCode.logical_and,
                                expr_store.push_args(ImmSpan(pair)),
                                bool_t,
                            )
                        target_mut = OriginMutability.parametric(acc)
                    var uoid = origin_arena.intern_origin_set_union(
                        sspan, target_mut
                    )
                    return EvalResult.ok(PValue.origin_val(uoid))
                case .origin_val(oid):
                    return EvalResult.ok(PValue.origin_val(oid))
                case _:
                    var new_in = _pvalue_to_param_expr(expr_store, ir.value)
                    return EvalResult.ok(
                        PValue.symbolic_param_expr(
                            expr_store.intern(
                                ParamExprNode.origin_set_union(new_in)
                            )
                        )
                    )

        case _:
            return EvalResult.ok(PValue.symbolic_param_expr(pid))


@inline(.never)
def _eval_pe_param_list_size(
    le: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    var lr = eval_param_expr_with_inliner(
        le,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if lr.kind == EvalOutcomeKind.error_poisoned:
        return lr^
    var idx_t = type_arena.intern(TypeKind.mlir_index_type())
    var new_le = _pvalue_to_param_expr(expr_store, lr.value)
    if new_le.is_valid() and Int(new_le.raw) < len(expr_store.nodes):
        if case .unpacked(unp_le) = expr_store.nodes[Int(new_le.raw)]:
            new_le = unp_le
    var pl_span_sz: Optional[SliceSpan] = None
    if case .param_list_val(_, lspan) = lr.value:
        pl_span_sz = lspan
    elif case .type_val(tv_sz) = lr.value:
        var tv_szc = type_arena.resolve_canonical(tv_sz)
        if tv_szc.is_valid() and Int(tv_szc.raw) < Int(type_arena.count()):
            if case .struct_type(_, st_psp_sz) = type_arena.get(tv_szc).kind:
                var st_pv_sz = type_arena.param_slice_view(st_psp_sz)
                for spi_sz in range(len(st_pv_sz) - 1, -1, -1):
                    var spe_sz = st_pv_sz[spi_sz]
                    if spe_sz.is_valid() and Int(spe_sz.raw) < len(
                        expr_store.nodes
                    ):
                        if case .value(.param_list_val(_, lsp_st)) = (
                            expr_store.nodes[Int(spe_sz.raw)]
                        ):
                            pl_span_sz = lsp_st
                            break
    elif case .singleton_val(tv_sz) = lr.value:
        var tv_szc = type_arena.resolve_canonical(tv_sz)
        if tv_szc.is_valid() and Int(tv_szc.raw) < Int(type_arena.count()):
            if case .struct_type(_, st_psp_sz) = type_arena.get(tv_szc).kind:
                var st_pv_sz = type_arena.param_slice_view(st_psp_sz)
                for spi_sz in range(len(st_pv_sz) - 1, -1, -1):
                    var spe_sz = st_pv_sz[spi_sz]
                    if spe_sz.is_valid() and Int(spe_sz.raw) < len(
                        expr_store.nodes
                    ):
                        if case .value(.param_list_val(_, lsp_st)) = (
                            expr_store.nodes[Int(spe_sz.raw)]
                        ):
                            pl_span_sz = lsp_st
                            break
    elif new_le.is_valid() and Int(new_le.raw) < len(expr_store.nodes):
        if case .value(.param_list_val(_, lspan2)) = expr_store.nodes[
            Int(new_le.raw)
        ]:
            pl_span_sz = lspan2
    if pl_span_sz:
        var ls_v = pl_span_sz.value()
        var ls_elems = expr_store._snapshot_args(ls_v)
        var has_sym_pack = False
        var single_pack_pe = ParamExprId.INVALID
        for lsi in range(len(ls_elems)):
            var ep_s = ls_elems[lsi]
            for _ in range(4):
                if not ep_s.is_valid() or Int(ep_s.raw) >= len(
                    expr_store.nodes
                ):
                    break
                if case .value(.symbolic_param_expr(se_in)) = (
                    expr_store.nodes[Int(ep_s.raw)]
                ):
                    ep_s = se_in
                    continue
                break
            if ep_s.is_valid() and Int(ep_s.raw) < len(expr_store.nodes):
                var is_ep_pack = False
                var ep_unw = ep_s
                match expr_store.nodes[Int(ep_s.raw)]:
                    case .unpacked(u_in_s):
                        is_ep_pack = True
                        ep_unw = u_in_s
                    case .param_decl_ref(_, pt_s) | .param_index_ref(
                        _, _, pt_s
                    ):
                        var pt_sc = type_arena.resolve_canonical(
                            pt_s
                        ) if pt_s.is_valid() else TypeId.INVALID
                        if pt_sc.is_valid() and Int(pt_sc.raw) < Int(
                            type_arena.count()
                        ):
                            if case .param_list_type(_) = (
                                type_arena.get(pt_sc).kind
                            ):
                                is_ep_pack = True
                    case _:
                        pass
                if is_ep_pack:
                    has_sym_pack = True
                    if len(ls_elems) == 1:
                        single_pack_pe = ep_unw
        if not has_sym_pack:
            return EvalResult.ok(PValue.int_val(Int64(ls_v.count), idx_t))
        if single_pack_pe.is_valid():
            new_le = single_pack_pe
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(ParamExprNode.param_list_size(new_le))
        )
    )


@inline(.never)
def _eval_pe_param_list_get(
    le: ParamExprId,
    ie: ParamExprId,
    rtid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    var lr = eval_param_expr_with_inliner(
        le,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if lr.kind == EvalOutcomeKind.error_poisoned:
        return lr^
    var ir = eval_param_expr_with_inliner(
        ie,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if ir.kind == EvalOutcomeKind.error_poisoned:
        return ir^
    var pl_span_opt: Optional[SliceSpan] = None
    if case .param_list_val(_, lspan) = lr.value:
        pl_span_opt = lspan
    var idx_opt: Optional[Int64] = None
    if case .int_val(iv, _) = ir.value:
        idx_opt = iv
    elif case .struct_val(sv_tid_i, fsp) = ir.value:
        if type_arena.is_std_int_or_simd_type(sv_tid_i):
            var fargs = expr_store._snapshot_args(fsp)
            if len(fargs) == 1:
                var fr = eval_param_expr_with_inliner(
                    fargs[0],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if fr.kind != EvalOutcomeKind.error_poisoned:
                    if case .int_val(iv2, _) = fr.value:
                        idx_opt = iv2
    if pl_span_opt and idx_opt:
        var elems = expr_store._snapshot_args(pl_span_opt.value())
        var idx_v = Int(idx_opt.value())
        var has_sym_pack_g = False
        var single_pack_g = ParamExprId.INVALID
        var lim_g = idx_v + 1 if (
            idx_v >= 0 and idx_v + 1 < len(elems)
        ) else len(elems)
        for egi in range(lim_g):
            var ep_g = elems[egi]
            if ep_g.is_valid() and Int(ep_g.raw) < len(expr_store.nodes):
                var is_pk_g = False
                var unw_pk_g = ep_g
                match expr_store.nodes[Int(ep_g.raw)]:
                    case .unpacked(u_in_g):
                        is_pk_g = True
                        unw_pk_g = u_in_g
                    case .param_decl_ref(_, pt_g) | .param_index_ref(
                        _, _, pt_g
                    ):
                        var pt_gc = type_arena.resolve_canonical(
                            pt_g
                        ) if pt_g.is_valid() else TypeId.INVALID
                        if pt_gc.is_valid() and Int(pt_gc.raw) < Int(
                            type_arena.count()
                        ):
                            if case .param_list_type(_) = (
                                type_arena.get(pt_gc).kind
                            ):
                                is_pk_g = True
                    case _:
                        pass
                if is_pk_g:
                    has_sym_pack_g = True
                    if len(elems) == 1:
                        single_pack_g = unw_pk_g
                    break
        if has_sym_pack_g:
            var base_pk_g = single_pack_g if single_pack_g.is_valid() else _pvalue_to_param_expr(
                expr_store, lr.value
            )
            var new_ie_g = _pvalue_to_param_expr(expr_store, ir.value)
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(
                        ParamExprNode.param_list_get(base_pk_g, new_ie_g, rtid)
                    )
                )
            )
        if idx_v >= 0 and idx_v < len(elems):
            return eval_param_expr_with_inliner(
                elems[idx_v],
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
    var new_le = _pvalue_to_param_expr(expr_store, lr.value)
    var new_ie = _pvalue_to_param_expr(expr_store, ir.value)
    return EvalResult.ok(
        PValue.symbolic_param_expr(
            expr_store.intern(
                ParamExprNode.param_list_get(new_le, new_ie, rtid)
            )
        )
    )


@inline(.never)
def _eval_pe_param_list_concat_tabulate(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .param_list_concat(lists_span, res_tid):
            var raw_lists = expr_store._snapshot_args(lists_span)
            var out_elems = List[ParamExprId]()
            var evaled_lists = List[ParamExprId](capacity=len(raw_lists))
            var all_conc_pl = True
            var elem_tid_c = res_tid
            var rc_c = type_arena.resolve_canonical(res_tid)
            if rc_c.is_valid() and Int(rc_c.raw) < Int(type_arena.count()):
                if case .param_list_type(et_c) = type_arena.get(rc_c).kind:
                    elem_tid_c = et_c
            for li in range(len(raw_lists)):
                var lr_c = eval_param_expr_with_inliner(
                    raw_lists[li],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if lr_c.kind == EvalOutcomeKind.error_poisoned:
                    return lr_c^
                var got_pl_c = False
                if case .param_list_val(et_li, lsp_li) = lr_c.value:
                    if not elem_tid_c.is_valid():
                        elem_tid_c = et_li
                    var els_li = expr_store._snapshot_args(lsp_li)
                    for ei_c in range(len(els_li)):
                        out_elems.append(els_li[ei_c])
                    got_pl_c = True
                elif case .symbolic_param_expr(se_li) = lr_c.value:
                    if se_li.is_valid() and Int(se_li.raw) < len(
                        expr_store.nodes
                    ):
                        if case .value(.param_list_val(et_li2, lsp_li2)) = (
                            expr_store.nodes[Int(se_li.raw)]
                        ):
                            if not elem_tid_c.is_valid():
                                elem_tid_c = et_li2
                            var els_li2 = expr_store._snapshot_args(lsp_li2)
                            for ei_c2 in range(len(els_li2)):
                                out_elems.append(els_li2[ei_c2])
                            got_pl_c = True
                if not got_pl_c:
                    all_conc_pl = False
                evaled_lists.append(
                    _pvalue_to_param_expr(expr_store, lr_c.value)
                )
            if all_conc_pl:
                return EvalResult.ok(
                    PValue.param_list_val(
                        elem_tid_c, expr_store.push_args(ImmSpan(out_elems))
                    )
                )
            return EvalResult.ok(
                PValue.symbolic_param_expr(
                    expr_store.intern(
                        ParamExprNode.param_list_concat(
                            expr_store.push_args(ImmSpan(evaled_lists)),
                            res_tid,
                        )
                    )
                )
            )

        case .param_list_tabulate(cnt_e, mapper_e, res_tid):
            var is_inline_gen_t = mapper_e in expr_store.inline_generator_exprs
            if len(inliner.body_templates) == 0 and not is_inline_gen_t:
                return EvalResult.ok(PValue.symbolic_param_expr(pid))
            var cr_t = eval_param_expr_with_inliner(
                cnt_e,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if cr_t.kind == EvalOutcomeKind.error_poisoned:
                return cr_t^
            var cnt_opt_t: Optional[Int64] = None
            if case .int_val(iv_t, _) = cr_t.value:
                cnt_opt_t = iv_t
            elif case .struct_val(sv_tid_t, fsp_t) = cr_t.value:
                if type_arena.is_std_int_or_simd_type(sv_tid_t):
                    var fa_t = expr_store._snapshot_args(fsp_t)
                    if len(fa_t) == 1:
                        var fr_t = eval_param_expr_with_inliner(
                            fa_t[0],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            inliner,
                            diag,
                            span,
                            emit_div_zero_error,
                        )
                        if fr_t.kind != EvalOutcomeKind.error_poisoned:
                            if case .int_val(iv_t2, _) = fr_t.value:
                                cnt_opt_t = iv_t2
            if cnt_opt_t:
                var n_tab = Int(cnt_opt_t.value())
                if n_tab >= 0 and n_tab <= 64:
                    var elem_tid_t = res_tid
                    var rc_t = type_arena.resolve_canonical(res_tid)
                    if rc_t.is_valid() and Int(rc_t.raw) < Int(
                        type_arena.count()
                    ):
                        if case .param_list_type(et_t) = type_arena.get(
                            rc_t
                        ).kind:
                            elem_tid_t = et_t
                    var idx_tt = type_arena.intern(TypeKind.mlir_index_type())
                    var out_t = List[ParamExprId](capacity=n_tab)
                    var tmp_ca_t = ConstraintArena()
                    var tab_i = 0
                    while tab_i < n_tab:
                        var i_pe = expr_store.make_int(Int64(tab_i), idx_tt)
                        var a_t: List[ParamExprId] = [i_pe]
                        var ap_t: ParamExprId
                        if is_inline_gen_t:
                            var repl_t = IndexParameterReplacer.full(
                                ImmSpan(a_t)
                            )
                            ap_t = repl_t.replace_expr(
                                mapper_e,
                                expr_store,
                                type_arena,
                                origin_arena,
                                tmp_ca_t,
                                diag,
                                span,
                            )
                        else:
                            ap_t = expr_store.intern(
                                ParamExprNode.apply(
                                    mapper_e,
                                    expr_store.push_args(ImmSpan(a_t)),
                                    elem_tid_t,
                                )
                            )
                        var er_ti = eval_param_expr_with_inliner(
                            ap_t,
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            inliner,
                            diag,
                            span,
                            emit_div_zero_error,
                        )
                        if er_ti.kind == EvalOutcomeKind.error_poisoned:
                            return er_ti^
                        out_t.append(
                            _pvalue_to_param_expr(expr_store, er_ti.value)
                        )
                        tab_i += 1
                    return EvalResult.ok(
                        PValue.param_list_val(
                            elem_tid_t, expr_store.push_args(ImmSpan(out_t))
                        )
                    )
            return EvalResult.ok(PValue.symbolic_param_expr(pid))

        case _:
            return EvalResult.ok(PValue.symbolic_param_expr(pid))


@inline(.never)
def _eval_pe_param_list_reduce(
    pid: ParamExprId,
    init_e: ParamExprId,
    list_e: ParamExprId,
    reducer_e: ParamExprId,
    res_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    var is_inline_gen_r = reducer_e in expr_store.inline_generator_exprs
    if len(inliner.body_templates) == 0 and not is_inline_gen_r:
        return EvalResult.ok(PValue.symbolic_param_expr(pid))
    var ir_r = eval_param_expr_with_inliner(
        init_e,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if ir_r.kind == EvalOutcomeKind.error_poisoned:
        return ir_r^
    var lr_r = eval_param_expr_with_inliner(
        list_e,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if lr_r.kind == EvalOutcomeKind.error_poisoned:
        return lr_r^
    var lsp_r_opt: Optional[SliceSpan] = None
    if case .param_list_val(_, lsp_r) = lr_r.value:
        lsp_r_opt = lsp_r
    elif case .symbolic_param_expr(se_r) = lr_r.value:
        if se_r.is_valid() and Int(se_r.raw) < len(expr_store.nodes):
            if case .value(.param_list_val(_, lsp_r2)) = (
                expr_store.nodes[Int(se_r.raw)]
            ):
                lsp_r_opt = lsp_r2
    if lsp_r_opt:
        var elems_r = expr_store._snapshot_args(lsp_r_opt.value())
        if len(elems_r) <= 64:
            var acc_pv = ir_r.value
            var list_pe_r = _pvalue_to_param_expr(expr_store, lr_r.value)
            var idx_tr = type_arena.intern(TypeKind.mlir_index_type())
            var tmp_ca_r = ConstraintArena()
            var ri = 0
            while ri < len(elems_r):
                var r_args: List[ParamExprId] = [
                    _pvalue_to_param_expr(expr_store, acc_pv),
                    list_pe_r if is_inline_gen_r else elems_r[ri],
                    expr_store.make_int(Int64(ri), idx_tr),
                ]
                var ap_r: ParamExprId
                if is_inline_gen_r:
                    var repl_r = IndexParameterReplacer.full(ImmSpan(r_args))
                    ap_r = repl_r.replace_expr(
                        reducer_e,
                        expr_store,
                        type_arena,
                        origin_arena,
                        tmp_ca_r,
                        diag,
                        span,
                    )
                else:
                    ap_r = expr_store.intern(
                        ParamExprNode.apply(
                            reducer_e,
                            expr_store.push_args(ImmSpan(r_args)),
                            res_tid,
                        )
                    )
                var sr_r = eval_param_expr_with_inliner(
                    ap_r,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if sr_r.kind == EvalOutcomeKind.error_poisoned:
                    return sr_r^
                acc_pv = sr_r.value
                ri += 1
            return _eval_struct_or_enum_fields_if_needed(
                acc_pv,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
    return EvalResult.ok(PValue.symbolic_param_expr(pid))


@inline(.never)
def _eval_pe_traits_and_lists(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .param_list_size(le):
            return _eval_pe_param_list_size(
                le,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case .param_list_get(le, ie, rtid):
            return _eval_pe_param_list_get(
                le,
                ie,
                rtid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case .param_list_concat(_, _) | .param_list_tabulate(_, _, _):
            return _eval_pe_param_list_concat_tabulate(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case .param_list_reduce(init_e, list_e, reducer_e, res_tid):
            return _eval_pe_param_list_reduce(
                pid,
                init_e,
                list_e,
                reducer_e,
                res_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case _:
            return _eval_pe_trait_and_origin(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )


@inline(.never)
def _eval_pe_param_op_short_circuit(
    pid: ParamExprId,
    op: ParamOpCode,
    args: List[ParamExprId],
    result_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if op == ParamOpCode.select and len(args) == 3:
        return _eval_param_cond_moco4110(
            pid,
            args[0],
            args[1],
            args[2],
            result_tid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )

    if (op == ParamOpCode.logical_and or op == ParamOpCode.logical_or) and len(
        args
    ) > 2:
        var tail_args = List[ParamExprId](capacity=len(args) - 1)
        for ti in range(1, len(args)):
            tail_args.append(args[ti])
        var tail_pid = expr_store.intern(
            ParamExprNode.param_op(
                op, expr_store.push_args(ImmSpan(tail_args)), result_tid
            )
        )
        var bin_args: List[ParamExprId] = [args[0], tail_pid]
        var bin_pid = expr_store.intern(
            ParamExprNode.param_op(
                op, expr_store.push_args(ImmSpan(bin_args)), result_tid
            )
        )
        return eval_param_expr_with_inliner(
            bin_pid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )

    if (op == ParamOpCode.logical_and or op == ParamOpCode.logical_or) and len(
        args
    ) == 2:
        var is_and = op == ParamOpCode.logical_and
        var lr = eval_param_expr_with_inliner(
            args[0],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
        if lr.kind == EvalOutcomeKind.error_poisoned:
            return lr^
        var l_verdict = prove_bool_expr(
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            lr.value,
        )
        if is_and and l_verdict == TriBool.no:
            return EvalResult.ok(PValue.bool_val(False))
        if (not is_and) and l_verdict == TriBool.yes:
            return EvalResult.ok(PValue.bool_val(True))
        if (is_and and l_verdict == TriBool.yes) or (
            (not is_and) and l_verdict == TriBool.no
        ):
            return eval_param_expr_with_inliner(
                args[1],
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )

        var lhs_eid = _pvalue_to_param_expr(expr_store, lr.value)
        var r_tok = ctx.begin_speculative_diags()
        var r_guard = ctx.push_assumption_scope()
        ctx.assumptions.push_cond_assumptions(
            lhs_eid, expr_store, trait_arena, invert=(not is_and)
        )
        var rr = eval_param_expr_with_inliner(
            args[1],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error=True,
        )
        var r_verdict = TriBool.unknown
        if rr.kind != EvalOutcomeKind.error_poisoned:
            r_verdict = prove_bool_expr(
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                rr.value,
            )
        ctx.pop_assumption_scope(r_guard)
        ctx.end_speculative_diags(r_tok, diag, commit=False)

        if rr.kind == EvalOutcomeKind.error_poisoned:
            var sym_args: List[ParamExprId] = [lhs_eid, args[1]]
            var sym_pid = expr_store.fold_param_op(
                op, expr_store.push_args(ImmSpan(sym_args)), result_tid
            )
            if case .error_pval(rdid) = rr.value:
                ctx.record_deferred_branch_error(
                    DeferredBranchError(sym_pid, is_and, rdid), r_tok
                )
            else:
                ctx.discard_speculative_diags(r_tok, diag)
            return EvalResult.ok(PValue.symbolic_param_expr(sym_pid))

        ctx.commit_speculative_diags(r_tok, diag)
        if is_and:
            if r_verdict == TriBool.no:
                return EvalResult.ok(PValue.bool_val(False))
            if r_verdict == TriBool.yes:
                return EvalResult.ok(lr.value)
        else:
            if r_verdict == TriBool.yes:
                return EvalResult.ok(PValue.bool_val(True))
            if r_verdict == TriBool.no:
                return EvalResult.ok(lr.value)
        var rhs_eid = _pvalue_to_param_expr(expr_store, rr.value)
        var c_args: List[ParamExprId] = [lhs_eid, rhs_eid]
        var folded_pid = expr_store.fold_param_op(
            op, expr_store.push_args(ImmSpan(c_args)), result_tid
        )
        if folded_pid.is_valid() and Int(folded_pid.raw) < len(
            expr_store.nodes
        ):
            if case .value(fpv) = expr_store.nodes[Int(folded_pid.raw)]:
                return EvalResult.ok(fpv)
        return EvalResult.ok(PValue.symbolic_param_expr(folded_pid))

    if (op == ParamOpCode.bit_or or op == ParamOpCode.bit_and) and len(
        args
    ) == 2:
        var res_is_bool = False
        if result_tid.is_valid() and Int(result_tid.raw) < Int(
            type_arena.count()
        ):
            var rc_b = type_arena.resolve_canonical(result_tid)
            if rc_b.is_valid() and Int(rc_b.raw) < Int(type_arena.count()):
                if case .mlir_int_type(bw_b, _) = type_arena.get(rc_b).kind:
                    if bw_b == 1:
                        res_is_bool = True
        var looks_bool_op = res_is_bool
        if not looks_bool_op:
            for bi_k in range(2):
                var ak = args[bi_k]
                if ak.is_valid() and Int(ak.raw) < len(expr_store.nodes):
                    match expr_store.nodes[Int(ak.raw)]:
                        case (
                            .value(.bool_val(_))
                            | .type_conforms_to_trait(_, _)
                            | .is_refined_type(_, _)
                            | .param_identical(_)
                        ):
                            looks_bool_op = True
                        case _:
                            pass
        if looks_bool_op:
            var is_band = op == ParamOpCode.bit_and
            var lr_b = eval_param_expr_with_inliner(
                args[0],
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if lr_b.kind == EvalOutcomeKind.error_poisoned:
                return lr_b^
            var lr_is_int = False
            if case .int_val(_, _) = lr_b.value:
                lr_is_int = True
            elif case .bigint_val(_, _, _) = lr_b.value:
                lr_is_int = True
            if not lr_is_int:
                var lv_b = prove_bool_expr(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    lr_b.value,
                )
                if is_band and lv_b == TriBool.no:
                    return EvalResult.ok(PValue.bool_val(False))
                if (not is_band) and lv_b == TriBool.yes:
                    return EvalResult.ok(PValue.bool_val(True))
                var rr_b = eval_param_expr_with_inliner(
                    args[1],
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if rr_b.kind == EvalOutcomeKind.error_poisoned:
                    return rr_b^
                var rr_is_int = False
                if case .int_val(_, _) = rr_b.value:
                    rr_is_int = True
                elif case .bigint_val(_, _, _) = rr_b.value:
                    rr_is_int = True
                if not rr_is_int:
                    var rv_b = prove_bool_expr(
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        rr_b.value,
                    )
                    if is_band:
                        if rv_b == TriBool.no:
                            return EvalResult.ok(PValue.bool_val(False))
                        if lv_b == TriBool.yes and rv_b == TriBool.yes:
                            return EvalResult.ok(PValue.bool_val(True))
                        if lv_b == TriBool.yes:
                            return EvalResult.ok(rr_b.value)
                        if rv_b == TriBool.yes:
                            return EvalResult.ok(lr_b.value)
                    else:
                        if rv_b == TriBool.yes:
                            return EvalResult.ok(PValue.bool_val(True))
                        if lv_b == TriBool.no and rv_b == TriBool.no:
                            return EvalResult.ok(PValue.bool_val(False))
                        if lv_b == TriBool.no:
                            return EvalResult.ok(rr_b.value)
                        if rv_b == TriBool.no:
                            return EvalResult.ok(lr_b.value)
                    var b_args: List[ParamExprId] = [
                        _pvalue_to_param_expr(expr_store, lr_b.value),
                        _pvalue_to_param_expr(expr_store, rr_b.value),
                    ]
                    var b_pid = expr_store.fold_param_op(
                        op, expr_store.push_args(ImmSpan(b_args)), result_tid
                    )
                    if b_pid.is_valid() and Int(b_pid.raw) < len(
                        expr_store.nodes
                    ):
                        if case .value(bfv) = expr_store.nodes[Int(b_pid.raw)]:
                            return EvalResult.ok(bfv)
                    return EvalResult.ok(PValue.symbolic_param_expr(b_pid))

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_pe_param_op_arith_cmp(
    op: ParamOpCode,
    result_tid: TypeId,
    evaled_pvs: List[PValue],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if op == ParamOpCode.rebind and len(evaled_pvs) == 1:
        return _eval_rebind_op(
            evaled_pvs[0],
            result_tid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            diag,
            span,
        )

    # Bigint folding
    if len(evaled_pvs) == 2:
        if case .bigint_val(sa, na, _) = evaled_pvs[0]:
            if case .bigint_val(sb, nb, _) = evaled_pvs[1]:
                if case .some(bres) = fold_bigint_op(
                    op, sa, na, sb, nb, result_tid, expr_store
                ):
                    return EvalResult.ok(bres)

    # ParamOpCode.div concrete float / int folding & int div-by-zero check
    if op == ParamOpCode.div and len(evaled_pvs) == 2:
        if case .float_val(fa_b, fa_tid) = evaled_pvs[0]:
            if case .float_val(fb_b, _) = evaled_pvs[1]:
                var fa = bitcast[.float64](fa_b)
                var fb = bitcast[.float64](fb_b)
                var is_fl_div = False
                var cr_tid = type_arena.resolve_canonical(result_tid)
                if cr_tid.is_valid() and Int(cr_tid.raw) < Int(
                    type_arena.count()
                ):
                    if case .pop_float_literal_type() = type_arena.get(
                        cr_tid
                    ).kind:
                        is_fl_div = True
                        expr_store.mark_float_literal_type(result_tid)
                if not is_fl_div:
                    var cfa_tid = type_arena.resolve_canonical(fa_tid)
                    if cfa_tid.is_valid() and Int(cfa_tid.raw) < Int(
                        type_arena.count()
                    ):
                        if case .pop_float_literal_type() = (
                            type_arena.get(cfa_tid).kind
                        ):
                            is_fl_div = True
                            expr_store.mark_float_literal_type(fa_tid)
                if is_fl_div and fb == 0.0:
                    return EvalResult.ok(
                        PValue.float_val(CANONICAL_NAN_BITS, result_tid)
                    )
                var res_bits = bitcast[.uint64](fa / fb)
                return EvalResult.ok(PValue.float_val(res_bits, result_tid))
        if case .int_val(ia, _) = evaled_pvs[0]:
            if case .int_val(ib, _) = evaled_pvs[1]:
                if ib == 0:
                    if emit_div_zero_error:
                        var did = ctx._emit_diag(
                            diag,
                            "comptime-div-by-zero",
                            span,
                            "division by zero in comptime expression",
                        )
                        return EvalResult.failed(did)
                else:
                    return EvalResult.ok(PValue.int_val(ia // ib, result_tid))

    if (op == ParamOpCode.floordiv or op == ParamOpCode.mod) and len(
        evaled_pvs
    ) == 2:
        if case .float_val(fa_b, fa_tid) = evaled_pvs[0]:
            if case .float_val(fb_b, _) = evaled_pvs[1]:
                var fa = bitcast[.float64](fa_b)
                var fb = bitcast[.float64](fb_b)
                var is_fl_op = False
                var cr_tid = type_arena.resolve_canonical(result_tid)
                if cr_tid.is_valid() and Int(cr_tid.raw) < Int(
                    type_arena.count()
                ):
                    if case .pop_float_literal_type() = type_arena.get(
                        cr_tid
                    ).kind:
                        is_fl_op = True
                        expr_store.mark_float_literal_type(result_tid)
                if not is_fl_op:
                    var cfa_tid = type_arena.resolve_canonical(fa_tid)
                    if cfa_tid.is_valid() and Int(cfa_tid.raw) < Int(
                        type_arena.count()
                    ):
                        if case .pop_float_literal_type() = (
                            type_arena.get(cfa_tid).kind
                        ):
                            is_fl_op = True
                            expr_store.mark_float_literal_type(fa_tid)
                if is_fl_op and fb == 0.0:
                    return EvalResult.ok(
                        PValue.float_val(CANONICAL_NAN_BITS, result_tid)
                    )
                var fv = fa // fb if op == ParamOpCode.floordiv else fa % fb
                return EvalResult.ok(
                    PValue.float_val(bitcast[.uint64](fv), result_tid)
                )

    if (
        op == ParamOpCode.floordiv
        or op == ParamOpCode.floor_div_s
        or op == ParamOpCode.mod
        or op == ParamOpCode.rem_s
        or op == ParamOpCode.div_s
        or op == ParamOpCode.div_u
        or op == ParamOpCode.rem_u
        or op == ParamOpCode.ceildiv
        or op == ParamOpCode.ceil_div_s
        or op == ParamOpCode.ceil_div_u
    ) and len(evaled_pvs) == 2:
        if case .int_val(ib, _) = evaled_pvs[1]:
            if ib == 0 and emit_div_zero_error:
                var did = ctx._emit_diag(
                    diag,
                    "comptime-div-by-zero",
                    span,
                    "division or modulo by zero in comptime expression",
                )
                return EvalResult.failed(did)

    if (op == ParamOpCode.shl or op == ParamOpCode.shr) and len(
        evaled_pvs
    ) == 2:
        if case .int_val(shift_amt, _) = evaled_pvs[1]:
            var lhs_tid_s = result_tid
            if case .int_val(_, ltid_s) = evaled_pvs[0]:
                if ltid_s.is_valid():
                    lhs_tid_s = ltid_s
            var bw_info = _fixed_shift_bitwidth_for_type(
                type_arena, expr_store, lhs_tid_s
            )
            if bw_info[0] > 0 and (shift_amt < 0 or shift_amt >= bw_info[0]):
                if emit_div_zero_error:
                    var did = ctx._emit_diag(
                        diag,
                        "comptime-shift-out-of-range",
                        span,
                        String(
                            "shift amount ",
                            String(shift_amt),
                            " is outside the valid range 0..",
                            String(bw_info[0] - 1),
                            " for ",
                            bw_info[1],
                        ),
                    )
                    return EvalResult.failed(did)

    if (op == ParamOpCode.eq or op == ParamOpCode.ne) and len(evaled_pvs) == 2:
        var pv0_r = _eval_struct_or_enum_fields_if_needed(
            evaled_pvs[0],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
        if pv0_r.kind == EvalOutcomeKind.error_poisoned:
            return pv0_r^
        var pv1_r = _eval_struct_or_enum_fields_if_needed(
            evaled_pvs[1],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
        if pv1_r.kind == EvalOutcomeKind.error_poisoned:
            return pv1_r^
        if case .some(eq_b) = _compare_pvalues_eq_concrete(
            pv0_r.value,
            pv1_r.value,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
        ):
            return EvalResult.ok(
                PValue.bool_val(eq_b if op == ParamOpCode.eq else not eq_b)
            )

    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_pe_param_op_unsigned_cmp(
    op: ParamOpCode,
    result_tid: TypeId,
    args: List[ParamExprId],
    evaled_args: List[ParamExprId],
    evaled_pvs: List[PValue],
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut eff_op: ParamOpCode,
    mut handled: Bool,
) -> EvalResult:
    handled = True
    if (
        op == ParamOpCode.lt
        or op == ParamOpCode.le
        or op == ParamOpCode.gt
        or op == ParamOpCode.ge
        or op == ParamOpCode.lt_u
        or op == ParamOpCode.le_u
        or op == ParamOpCode.gt_u
        or op == ParamOpCode.ge_u
    ):
        var any_unsigned = (
            op == ParamOpCode.lt_u
            or op == ParamOpCode.le_u
            or op == ParamOpCode.gt_u
            or op == ParamOpCode.ge_u
        )
        for ui in range(len(args)):
            var orig_a = args[ui]
            var u_tid = TypeId.INVALID
            if orig_a.is_valid() and Int(orig_a.raw) < len(expr_store.nodes):
                match expr_store.nodes[Int(orig_a.raw)]:
                    case .param_decl_ref(_, et) | .param_index_ref(
                        _, _, et
                    ) | .value(.int_val(_, et)) | .value(
                        .struct_val(et, _)
                    ) | .value(
                        .simd_val(_, et)
                    ) | .struct_extract(
                        _, _, et
                    ) | .struct_extract_named(
                        _, _, et
                    ):
                        u_tid = et
                    case _:
                        pass
            if not u_tid.is_valid() and ui < len(evaled_args):
                var ev_a = evaled_args[ui]
                if ev_a.is_valid() and Int(ev_a.raw) < len(expr_store.nodes):
                    match expr_store.nodes[Int(ev_a.raw)]:
                        case .value(.int_val(_, et)) | .value(
                            .struct_val(et, _)
                        ) | .value(.simd_val(_, et)) | .param_decl_ref(
                            _, et
                        ) | .param_index_ref(
                            _, _, et
                        ):
                            u_tid = et
                        case _:
                            pass
            if u_tid.is_valid():
                if u_tid in expr_store._unsigned_int_tids:
                    any_unsigned = True
                else:
                    var uct = type_arena.resolve_canonical(u_tid)
                    if uct.is_valid() and Int(uct.raw) < Int(
                        type_arena.count()
                    ):
                        match type_arena.get(uct).kind:
                            case .mlir_int_type(bw_u, is_s_u):
                                if bw_u > 1 and not is_s_u:
                                    any_unsigned = True
                            case .simd_type(dt_eu, _):
                                if case .some(fpvu) = (
                                    _unwrap_param_expr_to_value(
                                        dt_eu, expr_store
                                    )
                                ):
                                    if case .some(dtu) = (
                                        _unwrap_builtin_dtype_scalar(
                                            fpvu,
                                            type_arena,
                                            expr_store,
                                        )
                                    ):
                                        # Unsigned KGEN DType codes: uint=4, uint8..uint256=(dt&0x80)!=0 and (dt&0x40)==0 and (dt&1)==0
                                        if dtu == 4 or (
                                            (dtu & 0x80) != 0
                                            and (dtu & 0x40) == 0
                                            and (dtu & 1) == 0
                                        ):
                                            any_unsigned = True
                            case .struct_type(_, psp_u):
                                if not psp_u.is_empty():
                                    var pvu = type_arena.param_slice_view(psp_u)
                                    if case .some(fpvu2) = (
                                        _unwrap_param_expr_to_value(
                                            pvu[0], expr_store
                                        )
                                    ):
                                        if case .some(dtu2) = (
                                            _unwrap_builtin_dtype_scalar(
                                                fpvu2,
                                                type_arena,
                                                expr_store,
                                            )
                                        ):
                                            if dtu2 == 4 or (
                                                (dtu2 & 0x80) != 0
                                                and (dtu2 & 0x40) == 0
                                                and (dtu2 & 1) == 0
                                            ):
                                                any_unsigned = True
                            case _:
                                pass
            if any_unsigned:
                break
        if any_unsigned:
            if op == ParamOpCode.lt or op == ParamOpCode.lt_u:
                eff_op = ParamOpCode.lt_u
            elif op == ParamOpCode.le or op == ParamOpCode.le_u:
                eff_op = ParamOpCode.le_u
            elif op == ParamOpCode.gt or op == ParamOpCode.gt_u:
                eff_op = ParamOpCode.gt_u
            else:
                eff_op = ParamOpCode.ge_u
        # Unwrap 1-field std integer/SIMD `struct_val` / `simd_val` operands
        # (e.g. `UInt64(0xFFFF_FFFF_FFFF_FFFF) > UInt64(1)` -> `struct_val(SIMD, [int/bigint])`).
        if len(evaled_pvs) == 2:
            var uw_pvs = List[PValue](capacity=2)
            for ui2 in range(2):
                var cur_pv = evaled_pvs[ui2]
                for _ in range(3):
                    var stepped = False
                    if case .simd_val(sfsp, _) = cur_pv:
                        if sfsp.count == 1:
                            var sfa = expr_store._snapshot_args(sfsp)
                            if (
                                len(sfa) == 1
                                and sfa[0].is_valid()
                                and Int(sfa[0].raw) < len(expr_store.nodes)
                            ):
                                if case .value(inner_pv) = (
                                    expr_store.nodes[Int(sfa[0].raw)]
                                ):
                                    cur_pv = inner_pv
                                    stepped = True
                    elif case .struct_val(sv_t_c, sfsp2) = cur_pv:
                        if (
                            sfsp2.count == 1
                            and type_arena.is_std_int_or_simd_type(sv_t_c)
                        ):
                            var sfa2 = expr_store._snapshot_args(sfsp2)
                            if (
                                len(sfa2) == 1
                                and sfa2[0].is_valid()
                                and Int(sfa2[0].raw) < len(expr_store.nodes)
                            ):
                                if case .value(inner_pv2) = (
                                    expr_store.nodes[Int(sfa2[0].raw)]
                                ):
                                    cur_pv = inner_pv2
                                    stepped = True
                    if not stepped:
                        break
                uw_pvs.append(cur_pv)
            if case .int_val(la_u, _) = uw_pvs[0]:
                if case .int_val(rb_u, _) = uw_pvs[1]:
                    if any_unsigned:
                        var ua = UInt64(la_u)
                        var ub = UInt64(rb_u)
                        if eff_op == ParamOpCode.lt_u:
                            return EvalResult.ok(PValue.bool_val(ua < ub))
                        if eff_op == ParamOpCode.le_u:
                            return EvalResult.ok(PValue.bool_val(ua <= ub))
                        if eff_op == ParamOpCode.gt_u:
                            return EvalResult.ok(PValue.bool_val(ua > ub))
                        return EvalResult.ok(PValue.bool_val(ua >= ub))
                    else:
                        if eff_op == ParamOpCode.lt:
                            return EvalResult.ok(PValue.bool_val(la_u < rb_u))
                        if eff_op == ParamOpCode.le:
                            return EvalResult.ok(PValue.bool_val(la_u <= rb_u))
                        if eff_op == ParamOpCode.gt:
                            return EvalResult.ok(PValue.bool_val(la_u > rb_u))
                        return EvalResult.ok(PValue.bool_val(la_u >= rb_u))
            # Mixed or dual bigint comparison (e.g. `0xFFFF_FFFF_FFFF_FFFF > 1`)
            var a_is_bi = False
            var a_sp = SliceSpan.EMPTY
            var a_neg = False
            var a_has = False
            if case .bigint_val(sa_u, na_u, _) = uw_pvs[0]:
                a_is_bi = True
                a_sp = sa_u
                a_neg = na_u
                a_has = True
            elif case .int_val(ia_u, _) = uw_pvs[0]:
                var ua_m = UInt64(ia_u) if any_unsigned else (
                    UInt64(-ia_u) if ia_u < 0 else UInt64(ia_u)
                )
                a_neg = False if any_unsigned else (ia_u < 0)
                var la_limbs = List[UInt32]()
                la_limbs.append(UInt32(ua_m & 0xFFFF_FFFF))
                if (ua_m >> 32) != 0:
                    la_limbs.append(UInt32(ua_m >> 32))
                a_sp = expr_store.push_bigint_limbs(ImmSpan(la_limbs))
                a_has = True
            var b_is_bi = False
            var b_sp = SliceSpan.EMPTY
            var b_neg = False
            var b_has = False
            if case .bigint_val(sb_u, nb_u, _) = uw_pvs[1]:
                b_is_bi = True
                b_sp = sb_u
                b_neg = nb_u
                b_has = True
            elif case .int_val(ib_u, _) = uw_pvs[1]:
                var ub_m = UInt64(ib_u) if any_unsigned else (
                    UInt64(-ib_u) if ib_u < 0 else UInt64(ib_u)
                )
                b_neg = False if any_unsigned else (ib_u < 0)
                var lb_limbs = List[UInt32]()
                lb_limbs.append(UInt32(ub_m & 0xFFFF_FFFF))
                if (ub_m >> 32) != 0:
                    lb_limbs.append(UInt32(ub_m >> 32))
                b_sp = expr_store.push_bigint_limbs(ImmSpan(lb_limbs))
                b_has = True
            if a_has and b_has and (a_is_bi or b_is_bi):
                if case .some(bres_u) = fold_bigint_op(
                    eff_op,
                    a_sp,
                    a_neg,
                    b_sp,
                    b_neg,
                    result_tid,
                    expr_store,
                ):
                    return EvalResult.ok(bres_u)
    handled = False
    return EvalResult.ok(PValue.none_val())


@inline(.never)
def _eval_pe_param_op_float_mark_and_fold(
    op: ParamOpCode,
    result_tid: TypeId,
    args: List[ParamExprId],
    mut evaled_args: List[ParamExprId],
    evaled_pvs: List[PValue],
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
) -> EvalResult:
    for i in range(len(evaled_args)):
        var ea_i = evaled_args[i]
        if ea_i.is_valid() and Int(ea_i.raw) < len(expr_store.nodes):
            match expr_store.nodes[Int(ea_i.raw)]:
                case .param_decl_ref(_, et) | .param_index_ref(
                    _, _, et
                ) | .param_op(_, _, et) | .apply(_, _, et) | .struct_extract(
                    _, _, et
                ) | .struct_extract_named(
                    _, _, et
                ):
                    var ect = type_arena.resolve_canonical(et)
                    if ect.is_valid() and Int(ect.raw) < Int(
                        type_arena.count()
                    ):
                        match type_arena.get(ect).kind:
                            case .pop_float_literal_type() | .non_struct_type():
                                expr_store.mark_may_be_float_type(et)
                            case .mlir_opaque_type(osym):
                                if StringInterner.is_float_mlir_sym(osym):
                                    expr_store.mark_may_be_float_type(et)
                            case .simd_type(dt_e, _):
                                var is_flt_dt = True
                                if case .some(fpv) = (
                                    _unwrap_param_expr_to_value(
                                        dt_e, expr_store
                                    )
                                ):
                                    if case .some(dt) = (
                                        _unwrap_builtin_dtype_scalar(
                                            fpv, type_arena, expr_store
                                        )
                                    ):
                                        is_flt_dt = (dt & 0x40) != 0 or (
                                            dt >= 6 and dt <= 9
                                        )
                                if is_flt_dt:
                                    expr_store.mark_may_be_float_type(et)
                            case _:
                                pass
                case _:
                    pass
    if op == ParamOpCode.data_to_str and len(evaled_pvs) >= 1:
        if case .some(msg_sym) = _extract_data_to_str_msg(
            evaled_pvs[0], evaled_args[0], args[0], expr_store
        ):
            return EvalResult.ok(PValue.string_val(msg_sym))
    if op == ParamOpCode.float_literal_isa and len(evaled_pvs) == 2:
        if case .some(fl_bits) = _unwrap_std_float_literal_struct(
            evaled_pvs[0], type_arena, expr_store
        ):
            var fl_tid = type_arena.intern(TypeKind.pop_float_literal_type())
            expr_store.mark_float_literal_type(fl_tid)
            evaled_args[0] = expr_store.intern(
                ParamExprNode.value(PValue.float_val(fl_bits, fl_tid))
            )
    var eff_op = op
    var uc_handled = False
    var uc_res = _eval_pe_param_op_unsigned_cmp(
        op,
        result_tid,
        args,
        evaled_args,
        evaled_pvs,
        type_arena,
        expr_store,
        eff_op,
        uc_handled,
    )
    if uc_handled:
        return uc_res^
    var nspan = expr_store.push_args(ImmSpan(evaled_args))
    var folded_pid = expr_store.fold_param_op(eff_op, nspan, result_tid)
    if case .value(fpv) = expr_store.nodes[Int(folded_pid.raw)]:
        return EvalResult.ok(fpv)
    return EvalResult.ok(PValue.symbolic_param_expr(folded_pid))


@inline(.never)
def _eval_pe_param_op(
    pid: ParamExprId,
    op: ParamOpCode,
    args_span: SliceSpan,
    result_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    var args = expr_store._snapshot_args(args_span)
    var sc_handled = False
    var sc_res = _eval_pe_param_op_short_circuit(
        pid,
        op,
        args,
        result_tid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
        sc_handled,
    )
    if sc_handled:
        return sc_res^
    var evaled_args = List[ParamExprId](capacity=len(args))
    var evaled_pvs = List[PValue](capacity=len(args))
    for i in range(len(args)):
        var ar = eval_param_expr_with_inliner(
            args[i],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
        if ar.kind == EvalOutcomeKind.error_poisoned:
            return ar^
        evaled_pvs.append(ar.value)
        evaled_args.append(_pvalue_to_param_expr(expr_store, ar.value))
    var ac_handled = False
    var ac_res = _eval_pe_param_op_arith_cmp(
        op,
        result_tid,
        evaled_pvs,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
        ac_handled,
    )
    if ac_handled:
        return ac_res^
    return _eval_pe_param_op_float_mark_and_fold(
        op,
        result_tid,
        args,
        evaled_args,
        evaled_pvs,
        type_arena,
        expr_store,
    )


@inline(.never)
def _eval_pe_non_op_compound(
    pid: ParamExprId,
    node: ParamExprNode,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    match node:
        case .apply(_, _, _) | .struct_extract(_, _, _) | .struct_extract_named(
            _, _, _
        ) | .param_identical(_) | .bind_params(_, _, _) | .get_witness(
            _, _, _, _
        ):
            return _eval_pe_apply_extract(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case _:
            return _eval_pe_traits_and_lists(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )


def eval_param_expr_with_inliner(
    pid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
    emit_div_zero_error: Bool = False,
) -> EvalResult:
    """Stage-1/2 evaluator with ApplyInlinerMemo dispatch, MOCO-4110/4525 branch refinement, and downcast support.
    """
    if not ctx.budget.consume_step():
        if ctx.budget.was_cancelled:
            return EvalResult.failed(DiagId.INVALID)
        var did = ctx._emit_diag(
            diag,
            "comptime-step-limit",
            span,
            "comptime evaluation exceeded step limit",
        )
        return EvalResult.failed(did)
    if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
        return EvalResult.ok(PValue.symbolic_param_expr(pid))
    if ctx.pe_eval_depth >= 256:
        return EvalResult.ok(PValue.symbolic_param_expr(pid))

    ctx.pe_eval_depth += 1
    var node = expr_store.nodes[Int(pid.raw)]
    var res: EvalResult
    match node:
        case .param_op(op, args_span, result_tid):
            res = _eval_pe_param_op(
                pid,
                op,
                args_span,
                result_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case .value(_) | .param_decl_ref(_, _) | .param_index_ref(
            _, _, _
        ) | .quote_node(_) | .type_param(_, _) | .unpacked(_):
            res = _eval_pe_leaves_and_refs(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case _:
            res = _eval_pe_non_op_compound(
                pid,
                node,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
    ctx.pe_eval_depth -= 1
    return res^


def _extract_data_to_str_msg(
    start_pv: PValue,
    start_eid: ParamExprId,
    orig_eid: ParamExprId,
    expr_store: ParamExprStore,
) -> Optional[UInt32]:
    if case .string_val(sym) = start_pv:
        if sym != 0:
            return sym
    var stack = List[ParamExprId]()
    if orig_eid.is_valid():
        stack.append(orig_eid)
    if start_eid.is_valid():
        stack.append(start_eid)
    match start_pv:
        case .symbolic_param_expr(se):
            stack.append(se)
        case .generator_val(_, gspan) | .struct_val(_, gspan) | .param_list_val(
            _, gspan
        ):
            var gargs = expr_store._snapshot_args(gspan)
            for i in range(len(gargs) - 1, -1, -1):
                stack.append(gargs[i])
        case _:
            pass
    var seen = Set[ParamExprId]()
    var steps = 0
    while len(stack) > 0 and steps < 64:
        var cur = stack.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= len(expr_store.nodes)
            or cur in seen
        ):
            continue
        seen.add(cur)
        steps += 1
        match expr_store.nodes[Int(cur.raw)]:
            case .value(pv):
                match pv:
                    case .string_val(sym):
                        if sym != 0:
                            return sym
                    case .symbolic_param_expr(se):
                        stack.append(se)
                    case .generator_val(_, gspan) | .struct_val(
                        _, gspan
                    ) | .param_list_val(_, gspan):
                        var gargs = expr_store._snapshot_args(gspan)
                        for i in range(len(gargs) - 1, -1, -1):
                            stack.append(gargs[i])
                    case _:
                        pass
            case .apply(fn_e, aspan, _):
                var aargs = expr_store._snapshot_args(aspan)
                for i in range(len(aargs) - 1, -1, -1):
                    stack.append(aargs[i])
                stack.append(fn_e)
            case .param_op(_, aspan, _):
                var aargs = expr_store._snapshot_args(aspan)
                for i in range(len(aargs) - 1, -1, -1):
                    stack.append(aargs[i])
            case .struct_extract(be, _, _) | .struct_extract_named(
                be, _, _
            ) | .quote_node(be):
                stack.append(be)
            case _:
                pass
    return None


def _eval_param_expr_slice_if_needed(
    fspan: SliceSpan,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
    mut out_changed: Bool,
    mut out_span: SliceSpan,
    mut out_err: EvalResult,
    splice_unpacked: Bool = False,
) -> Bool:
    out_changed = False
    out_span = fspan
    if fspan.is_empty():
        return True
    var fields = expr_store._snapshot_args(fspan)
    var new_fields = List[ParamExprId](capacity=len(fields))
    for i in range(len(fields)):
        var is_unp_el = False
        if splice_unpacked:
            var chk_u = fields[i]
            for _ in range(4):
                if not chk_u.is_valid() or Int(chk_u.raw) >= len(
                    expr_store.nodes
                ):
                    break
                if case .value(.symbolic_param_expr(se_u)) = expr_store.nodes[
                    Int(chk_u.raw)
                ]:
                    chk_u = se_u
                    continue
                break
            if chk_u.is_valid() and Int(chk_u.raw) < len(expr_store.nodes):
                if case .unpacked(_) = expr_store.nodes[Int(chk_u.raw)]:
                    is_unp_el = True
        var fr = eval_param_expr_with_inliner(
            fields[i],
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
        if fr.kind == EvalOutcomeKind.error_poisoned:
            out_err = fr^
            return False
        if is_unp_el:
            if case .param_list_val(_, unp_sp) = fr.value:
                var unp_els = expr_store._snapshot_args(unp_sp)
                for ui in range(len(unp_els)):
                    new_fields.append(unp_els[ui])
                out_changed = True
                continue
        var npe = _pvalue_to_param_expr(expr_store, fr.value)
        if npe != fields[i]:
            out_changed = True
        new_fields.append(npe)
    if out_changed:
        out_span = expr_store.push_args(ImmSpan(new_fields))
    return True


def _try_unwrap_type_pe(
    pe: ParamExprId,
    expr_store: ParamExprStore,
) -> Tuple[Bool, Bool, TypeId]:
    """If `pe` unwraps directly to `.value(.type_val | .singleton_val)`, returns `(True, is_singleton, tid)`.
    """
    var cur = pe
    var steps = 0
    while steps < 8 and cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        if case .value(pv) = expr_store.nodes[Int(cur.raw)]:
            match pv:
                case .symbolic_param_expr(inner):
                    cur = inner
                    steps += 1
                    continue
                case .type_val(tv):
                    return (True, False, tv)
                case .singleton_val(tv):
                    return (True, True, tv)
                case _:
                    return (False, False, TypeId.INVALID)
        return (False, False, TypeId.INVALID)
    return (False, False, TypeId.INVALID)


struct _TypeEvalFrame(Copyable, Deinitable, Movable):
    var tid: TypeId
    var post: Bool
    var prev_cycle_seen: Bool
    var pre_diag_total: Int
    var pre_deferred_len: Int
    var pe_evals: List[Tuple[Int, ParamExprId]]

    def __init__(out self, tid: TypeId):
        self.tid = tid
        self.post = False
        self.prev_cycle_seen = False
        self.pre_diag_total = 0
        self.pre_deferred_len = 0
        self.pe_evals = List[Tuple[Int, ParamExprId]]()

    def __init__(
        out self,
        tid: TypeId,
        post: Bool,
        prev_cycle_seen: Bool,
        pre_diag_total: Int,
        pre_deferred_len: Int,
        var pe_evals: List[Tuple[Int, ParamExprId]],
    ):
        self.tid = tid
        self.post = post
        self.prev_cycle_seen = prev_cycle_seen
        self.pre_diag_total = pre_diag_total
        self.pre_deferred_len = pre_deferred_len
        self.pe_evals = pe_evals^


def _unwind_type_eval_worklist(
    mut work: List[_TypeEvalFrame], mut ctx: EvalContext
):
    while len(work) > 0:
        var f = work.pop()
        if f.post:
            ctx.active_type_evals.discard(f.tid)
            ctx.type_eval_cycle_seen = f.prev_cycle_seen


def _lookup_eval_tid_res(
    in_tid: TypeId,
    type_arena: TypeArena,
    local_res: Dict[UInt64, TypeId],
    memo: Dict[UInt64, TypeId],
    emit_div_zero_error: Bool,
) -> TypeId:
    if not in_tid.is_valid():
        return in_tid
    var ct = type_arena.resolve_canonical(in_tid)
    if not ct.is_valid():
        return in_tid
    var mk = (UInt64(ct.raw) << 1) | (
        UInt64(1) if emit_div_zero_error else UInt64(0)
    )
    if case .some(r) = local_res.find(mk):
        return r
    if case .some(r) = memo.find(mk):
        return r
    return ct


@inline(.never)
def _eval_type_id_pre_compound(
    c_tv: TypeId,
    tk: TypeKind,
    memo_key: UInt64,
    prev_cycle_seen: Bool,
    pre_diag_total: Int,
    pre_deferred_len: Int,
    mut work: List[_TypeEvalFrame],
    mut local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> Optional[EvalResult]:
    match tk:
        case .param_decl_type(did):
            var b_canon = TypeId.INVALID
            if case .some(bv) = ctx.lookup_decl(did):
                var b_tid = TypeId.INVALID
                if case .type_val(tv) = bv:
                    b_tid = tv
                elif case .singleton_val(tv) = bv:
                    b_tid = tv
                if b_tid.is_valid():
                    var bc = type_arena.resolve_canonical(b_tid)
                    if bc.is_valid() and bc != c_tv:
                        b_canon = bc
            if b_canon.is_valid():
                work.append(
                    _TypeEvalFrame(
                        c_tv,
                        True,
                        prev_cycle_seen,
                        pre_diag_total,
                        pre_deferred_len,
                        List[Tuple[Int, ParamExprId]](),
                    )
                )
                work.append(_TypeEvalFrame(b_canon))
            else:
                ctx.active_type_evals.discard(c_tv)
                var hit_c = ctx.type_eval_cycle_seen
                ctx.type_eval_cycle_seen = prev_cycle_seen or hit_c
                local_res[memo_key] = c_tv
                if (
                    not hit_c
                    and diag.total_count() == pre_diag_total
                    and len(ctx.deferred_errors) == pre_deferred_len
                ):
                    ctx.sync_type_eval_memo()
                    ctx.type_eval_memo[memo_key] = c_tv
        case .struct_type(_, pspan) | .fn_literal(_, pspan):
            var pview = type_arena.param_slice_view(pspan)
            if len(pview) == 0:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                local_res[memo_key] = c_tv
                if (
                    diag.total_count() == pre_diag_total
                    and len(ctx.deferred_errors) == pre_deferred_len
                ):
                    ctx.sync_type_eval_memo()
                    ctx.type_eval_memo[memo_key] = c_tv
            else:
                var plist = List[ParamExprId](capacity=len(pview))
                for pi in range(len(pview)):
                    plist.append(pview[pi])
                var pe_evals = List[Tuple[Int, ParamExprId]]()
                var child_tids = List[TypeId]()
                var step_err: Optional[EvalResult] = None
                for pi in range(len(plist)):
                    var u = _try_unwrap_type_pe(plist[pi], expr_store)
                    if u[0]:
                        if not ctx.budget.consume_step():
                            if ctx.budget.was_cancelled:
                                step_err = EvalResult.failed(DiagId.INVALID)
                                break
                            var did = ctx._emit_diag(
                                diag,
                                "comptime-step-limit",
                                span,
                                "comptime evaluation exceeded step limit",
                            )
                            step_err = EvalResult.failed(did)
                            break
                        if u[2].is_valid():
                            child_tids.append(u[2])
                    else:
                        var pr = eval_param_expr_with_inliner(
                            plist[pi],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            inliner,
                            diag,
                            span,
                            emit_div_zero_error,
                        )
                        if pr.kind == EvalOutcomeKind.error_poisoned:
                            step_err = pr^
                            break
                        pe_evals.append(
                            (
                                pi,
                                _pvalue_to_param_expr(expr_store, pr.value),
                            )
                        )
                if step_err:
                    ctx.active_type_evals.discard(c_tv)
                    ctx.type_eval_cycle_seen = prev_cycle_seen
                    _unwind_type_eval_worklist(work, ctx)
                    return step_err^
                work.append(
                    _TypeEvalFrame(
                        c_tv,
                        True,
                        prev_cycle_seen,
                        pre_diag_total,
                        pre_deferred_len,
                        pe_evals^,
                    )
                )
                var ci = len(child_tids) - 1
                while ci >= 0:
                    work.append(_TypeEvalFrame(child_tids[ci]))
                    ci -= 1
        case .fn_type(pspan, aspan, ret_tid, _):
            var pspan_v = pspan
            var aspan_v = aspan
            var ret_v = ret_tid
            var pspecs = List[FnParamSpec]()
            var pv = type_arena.fn_param_slice_view(pspan_v)
            for i in range(len(pv)):
                pspecs.append(pv[i])
            var aspecs = List[FnParamSpec]()
            var av = type_arena.fn_param_slice_view(aspan_v)
            for i in range(len(av)):
                aspecs.append(av[i])
            var pe_evals = List[Tuple[Int, ParamExprId]]()
            var child_tids = List[TypeId]()
            var step_err: Optional[EvalResult] = None
            for i in range(len(pspecs)):
                if pspecs[i].type_id.is_valid():
                    child_tids.append(pspecs[i].type_id)
                if pspecs[i].default_expr.is_valid():
                    var dr = eval_param_expr_with_inliner(
                        pspecs[i].default_expr,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                    if dr.kind == EvalOutcomeKind.error_poisoned:
                        step_err = dr^
                        break
                    pe_evals.append(
                        (i, _pvalue_to_param_expr(expr_store, dr.value))
                    )
            if not step_err:
                var n_p = len(pspecs)
                for i in range(len(aspecs)):
                    if aspecs[i].type_id.is_valid():
                        child_tids.append(aspecs[i].type_id)
                    if aspecs[i].default_expr.is_valid():
                        var dr = eval_param_expr_with_inliner(
                            aspecs[i].default_expr,
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            inliner,
                            diag,
                            span,
                            emit_div_zero_error,
                        )
                        if dr.kind == EvalOutcomeKind.error_poisoned:
                            step_err = dr^
                            break
                        pe_evals.append(
                            (
                                n_p + i,
                                _pvalue_to_param_expr(expr_store, dr.value),
                            )
                        )
            if step_err:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                _unwind_type_eval_worklist(work, ctx)
                return step_err^
            if ret_v.is_valid():
                child_tids.append(ret_v)
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    pe_evals^,
                )
            )
            var ci = len(child_tids) - 1
            while ci >= 0:
                work.append(_TypeEvalFrame(child_tids[ci]))
                ci -= 1
        case _:
            pass
    return None


@inline(.never)
def _eval_type_id_pre_sig_tuple_wrap(
    c_tv: TypeId,
    tk: TypeKind,
    memo_key: UInt64,
    prev_cycle_seen: Bool,
    pre_diag_total: Int,
    pre_deferred_len: Int,
    mut work: List[_TypeEvalFrame],
    mut local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> Optional[EvalResult]:
    match tk:
        case .type_signature(pspan):
            var pspecs = List[FnParamSpec]()
            var pv = type_arena.fn_param_slice_view(pspan)
            for i in range(len(pv)):
                pspecs.append(pv[i])
            var pe_evals = List[Tuple[Int, ParamExprId]]()
            var child_tids = List[TypeId]()
            var step_err: Optional[EvalResult] = None
            for i in range(len(pspecs)):
                if pspecs[i].type_id.is_valid():
                    child_tids.append(pspecs[i].type_id)
                if pspecs[i].default_expr.is_valid():
                    var dr = eval_param_expr_with_inliner(
                        pspecs[i].default_expr,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        inliner,
                        diag,
                        span,
                        emit_div_zero_error,
                    )
                    if dr.kind == EvalOutcomeKind.error_poisoned:
                        step_err = dr^
                        break
                    pe_evals.append(
                        (i, _pvalue_to_param_expr(expr_store, dr.value))
                    )
            if step_err:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                _unwind_type_eval_worklist(work, ctx)
                return step_err^
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    pe_evals^,
                )
            )
            var ci = len(child_tids) - 1
            while ci >= 0:
                work.append(_TypeEvalFrame(child_tids[ci]))
                ci -= 1
        case .tuple_type(tspan):
            var tv = type_arena.type_slice_view(tspan)
            if len(tv) == 0:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                local_res[memo_key] = c_tv
                if (
                    diag.total_count() == pre_diag_total
                    and len(ctx.deferred_errors) == pre_deferred_len
                ):
                    ctx.sync_type_eval_memo()
                    ctx.type_eval_memo[memo_key] = c_tv
            else:
                var tlist = List[TypeId](capacity=len(tv))
                for i in range(len(tv)):
                    tlist.append(tv[i])
                work.append(
                    _TypeEvalFrame(
                        c_tv,
                        True,
                        prev_cycle_seen,
                        pre_diag_total,
                        pre_deferred_len,
                        List[Tuple[Int, ParamExprId]](),
                    )
                )
                var ci = len(tlist) - 1
                while ci >= 0:
                    work.append(_TypeEvalFrame(tlist[ci]))
                    ci -= 1
        case (
            .meta_type(inner)
            | .some_trait(inner)
            | .param_list_type(inner)
            | .pointer_type(inner, _, _)
            | .ref_type(inner, _, _)
        ):
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    List[Tuple[Int, ParamExprId]](),
                )
            )
            work.append(_TypeEvalFrame(inner))
        case _:
            pass
    return None


@inline(.never)
def _eval_type_id_pre_simd_proj_union(
    c_tv: TypeId,
    tk: TypeKind,
    memo_key: UInt64,
    prev_cycle_seen: Bool,
    pre_diag_total: Int,
    pre_deferred_len: Int,
    mut work: List[_TypeEvalFrame],
    mut local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> Optional[EvalResult]:
    match tk:
        case .simd_type(dt_e, sz_e):
            var sz_e_v = sz_e
            var pe_evals = List[Tuple[Int, ParamExprId]]()
            var dtr = eval_param_expr_with_inliner(
                dt_e,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if dtr.kind == EvalOutcomeKind.error_poisoned:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                _unwind_type_eval_worklist(work, ctx)
                return dtr^
            pe_evals.append((0, _pvalue_to_param_expr(expr_store, dtr.value)))
            var szr = eval_param_expr_with_inliner(
                sz_e_v,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if szr.kind == EvalOutcomeKind.error_poisoned:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                _unwind_type_eval_worklist(work, ctx)
                return szr^
            pe_evals.append((1, _pvalue_to_param_expr(expr_store, szr.value)))
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    pe_evals^,
                )
            )
        case .pop_array_type(sz_e, elt_tid):
            var elt_v = elt_tid
            var szr = eval_param_expr_with_inliner(
                sz_e,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if szr.kind == EvalOutcomeKind.error_poisoned:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                _unwind_type_eval_worklist(work, ctx)
                return szr^
            var pe_evals: List[Tuple[Int, ParamExprId]] = [
                (0, _pvalue_to_param_expr(expr_store, szr.value))
            ]
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    pe_evals^,
                )
            )
            work.append(_TypeEvalFrame(elt_v))
        case .type_projection(base_t, _, p_arg):
            var p_arg_v = p_arg
            var pe_evals = List[Tuple[Int, ParamExprId]]()
            if p_arg_v.is_valid():
                var pr = eval_param_expr_with_inliner(
                    p_arg_v,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inliner,
                    diag,
                    span,
                    emit_div_zero_error,
                )
                if pr.kind == EvalOutcomeKind.error_poisoned:
                    ctx.active_type_evals.discard(c_tv)
                    ctx.type_eval_cycle_seen = prev_cycle_seen
                    _unwind_type_eval_worklist(work, ctx)
                    return pr^
                pe_evals.append(
                    (0, _pvalue_to_param_expr(expr_store, pr.value))
                )
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    pe_evals^,
                )
            )
            work.append(_TypeEvalFrame(base_t))
        case (
            .variant_type(pe) | .untagged_union_type(pe) | .pop_union_type(pe)
        ):
            var pr = eval_param_expr_with_inliner(
                pe,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if pr.kind == EvalOutcomeKind.error_poisoned:
                ctx.active_type_evals.discard(c_tv)
                ctx.type_eval_cycle_seen = prev_cycle_seen
                _unwind_type_eval_worklist(work, ctx)
                return pr^
            var pe_evals: List[Tuple[Int, ParamExprId]] = [
                (0, _pvalue_to_param_expr(expr_store, pr.value))
            ]
            work.append(
                _TypeEvalFrame(
                    c_tv,
                    True,
                    prev_cycle_seen,
                    pre_diag_total,
                    pre_deferred_len,
                    pe_evals^,
                )
            )
        case _:
            ctx.active_type_evals.discard(c_tv)
            ctx.type_eval_cycle_seen = prev_cycle_seen
            local_res[memo_key] = c_tv
            if (
                diag.total_count() == pre_diag_total
                and len(ctx.deferred_errors) == pre_deferred_len
            ):
                ctx.sync_type_eval_memo()
                ctx.type_eval_memo[memo_key] = c_tv
    return None


@inline(.never)
def _eval_type_id_pre_step(
    c_tv: TypeId,
    memo_key: UInt64,
    mut work: List[_TypeEvalFrame],
    mut local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> Optional[EvalResult]:
    ctx.sync_type_eval_memo()
    if case .some(cached) = ctx.type_eval_memo.find(memo_key):
        local_res[memo_key] = cached
        return None
    if memo_key in local_res:
        return None
    if c_tv in ctx.active_type_evals:
        ctx.type_eval_cycle_seen = True
        local_res[memo_key] = c_tv
        return None
    var prev_cycle_seen = ctx.type_eval_cycle_seen
    ctx.type_eval_cycle_seen = False
    ctx.active_type_evals.add(c_tv)
    var pre_diag_total = diag.total_count()
    var pre_deferred_len = len(ctx.deferred_errors)
    var tk = type_arena.get(c_tv).kind
    match tk:
        case .param_decl_type(_) | .struct_type(_, _) | .fn_literal(
            _, _
        ) | .fn_type(_, _, _, _):
            return _eval_type_id_pre_compound(
                c_tv,
                tk,
                memo_key,
                prev_cycle_seen,
                pre_diag_total,
                pre_deferred_len,
                work,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case .type_signature(_) | .tuple_type(_) | .meta_type(_) | .some_trait(
            _
        ) | .param_list_type(_) | .pointer_type(_, _, _) | .ref_type(_, _, _):
            return _eval_type_id_pre_sig_tuple_wrap(
                c_tv,
                tk,
                memo_key,
                prev_cycle_seen,
                pre_diag_total,
                pre_deferred_len,
                work,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
        case _:
            return _eval_type_id_pre_simd_proj_union(
                c_tv,
                tk,
                memo_key,
                prev_cycle_seen,
                pre_diag_total,
                pre_deferred_len,
                work,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )


@inline(.never)
def _eval_type_id_post_compound(
    c_tv: TypeId,
    tk: TypeKind,
    frame: _TypeEvalFrame,
    emit_div_zero_error: Bool,
    local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
) -> TypeId:
    var out_tid = c_tv
    match tk:
        case .param_decl_type(did):
            if case .some(bv) = ctx.lookup_decl(did):
                var b_tid = TypeId.INVALID
                if case .type_val(tv) = bv:
                    b_tid = tv
                elif case .singleton_val(tv) = bv:
                    b_tid = tv
                if b_tid.is_valid():
                    var b_canon = type_arena.resolve_canonical(b_tid)
                    if b_canon.is_valid() and b_canon != c_tv:
                        out_tid = _lookup_eval_tid_res(
                            b_canon,
                            type_arena,
                            local_res,
                            ctx.type_eval_memo,
                            emit_div_zero_error,
                        )
        case .struct_type(sd, pspan):
            var sd_val = sd
            var pview = type_arena.param_slice_view(pspan)
            var plist = List[ParamExprId](capacity=len(pview))
            for pi in range(len(pview)):
                plist.append(pview[pi])
            var pe_map = Dict[Int, ParamExprId]()
            for ei in range(len(frame.pe_evals)):
                pe_map[frame.pe_evals[ei][0]] = frame.pe_evals[ei][1]
            var new_p = List[ParamExprId](capacity=len(plist))
            var changed = False
            for pi in range(len(plist)):
                var u = _try_unwrap_type_pe(plist[pi], expr_store)
                if u[0]:
                    var nt = _lookup_eval_tid_res(
                        u[2],
                        type_arena,
                        local_res,
                        ctx.type_eval_memo,
                        emit_div_zero_error,
                    )
                    var np = _pvalue_to_param_expr(
                        expr_store,
                        PValue.singleton_val(nt) if u[1] else PValue.type_val(
                            nt
                        ),
                    )
                    if np != plist[pi]:
                        changed = True
                    new_p.append(np)
                else:
                    var np = pe_map.get(pi, plist[pi])
                    if np != plist[pi]:
                        changed = True
                    new_p.append(np)
            if changed:
                out_tid = type_arena.intern(
                    TypeKind.struct_type(
                        sd_val,
                        type_arena.intern_param_slice(ImmSpan(new_p)),
                    )
                )
        case .fn_literal(decl, pspan):
            var decl_val = decl
            var pview = type_arena.param_slice_view(pspan)
            var plist = List[ParamExprId](capacity=len(pview))
            for pi in range(len(pview)):
                plist.append(pview[pi])
            var pe_map = Dict[Int, ParamExprId]()
            for ei in range(len(frame.pe_evals)):
                pe_map[frame.pe_evals[ei][0]] = frame.pe_evals[ei][1]
            var new_p = List[ParamExprId](capacity=len(plist))
            var changed = False
            for pi in range(len(plist)):
                var u = _try_unwrap_type_pe(plist[pi], expr_store)
                if u[0]:
                    var nt = _lookup_eval_tid_res(
                        u[2],
                        type_arena,
                        local_res,
                        ctx.type_eval_memo,
                        emit_div_zero_error,
                    )
                    var np = _pvalue_to_param_expr(
                        expr_store,
                        PValue.singleton_val(nt) if u[1] else PValue.type_val(
                            nt
                        ),
                    )
                    if np != plist[pi]:
                        changed = True
                    new_p.append(np)
                else:
                    var np = pe_map.get(pi, plist[pi])
                    if np != plist[pi]:
                        changed = True
                    new_p.append(np)
            if changed:
                out_tid = type_arena.intern(
                    TypeKind.fn_literal(
                        decl_val,
                        type_arena.intern_param_slice(ImmSpan(new_p)),
                    )
                )
        case .fn_type(pspan, aspan, ret_tid, midx):
            var pspan_v = pspan
            var aspan_v = aspan
            var ret_v = ret_tid
            var midx_v = midx
            var pe_map = Dict[Int, ParamExprId]()
            for ei in range(len(frame.pe_evals)):
                pe_map[frame.pe_evals[ei][0]] = frame.pe_evals[ei][1]
            var pspecs = List[FnParamSpec]()
            var pv = type_arena.fn_param_slice_view(pspan_v)
            for i in range(len(pv)):
                pspecs.append(pv[i])
            var aspecs = List[FnParamSpec]()
            var av = type_arena.fn_param_slice_view(aspan_v)
            for i in range(len(av)):
                aspecs.append(av[i])
            var p_changed = False
            var new_pspecs = List[FnParamSpec](capacity=len(pspecs))
            for i in range(len(pspecs)):
                var sp = pspecs[i]
                var ntid = _lookup_eval_tid_res(
                    sp.type_id,
                    type_arena,
                    local_res,
                    ctx.type_eval_memo,
                    emit_div_zero_error,
                ) if sp.type_id.is_valid() else sp.type_id
                var ndef = pe_map.get(
                    i, sp.default_expr
                ) if sp.default_expr.is_valid() else sp.default_expr
                if ntid != sp.type_id or ndef != sp.default_expr:
                    p_changed = True
                new_pspecs.append(
                    FnParamSpec(
                        sp.name_sym,
                        ntid,
                        sp.convention,
                        sp.passing,
                        sp.has_default,
                        ndef,
                    )
                )
            var n_p = len(pspecs)
            var a_changed = False
            var new_aspecs = List[FnParamSpec](capacity=len(aspecs))
            for i in range(len(aspecs)):
                var sp = aspecs[i]
                var ntid = _lookup_eval_tid_res(
                    sp.type_id,
                    type_arena,
                    local_res,
                    ctx.type_eval_memo,
                    emit_div_zero_error,
                ) if sp.type_id.is_valid() else sp.type_id
                var ndef = pe_map.get(
                    n_p + i, sp.default_expr
                ) if sp.default_expr.is_valid() else sp.default_expr
                if ntid != sp.type_id or ndef != sp.default_expr:
                    a_changed = True
                new_aspecs.append(
                    FnParamSpec(
                        sp.name_sym,
                        ntid,
                        sp.convention,
                        sp.passing,
                        sp.has_default,
                        ndef,
                    )
                )
            var new_ret = _lookup_eval_tid_res(
                ret_v,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            ) if ret_v.is_valid() else ret_v
            if p_changed or a_changed or new_ret != ret_v:
                var out_pspan = type_arena.intern_fn_param_slice(
                    ImmSpan(new_pspecs)
                ) if p_changed else pspan_v
                var out_aspan = type_arena.intern_fn_param_slice(
                    ImmSpan(new_aspecs)
                ) if a_changed else aspan_v
                out_tid = type_arena.intern(
                    TypeKind.fn_type(out_pspan, out_aspan, new_ret, midx_v)
                )
        case _:
            pass
    return out_tid


@inline(.never)
def _eval_type_id_post_other(
    c_tv: TypeId,
    tk: TypeKind,
    frame: _TypeEvalFrame,
    emit_div_zero_error: Bool,
    local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
) -> TypeId:
    var out_tid = c_tv
    match tk:
        case .type_signature(pspan):
            var pspan_v = pspan
            var pe_map = Dict[Int, ParamExprId]()
            for ei in range(len(frame.pe_evals)):
                pe_map[frame.pe_evals[ei][0]] = frame.pe_evals[ei][1]
            var pspecs = List[FnParamSpec]()
            var pv = type_arena.fn_param_slice_view(pspan_v)
            for i in range(len(pv)):
                pspecs.append(pv[i])
            var changed = False
            var new_pspecs = List[FnParamSpec](capacity=len(pspecs))
            for i in range(len(pspecs)):
                var sp = pspecs[i]
                var ntid = _lookup_eval_tid_res(
                    sp.type_id,
                    type_arena,
                    local_res,
                    ctx.type_eval_memo,
                    emit_div_zero_error,
                ) if sp.type_id.is_valid() else sp.type_id
                var ndef = pe_map.get(
                    i, sp.default_expr
                ) if sp.default_expr.is_valid() else sp.default_expr
                if ntid != sp.type_id or ndef != sp.default_expr:
                    changed = True
                new_pspecs.append(
                    FnParamSpec(
                        sp.name_sym,
                        ntid,
                        sp.convention,
                        sp.passing,
                        sp.has_default,
                        ndef,
                    )
                )
            if changed:
                out_tid = type_arena.intern(
                    TypeKind.type_signature(
                        type_arena.intern_fn_param_slice(ImmSpan(new_pspecs))
                    )
                )
        case .tuple_type(tspan):
            var tv = type_arena.type_slice_view(tspan)
            var tlist = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                tlist.append(tv[i])
            var new_t = List[TypeId](capacity=len(tlist))
            var changed = False
            for i in range(len(tlist)):
                var nt = _lookup_eval_tid_res(
                    tlist[i],
                    type_arena,
                    local_res,
                    ctx.type_eval_memo,
                    emit_div_zero_error,
                )
                if nt != tlist[i]:
                    changed = True
                new_t.append(nt)
            if changed:
                out_tid = type_arena.intern(
                    TypeKind.tuple_type(
                        type_arena.intern_type_slice(ImmSpan(new_t))
                    )
                )
        case .meta_type(inner):
            var ni = _lookup_eval_tid_res(
                inner,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            if ni != inner:
                out_tid = type_arena.intern(TypeKind.meta_type(ni))
        case .some_trait(inner):
            var ni = _lookup_eval_tid_res(
                inner,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            if ni != inner:
                out_tid = type_arena.intern(TypeKind.some_trait(ni))
        case .param_list_type(inner):
            var ni = _lookup_eval_tid_res(
                inner,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            if ni != inner:
                out_tid = type_arena.intern(TypeKind.param_list_type(ni))
        case .pointer_type(inner, addr, is_mut):
            var addr_v = addr
            var is_mut_v = is_mut
            var ni = _lookup_eval_tid_res(
                inner,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            if ni != inner:
                out_tid = type_arena.intern(
                    TypeKind.pointer_type(ni, addr_v, is_mut_v)
                )
        case .ref_type(inner, oid, addr):
            var oid_v = oid
            var addr_v = addr
            var ni = _lookup_eval_tid_res(
                inner,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            if ni != inner:
                out_tid = type_arena.intern(
                    TypeKind.ref_type(ni, oid_v, addr_v)
                )
        case .simd_type(dt_e, sz_e):
            var ndt = frame.pe_evals[0][1]
            var nsz = frame.pe_evals[1][1]
            if ndt != dt_e or nsz != sz_e:
                out_tid = type_arena.intern(TypeKind.simd_type(ndt, nsz))
        case .pop_array_type(sz_e, elt_tid):
            var nsz = frame.pe_evals[0][1]
            var nelt = _lookup_eval_tid_res(
                elt_tid,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            if nsz != sz_e or nelt != elt_tid:
                out_tid = type_arena.intern(TypeKind.pop_array_type(nsz, nelt))
        case .type_projection(base_t, md, p_arg):
            var md_v = md
            var p_arg_v = p_arg
            var nb = _lookup_eval_tid_res(
                base_t,
                type_arena,
                local_res,
                ctx.type_eval_memo,
                emit_div_zero_error,
            )
            var np = p_arg_v
            if len(frame.pe_evals) > 0:
                np = frame.pe_evals[0][1]
            if nb != base_t or np != p_arg_v:
                out_tid = type_arena.intern(
                    TypeKind.type_projection(nb, md_v, np)
                )
        case .variant_type(pe):
            var npe = frame.pe_evals[0][1]
            if npe != pe:
                out_tid = type_arena.intern(TypeKind.variant_type(npe))
        case .untagged_union_type(pe):
            var npe = frame.pe_evals[0][1]
            if npe != pe:
                out_tid = type_arena.intern(TypeKind.untagged_union_type(npe))
        case .pop_union_type(pe):
            var npe = frame.pe_evals[0][1]
            if npe != pe:
                out_tid = type_arena.intern(TypeKind.pop_union_type(npe))
        case _:
            pass
    return out_tid


@inline(.never)
def _eval_type_id_post_step(
    c_tv: TypeId,
    memo_key: UInt64,
    frame: _TypeEvalFrame,
    emit_div_zero_error: Bool,
    mut local_res: Dict[UInt64, TypeId],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    diag: DiagnosticEngine,
):
    var tk = type_arena.get(c_tv).kind
    var out_tid: TypeId
    match tk:
        case .param_decl_type(_) | .struct_type(_, _) | .fn_literal(
            _, _
        ) | .fn_type(_, _, _, _):
            out_tid = _eval_type_id_post_compound(
                c_tv,
                tk,
                frame,
                emit_div_zero_error,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
            )
        case _:
            out_tid = _eval_type_id_post_other(
                c_tv,
                tk,
                frame,
                emit_div_zero_error,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
            )
    ctx.active_type_evals.discard(c_tv)
    var hit_cycle = ctx.type_eval_cycle_seen
    ctx.type_eval_cycle_seen = frame.prev_cycle_seen or hit_cycle
    local_res[memo_key] = out_tid
    if (
        not hit_cycle
        and diag.total_count() == frame.pre_diag_total
        and len(ctx.deferred_errors) == frame.pre_deferred_len
    ):
        ctx.sync_type_eval_memo()
        ctx.type_eval_memo[memo_key] = out_tid


def _eval_type_id_if_needed(
    tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> Tuple[TypeId, Optional[EvalResult]]:
    if not tid.is_valid():
        return (tid, None)
    var root_ct = type_arena.resolve_canonical(tid)
    if not root_ct.is_valid() or Int(root_ct.raw) >= Int(type_arena.count()):
        return (tid, None)
    ctx.sync_type_eval_memo()
    var dz_bit = UInt64(1) if emit_div_zero_error else UInt64(0)
    var root_mk = (UInt64(root_ct.raw) << 1) | dz_bit
    if case .some(cached_tid) = ctx.type_eval_memo.find(root_mk):
        return (cached_tid, None)
    if root_ct in ctx.active_type_evals:
        ctx.type_eval_cycle_seen = True
        return (root_ct, None)

    var local_res = Dict[UInt64, TypeId]()
    var work: List[_TypeEvalFrame] = [_TypeEvalFrame(root_ct)]

    while len(work) > 0:
        var frame = work.pop()
        var in_tid = frame.tid
        if not in_tid.is_valid():
            continue
        var c_tv = type_arena.resolve_canonical(in_tid)
        if not c_tv.is_valid() or Int(c_tv.raw) >= Int(type_arena.count()):
            continue
        var memo_key = (UInt64(c_tv.raw) << 1) | dz_bit

        if not frame.post:
            var pre_err = _eval_type_id_pre_step(
                c_tv,
                memo_key,
                work,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if pre_err:
                return (tid, pre_err^)
        else:
            _eval_type_id_post_step(
                c_tv,
                memo_key,
                frame,
                emit_div_zero_error,
                local_res,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                diag,
            )
    return (local_res.get(root_mk, root_ct), None)


def _eval_composite_pvalue_if_needed(
    pv: PValue,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    var changed = False
    var new_span = SliceSpan.EMPTY
    var err_res = EvalResult.ok(pv)
    match pv:
        case .struct_val(st_tid, fspan):
            var tr = _eval_type_id_if_needed(
                st_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr[1]:
                return tr[1].value().copy()
            if not _eval_param_expr_slice_if_needed(
                fspan,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
                changed,
                new_span,
                err_res,
            ):
                return err_res^
            if changed or tr[0] != st_tid:
                return EvalResult.ok(
                    PValue.struct_val(tr[0], new_span if changed else fspan)
                )
            return EvalResult.ok(pv)
        case .enum_val(et_tid, tag, fspan):
            var tr = _eval_type_id_if_needed(
                et_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr[1]:
                return tr[1].value().copy()
            if not _eval_param_expr_slice_if_needed(
                fspan,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
                changed,
                new_span,
                err_res,
            ):
                return err_res^
            if changed or tr[0] != et_tid:
                return EvalResult.ok(
                    PValue.enum_val(tr[0], tag, new_span if changed else fspan)
                )
            return EvalResult.ok(pv)
        case .param_list_val(lt_tid, espan):
            var tr = _eval_type_id_if_needed(
                lt_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr[1]:
                return tr[1].value().copy()
            if not _eval_param_expr_slice_if_needed(
                espan,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
                changed,
                new_span,
                err_res,
                splice_unpacked=True,
            ):
                return err_res^
            if changed or tr[0] != lt_tid:
                return EvalResult.ok(
                    PValue.param_list_val(tr[0], new_span if changed else espan)
                )
            return EvalResult.ok(pv)
        case .simd_val(espan, st_tid):
            var tr = _eval_type_id_if_needed(
                st_tid,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
            )
            if tr[1]:
                return tr[1].value().copy()
            if not _eval_param_expr_slice_if_needed(
                espan,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
                changed,
                new_span,
                err_res,
            ):
                return err_res^
            if changed or tr[0] != st_tid:
                return EvalResult.ok(
                    PValue.simd_val(new_span if changed else espan, tr[0])
                )
            return EvalResult.ok(pv)
        case .generator_val(gd, gspan):
            if not _eval_param_expr_slice_if_needed(
                gspan,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                inliner,
                diag,
                span,
                emit_div_zero_error,
                changed,
                new_span,
                err_res,
            ):
                return err_res^
            if changed:
                return EvalResult.ok(PValue.generator_val(gd, new_span))
            return EvalResult.ok(pv)
        case _:
            return EvalResult.ok(pv)


def _fixed_shift_bitwidth_for_type(
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    tid: TypeId,
) -> Tuple[Int64, String]:
    """Returns `(bitwidth, type_label)` for fixed-width integral types (`#6545`).
    Returns `(0, "")` for arbitrary-precision `IntLiteral` or unknown/symbolic types.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
        return (Int64(0), String(""))
    var ct = type_arena.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return (Int64(0), String(""))
    match type_arena.get(ct).kind:
        case .pop_int_literal_type():
            return (Int64(0), String(""))
        case .mlir_int_type(bits, is_signed):
            if bits > 1:
                var lbl = String("si" if is_signed else "ui", String(bits))
                return (Int64(bits), String("scalar<", lbl, ">"))
        case .simd_type(dt_pe, _):
            if dt_pe.is_valid() and Int(dt_pe.raw) < len(expr_store.nodes):
                if case .value(.dtype_val(dt)) = expr_store.nodes[
                    Int(dt_pe.raw)
                ]:
                    if dt == 3 or dt == 4 or (dt >= 134 and dt <= 145):
                        if case .some(bsz) = kgen_dtype_byte_size(dt):
                            var bw = bsz * 8
                            var dnm = String("index")
                            if dt == 134:
                                dnm = String("ui8")
                            elif dt == 135:
                                dnm = String("si8")
                            elif dt == 136:
                                dnm = String("ui16")
                            elif dt == 137:
                                dnm = String("si16")
                            elif dt == 138:
                                dnm = String("ui32")
                            elif dt == 139:
                                dnm = String("si32")
                            elif dt == 140:
                                dnm = String("ui64")
                            elif dt == 141:
                                dnm = String("si64")
                            elif dt == 142:
                                dnm = String("ui128")
                            elif dt == 143:
                                dnm = String("si128")
                            elif dt == 144:
                                dnm = String("ui256")
                            elif dt == 145:
                                dnm = String("si256")
                            return (bw, String("scalar<", dnm, ">"))
        case _:
            pass
    return (Int64(0), String(""))


def _eval_struct_or_enum_fields_if_needed(
    pv: PValue,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    return _eval_composite_pvalue_if_needed(
        pv,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )


def _eval_param_cond_moco4110(
    select_pid: ParamExprId,
    cond_eid: ParamExprId,
    t_eid: ParamExprId,
    f_eid: ParamExprId,
    result_tid: TypeId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut inliner: ApplyInlinerMemo,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    emit_div_zero_error: Bool,
) -> EvalResult:
    """MOCO-4110: stack-returned conditional evaluation with WhereAssumptionSet refinement and DeferredBranchError.
    """
    var cres = eval_param_expr_with_inliner(
        cond_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error,
    )
    if cres.kind == EvalOutcomeKind.error_poisoned:
        return cres^

    var cond_verdict = prove_bool_expr(
        ctx, type_arena, expr_store, origin_arena, trait_arena, cres.value
    )
    if cond_verdict == TriBool.yes:
        return eval_param_expr_with_inliner(
            t_eid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )
    if cond_verdict == TriBool.no:
        return eval_param_expr_with_inliner(
            f_eid,
            ctx,
            type_arena,
            expr_store,
            origin_arena,
            trait_arena,
            inliner,
            diag,
            span,
            emit_div_zero_error,
        )

    var cond_sym = _pvalue_to_param_expr(expr_store, cres.value)
    # Speculatively evaluate both arms under refined WhereAssumptionSet
    var t_tok = ctx.begin_speculative_diags()
    var t_guard = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        cond_sym, expr_store, trait_arena, invert=False
    )
    var t_res = eval_param_expr_with_inliner(
        t_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error=True,
    )
    ctx.pop_assumption_scope(t_guard)
    ctx.end_speculative_diags(t_tok, diag, commit=False)

    var f_tok = ctx.begin_speculative_diags()
    var f_guard = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        cond_sym, expr_store, trait_arena, invert=True
    )
    var f_res = eval_param_expr_with_inliner(
        f_eid,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        inliner,
        diag,
        span,
        emit_div_zero_error=True,
    )
    ctx.pop_assumption_scope(f_guard)
    ctx.end_speculative_diags(f_tok, diag, commit=False)

    var t_err = t_res.kind == EvalOutcomeKind.error_poisoned
    var f_err = f_res.kind == EvalOutcomeKind.error_poisoned

    if t_err and f_err:
        ctx.commit_speculative_diags(t_tok, diag)
        ctx.commit_speculative_diags(f_tok, diag)
        return t_res^

    var t_val_eid = _pvalue_to_param_expr(expr_store, t_res.value)
    var f_val_eid = _pvalue_to_param_expr(expr_store, f_res.value)
    var sel_args: List[ParamExprId] = [cond_sym, t_val_eid, f_val_eid]
    var sel_span = expr_store.push_args(ImmSpan(sel_args))
    var sym_sel = expr_store.fold_param_op(
        ParamOpCode.select, sel_span, result_tid
    )

    if t_err:
        if case .error_pval(tdid) = t_res.value:
            ctx.record_deferred_branch_error(
                DeferredBranchError(sym_sel, True, tdid), t_tok
            )
        ctx.commit_speculative_diags(f_tok, diag)
    elif f_err:
        ctx.commit_speculative_diags(t_tok, diag)
        if case .error_pval(fdid) = f_res.value:
            ctx.record_deferred_branch_error(
                DeferredBranchError(sym_sel, False, fdid), f_tok
            )
    else:
        ctx.commit_speculative_diags(t_tok, diag)
        ctx.commit_speculative_diags(f_tok, diag)

    if case .value(spv) = expr_store.nodes[Int(sym_sel.raw)]:
        return EvalResult.ok(spv)
    return EvalResult.ok(PValue.symbolic_param_expr(sym_sel))


union BuiltinOpKind(Equatable, Hashable, ImplicitlyCopyable):
    """Compact Stage-1 BuiltinFunctionFolder IR op (03 §2.1)."""

    case eval_expr(ParamExprId)
    case param_assert(ParamExprId, UInt32, FileSpan)
    case comptime_if(ParamExprId, SliceSpan, SliceSpan)
    case ret_expr(ParamExprId)


@fieldwise_init
struct BuiltinFunctionBody(Copyable, Deinitable):
    var fn_decl: DeclId
    var ops: List[BuiltinOpKind]
    var branch_ops: List[BuiltinOpKind]


def fold_builtin_fn(
    body: BuiltinFunctionBody,
    arg_bindings: Dict[DeclId, PValue],
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut diag: DiagnosticEngine,
    interner: StringInterner,
    call_span: FileSpan,
) -> EvalResult:
    """Stage-1 BuiltinFunctionFolder (`@always_inline("builtin")`) with MOCO-2839 param.assert fix.
    """
    if ctx.budget.call_depth >= ctx.budget.max_call_depth:
        var did = ctx._emit_diag(
            diag,
            "comptime-recursion-limit",
            call_span,
            "builtin folder exceeded max call depth",
        )
        return EvalResult.failed(did)

    ctx.budget.call_depth += 1
    var saved_frame_len = len(ctx.frames)
    _ = ctx.push_frame()
    for entry in arg_bindings.items():
        ctx.bind_decl(entry.key, entry.value)

    var result = _fold_builtin_ops(
        ImmSpan(body.ops),
        body,
        ctx,
        type_arena,
        expr_store,
        origin_arena,
        trait_arena,
        diag,
        interner,
        call_span,
    )
    ctx.pop_frame(saved_frame_len)
    ctx.budget.call_depth -= 1
    return result^


def _fold_builtin_ops(
    ops: ImmSpan[BuiltinOpKind, _],
    body: BuiltinFunctionBody,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut diag: DiagnosticEngine,
    interner: StringInterner,
    call_span: FileSpan,
) -> EvalResult:
    var last_val = EvalResult.ok(PValue.none_val())
    for i in range(len(ops)):
        match ops[i]:
            case .eval_expr(eid):
                var r = eval_param_expr(
                    eid,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    diag,
                    call_span,
                    emit_div_zero_error=True,
                )
                if r.kind == EvalOutcomeKind.error_poisoned:
                    return r^
                last_val = r^
            case .param_assert(cond_eid, msg_sym, assert_span):
                # MOCO-2839: never silently drop ParamAssertOp inside Stage-1 folding!
                var cr = eval_param_expr(
                    cond_eid,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    diag,
                    assert_span,
                    emit_div_zero_error=True,
                )
                if cr.kind == EvalOutcomeKind.error_poisoned:
                    return cr^
                var verdict = prove_bool_expr(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    cr.value,
                )
                if verdict == TriBool.no:
                    var msg_str = String(interner.resolve_ref(msg_sym))
                    var full_msg = String(
                        "comptime assertion failed: ", msg_str
                    ) if msg_str.byte_length() > 0 else String(
                        "comptime assertion failed"
                    )
                    var did = ctx._emit_diag(
                        diag, "comptime-assert-failed", call_span, full_msg
                    )
                    if assert_span.file.is_valid():
                        diag.add_note(
                            did, assert_span, "assertion declared here"
                        )
                    return EvalResult.failed(did)
                elif verdict == TriBool.unknown:
                    # Symbolic condition: bail out of pure folding so Stage 2/3 retains ParamAssertOp!
                    return EvalResult(
                        EvalOutcomeKind.symbolic,
                        PValue.symbolic_param_expr(cond_eid),
                    )
            case .comptime_if(cond_eid, t_span, f_span):
                var cr = eval_param_expr(
                    cond_eid,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    diag,
                    call_span,
                )
                if cr.kind == EvalOutcomeKind.error_poisoned:
                    return cr^
                var verdict = prove_bool_expr(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    cr.value,
                )
                if verdict == TriBool.yes:
                    var t_view = t_span.view(ImmSpan(body.branch_ops))
                    return _fold_builtin_ops(
                        t_view,
                        body,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        diag,
                        interner,
                        call_span,
                    )
                elif verdict == TriBool.no:
                    var f_view = f_span.view(ImmSpan(body.branch_ops))
                    return _fold_builtin_ops(
                        f_view,
                        body,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        diag,
                        interner,
                        call_span,
                    )
                return EvalResult(
                    EvalOutcomeKind.symbolic,
                    PValue.symbolic_param_expr(cond_eid),
                )
            case .ret_expr(eid):
                return eval_param_expr(
                    eid,
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    diag,
                    call_span,
                    emit_div_zero_error=True,
                )
    return last_val^


# ----------------------------------------------------------------------
# Stage 2: Tarjan SCC Recursive Generator Check, ApplyInliner, LiftAndFoldApply, ReorderParamOps, MOCO-4635
# ----------------------------------------------------------------------


struct GeneratorCallGraph(Movable):
    """Static generator call graph with O(|V| + |E|) Tarjan SCC detection (03 §2.2).
    """

    var adj: Dict[DeclId, List[DeclId]]
    var nodes: List[DeclId]
    var recursive_sccs: Set[DeclId]

    def __init__(out self):
        self.adj = Dict[DeclId, List[DeclId]]()
        self.nodes = List[DeclId]()
        self.recursive_sccs = Set[DeclId]()

    def add_edge(mut self, caller: DeclId, callee: DeclId):
        if caller not in self.nodes:
            self.nodes.append(caller)
        if callee not in self.nodes:
            self.nodes.append(callee)
        ref bucket = self.adj.setdefault(caller, List[DeclId]())
        if callee not in bucket:
            bucket.append(callee)

    def compute_tarjan_sccs(mut self) -> List[List[DeclId]]:
        self.recursive_sccs.clear()
        var index_counter = 0
        var indices = Dict[DeclId, Int]()
        var lowlink = Dict[DeclId, Int]()
        var on_stack = Set[DeclId]()
        var scc_stack = List[DeclId]()
        var all_sccs = List[List[DeclId]]()

        # Iterative Tarjan DFS
        for ni in range(len(self.nodes)):
            var root = self.nodes[ni]
            if root in indices:
                continue
            var call_stack = List[Tuple[DeclId, Int]]()
            indices[root] = index_counter
            lowlink[root] = index_counter
            index_counter += 1
            on_stack.add(root)
            scc_stack.append(root)
            call_stack.append((root, 0))

            while len(call_stack) > 0:
                var top_idx = len(call_stack) - 1
                var v = call_stack[top_idx][0]
                var edge_i = call_stack[top_idx][1]
                var neighbors = self.adj.find(v).or_else(List[DeclId]())
                if edge_i < len(neighbors):
                    call_stack[top_idx] = (v, edge_i + 1)
                    var w = neighbors[edge_i]
                    if w not in indices:
                        indices[w] = index_counter
                        lowlink[w] = index_counter
                        index_counter += 1
                        on_stack.add(w)
                        scc_stack.append(w)
                        call_stack.append((w, 0))
                    elif w in on_stack:
                        var lw = lowlink.find(v).or_else(0)
                        var iw = indices.find(w).or_else(0)
                        if iw < lw:
                            lowlink[v] = iw
                else:
                    _ = call_stack.pop()
                    if len(call_stack) > 0:
                        var parent = call_stack[len(call_stack) - 1][0]
                        var lp = lowlink.find(parent).or_else(0)
                        var lv = lowlink.find(v).or_else(0)
                        if lv < lp:
                            lowlink[parent] = lv
                    var lv_fin = lowlink.find(v).or_else(0)
                    var iv_fin = indices.find(v).or_else(0)
                    if lv_fin == iv_fin:
                        var scc = List[DeclId]()
                        while len(scc_stack) > 0:
                            var w = scc_stack.pop()
                            on_stack.discard(w)
                            scc.append(w)
                            if w == v:
                                break
                        var is_self_loop = False
                        if len(scc) == 1:
                            var only = scc[0]
                            var nbrs = self.adj.find(only).or_else(
                                List[DeclId]()
                            )
                            if only in nbrs:
                                is_self_loop = True
                        if len(scc) > 1 or is_self_loop:
                            for si in range(len(scc)):
                                self.recursive_sccs.add(scc[si])
                        all_sccs.append(scc^)
        return all_sccs^


def _mix_u64(var x: UInt64) -> UInt64:
    x = (x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9
    x = (x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB
    return x ^ (x >> 31)


def _compute_env_frames_hash(ctx: EvalContext) -> UInt64:
    var any_non_empty = False
    var idx = len(ctx.frames) - 1
    while idx >= 0:
        ref f = ctx.frames[idx]
        if len(f.decl_slots) > 0 or len(f.local_slots) > 0:
            any_non_empty = True
            break
        var p = f.parent_frame_idx
        if p == 0xFFFF_FFFF or Int(p) >= idx:
            break
        idx = Int(p)
    if not any_non_empty:
        return 0

    var h = UInt64(0x517C_C1B7_2722_0A95)
    idx = len(ctx.frames) - 1
    while idx >= 0:
        ref f = ctx.frames[idx]
        if len(f.decl_slots) > 0 or len(f.local_slots) > 0:
            var fh = _mix_u64(
                (UInt64(len(f.decl_slots)) * 0x9E37_79B9_7F4A_7C15)
                ^ (UInt64(len(f.local_slots)) * 0xBF58_476D_1CE4_E5B9)
            )
            for entry in f.decl_slots.items():
                var eh = _mix_u64(
                    (hash(entry.key) ^ 0xD1B5_4A32_D192_ED03)
                    ^ (hash(entry.value) * 0x9E37_79B9_7F4A_7C15)
                )
                fh ^= eh
            for entry in f.local_slots.items():
                var eh = _mix_u64(
                    (hash(entry.key) ^ 0x94D0_49BB_1331_11EB)
                    ^ (hash(entry.value) * 0x9E37_79B9_7F4A_7C15)
                )
                fh ^= eh
            h = _mix_u64(h ^ fh)
        var p = f.parent_frame_idx
        if p == 0xFFFF_FFFF or Int(p) >= idx:
            break
        idx = Int(p)
    return h if h != 0 else 1


@fieldwise_init
struct ApplyEvalCacheKey(Equatable, Hashable, TrivialRegisterPassable):
    """Cache key for ApplyInlinerMemo.eval_result_cache including ComptimeEnvFrame hash and div-zero mode.
    """

    var gen_decl: DeclId
    var args_span: SliceSpan
    var env_hash: UInt64
    var emit_div_zero_error: Bool


struct ApplyInlinerMemo(Movable):
    """Stage-2 O(|V|) DAG generator inliner with Tarjan SCC guard and EvalBudget depth limit.
    """

    var call_graph: GeneratorCallGraph
    var body_templates: Dict[DeclId, ParamExprId]
    var witness_templates: Dict[UInt64, ParamExprId]
    var materialized_cache: Dict[Tuple[DeclId, SliceSpan], ParamExprId]
    var eval_result_cache: Dict[ApplyEvalCacheKey, EvalResult]

    def __init__(out self):
        self.call_graph = GeneratorCallGraph()
        self.body_templates = Dict[DeclId, ParamExprId]()
        self.witness_templates = Dict[UInt64, ParamExprId]()
        self.materialized_cache = Dict[Tuple[DeclId, SliceSpan], ParamExprId]()
        self.eval_result_cache = Dict[ApplyEvalCacheKey, EvalResult]()

    def inline_apply(
        mut self,
        gen_decl: DeclId,
        args: ImmSpan[ParamExprId, _],
        mut ctx: EvalContext,
        mut expr_store: ParamExprStore,
        mut type_arena: TypeArena,
        mut origin_arena: OriginArena,
        trait_arena: TraitRefArena,
        mut diag: DiagnosticEngine,
        span: FileSpan,
        emit_div_zero_error: Bool = False,
    ) -> EvalResult:
        if ctx.budget.call_depth >= ctx.budget.max_call_depth:
            var did = ctx._emit_diag(
                diag,
                "comptime-recursion-limit",
                span,
                "recursive generator instantiation exceeded max call depth",
            )
            return EvalResult.failed(did)

        var args_span = expr_store.push_args(args)
        var cache_key = (gen_decl, args_span)
        var env_hash = _compute_env_frames_hash(ctx)
        var eval_cache_key = ApplyEvalCacheKey(
            gen_decl, args_span, env_hash, emit_div_zero_error
        )
        var can_cache_eval = (
            not ctx.assumptions.has_assumptions()
            and len(ctx.active_spec_stack) == 0
        )
        if can_cache_eval:
            if case .some(cached_res) = self.eval_result_cache.find(
                eval_cache_key
            ):
                return cached_res.copy()

        if case .some(cached) = self.materialized_cache.find(cache_key):
            var prev_deferred = len(ctx.deferred_errors)
            var prev_diags = diag.total_count()
            ctx.budget.call_depth += 1
            var res = eval_param_expr_with_inliner(
                cached,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                self,
                diag,
                span,
                emit_div_zero_error=emit_div_zero_error,
            )
            ctx.budget.call_depth -= 1
            if (
                can_cache_eval
                and res.kind != EvalOutcomeKind.error_poisoned
                and not ctx.assumptions.has_assumptions()
                and len(ctx.active_spec_stack) == 0
                and len(ctx.deferred_errors) == prev_deferred
                and diag.total_count() == prev_diags
                and _compute_env_frames_hash(ctx) == env_hash
            ):
                self.eval_result_cache[eval_cache_key] = res.copy()
            return res^

        if case .some(tmpl) = self.body_templates.find(gen_decl):
            var prev_deferred = len(ctx.deferred_errors)
            var prev_diags = diag.total_count()
            ctx.budget.call_depth += 1
            var repl = IndexParameterReplacer.full(args)
            var inst = repl.replace_expr(
                tmpl, expr_store, type_arena, origin_arena, diag, span
            )
            self.materialized_cache[cache_key] = inst
            var res = eval_param_expr_with_inliner(
                inst,
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                self,
                diag,
                span,
                emit_div_zero_error=emit_div_zero_error,
            )
            ctx.budget.call_depth -= 1
            if (
                can_cache_eval
                and res.kind != EvalOutcomeKind.error_poisoned
                and not ctx.assumptions.has_assumptions()
                and len(ctx.active_spec_stack) == 0
                and len(ctx.deferred_errors) == prev_deferred
                and diag.total_count() == prev_diags
                and _compute_env_frames_hash(ctx) == env_hash
            ):
                self.eval_result_cache[eval_cache_key] = res.copy()
            return res^

        return EvalResult.ok(
            PValue.symbolic_param_expr(
                expr_store.intern(
                    ParamExprNode.apply(
                        expr_store.intern(
                            ParamExprNode.param_decl_ref(
                                gen_decl, type_arena.type_type()
                            )
                        ),
                        args_span,
                        type_arena.type_type(),
                    )
                )
            )
        )


def _expr_min_required_scope_depth(
    pid: ParamExprId, expr_store: ParamExprStore
) -> Int:
    """Returns 0 if independent of runtime/unquoted params, or >0 if guarded by QuoteNode/select/param_ref.
    """
    if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
        return 0
    var stack: List[ParamExprId] = [pid]
    var seen = Set[ParamExprId]()
    var max_dep = 0
    while len(stack) > 0:
        var cur = stack.pop()
        if (
            not cur.is_valid()
            or Int(cur.raw) >= len(expr_store.nodes)
            or cur in seen
        ):
            continue
        seen.add(cur)
        match expr_store.nodes[Int(cur.raw)]:
            case .quote_node(_) | .param_decl_ref(_, _):
                return 1
            case .param_index_ref(d, _, _):
                var req = Int(d) + 1
                if req > max_dep:
                    max_dep = req
            case .param_op(op, args_span, _):
                if op == ParamOpCode.select:
                    # Guardrail: never hoist out of POC::Cond / select short-circuit arms
                    return 1
                var args = expr_store._snapshot_args(args_span)
                for i in range(len(args)):
                    stack.append(args[i])
            case .apply(fe, args_span, _):
                stack.append(fe)
                var args = expr_store._snapshot_args(args_span)
                for i in range(len(args)):
                    stack.append(args[i])
            case _:
                pass
    return max_dep


def can_hoist_param_expr(
    pid: ParamExprId,
    current_scope_depth: Int,
    target_scope_depth: Int,
    expr_store: ParamExprStore,
) -> Bool:
    """LiftAndFoldApply guardrail (03 §2.2): only hoist when pure & all referenced params are bound at target scope.
    """
    if target_scope_depth >= current_scope_depth:
        return False
    var req = _expr_min_required_scope_depth(pid, expr_store)
    return req == 0


@fieldwise_init
struct Stage2ParamOpItem(Copyable, Deinitable, Equatable):
    """Represents ParamDeclareOp / ParamAssertOp / EvalOp for ReorderParamOps.
    """

    var is_declare: Bool
    var is_assert: Bool
    var decl_id: DeclId
    var expr: ParamExprId
    var deps: List[DeclId]


def reorder_param_ops(
    ops: ImmSpan[Stage2ParamOpItem, _]
) -> List[Stage2ParamOpItem]:
    """ReorderParamOps (03 §2.2): moves ParamDeclareOps to entry and ParamAssertOps right after their last dependency.
    """
    var declares = List[Stage2ParamOpItem]()
    var others = List[Stage2ParamOpItem]()
    var asserts = List[Stage2ParamOpItem]()
    for i in range(len(ops)):
        var op = ops[i].copy()
        if op.is_declare:
            declares.append(op^)
        elif op.is_assert:
            asserts.append(op^)
        else:
            others.append(op^)

    var out = List[Stage2ParamOpItem]()
    var emitted_decls = Set[DeclId]()
    for i in range(len(declares)):
        emitted_decls.add(declares[i].decl_id)
        out.append(declares[i].copy())
        # Emit any assert whose dependencies are all already declared
        var remaining_asserts = List[Stage2ParamOpItem]()
        for ai in range(len(asserts)):
            var all_met = True
            for di in range(len(asserts[ai].deps)):
                if asserts[ai].deps[di] not in emitted_decls:
                    all_met = False
                    break
            if all_met:
                out.append(asserts[ai].copy())
            else:
                remaining_asserts.append(asserts[ai].copy())
        asserts = remaining_asserts^

    for i in range(len(others)):
        out.append(others[i].copy())
    for i in range(len(asserts)):
        out.append(asserts[i].copy())
    return out^


def canonicalize_stage2_param_expr(
    pid: ParamExprId,
    mut ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut diag: DiagnosticEngine,
    span: FileSpan = FileSpan.INVALID,
) -> ParamExprId:
    """Stage-2 MOCO-4635 canonicalization: param_list_get(param_list_tabulate(N, Mapper), i) -> apply(Mapper, [i]).
    """
    if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
        return pid
    if case .param_list_get(list_eid, idx_eid, elem_tid) = expr_store.nodes[
        Int(pid.raw)
    ]:
        var list_eid_c = list_eid
        var idx_eid_c = idx_eid
        var elem_tid_c = elem_tid
        if list_eid_c.is_valid() and Int(list_eid_c.raw) < len(
            expr_store.nodes
        ):
            if case .param_list_tabulate(
                cnt_eid, mapper_eid, _
            ) = expr_store.nodes[Int(list_eid_c.raw)]:
                var cnt_eid_c = cnt_eid
                var mapper_eid_c = mapper_eid
                # Check 0 <= idx_eid < cnt_eid concretely or via WhereAssumptionSet
                var ge_zero = False
                var lt_cnt = False
                if case .some(iv) = expr_store._as_int_val(idx_eid_c):
                    if iv[0] >= 0:
                        ge_zero = True
                        if case .some(cv) = expr_store._as_int_val(cnt_eid_c):
                            if iv[0] < cv[0]:
                                lt_cnt = True
                if not ge_zero:
                    var zero_eid = expr_store.make_int(
                        0, type_arena.intern(TypeKind.mlir_index_type())
                    )
                    var cmp_args: List[ParamExprId] = [idx_eid_c, zero_eid]
                    var cmp_pid = expr_store.fold_param_op(
                        ParamOpCode.ge,
                        expr_store.push_args(ImmSpan(cmp_args)),
                        type_arena.intern(TypeKind.mlir_int_type(1, False)),
                    )
                    if (
                        prove_bool_expr(
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            PValue.symbolic_param_expr(cmp_pid),
                        )
                        == TriBool.yes
                    ):
                        ge_zero = True
                if ge_zero and not lt_cnt:
                    var cmp_args: List[ParamExprId] = [idx_eid_c, cnt_eid_c]
                    var cmp_pid = expr_store.fold_param_op(
                        ParamOpCode.lt,
                        expr_store.push_args(ImmSpan(cmp_args)),
                        type_arena.intern(TypeKind.mlir_int_type(1, False)),
                    )
                    if (
                        prove_bool_expr(
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            PValue.symbolic_param_expr(cmp_pid),
                        )
                        == TriBool.yes
                    ):
                        lt_cnt = True
                if ge_zero and lt_cnt:
                    var app_args: List[ParamExprId] = [idx_eid_c]
                    return expr_store.intern(
                        ParamExprNode.apply(
                            mapper_eid_c,
                            expr_store.push_args(ImmSpan(app_args)),
                            elem_tid_c,
                        )
                    )
    return pid
