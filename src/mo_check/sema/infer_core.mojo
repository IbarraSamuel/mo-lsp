"""Phase 3 Inference core structs, InferHooks thin-fn table, error/poisoning helpers, ref unwrapping, and member lookup."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from std.memory import Pointer
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticRecord,
)
from mo_check.eval.assumptions import (
    EvalOutcomeKind,
    prove_bool_expr,
)
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _unwrap_import_decl,
    eval_comptime_ast_expr,
)
from mo_check.eval.variadics import (
    VariadicElemInfo,
    VariadicElementConformanceOracle,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    TypeConvention,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.sync import CancelToken
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    OriginSetElem,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import (
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.transform import (
    DAG_KIND_TYPE,
    IrPredicateHook,
    run_ir_predicate,
    run_ir_predicate_cached,
    type_contains_error,
    type_contains_error_cached,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.bridge_origins import (
    _origin_mut_opt,
    _pe_to_bool_opt,
    extract_origin_from_pvalue,
)
from mo_check.loader.bridge_types import (
    is_builtin_type_of_callee,
    unwrap_import_decl_cached,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.overload import (
    _extract_struct_type_and_params,
    _ov_is_floating_dtype,
    _ov_unwrap_dtype_pe,
    resolve_implicit_conversion,
)
from mo_check.sema.overload_bounds import (
    collect_and_filter_trait_member_candidates,
    convert_tuple_type_to_tuple_struct,
    filter_struct_trait_method_candidates,
)
from mo_check.sema.param_inf import (
    _extract_operand_pval_and_type,
    _unwrap_import_decl_for_param_inf,
    get_string_type_sema,
    is_nonmaterializable_literal_type,
    is_symbolic_or_deferred_type,
    pre_align_param,
    resolve_nonmaterializable_target_sema,
    resolve_struct_or_alias_type,
    resolve_type_projection_sema,
    subst_mojoc_base_type_params,
    unwrap_import_decl_fast,
    unwrap_upcast_downcast_pe,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    CValue,
    CallOperand,
    CallSyntax,
    ExprDest,
    OverloadSet,
    SolverContext,
    UValue,
    ValueCategory,
    reset_for_error,
)
from mo_check.sema.traits import (
    _type_name_for_diag,
    check_trait_conformance_sema,
    collect_lexical_extensions,
    lookup_trait_member,
    resolve_some_trait_member,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstDefDecl,
    AstMagicKind,
    AstUnaryOp,
    FileAstArena,
)


@always_inline
def p3_expr_key(file_id: FileId, expr_id: ExprId) -> UInt64:
    """File-qualified expression key `(file_id << 32) | expr_id`."""
    return (UInt64(file_id.raw) << 32) | UInt64(expr_id.raw)


def p3_stmt_key(file_id: FileId, stmt_id: StmtId) -> UInt64:
    """File-qualified statement key `(file_id << 32) | stmt_id`."""
    return (UInt64(file_id.raw) << 32) | UInt64(stmt_id.raw)


@always_inline
def p3_import_item_key(file_id: FileId, item_pool_idx: UInt32) -> UInt64:
    """File-qualified import-item key `(file_id << 32) | item_pool_idx`."""
    return (UInt64(file_id.raw) << 32) | UInt64(item_pool_idx)


@fieldwise_init
struct RaisedErrorEntry(Copyable, Movable):
    """One distinct statically raised error type recorded inside a `try` body.
    """

    var type_id: TypeId  # TypeId.INVALID means default `Error`
    var span: FileSpan
    var expr_id: ExprId


struct TryRaiseSet(Copyable, Movable):
    """Ordered, deduplicated set of error types escaping a `try` body
    (`typed-raises-heterogenous.md` & `#7819`)."""

    var entries: List[RaisedErrorEntry]

    def __init__(out self):
        self.entries = List[RaisedErrorEntry]()

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()

    def is_empty(self) -> Bool:
        return len(self.entries) == 0

    def add_raw(mut self, tid: TypeId, span: FileSpan, expr_id: ExprId):
        for i in range(len(self.entries)):
            if self.entries[i].type_id == tid:
                return
        self.entries.append(RaisedErrorEntry(tid, span, expr_id))

    def add_canonical(
        mut self,
        tid: TypeId,
        span: FileSpan,
        expr_id: ExprId,
        types: TypeArena,
    ):
        if tid.is_valid():
            var ct = pre_align_param(tid, types)
            if not ct.is_valid() or Int(ct.raw) >= Int(types.count()):
                return
            if types.is_error_type(ct):
                return
            match types.get(ct).kind:
                case .never_type() | .none_type():
                    return
                case _:
                    pass
            self.add_raw(ct, span, expr_id)
        else:
            self.add_raw(TypeId.INVALID, span, expr_id)


@fieldwise_init
struct ResolvedTryInfo(Copyable, Movable):
    """Phase 3 -> Phase 5 handoff for heterogeneous `try`/`except` statements
    (`typed-raises-heterogenous.md`)."""

    var stmt_key: UInt64
    var handler_is_typed: List[Bool]
    var handler_matched_types: List[List[TypeId]]
    var handler_bound_types: List[TypeId]
    var handler_reachable: List[Bool]
    var unhandled_types: List[TypeId]
    var emitted_unify_error: Bool


@fieldwise_init
struct ResolvedWithItemInfo(Copyable, Movable):
    """Phase 3 -> Phase 5 handoff for one item in a `with` statement."""

    var context_expr: ExprId
    var target_expr: ExprId
    var context_is_lvalue: Bool
    var enter_decl: DeclId
    var enter_result_type: TypeId
    var has_exit: Bool
    var exit_decl: DeclId
    var exit_self_conv: ArgConvention
    var exit_err_decl: DeclId
    var exit_err_self_conv: ArgConvention


@fieldwise_init
struct ResolvedWithInfo(Copyable, Movable):
    """Phase 3 -> Phase 5 handoff for a `with` statement."""

    var stmt_key: UInt64
    var items: List[ResolvedWithItemInfo]


@fieldwise_init
struct UnsafeRefConvSite(Copyable, Movable):
    """Implicit raw `!lit.ref` unsafe origin conversion site (G9)."""

    var span: FileSpan
    var kind: UInt8  # 1 = AnyOrigin->Concrete, 2 = ComptimeOrigin->ImmStatic
    var from_origin: OriginId
    var to_origin: OriginId


@fieldwise_init
struct ResolvedCallArg(Copyable, Movable):
    var expr: ExprId
    var param_index: Int
    var convention: ArgConvention
    var is_variadic: Bool
    var is_star_unpack: Bool


@fieldwise_init
struct ResolvedCallInfo(Copyable, Movable):
    var callee_decl: DeclId
    var callee_fn_type: TypeId
    var receiver_expr: ExprId
    var receiver_convention: ArgConvention
    var is_raising: Bool
    var error_type: TypeId
    var is_diverging: Bool
    var nested_origin_access: UInt8
    var access_sets: SliceSpan
    var capture_origins: SliceSpan
    var result_type: TypeId
    var result_origin: OriginId
    var args: List[ResolvedCallArg]

    def is_nested_ro(self) -> Bool:
        return self.nested_origin_access != FnMetadata.NESTED_UNRESTRICTED


@fieldwise_init
struct ClosureCaptureInfo(Copyable, Movable):
    var captured_decl: DeclId
    var name_sym: UInt32
    var convention: ArgConvention
    var origin: OriginId
    var type_id: TypeId
    var span: FileSpan


@fieldwise_init
struct FnLocalBindingInfo(Copyable, Movable):
    var decl_id: DeclId
    var name_sym: UInt32
    var type_id: TypeId
    var origin: OriginId
    var convention: ArgConvention
    var is_param: Bool
    var is_named_out: Bool
    var is_ref_binding: Bool
    var is_immutable: Bool
    var span: FileSpan


struct Phase3TypedInfo(Copyable, Movable):
    """Typed Phase 3 -> Phase 5 handoff tables (G1/G7/G8/G9)."""

    var expr_cvalues: Dict[UInt64, CValue]
    var call_info: Dict[UInt64, ResolvedCallInfo]
    var expr_ref_decls: Dict[UInt64, DeclId]
    var closure_captures: Dict[DeclId, List[ClosureCaptureInfo]]
    var lambda_captures: Dict[UInt64, List[ClosureCaptureInfo]]
    var lambda_enclosing_fn: Dict[UInt64, DeclId]
    var fn_local_bindings: Dict[DeclId, List[FnLocalBindingInfo]]
    var unsafe_ref_conversions: List[UnsafeRefConvSite]
    var poisoned_decls: Set[DeclId]
    var lambda_access_clause_spans: Dict[UInt64, FileSpan]
    var resolved_try_info: Dict[UInt64, ResolvedTryInfo]
    var resolved_with_info: Dict[UInt64, ResolvedWithInfo]
    # M11 Wave 4A LSP semantic side tables (retained on FileCheckArtifact)
    var type_expr_decls: Dict[UInt64, DeclId]
    var attr_ref_decls: Dict[UInt64, DeclId]
    var kwarg_param_decls: Dict[UInt64, DeclId]
    var import_targets: Dict[UInt64, DeclId]
    var import_item_targets: Dict[UInt64, DeclId]
    var comptime_expr_vals: Dict[UInt64, PValue]
    var stmt_scopes: Dict[UInt64, ScopeId]

    @inline(.never)
    def __init__(out self):
        self.expr_cvalues = Dict[UInt64, CValue]()
        self.call_info = Dict[UInt64, ResolvedCallInfo]()
        self.expr_ref_decls = Dict[UInt64, DeclId]()
        self.closure_captures = Dict[DeclId, List[ClosureCaptureInfo]]()
        self.lambda_captures = Dict[UInt64, List[ClosureCaptureInfo]]()
        self.lambda_enclosing_fn = Dict[UInt64, DeclId]()
        self.fn_local_bindings = Dict[DeclId, List[FnLocalBindingInfo]]()
        self.unsafe_ref_conversions = List[UnsafeRefConvSite]()
        self.poisoned_decls = Set[DeclId]()
        self.lambda_access_clause_spans = Dict[UInt64, FileSpan]()
        self.resolved_try_info = Dict[UInt64, ResolvedTryInfo]()
        self.resolved_with_info = Dict[UInt64, ResolvedWithInfo]()
        self.type_expr_decls = Dict[UInt64, DeclId]()
        self.attr_ref_decls = Dict[UInt64, DeclId]()
        self.kwarg_param_decls = Dict[UInt64, DeclId]()
        self.import_targets = Dict[UInt64, DeclId]()
        self.import_item_targets = Dict[UInt64, DeclId]()
        self.comptime_expr_vals = Dict[UInt64, PValue]()
        self.stmt_scopes = Dict[UInt64, ScopeId]()

    @inline(.never)
    def __init__(out self, *, copy: Self):
        self.expr_cvalues = copy.expr_cvalues.copy()
        self.call_info = copy.call_info.copy()
        self.expr_ref_decls = copy.expr_ref_decls.copy()
        self.closure_captures = copy.closure_captures.copy()
        self.lambda_captures = copy.lambda_captures.copy()
        self.lambda_enclosing_fn = copy.lambda_enclosing_fn.copy()
        self.fn_local_bindings = copy.fn_local_bindings.copy()
        self.unsafe_ref_conversions = copy.unsafe_ref_conversions.copy()
        self.poisoned_decls = copy.poisoned_decls.copy()
        self.lambda_access_clause_spans = copy.lambda_access_clause_spans.copy()
        self.resolved_try_info = copy.resolved_try_info.copy()
        self.resolved_with_info = copy.resolved_with_info.copy()
        self.type_expr_decls = copy.type_expr_decls.copy()
        self.attr_ref_decls = copy.attr_ref_decls.copy()
        self.kwarg_param_decls = copy.kwarg_param_decls.copy()
        self.import_targets = copy.import_targets.copy()
        self.import_item_targets = copy.import_item_targets.copy()
        self.comptime_expr_vals = copy.comptime_expr_vals.copy()
        self.stmt_scopes = copy.stmt_scopes.copy()

    @inline(.never)
    def merge_from(mut self, other: Phase3TypedInfo):
        for kv in other.expr_cvalues.items():
            self.expr_cvalues[kv.key] = kv.value.copy()
        for kv in other.call_info.items():
            self.call_info[kv.key] = kv.value.copy()
        for kv in other.expr_ref_decls.items():
            self.expr_ref_decls[kv.key] = kv.value
        for kv in other.closure_captures.items():
            self.closure_captures[kv.key] = kv.value.copy()
        for kv in other.lambda_captures.items():
            self.lambda_captures[kv.key] = kv.value.copy()
        for kv in other.lambda_enclosing_fn.items():
            self.lambda_enclosing_fn[kv.key] = kv.value
        for kv in other.fn_local_bindings.items():
            self.fn_local_bindings[kv.key] = kv.value.copy()
        for i in range(len(other.unsafe_ref_conversions)):
            self.unsafe_ref_conversions.append(
                other.unsafe_ref_conversions[i].copy()
            )
        for pd in other.poisoned_decls:
            self.poisoned_decls.add(pd)
        for kv in other.lambda_access_clause_spans.items():
            self.lambda_access_clause_spans[kv.key] = kv.value
        for kv in other.resolved_try_info.items():
            self.resolved_try_info[kv.key] = kv.value.copy()
        for kv in other.resolved_with_info.items():
            self.resolved_with_info[kv.key] = kv.value.copy()
        for kv in other.type_expr_decls.items():
            self.type_expr_decls[kv.key] = kv.value
        for kv in other.attr_ref_decls.items():
            self.attr_ref_decls[kv.key] = kv.value
        for kv in other.kwarg_param_decls.items():
            self.kwarg_param_decls[kv.key] = kv.value
        for kv in other.import_targets.items():
            self.import_targets[kv.key] = kv.value
        for kv in other.import_item_targets.items():
            self.import_item_targets[kv.key] = kv.value
        for kv in other.comptime_expr_vals.items():
            self.comptime_expr_vals[kv.key] = kv.value
        for kv in other.stmt_scopes.items():
            self.stmt_scopes[kv.key] = kv.value

    def lookup_type_expr_decl(
        self, file_id: FileId, expr_id: ExprId
    ) -> Optional[DeclId]:
        return self.type_expr_decls.find(p3_expr_key(file_id, expr_id))

    def lookup_attr_ref_decl(
        self, file_id: FileId, expr_id: ExprId
    ) -> Optional[DeclId]:
        return self.attr_ref_decls.find(p3_expr_key(file_id, expr_id))

    def lookup_kwarg_param_decl(
        self, file_id: FileId, arg_expr_id: ExprId
    ) -> Optional[DeclId]:
        return self.kwarg_param_decls.find(p3_expr_key(file_id, arg_expr_id))

    def lookup_import_target(
        self, file_id: FileId, stmt_id: StmtId
    ) -> Optional[DeclId]:
        return self.import_targets.find(p3_stmt_key(file_id, stmt_id))

    def lookup_import_item_target(
        self, file_id: FileId, item_pool_idx: UInt32
    ) -> Optional[DeclId]:
        return self.import_item_targets.find(
            p3_import_item_key(file_id, item_pool_idx)
        )

    def lookup_comptime_expr_val(
        self, file_id: FileId, expr_id: ExprId
    ) -> Optional[PValue]:
        return self.comptime_expr_vals.find(p3_expr_key(file_id, expr_id))

    def lookup_stmt_scope(
        self, file_id: FileId, stmt_id: StmtId
    ) -> Optional[ScopeId]:
        return self.stmt_scopes.find(p3_stmt_key(file_id, stmt_id))

    @inline(.never)
    def filter_for_file(self, file_id: FileId) -> Phase3TypedInfo:
        """Returns a per-file slice of `Phase3TypedInfo` containing only entries
        belonging to `file_id` (used when retaining `FileTypedInfo` on `FileCheckArtifact`).
        """
        var out = Phase3TypedInfo()
        if not file_id.is_valid():
            return out^
        var fprefix = UInt64(file_id.raw)
        for kv in self.expr_cvalues.items():
            if (kv.key >> 32) == fprefix:
                out.expr_cvalues[kv.key] = kv.value.copy()
        for kv in self.call_info.items():
            if (kv.key >> 32) == fprefix:
                out.call_info[kv.key] = kv.value.copy()
        for kv in self.expr_ref_decls.items():
            if (kv.key >> 32) == fprefix:
                out.expr_ref_decls[kv.key] = kv.value
        for kv in self.lambda_captures.items():
            if (kv.key >> 32) == fprefix:
                out.lambda_captures[kv.key] = kv.value.copy()
        for kv in self.lambda_enclosing_fn.items():
            if (kv.key >> 32) == fprefix:
                out.lambda_enclosing_fn[kv.key] = kv.value
        for kv in self.lambda_access_clause_spans.items():
            if (kv.key >> 32) == fprefix:
                out.lambda_access_clause_spans[kv.key] = kv.value
        for kv in self.resolved_try_info.items():
            if (kv.key >> 32) == fprefix:
                out.resolved_try_info[kv.key] = kv.value.copy()
        for kv in self.resolved_with_info.items():
            if (kv.key >> 32) == fprefix:
                out.resolved_with_info[kv.key] = kv.value.copy()
        for kv in self.type_expr_decls.items():
            if (kv.key >> 32) == fprefix:
                out.type_expr_decls[kv.key] = kv.value
        for kv in self.attr_ref_decls.items():
            if (kv.key >> 32) == fprefix:
                out.attr_ref_decls[kv.key] = kv.value
        for kv in self.kwarg_param_decls.items():
            if (kv.key >> 32) == fprefix:
                out.kwarg_param_decls[kv.key] = kv.value
        for kv in self.import_targets.items():
            if (kv.key >> 32) == fprefix:
                out.import_targets[kv.key] = kv.value
        for kv in self.import_item_targets.items():
            if (kv.key >> 32) == fprefix:
                out.import_item_targets[kv.key] = kv.value
        for kv in self.comptime_expr_vals.items():
            if (kv.key >> 32) == fprefix:
                out.comptime_expr_vals[kv.key] = kv.value
        for kv in self.stmt_scopes.items():
            if (kv.key >> 32) == fprefix:
                out.stmt_scopes[kv.key] = kv.value
        for kv in self.fn_local_bindings.items():
            var kept = List[FnLocalBindingInfo]()
            for i in range(len(kv.value)):
                if kv.value[i].span.file == file_id:
                    kept.append(kv.value[i].copy())
            if len(kept) > 0:
                out.fn_local_bindings[kv.key] = kept^
        for kv in self.closure_captures.items():
            var kept = List[ClosureCaptureInfo]()
            for i in range(len(kv.value)):
                if kv.value[i].span.file == file_id:
                    kept.append(kv.value[i].copy())
            if len(kept) > 0:
                out.closure_captures[kv.key] = kept^
        for i in range(len(self.unsafe_ref_conversions)):
            if self.unsafe_ref_conversions[i].span.file == file_id:
                out.unsafe_ref_conversions.append(
                    self.unsafe_ref_conversions[i].copy()
                )
        for pd in self.poisoned_decls:
            out.poisoned_decls.add(pd)
        return out^


comptime FileTypedInfo = Phase3TypedInfo


@fieldwise_init
struct Phase3Summary(Copyable, Movable):
    """Summary handed from Phase 3 (`sema/infer`) to Phase 4 & Phase 5."""

    var completed: Bool
    var cancelled: Bool
    var poisoned_exprs: Set[UInt64]
    var handled_assign_exprs: Set[UInt64]
    var pruned_fn_decls: Set[DeclId]
    var typed_info: Phase3TypedInfo

    def __init__(out self, completed: Bool = False, cancelled: Bool = False):
        self.completed = completed
        self.cancelled = cancelled
        self.poisoned_exprs = Set[UInt64]()
        self.handled_assign_exprs = Set[UInt64]()
        self.pruned_fn_decls = Set[DeclId]()
        self.typed_info = Phase3TypedInfo()


enum InferControlFlow(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Statement-level control flow tracking during Phase 3 traversal."""

    case normal
    case returned
    case diverged
    case comptime_pruned


@fieldwise_init
struct InferCursor(Copyable, Movable):
    """Per-file / per-function lexical cursor threaded through synthesize/check.
    """

    var file_id: FileId
    var ast_idx: UInt32
    var scope: ScopeId
    var enclosing_decl: DeclId
    var enclosing_type_decl: DeclId
    var expected_return_type: TypeId
    var expected_error_type: TypeId
    var fn_raises: Bool
    var in_try_block: Bool
    var try_raise_set: TryRaiseSet
    var try_has_unchecked_comptime: Bool
    var in_except_block: Bool
    var active_except_error_type: TypeId
    var in_comptime_context: Bool
    var in_uninstantiated_generic: Bool
    var has_runtime_builder: Bool
    var local_cvalues: Dict[DeclId, CValue]
    var local_sym_decls: Dict[UInt32, DeclId]
    var local_sym_cvalues: Dict[UInt32, CValue]
    var immutable_locals: Set[DeclId]
    var imm_capture_decls: Set[DeclId]
    var imm_capture_syms: Set[UInt32]
    var synthetic_base_override: Dict[UInt64, TypeId]
    var expr_types_by_file: Dict[UInt64, TypeId]
    var poisoned_exprs: Set[UInt64]
    var handled_assign_exprs: Set[UInt64]
    var pruned_fn_decls: Set[DeclId]
    var active_decl_checks: Set[DeclId]
    var failed_alias_decls: Dict[DeclId, DiagId]
    var failed_synth_aliases: Set[DeclId]
    var alias_synth_depth: Int
    var expr_depth: Int
    var block_depth: Int
    var synthesized_alias_cache: Dict[DeclId, CValue]
    var in_uvalue_probe: Bool
    var typed_info: Phase3TypedInfo
    var cancel: CancelToken
    var cancelled: Bool
    var expr_poll_counter: UInt32

    def __init__(
        out self,
        file_id: FileId = FileId.INVALID,
        ast_idx: UInt32 = 0,
        scope: ScopeId = ScopeId.INVALID,
        cancel: CancelToken = CancelToken.none(),
    ):
        self.file_id = file_id
        self.ast_idx = ast_idx
        self.scope = scope
        self.enclosing_decl = DeclId.INVALID
        self.enclosing_type_decl = DeclId.INVALID
        self.expected_return_type = TypeId.INVALID
        self.expected_error_type = TypeId.INVALID
        self.fn_raises = False
        self.in_try_block = False
        self.try_raise_set = TryRaiseSet()
        self.try_has_unchecked_comptime = False
        self.in_except_block = False
        self.active_except_error_type = TypeId.INVALID
        self.in_comptime_context = False
        self.in_uninstantiated_generic = False
        self.has_runtime_builder = True
        self.local_cvalues = Dict[DeclId, CValue]()
        self.local_sym_decls = Dict[UInt32, DeclId]()
        self.local_sym_cvalues = Dict[UInt32, CValue]()
        self.immutable_locals = Set[DeclId]()
        self.imm_capture_decls = Set[DeclId]()
        self.imm_capture_syms = Set[UInt32]()
        self.synthetic_base_override = Dict[UInt64, TypeId]()
        self.expr_types_by_file = Dict[UInt64, TypeId]()
        self.poisoned_exprs = Set[UInt64]()
        self.handled_assign_exprs = Set[UInt64]()
        self.pruned_fn_decls = Set[DeclId]()
        self.active_decl_checks = Set[DeclId]()
        self.failed_alias_decls = Dict[DeclId, DiagId]()
        self.failed_synth_aliases = Set[DeclId]()
        self.alias_synth_depth = 0
        self.expr_depth = 0
        self.block_depth = 0
        self.synthesized_alias_cache = Dict[DeclId, CValue]()
        self.in_uvalue_probe = False
        self.typed_info = Phase3TypedInfo()
        self.cancel = cancel
        self.cancelled = False
        self.expr_poll_counter = 0

    def record_expr_cvalue(mut self, expr: ExprId, cv: CValue):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not expr.is_valid()
        ):
            return
        var ekey = p3_expr_key(self.file_id, expr)
        self.typed_info.expr_cvalues[ekey] = cv.copy()
        if case .some(pv) = cv.pval:
            self.typed_info.comptime_expr_vals[ekey] = pv

    def record_expr_ref_decl(mut self, expr: ExprId, d: DeclId):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not expr.is_valid()
            or not d.is_valid()
        ):
            return
        self.typed_info.expr_ref_decls[p3_expr_key(self.file_id, expr)] = d

    def record_type_expr_decl(mut self, expr: ExprId, d: DeclId):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not expr.is_valid()
            or not d.is_valid()
        ):
            return
        self.typed_info.type_expr_decls[p3_expr_key(self.file_id, expr)] = d

    def record_attr_ref_decl(mut self, expr: ExprId, d: DeclId):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not expr.is_valid()
            or not d.is_valid()
        ):
            return
        self.typed_info.attr_ref_decls[p3_expr_key(self.file_id, expr)] = d

    def record_kwarg_param_decl(mut self, arg_expr: ExprId, d: DeclId):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not arg_expr.is_valid()
            or not d.is_valid()
        ):
            return
        self.typed_info.kwarg_param_decls[
            p3_expr_key(self.file_id, arg_expr)
        ] = d

    def record_comptime_expr_val(mut self, expr: ExprId, val: PValue):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not expr.is_valid()
        ):
            return
        self.typed_info.comptime_expr_vals[
            p3_expr_key(self.file_id, expr)
        ] = val

    def record_stmt_scope(mut self, stmt_id: StmtId, scope: ScopeId):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not stmt_id.is_valid()
            or not scope.is_valid()
        ):
            return
        self.typed_info.stmt_scopes[p3_stmt_key(self.file_id, stmt_id)] = scope

    def record_call_info(mut self, expr: ExprId, var info: ResolvedCallInfo):
        if (
            self.in_uvalue_probe
            or not self.file_id.is_valid()
            or not expr.is_valid()
        ):
            return
        if self.in_try_block and info.is_raising:
            self.try_raise_set.add_raw(info.error_type, FileSpan.INVALID, expr)
        self.typed_info.call_info[p3_expr_key(self.file_id, expr)] = info^

    def record_local_binding(
        mut self, fn_decl: DeclId, var b: FnLocalBindingInfo
    ):
        if self.in_uvalue_probe or not fn_decl.is_valid():
            return
        ref lst = self.typed_info.fn_local_bindings.setdefault(
            fn_decl, List[FnLocalBindingInfo]()
        )
        lst.append(b^)

    def record_unsafe_ref_conv(
        mut self,
        span: FileSpan,
        kind: UInt8,
        from_origin: OriginId,
        to_origin: OriginId,
    ):
        if self.in_uvalue_probe or kind == 0:
            return
        self.typed_info.unsafe_ref_conversions.append(
            UnsafeRefConvSite(span, kind, from_origin, to_origin)
        )


comptime InferSynthesizeFn = def(
    InferHooks,
    mut InferCursor,
    mut ComptimeCFContext,
    mut SolverContext,
    mut DeclMaterializer,
    mut DiagnosticEngine,
    ExprId,
) thin -> AnyValuePayload
comptime InferCheckFn = def(
    InferHooks,
    mut InferCursor,
    mut ComptimeCFContext,
    mut SolverContext,
    mut DeclMaterializer,
    mut DiagnosticEngine,
    ExprId,
    ExprDest,
) thin -> CValue
comptime InferCoerceToDestFn = def(
    InferHooks,
    mut InferCursor,
    mut ComptimeCFContext,
    mut SolverContext,
    mut DeclMaterializer,
    mut DiagnosticEngine,
    AnyValuePayload,
    ExprId,
    ExprDest,
) thin -> CValue


@fieldwise_init
struct InferHooks(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    """Concrete thin function-pointer table breaking mutual recursion across
    `infer_*` submodules without generic monomorphization or parameter-domain
    self-recursion."""

    var _synthesize: InferSynthesizeFn
    var _check: InferCheckFn
    var _coerce_to_dest: InferCoerceToDestFn

    def synthesize(
        self,
        mut cursor: InferCursor,
        mut cf_ctx: ComptimeCFContext,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        expr: ExprId,
    ) -> AnyValuePayload:
        return self._synthesize(self, cursor, cf_ctx, solver, dm, diag, expr)

    def check(
        self,
        mut cursor: InferCursor,
        mut cf_ctx: ComptimeCFContext,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        expr: ExprId,
        dest: ExprDest,
    ) -> CValue:
        return self._check(self, cursor, cf_ctx, solver, dm, diag, expr, dest)

    def coerce_to_dest(
        self,
        mut cursor: InferCursor,
        mut cf_ctx: ComptimeCFContext,
        mut solver: SolverContext,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        av: AnyValuePayload,
        expr: ExprId,
        dest: ExprDest,
    ) -> CValue:
        return self._coerce_to_dest(
            self, cursor, cf_ctx, solver, dm, diag, av, expr, dest
        )


def _is_nonfatal_ct_eval_fallback_code(code: String) -> Bool:
    """Returns True only for comptime-evaluator / Stage-3 VM codes that
    legitimately defer to Phase-3 synthesis fallback instead of immediately
    poisoning an alias DAG."""
    return (
        code == "comptime-external-call"
        or code == "comptime-asyncrt-unsupported"
        or code == "comptime-async-call"
        or code == "comptime-non-implicitly-copyable"
        or code == "comptime-undefined-env"
        or code == "comptime-unmaterializable-origin"
        or code == "non-comptime-value-in-comptime"
        or code == "decl-materialization-error"
        or code == "where-inconclusive"
    )


def _find_existing_failed_alias_diag(
    cursor: InferCursor, primary_decl: DeclId, chain: List[DeclId]
) -> DiagId:
    if primary_decl.is_valid():
        if case .some(fdid) = cursor.failed_alias_decls.find(primary_decl):
            if fdid.is_valid():
                return fdid
    for i in range(len(chain)):
        if case .some(fdid) = cursor.failed_alias_decls.find(chain[i]):
            if fdid.is_valid():
                return fdid
    return DiagId.INVALID


def _emit_or_dedup_bound_err_via_alias_ast(
    ast_fid: FileId,
    ast_idx: UInt32,
    type_expr: ExprId,
    eval_scope: ScopeId,
    fallback_msg: String,
    fallback_span: FileSpan,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    fallback_code: String = "trait-not-implemented",
):
    """When `check_type_param_bounds_deep` fails on a type annotation, checks whether
    the failure stems from a poisoned `alias_decl` DAG; if so, records & deduplicates
    the primary error in `cursor.failed_alias_decls` so Phase 4 never double-reports.
    """
    if type_expr.is_valid() and ast_fid.is_valid() and ast_idx != 0xFFFF_FFFF:
        var ct_tok = solver.eval_ctx.begin_speculative_diags()
        var ev = eval_comptime_ast_expr(
            ast_fid,
            ast_idx,
            type_expr,
            eval_scope,
            dm,
            diag,
            solver.eval_ctx,
            cf_ctx,
            require_comptime=False,
            is_unevaluated=True,
        )
        var chain = cf_ctx.recursion.last_failed_alias_chain.copy()
        var rec_opt = Optional[DiagnosticRecord](None)
        if ev.kind == EvalOutcomeKind.error_poisoned:
            if case .error_pval(ed) = ev.value:
                if diag.has_record(ed):
                    rec_opt = Optional[DiagnosticRecord](
                        diag.get_record(ed).copy()
                    )
        solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
        solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
        if len(chain) > 0:
            var prev_did = _find_existing_failed_alias_diag(
                cursor, DeclId.INVALID, chain
            )
            if prev_did.is_valid():
                _record_failed_alias_chain(
                    cursor, DeclId.INVALID, chain, prev_did
                )
                return
            if case .some(rec) = rec_opt:
                var new_did = diag.emit(rec.code, rec.span, rec.message)
                _record_failed_alias_chain(
                    cursor, DeclId.INVALID, chain, new_did
                )
                return
    _ = diag.emit(fallback_code, fallback_span, fallback_msg)


def _record_failed_alias_chain(
    mut cursor: InferCursor,
    primary_decl: DeclId,
    chain: List[DeclId],
    did: DiagId,
):
    if not did.is_valid():
        return
    if primary_decl.is_valid():
        cursor.failed_alias_decls[primary_decl] = did
    for i in range(len(chain)):
        if chain[i].is_valid():
            cursor.failed_alias_decls[chain[i]] = did


def _p3_key(file_id: FileId, expr_id: ExprId) -> UInt64:
    return (UInt64(file_id.raw) << 32) | UInt64(expr_id.raw)


def _has_ast(cursor: InferCursor, dm: DeclMaterializer) -> Bool:
    return (
        cursor.file_id.is_valid()
        and Int(cursor.ast_idx) < len(dm.files.asts)
        and cursor.ast_idx != 0xFFFF_FFFF
    )


def _expr_span(
    cursor: InferCursor, dm: DeclMaterializer, expr: ExprId
) -> FileSpan:
    if _has_ast(cursor, dm) and expr.is_valid():
        ref ast = dm.files.asts[Int(cursor.ast_idx)]
        if Int(expr.raw) < Int(ast.exprs.count()):
            return ast.get_expr(expr).span
    return FileSpan.INVALID


def _record_expr(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    expr: ExprId,
    tid: TypeId,
):
    if expr.is_valid() and tid.is_valid():
        solver.m4.record_expr_type(expr, tid)
        if cursor.file_id.is_valid():
            cursor.expr_types_by_file[_p3_key(cursor.file_id, expr)] = tid


def _poison_expr(
    mut cursor: InferCursor,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    expr: ExprId,
    dest: ExprDest,
    diag_id: DiagId,
) -> CValue:
    var err_tid = dm.arenas.types.make_error_type(
        diag_id
    ) if diag_id.is_valid() else TypeId.INVALID
    if diag_id.is_valid() and err_tid.is_valid():
        reset_for_error(solver.m4, dest, err_tid, diag_id)
        if case .unresolved_decl(decl) = dest.kind:
            if dm.arenas.decls.is_valid_id(decl):
                dm.arenas.decls.mark_erroneous(decl, diag_id)
            solver.infer_vars.set_decl_resolved_type(decl, err_tid)
        _record_expr(cursor, solver, expr, err_tid)
    if cursor.file_id.is_valid() and expr.is_valid():
        cursor.poisoned_exprs.add(_p3_key(cursor.file_id, expr))
    if diag_id.is_valid() and err_tid.is_valid():
        return CValue.poisoned(err_tid, diag_id)
    return CValue(err_tid, OriginId.INVALID, ValueCategory.rvalue, False, None)


def _update_decl_resolved_type(
    mut dm: DeclMaterializer,
    mut solver: SolverContext,
    decl: DeclId,
    resolved_tid: TypeId,
):
    """Updates `var_decl` / `alias_decl` resolved type while preserving `DeclResolvedness.body`.
    """
    if not dm.arenas.decls.is_valid_id(decl) or not resolved_tid.is_valid():
        return
    var entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.kind != DeclKind.var_decl and entry.kind != DeclKind.alias_decl:
        return
    var was_body = entry.resolvedness == DeclResolvedness.body
    if dm.arenas.decls.has_signature(decl):
        var old_sig = dm.arenas.decls.get_signature(decl).copy()
        var new_sig = DeclSignature(
            decl,
            resolved_tid,
            old_sig.param_decls,
            old_sig.where_constraints,
            old_sig.conformances,
            old_sig.members_scope,
            old_sig.is_public,
            old_sig.type_convention,
            old_sig.linear_error_msg_sym,
            old_sig.allow_legacy_any_origin_fields,
        )
        _ = dm.arenas.decls.set_signature(decl, new_sig^)
    else:
        _ = dm.arenas.decls.set_signature(
            decl,
            DeclSignature(
                decl,
                resolved_tid,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                ScopeId.INVALID,
                False,
                TypeConvention.memory_only,
                0,
                False,
            ),
        )
    if was_body:
        dm.arenas.decls.set_resolvedness(decl, DeclResolvedness.body)
    solver.infer_vars.set_decl_resolved_type(decl, resolved_tid)


def _set_signature_preserving_resolvedness(
    mut dm: DeclMaterializer,
    decl: DeclId,
    var sig: DeclSignature,
):
    if not dm.arenas.decls.is_valid_id(decl):
        return
    var was_body = (
        dm.arenas.decls.get_entry(decl).resolvedness == DeclResolvedness.body
    )
    _ = dm.arenas.decls.set_signature(decl, sig^)
    if was_body:
        dm.arenas.decls.set_resolvedness(decl, DeclResolvedness.body)


def _type_contains_error(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """DAG-safe iterative check for any `error_type` or `error_pval` inside `tid`.
    """
    return type_contains_error(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        invalid_is_error=True,
    )


def _type_contains_error_cached(
    tid: TypeId, dm: DeclMaterializer, mut solver: SolverContext
) -> Bool:
    """Bottom-up cached O(|V|) amortized O(1) error check on immutable IR."""
    return type_contains_error_cached(
        tid,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        solver.clean_no_error_types,
        solver.clean_no_error_pes,
        invalid_is_error=True,
    )


struct _QuoteOrNonStructPredHook(IrPredicateHook):
    """Predicate matching `quote_node` or `non_struct_type` inside composite args.
    """

    def __init__(out self):
        pass

    def ignore_meta_type_slots(self) -> Bool:
        return True

    def check_type(
        self,
        tid: TypeId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        match types.get(tid).kind:
            case .non_struct_type():
                return True
            case (
                .struct_type(_, _)
                | .tuple_type(_)
                | .fn_type(_, _, _, _)
                | .ref_type(_, _, _)
                | .meta_type(_)
                | .pointer_type(_, _, _)
            ):
                return None
            case _:
                return False

    def check_pe(
        self,
        pid: ParamExprId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        match exprs.nodes[Int(pid.raw)]:
            case .quote_node(_):
                return True
            case (
                .value(.type_val(_))
                | .value(.singleton_val(_))
                | .type_param(_, _)
                | .value(.param_list_val(_, _))
                | .value(.symbolic_param_expr(_))
                | .upcast(_, _)
                | .downcast(_, _)
                | .unpacked(_)
            ):
                return None
            case _:
                return False

    def check_origin(
        self,
        oid: OriginId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return False

    def check_trait_ref(
        self,
        tref: TraitRefId,
        types: TypeArena,
        exprs: ParamExprStore,
        origins: OriginArena,
        traits: TraitRefArena,
        constraints: ConstraintArena,
    ) -> Optional[Bool]:
        return False


def _type_contains_quote_or_non_struct(
    tid: TypeId, dm: DeclMaterializer
) -> Bool:
    """Checks if `tid` contains `quote_node` or `non_struct_type` inside composite args.
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    return run_ir_predicate(
        DAG_KIND_TYPE,
        tid.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        _QuoteOrNonStructPredHook(),
    )


def _type_contains_quote_or_non_struct_cached(
    tid: TypeId, dm: DeclMaterializer, mut solver: SolverContext
) -> Bool:
    """Bottom-up cached O(|V|) amortized O(1) quote/non-struct check."""
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    return run_ir_predicate_cached(
        DAG_KIND_TYPE,
        tid.raw,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        dm.arenas.constraints,
        _QuoteOrNonStructPredHook(),
        solver.clean_no_quote_types,
        solver.clean_no_quote_pes,
    )


def _is_concrete_non_symbolic_target(tid: TypeId, dm: DeclMaterializer) -> Bool:
    if not tid.is_valid():
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .error_type(_)
            | .param_decl_type(_)
            | .param_index_type(_, _)
            | .type_projection(_, _, _)
            | .mlir_deferred_type(_)
            | .mlir_opaque_type(_)
            | .non_struct_type()
            | .some_trait(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .type_type()
            | .generator_type(_, _, _)
        ):
            return False
        case .struct_type(_, _):
            return not is_symbolic_or_deferred_type(dm, ct)
        case _:
            return True


def _diag_type_name(dm: DeclMaterializer, tid: TypeId) -> String:
    return _type_name_for_diag(
        dm.arenas.types,
        dm.arenas.decls,
        dm.arenas.traits,
        dm.arenas.interner,
        tid,
    )


def _cvalue_mutability(dm: DeclMaterializer, cv: CValue) -> OriginMutability:
    if cv.origin.is_valid() and Int(cv.origin.raw) < Int(
        dm.arenas.origins.count()
    ):
        return dm.arenas.origins.mutability_of(cv.origin)
    if cv.category == ValueCategory.lvalue:
        return OriginMutability.mut()
    return OriginMutability.imm()


def _is_imm_capture_expr(
    cursor: InferCursor, dm: DeclMaterializer, expr: ExprId
) -> Tuple[Bool, UInt32]:
    """True when `expr` peels to an immutable closure/lambda capture binding
    (not shadowed by a mutable local declaration).
    """
    if (
        (
            len(cursor.imm_capture_decls) == 0
            and len(cursor.imm_capture_syms) == 0
        )
        or not expr.is_valid()
        or not _has_ast(cursor, dm)
    ):
        return (False, UInt32(0))
    ref ast = dm.files.asts[Int(cursor.ast_idx)]
    var cur = ast.unwrap_parens(expr)
    var steps = 0
    while cur.is_valid() and steps < 16:
        steps += 1
        var u = ast.unwrap_parens(cur)
        if not u.is_valid():
            return (False, UInt32(0))
        match ast.get_expr(u).kind:
            case .attr_ref(base_e, _, _):
                cur = base_e
            case .subscript(base_e, _):
                cur = base_e
            case .decl_ref(sym, _):
                if case .some(ld) = cursor.local_sym_decls.find(sym):
                    return (ld in cursor.imm_capture_decls, sym)
                return (sym in cursor.imm_capture_syms, sym)
            case _:
                return (False, UInt32(0))
    return (False, UInt32(0))


def _apply_imm_capture_origin(
    mut cursor: InferCursor,
    mut dm: DeclMaterializer,
    cap_decl: DeclId,
    cap_sym: UInt32,
):
    """Propagates `OriginMutability.imm()` onto `{imm}` capture CValues inside a nested
    `def` or `lambda` body so `Pointer(to=c)` / `Span(xs)` / `ref r = c` infer `ImmOrigin`.
    """
    if cap_decl.is_valid():
        cursor.imm_capture_decls.add(cap_decl)
        if case .some(old_cv) = cursor.local_cvalues.find(cap_decl):
            var new_cv = old_cv.copy()
            if new_cv.origin.is_valid() and Int(new_cv.origin.raw) < Int(
                dm.arenas.origins.count()
            ):
                new_cv.origin = dm.arenas.origins.intern_mut_cast(
                    new_cv.origin, OriginMutability.imm()
                )
            else:
                new_cv.origin = dm.arenas.origins.intern_param_decl_ref(
                    cap_decl, OriginMutability.imm()
                )
            cursor.local_cvalues[cap_decl] = new_cv^
    if cap_sym != 0:
        cursor.imm_capture_syms.add(cap_sym)
        if case .some(old_scv) = cursor.local_sym_cvalues.find(cap_sym):
            var new_scv = old_scv.copy()
            if new_scv.origin.is_valid() and Int(new_scv.origin.raw) < Int(
                dm.arenas.origins.count()
            ):
                new_scv.origin = dm.arenas.origins.intern_mut_cast(
                    new_scv.origin, OriginMutability.imm()
                )
            elif cap_decl.is_valid():
                new_scv.origin = dm.arenas.origins.intern_param_decl_ref(
                    cap_decl, OriginMutability.imm()
                )
            else:
                new_scv.origin = dm.arenas.origins.intern_untracked_origin(
                    OriginMutability.imm()
                )
            cursor.local_sym_cvalues[cap_sym] = new_scv^


def _collect_fn_overload_siblings(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    raw_hit: DeclId,
    use_site: FileSpan,
    mut fn_hits: List[DeclId],
    mut seen_fns: Set[DeclId],
) -> DeclId:
    """Unwraps `import_decl` chains and collects all sibling `fn_decl` overloads in the
    target scope/module (`exit`, `range`, `len`, `print`, `ord`, etc.).
    Returns the unwrapped primary DeclId.
    """
    var d = _unwrap_import_decl_for_param_inf(
        dm, diag, solver, raw_hit, use_site
    )
    if not dm.arenas.decls.is_valid_id(d):
        return d
    var e = dm.arenas.decls.get_entry(d).copy()
    if e.kind == DeclKind.fn_decl:
        if d not in seen_fns:
            seen_fns.add(d)
            fn_hits.append(d)
        # If `raw_hit` was an `import_decl`, `import_resolved_target` only keeps the
        # first overload; gather all sibling `fn_decl`s with the same name in `d`'s scope.
        if dm.arenas.decls.is_valid_id(raw_hit):
            var re = dm.arenas.decls.get_entry(raw_hit).copy()
            if (
                re.kind == DeclKind.import_decl
                and e.scope.is_valid()
                and e.name_sym != 0
            ):
                var sibs = dm.arenas.scopes.lookup_local(e.scope, e.name_sym)
                for si in range(len(sibs)):
                    var sd = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, sibs[si], use_site
                    )
                    if dm.arenas.decls.is_valid_id(sd):
                        if (
                            dm.arenas.decls.get_entry(sd).kind
                            == DeclKind.fn_decl
                            and sd not in seen_fns
                        ):
                            seen_fns.add(sd)
                            fn_hits.append(sd)
    return d


def _simd_fails_bitwise_dtype_constraint(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    allow_bool: Bool,
) -> Bool:
    """Enforces `SIMD.__iand__/__ior__/__ixor__/__ilshift__/__irshift__` comptime
    assertions: `dtype.is_integral()` (or `DType.bool` when `allow_bool` is True).
    """
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return True
        case .simd_type(dt_e, _):
            if case .some(dt) = _ov_unwrap_dtype_pe(dm, dt_e):
                if _ov_is_floating_dtype(dt):
                    return True
                if not allow_bool and dt == 1:
                    return True
            return False
        case .struct_type(sd_raw, pspan):
            var pspan_c = pspan
            var sd = _unwrap_import_decl(dm, diag, sd_raw, FileSpan.INVALID)
            if not dm.arenas.decls.is_valid_id(
                sd
            ) or not dm.is_std_package_decl(sd):
                return False
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if StdSymbols.is_any_float_kind(sk):
                return True
            if StdSymbols.is_simd_or_scalar_kind(sk):
                var pv = dm.arenas.types.param_slice_view(pspan_c)
                if len(pv) >= 1:
                    if case .some(dt) = _ov_unwrap_dtype_pe(dm, pv[0]):
                        if _ov_is_floating_dtype(dt):
                            return True
                        if not allow_bool and dt == 1:
                            return True
            return False
        case _:
            return False


def _type_is_non_trait_amp_operand(dm: DeclMaterializer, tid: TypeId) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .meta_type(inner) = dm.arenas.types.get(ct).kind:
        ct = pre_align_param(inner, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .struct_type(_, _):
            return not is_symbolic_or_deferred_type(dm, ct)
        case .fn_type(_, _, _, f_midx):
            if dm.arenas.types.has_fn_metadata(f_midx):
                return dm.arenas.types.fn_metadata(f_midx).is_thin
            return False
        case _:
            return False


def _push_expr_cond_assumptions(
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cond_e: ExprId,
    invert: Bool = False,
):
    if not _has_ast(cursor, dm) or not cond_e.is_valid():
        return
    if not invert:
        var cu = dm.files.asts[Int(cursor.ast_idx)].unwrap_parens(cond_e)
        if cu.is_valid():
            if case .binary_op(bop_c, lhs_c, rhs_c) = (
                dm.files.asts[Int(cursor.ast_idx)].get_expr(cu).kind
            ):
                if bop_c == AstBinaryOp.bool_and:
                    var lhs_v = lhs_c
                    var rhs_v = rhs_c
                    _push_expr_cond_assumptions(
                        cursor, cf_ctx, solver, dm, diag, lhs_v, invert=False
                    )
                    _push_expr_cond_assumptions(
                        cursor, cf_ctx, solver, dm, diag, rhs_v, invert=False
                    )
                    return
    var ct_tok = solver.eval_ctx.begin_speculative_diags()
    var er = eval_comptime_ast_expr(
        cursor.file_id,
        cursor.ast_idx,
        cond_e,
        cursor.scope,
        dm,
        diag,
        solver.eval_ctx,
        cf_ctx,
        require_comptime=False,
    )
    solver.eval_ctx.discard_speculative_diags(ct_tok, diag)
    solver.eval_ctx.end_speculative_diags(ct_tok, diag, commit=False)
    if er.kind == EvalOutcomeKind.folded or er.kind == EvalOutcomeKind.symbolic:
        var pe = ParamExprId.INVALID
        if case .symbolic_param_expr(sp) = er.value:
            pe = sp
        elif case .bool_val(bv) = er.value:
            pe = dm.arenas.param_exprs.make_bool(bv)
        if pe.is_valid():
            solver.eval_ctx.assumptions.push_cond_assumptions(
                pe, dm.arenas.param_exprs, dm.arenas.traits, invert=invert
            )


def _get_error_struct_type(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> TypeId:
    var t = resolve_struct_or_alias_type("Error", solver, dm, diag, use_site)
    if t.is_valid():
        return t
    return get_string_type_sema(solver, dm, diag, use_site)


def resolve_nonmaterializable_target(
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    tid: TypeId,
    use_site: FileSpan,
) -> TypeId:
    """Delegates `@__nonmaterializable(Target)` resolution to canonical `sema/param_inf.mojo`.
    """
    return resolve_nonmaterializable_target_sema(
        solver, dm, diag, tid, use_site
    )


def _materialize_cvalue(
    cv: CValue,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
) -> CValue:
    var nm_t = resolve_nonmaterializable_target(
        solver, dm, diag, cv.type_id, use_site
    )
    if nm_t.is_valid():
        return CValue(nm_t, cv.origin, ValueCategory.rvalue, False, None)
    return cv.copy()


def _type_exceeds_tree_visit_budget(
    tid: TypeId,
    dm: DeclMaterializer,
    mut visits: Int,
    limit: Int,
) -> Bool:
    visits += 1
    if visits > limit:
        return True
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    var tk = dm.arenas.types.get(ct).kind
    match tk:
        case .struct_type(_, pspan):
            var pv = dm.arenas.types.param_slice_view(pspan)
            for i in range(len(pv)):
                if _param_expr_exceeds_tree_visit_budget(
                    pv[i], dm, visits, limit
                ):
                    return True
        case .tuple_type(tspan):
            var tv = dm.arenas.types.type_slice_view(tspan)
            for i in range(len(tv)):
                if _type_exceeds_tree_visit_budget(tv[i], dm, visits, limit):
                    return True
        case .ref_type(inner, _, _) | .meta_type(inner):
            return _type_exceeds_tree_visit_budget(inner, dm, visits, limit)
        case .type_projection(bt, _, pe):
            if _type_exceeds_tree_visit_budget(bt, dm, visits, limit):
                return True
            if pe.is_valid():
                return _param_expr_exceeds_tree_visit_budget(
                    pe, dm, visits, limit
                )
        case _:
            pass
    return False


def _param_expr_exceeds_tree_visit_budget(
    pid: ParamExprId,
    dm: DeclMaterializer,
    mut visits: Int,
    limit: Int,
) -> Bool:
    visits += 1
    if visits > limit:
        return True
    if not pid.is_valid() or Int(pid.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    var node = dm.arenas.param_exprs.nodes[Int(pid.raw)]
    match node:
        case .value(pv):
            match pv:
                case .type_val(t):
                    return _type_exceeds_tree_visit_budget(t, dm, visits, limit)
                case .symbolic_param_expr(ie):
                    return _param_expr_exceeds_tree_visit_budget(
                        ie, dm, visits, limit
                    )
                case .struct_val(st_t, espan) | .param_list_val(st_t, espan):
                    if _type_exceeds_tree_visit_budget(st_t, dm, visits, limit):
                        return True
                    # Sample at most 8 elements of flat constant arrays/structs
                    # (e.g. Dragonbox `Array[UInt128, 619]` lookup tables) so
                    # large flat constant tables do not trigger the deep shared
                    # type DAG guard while deep element DAGs are still caught.
                    var av = dm.arenas.param_exprs.args_view(espan)
                    var n_chk = len(av) if len(av) <= 8 else 8
                    for i in range(n_chk):
                        if _param_expr_exceeds_tree_visit_budget(
                            av[i], dm, visits, limit
                        ):
                            return True
                case _:
                    pass
        case .param_op(_, args_span, res_t):
            if _type_exceeds_tree_visit_budget(res_t, dm, visits, limit):
                return True
            var av = dm.arenas.param_exprs.args_view(args_span)
            for i in range(len(av)):
                if _param_expr_exceeds_tree_visit_budget(
                    av[i], dm, visits, limit
                ):
                    return True
        case .param_list_concat(args_span, res_t):
            if _type_exceeds_tree_visit_budget(res_t, dm, visits, limit):
                return True
            var av = dm.arenas.param_exprs.args_view(args_span)
            for i in range(len(av)):
                if _param_expr_exceeds_tree_visit_budget(
                    av[i], dm, visits, limit
                ):
                    return True
        case _:
            pass
    return False


def _call_has_deep_shared_dag(
    os: OverloadSet,
    explicit_param_ops: List[CallOperand],
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    comptime DAG_VISIT_LIMIT = 256
    for i in range(len(explicit_param_ops)):
        var ext = _extract_operand_pval_and_type(
            explicit_param_ops[i], solver.m4, dm.arenas.types
        )
        var v = 0
        if ext[1].is_valid() and _type_exceeds_tree_visit_budget(
            ext[1], dm, v, DAG_VISIT_LIMIT
        ):
            return True
        if case .some(pv) = ext[0]:
            var v2 = 0
            match pv:
                case .type_val(tv):
                    if _type_exceeds_tree_visit_budget(
                        tv, dm, v2, DAG_VISIT_LIMIT
                    ):
                        return True
                case .symbolic_param_expr(spe):
                    var check_spe_dag = True
                    if ext[1].is_valid() and Int(ext[1].raw) < Int(
                        dm.arenas.types.count()
                    ):
                        var ec1 = dm.arenas.types.resolve_canonical(ext[1])
                        if ec1.is_valid() and Int(ec1.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(ec1).kind:
                                case (
                                    .meta_type(_)
                                    | .type_type()
                                    | .trait_type(_)
                                    | .trait_intersection(_)
                                    | .some_trait(_)
                                    | .param_decl_type(_)
                                    | .param_index_type(_, _)
                                    | .type_projection(_, _, _)
                                ):
                                    check_spe_dag = True
                                case _:
                                    check_spe_dag = False
                    if check_spe_dag and _param_expr_exceeds_tree_visit_budget(
                        spe, dm, v2, DAG_VISIT_LIMIT
                    ):
                        return True
                case _:
                    pass
    var dv = os.fn_decls.view(ImmSpan(solver.m4.decl_pool))
    var cands = List[DeclId](capacity=len(dv))
    for i in range(len(dv)):
        cands.append(dv[i])
    for i in range(len(cands)):
        var fd = _unwrap_import_decl_for_param_inf(
            dm, diag, solver, cands[i], span
        )
        if not dm.arenas.decls.is_valid_id(fd):
            continue
        if not dm.arenas.decls.has_signature(fd):
            try:
                _ = solver.materialize_decl_sig(dm, diag, fd, span)
            except:
                pass
        if not dm.arenas.decls.has_signature(fd):
            continue
        var c_v = dm.arenas.decls.constraints_view(
            dm.arenas.decls.get_signature(fd).where_constraints
        )
        for ci in range(len(c_v)):
            var cid = c_v[ci]
            if dm.arenas.constraints.is_valid_id(cid):
                var prop_c = dm.arenas.constraints.get(cid).proposition
                var v3 = 0
                if _param_expr_exceeds_tree_visit_budget(
                    prop_c, dm, v3, DAG_VISIT_LIMIT
                ):
                    return True
    return False


def _ast_ref_origin_mut_tri(
    ro_expr: ExprId,
    ast_idx: UInt32,
    dd: AstDefDecl,
    dm: DeclMaterializer,
    depth: Int = 0,
    scope: ScopeId = ScopeId.INVALID,
) -> Int:
    """Returns 1 for mutable origin, -1 for immutable origin, 0 for unknown."""
    if depth > 8 or not ro_expr.is_valid():
        return 0
    var ro_u = dm.files.asts[Int(ast_idx)].unwrap_parens(ro_expr)
    if not ro_u.is_valid():
        return 0
    var ro_kind = dm.files.asts[Int(ast_idx)].get_expr(ro_u).kind
    match ro_kind:
        case .decl_ref(rsym, _):
            var is_shadowed_non_std = False
            if scope.is_valid():
                var sh_hits = dm.arenas.scopes.lookup_lexical(scope, rsym)
                if len(sh_hits) > 0:
                    var sh_d = unwrap_import_decl_cached(
                        dm.arenas.decls, dm.import_resolved_target, sh_hits[0]
                    )
                    if dm.arenas.decls.is_valid_id(
                        sh_d
                    ) and not dm.is_std_package_decl(sh_d):
                        var sh_k = dm.arenas.decls.get_entry(sh_d).kind
                        if (
                            sh_k == DeclKind.struct_decl
                            or sh_k == DeclKind.enum_decl
                            or sh_k == DeclKind.union_decl
                            or sh_k == DeclKind.trait_decl
                        ):
                            is_shadowed_non_std = True
            var rk = StdSymbols.classify_sym(rsym, dm.arenas.interner)[0]
            if not is_shadowed_non_std and StdSymbols.is_mut_origin_kind(rk):
                return 1
            if not is_shadowed_non_std and (
                StdSymbols.is_imm_origin_kind(rk)
                or rk == StdSymbolKind.static_origin
            ):
                return -1
            var aview = dm.files.asts[Int(ast_idx)].view_params(dd.sig.args)
            for ai in range(len(aview)):
                if aview[ai].name_sym == rsym:
                    if aview[ai].convention == AstArgConvention.mut:
                        return 1
                    if (
                        aview[ai].convention == AstArgConvention.imm
                        or aview[ai].convention == AstArgConvention.unspecified
                        or aview[ai].convention
                        == AstArgConvention.read_deprecated
                    ):
                        return -1
                    if aview[ai].convention == AstArgConvention.ref_arg:
                        if aview[ai].ref_origin_expr.is_valid():
                            return _ast_ref_origin_mut_tri(
                                aview[ai].ref_origin_expr,
                                ast_idx,
                                dd,
                                dm,
                                depth + 1,
                            )
                    return 0
            var pview = dm.files.asts[Int(ast_idx)].view_params(dd.sig.params)
            for pi in range(len(pview)):
                if pview[pi].name_sym == rsym:
                    var pt_e = pview[pi].type_expr
                    if pt_e.is_valid():
                        var ptu = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            pt_e
                        )
                        if ptu.is_valid():
                            var ptk = (
                                dm.files.asts[Int(ast_idx)].get_expr(ptu).kind
                            )
                            match ptk:
                                case .decl_ref(tsym, _):
                                    var tk = StdSymbols.classify_sym(
                                        tsym, dm.arenas.interner
                                    )[0]
                                    if tk == StdSymbolKind.mut_origin:
                                        return 1
                                    if tk == StdSymbolKind.imm_origin:
                                        return -1
                                case .subscript(tbase, targs):
                                    var tbu = dm.files.asts[
                                        Int(ast_idx)
                                    ].unwrap_parens(tbase)
                                    if tbu.is_valid():
                                        var tbk = (
                                            dm.files.asts[Int(ast_idx)]
                                            .get_expr(tbu)
                                            .kind
                                        )
                                        if case .decl_ref(bsym, _) = tbk:
                                            if (
                                                StdSymbols.classify_sym(
                                                    bsym, dm.arenas.interner
                                                )[0]
                                                == StdSymbolKind.origin
                                            ):
                                                var tav = dm.files.asts[
                                                    Int(ast_idx)
                                                ].view_call_args(targs)
                                                if len(tav) > 0:
                                                    var ta0 = dm.files.asts[
                                                        Int(ast_idx)
                                                    ].unwrap_parens(
                                                        tav[0].value
                                                    )
                                                    if ta0.is_valid():
                                                        var ta0k = (
                                                            dm.files.asts[
                                                                Int(ast_idx)
                                                            ]
                                                            .get_expr(ta0)
                                                            .kind
                                                        )
                                                        if case .bool_lit(
                                                            bm
                                                        ) = ta0k:
                                                            return (
                                                                1 if bm else -1
                                                            )
                                case _:
                                    pass
                    return 0
        case .magic_call(mk, args_span):
            if mk == AstMagicKind.magic_origin_of:
                var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                    args_span
                )
                if len(aview) == 0:
                    return 0
                var all_mut = True
                for ai in range(len(aview)):
                    var root_a = aview[ai].value
                    var steps = 0
                    while steps < 16 and root_a.is_valid():
                        var au = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            root_a
                        )
                        if not au.is_valid():
                            break
                        var auk = dm.files.asts[Int(ast_idx)].get_expr(au).kind
                        match auk:
                            case .attr_ref(ba, _, _) | .subscript(ba, _):
                                root_a = ba
                                steps += 1
                            case _:
                                root_a = au
                                break
                    var m = _ast_ref_origin_mut_tri(
                        root_a, ast_idx, dd, dm, depth + 1
                    )
                    if m < 0:
                        return -1
                    if m == 0:
                        all_mut = False
                return 1 if all_mut else 0
        case .call(callee_e, args_span):
            var cu = dm.files.asts[Int(ast_idx)].unwrap_parens(callee_e)
            if cu.is_valid():
                var cuk = dm.files.asts[Int(ast_idx)].get_expr(cu).kind
                if case .decl_ref(csym, _) = cuk:
                    var cname = dm.arenas.interner.resolve_ref(csym)
                    if cname == "origin_of" or cname == "__origin_of":
                        var aview = dm.files.asts[Int(ast_idx)].view_call_args(
                            args_span
                        )
                        if len(aview) == 0:
                            return 0
                        var all_mut = True
                        for ai in range(len(aview)):
                            var root_a = aview[ai].value
                            var steps = 0
                            while steps < 16 and root_a.is_valid():
                                var au = dm.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(root_a)
                                if not au.is_valid():
                                    break
                                var auk = (
                                    dm.files.asts[Int(ast_idx)]
                                    .get_expr(au)
                                    .kind
                                )
                                match auk:
                                    case .attr_ref(ba, _, _) | .subscript(
                                        ba, _
                                    ):
                                        root_a = ba
                                        steps += 1
                                    case _:
                                        root_a = au
                                        break
                            var m = _ast_ref_origin_mut_tri(
                                root_a, ast_idx, dd, dm, depth + 1
                            )
                            if m < 0:
                                return -1
                            if m == 0:
                                all_mut = False
                        return 1 if all_mut else 0
        case .attr_ref(base_o, msym_o, _):
            if dm.arenas.interner.resolve_ref(msym_o) == "origin":
                return 0
            return _ast_ref_origin_mut_tri(base_o, ast_idx, dd, dm, depth + 1)
        case .subscript(base_o, _):
            return _ast_ref_origin_mut_tri(base_o, ast_idx, dd, dm, depth + 1)
        case _:
            pass
    return 0


def _ast_ref_return_mutability(
    callee_decl: DeclId, dm: DeclMaterializer
) -> Int:
    if not dm.arenas.decls.is_valid_id(callee_decl):
        return 0
    if (
        dm.arenas.decls.get_entry(callee_decl).source_kind
        == DeclOriginSource.mojoc_bytecode
    ):
        return 0
    if case .some(ri) = dm.decl_ast_ref.find(callee_decl):
        var fid = ri[0]
        var sid = ri[1]
        if not dm.files.has_file(fid):
            return 0
        var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
        var skind = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
        if case .def_decl(dd_idx) = skind:
            var dd = dm.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
            if not dd.sig.return_type.is_valid():
                return 0
            var rt_u = dm.files.asts[Int(ast_idx)].unwrap_parens(
                dd.sig.return_type
            )
            if not rt_u.is_valid():
                return 0
            var rtk = dm.files.asts[Int(ast_idx)].get_expr(rt_u).kind
            if case .binary_op(bop, ref_orig_e, _) = rtk:
                if bop == AstBinaryOp.type_pat:
                    var cal_sc = dm.arenas.decls.get_entry(callee_decl).scope
                    return _ast_ref_origin_mut_tri(
                        ref_orig_e, ast_idx, dd, dm, 0, cal_sc
                    )
    return 0


def _is_untracked_origin_sema(origins: OriginArena, oid: OriginId) -> Bool:
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return True
    var s = origins.strip_mut_cast(oid)
    if not s.is_valid() or Int(s.raw) >= Int(origins.count()):
        return True
    if case .untracked_origin(_) = origins.get(s):
        return True
    return False


def _extract_mut_bool_param_decl(
    param_exprs: ParamExprStore,
    pe: ParamExprId,
    callee_pds: ImmSpan[DeclId, _],
    depth: Int = 0,
) -> DeclId:
    """Extracts the formal `Bool`/`i1` mutability `param_decl_ref` (or
    `param_index_ref(0, idx)` resolved via `callee_pds`) wrapped inside an
    origin mutability parameter expression (e.g. `origin.mut._mlir_value`,
    `Bool(self_is_mut)`, or bare `param_decl_ref(origin.mut)`)."""
    if depth > 8 or not pe.is_valid() or Int(pe.raw) >= len(param_exprs.nodes):
        return DeclId.INVALID
    match param_exprs.nodes[Int(pe.raw)]:
        case .param_decl_ref(pd, _):
            return pd
        case .param_index_ref(d, idx, _):
            if d == 0 and Int(idx) < len(callee_pds):
                return callee_pds[Int(idx)]
            return DeclId.INVALID
        case .upcast(inner, _) | .downcast(inner, _):
            return _extract_mut_bool_param_decl(
                param_exprs, inner, callee_pds, depth + 1
            )
        case .value(.symbolic_param_expr(inner)):
            return _extract_mut_bool_param_decl(
                param_exprs, inner, callee_pds, depth + 1
            )
        case .struct_extract(base, _, _) | .struct_extract_named(base, _, _):
            return _extract_mut_bool_param_decl(
                param_exprs, base, callee_pds, depth + 1
            )
        case .value(.struct_val(_, fsp)):
            if fsp.count == 1:
                var fv = param_exprs.args_view(fsp)
                return _extract_mut_bool_param_decl(
                    param_exprs, fv[0], callee_pds, depth + 1
                )
            return DeclId.INVALID
        case _:
            return DeclId.INVALID


def _subst_mutability_sema(
    param_exprs: ParamExprStore,
    m: OriginMutability,
    mut_decl_map: Dict[DeclId, OriginMutability],
    callee_pds: ImmSpan[DeclId, _],
) -> OriginMutability:
    if len(mut_decl_map) == 0:
        return m
    if case .parametric(mpe) = m:
        var mpd = _extract_mut_bool_param_decl(param_exprs, mpe, callee_pds)
        if mpd.is_valid():
            if case .some(tm) = mut_decl_map.find(mpd):
                return tm
    return m


def _effective_ref_arg_origin_sema(
    mut dm: DeclMaterializer, arg_cv: CValue
) -> OriginId:
    """Computes the effective caller `OriginId` for binding a formal `ref` /
    `Origin` parameter from `arg_cv`, ensuring rvalues/pvalues and immutable
    `bvalue`s never propagate concrete `OriginMutability.mut()`."""
    if arg_cv.origin.is_valid() and not _is_untracked_origin_sema(
        dm.arenas.origins, arg_cv.origin
    ):
        if (
            arg_cv.category == ValueCategory.rvalue
            or arg_cv.category == ValueCategory.pvalue
        ):
            return dm.arenas.origins.intern_mut_cast(
                arg_cv.origin, OriginMutability.imm()
            )
        if (
            arg_cv.category == ValueCategory.bvalue
            and dm.arenas.origins.mutability_of(arg_cv.origin)
            == OriginMutability.mut()
        ):
            return dm.arenas.origins.intern_mut_cast(
                arg_cv.origin, OriginMutability.imm()
            )
        return arg_cv.origin
    if (
        arg_cv.category == ValueCategory.rvalue
        or arg_cv.category == ValueCategory.pvalue
    ):
        return dm.arenas.origins.intern_untracked_origin(OriginMutability.imm())
    return OriginId.INVALID


def _extract_formal_origin_param_key(
    dm: DeclMaterializer,
    pe: ParamExprId,
    callee_pds: ImmSpan[DeclId, _],
    depth: Int = 0,
) -> Tuple[DeclId, Int]:
    """Extracts a formal origin parameter key `(param_decl, imp_origin_idx)`
    from a formal struct type parameter expression (`o`, `origin_val(param_decl_ref(o))`,
    `param_index_ref(0, i)`, etc.)."""
    if (
        depth > 6
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return (DeclId.INVALID, -1)
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .param_decl_ref(opd, _):
            for pi in range(len(callee_pds)):
                if callee_pds[pi] == opd:
                    return (opd, -1)
            return (DeclId.INVALID, -1)
        case .param_index_ref(odep, pidx, _):
            if odep == 0 and Int(pidx) < len(callee_pds):
                return (callee_pds[Int(pidx)], -1)
            return (DeclId.INVALID, -1)
        case .value(.symbolic_param_expr(inner_s)):
            return _extract_formal_origin_param_key(
                dm, inner_s, callee_pds, depth + 1
            )
        case .value(.origin_val(fo)):
            if fo.is_valid() and Int(fo.raw) < Int(dm.arenas.origins.count()):
                var fs = dm.arenas.origins.strip_mut_cast(fo)
                match dm.arenas.origins.get(fs):
                    case .param_decl_ref(opd, _):
                        return (opd, -1)
                    case .param_index_ref(0, pidx, _):
                        if Int(pidx) < len(callee_pds):
                            return (callee_pds[Int(pidx)], -1)
                    case .implicit_origin_ref(0, oidx, _):
                        return (DeclId.INVALID, Int(oidx))
                    case _:
                        pass
            return (DeclId.INVALID, -1)
        case .value(.struct_val(_, fsp)):
            var fv = dm.arenas.param_exprs.args_view(fsp)
            for fi in range(len(fv)):
                var sub = _extract_formal_origin_param_key(
                    dm, fv[fi], callee_pds, depth + 1
                )
                if sub[0].is_valid() or sub[1] >= 0:
                    return sub
            return (DeclId.INVALID, -1)
        case _:
            return (DeclId.INVALID, -1)


def _collect_formal_ref_origin_bindings(
    mut dm: DeclMaterializer,
    spec_tid: TypeId,
    arg_cv: CValue,
    callee_pds: ImmSpan[DeclId, _],
    mut decl_map: Dict[DeclId, OriginId],
    mut imp_map: Dict[UInt16, OriginId],
    mut mut_decl_map: Dict[DeclId, OriginMutability],
):
    """Records formal origin (`decl_map`/`imp_map`) and formal parametric
    mutability bool (`mut_decl_map`) bindings from a formal `ref[so] T`
    or parametric struct (`Pointer[T, o]`, `Span[T, o]`, etc.) parameter spec
    paired with caller argument `arg_cv`."""
    var st = pre_align_param(spec_tid, dm.arenas.types)
    if not st.is_valid() or Int(st.raw) >= Int(dm.arenas.types.count()):
        return
    var st_k = dm.arenas.types.get(st).kind
    if case .struct_type(_, f_pspan) = st_k:
        if f_pspan.is_empty():
            return
        var at = pre_align_param(arg_cv.type_id, dm.arenas.types)
        if at.is_valid() and Int(at.raw) < Int(dm.arenas.types.count()):
            if case .ref_type(a_inner, _, _) = dm.arenas.types.get(at).kind:
                at = pre_align_param(a_inner, dm.arenas.types)
        if not at.is_valid() or Int(at.raw) >= Int(dm.arenas.types.count()):
            return
        if case .struct_type(_, a_pspan) = dm.arenas.types.get(at).kind:
            if a_pspan.is_empty():
                return
            var f_pv_raw = dm.arenas.types.param_slice_view(f_pspan)
            var a_pv_raw = dm.arenas.types.param_slice_view(a_pspan)
            var f_keys = List[Tuple[DeclId, Int]]()
            for fi in range(len(f_pv_raw)):
                var fk = _extract_formal_origin_param_key(
                    dm, f_pv_raw[fi], callee_pds
                )
                if fk[0].is_valid() or fk[1] >= 0:
                    f_keys.append(fk)
            if len(f_keys) == 0:
                return
            var a_oids = List[OriginId]()
            for ai in range(len(a_pv_raw)):
                var aext = _extract_ptr_span_origin_and_mut_from_pe(
                    dm, a_pv_raw[ai], False
                )
                if aext[0].is_valid():
                    a_oids.append(aext[0])
            var npairs = min(len(f_keys), len(a_oids))
            for pi in range(npairs):
                if f_keys[pi][0].is_valid():
                    decl_map[f_keys[pi][0]] = a_oids[pi]
                elif f_keys[pi][1] >= 0:
                    imp_map[UInt16(f_keys[pi][1])] = a_oids[pi]
        return
    if case .ref_type(_, so, _) = st_k:
        var s_st = dm.arenas.origins.strip_mut_cast(so)
        var eff_ao = _effective_ref_arg_origin_sema(dm, arg_cv)
        if eff_ao.is_valid():
            if case .implicit_origin_ref(0, oidx, _) = dm.arenas.origins.get(
                s_st
            ):
                imp_map[oidx] = eff_ao
            elif case .param_decl_ref(opd, _) = dm.arenas.origins.get(s_st):
                decl_map[opd] = eff_ao
            elif case .param_index_ref(0, pidx, _) = dm.arenas.origins.get(
                s_st
            ):
                if Int(pidx) < len(callee_pds):
                    decl_map[callee_pds[Int(pidx)]] = eff_ao
        var arg_mut = _cvalue_mutability(dm, arg_cv)
        if (
            arg_cv.category == ValueCategory.rvalue
            or arg_cv.category == ValueCategory.pvalue
        ):
            arg_mut = OriginMutability.imm()
        elif (
            arg_cv.category == ValueCategory.bvalue
            and arg_mut == OriginMutability.mut()
        ):
            arg_mut = OriginMutability.imm()
        if case .parametric(mpe0) = dm.arenas.origins.mutability_of(so):
            var mpd0 = _extract_mut_bool_param_decl(
                dm.arenas.param_exprs, mpe0, callee_pds
            )
            if mpd0.is_valid():
                mut_decl_map[mpd0] = arg_mut
        if case .parametric(mpe1) = dm.arenas.origins.mutability_of(s_st):
            var mpd1 = _extract_mut_bool_param_decl(
                dm.arenas.param_exprs, mpe1, callee_pds
            )
            if mpd1.is_valid():
                mut_decl_map[mpd1] = arg_mut
        if case .param_decl_ref(opd2, _) = dm.arenas.origins.get(s_st):
            if dm.arenas.decls.is_valid_id(
                opd2
            ) and dm.arenas.decls.has_signature(opd2):
                var op_t = pre_align_param(
                    dm.arenas.decls.get_signature(opd2).type_id,
                    dm.arenas.types,
                )
                if op_t.is_valid() and Int(op_t.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(_, opsp) = dm.arenas.types.get(
                        op_t
                    ).kind:
                        var opv = dm.arenas.types.param_slice_view(opsp)
                        if len(opv) > 0:
                            var mpd2 = _extract_mut_bool_param_decl(
                                dm.arenas.param_exprs, opv[0], callee_pds
                            )
                            if mpd2.is_valid():
                                mut_decl_map[mpd2] = arg_mut


def _subst_origin_maps_sema(
    mut origins: OriginArena,
    param_exprs: ParamExprStore,
    mut parametric_interiors: Set[OriginId],
    oid: OriginId,
    callee_pds: ImmSpan[DeclId, _],
    decl_map: Dict[DeclId, OriginId],
    imp_map: Dict[UInt16, OriginId],
    mut_decl_map: Dict[DeclId, OriginMutability],
    tag_sym_map: Dict[UInt32, UInt32],
    depth: Int = 0,
) -> OriginId:
    """Substitutes formal `param_decl_ref`, `param_index_ref(0, idx)`,
    `implicit_origin_ref(0, idx)`, and parametric mutability bool parameters
    with caller argument origins and mutabilities while preserving
    parametric-interior tracking.
    """
    if (
        depth > 16
        or not oid.is_valid()
        or Int(oid.raw) >= Int(origins.count())
        or (
            len(decl_map) == 0
            and len(imp_map) == 0
            and len(mut_decl_map) == 0
            and len(tag_sym_map) == 0
        )
    ):
        return oid
    match origins.get(oid):
        case .param_decl_ref(pd, m):
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if case .some(to_oid) = decl_map.find(pd):
                if nm == OriginMutability.imm():
                    return origins.intern_mut_cast(to_oid, nm)
                return to_oid
            if nm != m:
                return origins.intern_mut_cast(oid, nm)
            return oid
        case .param_index_ref(odep, pidx, m):
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if odep == 0 and Int(pidx) < len(callee_pds):
                var pd = callee_pds[Int(pidx)]
                if case .some(to_oid) = decl_map.find(pd):
                    if nm == OriginMutability.imm():
                        return origins.intern_mut_cast(to_oid, nm)
                    return to_oid
            if nm != m:
                return origins.intern_mut_cast(oid, nm)
            return oid
        case .implicit_origin_ref(odep, oidx, m):
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if odep == 0:
                if case .some(to_oid) = imp_map.find(oidx):
                    if nm == OriginMutability.imm():
                        return origins.intern_mut_cast(to_oid, nm)
                    return to_oid
            if nm != m:
                return origins.intern_mut_cast(oid, nm)
            return oid
        case .interior_origin(b, tag, m):
            var nb = _subst_origin_maps_sema(
                origins,
                param_exprs,
                parametric_interiors,
                b,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            var new_tag = tag
            var tag_resolved_literal = False
            if case .some(lit_tag) = tag_sym_map.find(tag):
                new_tag = lit_tag
                tag_resolved_literal = True
            if nb == b and new_tag == tag:
                if nm != m:
                    return origins.intern_mut_cast(oid, nm)
                return oid
            var was_param = (
                oid in parametric_interiors
            ) and not tag_resolved_literal
            try:
                var ni = origins.intern_interior(nb, new_tag)
                var res = ni
                if nm == OriginMutability.imm():
                    res = origins.intern_mut_cast(ni, nm)
                elif nm == OriginMutability.mut():
                    if case .parametric(_) = origins.mutability_of(ni):
                        res = origins.intern_mut_cast(ni, nm)
                if was_param:
                    parametric_interiors.add(ni)
                    parametric_interiors.add(res)
                return res
            except:
                if nm == OriginMutability.imm():
                    return origins.intern_mut_cast(nb, nm)
                elif nm == OriginMutability.mut():
                    if case .parametric(_) = origins.mutability_of(nb):
                        return origins.intern_mut_cast(nb, nm)
                return nb
        case .origin_subtree(b, m):
            var nb = _subst_origin_maps_sema(
                origins,
                param_exprs,
                parametric_interiors,
                b,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if nb == b:
                if nm != m:
                    return origins.intern_mut_cast(oid, nm)
                return oid
            var ns = origins.intern_subtree(nb)
            if nm == OriginMutability.imm():
                return origins.intern_mut_cast(ns, nm)
            elif nm == OriginMutability.mut():
                if case .parametric(_) = origins.mutability_of(ns):
                    return origins.intern_mut_cast(ns, nm)
            return ns
        case .origin_element(b, idx_pe, m):
            var nb = _subst_origin_maps_sema(
                origins,
                param_exprs,
                parametric_interiors,
                b,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if nb == b:
                if nm != m:
                    return origins.intern_mut_cast(oid, nm)
                return oid
            try:
                var ne = origins.intern_element(nb, idx_pe)
                if nm == OriginMutability.imm():
                    return origins.intern_mut_cast(ne, nm)
                elif nm == OriginMutability.mut():
                    if case .parametric(_) = origins.mutability_of(ne):
                        return origins.intern_mut_cast(ne, nm)
                return ne
            except:
                if nm == OriginMutability.imm():
                    return origins.intern_mut_cast(nb, nm)
                elif nm == OriginMutability.mut():
                    if case .parametric(_) = origins.mutability_of(nb):
                        return origins.intern_mut_cast(nb, nm)
                return nb
        case .origin_field(b, fsym, fdecl, m):
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if b.is_valid() and Int(b.raw) < Int(origins.count()):
                var b_st = origins.strip_mut_cast(b)
                if b_st.is_valid() and Int(b_st.raw) < Int(origins.count()):
                    if case .param_decl_ref(b_pd, _) = origins.get(b_st):
                        if case .some(b_to) = decl_map.find(b_pd):
                            if b_to.is_valid() and Int(b_to.raw) < Int(
                                origins.count()
                            ):
                                var b_to_st = origins.strip_mut_cast(b_to)
                                if b_to_st.is_valid() and Int(
                                    b_to_st.raw
                                ) < Int(origins.count()):
                                    if case .origin_field(
                                        to_b, to_fsym, _, _
                                    ) = origins.get(b_to_st):
                                        if (
                                            to_fsym == fsym
                                            and to_b.is_valid()
                                            and Int(to_b.raw)
                                            < Int(origins.count())
                                        ):
                                            var to_b_st = (
                                                origins.strip_mut_cast(to_b)
                                            )
                                            if to_b_st.is_valid() and Int(
                                                to_b_st.raw
                                            ) < Int(origins.count()):
                                                if case .param_decl_ref(
                                                    to_b_pd, _
                                                ) = origins.get(to_b_st):
                                                    if to_b_pd == b_pd:
                                                        if nm != m:
                                                            return origins.intern_mut_cast(
                                                                oid, nm
                                                            )
                                                        return oid
            var nb = _subst_origin_maps_sema(
                origins,
                param_exprs,
                parametric_interiors,
                b,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if nb == b:
                if nm != m:
                    return origins.intern_mut_cast(oid, nm)
                return oid
            try:
                var nf = origins.intern_field(nb, fsym, fdecl)
                if nm == OriginMutability.imm():
                    return origins.intern_mut_cast(nf, nm)
                elif nm == OriginMutability.mut():
                    if case .parametric(_) = origins.mutability_of(nf):
                        return origins.intern_mut_cast(nf, nm)
                return nf
            except:
                if nm == OriginMutability.imm():
                    return origins.intern_mut_cast(nb, nm)
                elif nm == OriginMutability.mut():
                    if case .parametric(_) = origins.mutability_of(nb):
                        return origins.intern_mut_cast(nb, nm)
                return nb
        case .origin_mut_cast(m, inner):
            var ni = _subst_origin_maps_sema(
                origins,
                param_exprs,
                parametric_interiors,
                inner,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if ni == inner and nm == m:
                return oid
            return origins.intern_mut_cast(ni, nm)
        case .origin_union(span, m):
            var ops = origins.snapshot_union_ids(span)
            var changed = False
            for i in range(len(ops)):
                var no = _subst_origin_maps_sema(
                    origins,
                    param_exprs,
                    parametric_interiors,
                    ops[i],
                    callee_pds,
                    decl_map,
                    imp_map,
                    mut_decl_map,
                    tag_sym_map,
                    depth + 1,
                )
                if no != ops[i]:
                    ops[i] = no
                    changed = True
            var nm = _subst_mutability_sema(
                param_exprs, m, mut_decl_map, callee_pds
            )
            if not changed and nm == m:
                return oid
            if nm == OriginMutability.imm():
                return origins.intern_union_typed(ops, nm)
            var any_imm = False
            var all_mut = len(ops) > 0
            for i in range(len(ops)):
                var om_i = origins.mutability_of(ops[i])
                if om_i == OriginMutability.imm():
                    any_imm = True
                    all_mut = False
                    break
                elif om_i != OriginMutability.mut():
                    all_mut = False
            var res_mut = OriginMutability.imm() if any_imm else (
                OriginMutability.mut() if all_mut else OriginMutability.parametric(
                    ParamExprId.INVALID
                )
            )
            return origins.intern_union_typed(ops, res_mut)
        case _:
            return oid


def _subst_origin_decl_sema(
    mut origins: OriginArena,
    param_exprs: ParamExprStore,
    oid: OriginId,
    from_decl: DeclId,
    to_oid: OriginId,
    depth: Int = 0,
) -> OriginId:
    var dm_map = Dict[DeclId, OriginId]()
    if from_decl.is_valid() and to_oid.is_valid():
        dm_map[from_decl] = to_oid
    var imp_map = Dict[UInt16, OriginId]()
    var mut_map = Dict[DeclId, OriginMutability]()
    var empty_tags = Dict[UInt32, UInt32]()
    var dummy_p = Set[OriginId]()
    var empty_pds = List[DeclId]()
    return _subst_origin_maps_sema(
        origins,
        param_exprs,
        dummy_p,
        oid,
        ImmSpan(empty_pds),
        dm_map,
        imp_map,
        mut_map,
        empty_tags,
        depth,
    )


def _find_std_view_mut_slot(
    dm: DeclMaterializer, sd_raw: DeclId, n_params: Int
) -> Int:
    """For stdlib-gated `Span`, `Pointer`, `UnsafePointer`, and `Origin`, returns
    the parameter slot index named `"mut"` (strictly skipping `"is_owned"`), or `-1`.
    """
    if n_params <= 0:
        return -1
    var sd = unwrap_import_decl_fast(dm, sd_raw)
    if not dm.arenas.decls.is_valid_id(sd) or not dm.is_std_package_decl(sd):
        return -1
    var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
        sd, dm.arenas.decls, dm.arenas.interner
    )
    if (
        sk != StdSymbolKind.span
        and sk != StdSymbolKind.pointer
        and sk != StdSymbolKind.unsafe_pointer
        and sk != StdSymbolKind.origin
    ):
        return -1
    if not dm.arenas.decls.has_signature(sd):
        return -1
    var pds = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(sd).param_decls
    )
    for i in range(len(pds)):
        if i < n_params and dm.arenas.decls.is_valid_id(pds[i]):
            var pnm = dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(pds[i]).name_sym
            )
            if pnm == "mut":
                return i
    var gp_sp = dm.arenas.decls.get_param_specs(sd)
    if gp_sp.is_empty():
        var st = pre_align_param(
            dm.arenas.decls.get_signature(sd).type_id, dm.arenas.types
        )
        if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(st).kind:
                case .type_signature(rps) | .generator_type(rps, _, _):
                    gp_sp = rps
                case _:
                    pass
    var gps = dm.arenas.types.fn_param_slice_view(gp_sp)
    for i in range(len(gps)):
        if i < n_params and gps[i].name_sym != 0:
            var pnm = dm.arenas.interner.resolve_ref(gps[i].name_sym)
            if pnm == "mut":
                return i
    return -1


def _pe_is_std_origin_struct_val(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    if case .value(.struct_val(st, _)) = dm.arenas.param_exprs.nodes[
        Int(pe.raw)
    ]:
        var ct = pre_align_param(st, dm.arenas.types)
        if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(sd_r, _) = dm.arenas.types.get(ct).kind:
                var sd = unwrap_import_decl_fast(dm, sd_r)
                if dm.arenas.decls.is_valid_id(sd) and dm.is_std_package_decl(
                    sd
                ):
                    return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                        sd,
                        dm.arenas.decls,
                        dm.arenas.interner,
                        StdSymbolKind.origin,
                    )
    return False


def _subst_origin_maps_in_pe_sema(
    mut dm: DeclMaterializer,
    pe: ParamExprId,
    callee_pds: ImmSpan[DeclId, _],
    decl_map: Dict[DeclId, OriginId],
    imp_map: Dict[UInt16, OriginId],
    mut_decl_map: Dict[DeclId, OriginMutability],
    tag_sym_map: Dict[UInt32, UInt32],
    depth: Int = 0,
) -> ParamExprId:
    """Recursively substitutes formal call-argument origins and parametric
    mutability bool parameters across all `ParamExprNode` / `PValue` variants.
    """
    if (
        depth > 12
        or not pe.is_valid()
        or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return pe
    if len(mut_decl_map) > 0 and not _pe_is_std_origin_struct_val(dm, pe):
        var mpd = _extract_mut_bool_param_decl(
            dm.arenas.param_exprs, pe, callee_pds
        )
        if mpd.is_valid():
            if case .some(tm) = mut_decl_map.find(mpd):
                if tm == OriginMutability.mut():
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(True))
                    )
                elif tm == OriginMutability.imm():
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(False))
                    )
                elif case .parametric(cmpe) = tm:
                    if cmpe.is_valid() and cmpe != pe:
                        return cmpe

    var pnode = dm.arenas.param_exprs.nodes[Int(pe.raw)].copy()
    match pnode:
        case .param_decl_ref(pd, pt):
            if case .some(to_oid) = decl_map.find(pd):
                var eff_o = to_oid
                if _origin_type_mut_code(dm, pt) < 0:
                    eff_o = dm.arenas.origins.intern_mut_cast(
                        to_oid, OriginMutability.imm()
                    )
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.origin_val(eff_o))
                )
            if case .some(tm) = mut_decl_map.find(pd):
                if tm == OriginMutability.mut():
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(True))
                    )
                elif tm == OriginMutability.imm():
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(False))
                    )
                elif case .parametric(cmpe) = tm:
                    if cmpe.is_valid() and cmpe != pe:
                        return cmpe
            var npt = _subst_origin_maps_in_type_sema(
                dm,
                pt,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if npt != pt:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd, npt)
                )
            return pe
        case .param_index_ref(d, idx, pt):
            if d == 0 and Int(idx) < len(callee_pds):
                var pd = callee_pds[Int(idx)]
                if case .some(to_oid) = decl_map.find(pd):
                    var eff_o = to_oid
                    if _origin_type_mut_code(dm, pt) < 0:
                        eff_o = dm.arenas.origins.intern_mut_cast(
                            to_oid, OriginMutability.imm()
                        )
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.origin_val(eff_o))
                    )
                if case .some(tm) = mut_decl_map.find(pd):
                    if tm == OriginMutability.mut():
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.bool_val(True))
                        )
                    elif tm == OriginMutability.imm():
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.bool_val(False))
                        )
                    elif case .parametric(cmpe) = tm:
                        if cmpe.is_valid() and cmpe != pe:
                            return cmpe
            var npt = _subst_origin_maps_in_type_sema(
                dm,
                pt,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if npt != pt:
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(d, idx, npt)
                )
            return pe
        case .value(pv):
            match pv:
                case .origin_val(ov):
                    var nov = _subst_origin_maps_sema(
                        dm.arenas.origins,
                        dm.arenas.param_exprs,
                        dm.parametric_interior_origins,
                        ov,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                    )
                    if nov != ov:
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.origin_val(nov))
                        )
                    return pe
                case .type_val(it):
                    var nit = _subst_origin_maps_in_type_sema(
                        dm,
                        it,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                        depth + 1,
                    )
                    if nit != it:
                        return dm.arenas.param_exprs.make_type(nit)
                    return pe
                case .struct_val(st, fsp):
                    var nst = _subst_origin_maps_in_type_sema(
                        dm,
                        st,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                        depth + 1,
                    )
                    var fv_raw = dm.arenas.param_exprs.args_view(fsp)
                    var fpes = List[ParamExprId](capacity=len(fv_raw))
                    for fi in range(len(fv_raw)):
                        fpes.append(fv_raw[fi])
                    var f_changed = False
                    var concrete_field_mut = 0
                    for fi in range(len(fpes)):
                        var nfe = _subst_origin_maps_in_pe_sema(
                            dm,
                            fpes[fi],
                            callee_pds,
                            decl_map,
                            imp_map,
                            mut_decl_map,
                            tag_sym_map,
                            depth + 1,
                        )
                        if nfe != fpes[fi]:
                            fpes[fi] = nfe
                            f_changed = True
                        if concrete_field_mut == 0:
                            var fext = _extract_ptr_span_origin_and_mut_from_pe(
                                dm, fpes[fi], False
                            )
                            if fext[0].is_valid() and fext[1] != 0:
                                concrete_field_mut = fext[1]
                    # Keep stdlib `Origin[mut=...]` type parameter synced with substituted `_mlir_origin` field
                    if concrete_field_mut != 0 and nst.is_valid():
                        var nst_c = pre_align_param(nst, dm.arenas.types)
                        if nst_c.is_valid() and Int(nst_c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            var nst_k = dm.arenas.types.get(nst_c).kind
                            if case .struct_type(osd, opsp) = nst_k:
                                var opv_r = dm.arenas.types.param_slice_view(
                                    opsp
                                )
                                var om_slot = _find_std_view_mut_slot(
                                    dm, osd, len(opv_r)
                                )
                                if om_slot >= 0 and om_slot < len(opv_r):
                                    var has_conc_b = False
                                    if opv_r[om_slot].is_valid():
                                        if case .some(_) = _pe_to_bool_opt(
                                            dm.arenas,
                                            dm.pg,
                                            dm.import_resolved_target,
                                            opv_r[om_slot],
                                        ):
                                            has_conc_b = True
                                    if not has_conc_b:
                                        var opv_n = List[ParamExprId](
                                            capacity=len(opv_r)
                                        )
                                        for oi in range(len(opv_r)):
                                            opv_n.append(opv_r[oi])
                                        opv_n[
                                            om_slot
                                        ] = dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.bool_val(
                                                    concrete_field_mut > 0
                                                )
                                            )
                                        )
                                        var nopsp = (
                                            dm.arenas.types.intern_param_slice(
                                                ImmSpan(opv_n)
                                            )
                                        )
                                        nst = dm.arenas.types.intern(
                                            TypeKind.struct_type(osd, nopsp)
                                        )
                    if nst == st and not f_changed:
                        return pe
                    var nfsp = dm.arenas.param_exprs.push_args(
                        ImmSpan(fpes)
                    ) if f_changed else fsp
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.struct_val(nst, nfsp))
                    )
                case .origin_set_val(os_span):
                    var els = dm.arenas.origins.snapshot_origin_set(os_span)
                    var changed = False
                    for i in range(len(els)):
                        var no = _subst_origin_maps_sema(
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            dm.parametric_interior_origins,
                            els[i].origin,
                            callee_pds,
                            decl_map,
                            imp_map,
                            mut_decl_map,
                            tag_sym_map,
                        )
                        var nm = _subst_mutability_sema(
                            dm.arenas.param_exprs,
                            els[i].mutability,
                            mut_decl_map,
                            callee_pds,
                        )
                        if no != els[i].origin or nm != els[i].mutability:
                            els[i] = OriginSetElem(nm, no)
                            changed = True
                    if not changed:
                        return pe
                    var nos = dm.arenas.origins.intern_origin_set_elems(els)
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.origin_set_val(nos))
                    )
                case .ref_pack_val(os_span, ov):
                    var els = dm.arenas.origins.snapshot_origin_set(os_span)
                    var changed = False
                    for i in range(len(els)):
                        var no = _subst_origin_maps_sema(
                            dm.arenas.origins,
                            dm.arenas.param_exprs,
                            dm.parametric_interior_origins,
                            els[i].origin,
                            callee_pds,
                            decl_map,
                            imp_map,
                            mut_decl_map,
                            tag_sym_map,
                        )
                        var nm = _subst_mutability_sema(
                            dm.arenas.param_exprs,
                            els[i].mutability,
                            mut_decl_map,
                            callee_pds,
                        )
                        if no != els[i].origin or nm != els[i].mutability:
                            els[i] = OriginSetElem(nm, no)
                            changed = True
                    var nov = _subst_origin_maps_sema(
                        dm.arenas.origins,
                        dm.arenas.param_exprs,
                        dm.parametric_interior_origins,
                        ov,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                    )
                    if not changed and nov == ov:
                        return pe
                    var nos = dm.arenas.origins.intern_origin_set_elems(
                        els
                    ) if changed else os_span
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ref_pack_val(nos, nov))
                    )
                case .symbolic_param_expr(inner_pe):
                    var n_in = _subst_origin_maps_in_pe_sema(
                        dm,
                        inner_pe,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                        depth + 1,
                    )
                    if n_in == inner_pe:
                        return pe
                    if n_in.is_valid() and Int(n_in.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        if case .value(_) = dm.arenas.param_exprs.nodes[
                            Int(n_in.raw)
                        ]:
                            return n_in
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.symbolic_param_expr(n_in))
                    )
                case .param_list_val(et, lspan):
                    var net = _subst_origin_maps_in_type_sema(
                        dm,
                        et,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                        depth + 1,
                    )
                    var lv_raw = dm.arenas.param_exprs.args_view(lspan)
                    var lpes = List[ParamExprId](capacity=len(lv_raw))
                    for li in range(len(lv_raw)):
                        lpes.append(lv_raw[li])
                    var l_changed = False
                    for li in range(len(lpes)):
                        var nl = _subst_origin_maps_in_pe_sema(
                            dm,
                            lpes[li],
                            callee_pds,
                            decl_map,
                            imp_map,
                            mut_decl_map,
                            tag_sym_map,
                            depth + 1,
                        )
                        if nl != lpes[li]:
                            lpes[li] = nl
                            l_changed = True
                    if net == et and not l_changed:
                        return pe
                    var nlsp = dm.arenas.param_exprs.push_args(
                        ImmSpan(lpes)
                    ) if l_changed else lspan
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.param_list_val(net, nlsp))
                    )
                case .enum_val(et, tag, lspan):
                    var net = _subst_origin_maps_in_type_sema(
                        dm,
                        et,
                        callee_pds,
                        decl_map,
                        imp_map,
                        mut_decl_map,
                        tag_sym_map,
                        depth + 1,
                    )
                    var lv_raw = dm.arenas.param_exprs.args_view(lspan)
                    var lpes = List[ParamExprId](capacity=len(lv_raw))
                    for li in range(len(lv_raw)):
                        lpes.append(lv_raw[li])
                    var l_changed = False
                    for li in range(len(lpes)):
                        var nl = _subst_origin_maps_in_pe_sema(
                            dm,
                            lpes[li],
                            callee_pds,
                            decl_map,
                            imp_map,
                            mut_decl_map,
                            tag_sym_map,
                            depth + 1,
                        )
                        if nl != lpes[li]:
                            lpes[li] = nl
                            l_changed = True
                    if net == et and not l_changed:
                        return pe
                    var nlsp = dm.arenas.param_exprs.push_args(
                        ImmSpan(lpes)
                    ) if l_changed else lspan
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.enum_val(net, tag, nlsp))
                    )
                case _:
                    return pe
        case .upcast(inner_pe, tr):
            var n_in = _subst_origin_maps_in_pe_sema(
                dm,
                inner_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_in == inner_pe:
                return pe
            return dm.arenas.param_exprs.intern(ParamExprNode.upcast(n_in, tr))
        case .downcast(inner_pe, tr):
            var n_in = _subst_origin_maps_in_pe_sema(
                dm,
                inner_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_in == inner_pe:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.downcast(n_in, tr)
            )
        case .struct_extract(base_pe, fidx, ft):
            var n_base = _subst_origin_maps_in_pe_sema(
                dm,
                base_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nft = _subst_origin_maps_in_type_sema(
                dm,
                ft,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_base == base_pe and nft == ft:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.struct_extract(n_base, fidx, nft)
            )
        case .struct_extract_named(base_pe, fsym, ft):
            var n_base = _subst_origin_maps_in_pe_sema(
                dm,
                base_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nft = _subst_origin_maps_in_type_sema(
                dm,
                ft,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_base != base_pe and fsym != 0:
                if dm.arenas.interner.resolve_ref(fsym) == "mut":
                    var ext_b = _extract_ptr_span_origin_and_mut_from_pe(
                        dm, n_base, False
                    )
                    if ext_b[1] != 0:
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(PValue.bool_val(ext_b[1] > 0))
                        )
            if n_base == base_pe and nft == ft:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.struct_extract_named(n_base, fsym, nft)
            )
        case .apply(fn_pe, aspan, rt):
            var n_fn = _subst_origin_maps_in_pe_sema(
                dm,
                fn_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var av_raw = dm.arenas.param_exprs.args_view(aspan)
            var apes = List[ParamExprId](capacity=len(av_raw))
            for ai in range(len(av_raw)):
                apes.append(av_raw[ai])
            var a_changed = False
            for ai in range(len(apes)):
                var na = _subst_origin_maps_in_pe_sema(
                    dm,
                    apes[ai],
                    callee_pds,
                    decl_map,
                    imp_map,
                    mut_decl_map,
                    tag_sym_map,
                    depth + 1,
                )
                if na != apes[ai]:
                    apes[ai] = na
                    a_changed = True
            var nrt = _subst_origin_maps_in_type_sema(
                dm,
                rt,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_fn == fn_pe and not a_changed and nrt == rt:
                return pe
            var nasp = dm.arenas.param_exprs.push_args(
                ImmSpan(apes)
            ) if a_changed else aspan
            return dm.arenas.param_exprs.intern(
                ParamExprNode.apply(n_fn, nasp, nrt)
            )
        case .param_op(op, aspan, rt):
            var av_raw = dm.arenas.param_exprs.args_view(aspan)
            var apes = List[ParamExprId](capacity=len(av_raw))
            for ai in range(len(av_raw)):
                apes.append(av_raw[ai])
            var a_changed = False
            for ai in range(len(apes)):
                var na = _subst_origin_maps_in_pe_sema(
                    dm,
                    apes[ai],
                    callee_pds,
                    decl_map,
                    imp_map,
                    mut_decl_map,
                    tag_sym_map,
                    depth + 1,
                )
                if na != apes[ai]:
                    apes[ai] = na
                    a_changed = True
            var nrt = _subst_origin_maps_in_type_sema(
                dm,
                rt,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if not a_changed and nrt == rt:
                return pe
            if op == ParamOpCode.logical_and and len(apes) > 0:
                var all_b = True
                var acc = True
                for ai in range(len(apes)):
                    if case .some(bv) = _pe_to_bool_opt(
                        dm.arenas, dm.pg, dm.import_resolved_target, apes[ai]
                    ):
                        if not bv:
                            acc = False
                    else:
                        all_b = False
                        break
                if all_b:
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(acc))
                    )
            elif op == ParamOpCode.logical_or and len(apes) > 0:
                var all_b = True
                var acc = False
                for ai in range(len(apes)):
                    if case .some(bv) = _pe_to_bool_opt(
                        dm.arenas, dm.pg, dm.import_resolved_target, apes[ai]
                    ):
                        if bv:
                            acc = True
                    else:
                        all_b = False
                        break
                if all_b:
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(acc))
                    )
            elif op == ParamOpCode.logical_not and len(apes) == 1:
                if case .some(bv) = _pe_to_bool_opt(
                    dm.arenas, dm.pg, dm.import_resolved_target, apes[0]
                ):
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.bool_val(not bv))
                    )
            var nasp = dm.arenas.param_exprs.push_args(
                ImmSpan(apes)
            ) if a_changed else aspan
            return dm.arenas.param_exprs.intern(
                ParamExprNode.param_op(op, nasp, nrt)
            )
        case .quote_node(inner_pe):
            var n_in = _subst_origin_maps_in_pe_sema(
                dm,
                inner_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_in == inner_pe:
                return pe
            return dm.arenas.param_exprs.intern(ParamExprNode.quote_node(n_in))
        case .origin_set_union(inner_pe):
            var n_in = _subst_origin_maps_in_pe_sema(
                dm,
                inner_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_in == inner_pe:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.origin_set_union(n_in)
            )
        case .unpacked(inner_pe):
            var n_in = _subst_origin_maps_in_pe_sema(
                dm,
                inner_pe,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if n_in == inner_pe:
                return pe
            return dm.arenas.param_exprs.intern(ParamExprNode.unpacked(n_in))
        case .origin_eq(o1, o2):
            var no1 = _subst_origin_maps_sema(
                dm.arenas.origins,
                dm.arenas.param_exprs,
                dm.parametric_interior_origins,
                o1,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
            )
            var no2 = _subst_origin_maps_sema(
                dm.arenas.origins,
                dm.arenas.param_exprs,
                dm.parametric_interior_origins,
                o2,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
            )
            if no1 == o1 and no2 == o2:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.origin_eq(no1, no2)
            )
        case .type_param(t0, t1):
            var nt0 = _subst_origin_maps_in_type_sema(
                dm,
                t0,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var nt1 = _subst_origin_maps_in_type_sema(
                dm,
                t1,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            if nt0 == t0 and nt1 == t1:
                return pe
            return dm.arenas.param_exprs.intern(
                ParamExprNode.type_param(nt0, nt1)
            )
        case _:
            return pe


def _subst_origin_maps_in_type_sema(
    mut dm: DeclMaterializer,
    tid: TypeId,
    callee_pds: ImmSpan[DeclId, _],
    decl_map: Dict[DeclId, OriginId],
    imp_map: Dict[UInt16, OriginId],
    mut_decl_map: Dict[DeclId, OriginMutability],
    tag_sym_map: Dict[UInt32, UInt32],
    depth: Int = 0,
) -> TypeId:
    """Substitutes formal call-argument origins and parametric mutability bool
    params embedded in return `struct_type` / `ref_type` / `ref_pack` /
    `origin_type` / `tuple_type` (e.g. `Span[Int, o]`, `Pointer[Int, o]`,
    `Span[Int, origin_of(xs)]`, `Pointer[T, Self._InteriorOrigin[origin]]`).
    """
    if (
        depth > 8
        or not tid.is_valid()
        or Int(tid.raw) >= Int(dm.arenas.types.count())
        or (
            len(decl_map) == 0
            and len(imp_map) == 0
            and len(mut_decl_map) == 0
            and len(tag_sym_map) == 0
        )
    ):
        return tid
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid
    var tk = dm.arenas.types.get(ct).kind.copy()
    match tk:
        case .ref_type(inner, oid, addr):
            var n_in = _subst_origin_maps_in_type_sema(
                dm,
                inner,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var n_oid = _subst_origin_maps_sema(
                dm.arenas.origins,
                dm.arenas.param_exprs,
                dm.parametric_interior_origins,
                oid,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
            )
            if n_in == inner and n_oid == oid:
                return ct
            return dm.arenas.types.intern(TypeKind.ref_type(n_in, n_oid, addr))
        case .ref_pack(pack_e, oid, addr):
            var np = _subst_origin_maps_in_pe_sema(
                dm,
                pack_e,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
                depth + 1,
            )
            var n_oid = _subst_origin_maps_sema(
                dm.arenas.origins,
                dm.arenas.param_exprs,
                dm.parametric_interior_origins,
                oid,
                callee_pds,
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
            )
            if np == pack_e and n_oid == oid:
                return ct
            return dm.arenas.types.intern(TypeKind.ref_pack(np, n_oid, addr))
        case .origin_type(om):
            var nom = _subst_mutability_sema(
                dm.arenas.param_exprs, om, mut_decl_map, callee_pds
            )
            if nom == om:
                return ct
            return dm.arenas.types.intern(TypeKind.origin_type(nom))
        case .struct_type(sd, pspan):
            if pspan.is_empty():
                return ct
            var pv_view = dm.arenas.types.param_slice_view(pspan)
            var pv = List[ParamExprId](capacity=len(pv_view))
            for i in range(len(pv_view)):
                pv.append(pv_view[i])
            var changed = False
            for i in range(len(pv)):
                var npe = _subst_origin_maps_in_pe_sema(
                    dm,
                    pv[i],
                    callee_pds,
                    decl_map,
                    imp_map,
                    mut_decl_map,
                    tag_sym_map,
                    depth + 1,
                )
                if npe != pv[i]:
                    pv[i] = npe
                    changed = True
            # Propagate concrete substituted origin mutability into stdlib-gated
            # `Span`/`Pointer`/`UnsafePointer`/`Origin` `mut` bool slot when
            # `mut` was parametric/uninitialized (never overriding explicit `False`
            # or a non-bool `type_val` slot on unexpanded 2-param `Span[T, o]`!).
            var mut_slot = _find_std_view_mut_slot(dm, sd, len(pv))
            if mut_slot >= 0 and mut_slot < len(pv):
                var slot_is_type_val = False
                if pv[mut_slot].is_valid() and Int(pv[mut_slot].raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.type_val(_)) = dm.arenas.param_exprs.nodes[
                        Int(pv[mut_slot].raw)
                    ]:
                        slot_is_type_val = True
                var has_conc_mut = False
                if not slot_is_type_val and pv[mut_slot].is_valid():
                    if case .some(_) = _pe_to_bool_opt(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        pv[mut_slot],
                    ):
                        has_conc_mut = True
                if not slot_is_type_val and not has_conc_mut:
                    var deduced_mut_code = 0
                    for oi in range(len(pv)):
                        if oi == mut_slot:
                            continue
                        var ext_o = _extract_ptr_span_origin_and_mut_from_pe(
                            dm, pv[oi], False
                        )
                        if ext_o[0].is_valid() and ext_o[1] != 0:
                            deduced_mut_code = ext_o[1]
                            break
                    if deduced_mut_code != 0:
                        var deduced_om = (
                            OriginMutability.mut() if deduced_mut_code
                            > 0 else OriginMutability.imm()
                        )
                        pv[mut_slot] = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.bool_val(deduced_mut_code > 0)
                            )
                        )
                        changed = True
                        # Sync any sibling origin param slot that still carries
                        # a parametric wrapper mutability to the concrete mutability.
                        for oi in range(len(pv)):
                            if (
                                oi == mut_slot
                                or not pv[oi].is_valid()
                                or Int(pv[oi].raw)
                                >= len(dm.arenas.param_exprs.nodes)
                            ):
                                continue
                            if case .value(.origin_val(ov_s)) = (
                                dm.arenas.param_exprs.nodes[Int(pv[oi].raw)]
                            ):
                                if ov_s.is_valid() and Int(ov_s.raw) < Int(
                                    dm.arenas.origins.count()
                                ):
                                    if case .parametric(_) = (
                                        dm.arenas.origins.mutability_of(ov_s)
                                    ):
                                        var synced_o = (
                                            dm.arenas.origins.intern_mut_cast(
                                                ov_s, deduced_om
                                            )
                                        )
                                        if synced_o != ov_s:
                                            pv[
                                                oi
                                            ] = dm.arenas.param_exprs.intern(
                                                ParamExprNode.value(
                                                    PValue.origin_val(synced_o)
                                                )
                                            )
            if not changed:
                return ct
            var nsp = dm.arenas.types.intern_param_slice(ImmSpan(pv))
            return dm.arenas.types.intern(TypeKind.struct_type(sd, nsp))
        case .tuple_type(espan):
            if espan.is_empty():
                return ct
            var ev_view = dm.arenas.types.type_slice_view(espan)
            var ev = List[TypeId](capacity=len(ev_view))
            for i in range(len(ev_view)):
                ev.append(ev_view[i])
            var changed = False
            for i in range(len(ev)):
                var ne = _subst_origin_maps_in_type_sema(
                    dm,
                    ev[i],
                    callee_pds,
                    decl_map,
                    imp_map,
                    mut_decl_map,
                    tag_sym_map,
                    depth + 1,
                )
                if ne != ev[i]:
                    ev[i] = ne
                    changed = True
            if not changed:
                return ct
            var nsp = dm.arenas.types.intern_type_slice(ImmSpan(ev))
            return dm.arenas.types.intern(TypeKind.tuple_type(nsp))
        case _:
            return ct


def _is_ref_type_cvalue(
    mut dm: DeclMaterializer,
    cv: CValue,
    receiver_cv: Optional[CValue] = None,
) -> Bool:
    """Returns `True` iff `cv.type_id` (after receiver base-param substitution)
    is a `TypeKind.ref_type` return value."""
    var tid = cv.type_id
    if case .some(rcv) = receiver_cv:
        tid = subst_mojoc_base_type_params(tid, rcv.type_id, dm)
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    if case .ref_type(_, _, _) = dm.arenas.types.get(ct).kind:
        return True
    return False


def _subst_call_arg_origins_in_cvalue(
    mut out_cv: CValue,
    callee_decl: DeclId,
    receiver_cv: Optional[CValue],
    runtime_ops: List[CallOperand],
    solver: SolverContext,
    mut dm: DeclMaterializer,
    was_ref_return: Bool = False,
    explicit_param_ops: List[CallOperand] = List[CallOperand](),
) -> TypeId:
    """Substitutes formal callee arg origins (`param_decl_ref`, `param_index_ref`,
    `implicit_origin_ref`) and parametric mutability bool params with caller
    argument `CValue.origin`s and mutabilities inside `out_cv.origin`,
    `out_cv.type_id`, and any raising callee `error_type` (returned as `TypeId`,
    or `TypeId.INVALID` if not raising or unchanged). When `was_ref_return` is
    `True` and a parametric-origin `bvalue` return resolves to concrete
    `OriginMutability.mut()`, upgrades `out_cv.category` to `ValueCategory.lvalue`.
    """
    if not dm.arenas.decls.is_valid_id(
        callee_decl
    ) or not dm.arenas.decls.has_signature(callee_decl):
        return TypeId.INVALID
    var ft = pre_align_param(
        dm.arenas.decls.get_signature(callee_decl).type_id, dm.arenas.types
    )
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
        ft = pre_align_param(gb, dm.arenas.types)
    if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
        return TypeId.INVALID
    var tps_span: SliceSpan
    var args_span: SliceSpan
    var fn_meta_idx: UInt32
    if case .fn_type(tp_sp, a_sp, _, m_idx) = dm.arenas.types.get(ft).kind:
        tps_span = tp_sp
        args_span = a_sp
        fn_meta_idx = m_idx
    else:
        return TypeId.INVALID
    var n_specs = Int(args_span.count)
    var pds_raw = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(callee_decl).param_decls
    )
    var callee_pds = List[DeclId](capacity=len(pds_raw))
    for pdi in range(len(pds_raw)):
        callee_pds.append(pds_raw[pdi])
    var tps_raw = dm.arenas.types.fn_param_slice_view(tps_span)
    var callee_tp_infer_only = List[Bool](capacity=len(callee_pds))
    for pdi in range(len(callee_pds)):
        var is_io = (
            len(tps_raw) == len(callee_pds)
            and tps_raw[pdi].passing == PassingKind.infer_only
        )
        callee_tp_infer_only.append(is_io)
    var decl_map = Dict[DeclId, OriginId]()
    var imp_map = Dict[UInt16, OriginId]()
    var mut_decl_map = Dict[DeclId, OriginMutability]()
    var tag_sym_map = Dict[UInt32, UInt32]()

    # Also bind explicit origin parameter operands (`r_loc[origin_of(loc)](...)`)
    # and concrete string literal interior tag parameters (`["element", origin]`).
    var exp_pos = 0
    for ei in range(len(explicit_param_ops)):
        ref eop = explicit_param_ops[ei]
        var epi = -1
        if eop.keyword_sym != 0:
            for pi in range(len(callee_pds)):
                if (
                    dm.arenas.decls.get_entry(callee_pds[pi]).name_sym
                    == eop.keyword_sym
                ):
                    epi = pi
                    break
        if epi < 0:
            while exp_pos < len(callee_pds) and callee_tp_infer_only[exp_pos]:
                exp_pos += 1
            epi = exp_pos
            exp_pos += 1
        if epi >= 0 and epi < len(callee_pds):
            if case .cvalue_idx(ecvi) = eop.value:
                if Int(ecvi) < len(solver.m4.cvalues):
                    var ecv = solver.m4.cvalues[Int(ecvi)].copy()
                    if case .some(epv) = ecv.pval:
                        if case .some(eoid) = extract_origin_from_pvalue(
                            dm.arenas, dm.pg, dm.import_resolved_target, epv
                        ):
                            decl_map[callee_pds[epi]] = eoid
                        elif case .string_val(lsym) = epv:
                            if lsym != 0:
                                var pd_nsym = dm.arenas.decls.get_entry(
                                    callee_pds[epi]
                                ).name_sym
                                if pd_nsym != 0:
                                    var pkey = dm.arenas.interner.intern(
                                        "<parametric:sym:"
                                        + String(
                                            dm.arenas.interner.resolve_ref(
                                                pd_nsym
                                            )
                                        )
                                        + ">"
                                    )
                                    tag_sym_map[pkey] = lsym

    if n_specs > 0:
        var offset = 0
        var spec0 = dm.arenas.types.fn_param_slice_view(args_span)[0]
        if case .some(rcv) = receiver_cv:
            var eff_ro = _effective_ref_arg_origin_sema(dm, rcv)
            if eff_ro.is_valid():
                if case .some(self_ad) = dm.fn_arg_decls.find(
                    (callee_decl, StringInterner.SYM_SELF)
                ):
                    decl_map[self_ad] = eff_ro
            _collect_formal_ref_origin_bindings(
                dm,
                spec0.type_id,
                rcv,
                ImmSpan(callee_pds),
                decl_map,
                imp_map,
                mut_decl_map,
            )
            if (
                spec0.name_sym == StringInterner.SYM_SELF
                or n_specs == len(runtime_ops) + 1
            ):
                offset = 1
        elif spec0.name_sym == StringInterner.SYM_SELF and (
            spec0.convention == ArgConvention.out
            or dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(callee_decl).name_sym
            )
            == "__init__"
        ):
            offset = 1

        var pos_cursor = offset
        for ri in range(len(runtime_ops)):
            ref rop = runtime_ops[ri]
            var pi = -1
            if rop.keyword_sym != 0:
                var specs_kw = dm.arenas.types.fn_param_slice_view(args_span)
                for si in range(offset, n_specs):
                    if specs_kw[si].name_sym == rop.keyword_sym:
                        pi = si
                        break
            if pi < 0:
                pi = pos_cursor
                pos_cursor += 1
            if pi < 0 or pi >= n_specs:
                continue
            var has_arg_cv = False
            var arg_cv = CValue(
                TypeId.INVALID,
                OriginId.INVALID,
                ValueCategory.rvalue,
                False,
                None,
            )
            if case .cvalue_idx(cvi) = rop.value:
                if Int(cvi) < len(solver.m4.cvalues):
                    arg_cv = solver.m4.cvalues[Int(cvi)].copy()
                    has_arg_cv = True
            if not has_arg_cv:
                continue
            var spec_pi = dm.arenas.types.fn_param_slice_view(args_span)[pi]
            var eff_ao = _effective_ref_arg_origin_sema(dm, arg_cv)
            if eff_ao.is_valid():
                var sname = spec_pi.name_sym
                if sname != 0:
                    if case .some(ad) = dm.fn_arg_decls.find(
                        (callee_decl, sname)
                    ):
                        decl_map[ad] = eff_ao
            _collect_formal_ref_origin_bindings(
                dm,
                spec_pi.type_id,
                arg_cv,
                ImmSpan(callee_pds),
                decl_map,
                imp_map,
                mut_decl_map,
            )

    if (
        len(decl_map) == 0
        and len(imp_map) == 0
        and len(mut_decl_map) == 0
        and len(tag_sym_map) == 0
    ):
        return TypeId.INVALID
    var pre_was_parametric_ref = False
    if (
        was_ref_return
        and out_cv.category == ValueCategory.bvalue
        and out_cv.origin.is_valid()
        and Int(out_cv.origin.raw) < Int(dm.arenas.origins.count())
    ):
        if case .parametric(_) = dm.arenas.origins.mutability_of(out_cv.origin):
            pre_was_parametric_ref = True
    if out_cv.origin.is_valid():
        out_cv.origin = _subst_origin_maps_sema(
            dm.arenas.origins,
            dm.arenas.param_exprs,
            dm.parametric_interior_origins,
            out_cv.origin,
            ImmSpan(callee_pds),
            decl_map,
            imp_map,
            mut_decl_map,
            tag_sym_map,
        )
    if (
        pre_was_parametric_ref
        and out_cv.origin.is_valid()
        and Int(out_cv.origin.raw) < Int(dm.arenas.origins.count())
        and dm.arenas.origins.mutability_of(out_cv.origin)
        == OriginMutability.mut()
    ):
        out_cv.category = ValueCategory.lvalue
    if out_cv.type_id.is_valid():
        out_cv.type_id = _subst_origin_maps_in_type_sema(
            dm,
            out_cv.type_id,
            ImmSpan(callee_pds),
            decl_map,
            imp_map,
            mut_decl_map,
            tag_sym_map,
        )
    if fn_meta_idx != 0xFFFF_FFFF and Int(fn_meta_idx) < len(
        dm.arenas.types._fn_metadata_pool
    ):
        var fm = dm.arenas.types.fn_metadata(fn_meta_idx)
        if fm.is_raising and fm.error_type.is_valid():
            return _subst_origin_maps_in_type_sema(
                dm,
                fm.error_type,
                ImmSpan(callee_pds),
                decl_map,
                imp_map,
                mut_decl_map,
                tag_sym_map,
            )
    return TypeId.INVALID


def _origin_type_mut_code(
    dm: DeclMaterializer, raw_tid: TypeId, depth: Int = 0
) -> Int:
    """Returns `+1` for `MutOrigin`/`Origin[mut=True]`, `-1` for
    `ImmOrigin`/`Origin[mut=False]`, and `0` for unconstrained polymorphic
    `Origin` or non-origin types."""
    if depth > 6 or not raw_tid.is_valid():
        return 0
    if case .some(om) = _origin_mut_opt(
        dm.arenas, dm.pg, dm.import_resolved_target, raw_tid
    ):
        if om == OriginMutability.mut():
            return 1
        if om == OriginMutability.imm():
            return -1
        if case .parametric(om_pe) = om:
            if case .some(bv) = _pe_to_bool_opt(
                dm.arenas, dm.pg, dm.import_resolved_target, om_pe
            ):
                return 1 if bv else -1
        return 0
    var ct = pre_align_param(raw_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return 0
    if case .param_decl_type(pd_raw) = dm.arenas.types.get(ct).kind:
        var pd_u = unwrap_import_decl_fast(dm, pd_raw)
        if dm.arenas.decls.is_valid_id(pd_u):
            if dm.is_std_package_decl(pd_u):
                var pd_k = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    pd_u, dm.arenas.decls, dm.arenas.interner
                )
                if pd_k == StdSymbolKind.mut_origin:
                    return 1
                if pd_k == StdSymbolKind.imm_origin:
                    return -1
            if dm.arenas.decls.get_entry(
                pd_u
            ).kind == DeclKind.alias_decl and dm.arenas.decls.has_body(pd_u):
                if case .some(.type_val(rhs_t)) = dm.arenas.decls.get_body(
                    pd_u
                ).comptime_value:
                    return _origin_type_mut_code(dm, rhs_t, depth + 1)
            if dm.arenas.decls.has_signature(pd_u):
                return _origin_type_mut_code(
                    dm, dm.arenas.decls.get_signature(pd_u).type_id, depth + 1
                )
    return 0


def _origin_concrete_mut_code(
    dm: DeclMaterializer, oid: OriginId, depth: Int = 0
) -> Int:
    """Returns `+1` for concrete `mut`, `-1` for concrete `imm`, `0` for parametric/unknown.
    """
    if (
        depth > 8
        or not oid.is_valid()
        or Int(oid.raw) >= Int(dm.arenas.origins.count())
    ):
        return 0
    var om = dm.arenas.origins.mutability_of(oid)
    if om == OriginMutability.mut():
        return 1
    if om == OriginMutability.imm():
        return -1
    if case .parametric(mpe) = om:
        if case .some(bv) = _pe_to_bool_opt(
            dm.arenas, dm.pg, dm.import_resolved_target, mpe
        ):
            return 1 if bv else -1
    match dm.arenas.origins.get(oid):
        case .interior_origin(base, _, _) | .origin_field(
            base, _, _, _
        ) | .origin_element(base, _, _) | .origin_subtree(base, _):
            return _origin_concrete_mut_code(dm, base, depth + 1)
        case .param_decl_ref(pd, _):
            if dm.arenas.decls.is_valid_id(
                pd
            ) and dm.arenas.decls.has_signature(pd):
                return _origin_type_mut_code(
                    dm, dm.arenas.decls.get_signature(pd).type_id
                )
            return 0
        case _:
            return 0


def _extract_ptr_span_origin_and_mut_from_pe(
    dm: DeclMaterializer,
    pe: ParamExprId,
    is_owned_flag_param: Bool,
    depth: Int = 0,
) -> Tuple[OriginId, Int]:
    """Resolves `(origin_id, mut_code)` (`+1` mut, `-1` imm, `0` parametric/unknown)
    from a `Pointer`/`Span`/`UnsafePointer` type parameter expression by peeling
    `struct_extract` / `apply` / `param_decl_ref` origin forms while keeping
    genuinely unconstrained polymorphic `Origin` parameters at `0`."""
    if depth > 6 or not pe.is_valid():
        return (OriginId.INVALID, 0)
    var cur_pe = unwrap_upcast_downcast_pe(dm, pe)
    var uw_steps = 0
    while (
        uw_steps < 8
        and cur_pe.is_valid()
        and Int(cur_pe.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        uw_steps += 1
        var cnode = dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]
        if case .value(.symbolic_param_expr(inner_s)) = cnode:
            cur_pe = unwrap_upcast_downcast_pe(dm, inner_s)
            continue
        break
    if not cur_pe.is_valid() or Int(cur_pe.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return (OriginId.INVALID, 0)
    if not is_owned_flag_param:
        if case .some(bv) = _pe_to_bool_opt(
            dm.arenas, dm.pg, dm.import_resolved_target, cur_pe
        ):
            return (OriginId.INVALID, 1 if bv else -1)
    var pnode = dm.arenas.param_exprs.nodes[Int(cur_pe.raw)]
    match pnode:
        case .value(.origin_val(ov)):
            return (ov, _origin_concrete_mut_code(dm, ov))
        case .value(v_s):
            if case .some(sv_oid) = extract_origin_from_pvalue(
                dm.arenas, dm.pg, dm.import_resolved_target, v_s
            ):
                return (sv_oid, _origin_concrete_mut_code(dm, sv_oid))
            return (OriginId.INVALID, 0)
        case .param_decl_ref(pd_i, pt_i):
            if dm.arenas.decls.is_valid_id(pd_i):
                if dm.arenas.decls.get_entry(
                    pd_i
                ).kind == DeclKind.alias_decl and dm.arenas.decls.has_body(
                    pd_i
                ):
                    if case .some(acv_p) = dm.arenas.decls.get_body(
                        pd_i
                    ).comptime_value:
                        if case .some(ao_p) = extract_origin_from_pvalue(
                            dm.arenas, dm.pg, dm.import_resolved_target, acv_p
                        ):
                            return (ao_p, _origin_concrete_mut_code(dm, ao_p))
            var tm_pt = _origin_type_mut_code(dm, pt_i)
            if tm_pt != 0:
                return (OriginId.INVALID, tm_pt)
            if dm.arenas.decls.is_valid_id(
                pd_i
            ) and dm.arenas.decls.has_signature(pd_i):
                var tm_sig = _origin_type_mut_code(
                    dm, dm.arenas.decls.get_signature(pd_i).type_id
                )
                if tm_sig != 0:
                    return (OriginId.INVALID, tm_sig)
            return (OriginId.INVALID, 0)
        case .struct_extract(base_pe, _, _) | .struct_extract_named(
            base_pe, _, _
        ):
            return _extract_ptr_span_origin_and_mut_from_pe(
                dm, base_pe, is_owned_flag_param, depth + 1
            )
        case .apply(callee_pe, arg_span, _):
            # Check stdlib origin alias constructors (`MutOrigin`, `ImmOrigin`, `Origin`)
            var av_raw = dm.arenas.param_exprs.args_view(arg_span)
            var a_pes = List[ParamExprId](capacity=len(av_raw))
            for ai in range(len(av_raw)):
                a_pes.append(av_raw[ai])
            var callee_u = unwrap_upcast_downcast_pe(dm, callee_pe)
            var gd_raw = DeclId.INVALID
            if callee_u.is_valid() and Int(callee_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var cnode = dm.arenas.param_exprs.nodes[Int(callee_u.raw)]
                if case .value(.generator_val(gd0, _)) = cnode:
                    gd_raw = gd0
                elif case .param_decl_ref(gd0, _) = cnode:
                    gd_raw = gd0
            var gd = unwrap_import_decl_fast(dm, gd_raw)
            if dm.arenas.decls.is_valid_id(gd) and dm.is_std_package_decl(gd):
                var gk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    gd, dm.arenas.decls, dm.arenas.interner
                )
                if gk == StdSymbolKind.imm_origin:
                    return (OriginId.INVALID, -1)
                if gk == StdSymbolKind.mut_origin:
                    return (OriginId.INVALID, 1)
                if gk == StdSymbolKind.origin and len(a_pes) > 0:
                    if case .some(obv) = _pe_to_bool_opt(
                        dm.arenas, dm.pg, dm.import_resolved_target, a_pes[0]
                    ):
                        return (OriginId.INVALID, 1 if obv else -1)
                    return (OriginId.INVALID, 0)
            for ai in range(len(a_pes)):
                var ar = _extract_ptr_span_origin_and_mut_from_pe(
                    dm, a_pes[ai], False, depth + 1
                )
                if ar[0].is_valid() and ar[1] != 0:
                    return ar
            return (OriginId.INVALID, 0)
        case _:
            return (OriginId.INVALID, 0)


def _unwrap_ref_cvalue(
    cv: CValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut solver: SolverContext,
    receiver_cv: Optional[CValue] = None,
    callee_decl: DeclId = DeclId.INVALID,
) -> CValue:
    """Unwraps `TypeKind.ref_type(inner, oid, addr)` returned by `OverloadResolver` into
    an `lvalue`/`bvalue` `CValue` with accurate `OriginId` and mutability (preserving
    concrete/interior/subtree/field origins per G6).
    """
    var eff_cv = cv.copy()
    if case .some(rcv) = receiver_cv:
        var callee_has_own_params = False
        if (
            callee_decl.is_valid()
            and dm.arenas.decls.is_valid_id(callee_decl)
            and dm.arenas.decls.has_signature(callee_decl)
        ):
            callee_has_own_params = not dm.arenas.decls.get_signature(
                callee_decl
            ).param_decls.is_empty()
        if not callee_has_own_params:
            eff_cv.type_id = subst_mojoc_base_type_params(
                eff_cv.type_id, rcv.type_id, dm
            )
    var ct = pre_align_param(eff_cv.type_id, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return eff_cv^
    if case .ref_type(inner_tid, ref_oid, _) = dm.arenas.types.get(ct).kind:
        # Generic by-value returns like `rebind[dest_type](lit)` whose declared
        # (unsubstituted) return type is a type parameter (`dest_type: AnyType`),
        # NOT a Mojo `-> ref[...]` return, must preserve their raw `!lit.ref`
        # value type (`TypeKind.ref_type`) rather than auto-dereferencing into
        # an owned `dest_type` lvalue.
        var raw_ret_is_interior = False
        if (
            callee_decl.is_valid()
            and dm.arenas.decls.is_valid_id(callee_decl)
            and dm.arenas.decls.has_signature(callee_decl)
        ):
            var raw_cft = pre_align_param(
                dm.arenas.decls.get_signature(callee_decl).type_id,
                dm.arenas.types,
            )
            if raw_cft.is_valid() and Int(raw_cft.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .generator_type(_, raw_cgb, _) = dm.arenas.types.get(
                    raw_cft
                ).kind:
                    raw_cft = pre_align_param(raw_cgb, dm.arenas.types)
                if raw_cft.is_valid() and Int(raw_cft.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, _, raw_ret_t, _) = dm.arenas.types.get(
                        raw_cft
                    ).kind:
                        var raw_rtc = pre_align_param(
                            raw_ret_t, dm.arenas.types
                        )
                        if raw_rtc.is_valid() and Int(raw_rtc.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(raw_rtc).kind:
                                case .param_decl_type(_) | .param_index_type(
                                    _, _
                                ):
                                    return CValue(
                                        ct,
                                        eff_cv.origin,
                                        ValueCategory.rvalue,
                                        eff_cv.is_comptime,
                                        eff_cv.pval,
                                    )
                                case .ref_type(_, raw_ro, _):
                                    if raw_ro.is_valid() and Int(
                                        raw_ro.raw
                                    ) < Int(dm.arenas.origins.count()):
                                        var raw_ro_u = (
                                            dm.arenas.origins.strip_mut_cast(
                                                raw_ro
                                            )
                                        )
                                        if case .interior_origin(
                                            _, _, _
                                        ) = dm.arenas.origins.get(raw_ro_u):
                                            raw_ret_is_interior = True
                                case _:
                                    pass
        var inner_copy = inner_tid
        var eff_oid = ref_oid
        var eff_inner = resolve_type_projection_sema(
            inner_copy, solver, dm, diag, FileSpan.INVALID
        )
        if case .some(rcv) = receiver_cv:
            if callee_decl.is_valid():
                var r_decl_map = Dict[DeclId, OriginId]()
                var r_imp_map = Dict[UInt16, OriginId]()
                var r_mut_decl_map = Dict[DeclId, OriginMutability]()
                var cpds = List[DeclId]()
                var eff_ro = _effective_ref_arg_origin_sema(dm, rcv)
                if eff_ro.is_valid():
                    if case .some(self_ad) = dm.fn_arg_decls.find(
                        (callee_decl, StringInterner.SYM_SELF)
                    ):
                        r_decl_map[self_ad] = eff_ro
                # Also map `.mojoc` formal `ref self` origin & parametric mutability params (`List.__getitem__`, `Dict.setdefault`)
                if dm.arenas.decls.has_signature(callee_decl):
                    var cft = pre_align_param(
                        dm.arenas.decls.get_signature(callee_decl).type_id,
                        dm.arenas.types,
                    )
                    var cpds_raw = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(callee_decl).param_decls
                    )
                    for cpdi in range(len(cpds_raw)):
                        cpds.append(cpds_raw[cpdi])
                    if cft.is_valid() and Int(cft.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .generator_type(_, cgb, _) = (
                            dm.arenas.types.get(cft).kind
                        ):
                            cft = pre_align_param(cgb, dm.arenas.types)
                        if cft.is_valid() and Int(cft.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .fn_type(_, casp, _, _) = (
                                dm.arenas.types.get(cft).kind
                            ):
                                var cspecs = (
                                    dm.arenas.types.fn_param_slice_view(casp)
                                )
                                if len(cspecs) > 0:
                                    _collect_formal_ref_origin_bindings(
                                        dm,
                                        cspecs[0].type_id,
                                        rcv,
                                        ImmSpan(cpds),
                                        r_decl_map,
                                        r_imp_map,
                                        r_mut_decl_map,
                                    )
                var r_empty_tags = Dict[UInt32, UInt32]()
                eff_oid = _subst_origin_maps_sema(
                    dm.arenas.origins,
                    dm.arenas.param_exprs,
                    dm.parametric_interior_origins,
                    eff_oid,
                    ImmSpan(cpds),
                    r_decl_map,
                    r_imp_map,
                    r_mut_decl_map,
                    r_empty_tags,
                )
        var eff_mut = OriginMutability.imm()
        if eff_oid.is_valid() and Int(eff_oid.raw) < Int(
            dm.arenas.origins.count()
        ):
            eff_mut = dm.arenas.origins.mutability_of(eff_oid)
        var ast_ref_mut = _ast_ref_return_mutability(callee_decl, dm)
        if ast_ref_mut > 0:
            eff_mut = OriginMutability.mut()
            if not _is_untracked_origin_sema(dm.arenas.origins, eff_oid):
                eff_oid = dm.arenas.origins.intern_mut_cast(
                    eff_oid, OriginMutability.mut()
                )
            else:
                eff_oid = dm.arenas.origins.intern_untracked_origin(
                    OriginMutability.mut()
                )
        elif ast_ref_mut < 0:
            eff_mut = OriginMutability.imm()
            if not _is_untracked_origin_sema(dm.arenas.origins, eff_oid):
                eff_oid = dm.arenas.origins.intern_mut_cast(
                    eff_oid, OriginMutability.imm()
                )
            else:
                eff_oid = dm.arenas.origins.intern_untracked_origin(
                    OriginMutability.imm()
                )
        var eff_cat = ValueCategory.bvalue
        var is_explicit_interior_ret = raw_ret_is_interior
        if (
            not is_explicit_interior_ret
            and callee_decl.is_valid()
            and dm.arenas.decls.is_valid_id(callee_decl)
            and eff_oid.is_valid()
            and Int(eff_oid.raw) < Int(dm.arenas.origins.count())
        ):
            if case .interior_origin(int_b, _, _) = dm.arenas.origins.get(
                eff_oid
            ):
                if eff_oid in dm.parametric_interior_origins:
                    is_explicit_interior_ret = True
                elif int_b.is_valid() and Int(int_b.raw) < Int(
                    dm.arenas.origins.count()
                ):
                    match dm.arenas.origins.get(int_b):
                        case .param_decl_ref(ib_pd, _):
                            if (
                                dm.arenas.decls.is_valid_id(ib_pd)
                                and dm.arenas.decls.get_entry(ib_pd).parent_decl
                                == callee_decl
                            ):
                                is_explicit_interior_ret = True
                        case .param_index_ref(0, _, _) | .implicit_origin_ref(
                            0, _, _
                        ):
                            if (
                                dm.arenas.decls.has_signature(callee_decl)
                                and not dm.arenas.decls.get_signature(
                                    callee_decl
                                ).param_decls.is_empty()
                            ):
                                is_explicit_interior_ret = True
                        case _:
                            pass
        var is_ptr_or_span_mut = False
        var is_ptr_or_span_imm = False
        var is_ptr_or_span_parametric = False
        var explicit_param_oid = OriginId.INVALID
        var eff_rcv = Optional[CValue](
            None
        ) if is_explicit_interior_ret else receiver_cv.copy()
        if case .some(rcv) = eff_rcv:
            if case .some(rt_tup) = _extract_struct_type_and_params(
                dm.arenas.types, rcv.type_id
            ):
                var rsd = unwrap_import_decl_fast(dm, rt_tup[0])
                if dm.arenas.decls.is_valid_id(rsd) and dm.is_std_package_decl(
                    rsd
                ):
                    var rk = (
                        dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                            rsd, dm.arenas.decls, dm.arenas.interner
                        )
                    )
                    if (
                        rk == StdSymbolKind.pointer
                        or rk == StdSymbolKind.unsafe_pointer
                        or rk == StdSymbolKind.span
                        or rk == StdSymbolKind.mut_pointer
                        or rk == StdSymbolKind.mut_unsafe_pointer
                        or rk == StdSymbolKind.mut_span
                        or rk == StdSymbolKind.variadic_list
                        or rk == StdSymbolKind.variadic_list_mem
                        or rk == StdSymbolKind.variadic_pack
                    ):
                        var explicit_param_mut = 0
                        var pv_raw = dm.arenas.types.param_slice_view(rt_tup[1])
                        var pv = List[ParamExprId](capacity=len(pv_raw))
                        for pi_c in range(len(pv_raw)):
                            pv.append(pv_raw[pi_c])
                        var r_has_pds = dm.arenas.decls.has_signature(rsd)
                        var r_pds_raw = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_signature(rsd).param_decls
                        ) if r_has_pds else dm.arenas.decls.decl_ids_view(
                            SliceSpan.EMPTY
                        )
                        var r_pds = List[DeclId](capacity=len(r_pds_raw))
                        for pi_d in range(len(r_pds_raw)):
                            r_pds.append(r_pds_raw[pi_d])
                        var r_gp_sp = dm.arenas.decls.get_param_specs(rsd)
                        if r_gp_sp.is_empty() and r_has_pds:
                            var r_st = pre_align_param(
                                dm.arenas.decls.get_signature(rsd).type_id,
                                dm.arenas.types,
                            )
                            if r_st.is_valid() and Int(r_st.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(r_st).kind:
                                    case .type_signature(rps) | .generator_type(
                                        rps, _, _
                                    ):
                                        r_gp_sp = rps
                                    case _:
                                        pass
                        var r_gps_raw = dm.arenas.types.fn_param_slice_view(
                            r_gp_sp
                        )
                        var r_gps = List[UInt32](capacity=len(r_gps_raw))
                        for pi_g in range(len(r_gps_raw)):
                            r_gps.append(r_gps_raw[pi_g].name_sym)
                        for pvi in range(len(pv)):
                            var pe_i = pv[pvi]
                            if not pe_i.is_valid() or Int(pe_i.raw) >= len(
                                dm.arenas.param_exprs.nodes
                            ):
                                continue
                            var is_owned_flag_param = False
                            var rp_sym: UInt32 = 0
                            if pvi < len(r_pds) and dm.arenas.decls.is_valid_id(
                                r_pds[pvi]
                            ):
                                rp_sym = dm.arenas.decls.get_entry(
                                    r_pds[pvi]
                                ).name_sym
                            elif pvi < len(r_gps):
                                rp_sym = r_gps[pvi]
                            if rp_sym != 0:
                                var rpnm = dm.arenas.interner.resolve_ref(
                                    rp_sym
                                )
                                if rpnm == "is_owned":
                                    is_owned_flag_param = True
                            var pn_i = dm.arenas.param_exprs.nodes[
                                Int(pe_i.raw)
                            ]
                            match pn_i:
                                case .value(v_i):
                                    match v_i:
                                        case .bool_val(bv_i):
                                            if not is_owned_flag_param:
                                                explicit_param_mut = (
                                                    1 if bv_i else -1
                                                )
                                        case .origin_val(ov_i):
                                            if ov_i.is_valid() and Int(
                                                ov_i.raw
                                            ) < Int(dm.arenas.origins.count()):
                                                explicit_param_oid = ov_i
                                                var om_i = dm.arenas.origins.mutability_of(
                                                    ov_i
                                                )
                                                if (
                                                    om_i
                                                    == OriginMutability.mut()
                                                ):
                                                    explicit_param_mut = 1
                                                elif (
                                                    om_i
                                                    == OriginMutability.imm()
                                                ):
                                                    explicit_param_mut = -1
                                        case .struct_val(_, _):
                                            if case .some(
                                                sv_oid
                                            ) = extract_origin_from_pvalue(
                                                dm.arenas,
                                                dm.pg,
                                                dm.import_resolved_target,
                                                v_i,
                                            ):
                                                explicit_param_oid = sv_oid
                                                var om_s = dm.arenas.origins.mutability_of(
                                                    sv_oid
                                                )
                                                if (
                                                    om_s
                                                    == OriginMutability.mut()
                                                ):
                                                    explicit_param_mut = 1
                                                elif (
                                                    om_s
                                                    == OriginMutability.imm()
                                                ):
                                                    explicit_param_mut = -1
                                            elif case .some(
                                                sb_v
                                            ) = _pe_to_bool_opt(
                                                dm.arenas,
                                                dm.pg,
                                                dm.import_resolved_target,
                                                pe_i,
                                            ):
                                                if not is_owned_flag_param:
                                                    explicit_param_mut = (
                                                        1 if sb_v else -1
                                                    )
                                        case _:
                                            pass
                                case .param_decl_ref(pd_i, pt_i):
                                    if dm.arenas.decls.is_valid_id(pd_i):
                                        if dm.arenas.decls.get_entry(
                                            pd_i
                                        ).kind == DeclKind.alias_decl and dm.arenas.decls.has_body(
                                            pd_i
                                        ):
                                            if case .some(acv_p) = (
                                                dm.arenas.decls.get_body(
                                                    pd_i
                                                ).comptime_value
                                            ):
                                                if case .some(
                                                    ao_p
                                                ) = extract_origin_from_pvalue(
                                                    dm.arenas,
                                                    dm.pg,
                                                    dm.import_resolved_target,
                                                    acv_p,
                                                ):
                                                    explicit_param_oid = ao_p
                                                    var om_a = dm.arenas.origins.mutability_of(
                                                        ao_p
                                                    )
                                                    if (
                                                        om_a
                                                        == OriginMutability.mut()
                                                    ):
                                                        explicit_param_mut = 1
                                                    elif (
                                                        om_a
                                                        == OriginMutability.imm()
                                                    ):
                                                        explicit_param_mut = -1
                                    var chk_mc = _origin_type_mut_code(dm, pt_i)
                                    if (
                                        chk_mc == 0
                                        and dm.arenas.decls.is_valid_id(pd_i)
                                        and dm.arenas.decls.has_signature(pd_i)
                                    ):
                                        chk_mc = _origin_type_mut_code(
                                            dm,
                                            dm.arenas.decls.get_signature(
                                                pd_i
                                            ).type_id,
                                        )
                                    if chk_mc != 0:
                                        explicit_param_mut = chk_mc
                                case _:
                                    var ext_pm = _extract_ptr_span_origin_and_mut_from_pe(
                                        dm, pe_i, is_owned_flag_param
                                    )
                                    if (
                                        ext_pm[0].is_valid()
                                        and not explicit_param_oid.is_valid()
                                    ):
                                        explicit_param_oid = ext_pm[0]
                                    if ext_pm[1] != 0:
                                        explicit_param_mut = ext_pm[1]
                            if explicit_param_mut == 0:
                                var ext_pm2 = (
                                    _extract_ptr_span_origin_and_mut_from_pe(
                                        dm, pe_i, is_owned_flag_param
                                    )
                                )
                                if (
                                    ext_pm2[0].is_valid()
                                    and not explicit_param_oid.is_valid()
                                ):
                                    explicit_param_oid = ext_pm2[0]
                                if ext_pm2[1] != 0:
                                    explicit_param_mut = ext_pm2[1]
                        if (
                            rk == StdSymbolKind.mut_pointer
                            or rk == StdSymbolKind.mut_unsafe_pointer
                            or rk == StdSymbolKind.mut_span
                        ):
                            is_ptr_or_span_mut = True
                        elif explicit_param_mut > 0:
                            is_ptr_or_span_mut = True
                        elif explicit_param_mut < 0:
                            is_ptr_or_span_mut = False
                            is_ptr_or_span_imm = True
                        elif eff_mut == OriginMutability.mut():
                            is_ptr_or_span_mut = True
                        elif case .parametric(mpe) = eff_mut:
                            if mpe.is_valid() and Int(mpe.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                if case .some(bv_p) = _pe_to_bool_opt(
                                    dm.arenas,
                                    dm.pg,
                                    dm.import_resolved_target,
                                    mpe,
                                ):
                                    if bv_p:
                                        is_ptr_or_span_mut = True
                                    else:
                                        is_ptr_or_span_imm = True
                                elif (
                                    solver.eval_ctx.assumptions.has_assumptions()
                                ):
                                    var pr_m = prove_bool_expr(
                                        solver.eval_ctx,
                                        dm.arenas.types,
                                        dm.arenas.param_exprs,
                                        dm.arenas.origins,
                                        dm.arenas.traits,
                                        PValue.symbolic_param_expr(mpe),
                                    )
                                    if pr_m == TriBool.yes:
                                        is_ptr_or_span_mut = True
                                    elif pr_m == TriBool.no:
                                        is_ptr_or_span_imm = True
                                    else:
                                        var pe_m_res = _extract_ptr_span_origin_and_mut_from_pe(
                                            dm, mpe, False
                                        )
                                        if pe_m_res[1] > 0:
                                            is_ptr_or_span_mut = True
                                        elif pe_m_res[1] < 0:
                                            is_ptr_or_span_imm = True
                                        else:
                                            is_ptr_or_span_parametric = True
                                else:
                                    var pe_m_res2 = _extract_ptr_span_origin_and_mut_from_pe(
                                        dm, mpe, False
                                    )
                                    if pe_m_res2[1] > 0:
                                        is_ptr_or_span_mut = True
                                    elif pe_m_res2[1] < 0:
                                        is_ptr_or_span_imm = True
                                    else:
                                        is_ptr_or_span_parametric = True
                            else:
                                is_ptr_or_span_parametric = True
                        if (
                            not is_ptr_or_span_mut
                            and not is_ptr_or_span_parametric
                        ):
                            is_ptr_or_span_imm = True
        if is_ptr_or_span_mut:
            eff_mut = OriginMutability.mut()
            if explicit_param_oid.is_valid() and not _is_untracked_origin_sema(
                dm.arenas.origins, explicit_param_oid
            ):
                eff_oid = dm.arenas.origins.intern_mut_cast(
                    explicit_param_oid, OriginMutability.mut()
                )
            elif not _is_untracked_origin_sema(dm.arenas.origins, eff_oid):
                eff_oid = dm.arenas.origins.intern_mut_cast(
                    eff_oid, OriginMutability.mut()
                )
            else:
                eff_oid = dm.arenas.origins.intern_untracked_origin(
                    OriginMutability.mut()
                )
            eff_cat = ValueCategory.lvalue
        elif is_ptr_or_span_parametric:
            if explicit_param_oid.is_valid() and not _is_untracked_origin_sema(
                dm.arenas.origins, explicit_param_oid
            ):
                eff_oid = explicit_param_oid
            eff_cat = ValueCategory.bvalue
        elif is_ptr_or_span_imm:
            eff_mut = OriginMutability.imm()
            if explicit_param_oid.is_valid() and not _is_untracked_origin_sema(
                dm.arenas.origins, explicit_param_oid
            ):
                eff_oid = dm.arenas.origins.intern_mut_cast(
                    explicit_param_oid, OriginMutability.imm()
                )
            elif not _is_untracked_origin_sema(dm.arenas.origins, eff_oid):
                eff_oid = dm.arenas.origins.intern_mut_cast(
                    eff_oid, OriginMutability.imm()
                )
            else:
                eff_oid = dm.arenas.origins.intern_untracked_origin(
                    OriginMutability.imm()
                )
            eff_cat = ValueCategory.bvalue
        elif eff_mut == OriginMutability.mut():
            eff_cat = ValueCategory.lvalue
        if case .some(rcv) = eff_rcv:
            if is_ptr_or_span_mut or eff_mut == OriginMutability.mut():
                eff_cat = ValueCategory.lvalue
            elif (
                rcv.category == ValueCategory.rvalue
                or rcv.category == ValueCategory.pvalue
            ):
                eff_cat = ValueCategory.bvalue if (
                    rcv.category == ValueCategory.pvalue
                ) else ValueCategory.rvalue
                if not is_ptr_or_span_mut:
                    if not _is_untracked_origin_sema(
                        dm.arenas.origins, eff_oid
                    ):
                        eff_oid = dm.arenas.origins.intern_mut_cast(
                            eff_oid, OriginMutability.imm()
                        )
                    else:
                        eff_oid = dm.arenas.origins.intern_untracked_origin(
                            OriginMutability.imm()
                        )
            elif (
                not is_ptr_or_span_imm
                and not is_ptr_or_span_parametric
                and rcv.category == ValueCategory.lvalue
                and _cvalue_mutability(dm, rcv) != OriginMutability.imm()
                and eff_mut != OriginMutability.imm()
            ):
                eff_cat = ValueCategory.lvalue
            elif (
                rcv.origin.is_valid()
                and Int(rcv.origin.raw) < Int(dm.arenas.origins.count())
                and dm.arenas.origins.mutability_of(rcv.origin)
                == OriginMutability.imm()
                and (
                    not eff_oid.is_valid()
                    or dm.arenas.origins.mutability_of(eff_oid)
                    == OriginMutability.imm()
                )
            ):
                eff_cat = ValueCategory.bvalue
        return CValue(
            eff_inner, eff_oid, eff_cat, eff_cv.is_comptime, eff_cv.pval
        )
    var res_tid = resolve_type_projection_sema(
        eff_cv.type_id, solver, dm, diag, FileSpan.INVALID
    )
    if case .some(rcv_nr) = receiver_cv:
        if callee_decl.is_valid() and dm.arenas.decls.has_signature(
            callee_decl
        ):
            var nr_decl_map = Dict[DeclId, OriginId]()
            var nr_imp_map = Dict[UInt16, OriginId]()
            var nr_mut_decl_map = Dict[DeclId, OriginMutability]()
            var eff_nr_ro = _effective_ref_arg_origin_sema(dm, rcv_nr)
            if eff_nr_ro.is_valid():
                if case .some(self_ad_nr) = dm.fn_arg_decls.find(
                    (callee_decl, StringInterner.SYM_SELF)
                ):
                    nr_decl_map[self_ad_nr] = eff_nr_ro
            var nr_ft = pre_align_param(
                dm.arenas.decls.get_signature(callee_decl).type_id,
                dm.arenas.types,
            )
            var nr_pds_raw = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_signature(callee_decl).param_decls
            )
            var nr_pds = List[DeclId](capacity=len(nr_pds_raw))
            for nr_pdi in range(len(nr_pds_raw)):
                nr_pds.append(nr_pds_raw[nr_pdi])
            if nr_ft.is_valid() and Int(nr_ft.raw) < Int(
                dm.arenas.types.count()
            ):
                if case .generator_type(_, nr_gb, _) = (
                    dm.arenas.types.get(nr_ft).kind
                ):
                    nr_ft = pre_align_param(nr_gb, dm.arenas.types)
                if nr_ft.is_valid() and Int(nr_ft.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, nr_asp, _, _) = (
                        dm.arenas.types.get(nr_ft).kind
                    ):
                        var nr_specs = dm.arenas.types.fn_param_slice_view(
                            nr_asp
                        )
                        if len(nr_specs) > 0:
                            _collect_formal_ref_origin_bindings(
                                dm,
                                nr_specs[0].type_id,
                                rcv_nr,
                                ImmSpan(nr_pds),
                                nr_decl_map,
                                nr_imp_map,
                                nr_mut_decl_map,
                            )
            if (
                len(nr_decl_map) > 0
                or len(nr_imp_map) > 0
                or len(nr_mut_decl_map) > 0
            ):
                var nr_empty_tags = Dict[UInt32, UInt32]()
                res_tid = _subst_origin_maps_in_type_sema(
                    dm,
                    res_tid,
                    ImmSpan(nr_pds),
                    nr_decl_map,
                    nr_imp_map,
                    nr_mut_decl_map,
                    nr_empty_tags,
                )
    var nonref_ast_mut = _ast_ref_return_mutability(callee_decl, dm)
    if dm.arenas.decls.is_valid_id(callee_decl):
        if case .some(mr_ref) = dm.decl_ast_ref.find(callee_decl):
            var mr_fid = mr_ref[0]
            var mr_sid = mr_ref[1]
            if dm.files.has_file(mr_fid):
                var mr_ai = dm.files.entries[Int(mr_fid.raw)].ast_idx
                var mr_sk = dm.files.asts[Int(mr_ai)].get_stmt(mr_sid).kind
                if case .def_decl(mr_dd_idx) = mr_sk:
                    var mr_dd = dm.files.asts[Int(mr_ai)].get_def_decl(
                        mr_dd_idx
                    )
                    if mr_dd.sig.return_type.is_valid():
                        var mr_rtu = dm.files.asts[Int(mr_ai)].unwrap_parens(
                            mr_dd.sig.return_type
                        )
                        if mr_rtu.is_valid():
                            var mr_rtk = (
                                dm.files.asts[Int(mr_ai)].get_expr(mr_rtu).kind
                            )
                            var mr_base_e = ExprId.INVALID
                            if case .subscript(mr_b, _) = mr_rtk:
                                mr_base_e = mr_b
                            elif case .decl_ref(_, _) = mr_rtk:
                                mr_base_e = mr_rtu
                            if mr_base_e.is_valid():
                                var mr_bu = dm.files.asts[
                                    Int(mr_ai)
                                ].unwrap_parens(mr_base_e)
                                if mr_bu.is_valid():
                                    var mr_bk = (
                                        dm.files.asts[Int(mr_ai)]
                                        .get_expr(mr_bu)
                                        .kind
                                    )
                                    if case .decl_ref(mr_sym, _) = mr_bk:
                                        var mr_k = StdSymbols.classify_sym(
                                            mr_sym, dm.arenas.interner
                                        )[0]
                                        if (
                                            mr_k == StdSymbolKind.mut_span
                                            or mr_k == StdSymbolKind.mut_pointer
                                        ):
                                            if case .some(
                                                rt_st
                                            ) = _extract_struct_type_and_params(
                                                dm.arenas.types, res_tid
                                            ):
                                                var rpv = dm.arenas.types.param_slice_view(
                                                    rt_st[1]
                                                )
                                                var new_rpv = List[ParamExprId](
                                                    capacity=len(rpv)
                                                )
                                                var mut_patched = False
                                                var mut_oid_s = dm.arenas.origins.intern_untracked_origin(
                                                    OriginMutability.mut()
                                                )
                                                for rpi in range(len(rpv)):
                                                    var rpe = rpv[rpi]
                                                    if rpe.is_valid() and Int(
                                                        rpe.raw
                                                    ) < len(
                                                        dm.arenas.param_exprs.nodes
                                                    ):
                                                        var rpn = dm.arenas.param_exprs.nodes[
                                                            Int(rpe.raw)
                                                        ]
                                                        if case .value(
                                                            .bool_val(False)
                                                        ) = rpn:
                                                            rpe = dm.arenas.param_exprs.intern(
                                                                ParamExprNode.value(
                                                                    PValue.bool_val(
                                                                        True
                                                                    )
                                                                )
                                                            )
                                                            mut_patched = True
                                                        elif case .value(
                                                            .origin_val(_)
                                                        ) = rpn:
                                                            rpe = dm.arenas.param_exprs.intern(
                                                                ParamExprNode.value(
                                                                    PValue.origin_val(
                                                                        mut_oid_s
                                                                    )
                                                                )
                                                            )
                                                            mut_patched = True
                                                    new_rpv.append(rpe)
                                                if not mut_patched:
                                                    new_rpv.append(
                                                        dm.arenas.param_exprs.intern(
                                                            ParamExprNode.value(
                                                                PValue.origin_val(
                                                                    mut_oid_s
                                                                )
                                                            )
                                                        )
                                                    )
                                                var nsp = dm.arenas.types.intern_param_slice(
                                                    ImmSpan(new_rpv)
                                                )
                                                res_tid = (
                                                    dm.arenas.types.intern(
                                                        TypeKind.struct_type(
                                                            rt_st[0], nsp
                                                        )
                                                    )
                                                )
    if nonref_ast_mut > 0:
        var mut_oid = eff_cv.origin
        if (
            not mut_oid.is_valid()
            or Int(mut_oid.raw) >= Int(dm.arenas.origins.count())
            or dm.arenas.origins.mutability_of(mut_oid)
            != OriginMutability.mut()
        ):
            mut_oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.mut()
            )
        return CValue(
            res_tid,
            mut_oid,
            ValueCategory.lvalue,
            eff_cv.is_comptime,
            eff_cv.pval,
        )
    elif nonref_ast_mut < 0:
        var imm_oid = eff_cv.origin
        if not imm_oid.is_valid():
            imm_oid = dm.arenas.origins.intern_untracked_origin(
                OriginMutability.imm()
            )
        return CValue(
            res_tid,
            imm_oid,
            ValueCategory.bvalue,
            eff_cv.is_comptime,
            eff_cv.pval,
        )
    if res_tid != eff_cv.type_id:
        return CValue(
            res_tid,
            eff_cv.origin,
            eff_cv.category,
            eff_cv.is_comptime,
            eff_cv.pval,
        )
    return eff_cv^


def _compute_field_origin(
    mut dm: DeclMaterializer,
    base_cv: CValue,
    msym: UInt32,
    field_decl: DeclId,
) -> OriginId:
    if base_cv.origin.is_valid() and Int(base_cv.origin.raw) < Int(
        dm.arenas.origins.count()
    ):
        if case .origin_subtree(_, _) = dm.arenas.origins.get(base_cv.origin):
            return base_cv.origin
        try:
            return dm.arenas.origins.intern_field(
                base_cv.origin, msym, field_decl
            )
        except:
            return base_cv.origin
    return OriginId.INVALID


def _is_pure_int_literal_ast_expr(
    ast_idx: UInt32,
    expr: ExprId,
    scope: ScopeId,
    cursor: InferCursor,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> Bool:
    """True when `expr` is built purely from `IntLiteral` constants and
    integer arithmetic ops (so untyped `comptime X = ...` keeps `IntLiteral`
    polymorphism, e.g. `comptime _NSEC_PER_SEC = 1000 * 1000 * 1000`)."""
    if depth > 16 or not expr.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr)
    if not eu.is_valid():
        return False
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .int_lit(_, _, _):
            return True
        case .unary_op(uop, inner):
            if (
                uop == AstUnaryOp.neg
                or uop == AstUnaryOp.pos
                or uop == AstUnaryOp.invert
            ):
                return _is_pure_int_literal_ast_expr(
                    ast_idx, inner, scope, cursor, dm, depth + 1
                )
            return False
        case .binary_op(bop, lhs, rhs):
            if (
                bop == AstBinaryOp.add
                or bop == AstBinaryOp.sub
                or bop == AstBinaryOp.mul
                or bop == AstBinaryOp.floor_div
                or bop == AstBinaryOp.mod
                or bop == AstBinaryOp.pow
                or bop == AstBinaryOp.bit_or
                or bop == AstBinaryOp.bit_xor
                or bop == AstBinaryOp.bit_and
                or bop == AstBinaryOp.lshift
                or bop == AstBinaryOp.rshift
            ):
                return _is_pure_int_literal_ast_expr(
                    ast_idx, lhs, scope, cursor, dm, depth + 1
                ) and _is_pure_int_literal_ast_expr(
                    ast_idx, rhs, scope, cursor, dm, depth + 1
                )
            return False
        case .decl_ref(sym, _):
            if case .some(lcv) = cursor.local_sym_cvalues.find(sym):
                return is_nonmaterializable_literal_type(dm, lcv.type_id)
            if scope.is_valid():
                var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
                if len(hits) > 0:
                    var d = unwrap_import_decl_fast(dm, hits[0])
                    if (
                        dm.arenas.decls.is_valid_id(d)
                        and dm.arenas.decls.get_entry(d).kind
                        == DeclKind.alias_decl
                    ):
                        if dm.arenas.decls.has_signature(d):
                            var st = dm.arenas.decls.get_signature(d).type_id
                            if st.is_valid():
                                if is_nonmaterializable_literal_type(dm, st):
                                    return True
                                var st_c = pre_align_param(st, dm.arenas.types)
                                var is_tt_st = False
                                if st_c.is_valid() and Int(st_c.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .type_type() = dm.arenas.types.get(
                                        st_c
                                    ).kind:
                                        is_tt_st = True
                                if not is_tt_st:
                                    return False
                        if dm.arenas.decls.has_body(d):
                            var b = dm.arenas.decls.get_body(d).copy()
                            if b.init_expr.is_valid():
                                if case .some(aref) = dm.decl_ast_ref.find(d):
                                    if dm.files.has_file(aref[0]):
                                        var ai_d = dm.files.entries[
                                            Int(aref[0].raw)
                                        ].ast_idx
                                        if ai_d != 0xFFFF_FFFF:
                                            return (
                                                _is_pure_int_literal_ast_expr(
                                                    ai_d,
                                                    b.init_expr,
                                                    dm.arenas.decls.get_entry(
                                                        d
                                                    ).scope,
                                                    cursor,
                                                    dm,
                                                    depth + 1,
                                                )
                                            )
            return False
        case _:
            return False


def _is_pure_float_literal_ast_expr(
    ast_idx: UInt32,
    expr: ExprId,
    scope: ScopeId,
    cursor: InferCursor,
    dm: DeclMaterializer,
    depth: Int = 0,
) -> Bool:
    """True when `expr` is built purely from `FloatLiteral` (and `IntLiteral`)
    constants and arithmetic ops with at least one float literal (so untyped
    `comptime _sqrt2 = 1.4142135623730951` keeps `FloatLiteral` polymorphism).
    """
    if depth > 16 or not expr.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr)
    if not eu.is_valid():
        return False
    var ek = dm.files.asts[Int(ast_idx)].get_expr(eu).kind
    match ek:
        case .float_lit(_):
            return True
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.neg or uop == AstUnaryOp.pos:
                return _is_pure_float_literal_ast_expr(
                    ast_idx, inner, scope, cursor, dm, depth + 1
                )
            return False
        case .binary_op(bop, lhs, rhs):
            if (
                bop == AstBinaryOp.add
                or bop == AstBinaryOp.sub
                or bop == AstBinaryOp.mul
                or bop == AstBinaryOp.true_div
                or bop == AstBinaryOp.floor_div
                or bop == AstBinaryOp.mod
                or bop == AstBinaryOp.pow
            ):
                var lf = _is_pure_float_literal_ast_expr(
                    ast_idx, lhs, scope, cursor, dm, depth + 1
                )
                var rf = _is_pure_float_literal_ast_expr(
                    ast_idx, rhs, scope, cursor, dm, depth + 1
                )
                if lf and rf:
                    return True
                if lf:
                    return _is_pure_int_literal_ast_expr(
                        ast_idx, rhs, scope, cursor, dm, depth + 1
                    )
                if rf:
                    return _is_pure_int_literal_ast_expr(
                        ast_idx, lhs, scope, cursor, dm, depth + 1
                    )
            return False
        case .decl_ref(sym, _):
            if case .some(lcv) = cursor.local_sym_cvalues.find(sym):
                var lt_c = pre_align_param(lcv.type_id, dm.arenas.types)
                if lt_c.is_valid() and Int(lt_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .pop_float_literal_type() = dm.arenas.types.get(
                        lt_c
                    ).kind:
                        return True
                return False
            if scope.is_valid():
                var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
                if len(hits) > 0:
                    var d = unwrap_import_decl_fast(dm, hits[0])
                    if (
                        dm.arenas.decls.is_valid_id(d)
                        and dm.arenas.decls.get_entry(d).kind
                        == DeclKind.alias_decl
                    ):
                        if dm.arenas.decls.has_signature(d):
                            var st = dm.arenas.decls.get_signature(d).type_id
                            if st.is_valid():
                                var st_c = pre_align_param(st, dm.arenas.types)
                                if st_c.is_valid() and Int(st_c.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(st_c).kind:
                                        case .pop_float_literal_type():
                                            return True
                                        case .type_type():
                                            pass
                                        case _:
                                            return False
                        if dm.arenas.decls.has_body(d):
                            var b = dm.arenas.decls.get_body(d).copy()
                            if b.init_expr.is_valid():
                                if case .some(aref) = dm.decl_ast_ref.find(d):
                                    if dm.files.has_file(aref[0]):
                                        var ai_d = dm.files.entries[
                                            Int(aref[0].raw)
                                        ].ast_idx
                                        if ai_d != 0xFFFF_FFFF:
                                            return (
                                                _is_pure_float_literal_ast_expr(
                                                    ai_d,
                                                    b.init_expr,
                                                    dm.arenas.decls.get_entry(
                                                        d
                                                    ).scope,
                                                    cursor,
                                                    dm,
                                                    depth + 1,
                                                )
                                            )
            return False
        case _:
            return False


def _ast_expr_contains_type_of(
    ast: FileAstArena,
    dm: DeclMaterializer,
    expr: ExprId,
    depth: Int = 0,
    scope: ScopeId = ScopeId.INVALID,
) -> Bool:
    """True when `expr` contains `type_of(...)` / unshadowed `__type_of(...)` anywhere inside.
    """
    if depth > 16 or not expr.is_valid():
        return False
    var eu = ast.unwrap_parens(expr)
    if not eu.is_valid():
        return False
    match ast.get_expr(eu).kind:
        case .magic_call(mk, _):
            return mk == AstMagicKind.magic_type_of
        case .call(cal, args_sp):
            var cu = ast.unwrap_parens(cal)
            if cu.is_valid():
                if case .decl_ref(csym, _) = ast.get_expr(cu).kind:
                    if is_builtin_type_of_callee(
                        dm.arenas,
                        dm.pg,
                        dm.import_resolved_target,
                        scope,
                        csym,
                    ):
                        return True
            if _ast_expr_contains_type_of(ast, dm, cal, depth + 1, scope):
                return True
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                if _ast_expr_contains_type_of(
                    ast, dm, av[i].value, depth + 1, scope
                ):
                    return True
            return False
        case .subscript(base, args_sp):
            if _ast_expr_contains_type_of(ast, dm, base, depth + 1, scope):
                return True
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                if _ast_expr_contains_type_of(
                    ast, dm, av[i].value, depth + 1, scope
                ):
                    return True
            return False
        case .attr_ref(base, _, _):
            return _ast_expr_contains_type_of(ast, dm, base, depth + 1, scope)
        case .tuple_lit(esp):
            var ev = ast.view_expr_ids(esp)
            for i in range(len(ev)):
                if _ast_expr_contains_type_of(ast, dm, ev[i], depth + 1, scope):
                    return True
            return False
        case .unary_op(_, inner):
            return _ast_expr_contains_type_of(ast, dm, inner, depth + 1, scope)
        case .binary_op(_, lhs, rhs):
            return _ast_expr_contains_type_of(
                ast, dm, lhs, depth + 1, scope
            ) or _ast_expr_contains_type_of(ast, dm, rhs, depth + 1, scope)
        case _:
            return False


def _ast_expr_references_rt_arg_attr(
    ast: FileAstArena,
    expr: ExprId,
    rt_syms: Set[UInt32],
    depth: Int = 0,
) -> Bool:
    """True when `expr` contains `<rt_arg>.<attr>` (e.g. `decimal.dtype` in a
    return type annotation `SIMD[.uint8, size_of[decimal.dtype]() * 2]`)."""
    if depth > 24 or not expr.is_valid() or len(rt_syms) == 0:
        return False
    var eu = ast.unwrap_parens(expr)
    if not eu.is_valid():
        return False
    match ast.get_expr(eu).kind:
        case .attr_ref(base, _, _):
            var bu = ast.unwrap_parens(base)
            if bu.is_valid():
                if case .decl_ref(bsym, _) = ast.get_expr(bu).kind:
                    if bsym in rt_syms:
                        return True
            return _ast_expr_references_rt_arg_attr(
                ast, base, rt_syms, depth + 1
            )
        case .call(cal, args_sp):
            if _ast_expr_references_rt_arg_attr(ast, cal, rt_syms, depth + 1):
                return True
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                if _ast_expr_references_rt_arg_attr(
                    ast, av[i].value, rt_syms, depth + 1
                ):
                    return True
            return False
        case .subscript(base, args_sp):
            if _ast_expr_references_rt_arg_attr(ast, base, rt_syms, depth + 1):
                return True
            var av = ast.view_call_args(args_sp)
            for i in range(len(av)):
                if _ast_expr_references_rt_arg_attr(
                    ast, av[i].value, rt_syms, depth + 1
                ):
                    return True
            return False
        case .tuple_lit(esp):
            var ev = ast.view_expr_ids(esp)
            for i in range(len(ev)):
                if _ast_expr_references_rt_arg_attr(
                    ast, ev[i], rt_syms, depth + 1
                ):
                    return True
            return False
        case .unary_op(_, inner):
            return _ast_expr_references_rt_arg_attr(
                ast, inner, rt_syms, depth + 1
            )
        case .binary_op(_, lhs, rhs):
            return _ast_expr_references_rt_arg_attr(
                ast, lhs, rt_syms, depth + 1
            ) or _ast_expr_references_rt_arg_attr(ast, rhs, rt_syms, depth + 1)
        case _:
            return False


def _contains_inferred_attr_ref(ast: FileAstArena, expr: ExprId) -> Bool:
    """Checks ONLY the root type expression for an unresolved `.member`
    (e.g. `var x: .Foo` or `var x: .Foo[Int]`). Does NOT recurse into `[...]`
    or `(...)` argument lists so `SIMD[.uint8, 2]` and
    `Pointer[T, MutUntrackedOrigin, address_space=.GLOBAL]` are permitted."""
    var cur = ast.unwrap_parens(expr)
    if not cur.is_valid():
        return False
    match ast.get_expr(cur).kind:
        case .inferred_attr_ref(_, _):
            return True
        case .attr_ref(base, _, _):
            return _contains_inferred_attr_ref(ast, base)
        case .call(callee, _):
            return _contains_inferred_attr_ref(ast, callee)
        case .subscript(base, _):
            return _contains_inferred_attr_ref(ast, base)
        case _:
            pass
    return False


def _expr_contains_uvalue_candidate(ast: FileAstArena, expr: ExprId) -> Bool:
    """True when `expr` is `.member`, `[...]`, `{...}`, or an `if_else`/tuple containing one.
    """
    var cur = ast.unwrap_parens(expr)
    if not cur.is_valid():
        return False
    match ast.get_expr(cur).kind:
        case (
            .inferred_attr_ref(_, _)
            | .list_lit(_)
            | .dict_lit(_)
            | .set_init_lit(_)
            | .slice_lit(_, _, _)
        ):
            return True
        case .attr_ref(base, _, _):
            return _expr_contains_uvalue_candidate(ast, base)
        case .subscript(base, _):
            return _expr_contains_uvalue_candidate(ast, base)
        case .call(callee, _):
            return _expr_contains_uvalue_candidate(ast, callee)
        case .if_else(t_e, _, e_e):
            return _expr_contains_uvalue_candidate(
                ast, t_e
            ) or _expr_contains_uvalue_candidate(ast, e_e)
        case _:
            pass
    return False


def _find_innermost_inferred_attr_ref(
    ast: FileAstArena, expr: ExprId
) -> Optional[Tuple[ExprId, UInt32]]:
    """Walks the closed 5-rule grammar (`05` §3.1) to locate the innermost `.IDENT` node.
    """
    var cur = expr
    var steps = 0
    while cur.is_valid() and steps < 64:
        var k = ast.get_expr(cur).kind
        match k:
            case .inferred_attr_ref(msym, _):
                return (cur, msym)
            case .paren(inner):
                cur = inner
            case .attr_ref(base, _, _):
                cur = base
            case .call(callee, _):
                cur = callee
            case .subscript(base, _):
                cur = base
            case _:
                return None
        steps += 1
    return None


def _is_meta_type_val(dm: DeclMaterializer, tid: TypeId) -> Optional[TypeId]:
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .meta_type(inner) = dm.arenas.types.get(ct).kind:
        return inner
    return None


def _lookup_member_on_struct_or_trait(
    type_tid: TypeId,
    msym: UInt32,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    use_site: FileSpan,
    lookup_scope: ScopeId = ScopeId.INVALID,
) -> List[DeclId]:
    """Finds member decls (`field_decl`, `fn_decl`, `alias_decl`, `enum_case_decl`, `param_decl`)
    for `type_tid` including lexical `__extension`s (`MOCO-522`) and trait members.
    """
    var out = List[DeclId]()
    var norm_tid = resolve_type_projection_sema(
        type_tid, solver, dm, diag, use_site
    )
    var ct = pre_align_param(norm_tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return out^
    var ckind = dm.arenas.types.get(ct).kind
    match ckind:
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl_for_param_inf(
                dm, diag, solver, sd_raw, use_site
            )
            if not dm.arenas.decls.is_valid_id(sd):
                return out^
            if not dm.arenas.decls.has_body(
                sd
            ) and not dm.active_decls.contains(sd):
                try:
                    _ = dm.materialize_decl_body(diag, sd, use_site)
                except:
                    pass
            if dm.arenas.decls.has_signature(sd):
                var ssig = dm.arenas.decls.get_signature(sd).copy()
                if ssig.members_scope.is_valid():
                    var hits = dm.arenas.scopes.lookup_local(
                        ssig.members_scope, msym
                    )
                    for i in range(len(hits)):
                        out.append(hits[i])
                var pdecls = dm.arenas.decls.decl_ids_view(ssig.param_decls)
                for i in range(len(pdecls)):
                    if (
                        dm.arenas.decls.is_valid_id(pdecls[i])
                        and dm.arenas.decls.get_entry(pdecls[i]).name_sym
                        == msym
                    ):
                        out.append(pdecls[i])
            if len(out) == 0:
                var sd_entry = dm.arenas.decls.get_entry(sd).copy()
                var ext_seen = Set[DeclId]()
                var exts = List[DeclId]()
                if lookup_scope.is_valid():
                    var lex_exts = collect_lexical_extensions(
                        dm,
                        diag,
                        lookup_scope,
                        sd,
                        sd_entry.name_sym,
                    )
                    for ei in range(len(lex_exts)):
                        if lex_exts[ei] not in ext_seen:
                            ext_seen.add(lex_exts[ei])
                            exts.append(lex_exts[ei])
                var def_exts = collect_lexical_extensions(
                    dm,
                    diag,
                    sd_entry.scope,
                    sd,
                    sd_entry.name_sym,
                )
                for ei in range(len(def_exts)):
                    if def_exts[ei] not in ext_seen:
                        ext_seen.add(def_exts[ei])
                        exts.append(def_exts[ei])
                for ei in range(len(exts)):
                    var ed = exts[ei]
                    if not dm.arenas.decls.has_signature(
                        ed
                    ) and not dm.active_decls.contains(ed):
                        try:
                            _ = solver.materialize_decl_sig(
                                dm, diag, ed, use_site
                            )
                        except:
                            pass
                    if not dm.arenas.decls.has_body(
                        ed
                    ) and not dm.active_decls.contains(ed):
                        try:
                            _ = dm.materialize_decl_body(diag, ed, use_site)
                        except:
                            pass
                    if dm.arenas.decls.has_signature(ed):
                        var esig = dm.arenas.decls.get_signature(ed).copy()
                        if esig.members_scope.is_valid():
                            var ehits = dm.arenas.scopes.lookup_local(
                                esig.members_scope, msym
                            )
                            for hi in range(len(ehits)):
                                out.append(ehits[hi])
            var can_check_trait_defaults = len(out) == 0
            if not can_check_trait_defaults:
                var mname_tr = dm.arenas.interner.resolve_ref(msym)
                if (
                    mname_tr != "__init__"
                    and mname_tr != "__copyinit__"
                    and mname_tr != "__moveinit__"
                    and mname_tr != "__del__"
                    and mname_tr != "__deinit__"
                ):
                    can_check_trait_defaults = True
                    for oi in range(len(out)):
                        if (
                            not dm.arenas.decls.is_valid_id(out[oi])
                            or dm.arenas.decls.get_entry(out[oi]).kind
                            != DeclKind.fn_decl
                        ):
                            can_check_trait_defaults = False
                            break
            if can_check_trait_defaults:
                # Default trait method lookup (`_JsonBufWriter.write(...)` -> `Writer.write`,
                # `Weird.__ne__(b)` -> `Equatable.__ne__` alongside unrelated `Weird.__ne__(Int)`)
                var cids = dm.arenas.conformances.conformances_for_target(sd)
                var t_queue = List[TraitRefId]()
                var t_seen = Set[TraitRefId]()
                for ci in range(len(cids)):
                    var crec = dm.arenas.conformances.get(cids[ci]).copy()
                    if crec.is_erroneous or crec.spec.is_negated:
                        continue
                    var tr = crec.spec.trait_ref
                    if tr.is_valid() and tr not in t_seen:
                        t_seen.add(tr)
                        t_queue.append(tr)
                        if Int(tr.raw) < Int(dm.arenas.traits.count()):
                            var ancs = (
                                dm.arenas.traits.snapshot_canonical_ancestors(
                                    tr
                                )
                            )
                            for ai in range(len(ancs)):
                                if (
                                    ancs[ai].is_valid()
                                    and ancs[ai] not in t_seen
                                ):
                                    t_seen.add(ancs[ai])
                                    t_queue.append(ancs[ai])
                if dm.arenas.decls.has_signature(sd):
                    var s_cspecs = dm.arenas.decls.conformance_specs_view(
                        dm.arenas.decls.get_signature(sd).conformances
                    )
                    for ci in range(len(s_cspecs)):
                        if s_cspecs[ci].is_negated:
                            continue
                        var tr = s_cspecs[ci].trait_ref
                        if tr.is_valid() and tr not in t_seen:
                            t_seen.add(tr)
                            t_queue.append(tr)
                            if Int(tr.raw) < Int(dm.arenas.traits.count()):
                                var ancs = dm.arenas.traits.snapshot_canonical_ancestors(
                                    tr
                                )
                                for ai in range(len(ancs)):
                                    if (
                                        ancs[ai].is_valid()
                                        and ancs[ai] not in t_seen
                                    ):
                                        t_seen.add(ancs[ai])
                                        t_queue.append(ancs[ai])
                if len(t_queue) > 0:
                    var raw_trait_hits = List[Tuple[TraitRefId, DeclId]]()
                    for ti in range(len(t_queue)):
                        var tr = t_queue[ti]
                        if Int(tr.raw) >= Int(dm.arenas.traits.count()):
                            continue
                        var td = dm.arenas.traits.get(tr).decl
                        if not dm.arenas.decls.is_valid_id(td):
                            continue
                        if not dm.arenas.decls.has_signature(
                            td
                        ) and not dm.active_decls.contains(td):
                            try:
                                _ = solver.materialize_decl_sig(
                                    dm, diag, td, use_site
                                )
                            except:
                                pass
                        if not dm.arenas.decls.has_body(
                            td
                        ) and not dm.active_decls.contains(td):
                            try:
                                _ = dm.materialize_decl_body(diag, td, use_site)
                            except:
                                pass
                        if dm.arenas.decls.has_signature(td):
                            var mscope = dm.arenas.decls.get_signature(
                                td
                            ).members_scope
                            if mscope.is_valid():
                                var thits = dm.arenas.scopes.lookup_local(
                                    mscope, msym
                                )
                                for hi in range(len(thits)):
                                    raw_trait_hits.append((tr, thits[hi]))
                    if len(raw_trait_hits) > 0:
                        var filt_hits = filter_struct_trait_method_candidates(
                            dm, diag, solver, ct, raw_trait_hits, use_site, out
                        )
                        for hi in range(len(filt_hits)):
                            if filt_hits[hi] not in out:
                                out.append(filt_hits[hi])
        case .tuple_type(_):
            var tup_st = convert_tuple_type_to_tuple_struct(
                ct, solver, dm, diag, use_site
            )
            if tup_st.is_valid() and tup_st != ct:
                return _lookup_member_on_struct_or_trait(
                    tup_st, msym, solver, dm, diag, use_site, lookup_scope
                )
        case .some_trait(inner):
            var st_hits = _lookup_member_on_struct_or_trait(
                inner, msym, solver, dm, diag, use_site, lookup_scope
            )
            for hi in range(len(st_hits)):
                if st_hits[hi] not in out:
                    out.append(st_hits[hi])
            if len(out) == 0:
                if case .some(t_res) = resolve_some_trait_member(
                    dm, diag, solver.eval_ctx, solver.m4, inner, msym, use_site
                ):
                    if t_res.found and t_res.member_decl.is_valid():
                        out.append(t_res.member_decl)
            if solver.eval_ctx.assumptions.has_assumptions():
                var st_eff_set = (
                    solver.eval_ctx.assumptions.effective_trait_bounds(
                        dm.arenas.param_exprs.make_type(norm_tid),
                        dm.arenas.traits,
                    )
                )
                if len(st_eff_set) > 0:
                    var st_eff_trs = List[TraitRefId]()
                    for tr_item in st_eff_set:
                        st_eff_trs.append(tr_item)
                    var st_assump_hits = (
                        collect_and_filter_trait_member_candidates(
                            dm,
                            diag,
                            solver,
                            norm_tid,
                            st_eff_trs,
                            msym,
                            use_site,
                        )
                    )
                    for hi in range(len(st_assump_hits)):
                        if st_assump_hits[hi] not in out:
                            out.append(st_assump_hits[hi])
                    if len(out) == 0:
                        for ati in range(len(st_eff_trs)):
                            var atr_tid = dm.arenas.types.intern(
                                TypeKind.trait_type(st_eff_trs[ati])
                            )
                            if case .some(t_res2) = lookup_trait_member(
                                dm,
                                diag,
                                solver.eval_ctx,
                                solver.m4,
                                atr_tid,
                                msym,
                                use_site,
                            ):
                                if (
                                    t_res2.found
                                    and t_res2.member_decl.is_valid()
                                    and t_res2.member_decl not in out
                                ):
                                    out.append(t_res2.member_decl)
        case .generator_type(_, body_tid, _):
            # `Some[Writer]` (`__SomeImpl[Writer, ...]`) lowers to `generator_type(gp=1, body=trait(Writer))`
            var bc = pre_align_param(body_tid, dm.arenas.types)
            if bc.is_valid() and Int(bc.raw) < Int(dm.arenas.types.count()):
                var bk = dm.arenas.types.get(bc).kind
                match bk:
                    case .trait_type(_) | .trait_intersection(_):
                        if case .some(t_res) = lookup_trait_member(
                            dm,
                            diag,
                            solver.eval_ctx,
                            solver.m4,
                            bc,
                            msym,
                            use_site,
                        ):
                            if t_res.found and t_res.member_decl.is_valid():
                                out.append(t_res.member_decl)
                    case .some_trait(inner):
                        if case .some(t_res) = resolve_some_trait_member(
                            dm,
                            diag,
                            solver.eval_ctx,
                            solver.m4,
                            inner,
                            msym,
                            use_site,
                        ):
                            if t_res.found and t_res.member_decl.is_valid():
                                out.append(t_res.member_decl)
                    case _:
                        pass
            if solver.eval_ctx.assumptions.has_assumptions():
                var gt_eff_set = (
                    solver.eval_ctx.assumptions.effective_trait_bounds(
                        dm.arenas.param_exprs.make_type(norm_tid),
                        dm.arenas.traits,
                    )
                )
                if len(gt_eff_set) > 0:
                    var gt_eff_trs = List[TraitRefId]()
                    for tr_item in gt_eff_set:
                        gt_eff_trs.append(tr_item)
                    var gt_assump_hits = (
                        collect_and_filter_trait_member_candidates(
                            dm,
                            diag,
                            solver,
                            norm_tid,
                            gt_eff_trs,
                            msym,
                            use_site,
                        )
                    )
                    for hi in range(len(gt_assump_hits)):
                        if gt_assump_hits[hi] not in out:
                            out.append(gt_assump_hits[hi])
                    if len(out) == 0:
                        for ati in range(len(gt_eff_trs)):
                            var atr_tid = dm.arenas.types.intern(
                                TypeKind.trait_type(gt_eff_trs[ati])
                            )
                            if case .some(t_res2) = lookup_trait_member(
                                dm,
                                diag,
                                solver.eval_ctx,
                                solver.m4,
                                atr_tid,
                                msym,
                                use_site,
                            ):
                                if (
                                    t_res2.found
                                    and t_res2.member_decl.is_valid()
                                    and t_res2.member_decl not in out
                                ):
                                    out.append(t_res2.member_decl)
        case .trait_type(tr_id):
            var tr_t = dm.arenas.types.intern(TypeKind.trait_type(tr_id))
            var root_tr: List[TraitRefId] = [tr_id]
            var filt_tr_hits = collect_and_filter_trait_member_candidates(
                dm, diag, solver, tr_t, root_tr, msym, use_site
            )
            for hi in range(len(filt_tr_hits)):
                if filt_tr_hits[hi] not in out:
                    out.append(filt_tr_hits[hi])
            if len(out) == 0:
                if case .some(t_res) = lookup_trait_member(
                    dm, diag, solver.eval_ctx, solver.m4, tr_t, msym, use_site
                ):
                    if t_res.found and t_res.member_decl.is_valid():
                        out.append(t_res.member_decl)
        case .trait_intersection(tr_span):
            var trs = dm.arenas.types.trait_ref_slice_view(tr_span)
            var tr_list = List[TraitRefId](capacity=len(trs))
            for i in range(len(trs)):
                tr_list.append(trs[i])
            var filt_inter_hits = collect_and_filter_trait_member_candidates(
                dm, diag, solver, norm_tid, tr_list, msym, use_site
            )
            for hi in range(len(filt_inter_hits)):
                if filt_inter_hits[hi] not in out:
                    out.append(filt_inter_hits[hi])
            if len(out) == 0:
                for i in range(len(tr_list)):
                    var tr_t = dm.arenas.types.intern(
                        TypeKind.trait_type(tr_list[i])
                    )
                    if case .some(t_res) = lookup_trait_member(
                        dm,
                        diag,
                        solver.eval_ctx,
                        solver.m4,
                        tr_t,
                        msym,
                        use_site,
                    ):
                        if t_res.found and t_res.member_decl.is_valid():
                            if t_res.member_decl not in out:
                                out.append(t_res.member_decl)
        case .type_projection(_, tp_md_r, tp_pe_lu):
            var tp_md = unwrap_import_decl_fast(dm, tp_md_r)
            if dm.arenas.decls.is_valid_id(tp_md):
                if not dm.arenas.decls.has_signature(
                    tp_md
                ) and not dm.active_decls.contains(tp_md):
                    try:
                        _ = solver.materialize_decl_sig(
                            dm, diag, tp_md, use_site
                        )
                    except:
                        pass
                if dm.arenas.decls.has_signature(tp_md):
                    var tp_bound = pre_align_param(
                        dm.arenas.decls.get_signature(tp_md).type_id,
                        dm.arenas.types,
                    )
                    var tp_b_hops = 0
                    while (
                        tp_b_hops < 4
                        and tp_bound.is_valid()
                        and Int(tp_bound.raw) < Int(dm.arenas.types.count())
                    ):
                        tp_b_hops += 1
                        var tp_bk = dm.arenas.types.get(tp_bound).kind
                        if case .generator_type(_, gb_tp, _) = tp_bk:
                            tp_bound = pre_align_param(gb_tp, dm.arenas.types)
                        elif case .meta_type(mi_tp) = tp_bk:
                            tp_bound = pre_align_param(mi_tp, dm.arenas.types)
                        else:
                            break
                    if (
                        tp_bound.is_valid()
                        and tp_bound != norm_tid
                        and tp_bound != dm.arenas.types.type_type()
                    ):
                        out = _lookup_member_on_struct_or_trait(
                            tp_bound,
                            msym,
                            solver,
                            dm,
                            diag,
                            use_site,
                            lookup_scope,
                        )
            if tp_pe_lu.is_valid() and Int(tp_pe_lu.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                var pl_lu = tp_pe_lu
                if case .value(.symbolic_param_expr(spe_lu)) = (
                    dm.arenas.param_exprs.nodes[Int(pl_lu.raw)]
                ):
                    if spe_lu.is_valid() and Int(spe_lu.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        pl_lu = spe_lu
                if case .param_list_get(pl_b_lu, _, _) = (
                    dm.arenas.param_exprs.nodes[Int(pl_lu.raw)]
                ):
                    var bcur_lu = pl_b_lu
                    var bh_lu = 0
                    while (
                        bh_lu < 6
                        and bcur_lu.is_valid()
                        and Int(bcur_lu.raw) < len(dm.arenas.param_exprs.nodes)
                    ):
                        bh_lu += 1
                        var bnk_lu = dm.arenas.param_exprs.nodes[
                            Int(bcur_lu.raw)
                        ]
                        if case .struct_extract_named(in_lu, _, _) = bnk_lu:
                            bcur_lu = in_lu
                        elif case .struct_extract(in_lu, _, _) = bnk_lu:
                            bcur_lu = in_lu
                        elif case .upcast(in_lu, _) = bnk_lu:
                            bcur_lu = in_lu
                        elif case .downcast(in_lu, _) = bnk_lu:
                            bcur_lu = in_lu
                        elif case .unpacked(in_lu) = bnk_lu:
                            bcur_lu = in_lu
                        elif case .value(.symbolic_param_expr(in_lu)) = bnk_lu:
                            bcur_lu = in_lu
                        elif case .value(.param_list_val(_, pv_sp_lu)) = bnk_lu:
                            var pv_v_lu = dm.arenas.param_exprs.args_view(
                                pv_sp_lu
                            )
                            if len(pv_v_lu) == 1:
                                bcur_lu = pv_v_lu[0]
                            else:
                                break
                        else:
                            break
                    var pl_el_lu = TypeId.INVALID
                    if bcur_lu.is_valid() and Int(bcur_lu.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        var pl_t_lu = TypeId.INVALID
                        var pl_pd_lu = DeclId.INVALID
                        match dm.arenas.param_exprs.nodes[Int(bcur_lu.raw)]:
                            case .param_decl_ref(pd_lu, pt_lu):
                                pl_pd_lu = unwrap_import_decl_fast(dm, pd_lu)
                                pl_t_lu = pt_lu
                            case .param_index_ref(_, _, pt_lu):
                                pl_t_lu = pt_lu
                            case .value(.param_list_val(el_lu, _)):
                                if (
                                    el_lu.is_valid()
                                    and el_lu != dm.arenas.types.type_type()
                                ):
                                    pl_el_lu = el_lu
                            case .struct_extract_named(
                                se_in_lu, se_msym_lu, se_rt_lu
                            ):
                                if (
                                    se_rt_lu.is_valid()
                                    and se_rt_lu != dm.arenas.types.type_type()
                                ):
                                    pl_t_lu = se_rt_lu
                                if (
                                    (
                                        not pl_t_lu.is_valid()
                                        or pl_t_lu
                                        == dm.arenas.types.type_type()
                                    )
                                    and se_in_lu.is_valid()
                                    and Int(se_in_lu.raw)
                                    < len(dm.arenas.param_exprs.nodes)
                                ):
                                    var se_bt_lu = TypeId.INVALID
                                    match dm.arenas.param_exprs.nodes[
                                        Int(se_in_lu.raw)
                                    ]:
                                        case .param_decl_ref(sp_lu, st_lu):
                                            se_bt_lu = st_lu
                                            if (
                                                not se_bt_lu.is_valid()
                                                and dm.arenas.decls.is_valid_id(
                                                    sp_lu
                                                )
                                                and dm.arenas.decls.has_signature(
                                                    sp_lu
                                                )
                                            ):
                                                se_bt_lu = dm.arenas.decls.get_signature(
                                                    sp_lu
                                                ).type_id
                                        case .param_index_ref(_, _, st_lu):
                                            se_bt_lu = st_lu
                                        case .value(
                                            .type_val(st_lu)
                                        ) | .type_param(st_lu, _):
                                            se_bt_lu = st_lu
                                        case _:
                                            pass
                                    if se_bt_lu.is_valid():
                                        var se_btc = pre_align_param(
                                            se_bt_lu, dm.arenas.types
                                        )
                                        if se_btc.is_valid() and Int(
                                            se_btc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .param_decl_type(
                                                spdt_lu
                                            ) = dm.arenas.types.get(
                                                se_btc
                                            ).kind:
                                                var spdt_u = (
                                                    unwrap_import_decl_fast(
                                                        dm, spdt_lu
                                                    )
                                                )
                                                if dm.arenas.decls.is_valid_id(
                                                    spdt_u
                                                ) and dm.arenas.decls.has_signature(
                                                    spdt_u
                                                ):
                                                    se_btc = pre_align_param(
                                                        dm.arenas.decls.get_signature(
                                                            spdt_u
                                                        ).type_id,
                                                        dm.arenas.types,
                                                    )
                                        var tr_q_lu = List[DeclId]()
                                        if se_btc.is_valid() and Int(
                                            se_btc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .some_trait(se_st_lu) = (
                                                dm.arenas.types.get(se_btc).kind
                                            ):
                                                se_btc = pre_align_param(
                                                    se_st_lu, dm.arenas.types
                                                )
                                        if se_btc.is_valid() and Int(
                                            se_btc.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                se_btc
                                            ).kind:
                                                case .trait_type(tr_id_lu):
                                                    if dm.arenas.traits.is_valid_id(
                                                        tr_id_lu
                                                    ):
                                                        tr_q_lu.append(
                                                            dm.arenas.traits.get(
                                                                tr_id_lu
                                                            ).decl
                                                        )
                                                case .trait_intersection(
                                                    tr_sp_lu
                                                ):
                                                    var tr_v_lu = dm.arenas.types.trait_ref_slice_view(
                                                        tr_sp_lu
                                                    )
                                                    for tli in range(
                                                        len(tr_v_lu)
                                                    ):
                                                        if dm.arenas.traits.is_valid_id(
                                                            tr_v_lu[tli]
                                                        ):
                                                            tr_q_lu.append(
                                                                dm.arenas.traits.get(
                                                                    tr_v_lu[tli]
                                                                ).decl
                                                            )
                                                case _:
                                                    pass
                                        var seen_tr_lu = Set[DeclId]()
                                        var tqi_lu = 0
                                        while (
                                            tqi_lu < len(tr_q_lu)
                                            and tqi_lu < 24
                                        ):
                                            var td_lu = unwrap_import_decl_fast(
                                                dm, tr_q_lu[tqi_lu]
                                            )
                                            tqi_lu += 1
                                            if (
                                                not dm.arenas.decls.is_valid_id(
                                                    td_lu
                                                )
                                                or td_lu in seen_tr_lu
                                                or not dm.arenas.decls.has_signature(
                                                    td_lu
                                                )
                                            ):
                                                continue
                                            seen_tr_lu.add(td_lu)
                                            var td_sig_lu = (
                                                dm.arenas.decls.get_signature(
                                                    td_lu
                                                ).copy()
                                            )
                                            if (
                                                td_sig_lu.members_scope.is_valid()
                                            ):
                                                var mh_lu = dm.arenas.scopes.lookup_local(
                                                    td_sig_lu.members_scope,
                                                    se_msym_lu,
                                                )
                                                if len(mh_lu) > 0:
                                                    var md_lu = (
                                                        unwrap_import_decl_fast(
                                                            dm, mh_lu[0]
                                                        )
                                                    )
                                                    if dm.arenas.decls.is_valid_id(
                                                        md_lu
                                                    ) and dm.arenas.decls.has_signature(
                                                        md_lu
                                                    ):
                                                        pl_t_lu = dm.arenas.decls.get_signature(
                                                            md_lu
                                                        ).type_id
                                                        break
                                            var p_confs_lu = dm.arenas.decls.conformance_specs_view(
                                                td_sig_lu.conformances
                                            )
                                            for pti_lu in range(
                                                len(p_confs_lu)
                                            ):
                                                var ctr_lu = p_confs_lu[
                                                    pti_lu
                                                ].trait_ref
                                                if dm.arenas.traits.is_valid_id(
                                                    ctr_lu
                                                ):
                                                    tr_q_lu.append(
                                                        dm.arenas.traits.get(
                                                            ctr_lu
                                                        ).decl
                                                    )
                            case .type_param(tv_lu, _) | .value(
                                .type_val(tv_lu)
                            ) | .value(.singleton_val(tv_lu)):
                                var tv_luc = pre_align_param(
                                    tv_lu, dm.arenas.types
                                )
                                if tv_luc.is_valid() and Int(tv_luc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .type_projection(_, tp_md_lu, _) = (
                                        dm.arenas.types.get(tv_luc).kind
                                    ):
                                        var tp_mdu = unwrap_import_decl_fast(
                                            dm, tp_md_lu
                                        )
                                        if dm.arenas.decls.is_valid_id(
                                            tp_mdu
                                        ) and dm.arenas.decls.has_signature(
                                            tp_mdu
                                        ):
                                            pl_t_lu = (
                                                dm.arenas.decls.get_signature(
                                                    tp_mdu
                                                ).type_id
                                            )
                                    else:
                                        pl_t_lu = tv_luc
                            case _:
                                pass
                        if (
                            not pl_el_lu.is_valid()
                            and (
                                not pl_t_lu.is_valid()
                                or pl_t_lu == dm.arenas.types.type_type()
                            )
                            and dm.arenas.decls.is_valid_id(pl_pd_lu)
                            and dm.arenas.decls.has_signature(pl_pd_lu)
                        ):
                            pl_t_lu = dm.arenas.decls.get_signature(
                                pl_pd_lu
                            ).type_id
                        if not pl_el_lu.is_valid() and pl_t_lu.is_valid():
                            var ptc_lu = pre_align_param(
                                pl_t_lu, dm.arenas.types
                            )
                            if ptc_lu.is_valid() and Int(ptc_lu.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .meta_type(mt_lu) = (
                                    dm.arenas.types.get(ptc_lu).kind
                                ):
                                    ptc_lu = pre_align_param(
                                        mt_lu, dm.arenas.types
                                    )
                            if ptc_lu.is_valid() and Int(ptc_lu.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(ptc_lu).kind:
                                    case .param_list_type(el_lu2):
                                        pl_el_lu = el_lu2
                                    case .trait_type(_) | .trait_intersection(
                                        _
                                    ):
                                        pl_el_lu = ptc_lu
                                    case .struct_type(tl_sd_lu, tl_psp_lu):
                                        var tl_sdu_lu = unwrap_import_decl_fast(
                                            dm, tl_sd_lu
                                        )
                                        if (
                                            dm.arenas.decls.is_valid_id(
                                                tl_sdu_lu
                                            )
                                            and dm.is_std_package_decl(
                                                tl_sdu_lu
                                            )
                                            and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                                tl_sdu_lu,
                                                dm.arenas.decls,
                                                dm.arenas.interner,
                                                StdSymbolKind.type_list,
                                            )
                                            and not tl_psp_lu.is_empty()
                                        ):
                                            var tlv_lu = dm.arenas.types.param_slice_view(
                                                tl_psp_lu
                                            )
                                            if len(tlv_lu) > 0:
                                                var tl0_lu = (
                                                    unwrap_upcast_downcast_pe(
                                                        dm, tlv_lu[0]
                                                    )
                                                )
                                                if tl0_lu.is_valid() and Int(
                                                    tl0_lu.raw
                                                ) < len(
                                                    dm.arenas.param_exprs.nodes
                                                ):
                                                    match dm.arenas.param_exprs.nodes[
                                                        Int(tl0_lu.raw)
                                                    ]:
                                                        case .value(
                                                            .type_val(tr_lu)
                                                        ) | .value(
                                                            .singleton_val(
                                                                tr_lu
                                                            )
                                                        ) | .type_param(
                                                            tr_lu, _
                                                        ):
                                                            pl_el_lu = tr_lu
                                                        case _:
                                                            pass
                                    case _:
                                        pass
                    if (
                        pl_el_lu.is_valid()
                        and pl_el_lu != norm_tid
                        and pl_el_lu != dm.arenas.types.type_type()
                    ):
                        var pl_hits = _lookup_member_on_struct_or_trait(
                            pl_el_lu,
                            msym,
                            solver,
                            dm,
                            diag,
                            use_site,
                            lookup_scope,
                        )
                        for phi in range(len(pl_hits)):
                            if pl_hits[phi] not in out:
                                out.append(pl_hits[phi])
            if (
                tp_pe_lu.is_valid()
                and solver.eval_ctx.assumptions.has_assumptions()
            ):
                var tp_assump_trs = List[TraitRefId]()
                var direct_tp_trs = (
                    solver.eval_ctx.assumptions.effective_trait_bounds(
                        tp_pe_lu, dm.arenas.traits
                    )
                )
                for tr_d in direct_tp_trs:
                    if tr_d not in tp_assump_trs:
                        tp_assump_trs.append(tr_d)
                var direct_tp_ty = (
                    solver.eval_ctx.assumptions.effective_trait_bounds(
                        dm.arenas.param_exprs.make_type(norm_tid),
                        dm.arenas.traits,
                    )
                )
                for tr_d2 in direct_tp_ty:
                    if tr_d2 not in tp_assump_trs:
                        tp_assump_trs.append(tr_d2)
                if len(tp_assump_trs) > 0:
                    var filt_tp_hits = (
                        collect_and_filter_trait_member_candidates(
                            dm,
                            diag,
                            solver,
                            norm_tid,
                            tp_assump_trs,
                            msym,
                            use_site,
                        )
                    )
                    for hi in range(len(filt_tp_hits)):
                        if filt_tp_hits[hi] not in out:
                            out.append(filt_tp_hits[hi])
        case .param_decl_type(pd):
            var all_pd_trs = List[TraitRefId]()
            if dm.arenas.decls.is_valid_id(pd):
                if not dm.arenas.decls.has_signature(pd):
                    try:
                        _ = solver.materialize_decl_sig(dm, diag, pd, use_site)
                    except:
                        pass
                if dm.arenas.decls.has_signature(pd):
                    var p_bound = dm.arenas.decls.get_signature(pd).type_id
                    if case .some(pb_inner) = _is_meta_type_val(dm, p_bound):
                        p_bound = pb_inner
                    var pbc = pre_align_param(p_bound, dm.arenas.types)
                    if pbc.is_valid() and Int(pbc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(pbc).kind:
                            case .trait_type(b_tr):
                                all_pd_trs.append(b_tr)
                            case .trait_intersection(b_tsp):
                                var b_tv = dm.arenas.types.trait_ref_slice_view(
                                    b_tsp
                                )
                                for bti in range(len(b_tv)):
                                    if b_tv[bti] not in all_pd_trs:
                                        all_pd_trs.append(b_tv[bti])
                            case _:
                                pass
                    if p_bound.is_valid() and p_bound != norm_tid:
                        out = _lookup_member_on_struct_or_trait(
                            p_bound,
                            msym,
                            solver,
                            dm,
                            diag,
                            use_site,
                            lookup_scope,
                        )
                # T2-R3 #3b: ALWAYS merge methods from `where conforms_to(U, Extra)`
                # assumptions alongside declared trait bounds (e.g. `U: Base` + `Extra`).
                var pd_t_pe = dm.arenas.param_exprs.make_type(norm_tid)
                var eff_trs = (
                    solver.eval_ctx.assumptions.effective_trait_bounds(
                        pd_t_pe, dm.arenas.traits
                    )
                )
                var pd_ref_pe = dm.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(
                        pd, dm.arenas.types.type_type()
                    )
                )
                var eff_trs_ref = (
                    solver.eval_ctx.assumptions.effective_trait_bounds(
                        pd_ref_pe, dm.arenas.traits
                    )
                )
                var has_extra_assump = False
                for tr_item in eff_trs:
                    if tr_item not in all_pd_trs:
                        all_pd_trs.append(tr_item)
                        has_extra_assump = True
                for tr_item2 in eff_trs_ref:
                    if tr_item2 not in all_pd_trs:
                        all_pd_trs.append(tr_item2)
                        has_extra_assump = True
                if has_extra_assump and len(all_pd_trs) > 0:
                    var filt_eff_hits = (
                        collect_and_filter_trait_member_candidates(
                            dm,
                            diag,
                            solver,
                            norm_tid,
                            all_pd_trs,
                            msym,
                            use_site,
                        )
                    )
                    for hi in range(len(filt_eff_hits)):
                        if filt_eff_hits[hi] not in out:
                            out.append(filt_eff_hits[hi])
                    if len(out) == 0:
                        for ati in range(len(all_pd_trs)):
                            var tr_tid = dm.arenas.types.intern(
                                TypeKind.trait_type(all_pd_trs[ati])
                            )
                            if case .some(t_res) = lookup_trait_member(
                                dm,
                                diag,
                                solver.eval_ctx,
                                solver.m4,
                                tr_tid,
                                msym,
                                use_site,
                            ):
                                if t_res.found and t_res.member_decl.is_valid():
                                    if t_res.member_decl not in out:
                                        out.append(t_res.member_decl)
        case _:
            pass
    return out^


def _wrap_overloads_as_uvalue(
    mut solver: SolverContext,
    scope: ScopeId,
    call_expr: ExprId,
    syntax: CallSyntax,
    base_name_sym: UInt32,
    self_result_type: TypeId,
    contextual_type: TypeId,
    fn_decls: List[DeclId],
) -> AnyValuePayload:
    var span = solver.m4.push_decls(ImmSpan(fn_decls))
    var os = OverloadSet(
        scope,
        call_expr,
        syntax,
        base_name_sym,
        self_result_type,
        contextual_type,
        span,
        False,
        DiagId.INVALID,
    )
    var idx = solver.m4.push_overload_set(os^)
    return AnyValuePayload.uvalue(UValue.overload_set(idx))


struct _SemaVariadicConformanceOracle[
    solver_o: MutOrigin,
    cvs_o: ImmOrigin,
](VariadicElementConformanceOracle):
    var solver: Pointer[SolverContext, Self.solver_o]
    var var_cvs: Pointer[List[CValue], Self.cvs_o]

    def __init__(
        out self,
        solver: Pointer[SolverContext, Self.solver_o],
        var_cvs: Pointer[List[CValue], Self.cvs_o],
    ):
        self.solver = solver
        self.var_cvs = var_cvs

    def check_type_elem_conforms(
        mut self,
        ac_canon: TypeId,
        a_sd: DeclId,
        bound_tid: TypeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ) -> Tuple[Bool, String]:
        _ = a_sd
        var q_tr = bound_tid
        if case .some_trait(sti) = dm.arenas.types.get(bound_tid).kind:
            q_tr = sti
        var q_el = check_trait_conformance_sema(
            dm, diag, self.solver[].eval_ctx, ac_canon, q_tr, span
        )
        if q_el.verdict == TriBool.no:
            return (
                False,
                String(
                    "type '",
                    _diag_type_name(dm, ac_canon),
                    "' does not conform to trait '",
                    _diag_type_name(dm, q_tr),
                    "'",
                ),
            )
        return (True, String(""))

    def check_value_elem_compatible(
        mut self,
        elem: VariadicElemInfo,
        exp_val_tid: TypeId,
        has_explicit_bound: Bool,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        span: FileSpan,
    ) -> Tuple[Bool, String]:
        _ = has_explicit_bound
        if elem.elem_index < 0 or elem.elem_index >= len(self.var_cvs[]):
            return (True, String(""))
        var ev_cv = self.var_cvs[][elem.elem_index].copy()
        var ev_t = pre_align_param(ev_cv.type_id, dm.arenas.types)
        if not ev_t.is_valid() or dm.arenas.types.is_error_type(ev_t):
            return (True, String(""))
        var el_ok = ev_t == exp_val_tid or self.solver[].unify(
            dm, ev_t, exp_val_tid
        )
        if not el_ok:
            var mat_ev = resolve_nonmaterializable_target(
                self.solver[], dm, diag, ev_t, span
            )
            if mat_ev.is_valid():
                var mat_c = pre_align_param(mat_ev, dm.arenas.types)
                if mat_c == exp_val_tid or self.solver[].unify(
                    dm, mat_c, exp_val_tid
                ):
                    el_ok = True
        if not el_ok:
            var cv_tok = self.solver[].begin_trial(diag)
            var cv_imp = resolve_implicit_conversion(
                ev_cv,
                exp_val_tid,
                self.solver[],
                dm,
                diag,
                span,
                is_speculative=True,
                allow_implicit_chaining=False,
                check_body_asserts=False,
                allow_nested_imp=False,
            )
            self.solver[].rollback_trial(cv_tok, diag)
            if cv_imp[0]:
                el_ok = True
        if not el_ok:
            return (
                False,
                String(
                    "variadic parameter value of type '",
                    _diag_type_name(dm, ev_t),
                    "' cannot be converted to expected type '",
                    _diag_type_name(dm, exp_val_tid),
                    "'",
                ),
            )
        return (True, String(""))


def _expr_is_none_lit(
    dm: DeclMaterializer, ast_idx: UInt32, expr: ExprId
) -> Bool:
    if not expr.is_valid() or Int(ast_idx) >= len(dm.files.asts):
        return False
    var eu = dm.files.asts[Int(ast_idx)].unwrap_parens(expr)
    if not eu.is_valid():
        return False
    if case .none_lit() = dm.files.asts[Int(ast_idx)].get_expr(eu).kind:
        return True
    return False


def _is_explicit_comptime_value_type_ann(
    mut dm: DeclMaterializer, mut diag: DiagnosticEngine, tid: TypeId
) -> Bool:
    """True when `tid` is an explicit value-type annotation on a `comptime` decl
    (concrete OR parametric value struct such as `List[Scalar[dtype]]`), excluding
    meta/type/trait/origin/internal types."""
    var ct = pre_align_param(tid, dm.arenas.types)
    if (
        not ct.is_valid()
        or Int(ct.raw) >= Int(dm.arenas.types.count())
        or dm.arenas.types.is_error_type(ct)
    ):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .type_type()
            | .meta_type(_)
            | .origin_type(_)
            | .non_struct_type()
            | .mlir_opaque_type(_)
            | .mlir_deferred_type(_)
            | .fn_literal(_, _)
            | .generator_type(_, _, _)
            | .type_signature(_)
            | .none_type()
            | .never_type()
            | .param_decl_type(_)
            | .param_index_type(_, _)
            | .type_projection(_, _, _)
        ):
            return False
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl(dm, diag, sd_raw, FileSpan.INVALID)
            if not dm.arenas.decls.is_valid_id(sd):
                return False
            if dm.is_std_package_decl(sd):
                var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    sd, dm.arenas.decls, dm.arenas.interner
                )
                if StdSymbols.is_origin_kind(
                    sk
                ) or StdSymbols.is_variadic_list_kind(sk):
                    return False
            return True
        case _:
            return True


def _is_concrete_comptime_value_type(
    mut dm: DeclMaterializer, mut diag: DiagnosticEngine, tid: TypeId
) -> Bool:
    var ct = pre_align_param(tid, dm.arenas.types)
    if (
        not ct.is_valid()
        or Int(ct.raw) >= Int(dm.arenas.types.count())
        or dm.arenas.types.is_error_type(ct)
        or is_symbolic_or_deferred_type(dm, ct)
    ):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .type_type()
            | .meta_type(_)
            | .origin_type(_)
            | .non_struct_type()
            | .mlir_opaque_type(_)
            | .mlir_deferred_type(_)
            | .fn_literal(_, _)
            | .generator_type(_, _, _)
            | .type_signature(_)
            | .none_type()
            | .never_type()
        ):
            return False
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl(dm, diag, sd_raw, FileSpan.INVALID)
            if not dm.arenas.decls.is_valid_id(sd):
                return False
            if dm.is_std_package_decl(sd):
                var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                    sd, dm.arenas.decls, dm.arenas.interner
                )
                if StdSymbols.is_origin_kind(
                    sk
                ) or StdSymbols.is_variadic_list_kind(sk):
                    return False
            return True
        case _:
            return True


def _is_never_type_sema(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = pre_align_param(tid, dm.arenas.types)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .never_type():
            return True
        case .struct_type(sd_raw, _):
            var sd = unwrap_import_decl_fast(dm, sd_raw)
            if dm.arenas.decls.is_valid_id(sd) and dm.is_std_package_decl(sd):
                return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                    sd,
                    dm.arenas.decls,
                    dm.arenas.interner,
                    StdSymbolKind.never,
                )
        case _:
            pass
    return False


def build_resolved_call_info(
    callee_decl: DeclId,
    callee_fn_type: TypeId,
    receiver_expr: ExprId,
    arg_exprs: List[ExprId],
    res_cv: CValue,
    dm: DeclMaterializer,
    arg_keywords: List[UInt32] = List[UInt32](),
    arg_is_star: List[Bool] = List[Bool](),
    subst_error_type: TypeId = TypeId.INVALID,
) -> ResolvedCallInfo:
    var fn_tid = callee_fn_type
    if (
        not fn_tid.is_valid()
        and dm.arenas.decls.is_valid_id(callee_decl)
        and dm.arenas.decls.has_signature(callee_decl)
    ):
        fn_tid = dm.arenas.decls.get_signature(callee_decl).type_id
    var ft_c = pre_align_param(
        fn_tid, dm.arenas.types
    ) if fn_tid.is_valid() else TypeId.INVALID
    var is_raising = False
    var err_tid = TypeId.INVALID
    var nested_access: UInt8 = 0
    var access_sets = SliceSpan.EMPTY
    var cap_origins = SliceSpan.EMPTY
    var recv_conv = ArgConvention.imm
    var out_args = List[ResolvedCallArg](capacity=len(arg_exprs))
    if ft_c.is_valid() and Int(ft_c.raw) < Int(dm.arenas.types.count()):
        var fk = dm.arenas.types.get(ft_c).kind
        if case .generator_type(_, gb_t, _) = fk:
            var gbc = pre_align_param(gb_t, dm.arenas.types)
            if gbc.is_valid() and Int(gbc.raw) < Int(dm.arenas.types.count()):
                ft_c = gbc
                fk = dm.arenas.types.get(ft_c).kind
        var args_span = SliceSpan.EMPTY
        var meta_idx: UInt32 = 0xFFFF_FFFF
        if case .fn_type(_, a_sp, _, m_idx) = fk:
            args_span = a_sp
            meta_idx = m_idx
        if meta_idx != 0xFFFF_FFFF and Int(meta_idx) < len(
            dm.arenas.types._fn_metadata_pool
        ):
            var fm = dm.arenas.types.fn_metadata(meta_idx)
            is_raising = fm.is_raising
            err_tid = subst_error_type if subst_error_type.is_valid() else (
                fm.error_type
            )
            nested_access = fm.nested_origin_access
            access_sets = fm.access_sets
            cap_origins = fm.capture_origins
            if is_raising and _is_never_type_sema(dm, err_tid):
                is_raising = False
        var specs = dm.arenas.types.fn_param_slice_view(args_span)
        var offset = 0
        if receiver_expr.is_valid() and len(specs) > 0:
            var has_self = specs[0].name_sym == StringInterner.SYM_SELF
            if not has_self and dm.arenas.decls.is_valid_id(callee_decl):
                var pd = dm.arenas.decls.get_entry(callee_decl).parent_decl
                if dm.arenas.decls.is_valid_id(pd):
                    var pk = dm.arenas.decls.get_entry(pd).kind
                    if (
                        pk == DeclKind.struct_decl
                        or pk == DeclKind.enum_decl
                        or pk == DeclKind.union_decl
                        or pk == DeclKind.trait_decl
                        or pk == DeclKind.extension_decl
                    ):
                        has_self = len(specs) == len(arg_exprs) + 1
            if has_self:
                recv_conv = specs[0].convention
                offset = 1
        elif len(specs) > 0 and specs[0].name_sym == StringInterner.SYM_SELF:
            var is_implicit_self_ctor = specs[0].convention == ArgConvention.out
            if not is_implicit_self_ctor and dm.arenas.decls.is_valid_id(
                callee_decl
            ):
                var c_nm = dm.arenas.interner.resolve_ref(
                    dm.arenas.decls.get_entry(callee_decl).name_sym
                )
                if c_nm == "__init__":
                    is_implicit_self_ctor = True
            if is_implicit_self_ctor:
                recv_conv = specs[0].convention
                offset = 1
        var n_specs = len(specs)
        var pos_cursor = offset
        for i in range(len(arg_exprs)):
            var kw = arg_keywords[i] if i < len(arg_keywords) else UInt32(0)
            var is_star = arg_is_star[i] if i < len(arg_is_star) else False
            var pi = -1
            if kw != 0:
                for si in range(offset, n_specs):
                    if specs[si].name_sym == kw:
                        pi = si
                        break
            if pi < 0:
                # Skip any kw-only or trailing implicit `out self` (e.g. `.mojoc` `__init__`)
                while pos_cursor < n_specs and (
                    specs[pos_cursor].passing == PassingKind.kw_only
                    or (
                        not receiver_expr.is_valid()
                        and specs[pos_cursor].convention == ArgConvention.out
                        and specs[pos_cursor].name_sym
                        == StringInterner.SYM_SELF
                    )
                ):
                    pos_cursor += 1
                if pos_cursor < n_specs:
                    pi = pos_cursor
                    var is_pos_var = (
                        specs[pos_cursor].passing == PassingKind.variadic_vals
                        or specs[pos_cursor].passing
                        == PassingKind.variadic_types
                    )
                    if not is_pos_var:
                        pos_cursor += 1
            var conv = ArgConvention.imm
            var is_var = False
            if pi >= 0 and pi < n_specs:
                conv = specs[pi].convention
                is_var = (
                    specs[pi].passing == PassingKind.variadic_vals
                    or specs[pi].passing == PassingKind.variadic_types
                )
            elif n_specs > offset:
                var last_sp = specs[n_specs - 1]
                if (
                    last_sp.passing == PassingKind.variadic_vals
                    or last_sp.passing == PassingKind.variadic_types
                ):
                    conv = last_sp.convention
                    is_var = True
                    pi = n_specs - 1
            out_args.append(
                ResolvedCallArg(arg_exprs[i], pi, conv, is_var, is_star)
            )
    else:
        for i in range(len(arg_exprs)):
            var is_star = arg_is_star[i] if i < len(arg_is_star) else False
            out_args.append(
                ResolvedCallArg(
                    arg_exprs[i], i, ArgConvention.imm, False, is_star
                )
            )
    var is_div = _is_never_type_sema(dm, res_cv.type_id)
    if not is_div and dm.arenas.decls.is_valid_id(callee_decl):
        var cd = unwrap_import_decl_fast(dm, callee_decl)
        if dm.arenas.decls.is_valid_id(cd) and dm.is_std_package_decl(cd):
            var cnm = dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(cd).name_sym
            )
            if cnm == "abort" or cnm == "unreachable" or cnm == "_abort":
                is_div = True
    return ResolvedCallInfo(
        callee_decl,
        ft_c,
        receiver_expr,
        recv_conv,
        is_raising,
        err_tid,
        is_div,
        nested_access,
        access_sets,
        cap_origins,
        res_cv.type_id,
        res_cv.origin,
        out_args^,
    )
