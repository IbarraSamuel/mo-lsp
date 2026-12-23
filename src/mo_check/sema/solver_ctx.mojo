"""Stack-scoped Phase 3 SolverContext, shared bidirectional IR types, and O(|V|) DAG unify_types."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import Hashable, Hasher, hash
from std.memory import bitcast
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    AssumptionGuard,
    EqPoisonCache,
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
    SpecToken,
    WhereAssumptionSet,
    _expr_may_be_float,
    _unwrap_builtin_dtype_scalar,
    _unwrap_builtin_int_scalar,
    compute_affine_diff_interval,
    unify_origins,
)
from mo_check.eval.sig_finalize import materialize_and_finalize_decl_sig
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.eval.stage1_fold import ApplyInlinerMemo, ImplicitParamManager
from mo_check.ir.decls import (
    DeclArena,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability, OriginSetElem
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    _SopTerm,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    AccessPerm,
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    OriginAccessRoot,
    OriginAccessSetEntry,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer


# ==============================================================================
# 1. Shared Bidirectional Inference IR Types (05 §2)
# ==============================================================================


enum ExprContext(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Downward contextual classification matching MojoParser ExprContext."""

    case value
    case var_init
    case ref_init
    case assign_rhs
    case return_value
    case call_arg_value
    case cond_expr
    case collection_literal
    case default_argument
    case operator_operand_value
    case merge_with
    case bool_condition
    case pattern_scrutinee
    case param_arg


enum PatternDeclKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Binding mode for LHS destructuring & pattern targets."""

    case none
    case var_decl
    case ref_decl
    case bind


union ExprDestKind(Equatable, Hashable, ImplicitlyCopyable):
    """8-state destination payload matching ExprDest.h:160-186."""

    case null_dest()
    case expected_type(TypeId)
    case var_init_type(TypeId)
    case lvalue_target(ExprId, TypeId)
    case lvalue_initializer_type(TypeId)
    case lvalue_buffer_taken(ExprId, TypeId)
    case lvalue_contextual_type(TypeId, ExprId)
    case unresolved_decl(DeclId)


@fieldwise_init
struct ExprDest(Copyable, Deinitable, Equatable):
    """Bidirectional destination descriptor threaded downward by check()."""

    var context: ExprContext
    var kind: ExprDestKind
    var decl_kind: PatternDeclKind

    @staticmethod
    def unguided(context: ExprContext) -> Self:
        return Self(context, ExprDestKind.null_dest(), PatternDeclKind.none)

    @staticmethod
    def for_type(
        context: ExprContext,
        expected: TypeId,
        is_error: Bool,
    ) -> Self:
        """Strip ErrorType to null_dest (Rule E3, ExprDest.h:177-178)."""
        if not expected.is_valid() or is_error:
            return Self.unguided(context)
        return Self(
            context,
            ExprDestKind.expected_type(expected),
            PatternDeclKind.none,
        )

    def get_expected_type_if_specified(self) -> TypeId:
        """Mirror ExprDest::getExpectedTypeIfSpecified (ExprDest.cpp:213-227).
        null_dest, lvalue_buffer_taken, and unresolved_decl have no implied type.
        """
        if case .expected_type(tid) = self.kind:
            return tid

        if case .var_init_type(tid) = self.kind:
            return tid

        if case .lvalue_initializer_type(tid) = self.kind:
            return tid

        if case .lvalue_contextual_type(tid, _) = self.kind:
            return tid

        if case .lvalue_target(_, tid) = self.kind:
            return tid

        return TypeId.INVALID

    def is_null(self) -> Bool:
        if case .null_dest() = self.kind:
            return True
        return False


enum InitializerSyntax(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Contextually resolved container/slice/struct-brace literal kinds."""

    case slice_lit
    case list_lit
    case dict_lit
    case set_init_lit


@fieldwise_init
struct UnresolvedLambdaInfo(Copyable, Movable):
    """Partially resolved lambda signature/capture context carried by
    `UValue.unresolved_lambda` (`partially-untyped-lambda.md`)."""

    var expr: ExprId
    var sig_idx: UInt32
    var body_expr: ExprId
    var provisional_fn_type: TypeId
    var has_capture_list: Bool
    var has_untyped_param_or_arg: Bool
    var has_omitted_return: Bool
    var has_omitted_convention: Bool
    var has_explicit_effects: Bool


union UValue(Equatable, Hashable, ImplicitlyCopyable):
    """Transient pre-contextual expression value (never escapes check())."""

    case overload_set(UInt32)
    case initializer_lit(InitializerSyntax, SliceSpan)
    case inferred_base_attr_ref(ExprId)
    case unresolved_lambda(ExprId, UInt32)


enum ValueCategory(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Materialized CValue category mapping LValue / BValue / RValue / PValue.
    """

    case lvalue
    case bvalue
    case rvalue
    case pvalue


@fieldwise_init
struct CValue(Copyable, Deinitable, Equatable):
    """Resolved value carrying concrete/symbolic TypeId and OriginId."""

    var type_id: TypeId
    var origin: OriginId
    var category: ValueCategory
    var is_comptime: Bool
    var pval: Optional[PValue]

    @staticmethod
    def poisoned(err_type_id: TypeId, diag_id: DiagId) -> Self:
        return Self(
            err_type_id,
            OriginId.INVALID,
            ValueCategory.rvalue,
            False,
            Optional[PValue](PValue.error_pval(diag_id)),
        )


union AnyValuePayload(Equatable, Hashable, ImplicitlyCopyable):
    case uvalue(UValue)
    case cvalue_idx(UInt32)
    case error_val(DiagId)


@fieldwise_init
struct TypePairKey(Equatable, Hashable, TrivialRegisterPassable):
    """Compact DAG memoization key for (lhs: TypeId, rhs: TypeId)."""

    var lhs: TypeId
    var rhs: TypeId


enum ArgUnpackStyle(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case positional
    case keyword
    case star_args
    case star_star_kwargs


@fieldwise_init
struct CallOperand(Copyable, Deinitable):
    """Evaluated call/initializer operand paired with AST expr and keyword."""

    var expr: ExprId
    var value: AnyValuePayload
    var keyword_sym: UInt32
    var unpack_style: ArgUnpackStyle


enum CallSyntax(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case direct_call
    case type_call
    case method_call
    case method_call_synthetic
    case operator_call
    case reversed_operator
    case subscript_call
    case attribute_call
    case implicit_convert
    case implicit_copy
    case implicit_move
    case param_bindings
    case indirect_call
    case destructor_call
    case tuple_getitem


@fieldwise_init
struct OverloadSet(Copyable, Deinitable):
    """Candidate function set with error-poisoning suppression (Rule E3)."""

    var scope: ScopeId
    var call_expr: ExprId
    var syntax: CallSyntax
    var base_name_sym: UInt32
    var self_result_type: TypeId
    var contextual_type: TypeId
    var fn_decls: SliceSpan
    var is_erroneous: Bool
    var primary_diag: DiagId


struct FnAsyncSideTable(Movable):
    """M4 side-table tracking `__async def` without modifying frozen 01-* FnMetadata.
    Supports transactional rollback when `trial_depth > 0`.
    """

    var async_fn_decls: Dict[DeclId, Bool]
    var async_fn_types: Dict[TypeId, Bool]
    var trial_depth: UInt32
    var _decl_undo: List[Tuple[DeclId, Optional[Bool]]]
    var _type_undo: List[Tuple[TypeId, Optional[Bool]]]

    def __init__(out self):
        self.async_fn_decls = Dict[DeclId, Bool]()
        self.async_fn_types = Dict[TypeId, Bool]()
        self.trial_depth = 0
        self._decl_undo = List[Tuple[DeclId, Optional[Bool]]]()
        self._type_undo = List[Tuple[TypeId, Optional[Bool]]]()

    def mark_decl_async(mut self, decl: DeclId, is_async: Bool):
        if self.trial_depth > 0:
            var prev = self.async_fn_decls.find(decl)
            self._decl_undo.append((decl, prev))
        self.async_fn_decls[decl] = is_async

    def is_decl_async(self, decl: DeclId) -> Bool:
        if case .some(flag) = self.async_fn_decls.find(decl):
            return flag
        return False

    def mark_type_async(mut self, fn_tid: TypeId, is_async: Bool):
        if self.trial_depth > 0:
            var prev = self.async_fn_types.find(fn_tid)
            self._type_undo.append((fn_tid, prev))
        self.async_fn_types[fn_tid] = is_async

    def is_type_async(self, fn_tid: TypeId) -> Bool:
        if case .some(flag) = self.async_fn_types.find(fn_tid):
            return flag
        return False

    def rollback(mut self, decl_undo_len: Int, type_undo_len: Int):
        while len(self._decl_undo) > decl_undo_len:
            var entry = self._decl_undo.pop()
            if case .some(prev) = entry[1]:
                self.async_fn_decls[entry[0]] = prev
            else:
                _ = self.async_fn_decls.pop(entry[0], default=False)
        while len(self._type_undo) > type_undo_len:
            var entry = self._type_undo.pop()
            if case .some(prev) = entry[1]:
                self.async_fn_types[entry[0]] = prev
            else:
                _ = self.async_fn_types.pop(entry[0], default=False)

    def clear_undo_logs(mut self):
        self._decl_undo.clear()
        self._type_undo.clear()


# ==============================================================================
# 2. InferVarTable, DeferredTypingContext, M4InferenceState & SolverContext
# ==============================================================================


@fieldwise_init
struct InferVarCheckpoint(Equatable, Hashable, TrivialRegisterPassable):
    """Transactional checkpoint for InferVarTable."""

    var next_slot_id: UInt32
    var slot_undo_len: Int
    var origin_undo_len: Int
    var decl_undo_len: Int
    var dest_undo_len: Int


struct InferVarTable(Movable):
    """Slot/binding tracker for parameter and destination inference (zero Unknown).
    """

    var expr_dests: Dict[ExprId, ExprDest]
    var decl_resolved_types: Dict[DeclId, TypeId]
    var next_slot_id: UInt32
    var slot_bindings: Dict[UInt32, ParamExprId]
    var slot_origins: Dict[UInt32, OriginId]
    var _slot_undo: List[Tuple[UInt32, Optional[ParamExprId]]]
    var _origin_undo: List[Tuple[UInt32, Optional[OriginId]]]
    var _decl_undo: List[Tuple[DeclId, Optional[TypeId]]]
    var _dest_undo: List[Tuple[ExprId, Optional[ExprDest]]]

    def __init__(out self):
        self.expr_dests = Dict[ExprId, ExprDest]()
        self.decl_resolved_types = Dict[DeclId, TypeId]()
        self.next_slot_id = 0
        self.slot_bindings = Dict[UInt32, ParamExprId]()
        self.slot_origins = Dict[UInt32, OriginId]()
        self._slot_undo = List[Tuple[UInt32, Optional[ParamExprId]]]()
        self._origin_undo = List[Tuple[UInt32, Optional[OriginId]]]()
        self._decl_undo = List[Tuple[DeclId, Optional[TypeId]]]()
        self._dest_undo = List[Tuple[ExprId, Optional[ExprDest]]]()

    def alloc_slot(mut self) -> UInt32:
        var id = self.next_slot_id
        self.next_slot_id += 1
        return id

    def bind_slot(mut self, slot: UInt32, pe: ParamExprId):
        var prev = self.slot_bindings.find(slot)
        self._slot_undo.append((slot, prev))
        self.slot_bindings[slot] = pe

    def get_slot(self, slot: UInt32) -> Optional[ParamExprId]:
        return self.slot_bindings.find(slot)

    def bind_origin_slot(mut self, slot: UInt32, oid: OriginId):
        var prev = self.slot_origins.find(slot)
        self._origin_undo.append((slot, prev))
        self.slot_origins[slot] = oid

    def get_origin_slot(self, slot: UInt32) -> Optional[OriginId]:
        return self.slot_origins.find(slot)

    def set_decl_resolved_type(mut self, decl: DeclId, tid: TypeId):
        var prev = self.decl_resolved_types.find(decl)
        self._decl_undo.append((decl, prev))
        self.decl_resolved_types[decl] = tid

    def set_expr_dest(mut self, expr: ExprId, var dest: ExprDest):
        var prev_opt = self.expr_dests.find(expr)
        var prev_copy: Optional[ExprDest] = None
        if prev_opt:
            prev_copy = Optional[ExprDest](prev_opt.value().copy())
        self._dest_undo.append((expr, prev_copy^))
        self.expr_dests[expr] = dest^

    def checkpoint(self) -> InferVarCheckpoint:
        return InferVarCheckpoint(
            self.next_slot_id,
            len(self._slot_undo),
            len(self._origin_undo),
            len(self._decl_undo),
            len(self._dest_undo),
        )

    def rollback(mut self, cp: InferVarCheckpoint):
        while len(self._slot_undo) > cp.slot_undo_len:
            var entry = self._slot_undo.pop()
            if case .some(prev) = entry[1]:
                self.slot_bindings[entry[0]] = prev
            else:
                _ = self.slot_bindings.pop(
                    entry[0], default=ParamExprId.INVALID
                )
        while len(self._origin_undo) > cp.origin_undo_len:
            var entry = self._origin_undo.pop()
            if case .some(prev) = entry[1]:
                self.slot_origins[entry[0]] = prev
            else:
                _ = self.slot_origins.pop(entry[0], default=OriginId.INVALID)
        while len(self._decl_undo) > cp.decl_undo_len:
            var entry = self._decl_undo.pop()
            if case .some(prev) = entry[1]:
                self.decl_resolved_types[entry[0]] = prev
            else:
                _ = self.decl_resolved_types.pop(
                    entry[0], default=TypeId.INVALID
                )
        while len(self._dest_undo) > cp.dest_undo_len:
            var entry = self._dest_undo.pop()
            if case .some(prev) = entry[1]:
                self.expr_dests[entry[0]] = prev.copy()
            else:
                _ = self.expr_dests.pop(
                    entry[0],
                    default=ExprDest.unguided(ExprContext.value),
                )
        self.next_slot_id = cp.next_slot_id


@fieldwise_init
struct DeferredObligation(Equatable, Hashable, TrivialRegisterPassable):
    """Structured deferred constraint obligation (`MOCO-5244`)."""

    var cid: ConstraintId
    var span: FileSpan
    var scope: ScopeId
    var decl_context: DeclId


@fieldwise_init
struct DeferredCheckpoint(Equatable, Hashable, TrivialRegisterPassable):
    """Transactional checkpoint for DeferredTypingContext (MOCO-5244)."""

    var constraints_len: Int
    var implicit_decls_len: Int
    var implicit_specs_len: Int


struct DeferredTypingContext(Copyable, Deinitable):
    """Tracks deferred trait/where constraints and synthesized implicit params (MOCO-5244).
    """

    var deferred_constraints: List[ConstraintId]
    var constraint_origins: List[FileSpan]
    var obligations: List[DeferredObligation]
    var implicit_manager: ImplicitParamManager
    var can_declare_implicit: Bool

    def __init__(out self, can_declare_implicit: Bool = True):
        self.deferred_constraints = List[ConstraintId]()
        self.constraint_origins = List[FileSpan]()
        self.obligations = List[DeferredObligation]()
        self.implicit_manager = ImplicitParamManager.empty()
        self.can_declare_implicit = can_declare_implicit

    def checkpoint(self) -> DeferredCheckpoint:
        return DeferredCheckpoint(
            len(self.deferred_constraints),
            len(self.implicit_manager.implicit_param_decls),
            len(self.implicit_manager.implicit_param_specs),
        )

    def rollback(mut self, cp: DeferredCheckpoint):
        while len(self.deferred_constraints) > cp.constraints_len:
            _ = self.deferred_constraints.pop()
        while len(self.constraint_origins) > cp.constraints_len:
            _ = self.constraint_origins.pop()
        while len(self.obligations) > cp.constraints_len:
            _ = self.obligations.pop()
        while (
            len(self.implicit_manager.implicit_param_decls)
            > cp.implicit_decls_len
        ):
            _ = self.implicit_manager.implicit_param_decls.pop()
        while (
            len(self.implicit_manager.implicit_param_specs)
            > cp.implicit_specs_len
        ):
            _ = self.implicit_manager.implicit_param_specs.pop()

    def push_constraint(
        mut self,
        cid: ConstraintId,
        span: FileSpan = FileSpan.INVALID,
        scope: ScopeId = ScopeId.INVALID,
        decl_context: DeclId = DeclId.INVALID,
    ):
        self.deferred_constraints.append(cid)
        self.constraint_origins.append(span)
        self.obligations.append(
            DeferredObligation(cid, span, scope, decl_context)
        )

    def push_obligation(mut self, ob: DeferredObligation):
        self.deferred_constraints.append(ob.cid)
        self.constraint_origins.append(ob.span)
        self.obligations.append(ob)

    def replace_obligations_from(
        mut self, start_idx: Int, kept: ImmSpan[DeferredObligation, _]
    ):
        var eff_start = start_idx if start_idx >= 0 else 0
        while len(self.deferred_constraints) > eff_start:
            _ = self.deferred_constraints.pop()
        while len(self.constraint_origins) > eff_start:
            _ = self.constraint_origins.pop()
        while len(self.obligations) > eff_start:
            _ = self.obligations.pop()
        for i in range(len(kept)):
            self.push_obligation(kept[i])


@fieldwise_init
struct M4Checkpoint(Equatable, Hashable, TrivialRegisterPassable):
    """Transactional checkpoint for M4InferenceState undo logs and trial depth.
    """

    var prev_trial_depth: UInt32
    var expr_types_undo_len: Int
    var decl_poisoned_undo_len: Int
    var async_decl_undo_len: Int
    var async_type_undo_len: Int


struct M4InferenceState(Movable):
    """Stack-scoped transient inference storage inside SolverContext."""

    var expr_types: Dict[ExprId, TypeId]
    var decl_poisoned: Dict[DeclId, DiagId]
    var cvalues: List[CValue]
    var overload_sets: List[OverloadSet]
    var unresolved_lambdas: List[UnresolvedLambdaInfo]
    var operands_pool: List[CallOperand]
    var decl_pool: List[DeclId]
    var unify_memo: Dict[TypePairKey, Bool]
    var async_side_table: FnAsyncSideTable
    var trial_depth: UInt32
    var _expr_types_undo: List[Tuple[ExprId, Optional[TypeId]]]
    var _decl_poisoned_undo: List[Tuple[DeclId, Optional[DiagId]]]
    var merged_metatype_residual_conds: Dict[
        TypeId, List[Tuple[TraitRefId, ParamExprId]]
    ]
    var decl_addr_space: Dict[DeclId, ParamExprId]
    var expr_addr_space: Dict[ExprId, ParamExprId]

    def __init__(out self):
        self.expr_types = Dict[ExprId, TypeId]()
        self.decl_poisoned = Dict[DeclId, DiagId]()
        self.cvalues = List[CValue]()
        self.overload_sets = List[OverloadSet]()
        self.unresolved_lambdas = List[UnresolvedLambdaInfo]()
        self.operands_pool = List[CallOperand]()
        self.decl_pool = List[DeclId]()
        self.unify_memo = Dict[TypePairKey, Bool]()
        self.async_side_table = FnAsyncSideTable()
        self.trial_depth = 0
        self._expr_types_undo = List[Tuple[ExprId, Optional[TypeId]]]()
        self._decl_poisoned_undo = List[Tuple[DeclId, Optional[DiagId]]]()
        self.merged_metatype_residual_conds = Dict[
            TypeId, List[Tuple[TraitRefId, ParamExprId]]
        ]()
        self.decl_addr_space = Dict[DeclId, ParamExprId]()
        self.expr_addr_space = Dict[ExprId, ParamExprId]()

    def record_merged_metatype_residual_conds(
        mut self,
        merged_tid: TypeId,
        conds: List[Tuple[TraitRefId, ParamExprId]],
    ):
        if merged_tid.is_valid() and len(conds) > 0:
            self.merged_metatype_residual_conds[merged_tid] = conds.copy()

    def get_merged_metatype_residual_conds(
        self, merged_tid: TypeId
    ) -> List[Tuple[TraitRefId, ParamExprId]]:
        if case .some(existing) = self.merged_metatype_residual_conds.find(
            merged_tid
        ):
            return existing.copy()
        return List[Tuple[TraitRefId, ParamExprId]]()

    def record_expr_type(mut self, expr: ExprId, tid: TypeId):
        if self.trial_depth > 0:
            var prev = self.expr_types.find(expr)
            self._expr_types_undo.append((expr, prev))
        self.expr_types[expr] = tid

    def poison_decl(mut self, decl: DeclId, diag_id: DiagId):
        if self.trial_depth > 0:
            var prev = self.decl_poisoned.find(decl)
            self._decl_poisoned_undo.append((decl, prev))
        self.decl_poisoned[decl] = diag_id

    def mark_decl_async(mut self, decl: DeclId, is_async: Bool):
        self.async_side_table.mark_decl_async(decl, is_async)

    def mark_type_async(mut self, fn_tid: TypeId, is_async: Bool):
        self.async_side_table.mark_type_async(fn_tid, is_async)

    def checkpoint(mut self) -> M4Checkpoint:
        var cp = M4Checkpoint(
            self.trial_depth,
            len(self._expr_types_undo),
            len(self._decl_poisoned_undo),
            len(self.async_side_table._decl_undo),
            len(self.async_side_table._type_undo),
        )
        self.trial_depth += 1
        self.async_side_table.trial_depth = self.trial_depth
        return cp

    def commit(mut self, cp: M4Checkpoint):
        self.trial_depth = cp.prev_trial_depth
        self.async_side_table.trial_depth = self.trial_depth
        if self.trial_depth == 0:
            self._expr_types_undo.clear()
            self._decl_poisoned_undo.clear()
            self.async_side_table.clear_undo_logs()

    def rollback(mut self, cp: M4Checkpoint):
        while len(self._expr_types_undo) > cp.expr_types_undo_len:
            var entry = self._expr_types_undo.pop()
            if case .some(prev) = entry[1]:
                self.expr_types[entry[0]] = prev
            else:
                _ = self.expr_types.pop(entry[0], default=TypeId.INVALID)
        while len(self._decl_poisoned_undo) > cp.decl_poisoned_undo_len:
            var entry = self._decl_poisoned_undo.pop()
            if case .some(prev) = entry[1]:
                self.decl_poisoned[entry[0]] = prev
            else:
                _ = self.decl_poisoned.pop(entry[0], default=DiagId.INVALID)
        self.async_side_table.rollback(
            cp.async_decl_undo_len, cp.async_type_undo_len
        )
        self.trial_depth = cp.prev_trial_depth
        self.async_side_table.trial_depth = self.trial_depth

    def push_cvalue(mut self, var cv: CValue) -> UInt32:
        var idx = UInt32(len(self.cvalues))
        self.cvalues.append(cv^)
        return idx

    def push_overload_set(mut self, var os: OverloadSet) -> UInt32:
        var idx = UInt32(len(self.overload_sets))
        self.overload_sets.append(os^)
        return idx

    def push_unresolved_lambda(
        mut self, var info: UnresolvedLambdaInfo
    ) -> UInt32:
        var idx = UInt32(len(self.unresolved_lambdas))
        self.unresolved_lambdas.append(info^)
        return idx

    def push_operands(mut self, ops: ImmSpan[CallOperand, _]) -> SliceSpan:
        if len(ops) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self.operands_pool))
        for i in range(len(ops)):
            self.operands_pool.append(ops[i].copy())
        return SliceSpan(start, UInt32(len(ops)))

    def push_decls(mut self, decls: ImmSpan[DeclId, _]) -> SliceSpan:
        if len(decls) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self.decl_pool))
        for i in range(len(decls)):
            self.decl_pool.append(decls[i])
        return SliceSpan(start, UInt32(len(decls)))

    def reset_for_error(
        mut self,
        dest: ExprDest,
        err_tid: TypeId,
        diag_id: DiagId,
    ):
        """Poison target var_decl or target expr on failure (Rule E3, ExprDest.cpp:231-256).
        """
        if case .unresolved_decl(decl) = dest.kind:
            self.poison_decl(decl, diag_id)
        elif case .lvalue_target(lhs_expr, _) = dest.kind:
            self.record_expr_type(lhs_expr, err_tid)
        elif case .lvalue_buffer_taken(lhs_expr, _) = dest.kind:
            self.record_expr_type(lhs_expr, err_tid)
        elif case .lvalue_contextual_type(_, lhs_expr) = dest.kind:
            self.record_expr_type(lhs_expr, err_tid)


def reset_for_error(
    mut m4: M4InferenceState,
    dest: ExprDest,
    err_tid: TypeId,
    diag_id: DiagId,
):
    """Standalone wrapper delegating to M4InferenceState.reset_for_error (Rule E3).
    """
    m4.reset_for_error(dest, err_tid, diag_id)


@fieldwise_init
struct SolverTrialToken(Equatable, Hashable, TrivialRegisterPassable):
    """Speculative overload/trial rollback token (MOCO-5244)."""

    var diag_mark: UInt32
    var spec_tok: SpecToken
    var assump_guard: AssumptionGuard
    var def_cp: DeferredCheckpoint
    var iv_cp: InferVarCheckpoint
    var m4_cp: M4Checkpoint


struct SolverContext(Movable):
    """Stack-scoped single-query Phase 3 solver context."""

    var eval_ctx: EvalContext
    var m4: M4InferenceState
    var infer_vars: InferVarTable
    var deferred_ctx: DeferredTypingContext
    var defines: DefinesTable
    var target: TargetDescriptor
    var inliner: ApplyInlinerMemo
    var clean_non_symbolic_epoch: UInt64
    var clean_non_symbolic_types: Set[TypeId]
    var clean_non_symbolic_pes: Set[ParamExprId]
    var clean_no_error_types: Set[TypeId]
    var clean_no_error_pes: Set[ParamExprId]
    var clean_no_quote_types: Set[TypeId]
    var clean_no_quote_pes: Set[ParamExprId]
    var verified_bounds_types: Set[TypeId]
    var cached_std_none_decl: DeclId
    var cached_std_never_decl: DeclId
    var strict_uneval_apply: Bool

    def __init__(out self):
        self.eval_ctx = EvalContext()
        self.m4 = M4InferenceState()
        self.infer_vars = InferVarTable()
        self.deferred_ctx = DeferredTypingContext()
        self.defines = DefinesTable()
        self.target = TargetDescriptor.macos_arm64()
        self.inliner = ApplyInlinerMemo()
        self.clean_non_symbolic_epoch = 0
        self.clean_non_symbolic_types = Set[TypeId]()
        self.clean_non_symbolic_pes = Set[ParamExprId]()
        self.clean_no_error_types = Set[TypeId]()
        self.clean_no_error_pes = Set[ParamExprId]()
        self.clean_no_quote_types = Set[TypeId]()
        self.clean_no_quote_pes = Set[ParamExprId]()
        self.verified_bounds_types = Set[TypeId]()
        self.cached_std_none_decl = DeclId.INVALID
        self.cached_std_never_decl = DeclId.INVALID
        self.strict_uneval_apply = False

    def __init__(
        out self,
        var defines: DefinesTable,
        var target: TargetDescriptor,
        max_steps: UInt64 = 1_000_000,
    ):
        var budget = EvalBudget.default_checker()
        budget.max_steps = max_steps
        self.eval_ctx = EvalContext(budget^, WhereAssumptionSet.empty())
        self.m4 = M4InferenceState()
        self.infer_vars = InferVarTable()
        self.deferred_ctx = DeferredTypingContext()
        self.defines = defines^
        self.target = target^
        self.inliner = ApplyInlinerMemo()
        self.clean_non_symbolic_epoch = 0
        self.clean_non_symbolic_types = Set[TypeId]()
        self.clean_non_symbolic_pes = Set[ParamExprId]()
        self.clean_no_error_types = Set[TypeId]()
        self.clean_no_error_pes = Set[ParamExprId]()
        self.clean_no_quote_types = Set[TypeId]()
        self.clean_no_quote_pes = Set[ParamExprId]()
        self.verified_bounds_types = Set[TypeId]()
        self.cached_std_none_decl = DeclId.INVALID
        self.cached_std_never_decl = DeclId.INVALID
        self.strict_uneval_apply = False

    def sync_erroneous_epoch(mut self, epoch: UInt64):
        if self.clean_non_symbolic_epoch != epoch:
            self.clean_non_symbolic_types.clear()
            self.clean_non_symbolic_pes.clear()
            self.verified_bounds_types.clear()
            self.clean_non_symbolic_epoch = epoch

    def begin_trial(mut self, mut diag: DiagnosticEngine) -> SolverTrialToken:
        var diag_mark = diag.checkpoint()
        var spec_tok = self.eval_ctx.begin_speculative_diags()
        var assump_guard = self.eval_ctx.push_assumption_scope()
        var def_cp = self.deferred_ctx.checkpoint()
        var iv_cp = self.infer_vars.checkpoint()
        var m4_cp = self.m4.checkpoint()
        return SolverTrialToken(
            diag_mark, spec_tok, assump_guard, def_cp, iv_cp, m4_cp
        )

    def commit_trial(
        mut self, tok: SolverTrialToken, mut diag: DiagnosticEngine
    ):
        self.eval_ctx.end_speculative_diags(tok.spec_tok, diag, commit=True)
        if len(self.eval_ctx.active_spec_stack) == 0:
            diag.commit_since(tok.diag_mark)
        self.eval_ctx.pop_assumption_scope(tok.assump_guard)
        self.m4.commit(tok.m4_cp)

    def rollback_trial(
        mut self, tok: SolverTrialToken, mut diag: DiagnosticEngine
    ):
        self.eval_ctx.discard_speculative_diags(tok.spec_tok, diag)
        self.eval_ctx.end_speculative_diags(tok.spec_tok, diag, commit=False)
        diag.rollback_speculative(tok.diag_mark)
        self.eval_ctx.pop_assumption_scope(tok.assump_guard)
        self.deferred_ctx.rollback(tok.def_cp)
        self.infer_vars.rollback(tok.iv_cp)
        self.m4.rollback(tok.m4_cp)

    def materialize_decl_sig(
        mut self,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        use_site: FileSpan,
    ) raises -> Optional[DiagId]:
        return materialize_and_finalize_decl_sig(
            dm, diag, decl, use_site, self.eval_ctx
        )

    def _resolve_std_none_decl(mut self, mut dm: DeclMaterializer) -> DeclId:
        if self.cached_std_none_decl.is_valid():
            return self.cached_std_none_decl
        if dm.arenas.std_symbols.meta.none_type_decl.is_valid():
            self.cached_std_none_decl = (
                dm.arenas.std_symbols.meta.none_type_decl
            )
            return self.cached_std_none_decl
        if not dm._prelude_scope.is_valid():
            return DeclId.INVALID
        var nsym = dm.arenas.interner.intern(
            StdSymbols.canonical_name(StdSymbolKind.none_type)
        )
        var hits = dm.arenas.scopes.lookup_local(dm._prelude_scope, nsym)
        for i in range(len(hits)):
            var hd = hits[i]
            for _ in range(8):
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.import_decl
                ):
                    if case .some(nd) = dm.import_resolved_target.get(hd):
                        hd = nd
                        continue
                break
            if (
                dm.arenas.decls.is_valid_id(hd)
                and dm.is_std_package_decl(hd)
                and dm.arenas.decls.get_entry(hd).kind == DeclKind.struct_decl
            ):
                self.cached_std_none_decl = hd
                return hd
        return DeclId.INVALID

    def _resolve_std_never_decl(mut self, mut dm: DeclMaterializer) -> DeclId:
        if self.cached_std_never_decl.is_valid():
            return self.cached_std_never_decl
        if dm.arenas.std_symbols.meta.never_decl.is_valid():
            self.cached_std_never_decl = dm.arenas.std_symbols.meta.never_decl
            return self.cached_std_never_decl
        if not dm._prelude_scope.is_valid():
            return DeclId.INVALID
        var nsym = dm.arenas.interner.intern(
            StdSymbols.canonical_name(StdSymbolKind.never)
        )
        var hits = dm.arenas.scopes.lookup_local(dm._prelude_scope, nsym)
        for i in range(len(hits)):
            var hd = hits[i]
            for _ in range(8):
                if (
                    dm.arenas.decls.is_valid_id(hd)
                    and dm.arenas.decls.get_entry(hd).kind
                    == DeclKind.import_decl
                ):
                    if case .some(nd) = dm.import_resolved_target.get(hd):
                        hd = nd
                        continue
                break
            if (
                dm.arenas.decls.is_valid_id(hd)
                and (
                    dm.is_std_package_decl(hd)
                    or dm.arenas.decls.get_entry(hd).source_kind
                    == DeclOriginSource.mojoc_bytecode
                )
                and dm.arenas.decls.get_entry(hd).kind == DeclKind.struct_decl
            ):
                self.cached_std_never_decl = hd
                return hd
        return DeclId.INVALID

    def unify_is_never(
        mut self, mut dm: DeclMaterializer, err_tid: TypeId
    ) -> Bool:
        """MOCO-4470: returns True iff `err_tid` is canonically `Never` or unifies
        with `Never` under active `WhereAssumptionSet` equalities (e.g. `where E == Never`).
        """
        if not err_tid.is_valid():
            return False
        if _is_never_type_dm(dm, err_tid):
            return True
        if self.eval_ctx.assumptions.has_assumptions():
            var never_tid = dm.arenas.types.intern(TypeKind.never_type())
            if self.unify(dm, err_tid, never_tid):
                return True
            var std_never_d = self._resolve_std_never_decl(dm)
            if std_never_d.is_valid():
                var std_never_tid = dm.arenas.types.intern(
                    TypeKind.struct_type(std_never_d, SliceSpan.EMPTY)
                )
                if self.unify(dm, err_tid, std_never_tid):
                    return True
        return False

    def unify(
        mut self, mut dm: DeclMaterializer, lhs: TypeId, rhs: TypeId
    ) -> Bool:
        var std_none_decl = self._resolve_std_none_decl(dm)
        if unify_types(
            self.m4,
            self.eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            lhs,
            rhs,
            std_none_decl,
        ):
            return True
        if _is_std_none_type_pair(dm, lhs, rhs):
            return True
        if _is_std_dtype_type_pair(dm, lhs, rhs):
            return True
        var cl = _canonicalize_simd_in_type_deep(dm, lhs)
        var cr = _canonicalize_simd_in_type_deep(dm, rhs)
        if cl != lhs or cr != rhs:
            if unify_types(
                self.m4,
                self.eval_ctx,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.origins,
                cl,
                cr,
                std_none_decl,
            ):
                return True
        var cla = dm.arenas.types.resolve_canonical(cl)
        var cra = dm.arenas.types.resolve_canonical(cr)
        if (
            cla.is_valid()
            and cra.is_valid()
            and Int(cla.raw) < Int(dm.arenas.types.count())
            and Int(cra.raw) < Int(dm.arenas.types.count())
        ):
            var ka_o = dm.arenas.types.get(cla).kind
            var ke_o = dm.arenas.types.get(cra).kind
            match (ka_o, ke_o):
                case (.mlir_opaque_type(sa), .mlir_opaque_type(se)):
                    var ss_a = dm.arenas.interner.resolve_ref(sa)
                    var ss_e = dm.arenas.interner.resolve_ref(se)
                    if opaque_mlir_types_compatible(ss_a, ss_e):
                        return True
                case _:
                    pass
        return False


def _split_mlir_angle_args(inner: StringSpan) -> List[String]:
    """Splits top-level comma-separated arguments inside an MLIR `<...>` type.
    """
    var out = List[String]()
    var n = inner.byte_length()
    var angle_d = 0
    var bracket_d = 0
    var paren_d = 0
    var start = 0
    for i in range(n):
        var b = inner.as_bytes()[i]
        if b == UInt8(ord("<")):
            angle_d += 1
        elif b == UInt8(ord(">")) and angle_d > 0:
            angle_d -= 1
        elif b == UInt8(ord("[")):
            bracket_d += 1
        elif b == UInt8(ord("]")) and bracket_d > 0:
            bracket_d -= 1
        elif b == UInt8(ord("(")):
            paren_d += 1
        elif b == UInt8(ord(")")) and paren_d > 0:
            paren_d -= 1
        elif (
            b == UInt8(ord(","))
            and angle_d == 0
            and bracket_d == 0
            and paren_d == 0
        ):
            out.append(String(inner[byte=start:i].strip()))
            start = i + 1
    if start <= n:
        var tail = String(inner[byte=start:n].strip())
        if tail.byte_length() > 0 or len(out) > 0:
            out.append(tail^)
    return out^


def _parse_opaque_mlir_kind_and_args(
    s: StringSpan,
) -> Tuple[UInt8, List[String]]:
    """Parses supported opaque MLIR types into `(kind_tag, normalized_args)`.
    Tags: 1=simd/scalar (`[width, dtype]`), 2=pointer (`[elem, addr_space]`),
    3=lit.ref (`[elem, ...]`), 0=unknown/unstructured.
    """
    var n = s.byte_length()
    if n < 2 or s.as_bytes()[n - 1] != UInt8(ord(">")):
        return (UInt8(0), List[String]())
    if s.startswith("!kgen.simd<"):
        var args = _split_mlir_angle_args(s[byte = 11 : n - 1])
        return (UInt8(1) if len(args) == 2 else UInt8(0), args^)
    if s.startswith("!pop.simd<"):
        var args = _split_mlir_angle_args(s[byte = 10 : n - 1])
        return (UInt8(1) if len(args) == 2 else UInt8(0), args^)
    if s.startswith("!kgen.scalar<"):
        var dt = String(s[byte = 13 : n - 1].strip())
        var args: List[String] = [String("1"), dt^]
        return (UInt8(1), args^)
    if s.startswith("!pop.scalar<"):
        var dt = String(s[byte = 12 : n - 1].strip())
        var args: List[String] = [String("1"), dt^]
        return (UInt8(1), args^)
    if s.startswith("!kgen.pointer<"):
        var args = _split_mlir_angle_args(s[byte = 14 : n - 1])
        if len(args) == 1:
            args.append(String("0"))
        return (UInt8(2) if len(args) == 2 else UInt8(0), args^)
    if s.startswith("!lit.ref<"):
        var args = _split_mlir_angle_args(s[byte = 9 : n - 1])
        return (UInt8(3) if len(args) >= 1 else UInt8(0), args^)
    return (UInt8(0), List[String]())


def opaque_mlir_types_compatible(ss_a: StringSpan, ss_e: StringSpan) -> Bool:
    """Structural equality for MLIR opaque type strings without blind `<expr>` wildcards.

    Allows `<expr>` ONLY in a single dynamic parameter slot while requiring
    identical MLIR kind, arity, and exact equality on every concrete argument slot.
    """
    if ss_a == ss_e:
        return True
    var pa = _parse_opaque_mlir_kind_and_args(ss_a)
    var pe = _parse_opaque_mlir_kind_and_args(ss_e)
    if pa[0] == 0 or pa[0] != pe[0] or len(pa[1]) != len(pe[1]):
        return False
    for i in range(len(pa[1])):
        var aa = pa[1][i]
        var ae = pe[1][i]
        if aa == ae:
            continue
        if aa == "<expr>" or ae == "<expr>":
            continue
        return False
    return True


def _is_std_none_or_none_ir_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var c = dm.arenas.types.resolve_canonical(tid)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(c).kind:
        case .none_type():
            return True
        case .struct_type(sd_raw, pspan):
            if not pspan.is_empty():
                return False
            var sd = sd_raw
            for _ in range(8):
                if (
                    dm.arenas.decls.is_valid_id(sd)
                    and dm.arenas.decls.get_entry(sd).kind
                    == DeclKind.import_decl
                ):
                    if case .some(nd) = dm.import_resolved_target.get(sd):
                        sd = nd
                        continue
                break
            return dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.none_type)
        case _:
            return False


def _is_std_none_type_pair(
    dm: DeclMaterializer, lhs: TypeId, rhs: TypeId
) -> Bool:
    return _is_std_none_or_none_ir_type(
        dm, lhs
    ) and _is_std_none_or_none_ir_type(dm, rhs)


def _is_std_dtype_or_dtype_ir_type(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .dtype_type():
            return True
        case .struct_type(sd_raw, _):
            var sd = sd_raw
            for _ in range(8):
                if not dm.arenas.decls.is_valid_id(sd):
                    break
                if dm.arenas.decls.get_entry(sd).kind != DeclKind.import_decl:
                    break
                if case .some(td) = dm.import_resolved_target.get(sd):
                    sd = td
                else:
                    break
            return dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.dtype)
        case _:
            return False


def _is_std_dtype_type_pair(
    dm: DeclMaterializer, lhs: TypeId, rhs: TypeId
) -> Bool:
    return _is_std_dtype_or_dtype_ir_type(
        dm, lhs
    ) and _is_std_dtype_or_dtype_ir_type(dm, rhs)


def _is_dtype_param_expr(dm: DeclMaterializer, pe: ParamExprId) -> Bool:
    if not pe.is_valid() or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes):
        return False
    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
        case .value(.dtype_val(_)):
            return True
        case .param_decl_ref(_, t1) | .param_index_ref(_, _, t1):
            if t1.is_valid():
                var tc = dm.arenas.types.resolve_canonical(t1)
                if tc.is_valid() and Int(tc.raw) < Int(dm.arenas.types.count()):
                    if case .dtype_type() = dm.arenas.types.get(tc).kind:
                        return True
        case _:
            pass
    return False


def _normalize_simd_param_expr_for_unify(
    mut dm: DeclMaterializer,
    pe: ParamExprId,
    depth: Int = 0,
    strip_casts: Bool = True,
) -> ParamExprId:
    """Canonicalizes `upcast`/`downcast`/`rebind`/1-field `DType`/`SIMDLength`
    `struct_val` wrappers to `dtype_val(k)` / `int_val(n, index)` so
    `SIMD[DType.int, 1]` and `Scalar[DType.int]` unify identically across Phase 2/3/4.
    """
    if depth >= 8:
        return pe
    var cur = pe
    for _ in range(12):
        if not cur.is_valid() or Int(cur.raw) >= len(
            dm.arenas.param_exprs.nodes
        ):
            return cur
        var nxt = cur
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .upcast(inner, _) | .downcast(inner, _):
                if strip_casts:
                    nxt = inner
            case .value(.symbolic_param_expr(inner)):
                nxt = inner
            case .value(.generator_val(gd_r, gt_r)):
                var gd_u = gd_r
                for _ in range(8):
                    if (
                        dm.arenas.decls.is_valid_id(gd_u)
                        and dm.arenas.decls.get_entry(gd_u).kind
                        == DeclKind.import_decl
                    ):
                        if case .some(gd_t) = dm.import_resolved_target.get(
                            gd_u
                        ):
                            gd_u = gd_t
                            continue
                    break
                if gd_u != gd_r:
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.generator_val(gd_u, gt_r))
                    )
            case .value(.dtype_val(dv)):
                return dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.dtype_val(dv))
                )
            case .value(.int_val(iv, _)):
                var idx_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
                return dm.arenas.param_exprs.make_int(iv, idx_t)
            case .value(.struct_val(sv_tid, fspan)):
                var sv_tid_c = dm.arenas.types.resolve_canonical(sv_tid)
                var sv_is_ct = False
                var sv_unwrap_scalar = not sv_tid_c.is_valid()
                if sv_tid_c.is_valid() and Int(sv_tid_c.raw) < Int(
                    dm.arenas.types.count()
                ):
                    match dm.arenas.types.get(sv_tid_c).kind:
                        case .dtype_type() | .mlir_index_type() | .mlir_int_type(
                            _, _
                        ) | .simd_type(
                            _, _
                        ):
                            sv_unwrap_scalar = True
                        case .struct_type(sv_sd_r, _):
                            var sv_sdu = sv_sd_r
                            if (
                                dm.arenas.decls.is_valid_id(sv_sdu)
                                and dm.arenas.decls.get_entry(sv_sdu).kind
                                == DeclKind.import_decl
                            ):
                                if case .some(sv_t) = (
                                    dm.import_resolved_target.get(sv_sdu)
                                ):
                                    sv_sdu = sv_t
                            var sv_k = dm.arenas.std_symbols.kind_of_decl(
                                sv_sdu
                            )
                            if sv_k == StdSymbolKind.compilation_target:
                                sv_is_ct = True
                            elif (
                                sv_k == StdSymbolKind.dtype
                                or sv_k == StdSymbolKind.int_type
                                or sv_k == StdSymbolKind.uint_type
                                or sv_k == StdSymbolKind.simd_length
                                or sv_k == StdSymbolKind.simd
                                or sv_k == StdSymbolKind.scalar
                            ):
                                sv_unwrap_scalar = True
                        case _:
                            pass
                if sv_is_ct:
                    if fspan.count != 0:
                        return dm.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.struct_val(sv_tid_c, SliceSpan.EMPTY)
                            )
                        )
                elif sv_unwrap_scalar and fspan.count == 1:
                    var fargs = dm.arenas.param_exprs._snapshot_args(fspan)
                    if len(fargs) == 1 and fargs[0].is_valid():
                        nxt = fargs[0]
            case .param_op(op, args, _):
                if op == ParamOpCode.rebind and args.count == 1:
                    var av = dm.arenas.param_exprs._snapshot_args(args)
                    if len(av) == 1 and av[0].is_valid():
                        nxt = av[0]
                elif op == ParamOpCode.current_target:
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.target_val(0))
                    )
            case .bind_params(bp_in, bm_sp, bv_sp):
                var bp_in_c = bp_in
                var bm_sp_c = bm_sp
                var bv_sp_c = bv_sp
                var bp_norm = _normalize_simd_param_expr_for_unify(
                    dm, bp_in_c, depth + 1, strip_casts
                )
                var bv_changed = bp_norm != bp_in_c
                var bv_snap = dm.arenas.param_exprs._snapshot_args(bv_sp_c)
                var bv_new = List[ParamExprId](capacity=len(bv_snap))
                for bvi in range(len(bv_snap)):
                    var bvn = _normalize_simd_param_expr_for_unify(
                        dm, bv_snap[bvi], depth + 1, strip_casts
                    )
                    if bvn != bv_snap[bvi]:
                        bv_changed = True
                    bv_new.append(bvn)
                if bv_changed:
                    var new_bv_sp = (
                        dm.arenas.param_exprs.push_args(ImmSpan(bv_new)) if len(
                            bv_new
                        )
                        > 0 else SliceSpan.EMPTY
                    )
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.bind_params(bp_norm, bm_sp_c, new_bv_sp)
                    )
            case .apply(fn_a, args_a, apply_rt):
                if apply_rt.is_valid() and Int(apply_rt.raw) < Int(
                    dm.arenas.types.count()
                ):
                    var art_c = dm.arenas.types.resolve_canonical(apply_rt)
                    if art_c.is_valid() and Int(art_c.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(art_sd, art_psp) = (
                            dm.arenas.types.get(art_c).kind
                        ):
                            if not art_psp.is_empty():
                                var art_sdu = art_sd
                                if (
                                    dm.arenas.decls.is_valid_id(art_sdu)
                                    and dm.arenas.decls.get_entry(art_sdu).kind
                                    == DeclKind.import_decl
                                ):
                                    if case .some(art_t) = (
                                        dm.import_resolved_target.get(art_sdu)
                                    ):
                                        art_sdu = art_t
                                if dm.arenas.std_symbols.is_kind(
                                    art_sdu, StdSymbolKind.compilation_target
                                ):
                                    var art_p0 = (
                                        dm.arenas.types.param_slice_view(
                                            art_psp
                                        )[0]
                                    )
                                    if art_p0.is_valid():
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.struct_val(
                                                    art_c, SliceSpan.EMPTY
                                                )
                                            )
                                        )
                                    if (
                                        args_a.is_empty()
                                        and fn_a.is_valid()
                                        and Int(fn_a.raw)
                                        < len(dm.arenas.param_exprs.nodes)
                                    ):
                                        var ct_fnd = DeclId.INVALID
                                        match dm.arenas.param_exprs.nodes[
                                            Int(fn_a.raw)
                                        ]:
                                            case .param_decl_ref(f_pd_ct, _):
                                                ct_fnd = f_pd_ct
                                            case .value(
                                                .generator_val(f_gd_ct, _)
                                            ):
                                                ct_fnd = f_gd_ct
                                            case _:
                                                pass
                                        for _ in range(8):
                                            if (
                                                dm.arenas.decls.is_valid_id(
                                                    ct_fnd
                                                )
                                                and dm.arenas.decls.get_entry(
                                                    ct_fnd
                                                ).kind
                                                == DeclKind.import_decl
                                            ):
                                                if case .some(ct_fnt) = (
                                                    dm.import_resolved_target.get(
                                                        ct_fnd
                                                    )
                                                ):
                                                    ct_fnd = ct_fnt
                                                    continue
                                            break
                                        if dm.arenas.decls.is_valid_id(
                                            ct_fnd
                                        ) and dm.arenas.decls.has_signature(
                                            ct_fnd
                                        ):
                                            var ct_fsig_t = dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    ct_fnd
                                                ).type_id
                                            )
                                            var ct_frt = TypeId.INVALID
                                            if ct_fsig_t.is_valid() and Int(
                                                ct_fsig_t.raw
                                            ) < Int(dm.arenas.types.count()):
                                                match dm.arenas.types.get(
                                                    ct_fsig_t
                                                ).kind:
                                                    case .fn_type(
                                                        _, _, r_ct, _
                                                    ):
                                                        ct_frt = r_ct
                                                    case .generator_type(
                                                        _, r_ct, _
                                                    ):
                                                        ct_frt = r_ct
                                                    case _:
                                                        pass
                                            var ct_frt_c = dm.arenas.types.resolve_canonical(
                                                ct_frt
                                            )
                                            if ct_frt_c.is_valid() and Int(
                                                ct_frt_c.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .struct_type(
                                                    _, frt_psp
                                                ) = dm.arenas.types.get(
                                                    ct_frt_c
                                                ).kind:
                                                    if not frt_psp.is_empty():
                                                        var frt_p0 = dm.arenas.types.param_slice_view(
                                                            frt_psp
                                                        )[
                                                            0
                                                        ]
                                                        if frt_p0.is_valid():
                                                            return dm.arenas.param_exprs.intern(
                                                                ParamExprNode.value(
                                                                    PValue.struct_val(
                                                                        ct_frt_c,
                                                                        SliceSpan.EMPTY,
                                                                    )
                                                                )
                                                            )
                if (
                    args_a.is_empty()
                    and fn_a.is_valid()
                    and Int(fn_a.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    var fn_ad = DeclId.INVALID
                    match dm.arenas.param_exprs.nodes[Int(fn_a.raw)]:
                        case .param_decl_ref(f_pd, _):
                            fn_ad = f_pd
                        case .value(.generator_val(f_gd, _)):
                            fn_ad = f_gd
                        case _:
                            pass
                    if fn_ad.is_valid():
                        if (
                            dm.arenas.decls.is_valid_id(fn_ad)
                            and dm.arenas.decls.get_entry(fn_ad).kind
                            == DeclKind.import_decl
                        ):
                            if case .some(fn_ad2) = (
                                dm.import_resolved_target.get(fn_ad)
                            ):
                                fn_ad = fn_ad2
                        if dm.arenas.decls.is_valid_id(
                            fn_ad
                        ) and dm.is_std_package_decl(fn_ad):
                            if (
                                dm.arenas.interner.resolve_ref(
                                    dm.arenas.decls.get_entry(fn_ad).name_sym
                                )
                                == "_current_target"
                            ):
                                return dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(PValue.target_val(0))
                                )
                var fn_a_c = fn_a
                var args_a_c = args_a
                var apply_rt_c = apply_rt
                if (
                    args_a_c.count == 1
                    and fn_a_c.is_valid()
                    and Int(fn_a_c.raw) < len(dm.arenas.param_exprs.nodes)
                ):
                    var int_ctor_d = DeclId.INVALID
                    match dm.arenas.param_exprs.nodes[Int(fn_a_c.raw)]:
                        case .param_decl_ref(f_pd_i, _):
                            int_ctor_d = f_pd_i
                        case .value(.generator_val(f_gd_i, _)):
                            int_ctor_d = f_gd_i
                        case _:
                            pass
                    if dm.arenas.decls.is_valid_id(int_ctor_d):
                        for _ in range(8):
                            if (
                                dm.arenas.decls.is_valid_id(int_ctor_d)
                                and dm.arenas.decls.get_entry(int_ctor_d).kind
                                == DeclKind.import_decl
                            ):
                                if case .some(ic_t) = (
                                    dm.import_resolved_target.get(int_ctor_d)
                                ):
                                    int_ctor_d = ic_t
                                    continue
                            break
                        var ic_e = dm.arenas.decls.get_entry(int_ctor_d).copy()
                        var is_int_cast = (
                            ic_e.kind == DeclKind.struct_decl
                            or ic_e.kind == DeclKind.alias_decl
                        ) and (
                            dm.arenas.std_symbols.is_kind(
                                int_ctor_d, StdSymbolKind.int_type
                            )
                            or (
                                dm.is_std_package_decl(int_ctor_d)
                                and dm.arenas.interner.resolve_ref(
                                    ic_e.name_sym
                                )
                                == StdSymbols.canonical_name(
                                    StdSymbolKind.int_type
                                )
                            )
                        )
                        if (
                            not is_int_cast
                            and ic_e.kind == DeclKind.fn_decl
                            and ic_e.name_sym == StringInterner.SYM_INIT
                            and dm.arenas.decls.is_valid_id(ic_e.parent_decl)
                        ):
                            var ic_par = ic_e.parent_decl
                            if (
                                dm.arenas.decls.get_entry(ic_par).kind
                                == DeclKind.import_decl
                            ):
                                if case .some(ic_pt) = (
                                    dm.import_resolved_target.get(ic_par)
                                ):
                                    ic_par = ic_pt
                            if dm.arenas.std_symbols.is_kind(
                                ic_par, StdSymbolKind.int_type
                            ):
                                is_int_cast = True
                        if is_int_cast:
                            var ic_args = dm.arenas.param_exprs._snapshot_args(
                                args_a_c
                            )
                            if len(ic_args) == 1 and ic_args[0].is_valid():
                                nxt = ic_args[0]
                                if nxt != cur:
                                    cur = nxt
                                    continue
                var fn_norm = _normalize_simd_param_expr_for_unify(
                    dm, fn_a_c, depth + 1, strip_casts
                )
                var args_norm_changed = fn_norm != fn_a_c
                var a_snap = dm.arenas.param_exprs._snapshot_args(args_a_c)
                var a_new = List[ParamExprId](capacity=len(a_snap))
                for ai_n in range(len(a_snap)):
                    var an = _normalize_simd_param_expr_for_unify(
                        dm, a_snap[ai_n], depth + 1, strip_casts
                    )
                    if an != a_snap[ai_n]:
                        args_norm_changed = True
                    a_new.append(an)
                if args_norm_changed:
                    var new_a_sp = (
                        dm.arenas.param_exprs.push_args(ImmSpan(a_new)) if len(
                            a_new
                        )
                        > 0 else SliceSpan.EMPTY
                    )
                    return dm.arenas.param_exprs.intern(
                        ParamExprNode.apply(fn_norm, new_a_sp, apply_rt_c)
                    )
            case .struct_extract(base, fidx, _):
                if fidx == 0 and base.is_valid():
                    nxt = base
            case .struct_extract_named(base, sym, _):
                var base_c = base
                var sym_c = sym
                var nm_e = dm.arenas.interner.resolve_ref(sym_c)
                if (nm_e == "_mlir_value" or nm_e == "_value") and (
                    base_c.is_valid()
                ):
                    nxt = base_c
                elif base_c.is_valid():
                    var bn = _normalize_simd_param_expr_for_unify(
                        dm, base_c, depth + 1
                    )
                    if bn.is_valid() and Int(bn.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        var b_pd = DeclId.INVALID
                        match dm.arenas.param_exprs.nodes[Int(bn.raw)]:
                            case .value(.type_val(btv)) | .type_param(btv, _):
                                var btc = dm.arenas.types.resolve_canonical(btv)
                                if btc.is_valid() and Int(btc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(btc).kind:
                                        case .param_decl_type(pd_b):
                                            b_pd = pd_b
                                            if nm_e == "length":
                                                var pd_bu = pd_b
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        pd_bu
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        pd_bu
                                                    ).kind
                                                    == DeclKind.import_decl
                                                ):
                                                    if case .some(pd_bt) = (
                                                        dm.import_resolved_target.get(
                                                            pd_bu
                                                        )
                                                    ):
                                                        pd_bu = pd_bt
                                                var is_tl_pd = (
                                                    pd_bu
                                                    in dm.variadic_param_decls
                                                )
                                                if (
                                                    not is_tl_pd
                                                    and dm.arenas.decls.is_valid_id(
                                                        pd_bu
                                                    )
                                                    and dm.arenas.decls.has_signature(
                                                        pd_bu
                                                    )
                                                ):
                                                    var pbt_c = dm.arenas.types.resolve_canonical(
                                                        dm.arenas.decls.get_signature(
                                                            pd_bu
                                                        ).type_id
                                                    )
                                                    if pbt_c.is_valid() and Int(
                                                        pbt_c.raw
                                                    ) < Int(
                                                        dm.arenas.types.count()
                                                    ):
                                                        match dm.arenas.types.get(
                                                            pbt_c
                                                        ).kind:
                                                            case .param_list_type(
                                                                _
                                                            ):
                                                                is_tl_pd = True
                                                            case .struct_type(
                                                                tl_sd_r2, _
                                                            ):
                                                                var tl_sdu2 = (
                                                                    tl_sd_r2
                                                                )
                                                                if (
                                                                    dm.arenas.decls.is_valid_id(
                                                                        tl_sdu2
                                                                    )
                                                                    and dm.arenas.decls.get_entry(
                                                                        tl_sdu2
                                                                    ).kind
                                                                    == DeclKind.import_decl
                                                                ):
                                                                    if case .some(
                                                                        tl_t2
                                                                    ) = dm.import_resolved_target.get(
                                                                        tl_sdu2
                                                                    ):
                                                                        tl_sdu2 = tl_t2
                                                                var tl_k2 = dm.arenas.std_symbols.kind_of_decl(
                                                                    tl_sdu2
                                                                )
                                                                if (
                                                                    tl_k2
                                                                    == StdSymbolKind.type_list
                                                                    or tl_k2
                                                                    == StdSymbolKind.parameter_list
                                                                    or tl_k2
                                                                    == StdSymbolKind.variadic_list
                                                                ):
                                                                    is_tl_pd = (
                                                                        True
                                                                    )
                                                            case _:
                                                                pass
                                                if is_tl_pd:
                                                    var pd_ref_tl = dm.arenas.param_exprs.intern(
                                                        ParamExprNode.param_decl_ref(
                                                            pd_bu,
                                                            dm.arenas.types.type_type(),
                                                        )
                                                    )
                                                    return dm.arenas.param_exprs.intern(
                                                        ParamExprNode.param_list_size(
                                                            pd_ref_tl
                                                        )
                                                    )
                                        case .param_list_type(_):
                                            if nm_e == "length":
                                                return dm.arenas.param_exprs.intern(
                                                    ParamExprNode.param_list_size(
                                                        bn
                                                    )
                                                )
                                        case .simd_type(s_dt, s_sz):
                                            if (
                                                nm_e == "dtype"
                                                and s_dt.is_valid()
                                            ):
                                                nxt = s_dt
                                            elif (
                                                nm_e == "size"
                                                or nm_e == "length"
                                            ) and s_sz.is_valid():
                                                nxt = s_sz
                                        case .struct_type(s_sd_r, s_psp):
                                            if (
                                                nm_e == "dtype"
                                                or nm_e == "size"
                                                or nm_e == "length"
                                            ) and s_psp.count >= 2:
                                                var s_sdu = s_sd_r
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        s_sdu
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        s_sdu
                                                    ).kind
                                                    == DeclKind.import_decl
                                                ):
                                                    if case .some(
                                                        s_tgt
                                                    ) = dm.import_resolved_target.get(
                                                        s_sdu
                                                    ):
                                                        s_sdu = s_tgt
                                                if dm.arenas.std_symbols.is_kind(
                                                    s_sdu, StdSymbolKind.simd
                                                ):
                                                    var spv = dm.arenas.types.param_slice_view(
                                                        s_psp
                                                    )
                                                    var cand_pe = (
                                                        spv[0] if nm_e
                                                        == "dtype" else spv[1]
                                                    )
                                                    if cand_pe.is_valid():
                                                        nxt = cand_pe
                                        case _:
                                            pass
                            case .param_decl_ref(pd_b, pt_b):
                                b_pd = pd_b
                                if nm_e == "length" and pt_b.is_valid():
                                    var pt_bc = (
                                        dm.arenas.types.resolve_canonical(pt_b)
                                    )
                                    var is_tl_b = False
                                    if pt_bc.is_valid() and Int(
                                        pt_bc.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(pt_bc).kind:
                                            case .param_list_type(_):
                                                is_tl_b = True
                                            case .struct_type(tl_sd_r, _):
                                                var tl_sdu = tl_sd_r
                                                if (
                                                    dm.arenas.decls.is_valid_id(
                                                        tl_sdu
                                                    )
                                                    and dm.arenas.decls.get_entry(
                                                        tl_sdu
                                                    ).kind
                                                    == DeclKind.import_decl
                                                ):
                                                    if case .some(tl_t) = (
                                                        dm.import_resolved_target.get(
                                                            tl_sdu
                                                        )
                                                    ):
                                                        tl_sdu = tl_t
                                                var tl_k = dm.arenas.std_symbols.kind_of_decl(
                                                    tl_sdu
                                                )
                                                if (
                                                    tl_k
                                                    == StdSymbolKind.type_list
                                                    or tl_k
                                                    == StdSymbolKind.parameter_list
                                                    or tl_k
                                                    == StdSymbolKind.variadic_list
                                                ):
                                                    is_tl_b = True
                                            case _:
                                                pass
                                    if is_tl_b:
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.param_list_size(bn)
                                        )
                            case _:
                                pass
                        if b_pd.is_valid():
                            var tt_b = dm.arenas.types.type_type()
                            var dt_b = dm.arenas.types.intern(
                                TypeKind.dtype_type()
                            )
                            var b_ref = dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(b_pd, tt_b)
                            )
                            var canon_se = dm.arenas.param_exprs.intern(
                                ParamExprNode.struct_extract_named(
                                    b_ref, sym_c, dt_b
                                )
                            )
                            if canon_se != cur:
                                return canon_se
            case .value(.type_val(tv_tp)) | .type_param(tv_tp, _):
                var tvc = dm.arenas.types.resolve_canonical(tv_tp)
                if tvc.is_valid() and Int(tvc.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .type_projection(bt_tp, md_tp, pe_tp) = (
                        dm.arenas.types.get(tvc).kind
                    ):
                        var bt_tp_c = bt_tp
                        var md_tp_c = md_tp
                        var pe_tp_c = pe_tp
                        if pe_tp_c.is_valid():
                            nxt = pe_tp_c
                        elif dm.arenas.decls.is_valid_id(md_tp_c):
                            var btc_tp = dm.arenas.types.resolve_canonical(
                                bt_tp_c
                            )
                            var handled_pd_tp = False
                            if btc_tp.is_valid() and Int(btc_tp.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .param_decl_type(pd_tp) = (
                                    dm.arenas.types.get(btc_tp).kind
                                ):
                                    var pd_tp_c = pd_tp
                                    var msym_tp = dm.arenas.decls.get_entry(
                                        md_tp_c
                                    ).name_sym
                                    var tt_tp = dm.arenas.types.type_type()
                                    var dt_tp = dm.arenas.types.intern(
                                        TypeKind.dtype_type()
                                    )
                                    var b_ref_tp = dm.arenas.param_exprs.intern(
                                        ParamExprNode.param_decl_ref(
                                            pd_tp_c, tt_tp
                                        )
                                    )
                                    nxt = dm.arenas.param_exprs.intern(
                                        ParamExprNode.struct_extract_named(
                                            b_ref_tp,
                                            msym_tp,
                                            dt_tp,
                                        )
                                    )
                                    handled_pd_tp = True
                            if not handled_pd_tp:
                                var tp_mdu = md_tp_c
                                if (
                                    dm.arenas.decls.get_entry(tp_mdu).kind
                                    == DeclKind.import_decl
                                ):
                                    if case .some(tp_mt) = (
                                        dm.import_resolved_target.get(tp_mdu)
                                    ):
                                        tp_mdu = tp_mt
                                if dm.arenas.decls.get_entry(
                                    tp_mdu
                                ).kind == DeclKind.alias_decl and dm.arenas.decls.has_signature(
                                    tp_mdu
                                ):
                                    var tp_st = (
                                        dm.arenas.types.resolve_canonical(
                                            dm.arenas.decls.get_signature(
                                                tp_mdu
                                            ).type_id
                                        )
                                    )
                                    var is_val_alias_tp = False
                                    if tp_st.is_valid() and Int(
                                        tp_st.raw
                                    ) < Int(dm.arenas.types.count()):
                                        match dm.arenas.types.get(tp_st).kind:
                                            case (
                                                .meta_type(_)
                                                | .type_type()
                                                | .trait_type(_)
                                                | .trait_intersection(_)
                                                | .some_trait(_)
                                                | .generator_type(_, _, _)
                                            ):
                                                pass
                                            case _:
                                                is_val_alias_tp = True
                                    if is_val_alias_tp:
                                        return dm.arenas.param_exprs.intern(
                                            ParamExprNode.param_decl_ref(
                                                tp_mdu, tp_st
                                            )
                                        )
            case .param_decl_ref(pd_n, pt_n):
                var pdu = pd_n
                for _ in range(8):
                    if (
                        dm.arenas.decls.is_valid_id(pdu)
                        and dm.arenas.decls.get_entry(pdu).kind
                        == DeclKind.import_decl
                    ):
                        if case .some(nd) = dm.import_resolved_target.get(pdu):
                            pdu = nd
                            continue
                    break
                if (
                    dm.arenas.decls.is_valid_id(pdu)
                    and dm.arenas.decls.get_entry(pdu).kind
                    == DeclKind.alias_decl
                    and dm.arenas.decls.has_body(pdu)
                ):
                    if case .some(cv_n) = dm.arenas.decls.get_body(
                        pdu
                    ).comptime_value:
                        nxt = dm.arenas.param_exprs.intern(
                            ParamExprNode.value(cv_n)
                        )
                elif pdu != pd_n:
                    nxt = dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(pdu, pt_n)
                    )
            case .get_witness(base_w, _, md_w, _):
                var base_w_in = base_w
                var md_wc = md_w
                var base_wc = _normalize_simd_param_expr_for_unify(
                    dm, base_w_in, depth + 1
                )
                var bt_w = TypeId.INVALID
                var sym_pd_w = DeclId.INVALID
                if base_wc.is_valid() and Int(base_wc.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(base_wc.raw)]:
                        case .value(.type_val(tv_w)) | .value(
                            .singleton_val(tv_w)
                        ) | .value(.struct_val(tv_w, _)) | .type_param(tv_w, _):
                            bt_w = tv_w
                        case .param_decl_ref(pd_gw, _):
                            sym_pd_w = pd_gw
                        case _:
                            pass
                if not sym_pd_w.is_valid() and bt_w.is_valid():
                    var btc_sym = dm.arenas.types.resolve_canonical(bt_w)
                    if btc_sym.is_valid() and Int(btc_sym.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .param_decl_type(pd_gw2) = dm.arenas.types.get(
                            btc_sym
                        ).kind:
                            sym_pd_w = pd_gw2
                if sym_pd_w.is_valid() and dm.arenas.decls.is_valid_id(md_wc):
                    var msym_gw = dm.arenas.decls.get_entry(md_wc).name_sym
                    var tt_gw = dm.arenas.types.type_type()
                    var dt_gw = dm.arenas.types.intern(TypeKind.dtype_type())
                    var b_ref_gw = dm.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(sym_pd_w, tt_gw)
                    )
                    nxt = dm.arenas.param_exprs.intern(
                        ParamExprNode.struct_extract_named(
                            b_ref_gw,
                            msym_gw,
                            dt_gw,
                        )
                    )
                elif bt_w.is_valid() and dm.arenas.decls.is_valid_id(md_wc):
                    var btc_w = dm.arenas.types.resolve_canonical(bt_w)
                    if btc_w.is_valid() and Int(btc_w.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(
                            sd_wr, psp_w
                        ) = dm.arenas.types.get(btc_w).kind:
                            var sd_w = sd_wr
                            var psp_wc = psp_w
                            for _ in range(8):
                                if (
                                    dm.arenas.decls.is_valid_id(sd_w)
                                    and dm.arenas.decls.get_entry(sd_w).kind
                                    == DeclKind.import_decl
                                ):
                                    if case .some(nd_w) = (
                                        dm.import_resolved_target.get(sd_w)
                                    ):
                                        sd_w = nd_w
                                    else:
                                        break
                                else:
                                    break
                            var msym_w = dm.arenas.decls.get_entry(
                                md_wc
                            ).name_sym
                            if dm.arenas.decls.is_valid_id(
                                sd_w
                            ) and dm.arenas.decls.has_signature(sd_w):
                                var msc_w = dm.arenas.decls.get_signature(
                                    sd_w
                                ).members_scope
                                if msc_w.is_valid():
                                    var mhits_w = dm.arenas.scopes.lookup_local(
                                        msc_w, msym_w
                                    )
                                    for hi_w in range(len(mhits_w)):
                                        var hm_w = mhits_w[hi_w]
                                        if (
                                            dm.arenas.decls.is_valid_id(hm_w)
                                            and dm.arenas.decls.get_entry(
                                                hm_w
                                            ).kind
                                            == DeclKind.alias_decl
                                            and dm.arenas.decls.has_body(hm_w)
                                        ):
                                            if case .some(wcv_n) = (
                                                dm.arenas.decls.get_body(
                                                    hm_w
                                                ).comptime_value
                                            ):
                                                var wpe_n = dm.arenas.param_exprs.intern(
                                                    ParamExprNode.value(wcv_n)
                                                )
                                                var wpe_u = _normalize_simd_param_expr_for_unify(
                                                    dm, wpe_n, depth + 1
                                                )
                                                if (
                                                    wpe_u.is_valid()
                                                    and Int(wpe_u.raw)
                                                    < len(
                                                        dm.arenas.param_exprs.nodes
                                                    )
                                                    and not psp_wc.is_empty()
                                                ):
                                                    var pv_w = dm.arenas.types.param_slice_view(
                                                        psp_wc
                                                    )
                                                    match dm.arenas.param_exprs.nodes[
                                                        Int(wpe_u.raw)
                                                    ]:
                                                        case .param_index_ref(
                                                            _, idx_w, _
                                                        ):
                                                            if Int(idx_w) < len(
                                                                pv_w
                                                            ):
                                                                wpe_u = pv_w[
                                                                    Int(idx_w)
                                                                ]
                                                        case .param_decl_ref(
                                                            pd_w, _
                                                        ):
                                                            var spds_w = dm.arenas.decls.decl_ids_view(
                                                                dm.arenas.decls.get_signature(
                                                                    sd_w
                                                                ).param_decls
                                                            )
                                                            for spi_w in range(
                                                                min(
                                                                    len(spds_w),
                                                                    len(pv_w),
                                                                )
                                                            ):
                                                                if (
                                                                    spds_w[
                                                                        spi_w
                                                                    ]
                                                                    == pd_w
                                                                ):
                                                                    wpe_u = pv_w[
                                                                        spi_w
                                                                    ]
                                                                    break
                                                        case _:
                                                            pass
                                                nxt = wpe_u
                                                break
            case _:
                pass
        if nxt == cur:
            break
        cur = nxt
    return cur


def canonicalize_simd_type_for_unify(
    mut dm: DeclMaterializer, tid: TypeId
) -> TypeId:
    """Canonicalizes `SIMD[dt, w]`, `Scalar[dt]`, `f64`, and `!kgen.simd<w, dt>`
    to a uniform `TypeKind.simd_type(dt, w)` representation."""
    if not tid.is_valid():
        return tid

    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return tid

    if case .generator_type(_, gb_simd, _) = dm.arenas.types.get(ct).kind:
        var gbc = dm.arenas.types.resolve_canonical(gb_simd)
        if gbc.is_valid() and Int(gbc.raw) < Int(dm.arenas.types.count()):
            match dm.arenas.types.get(gbc).kind:
                case .struct_type(_, _) | .simd_type(_, _):
                    ct = gbc
                case _:
                    pass
    match dm.arenas.types.get(ct).kind:
        case .simd_type(e0, e1):
            var e0_c = e0
            var e1_c = e1
            var dt_e = _normalize_simd_param_expr_for_unify(dm, e0_c)
            var sz_e = _normalize_simd_param_expr_for_unify(dm, e1_c)
            if _is_dtype_param_expr(dm, sz_e) and not _is_dtype_param_expr(
                dm, dt_e
            ):
                return dm.arenas.types.intern(TypeKind.simd_type(sz_e, dt_e))
            if dt_e != e0_c or sz_e != e1_c:
                return dm.arenas.types.intern(TypeKind.simd_type(dt_e, sz_e))
            return ct
        case .mlir_opaque_type(sym):
            if sym == StringInterner.SYM_F64:
                var dt_f64 = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(PValue.dtype_val(UInt16(13)))
                )
                var w1 = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(
                        PValue.int_val(
                            1,
                            dm.arenas.types.intern(TypeKind.mlir_index_type()),
                        )
                    )
                )
                return dm.arenas.types.intern(TypeKind.simd_type(dt_f64, w1))
            var ss_mo = dm.arenas.interner.resolve_ref(sym)
            if ss_mo.startswith("!kgen.scalar<"):
                return dm.arenas.types.intern(
                    TypeKind.mlir_opaque_type(
                        dm.arenas.interner.intern(
                            String("!pop.simd<1, ", ss_mo[byte=13:])
                        )
                    )
                )
            elif ss_mo.startswith("!pop.scalar<"):
                return dm.arenas.types.intern(
                    TypeKind.mlir_opaque_type(
                        dm.arenas.interner.intern(
                            String("!pop.simd<1, ", ss_mo[byte=12:])
                        )
                    )
                )
            elif ss_mo.startswith("!kgen.simd<"):
                return dm.arenas.types.intern(
                    TypeKind.mlir_opaque_type(
                        dm.arenas.interner.intern(
                            String("!pop.simd<", ss_mo[byte=11:])
                        )
                    )
                )
        case .struct_type(sd_raw, pspan):
            var sd = sd_raw
            var steps = 0
            while (
                steps < 16
                and dm.arenas.decls.is_valid_id(sd)
                and dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl
            ):
                if case .some(nxt) = dm.import_resolved_target.get(sd):
                    sd = nxt
                    steps += 1
                else:
                    break
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk == StdSymbolKind.simd and pspan.count >= 2:
                var pv = dm.arenas.types.param_slice_view(pspan)
                var raw0 = pv[0]
                var raw1 = pv[1]
                var p0 = _normalize_simd_param_expr_for_unify(dm, raw0)
                var p1 = _normalize_simd_param_expr_for_unify(dm, raw1)
                return dm.arenas.types.intern(TypeKind.simd_type(p0, p1))
            elif sk == StdSymbolKind.scalar and pspan.count >= 1:
                var pv = dm.arenas.types.param_slice_view(pspan)
                var p0 = _normalize_simd_param_expr_for_unify(dm, pv[0])
                var w1 = dm.arenas.param_exprs.intern(
                    ParamExprNode.value(
                        PValue.int_val(
                            1,
                            dm.arenas.types.intern(TypeKind.mlir_index_type()),
                        )
                    )
                )
                return dm.arenas.types.intern(TypeKind.simd_type(p0, w1))
        case _:
            pass
    return tid


def _canonicalize_simd_in_type_deep(
    mut dm: DeclMaterializer, tid: TypeId, depth: Int = 0
) -> TypeId:
    """Recursively applies `canonicalize_simd_type_for_unify` inside `struct_type`,
    `tuple_type`, `ref_type`, and `pointer_type` containers so nested `Scalar[K.dtype]`
    / `SIMD[dt, w]` types (e.g. `List[Scalar[Self.K.dtype]]`) unify cleanly."""
    var c0 = canonicalize_simd_type_for_unify(dm, tid)
    if depth >= 6 or not c0.is_valid():
        return c0
    var ct = dm.arenas.types.resolve_canonical(c0)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return c0
    var tk = dm.arenas.types.get(ct).kind
    match tk:
        case .struct_type(sd_r, pspan):
            if pspan.is_empty():
                return c0
            var sd = sd_r
            var sdu_c = sd
            if (
                dm.arenas.decls.is_valid_id(sdu_c)
                and dm.arenas.decls.get_entry(sdu_c).kind
                == DeclKind.import_decl
            ):
                if case .some(sdu_t) = dm.import_resolved_target.get(sdu_c):
                    sdu_c = sdu_t
            var is_ct_struct_c = dm.arenas.std_symbols.is_kind(
                sdu_c, StdSymbolKind.compilation_target
            )
            var pv = dm.arenas.types.param_slice_view(pspan)
            var raw_pes = List[ParamExprId](capacity=len(pv))
            for i in range(len(pv)):
                raw_pes.append(pv[i])
            var changed = False
            var new_pes = List[ParamExprId](capacity=len(raw_pes))
            for i in range(len(raw_pes)):
                var pe = raw_pes[i]
                var npe = pe
                if is_ct_struct_c:
                    var norm_ct_pe = _normalize_simd_param_expr_for_unify(
                        dm, pe, depth + 1
                    )
                    if norm_ct_pe != pe:
                        npe = norm_ct_pe
                        changed = True
                elif pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    var pnode = dm.arenas.param_exprs.nodes[Int(pe.raw)]
                    match pnode:
                        case .value(.type_val(itid_r)):
                            var itid = itid_r
                            var nitid = _canonicalize_simd_in_type_deep(
                                dm, itid, depth + 1
                            )
                            if nitid != itid:
                                npe = dm.arenas.param_exprs.make_type(nitid)
                                changed = True
                        case .value(.struct_val(sv_t_r, sv_fsp)):
                            var sv_t = sv_t_r
                            var nsv_t = _canonicalize_simd_in_type_deep(
                                dm, sv_t, depth + 1
                            )
                            var sv_t_can = dm.arenas.types.resolve_canonical(
                                nsv_t
                            )
                            var is_ct_val = False
                            if sv_t_can.is_valid() and Int(sv_t_can.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(sv_sd_r, _) = (
                                    dm.arenas.types.get(sv_t_can).kind
                                ):
                                    var sv_sdu = sv_sd_r
                                    if (
                                        dm.arenas.decls.is_valid_id(sv_sdu)
                                        and dm.arenas.decls.get_entry(
                                            sv_sdu
                                        ).kind
                                        == DeclKind.import_decl
                                    ):
                                        if case .some(sv_t2) = (
                                            dm.import_resolved_target.get(
                                                sv_sdu
                                            )
                                        ):
                                            sv_sdu = sv_t2
                                    if dm.arenas.std_symbols.is_kind(
                                        sv_sdu,
                                        StdSymbolKind.compilation_target,
                                    ):
                                        is_ct_val = True
                            if is_ct_val and (
                                nsv_t != sv_t or sv_fsp.count != 0
                            ):
                                npe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.struct_val(
                                            nsv_t, SliceSpan.EMPTY
                                        )
                                    )
                                )
                                changed = True
                            elif nsv_t != sv_t:
                                npe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.struct_val(nsv_t, sv_fsp)
                                    )
                                )
                                changed = True
                        case .value(.param_list_val(pl_et_r, pl_sp)):
                            var pl_et = pl_et_r
                            var pl_snap = dm.arenas.param_exprs._snapshot_args(
                                pl_sp
                            )
                            var pl_changed = False
                            var pl_new = List[ParamExprId](
                                capacity=len(pl_snap)
                            )
                            for j in range(len(pl_snap)):
                                var pj = pl_snap[j]
                                var npj = pj
                                if pj.is_valid() and Int(pj.raw) < len(
                                    dm.arenas.param_exprs.nodes
                                ):
                                    var jnode = dm.arenas.param_exprs.nodes[
                                        Int(pj.raw)
                                    ]
                                    if case .value(.type_val(jtid_r)) = jnode:
                                        var jtid = jtid_r
                                        var njtid = (
                                            _canonicalize_simd_in_type_deep(
                                                dm, jtid, depth + 1
                                            )
                                        )
                                        if njtid != jtid:
                                            npj = (
                                                dm.arenas.param_exprs.make_type(
                                                    njtid
                                                )
                                            )
                                            pl_changed = True
                                pl_new.append(npj)
                            if pl_changed:
                                npe = dm.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.param_list_val(
                                            pl_et,
                                            dm.arenas.param_exprs.push_args(
                                                ImmSpan(pl_new)
                                            ),
                                        )
                                    )
                                )
                                changed = True
                        case (
                            .apply(_, _, _)
                            | .bind_params(_, _, _)
                            | .param_decl_ref(_, _)
                            | .struct_extract_named(_, _, _)
                            | .param_op(_, _, _)
                            | .value(.symbolic_param_expr(_))
                            | .param_list_size(_)
                            | .get_witness(_, _, _, _)
                        ):
                            var norm_g_pe = (
                                _normalize_simd_param_expr_for_unify(
                                    dm, pe, depth + 1, strip_casts=False
                                )
                            )
                            if norm_g_pe != pe:
                                npe = norm_g_pe
                                changed = True
                        case _:
                            pass
                new_pes.append(npe)
            if changed:
                return dm.arenas.types.intern(
                    TypeKind.struct_type(
                        sd,
                        dm.arenas.types.intern_param_slice(ImmSpan(new_pes)),
                    )
                )
        case .tuple_type(tspan):
            if tspan.is_empty():
                return c0
            var tv = dm.arenas.types.type_slice_view(tspan)
            var raw_ts = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                raw_ts.append(tv[i])
            var changed = False
            var new_ts = List[TypeId](capacity=len(raw_ts))
            for i in range(len(raw_ts)):
                var nt = _canonicalize_simd_in_type_deep(
                    dm, raw_ts[i], depth + 1
                )
                if nt != raw_ts[i]:
                    changed = True
                new_ts.append(nt)
            if changed:
                return dm.arenas.types.intern(
                    TypeKind.tuple_type(
                        dm.arenas.types.intern_type_slice(ImmSpan(new_ts))
                    )
                )
        case .ref_type(in_t_r, orig_r, aspace_r):
            var in_t = in_t_r
            var orig = orig_r
            var aspace = aspace_r
            var nin = _canonicalize_simd_in_type_deep(dm, in_t, depth + 1)
            if nin != in_t:
                return dm.arenas.types.intern(
                    TypeKind.ref_type(nin, orig, aspace)
                )
        case .pointer_type(in_t_r, aspace_r, nn_r):
            var in_t = in_t_r
            var aspace = aspace_r
            var nn = nn_r
            var nin = _canonicalize_simd_in_type_deep(dm, in_t, depth + 1)
            if nin != in_t:
                return dm.arenas.types.intern(
                    TypeKind.pointer_type(nin, aspace, nn)
                )
        case _:
            pass
    return c0


# ==============================================================================
# 3. O(|V|) DAG-Memoized unify_types (MOCO-4355, MOCO-4470, MOCO-4022, Rule E3)
# ==============================================================================


@always_inline
def _is_never_type(type_arena: TypeArena, tid: TypeId) -> Bool:
    if not tid.is_valid():
        return False
    var c = type_arena.resolve_canonical(tid)
    if not c.is_valid() or Int(c.raw) >= Int(type_arena.count()):
        return False
    if case .never_type() = type_arena.get(c).kind:
        return True
    return False


def _is_never_type_dm(dm: DeclMaterializer, tid: TypeId) -> Bool:
    if _is_never_type(dm.arenas.types, tid):
        return True
    if not tid.is_valid():
        return False
    var c = dm.arenas.types.resolve_canonical(tid)
    if not c.is_valid() or Int(c.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(c).kind:
        case .mlir_deferred_type(dsym):
            return (
                StdSymbols.classify_sym(dsym, dm.arenas.interner)[0]
                == StdSymbolKind.never
            )
        case .struct_type(sd_raw, _):
            var sd = sd_raw
            if dm.arenas.decls.is_valid_id(sd):
                if dm.arenas.decls.get_entry(sd).kind == DeclKind.import_decl:
                    if case .some(td) = dm.import_resolved_target.get(sd):
                        sd = td
            return dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner, StdSymbolKind.never
            )
        case _:
            pass
    return False


def is_effectively_raising(
    meta: FnMetadata,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
) -> Bool:
    """MOCO-4470 unified helper: True iff `meta.is_raising` and `meta.error_type`
    does not unify with `Never` (including under active `WhereAssumptionSet`).
    """
    return meta.is_raising and not solver.unify_is_never(dm, meta.error_type)


def is_effectively_raising_eval(
    meta: FnMetadata,
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut dm: DeclMaterializer,
) -> Bool:
    """MOCO-4470 helper for contexts holding `(m4, eval_ctx, dm)` without full `SolverContext`.
    """
    if not meta.is_raising:
        return False
    if not meta.error_type.is_valid():
        return True
    if _is_never_type_dm(dm, meta.error_type):
        return False
    if eval_ctx.assumptions.has_assumptions():
        var never_tid = dm.arenas.types.intern(TypeKind.never_type())
        if unify_types(
            m4,
            eval_ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            meta.error_type,
            never_tid,
        ):
            return False
    return True


def is_effectively_raising_readonly(
    meta: FnMetadata, dm: DeclMaterializer
) -> Bool:
    """MOCO-4470 read-only helper for Phase 5 (`lifetimes/cfg.mojo`)."""
    return meta.is_raising and not _is_never_type_dm(dm, meta.error_type)


def is_effectively_raising_flags(
    is_raising: Bool, err_tid: TypeId, dm: DeclMaterializer
) -> Bool:
    """MOCO-4470 read-only flag+type helper for `ResolvedCallInfo` / CFG ops."""
    return is_raising and not _is_never_type_dm(dm, err_tid)


def _push_mutability_children(
    m: OriginMutability,
    mut work: List[Tuple[UInt8, Bool, UInt32]],
):
    if case .parametric(pe) = m:
        if pe.is_valid():
            work.append((UInt8(1), False, pe.raw))


def _push_origin_set_children(
    origin_arena: OriginArena,
    span: SliceSpan,
    mut work: List[Tuple[UInt8, Bool, UInt32]],
):
    var elems = origin_arena.snapshot_origin_set(span)
    for i in range(len(elems)):
        if elems[i].origin.is_valid():
            work.append((UInt8(2), False, elems[i].origin.raw))
        _push_mutability_children(elems[i].mutability, work)


@always_inline
def _mark_start_error(
    start_kind: UInt8,
    start_raw: UInt32,
    mut err_t_memo: Dict[TypeId, Bool],
    mut err_e_memo: Dict[ParamExprId, Bool],
    mut err_o_memo: Dict[OriginId, Bool],
):
    if start_kind == 0:
        err_t_memo[TypeId(start_raw)] = True
    elif start_kind == 1:
        err_e_memo[ParamExprId(start_raw)] = True
    elif start_kind == 2:
        err_o_memo[OriginId(start_raw)] = True


def _contains_error_dfs(
    start_kind: UInt8,
    start_raw: UInt32,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut err_t_memo: Dict[TypeId, Bool],
    mut err_e_memo: Dict[ParamExprId, Bool],
    mut err_o_memo: Dict[OriginId, Bool],
    mut out_diag: DiagId,
) -> Bool:
    if start_kind == 0:
        var stid = TypeId(start_raw)
        if not stid.is_valid() or Int(stid.raw) >= Int(type_arena.count()):
            return False
        if type_arena.is_error_type(stid):
            if case .error_type(did) = type_arena.get(stid).kind:
                out_diag = did
            err_t_memo[stid] = True
            return True
        if case .some(cached) = err_t_memo.find(stid):
            return cached
    elif start_kind == 1:
        var seid = ParamExprId(start_raw)
        if not seid.is_valid() or Int(seid.raw) >= len(expr_store.nodes):
            return False
        if case .some(cached) = err_e_memo.find(seid):
            return cached
    elif start_kind == 2:
        var soid = OriginId(start_raw)
        if not soid.is_valid() or Int(soid.raw) >= Int(origin_arena.count()):
            return False
        if case .some(cached) = err_o_memo.find(soid):
            return cached
    else:
        return False

    var work = List[Tuple[UInt8, Bool, UInt32]]()
    var active_types = Set[TypeId]()
    var active_exprs = Set[ParamExprId]()
    var active_origins = Set[OriginId]()
    var local_clean_t = List[TypeId]()
    var local_clean_e = List[ParamExprId]()
    var local_clean_o = List[OriginId]()
    var saw_cycle = False
    work.append((start_kind, False, start_raw))

    while len(work) > 0:
        var item = work.pop()
        var kind = item[0]
        var is_exit = item[1]
        var raw_id = item[2]

        if is_exit:
            if kind == 0:
                var tid = TypeId(raw_id)
                active_types.discard(tid)
                local_clean_t.append(tid)
                if not saw_cycle and tid not in err_t_memo:
                    err_t_memo[tid] = False
            elif kind == 1:
                var eid = ParamExprId(raw_id)
                active_exprs.discard(eid)
                local_clean_e.append(eid)
                if not saw_cycle and eid not in err_e_memo:
                    err_e_memo[eid] = False
            else:
                var oid = OriginId(raw_id)
                active_origins.discard(oid)
                local_clean_o.append(oid)
                if not saw_cycle and oid not in err_o_memo:
                    err_o_memo[oid] = False
            continue

        if kind == 0:
            var tid = TypeId(raw_id)
            if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
                continue
            if case .some(cached) = err_t_memo.find(tid):
                if cached:
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_t_memo,
                        err_e_memo,
                        err_o_memo,
                    )
                    return True
                continue
            if tid in active_types:
                saw_cycle = True
                continue
            active_types.add(tid)
            work.append((UInt8(0), True, tid.raw))

            var canon = type_arena.resolve_canonical(tid)
            if canon.is_valid() and canon != tid:
                work.append((UInt8(0), False, canon.raw))

            match type_arena.get(tid).kind:
                case .error_type(did):
                    out_diag = did
                    err_t_memo[tid] = True
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_t_memo,
                        err_e_memo,
                        err_o_memo,
                    )
                    return True
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = type_arena.param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(1), False, pv[i].raw))
                case (
                    .some_trait(inner)
                    | .meta_type(inner)
                    | .param_list_type(inner)
                    | .pointer_type(inner, _, _)
                ):
                    work.append((UInt8(0), False, inner.raw))
                case .tuple_type(tspan):
                    var tv = type_arena.type_slice_view(tspan)
                    for i in range(len(tv)):
                        work.append((UInt8(0), False, tv[i].raw))
                case .ref_type(inner, oid, _):
                    work.append((UInt8(0), False, inner.raw))
                    if oid.is_valid():
                        work.append((UInt8(2), False, oid.raw))
                case .ref_pack(eid, oid, _):
                    work.append((UInt8(1), False, eid.raw))
                    if oid.is_valid():
                        work.append((UInt8(2), False, oid.raw))
                case .type_projection(base, _, idx_e):
                    work.append((UInt8(0), False, base.raw))
                    work.append((UInt8(1), False, idx_e.raw))
                case .fn_type(pspan, aspan, ret_tid, meta_idx):
                    work.append((UInt8(0), False, ret_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                    var av = type_arena.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(0), False, av[i].type_id.raw))
                        if av[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, av[i].default_expr.raw)
                            )
                    if type_arena.has_fn_metadata(meta_idx):
                        var meta = type_arena.fn_metadata(meta_idx)
                        if meta.error_type.is_valid():
                            work.append((UInt8(0), False, meta.error_type.raw))
                        if not meta.arg_attrs_span.is_empty():
                            var attrs = type_arena.param_slice_view(
                                meta.arg_attrs_span
                            )
                            for i in range(len(attrs)):
                                work.append((UInt8(1), False, attrs[i].raw))
                        if not meta.capture_origins.is_empty():
                            _push_origin_set_children(
                                origin_arena, meta.capture_origins, work
                            )
                case .generator_type(pspan, body_tid, _):
                    work.append((UInt8(0), False, body_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                case .func_gen_type_builder(a0, a1, a2, a3, a4, a5):
                    var arr: List[ParamExprId] = [a0, a1, a2, a3, a4, a5]
                    for i in range(len(arr)):
                        if arr[i].is_valid():
                            work.append((UInt8(1), False, arr[i].raw))
                case .type_signature(pspan):
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                case .simd_type(dt_e, sz_e):
                    work.append((UInt8(1), False, dt_e.raw))
                    work.append((UInt8(1), False, sz_e.raw))
                case .pop_array_type(sz_e, elem_tid):
                    work.append((UInt8(1), False, sz_e.raw))
                    work.append((UInt8(0), False, elem_tid.raw))
                case (
                    .variant_type(e)
                    | .untagged_union_type(e)
                    | .pop_union_type(e)
                ):
                    work.append((UInt8(1), False, e.raw))
                case .kgen_struct_type(e0, e1, e2, _):
                    if e0.is_valid():
                        work.append((UInt8(1), False, e0.raw))
                    if e1.is_valid():
                        work.append((UInt8(1), False, e1.raw))
                    if e2.is_valid():
                        work.append((UInt8(1), False, e2.raw))
                case .origin_type(m):
                    _push_mutability_children(m, work)
                case _:
                    pass

        elif kind == 1:
            var eid = ParamExprId(raw_id)
            if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
                continue
            if case .some(cached) = err_e_memo.find(eid):
                if cached:
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_t_memo,
                        err_e_memo,
                        err_o_memo,
                    )
                    return True
                continue
            if eid in active_exprs:
                saw_cycle = True
                continue
            active_exprs.add(eid)
            work.append((UInt8(1), True, eid.raw))

            match expr_store.nodes[Int(eid.raw)]:
                case .value(pv):
                    match pv:
                        case .error_pval(did):
                            out_diag = did
                            err_e_memo[eid] = True
                            _mark_start_error(
                                start_kind,
                                start_raw,
                                err_t_memo,
                                err_e_memo,
                                err_o_memo,
                            )
                            return True
                        case (
                            .type_val(t)
                            | .singleton_val(t)
                            | .int_val(_, t)
                            | .bigint_val(_, _, t)
                            | .float_val(_, t)
                            | .mem_ref_val(_, t)
                        ):
                            work.append((UInt8(0), False, t.raw))
                        case .symbolic_param_expr(sub):
                            work.append((UInt8(1), False, sub.raw))
                        case .origin_val(oid):
                            if oid.is_valid():
                                work.append((UInt8(2), False, oid.raw))
                        case .origin_set_val(os_span):
                            _push_origin_set_children(
                                origin_arena, os_span, work
                            )
                        case .ref_pack_val(os_span, oid):
                            if oid.is_valid():
                                work.append((UInt8(2), False, oid.raw))
                            _push_origin_set_children(
                                origin_arena, os_span, work
                            )
                        case (
                            .struct_val(st, fspan)
                            | .enum_val(st, _, fspan)
                            | .param_list_val(st, fspan)
                            | .simd_val(fspan, st)
                        ):
                            work.append((UInt8(0), False, st.raw))
                            var fs = expr_store._snapshot_args(fspan)
                            for i in range(len(fs)):
                                work.append((UInt8(1), False, fs[i].raw))
                        case .generator_val(_, gspan):
                            var gs = expr_store._snapshot_args(gspan)
                            for i in range(len(gs)):
                                work.append((UInt8(1), False, gs[i].raw))
                        case _:
                            pass
                case .param_index_ref(_, _, ptid) | .param_decl_ref(_, ptid):
                    work.append((UInt8(0), False, ptid.raw))
                case (
                    .quote_node(inner)
                    | .origin_set_union(inner)
                    | .unpacked(inner)
                    | .param_list_size(inner)
                    | .type_conforms_to_trait(inner, _)
                    | .upcast(inner, _)
                    | .downcast(inner, _)
                    | .is_refined_type(inner, _)
                ):
                    work.append((UInt8(1), False, inner.raw))
                case .param_op(_, args_span, res_tid):
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case .param_identical(args_span):
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case .type_param(t0, t1):
                    work.append((UInt8(0), False, t0.raw))
                    work.append((UInt8(0), False, t1.raw))
                case .origin_eq(oa, ob):
                    if oa.is_valid():
                        work.append((UInt8(2), False, oa.raw))
                    if ob.is_valid():
                        work.append((UInt8(2), False, ob.raw))
                case .apply(fn_e, args_span, res_tid):
                    work.append((UInt8(1), False, fn_e.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case (
                    .struct_extract(base, _, res_tid)
                    | .struct_extract_named(base, _, res_tid)
                    | .get_witness(base, _, _, res_tid)
                ):
                    work.append((UInt8(1), False, base.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                case .reflect_query(_, base, _, aux_e, res_tid):
                    work.append((UInt8(1), False, base.raw))
                    if aux_e.is_valid():
                        work.append((UInt8(1), False, aux_e.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                case .bind_params(fn_e, aspan, bspan):
                    work.append((UInt8(1), False, fn_e.raw))
                    var av = expr_store._snapshot_args(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                    var bv = expr_store._snapshot_args(bspan)
                    for i in range(len(bv)):
                        work.append((UInt8(1), False, bv[i].raw))
                case .param_list_get(le, ie, rtid):
                    work.append((UInt8(1), False, le.raw))
                    work.append((UInt8(1), False, ie.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_tabulate(ce, me, rtid):
                    work.append((UInt8(1), False, ce.raw))
                    work.append((UInt8(1), False, me.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_reduce(le, ie, me, rtid):
                    work.append((UInt8(1), False, le.raw))
                    work.append((UInt8(1), False, ie.raw))
                    work.append((UInt8(1), False, me.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_concat(args_span, rtid):
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))

        else:
            var oid = OriginId(raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(origin_arena.count()):
                continue
            if case .some(cached) = err_o_memo.find(oid):
                if cached:
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_t_memo,
                        err_e_memo,
                        err_o_memo,
                    )
                    return True
                continue
            if oid in active_origins:
                saw_cycle = True
                continue
            active_origins.add(oid)
            work.append((UInt8(2), True, oid.raw))
            match origin_arena.get(oid):
                case .origin_union(uspan, m):
                    _push_mutability_children(m, work)
                    var uids = origin_arena.snapshot_union_ids(uspan)
                    for i in range(len(uids)):
                        work.append((UInt8(2), False, uids[i].raw))
                case (
                    .origin_mut_cast(m, inner)
                    | .origin_subtree(inner, m)
                    | .origin_field(inner, _, _, m)
                    | .interior_origin(inner, _, m)
                ):
                    _push_mutability_children(m, work)
                    if inner.is_valid():
                        work.append((UInt8(2), False, inner.raw))
                case .origin_element(inner, idx_pe, m):
                    _push_mutability_children(m, work)
                    if inner.is_valid():
                        work.append((UInt8(2), False, inner.raw))
                    if idx_pe.is_valid():
                        work.append((UInt8(1), False, idx_pe.raw))
                case .witness_origin(bt, _, _, m):
                    _push_mutability_children(m, work)
                    if bt.is_valid():
                        work.append((UInt8(0), False, bt.raw))
                case (
                    .param_decl_ref(_, m)
                    | .param_index_ref(_, _, m)
                    | .implicit_origin_ref(_, _, m)
                    | .static_origin(m)
                    | .comptime_origin(m)
                    | .any_origin(m)
                    | .untracked_origin(m)
                ):
                    _push_mutability_children(m, work)

    if saw_cycle:
        for i in range(len(local_clean_t)):
            if local_clean_t[i] not in err_t_memo:
                err_t_memo[local_clean_t[i]] = False
        for i in range(len(local_clean_e)):
            if local_clean_e[i] not in err_e_memo:
                err_e_memo[local_clean_e[i]] = False
        for i in range(len(local_clean_o)):
            if local_clean_o[i] not in err_o_memo:
                err_o_memo[local_clean_o[i]] = False
    return False


struct _UnifyErrorState(Movable):
    """Per-unify_types memoized error & eq-class poison state (Rule E3)."""

    var err_t_memo: Dict[TypeId, Bool]
    var err_e_memo: Dict[ParamExprId, Bool]
    var err_o_memo: Dict[OriginId, Bool]
    var last_err_diag: DiagId
    var poison_t_memo: Dict[TypeId, Bool]
    var poison_e_memo: Dict[ParamExprId, Bool]
    var poison_o_memo: Dict[OriginId, Bool]

    def __init__(out self):
        self.err_t_memo = Dict[TypeId, Bool]()
        self.err_e_memo = Dict[ParamExprId, Bool]()
        self.err_o_memo = Dict[OriginId, Bool]()
        self.last_err_diag = DiagId.INVALID
        self.poison_t_memo = Dict[TypeId, Bool]()
        self.poison_e_memo = Dict[ParamExprId, Bool]()
        self.poison_o_memo = Dict[OriginId, Bool]()


def _append_dep_root[
    K: Copyable & Deinitable & Hashable & Equatable
](mut table: Dict[K, List[ParamExprId]], key: K, root: ParamExprId):
    if case .some(existing) = table.find(key):
        if len(existing) > 0 and existing[len(existing) - 1] == root:
            return
        var updated = existing.copy()
        updated.append(root)
        table[key.copy()] = updated^
    else:
        table[key.copy()] = [root]


def _record_eq_poison_member(
    member: ParamExprId,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut cache: EqPoisonCache,
    mut new_decls: List[DeclId],
    mut new_index_refs: List[UInt32],
    mut new_type_ids: List[TypeId],
    mut new_origin_ids: List[OriginId],
):
    var cur = member
    var steps = 0
    while steps < 8 and cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        if case .value(pv) = expr_store.nodes[Int(cur.raw)]:
            if case .symbolic_param_expr(sub) = pv:
                cur = sub
                steps += 1
                continue
        break
    if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
        return
    match expr_store.nodes[Int(cur.raw)]:
        case .param_decl_ref(d, _):
            if d not in cache.poisoned_decls:
                cache.poisoned_decls.add(d)
                new_decls.append(d)
        case .param_index_ref(depth, idx, _):
            var ikey = (UInt32(depth) << 16) | UInt32(idx)
            if ikey not in cache.poisoned_index_refs:
                cache.poisoned_index_refs.add(ikey)
                new_index_refs.append(ikey)
        case .value(pv):
            match pv:
                case .type_val(tid) | .singleton_val(tid):
                    if tid.is_valid() and Int(tid.raw) < Int(
                        type_arena.count()
                    ):
                        if tid not in cache.poisoned_type_ids:
                            cache.poisoned_type_ids.add(tid)
                            new_type_ids.append(tid)
                        var ct = type_arena.resolve_canonical(tid)
                        if ct.is_valid() and Int(ct.raw) < Int(
                            type_arena.count()
                        ):
                            if ct not in cache.poisoned_type_ids:
                                cache.poisoned_type_ids.add(ct)
                                new_type_ids.append(ct)
                            match type_arena.get(ct).kind:
                                case .param_decl_type(d):
                                    if d not in cache.poisoned_decls:
                                        cache.poisoned_decls.add(d)
                                        new_decls.append(d)
                                case .param_index_type(depth, idx):
                                    var ikey = (UInt32(depth) << 16) | UInt32(
                                        idx
                                    )
                                    if ikey not in cache.poisoned_index_refs:
                                        cache.poisoned_index_refs.add(ikey)
                                        new_index_refs.append(ikey)
                                case _:
                                    pass
                case .origin_val(oid):
                    if oid.is_valid() and Int(oid.raw) < Int(
                        origin_arena.count()
                    ):
                        if oid not in cache.poisoned_origin_ids:
                            cache.poisoned_origin_ids.add(oid)
                            new_origin_ids.append(oid)
                        match origin_arena.get(oid):
                            case .param_decl_ref(d, _):
                                if d not in cache.poisoned_decls:
                                    cache.poisoned_decls.add(d)
                                    new_decls.append(d)
                            case .param_index_ref(depth, idx, _):
                                var ikey = (UInt32(depth) << 16) | UInt32(idx)
                                if ikey not in cache.poisoned_index_refs:
                                    cache.poisoned_index_refs.add(ikey)
                                    new_index_refs.append(ikey)
                            case _:
                                pass
                case _:
                    pass
        case _:
            pass


def _collect_dep_atoms_for_root(
    owner_root: ParamExprId,
    members: List[ParamExprId],
    assumptions: WhereAssumptionSet,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut dep_by_decl: Dict[DeclId, List[ParamExprId]],
    mut dep_by_idx: Dict[UInt32, List[ParamExprId]],
    mut dep_by_type: Dict[TypeId, List[ParamExprId]],
    mut dep_by_origin: Dict[OriginId, List[ParamExprId]],
    mut dep_by_pe_root: Dict[ParamExprId, List[ParamExprId]],
):
    var work = List[Tuple[UInt8, Bool, UInt32]]()
    var seen_t = Set[TypeId]()
    var seen_e = Set[ParamExprId]()
    var seen_o = Set[OriginId]()
    for i in range(len(members)):
        var m = members[i]
        if m.is_valid():
            work.append((UInt8(1), False, m.raw))
    while len(work) > 0:
        var item = work.pop()
        var kind = item[0]
        var raw_id = item[2]
        if kind == 0:
            var tid = TypeId(raw_id)
            if (
                not tid.is_valid()
                or Int(tid.raw) >= Int(type_arena.count())
                or tid in seen_t
            ):
                continue
            seen_t.add(tid)
            _append_dep_root(dep_by_type, tid, owner_root)
            var canon = type_arena.resolve_canonical(tid)
            if canon.is_valid() and Int(canon.raw) < Int(type_arena.count()):
                if canon != tid:
                    _append_dep_root(dep_by_type, canon, owner_root)
                    work.append((UInt8(0), False, canon.raw))
            match type_arena.get(tid).kind:
                case .param_decl_type(d):
                    _append_dep_root(dep_by_decl, d, owner_root)
                case .param_index_type(depth, idx):
                    _append_dep_root(
                        dep_by_idx,
                        (UInt32(depth) << 16) | UInt32(idx),
                        owner_root,
                    )
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = type_arena.param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(1), False, pv[i].raw))
                case (
                    .some_trait(inner)
                    | .meta_type(inner)
                    | .param_list_type(inner)
                    | .pointer_type(inner, _, _)
                ):
                    work.append((UInt8(0), False, inner.raw))
                case .tuple_type(tspan):
                    var tv = type_arena.type_slice_view(tspan)
                    for i in range(len(tv)):
                        work.append((UInt8(0), False, tv[i].raw))
                case .ref_type(inner, oid, _):
                    work.append((UInt8(0), False, inner.raw))
                    if oid.is_valid():
                        work.append((UInt8(2), False, oid.raw))
                case .ref_pack(eid, oid, _):
                    work.append((UInt8(1), False, eid.raw))
                    if oid.is_valid():
                        work.append((UInt8(2), False, oid.raw))
                case .type_projection(base, _, idx_e):
                    work.append((UInt8(0), False, base.raw))
                    work.append((UInt8(1), False, idx_e.raw))
                case .fn_type(pspan, aspan, ret_tid, meta_idx):
                    work.append((UInt8(0), False, ret_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                    var av = type_arena.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(0), False, av[i].type_id.raw))
                        if av[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, av[i].default_expr.raw)
                            )
                    if type_arena.has_fn_metadata(meta_idx):
                        var meta = type_arena.fn_metadata(meta_idx)
                        if meta.error_type.is_valid():
                            work.append((UInt8(0), False, meta.error_type.raw))
                        if not meta.arg_attrs_span.is_empty():
                            var attrs = type_arena.param_slice_view(
                                meta.arg_attrs_span
                            )
                            for i in range(len(attrs)):
                                work.append((UInt8(1), False, attrs[i].raw))
                        if not meta.capture_origins.is_empty():
                            _push_origin_set_children(
                                origin_arena, meta.capture_origins, work
                            )
                case .generator_type(pspan, body_tid, _):
                    work.append((UInt8(0), False, body_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                case .func_gen_type_builder(a0, a1, a2, a3, a4, a5):
                    var arr: List[ParamExprId] = [a0, a1, a2, a3, a4, a5]
                    for i in range(len(arr)):
                        if arr[i].is_valid():
                            work.append((UInt8(1), False, arr[i].raw))
                case .type_signature(pspan):
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                case .simd_type(dt_e, sz_e):
                    work.append((UInt8(1), False, dt_e.raw))
                    work.append((UInt8(1), False, sz_e.raw))
                case .pop_array_type(sz_e, elem_tid):
                    work.append((UInt8(1), False, sz_e.raw))
                    work.append((UInt8(0), False, elem_tid.raw))
                case (
                    .variant_type(e)
                    | .untagged_union_type(e)
                    | .pop_union_type(e)
                ):
                    work.append((UInt8(1), False, e.raw))
                case .kgen_struct_type(e0, e1, e2, _):
                    if e0.is_valid():
                        work.append((UInt8(1), False, e0.raw))
                    if e1.is_valid():
                        work.append((UInt8(1), False, e1.raw))
                    if e2.is_valid():
                        work.append((UInt8(1), False, e2.raw))
                case .origin_type(m):
                    _push_mutability_children(m, work)
                case _:
                    pass
        elif kind == 1:
            var eid = ParamExprId(raw_id)
            if (
                not eid.is_valid()
                or Int(eid.raw) >= len(expr_store.nodes)
                or eid in seen_e
            ):
                continue
            seen_e.add(eid)
            var sub_root = assumptions.find_eq_root(eid)
            if sub_root.is_valid() and sub_root != owner_root:
                _append_dep_root(dep_by_pe_root, sub_root, owner_root)
            match expr_store.nodes[Int(eid.raw)]:
                case .value(pv):
                    match pv:
                        case (
                            .type_val(t)
                            | .singleton_val(t)
                            | .int_val(_, t)
                            | .bigint_val(_, _, t)
                            | .float_val(_, t)
                            | .mem_ref_val(_, t)
                        ):
                            work.append((UInt8(0), False, t.raw))
                        case .symbolic_param_expr(sub):
                            work.append((UInt8(1), False, sub.raw))
                        case .origin_val(oid):
                            if oid.is_valid():
                                work.append((UInt8(2), False, oid.raw))
                        case .origin_set_val(os_span):
                            _push_origin_set_children(
                                origin_arena, os_span, work
                            )
                        case .ref_pack_val(os_span, oid):
                            if oid.is_valid():
                                work.append((UInt8(2), False, oid.raw))
                            _push_origin_set_children(
                                origin_arena, os_span, work
                            )
                        case (
                            .struct_val(st, fspan)
                            | .enum_val(st, _, fspan)
                            | .param_list_val(st, fspan)
                            | .simd_val(fspan, st)
                        ):
                            work.append((UInt8(0), False, st.raw))
                            var fs = expr_store._snapshot_args(fspan)
                            for i in range(len(fs)):
                                work.append((UInt8(1), False, fs[i].raw))
                        case .generator_val(_, gspan):
                            var gs = expr_store._snapshot_args(gspan)
                            for i in range(len(gs)):
                                work.append((UInt8(1), False, gs[i].raw))
                        case _:
                            pass
                case .param_decl_ref(d, ptid):
                    _append_dep_root(dep_by_decl, d, owner_root)
                    work.append((UInt8(0), False, ptid.raw))
                case .param_index_ref(depth, idx, ptid):
                    _append_dep_root(
                        dep_by_idx,
                        (UInt32(depth) << 16) | UInt32(idx),
                        owner_root,
                    )
                    work.append((UInt8(0), False, ptid.raw))
                case (
                    .quote_node(inner)
                    | .origin_set_union(inner)
                    | .unpacked(inner)
                    | .param_list_size(inner)
                    | .type_conforms_to_trait(inner, _)
                    | .upcast(inner, _)
                    | .downcast(inner, _)
                    | .is_refined_type(inner, _)
                ):
                    work.append((UInt8(1), False, inner.raw))
                case .param_op(_, args_span, res_tid):
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case .param_identical(args_span):
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case .type_param(t0, t1):
                    work.append((UInt8(0), False, t0.raw))
                    work.append((UInt8(0), False, t1.raw))
                case .origin_eq(oa, ob):
                    if oa.is_valid():
                        work.append((UInt8(2), False, oa.raw))
                    if ob.is_valid():
                        work.append((UInt8(2), False, ob.raw))
                case .apply(fn_e, args_span, res_tid):
                    work.append((UInt8(1), False, fn_e.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case (
                    .struct_extract(base, _, res_tid)
                    | .struct_extract_named(base, _, res_tid)
                    | .get_witness(base, _, _, res_tid)
                ):
                    work.append((UInt8(1), False, base.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                case .reflect_query(_, base, _, aux_e, res_tid):
                    work.append((UInt8(1), False, base.raw))
                    if aux_e.is_valid():
                        work.append((UInt8(1), False, aux_e.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                case .bind_params(fn_e, aspan, bspan):
                    work.append((UInt8(1), False, fn_e.raw))
                    var av = expr_store._snapshot_args(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                    var bv = expr_store._snapshot_args(bspan)
                    for i in range(len(bv)):
                        work.append((UInt8(1), False, bv[i].raw))
                case .param_list_get(le, ie, rtid):
                    work.append((UInt8(1), False, le.raw))
                    work.append((UInt8(1), False, ie.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_tabulate(ce, me, rtid):
                    work.append((UInt8(1), False, ce.raw))
                    work.append((UInt8(1), False, me.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_reduce(le, ie, me, rtid):
                    work.append((UInt8(1), False, le.raw))
                    work.append((UInt8(1), False, ie.raw))
                    work.append((UInt8(1), False, me.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_concat(args_span, rtid):
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
        else:
            var oid = OriginId(raw_id)
            if (
                not oid.is_valid()
                or Int(oid.raw) >= Int(origin_arena.count())
                or oid in seen_o
            ):
                continue
            seen_o.add(oid)
            _append_dep_root(dep_by_origin, oid, owner_root)
            match origin_arena.get(oid):
                case .origin_union(uspan, m):
                    _push_mutability_children(m, work)
                    var uids = origin_arena.snapshot_union_ids(uspan)
                    for i in range(len(uids)):
                        work.append((UInt8(2), False, uids[i].raw))
                case (
                    .origin_mut_cast(m, inner)
                    | .origin_subtree(inner, m)
                    | .origin_field(inner, _, _, m)
                    | .interior_origin(inner, _, m)
                ):
                    _push_mutability_children(m, work)
                    if inner.is_valid():
                        work.append((UInt8(2), False, inner.raw))
                case .origin_element(inner, idx_pe, m):
                    _push_mutability_children(m, work)
                    if inner.is_valid():
                        work.append((UInt8(2), False, inner.raw))
                    if idx_pe.is_valid():
                        work.append((UInt8(1), False, idx_pe.raw))
                case .witness_origin(bt, _, _, m):
                    _push_mutability_children(m, work)
                    if bt.is_valid():
                        work.append((UInt8(0), False, bt.raw))
                case .param_decl_ref(d, m):
                    _append_dep_root(dep_by_decl, d, owner_root)
                    _push_mutability_children(m, work)
                case .param_index_ref(depth, idx, m):
                    _append_dep_root(
                        dep_by_idx,
                        (UInt32(depth) << 16) | UInt32(idx),
                        owner_root,
                    )
                    _push_mutability_children(m, work)
                case (
                    .implicit_origin_ref(_, _, m)
                    | .static_origin(m)
                    | .comptime_origin(m)
                    | .any_origin(m)
                    | .untracked_origin(m)
                ):
                    _push_mutability_children(m, work)


def _sync_eq_poison_for_unify(
    mut assumptions: WhereAssumptionSet,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut err_state: _UnifyErrorState,
):
    """Incrementally syncs unscanned eq edges into `assumptions.poisoned_eq_roots`
    and maintains `assumptions._eq_poison_cache` in O(1) fast-path / O(|V|+|E|) linear BFS.
    """
    if len(assumptions.eq_edges) == 0 and len(assumptions.eq_parent) > 0:
        for entry in assumptions.eq_parent.items():
            assumptions.eq_edges.append((entry.key, entry.value))

    while assumptions.eq_arena_scanned_len < len(assumptions.eq_edges):
        var edge = assumptions.eq_edges[assumptions.eq_arena_scanned_len]
        assumptions.eq_arena_scanned_len += 1
        var a = edge[0]
        var b = edge[1]
        assumptions.attach_eq_expr_store_node(
            expr_store, a, update_int_facts=False
        )
        if b != a:
            assumptions.attach_eq_expr_store_node(
                expr_store, b, update_int_facts=False
            )
        var a_diag = DiagId.INVALID
        if _contains_error_dfs(
            UInt8(1),
            a.raw,
            type_arena,
            expr_store,
            origin_arena,
            err_state.err_t_memo,
            err_state.err_e_memo,
            err_state.err_o_memo,
            a_diag,
        ):
            if not a_diag.is_valid():
                a_diag = err_state.last_err_diag
            else:
                err_state.last_err_diag = a_diag
            assumptions.mark_eq_root_poisoned(a, a_diag)
        var b_diag = DiagId.INVALID
        if _contains_error_dfs(
            UInt8(1),
            b.raw,
            type_arena,
            expr_store,
            origin_arena,
            err_state.err_t_memo,
            err_state.err_e_memo,
            err_state.err_o_memo,
            b_diag,
        ):
            if not b_diag.is_valid():
                b_diag = err_state.last_err_diag
            else:
                err_state.last_err_diag = b_diag
            assumptions.mark_eq_root_poisoned(b, b_diag)

    # O(1) fast-path: zero poisoned roots -> skip all member/dependency scanning
    if not assumptions.has_any_poisoned_eq():
        assumptions._eq_poison_cache.is_valid = True
        assumptions._eq_poison_cache.has_any = False
        assumptions._eq_poison_cache.synced_version = (
            assumptions.eq_poison_version
        )
        return

    # O(1) cache hit when eq_poison_version has not changed
    if (
        assumptions._eq_poison_cache.is_valid
        and assumptions._eq_poison_cache.synced_version
        == assumptions.eq_poison_version
    ):
        return

    # Linear O(|V| + |E|) reverse-dependency BFS for derived transitive poisoning
    var cache = EqPoisonCache()
    var worklist = List[ParamExprId]()
    for entry in assumptions.poisoned_eq_roots.items():
        var pr = entry.key
        if pr.is_valid() and pr not in cache.poisoned_roots:
            cache.poisoned_roots.add(pr)
            worklist.append(pr)

    var root_members = Dict[ParamExprId, List[ParamExprId]]()
    var member_seen = Set[ParamExprId]()
    for i in range(len(assumptions.eq_edges)):
        var edge = assumptions.eq_edges[i]
        var a = edge[0]
        var b = edge[1]
        var r = assumptions.find_eq_root(a)
        if r.is_valid():
            if r not in member_seen:
                member_seen.add(r)
                _append_dep_root(root_members, r, r)
            if a.is_valid() and a not in member_seen:
                member_seen.add(a)
                _append_dep_root(root_members, r, a)
            if b.is_valid() and b not in member_seen:
                member_seen.add(b)
                _append_dep_root(root_members, r, b)

    var dep_by_decl = Dict[DeclId, List[ParamExprId]]()
    var dep_by_idx = Dict[UInt32, List[ParamExprId]]()
    var dep_by_type = Dict[TypeId, List[ParamExprId]]()
    var dep_by_origin = Dict[OriginId, List[ParamExprId]]()
    var dep_by_pe_root = Dict[ParamExprId, List[ParamExprId]]()

    for entry in root_members.items():
        var r = entry.key
        if r in cache.poisoned_roots:
            continue
        _collect_dep_atoms_for_root(
            r,
            entry.value,
            assumptions,
            type_arena,
            expr_store,
            origin_arena,
            dep_by_decl,
            dep_by_idx,
            dep_by_type,
            dep_by_origin,
            dep_by_pe_root,
        )

    var recorded_members = Set[ParamExprId]()
    var new_decls = List[DeclId]()
    var new_idx = List[UInt32]()
    var new_types = List[TypeId]()
    var new_origins = List[OriginId]()
    var wi = 0
    while wi < len(worklist):
        var r = worklist[wi]
        wi += 1
        if case .some(deps) = dep_by_pe_root.find(r):
            for i in range(len(deps)):
                var dr = deps[i]
                if dr not in cache.poisoned_roots:
                    cache.poisoned_roots.add(dr)
                    worklist.append(dr)
        new_decls.clear()
        new_idx.clear()
        new_types.clear()
        new_origins.clear()
        if r not in recorded_members:
            recorded_members.add(r)
            _record_eq_poison_member(
                r,
                type_arena,
                expr_store,
                origin_arena,
                cache,
                new_decls,
                new_idx,
                new_types,
                new_origins,
            )
        if case .some(mems) = root_members.find(r):
            for i in range(len(mems)):
                var m = mems[i]
                if m not in recorded_members:
                    recorded_members.add(m)
                    _record_eq_poison_member(
                        m,
                        type_arena,
                        expr_store,
                        origin_arena,
                        cache,
                        new_decls,
                        new_idx,
                        new_types,
                        new_origins,
                    )
        for i in range(len(new_decls)):
            if case .some(deps) = dep_by_decl.find(new_decls[i]):
                for j in range(len(deps)):
                    var dr = deps[j]
                    if dr not in cache.poisoned_roots:
                        cache.poisoned_roots.add(dr)
                        worklist.append(dr)
        for i in range(len(new_idx)):
            if case .some(deps) = dep_by_idx.find(new_idx[i]):
                for j in range(len(deps)):
                    var dr = deps[j]
                    if dr not in cache.poisoned_roots:
                        cache.poisoned_roots.add(dr)
                        worklist.append(dr)
        for i in range(len(new_types)):
            if case .some(deps) = dep_by_type.find(new_types[i]):
                for j in range(len(deps)):
                    var dr = deps[j]
                    if dr not in cache.poisoned_roots:
                        cache.poisoned_roots.add(dr)
                        worklist.append(dr)
        for i in range(len(new_origins)):
            if case .some(deps) = dep_by_origin.find(new_origins[i]):
                for j in range(len(deps)):
                    var dr = deps[j]
                    if dr not in cache.poisoned_roots:
                        cache.poisoned_roots.add(dr)
                        worklist.append(dr)

    cache.refresh_has_any()
    cache.synced_version = assumptions.eq_poison_version
    cache.is_valid = True
    assumptions._eq_poison_cache = cache^


def _contains_eq_poison_dfs(
    start_kind: UInt8,
    start_raw: UInt32,
    eval_ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut err_state: _UnifyErrorState,
) -> Bool:
    ref ep = eval_ctx.assumptions._eq_poison_cache
    if not eval_ctx.assumptions.has_any_poisoned_eq() or not ep.has_any:
        return False
    if start_kind == 0:
        var stid = TypeId(start_raw)
        if not stid.is_valid() or Int(stid.raw) >= Int(type_arena.count()):
            return False
        if case .some(cached) = err_state.poison_t_memo.find(stid):
            return cached
    elif start_kind == 1:
        var seid = ParamExprId(start_raw)
        if not seid.is_valid() or Int(seid.raw) >= len(expr_store.nodes):
            return False
        if case .some(cached) = err_state.poison_e_memo.find(seid):
            return cached
    elif start_kind == 2:
        var soid = OriginId(start_raw)
        if not soid.is_valid() or Int(soid.raw) >= Int(origin_arena.count()):
            return False
        if case .some(cached) = err_state.poison_o_memo.find(soid):
            return cached
    else:
        return False

    var work = List[Tuple[UInt8, Bool, UInt32]]()
    var active_types = Set[TypeId]()
    var active_exprs = Set[ParamExprId]()
    var active_origins = Set[OriginId]()
    var local_clean_t = List[TypeId]()
    var local_clean_e = List[ParamExprId]()
    var local_clean_o = List[OriginId]()
    var saw_cycle = False
    work.append((start_kind, False, start_raw))

    while len(work) > 0:
        var item = work.pop()
        var kind = item[0]
        var is_exit = item[1]
        var raw_id = item[2]

        if is_exit:
            if kind == 0:
                var tid = TypeId(raw_id)
                active_types.discard(tid)
                local_clean_t.append(tid)
                if not saw_cycle and tid not in err_state.poison_t_memo:
                    err_state.poison_t_memo[tid] = False
            elif kind == 1:
                var eid = ParamExprId(raw_id)
                active_exprs.discard(eid)
                local_clean_e.append(eid)
                if not saw_cycle and eid not in err_state.poison_e_memo:
                    err_state.poison_e_memo[eid] = False
            else:
                var oid = OriginId(raw_id)
                active_origins.discard(oid)
                local_clean_o.append(oid)
                if not saw_cycle and oid not in err_state.poison_o_memo:
                    err_state.poison_o_memo[oid] = False
            continue

        if kind == 0:
            var tid = TypeId(raw_id)
            if not tid.is_valid() or Int(tid.raw) >= Int(type_arena.count()):
                continue
            if case .some(cached) = err_state.poison_t_memo.find(tid):
                if cached:
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_state.poison_t_memo,
                        err_state.poison_e_memo,
                        err_state.poison_o_memo,
                    )
                    return True
                continue
            if tid in active_types:
                saw_cycle = True
                continue
            active_types.add(tid)
            work.append((UInt8(0), True, tid.raw))

            var canon = type_arena.resolve_canonical(tid)
            if tid in ep.poisoned_type_ids or (
                canon.is_valid() and canon in ep.poisoned_type_ids
            ):
                err_state.poison_t_memo[tid] = True
                _mark_start_error(
                    start_kind,
                    start_raw,
                    err_state.poison_t_memo,
                    err_state.poison_e_memo,
                    err_state.poison_o_memo,
                )
                return True
            if canon.is_valid() and canon != tid:
                work.append((UInt8(0), False, canon.raw))

            match type_arena.get(tid).kind:
                case .param_decl_type(d):
                    if d in ep.poisoned_decls:
                        err_state.poison_t_memo[tid] = True
                        _mark_start_error(
                            start_kind,
                            start_raw,
                            err_state.poison_t_memo,
                            err_state.poison_e_memo,
                            err_state.poison_o_memo,
                        )
                        return True
                case .param_index_type(depth, idx):
                    if (
                        (UInt32(depth) << 16) | UInt32(idx)
                    ) in ep.poisoned_index_refs:
                        err_state.poison_t_memo[tid] = True
                        _mark_start_error(
                            start_kind,
                            start_raw,
                            err_state.poison_t_memo,
                            err_state.poison_e_memo,
                            err_state.poison_o_memo,
                        )
                        return True
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pv = type_arena.param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(1), False, pv[i].raw))
                case (
                    .some_trait(inner)
                    | .meta_type(inner)
                    | .param_list_type(inner)
                    | .pointer_type(inner, _, _)
                ):
                    work.append((UInt8(0), False, inner.raw))
                case .tuple_type(tspan):
                    var tv = type_arena.type_slice_view(tspan)
                    for i in range(len(tv)):
                        work.append((UInt8(0), False, tv[i].raw))
                case .ref_type(inner, oid, _):
                    work.append((UInt8(0), False, inner.raw))
                    if oid.is_valid():
                        work.append((UInt8(2), False, oid.raw))
                case .ref_pack(eid, oid, _):
                    work.append((UInt8(1), False, eid.raw))
                    if oid.is_valid():
                        work.append((UInt8(2), False, oid.raw))
                case .type_projection(base, _, idx_e):
                    work.append((UInt8(0), False, base.raw))
                    work.append((UInt8(1), False, idx_e.raw))
                case .fn_type(pspan, aspan, ret_tid, meta_idx):
                    work.append((UInt8(0), False, ret_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                    var av = type_arena.fn_param_slice_view(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(0), False, av[i].type_id.raw))
                        if av[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, av[i].default_expr.raw)
                            )
                    if type_arena.has_fn_metadata(meta_idx):
                        var meta = type_arena.fn_metadata(meta_idx)
                        if meta.error_type.is_valid():
                            work.append((UInt8(0), False, meta.error_type.raw))
                        if not meta.arg_attrs_span.is_empty():
                            var attrs = type_arena.param_slice_view(
                                meta.arg_attrs_span
                            )
                            for i in range(len(attrs)):
                                work.append((UInt8(1), False, attrs[i].raw))
                        if not meta.capture_origins.is_empty():
                            _push_origin_set_children(
                                origin_arena, meta.capture_origins, work
                            )
                case .generator_type(pspan, body_tid, _):
                    work.append((UInt8(0), False, body_tid.raw))
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                case .func_gen_type_builder(a0, a1, a2, a3, a4, a5):
                    var arr: List[ParamExprId] = [a0, a1, a2, a3, a4, a5]
                    for i in range(len(arr)):
                        if arr[i].is_valid():
                            work.append((UInt8(1), False, arr[i].raw))
                case .type_signature(pspan):
                    var pv = type_arena.fn_param_slice_view(pspan)
                    for i in range(len(pv)):
                        work.append((UInt8(0), False, pv[i].type_id.raw))
                        if pv[i].default_expr.is_valid():
                            work.append(
                                (UInt8(1), False, pv[i].default_expr.raw)
                            )
                case .simd_type(dt_e, sz_e):
                    work.append((UInt8(1), False, dt_e.raw))
                    work.append((UInt8(1), False, sz_e.raw))
                case .pop_array_type(sz_e, elem_tid):
                    work.append((UInt8(1), False, sz_e.raw))
                    work.append((UInt8(0), False, elem_tid.raw))
                case (
                    .variant_type(e)
                    | .untagged_union_type(e)
                    | .pop_union_type(e)
                ):
                    work.append((UInt8(1), False, e.raw))
                case .kgen_struct_type(e0, e1, e2, _):
                    if e0.is_valid():
                        work.append((UInt8(1), False, e0.raw))
                    if e1.is_valid():
                        work.append((UInt8(1), False, e1.raw))
                    if e2.is_valid():
                        work.append((UInt8(1), False, e2.raw))
                case .origin_type(m):
                    _push_mutability_children(m, work)
                case _:
                    pass

        elif kind == 1:
            var eid = ParamExprId(raw_id)
            if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
                continue
            if case .some(cached) = err_state.poison_e_memo.find(eid):
                if cached:
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_state.poison_t_memo,
                        err_state.poison_e_memo,
                        err_state.poison_o_memo,
                    )
                    return True
                continue
            if eid in active_exprs:
                saw_cycle = True
                continue
            active_exprs.add(eid)
            work.append((UInt8(1), True, eid.raw))

            if (
                Bool(eval_ctx.assumptions.is_eq_root_poisoned(eid))
                or eval_ctx.assumptions.find_eq_root(eid) in ep.poisoned_roots
            ):
                err_state.poison_e_memo[eid] = True
                _mark_start_error(
                    start_kind,
                    start_raw,
                    err_state.poison_t_memo,
                    err_state.poison_e_memo,
                    err_state.poison_o_memo,
                )
                return True

            match expr_store.nodes[Int(eid.raw)]:
                case .value(pv):
                    match pv:
                        case (
                            .type_val(t)
                            | .singleton_val(t)
                            | .int_val(_, t)
                            | .bigint_val(_, _, t)
                            | .float_val(_, t)
                            | .mem_ref_val(_, t)
                        ):
                            work.append((UInt8(0), False, t.raw))
                        case .symbolic_param_expr(sub):
                            work.append((UInt8(1), False, sub.raw))
                        case .origin_val(oid):
                            if oid.is_valid():
                                work.append((UInt8(2), False, oid.raw))
                        case .origin_set_val(os_span):
                            _push_origin_set_children(
                                origin_arena, os_span, work
                            )
                        case .ref_pack_val(os_span, oid):
                            if oid.is_valid():
                                work.append((UInt8(2), False, oid.raw))
                            _push_origin_set_children(
                                origin_arena, os_span, work
                            )
                        case (
                            .struct_val(st, fspan)
                            | .enum_val(st, _, fspan)
                            | .param_list_val(st, fspan)
                            | .simd_val(fspan, st)
                        ):
                            work.append((UInt8(0), False, st.raw))
                            var fs = expr_store._snapshot_args(fspan)
                            for i in range(len(fs)):
                                work.append((UInt8(1), False, fs[i].raw))
                        case .generator_val(_, gspan):
                            var gs = expr_store._snapshot_args(gspan)
                            for i in range(len(gs)):
                                work.append((UInt8(1), False, gs[i].raw))
                        case _:
                            pass
                case .param_decl_ref(d, ptid):
                    if d in ep.poisoned_decls:
                        err_state.poison_e_memo[eid] = True
                        _mark_start_error(
                            start_kind,
                            start_raw,
                            err_state.poison_t_memo,
                            err_state.poison_e_memo,
                            err_state.poison_o_memo,
                        )
                        return True
                    work.append((UInt8(0), False, ptid.raw))
                case .param_index_ref(depth, idx, ptid):
                    if (
                        (UInt32(depth) << 16) | UInt32(idx)
                    ) in ep.poisoned_index_refs:
                        err_state.poison_e_memo[eid] = True
                        _mark_start_error(
                            start_kind,
                            start_raw,
                            err_state.poison_t_memo,
                            err_state.poison_e_memo,
                            err_state.poison_o_memo,
                        )
                        return True
                    work.append((UInt8(0), False, ptid.raw))
                case (
                    .quote_node(inner)
                    | .origin_set_union(inner)
                    | .unpacked(inner)
                    | .param_list_size(inner)
                    | .type_conforms_to_trait(inner, _)
                    | .upcast(inner, _)
                    | .downcast(inner, _)
                    | .is_refined_type(inner, _)
                ):
                    work.append((UInt8(1), False, inner.raw))
                case .param_op(_, args_span, res_tid):
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case .param_identical(args_span):
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case .type_param(t0, t1):
                    work.append((UInt8(0), False, t0.raw))
                    work.append((UInt8(0), False, t1.raw))
                case .origin_eq(oa, ob):
                    if oa.is_valid():
                        work.append((UInt8(2), False, oa.raw))
                    if ob.is_valid():
                        work.append((UInt8(2), False, ob.raw))
                case .apply(fn_e, args_span, res_tid):
                    work.append((UInt8(1), False, fn_e.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                case (
                    .struct_extract(base, _, res_tid)
                    | .struct_extract_named(base, _, res_tid)
                    | .get_witness(base, _, _, res_tid)
                ):
                    work.append((UInt8(1), False, base.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                case .reflect_query(_, base, _, aux_e, res_tid):
                    work.append((UInt8(1), False, base.raw))
                    if aux_e.is_valid():
                        work.append((UInt8(1), False, aux_e.raw))
                    if res_tid.is_valid():
                        work.append((UInt8(0), False, res_tid.raw))
                case .bind_params(fn_e, aspan, bspan):
                    work.append((UInt8(1), False, fn_e.raw))
                    var av = expr_store._snapshot_args(aspan)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))
                    var bv = expr_store._snapshot_args(bspan)
                    for i in range(len(bv)):
                        work.append((UInt8(1), False, bv[i].raw))
                case .param_list_get(le, ie, rtid):
                    work.append((UInt8(1), False, le.raw))
                    work.append((UInt8(1), False, ie.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_tabulate(ce, me, rtid):
                    work.append((UInt8(1), False, ce.raw))
                    work.append((UInt8(1), False, me.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_reduce(le, ie, me, rtid):
                    work.append((UInt8(1), False, le.raw))
                    work.append((UInt8(1), False, ie.raw))
                    work.append((UInt8(1), False, me.raw))
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                case .param_list_concat(args_span, rtid):
                    if rtid.is_valid():
                        work.append((UInt8(0), False, rtid.raw))
                    var av = expr_store._snapshot_args(args_span)
                    for i in range(len(av)):
                        work.append((UInt8(1), False, av[i].raw))

        else:
            var oid = OriginId(raw_id)
            if not oid.is_valid() or Int(oid.raw) >= Int(origin_arena.count()):
                continue
            if case .some(cached) = err_state.poison_o_memo.find(oid):
                if cached:
                    _mark_start_error(
                        start_kind,
                        start_raw,
                        err_state.poison_t_memo,
                        err_state.poison_e_memo,
                        err_state.poison_o_memo,
                    )
                    return True
                continue
            if oid in active_origins:
                saw_cycle = True
                continue
            active_origins.add(oid)
            work.append((UInt8(2), True, oid.raw))
            if oid in ep.poisoned_origin_ids:
                err_state.poison_o_memo[oid] = True
                _mark_start_error(
                    start_kind,
                    start_raw,
                    err_state.poison_t_memo,
                    err_state.poison_e_memo,
                    err_state.poison_o_memo,
                )
                return True
            match origin_arena.get(oid):
                case .origin_union(uspan, m):
                    _push_mutability_children(m, work)
                    var uids = origin_arena.snapshot_union_ids(uspan)
                    for i in range(len(uids)):
                        work.append((UInt8(2), False, uids[i].raw))
                case (
                    .origin_mut_cast(m, inner)
                    | .origin_subtree(inner, m)
                    | .origin_field(inner, _, _, m)
                    | .interior_origin(inner, _, m)
                ):
                    _push_mutability_children(m, work)
                    if inner.is_valid():
                        work.append((UInt8(2), False, inner.raw))
                case .origin_element(inner, idx_pe, m):
                    _push_mutability_children(m, work)
                    if inner.is_valid():
                        work.append((UInt8(2), False, inner.raw))
                    if idx_pe.is_valid():
                        work.append((UInt8(1), False, idx_pe.raw))
                case .witness_origin(bt, _, _, m):
                    _push_mutability_children(m, work)
                    if bt.is_valid():
                        work.append((UInt8(0), False, bt.raw))
                case .param_decl_ref(d, m):
                    if d in ep.poisoned_decls:
                        err_state.poison_o_memo[oid] = True
                        _mark_start_error(
                            start_kind,
                            start_raw,
                            err_state.poison_t_memo,
                            err_state.poison_e_memo,
                            err_state.poison_o_memo,
                        )
                        return True
                    _push_mutability_children(m, work)
                case .param_index_ref(depth, idx, m):
                    if (
                        (UInt32(depth) << 16) | UInt32(idx)
                    ) in ep.poisoned_index_refs:
                        err_state.poison_o_memo[oid] = True
                        _mark_start_error(
                            start_kind,
                            start_raw,
                            err_state.poison_t_memo,
                            err_state.poison_e_memo,
                            err_state.poison_o_memo,
                        )
                        return True
                    _push_mutability_children(m, work)
                case (
                    .implicit_origin_ref(_, _, m)
                    | .static_origin(m)
                    | .comptime_origin(m)
                    | .any_origin(m)
                    | .untracked_origin(m)
                ):
                    _push_mutability_children(m, work)

    if saw_cycle:
        for i in range(len(local_clean_t)):
            if local_clean_t[i] not in err_state.poison_t_memo:
                err_state.poison_t_memo[local_clean_t[i]] = False
        for i in range(len(local_clean_e)):
            if local_clean_e[i] not in err_state.poison_e_memo:
                err_state.poison_e_memo[local_clean_e[i]] = False
        for i in range(len(local_clean_o)):
            if local_clean_o[i] not in err_state.poison_o_memo:
                err_state.poison_o_memo[local_clean_o[i]] = False
    return False


@always_inline
def _has_error_or_eq_poison(
    start_kind: UInt8,
    start_raw: UInt32,
    eval_ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut err_state: _UnifyErrorState,
) -> Bool:
    if _contains_error_dfs(
        start_kind,
        start_raw,
        type_arena,
        expr_store,
        origin_arena,
        err_state.err_t_memo,
        err_state.err_e_memo,
        err_state.err_o_memo,
        err_state.last_err_diag,
    ):
        return True
    if (
        eval_ctx.assumptions.has_any_poisoned_eq()
        and eval_ctx.assumptions._eq_poison_cache.has_any
    ):
        return _contains_eq_poison_dfs(
            start_kind,
            start_raw,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        )
    return False


def _sop_terms_have_error_or_poison(
    eid: ParamExprId,
    eval_ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut err_state: _UnifyErrorState,
) -> Bool:
    var terms = List[_SopTerm]()
    var const_tail: Int64 = 0
    if not expr_store._collect_sop_terms(eid, 1, terms, const_tail):
        return False
    for i in range(len(terms)):
        if _has_error_or_eq_poison(
            UInt8(1),
            terms[i].base.raw,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        ):
            return True
    return False


def _type_to_param_expr_for_assump(
    tid: TypeId,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
) -> ParamExprId:
    var tkind = type_arena.get(tid).kind
    match tkind:
        case .param_decl_type(d):
            return expr_store.intern(
                ParamExprNode.param_decl_ref(d, type_arena.type_type())
            )
        case .param_index_type(d, i):
            return expr_store.intern(
                ParamExprNode.param_index_ref(d, i, type_arena.type_type())
            )
        case _:
            return expr_store.make_type(tid)


def _unify_origin_mutability(
    ma: OriginMutability,
    mb: OriginMutability,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId, Bool]],
    has_assump: Bool,
    mut err_state: _UnifyErrorState,
) -> Bool:
    if ma == mb:
        if case .parametric(pa) = ma:
            return not _has_error_or_eq_poison(
                UInt8(1),
                pa.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            )
        return True
    match (ma, mb):
        case (.parametric(pa), .parametric(pb)):
            return _unify_param_exprs(
                pa,
                pb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
            )
        case _:
            return False


def _origin_eq_bfs(
    start_a: OriginId,
    target_b: OriginId,
    eval_ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    strip_casts: Bool,
    mut err_state: _UnifyErrorState,
) -> Bool:
    var sa = origin_arena.strip_mut_cast(start_a) if strip_casts else start_a
    var tb = origin_arena.strip_mut_cast(target_b) if strip_casts else target_b
    if _has_error_or_eq_poison(
        UInt8(2),
        sa.raw,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        err_state,
    ) or _has_error_or_eq_poison(
        UInt8(2),
        tb.raw,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        err_state,
    ):
        return False
    if sa == tb:
        return True
    ref eqs = eval_ctx.assumptions.assumed_origin_eqs
    if len(eqs) == 0:
        return False
    var visited = Set[OriginId]()
    var queue = List[OriginId]()
    visited.add(sa)
    queue.append(sa)
    var q_idx = 0
    while q_idx < len(queue):
        var cur = queue[q_idx]
        q_idx += 1
        for i in range(len(eqs)):
            var raw0 = eqs[i][0]
            var raw1 = eqs[i][1]
            var p0 = origin_arena.strip_mut_cast(raw0) if strip_casts else raw0
            var p1 = origin_arena.strip_mut_cast(raw1) if strip_casts else raw1
            var nxt = OriginId.INVALID
            var raw_cur = OriginId.INVALID
            var raw_nxt = OriginId.INVALID
            if p0 == cur:
                nxt = p1
                raw_cur = raw0
                raw_nxt = raw1
            elif p1 == cur:
                nxt = p0
                raw_cur = raw1
                raw_nxt = raw0
            if nxt.is_valid():
                if (
                    _has_error_or_eq_poison(
                        UInt8(2),
                        raw_cur.raw,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        err_state,
                    )
                    or _has_error_or_eq_poison(
                        UInt8(2),
                        raw_nxt.raw,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        err_state,
                    )
                    or _has_error_or_eq_poison(
                        UInt8(2),
                        nxt.raw,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        err_state,
                    )
                ):
                    continue
                if nxt == tb:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return False


def _unify_origins_sema(
    oa: OriginId,
    ob: OriginId,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId, Bool]],
    has_assump: Bool,
    mut err_state: _UnifyErrorState,
    depth: Int = 0,
) -> Bool:
    if depth > 16:
        return False
    if not oa.is_valid() or not ob.is_valid():
        return False
    if Int(oa.raw) >= Int(origin_arena.count()) or Int(ob.raw) >= Int(
        origin_arena.count()
    ):
        return False
    if _has_error_or_eq_poison(
        UInt8(2),
        oa.raw,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        err_state,
    ) or _has_error_or_eq_poison(
        UInt8(2),
        ob.raw,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        err_state,
    ):
        return False
    var ma = origin_arena.mutability_of(oa)
    var mb = origin_arena.mutability_of(ob)
    if unify_origins(eval_ctx, origin_arena, expr_store, oa, ob) == TriBool.yes:
        return True
    if not has_assump:
        return False
    if _origin_eq_bfs(
        oa, ob, eval_ctx, type_arena, expr_store, origin_arena, False, err_state
    ):
        return True
    if not _unify_origin_mutability(
        ma,
        mb,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        work,
        has_assump,
        err_state,
    ):
        return False
    var ca = origin_arena.strip_mut_cast(oa)
    var cb = origin_arena.strip_mut_cast(ob)
    if ca == cb or _origin_eq_bfs(
        ca, cb, eval_ctx, type_arena, expr_store, origin_arena, True, err_state
    ):
        return True
    var na = origin_arena.get(ca)
    var nb = origin_arena.get(cb)
    match (na, nb):
        case (.param_decl_ref(da, _), .param_decl_ref(db, _)):
            var pa = expr_store.intern(
                ParamExprNode.param_decl_ref(da, TypeId.INVALID)
            )
            var pb = expr_store.intern(
                ParamExprNode.param_decl_ref(db, TypeId.INVALID)
            )
            if _has_error_or_eq_poison(
                UInt8(1),
                pa.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ) or _has_error_or_eq_poison(
                UInt8(1),
                pb.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ):
                return False
            return eval_ctx.assumptions.are_identical_under_assumptions(pa, pb)
        case (.origin_subtree(ba, _), .origin_subtree(bb, _)):
            return _unify_origins_sema(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
        case (.origin_field(ba, fa, da, _), .origin_field(bb, fb, db, _)):
            if fa != fb or da != db:
                return False
            return _unify_origins_sema(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
        case (.origin_element(ba, ia, _), .origin_element(bb, ib, _)):
            if not _unify_param_exprs(
                ia,
                ib,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            return _unify_origins_sema(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
        case (.interior_origin(ba, ia, _), .interior_origin(bb, ib, _)):
            if ia != ib:
                return False
            return _unify_origins_sema(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
        case (.static_origin(_), .static_origin(_)) | (
            .comptime_origin(_),
            .comptime_origin(_),
        ) | (.any_origin(_), .any_origin(_)) | (
            .untracked_origin(_),
            .untracked_origin(_),
        ):
            return True
        case _:
            return False


def _unify_origin_set_elems(
    sa: ImmSpan[OriginSetElem, _],
    sb: ImmSpan[OriginSetElem, _],
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId, Bool]],
    has_assump: Bool,
    mut err_state: _UnifyErrorState,
) -> Bool:
    if len(sa) != len(sb):
        return False
    for i in range(len(sa)):
        if not _unify_origin_mutability(
            sa[i].mutability,
            sb[i].mutability,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
        ):
            return False
        if not _unify_origins_sema(
            sa[i].origin,
            sb[i].origin,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
        ):
            return False
    return True


def _param_expr_result_type(
    eid: ParamExprId, expr_store: ParamExprStore
) -> TypeId:
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return TypeId.INVALID
    match expr_store.nodes[Int(eid.raw)]:
        case .value(pv):
            match pv:
                case .int_val(_, t) | .struct_val(t, _):
                    return t
                case .symbolic_param_expr(sub):
                    return _param_expr_result_type(sub, expr_store)
                case _:
                    return TypeId.INVALID
        case (
            .param_decl_ref(_, t)
            | .param_index_ref(_, _, t)
            | .param_op(_, _, t)
            | .apply(_, _, t)
            | .struct_extract(_, _, t)
            | .struct_extract_named(_, _, t)
        ):
            return t
        case .quote_node(inner):
            return _param_expr_result_type(inner, expr_store)
        case _:
            return TypeId.INVALID


def _is_affine_int_candidate(
    eid: ParamExprId, type_arena: TypeArena, expr_store: ParamExprStore
) -> Bool:
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return False
    match expr_store.nodes[Int(eid.raw)]:
        case .param_op(op, _, _):
            return (
                op == ParamOpCode.add
                or op == ParamOpCode.add_no_wrap
                or op == ParamOpCode.sub
                or op == ParamOpCode.sub_no_wrap
                or op == ParamOpCode.mul
                or op == ParamOpCode.mul_no_wrap
                or op == ParamOpCode.neg
            )
        case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
            return True
        case .value(pv):
            if case .symbolic_param_expr(sub) = pv:
                return _is_affine_int_candidate(sub, type_arena, expr_store)
            return _unwrap_builtin_int_scalar(
                pv, type_arena, expr_store
            ).__bool__()
        case _:
            return False


def _normalize_affine_int_expr(
    eid: ParamExprId, type_arena: TypeArena, mut expr_store: ParamExprStore
) -> ParamExprId:
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return eid
    if case .value(pv) = expr_store.nodes[Int(eid.raw)]:
        if case .symbolic_param_expr(sub) = pv:
            return _normalize_affine_int_expr(sub, type_arena, expr_store)
        if case .struct_val(st, _) = pv:
            if case .some(iv) = _unwrap_builtin_int_scalar(
                pv, type_arena, expr_store
            ):
                return expr_store.make_int(iv, st)
    return eid


def _unify_param_exprs(
    pa: ParamExprId,
    pb: ParamExprId,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId, Bool]],
    has_assump: Bool,
    mut err_state: _UnifyErrorState,
    depth: Int = 0,
) -> Bool:
    if depth > 16:
        return False
    if pa == pb:
        if not pa.is_valid():
            return True
        return not _has_error_or_eq_poison(
            UInt8(1),
            pa.raw,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        )
    if not pa.is_valid() or not pb.is_valid():
        return False
    if Int(pa.raw) >= len(expr_store.nodes) or Int(pb.raw) >= len(
        expr_store.nodes
    ):
        return False
    if _has_error_or_eq_poison(
        UInt8(1),
        pa.raw,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        err_state,
    ) or _has_error_or_eq_poison(
        UInt8(1),
        pb.raw,
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        err_state,
    ):
        return False
    if has_assump and eval_ctx.assumptions.are_identical_under_assumptions(
        pa, pb
    ):
        return True
    if (
        has_assump
        and not _expr_may_be_float(pa, type_arena, expr_store)
        and not _expr_may_be_float(pb, type_arena, expr_store)
    ):
        if _is_affine_int_candidate(
            pa, type_arena, expr_store
        ) or _is_affine_int_candidate(pb, type_arena, expr_store):
            var rt_a = _param_expr_result_type(pa, expr_store)
            var rt_b = _param_expr_result_type(pb, expr_store)
            var pa_aff = _normalize_affine_int_expr(pa, type_arena, expr_store)
            var pb_aff = _normalize_affine_int_expr(pb, type_arena, expr_store)
            if _has_error_or_eq_poison(
                UInt8(1),
                pa_aff.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ) or _has_error_or_eq_poison(
                UInt8(1),
                pb_aff.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ):
                return False
            if (
                compute_affine_diff_interval(
                    pa_aff, pb_aff, eval_ctx, expr_store
                ).proves_rel_zero(ParamOpCode.eq)
                == TriBool.yes
            ):
                if _sop_terms_have_error_or_poison(
                    pa_aff,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    err_state,
                ) or _sop_terms_have_error_or_poison(
                    pb_aff,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    err_state,
                ):
                    return False
                if rt_a.is_valid() and rt_b.is_valid() and rt_a != rt_b:
                    work.append((rt_a, rt_b, False))
                return True

    var n_a = expr_store.nodes[Int(pa.raw)]
    var n_b = expr_store.nodes[Int(pb.raw)]
    if case .upcast(ea_u, _) = n_a:
        return _unify_param_exprs(
            ea_u,
            pb,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
            depth + 1,
        )
    if case .downcast(ea_d, _) = n_a:
        return _unify_param_exprs(
            ea_d,
            pb,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
            depth + 1,
        )
    if case .upcast(eb_u, _) = n_b:
        return _unify_param_exprs(
            pa,
            eb_u,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
            depth + 1,
        )
    if case .downcast(eb_d, _) = n_b:
        return _unify_param_exprs(
            pa,
            eb_d,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
            depth + 1,
        )
    if case .value(va) = n_a:
        if case .symbolic_param_expr(sa) = va:
            return _unify_param_exprs(
                sa,
                pb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    if case .value(vb) = n_b:
        if case .symbolic_param_expr(sb) = vb:
            return _unify_param_exprs(
                pa,
                sb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )

    # Unify equivalent type-parameter encodings (`param_decl_ref(d)` vs `type_val(param_decl_type(d))`
    # / `type_param(param_decl_type(d))`, and `type_val(t)` vs `type_param(t)`).
    if case .param_decl_ref(da, _) = n_a:
        var tb_eq = TypeId.INVALID
        match n_b:
            case .value(.type_val(tb)) | .value(
                .singleton_val(tb)
            ) | .type_param(tb, _):
                tb_eq = tb
            case _:
                pass
        if tb_eq.is_valid():
            var tbc = type_arena.resolve_canonical(tb_eq)
            if tbc.is_valid() and Int(tbc.raw) < Int(type_arena.count()):
                if case .param_decl_type(db) = type_arena.get(tbc).kind:
                    if da == db:
                        return True
                elif case .type_projection(_, _, tp_pe_b) = (
                    type_arena.get(tbc).kind
                ):
                    if tp_pe_b.is_valid():
                        return _unify_param_exprs(
                            pa,
                            tp_pe_b,
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                            depth + 1,
                        )
    if case .param_decl_ref(db, _) = n_b:
        var ta_eq = TypeId.INVALID
        match n_a:
            case .value(.type_val(ta)) | .value(
                .singleton_val(ta)
            ) | .type_param(ta, _):
                ta_eq = ta
            case _:
                pass
        if ta_eq.is_valid():
            var tac = type_arena.resolve_canonical(ta_eq)
            if tac.is_valid() and Int(tac.raw) < Int(type_arena.count()):
                if case .param_decl_type(da) = type_arena.get(tac).kind:
                    if da == db:
                        return True
                elif case .type_projection(_, _, tp_pe_a) = (
                    type_arena.get(tac).kind
                ):
                    if tp_pe_a.is_valid():
                        return _unify_param_exprs(
                            tp_pe_a,
                            pb,
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                            depth + 1,
                        )
    if case .type_param(t0a, _) = n_a:
        if case .value(.type_val(t0b)) = n_b:
            work.append((t0a, t0b, False))
            return True
    if case .type_param(t0b, _) = n_b:
        if case .value(.type_val(t0a)) = n_a:
            work.append((t0a, t0b, False))
            return True

    if case .value(va) = n_a:
        if case .value(vb) = n_b:
            if case .error_pval(_) = va:
                return False
            if case .error_pval(_) = vb:
                return False
            if case .type_val(ta) = va:
                if case .type_val(tb) = vb:
                    work.append((ta, tb, False))
                    return True
                if case .singleton_val(tb) = vb:
                    work.append((ta, tb, False))
                    return True
            if case .singleton_val(ta) = va:
                if case .singleton_val(tb) = vb:
                    work.append((ta, tb, False))
                    return True
                if case .type_val(tb) = vb:
                    work.append((ta, tb, False))
                    return True
            if case .some(ia) = _unwrap_builtin_int_scalar(
                va, type_arena, expr_store
            ):
                if case .some(ib) = _unwrap_builtin_int_scalar(
                    vb, type_arena, expr_store
                ):
                    return ia == ib
            if case .some(dta) = _unwrap_builtin_dtype_scalar(
                va, type_arena, expr_store
            ):
                if case .some(dtb) = _unwrap_builtin_dtype_scalar(
                    vb, type_arena, expr_store
                ):
                    return dta == dtb
            if case .bool_val(ba) = va:
                if case .bool_val(bb) = vb:
                    return ba == bb
            if case .string_val(sa) = va:
                if case .string_val(sb) = vb:
                    return sa == sb
            if case .float_val(fa, _) = va:
                if case .float_val(fb, _) = vb:
                    return bitcast[.float64](fa) == bitcast[.float64](fb)
            if case .origin_val(oa) = va:
                if case .origin_val(ob) = vb:
                    return _unify_origins_sema(
                        oa,
                        ob,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    )
            if case .origin_set_val(osa) = va:
                if case .origin_set_val(osb) = vb:
                    var sa = origin_arena.snapshot_origin_set(osa)
                    var sb = origin_arena.snapshot_origin_set(osb)
                    return _unify_origin_set_elems(
                        ImmSpan(sa),
                        ImmSpan(sb),
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    )
            if case .struct_val(sta, fsa) = va:
                if case .struct_val(stb, fsb) = vb:
                    if fsa.count != fsb.count:
                        return False
                    work.append((sta, stb, False))
                    var fas = expr_store._snapshot_args(fsa)
                    var fbs = expr_store._snapshot_args(fsb)
                    for fi in range(len(fas)):
                        if not _unify_param_exprs(
                            fas[fi],
                            fbs[fi],
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                            depth + 1,
                        ):
                            return False
                    return True
            if case .enum_val(ea, ta, fsa) = va:
                if case .enum_val(eb, tb, fsb) = vb:
                    if ta != tb or fsa.count != fsb.count:
                        return False
                    work.append((ea, eb, False))
                    var fas = expr_store._snapshot_args(fsa)
                    var fbs = expr_store._snapshot_args(fsb)
                    for fi in range(len(fas)):
                        if not _unify_param_exprs(
                            fas[fi],
                            fbs[fi],
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                            depth + 1,
                        ):
                            return False
                    return True
            if case .param_list_val(_, psa) = va:
                if case .param_list_val(_, psb) = vb:
                    if psa.count != psb.count:
                        return False
                    var pas = expr_store._snapshot_args(psa)
                    var pbs = expr_store._snapshot_args(psb)
                    for pi in range(len(pas)):
                        if not _unify_param_exprs(
                            pas[pi],
                            pbs[pi],
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                            depth + 1,
                        ):
                            return False
                    return True
            if case .ref_pack_val(sa, oa) = va:
                if case .ref_pack_val(sb, ob) = vb:
                    if not _unify_origins_sema(
                        oa,
                        ob,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    ):
                        return False
                    var osa = origin_arena.snapshot_origin_set(sa)
                    var osb = origin_arena.snapshot_origin_set(sb)
                    return _unify_origin_set_elems(
                        ImmSpan(osa),
                        ImmSpan(osb),
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    )
            if case .generator_val(da, sa) = va:
                if case .generator_val(db, sb) = vb:
                    if da != db or sa.count != sb.count:
                        return False
                    var pas = expr_store._snapshot_args(sa)
                    var pbs = expr_store._snapshot_args(sb)
                    for pi in range(len(pas)):
                        if not _unify_param_exprs(
                            pas[pi],
                            pbs[pi],
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                            depth + 1,
                        ):
                            return False
                    return True
            if case .none_val() = va:
                if case .none_val() = vb:
                    return True
            if case .ellipsis_val() = va:
                if case .ellipsis_val() = vb:
                    return True
            if case .target_val(ta) = va:
                if case .target_val(tb) = vb:
                    return ta == tb
            if case .build_info_val(ba) = va:
                if case .build_info_val(bb) = vb:
                    return ba == bb
            if case .mem_ref_val(ma, ta) = va:
                if case .mem_ref_val(mb, tb) = vb:
                    if ma != mb:
                        return False
                    work.append((ta, tb, False))
                    return True
    elif case .param_decl_ref(da, _) = n_a:
        if case .param_decl_ref(db, _) = n_b:
            return da == db
    elif case .param_index_ref(da, ia, _) = n_a:
        if case .param_index_ref(db, ib, _) = n_b:
            return da == db and ia == ib
    elif case .param_op(opa, span_a, rta) = n_a:
        if case .param_op(opb, span_b, rtb) = n_b:
            if opa != opb or span_a.count != span_b.count:
                return False
            if rta.is_valid() != rtb.is_valid():
                return False
            var aas = expr_store._snapshot_args(span_a)
            var abs = expr_store._snapshot_args(span_b)
            for i in range(len(aas)):
                if not _unify_param_exprs(
                    aas[i],
                    abs[i],
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                ):
                    return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .apply(fa, span_a, rta) = n_a:
        if case .apply(fb, span_b, rtb) = n_b:
            if span_a.count != span_b.count:
                return False
            if not _unify_param_exprs(
                fa,
                fb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            var aas = expr_store._snapshot_args(span_a)
            var abs = expr_store._snapshot_args(span_b)
            for i in range(len(aas)):
                if not _unify_param_exprs(
                    aas[i],
                    abs[i],
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                ):
                    return False
            if rta.is_valid() and rtb.is_valid():
                var skip_rt_unify = False
                var rt_pair = (rta, rtb)
                for rti in range(2):
                    var rt_cur = rt_pair[0] if rti == 0 else rt_pair[1]
                    var rt_can = type_arena.resolve_canonical(rt_cur)
                    if rt_can.is_valid() and Int(rt_can.raw) < Int(
                        type_arena.count()
                    ):
                        if case .struct_type(_, rt_psp) = type_arena.get(
                            rt_can
                        ).kind:
                            var rt_pv = type_arena.param_slice_view(rt_psp)
                            for rpi in range(len(rt_pv)):
                                if not rt_pv[rpi].is_valid():
                                    skip_rt_unify = True
                                    break
                    if skip_rt_unify:
                        break
                if not skip_rt_unify:
                    work.append((rta, rtb, False))
            return True
    elif case .quote_node(ia) = n_a:
        if case .quote_node(ib) = n_b:
            return _unify_param_exprs(
                ia,
                ib,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .origin_set_union(ia) = n_a:
        if case .origin_set_union(ib) = n_b:
            return _unify_param_exprs(
                ia,
                ib,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .unpacked(ia) = n_a:
        if case .unpacked(ib) = n_b:
            return _unify_param_exprs(
                ia,
                ib,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .param_list_size(ia) = n_a:
        if case .param_list_size(ib) = n_b:
            return _unify_param_exprs(
                ia,
                ib,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .param_identical(sa) = n_a:
        if case .param_identical(sb) = n_b:
            if sa.count != sb.count:
                return False
            var aas = expr_store._snapshot_args(sa)
            var abs = expr_store._snapshot_args(sb)
            for i in range(len(aas)):
                if not _unify_param_exprs(
                    aas[i],
                    abs[i],
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                ):
                    return False
            return True
    elif case .param_list_concat(sa, rta) = n_a:
        if case .param_list_concat(sb, rtb) = n_b:
            if sa.count != sb.count or rta.is_valid() != rtb.is_valid():
                return False
            var aas = expr_store._snapshot_args(sa)
            var abs = expr_store._snapshot_args(sb)
            for i in range(len(aas)):
                if not _unify_param_exprs(
                    aas[i],
                    abs[i],
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                ):
                    return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .param_list_get(la, ia, rta) = n_a:
        if case .param_list_get(lb, ib, rtb) = n_b:
            if rta.is_valid() != rtb.is_valid():
                return False
            if not _unify_param_exprs(
                la,
                lb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ) or not _unify_param_exprs(
                ia,
                ib,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .param_list_tabulate(ca, ma, rta) = n_a:
        if case .param_list_tabulate(cb, mb, rtb) = n_b:
            if rta.is_valid() != rtb.is_valid():
                return False
            if not _unify_param_exprs(
                ca,
                cb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ) or not _unify_param_exprs(
                ma,
                mb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .param_list_reduce(la, ia, ma, rta) = n_a:
        if case .param_list_reduce(lb, ib, mb, rtb) = n_b:
            if rta.is_valid() != rtb.is_valid():
                return False
            if (
                not _unify_param_exprs(
                    la,
                    lb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                )
                or not _unify_param_exprs(
                    ia,
                    ib,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                )
                or not _unify_param_exprs(
                    ma,
                    mb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                )
            ):
                return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .type_conforms_to_trait(ea, ta) = n_a:
        if case .type_conforms_to_trait(eb, tb) = n_b:
            if ta != tb:
                return False
            return _unify_param_exprs(
                ea,
                eb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .upcast(ea, ta) = n_a:
        if case .upcast(eb, tb) = n_b:
            if ta != tb:
                return False
            return _unify_param_exprs(
                ea,
                eb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .downcast(ea, ta) = n_a:
        if case .downcast(eb, tb) = n_b:
            if ta != tb:
                return False
            return _unify_param_exprs(
                ea,
                eb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .is_refined_type(ea, ta) = n_a:
        if case .is_refined_type(eb, tb) = n_b:
            if ta != tb:
                return False
            return _unify_param_exprs(
                ea,
                eb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            )
    elif case .struct_extract(ba, fa, rta) = n_a:
        if case .struct_extract(bb, fb, rtb) = n_b:
            if fa != fb or rta.is_valid() != rtb.is_valid():
                return False
            if not _unify_param_exprs(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .struct_extract_named(ba, fa, rta) = n_a:
        if case .struct_extract_named(bb, fb, rtb) = n_b:
            if fa != fb:
                return False
            if not _unify_param_exprs(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if rta.is_valid() and rtb.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .get_witness(ba, ta, da, rta) = n_a:
        if case .get_witness(bb, tb, db, rtb) = n_b:
            if ta != tb or da != db or rta.is_valid() != rtb.is_valid():
                return False
            if not _unify_param_exprs(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .reflect_query(qa, ba, fa, axa, rta) = n_a:
        if case .reflect_query(qb, bb, fb, axb, rtb) = n_b:
            if (
                qa != qb
                or rta.is_valid() != rtb.is_valid()
                or axa.is_valid() != axb.is_valid()
                or (not axa.is_valid() and fa != fb)
            ):
                return False
            if axa.is_valid() and not _unify_param_exprs(
                axa,
                axb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if not _unify_param_exprs(
                ba,
                bb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            if rta.is_valid():
                work.append((rta, rtb, False))
            return True
    elif case .origin_eq(oaa, oab) = n_a:
        if case .origin_eq(oba, obb) = n_b:
            return _unify_origins_sema(
                oaa,
                oba,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
            ) and _unify_origins_sema(
                oab,
                obb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
            )
    elif case .type_param(t0a, t1a) = n_a:
        if case .type_param(t0b, t1b) = n_b:
            work.append((t0a, t0b, False))
            work.append((t1a, t1b, False))
            return True
    elif case .bind_params(fa, aa, ba) = n_a:
        if case .bind_params(fb, ab, bb) = n_b:
            if aa.count != ab.count or ba.count != bb.count:
                return False
            if not _unify_param_exprs(
                fa,
                fb,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
                depth + 1,
            ):
                return False
            var aas = expr_store._snapshot_args(aa)
            var abs = expr_store._snapshot_args(ab)
            for i in range(len(aas)):
                if not _unify_param_exprs(
                    aas[i],
                    abs[i],
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                ):
                    return False
            var bas = expr_store._snapshot_args(ba)
            var bbs = expr_store._snapshot_args(bb)
            for i in range(len(bas)):
                if not _unify_param_exprs(
                    bas[i],
                    bbs[i],
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                    depth + 1,
                ):
                    return False
            return True
    return False


def _unify_fn_param_slices(
    pa: SliceSpan,
    pb: SliceSpan,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId, Bool]],
    has_assump: Bool,
    mut err_state: _UnifyErrorState,
) -> Bool:
    if pa.count != pb.count:
        return False
    var pav = type_arena.fn_param_slice_view(pa)
    var pbv = type_arena.fn_param_slice_view(pb)
    var a_specs = List[FnParamSpec](capacity=len(pav))
    var b_specs = List[FnParamSpec](capacity=len(pbv))
    for i in range(len(pav)):
        a_specs.append(pav[i])
        b_specs.append(pbv[i])
    for i in range(len(a_specs)):
        ref sa = a_specs[i]
        ref sb = b_specs[i]
        if sa.convention != sb.convention or sa.passing != sb.passing:
            return False
        if sa.passing == PassingKind.kw_only and sa.name_sym != sb.name_sym:
            return False
        if sa.has_default != sb.has_default:
            return False
        if sa.default_expr.is_valid() != sb.default_expr.is_valid():
            return False
        if sa.default_expr.is_valid():
            if not _unify_param_exprs(
                sa.default_expr,
                sb.default_expr,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                work,
                has_assump,
                err_state,
            ):
                return False
        work.append((sa.type_id, sb.type_id, False))
    return True


def _unify_fn_metadata(
    ma_idx: UInt32,
    mb_idx: UInt32,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId, Bool]],
    has_assump: Bool,
    mut err_state: _UnifyErrorState,
) -> Bool:
    if ma_idx == mb_idx:
        if not type_arena.has_fn_metadata(ma_idx):
            return True
        var meta = type_arena.fn_metadata(ma_idx)
        if meta.error_type.is_valid():
            if _has_error_or_eq_poison(
                UInt8(0),
                meta.error_type.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ):
                return False
        if not meta.capture_origins.is_empty():
            var caps = origin_arena.snapshot_origin_set(meta.capture_origins)
            for ci in range(len(caps)):
                if case .parametric(cp) = caps[ci].mutability:
                    if _has_error_or_eq_poison(
                        UInt8(1),
                        cp.raw,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        err_state,
                    ):
                        return False
                if caps[ci].origin.is_valid():
                    if _has_error_or_eq_poison(
                        UInt8(2),
                        caps[ci].origin.raw,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        err_state,
                    ):
                        return False
        var attrs = type_arena.param_slice_view(meta.arg_attrs_span)
        var attr_ids = List[ParamExprId](capacity=len(attrs))
        for i in range(len(attrs)):
            attr_ids.append(attrs[i])
        for i in range(len(attr_ids)):
            if _has_error_or_eq_poison(
                UInt8(1),
                attr_ids[i].raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ):
                return False
        if not meta.access_sets.is_empty():
            var as_v = type_arena.access_set_view(meta.access_sets)
            var as_list = List[OriginAccessSetEntry](capacity=len(as_v))
            for i in range(len(as_v)):
                as_list.append(as_v[i])
            for i in range(len(as_list)):
                if case .origin_param(ro) = as_list[i].root:
                    if ro.is_valid() and _has_error_or_eq_poison(
                        UInt8(2),
                        ro.raw,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        err_state,
                    ):
                        return False
                if not as_list[i].allowed.is_empty():
                    var ao_v = type_arena.access_origin_view(as_list[i].allowed)
                    var ao_list = List[OriginId](capacity=len(ao_v))
                    for j in range(len(ao_v)):
                        ao_list.append(ao_v[j])
                    for j in range(len(ao_list)):
                        if ao_list[j].is_valid() and _has_error_or_eq_poison(
                            UInt8(2),
                            ao_list[j].raw,
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            err_state,
                        ):
                            return False
        return True

    if not type_arena.has_fn_metadata(ma_idx) or not type_arena.has_fn_metadata(
        mb_idx
    ):
        return False

    var meta_a = type_arena.fn_metadata(ma_idx)
    var meta_b = type_arena.fn_metadata(mb_idx)
    if (
        meta_a.is_comptime_only != meta_b.is_comptime_only
        or meta_a.is_static != meta_b.is_static
        or meta_a.is_implicit != meta_b.is_implicit
        or meta_a.is_c_abi != meta_b.is_c_abi
        or meta_a.is_thin != meta_b.is_thin
        or meta_a.is_async != meta_b.is_async
        or meta_a.num_implicit_origin_decls != meta_b.num_implicit_origin_decls
        or meta_a.nested_origin_access != meta_b.nested_origin_access
        or meta_a.access_sets != meta_b.access_sets
        or meta_a.defines_interior_origins != meta_b.defines_interior_origins
        or meta_a.named_out_arg_idx != meta_b.named_out_arg_idx
        or meta_a.allow_legacy_any_origin_fields
        != meta_b.allow_legacy_any_origin_fields
    ):
        return False

    if meta_a.error_type.is_valid():
        if _has_error_or_eq_poison(
            UInt8(0),
            meta_a.error_type.raw,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        ):
            return False
    if meta_b.error_type.is_valid():
        if _has_error_or_eq_poison(
            UInt8(0),
            meta_b.error_type.raw,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        ):
            return False

    # MOCO-4470: `raises Never` normalizes to non-raising
    var eff_raising_a = meta_a.is_raising and not _is_never_type(
        type_arena, meta_a.error_type
    )
    var eff_raising_b = meta_b.is_raising and not _is_never_type(
        type_arena, meta_b.error_type
    )
    if eff_raising_a != eff_raising_b:
        return False
    if eff_raising_a and eff_raising_b:
        if meta_a.error_type.is_valid() != meta_b.error_type.is_valid():
            return False
        if meta_a.error_type.is_valid():
            work.append((meta_a.error_type, meta_b.error_type, False))

    # Capture origins unification
    var cap_a = origin_arena.snapshot_origin_set(meta_a.capture_origins)
    var cap_b = origin_arena.snapshot_origin_set(meta_b.capture_origins)
    if not _unify_origin_set_elems(
        ImmSpan(cap_a),
        ImmSpan(cap_b),
        eval_ctx,
        type_arena,
        expr_store,
        origin_arena,
        work,
        has_assump,
        err_state,
    ):
        return False

    # MOCO-4022: arg_attrs_span unification
    if meta_a.arg_attrs_span.count != meta_b.arg_attrs_span.count:
        return False
    var attrs_a_v = type_arena.param_slice_view(meta_a.arg_attrs_span)
    var attrs_b_v = type_arena.param_slice_view(meta_b.arg_attrs_span)
    var attrs_a = List[ParamExprId](capacity=len(attrs_a_v))
    var attrs_b = List[ParamExprId](capacity=len(attrs_b_v))
    for i in range(len(attrs_a_v)):
        attrs_a.append(attrs_a_v[i])
        attrs_b.append(attrs_b_v[i])
    for i in range(len(attrs_a)):
        if not _unify_param_exprs(
            attrs_a[i],
            attrs_b[i],
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            work,
            has_assump,
            err_state,
        ):
            return False

    return True


def unify_types(
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    lhs: TypeId,
    rhs: TypeId,
) -> Bool:
    """Convenience overload creating a local empty OriginArena."""
    var dummy_origins = OriginArena(0, 0)
    return unify_types(
        m4, eval_ctx, type_arena, expr_store, dummy_origins, lhs, rhs
    )


def unify_types(
    mut m4: M4InferenceState,
    mut eval_ctx: EvalContext,
    mut type_arena: TypeArena,
    mut expr_store: ParamExprStore,
    mut origin_arena: OriginArena,
    lhs: TypeId,
    rhs: TypeId,
    std_none_decl: DeclId = DeclId.INVALID,
) -> Bool:
    """O(|V|) DAG-memoized type unification parameterized by WhereAssumptionSet.

    - Bypasses `m4.unify_memo` reads and writes when `m4.trial_depth > 0` or `eval_ctx.assumptions.has_assumptions()` (MOCO-4355, M8 Wave 1A).
    - Checks nested `ErrorType(DiagId)` / `ErrorPVal(DiagId)` even when `lc == rc` (Rule E3).
    - Implements `MOCO-4470` (`raises Never` normalization) and `MOCO-4022` (`arg_attrs_span` + `capture_origins`).
    - Caches all intermediate and root pairs into `m4.unify_memo` on post-order exit when rigid & acyclic.
    """
    var lc = type_arena.resolve_canonical(lhs)
    var rc = type_arena.resolve_canonical(rhs)
    if not lc.is_valid() or not rc.is_valid():
        return False
    if Int(lc.raw) >= Int(type_arena.count()) or Int(rc.raw) >= Int(
        type_arena.count()
    ):
        return False
    if type_arena.is_error_type(lc) or type_arena.is_error_type(rc):
        return False

    var has_assump = eval_ctx.assumptions.has_assumptions()
    var can_use_memo = m4.trial_depth == 0 and not has_assump
    var root_key = TypePairKey(lc, rc)
    if can_use_memo:
        if case .some(cached) = m4.unify_memo.find(root_key):
            return cached

    var err_state = _UnifyErrorState()
    if has_assump:
        _sync_eq_poison_for_unify(
            eval_ctx.assumptions,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        )

    if lc == rc:
        var has_err = _has_error_or_eq_poison(
            UInt8(0),
            lc.raw,
            eval_ctx,
            type_arena,
            expr_store,
            origin_arena,
            err_state,
        )
        var ok_same = not has_err
        if can_use_memo:
            m4.unify_memo[root_key] = ok_same
        return ok_same

    var work = List[Tuple[TypeId, TypeId, Bool]]()
    var visiting = Set[TypePairKey]()
    var visited_true = Set[TypePairKey]()
    var saw_cycle = False
    work.append((lc, rc, False))

    while len(work) > 0:
        var item = work.pop()
        var a = type_arena.resolve_canonical(item[0])
        var b = type_arena.resolve_canonical(item[1])
        var is_exit = item[2]
        var key = TypePairKey(a, b)

        if is_exit:
            visiting.discard(key)
            visited_true.add(key)
            if can_use_memo and not saw_cycle:
                m4.unify_memo[key] = True
            continue

        if not a.is_valid() or not b.is_valid():
            if can_use_memo:
                m4.unify_memo[root_key] = False
            return False
        if Int(a.raw) >= Int(type_arena.count()) or Int(b.raw) >= Int(
            type_arena.count()
        ):
            if can_use_memo:
                m4.unify_memo[root_key] = False
            return False
        if type_arena.is_error_type(a) or type_arena.is_error_type(b):
            if can_use_memo:
                m4.unify_memo[key] = False
                m4.unify_memo[root_key] = False
            return False

        if a == b:
            if _has_error_or_eq_poison(
                UInt8(0),
                a.raw,
                eval_ctx,
                type_arena,
                expr_store,
                origin_arena,
                err_state,
            ):
                if can_use_memo:
                    m4.unify_memo[key] = False
                    m4.unify_memo[root_key] = False
                return False
            if can_use_memo and not saw_cycle:
                m4.unify_memo[key] = True
            continue

        if can_use_memo:
            if case .some(cached) = m4.unify_memo.find(key):
                if not cached:
                    m4.unify_memo[root_key] = False
                    return False
                continue

        if key in visiting:
            saw_cycle = True
            continue
        if key in visited_true:
            continue

        if has_assump:
            var pa = expr_store.make_type(a)
            var pb = expr_store.make_type(b)
            var assump_eq = (
                eval_ctx.assumptions.are_identical_under_assumptions(pa, pb)
            )
            if not assump_eq:
                var ea = _type_to_param_expr_for_assump(
                    a, type_arena, expr_store
                )
                var eb = _type_to_param_expr_for_assump(
                    b, type_arena, expr_store
                )
                assump_eq = (
                    eval_ctx.assumptions.are_identical_under_assumptions(ea, eb)
                )
            if assump_eq:
                if _has_error_or_eq_poison(
                    UInt8(0),
                    a.raw,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    err_state,
                ) or _has_error_or_eq_poison(
                    UInt8(0),
                    b.raw,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    err_state,
                ):
                    return False
                visited_true.add(key)
                continue

        var ka = type_arena.get(a).kind
        var kb = type_arena.get(b).kind

        visiting.add(key)
        work.append((a, b, True))

        var matched = True
        match (ka, kb):
            case (.struct_type(da, pa_span), .struct_type(db, pb_span)):
                if da != db or pa_span.count != pb_span.count:
                    matched = False
                else:
                    var pav = type_arena.param_slice_view(pa_span)
                    var pbv = type_arena.param_slice_view(pb_span)
                    var pa_list = List[ParamExprId](capacity=len(pav))
                    var pb_list = List[ParamExprId](capacity=len(pbv))
                    for i in range(len(pav)):
                        pa_list.append(pav[i])
                        pb_list.append(pbv[i])
                    for i in range(len(pa_list)):
                        if not _unify_param_exprs(
                            pa_list[i],
                            pb_list[i],
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                        ):
                            matched = False
                            break

            case (.fn_type(pa, aa, ra, ma_idx), .fn_type(pb, ab, rb, mb_idx)):
                if not _unify_fn_metadata(
                    ma_idx,
                    mb_idx,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False
                elif not _unify_fn_param_slices(
                    pa,
                    pb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False
                elif not _unify_fn_param_slices(
                    aa,
                    ab,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False
                else:
                    work.append((ra, rb, False))

            case (.tuple_type(sa), .tuple_type(sb)):
                if sa.count != sb.count:
                    matched = False
                else:
                    var av = type_arena.type_slice_view(sa)
                    var bv = type_arena.type_slice_view(sb)
                    for i in range(len(av) - 1, -1, -1):
                        work.append((av[i], bv[i], False))

            case (.pointer_type(ia, aa, nna), .pointer_type(ib, ab, nnb)):
                if aa != ab or nna != nnb:
                    matched = False
                else:
                    work.append((ia, ib, False))

            case (.ref_type(ia, oa, aa), .ref_type(ib, ob, ab)):
                if aa != ab:
                    matched = False
                elif not _unify_origins_sema(
                    oa,
                    ob,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False
                else:
                    work.append((ia, ib, False))

            case (.ref_pack(ea, oa, aa), .ref_pack(eb, ob, ab)):
                if aa != ab:
                    matched = False
                elif not _unify_origins_sema(
                    oa,
                    ob,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False
                elif not _unify_param_exprs(
                    ea,
                    eb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (.trait_intersection(sa), .trait_intersection(sb)):
                if sa.count != sb.count:
                    matched = False
                else:
                    var av = type_arena.trait_ref_slice_view(sa)
                    var bv = type_arena.trait_ref_slice_view(sb)
                    for i in range(len(av)):
                        if av[i] != bv[i]:
                            matched = False
                            break

            case (.some_trait(ia), .some_trait(ib)):
                work.append((ia, ib, False))

            case (.meta_type(ia), .meta_type(ib)):
                work.append((ia, ib, False))

            case (.param_list_type(ia), .param_list_type(ib)):
                work.append((ia, ib, False))

            case (.fn_literal(da, sa), .fn_literal(db, sb)):
                if da != db or sa.count != sb.count:
                    matched = False
                else:
                    var pav = type_arena.param_slice_view(sa)
                    var pbv = type_arena.param_slice_view(sb)
                    var pa_list = List[ParamExprId](capacity=len(pav))
                    var pb_list = List[ParamExprId](capacity=len(pbv))
                    for i in range(len(pav)):
                        pa_list.append(pav[i])
                        pb_list.append(pbv[i])
                    for i in range(len(pa_list)):
                        if not _unify_param_exprs(
                            pa_list[i],
                            pb_list[i],
                            eval_ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            err_state,
                        ):
                            matched = False
                            break

            case (.generator_type(pa, ba, ca), .generator_type(pb, bb, cb)):
                if ca.count != cb.count:
                    matched = False
                else:
                    var cav = type_arena.constraint_slice_view(ca)
                    var cbv = type_arena.constraint_slice_view(cb)
                    for i in range(len(cav)):
                        if cav[i] != cbv[i]:
                            matched = False
                            break
                    if matched and not _unify_fn_param_slices(
                        pa,
                        pb,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    ):
                        matched = False
                    if matched:
                        work.append((ba, bb, False))

            case (
                .func_gen_type_builder(a0, a1, a2, a3, a4, a5),
                .func_gen_type_builder(b0, b1, b2, b3, b4, b5),
            ):
                var alist: List[ParamExprId] = [a0, a1, a2, a3, a4, a5]
                var blist: List[ParamExprId] = [b0, b1, b2, b3, b4, b5]
                for i in range(6):
                    if alist[i].is_valid() != blist[i].is_valid():
                        matched = False
                        break
                    if alist[i].is_valid() and not _unify_param_exprs(
                        alist[i],
                        blist[i],
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    ):
                        matched = False
                        break

            case (.type_signature(pa), .type_signature(pb)):
                if not _unify_fn_param_slices(
                    pa,
                    pb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (.origin_type(ma), .origin_type(mb)):
                if not _unify_origin_mutability(
                    ma,
                    mb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (.type_projection(ba, da, aa), .type_projection(bb, db, ab)):
                var tp_pe_equiv = False
                if (
                    da.is_valid()
                    and da == db
                    and aa.is_valid() != ab.is_valid()
                ):
                    var only_pe = aa if aa.is_valid() else ab
                    if Int(only_pe.raw) < len(expr_store.nodes):
                        if case .param_decl_ref(opd_tp, _) = expr_store.nodes[
                            Int(only_pe.raw)
                        ]:
                            if opd_tp == da:
                                tp_pe_equiv = True
                if da != db or (
                    aa.is_valid() != ab.is_valid() and not tp_pe_equiv
                ):
                    matched = False
                elif (
                    aa.is_valid()
                    and ab.is_valid()
                    and not _unify_param_exprs(
                        aa,
                        ab,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    )
                ):
                    matched = False
                else:
                    work.append((ba, bb, False))

            case (.simd_type(wa, da), .simd_type(wb, db)):
                if not _unify_param_exprs(
                    wa,
                    wb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ) or not _unify_param_exprs(
                    da,
                    db,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (.pop_array_type(sa, ea), .pop_array_type(sb, eb)):
                if not _unify_param_exprs(
                    sa,
                    sb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False
                else:
                    work.append((ea, eb, False))

            case (.variant_type(ea), .variant_type(eb)):
                if not _unify_param_exprs(
                    ea,
                    eb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (.untagged_union_type(ea), .untagged_union_type(eb)):
                if not _unify_param_exprs(
                    ea,
                    eb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (.pop_union_type(ea), .pop_union_type(eb)):
                if not _unify_param_exprs(
                    ea,
                    eb,
                    eval_ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    work,
                    has_assump,
                    err_state,
                ):
                    matched = False

            case (
                .kgen_struct_type(ea, ma, aa, da),
                .kgen_struct_type(eb, mb, ab, db),
            ):
                if (
                    da != db
                    or ea.is_valid() != eb.is_valid()
                    or ma.is_valid() != mb.is_valid()
                    or aa.is_valid() != ab.is_valid()
                ):
                    matched = False
                else:
                    if ea.is_valid() and not _unify_param_exprs(
                        ea,
                        eb,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    ):
                        matched = False
                    elif ma.is_valid() and not _unify_param_exprs(
                        ma,
                        mb,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    ):
                        matched = False
                    elif aa.is_valid() and not _unify_param_exprs(
                        aa,
                        ab,
                        eval_ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                        err_state,
                    ):
                        matched = False

            case (.none_type(), .struct_type(db, pb_span)):
                if not (
                    std_none_decl.is_valid()
                    and db == std_none_decl
                    and pb_span.is_empty()
                ):
                    matched = False

            case (.struct_type(da, pa_span), .none_type()):
                if not (
                    std_none_decl.is_valid()
                    and da == std_none_decl
                    and pa_span.is_empty()
                ):
                    matched = False

            case _:
                if ka != kb:
                    matched = False

        if not matched:
            if can_use_memo:
                m4.unify_memo[key] = False
                m4.unify_memo[root_key] = False
            return False

    if can_use_memo and not saw_cycle:
        m4.unify_memo[root_key] = True
    return True


def _origin_perm_for_subtype(origins: OriginArena, oid: OriginId) -> AccessPerm:
    if not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return AccessPerm.mut
    if origins.mutability_of(oid) == OriginMutability.imm():
        return AccessPerm.imm
    return AccessPerm.mut


def _arg_default_perm_for_subtype(
    spec: FnParamSpec, types: TypeArena, origins: OriginArena
) -> AccessPerm:
    if (
        spec.convention == ArgConvention.mut
        or spec.convention == ArgConvention.owned_var
        or spec.convention == ArgConvention.out
        or spec.convention == ArgConvention.deinit_arg
    ):
        return AccessPerm.mut
    if spec.convention == ArgConvention.ref_arg:
        if spec.type_id.is_valid() and Int(spec.type_id.raw) < Int(
            types.count()
        ):
            var ct = types.resolve_canonical(spec.type_id)
            if ct.is_valid() and Int(ct.raw) < Int(types.count()):
                if case .ref_type(_, ro, _) = types.get(ct).kind:
                    if (
                        ro.is_valid()
                        and Int(ro.raw) < Int(origins.count())
                        and origins.mutability_of(ro) == OriginMutability.mut()
                    ):
                        return AccessPerm.mut
        return AccessPerm.imm
    return AccessPerm.imm


def _access_roots_equal_for_subtype(
    origins: OriginArena, a: OriginAccessRoot, b: OriginAccessRoot
) -> Bool:
    match (a, b):
        case (.arg_storage(sa), .arg_storage(sb)):
            return sa == sb
        case (.origin_param(oa), .origin_param(ob)):
            return origins._same_origin_modulo_mutability(oa, ob)
        case (.nested_all(), .nested_all()):
            return True
        case _:
            return False


def _access_sets_subtype_dir(
    a_args: List[FnParamSpec],
    a_meta: FnMetadata,
    e_args: List[FnParamSpec],
    e_meta: FnMetadata,
    types: TypeArena,
    origins: OriginArena,
) -> Bool:
    """Checks directional access-set inclusion `A(actual) ⊆ A(expected)`
    mirroring `LITUtils.cpp:448-495` (`areArgumentAccessesSubtype`).
    """
    if e_meta.access_sets.is_empty():
        return True
    var e_sets = types.access_set_view(e_meta.access_sets)
    var a_sets = types.access_set_view(a_meta.access_sets)
    for ei in range(len(e_sets)):
        var e_ent = e_sets[ei]
        var e_allowed = types.access_origin_view(e_ent.allowed)
        var found_a = -1
        for ai in range(len(a_sets)):
            if _access_roots_equal_for_subtype(
                origins, a_sets[ai].root, e_ent.root
            ):
                found_a = ai
                break
        if found_a >= 0:
            var a_allowed = types.access_origin_view(a_sets[found_a].allowed)
            for aj in range(len(a_allowed)):
                var a_oid = a_allowed[aj]
                var a_perm = _origin_perm_for_subtype(origins, a_oid)
                var covered = False
                for ej in range(len(e_allowed)):
                    var e_oid = e_allowed[ej]
                    var e_perm = _origin_perm_for_subtype(origins, e_oid)
                    if a_perm.le(e_perm) and origins.covers_readonly(
                        e_oid, a_oid
                    ):
                        covered = True
                        break
                if not covered:
                    return False
        else:
            # `actual` did not refine `e_ent.root` -> `actual` exercises its default!
            match e_ent.root:
                case .arg_storage(slot):
                    if Int(slot) >= len(a_args):
                        continue
                    var def_perm = _arg_default_perm_for_subtype(
                        a_args[Int(slot)], types, origins
                    )
                    var covered = False
                    for ej in range(len(e_allowed)):
                        var e_oid = e_allowed[ej]
                        var e_st = origins.strip_mut_cast(e_oid)
                        if e_st.is_valid() and Int(e_st.raw) < Int(
                            origins.count()
                        ):
                            if case .implicit_origin_ref(d, ix, _) = (
                                origins.get(e_st)
                            ):
                                if (
                                    d == 0
                                    and ix == slot
                                    and def_perm.le(
                                        _origin_perm_for_subtype(origins, e_oid)
                                    )
                                ):
                                    covered = True
                                    break
                    if not covered:
                        return False
                case .origin_param(ro):
                    if (
                        a_meta.nested_origin_access
                        == FnMetadata.NESTED_READ_NONE
                    ):
                        continue
                    var def_perm = AccessPerm.mut
                    if (
                        a_meta.nested_origin_access
                        == FnMetadata.NESTED_READ_ONLY
                        or (
                            ro.is_valid()
                            and Int(ro.raw) < Int(origins.count())
                            and origins.mutability_of(ro)
                            == OriginMutability.imm()
                        )
                    ):
                        def_perm = AccessPerm.imm
                    var covered = False
                    for ej in range(len(e_allowed)):
                        var e_oid = e_allowed[ej]
                        var e_perm = _origin_perm_for_subtype(origins, e_oid)
                        if def_perm.le(e_perm) and origins.covers_readonly(
                            e_oid, ro
                        ):
                            covered = True
                            break
                    if not covered:
                        return False
                case .nested_all():
                    var e_perm = AccessPerm.none if len(
                        e_allowed
                    ) == 0 else _origin_perm_for_subtype(origins, e_allowed[0])
                    var a_perm = AccessPerm.mut
                    if (
                        a_meta.nested_origin_access
                        == FnMetadata.NESTED_READ_NONE
                    ):
                        a_perm = AccessPerm.none
                    elif (
                        a_meta.nested_origin_access
                        == FnMetadata.NESTED_READ_ONLY
                    ):
                        a_perm = AccessPerm.imm
                    if not a_perm.le(e_perm):
                        return False
    return True


def are_fn_access_contracts_compatible(
    a_args: List[FnParamSpec],
    a_meta: FnMetadata,
    e_args: List[FnParamSpec],
    e_meta: FnMetadata,
    invariant: Bool,
    types: TypeArena,
    origins: OriginArena,
) -> Bool:
    """Checks function-type access-contract subtyping (`origin-access-refinement.md`
    §Function types and function convertibility, `LITUtils.cpp:448-495`):
    - `actual.nested_origin_access >= expected.nested_origin_access` (exact if `invariant`)
    - `∀ a ∈ E_actual, ∃ e ∈ E_expected` with `origins.covers_readonly(e, a)` and `a.perm <= e.perm`.
    """
    if invariant:
        if a_meta.nested_origin_access != e_meta.nested_origin_access:
            return False
        if a_meta.access_sets == e_meta.access_sets:
            return True
        return _access_sets_subtype_dir(
            a_args, a_meta, e_args, e_meta, types, origins
        ) and _access_sets_subtype_dir(
            e_args, e_meta, a_args, a_meta, types, origins
        )
    if a_meta.nested_origin_access < e_meta.nested_origin_access:
        return False
    if a_meta.access_sets == e_meta.access_sets:
        return True
    return _access_sets_subtype_dir(
        a_args, a_meta, e_args, e_meta, types, origins
    )
