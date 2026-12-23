"""Phase 4 comptime CF core types, ComptimeEvalDispatch trait, pure AST/IR/dtype helpers."""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.types import (
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_types import (
    strip_string_lit_quotes,
    unwrap_import_decl_cached,
)
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl,
)
from mo_check.loader.import_helpers import ImportedSubmodKey
from mo_check.loader.module_loader import ModuleSpecKind
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstCondClause,
    AstMagicKind,
    AstUnaryOp,
    FileAstArena,
)
from .assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    EvalResult,
)
from .comptime_ffi import ComptimeFFIPolicy
from .comptime_mem import InterpreterState
from .target_env import (
    DefinesTable,
    TargetDescriptor,
)
from .stage1_fold import (
    ApplyInlinerMemo,
    _pvalue_to_param_expr,
    eval_param_expr_with_inliner,
)


@always_inline
def is_unsigned_int_tid_ct(dm: DeclMaterializer, tid: TypeId) -> Bool:
    """Returns True if `tid` is a concrete unsigned integer type (`UInt*`, `SIMD[uint*, _]`, `mlir_int(_, False)` with width > 1).
    """
    if not tid.is_valid():
        return False
    if tid in dm.arenas.param_exprs._unsigned_int_tids:
        return True
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .mlir_int_type(bw, is_signed):
            return bw > 1 and not is_signed
        case .simd_type(dt_e, _):
            if dt_e.is_valid() and Int(dt_e.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                if case .value(.dtype_val(dt)) = dm.arenas.param_exprs.nodes[
                    Int(dt_e.raw)
                ]:
                    return dt == 4 or (
                        (dt & 0x80) != 0 and (dt & 0x40) == 0 and (dt & 1) == 0
                    )
            return False
        case .struct_type(sd_r, psp):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_r
            )
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if StdSymbols.is_unsigned_int_scalar_kind(sk):
                return True
            if (
                sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar
            ) and not psp.is_empty():
                var pv = dm.arenas.types.param_slice_view(psp)
                if pv[0].is_valid() and Int(pv[0].raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    if case .value(.dtype_val(dt)) = (
                        dm.arenas.param_exprs.nodes[Int(pv[0].raw)]
                    ):
                        return dt == 4 or (
                            (dt & 0x80) != 0
                            and (dt & 0x40) == 0
                            and (dt & 1) == 0
                        )
            return False
        case _:
            return False


def _eval_diag_id(res: EvalResult) -> DiagId:
    if case .error_pval(d) = res.value:
        return d
    return DiagId.INVALID


union ComptimeCFOutcomeKind(Equatable, Hashable, ImplicitlyCopyable):
    case normal()
    case returned(PValue)
    case broke()
    case continued()
    case diverged()
    case error_poisoned(DiagId)


enum ComptimeArmDecision(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case taken
    case pruned
    case parametric


@fieldwise_init
struct ComptimeCFResult(Copyable, Deinitable):
    """Result of evaluating a comptime block or control-flow statement."""

    var outcome: ComptimeCFOutcomeKind
    var last_value: PValue
    var pruned_arms: List[Int]
    var promoted_decls: List[DeclId]

    @staticmethod
    def ok(last_val: PValue = PValue.none_val()) -> Self:
        return Self(
            ComptimeCFOutcomeKind.normal(),
            last_val,
            List[Int](),
            List[DeclId](),
        )

    @staticmethod
    def failed(diag_id: DiagId) -> Self:
        return Self(
            ComptimeCFOutcomeKind.error_poisoned(diag_id),
            PValue.error_pval(diag_id),
            List[Int](),
            List[DeclId](),
        )


@fieldwise_init
struct LoopUnrollCaptureBinding(Copyable, Deinitable):
    """MOCO-5088: captures loop-local comptime decl values per unrolled iteration.
    """

    var iteration_idx: UInt64
    var decl_id: DeclId
    var name_sym: UInt32
    var value: PValue
    var lambda_captures: Dict[ExprId, List[Tuple[DeclId, PValue]]]


comptime _CT_LIST_BLOB_TAG: UInt32 = 0x4000_0000


@fieldwise_init
struct _AliasInstEntry(Copyable, Deinitable, Movable):
    var gd: DeclId
    var is_uneval: Bool
    var in_uninst_generic: Bool
    var env_sig: UInt64
    var args: List[PValue]
    var outcome_kind: EvalOutcomeKind
    var val: PValue


@fieldwise_init
struct _ActiveAliasInstKey(Copyable, Deinitable, Movable):
    var gd: DeclId
    var env_sig: UInt64
    var args: List[PValue]


@always_inline
def phase4_stmt_key(file_id: FileId, stmt_id: StmtId) -> UInt64:
    """File-qualified statement key preventing cross-file StmtId collisions (R15).
    """
    return (UInt64(file_id.raw) << 32) | UInt64(stmt_id.raw)


struct Phase4Summary(Copyable, Movable):
    """Typed Phase 4 -> Phase 5 handoff summary (G2 / R15)."""

    var pruned_stmt_arms: Dict[UInt64, List[Int]]
    var taken_stmt_arm: Dict[UInt64, Int]
    var comptime_if_uncond_arm: Dict[UInt64, Int]
    var comptime_guard_verdicts: Dict[UInt64, TriBool]
    var diverged_comptime_asserts: Set[UInt64]
    var comptime_for_trip_counts: Dict[UInt64, Int]
    var origin_eq_in_comptime_cf: List[FileSpan]

    def __init__(out self):
        self.pruned_stmt_arms = Dict[UInt64, List[Int]]()
        self.taken_stmt_arm = Dict[UInt64, Int]()
        self.comptime_if_uncond_arm = Dict[UInt64, Int]()
        self.comptime_guard_verdicts = Dict[UInt64, TriBool]()
        self.diverged_comptime_asserts = Set[UInt64]()
        self.comptime_for_trip_counts = Dict[UInt64, Int]()
        self.origin_eq_in_comptime_cf = List[FileSpan]()

    def __init__(out self, *, copy: Self):
        self.pruned_stmt_arms = copy.pruned_stmt_arms.copy()
        self.taken_stmt_arm = copy.taken_stmt_arm.copy()
        self.comptime_if_uncond_arm = copy.comptime_if_uncond_arm.copy()
        self.comptime_guard_verdicts = copy.comptime_guard_verdicts.copy()
        self.diverged_comptime_asserts = copy.diverged_comptime_asserts.copy()
        self.comptime_for_trip_counts = copy.comptime_for_trip_counts.copy()
        self.origin_eq_in_comptime_cf = copy.origin_eq_in_comptime_cf.copy()


def pe_contains_origin_eq(pe_store: ParamExprStore, root: ParamExprId) -> Bool:
    """Returns True if `root` (or any nested sub-expression) contains
    `ParamExprNode.origin_eq`, which is only valid inside `where` clauses
    (`07` §2.2, `E-ORIGIN-EQ-COMPTIME-IF`).
    """
    var stack: List[ParamExprId] = [root]
    var seen = Set[ParamExprId]()
    while len(stack) > 0:
        var pid = stack.pop()
        if (
            not pid.is_valid()
            or Int(pid.raw) >= len(pe_store.nodes)
            or pid in seen
        ):
            continue
        seen.add(pid)
        match pe_store.nodes[Int(pid.raw)]:
            case .origin_eq(_, _):
                return True
            case .param_op(_, args_span, _):
                var av = pe_store.args_view(args_span)
                for i in range(len(av)):
                    stack.append(av[i])
            case .value(.symbolic_param_expr(inner)) | .quote_node(
                inner
            ) | .unpacked(inner) | .upcast(inner, _) | .downcast(inner, _):
                stack.append(inner)
            case .value(.param_list_val(_, vspan)) | .value(
                .struct_val(_, vspan)
            ):
                var av = pe_store.args_view(vspan)
                for i in range(len(av)):
                    stack.append(av[i])
            case .struct_extract(b, _, _) | .struct_extract_named(b, _, _):
                stack.append(b)
            case _:
                pass
    return False


struct EvalConfig(Copyable, Movable):
    """Immutable Phase 4 evaluation configuration (defines, target triple, FFI policy).
    """

    var defines: DefinesTable
    var target: TargetDescriptor
    var allow_comptime_ffi: Bool
    var ffi_policy: ComptimeFFIPolicy
    var interpreter_libs: List[String]
    var strict_target_asserts: Bool

    def __init__(
        out self,
        var defines: DefinesTable = DefinesTable(),
        var target: TargetDescriptor = TargetDescriptor.macos_arm64(),
        allow_comptime_ffi: Bool = False,
        ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
        var interpreter_libs: List[String] = List[String](),
        strict_target_asserts: Bool = False,
    ):
        self.defines = defines^
        self.target = target^
        self.allow_comptime_ffi = allow_comptime_ffi
        self.ffi_policy = ffi_policy
        self.interpreter_libs = interpreter_libs^
        self.strict_target_asserts = strict_target_asserts

    def __init__(out self, *, copy: Self):
        self.defines = copy.defines.copy()
        self.target = copy.target.copy()
        self.allow_comptime_ffi = copy.allow_comptime_ffi
        self.ffi_policy = copy.ffi_policy
        self.interpreter_libs = copy.interpreter_libs.copy()
        self.strict_target_asserts = copy.strict_target_asserts


struct ComptimeRecursionGuard(Movable):
    """Transient Phase 4 recursion & cycle-detection stacks."""

    var active_ct_decls: Set[DeclId]
    var active_member_ct_keys: Set[UInt64]
    var active_ct_calls: List[DeclId]
    var active_alias_inst_keys: Dict[UInt64, List[_ActiveAliasInstKey]]
    var last_failed_alias_chain: List[DeclId]
    var ast_eval_depth: Int

    def __init__(out self):
        self.active_ct_decls = Set[DeclId]()
        self.active_member_ct_keys = Set[UInt64]()
        self.active_ct_calls = List[DeclId]()
        self.active_alias_inst_keys = Dict[UInt64, List[_ActiveAliasInstKey]]()
        self.last_failed_alias_chain = List[DeclId]()
        self.ast_eval_depth = 0

    def is_ct_decl_active(self, decl_id: DeclId, mkey: UInt64) -> Bool:
        if mkey != 0:
            return (
                mkey in self.active_member_ct_keys
                or len(self.active_member_ct_keys) >= 64
            )
        return decl_id in self.active_ct_decls

    def enter_ct_decl(mut self, decl_id: DeclId, mkey: UInt64):
        if mkey != 0:
            self.active_member_ct_keys.add(mkey)
        else:
            self.active_ct_decls.add(decl_id)

    def leave_ct_decl(mut self, decl_id: DeclId, mkey: UInt64):
        if mkey != 0:
            self.active_member_ct_keys.discard(mkey)
        else:
            self.active_ct_decls.discard(decl_id)


struct ComptimeQueryMemo(Movable):
    """Per-query Phase 4 memoization caches and verified-spec sets."""

    var inliner: ApplyInlinerMemo
    var evaluated_decls: Set[DeclId]
    var failed_ct_decls: Dict[DeclId, DiagId]
    var spec_failed_ct_decls: Dict[DeclId, Tuple[Int, DiagId]]
    var checked_fn_specs: Set[String]
    var struct_hole_slots: Dict[TypeId, List[Int]]
    var checked_mlir_exprs: Set[UInt64]
    var checked_concrete_struct_types: Set[TypeId]
    var checked_struct_bounds: Set[TypeId]
    var checked_generic_alias_sigs: Set[DeclId]
    var concrete_p_memo: Dict[ParamExprId, Bool]
    var concrete_t_memo: Dict[TypeId, Bool]
    var generic_p_memo: Dict[ParamExprId, Bool]
    var generic_t_memo: Dict[TypeId, Bool]
    var alias_inst_memo: Dict[UInt64, List[_AliasInstEntry]]

    def __init__(out self):
        self.inliner = ApplyInlinerMemo()
        self.evaluated_decls = Set[DeclId]()
        self.failed_ct_decls = Dict[DeclId, DiagId]()
        self.spec_failed_ct_decls = Dict[DeclId, Tuple[Int, DiagId]]()
        self.checked_fn_specs = Set[String]()
        self.struct_hole_slots = Dict[TypeId, List[Int]]()
        self.checked_mlir_exprs = Set[UInt64]()
        self.checked_concrete_struct_types = Set[TypeId]()
        self.checked_struct_bounds = Set[TypeId]()
        self.checked_generic_alias_sigs = Set[DeclId]()
        self.concrete_p_memo = Dict[ParamExprId, Bool]()
        self.concrete_t_memo = Dict[TypeId, Bool]()
        self.generic_p_memo = Dict[ParamExprId, Bool]()
        self.generic_t_memo = Dict[TypeId, Bool]()
        self.alias_inst_memo = Dict[UInt64, List[_AliasInstEntry]]()


struct ComptimeExecState(Movable):
    """Transient Phase 4 AST interpreter & control-flow execution state."""

    var vm_state: InterpreterState
    var immutable_bindings: Set[UInt32]
    var immutable_decls: Set[DeclId]
    var unrolled_captures: Dict[Tuple[ExprId, UInt64], Dict[UInt32, PValue]]
    var next_unroll_iter_id: UInt64
    var loop_unroll_records: List[LoopUnrollCaptureBinding]
    var runtime_arg_syms: Set[UInt32]
    var runtime_arg_types: Dict[UInt32, TypeId]
    var runtime_expr_types: Dict[ParamExprId, Tuple[Bool, TypeId, Bool]]
    var encountered_var_decls: Set[DeclId]
    var encountered_alias_decls: Set[DeclId]
    var variadic_pack_syms: Set[UInt32]
    var ct_lists: List[List[PValue]]
    var ct_list_elem_types: List[TypeId]
    var ct_list_kind_names: List[String]
    var in_comptime_expr: Bool
    var in_unevaluated_probe: Bool
    var in_uninstantiated_generic: Bool
    var next_opaque_fallback_id: UInt64
    var self_override_match_scope: ScopeId
    var self_override_scope: ScopeId
    var self_override_type: TypeId
    var assert_eval_hit_limit: Bool
    var comptime_if_arm_pat_binds: Dict[
        Tuple[UInt64, Int], List[Tuple[UInt32, PValue]]
    ]

    def __init__(out self):
        self.vm_state = InterpreterState()
        self.immutable_bindings = Set[UInt32]()
        self.immutable_decls = Set[DeclId]()
        self.unrolled_captures = Dict[
            Tuple[ExprId, UInt64], Dict[UInt32, PValue]
        ]()
        self.next_unroll_iter_id = 0
        self.loop_unroll_records = List[LoopUnrollCaptureBinding]()
        self.runtime_arg_syms = Set[UInt32]()
        self.runtime_arg_types = Dict[UInt32, TypeId]()
        self.runtime_expr_types = Dict[ParamExprId, Tuple[Bool, TypeId, Bool]]()
        self.encountered_var_decls = Set[DeclId]()
        self.encountered_alias_decls = Set[DeclId]()
        self.variadic_pack_syms = Set[UInt32]()
        self.ct_lists = List[List[PValue]]()
        self.ct_list_elem_types = List[TypeId]()
        self.ct_list_kind_names = List[String]()
        self.in_comptime_expr = False
        self.in_unevaluated_probe = False
        self.in_uninstantiated_generic = False
        self.next_opaque_fallback_id = 0
        self.self_override_match_scope = ScopeId.INVALID
        self.self_override_scope = ScopeId.INVALID
        self.self_override_type = TypeId.INVALID
        self.assert_eval_hit_limit = False
        self.comptime_if_arm_pat_binds = Dict[
            Tuple[UInt64, Int], List[Tuple[UInt32, PValue]]
        ]()


struct Phase3BridgeState(Copyable, Movable):
    """Read-only Phase 3 handoff flags consumed during Phase 4 comptime evaluation.
    """

    var phase3_completed: Bool
    var phase3_poisoned_exprs: Set[UInt64]
    var phase3_handled_assign_exprs: Set[UInt64]

    def __init__(
        out self,
        phase3_completed: Bool = False,
        var phase3_poisoned_exprs: Set[UInt64] = Set[UInt64](),
        var phase3_handled_assign_exprs: Set[UInt64] = Set[UInt64](),
    ):
        self.phase3_completed = phase3_completed
        self.phase3_poisoned_exprs = phase3_poisoned_exprs^
        self.phase3_handled_assign_exprs = phase3_handled_assign_exprs^

    def __init__(out self, *, copy: Self):
        self.phase3_completed = copy.phase3_completed
        self.phase3_poisoned_exprs = copy.phase3_poisoned_exprs.copy()
        self.phase3_handled_assign_exprs = (
            copy.phase3_handled_assign_exprs.copy()
        )


struct ComptimeCFContext(Movable):
    """Phase 4 AST execution and control-flow refinement state grouped into 6 cohesive sub-structs.
    """

    var config: EvalConfig
    var exec: ComptimeExecState
    var recursion: ComptimeRecursionGuard
    var memo: ComptimeQueryMemo
    var phase3: Phase3BridgeState
    var summary: Phase4Summary

    def __init__(
        out self,
        var defines: DefinesTable,
        var target: TargetDescriptor,
        allow_comptime_ffi: Bool = False,
        var interpreter_libs: List[String] = List[String](),
        phase3_completed: Bool = False,
        var phase3_poisoned_exprs: Set[UInt64] = Set[UInt64](),
        var phase3_handled_assign_exprs: Set[UInt64] = Set[UInt64](),
        strict_target_asserts: Bool = False,
        ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
    ):
        self.config = EvalConfig(
            defines=defines^,
            target=target^,
            allow_comptime_ffi=allow_comptime_ffi,
            ffi_policy=ffi_policy,
            interpreter_libs=interpreter_libs^,
            strict_target_asserts=strict_target_asserts,
        )
        self.exec = ComptimeExecState()
        self.recursion = ComptimeRecursionGuard()
        self.memo = ComptimeQueryMemo()
        self.phase3 = Phase3BridgeState(
            phase3_completed=phase3_completed,
            phase3_poisoned_exprs=phase3_poisoned_exprs^,
            phase3_handled_assign_exprs=phase3_handled_assign_exprs^,
        )
        self.summary = Phase4Summary()

    def active_member_ct_key(
        self, decl_id: DeclId, ctx: EvalContext, bind_result: Bool
    ) -> UInt64:
        """Returns a non-zero `(decl_id, Self)` cycle-detection key when
        evaluating a parameterized struct member alias (`bind_result=False` with
        `Self` bound), allowing recursive instantiations like
        `AsyncSequence[AsyncSequence[A, B], C].I -> AsyncSequence[A, B].I`
        while still catching true cycles on identical `(decl_id, Self)`."""
        if bind_result:
            return UInt64(0)
        if case .some(sv) = ctx.lookup_local(StringInterner.SYM_SELF_TYPE):
            var st = TypeId.INVALID
            if case .type_val(t0) = sv:
                st = t0
            elif case .singleton_val(t0) = sv:
                st = t0
            if st.is_valid():
                return (UInt64(decl_id.raw) << 32) | UInt64(st.raw) | UInt64(1)
        return UInt64(0)

    def is_ct_decl_active(self, decl_id: DeclId, mkey: UInt64) -> Bool:
        return self.recursion.is_ct_decl_active(decl_id, mkey)

    def enter_ct_decl(mut self, decl_id: DeclId, mkey: UInt64):
        self.recursion.enter_ct_decl(decl_id, mkey)

    def leave_ct_decl(mut self, decl_id: DeclId, mkey: UInt64):
        self.recursion.leave_ct_decl(decl_id, mkey)


@inline(.never)
def _wrap_outer_bound_gen_pval(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    gd_m: DeclId,
    outer_tid: TypeId,
) -> PValue:
    var oct = dm.arenas.types.resolve_canonical(outer_tid)
    if oct.is_valid() and Int(oct.raw) < Int(dm.arenas.types.count()):
        if case .struct_type(osd_r, opspan) = dm.arenas.types.get(oct).kind:
            if not opspan.is_empty() and dm.arenas.decls.is_valid_id(gd_m):
                var osd_raw_c = osd_r
                var osd = _unwrap_import_decl(
                    dm, diag, osd_raw_c, FileSpan.INVALID
                )
                var p_raw = dm.arenas.decls.get_entry(gd_m).parent_decl
                var pdecl = _unwrap_import_decl(
                    dm, diag, p_raw, FileSpan.INVALID
                )
                var matches = osd == pdecl
                if (
                    not matches
                    and dm.arenas.decls.is_valid_id(pdecl)
                    and dm.arenas.decls.get_entry(pdecl).kind
                    == DeclKind.extension_decl
                ):
                    if case .some(etid) = dm.extension_target_type.get(pdecl):
                        var ect = dm.arenas.types.resolve_canonical(etid)
                        if ect.is_valid() and Int(ect.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(esd_r, _) = (
                                dm.arenas.types.get(ect).kind
                            ):
                                var esd_raw_c = esd_r
                                if (
                                    _unwrap_import_decl(
                                        dm, diag, esd_raw_c, FileSpan.INVALID
                                    )
                                    == osd
                                ):
                                    matches = True
                if matches:
                    var outer_pe_list: List[ParamExprId] = [
                        dm.arenas.param_exprs.make_enclosing_struct_ctx(oct)
                    ]
                    return PValue.generator_val(
                        gd_m,
                        dm.arenas.param_exprs.push_args(ImmSpan(outer_pe_list)),
                    )
    return PValue.generator_val(gd_m, SliceSpan.EMPTY)


@inline(.never)
def _make_struct_fn_gen_pval(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    md: DeclId,
    sd: DeclId,
    st_pspan: SliceSpan,
) -> PValue:
    if st_pspan.is_empty():
        return PValue.generator_val(md, SliceSpan.EMPTY)
    var canon_ct = dm.arenas.types.intern(TypeKind.struct_type(sd, st_pspan))
    return _wrap_outer_bound_gen_pval(dm, diag, md, canon_ct)


@inline(.never)
def _make_self_fn_gen_pval(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ctx: EvalContext,
    cf_ctx: ComptimeCFContext,
    f_scope: ScopeId,
    md: DeclId,
    eff_site: FileSpan,
) -> PValue:
    if (
        cf_ctx.exec.self_override_type.is_valid()
        and f_scope == cf_ctx.exec.self_override_match_scope
    ):
        var ov_ct = dm.arenas.types.resolve_canonical(
            cf_ctx.exec.self_override_type
        )
        if ov_ct.is_valid() and Int(ov_ct.raw) < Int(dm.arenas.types.count()):
            if case .struct_type(osd_r, opspan) = dm.arenas.types.get(
                ov_ct
            ).kind:
                if not opspan.is_empty():
                    var opspan_c = opspan
                    var osd_raw_c = osd_r
                    var osd = _unwrap_import_decl(dm, diag, osd_raw_c, eff_site)
                    return _make_struct_fn_gen_pval(dm, diag, md, osd, opspan_c)
    var sd_self = DeclId.INVALID
    if dm.arenas.decls.is_valid_id(md):
        var p_raw = dm.arenas.decls.get_entry(md).parent_decl
        var p_u = _unwrap_import_decl(dm, diag, p_raw, eff_site)
        if dm.arenas.decls.is_valid_id(p_u):
            var pk = dm.arenas.decls.get_entry(p_u).kind
            if (
                pk == DeclKind.struct_decl
                or pk == DeclKind.enum_decl
                or pk == DeclKind.union_decl
            ):
                sd_self = p_u
    if not sd_self.is_valid():
        var sh = dm.arenas.scopes.lookup_lexical(
            f_scope, StringInterner.SYM_SELF_TYPE
        )
        if len(sh) > 0:
            var su = _unwrap_import_decl(dm, diag, sh[0], eff_site)
            if dm.arenas.decls.is_valid_id(su):
                var sk = dm.arenas.decls.get_entry(su).kind
                if (
                    sk == DeclKind.struct_decl
                    or sk == DeclKind.enum_decl
                    or sk == DeclKind.union_decl
                ):
                    sd_self = su
    if dm.arenas.decls.is_valid_id(sd_self):
        if not dm.arenas.decls.has_signature(
            sd_self
        ) and not dm.active_decls.contains(sd_self):
            try:
                _ = dm.resolve_decl_signature(diag, sd_self, eff_site)
            except:
                pass
        if dm.arenas.decls.has_signature(sd_self):
            var ssig = dm.arenas.decls.get_signature(sd_self).copy()
            if not ssig.param_decls.is_empty():
                var pds_v = dm.arenas.decls.decl_ids_view(ssig.param_decls)
                var pds = List[DeclId](capacity=len(pds_v))
                for pi in range(len(pds_v)):
                    pds.append(pds_v[pi])
                var outer_pes = List[ParamExprId](capacity=len(pds))
                for pi in range(len(pds)):
                    var pd_i = pds[pi]
                    if case .some(bv) = ctx.lookup_decl(pd_i):
                        outer_pes.append(
                            _pvalue_to_param_expr(dm.arenas.param_exprs, bv)
                        )
                    else:
                        var ptid = dm.arenas.decls.get_signature(
                            pd_i
                        ).type_id if dm.arenas.decls.has_signature(
                            pd_i
                        ) else dm.arenas.types.type_type()
                        outer_pes.append(
                            dm.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(pd_i, ptid)
                            )
                        )
                var psp = dm.arenas.types.intern_param_slice(ImmSpan(outer_pes))
                return _make_struct_fn_gen_pval(dm, diag, md, sd_self, psp)
    return PValue.generator_val(md, SliceSpan.EMPTY)


@inline(.never)
def _has_duplicate_active_ct_call(calls: List[DeclId]) -> Bool:
    var n = len(calls)
    var i = 0
    while i < n:
        var c = calls[i]
        var j = i + 1
        while j < n:
            if calls[j] == c:
                return True
            j += 1
        i += 1
    return False


@inline(.never)
def _lookup_self_attr_hits(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    cf_ctx: ComptimeCFContext,
    f_scope: ScopeId,
    msym: UInt32,
    eff_site: FileSpan,
) -> Tuple[List[DeclId], String]:
    if (
        cf_ctx.exec.self_override_scope.is_valid()
        and f_scope == cf_ctx.exec.self_override_match_scope
    ):
        var ov_hits = dm.arenas.scopes.lookup_local(
            cf_ctx.exec.self_override_scope, msym
        )
        if len(ov_hits) == 0:
            ov_hits = dm.arenas.scopes.lookup_local(f_scope, msym)
        return (ov_hits^, String(""))
    var sh = dm.arenas.scopes.lookup_lexical(
        f_scope, StringInterner.SYM_SELF_TYPE
    )
    if len(sh) > 0:
        var self_d = _unwrap_import_decl(dm, diag, sh[0], eff_site)
        if dm.arenas.decls.is_valid_id(self_d):
            var sk = dm.arenas.decls.get_entry(self_d).kind
            if (
                sk == DeclKind.struct_decl
                or sk == DeclKind.enum_decl
                or sk == DeclKind.union_decl
                or sk == DeclKind.trait_decl
                or sk == DeclKind.extension_decl
            ):
                try:
                    if not dm.arenas.decls.has_signature(
                        self_d
                    ) and not dm.active_decls.contains(self_d):
                        _ = dm.resolve_decl_signature(diag, self_d, eff_site)
                    if dm.arenas.decls.has_signature(self_d):
                        var msc = dm.arenas.decls.get_signature(
                            self_d
                        ).members_scope
                        if msc.is_valid():
                            var loc = dm.lookup_local_with_wildcards(
                                diag, msc, msym, eff_site
                            )
                            if len(loc) == 0 and not dm.active_decls.contains(
                                self_d
                            ):
                                _ = dm.materialize_decl_body(
                                    diag, self_d, eff_site
                                )
                                loc = dm.lookup_local_with_wildcards(
                                    diag, msc, msym, eff_site
                                )
                            if len(loc) > 0 or sk != DeclKind.extension_decl:
                                return (loc^, String(""))
                    if sk == DeclKind.extension_decl:
                        if case .some(ext_t) = dm.extension_target_type.find(
                            self_d
                        ):
                            var ext_in = dm._unwrap_meta_type_id(ext_t)
                            var ext_c = dm.arenas.types.resolve_canonical(
                                ext_in
                            )
                            if ext_c.is_valid() and Int(ext_c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(ext_sd_r, _) = (
                                    dm.arenas.types.get(ext_c).kind
                                ):
                                    var ext_sd = _unwrap_import_decl(
                                        dm, diag, ext_sd_r, eff_site
                                    )
                                    if dm.arenas.decls.is_valid_id(ext_sd):
                                        if not dm.arenas.decls.has_signature(
                                            ext_sd
                                        ) and not dm.active_decls.contains(
                                            ext_sd
                                        ):
                                            _ = dm.resolve_decl_signature(
                                                diag, ext_sd, eff_site
                                            )
                                        if dm.arenas.decls.has_signature(
                                            ext_sd
                                        ):
                                            var ext_msc = (
                                                dm.arenas.decls.get_signature(
                                                    ext_sd
                                                ).members_scope
                                            )
                                            if ext_msc.is_valid():
                                                var eloc = dm.lookup_local_with_wildcards(
                                                    diag,
                                                    ext_msc,
                                                    msym,
                                                    eff_site,
                                                )
                                                if len(
                                                    eloc
                                                ) == 0 and not dm.active_decls.contains(
                                                    ext_sd
                                                ):
                                                    _ = dm.materialize_decl_body(
                                                        diag, ext_sd, eff_site
                                                    )
                                                    eloc = dm.lookup_local_with_wildcards(
                                                        diag,
                                                        ext_msc,
                                                        msym,
                                                        eff_site,
                                                    )
                                                return (eloc^, String(""))
                except err:
                    return (List[DeclId](), String(err))
    var hits = dm.arenas.scopes.lookup_lexical(f_scope, msym)
    if len(hits) == 0:
        try:
            hits = dm.lookup_in_scope_with_wildcards(
                diag, f_scope, msym, eff_site
            )
        except err:
            return (List[DeclId](), String(err))
    return (hits^, String(""))


@inline(.never)
def _extract_leading_outer_struct_gen_info(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    gd: DeclId,
    gpv: List[ParamExprId],
    call_site: FileSpan,
) -> Tuple[Bool, DeclId, SliceSpan]:
    if len(gpv) == 0 or not dm.arenas.decls.is_valid_id(gd):
        return (False, DeclId.INVALID, SliceSpan.EMPTY)
    var ge = dm.arenas.decls.get_entry(gd).copy()
    if not dm.arenas.decls.is_valid_id(ge.parent_decl):
        return (False, DeclId.INVALID, SliceSpan.EMPTY)
    var p0 = gpv[0]
    if not p0.is_valid() or Int(p0.raw) >= len(dm.arenas.param_exprs.nodes):
        return (False, DeclId.INVALID, SliceSpan.EMPTY)
    var inner_pe = ParamExprId.INVALID
    if case .param_op(opc, ctx_sp, _) = dm.arenas.param_exprs.nodes[
        Int(p0.raw)
    ]:
        if opc == ParamOpCode.enclosing_struct_ctx and ctx_sp.count == 1:
            var ctx_args = dm.arenas.param_exprs._snapshot_args(ctx_sp)
            if len(ctx_args) == 1:
                inner_pe = ctx_args[0]
    if not inner_pe.is_valid() or Int(inner_pe.raw) >= len(
        dm.arenas.param_exprs.nodes
    ):
        return (False, DeclId.INVALID, SliceSpan.EMPTY)
    var cand_oct = TypeId.INVALID
    match dm.arenas.param_exprs.nodes[Int(inner_pe.raw)]:
        case .value(.type_val(tv)) | .value(.singleton_val(tv)) | .type_param(
            tv, _
        ):
            cand_oct = dm.arenas.types.resolve_canonical(tv)
        case _:
            pass
    if not cand_oct.is_valid() or Int(cand_oct.raw) >= Int(
        dm.arenas.types.count()
    ):
        return (False, DeclId.INVALID, SliceSpan.EMPTY)
    if case .struct_type(osd_r, opspan) = dm.arenas.types.get(cand_oct).kind:
        if opspan.is_empty():
            return (False, DeclId.INVALID, SliceSpan.EMPTY)
        var opspan_c = opspan
        var osd_raw_c = osd_r
        var osd = _unwrap_import_decl(dm, diag, osd_raw_c, call_site)
        var pdecl = _unwrap_import_decl(dm, diag, ge.parent_decl, call_site)
        var matches_parent = osd == pdecl
        if (
            not matches_parent
            and dm.arenas.decls.is_valid_id(pdecl)
            and dm.arenas.decls.get_entry(pdecl).kind == DeclKind.extension_decl
        ):
            if case .some(etid) = dm.extension_target_type.get(pdecl):
                var ect = dm.arenas.types.resolve_canonical(etid)
                if ect.is_valid() and Int(ect.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .struct_type(esd_r, _) = dm.arenas.types.get(
                        ect
                    ).kind:
                        var esd_raw_c = esd_r
                        if (
                            _unwrap_import_decl(dm, diag, esd_raw_c, call_site)
                            == osd
                        ):
                            matches_parent = True
        if matches_parent:
            return (True, osd, opspan_c)
    return (False, DeclId.INVALID, SliceSpan.EMPTY)


def _try_eval_some_trait_type_of_attr(
    ast_idx: UInt32,
    base_e: ExprId,
    msym: UInt32,
    scope: ScopeId,
    bt_opt: Optional[TypeId],
    is_type_of_base: Bool,
    eff_site: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Optional[PValue]:
    """Preserves per-argument identity for `type_of(arg).member` when `arg` has
    existential `Some[...]` type so distinct `Some[Input & Tensor]` parameters
    do not alias each other's associated comptime values (`rank`, `dtype`, etc.).
    """
    if (
        not is_type_of_base
        or not bt_opt
        or ast_idx == 0xFFFF_FFFF
        or Int(ast_idx) >= len(dm.files.asts)
        or not base_e.is_valid()
    ):
        return None
    var sym_bt = dm.arenas.types.resolve_canonical(bt_opt.value())
    if not sym_bt.is_valid() or Int(sym_bt.raw) >= Int(dm.arenas.types.count()):
        return None
    var st_in: TypeId
    match dm.arenas.types.get(sym_bt).kind:
        case .some_trait(si):
            st_in = dm.arenas.types.resolve_canonical(si)
        case .trait_type(_) | .trait_intersection(_):
            st_in = sym_bt
        case _:
            return None
    var bu = dm.files.asts[Int(ast_idx)].unwrap_parens(base_e)
    if not bu.is_valid():
        return None
    var arg_e = ExprId.INVALID
    match dm.files.asts[Int(ast_idx)].get_expr(bu).kind:
        case .magic_call(mk, args_sp):
            if mk == AstMagicKind.magic_type_of and args_sp.count >= 1:
                var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
                arg_e = av[0].value
        case .call(_, args_sp):
            if args_sp.count >= 1:
                var av = dm.files.asts[Int(ast_idx)].view_call_args(args_sp)
                arg_e = av[0].value
        case _:
            return None
    if not arg_e.is_valid():
        return None
    var au = dm.files.asts[Int(ast_idx)].unwrap_parens(arg_e)
    if not au.is_valid():
        return None
    var arg_sym: UInt32
    if case .decl_ref(asym, _) = dm.files.asts[Int(ast_idx)].get_expr(au).kind:
        arg_sym = asym
    else:
        return None
    var arg_d = DeclId.INVALID
    var arg_hits = dm.arenas.scopes.lookup_lexical(scope, arg_sym)
    if len(arg_hits) > 0:
        arg_d = _unwrap_import_decl(dm, diag, arg_hits[0], eff_site)
    var tr_q = List[DeclId]()
    if st_in.is_valid() and Int(st_in.raw) < Int(dm.arenas.types.count()):
        match dm.arenas.types.get(st_in).kind:
            case .trait_type(tr0):
                if tr0.is_valid() and Int(tr0.raw) < len(
                    dm.arenas.traits._nodes
                ):
                    tr_q.append(dm.arenas.traits.get(tr0).decl)
            case .trait_intersection(trsp):
                var tv = dm.arenas.types.trait_ref_slice_view(trsp)
                for ti in range(len(tv)):
                    if tv[ti].is_valid() and Int(tv[ti].raw) < len(
                        dm.arenas.traits._nodes
                    ):
                        tr_q.append(dm.arenas.traits.get(tv[ti]).decl)
            case _:
                pass
    var tr_seen = Set[DeclId]()
    var ti = 0
    var found_md = DeclId.INVALID
    while ti < len(tr_q) and ti < 32:
        var td = _unwrap_import_decl(dm, diag, tr_q[ti], eff_site)
        ti += 1
        if not dm.arenas.decls.is_valid_id(td) or td in tr_seen:
            continue
        tr_seen.add(td)
        if not dm.arenas.decls.has_signature(td):
            try:
                _ = dm.resolve_decl_signature(diag, td, eff_site)
            except:
                continue
        if not dm.arenas.decls.has_signature(td):
            continue
        var tsig = dm.arenas.decls.get_signature(td).copy()
        if tsig.members_scope.is_valid():
            var mhits = dm.arenas.scopes.lookup_local(tsig.members_scope, msym)
            if len(mhits) > 0:
                var md = _unwrap_import_decl(dm, diag, mhits[0], eff_site)
                if (
                    dm.arenas.decls.is_valid_id(md)
                    and dm.arenas.decls.get_entry(md).kind
                    == DeclKind.alias_decl
                ):
                    found_md = md
                    break
        var tconfs = dm.arenas.decls.conformance_specs_view(tsig.conformances)
        for ci in range(len(tconfs)):
            var ctr = tconfs[ci].trait_ref
            if ctr.is_valid() and Int(ctr.raw) < len(dm.arenas.traits._nodes):
                tr_q.append(dm.arenas.traits.get(ctr).decl)
    if not dm.arenas.decls.is_valid_id(found_md):
        return None
    if not dm.arenas.decls.has_signature(found_md):
        try:
            _ = dm.resolve_decl_signature(diag, found_md, eff_site)
        except:
            return None
    if not dm.arenas.decls.has_signature(found_md):
        return None
    var found_sig = dm.arenas.decls.get_signature(found_md).copy()
    if not found_sig.param_decls.is_empty():
        return None
    var md_tid = dm.arenas.types.resolve_canonical(found_sig.type_id)
    if not md_tid.is_valid() or Int(md_tid.raw) >= Int(dm.arenas.types.count()):
        return None
    # Only produce a symbolic value expression for non-type / non-generator
    # associated constants (Int, Bool, DType, SIMD, AddressSpace, etc.);
    # associated types / parametric type generators (e.g. `Iterable.IteratorType`)
    # must remain type projections / generator values.
    match dm.arenas.types.get(md_tid).kind:
        case (
            .type_type()
            | .meta_type(_)
            | .trait_type(_)
            | .trait_intersection(_)
            | .some_trait(_)
            | .generator_type(_, _, _)
            | .type_signature(_)
            | .error_type(_)
            | .none_type()
            | .never_type()
        ):
            return None
        case _:
            pass
    var arg_pe: ParamExprId
    if dm.arenas.decls.is_valid_id(arg_d):
        var arg_decl_tid = sym_bt
        if dm.arenas.decls.has_signature(arg_d):
            var dt_a = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(arg_d).type_id
            )
            if dt_a.is_valid() and Int(dt_a.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(dt_in, _, _) = dm.arenas.types.get(dt_a).kind:
                    dt_a = dm.arenas.types.resolve_canonical(dt_in)
                if dt_a.is_valid():
                    arg_decl_tid = dt_a
        arg_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(arg_d, arg_decl_tid)
        )
    else:
        arg_pe = dm.arenas.param_exprs.intern(
            ParamExprNode.struct_extract_named(
                dm.arenas.param_exprs.make_type(sym_bt), arg_sym, sym_bt
            )
        )
    var ext_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.struct_extract_named(arg_pe, msym, md_tid)
    )
    return Optional[PValue](PValue.symbolic_param_expr(ext_pe))


def _make_empty_struct_type_pval(
    mut dm: DeclMaterializer, md: DeclId
) -> PValue:
    return PValue.type_val(
        dm.arenas.types.intern(TypeKind.struct_type(md, SliceSpan.EMPTY))
    )


def _unwrap_ref_and_canon(tid: TypeId, dm: DeclMaterializer) -> TypeId:
    if not tid.is_valid():
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    var steps = 0
    while (
        steps < 8
        and ct.is_valid()
        and Int(ct.raw) < Int(dm.arenas.types.count())
    ):
        if case .ref_type(inner_t, _, _) = dm.arenas.types.get(ct).kind:
            ct = dm.arenas.types.resolve_canonical(inner_t)
            steps += 1
        else:
            break
    return ct


def _record_opaque_rt_expr(
    mut dm: DeclMaterializer,
    mut cf_ctx: ComptimeCFContext,
    is_rt: Bool,
    tid: TypeId,
    is_confirmed_rt: Bool = False,
) -> PValue:
    cf_ctx.exec.next_opaque_fallback_id += 1
    var opaque_tid = dm.arenas.types.non_struct_type()
    var opq_pid = dm.arenas.param_exprs.intern(
        ParamExprNode.quote_node(
            dm.arenas.param_exprs.make_int(
                Int64(cf_ctx.exec.next_opaque_fallback_id), opaque_tid
            )
        )
    )
    cf_ctx.exec.runtime_expr_types[opq_pid] = (
        is_rt,
        _unwrap_ref_and_canon(tid, dm),
        is_confirmed_rt,
    )
    return PValue.symbolic_param_expr(opq_pid)


def _strip_quotes(raw: String) -> String:
    return strip_string_lit_quotes(raw)


def _lookup_failed_ct_decl(
    decl_id: DeclId,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    ctx: EvalContext,
    cf_ctx: ComptimeCFContext,
) -> DiagId:
    if ctx.assumptions.has_assumptions():
        return DiagId.INVALID
    if case .some(fdid) = cf_ctx.memo.failed_ct_decls.find(decl_id):
        if diag.has_record(fdid) and not diag.is_record_discarded(fdid):
            return fdid
    if len(ctx.active_spec_stack) > 0:
        if case .some(s_entry) = cf_ctx.memo.spec_failed_ct_decls.find(decl_id):
            var s_depth = s_entry[0]
            var s_did = s_entry[1]
            if (
                s_depth <= len(ctx.active_spec_stack)
                and diag.has_record(s_did)
                and not diag.is_record_discarded(s_did)
            ):
                return s_did
    return DiagId.INVALID


def _record_failed_ct_decl(
    decl_id: DeclId,
    ev_did: DiagId,
    ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
):
    if ctx.assumptions.has_assumptions() or not ev_did.is_valid():
        return
    var spec_d = len(ctx.active_spec_stack)
    if spec_d == 0:
        cf_ctx.memo.failed_ct_decls[decl_id] = ev_did
    else:
        cf_ctx.memo.spec_failed_ct_decls[decl_id] = (spec_d, ev_did)


def _prune_spec_failed_ct_decls(max_depth: Int, mut cf_ctx: ComptimeCFContext):
    if len(cf_ctx.memo.spec_failed_ct_decls) == 0:
        return
    var drop_keys = List[DeclId]()
    for entry in cf_ctx.memo.spec_failed_ct_decls.items():
        if entry.value[0] > max_depth:
            drop_keys.append(entry.key)
    for i in range(len(drop_keys)):
        try:
            _ = cf_ctx.memo.spec_failed_ct_decls.pop(drop_keys[i])
        except:
            pass


def _extract_ast_string(
    ast: FileAstArena, expr_id: ExprId, interner: StringInterner
) -> Optional[String]:
    var cur = ast.unwrap_parens(expr_id)
    if not cur.is_valid():
        return None
    if case .string_lit(sspan, _) = ast.get_expr(cur).kind:
        var syms = ast.view_syms(sspan)
        var out = String("")
        for i in range(len(syms)):
            out += _strip_quotes(String(interner.resolve_ref(syms[i])))
        return out^
    return None


def _collect_ast_target_syms(
    ast: FileAstArena, expr_id: ExprId, mut out: List[Tuple[UInt32, FileSpan]]
):
    var cur = ast.unwrap_parens(expr_id)
    if not cur.is_valid():
        return
    var node = ast.get_expr(cur)
    match node.kind:
        case .discard_lit():
            out.append((StringInterner.SYM_WILDCARD, node.span))
        case .decl_ref(sym, _):
            if sym != 0:
                out.append((sym, node.span))
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = ast.view_expr_ids(espan)
            var lst = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                lst.append(ev[i])
            for i in range(len(lst)):
                _collect_ast_target_syms(ast, lst[i], out)
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                _collect_ast_target_syms(ast, inner, out)
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.as_pat:
                _collect_ast_target_syms(ast, lhs, out)
                _collect_ast_target_syms(ast, rhs, out)
            elif bop == AstBinaryOp.type_pat:
                _collect_ast_target_syms(ast, lhs, out)
        case _:
            pass


def _collect_pattern_bound_syms(
    ast: FileAstArena,
    expr_id: ExprId,
    mut out: List[UInt32],
    is_except: Bool = False,
):
    """Collects bound variable symbols from match/if-case/except patterns without binding enum/type names or == constants.
    """
    var cur = ast.unwrap_parens(expr_id)
    if not cur.is_valid():
        return
    var node = ast.get_expr(cur)
    match node.kind:
        case .discard_lit():
            return
        case .decl_ref(sym, _):
            if sym != 0 and sym != StringInterner.SYM_WILDCARD:
                out.append(sym)
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = ast.view_expr_ids(espan)
            var lst = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                lst.append(ev[i])
            for i in range(len(lst)):
                _collect_pattern_bound_syms(ast, lst[i], out, is_except)
        case .unary_op(uop, inner):
            if (
                uop == AstUnaryOp.var_pat
                or uop == AstUnaryOp.ref_pat
                or uop == AstUnaryOp.unpack_star
            ):
                _collect_pattern_bound_syms(ast, inner, out, is_except)
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.as_pat:
                if not is_except:
                    _collect_pattern_bound_syms(ast, lhs, out, is_except)
                _collect_pattern_bound_syms(ast, rhs, out, is_except)
            elif bop == AstBinaryOp.bit_or:
                _collect_pattern_bound_syms(ast, lhs, out, is_except)
                _collect_pattern_bound_syms(ast, rhs, out, is_except)
            elif bop == AstBinaryOp.type_pat:
                _collect_pattern_bound_syms(ast, rhs, out, is_except)
        case .call(_, args_span):
            var aview = ast.view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            for i in range(len(alist)):
                _collect_pattern_bound_syms(ast, alist[i], out, is_except)
        case .set_init_lit(entries_span):
            var dv = ast.view_dict_entries(entries_span)
            var vlist = List[ExprId](capacity=len(dv))
            for i in range(len(dv)):
                if dv[i].is_kw_field:
                    vlist.append(dv[i].value)
            for i in range(len(vlist)):
                _collect_pattern_bound_syms(ast, vlist[i], out, is_except)
        case _:
            pass


def _pattern_requires_materialization(
    ast: FileAstArena, pat_expr: ExprId, depth: Int = 0
) -> Bool:
    if depth > 24 or not pat_expr.is_valid():
        return True
    var cur = ast.unwrap_parens(pat_expr)
    if not cur.is_valid():
        return True
    match ast.get_expr(cur).kind:
        case .discard_lit():
            return False
        case .decl_ref(sym, _):
            return sym != StringInterner.SYM_WILDCARD
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                return _pattern_requires_materialization(ast, inner, depth + 1)
            return True
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.bit_or:
                return _pattern_requires_materialization(
                    ast, lhs, depth + 1
                ) or _pattern_requires_materialization(ast, rhs, depth + 1)
            return True
        case .tuple_lit(espan):
            var ev = ast.view_expr_ids(espan)
            for i in range(len(ev)):
                if _pattern_requires_materialization(ast, ev[i], depth + 1):
                    return True
            return False
        case .call(callee, args_span):
            var cu = ast.unwrap_parens(callee)
            if not cu.is_valid():
                return True
            match ast.get_expr(cu).kind:
                case .inferred_attr_ref(_, _) | .attr_ref(_, _, _):
                    return True
                case _:
                    pass
            var aview = ast.view_call_args(args_span)
            for i in range(len(aview)):
                if _pattern_requires_materialization(
                    ast, aview[i].value, depth + 1
                ):
                    return True
            return False
        case _:
            return True


def _cond_clause_requires_leaf_mat(
    ast: FileAstArena, cl: AstCondClause
) -> Bool:
    if not cl.is_pattern or not cl.pattern.is_valid():
        return True
    return _pattern_requires_materialization(ast, cl.pattern)


def _shadow_runtime_syms_in_frame(
    syms: List[UInt32],
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
):
    for i in range(len(syms)):
        var s = syms[i]
        if s != 0 and s != StringInterner.SYM_WILDCARD:
            cf_ctx.exec.runtime_arg_syms.add(s)
            _ = cf_ctx.exec.runtime_arg_types.pop(s, default=TypeId.INVALID)
            ctx.shadow_local(s)


def _is_assign_or_aug_op(bop: AstBinaryOp) -> Bool:
    match bop:
        case (
            .assign
            | .aug_add
            | .aug_sub
            | .aug_mul
            | .aug_matmul
            | .aug_true_div
            | .aug_floor_div
            | .aug_mod
            | .aug_pow
            | .aug_bit_or
            | .aug_bit_xor
            | .aug_bit_and
            | .aug_lshift
            | .aug_rshift
        ):
            return True
        case _:
            return False


def _extract_tuple_elem_types(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[List[TypeId]]:
    if not tid.is_valid():
        return None
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .tuple_type(tspan):
            var tv = dm.arenas.types.type_slice_view(tspan)
            var out = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                out.append(tv[i])
            return out^
        case .struct_type(sd_raw, pspan):
            var st_sd = sd_raw
            var st_pspan = pspan
            var sd = _unwrap_import_decl(dm, diag, st_sd, span)
            if not dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.tuple):
                return None
            var pv_view = dm.arenas.types.param_slice_view(st_pspan)
            var pv = List[ParamExprId](capacity=len(pv_view))
            for pi in range(len(pv_view)):
                pv.append(pv_view[pi])
            var p_specs = dm.arenas.types.fn_param_slice_view(
                dm.arenas.decls.get_param_specs(sd)
            )
            var variadic_idx = -1
            for pi in range(len(p_specs)):
                if p_specs[pi].passing == PassingKind.variadic_types:
                    variadic_idx = pi
                    break
            if variadic_idx >= 0 and variadic_idx < len(pv):
                var v_ev = eval_param_expr_with_inliner(
                    pv[variadic_idx],
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                if v_ev.kind != EvalOutcomeKind.error_poisoned:
                    if case .param_list_val(_, espan) = v_ev.value:
                        var elems = dm.arenas.param_exprs._snapshot_args(espan)
                        var out = List[TypeId](capacity=len(elems))
                        for ei in range(len(elems)):
                            var eev = eval_param_expr_with_inliner(
                                elems[ei],
                                ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                cf_ctx.memo.inliner,
                                diag,
                                span,
                                emit_div_zero_error=False,
                            )
                            var etid = TypeId.INVALID
                            if eev.kind != EvalOutcomeKind.error_poisoned:
                                if case .type_val(t) = eev.value:
                                    etid = t
                                elif case .singleton_val(t) = eev.value:
                                    etid = t
                            out.append(etid)
                        return out^
            for pi in range(len(pv)):
                var pev = eval_param_expr_with_inliner(
                    pv[pi],
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                if pev.kind != EvalOutcomeKind.error_poisoned:
                    if case .param_list_val(_, espan) = pev.value:
                        var elems = dm.arenas.param_exprs._snapshot_args(espan)
                        var out = List[TypeId](capacity=len(elems))
                        for ei in range(len(elems)):
                            var eev = eval_param_expr_with_inliner(
                                elems[ei],
                                ctx,
                                dm.arenas.types,
                                dm.arenas.param_exprs,
                                dm.arenas.origins,
                                dm.arenas.traits,
                                cf_ctx.memo.inliner,
                                diag,
                                span,
                                emit_div_zero_error=False,
                            )
                            var etid = TypeId.INVALID
                            if eev.kind != EvalOutcomeKind.error_poisoned:
                                if case .type_val(t) = eev.value:
                                    etid = t
                                elif case .singleton_val(t) = eev.value:
                                    etid = t
                            out.append(etid)
                        return out^
            if len(pv) == 1:
                var p0_ev = eval_param_expr_with_inliner(
                    pv[0],
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                if p0_ev.kind != EvalOutcomeKind.error_poisoned:
                    if case .type_val(t0) = p0_ev.value:
                        var out: List[TypeId] = [t0]
                        return out^
                    elif case .singleton_val(t0) = p0_ev.value:
                        var out: List[TypeId] = [t0]
                        return out^
            elif len(pv) > 1:
                var out = List[TypeId](capacity=len(pv))
                for pi in range(len(pv)):
                    var pev = eval_param_expr_with_inliner(
                        pv[pi],
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        span,
                        emit_div_zero_error=False,
                    )
                    var etid = TypeId.INVALID
                    if pev.kind != EvalOutcomeKind.error_poisoned:
                        if case .type_val(t) = pev.value:
                            etid = t
                        elif case .singleton_val(t) = pev.value:
                            etid = t
                    out.append(etid)
                return out^
            return None
        case _:
            return None


def _extract_container_elem_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    span: FileSpan,
) -> Optional[TypeId]:
    if not tid.is_valid():
        return None
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
        var st_sd = sd_raw
        var st_pspan = pspan
        var sd = _unwrap_import_decl(dm, diag, st_sd, span)
        var sk = dm.arenas.std_symbols.kind_of_decl(sd)
        var target_idx = -1
        var pv_len_init = Int(st_pspan.count)
        if sk == StdSymbolKind.list or sk == StdSymbolKind.array:
            target_idx = 0
        elif StdSymbols.is_span_kind(sk) or sk == StdSymbolKind.dict:
            var want_name = "V" if sk == StdSymbolKind.dict else "T"
            if dm.arenas.decls.has_signature(sd):
                var pds = dm.arenas.decls.decl_ids_view(
                    dm.arenas.decls.get_signature(sd).param_decls
                )
                if pv_len_init == len(pds):
                    for pi in range(len(pds)):
                        var pn = dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(pds[pi]).name_sym
                        )
                        if pn == want_name:
                            target_idx = pi
                            break
                else:
                    var logical_idx = 0
                    for pi in range(len(pds)):
                        var pn = dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(pds[pi]).name_sym
                        )
                        if "." in pn:
                            continue
                        if pn == want_name:
                            target_idx = logical_idx
                            break
                        logical_idx += 1
            if target_idx < 0:
                target_idx = 0 if (
                    sk == StdSymbolKind.mut_span or sk == StdSymbolKind.imm_span
                ) else 1
        else:
            # Generic struct container fallback (e.g. `StaticTuple[Int, 3]`,
            # `IndexList[3]`): resolve the element type from `__getitem__`'s
            # return type with struct parameters bound.
            if dm.arenas.decls.has_signature(sd):
                var sd_sig_gi = dm.arenas.decls.get_signature(sd).copy()
                if sd_sig_gi.members_scope.is_valid():
                    var gi_hits = dm.arenas.scopes.lookup_local(
                        sd_sig_gi.members_scope, StringInterner.SYM_GETITEM
                    )
                    var sd_pds_v = dm.arenas.decls.decl_ids_view(
                        sd_sig_gi.param_decls
                    )
                    var sd_pds_gi = List[DeclId](capacity=len(sd_pds_v))
                    for pdi_gi in range(len(sd_pds_v)):
                        sd_pds_gi.append(sd_pds_v[pdi_gi])
                    var pv_len_gi = Int(st_pspan.count)
                    for ghi in range(len(gi_hits)):
                        var gid = _unwrap_import_decl(
                            dm, diag, gi_hits[ghi], span
                        )
                        if (
                            not dm.arenas.decls.is_valid_id(gid)
                            or dm.arenas.decls.get_entry(gid).kind
                            != DeclKind.fn_decl
                        ):
                            continue
                        if not dm.arenas.decls.has_signature(
                            gid
                        ) and not dm.active_decls.contains(gid):
                            try:
                                _ = dm.resolve_decl_signature(diag, gid, span)
                            except:
                                continue
                        if not dm.arenas.decls.has_signature(gid):
                            continue
                        var gi_ft = dm.arenas.types.resolve_canonical(
                            dm.arenas.decls.get_signature(gid).type_id
                        )
                        if not gi_ft.is_valid() or Int(gi_ft.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        if case .generator_type(_, gb_gi, _) = (
                            dm.arenas.types.get(gi_ft).kind
                        ):
                            gi_ft = dm.arenas.types.resolve_canonical(gb_gi)
                        if not gi_ft.is_valid() or Int(gi_ft.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        var gi_ret = TypeId.INVALID
                        if case .fn_type(_, _, fr_gi, _) = (
                            dm.arenas.types.get(gi_ft).kind
                        ):
                            gi_ret = dm.arenas.types.resolve_canonical(fr_gi)
                        if not gi_ret.is_valid() or Int(gi_ret.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        if case .ref_type(ri_gi, _, _) = (
                            dm.arenas.types.get(gi_ret).kind
                        ):
                            gi_ret = dm.arenas.types.resolve_canonical(ri_gi)
                        if not gi_ret.is_valid() or Int(gi_ret.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        match dm.arenas.types.get(gi_ret).kind:
                            case .param_decl_type(rpd_gi):
                                for pi_gi in range(
                                    min(len(sd_pds_gi), pv_len_gi)
                                ):
                                    if sd_pds_gi[pi_gi] == rpd_gi:
                                        target_idx = pi_gi
                                        break
                            case .param_index_type(_, rpi_gi):
                                if Int(rpi_gi) < pv_len_gi:
                                    target_idx = Int(rpi_gi)
                            case .simd_type(_, _) | .mlir_index_type():
                                return gi_ret
                            case _:
                                pass
                        if target_idx >= 0:
                            break
            if target_idx < 0:
                return None
        if sk == StdSymbolKind.span and pv_len_init >= 1 and pv_len_init <= 3:
            var pe0_u = dm.arenas.types.param_slice_view(st_pspan)[0]
            while pe0_u.is_valid() and Int(pe0_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(pe0_u.raw)]:
                    case .upcast(inner_u, _) | .downcast(inner_u, _):
                        pe0_u = inner_u
                    case _:
                        break
            var is_bool0 = False
            if pe0_u.is_valid() and Int(pe0_u.raw) < len(
                dm.arenas.param_exprs.nodes
            ):
                match dm.arenas.param_exprs.nodes[Int(pe0_u.raw)]:
                    case .value(.bool_val(_)):
                        is_bool0 = True
                    case .value(.struct_val(b0_st, _)):
                        var b0c = dm.arenas.types.resolve_canonical(b0_st)
                        if b0c.is_valid() and Int(b0c.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .struct_type(b0_sd_raw, _) = (
                                dm.arenas.types.get(b0c).kind
                            ):
                                var b0_sd = _unwrap_import_decl(
                                    dm, diag, b0_sd_raw, span
                                )
                                if dm.arenas.std_symbols.is_kind(
                                    b0_sd, StdSymbolKind.bool_type
                                ):
                                    is_bool0 = True
                    case .value(.ellipsis_val()):
                        if dm.arenas.decls.has_signature(sd):
                            var pds0 = dm.arenas.decls.decl_ids_view(
                                dm.arenas.decls.get_signature(sd).param_decls
                            )
                            if len(pds0) > 0:
                                if (
                                    dm.arenas.decls.get_entry(pds0[0]).name_sym
                                    == StringInterner.SYM_MUT
                                ):
                                    is_bool0 = True
                    case .param_decl_ref(b0_pd, b0_pt):
                        if dm.arenas.decls.is_valid_id(b0_pd):
                            var b0_sym = dm.arenas.decls.get_entry(
                                b0_pd
                            ).name_sym
                            if b0_sym == StringInterner.SYM_MUT or (
                                ".mut" in dm.arenas.interner.resolve_ref(b0_sym)
                            ):
                                is_bool0 = True
                        if not is_bool0 and b0_pt.is_valid():
                            var b0c = dm.arenas.types.resolve_canonical(b0_pt)
                            if b0c.is_valid() and Int(b0c.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(b0c).kind:
                                    case .mlir_int_type(bw_b, _):
                                        if bw_b == 1:
                                            is_bool0 = True
                                    case .struct_type(b0_sd_raw, _):
                                        var b0_sd = _unwrap_import_decl(
                                            dm, diag, b0_sd_raw, span
                                        )
                                        if dm.arenas.std_symbols.is_kind(
                                            b0_sd, StdSymbolKind.bool_type
                                        ):
                                            is_bool0 = True
                                    case _:
                                        pass
                    case _:
                        pass
            if not is_bool0:
                var ev0 = eval_param_expr_with_inliner(
                    pe0_u,
                    ctx,
                    dm.arenas.types,
                    dm.arenas.param_exprs,
                    dm.arenas.origins,
                    dm.arenas.traits,
                    cf_ctx.memo.inliner,
                    diag,
                    span,
                    emit_div_zero_error=False,
                )
                if ev0.kind != EvalOutcomeKind.error_poisoned:
                    var chk_t0 = TypeId.INVALID
                    match ev0.value:
                        case .bool_val(_):
                            is_bool0 = True
                        case .int_val(_, t0):
                            chk_t0 = t0
                        case .struct_val(t0, _):
                            chk_t0 = t0
                        case .symbolic_param_expr(spe0):
                            if spe0.is_valid() and Int(spe0.raw) < len(
                                dm.arenas.param_exprs.nodes
                            ):
                                match dm.arenas.param_exprs.nodes[
                                    Int(spe0.raw)
                                ]:
                                    case (
                                        .param_decl_ref(_, pt0)
                                        | .param_index_ref(_, _, pt0)
                                        | .param_op(_, _, pt0)
                                    ):
                                        chk_t0 = pt0
                                    case _:
                                        pass
                        case _:
                            pass
                    if chk_t0.is_valid():
                        var ct0 = dm.arenas.types.resolve_canonical(chk_t0)
                        if ct0.is_valid() and Int(ct0.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(ct0).kind:
                                case .mlir_int_type(bw0, _):
                                    if bw0 == 1:
                                        is_bool0 = True
                                case .struct_type(sd0_raw, _):
                                    var sd0 = _unwrap_import_decl(
                                        dm, diag, sd0_raw, span
                                    )
                                    if dm.arenas.std_symbols.is_kind(
                                        sd0, StdSymbolKind.bool_type
                                    ):
                                        is_bool0 = True
                                case _:
                                    pass
            if not is_bool0:
                target_idx = 0
        var pv_view_post = dm.arenas.types.param_slice_view(st_pspan)
        if target_idx < 0 or target_idx >= len(pv_view_post):
            return None
        var elem_pe = pv_view_post[target_idx]
        if elem_pe.is_valid() and Int(elem_pe.raw) < len(
            dm.arenas.param_exprs.nodes
        ):
            match dm.arenas.param_exprs.nodes[Int(elem_pe.raw)]:
                case .value(.type_val(etid_d)) | .value(
                    .singleton_val(etid_d)
                ) | .type_param(etid_d, _):
                    if etid_d.is_valid():
                        return etid_d
                case _:
                    pass
        var ev = eval_param_expr_with_inliner(
            elem_pe,
            ctx,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.origins,
            dm.arenas.traits,
            cf_ctx.memo.inliner,
            diag,
            span,
            emit_div_zero_error=False,
        )
        if ev.kind != EvalOutcomeKind.error_poisoned:
            if case .type_val(etid) = ev.value:
                if etid.is_valid():
                    return etid
            elif case .singleton_val(etid) = ev.value:
                if etid.is_valid():
                    return etid
    return None


def _is_safe_std_container_or_tuple_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not tid.is_valid():
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .tuple_type(_):
            return True
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            return (
                sk == StdSymbolKind.tuple
                or sk == StdSymbolKind.list
                or sk == StdSymbolKind.array
                or StdSymbols.is_span_kind(sk)
                or sk == StdSymbolKind.dict
                or sk == StdSymbolKind.set
            )
        case _:
            return False


def _infer_pvalue_type_id(
    pv: PValue, mut dm: DeclMaterializer, cf_ctx: ComptimeCFContext
) -> TypeId:
    match pv:
        case (
            .int_val(_, t)
            | .float_val(_, t)
            | .struct_val(t, _)
            | .enum_val(t, _, _)
            | .simd_val(_, t)
        ):
            if t.is_valid():
                return t
        case .mem_ref_val(raw_id, t):
            if (raw_id & _CT_LIST_BLOB_TAG) != 0 and t.is_valid():
                return t
        case .bool_val(_):
            return dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
        case .param_list_val(t, _):
            if t.is_valid():
                var ct = dm.arenas.types.resolve_canonical(t)
                if ct.is_valid() and Int(ct.raw) < Int(dm.arenas.types.count()):
                    if case .tuple_type(_) = dm.arenas.types.get(ct).kind:
                        return ct
        case .symbolic_param_expr(spe):
            if case .some(rt_info) = cf_ctx.exec.runtime_expr_types.find(spe):
                if rt_info[0] and rt_info[1].is_valid():
                    return rt_info[1]
        case _:
            pass
    return dm.arenas.types.type_type()


def _is_known_non_tuple_concrete_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not tid.is_valid():
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case (
            .type_type()
            | .meta_type(_)
            | .param_decl_type(_)
            | .param_index_type(_, _)
            | .type_projection(_, _, _)
            | .non_struct_type()
            | .error_type(_)
            | .tuple_type(_)
        ):
            return False
        case .struct_type(sd_raw, _):
            var sd = _unwrap_import_decl(dm, diag, sd_raw, span)
            if dm.arenas.std_symbols.is_kind(sd, StdSymbolKind.tuple):
                return False
            return True
        case _:
            return True


def _check_ast_target_against_type(
    ast_idx: UInt32,
    target_expr: ExprId,
    elem_tid: TypeId,
    stmt_span: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
) -> Optional[DiagId]:
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(target_expr)
    if not cur.is_valid():
        return None
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    match node.kind:
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                return _check_ast_target_against_type(
                    ast_idx, inner, elem_tid, stmt_span, dm, diag, ctx, cf_ctx
                )
        case .binary_op(bop, lhs, _):
            if bop == AstBinaryOp.type_pat or bop == AstBinaryOp.as_pat:
                return _check_ast_target_against_type(
                    ast_idx, lhs, elem_tid, stmt_span, dm, diag, ctx, cf_ctx
                )
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var sub_targets = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                sub_targets.append(ev[i])
            if case .some(tup_elems) = _extract_tuple_elem_types(
                elem_tid, dm, diag, ctx, cf_ctx, stmt_span
            ):
                if len(tup_elems) != len(sub_targets):
                    var err_site = (
                        node.span if node.span.file.is_valid() else stmt_span
                    )
                    return ctx._emit_diag(
                        diag,
                        "comptime-unpack-arity",
                        err_site,
                        "cannot unpack value of "
                        + String(len(tup_elems))
                        + " elements into "
                        + String(len(sub_targets))
                        + " values",
                    )
                for i in range(len(sub_targets)):
                    if tup_elems[i].is_valid():
                        var rec_err = _check_ast_target_against_type(
                            ast_idx,
                            sub_targets[i],
                            tup_elems[i],
                            stmt_span,
                            dm,
                            diag,
                            ctx,
                            cf_ctx,
                        )
                        if rec_err:
                            return rec_err
            elif _is_known_non_tuple_concrete_type(
                elem_tid, dm, diag, stmt_span
            ):
                var err_site = (
                    node.span if node.span.file.is_valid() else stmt_span
                )
                return ctx._emit_diag(
                    diag,
                    "comptime-unpack-type",
                    err_site,
                    "expected a tuple type to destructure",
                )

        case _:
            pass
    return None


def _unpack_ast_target_pvalue(
    ast_idx: UInt32,
    target_expr: ExprId,
    val: PValue,
    err_span: FileSpan,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut out_bindings: List[Tuple[UInt32, FileSpan, PValue]],
    emit_div_zero_error: Bool = False,
) -> Optional[DiagId]:
    var cur = dm.files.asts[Int(ast_idx)].unwrap_parens(target_expr)
    if not cur.is_valid():
        return None
    var node = dm.files.asts[Int(ast_idx)].get_expr(cur)
    var eff_site = node.span if node.span.file.is_valid() else err_span
    match node.kind:
        case .discard_lit():
            return None
        case .decl_ref(sym, _):
            if sym != 0 and sym != StringInterner.SYM_WILDCARD:
                out_bindings.append((sym, eff_site, val))
            return None
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                return _unpack_ast_target_pvalue(
                    ast_idx,
                    inner,
                    val,
                    err_span,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    out_bindings,
                    emit_div_zero_error=emit_div_zero_error,
                )
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.type_pat:
                return _unpack_ast_target_pvalue(
                    ast_idx,
                    lhs,
                    val,
                    err_span,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    out_bindings,
                    emit_div_zero_error=emit_div_zero_error,
                )
            elif bop == AstBinaryOp.as_pat:
                var d1 = _unpack_ast_target_pvalue(
                    ast_idx,
                    lhs,
                    val,
                    err_span,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    out_bindings,
                    emit_div_zero_error=emit_div_zero_error,
                )
                if d1:
                    return d1
                return _unpack_ast_target_pvalue(
                    ast_idx,
                    rhs,
                    val,
                    err_span,
                    dm,
                    diag,
                    ctx,
                    cf_ctx,
                    out_bindings,
                    emit_div_zero_error=emit_div_zero_error,
                )
        case .tuple_lit(espan) | .list_lit(espan):
            var ev = dm.files.asts[Int(ast_idx)].view_expr_ids(espan)
            var sub_targets = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                sub_targets.append(ev[i])
            if case .param_list_val(_, el_span) = val:
                var el_items = dm.arenas.param_exprs._snapshot_args(el_span)
                if len(el_items) != len(sub_targets):
                    return ctx._emit_diag(
                        diag,
                        "comptime-unpack-arity",
                        eff_site,
                        "cannot unpack value of "
                        + String(len(el_items))
                        + " elements into "
                        + String(len(sub_targets))
                        + " values",
                    )
                for i in range(len(sub_targets)):
                    var eev = eval_param_expr_with_inliner(
                        el_items[i],
                        ctx,
                        dm.arenas.types,
                        dm.arenas.param_exprs,
                        dm.arenas.origins,
                        dm.arenas.traits,
                        cf_ctx.memo.inliner,
                        diag,
                        eff_site,
                        emit_div_zero_error=emit_div_zero_error,
                    )
                    if eev.kind == EvalOutcomeKind.error_poisoned:
                        return _eval_diag_id(eev)
                    var sub_err = _unpack_ast_target_pvalue(
                        ast_idx,
                        sub_targets[i],
                        eev.value,
                        err_span,
                        dm,
                        diag,
                        ctx,
                        cf_ctx,
                        out_bindings,
                        emit_div_zero_error=emit_div_zero_error,
                    )
                    if sub_err:
                        return sub_err
                return None
            elif case .symbolic_param_expr(spe) = val:
                var spe_tid = TypeId.INVALID
                if spe.is_valid() and Int(spe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(spe.raw)]:
                        case .param_decl_ref(_, pt) | .param_index_ref(
                            _, _, pt
                        ) | .apply(_, _, pt):
                            spe_tid = pt
                        case _:
                            pass
                if spe_tid.is_valid():
                    var t_err = _check_ast_target_against_type(
                        ast_idx, cur, spe_tid, eff_site, dm, diag, ctx, cf_ctx
                    )
                    if t_err:
                        return t_err
                var sym_leaves = List[Tuple[UInt32, FileSpan]]()
                _collect_ast_target_syms(
                    dm.files.asts[Int(ast_idx)], cur, sym_leaves
                )
                if len(sym_leaves) == 1:
                    if (
                        sym_leaves[0][0] != 0
                        and sym_leaves[0][0] != StringInterner.SYM_WILDCARD
                    ):
                        out_bindings.append(
                            (sym_leaves[0][0], sym_leaves[0][1], val)
                        )
                else:
                    var unk_tid = dm.arenas.types.type_type()
                    for li in range(len(sym_leaves)):
                        var lsym = sym_leaves[li][0]
                        if lsym != 0 and lsym != StringInterner.SYM_WILDCARD:
                            var qv = PValue.symbolic_param_expr(
                                dm.arenas.param_exprs.intern(
                                    ParamExprNode.quote_node(
                                        dm.arenas.param_exprs.make_int(
                                            Int64(li), unk_tid
                                        )
                                    )
                                )
                            )
                            out_bindings.append((lsym, sym_leaves[li][1], qv))
                return None
            else:
                return ctx._emit_diag(
                    diag,
                    "comptime-unpack-type",
                    eff_site,
                    "expected a tuple type to destructure",
                )

        case _:
            pass
    return None


def _get_host_target_descriptor() -> TargetDescriptor:
    return TargetDescriptor.host()


def _unwrap_import_decl(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    in_d: DeclId,
    span: FileSpan,
) -> DeclId:
    return unwrap_import_decl(dm, diag, in_d, span, emit_diag=True)


def _eval_is_concrete_worklist(
    start_kind: UInt8,
    start_raw: UInt32,
    dm: DeclMaterializer,
    mut p_memo: Dict[ParamExprId, Bool],
    mut t_memo: Dict[TypeId, Bool],
) -> Bool:
    var p_active = Set[ParamExprId]()
    var t_active = Set[TypeId]()
    var work: List[Tuple[UInt8, UInt32, Bool]] = [
        (start_kind, start_raw, False)
    ]

    while len(work) > 0:
        var item = work.pop()
        var kind = item[0]
        var raw = item[1]
        var post = item[2]

        if kind == 0:
            var pid = ParamExprId(raw)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            if not post:
                if pid in p_memo or pid in p_active:
                    continue
                match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                    case .value(pv):
                        match pv:
                            case .symbolic_param_expr(_):
                                p_memo[pid] = False
                            case .type_val(tv) | .singleton_val(tv):
                                p_active.add(pid)
                                work.append((UInt8(0), pid.raw, True))
                                work.append((UInt8(1), tv.raw, False))
                            case .param_list_val(_, espan) | .struct_val(
                                _, espan
                            ):
                                var elems = (
                                    dm.arenas.param_exprs._snapshot_args(espan)
                                )
                                if len(elems) == 0:
                                    p_memo[pid] = True
                                else:
                                    p_active.add(pid)
                                    work.append((UInt8(0), pid.raw, True))
                                    var ei = len(elems) - 1
                                    while ei >= 0:
                                        work.append(
                                            (UInt8(0), elems[ei].raw, False)
                                        )
                                        ei -= 1
                            case _:
                                p_memo[pid] = True
                    case .param_op(_, aspan, _):
                        var args = dm.arenas.param_exprs._snapshot_args(aspan)
                        if len(args) == 0:
                            p_memo[pid] = True
                        else:
                            p_active.add(pid)
                            work.append((UInt8(0), pid.raw, True))
                            var ai = len(args) - 1
                            while ai >= 0:
                                work.append((UInt8(0), args[ai].raw, False))
                                ai -= 1
                    case .type_param(tv, _):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        work.append((UInt8(1), tv.raw, False))
                    case .type_conforms_to_trait(tgt, _):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        work.append((UInt8(0), tgt.raw, False))
                    case _:
                        p_memo[pid] = False
            else:
                var res = False
                match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                    case .value(pv):
                        match pv:
                            case .type_val(tv) | .singleton_val(tv):
                                if tv.is_valid():
                                    var ct = dm.arenas.types.resolve_canonical(
                                        tv
                                    )
                                    if ct.is_valid():
                                        res = t_memo.get(ct, False)
                            case .param_list_val(_, espan) | .struct_val(
                                _, espan
                            ):
                                var elems = (
                                    dm.arenas.param_exprs._snapshot_args(espan)
                                )
                                res = True
                                for i in range(len(elems)):
                                    if not p_memo.get(elems[i], False):
                                        res = False
                                        break
                            case _:
                                res = True
                    case .param_op(_, aspan, _):
                        var args = dm.arenas.param_exprs._snapshot_args(aspan)
                        res = True
                        for i in range(len(args)):
                            if not p_memo.get(args[i], False):
                                res = False
                                break
                    case .type_param(tv, _):
                        if tv.is_valid():
                            var ct = dm.arenas.types.resolve_canonical(tv)
                            if ct.is_valid():
                                res = t_memo.get(ct, False)
                    case .type_conforms_to_trait(tgt, _):
                        res = p_memo.get(tgt, False)
                    case _:
                        res = False
                p_active.discard(pid)
                p_memo[pid] = res
        else:
            var in_tid = TypeId(raw)
            if not in_tid.is_valid():
                continue
            var ct = dm.arenas.types.resolve_canonical(in_tid)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            if not post:
                if ct in t_memo or ct in t_active:
                    continue
                match dm.arenas.types.get(ct).kind:
                    case (
                        .param_decl_type(_)
                        | .param_index_type(_, _)
                        | .type_projection(_, _, _)
                        | .mlir_deferred_type(_)
                        | .error_type(_)
                    ):
                        t_memo[ct] = False
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        var pv = dm.arenas.types.param_slice_view(pspan)
                        if len(pv) == 0:
                            t_memo[ct] = True
                        else:
                            t_active.add(ct)
                            work.append((UInt8(1), ct.raw, True))
                            var pi = len(pv) - 1
                            while pi >= 0:
                                work.append((UInt8(0), pv[pi].raw, False))
                                pi -= 1
                    case .tuple_type(tspan):
                        var tv = dm.arenas.types.type_slice_view(tspan)
                        if len(tv) == 0:
                            t_memo[ct] = True
                        else:
                            t_active.add(ct)
                            work.append((UInt8(1), ct.raw, True))
                            var ti = len(tv) - 1
                            while ti >= 0:
                                work.append((UInt8(1), tv[ti].raw, False))
                                ti -= 1
                    case (
                        .ref_type(inner, _, _)
                        | .some_trait(inner)
                        | .pointer_type(inner, _, _)
                        | .meta_type(inner)
                        | .param_list_type(inner)
                    ):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(1), inner.raw, False))
                    case .simd_type(dt_e, sz_e):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(0), sz_e.raw, False))
                        work.append((UInt8(0), dt_e.raw, False))
                    case .pop_array_type(sz_e, elt_tid):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(1), elt_tid.raw, False))
                        work.append((UInt8(0), sz_e.raw, False))
                    case (
                        .variant_type(pe)
                        | .untagged_union_type(pe)
                        | .pop_union_type(pe)
                    ):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(0), pe.raw, False))
                    case _:
                        t_memo[ct] = True
            else:
                var res = False
                match dm.arenas.types.get(ct).kind:
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        var pv = dm.arenas.types.param_slice_view(pspan)
                        res = True
                        for i in range(len(pv)):
                            if not p_memo.get(pv[i], False):
                                res = False
                                break
                    case .tuple_type(tspan):
                        var tv = dm.arenas.types.type_slice_view(tspan)
                        res = True
                        for i in range(len(tv)):
                            var sub_t = tv[i]
                            var sub_ct = dm.arenas.types.resolve_canonical(
                                sub_t
                            ) if sub_t.is_valid() else TypeId.INVALID
                            if not sub_ct.is_valid() or not t_memo.get(
                                sub_ct, False
                            ):
                                res = False
                                break
                    case (
                        .ref_type(inner, _, _)
                        | .some_trait(inner)
                        | .pointer_type(inner, _, _)
                        | .meta_type(inner)
                        | .param_list_type(inner)
                    ):
                        if inner.is_valid():
                            var inner_ct = dm.arenas.types.resolve_canonical(
                                inner
                            )
                            if inner_ct.is_valid():
                                res = t_memo.get(inner_ct, False)
                    case .simd_type(dt_e, sz_e):
                        res = p_memo.get(dt_e, False) and p_memo.get(
                            sz_e, False
                        )
                    case .pop_array_type(sz_e, elt_tid):
                        if elt_tid.is_valid():
                            var elt_ct = dm.arenas.types.resolve_canonical(
                                elt_tid
                            )
                            if elt_ct.is_valid():
                                res = p_memo.get(sz_e, False) and t_memo.get(
                                    elt_ct, False
                                )
                    case (
                        .variant_type(pe)
                        | .untagged_union_type(pe)
                        | .pop_union_type(pe)
                    ):
                        res = p_memo.get(pe, False)
                    case _:
                        res = True
                t_active.discard(ct)
                t_memo[ct] = res

    if start_kind == 0:
        return p_memo.get(ParamExprId(start_raw), False)
    var stid = TypeId(start_raw)
    if not stid.is_valid():
        return False
    var sct = dm.arenas.types.resolve_canonical(stid)
    if not sct.is_valid():
        return False
    return t_memo.get(sct, False)


def _type_id_is_concrete(tid: TypeId, dm: DeclMaterializer) -> Bool:
    var p_memo = Dict[ParamExprId, Bool]()
    var t_memo = Dict[TypeId, Bool]()
    return _eval_is_concrete_worklist(UInt8(1), tid.raw, dm, p_memo, t_memo)


def _type_id_is_concrete_cached(
    tid: TypeId, dm: DeclMaterializer, mut cf_ctx: ComptimeCFContext
) -> Bool:
    return _eval_is_concrete_worklist(
        UInt8(1),
        tid.raw,
        dm,
        cf_ctx.memo.concrete_p_memo,
        cf_ctx.memo.concrete_t_memo,
    )


def _pvalue_is_concrete(pv: PValue, dm: DeclMaterializer) -> Bool:
    match pv:
        case (
            .symbolic_param_expr(_)
            | .none_val()
            | .ellipsis_val()
            | .error_pval(_)
        ):
            return False
        case .type_val(tv) | .singleton_val(tv):
            return _type_id_is_concrete(tv, dm)
        case .param_list_val(_, espan):
            var elems = dm.arenas.param_exprs._snapshot_args(espan)
            if len(elems) == 0:
                return True
            var p_memo = Dict[ParamExprId, Bool]()
            var t_memo = Dict[TypeId, Bool]()
            for i in range(len(elems)):
                if not _eval_is_concrete_worklist(
                    UInt8(0), elems[i].raw, dm, p_memo, t_memo
                ):
                    return False
            return True
        case .struct_val(sv_tid, espan):
            if sv_tid.is_valid() and not _type_id_is_concrete(sv_tid, dm):
                return False
            var elems = dm.arenas.param_exprs._snapshot_args(espan)
            if len(elems) == 0:
                return True
            var p_memo = Dict[ParamExprId, Bool]()
            var t_memo = Dict[TypeId, Bool]()
            for i in range(len(elems)):
                if not _eval_is_concrete_worklist(
                    UInt8(0), elems[i].raw, dm, p_memo, t_memo
                ):
                    return False
            return True
        case _:
            return True


def _eval_has_generic_param_worklist(
    start_kind: UInt8,
    start_raw: UInt32,
    dm: DeclMaterializer,
    mut p_memo: Dict[ParamExprId, Bool],
    mut t_memo: Dict[TypeId, Bool],
) -> Bool:
    var p_active = Set[ParamExprId]()
    var t_active = Set[TypeId]()
    var work: List[Tuple[UInt8, UInt32, Bool]] = [
        (start_kind, start_raw, False)
    ]

    while len(work) > 0:
        var item = work.pop()
        var kind = item[0]
        var raw = item[1]
        var post = item[2]

        if kind == 1:
            var in_tid = TypeId(raw)
            if not in_tid.is_valid():
                continue
            var ct = dm.arenas.types.resolve_canonical(in_tid)
            if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
                continue
            if not post:
                if ct in t_memo or ct in t_active:
                    continue
                match dm.arenas.types.get(ct).kind:
                    case (
                        .param_decl_type(_)
                        | .param_index_type(_, _)
                        | .type_projection(_, _, _)
                        | .mlir_deferred_type(_)
                        | .error_type(_)
                    ):
                        t_memo[ct] = True
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        var pv = dm.arenas.types.param_slice_view(pspan)
                        if len(pv) == 0:
                            t_memo[ct] = False
                        else:
                            t_active.add(ct)
                            work.append((UInt8(1), ct.raw, True))
                            var pi = len(pv) - 1
                            while pi >= 0:
                                work.append((UInt8(0), pv[pi].raw, False))
                                pi -= 1
                    case .tuple_type(tspan):
                        var tv = dm.arenas.types.type_slice_view(tspan)
                        if len(tv) == 0:
                            t_memo[ct] = False
                        else:
                            t_active.add(ct)
                            work.append((UInt8(1), ct.raw, True))
                            var ti = len(tv) - 1
                            while ti >= 0:
                                work.append((UInt8(1), tv[ti].raw, False))
                                ti -= 1
                    case (
                        .ref_type(inner, _, _)
                        | .some_trait(inner)
                        | .pointer_type(inner, _, _)
                        | .meta_type(inner)
                        | .param_list_type(inner)
                    ):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(1), inner.raw, False))
                    case .simd_type(dt_e, sz_e):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(0), sz_e.raw, False))
                        work.append((UInt8(0), dt_e.raw, False))
                    case .pop_array_type(sz_e, elt_tid):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(1), elt_tid.raw, False))
                        work.append((UInt8(0), sz_e.raw, False))
                    case (
                        .variant_type(pe)
                        | .untagged_union_type(pe)
                        | .pop_union_type(pe)
                    ):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(0), pe.raw, False))
                    case _:
                        t_memo[ct] = False
            else:
                var res = False
                match dm.arenas.types.get(ct).kind:
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        var pv = dm.arenas.types.param_slice_view(pspan)
                        for i in range(len(pv)):
                            if p_memo.get(pv[i], False):
                                res = True
                                break
                    case .tuple_type(tspan):
                        var tv = dm.arenas.types.type_slice_view(tspan)
                        for i in range(len(tv)):
                            var sub_t = tv[i]
                            if sub_t.is_valid():
                                var sub_ct = dm.arenas.types.resolve_canonical(
                                    sub_t
                                )
                                if sub_ct.is_valid() and t_memo.get(
                                    sub_ct, False
                                ):
                                    res = True
                                    break
                    case (
                        .ref_type(inner, _, _)
                        | .some_trait(inner)
                        | .pointer_type(inner, _, _)
                        | .meta_type(inner)
                        | .param_list_type(inner)
                    ):
                        if inner.is_valid():
                            var inner_ct = dm.arenas.types.resolve_canonical(
                                inner
                            )
                            if inner_ct.is_valid():
                                res = t_memo.get(inner_ct, False)
                    case .simd_type(dt_e, sz_e):
                        res = p_memo.get(dt_e, False) or p_memo.get(sz_e, False)
                    case .pop_array_type(sz_e, elt_tid):
                        res = p_memo.get(sz_e, False)
                        if not res and elt_tid.is_valid():
                            var elt_ct = dm.arenas.types.resolve_canonical(
                                elt_tid
                            )
                            if elt_ct.is_valid():
                                res = t_memo.get(elt_ct, False)
                    case (
                        .variant_type(pe)
                        | .untagged_union_type(pe)
                        | .pop_union_type(pe)
                    ):
                        res = p_memo.get(pe, False)
                    case _:
                        res = False
                t_active.discard(ct)
                t_memo[ct] = res
        else:
            var pid = ParamExprId(raw)
            if not pid.is_valid() or Int(pid.raw) >= len(
                dm.arenas.param_exprs.nodes
            ):
                continue
            if not post:
                if pid in p_memo or pid in p_active:
                    continue
                match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                    case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                        p_memo[pid] = True
                    case .value(pv):
                        match pv:
                            case .error_pval(_):
                                p_memo[pid] = True
                            case .symbolic_param_expr(se):
                                p_active.add(pid)
                                work.append((UInt8(0), pid.raw, True))
                                work.append((UInt8(0), se.raw, False))
                            case .type_val(tv) | .singleton_val(tv):
                                p_active.add(pid)
                                work.append((UInt8(0), pid.raw, True))
                                work.append((UInt8(1), tv.raw, False))
                            case .param_list_val(_, espan) | .struct_val(
                                _, espan
                            ):
                                var elems = (
                                    dm.arenas.param_exprs._snapshot_args(espan)
                                )
                                if len(elems) == 0:
                                    p_memo[pid] = False
                                else:
                                    p_active.add(pid)
                                    work.append((UInt8(0), pid.raw, True))
                                    var ei = len(elems) - 1
                                    while ei >= 0:
                                        work.append(
                                            (UInt8(0), elems[ei].raw, False)
                                        )
                                        ei -= 1
                            case _:
                                p_memo[pid] = False
                    case .param_op(_, aspan, _) | .apply(_, aspan, _):
                        var args = dm.arenas.param_exprs._snapshot_args(aspan)
                        if len(args) == 0:
                            p_memo[pid] = False
                        else:
                            p_active.add(pid)
                            work.append((UInt8(0), pid.raw, True))
                            var ai = len(args) - 1
                            while ai >= 0:
                                work.append((UInt8(0), args[ai].raw, False))
                                ai -= 1
                    case .type_conforms_to_trait(tgt, _):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        work.append((UInt8(0), tgt.raw, False))
                    case .struct_extract(b, _, _) | .struct_extract_named(
                        b, _, _
                    ):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        work.append((UInt8(0), b.raw, False))
                    case _:
                        p_memo[pid] = False
            else:
                var res = False
                match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
                    case .value(pv):
                        match pv:
                            case .symbolic_param_expr(se):
                                res = p_memo.get(se, False)
                            case .type_val(tv) | .singleton_val(tv):
                                if tv.is_valid():
                                    var ct = dm.arenas.types.resolve_canonical(
                                        tv
                                    )
                                    if ct.is_valid():
                                        res = t_memo.get(ct, False)
                            case .param_list_val(_, espan) | .struct_val(
                                _, espan
                            ):
                                var elems = (
                                    dm.arenas.param_exprs._snapshot_args(espan)
                                )
                                for i in range(len(elems)):
                                    if p_memo.get(elems[i], False):
                                        res = True
                                        break
                            case _:
                                res = False
                    case .param_op(_, aspan, _) | .apply(_, aspan, _):
                        var args = dm.arenas.param_exprs._snapshot_args(aspan)
                        for i in range(len(args)):
                            if p_memo.get(args[i], False):
                                res = True
                                break
                    case .type_conforms_to_trait(tgt, _):
                        res = p_memo.get(tgt, False)
                    case .struct_extract(b, _, _) | .struct_extract_named(
                        b, _, _
                    ):
                        res = p_memo.get(b, False)
                    case _:
                        res = False
                p_active.discard(pid)
                p_memo[pid] = res

    if start_kind == 0:
        return p_memo.get(ParamExprId(start_raw), False)
    var stid = TypeId(start_raw)
    if not stid.is_valid():
        return False
    var sct = dm.arenas.types.resolve_canonical(stid)
    if not sct.is_valid():
        return False
    return t_memo.get(sct, False)


def _type_id_has_generic_param(tid: TypeId, dm: DeclMaterializer) -> Bool:
    var p_memo = Dict[ParamExprId, Bool]()
    var t_memo = Dict[TypeId, Bool]()
    return _eval_has_generic_param_worklist(
        UInt8(1), tid.raw, dm, p_memo, t_memo
    )


def _param_expr_has_generic_param(
    pid: ParamExprId, dm: DeclMaterializer
) -> Bool:
    var p_memo = Dict[ParamExprId, Bool]()
    var t_memo = Dict[TypeId, Bool]()
    return _eval_has_generic_param_worklist(
        UInt8(0), pid.raw, dm, p_memo, t_memo
    )


def _pvalue_has_generic_param_cached(
    pv: PValue, dm: DeclMaterializer, mut cf_ctx: ComptimeCFContext
) -> Bool:
    match pv:
        case .symbolic_param_expr(se):
            return _eval_has_generic_param_worklist(
                UInt8(0),
                se.raw,
                dm,
                cf_ctx.memo.generic_p_memo,
                cf_ctx.memo.generic_t_memo,
            )
        case .type_val(tv) | .singleton_val(tv):
            return _eval_has_generic_param_worklist(
                UInt8(1),
                tv.raw,
                dm,
                cf_ctx.memo.generic_p_memo,
                cf_ctx.memo.generic_t_memo,
            )
        case .param_list_val(_, espan) | .struct_val(_, espan):
            var elems = dm.arenas.param_exprs._snapshot_args(espan)
            for i in range(len(elems)):
                if _eval_has_generic_param_worklist(
                    UInt8(0),
                    elems[i].raw,
                    dm,
                    cf_ctx.memo.generic_p_memo,
                    cf_ctx.memo.generic_t_memo,
                ):
                    return True
            return False
        case _:
            return False


def _pvalue_has_generic_param(pv: PValue, dm: DeclMaterializer) -> Bool:
    match pv:
        case .error_pval(_):
            return True
        case .symbolic_param_expr(se):
            return _param_expr_has_generic_param(se, dm)
        case .type_val(tv) | .singleton_val(tv):
            return _type_id_has_generic_param(tv, dm)
        case .param_list_val(_, espan) | .struct_val(_, espan):
            var elems = dm.arenas.param_exprs._snapshot_args(espan)
            if len(elems) == 0:
                return False
            var p_memo = Dict[ParamExprId, Bool]()
            var t_memo = Dict[TypeId, Bool]()
            for i in range(len(elems)):
                if _eval_has_generic_param_worklist(
                    UInt8(0), elems[i].raw, dm, p_memo, t_memo
                ):
                    return True
            return False
        case _:
            return False


def _origin_mut_spec_key(
    m: OriginMutability, dm: DeclMaterializer, depth: Int = 0
) -> String:
    match m:
        case .imm():
            return "i"
        case .mut():
            return "m"
        case .parametric(pe):
            return "p(" + _param_expr_spec_key(pe, dm, depth + 1) + ")"


def _type_id_spec_key(
    tid: TypeId, dm: DeclMaterializer, depth: Int = 0
) -> String:
    var ctid = dm.arenas.types.resolve_canonical(tid)
    if (
        depth > 8
        or not ctid.is_valid()
        or Int(ctid.raw) >= Int(dm.arenas.types.count())
    ):
        return String(ctid.raw)
    match dm.arenas.types.get(ctid).kind:
        case .struct_type(sd, pspan):
            var out = "ST(" + String(sd.raw) + ",["
            var pv = dm.arenas.types.param_slice_view(pspan)
            var ps = List[ParamExprId](capacity=len(pv))
            for i in range(len(pv)):
                ps.append(pv[i])
            for i in range(len(ps)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(ps[i], dm, depth + 1)
            return out + "])"
        case .fn_literal(fd, pspan):
            var out = "FL(" + String(fd.raw) + ",["
            var pv = dm.arenas.types.param_slice_view(pspan)
            var ps = List[ParamExprId](capacity=len(pv))
            for i in range(len(pv)):
                ps.append(pv[i])
            for i in range(len(ps)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(ps[i], dm, depth + 1)
            return out + "])"
        case .tuple_type(tspan):
            var out = "TP(["
            var tv = dm.arenas.types.type_slice_view(tspan)
            var ts = List[TypeId](capacity=len(tv))
            for i in range(len(tv)):
                ts.append(tv[i])
            for i in range(len(ts)):
                if i > 0:
                    out += ","
                out += _type_id_spec_key(ts[i], dm, depth + 1)
            return out + "])"
        case .ref_type(inner, oid, rmut):
            return (
                "RF("
                + _type_id_spec_key(inner, dm, depth + 1)
                + ","
                + String(oid.raw)
                + ","
                + String(rmut)
                + ")"
            )
        case .some_trait(inner):
            return "SM(" + _type_id_spec_key(inner, dm, depth + 1) + ")"
        case _:
            return String(ctid.raw)


def _param_expr_spec_key(
    pid: ParamExprId, dm: DeclMaterializer, depth: Int = 0
) -> String:
    if (
        depth > 16
        or not pid.is_valid()
        or Int(pid.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return "E(" + String(pid.raw) + ")"
    match dm.arenas.param_exprs.nodes[Int(pid.raw)]:
        case .value(inner_pv):
            return "V(" + _pvalue_spec_key(inner_pv, dm, depth + 1) + ")"
        case .param_op(opc, osp, _):
            if opc == ParamOpCode.enclosing_struct_ctx and osp.count == 1:
                var oargs = dm.arenas.param_exprs._snapshot_args(osp)
                if len(oargs) == 1:
                    return (
                        "OCTX("
                        + _param_expr_spec_key(oargs[0], dm, depth + 1)
                        + ")"
                    )
        case _:
            pass
    return "E(" + String(pid.raw) + ")"


def _pvalue_spec_key(
    pv: PValue, dm: DeclMaterializer, depth: Int = 0
) -> String:
    if depth > 16:
        return "DEPTH"
    match pv:
        case .int_val(iv, tid):
            return (
                "I("
                + String(dm.arenas.types.resolve_canonical(tid).raw)
                + ":"
                + String(iv)
                + ")"
            )
        case .bigint_val(lspan, is_neg, tid):
            var out = (
                "BI("
                + String(dm.arenas.types.resolve_canonical(tid).raw)
                + ","
                + ("-" if is_neg else "+")
                + ",["
            )
            if not lspan.is_empty() and Int(lspan.start) + Int(
                lspan.count
            ) <= len(dm.arenas.param_exprs.bigint_limb_pool):
                var limbs = dm.arenas.param_exprs.bigint_limbs_view(lspan)
                for i in range(len(limbs)):
                    if i > 0:
                        out += ","
                    out += String(limbs[i])
            return out + "])"
        case .bool_val(bv):
            return "B(T)" if bv else "B(F)"
        case .float_val(bits, tid):
            return (
                "F("
                + String(dm.arenas.types.resolve_canonical(tid).raw)
                + ":"
                + String(bits)
                + ")"
            )
        case .simd_val(espan, tid):
            var out = "SIMD(" + _type_id_spec_key(tid, dm, depth + 1) + ",["
            var elems = dm.arenas.param_exprs._snapshot_args(espan)
            for i in range(len(elems)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(elems[i], dm, depth + 1)
            return out + "])"
        case .string_val(sym):
            var s = dm.arenas.interner.resolve_ref(sym) if Int(sym) < Int(
                dm.arenas.interner.count()
            ) else String("")
            return (
                "S("
                + String(sym)
                + ":"
                + String(s.byte_length())
                + ":"
                + s
                + ")"
            )
        case .dtype_val(dt):
            return "DT(" + String(dt) + ")"
        case .type_val(tid):
            return "T(" + _type_id_spec_key(tid, dm, depth + 1) + ")"
        case .origin_val(oid):
            return "O(" + String(oid.raw) + ")"
        case .origin_set_val(sspan):
            var out = "OS(["
            var elems = dm.arenas.origins.snapshot_origin_set(sspan)
            for i in range(len(elems)):
                if i > 0:
                    out += ","
                out += (
                    String(elems[i].origin.raw)
                    + ":"
                    + _origin_mut_spec_key(elems[i].mutability, dm, depth + 1)
                )
            return out + "])"
        case .param_list_val(tid, sspan):
            var out = "PL(" + _type_id_spec_key(tid, dm, depth + 1) + ",["
            var elems = dm.arenas.param_exprs._snapshot_args(sspan)
            for i in range(len(elems)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(elems[i], dm, depth + 1)
            return out + "])"
        case .struct_val(tid, sspan):
            var out = "STV(" + _type_id_spec_key(tid, dm, depth + 1) + ",["
            var fields = dm.arenas.param_exprs._snapshot_args(sspan)
            for i in range(len(fields)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(fields[i], dm, depth + 1)
            return out + "])"
        case .enum_val(tid, tag, sspan):
            var out = (
                "ENV("
                + _type_id_spec_key(tid, dm, depth + 1)
                + ","
                + String(tag)
                + ",["
            )
            var fields = dm.arenas.param_exprs._snapshot_args(sspan)
            for i in range(len(fields)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(fields[i], dm, depth + 1)
            return out + "])"
        case .ref_pack_val(sspan, oid):
            var out = "RP(" + String(oid.raw) + ",["
            var elems = dm.arenas.origins.snapshot_origin_set(sspan)
            for i in range(len(elems)):
                if i > 0:
                    out += ","
                out += (
                    String(elems[i].origin.raw)
                    + ":"
                    + _origin_mut_spec_key(elems[i].mutability, dm, depth + 1)
                )
            return out + "])"
        case .generator_val(did, sspan):
            var out = "GEN(" + String(did.raw) + ",["
            var args = dm.arenas.param_exprs._snapshot_args(sspan)
            for i in range(len(args)):
                if i > 0:
                    out += ","
                out += _param_expr_spec_key(args[i], dm, depth + 1)
            return out + "])"
        case .mem_ref_val(bidx, tid):
            return (
                "MR("
                + String(bidx)
                + ":"
                + _type_id_spec_key(tid, dm, depth + 1)
                + ")"
            )
        case .symbolic_param_expr(peid):
            return "SYM(" + String(peid.raw) + ")"
        case .none_val():
            return "N"
        case .singleton_val(tid):
            return "SG(" + _type_id_spec_key(tid, dm, depth + 1) + ")"
        case .ellipsis_val():
            return "..."
        case .target_val(tid):
            return "TGT(" + String(tid) + ")"
        case .build_info_val(bid):
            return "BINFO(" + String(bid) + ")"
        case .error_pval(did):
            return "ERR(" + String(did.raw) + ")"


def _type_contains_wildcard_ellipsis(
    tid: TypeId, dm: DeclMaterializer, depth: Int = 0
) -> Bool:
    if (
        depth > 4
        or not tid.is_valid()
        or Int(tid.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .struct_type(_, psp):
            var pv = dm.arenas.types.param_slice_view(psp)
            for i in range(len(pv)):
                var pe = pv[i]
                if pe.is_valid() and Int(pe.raw) < len(
                    dm.arenas.param_exprs.nodes
                ):
                    match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                        case .value(.ellipsis_val()):
                            return True
                        case .value(.type_val(it)) | .type_param(it, _):
                            if _type_contains_wildcard_ellipsis(
                                it, dm, depth + 1
                            ):
                                return True
                        case _:
                            pass
            return False
        case .ref_type(it, _, _) | .pointer_type(it, _, _):
            return _type_contains_wildcard_ellipsis(it, dm, depth + 1)
        case .tuple_type(tsp):
            var tv = dm.arenas.types.type_slice_view(tsp)
            for i in range(len(tv)):
                if _type_contains_wildcard_ellipsis(tv[i], dm, depth + 1):
                    return True
            return False
        case _:
            return False


def _is_uninstantiated_generic_fn(
    fn_decl: DeclId, dm: DeclMaterializer, check_ancestors: Bool = True
) -> Bool:
    var cur = fn_decl
    var steps = 0
    while steps < 32 and dm.arenas.decls.is_valid_id(cur):
        if dm.arenas.decls.has_signature(cur):
            var csig = dm.arenas.decls.get_signature(cur).copy()
            if not csig.param_decls.is_empty():
                return True
            if not dm.arenas.decls.get_param_specs(cur).is_empty():
                return True
            var cft = dm.arenas.types.resolve_canonical(csig.type_id)
            if cft.is_valid() and Int(cft.raw) < Int(dm.arenas.types.count()):
                match dm.arenas.types.get(cft).kind:
                    case .generator_type(gp_sp, _, _):
                        if not gp_sp.is_empty():
                            return True
                    case .fn_type(fn_psp, fn_asp, _, _):
                        if not fn_psp.is_empty():
                            return True
                        var av = dm.arenas.types.fn_param_slice_view(fn_asp)
                        for ai in range(len(av)):
                            if _type_contains_wildcard_ellipsis(
                                av[ai].type_id, dm
                            ):
                                return True
                    case _:
                        pass
        if not check_ancestors:
            break
        var e = dm.arenas.decls.get_entry(cur).copy()
        if (
            e.kind == DeclKind.file_module_decl
            or e.kind == DeclKind.module_decl
            or e.kind == DeclKind.package_decl
        ):
            break
        cur = e.parent_decl
        steps += 1
    return False


def is_floating_dtype_code(dt: UInt16) -> Bool:
    """Shared floating-point `DType` predicate across `eval` and `sema`."""
    return (dt & 0x40) != 0 or (dt >= 6 and dt <= 9) or dt == 13


def _is_floating_point_dtype(dt: UInt16) -> Bool:
    return is_floating_dtype_code(dt)


def _unwrap_dtype_from_pvalue(
    pv: PValue, dm: DeclMaterializer
) -> Optional[UInt16]:
    if case .dtype_val(dt) = pv:
        return dt
    if case .struct_val(sv_tid, fspan) = pv:
        if fspan.count == 1 and dm.arenas.types.is_std_dtype_type(sv_tid):
            var fields = dm.arenas.param_exprs._snapshot_args(fspan)
            if (
                len(fields) == 1
                and fields[0].is_valid()
                and Int(fields[0].raw) < len(dm.arenas.param_exprs.nodes)
            ):
                if case .value(fpv) = dm.arenas.param_exprs.nodes[
                    Int(fields[0].raw)
                ]:
                    if case .dtype_val(dt) = fpv:
                        return dt
    if case .symbolic_param_expr(se) = pv:
        if se.is_valid() and Int(se.raw) < len(dm.arenas.param_exprs.nodes):
            if case .value(ipv) = dm.arenas.param_exprs.nodes[Int(se.raw)]:
                return _unwrap_dtype_from_pvalue(ipv, dm)
    return None


def _unwrap_int_from_param_expr(
    pid: ParamExprId, dm: DeclMaterializer
) -> Optional[Int64]:
    if not pid.is_valid() or Int(pid.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    if case .some(iv) = dm.arenas.param_exprs._as_int_val(pid):
        return iv[0]
    if case .value(pv) = dm.arenas.param_exprs.nodes[Int(pid.raw)]:
        if case .struct_val(sv_tid, fspan) = pv:
            if fspan.count == 1 and dm.arenas.types.is_std_int_or_simd_type(
                sv_tid
            ):
                var fields = dm.arenas.param_exprs._snapshot_args(fspan)
                if len(fields) == 1:
                    if case .some(iv) = dm.arenas.param_exprs._as_int_val(
                        fields[0]
                    ):
                        return iv[0]
        elif case .symbolic_param_expr(se) = pv:
            return _unwrap_int_from_param_expr(se, dm)
    return None


def _unwrap_dtype_from_param_expr(
    pid: ParamExprId, dm: DeclMaterializer
) -> Optional[UInt16]:
    if not pid.is_valid() or Int(pid.raw) >= len(dm.arenas.param_exprs.nodes):
        return None
    if case .some(dt) = dm.arenas.param_exprs._as_dtype_val(pid):
        return dt
    if case .value(pv) = dm.arenas.param_exprs.nodes[Int(pid.raw)]:
        return _unwrap_dtype_from_pvalue(pv, dm)
    return None


def _is_scalar_float_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Bool:
    if not tid.is_valid():
        return False
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return False
    match dm.arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return True
        case .mlir_opaque_type(sym):
            return StringInterner.is_float_mlir_sym(sym)
        case .simd_type(dt_e, sz_e):
            if case .some(sz) = _unwrap_int_from_param_expr(sz_e, dm):
                if sz != 1:
                    return False
            else:
                return False
            if case .some(dt) = _unwrap_dtype_from_param_expr(dt_e, dm):
                return _is_floating_point_dtype(dt)
            return False
        case .struct_type(sd_raw, pspan):
            var st_sd_raw = sd_raw
            var st_pspan = pspan
            var sd = _unwrap_import_decl(dm, diag, st_sd_raw, span)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if StdSymbols.is_float_scalar_kind(sk):
                return True
            if sk == StdSymbolKind.simd:
                var pv = dm.arenas.types.param_slice_view(st_pspan)
                if len(pv) == 2:
                    if case .some(sz) = _unwrap_int_from_param_expr(pv[1], dm):
                        if sz != 1:
                            return False
                    else:
                        return False
                    if case .some(dt) = _unwrap_dtype_from_param_expr(
                        pv[0], dm
                    ):
                        return _is_floating_point_dtype(dt)
            if sk == StdSymbolKind.scalar:
                var pv = dm.arenas.types.param_slice_view(st_pspan)
                if len(pv) == 1:
                    if case .some(dt) = _unwrap_dtype_from_param_expr(
                        pv[0], dm
                    ):
                        return _is_floating_point_dtype(dt)
            return False
        case _:
            return False


def _is_scalar_int_or_bool_type(
    tid: TypeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[Bool]:
    """Returns Some(True) for Bool/DType.bool scalar, Some(False) for integer scalar, None otherwise.
    """
    if not tid.is_valid():
        return None
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return None
    match dm.arenas.types.get(ct).kind:
        case .pop_int_literal_type() | .mlir_index_type():
            return False
        case .mlir_int_type(w, _):
            return w == 1
        case .simd_type(dt_e, sz_e):
            if case .some(sz) = _unwrap_int_from_param_expr(sz_e, dm):
                if sz != 1:
                    return None
            else:
                return None
            if case .some(dt) = _unwrap_dtype_from_param_expr(dt_e, dm):
                if _is_floating_point_dtype(dt):
                    return None
                return dt == 1
            return None
        case .struct_type(sd_raw, pspan):
            var st_sd_raw = sd_raw
            var st_pspan = pspan
            var sd = _unwrap_import_decl(dm, diag, st_sd_raw, span)
            var sk = dm.arenas.std_symbols.kind_of_decl(sd)
            if sk == StdSymbolKind.bool_type:
                return True
            if (
                StdSymbols.is_int_scalar_kind(sk)
                or sk == StdSymbolKind.int_literal
            ):
                return False
            if sk == StdSymbolKind.simd:
                var pv = dm.arenas.types.param_slice_view(st_pspan)
                if len(pv) == 2:
                    if case .some(sz) = _unwrap_int_from_param_expr(pv[1], dm):
                        if sz != 1:
                            return None
                    else:
                        return None
                    if case .some(dt) = _unwrap_dtype_from_param_expr(
                        pv[0], dm
                    ):
                        if _is_floating_point_dtype(dt):
                            return None
                        return dt == 1
            if sk == StdSymbolKind.scalar:
                var pv = dm.arenas.types.param_slice_view(st_pspan)
                if len(pv) == 1:
                    if case .some(dt) = _unwrap_dtype_from_param_expr(
                        pv[0], dm
                    ):
                        if _is_floating_point_dtype(dt):
                            return None
                        return dt == 1
            return None
        case _:
            return None


def _eval_comptime_bit_and_traits(
    l_val: PValue,
    r_val: PValue,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    eff_site: FileSpan,
) -> Optional[EvalResult]:
    """Evaluates `&` on two comptime type/trait/closure-`fn_type` values, enforcing
    MOCO-4627 (at most 1 closure trait in a trait composition) and rejecting
    non-trait concrete structs or `thin` function types."""
    var l_ty_opt: Optional[TypeId] = None
    var r_ty_opt: Optional[TypeId] = None
    if case .type_val(lt0) = l_val:
        l_ty_opt = lt0
    elif case .singleton_val(lt0) = l_val:
        l_ty_opt = lt0
    if case .type_val(rt0) = r_val:
        r_ty_opt = rt0
    elif case .singleton_val(rt0) = r_val:
        r_ty_opt = rt0
    if not l_ty_opt or not r_ty_opt:
        return None
    var lt_c = dm.arenas.types.resolve_canonical(l_ty_opt.value())
    var rt_c = dm.arenas.types.resolve_canonical(r_ty_opt.value())
    if lt_c.is_valid() and Int(lt_c.raw) < Int(dm.arenas.types.count()):
        if case .meta_type(li) = dm.arenas.types.get(lt_c).kind:
            lt_c = dm.arenas.types.resolve_canonical(li)
    if rt_c.is_valid() and Int(rt_c.raw) < Int(dm.arenas.types.count()):
        if case .meta_type(ri) = dm.arenas.types.get(rt_c).kind:
            rt_c = dm.arenas.types.resolve_canonical(ri)
    var sides: List[TypeId] = [lt_c, rt_c]
    var amp_members = List[TraitRefId]()
    var has_invalid_non_trait = False
    var has_symbolic_side = False
    for si in range(2):
        var st = sides[si]
        if not st.is_valid() or Int(st.raw) >= Int(dm.arenas.types.count()):
            return None
        match dm.arenas.types.get(st).kind:
            case .trait_type(tref):
                amp_members.append(tref)
            case .trait_intersection(tspan):
                var tv = dm.arenas.types.trait_ref_slice_view(tspan)
                for ti in range(len(tv)):
                    amp_members.append(tv[ti])
            case .fn_type(_, _, _, f_midx):
                var is_thin_fn = False
                if dm.arenas.types.has_fn_metadata(f_midx):
                    is_thin_fn = dm.arenas.types.fn_metadata(f_midx).is_thin
                if is_thin_fn:
                    has_invalid_non_trait = True
                    continue
                var p_list: List[ParamExprId] = [
                    dm.arenas.param_exprs.make_type(st)
                ]
                var pspan = dm.arenas.types.intern_param_slice(ImmSpan(p_list))
                var empty_tr = List[TraitRefId]()
                var ctref = dm.arenas.traits.intern_trait_ref(
                    DeclId.INVALID,
                    pspan,
                    ImmSpan(empty_tr),
                    ImmSpan(empty_tr),
                    is_closure_trait=True,
                )
                amp_members.append(ctref)
            case .struct_type(_, _):
                if _type_id_is_concrete_cached(st, dm, cf_ctx):
                    has_invalid_non_trait = True
                else:
                    has_symbolic_side = True
            case (
                .param_decl_type(_)
                | .param_index_type(_, _)
                | .type_projection(_, _, _)
                | .mlir_deferred_type(_)
                | .type_type()
                | .error_type(_)
            ):
                has_symbolic_side = True
            case _:
                return None
    if has_invalid_non_trait:
        var did_nt = ctx._emit_diag(
            diag,
            "invalid-trait-composition",
            eff_site,
            "cannot compose non-trait type with '&'",
        )
        return EvalResult.failed(did_nt)
    if has_symbolic_side or len(amp_members) == 0:
        return None
    var seen_closures = Set[TraitRefId]()
    var dedup_m = List[TraitRefId]()
    for mi in range(len(amp_members)):
        var trm = amp_members[mi]
        if not (trm in dedup_m):
            dedup_m.append(trm)
            if trm.is_valid() and Int(trm.raw) < Int(dm.arenas.traits.count()):
                if dm.arenas.traits.get(trm).is_closure_trait:
                    seen_closures.add(trm)
                var ancs_m = dm.arenas.traits.snapshot_canonical_ancestors(trm)
                for ai in range(len(ancs_m)):
                    if (
                        ancs_m[ai].is_valid()
                        and Int(ancs_m[ai].raw) < Int(dm.arenas.traits.count())
                        and dm.arenas.traits.get(ancs_m[ai]).is_closure_trait
                    ):
                        seen_closures.add(ancs_m[ai])
    if len(seen_closures) > 1:
        var did = ctx._emit_diag(
            diag,
            "closure-trait-composition",
            eff_site,
            "trait composition cannot contain more than one closure trait",
        )
        return EvalResult.failed(did)
    if len(dedup_m) == 1:
        return EvalResult.ok(
            PValue.type_val(
                dm.arenas.types.intern(TypeKind.trait_type(dedup_m[0]))
            )
        )
    return EvalResult.ok(
        PValue.type_val(
            dm.arenas.types.make_trait_intersection(ImmSpan(dedup_m))
        )
    )


def _lookup_std_decl_by_name(
    name: String,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> Optional[DeclId]:
    var sym = dm.arenas.interner.intern(name)
    var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
    if len(hits) == 0:
        try:
            hits = dm.lookup_in_scope_with_wildcards(diag, scope, sym, span)
        except:
            hits = List[DeclId]()
    if len(hits) == 0:
        hits = dm.lookup_prelude_symbol(diag, sym)
    if len(hits) > 0:
        var d = _unwrap_import_decl(dm, diag, hits[0], span)
        if dm.arenas.decls.is_valid_id(d) and dm.is_std_package_decl(d):
            return d
    var qkind = StdSymbols.classify_name(name)[0]
    if qkind == StdSymbolKind.dict or qkind == StdSymbolKind.set:
        try:
            if case .some(cd) = dm.lookup_user_symbol_path(
                diag, "std", ["collections", name]
            ):
                var d = _unwrap_import_decl(dm, diag, cd, span)
                if dm.arenas.decls.is_valid_id(d) and dm.is_std_package_decl(d):
                    return d
        except:
            pass
    return None


trait ComptimeEvalDispatch:
    """Zero-cost static dispatch trait breaking Phase 4 comptime evaluation cycles.
    """

    @staticmethod
    def eval_comptime_ast_expr(
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        require_comptime: Bool = False,
        is_unevaluated: Bool = False,
    ) -> EvalResult:
        ...

    @staticmethod
    def eval_comptime_block(
        file_id: FileId,
        ast_idx: UInt32,
        stmts: List[StmtId],
        scope: ScopeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        in_fn_body: Bool = True,
        interpret_runtime: Bool = False,
        loop_iter_idx: Optional[UInt64] = None,
    ) -> ComptimeCFResult:
        ...

    @staticmethod
    def eval_alias_decl_value(
        in_decl_id: DeclId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        span: FileSpan,
        bind_result: Bool = True,
    ) -> EvalResult:
        ...

    @staticmethod
    def eval_comptime_fn_call(
        in_fn_decl: DeclId,
        sub_arg_vals: List[Tuple[UInt32, PValue]],
        call_arg_vals: List[PValue],
        is_unevaluated: Bool,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        span: FileSpan,
    ) -> EvalResult:
        ...

    @staticmethod
    def check_type_of_container_mat(
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        mut ctx: EvalContext,
        mut cf_ctx: ComptimeCFContext,
        span: FileSpan,
        depth: Int = 0,
    ) -> Optional[DiagId]:
        ...


def resolve_module_exported_scope_dm(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    base_mod_id: ModuleId,
    mod_d: DeclId,
    span: FileSpan,
) raises -> ScopeId:
    """Returns the module's own exported attributes scope (`init_scope`), NEVER
    falling back to a `package_decl`'s `pkg_scope` (which holds sibling
    submodules loaded anywhere in the compilation unit)."""
    var eff_mod = base_mod_id
    if not eff_mod.is_valid() and dm.arenas.decls.is_valid_id(mod_d):
        if case .some(im) = dm.import_resolved_module.find(mod_d):
            eff_mod = im
        elif case .some(dm_m) = dm.pg.decl_to_module.find(mod_d):
            eff_mod = dm_m
        elif dm.arenas.decls.has_signature(mod_d):
            var st = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(mod_d).type_id
            )
            if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
                if case .module_type(mt_m) = dm.arenas.types.get(st).kind:
                    eff_mod = mt_m
    if eff_mod.is_valid() and dm.pg.has_module(eff_mod):
        var h = dm.pg.get_handle(eff_mod)
        if h.alias_of.is_valid() and dm.pg.has_module(h.alias_of):
            eff_mod = h.alias_of
        return dm.resolve_init_module(diag, eff_mod, span)
    if dm.arenas.decls.is_valid_id(mod_d):
        var me = dm.arenas.decls.get_entry(mod_d).copy()
        if me.kind == DeclKind.package_decl:
            return ScopeId.INVALID
        if not dm.arenas.decls.has_signature(mod_d):
            _ = dm.resolve_decl_signature(diag, mod_d, span)
        if not dm.arenas.decls.has_body(mod_d) and not dm.active_decls.contains(
            mod_d
        ):
            _ = dm.materialize_decl_body(diag, mod_d, span)
        if dm.arenas.decls.has_signature(mod_d):
            return dm.arenas.decls.get_signature(mod_d).members_scope
    return ScopeId.INVALID


def lookup_imported_submodule_in_scope_dm(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    caller_scope: ScopeId,
    mod_id: ModuleId,
    msym: UInt32,
    span: FileSpan,
) raises -> Optional[Tuple[ModuleId, DeclId]]:
    """Resolves an explicitly imported or `__init__`-re-exported submodule
    `mod_id.msym` visible in `caller_scope`, returning `(eff_sub_mod, init_or_root_decl)`.
    Prefers `__init__` (`init_decl_of_package` / `owner_decl_of(init_scope)`)
    over `package_decl` so `.mojoc` nested packages expose `__init__` exports.
    """
    if not mod_id.is_valid() or not dm.pg.has_module(mod_id):
        return None
    var eff_parent = mod_id
    var ph = dm.pg.get_handle(mod_id)
    if ph.alias_of.is_valid() and dm.pg.has_module(ph.alias_of):
        eff_parent = ph.alias_of
        ph = dm.pg.get_handle(eff_parent)

    var sub_mod = ModuleId.INVALID
    var cur_sc = caller_scope
    var steps = 0
    var max_steps = Int(dm.arenas.scopes.count()) + 1
    while cur_sc.is_valid() and steps < max_steps:
        if case .some(found_m) = dm.imported_submodules.find(
            ImportedSubmodKey(cur_sc, mod_id, msym)
        ):
            sub_mod = found_m
            break
        if eff_parent != mod_id:
            if case .some(found_m2) = dm.imported_submodules.find(
                ImportedSubmodKey(cur_sc, eff_parent, msym)
            ):
                sub_mod = found_m2
                break
        cur_sc = dm.arenas.scopes.parent_of(cur_sc)
        steps += 1

    # Also resolve explicit module re-export `import_decl`s bound locally in `mod_id`'s `init_scope`
    if not sub_mod.is_valid() and ph.init_scope.is_valid():
        var re_hits = dm.lookup_local_with_wildcards(
            diag, ph.init_scope, msym, span
        )
        for ri in range(len(re_hits)):
            var rd = re_hits[ri]
            if (
                dm.arenas.decls.is_valid_id(rd)
                and dm.arenas.decls.get_entry(rd).kind == DeclKind.import_decl
            ):
                if not dm.arenas.decls.has_signature(rd):
                    try:
                        _ = dm.resolve_decl_signature(diag, rd, span)
                    except:
                        pass
                if case .some(re_mod) = dm.import_resolved_module.find(rd):
                    if (
                        re_mod.is_valid()
                        and rd not in dm.import_resolved_target
                    ):
                        sub_mod = re_mod
                        break

    if not sub_mod.is_valid() or not dm.pg.has_module(sub_mod):
        return None
    var eff_sub = sub_mod
    var sh = dm.pg.get_handle(eff_sub)
    if sh.alias_of.is_valid() and dm.pg.has_module(sh.alias_of):
        eff_sub = sh.alias_of
        sh = dm.pg.get_handle(eff_sub)
    if (
        sh.spec.kind == ModuleSpecKind.precompiled
        and not sh.root_decl.is_valid()
    ):
        var canon_p = String(
            dm.arenas.interner.resolve_ref(sh.spec.canonical_path_sym)
        )
        if case .some(loaded_m) = dm.pg.canonical_to_module.find(canon_p):
            if dm.pg.has_module(loaded_m):
                eff_sub = loaded_m
                sh = dm.pg.get_handle(eff_sub)
    var sub_init_sc = ScopeId.INVALID
    if sh.spec.kind != ModuleSpecKind.source_dir:
        try:
            sub_init_sc = dm.resolve_init_module(diag, eff_sub, span)
            sh = dm.pg.get_handle(eff_sub)
        except:
            pass
    var child_decl = DeclId.INVALID
    if case .some(init_d) = dm.pg.init_decl_of_package.find(eff_sub):
        if dm.arenas.decls.is_valid_id(init_d):
            child_decl = init_d
    if not dm.arenas.decls.is_valid_id(child_decl) and sub_init_sc.is_valid():
        var owner_d = dm.arenas.scopes.owner_decl_of(sub_init_sc)
        if dm.arenas.decls.is_valid_id(owner_d):
            child_decl = owner_d
    if not dm.arenas.decls.is_valid_id(child_decl):
        child_decl = sh.root_decl
    if not dm.arenas.decls.is_valid_id(child_decl):
        return None
    return Optional[Tuple[ModuleId, DeclId]]((eff_sub, child_decl))


def lookup_module_member_in_comptime(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    caller_scope: ScopeId,
    mod_d: DeclId,
    msym: UInt32,
    span: FileSpan,
) raises -> List[DeclId]:
    """Looks up `mod_d.msym` locally in `mod_d`'s exported `init_scope` (expanding
    only `init_scope`'s wildcards, NEVER walking up to `pkg_scope`/`top_level_scope`),
    then falls back to explicitly imported submodules visible in `caller_scope`.
    """
    var mscope = resolve_module_exported_scope_dm(
        dm, diag, ModuleId.INVALID, mod_d, span
    )
    if mscope.is_valid():
        var mhits = dm.lookup_local_with_wildcards(diag, mscope, msym, span)
        if len(mhits) > 0:
            return mhits^
    var base_mod = ModuleId.INVALID
    if dm.arenas.decls.is_valid_id(mod_d):
        if case .some(im) = dm.import_resolved_module.find(mod_d):
            base_mod = im
        elif case .some(dm_m) = dm.pg.decl_to_module.find(mod_d):
            base_mod = dm_m
        elif dm.arenas.decls.has_signature(mod_d):
            var st = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(mod_d).type_id
            )
            if st.is_valid() and Int(st.raw) < Int(dm.arenas.types.count()):
                if case .module_type(mt_m) = dm.arenas.types.get(st).kind:
                    base_mod = mt_m
    if base_mod.is_valid():
        if case .some(sub_pair) = lookup_imported_submodule_in_scope_dm(
            dm, diag, caller_scope, base_mod, msym, span
        ):
            var out = List[DeclId](capacity=1)
            out.append(sub_pair[1])
            return out^
    return List[DeclId]()
