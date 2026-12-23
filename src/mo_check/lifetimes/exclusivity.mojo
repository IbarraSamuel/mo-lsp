"""Phase 5 Layer 3: Call-site `ExclusivityChecker` (`07-origins-and-interior-origins.md` §3).

Enforces call-site aliasing exclusivity across:
- `LoweredArgConvention` (`ImmReg` skips top-level while ALWAYS checking embedded
  origins on `TrivialRegisterPassable` views like `Pointer`/`Span`/`MatrixView`;
  `ImmMem`/`MutMem`/`MutRef`/`RefParam`/`ByRefResult`/`DeinitMem`/`OwnedMem`
  check top-level + embedded origins);
- 5-layer upward tree walk over `origin_union`, `origin_field`, `interior_origin`,
  and `origin_subtree`;
- `MOCO-3241` closure capture precision (`check_capture_origins` before explicit
  call arguments; `has_any_origin_access` ONLY on genuine `any_origin`);
- `MOCO-5418` variadic pack elements & `*p` unpacked `ref_pack` projections;
- `@__unsafe_nested_origins_read_only` (`FnMetadata.nested_origin_access`
  from both `.mojo` and `.mojoc`);
- Refined `__accesses(...)` contracts via `compute_effective_accesses`;
- Optional `--strict-generic-exclusivity` opaque generic group & `witness_origin`
  overlap checking (`exclusivity-trait-abstraction.md`);
- Self-method & operator exclusivity (`self` checked as `arg_idx = 0`).
"""

from std.collections import (
    Dict,
    ImmSpan,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.sync import CancelToken
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileSpan,
    OriginId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
)
from mo_check.ir.param_expr import ParamExprStore
from mo_check.ir.traits_ir import TraitRefArena
from mo_check.ir.types import (
    AccessPerm,
    FnMetadata,
    LoweredArgConvention,
    TypeArena,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import (
    Phase3Summary,
    ResolvedCallInfo,
    p3_expr_key,
)
from mo_check.sema.phase5_seal import Phase5SealedData
from mo_check.syntax.ast import AstBinaryOp
from .access_contract import (
    EffectiveAccess,
    IncomingAccessGroupId,
    build_call_arg_places,
    compute_effective_accesses,
)
from .cfg import (
    CfgOpKind,
    SemanticCFG,
)
from .origin_utils import (
    canonical_origin_key,
    collect_embedded_origin_set,
    element_origins_may_overlap,
    install_fn_where_assumptions_phase5,
    is_statically_immut_view_type,
    origin_has_element,
    witness_origins_may_overlap,
)
from .place_resolver import (
    extract_callee_meta,
    resolve_call_capture_origins,
    resolve_place,
)
from .scratch import Phase5Scratch


# ============================================================================
# Core Exclusivity Data Structures (`07` §3.2)
# ============================================================================


@fieldwise_init
struct OriginAccessInfo(Copyable, Equatable, Movable):
    """Per-canonical-origin call-site access record (`UncheckedCallEmission.cpp:1480`).
    """

    var arg_idx: Optional[UInt32]  # None for closure capture set
    var is_immut: Bool
    var is_leaf: Bool  # True for leaf access or OriginSubtree; False for ancestor
    var raw_is_immut: Bool  # Un-downgraded access mutability for accurate diagnostics


@fieldwise_init
struct CallArgElement(Copyable, Movable):
    """Non-recursive single-argument or unpacked variadic-element origin spec.
    """

    var arg_idx: UInt32
    var convention: LoweredArgConvention
    var is_ref_pack: Bool
    var param_ref_is_known_immut: Bool
    var top_level_origin: Optional[OriginId]
    var embedded_origins: List[OriginId]


@fieldwise_init
struct CallArgSpec(Copyable, Movable):
    """Call-site argument origin specification (reusing canonical `LoweredArgConvention`).
    """

    var arg_idx: UInt32
    var arg_name: String
    var convention: LoweredArgConvention
    var is_variadic_pack: Bool
    var is_pos_vararg: Bool
    var is_ref_pack: Bool
    var param_ref_is_known_immut: Bool
    var top_level_origin: Optional[OriginId]
    var embedded_origins: List[OriginId]
    var variadic_elements: List[CallArgElement]


@fieldwise_init
struct ExclusivityViolation(Copyable, Movable):
    """Detected aliasing conflict between two call-site origin accesses."""

    var prev_arg_idx: Optional[UInt32]
    var prev_is_immut: Bool
    var cur_arg_idx: Optional[UInt32]
    var cur_is_immut: Bool
    var conflicting_origin: OriginId


struct ExclusivityChecker(Movable):
    """Call-site exclusivity checker (`UncheckedCallEmission.cpp:1478-1900`)."""

    var accesses: Dict[OriginId, OriginAccessInfo]
    var element_accesses: List[Tuple[OriginId, OriginAccessInfo]]
    var witness_accesses: List[Tuple[OriginId, OriginAccessInfo]]
    var local_var_decls: Set[DeclId]
    var has_any_origin_access: Bool
    var nested_origins_read_only: Bool
    var nested_origin_access: UInt8
    var violations: List[ExclusivityViolation]

    def __init__(
        out self,
        nested_origins_read_only: Bool = False,
        nested_origin_access: UInt8 = 0,
    ):
        self.accesses = Dict[OriginId, OriginAccessInfo]()
        self.element_accesses = List[Tuple[OriginId, OriginAccessInfo]]()
        self.witness_accesses = List[Tuple[OriginId, OriginAccessInfo]]()
        self.local_var_decls = Set[DeclId]()
        self.has_any_origin_access = False
        var noa = nested_origin_access
        if noa == FnMetadata.NESTED_UNRESTRICTED and nested_origins_read_only:
            noa = FnMetadata.NESTED_READ_ONLY
        self.nested_origin_access = noa
        self.nested_origins_read_only = (
            nested_origins_read_only or noa != FnMetadata.NESTED_UNRESTRICTED
        )
        self.violations = List[ExclusivityViolation]()

    def check_effective_access_ctx(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        ea: EffectiveAccess,
    ):
        if ea.perm == AccessPerm.none:
            return
        if not ea.origin.is_valid() or Int(ea.origin.raw) >= Int(arena.count()):
            return
        var cast_m = (
            OriginMutability.imm() if ea.perm
            == AccessPerm.imm else OriginMutability.mut()
        )
        var checked_oid = arena.intern_mut_cast(ea.origin, cast_m)
        self._check_origin_access_impl(
            arena,
            expr_store,
            type_arena,
            trait_arena,
            eval_ctx,
            True,
            ea.arg_idx,
            checked_oid,
            None,
            0,
        )

    def check_origin_access(
        mut self,
        mut arena: OriginArena,
        arg_idx: Optional[UInt32],
        raw_origin: OriginId,
    ):
        var empty_exprs = ParamExprStore()
        var empty_types = TypeArena()
        var empty_traits = TraitRefArena()
        var empty_ctx = EvalContext()
        self._check_origin_access_impl(
            arena,
            empty_exprs,
            empty_types,
            empty_traits,
            empty_ctx,
            False,
            arg_idx,
            raw_origin,
            None,
            0,
        )

    def check_origin_access_ctx(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        arg_idx: Optional[UInt32],
        raw_origin: OriginId,
    ):
        self._check_origin_access_impl(
            arena,
            expr_store,
            type_arena,
            trait_arena,
            eval_ctx,
            True,
            arg_idx,
            raw_origin,
            None,
            0,
        )

    def _check_origin_access_impl(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        has_expr_ctx: Bool,
        arg_idx: Optional[UInt32],
        raw_origin: OriginId,
        forced_immut: Optional[Bool],
        depth: Int,
    ):
        if (
            depth > 24
            or not raw_origin.is_valid()
            or Int(raw_origin.raw) >= Int(arena.count())
        ):
            return

        # 1. Union distributes over all members (strip outer `origin_mut_cast` first).
        var stripped_outer = arena.strip_mut_cast(raw_origin)
        if not stripped_outer.is_valid() or Int(stripped_outer.raw) >= Int(
            arena.count()
        ):
            return
        var outer_forced = forced_immut
        if not outer_forced and stripped_outer != raw_origin:
            var raw_m = arena.mutability_of(raw_origin)
            if raw_m == OriginMutability.imm():
                outer_forced = True
            elif raw_m == OriginMutability.mut():
                outer_forced = False
        if case .origin_union(span, _) = arena.get(stripped_outer):
            var members = arena.snapshot_union_ids(span)
            for i in range(len(members)):
                self._check_origin_access_impl(
                    arena,
                    expr_store,
                    type_arena,
                    trait_arena,
                    eval_ctx,
                    has_expr_ctx,
                    arg_idx,
                    members[i],
                    outer_forced,
                    depth + 1,
                )
            return

        # 2. MOCO-3241 remediation: closure captures (`arg_idx = None`) proceed through
        # exact per-capture `OriginSetElem` tracking and escalate to `has_any_origin_access`
        # ONLY when a capture genuinely carries `.any_origin(_)`.
        var is_immut = False
        if outer_forced:
            is_immut = outer_forced.value()
        elif arena.mutability_of(raw_origin) == OriginMutability.imm():
            is_immut = True
        var raw_is_immut = is_immut

        var origin = stripped_outer
        if case .any_origin(_) = arena.get(origin):
            self.has_any_origin_access = True
            return
        if case .untracked_origin(_) = arena.get(origin):
            # UntrackedOrigin is `OriginUnion<{}>` -> 0 union operands, O(1) skip.
            return

        # 3. Walk upward from leaf toward root LeafOrigin (`UncheckedCallEmission.cpp:1623-1687`).
        var is_leaf = True
        var steps = 0
        while steps < 64:
            steps += 1
            if not origin.is_valid() or Int(origin.raw) >= Int(arena.count()):
                break
            var key = canonical_origin_key(arena, origin)
            if not key.is_valid():
                break
            if case .some(prev) = self.accesses.find(key):
                var same_arg = prev.arg_idx == arg_idx
                if (
                    not same_arg
                    and (not is_immut or not prev.is_immut)
                    and (is_leaf or prev.is_leaf)
                ):
                    self.violations.append(
                        ExclusivityViolation(
                            prev.arg_idx,
                            prev.raw_is_immut,
                            arg_idx,
                            raw_is_immut,
                            origin,
                        )
                    )
                    return
                # Upgrade non-conflicting read/read, sibling-field, or same-capture-unit record.
                self.accesses[key] = OriginAccessInfo(
                    prev.arg_idx,
                    prev.is_immut and is_immut,
                    prev.is_leaf or is_leaf,
                    prev.raw_is_immut and raw_is_immut,
                )
            else:
                self.accesses[key] = OriginAccessInfo(
                    arg_idx, is_immut, is_leaf, raw_is_immut
                )

            is_leaf = False
            match arena.get(origin):
                case .origin_field(base, _, _, _):
                    origin = arena.strip_mut_cast(base)
                case .origin_element(base, _, _):
                    origin = arena.strip_mut_cast(base)
                case .interior_origin(base, _, _):
                    origin = arena.strip_mut_cast(base)
                case .origin_subtree(base, _):
                    # Subtree access could alias any descendant -> reset `is_leaf = True`!
                    origin = arena.strip_mut_cast(base)
                    is_leaf = True
                case _:
                    break

        # 4. Symbolic & concrete element-index overlap check (`OriginElementAttr` + `WhereAssumptionSet`).
        if has_expr_ctx and origin_has_element(arena, stripped_outer):
            for ei in range(len(self.element_accesses)):
                var prev_orig = self.element_accesses[ei][0]
                var prev_info = self.element_accesses[ei][1].copy()
                if prev_info.arg_idx == arg_idx:
                    continue
                if is_immut and prev_info.is_immut:
                    continue
                if element_origins_may_overlap(
                    arena,
                    expr_store,
                    type_arena,
                    trait_arena,
                    eval_ctx,
                    prev_orig,
                    stripped_outer,
                ):
                    self.violations.append(
                        ExclusivityViolation(
                            prev_info.arg_idx,
                            prev_info.raw_is_immut,
                            arg_idx,
                            raw_is_immut,
                            stripped_outer,
                        )
                    )
                    return
            self.element_accesses.append(
                (
                    stripped_outer,
                    OriginAccessInfo(arg_idx, is_immut, True, raw_is_immut),
                )
            )

        # 5. Layer 5 `OriginNode.witness_origin` overlap check (`exclusivity-trait-abstraction.md`).
        var cur_is_witness = False
        var walk_w = stripped_outer
        for _ in range(32):
            if not walk_w.is_valid() or Int(walk_w.raw) >= Int(arena.count()):
                break
            match arena.get(walk_w):
                case .witness_origin(_, _, _, _):
                    cur_is_witness = True
                    break
                case .origin_mut_cast(_, inner_w):
                    walk_w = inner_w
                case .origin_field(bw, _, _, _):
                    walk_w = bw
                case .origin_element(bw, _, _):
                    walk_w = bw
                case .interior_origin(bw, _, _):
                    walk_w = bw
                case .origin_subtree(bw, _):
                    walk_w = bw
                case _:
                    break

        if cur_is_witness:
            for kv in self.accesses.items():
                var prev_k = kv.key
                var prev_info = kv.value.copy()
                if prev_info.arg_idx == arg_idx:
                    continue
                if is_immut and prev_info.is_immut:
                    continue
                if not prev_info.is_leaf:
                    continue
                if witness_origins_may_overlap(
                    arena, prev_k, stripped_outer, self.local_var_decls
                ):
                    self.violations.append(
                        ExclusivityViolation(
                            prev_info.arg_idx,
                            prev_info.raw_is_immut,
                            arg_idx,
                            raw_is_immut,
                            stripped_outer,
                        )
                    )
                    return
            self.witness_accesses.append(
                (
                    stripped_outer,
                    OriginAccessInfo(arg_idx, is_immut, True, raw_is_immut),
                )
            )
        elif len(self.witness_accesses) > 0:
            for wi in range(len(self.witness_accesses)):
                var w_orig = self.witness_accesses[wi][0]
                var w_info = self.witness_accesses[wi][1].copy()
                if w_info.arg_idx == arg_idx:
                    continue
                if is_immut and w_info.is_immut:
                    continue
                if witness_origins_may_overlap(
                    arena, w_orig, stripped_outer, self.local_var_decls
                ):
                    self.violations.append(
                        ExclusivityViolation(
                            w_info.arg_idx,
                            w_info.raw_is_immut,
                            arg_idx,
                            raw_is_immut,
                            stripped_outer,
                        )
                    )
                    return

    def check_capture_origins(
        mut self, mut arena: OriginArena, capture_origins: SliceSpan
    ):
        """Check closure capture `OriginSet` as a single unit (`UncheckedCallEmission.cpp:1491-1495`).

        Invariant: invoke `check_capture_origins` BEFORE `check_argument` calls so
        capture entries merge without self-conflicting while subsequent explicit
        arguments conflict against the merged capture accesses.
        """
        var empty_exprs = ParamExprStore()
        var empty_types = TypeArena()
        var empty_traits = TraitRefArena()
        var empty_ctx = EvalContext()
        self._check_capture_origins_impl(
            arena,
            empty_exprs,
            empty_types,
            empty_traits,
            empty_ctx,
            False,
            capture_origins,
        )

    def check_capture_origins_ctx(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        capture_origins: SliceSpan,
    ):
        self._check_capture_origins_impl(
            arena,
            expr_store,
            type_arena,
            trait_arena,
            eval_ctx,
            True,
            capture_origins,
        )

    def _check_capture_origins_impl(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        has_expr_ctx: Bool,
        capture_origins: SliceSpan,
    ):
        if (
            capture_origins.is_empty()
            or self.nested_origin_access == FnMetadata.NESTED_READ_NONE
        ):
            return
        var copied = arena.snapshot_origin_set(capture_origins)
        for i in range(len(copied)):
            var orig = copied[i].origin
            if not orig.is_valid() or Int(orig.raw) >= Int(arena.count()):
                continue
            orig = arena.intern_mut_cast(orig, copied[i].mutability)
            if self.nested_origins_read_only:
                orig = arena.intern_mut_cast(orig, OriginMutability.imm())
            self._check_origin_access_impl(
                arena,
                expr_store,
                type_arena,
                trait_arena,
                eval_ctx,
                has_expr_ctx,
                Optional[UInt32](None),
                orig,
                None,
                0,
            )

    def _check_arg_element(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        has_expr_ctx: Bool,
        elem: CallArgElement,
    ):
        var has_top_check = elem.convention.has_address() or elem.is_ref_pack
        if has_top_check:
            if case .some(top) = elem.top_level_origin:
                if top.is_valid() and Int(top.raw) < Int(arena.count()):
                    var is_mut_conv = (
                        elem.convention == LoweredArgConvention.mut_mem
                        or elem.convention == LoweredArgConvention.pack_mut
                        or elem.convention == LoweredArgConvention.mut_ref
                        or elem.convention == LoweredArgConvention.deinit_mem
                        or elem.convention == LoweredArgConvention.by_ref_result
                        or elem.convention == LoweredArgConvention.by_ref_error
                        or elem.convention == LoweredArgConvention.owned_mem
                        or elem.convention
                        == LoweredArgConvention.pack_owned_mem
                    )
                    var force_immut = False
                    if (
                        elem.convention == LoweredArgConvention.imm_mem
                        or elem.convention == LoweredArgConvention.pack_imm_mem
                        or elem.convention == LoweredArgConvention.ref_param
                    ):
                        force_immut = True
                    if (
                        elem.convention.has_address()
                        and elem.convention != LoweredArgConvention.mut_mem
                        and elem.convention != LoweredArgConvention.pack_mut
                        and elem.convention != LoweredArgConvention.mut_ref
                        and elem.param_ref_is_known_immut
                    ):
                        force_immut = True
                    if (
                        elem.is_ref_pack
                        and elem.convention != LoweredArgConvention.mut_mem
                        and elem.convention != LoweredArgConvention.pack_mut
                    ):
                        force_immut = True
                    var checked_top = top
                    if force_immut:
                        checked_top = arena.intern_mut_cast(
                            top, OriginMutability.imm()
                        )
                    elif is_mut_conv:
                        checked_top = arena.intern_mut_cast(
                            top, OriginMutability.mut()
                        )
                    self._check_origin_access_impl(
                        arena,
                        expr_store,
                        type_arena,
                        trait_arena,
                        eval_ctx,
                        has_expr_ctx,
                        Optional[UInt32](elem.arg_idx),
                        checked_top,
                        None,
                        0,
                    )

        if self.nested_origin_access == FnMetadata.NESTED_READ_NONE:
            return
        for i in range(len(elem.embedded_origins)):
            var orig = elem.embedded_origins[i]
            if not orig.is_valid() or Int(orig.raw) >= Int(arena.count()):
                continue

            var force_immut = False
            if (
                elem.is_ref_pack
                and elem.convention != LoweredArgConvention.mut_mem
                and elem.convention != LoweredArgConvention.pack_mut
            ):
                force_immut = True
            if self.nested_origins_read_only:
                force_immut = True
            if force_immut:
                orig = arena.intern_mut_cast(orig, OriginMutability.imm())
            self._check_origin_access_impl(
                arena,
                expr_store,
                type_arena,
                trait_arena,
                eval_ctx,
                has_expr_ctx,
                Optional[UInt32](elem.arg_idx),
                orig,
                None,
                0,
            )

    def check_argument(mut self, mut arena: OriginArena, arg: CallArgSpec):
        var empty_exprs = ParamExprStore()
        var empty_types = TypeArena()
        var empty_traits = TraitRefArena()
        var empty_ctx = EvalContext()
        self._check_argument_impl(
            arena,
            empty_exprs,
            empty_types,
            empty_traits,
            empty_ctx,
            False,
            arg,
        )

    def check_argument_ctx(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        arg: CallArgSpec,
    ):
        self._check_argument_impl(
            arena,
            expr_store,
            type_arena,
            trait_arena,
            eval_ctx,
            True,
            arg,
        )

    def _check_argument_impl(
        mut self,
        mut arena: OriginArena,
        expr_store: ParamExprStore,
        type_arena: TypeArena,
        trait_arena: TraitRefArena,
        mut eval_ctx: EvalContext,
        has_expr_ctx: Bool,
        arg: CallArgSpec,
    ):
        # Result slots receive the call output; check only the destination slot origin.
        if (
            arg.convention == LoweredArgConvention.by_ref_result
            or arg.convention == LoweredArgConvention.by_ref_error
        ):
            if case .some(top) = arg.top_level_origin:
                if top.is_valid() and Int(top.raw) < Int(arena.count()):
                    var mut_top = arena.intern_mut_cast(
                        top, OriginMutability.mut()
                    )
                    self._check_origin_access_impl(
                        arena,
                        expr_store,
                        type_arena,
                        trait_arena,
                        eval_ctx,
                        has_expr_ctx,
                        Optional[UInt32](arg.arg_idx),
                        mut_top,
                        None,
                        0,
                    )
            return

        if not arg.is_variadic_pack and not arg.is_pos_vararg:
            var elem = CallArgElement(
                arg.arg_idx,
                arg.convention,
                arg.is_ref_pack,
                arg.param_ref_is_known_immut,
                arg.top_level_origin,
                arg.embedded_origins.copy(),
            )
            self._check_arg_element(
                arena,
                expr_store,
                type_arena,
                trait_arena,
                eval_ctx,
                has_expr_ctx,
                elem,
            )
            return

        for i in range(len(arg.variadic_elements)):
            self._check_arg_element(
                arena,
                expr_store,
                type_arena,
                trait_arena,
                eval_ctx,
                has_expr_ctx,
                arg.variadic_elements[i],
            )

        # Register the locally constructed VariadicList / VariadicPack container as imm.
        if arg.convention.has_address():
            if case .some(container_orig) = arg.top_level_origin:
                if container_orig.is_valid() and Int(container_orig.raw) < Int(
                    arena.count()
                ):
                    var imm_container = arena.intern_mut_cast(
                        container_orig, OriginMutability.imm()
                    )
                    self._check_origin_access_impl(
                        arena,
                        expr_store,
                        type_arena,
                        trait_arena,
                        eval_ctx,
                        has_expr_ctx,
                        Optional[UInt32](arg.arg_idx),
                        imm_container,
                        None,
                        0,
                    )


# ============================================================================
# CFG Call-Site Exclusivity Checking Helpers
# ============================================================================


def _format_call_name_for_diag(
    ci: ResolvedCallInfo,
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
) -> String:
    if dm.arenas.decls.is_valid_id(ci.callee_decl):
        var sym = dm.arenas.decls.get_entry(ci.callee_decl).name_sym
        if sym != 0:
            return "'" + String(dm.arenas.interner.resolve_ref(sym)) + "'"
    if expr_id.is_valid() and dm.files.has_file(cfg.file_id):
        var ast_i = Int(cfg.ast_idx)
        var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
        if u.is_valid():
            match dm.files.asts[ast_i].get_expr(u).kind:
                case .call(ce, _):
                    var cu = dm.files.asts[ast_i].unwrap_parens(ce)
                    if cu.is_valid():
                        match dm.files.asts[ast_i].get_expr(cu).kind:
                            case .decl_ref(cs, _):
                                return (
                                    "'"
                                    + String(dm.arenas.interner.resolve_ref(cs))
                                    + "'"
                                )
                            case .attr_ref(_, ms, _):
                                return (
                                    "'"
                                    + String(dm.arenas.interner.resolve_ref(ms))
                                    + "'"
                                )
                            case _:
                                pass
                case _:
                    pass
    return "call"


def _format_exclusivity_side(
    arg_idx: Optional[UInt32],
    is_immut: Bool,
    arg_names: Dict[UInt32, String],
    arg_is_unpack: Dict[UInt32, Bool],
) -> String:
    var mut_word = String("immutably") if is_immut else String("mutably")
    if not arg_idx:
        return "captured " + mut_word + " by closure"
    var idx = arg_idx.value()
    var aname = arg_names.find(idx).or_else("arg#" + String(idx))
    var base = "passed " + mut_word + " to '" + aname + "' argument"
    if arg_is_unpack.find(idx).or_else(False):
        base += " by a '*' unpack"
    return base


struct _IncomingGroupMap(Movable):
    """Per-function `IncomingAccessGroupId` table for `--strict-generic-exclusivity`.
    """

    var decl_groups: Dict[DeclId, IncomingAccessGroupId]
    var sym_groups: Dict[UInt32, IncomingAccessGroupId]
    var origin_groups: Dict[OriginId, IncomingAccessGroupId]

    def __init__(out self):
        self.decl_groups = Dict[DeclId, IncomingAccessGroupId]()
        self.sym_groups = Dict[UInt32, IncomingAccessGroupId]()
        self.origin_groups = Dict[OriginId, IncomingAccessGroupId]()


def _build_incoming_group_map(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
) -> _IncomingGroupMap:
    var gmap = _IncomingGroupMap()
    var next_gid: UInt16 = 0
    for vi in range(len(cfg.values)):
        ref vm = cfg.values[vi]
        if vm.is_param and not vm.is_named_out:
            var gid = IncomingAccessGroupId(next_gid)
            next_gid += 1
            if vm.decl_id.is_valid():
                gmap.decl_groups[vm.decl_id] = gid
            if vm.name_sym != 0:
                gmap.sym_groups[vm.name_sym] = gid
            if vm.origin_id.is_valid():
                var ck = canonical_origin_key(origins, vm.origin_id)
                if ck.is_valid():
                    gmap.origin_groups[ck] = gid

    # Propagate incoming group IDs across local copies (`var b = a`, `ref r = a`)
    for _ in range(2):
        for oi in range(len(cfg.ops)):
            ref op = cfg.ops[oi]
            if (
                op.kind != CfgOpKind.var_decl
                and op.kind != CfgOpKind.rebind
                and op.kind != CfgOpKind.assign
            ):
                continue
            if not op.rhs_expr.is_valid():
                continue
            var rhs_e = op.rhs_expr
            if cfg.file_id.is_valid():
                if case .some(rci) = phase3.typed_info.call_info.find(
                    p3_expr_key(cfg.file_id, rhs_e)
                ):
                    if rci.receiver_expr.is_valid() and len(rci.args) == 0:
                        rhs_e = rci.receiver_expr
            var rp = resolve_place(cfg, rhs_e, dm, origins, phase3)
            var found_gid = Optional[IncomingAccessGroupId](None)
            if rp.decl_id.is_valid():
                found_gid = gmap.decl_groups.find(rp.decl_id)
            if not found_gid and rp.root_sym != 0:
                found_gid = gmap.sym_groups.find(rp.root_sym)
            if not found_gid and rp.origin.is_valid():
                var rck = canonical_origin_key(origins, rp.origin)
                if rck.is_valid():
                    found_gid = gmap.origin_groups.find(rck)
            if not found_gid:
                continue
            var gid = found_gid.value()
            if op.target_decl.is_valid():
                gmap.decl_groups[op.target_decl] = gid
            if op.origin_id.is_valid():
                var tck = canonical_origin_key(origins, op.origin_id)
                if tck.is_valid():
                    gmap.origin_groups[tck] = gid
            if op.target_expr.is_valid():
                var tp = resolve_place(cfg, op.target_expr, dm, origins, phase3)
                if tp.decl_id.is_valid():
                    gmap.decl_groups[tp.decl_id] = gid
                if tp.root_sym != 0:
                    gmap.sym_groups[tp.root_sym] = gid
                if tp.origin.is_valid():
                    var tpck = canonical_origin_key(origins, tp.origin)
                    if tpck.is_valid():
                        gmap.origin_groups[tpck] = gid
    return gmap^


def _check_single_call_site_exclusivity(
    cfg: SemanticCFG,
    op_expr: ExprId,
    op_span: FileSpan,
    ci: ResolvedCallInfo,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    mut eval_ctx: EvalContext,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
    local_var_decls: Set[DeclId],
    strict_generic_exclusivity: Bool,
    group_map: _IncomingGroupMap,
) -> Int:
    """Checks call-site exclusivity for one resolved call op; returns diagnostics emitted.
    """
    if not cfg.file_id.is_valid():
        return 0
    if (
        op_expr.is_valid()
        and p3_expr_key(cfg.file_id, op_expr) in phase3.poisoned_exprs
    ):
        return 0
    if dm.arenas.decls.is_valid_id(ci.callee_decl):
        var ce = dm.arenas.decls.get_entry(ci.callee_decl).copy()
        if (
            ce.is_erroneous
            or ci.callee_decl in phase3.typed_info.poisoned_decls
        ):
            return 0
    if ci.result_type.is_valid() and dm.arenas.types.is_error_type(
        ci.result_type
    ):
        return 0

    # Rule E3: skip call if receiver or any explicit argument is poisoned
    if ci.receiver_expr.is_valid():
        var rkey = p3_expr_key(cfg.file_id, ci.receiver_expr)
        if rkey in phase3.poisoned_exprs:
            return 0
        if case .some(rcv_chk) = phase3.typed_info.expr_cvalues.find(rkey):
            if rcv_chk.type_id.is_valid() and dm.arenas.types.is_error_type(
                rcv_chk.type_id
            ):
                return 0
    for ai in range(len(ci.args)):
        var ae = ci.args[ai].expr
        if ae.is_valid():
            var akey = p3_expr_key(cfg.file_id, ae)
            if akey in phase3.poisoned_exprs:
                return 0
            if case .some(acv_chk) = phase3.typed_info.expr_cvalues.find(akey):
                if acv_chk.type_id.is_valid() and dm.arenas.types.is_error_type(
                    acv_chk.type_id
                ):
                    return 0

    var callee_meta = extract_callee_meta(ci, dm)
    var cap_origins = resolve_call_capture_origins(
        ci,
        cfg,
        op_expr,
        callee_meta.capture_origins,
        dm,
        origins,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )

    var checker = ExclusivityChecker(
        callee_meta.is_nested_ro(), callee_meta.nested_origin_access
    )
    checker.local_var_decls = local_var_decls.copy()

    # 1. Closure captures checked FIRST (`MOCO-3241`, `07` §3.3 #4)
    if not cap_origins.is_empty():
        checker.check_capture_origins_ctx(
            origins,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.traits,
            eval_ctx,
            cap_origins,
        )

    # 2. Single-source-of-truth effective call accesses (storage + embedded + `__accesses`)
    var built = build_call_arg_places(
        cfg,
        ci,
        callee_meta,
        dm,
        origins,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )
    var eff_accesses = compute_effective_accesses(
        callee_meta,
        built.places,
        built.origin_subst,
        dm,
        origins,
        include_imm_reg_loads=False,
    )
    for ei in range(len(eff_accesses)):
        checker.check_effective_access_ctx(
            origins,
            dm.arenas.param_exprs,
            dm.arenas.types,
            dm.arenas.traits,
            eval_ctx,
            eff_accesses[ei],
        )

    var call_nm = _format_call_name_for_diag(ci, cfg, op_expr, dm)
    var emitted = 0
    for vi in range(len(checker.violations)):
        ref v = checker.violations[vi]
        var side_a = _format_exclusivity_side(
            v.prev_arg_idx,
            v.prev_is_immut,
            built.arg_names,
            built.arg_is_unpack,
        )
        var side_b = _format_exclusivity_side(
            v.cur_arg_idx,
            v.cur_is_immut,
            built.arg_names,
            built.arg_is_unpack,
        )
        _ = diag.emit(
            "E-EXCLUSIVITY-ALIAS",
            op_span,
            "aliasing values " + side_a + " and " + side_b + " in " + call_nm,
        )
        emitted += 1

    # 3. `--strict-generic-exclusivity`: opaque generic embedded-origin group conflict
    #    (`exclusivity-trait-abstraction.md`: distinct incoming params have distinct
    #    `IncomingAccessGroupId`s and pass; aliasing copies of the same opaque param fail).
    if (
        emitted == 0
        and strict_generic_exclusivity
        and not callee_meta.is_nested_ro()
    ):
        var seen_group_arg = Dict[IncomingAccessGroupId, UInt32]()
        for pi in range(len(built.places)):
            ref ap = built.places[pi]
            if (
                ap.convention == LoweredArgConvention.by_ref_result
                or ap.convention == LoweredArgConvention.by_ref_error
            ):
                continue
            if not ap.actual_type.is_valid() or is_statically_immut_view_type(
                ap.actual_type, dm
            ):
                continue
            var eos = collect_embedded_origin_set(ap.actual_type, dm, origins)
            if not eos.has_opaque():
                continue
            var rp = resolve_place(cfg, ap.expr_id, dm, origins, phase3)
            var gid_opt = Optional[IncomingAccessGroupId](None)
            if rp.decl_id.is_valid():
                gid_opt = group_map.decl_groups.find(rp.decl_id)
            if not gid_opt and rp.root_sym != 0:
                gid_opt = group_map.sym_groups.find(rp.root_sym)
            if not gid_opt and rp.origin.is_valid():
                var rck = canonical_origin_key(origins, rp.origin)
                if rck.is_valid():
                    gid_opt = group_map.origin_groups.find(rck)
            if case .some(gid) = gid_opt:
                if case .some(prev_idx) = seen_group_arg.find(gid):
                    if prev_idx != ap.arg_idx:
                        var sa = built.arg_names.find(prev_idx).or_else(
                            "arg#" + String(prev_idx)
                        )
                        var sb = built.arg_names.find(ap.arg_idx).or_else(
                            "arg#" + String(ap.arg_idx)
                        )
                        _ = diag.emit(
                            "E-EXCLUSIVITY-GENERIC-ALIAS",
                            op_span,
                            "opaque generic values from the same incoming"
                            " access group passed to '"
                            + sa
                            + "' and '"
                            + sb
                            + "' in "
                            + call_nm
                            + " may alias nested mutable origins",
                        )
                        emitted += 1
                        break
                else:
                    seen_group_arg[gid] = ap.arg_idx

    return emitted


def check_cfg_exclusivity(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[DeclId, SliceSpan](),
    promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
        UInt64, SliceSpan
    ](),
    strict_generic_exclusivity: Bool = False,
) -> Int:
    """Runs call-site `ExclusivityChecker` across all reachable call ops in `cfg`.
    """
    if cfg.is_skipped or len(cfg.blocks) == 0 or not cfg.file_id.is_valid():
        return 0
    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
        var fe = dm.arenas.decls.get_entry(cfg.fn_decl).copy()
        if (
            fe.source_kind != DeclOriginSource.mojo_source
            or fe.is_erroneous
            or cfg.fn_decl in phase3.typed_info.poisoned_decls
        ):
            return 0

    var local_var_decls = Set[DeclId]()
    for vi in range(len(cfg.values)):
        ref vm = cfg.values[vi]
        if (
            not vm.is_param
            and not vm.is_capture
            and not vm.is_ref_binding
            and vm.decl_id.is_valid()
        ):
            local_var_decls.add(vm.decl_id)

    var group_map = _IncomingGroupMap()
    if strict_generic_exclusivity:
        group_map = _build_incoming_group_map(cfg, dm, scratch.origins, phase3)

    var eval_ctx = EvalContext()
    install_fn_where_assumptions_phase5(cfg.fn_decl, dm, sealed, eval_ctx)
    var total = 0
    for bi in range(len(cfg.blocks)):
        if not cfg.blocks[bi].is_reachable:
            continue
        var has_blk_assump = len(cfg.blocks[bi].active_assumptions) > 0
        var blk_guard = eval_ctx.assumptions.push_assumption_scope()
        if has_blk_assump:
            for ai_b in range(len(cfg.blocks[bi].active_assumptions)):
                eval_ctx.assumptions.push_cond_assumptions(
                    cfg.blocks[bi].active_assumptions[ai_b],
                    dm.arenas.param_exprs,
                    dm.arenas.traits,
                    False,
                )
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var op = cfg.ops[Int(bops[oi].raw)].copy()
            if (
                op.kind != CfgOpKind.call and op.kind != CfgOpKind.assign
            ) or not op.expr_id.is_valid():
                continue
            if case .some(ci) = phase3.typed_info.call_info.find(
                p3_expr_key(cfg.file_id, op.expr_id)
            ):
                # For plain `a = b`, skip unless it is a subscript `__setitem__` / augmented op call
                if op.kind == CfgOpKind.assign and dm.files.has_file(
                    cfg.file_id
                ):
                    var u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(
                        op.expr_id
                    )
                    if u.is_valid():
                        if case .binary_op(bop, lhs, _) = (
                            dm.files.asts[Int(cfg.ast_idx)].get_expr(u).kind
                        ):
                            if bop == AstBinaryOp.assign:
                                var lu = dm.files.asts[
                                    Int(cfg.ast_idx)
                                ].unwrap_parens(lhs)
                                var is_sub = False
                                if lu.is_valid():
                                    if case .subscript(_, _) = (
                                        dm.files.asts[Int(cfg.ast_idx)]
                                        .get_expr(lu)
                                        .kind
                                    ):
                                        is_sub = True
                                if not is_sub:
                                    continue
                total += _check_single_call_site_exclusivity(
                    cfg,
                    op.expr_id,
                    op.span,
                    ci,
                    dm,
                    scratch.origins,
                    diag,
                    eval_ctx,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                    local_var_decls,
                    strict_generic_exclusivity,
                    group_map,
                )
        eval_ctx.assumptions.pop_assumption_scope(blk_guard)
    return total


def check_cfgs_exclusivity(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[DeclId, SliceSpan](),
    promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
        UInt64, SliceSpan
    ](),
    strict_generic_exclusivity: Bool = False,
    cancel: CancelToken = CancelToken.none(),
) -> Int:
    """Runs call-site `ExclusivityChecker` over all lowered `SemanticCFG`s."""
    var total = 0
    for i in range(len(cfgs)):
        if cancel.is_cancelled():
            break
        total += check_cfg_exclusivity(
            cfgs[i],
            dm,
            sealed,
            scratch,
            diag,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
            strict_generic_exclusivity,
        )
    return total
