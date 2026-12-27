"""Elaboration-time instantiation checks for `where` constraints and `comptime assert`.

Always enabled in CLI mode; optionally run in background LSP mode. Checks
declaration-level and parameter-level `where` constraints through `symbolic.mojo`
and evaluates the instantiated body through `eval_apply` (which runs every
`kgen.param.assert` inside `CoreInterpreter` with the supplied parameter values).

# upstream: Mojo/lib/Interpreter/ParametricInterpreterState.cpp
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    DiagId,
    Diagnostic,
    INVALID_RAW_ID,
    IndeterminateReason,
    Severity,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    CONSTRAINT_CONFORMS,
    ConstraintSpec,
    CoreModule,
    ParamExprId,
    ParamExprStore,
    ParamOpKind,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.resolve import (
    ResolverContext,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_MODULE,
)

from .eval import (
    BaseImageIrView,
    CoreIrSource,
    CoreModuleIrView,
    InterpConfig,
    InterpResult,
)
from .ffi import ComptimeFFIPolicy
from .queries import ComptimeContext, eval_apply
from .symbolic import eval_param_expr
from .value import ComptimeValue, ComptimeValueKind, ComptimeValueStore


comptime _MAX_CONSTRAINT_LIFT_DEPTH: Int = 64


struct InstantiationResult(Copyable, Movable):
    """Outcome of elaboration-time checking for a concrete/symbolic instantiation."""

    var decl_id: DeclId
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var value: ComptimeValue
    var values: ComptimeValueStore
    var diagnostics: List[Diagnostic]
    var failed_constraints: Int
    var failed_asserts: Int
    var indeterminate_checks: Int
    var steps: UInt64
    var bytes_used: UInt64

    def __init__(
        out self,
        decl_id: DeclId,
        status: AnalysisStatus = AnalysisStatus.KNOWN,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        value: ComptimeValue = ComptimeValue.unit(),
        var values: ComptimeValueStore = ComptimeValueStore(),
        var diagnostics: List[Diagnostic] = List[Diagnostic](),
        failed_constraints: Int = 0,
        failed_asserts: Int = 0,
        indeterminate_checks: Int = 0,
        steps: UInt64 = UInt64(0),
        bytes_used: UInt64 = UInt64(0),
    ):
        self.decl_id = decl_id
        self.status = status
        self.reason = reason
        self.value = value
        self.values = values^
        self.diagnostics = diagnostics^
        self.failed_constraints = failed_constraints
        self.failed_asserts = failed_asserts
        self.indeterminate_checks = indeterminate_checks
        self.steps = steps
        self.bytes_used = bytes_used

    @always_inline
    def is_ok(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_failed(self) -> Bool:
        return self.status == AnalysisStatus.FAILED

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE

    def error_count(self) -> Int:
        var n = 0
        for i in range(len(self.diagnostics)):
            if self.diagnostics[i].severity == Severity.ERROR:
                n += 1
        return n

    def warning_count(self) -> Int:
        var n = 0
        for i in range(len(self.diagnostics)):
            if self.diagnostics[i].severity == Severity.WARNING:
                n += 1
        return n


def should_instantiate_eagerly(cfg: InterpConfig) -> Bool:
    """Return True in CLI mode; LSP mode runs instantiation optionally in background."""
    return cfg.ffi_policy != ComptimeFFIPolicy.DISABLED_LSP


# ===-----------------------------------------------------------------------===#
# Unified constraint reader over `FrozenBaseImage` and `CoreModule`
# ===-----------------------------------------------------------------------===#


trait _ConstraintTable:
    def get_constraint(self, idx: UInt32) -> Optional[ConstraintSpec]: ...


struct _BaseConstraintView(_ConstraintTable):
    var image: FrozenBaseImage

    def __init__(out self, image: FrozenBaseImage):
        self.image = image

    def get_constraint(self, idx: UInt32) -> Optional[ConstraintSpec]:
        var cs = self.image.constraints()
        var i = Int(idx)
        if i < 0 or i >= len(cs):
            return None
        var r = cs[i]
        return Optional(
            ConstraintSpec(
                kind=r.kind,
                flags=r.flags,
                reserved=r.reserved,
                lhs_type=TypeId(r.lhs_type),
                rhs_type=TypeId(r.rhs_type),
                prop_expr=ParamExprId(r.prop_expr),
                subject_decl=DeclId(r.subject_decl),
                trait_decl=DeclId(r.trait_decl),
            )
        )


def _collect_module_decl_constraints(
    mod: CoreModule, decl_id: DeclId
) -> List[ConstraintSpec]:
    """Copy only the constraints attached to `decl_id` and its params."""
    var out = List[ConstraintSpec]()
    var di = Int(decl_id.raw)
    if not decl_id.is_valid() or di < 0 or di >= len(mod.decls):
        return out^
    ref decl = mod.decls[di]
    for ci in range(Int(decl.constraint_count)):
        var idx = Int(decl.constraint_start) + ci
        if idx >= 0 and idx < len(mod.constraints):
            out.append(mod.constraints[idx])
    for pi in range(Int(decl.param_count)):
        var p_idx = Int(decl.param_start) + pi
        if p_idx >= 0 and p_idx < len(mod.params):
            ref p = mod.params[p_idx]
            for ci in range(Int(p.constraint_count)):
                var idx = Int(p.constraint_start) + ci
                if idx >= 0 and idx < len(mod.constraints):
                    out.append(mod.constraints[idx])
    return out^


def _collect_base_decl_constraints(
    img: FrozenBaseImage, target_decl: DeclId
) -> List[ConstraintSpec]:
    """Copy only the constraints attached to `target_decl` and its params."""
    var out = List[ConstraintSpec]()
    var d_opt = img.decl_record(target_decl.raw)
    if not d_opt:
        return out^
    var decl = d_opt.unsafe_value()
    var view = _BaseConstraintView(img)
    for ci in range(Int(decl.constraint_count)):
        if case .some(c) = view.get_constraint(
            decl.constraint_start + UInt32(ci)
        ):
            out.append(c)
    var ps = img.params()
    for pi in range(Int(decl.param_count)):
        var p_idx = Int(decl.param_start) + pi
        if p_idx >= 0 and p_idx < len(ps):
            var p = ps[p_idx]
            for ci in range(Int(p.constraint_count)):
                if case .some(c) = view.get_constraint(
                    p.constraint_start + UInt32(ci)
                ):
                    out.append(c)
    return out^


# ===-----------------------------------------------------------------------===#
# `where` constraint lifting & evaluation via `symbolic.mojo`
# ===-----------------------------------------------------------------------===#


def _value_to_const_param_expr(
    val: ComptimeValue,
    mut out_store: ParamExprStore,
    val_store: ComptimeValueStore,
) -> Optional[ParamExprId]:
    var k = val.kind
    if k == ComptimeValueKind.UNIT:
        return Optional(out_store.unit_const())
    if k == ComptimeValueKind.BOOL:
        return Optional(out_store.bool_const(val.as_bool()))
    if k == ComptimeValueKind.INT:
        return Optional(
            out_store.int_const(val.as_int(), UInt32(val.bitwidth), False)
        )
    if k == ComptimeValueKind.UINT:
        return Optional(
            out_store.int_const(
                Int64(val.as_uint()), UInt32(val.bitwidth), True
            )
        )
    if k == ComptimeValueKind.FLOAT:
        return Optional(
            out_store.float_const_bits(val.bits, UInt32(val.bitwidth))
        )
    if k == ComptimeValueKind.DTYPE:
        return Optional(out_store.dtype_const(val.as_dtype_code(), SymId.INVALID))
    if k == ComptimeValueKind.TUPLE:
        var elems = val_store.get_tuple(val)
        var ids = List[ParamExprId](capacity=len(elems))
        for i in range(len(elems)):
            if case .some(eid) = _value_to_const_param_expr(
                elems[i], out_store, val_store
            ):
                ids.append(eid)
            else:
                return None
        return Optional(out_store.tuple_expr(ids))
    return None


def _lookup_bound_param(
    op: ParamOpKind,
    sym_id: UInt32,
    aux: UInt32,
    payload: UInt64,
    source_name: String,
    named_params: Dict[String, ComptimeValue],
    param_values: Span[ComptimeValue, _],
) -> Optional[ComptimeValue]:
    if op == ParamOpKind.PARAM_REF:
        if source_name.byte_length() > 0:
            if case .some(v) = named_params.find(source_name):
                return Optional(v)
        var idx = Int(aux)
        if idx >= 0 and idx < len(param_values):
            return Optional(param_values[idx])
        _ = sym_id
        return None
    if op == ParamOpKind.DEBRUIJN:
        var idx = Int(payload & UInt64(0xFFFF_FFFF))
        if idx >= 0 and idx < len(param_values):
            return Optional(param_values[idx])
    return None


def _lift_and_subst_constraint_expr[S: CoreIrSource](
    source: S,
    expr_id: ParamExprId,
    named_params: Dict[String, ComptimeValue],
    param_values: Span[ComptimeValue, _],
    val_store: ComptimeValueStore,
    mut out_store: ParamExprStore,
    mut memo: Dict[UInt32, ParamExprId],
    depth: Int = 0,
) -> ParamExprId:
    """Lift a `where` constraint DAG while substituting bound parameter values."""
    if not expr_id.is_valid() or depth > _MAX_CONSTRAINT_LIFT_DEPTH:
        return ParamExprId.INVALID
    if case .some(mapped) = memo.find(expr_id.raw):
        return mapped
    var node_opt = source.get_param_expr(expr_id)
    if not node_opt:
        return ParamExprId.INVALID
    var node = node_opt.unsafe_value()
    var op = node.op
    if op == ParamOpKind.INT_CONST:
        var r = out_store.int_const(Int64(node.payload))
        memo[expr_id.raw] = r
        return r
    if op == ParamOpKind.BOOL_CONST:
        var r = out_store.bool_const(node.payload != UInt64(0))
        memo[expr_id.raw] = r
        return r
    if op == ParamOpKind.FLOAT_CONST:
        var r = out_store.float_const_bits(node.payload, node.aux)
        memo[expr_id.raw] = r
        return r
    if op == ParamOpKind.UNIT_CONST:
        var r = out_store.unit_const()
        memo[expr_id.raw] = r
        return r
    if op == ParamOpKind.STRING_CONST:
        var r = out_store.string_const(SymId(node.sym_id))
        memo[expr_id.raw] = r
        return r
    if op == ParamOpKind.DTYPE_CONST:
        var r = out_store.dtype_const(node.payload, SymId(node.sym_id))
        memo[expr_id.raw] = r
        return r
    if op == ParamOpKind.PARAM_REF or op == ParamOpKind.DEBRUIJN:
        var sname = source.get_str(SymId(node.sym_id)) if op == ParamOpKind.PARAM_REF else String("")
        if case .some(bound) = _lookup_bound_param(
            op, node.sym_id, node.aux, node.payload, sname, named_params, param_values
        ):
            if bound.is_concrete():
                if case .some(cid) = _value_to_const_param_expr(
                    bound, out_store, val_store
                ):
                    memo[expr_id.raw] = cid
                    return cid
        var sym_node: ParamExprId
        if op == ParamOpKind.DEBRUIJN:
            var d = UInt32(node.payload >> UInt64(32))
            var idx = UInt32(node.payload & UInt64(0xFFFF_FFFF))
            sym_node = out_store.debruijn(d, idx)
        else:
            sym_node = out_store.param_ref(DeclId(node.decl_id), SymId(node.sym_id))
        memo[expr_id.raw] = sym_node
        return sym_node

    var argc = Int(node.arg_count)
    var lifted = List[ParamExprId](capacity=argc)
    for i in range(argc):
        var child = source.get_param_expr_arg(node.arg_start + UInt32(i))
        var lc = _lift_and_subst_constraint_expr(
            source,
            child,
            named_params,
            param_values,
            val_store,
            out_store,
            memo,
            depth + 1,
        )
        if not lc.is_valid():
            return ParamExprId.INVALID
        lifted.append(lc)

    var res_id: ParamExprId
    if len(lifted) == 1:
        res_id = out_store.unary(op, lifted[0])
    elif len(lifted) == 2:
        res_id = out_store.binary(op, lifted[0], lifted[1])
    elif op == ParamOpKind.SELECT and len(lifted) == 3:
        res_id = out_store.select(lifted[0], lifted[1], lifted[2])
    elif op == ParamOpKind.TUPLE:
        res_id = out_store.tuple_expr(lifted)
    elif op == ParamOpKind.LIST:
        res_id = out_store.list_expr(lifted)
    else:
        res_id = out_store.unknown_symbolic(SymId(node.sym_id))
    memo[expr_id.raw] = res_id
    return res_id


def _eval_single_constraint[S: CoreIrSource](
    source: S,
    c: ConstraintSpec,
    named_params: Dict[String, ComptimeValue],
    param_values: Span[ComptimeValue, _],
    mut val_store: ComptimeValueStore,
    span: TextSpan,
    mut diags: List[Diagnostic],
    mut failed_count: Int,
    mut indet_count: Int,
    mut indet_reason: IndeterminateReason,
    mut next_diag_id: UInt32,
):
    if not c.prop_expr.is_valid():
        # Trait conformance bounds are resolved by `mo_v4.sema_traits` (higher layer).
        if c.kind == CONSTRAINT_CONFORMS:
            indet_count += 1
            if indet_reason == IndeterminateReason.NONE:
                indet_reason = IndeterminateReason.SYMBOLIC_PARAM
        return

    var expr_store = ParamExprStore()
    var memo = Dict[UInt32, ParamExprId]()
    var root = _lift_and_subst_constraint_expr(
        source,
        c.prop_expr,
        named_params,
        param_values,
        val_store,
        expr_store,
        memo,
    )
    if not root.is_valid():
        indet_count += 1
        if indet_reason == IndeterminateReason.NONE:
            indet_reason = IndeterminateReason.UNSUPPORTED_OP
        return

    var empty_env = List[ComptimeValue]()
    var ev = eval_param_expr(expr_store, root, empty_env, val_store)
    if ev.is_bool():
        if not ev.as_bool():
            failed_count += 1
            var did = DiagId(next_diag_id)
            next_diag_id += UInt32(1)
            diags.append(
                Diagnostic(
                    id=did,
                    severity=Severity.ERROR,
                    code=String("E_WHERE_CLAUSE"),
                    message=String(
                        "where constraint failed during instantiation"
                    ),
                    span=span,
                )
            )
        return
    if ev.is_int() or ev.is_uint():
        if ev.as_uint() == UInt64(0):
            failed_count += 1
            var did = DiagId(next_diag_id)
            next_diag_id += UInt32(1)
            diags.append(
                Diagnostic(
                    id=did,
                    severity=Severity.ERROR,
                    code=String("E_WHERE_CLAUSE"),
                    message=String(
                        "where constraint failed during instantiation"
                    ),
                    span=span,
                )
            )
        return
    indet_count += 1
    if indet_reason == IndeterminateReason.NONE:
        indet_reason = (
            ev.as_reason()
            if ev.is_indeterminate()
            else IndeterminateReason.SYMBOLIC_PARAM
        )


def _check_decl_where_constraints[S: CoreIrSource](
    source: S,
    constraints: Span[ConstraintSpec, _],
    target_decl: DeclId,
    param_values: Span[ComptimeValue, _],
    mut val_store: ComptimeValueStore,
) -> Tuple[List[Diagnostic], Int, Int, IndeterminateReason]:
    var diags = List[Diagnostic]()
    var failed_count = 0
    var indet_count = 0
    var indet_reason = IndeterminateReason.NONE
    var next_diag_id: UInt32 = UInt32(1)

    var d_opt = source.get_decl(target_decl)
    if not d_opt:
        return (diags^, 0, 1, IndeterminateReason.UNRESOLVED_IMPORT)
    var decl = d_opt.unsafe_value()
    var span = TextSpan(
        String("<instantiate>"),
        decl.span_start,
        decl.span_end,
        UInt32(1),
        UInt32(1),
    )

    var named_params = Dict[String, ComptimeValue]()
    for pi in range(Int(decl.param_count)):
        if pi >= len(param_values):
            break
        if case .some(p) = source.get_param(decl.param_start + UInt32(pi)):
            var pname = source.get_str(p.name)
            if pname.byte_length() > 0:
                named_params[pname] = param_values[pi]

    for ci in range(len(constraints)):
        _eval_single_constraint(
            source,
            constraints[ci],
            named_params,
            param_values,
            val_store,
            span,
            diags,
            failed_count,
            indet_count,
            indet_reason,
            next_diag_id,
        )

    return (diags^, failed_count, indet_count, indet_reason)


def _finalize_instantiation(
    decl_id: DeclId,
    var where_diags: List[Diagnostic],
    failed_constraints: Int,
    indet_constraints: Int,
    where_indet_reason: IndeterminateReason,
    body_res: InterpResult,
) -> InstantiationResult:
    var diags = where_diags^
    var failed_asserts = 0
    for i in range(len(body_res.diagnostics)):
        ref d = body_res.diagnostics[i]
        if d.code == "E_COMPTIME_ASSERT" and d.severity == Severity.ERROR:
            failed_asserts += 1
        diags.append(d.copy())

    var status = body_res.status
    var reason = body_res.reason
    if failed_constraints > 0 or failed_asserts > 0:
        status = AnalysisStatus.FAILED
        reason = IndeterminateReason.NONE
    elif status == AnalysisStatus.KNOWN and indet_constraints > 0:
        status = AnalysisStatus.INDETERMINATE
        reason = (
            where_indet_reason
            if where_indet_reason != IndeterminateReason.NONE
            else IndeterminateReason.SYMBOLIC_PARAM
        )

    return InstantiationResult(
        decl_id=decl_id,
        status=status,
        reason=reason,
        value=body_res.value,
        values=body_res.values.copy(),
        diagnostics=diags^,
        failed_constraints=failed_constraints,
        failed_asserts=failed_asserts,
        indeterminate_checks=indet_constraints
        + (1 if body_res.is_indeterminate() else 0),
        steps=body_res.steps,
        bytes_used=body_res.bytes_used,
    )


def _failed_where_result(
    decl_id: DeclId,
    var where_diags: List[Diagnostic],
    var val_store: ComptimeValueStore,
    failed_constraints: Int,
    indet_constraints: Int,
) -> InstantiationResult:
    return InstantiationResult(
        decl_id=decl_id,
        status=AnalysisStatus.FAILED,
        reason=IndeterminateReason.NONE,
        value=ComptimeValue.indeterminate(IndeterminateReason.UPSTREAM_ERROR),
        values=val_store^,
        diagnostics=where_diags^,
        failed_constraints=failed_constraints,
        failed_asserts=0,
        indeterminate_checks=indet_constraints,
    )


# ===-----------------------------------------------------------------------===#
# Public `instantiate_fn` API
# ===-----------------------------------------------------------------------===#


def instantiate_fn(
    mut ctx: ComptimeContext,
    decl_id: DeclId,
    param_values: Span[ComptimeValue, _],
    arg_store: ComptimeValueStore,
    cfg: InterpConfig = InterpConfig(),
) -> InstantiationResult:
    """Check `where` constraints and body `comptime assert`s on instantiation."""
    var val_store = arg_store.copy()
    if case .some(slot) = ctx._decl_to_mod.find(decl_id):
        var local_id = ctx._local_decl_for(decl_id)
        var c_specs = _collect_module_decl_constraints(
            ctx._modules[slot], local_id
        )
        var w = _check_decl_where_constraints(
            CoreModuleIrView(ctx._modules[slot]),
            c_specs,
            local_id,
            param_values,
            val_store,
        )
        if w[1] > 0:
            return _failed_where_result(
                decl_id, w[0].copy(), val_store^, w[1], w[2]
            )
        var body_res = eval_apply(ctx, decl_id, param_values, arg_store, cfg)
        return _finalize_instantiation(
            decl_id, w[0].copy(), w[1], w[2], w[3], body_res
        )

    if case .some(img) = ctx.base_image:
        var target = decl_id
        if case .some(mapped) = ctx._decl_to_base_idx.find(decl_id):
            target = DeclId(mapped)
        var c_specs = _collect_base_decl_constraints(img, target)
        var w = _check_decl_where_constraints(
            BaseImageIrView(img),
            c_specs,
            target,
            param_values,
            val_store,
        )
        if w[1] > 0:
            return _failed_where_result(
                decl_id, w[0].copy(), val_store^, w[1], w[2]
            )
        var body_res = eval_apply(ctx, decl_id, param_values, arg_store, cfg)
        return _finalize_instantiation(
            decl_id, w[0].copy(), w[1], w[2], w[3], body_res
        )

    return InstantiationResult(
        decl_id=decl_id,
        status=AnalysisStatus.INDETERMINATE,
        reason=IndeterminateReason.UNRESOLVED_IMPORT,
        value=ComptimeValue.indeterminate(IndeterminateReason.UNRESOLVED_IMPORT),
        indeterminate_checks=1,
    )


def instantiate_fn(
    mut ctx: ComptimeContext,
    decl_id: DeclId,
    param_values: Span[ComptimeValue, _],
    cfg: InterpConfig = InterpConfig(),
) -> InstantiationResult:
    """Convenience overload for scalar/inline `param_values`."""
    return instantiate_fn(
        ctx, decl_id, param_values, ComptimeValueStore(), cfg
    )


def instantiate_fn(
    mut ctx: ResolverContext,
    decl_id: DeclId,
    param_values: Span[ComptimeValue, _],
    arg_store: ComptimeValueStore,
    cfg: InterpConfig = InterpConfig(),
) -> InstantiationResult:
    """Check `where` constraints and body `comptime assert`s via `ResolverContext`."""
    var bind_opt = ctx.state._decl_bindings.find(decl_id)
    if not bind_opt:
        return InstantiationResult(
            decl_id=decl_id,
            status=AnalysisStatus.INDETERMINATE,
            reason=IndeterminateReason.UNRESOLVED_IMPORT,
            value=ComptimeValue.indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            ),
            indeterminate_checks=1,
        )
    var bind = bind_opt.value().copy()
    if (
        bind.source_kind == SYMBOL_ORIGIN_BASE
        or bind.source_kind == SYMBOL_ORIGIN_MODULE
    ) and bind.base_decl_idx != INVALID_RAW_ID:
        if case .some(img) = ctx.state.base_image:
            var val_store = arg_store.copy()
            var target = DeclId(bind.base_decl_idx)
            var c_specs = _collect_base_decl_constraints(img, target)
            var w = _check_decl_where_constraints(
                BaseImageIrView(img),
                c_specs,
                target,
                param_values,
                val_store,
            )
            if w[1] > 0:
                return _failed_where_result(
                    decl_id, w[0].copy(), val_store^, w[1], w[2]
                )
            var body_res = eval_apply(
                ctx, decl_id, param_values, arg_store, cfg
            )
            return _finalize_instantiation(
                decl_id, w[0].copy(), w[1], w[2], w[3], body_res
            )
        return InstantiationResult(
            decl_id=decl_id,
            status=AnalysisStatus.INDETERMINATE,
            reason=IndeterminateReason.UNRESOLVED_IMPORT,
            value=ComptimeValue.indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            ),
            indeterminate_checks=1,
        )

    return InstantiationResult(
        decl_id=decl_id,
        status=AnalysisStatus.INDETERMINATE,
        reason=IndeterminateReason.UNSUPPORTED_OP,
        value=ComptimeValue.indeterminate(IndeterminateReason.UNSUPPORTED_OP),
        indeterminate_checks=1,
    )


def instantiate_fn(
    mut ctx: ResolverContext,
    decl_id: DeclId,
    param_values: Span[ComptimeValue, _],
    cfg: InterpConfig = InterpConfig(),
) -> InstantiationResult:
    """Convenience overload for scalar/inline `param_values`."""
    return instantiate_fn(
        ctx, decl_id, param_values, ComptimeValueStore(), cfg
    )
