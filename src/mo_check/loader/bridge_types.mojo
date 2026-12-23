"""Core Phase 1/2 DeclMaterializer types, pure AST/string helpers, IR substitution hooks, and arena predicates."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclArena,
    DeclKind,
    DeclOriginSource,
    DeclSignature,
    TypeConvention,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability, OriginNode
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.transform import (
    IrRewriteHook,
    extract_origin_from_param_expr_with_types,
    extract_type_from_param_expr,
    run_ir_transform_pe,
    run_ir_transform_type,
)
from mo_check.ir.types import (
    ArgConvention,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.mojoc.materializer import MojocArenas
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstParamSpec,
    AstPassingKind,
    AstUnaryOp,
    FileAstArena,
)
from .module_loader import PackageGraphArena, SourceFileTable


enum ParameterScopeKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """De Bruijn parameter scope boundary (04 §1.1)."""

    case type_signature
    case fn_type_generator
    case generator


@fieldwise_init
struct ParameterScopeEntry(Copyable, Movable):
    """Tracks an active parameter scope on the De Bruijn scope stack."""

    var scope: ScopeId
    var kind: ParameterScopeKind
    var owner_decl: DeclId
    var param_decls: List[DeclId]


@fieldwise_init
struct ComptimeScopeHook(Copyable, Movable):
    """Hook recording module/type-level `comptime` CF arms for M3b selective promotion.
    """

    var parent_scope: ScopeId
    var stmt_id: StmtId
    var file_id: FileId
    var ast_idx: UInt32
    var arm_scopes: List[ScopeId]


@fieldwise_init
struct ActiveDeclFrame(Copyable, Movable):
    """Single active declaration frame on ActiveDeclStack (01 §7.3)."""

    var decl: DeclId
    var use_site: FileSpan


struct ActiveDeclStack(Movable):
    """Tracks declarations currently undergoing signature/body resolution."""

    var frames: List[ActiveDeclFrame]

    def __init__(out self):
        self.frames = List[ActiveDeclFrame]()

    def contains(self, decl: DeclId) -> Bool:
        for i in range(len(self.frames)):
            if self.frames[i].decl == decl:
                return True
        return False

    def push(mut self, decl: DeclId, use_site: FileSpan):
        self.frames.append(ActiveDeclFrame(decl, use_site))

    def pop(mut self, decl: DeclId):
        if (
            len(self.frames) > 0
            and self.frames[len(self.frames) - 1].decl == decl
        ):
            _ = self.frames.pop()


@fieldwise_init
struct SourceImportMeta(Copyable, Movable):
    """Metadata attached to a .mojo_source DeclKind.import_decl."""

    var relative_dots: UInt16
    var module_path: List[UInt32]
    var orig_name_sym: UInt32
    var as_sym: UInt32
    var is_from: Bool
    var span: FileSpan
    var enclosing_module: ModuleId


@fieldwise_init
struct SourceWildcardMeta(Copyable, Movable):
    """Metadata for a .mojo_source `from ... import *` preserving relative_dots.
    """

    var relative_dots: UInt16
    var enclosing_module: ModuleId
    var span: FileSpan


def _map_ast_arg_convention(conv: AstArgConvention) -> ArgConvention:
    match conv:
        case .unspecified | .imm | .read_deprecated:
            return ArgConvention.imm
        case .mut:
            return ArgConvention.mut
        case .owned_var:
            return ArgConvention.owned_var
        case .out:
            return ArgConvention.out
        case .deinit_arg:
            return ArgConvention.deinit_arg
        case .ref_arg:
            return ArgConvention.ref_arg


def _map_ast_passing_kind(p: AstPassingKind) -> PassingKind:
    match p:
        case .infer_only:
            return PassingKind.infer_only
        case .pos_only:
            return PassingKind.pos_only
        case .pos_or_kw:
            return PassingKind.pos_or_kw
        case .kw_only:
            return PassingKind.kw_only
        case .variadic_pos:
            return PassingKind.variadic_vals
        case .variadic_pack:
            return PassingKind.variadic_types
        case .variadic_kw:
            return PassingKind.variadic_kw


def _unpack_decorator_info(
    ast: FileAstArena, expr_id: ExprId, interner: StringInterner
) -> Tuple[UInt32, List[String]]:
    """Extract decorator base name symbol and string literal args from an AST decorator ExprId.
    """
    var arg_strs = List[String]()
    var cur = ast.unwrap_parens(expr_id)
    if not cur.is_valid():
        return (0, arg_strs^)
    var node = ast.get_expr(cur)
    if case .call(callee, args_span) = node.kind:
        var args = ast.view_call_args(args_span)
        for i in range(len(args)):
            var aexpr = ast.unwrap_parens(args[i].value)
            if aexpr.is_valid():
                if case .string_lit(sspan, _) = ast.get_expr(aexpr).kind:
                    var syms = ast.view_syms(sspan)
                    var joined = String("")
                    for j in range(len(syms)):
                        var seg = String(interner.resolve_ref(syms[j]))
                        var blen = seg.byte_length()
                        if blen >= 6 and (
                            (seg.startswith('"""') and seg.endswith('"""'))
                            or (seg.startswith("'''") and seg.endswith("'''"))
                        ):
                            var sub = String(seg[byte = 3 : blen - 3])
                            seg = sub^
                        elif blen >= 2 and (
                            (seg.startswith('"') and seg.endswith('"'))
                            or (seg.startswith("'") and seg.endswith("'"))
                        ):
                            var sub = String(seg[byte = 1 : blen - 1])
                            seg = sub^
                        joined += seg
                    arg_strs.append(joined^)
        var cnode = ast.unwrap_parens(callee)
        if cnode.is_valid():
            if case .decl_ref(sym, _) = ast.get_expr(cnode).kind:
                return (sym, arg_strs^)
            if case .attr_ref(_, msym, _) = ast.get_expr(cnode).kind:
                return (msym, arg_strs^)
    elif case .decl_ref(sym, _) = node.kind:
        return (sym, arg_strs^)
    elif case .attr_ref(_, msym, _) = node.kind:
        return (msym, arg_strs^)
    return (0, arg_strs^)


def _extract_target_leaf_syms(
    ast: FileAstArena,
    target_expr: ExprId,
    mut out_syms: List[Tuple[UInt32, FileSpan]],
):
    """Extract bound identifier symbols from `var a`, `var (a, b)`, or `comptime (a, b)`.
    """
    var cur = ast.unwrap_parens(target_expr)
    if not cur.is_valid():
        return
    var node = ast.get_expr(cur)
    if case .decl_ref(sym, _) = node.kind:
        if sym != 0 and sym != StringInterner.SYM_WILDCARD:
            out_syms.append((sym, node.span))
    elif case .unary_op(uop, inner) = node.kind:
        if (
            uop == AstUnaryOp.var_pat
            or uop == AstUnaryOp.ref_pat
            or uop == AstUnaryOp.unpack_star
        ):
            _extract_target_leaf_syms(ast, inner, out_syms)
    elif case .tuple_lit(elems_span) = node.kind:
        var elems = ast.view_expr_ids(elems_span)
        var elem_list = List[ExprId](capacity=len(elems))
        for i in range(len(elems)):
            elem_list.append(elems[i])
        for i in range(len(elem_list)):
            _extract_target_leaf_syms(ast, elem_list[i], out_syms)


def _extract_pattern_leaf_syms(
    ast: FileAstArena,
    pat_expr: ExprId,
    mut out_syms: List[Tuple[UInt32, FileSpan]],
):
    """Extract pattern variable bindings from `case .Some(var x)` / `case (a, b as c)` without binding constructor names.
    """
    var cur = ast.unwrap_parens(pat_expr)
    if not cur.is_valid():
        return
    var node = ast.get_expr(cur)
    match node.kind:
        case .decl_ref(sym, _):
            if sym != 0 and sym != StringInterner.SYM_WILDCARD:
                out_syms.append((sym, node.span))
        case .unary_op(op, inner):
            if (
                op == AstUnaryOp.var_pat
                or op == AstUnaryOp.ref_pat
                or op == AstUnaryOp.unpack_star
            ):
                _extract_pattern_leaf_syms(ast, inner, out_syms)
        case .binary_op(op, lhs, rhs):
            if op == AstBinaryOp.as_pat or op == AstBinaryOp.bit_or:
                _extract_pattern_leaf_syms(ast, lhs, out_syms)
                _extract_pattern_leaf_syms(ast, rhs, out_syms)
            elif op == AstBinaryOp.type_pat:
                _extract_pattern_leaf_syms(ast, lhs, out_syms)
        case .tuple_lit(elems_span) | .list_lit(elems_span):
            var elems = ast.view_expr_ids(elems_span)
            var elem_list = List[ExprId](capacity=len(elems))
            for i in range(len(elems)):
                elem_list.append(elems[i])
            for i in range(len(elem_list)):
                _extract_pattern_leaf_syms(ast, elem_list[i], out_syms)
        case .call(_, args_span):
            var aview = ast.view_call_args(args_span)
            var alist = List[ExprId](capacity=len(aview))
            for i in range(len(aview)):
                alist.append(aview[i].value)
            for i in range(len(alist)):
                _extract_pattern_leaf_syms(ast, alist[i], out_syms)
        case .set_init_lit(entries_span):
            var dv = ast.view_dict_entries(entries_span)
            var vlist = List[ExprId](capacity=len(dv))
            for i in range(len(dv)):
                if dv[i].is_kw_field:
                    vlist.append(dv[i].value)
            for i in range(len(vlist)):
                _extract_pattern_leaf_syms(ast, vlist[i], out_syms)
        case _:
            pass


def strip_string_lit_quotes(raw: String) -> String:
    """Strips outer single/double/triple quotes from a raw Mojo string literal token.
    """
    var blen = raw.byte_length()
    if blen >= 6 and (
        (raw.startswith('"""') and raw.endswith('"""'))
        or (raw.startswith("'''") and raw.endswith("'''"))
    ):
        return String(raw[byte = 3 : blen - 3])
    if blen >= 2 and (
        (raw.startswith('"') and raw.endswith('"'))
        or (raw.startswith("'") and raw.endswith("'"))
    ):
        return String(raw[byte = 1 : blen - 1])
    return raw.copy()


def _strip_string_lit_quotes(raw: String) -> String:
    return strip_string_lit_quotes(raw)


def _extract_string_lit(
    ast: FileAstArena, expr_id: ExprId, interner: StringInterner
) -> Optional[String]:
    var cur = ast.unwrap_parens(expr_id)
    if not cur.is_valid():
        return None
    if case .string_lit(sspan, _) = ast.get_expr(cur).kind:
        var syms = ast.view_syms(sspan)
        var out = String("")
        for i in range(len(syms)):
            out += _strip_string_lit_quotes(
                String(interner.resolve_ref(syms[i]))
            )
        return out^
    return None


def _extract_extension_target_sym(
    ast: FileAstArena, target_expr: ExprId
) -> UInt32:
    var cur = ast.unwrap_parens(target_expr)
    if not cur.is_valid():
        return 0
    var kind = ast.get_expr(cur).kind
    if case .decl_ref(sym, _) = kind:
        return sym
    if case .attr_ref(_, msym, _) = kind:
        return msym
    if case .subscript(base, _) = kind:
        return _extract_extension_target_sym(ast, base)
    return 0


struct _StructDefaultSubstHook(IrRewriteHook, Movable):
    """Iterative O(|V|) struct default parameter substituter on `ir/transform.mojo`.
    """

    var slots: List[ParamExprId]
    var d_map: Dict[DeclId, ParamExprId]

    def __init__(out self, pdecls: List[DeclId], slots: List[ParamExprId]):
        self.slots = slots.copy()
        self.d_map = Dict[DeclId, ParamExprId]()
        var n = len(pdecls) if len(pdecls) < len(slots) else len(slots)
        for j in range(n):
            if pdecls[j].is_valid() and slots[j].is_valid():
                self.d_map[pdecls[j]] = slots[j]

    def depth_sensitive(self) -> Bool:
        return True

    def fold_param_ops(self) -> Bool:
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
        match types.get(tid).kind:
            case .param_index_type(d, idx):
                if (
                    d == depth
                    and Int(idx) < len(self.slots)
                    and self.slots[Int(idx)].is_valid()
                ):
                    if case .some(rt) = extract_type_from_param_expr(
                        self.slots[Int(idx)], exprs, types, depth
                    ):
                        return rt
                return tid
            case .param_decl_type(pd):
                if case .some(gpe) = self.d_map.find(pd):
                    if case .some(rt) = extract_type_from_param_expr(
                        gpe, exprs, types, depth
                    ):
                        return rt
                return tid
            case _:
                return None

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        match exprs.nodes[Int(pid.raw)]:
            case .param_index_ref(d, idx, _):
                if (
                    d == depth
                    and Int(idx) < len(self.slots)
                    and self.slots[Int(idx)].is_valid()
                ):
                    var gpe = self.slots[Int(idx)]
                    if depth > 0 and Int(gpe.raw) < len(exprs.nodes):
                        if case .param_index_ref(bd, bidx, bt) = exprs.nodes[
                            Int(gpe.raw)
                        ]:
                            return exprs.intern(
                                ParamExprNode.param_index_ref(
                                    bd + depth, bidx, bt
                                )
                            )
                    return gpe
                return pid
            case .param_decl_ref(pd, _):
                if case .some(gpe) = self.d_map.find(pd):
                    return gpe
                return pid
            case _:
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
        if case .value(.symbolic_param_expr(se)) = exprs.nodes[
            Int(rebuilt_pid.raw)
        ]:
            return se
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
                if (
                    d == depth
                    and Int(idx) < len(self.slots)
                    and self.slots[Int(idx)].is_valid()
                ):
                    if case .some(
                        ro
                    ) = extract_origin_from_param_expr_with_types(
                        self.slots[Int(idx)],
                        exprs,
                        types,
                        origins,
                        new_m,
                        depth,
                    ):
                        return ro
            case .param_decl_ref(pd, new_m):
                if case .some(gpe) = self.d_map.find(pd):
                    if case .some(
                        ro
                    ) = extract_origin_from_param_expr_with_types(
                        gpe, exprs, types, origins, new_m, depth
                    ):
                        return ro
            case _:
                pass
        return rebuilt_oid


struct _GenBodySubstHook(IrRewriteHook, Movable):
    """Iterative O(|V|) generator-body substituter on `ir/transform.mojo`."""

    var gen_args: List[ParamExprId]
    var outer_depth_shift: UInt16

    def __init__(
        out self, gen_args: List[ParamExprId], outer_depth_shift: UInt16 = 0
    ):
        self.gen_args = gen_args.copy()
        self.outer_depth_shift = outer_depth_shift

    def depth_sensitive(self) -> Bool:
        return True

    def fold_param_ops(self) -> Bool:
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
            if d == depth and Int(idx) < len(self.gen_args):
                var gpe = self.gen_args[Int(idx)]
                if gpe.is_valid():
                    if case .some(rt) = extract_type_from_param_expr(
                        gpe, exprs, types, depth
                    ):
                        return rt
                return tid
            if d > depth:
                return types.intern(
                    TypeKind.param_index_type(
                        (d - 1) + self.outer_depth_shift, idx
                    )
                )
            return tid
        return None

    def pre_pe(
        mut self,
        pid: ParamExprId,
        depth: UInt16,
        mut types: TypeArena,
        mut exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
    ) -> Optional[ParamExprId]:
        if case .param_index_ref(d, idx, ptid) = exprs.nodes[Int(pid.raw)]:
            if d == depth and Int(idx) < len(self.gen_args):
                var gpe = self.gen_args[Int(idx)]
                if gpe.is_valid():
                    if depth > 0 and Int(gpe.raw) < len(exprs.nodes):
                        var cur = gpe
                        if case .value(.symbolic_param_expr(se)) = exprs.nodes[
                            Int(cur.raw)
                        ]:
                            if se.is_valid() and Int(se.raw) < len(exprs.nodes):
                                cur = se
                        if case .param_index_ref(bd, bidx, bt) = exprs.nodes[
                            Int(cur.raw)
                        ]:
                            return exprs.intern(
                                ParamExprNode.param_index_ref(
                                    bd + depth, bidx, bt
                                )
                            )
                    return gpe
                return pid
            if d > depth:
                return exprs.intern(
                    ParamExprNode.param_index_ref(
                        (d - 1) + self.outer_depth_shift, idx, ptid
                    )
                )
            return pid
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
        if case .value(.symbolic_param_expr(se)) = exprs.nodes[
            Int(rebuilt_pid.raw)
        ]:
            return se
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
        if case .param_index_ref(d, idx, new_m) = origins.get(rebuilt_oid):
            if d == depth and Int(idx) < len(self.gen_args):
                var gpe = self.gen_args[Int(idx)]
                if gpe.is_valid():
                    if case .some(
                        ro
                    ) = extract_origin_from_param_expr_with_types(
                        gpe, exprs, types, origins, new_m, depth
                    ):
                        return ro
            elif d > depth:
                return origins.intern_param_index_ref(
                    (d - 1) + self.outer_depth_shift, idx, new_m
                )
        return rebuilt_oid


def unwrap_import_decl_cached(
    decls: DeclArena,
    import_resolved_target: Dict[DeclId, DeclId],
    in_d: DeclId,
    max_steps: Int = 16,
) -> DeclId:
    """Follows already-resolved `import_decl` chains without triggering signature resolution.
    """
    var d = in_d
    var steps = 0
    while (
        steps < max_steps
        and decls.is_valid_id(d)
        and decls.get_entry(d).kind == DeclKind.import_decl
    ):
        if case .some(td) = import_resolved_target.get(d):
            d = td
        else:
            break
        steps += 1
    return d


def _unwrap_meta_type_id_fn(arenas: MojocArenas, tid: TypeId) -> TypeId:
    if not tid.is_valid() or Int(tid.raw) >= Int(arenas.types.count()):
        return tid
    var ctid = arenas.types.resolve_canonical(tid)
    if not ctid.is_valid() or Int(ctid.raw) >= Int(arenas.types.count()):
        return tid
    if case .meta_type(inner) = arenas.types.get(ctid).kind:
        return inner
    return ctid


def _is_type_level_variadic_bound_fn(
    arenas: MojocArenas,
    param_scope_stack: List[ParameterScopeEntry],
    tid: TypeId,
) -> Bool:
    if not tid.is_valid():
        return False
    var ctid = arenas.types.resolve_canonical(tid)
    if not ctid.is_valid() or Int(ctid.raw) >= Int(arenas.types.count()):
        return False
    match arenas.types.get(ctid).kind:
        case .trait_type(_) | .trait_intersection(_) | .some_trait(
            _
        ) | .type_type() | .non_struct_type() | .meta_type(_):
            return True
        case .param_decl_type(pd):
            if arenas.decls.has_signature(pd):
                var pt = arenas.types.resolve_canonical(
                    arenas.decls.get_signature(pd).type_id
                )
                if pt.is_valid() and Int(pt.raw) < Int(arenas.types.count()):
                    match arenas.types.get(pt).kind:
                        case .type_type() | .non_struct_type() | .meta_type(_):
                            return True
                        case _:
                            return False
            return False
        case .param_index_type(d, idx):
            var fi = len(param_scope_stack) - 1 - Int(d)
            if fi >= 0 and fi < len(param_scope_stack):
                if Int(idx) < len(param_scope_stack[fi].param_decls):
                    var pd = param_scope_stack[fi].param_decls[Int(idx)]
                    if arenas.decls.has_signature(pd):
                        var pt = arenas.types.resolve_canonical(
                            arenas.decls.get_signature(pd).type_id
                        )
                        if pt.is_valid() and Int(pt.raw) < Int(
                            arenas.types.count()
                        ):
                            match arenas.types.get(pt).kind:
                                case (
                                    .type_type()
                                    | .non_struct_type()
                                    | .meta_type(_)
                                ):
                                    return True
                                case _:
                                    return False
            return False
        case _:
            return False


def _map_ast_param_passing_kind_fn(
    arenas: MojocArenas,
    param_scope_stack: List[ParameterScopeEntry],
    p: AstPassingKind,
    param_tid: TypeId,
) -> PassingKind:
    if p == AstPassingKind.variadic_pos:
        return PassingKind.variadic_types if _is_type_level_variadic_bound_fn(
            arenas, param_scope_stack, param_tid
        ) else PassingKind.variadic_vals
    return _map_ast_passing_kind(p)


def _normalize_never_error_type_fn(
    mut arenas: MojocArenas,
    files: SourceFileTable,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    err_expr: ExprId,
    ast_idx: UInt32,
) -> TypeId:
    """Normalizes `std`'s `Never` (`raises Never`, MOCO-4470) to canonical `TypeKind.never_type()`.
    """
    if tid.is_valid():
        var ct = arenas.types.resolve_canonical(tid)
        if ct.is_valid() and Int(ct.raw) < Int(arenas.types.count()):
            match arenas.types.get(ct).kind:
                case .never_type():
                    return ct
                case .mlir_deferred_type(dsym):
                    if (
                        StdSymbols.classify_sym(dsym, arenas.interner)[0]
                        == StdSymbolKind.never
                    ):
                        return arenas.types.never_type()
                case .struct_type(sd_raw, _):
                    var sd = sd_raw
                    if arenas.decls.is_valid_id(sd):
                        if (
                            arenas.decls.get_entry(sd).kind
                            == DeclKind.import_decl
                        ):
                            if case .some(td) = (
                                import_resolved_target.get(sd)
                            ):
                                sd = td
                    if arenas.decls.is_valid_id(sd):
                        if arenas.std_symbols.is_kind(sd, StdSymbolKind.never):
                            return arenas.types.never_type()
                case _:
                    pass
    if err_expr.is_valid() and Int(ast_idx) < len(files.asts):
        var eu = files.asts[Int(ast_idx)].unwrap_parens(err_expr)
        if eu.is_valid():
            if case .decl_ref(esym, _) = (
                files.asts[Int(ast_idx)].get_expr(eu).kind
            ):
                if (
                    StdSymbols.classify_sym(esym, arenas.interner)[0]
                    == StdSymbolKind.never
                ):
                    if not tid.is_valid():
                        return arenas.types.never_type()
                    var ct2 = arenas.types.resolve_canonical(tid)
                    if ct2.is_valid() and Int(ct2.raw) < Int(
                        arenas.types.count()
                    ):
                        match arenas.types.get(ct2).kind:
                            case .type_type() | .trait_type(_):
                                return arenas.types.never_type()
                            case _:
                                pass
    return tid


def is_std_package_decl_fn(
    arenas: MojocArenas, pg: PackageGraphArena, decl: DeclId
) -> Bool:
    if not arenas.decls.is_valid_id(decl):
        return False
    var entry = arenas.decls.get_entry(decl).copy()
    if entry.owner_module.is_valid():
        if case .some(mount_path) = pg.module_mounts.find(entry.owner_module):
            if (
                mount_path == "std"
                or mount_path.startswith("std.")
                or mount_path == "builtin"
                or mount_path.startswith("builtin.")
            ):
                return True
            if mount_path.byte_length() > 0:
                return False
    var cur = decl
    var steps = 0
    while steps < 64 and arenas.decls.is_valid_id(cur):
        var ce = arenas.decls.get_entry(cur).copy()
        if ce.kind == DeclKind.package_decl:
            var parent = ce.parent_decl
            if not parent.is_valid() or parent == pg.top_level_decl:
                return (
                    ce.name_sym == StringInterner.SYM_STD
                    or ce.name_sym == StringInterner.SYM_BUILTIN
                )
        if not ce.parent_decl.is_valid() or ce.parent_decl == cur:
            break
        cur = ce.parent_decl
        steps += 1
    return False


def _is_type_or_meta_type_id_fn(arenas: MojocArenas, tid: TypeId) -> Bool:
    var cur_tid = tid
    var steps = 0
    while steps < 8 and cur_tid.is_valid():
        var ct = arenas.types.resolve_canonical(cur_tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
            return False
        match arenas.types.get(ct).kind:
            case (
                .type_type()
                | .meta_type(_)
                | .trait_type(_)
                | .trait_intersection(_)
                | .param_decl_type(_)
                | .param_index_type(_, _)
            ):
                return True
            case .generator_type(_, body, _):
                cur_tid = body
                steps += 1
            case _:
                return False
    return False


def _is_origin_type_id_fn(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    unwrap_meta: Bool = False,
) -> Bool:
    var cur_tid = tid
    var steps = 0
    while steps < 8 and cur_tid.is_valid():
        var ct = arenas.types.resolve_canonical(cur_tid)
        if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
            return False
        match arenas.types.get(ct).kind:
            case .meta_type(inner):
                if not unwrap_meta:
                    return False
                cur_tid = inner
                steps += 1
            case .generator_type(_, body, _):
                cur_tid = body
                steps += 1
            case .origin_type(_):
                return True
            case .struct_type(sd_raw, _):
                var sd = sd_raw
                var imp_steps = 0
                while (
                    imp_steps < 16
                    and arenas.decls.is_valid_id(sd)
                    and arenas.decls.get_entry(sd).kind == DeclKind.import_decl
                ):
                    if case .some(td) = import_resolved_target.get(sd):
                        sd = td
                    else:
                        break
                    imp_steps += 1
                var okind = arenas.std_symbols.kind_of_decl(sd)
                return (
                    StdSymbols.is_origin_kind(okind)
                    and okind != StdSymbolKind.origin_set
                )
            case _:
                return False
    return False


def _unwrap_dtype_param_expr_fn(
    arenas: MojocArenas, pid: ParamExprId
) -> Optional[UInt16]:
    var cur = pid
    var steps = 0
    while (
        steps < 8
        and cur.is_valid()
        and Int(cur.raw) < len(arenas.param_exprs.nodes)
    ):
        if case .value(pv) = arenas.param_exprs.nodes[Int(cur.raw)]:
            match pv:
                case .dtype_val(dt):
                    return dt
                case .struct_val(_, fspan):
                    if fspan.count == 1:
                        var fields = arenas.param_exprs._snapshot_args(fspan)
                        if len(fields) == 1:
                            cur = fields[0]
                            steps += 1
                            continue
                    return None
                case .symbolic_param_expr(se):
                    cur = se
                    steps += 1
                    continue
                case _:
                    return None
        return None
    return None


def _is_scalar_int_or_bool_type_id_fn(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
) -> Bool:
    if not tid.is_valid():
        return False
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return False
    match arenas.types.get(ct).kind:
        case (
            .mlir_index_type() | .mlir_int_type(_, _) | .pop_int_literal_type()
        ):
            return True
        case .simd_type(dt_e, _):
            if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, dt_e):
                return not ((dt & 0x40) != 0 or (dt >= 6 and dt <= 9))
            return False
        case .struct_type(sd_raw, pspan):
            var sd = sd_raw
            var imp_steps = 0
            while (
                imp_steps < 16
                and arenas.decls.is_valid_id(sd)
                and arenas.decls.get_entry(sd).kind == DeclKind.import_decl
            ):
                if case .some(td) = import_resolved_target.get(sd):
                    sd = td
                else:
                    break
                imp_steps += 1
            var skind = arenas.std_symbols.kind_of_decl(sd)
            if (
                StdSymbols.is_int_scalar_kind(skind)
                or skind == StdSymbolKind.int_literal
                or skind == StdSymbolKind.bool_type
            ):
                return True
            if skind == StdSymbolKind.simd or skind == StdSymbolKind.scalar:
                var pv = arenas.types.param_slice_view(pspan)
                if len(pv) >= 1:
                    if case .some(dt) = _unwrap_dtype_param_expr_fn(
                        arenas, pv[0]
                    ):
                        return not ((dt & 0x40) != 0 or (dt >= 6 and dt <= 9))
            return False
        case _:
            return False


def _subst_struct_default_expr_fn(
    mut arenas: MojocArenas,
    eid: ParamExprId,
    pdecls: List[DeclId],
    slots: List[ParamExprId],
) -> ParamExprId:
    if not eid.is_valid():
        return eid
    var hook = _StructDefaultSubstHook(pdecls, slots)
    return run_ir_transform_pe(
        eid,
        arenas.types,
        arenas.param_exprs,
        arenas.origins,
        arenas.traits,
        arenas.constraints,
        hook,
    )


def _subst_generator_body_type_fn(
    mut arenas: MojocArenas,
    tid: TypeId,
    gen_args: List[ParamExprId],
    depth: UInt16,
    rec_depth: Int,
    outer_depth_shift: UInt16 = 0,
) -> TypeId:
    _ = rec_depth
    if not tid.is_valid():
        return tid
    var hook = _GenBodySubstHook(gen_args, outer_depth_shift)
    return run_ir_transform_type(
        tid,
        arenas.types,
        arenas.param_exprs,
        arenas.origins,
        arenas.traits,
        arenas.constraints,
        hook,
        start_depth=depth,
    )


def _classify_float_or_simd_type_fn(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    tid: TypeId,
    depth: Int = 0,
) -> Tuple[Bool, Bool]:
    """Returns (may_be_float, use_non_builtin_cmp_apply)."""
    if depth > 8 or not tid.is_valid():
        return (False, False)
    var ct = arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(arenas.types.count()):
        return (False, False)
    match arenas.types.get(ct).kind:
        case .pop_float_literal_type():
            return (True, False)
        case .mlir_opaque_type(sym):
            if StringInterner.is_float_mlir_sym(sym):
                return (True, False)
            return (False, False)
        case .simd_type(dt_e, _):
            if case .some(dt) = _unwrap_dtype_param_expr_fn(arenas, dt_e):
                var is_flt = (dt & 0x40) != 0 or (dt >= 6 and dt <= 9)
                return (is_flt, is_flt)
            return (True, True)
        case .struct_type(sd_raw, pspan):
            var sd = sd_raw
            var imp_steps = 0
            while (
                imp_steps < 16
                and arenas.decls.is_valid_id(sd)
                and arenas.decls.get_entry(sd).kind == DeclKind.import_decl
            ):
                if case .some(td) = import_resolved_target.get(sd):
                    sd = td
                else:
                    break
                imp_steps += 1
            if arenas.decls.is_valid_id(sd):
                if not is_std_package_decl_fn(arenas, pg, sd):
                    return (False, True)
                var skind = arenas.std_symbols.kind_of_decl(sd)
                if skind == StdSymbolKind.float_literal:
                    return (True, False)
                if StdSymbols.is_float_scalar_kind(skind):
                    return (True, True)
                if skind == StdSymbolKind.simd or skind == StdSymbolKind.scalar:
                    var pv = arenas.types.param_slice_view(pspan)
                    if len(pv) >= 1:
                        if case .some(dt) = _unwrap_dtype_param_expr_fn(
                            arenas, pv[0]
                        ):
                            var is_flt = (dt & 0x40) != 0 or (
                                dt >= 6 and dt <= 9
                            )
                            return (is_flt, is_flt)
                    return (True, True)
            return (False, False)
        case .param_decl_type(pd):
            if arenas.decls.is_valid_id(pd) and arenas.decls.has_signature(pd):
                var pd_t = arenas.types.resolve_canonical(
                    arenas.decls.get_signature(pd).type_id
                )
                if pd_t.is_valid() and Int(pd_t.raw) < Int(
                    arenas.types.count()
                ):
                    match arenas.types.get(pd_t).kind:
                        case (
                            .trait_type(_)
                            | .trait_intersection(_)
                            | .some_trait(_)
                            | .type_type()
                            | .meta_type(_)
                        ):
                            return (False, True)
                        case _:
                            if pd_t != ct:
                                return _classify_float_or_simd_type_fn(
                                    arenas,
                                    pg,
                                    import_resolved_target,
                                    pd_t,
                                    depth + 1,
                                )
            return (False, False)
        case _:
            return (False, False)


def _classify_param_expr_float_or_simd_fn(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    pid: ParamExprId,
) -> Tuple[Bool, Bool]:
    if not pid.is_valid() or Int(pid.raw) >= len(arenas.param_exprs.nodes):
        return (False, False)
    match arenas.param_exprs.nodes[Int(pid.raw)]:
        case .param_decl_ref(_, tid) | .param_index_ref(_, _, tid) | .param_op(
            _, _, tid
        ) | .apply(_, _, tid) | .struct_extract(
            _, _, tid
        ) | .struct_extract_named(
            _, _, tid
        ):
            return _classify_float_or_simd_type_fn(
                arenas, pg, import_resolved_target, tid
            )
        case .value(pv):
            match pv:
                case .float_val(_, tid):
                    var c = _classify_float_or_simd_type_fn(
                        arenas, pg, import_resolved_target, tid
                    )
                    return (True, c[1])
                case .simd_val(_, tid):
                    return _classify_float_or_simd_type_fn(
                        arenas, pg, import_resolved_target, tid
                    )
                case .struct_val(tid, _):
                    return _classify_float_or_simd_type_fn(
                        arenas, pg, import_resolved_target, tid
                    )
                case .symbolic_param_expr(inner):
                    return _classify_param_expr_float_or_simd_fn(
                        arenas, pg, import_resolved_target, inner
                    )
                case _:
                    return (False, False)
        case _:
            return (False, False)


def _resolve_param_ref_expr_fn(
    mut arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    param_scope_stack: List[ParameterScopeEntry],
    param_decl: DeclId,
    param_tid: TypeId,
) -> ParamExprId:
    """Applies DCRTODS vs STCHDDDOS: emits ParamDeclRef in own non-generator scope,
    and ParamIndexRef(depth, index) when crossing into nested Generator/Method scopes.
    """
    var cls = _classify_float_or_simd_type_fn(
        arenas, pg, import_resolved_target, param_tid
    )
    if cls[0]:
        arenas.param_exprs.mark_may_be_float_type(param_tid)
    var n = len(param_scope_stack)
    if n == 0:
        return arenas.param_exprs.intern(
            ParamExprNode.param_decl_ref(param_decl, param_tid)
        )
    var top_idx = n - 1
    for fi in range(top_idx, -1, -1):
        ref entry = param_scope_stack[fi]
        for pi in range(len(entry.param_decls)):
            if entry.param_decls[pi] == param_decl:
                var depth = UInt16(top_idx - fi)
                if depth == 0 and entry.kind != ParameterScopeKind.generator:
                    return arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(param_decl, param_tid)
                    )
                return arenas.param_exprs.intern(
                    ParamExprNode.param_index_ref(depth, UInt16(pi), param_tid)
                )
    return arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(param_decl, param_tid)
    )


def is_unshadowed_dunder_type_of(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    scope: ScopeId,
    sym: UInt32,
) -> Bool:
    """Returns True when `sym` is `"__type_of"` and is NOT shadowed by a
    non-std lexical declaration in `scope` (Advisory A3)."""
    if sym == 0 or arenas.interner.resolve_ref(sym) != "__type_of":
        return False
    if not scope.is_valid():
        return True
    var hits = arenas.scopes.lookup_lexical(scope, sym)
    for i in range(len(hits)):
        var d = unwrap_import_decl_cached(
            arenas.decls, import_resolved_target, hits[i]
        )
        if arenas.decls.is_valid_id(d) and not is_std_package_decl_fn(
            arenas, pg, d
        ):
            return False
    return True


def is_builtin_type_of_callee(
    arenas: MojocArenas,
    pg: PackageGraphArena,
    import_resolved_target: Dict[DeclId, DeclId],
    scope: ScopeId,
    sym: UInt32,
) -> Bool:
    """Returns True for keyword `type_of` or lexically unshadowed `__type_of`.
    """
    if sym == 0:
        return False
    var nm = arenas.interner.resolve_ref(sym)
    if nm == "type_of":
        return True
    if nm == "__type_of":
        return is_unshadowed_dunder_type_of(
            arenas, pg, import_resolved_target, scope, sym
        )
    return False


def _validate_ast_param_or_arg_list_fn(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    specs: List[AstParamSpec],
    is_param_list: Bool,
) -> Optional[DiagId]:
    """Enforces passing-kind monotonic ordering, duplicate name rejection, single-*, and **kwargs rejection in [...].
    """
    var seen_pos_or_kw = False
    var seen_kw_only = False
    var seen_variadic = False
    var seen_names = Set[UInt32]()
    for i in range(len(specs)):
        var sp = specs[i]
        if sp.name_sym != 0 and sp.name_sym != StringInterner.SYM_WILDCARD:
            if sp.name_sym in seen_names:
                var pname = String(arenas.interner.resolve_ref(sp.name_sym))
                return diag.emit(
                    "invalid-redefinition",
                    sp.span,
                    String("invalid redefinition of '", pname, "'"),
                )
            seen_names.add(sp.name_sym)
        if is_param_list and sp.passing == AstPassingKind.variadic_kw:
            return diag.emit(
                "invalid-param-passing-kind",
                sp.span,
                "variadic keyword parameters are not supported in '[...]'",
            )
        if (
            sp.passing == AstPassingKind.variadic_pos
            or sp.passing == AstPassingKind.variadic_pack
        ):
            if seen_variadic or seen_kw_only:
                # Avoid double-emitting if parser already emitted `param-two-star-markers` at this token
                for di in range(len(diag.records) - 1, -1, -1):
                    if (
                        diag.is_committed[di]
                        and not diag.is_discarded[di]
                        and diag.records[di].code == "param-two-star-markers"
                        and diag.records[di].span.file == sp.span.file
                        and diag.records[di].span.start_byte
                        >= sp.span.start_byte
                        and diag.records[di].span.start_byte <= sp.span.end_byte
                    ):
                        return diag.records[di].id
                return diag.emit(
                    "param-two-star-markers",
                    sp.span,
                    "cannot have two '*' markers in the same argument list",
                )
            seen_variadic = True
            seen_kw_only = True
        elif sp.passing == AstPassingKind.kw_only:
            seen_kw_only = True
        elif sp.passing == AstPassingKind.pos_or_kw:
            if seen_kw_only:
                return diag.emit(
                    "invalid-param-passing-kind",
                    sp.span,
                    "positional-or-keyword parameter cannot follow '*'",
                )
            seen_pos_or_kw = True
        elif sp.passing == AstPassingKind.pos_only:
            if seen_pos_or_kw or seen_kw_only:
                return diag.emit(
                    "invalid-param-passing-kind",
                    sp.span,
                    "positional-only parameter cannot follow non-positional",
                )
        elif sp.passing == AstPassingKind.infer_only:
            if not is_param_list:
                return diag.emit(
                    "invalid-param-passing-kind",
                    sp.span,
                    "'//' is only allowed in parameter lists",
                )
            if seen_pos_or_kw or seen_kw_only:
                return diag.emit(
                    "invalid-param-passing-kind",
                    sp.span,
                    "inferred parameter '//' must precede '/' and '*'",
                )
    return None


def _extract_call_return_type_fn(
    mut arenas: MojocArenas, sig_tid: TypeId
) -> TypeId:
    if sig_tid.is_valid():
        var c = arenas.types.resolve_canonical(sig_tid)
        if not c.is_valid() or Int(c.raw) >= Int(arenas.types.count()):
            return arenas.types.type_type()
        var k = arenas.types.get(c).kind
        if case .fn_type(_, _, ret, _) = k:
            return ret
        if case .generator_type(_, body, _) = k:
            var bc = arenas.types.resolve_canonical(body)
            if bc.is_valid() and Int(bc.raw) < Int(arenas.types.count()):
                if case .fn_type(_, _, ret2, _) = arenas.types.get(bc).kind:
                    return ret2
            return bc
        return c
    return arenas.types.type_type()


def _set_simple_decl_sig(
    mut arenas: MojocArenas,
    decl: DeclId,
    tid: TypeId,
    members_scope: ScopeId = ScopeId.INVALID,
    is_pub: Bool = True,
):
    """Records a leaf `DeclSignature` with empty params/constraints/conformances.
    """
    _ = arenas.decls.set_signature(
        decl,
        DeclSignature(
            decl,
            tid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            members_scope,
            is_pub,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )


trait ComptimeEvalBridge:
    """Acyclic trait inversion boundary between `loader/` (L2) and `eval/` (L3).

    `loader/` remains purely responsible for syntactic AST -> IR lowering and
    delegates comptime expression, alias RHS, and Phase 2b signature finalization
    through this trait. Standalone `loader/` unit tests use
    `NoopComptimeEvalBridge`; full checking pipelines inject
    `LayeredComptimeEvaluator` implemented in the eval layer.
    """

    def eval_sig_unary_op(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        uop: AstUnaryOp,
        operand_pe: ParamExprId,
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        ...

    def eval_sig_binary_op(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        bop: AstBinaryOp,
        lhs_pe: ParamExprId,
        rhs_pe: ParamExprId,
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        ...

    def eval_sig_chained_cmp(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        cops: ImmSpan[AstBinaryOp, _],
        pe_ops: ImmSpan[ParamExprId, _],
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        ...

    def eval_sig_expr(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        span: FileSpan,
    ) -> Optional[ParamExprId]:
        ...

    def eval_alias_rhs(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        alias_decl: DeclId,
        span: FileSpan,
    ) -> Optional[ParamExprId]:
        ...

    def finalize_decl_signature(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        span: FileSpan,
    ) -> Bool:
        ...


struct NoopComptimeEvalBridge(ComptimeEvalBridge, Copyable, Movable):
    """Standalone no-op `ComptimeEvalBridge` for pure syntactic `loader/` passes
    and standalone loader unit tests."""

    def __init__(out self):
        pass

    def eval_sig_unary_op(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        uop: AstUnaryOp,
        operand_pe: ParamExprId,
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        return None

    def eval_sig_binary_op(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        bop: AstBinaryOp,
        lhs_pe: ParamExprId,
        rhs_pe: ParamExprId,
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        return None

    def eval_sig_chained_cmp(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        cops: ImmSpan[AstBinaryOp, _],
        pe_ops: ImmSpan[ParamExprId, _],
        int_tid: TypeId,
    ) -> Optional[ParamExprId]:
        return None

    def eval_sig_expr(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        span: FileSpan,
    ) -> Optional[ParamExprId]:
        return None

    def eval_alias_rhs(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        alias_decl: DeclId,
        span: FileSpan,
    ) -> Optional[ParamExprId]:
        return None

    def finalize_decl_signature(
        mut self,
        mut arenas: MojocArenas,
        pg: PackageGraphArena,
        files: SourceFileTable,
        decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
        builtin_inline_fns: Set[DeclId],
        import_resolved_target: Dict[DeclId, DeclId],
        prelude_scope: ScopeId,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        span: FileSpan,
    ) -> Bool:
        return False
