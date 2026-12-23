"""FileAstArena, ExprId/StmtId AST nodes, ParenExpr spans, and Mojo 1.3.* syntax structures."""

from std.collections import Dict, ImmSpan, List
from std.os import abort
from std.sys.defines import get_defined_bool
from mo_check.diag.engine import StmtErrorRange
from mo_check.ir.ids import (
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    IdArena,
    SliceSpan,
    StmtId,
)


@fieldwise_init
struct LocalSpan(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Compact 8-byte half-open byte range within a single file's AST."""

    var start: UInt32
    var end: UInt32

    comptime EMPTY = Self(0, 0)

    def is_valid(self) -> Bool:
        return self.end > self.start

    def to_file_span(self, file_id: FileId) -> FileSpan:
        return FileSpan(file_id, self.start, self.end)

    @staticmethod
    def from_file_span(span: FileSpan) -> Self:
        if not span.file.is_valid():
            return Self.EMPTY
        return Self(span.start_byte, span.end_byte)


@fieldwise_init
struct CallDelimMeta(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Exact delimiter byte offsets (`(` / `[` to matching `)` / `]`) on call & subscript exprs.

    `close_byte == UNCLOSED` (`0xFFFF_FFFF`) when the closing delimiter is missing.
    """

    var open_byte: UInt32
    var close_byte: UInt32

    comptime UNCLOSED: UInt32 = 0xFFFF_FFFF
    comptime INVALID = Self(0xFFFF_FFFF, 0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.open_byte != Self.UNCLOSED

    def is_closed(self) -> Bool:
        return (
            self.open_byte != Self.UNCLOSED and self.close_byte != Self.UNCLOSED
        )


@fieldwise_init
struct AttrSpanMeta(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Exact `.` byte offset and member identifier span for `attr_ref` / `inferred_attr_ref`.
    """

    var dot_byte: UInt32
    var member_span: LocalSpan

    comptime INVALID = Self(0xFFFF_FFFF, LocalSpan.EMPTY)

    def is_valid(self) -> Bool:
        return self.dot_byte != 0xFFFF_FFFF


@fieldwise_init
struct DeclSubSpans(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Keyword and identifier sub-spans for statement-level declarations (e.g. `case Foo`).
    """

    var kw_span: LocalSpan
    var name_span: LocalSpan

    comptime EMPTY = Self(LocalSpan.EMPTY, LocalSpan.EMPTY)


enum AstArgConvention(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Syntactic argument/parameter passing convention."""

    case unspecified
    case imm
    case read_deprecated
    case mut
    case owned_var
    case out
    case deinit_arg
    case ref_arg


enum AstPassingKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Syntactic parameter/argument positional/variadic kind."""

    case infer_only
    case pos_only
    case pos_or_kw
    case kw_only
    case variadic_pos
    case variadic_pack
    case variadic_kw


enum AstCaptureConv(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Closure capture convention inside `{...}`."""

    case unspecified
    case imm
    case read_deprecated
    case mut
    case var_copy
    case var_move
    case ref_cap


enum AstArgUnpackStyle(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Call/subscript argument unpacking style."""

    case positional
    case keyword
    case star
    case star_star


enum AstUnaryOp(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Unary/prefix/postfix operator kinds."""

    case neg
    case pos
    case invert
    case unpack_star
    case unpack_star_star
    case bool_not
    case await_expr
    case transfer_caret
    case var_pat
    case ref_pat
    case prefix_eq
    case comptime_expr


enum AstBinaryOp(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Binary, comparison, pattern, walrus, and assignment operator kinds."""

    case add
    case sub
    case mul
    case matmul
    case true_div
    case floor_div
    case mod
    case pow
    case bit_or
    case bit_xor
    case bit_and
    case lshift
    case rshift
    case bool_or
    case bool_and
    case cmp_lt
    case cmp_le
    case cmp_gt
    case cmp_ge
    case cmp_eq
    case cmp_ne
    case cmp_in
    case cmp_not_in
    case cmp_is
    case cmp_is_not
    case walrus
    case as_pat
    case type_pat
    case assign
    case aug_add
    case aug_sub
    case aug_mul
    case aug_matmul
    case aug_true_div
    case aug_floor_div
    case aug_mod
    case aug_pow
    case aug_bit_or
    case aug_bit_xor
    case aug_bit_and
    case aug_lshift
    case aug_rshift


enum AstMagicKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Builtin keyword magic intrinsics."""

    case magic_origin_of
    case magic_type_of
    case magic_conforms_to
    case get_mvalue_as_litref
    case get_litref_as_mvalue
    case get_address_as_uninit_lvalue
    case get_address_as_owned_value
    case functions_in_module
    case get_current_function_name
    case struct_field_ref
    case is_run_in_comptime_interpreter


enum AstTypeDeclKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Kind of nominal type or extension declaration."""

    case struct_decl
    case enum_decl
    case union_decl
    case trait_decl
    case extension_decl


@fieldwise_init
struct AstParamSpec(Copyable, Deinitable, ImplicitlyCopyable):
    """Parameter `[...]` or argument `(...)` entry."""

    var name_sym: UInt32
    var convention: AstArgConvention
    var ref_origin_expr: ExprId
    var passing: AstPassingKind
    var type_expr: ExprId
    var default_expr: ExprId
    var span: FileSpan
    var kw_span: LocalSpan
    var name_span: LocalSpan


@fieldwise_init
struct AstCaptureItem(Copyable, Deinitable, ImplicitlyCopyable):
    """Named closure capture entry `{mut x, var y^}`."""

    var name_sym: UInt32
    var convention: AstCaptureConv
    var span: FileSpan
    var kw_span: LocalSpan
    var name_span: LocalSpan


@fieldwise_init
struct AstConstraint(Copyable, Deinitable, ImplicitlyCopyable):
    """A `where cond [else "msg"]` or `where (cond, "msg")` constraint."""

    var condition: ExprId
    var else_msg_expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstConformanceSpec(Copyable, Deinitable, ImplicitlyCopyable):
    """A trait conformance entry: `Trait`, `Trait where ...`, or `not Trait [else ...]`.
    """

    var trait_expr: ExprId
    var is_negated: Bool
    var where_cond: ExprId
    var else_msg_expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstAccessSpec(Copyable, Deinitable, ImplicitlyCopyable):
    """One `__accesses(...)` specifier: `none|imm|mut <origin path expr>`.

    `kind` uses `AccessPerm` rank codes (`0=none, 1=imm, 2=mut`). `origin_expr` is
    the primary-precedence path expression (`p.x`, `self.origin`, `Self.o`).
    """

    var kind: UInt8
    var origin_expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstFnSignature(Copyable, Deinitable, ImplicitlyCopyable):
    """Function declaration, function type, or lambda signature.

    `abi_expr` holds the raw `abi(<expr>)` operand (`abi(.c)`, `abi("C")`);
    `abi_sym` stays the legacy normalized calling-convention name (`"C"`).
    `nested_origin_access` is 0 (unrestricted), 1 (read-only) or 2
    (read-none) from `__accesses("__unsafe_nested_origins_read_{only,none}")`
    and `access_specs` is a `SliceSpan[AstAccessSpec]` of refined specifiers.
    """

    var params: SliceSpan
    var args: SliceSpan
    var captures: SliceSpan
    var has_capture_list: Bool
    var default_capture: AstCaptureConv
    var is_async: Bool
    var is_unprefixed_async: Bool
    var is_raising: Bool
    var error_type: ExprId
    var is_thin: Bool
    var abi_sym: UInt32
    var origin_set_expr: ExprId
    var return_type: ExprId
    var where_clauses: SliceSpan
    var span: FileSpan
    var abi_expr: ExprId
    var nested_origin_access: UInt8
    var access_specs: SliceSpan


@fieldwise_init
struct AstCallArg(Copyable, Deinitable, ImplicitlyCopyable):
    """Argument in a call `(a, k=v, *xs, **kw)` or subscript `[T, k=V, ...]`."""

    var value: ExprId
    var keyword_sym: UInt32
    var unpack_style: AstArgUnpackStyle
    var span: FileSpan
    var keyword_span: LocalSpan


@fieldwise_init
struct AstDictEntry(Copyable, Deinitable, ImplicitlyCopyable):
    """Entry inside `{...}`: `{k: v}`, `{**d}`, `{field = val}`, or `{elem}`."""

    var key: ExprId
    var value: ExprId
    var is_kw_field: Bool
    var is_unpack: Bool
    var span: FileSpan


@fieldwise_init
struct AstCompClause(Copyable, Deinitable, ImplicitlyCopyable):
    """Comprehension clause (`for target in expr` or `if cond`)."""

    var is_for: Bool
    var target: ExprId
    var expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstInterpPart(Copyable, Deinitable, ImplicitlyCopyable):
    """Segment inside a t-string or f-string: literal text or `{expr}`."""

    var is_expr: Bool
    var literal_sym: UInt32
    var expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstCondClause(Copyable, Deinitable, ImplicitlyCopyable):
    """Conditional clause in semicolon multi-clause headers: `expr` or `case P = expr`.
    """

    var is_pattern: Bool
    var pattern: ExprId
    var expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstIfArm(Copyable, Deinitable, ImplicitlyCopyable):
    """Single `if` / `elif` arm with semicolon-separated `AstCondClause` list.
    """

    var clauses: SliceSpan
    var body: SliceSpan
    var kw_span: FileSpan


@fieldwise_init
struct AstMatchCase(Copyable, Deinitable, ImplicitlyCopyable):
    """Single `case pattern [if guard]: body` arm in `match` / `comptime match`.
    """

    var pattern: ExprId
    var guard_expr: ExprId
    var body: SliceSpan
    var span: FileSpan


enum ExceptClauseKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Syntactic classification of an `except` clause header."""

    case catch_all_bare  # `except:`
    case catch_all_bind  # `except as e:`
    case typed  # `except T as e:` or explicit non-ident `except T:`
    case legacy_ident  # `except x:` (sema resolves type vs legacy binding)


@fieldwise_init
struct AstExceptClause(Copyable, Deinitable, ImplicitlyCopyable):
    """Single `except [Type] [as name] | except name: body` clause.

    - `catch_all_bare`: `except:` (`type_expr=INVALID`, `target_expr=INVALID`).
    - `catch_all_bind`: `except as e:` (`type_expr=INVALID`, `target_expr=e`).
    - `typed`: `except T as e:` (`type_expr=T`, `target_expr=e`) or
      non-identifier `except pkg.T:` / `except T[Int]:` (`type_expr=T`,
      `target_expr=INVALID`).
    - `legacy_ident`: `except x:` (`type_expr=INVALID`, `target_expr=x`),
      resolved in Phase 3 as a typed handler (if `x` names a type) or a legacy
      catch-all binding.
    """

    var kind: ExceptClauseKind
    var target_expr: ExprId
    var body: SliceSpan
    var span: FileSpan
    var type_expr: ExprId


@fieldwise_init
struct AstWithItem(Copyable, Deinitable, ImplicitlyCopyable):
    """Single `expr [as target]` item in a `with` statement."""

    var context_expr: ExprId
    var target_expr: ExprId
    var span: FileSpan


@fieldwise_init
struct AstImportItem(Copyable, Deinitable, ImplicitlyCopyable):
    """Single imported module or symbol binding."""

    var relative_dots: UInt16
    var module_path: SliceSpan
    var name_sym: UInt32
    var as_sym: UInt32
    var is_wildcard: Bool
    var span: FileSpan
    var segment_spans: SliceSpan
    var name_span: LocalSpan
    var as_span: LocalSpan


@fieldwise_init
struct AstDefDecl(Copyable, Deinitable, ImplicitlyCopyable):
    """Function or method declaration payload."""

    var decorators: SliceSpan
    var name_sym: UInt32
    var sig: AstFnSignature
    var body: SliceSpan
    var docstring_sym: UInt32
    var is_removed_fn_kw: Bool
    var span: FileSpan
    var kw_span: LocalSpan
    var name_span: LocalSpan


@fieldwise_init
struct AstTypeDecl(Copyable, Deinitable, ImplicitlyCopyable):
    """Struct, __enum, __union, trait, or __extension declaration payload."""

    var kind: AstTypeDeclKind
    var decorators: SliceSpan
    var name_sym: UInt32
    var target_expr: ExprId  # Used by __extension target type
    var params: SliceSpan
    var conformances: SliceSpan
    var where_clauses: SliceSpan
    var body: SliceSpan
    var docstring_sym: UInt32
    var span: FileSpan
    var kw_span: LocalSpan
    var name_span: LocalSpan


@fieldwise_init
struct AstComptimeDecl(Copyable, Deinitable, ImplicitlyCopyable):
    """Compile-time declaration: `comptime X[...]: T where ... = val` or destructuring.
    """

    var decorators: SliceSpan
    var name_sym: UInt32
    var target_expr: ExprId
    var params: SliceSpan
    var type_ann: ExprId
    var where_clauses: SliceSpan
    var init_expr: ExprId
    var docstring_sym: UInt32
    var span: FileSpan
    var kw_span: LocalSpan
    var name_span: LocalSpan


@fieldwise_init
struct AstChainedCmpOp(Copyable, Deinitable, ImplicitlyCopyable):
    """Operator entry inside a chained comparison (`a < b < c`)."""

    var op: AstBinaryOp
    var op_span: FileSpan


union ExprKind(Equatable, Hashable, ImplicitlyCopyable):
    """All expression variants in Mojo 1.3.*."""

    case int_lit(UInt64, Bool, UInt32)  # val, overflow, text_sym
    case float_lit(UInt32)  # text_sym
    case bool_lit(Bool)
    case none_lit()
    case self_type_lit()
    case discard_lit()  # `_`
    case ellipsis_lit()  # `...`
    case string_lit(SliceSpan, Bool)  # syms in _sym_pool, is_bytes
    case tstring_lit(SliceSpan, Bool)  # SliceSpan[AstInterpPart], is_fstring
    case decl_ref(UInt32, Bool)  # sym, is_escaped

    case paren(ExprId)  # Explicit ParenExpr node preserving (...) span
    case tuple_lit(SliceSpan)  # SliceSpan[ExprId]
    case list_lit(SliceSpan)  # SliceSpan[ExprId]
    case dict_lit(SliceSpan)  # SliceSpan[AstDictEntry]
    case set_init_lit(SliceSpan)  # SliceSpan[AstDictEntry]
    case slice_lit(ExprId, ExprId, ExprId)  # start, stop, step
    case list_comp(ExprId, SliceSpan)  # elem, SliceSpan[AstCompClause]
    case set_comp(ExprId, SliceSpan)  # elem, SliceSpan[AstCompClause]
    case dict_comp(
        ExprId, ExprId, SliceSpan
    )  # key, val, SliceSpan[AstCompClause]
    case attr_ref(ExprId, UInt32, Bool)  # base, member_sym, is_escaped
    case inferred_attr_ref(UInt32, Bool)  # member_sym, is_escaped
    case call(ExprId, SliceSpan)  # callee, SliceSpan[AstCallArg]
    case subscript(ExprId, SliceSpan)  # base, SliceSpan[AstCallArg]

    case unary_op(AstUnaryOp, ExprId)
    case binary_op(AstBinaryOp, ExprId, ExprId)
    case chained_cmp(
        SliceSpan, SliceSpan
    )  # operands[ExprId], ops[AstChainedCmpOp]
    case if_else(ExprId, ExprId, ExprId)

    case fn_type(UInt32)  # index into _fn_sig_pool
    case generator_type(SliceSpan, ExprId)  # SliceSpan[AstParamSpec], body_type
    case lambda_expr(UInt32, ExprId)  # fn_sig_idx, body_expr
    case magic_call(AstMagicKind, SliceSpan)  # SliceSpan[AstCallArg]

    case error_expr(DiagId)  # Rule E1: requires valid DiagId


@fieldwise_init
struct ExprNode(Copyable, Deinitable, ImplicitlyCopyable):
    """Expression AST node with exact source FileSpan."""

    var kind: ExprKind
    var span: FileSpan


union StmtKind(Equatable, Hashable, ImplicitlyCopyable):
    """All statement and declaration variants in Mojo 1.3.*."""

    case def_decl(UInt32)  # idx in _def_decl_pool
    case type_decl(UInt32)  # idx in _type_decl_pool
    case enum_case_decl(
        UInt32, SliceSpan, Bool, UInt32
    )  # name_sym, payload_types, has_parens, doc_sym
    case comptime_decl(UInt32)  # idx in _comptime_decl_pool
    case var_decl(
        SliceSpan, ExprId, ExprId, ExprId, Bool
    )  # decorators, target, type_ann, init, is_ref
    case import_stmt(
        SliceSpan, SliceSpan, Bool
    )  # decorators, SliceSpan[AstImportItem], is_from
    case mlir_region_decl(
        UInt32, SliceSpan, SliceSpan
    )  # name_sym, args[AstCallArg], body[StmtId]

    case if_stmt(
        SliceSpan, SliceSpan, Bool
    )  # arms[AstIfArm], else_body[StmtId], is_comptime
    case guard_stmt(
        SliceSpan, SliceSpan, Bool
    )  # clauses[AstCondClause], else_body[StmtId], is_comptime
    case match_stmt(
        ExprId, SliceSpan, Bool
    )  # subject, cases[AstMatchCase], is_comptime
    case for_stmt(
        ExprId, ExprId, SliceSpan, SliceSpan, Bool
    )  # target, iter, body, else_body, is_comptime
    case while_stmt(
        SliceSpan, SliceSpan, SliceSpan
    )  # clauses[AstCondClause], body, else_body
    case try_stmt(
        SliceSpan, SliceSpan, SliceSpan, SliceSpan
    )  # body, excepts, else_body, finally_body
    case with_stmt(SliceSpan, SliceSpan)  # items[AstWithItem], body

    case return_stmt(ExprId)
    case raise_stmt(ExprId)
    case assert_stmt(ExprId, ExprId, Bool)  # cond, msg, is_comptime
    case pass_stmt()
    case ellipsis_stmt()
    case break_stmt()
    case continue_stmt()
    case del_stmt(ExprId)
    case yield_stmt(ExprId)
    case global_stmt(SliceSpan)  # SliceSpan[UInt32] in _sym_pool
    case nonlocal_stmt(SliceSpan)  # SliceSpan[UInt32] in _sym_pool
    case expr_stmt(ExprId)

    case error_stmt(DiagId)  # Rule E1: requires valid DiagId


@fieldwise_init
struct StmtNode(Copyable, Deinitable, ImplicitlyCopyable):
    """Statement AST node with exact source FileSpan."""

    var kind: StmtKind
    var span: FileSpan


struct FileAstArena(Movable):
    """Per-file arena owning all AST expression/statement nodes and flat slice pools.
    """

    var file_id: FileId
    var module_stmts: SliceSpan
    var has_errors: Bool
    var has_internal_error: Bool
    var cancelled: Bool

    var exprs: IdArena[ExprNode]
    var stmts: IdArena[StmtNode]

    var _expr_id_pool: List[ExprId]
    var _stmt_id_pool: List[StmtId]
    var _sym_pool: List[UInt32]
    var _param_pool: List[AstParamSpec]
    var _capture_pool: List[AstCaptureItem]
    var _constraint_pool: List[AstConstraint]
    var _conformance_pool: List[AstConformanceSpec]
    var _fn_sig_pool: List[AstFnSignature]
    var _call_arg_pool: List[AstCallArg]
    var _dict_entry_pool: List[AstDictEntry]
    var _comp_clause_pool: List[AstCompClause]
    var _interp_part_pool: List[AstInterpPart]
    var _cond_clause_pool: List[AstCondClause]
    var _if_arm_pool: List[AstIfArm]
    var _match_case_pool: List[AstMatchCase]
    var _except_pool: List[AstExceptClause]
    var _with_item_pool: List[AstWithItem]
    var _import_item_pool: List[AstImportItem]
    var _def_decl_pool: List[AstDefDecl]
    var _type_decl_pool: List[AstTypeDecl]
    var _comptime_decl_pool: List[AstComptimeDecl]
    var _cmp_op_pool: List[AstChainedCmpOp]
    var _access_spec_pool: List[AstAccessSpec]
    var _local_span_pool: List[LocalSpan]
    var _attr_spans: Dict[UInt32, AttrSpanMeta]
    var _call_delims: Dict[UInt32, CallDelimMeta]
    var _stmt_decl_sub_spans: Dict[UInt32, DeclSubSpans]
    var _partial_expr_diags: Dict[UInt32, DiagId]

    def __init__(out self, file_id: FileId):
        self.file_id = file_id
        self.module_stmts = SliceSpan.EMPTY
        self.has_errors = False
        self.has_internal_error = False
        self.cancelled = False
        self.exprs = IdArena[ExprNode]()
        self.stmts = IdArena[StmtNode]()
        self._expr_id_pool = List[ExprId]()
        self._stmt_id_pool = List[StmtId]()
        self._sym_pool = List[UInt32]()
        self._param_pool = List[AstParamSpec]()
        self._capture_pool = List[AstCaptureItem]()
        self._constraint_pool = List[AstConstraint]()
        self._conformance_pool = List[AstConformanceSpec]()
        self._fn_sig_pool = List[AstFnSignature]()
        self._call_arg_pool = List[AstCallArg]()
        self._dict_entry_pool = List[AstDictEntry]()
        self._comp_clause_pool = List[AstCompClause]()
        self._interp_part_pool = List[AstInterpPart]()
        self._cond_clause_pool = List[AstCondClause]()
        self._if_arm_pool = List[AstIfArm]()
        self._match_case_pool = List[AstMatchCase]()
        self._except_pool = List[AstExceptClause]()
        self._with_item_pool = List[AstWithItem]()
        self._import_item_pool = List[AstImportItem]()
        self._def_decl_pool = List[AstDefDecl]()
        self._type_decl_pool = List[AstTypeDecl]()
        self._comptime_decl_pool = List[AstComptimeDecl]()
        self._cmp_op_pool = List[AstChainedCmpOp]()
        self._access_spec_pool = List[AstAccessSpec]()
        self._local_span_pool = List[LocalSpan]()
        self._attr_spans = Dict[UInt32, AttrSpanMeta]()
        self._call_delims = Dict[UInt32, CallDelimMeta]()
        self._stmt_decl_sub_spans = Dict[UInt32, DeclSubSpans]()
        self._partial_expr_diags = Dict[UInt32, DiagId]()

    def alloc_expr(mut self, kind: ExprKind, span: FileSpan) -> ExprId:
        return ExprId(self.exprs.push(ExprNode(kind=kind, span=span)))

    def alloc_stmt(mut self, kind: StmtKind, span: FileSpan) -> StmtId:
        return StmtId(self.stmts.push(StmtNode(kind=kind, span=span)))

    def make_error_expr(mut self, diag_id: DiagId, span: FileSpan) -> ExprId:
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort("Rule E1 violation: error_expr requires a valid DiagId")
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        self.has_errors = True
        return self.alloc_expr(ExprKind.error_expr(eff_diag), span)

    def make_error_stmt(mut self, diag_id: DiagId, span: FileSpan) -> StmtId:
        var eff_diag = diag_id
        if not eff_diag.is_valid():
            comptime if get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
                abort("Rule E1 violation: error_stmt requires a valid DiagId")
            else:
                self.has_internal_error = True
                eff_diag = DiagId.INTERNAL_FALLBACK
        self.has_errors = True
        return self.alloc_stmt(StmtKind.error_stmt(eff_diag), span)

    def get_expr(
        ref self, id: ExprId
    ) -> ref[
        List[ExprNode]._InteriorOrigin[origin_of(self.exprs._nodes)]
    ] ExprNode:
        return self.exprs.get(id.raw)

    def get_stmt(
        ref self, id: StmtId
    ) -> ref[
        List[StmtNode]._InteriorOrigin[origin_of(self.stmts._nodes)]
    ] StmtNode:
        return self.stmts.get(id.raw)

    def expr_kind(self, id: ExprId) -> ExprKind __accesses(imm self.exprs):
        return self.exprs.get(id.raw).kind

    def expr_span(self, id: ExprId) -> FileSpan __accesses(imm self.exprs):
        return self.exprs.get(id.raw).span

    def stmt_span(self, id: StmtId) -> FileSpan:
        return self.stmts.get(id.raw).span

    def unwrap_parens(self, eid: ExprId) -> ExprId:
        var cur = eid
        var steps = 0
        var max_steps = len(self.exprs)
        while (
            cur.is_valid()
            and Int(cur.raw) < len(self.exprs)
            and steps <= max_steps
        ):
            if case .paren(inner) = self.exprs.get(cur.raw).kind:
                cur = inner
                steps += 1
            else:
                break
        return cur

    def total_nodes(self) -> Int:
        return len(self.exprs) + len(self.stmts)

    def push_expr_ids(mut self, items: List[ExprId]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._expr_id_pool))
        for i in range(len(items)):
            self._expr_id_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_stmt_ids(mut self, items: List[StmtId]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._stmt_id_pool))
        for i in range(len(items)):
            self._stmt_id_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_syms(mut self, items: List[UInt32]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._sym_pool))
        for i in range(len(items)):
            self._sym_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_params(mut self, items: List[AstParamSpec]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._param_pool))
        for i in range(len(items)):
            self._param_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_captures(mut self, items: List[AstCaptureItem]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._capture_pool))
        for i in range(len(items)):
            self._capture_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_constraints(mut self, items: List[AstConstraint]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._constraint_pool))
        for i in range(len(items)):
            self._constraint_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_conformances(
        mut self, items: List[AstConformanceSpec]
    ) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._conformance_pool))
        for i in range(len(items)):
            self._conformance_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_fn_sig(mut self, sig: AstFnSignature) -> UInt32:
        var idx = UInt32(len(self._fn_sig_pool))
        self._fn_sig_pool.append(sig)
        return idx

    def push_call_args(mut self, items: List[AstCallArg]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._call_arg_pool))
        for i in range(len(items)):
            self._call_arg_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_dict_entries(mut self, items: List[AstDictEntry]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._dict_entry_pool))
        for i in range(len(items)):
            self._dict_entry_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_comp_clauses(mut self, items: List[AstCompClause]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._comp_clause_pool))
        for i in range(len(items)):
            self._comp_clause_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_interp_parts(mut self, items: List[AstInterpPart]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._interp_part_pool))
        for i in range(len(items)):
            self._interp_part_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_cond_clauses(mut self, items: List[AstCondClause]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._cond_clause_pool))
        for i in range(len(items)):
            self._cond_clause_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_if_arms(mut self, items: List[AstIfArm]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._if_arm_pool))
        for i in range(len(items)):
            self._if_arm_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_match_cases(mut self, items: List[AstMatchCase]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._match_case_pool))
        for i in range(len(items)):
            self._match_case_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_except_clauses(
        mut self, items: List[AstExceptClause]
    ) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._except_pool))
        for i in range(len(items)):
            self._except_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_with_items(mut self, items: List[AstWithItem]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._with_item_pool))
        for i in range(len(items)):
            self._with_item_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_import_items(mut self, items: List[AstImportItem]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._import_item_pool))
        for i in range(len(items)):
            self._import_item_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def push_def_decl(mut self, decl: AstDefDecl) -> UInt32:
        var idx = UInt32(len(self._def_decl_pool))
        self._def_decl_pool.append(decl)
        return idx

    def push_type_decl(mut self, decl: AstTypeDecl) -> UInt32:
        var idx = UInt32(len(self._type_decl_pool))
        self._type_decl_pool.append(decl)
        return idx

    def push_comptime_decl(mut self, decl: AstComptimeDecl) -> UInt32:
        var idx = UInt32(len(self._comptime_decl_pool))
        self._comptime_decl_pool.append(decl)
        return idx

    def push_cmp_ops(mut self, items: List[AstChainedCmpOp]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._cmp_op_pool))
        for i in range(len(items)):
            self._cmp_op_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def view_expr_ids(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        ExprId, List[ExprId]._InteriorOrigin[origin_of(self._expr_id_pool)]
    ]:
        return span.view(ImmSpan(self._expr_id_pool))

    def view_stmt_ids(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        StmtId, List[StmtId]._InteriorOrigin[origin_of(self._stmt_id_pool)]
    ]:
        return span.view(ImmSpan(self._stmt_id_pool))

    def view_syms(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        UInt32, List[UInt32]._InteriorOrigin[origin_of(self._sym_pool)]
    ]:
        return span.view(ImmSpan(self._sym_pool))

    def view_params(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstParamSpec,
        List[AstParamSpec]._InteriorOrigin[origin_of(self._param_pool)],
    ]:
        return span.view(ImmSpan(self._param_pool))

    def view_captures(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstCaptureItem,
        List[AstCaptureItem]._InteriorOrigin[origin_of(self._capture_pool)],
    ]:
        return span.view(ImmSpan(self._capture_pool))

    def view_constraints(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstConstraint,
        List[AstConstraint]._InteriorOrigin[origin_of(self._constraint_pool)],
    ]:
        return span.view(ImmSpan(self._constraint_pool))

    def view_conformances(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstConformanceSpec,
        List[AstConformanceSpec]._InteriorOrigin[
            origin_of(self._conformance_pool)
        ],
    ]:
        return span.view(ImmSpan(self._conformance_pool))

    def view_call_args(
        self, span: SliceSpan
    ) -> ImmSpan[
        AstCallArg,
        List[AstCallArg]._InteriorOrigin[origin_of(self._call_arg_pool)],
    ] __accesses(imm self._call_arg_pool):
        return span.view(ImmSpan(self._call_arg_pool))

    def view_dict_entries(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstDictEntry,
        List[AstDictEntry]._InteriorOrigin[origin_of(self._dict_entry_pool)],
    ]:
        return span.view(ImmSpan(self._dict_entry_pool))

    def view_comp_clauses(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstCompClause,
        List[AstCompClause]._InteriorOrigin[origin_of(self._comp_clause_pool)],
    ]:
        return span.view(ImmSpan(self._comp_clause_pool))

    def view_interp_parts(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstInterpPart,
        List[AstInterpPart]._InteriorOrigin[origin_of(self._interp_part_pool)],
    ]:
        return span.view(ImmSpan(self._interp_part_pool))

    def view_cond_clauses(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstCondClause,
        List[AstCondClause]._InteriorOrigin[origin_of(self._cond_clause_pool)],
    ]:
        return span.view(ImmSpan(self._cond_clause_pool))

    def view_if_arms(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstIfArm,
        List[AstIfArm]._InteriorOrigin[origin_of(self._if_arm_pool)],
    ]:
        return span.view(ImmSpan(self._if_arm_pool))

    def view_match_cases(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstMatchCase,
        List[AstMatchCase]._InteriorOrigin[origin_of(self._match_case_pool)],
    ]:
        return span.view(ImmSpan(self._match_case_pool))

    def view_excepts(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstExceptClause,
        List[AstExceptClause]._InteriorOrigin[origin_of(self._except_pool)],
    ]:
        return span.view(ImmSpan(self._except_pool))

    def view_with_items(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstWithItem,
        List[AstWithItem]._InteriorOrigin[origin_of(self._with_item_pool)],
    ]:
        return span.view(ImmSpan(self._with_item_pool))

    def view_import_items(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstImportItem,
        List[AstImportItem]._InteriorOrigin[origin_of(self._import_item_pool)],
    ]:
        return span.view(ImmSpan(self._import_item_pool))

    def view_cmp_ops(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstChainedCmpOp,
        List[AstChainedCmpOp]._InteriorOrigin[origin_of(self._cmp_op_pool)],
    ]:
        return span.view(ImmSpan(self._cmp_op_pool))

    def push_access_specs(mut self, items: List[AstAccessSpec]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._access_spec_pool))
        for i in range(len(items)):
            self._access_spec_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def view_access_specs(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        AstAccessSpec,
        List[AstAccessSpec]._InteriorOrigin[origin_of(self._access_spec_pool)],
    ]:
        return span.view(ImmSpan(self._access_spec_pool))

    def get_fn_sig(
        ref self, idx: UInt32
    ) -> ref[
        List[AstFnSignature]._InteriorOrigin[origin_of(self._fn_sig_pool)]
    ] AstFnSignature:
        return self._fn_sig_pool[Int(idx)]

    def get_def_decl(
        ref self, idx: UInt32
    ) -> ref[
        List[AstDefDecl]._InteriorOrigin[origin_of(self._def_decl_pool)]
    ] AstDefDecl:
        return self._def_decl_pool[Int(idx)]

    def get_type_decl(
        ref self, idx: UInt32
    ) -> ref[
        List[AstTypeDecl]._InteriorOrigin[origin_of(self._type_decl_pool)]
    ] AstTypeDecl:
        return self._type_decl_pool[Int(idx)]

    def get_comptime_decl(
        ref self, idx: UInt32
    ) -> ref[
        List[AstComptimeDecl]._InteriorOrigin[
            origin_of(self._comptime_decl_pool)
        ]
    ] AstComptimeDecl:
        return self._comptime_decl_pool[Int(idx)]

    def push_local_spans(mut self, items: List[LocalSpan]) -> SliceSpan:
        if len(items) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._local_span_pool))
        for i in range(len(items)):
            self._local_span_pool.append(items[i])
        return SliceSpan(start, UInt32(len(items)))

    def view_local_spans(
        ref self, span: SliceSpan
    ) -> ImmSpan[
        LocalSpan,
        List[LocalSpan]._InteriorOrigin[origin_of(self._local_span_pool)],
    ]:
        return span.view(ImmSpan(self._local_span_pool))

    def set_attr_span_meta(mut self, eid: ExprId, meta: AttrSpanMeta):
        if eid.is_valid():
            self._attr_spans[eid.raw] = meta

    def get_attr_span_meta(self, eid: ExprId) -> AttrSpanMeta:
        if not eid.is_valid():
            return AttrSpanMeta.INVALID
        return self._attr_spans.find(eid.raw).or_else(AttrSpanMeta.INVALID)

    def attr_dot_byte(self, eid: ExprId) -> UInt32:
        return self.get_attr_span_meta(eid).dot_byte

    def attr_member_span(self, eid: ExprId) -> LocalSpan:
        return self.get_attr_span_meta(eid).member_span

    def set_call_delim_meta(mut self, eid: ExprId, meta: CallDelimMeta):
        if eid.is_valid():
            self._call_delims[eid.raw] = meta

    def get_call_delim_meta(self, eid: ExprId) -> CallDelimMeta:
        if not eid.is_valid():
            return CallDelimMeta.INVALID
        return self._call_delims.find(eid.raw).or_else(CallDelimMeta.INVALID)

    def set_stmt_sub_spans(
        mut self, sid: StmtId, kw_span: LocalSpan, name_span: LocalSpan
    ):
        if sid.is_valid():
            self._stmt_decl_sub_spans[sid.raw] = DeclSubSpans(
                kw_span=kw_span, name_span=name_span
            )

    def stmt_sub_spans(self, sid: StmtId) -> DeclSubSpans:
        if not sid.is_valid() or Int(sid.raw) >= len(self.stmts):
            return DeclSubSpans.EMPTY
        match self.stmts.get(sid.raw).kind:
            case .def_decl(idx):
                ref d = self._def_decl_pool[Int(idx)]
                return DeclSubSpans(d.kw_span, d.name_span)
            case .type_decl(idx):
                ref d = self._type_decl_pool[Int(idx)]
                return DeclSubSpans(d.kw_span, d.name_span)
            case .comptime_decl(idx):
                ref d = self._comptime_decl_pool[Int(idx)]
                return DeclSubSpans(d.kw_span, d.name_span)
            case _:
                return self._stmt_decl_sub_spans.find(sid.raw).or_else(
                    DeclSubSpans.EMPTY
                )

    def stmt_kw_span(self, sid: StmtId) -> LocalSpan:
        return self.stmt_sub_spans(sid).kw_span

    def stmt_name_span(self, sid: StmtId) -> LocalSpan:
        return self.stmt_sub_spans(sid).name_span

    def set_partial_expr_diag(mut self, eid: ExprId, diag_id: DiagId):
        if eid.is_valid() and diag_id.is_valid():
            self._partial_expr_diags[eid.raw] = diag_id

    def partial_expr_diag(self, eid: ExprId) -> DiagId:
        if not eid.is_valid():
            return DiagId.INVALID
        return self._partial_expr_diags.find(eid.raw).or_else(DiagId.INVALID)

    def is_partial_expr(self, eid: ExprId) -> Bool:
        return self.partial_expr_diag(eid).is_valid()


def _push_fn_sig_exprs(
    ast: FileAstArena, sig: AstFnSignature, mut work: List[ExprId]
):
    var params = ast.view_params(sig.params)
    for i in range(len(params)):
        work.append(params[i].ref_origin_expr)
        work.append(params[i].type_expr)
        work.append(params[i].default_expr)
    var args = ast.view_params(sig.args)
    for i in range(len(args)):
        work.append(args[i].ref_origin_expr)
        work.append(args[i].type_expr)
        work.append(args[i].default_expr)
    work.append(sig.error_type)
    work.append(sig.origin_set_expr)
    work.append(sig.return_type)
    work.append(sig.abi_expr)
    var wheres = ast.view_constraints(sig.where_clauses)
    for i in range(len(wheres)):
        work.append(wheres[i].condition)
        work.append(wheres[i].else_msg_expr)
    var accs = ast.view_access_specs(sig.access_specs)
    for i in range(len(accs)):
        work.append(accs[i].origin_expr)


@inline(.never)
def _expr_worklist_has_error(ast: FileAstArena, mut work: List[ExprId]) -> Bool:
    """Iterative check for any `error_expr` or partial-recovery expr reachable from `work`.
    """
    while len(work) > 0:
        var eid = work.pop()
        if not eid.is_valid() or Int(eid.raw) >= len(ast.exprs):
            continue
        if ast.is_partial_expr(eid):
            return True
        match ast.exprs.get(eid.raw).kind:
            case .error_expr(_):
                return True
            case .paren(inner):
                work.append(inner)
            case .tuple_lit(sp) | .list_lit(sp):
                var items = ast.view_expr_ids(sp)
                for i in range(len(items)):
                    work.append(items[i])
            case .dict_lit(sp) | .set_init_lit(sp):
                var entries = ast.view_dict_entries(sp)
                for i in range(len(entries)):
                    work.append(entries[i].key)
                    work.append(entries[i].value)
            case .slice_lit(a, b, c):
                work.append(a)
                work.append(b)
                work.append(c)
            case .list_comp(e, cs) | .set_comp(e, cs):
                work.append(e)
                var clauses = ast.view_comp_clauses(cs)
                for i in range(len(clauses)):
                    work.append(clauses[i].target)
                    work.append(clauses[i].expr)
            case .dict_comp(k, v, cs):
                work.append(k)
                work.append(v)
                var clauses = ast.view_comp_clauses(cs)
                for i in range(len(clauses)):
                    work.append(clauses[i].target)
                    work.append(clauses[i].expr)
            case .attr_ref(b, _, _):
                work.append(b)
            case .call(c, args) | .subscript(c, args):
                work.append(c)
                var call_args = ast.view_call_args(args)
                for i in range(len(call_args)):
                    work.append(call_args[i].value)
            case .magic_call(_, args):
                var call_args = ast.view_call_args(args)
                for i in range(len(call_args)):
                    work.append(call_args[i].value)
            case .unary_op(_, x):
                work.append(x)
            case .binary_op(_, a, b):
                work.append(a)
                work.append(b)
            case .chained_cmp(ops, _):
                var items = ast.view_expr_ids(ops)
                for i in range(len(items)):
                    work.append(items[i])
            case .if_else(a, b, c):
                work.append(a)
                work.append(b)
                work.append(c)
            case .tstring_lit(parts, _):
                var ps = ast.view_interp_parts(parts)
                for i in range(len(ps)):
                    if ps[i].is_expr:
                        work.append(ps[i].expr)
            case .lambda_expr(sig_idx, body_e):
                work.append(body_e)
                _push_fn_sig_exprs(ast, ast.get_fn_sig(sig_idx), work)
            case .fn_type(sig_idx):
                _push_fn_sig_exprs(ast, ast.get_fn_sig(sig_idx), work)
            case .generator_type(pspan, body_t):
                work.append(body_t)
                var params = ast.view_params(pspan)
                for i in range(len(params)):
                    work.append(params[i].ref_origin_expr)
                    work.append(params[i].type_expr)
                    work.append(params[i].default_expr)
            case _:
                pass
    return False


@inline(.never)
def _stmt_has_direct_error_child(ast: FileAstArena, kind: StmtKind) -> Bool:
    """Checks whether `kind` is `error_stmt` or directly owns an expression subtree
    containing an `error_expr` / partial-recovery expression (never recursing into
    nested body `StmtId`s).
    """
    var work = List[ExprId]()
    match kind:
        case .error_stmt(_):
            return True
        case (
            .expr_stmt(e)
            | .return_stmt(e)
            | .raise_stmt(e)
            | .del_stmt(e)
            | .yield_stmt(e)
        ):
            work.append(e)
        case .assert_stmt(c, m, _):
            work.append(c)
            work.append(m)
        case .var_decl(decs, tgt, ty, init, _):
            var ds = ast.view_expr_ids(decs)
            for i in range(len(ds)):
                work.append(ds[i])
            work.append(tgt)
            work.append(ty)
            work.append(init)
        case .comptime_decl(idx):
            ref d = ast.get_comptime_decl(idx)
            var ds = ast.view_expr_ids(d.decorators)
            for i in range(len(ds)):
                work.append(ds[i])
            work.append(d.target_expr)
            var ps = ast.view_params(d.params)
            for i in range(len(ps)):
                work.append(ps[i].ref_origin_expr)
                work.append(ps[i].type_expr)
                work.append(ps[i].default_expr)
            work.append(d.type_ann)
            var ws = ast.view_constraints(d.where_clauses)
            for i in range(len(ws)):
                work.append(ws[i].condition)
                work.append(ws[i].else_msg_expr)
            work.append(d.init_expr)
        case .def_decl(idx):
            ref d = ast.get_def_decl(idx)
            var ds = ast.view_expr_ids(d.decorators)
            for i in range(len(ds)):
                work.append(ds[i])
            _push_fn_sig_exprs(ast, d.sig, work)
        case .type_decl(idx):
            ref d = ast.get_type_decl(idx)
            var ds = ast.view_expr_ids(d.decorators)
            for i in range(len(ds)):
                work.append(ds[i])
            work.append(d.target_expr)
            var ps = ast.view_params(d.params)
            for i in range(len(ps)):
                work.append(ps[i].ref_origin_expr)
                work.append(ps[i].type_expr)
                work.append(ps[i].default_expr)
            var cs = ast.view_conformances(d.conformances)
            for i in range(len(cs)):
                work.append(cs[i].trait_expr)
                work.append(cs[i].where_cond)
                work.append(cs[i].else_msg_expr)
            var ws = ast.view_constraints(d.where_clauses)
            for i in range(len(ws)):
                work.append(ws[i].condition)
                work.append(ws[i].else_msg_expr)
        case .enum_case_decl(_, payloads, _, _):
            var ps = ast.view_expr_ids(payloads)
            for i in range(len(ps)):
                work.append(ps[i])
        case .if_stmt(arms, _, _):
            var ar = ast.view_if_arms(arms)
            for i in range(len(ar)):
                var cls = ast.view_cond_clauses(ar[i].clauses)
                for j in range(len(cls)):
                    work.append(cls[j].pattern)
                    work.append(cls[j].expr)
        case .guard_stmt(clauses, _, _) | .while_stmt(clauses, _, _):
            var cls = ast.view_cond_clauses(clauses)
            for j in range(len(cls)):
                work.append(cls[j].pattern)
                work.append(cls[j].expr)
        case .match_stmt(subj, cases, _):
            work.append(subj)
            var cs = ast.view_match_cases(cases)
            for i in range(len(cs)):
                work.append(cs[i].pattern)
                work.append(cs[i].guard_expr)
        case .for_stmt(tgt, it, _, _, _):
            work.append(tgt)
            work.append(it)
        case .try_stmt(_, excepts, _, _):
            var exs = ast.view_excepts(excepts)
            for i in range(len(exs)):
                work.append(exs[i].type_expr)
                work.append(exs[i].target_expr)
        case .with_stmt(items, _):
            var ws = ast.view_with_items(items)
            for i in range(len(ws)):
                work.append(ws[i].context_expr)
                work.append(ws[i].target_expr)
        case .mlir_region_decl(_, args, _):
            var cas = ast.view_call_args(args)
            for i in range(len(cas)):
                work.append(cas[i].value)
        case .import_stmt(decs, _, _):
            var ds = ast.view_expr_ids(decs)
            for i in range(len(ds)):
                work.append(ds[i])
        case _:
            return False
    return _expr_worklist_has_error(ast, work)


def collect_stmt_error_ranges(ast: FileAstArena, mut out: List[StmtErrorRange]):
    """Populates `out` with `StmtErrorRange` entries for every statement in `ast`.
    """
    var n = len(ast.stmts)
    for i in range(n):
        ref node = ast.stmts.get(UInt32(i))
        if not node.span.file.is_valid():
            continue
        var has_err = _stmt_has_direct_error_child(ast, node.kind)
        out.append(
            StmtErrorRange(
                file_id=node.span.file,
                stmt_start=node.span.start_byte,
                stmt_end=node.span.end_byte,
                has_error_child=has_err,
            )
        )
