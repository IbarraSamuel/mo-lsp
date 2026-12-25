"""Per-body typed AST side tables, local bindings, references, and CoreIR container.

Layer: `mo_v4.sema_expr` (depends on `base`, `syntax`, `vfs`, `query_db`,
`core_ir`, `mojoc_base`, `resolve`, `sig`, `sema_infer`, `sema_traits`,
`sema_overload`).

All expression, binding, reference, and CoreIR spans inside `TypedBody` are
stored relative to `anchor_offset` so edits outside this item do not shift or
invalidate cached body analysis results.

# upstream: Mojo/lib/MojoParser/IREmitter.h
# upstream: Mojo/lib/MojoParser/ExprNodes.h
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import (
    DeclId,
    DiagFixIt,
    DiagId,
    DiagNote,
    Diagnostic,
    FileId,
    FileLineIndex,
    IndeterminateReason,
    Severity,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    BlockId,
    CoreModule,
    CoreOp,
    CoreTypeKind,
    ERROR_TYPE_ID,
    OpId,
    OriginRef,
    RegionId,
    ValueId,
)


# ===-----------------------------------------------------------------------===#
# ExprContext (1:1 port of upstream `LIT::ExprContext`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ExprContext(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Context describing where an expression is being type-checked/emitted.

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:30 (LIT::getContextMessage)
    """

    var code: UInt8

    comptime INVALID = Self(0)
    comptime VAR_INIT = Self(1)
    comptime VAR_INIT_MATCH_BINDING = Self(2)
    comptime ASSIGNMENT = Self(3)
    comptime TYPE = Self(4)
    comptime ATTRIBUTE_REF_BASE = Self(5)
    comptime ALIAS_VALUE = Self(6)
    comptime CALL_ARG_VALUE = Self(7)
    comptime CALL_ARG_DEFAULT_VALUE = Self(8)
    comptime CALL_REF_ARG_VALUE = Self(9)
    comptime CALL_CALLEE_VALUE = Self(10)
    comptime TYPE_PARAM_VALUE = Self(11)
    comptime CALL_PARAM_VALUE = Self(12)
    comptime OPERATOR_OPERAND_VALUE = Self(13)
    comptime INPLACE_BINOP_DEST = Self(14)
    comptime TYPE_PATTERN = Self(15)
    comptime FIELD_INIT_VALUE = Self(16)
    comptime DEFAULT_ARGUMENT = Self(17)
    comptime DEFAULT_PARAM = Self(18)
    comptime BOOL_CONDITION = Self(19)
    comptime COND_EXPR = Self(20)
    comptime COMPTIME_IF_CONDITION = Self(21)
    comptime COMPTIME_FOR_SEQ = Self(22)
    comptime FOR_ITERATOR = Self(23)
    comptime WITH_CONTEXT_MGR = Self(24)
    comptime MATCH_SUBJECT = Self(25)
    comptime COMPTIME_ASSERT = Self(26)
    comptime RAISE_VALUE = Self(27)
    comptime RETURN_VALUE = Self(28)
    comptime TOP_LEVEL_STMT = Self(29)
    comptime COLLECTION_LITERAL = Self(30)
    comptime COLLECTION_COMP_ELT = Self(31)
    comptime TUPLE_ELEMENT = Self(32)
    comptime SUBSCRIPT_BASE = Self(33)
    comptime SUBSCRIPT = Self(34)
    comptime SLICE_INDEX = Self(35)
    comptime PARAMETER_LIST = Self(36)
    comptime DECORATOR = Self(37)
    comptime CLOSURE = Self(38)
    comptime REF_BINDING = Self(39)
    comptime TYPE_OF = Self(40)
    comptime CONFORMS_TO = Self(41)
    comptime YIELD_VALUE = Self(42)

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:30 (LIT::getContextMessage)
    def message(self) -> StaticString:
        var c = self.code
        if c == 1:
            return " in 'var' initializer"
        if c == 2:
            return " in match binding"
        if c == 3:
            return " in assignment"
        if c == 4:
            return " in type specification"
        if c == 5:
            return " in attribute base value"
        if c == 6:
            return " in comptime initializer"
        if c == 7:
            return " in call argument"
        if c == 8:
            return " in default call argument"
        if c == 9:
            return " in 'ref' argument"
        if c == 10:
            return " in callee"
        if c == 11:
            return " in type parameter"
        if c == 12:
            return " in call parameter"
        if c == 13:
            return " in operator argument"
        if c == 14:
            return " for in-place operator destination"
        if c == 15:
            return " in type pattern"
        if c == 16:
            return " in field initializer"
        if c == 17:
            return " in default argument"
        if c == 18:
            return " in default parameter"
        if c == 19:
            return " in boolean condition"
        if c == 20:
            return " in 'if' expression value"
        if c == 21:
            return " in 'comptime if' condition"
        if c == 22:
            return " in 'comptime for' sequence initializer"
        if c == 23:
            return " in 'for' iterator expression"
        if c == 24:
            return " in 'with' context manager"
        if c == 25:
            return " in 'match' subject"
        if c == 26:
            return " in 'comptime assert' expression"
        if c == 27:
            return " in raised value"
        if c == 28:
            return " in return value"
        if c == 29:
            return " in expression statement"
        if c == 30:
            return " in collection literal"
        if c == 31:
            return " in comprehension expression"
        if c == 32:
            return " in tuple element"
        if c == 33:
            return " in subscript base"
        if c == 34:
            return " in subscript"
        if c == 35:
            return " in slice index"
        if c == 36:
            return " in parameter list"
        if c == 37:
            return " in decorator"
        if c == 38:
            return " in internal closure formation"
        if c == 39:
            return " in 'ref' binding"
        if c == 40:
            return " in type_of"
        if c == 41:
            return " in conforms_to"
        if c == 42:
            return " in yield value"
        return ""

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.message())


# ===-----------------------------------------------------------------------===#
# Typed expression, local binding, and reference records (body-relative spans)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct TypedExprInfo(
    Copyable,
    Deinitable,
    Equatable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
):
    """Per-expression type & target table entry with body-relative byte spans.

    Matches `docs/v4/wave5_contracts.md` §4 verbatim:
    `(node_offset: UInt32, node_len: UInt32, type_id: TypeId, resolved_decl: DeclId, is_mut: Bool)`.
    """

    var node_offset: UInt32
    var node_len: UInt32
    var type_id: TypeId
    var resolved_decl: DeclId
    var is_mut: Bool


struct LocalBinding(Copyable, Movable):
    """Lexical variable, parameter, or comptime alias binding within a body."""

    var name: SymId
    var name_str: String
    var type_id: TypeId
    var type_name: String
    var decl_id: DeclId
    var is_mut: Bool
    var is_param: Bool
    var is_comptime: Bool
    var is_origin: Bool
    var decl_offset: UInt32
    var decl_len: UInt32
    var scope_depth: UInt32
    var is_indeterminate: Bool
    var is_type_value: Bool

    def __init__(
        out self,
        name: SymId,
        name_str: String,
        type_id: TypeId,
        type_name: String,
        decl_id: DeclId = DeclId.INVALID,
        is_mut: Bool = False,
        is_param: Bool = False,
        is_comptime: Bool = False,
        is_origin: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        decl_len: UInt32 = UInt32(0),
        scope_depth: UInt32 = UInt32(0),
        is_indeterminate: Bool = False,
        is_type_value: Bool = False,
    ):
        self.name = name
        self.name_str = name_str
        self.type_id = type_id
        self.type_name = type_name
        self.decl_id = decl_id
        self.is_mut = is_mut
        self.is_param = is_param
        self.is_comptime = is_comptime
        self.is_origin = is_origin
        self.decl_offset = decl_offset
        self.decl_len = decl_len
        self.scope_depth = scope_depth
        self.is_indeterminate = is_indeterminate
        self.is_type_value = is_type_value


struct BodyRef(Copyable, Movable):
    """Retained reference entry inside a checked body (body-relative span)."""

    var rel_offset: UInt32
    var length: UInt32
    var target_decl: DeclId
    var name_str: String
    var is_write: Bool
    var is_member: Bool

    def __init__(
        out self,
        rel_offset: UInt32,
        length: UInt32,
        target_decl: DeclId,
        name_str: String,
        is_write: Bool = False,
        is_member: Bool = False,
    ):
        self.rel_offset = rel_offset
        self.length = length
        self.target_decl = target_decl
        self.name_str = name_str
        self.is_write = is_write
        self.is_member = is_member



# ===-----------------------------------------------------------------------===#
# Plain lifetime & match metadata (no `mo_v4.lifetimes` import — DAG invariant)
# ===-----------------------------------------------------------------------===#

# Mirror of `mo_v4.lifetimes.init_deinit.LIFE_FLAG_*`.
comptime LIFE_FLAG_CONSUME: UInt8 = UInt8(1 << 0)
comptime LIFE_FLAG_EXPLICIT_DEINIT: UInt8 = UInt8(1 << 1)
comptime LIFE_FLAG_HAS_INIT: UInt8 = UInt8(1 << 2)
comptime LIFE_FLAG_NO_INIT: UInt8 = UInt8(1 << 3)
comptime LIFE_FLAG_DEPENDS_INDET: UInt8 = UInt8(1 << 4)
comptime LIFE_FLAG_INFINITE_LOOP: UInt8 = UInt8(1 << 5)
comptime LIFE_FLAG_TRY_HAS_FINALLY: UInt8 = UInt8(1 << 6)
comptime LIFE_FLAG_IMPLICIT_DROP: UInt8 = UInt8(1 << 7)

# Mirror of `mo_v4.lifetimes.init_deinit.DestroyMode` codes.
comptime BODY_DESTROY_TRIVIAL: UInt8 = UInt8(0)
comptime BODY_DESTROY_EXPLICIT: UInt8 = UInt8(1)
comptime BODY_DESTROY_CONDITIONAL: UInt8 = UInt8(2)
comptime BODY_DESTROY_LINEAR: UInt8 = UInt8(3)

# Mirror of `mo_v4.lifetimes.match_space.PatternSpaceKind` codes.
comptime BODY_PSPACE_CLOSED: UInt8 = UInt8(0)
comptime BODY_PSPACE_UNIT: UInt8 = UInt8(1)
comptime BODY_PSPACE_BOOL: UInt8 = UInt8(2)
comptime BODY_PSPACE_ENUM: UInt8 = UInt8(3)
comptime BODY_PSPACE_UNION: UInt8 = UInt8(4)
comptime BODY_PSPACE_STRUCT: UInt8 = UInt8(5)
comptime BODY_PSPACE_TUPLE: UInt8 = UInt8(6)
comptime BODY_PSPACE_OPEN_CTORS: UInt8 = UInt8(7)
comptime BODY_PSPACE_LITERAL_SET: UInt8 = UInt8(8)
comptime BODY_PSPACE_TOO_COMPLEX: UInt8 = UInt8(9)


struct BodyFieldMeta(Copyable, Movable):
    """Plain per-field lifetime hint stored on `BodyVarMeta`."""

    var name: String
    var destroy_mode: UInt8
    var custom_else_message: Optional[String]
    var initially_initialized: Bool
    var field_type_name: String

    def __init__(
        out self,
        name: String,
        destroy_mode: UInt8 = BODY_DESTROY_TRIVIAL,
        custom_else_message: Optional[String] = None,
        initially_initialized: Bool = False,
        field_type_name: String = "",
    ):
        self.name = name
        self.destroy_mode = destroy_mode
        self.custom_else_message = custom_else_message.copy()
        self.initially_initialized = initially_initialized
        self.field_type_name = field_type_name


struct BodyVarMeta(Copyable, Movable):
    """Plain per-variable lifetime metadata converted to `VarLifeMeta` in `engine`."""

    var name: String
    var decl_id: DeclId
    var type_name: String
    var destroy_mode: UInt8
    var custom_else_message: Optional[String]
    var deinit_methods: List[String]
    var deinit_method_has_args: List[Bool]
    var deinit_method_offsets: List[UInt32]
    var deinit_method_lens: List[UInt32]
    var fields: List[BodyFieldMeta]
    var initially_initialized: Bool
    var is_linear_obligation: Bool
    var is_conditional_deinitable: Bool
    var is_trait_bound: Bool
    var is_unnamed_target: Bool
    var is_indeterminate: Bool
    var decl_offset: UInt32
    var decl_len: UInt32

    def __init__(
        out self,
        name: String,
        decl_id: DeclId = DeclId.INVALID,
        type_name: String = "",
        destroy_mode: UInt8 = BODY_DESTROY_TRIVIAL,
        custom_else_message: Optional[String] = None,
        deinit_methods: List[String] = List[String](),
        fields: List[BodyFieldMeta] = List[BodyFieldMeta](),
        initially_initialized: Bool = False,
        is_linear_obligation: Bool = False,
        is_indeterminate: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        decl_len: UInt32 = UInt32(0),
        deinit_method_has_args: List[Bool] = List[Bool](),
        deinit_method_offsets: List[UInt32] = List[UInt32](),
        deinit_method_lens: List[UInt32] = List[UInt32](),
        is_conditional_deinitable: Bool = False,
        is_trait_bound: Bool = False,
        is_unnamed_target: Bool = False,
    ):
        self.name = name
        self.decl_id = decl_id
        self.type_name = type_name
        self.destroy_mode = destroy_mode
        self.custom_else_message = custom_else_message.copy()
        self.deinit_methods = deinit_methods.copy()
        self.deinit_method_has_args = deinit_method_has_args.copy()
        self.deinit_method_offsets = deinit_method_offsets.copy()
        self.deinit_method_lens = deinit_method_lens.copy()
        self.fields = fields.copy()
        self.initially_initialized = initially_initialized
        self.is_linear_obligation = (
            is_linear_obligation or destroy_mode == BODY_DESTROY_LINEAR
        )
        self.is_conditional_deinitable = is_conditional_deinitable
        self.is_trait_bound = is_trait_bound
        self.is_unnamed_target = is_unnamed_target
        self.is_indeterminate = is_indeterminate
        self.decl_offset = decl_offset
        self.decl_len = decl_len


struct BodyPatternSpaceHint(Copyable, Movable):
    """Flat recursive-free pattern-space node mirroring `PatternSpaceNode`."""

    var kind: UInt8
    var type_name: String
    var case_names: List[String]
    var payload_arities: List[Int]
    var field_names: List[String]
    var children: List[Int]
    var is_exhaustive: Bool

    def __init__(
        out self,
        kind: UInt8 = BODY_PSPACE_OPEN_CTORS,
        type_name: String = "",
        is_exhaustive: Bool = True,
    ):
        self.kind = kind
        self.type_name = type_name
        self.case_names = List[String]()
        self.payload_arities = List[Int]()
        self.field_names = List[String]()
        self.children = List[Int]()
        self.is_exhaustive = is_exhaustive


struct BodyMatchCaseInfo(Copyable, Movable):
    """One `case` arm collected from a `match` / `comptime match` statement."""

    var pattern_text: String
    var has_guard: Bool
    var abs_start: UInt32
    var abs_end: UInt32
    var case_indent: Int
    var body_indent: Int
    var is_same_line_body: Bool

    def __init__(
        out self,
        pattern_text: String,
        has_guard: Bool = False,
        abs_start: UInt32 = UInt32(0),
        abs_end: UInt32 = UInt32(0),
        case_indent: Int = 4,
        body_indent: Int = 8,
        is_same_line_body: Bool = False,
    ):
        self.pattern_text = pattern_text
        self.has_guard = has_guard
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.case_indent = case_indent
        self.body_indent = body_indent
        self.is_same_line_body = is_same_line_body


struct BodyMatchInfo(Copyable, Movable):
    """Plain `match` / `comptime match` exhaustiveness input recorded on `TypedBody`."""

    var abs_start: UInt32
    var abs_end: UInt32
    var match_indent: Int
    var is_comptime: Bool
    var subject_type_name: String
    var space_root: Int
    var space_nodes: List[BodyPatternSpaceHint]
    var cases: List[BodyMatchCaseInfo]
    var is_indeterminate: Bool

    def __init__(
        out self,
        abs_start: UInt32 = UInt32(0),
        abs_end: UInt32 = UInt32(0),
        match_indent: Int = 4,
        is_comptime: Bool = False,
        subject_type_name: String = "",
        space_root: Int = 0,
        var space_nodes: List[BodyPatternSpaceHint] = List[
            BodyPatternSpaceHint
        ](),
        var cases: List[BodyMatchCaseInfo] = List[BodyMatchCaseInfo](),
        is_indeterminate: Bool = False,
    ):
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.match_indent = match_indent
        self.is_comptime = is_comptime
        self.subject_type_name = subject_type_name
        self.space_root = space_root
        self.space_nodes = space_nodes^
        self.cases = cases^
        self.is_indeterminate = is_indeterminate


# ===-----------------------------------------------------------------------===#
# Side-table origin & call metadata (keeps CoreOp binary-stable)
# ===-----------------------------------------------------------------------===#


struct CallEmbeddedOrigin(Copyable, Movable):
    """Embedded origin carried by a call argument or closure capture.

    # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:359-372
    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1662-1673
    """

    var arg_idx: UInt32
    var origin: OriginRef
    var is_mut: Bool
    var is_star_unpack: Bool
    var is_capture: Bool
    var type_name: String
    var place_label: String
    var formal_origin_param: String

    def __init__(
        out self,
        arg_idx: UInt32,
        origin: OriginRef,
        is_mut: Bool,
        type_name: String = "",
        place_label: String = "",
        formal_origin_param: String = "",
        is_star_unpack: Bool = False,
        is_capture: Bool = False,
    ):
        self.arg_idx = arg_idx
        self.origin = origin
        self.is_mut = is_mut
        self.is_star_unpack = is_star_unpack
        self.is_capture = is_capture
        self.type_name = type_name
        self.place_label = place_label
        self.formal_origin_param = formal_origin_param


struct CallSiteOriginMeta(Copyable, Movable):
    """Per-`LIT_CALL` metadata for embedded origins, `*` unpacks, and ByRefResult.

    # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:337-373
    """

    var embedded: List[CallEmbeddedOrigin]
    var star_arg_indices: List[UInt32]
    var imm_reg_arg_indices: List[UInt32]
    var by_ref_result_vid: ValueId
    var by_ref_result_path: String
    var by_ref_result_origin: OriginRef
    var by_ref_result_type: String
    var is_closure_call: Bool
    var nested_origin_access: UInt8
    var mutated_self_path: String
    var mutated_self_origin: OriginRef

    def __init__(out self):
        self.embedded = List[CallEmbeddedOrigin]()
        self.star_arg_indices = List[UInt32]()
        self.imm_reg_arg_indices = List[UInt32]()
        self.by_ref_result_vid = ValueId.INVALID
        self.by_ref_result_path = String("")
        self.by_ref_result_origin = OriginRef.INVALID
        self.by_ref_result_type = String("")
        self.is_closure_call = False
        self.nested_origin_access = UInt8(0)
        self.mutated_self_path = String("")
        self.mutated_self_origin = OriginRef.INVALID

    def has_star_arg(self, arg_idx: UInt32) -> Bool:
        for i in range(len(self.star_arg_indices)):
            if self.star_arg_indices[i] == arg_idx:
                return True
        return False

    def has_imm_reg_arg(self, arg_idx: UInt32) -> Bool:
        for i in range(len(self.imm_reg_arg_indices)):
            if self.imm_reg_arg_indices[i] == arg_idx:
                return True
        return False

    def is_empty(self) -> Bool:
        return (
            len(self.embedded) == 0
            and len(self.star_arg_indices) == 0
            and len(self.imm_reg_arg_indices) == 0
            and not self.by_ref_result_vid.is_valid()
            and not self.by_ref_result_origin.is_valid()
            and self.by_ref_result_path.byte_length() == 0
            and not self.is_closure_call
            and self.nested_origin_access == UInt8(0)
            and self.mutated_self_path.byte_length() == 0
            and not self.mutated_self_origin.is_valid()
        )


struct ClosureInteriorConflict(Copyable, Movable):
    """Conflict when a closure derives an interior origin from a captured container
    while also capturing an interior reference to that same container.

    # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp:1433-1447
    """

    var abs_start: UInt32
    var abs_end: UInt32
    var message: String
    var depends_on_indeterminate: Bool

    def __init__(
        out self,
        abs_start: UInt32,
        abs_end: UInt32,
        message: String,
        depends_on_indeterminate: Bool = False,
    ):
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.message = message
        self.depends_on_indeterminate = depends_on_indeterminate


# ===-----------------------------------------------------------------------===#
# TypedBody (owns per-body CoreRegion IR + side tables + diagnostics)
# ===-----------------------------------------------------------------------===#


struct TypedBody(Copyable, Movable):
    """Result of checking one function, struct, enum, union, or module body.

    Owns its per-body `CoreModule` IR (root region `region_id`), body-relative
    `TypedExprInfo` table, local bindings, retained LSP references, diagnostics,
    lifetime/match metadata, and optional completion-point snapshot.
    """

    var file_id: FileId
    var file_path: String
    var anchor_offset: UInt32
    var body_name: String
    var fn_decl_id: DeclId
    var ir: CoreModule
    var region_id: RegionId
    var entry_block: BlockId
    var exprs: List[TypedExprInfo]
    var expr_type_names: List[String]
    var bindings: List[LocalBinding]
    var refs: List[BodyRef]
    var diagnostics: List[Diagnostic]
    var var_metas: List[BodyVarMeta]
    var match_infos: List[BodyMatchInfo]
    var access_contract_text: String
    var call_origin_metas: Dict[UInt32, CallSiteOriginMeta]
    var closure_interior_conflicts: List[ClosureInteriorConflict]
    var ref_alias_of: Dict[UInt32, String]
    var callee_contracts_text: Dict[String, String]
    var callee_nested_origin_access: Dict[String, UInt8]
    var known_origin_params: Set[String]
    var param_origin_refs: Dict[String, OriginRef]
    var suppressed_diag_count: Int
    var has_indeterminate: Bool
    var indeterminate_reason: IndeterminateReason
    var _next_diag_id: UInt32
    var _next_node_id: UInt32
    # Completion prefix-check snapshot.
    var reached_completion_cursor: Bool
    var completion_locals: List[LocalBinding]
    var completion_expected_type: TypeId
    var completion_expected_type_name: String
    var completion_context: ExprContext
    var completion_member_prefix: String
    var completion_receiver_type_name: String

    def __init__(
        out self,
        file_id: FileId = FileId.INVALID,
        file_path: String = "",
        anchor_offset: UInt32 = UInt32(0),
        body_name: String = "",
        fn_decl_id: DeclId = DeclId.INVALID,
    ):
        self.file_id = file_id
        self.file_path = file_path
        self.anchor_offset = anchor_offset
        self.body_name = body_name
        self.fn_decl_id = fn_decl_id
        self.ir = CoreModule()
        self.region_id = self.ir.new_region(parent_decl=fn_decl_id)
        self.entry_block = self.ir.new_block(self.region_id)
        self.exprs = List[TypedExprInfo]()
        self.expr_type_names = List[String]()
        self.bindings = List[LocalBinding]()
        self.refs = List[BodyRef]()
        self.diagnostics = List[Diagnostic]()
        self.var_metas = List[BodyVarMeta]()
        self.match_infos = List[BodyMatchInfo]()
        self.access_contract_text = String("")
        self.call_origin_metas = Dict[UInt32, CallSiteOriginMeta]()
        self.closure_interior_conflicts = List[ClosureInteriorConflict]()
        self.ref_alias_of = Dict[UInt32, String]()
        self.callee_contracts_text = Dict[String, String]()
        self.callee_nested_origin_access = Dict[String, UInt8]()
        self.known_origin_params = Set[String]()
        self.param_origin_refs = Dict[String, OriginRef]()
        self.suppressed_diag_count = 0
        self.has_indeterminate = False
        self.indeterminate_reason = IndeterminateReason.NONE
        self._next_diag_id = UInt32(0)
        self._next_node_id = UInt32(1)
        self.reached_completion_cursor = False
        self.completion_locals = List[LocalBinding]()
        self.completion_expected_type = TypeId.INVALID
        self.completion_expected_type_name = String("")
        self.completion_context = ExprContext.INVALID
        self.completion_member_prefix = String("")
        self.completion_receiver_type_name = String("")

    def record_call_origin_meta(
        mut self, op_id: OpId, var meta: CallSiteOriginMeta
    ):
        if op_id.is_valid() and not meta.is_empty():
            self.call_origin_metas[op_id.raw] = meta^

    def get_call_origin_meta(
        self, op_id: OpId
    ) -> Optional[CallSiteOriginMeta]:
        if not op_id.is_valid():
            return None
        if case .some(ref meta) = self.call_origin_metas.find(op_id.raw):
            return Optional(meta.copy())
        return None

    def record_ref_alias(mut self, op_id: OpId, target_path: String):
        if op_id.is_valid() and target_path.byte_length() > 0:
            self.ref_alias_of[op_id.raw] = target_path

    def get_ref_alias(self, op_id: OpId) -> String:
        if op_id.is_valid():
            if case .some(target) = self.ref_alias_of.find(op_id.raw):
                return target
        return String("")


    @always_inline
    def rel_offset(self, abs_offset: UInt32) -> UInt32:
        if abs_offset >= self.anchor_offset:
            return abs_offset - self.anchor_offset
        return UInt32(0)

    def alloc_node_id(mut self) -> UInt32:
        var id = self._next_node_id
        self._next_node_id += UInt32(1)
        return id

    def mark_indeterminate(mut self, reason: IndeterminateReason):
        if not reason.is_none():
            self.has_indeterminate = True
            if self.indeterminate_reason.is_none():
                self.indeterminate_reason = reason

    def record_expr(
        mut self,
        abs_offset: UInt32,
        length: UInt32,
        type_id: TypeId,
        type_name: String,
        resolved_decl: DeclId = DeclId.INVALID,
        is_mut: Bool = False,
    ) -> Int:
        var idx = len(self.exprs)
        self.exprs.append(
            TypedExprInfo(
                self.rel_offset(abs_offset),
                length,
                type_id,
                resolved_decl,
                is_mut,
            )
        )
        self.expr_type_names.append(type_name)
        return idx

    def record_ref(
        mut self,
        abs_offset: UInt32,
        length: UInt32,
        target_decl: DeclId,
        name_str: String,
        is_write: Bool = False,
        is_member: Bool = False,
    ):
        self.refs.append(
            BodyRef(
                self.rel_offset(abs_offset),
                length,
                target_decl,
                name_str,
                is_write,
                is_member,
            )
        )

    def record_binding(mut self, var binding: LocalBinding) -> Int:
        var idx = len(self.bindings)
        self.bindings.append(binding^)
        return idx

    def emit_op(
        mut self,
        block_id: BlockId,
        op_in: CoreOp,
        op_operands: List[ValueId] = List[ValueId](),
        op_result_types: List[TypeId] = List[TypeId](),
        op_regions: List[RegionId] = List[RegionId](),
    ) -> OpId:
        var op = op_in
        op.span_start = self.rel_offset(op.span_start)
        op.span_end = self.rel_offset(op.span_end)
        if op.span_end < op.span_start:
            op.span_end = op.span_start
        return self.ir.add_op(
            block_id, op, op_operands, op_result_types, op_regions
        )

    def emit_diag(
        mut self,
        severity: Severity,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
        line_index: FileLineIndex,
        notes: List[DiagNote] = List[DiagNote](),
        depends_on_indeterminate: Bool = False,
        fix_its: List[DiagFixIt] = List[DiagFixIt](),
    ) -> DiagId:
        if severity == Severity.ERROR and depends_on_indeterminate:
            self.suppressed_diag_count += 1
            return DiagId.INVALID
        var s = Int(abs_start)
        var e = Int(abs_end)
        if e < s:
            e = s
        var pos = line_index.line_col(UInt32(s))
        var span = TextSpan(
            self.file_path,
            UInt32(s),
            UInt32(e),
            pos[0],
            pos[1],
        )
        var did = DiagId(self._next_diag_id)
        self._next_diag_id += UInt32(1)
        self.diagnostics.append(
            Diagnostic(
                did,
                severity,
                code,
                message,
                span,
                notes,
                depends_on_indeterminate,
                None,
                fix_its,
            )
        )
        return did

    def emit_error(
        mut self,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
        line_index: FileLineIndex,
        notes: List[DiagNote] = List[DiagNote](),
        depends_on_indeterminate: Bool = False,
        fix_its: List[DiagFixIt] = List[DiagFixIt](),
    ) -> DiagId:
        return self.emit_diag(
            Severity.ERROR,
            code,
            message,
            abs_start,
            abs_end,
            line_index,
            notes,
            depends_on_indeterminate,
            fix_its,
        )

    def emit_warning(
        mut self,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
        line_index: FileLineIndex,
        notes: List[DiagNote] = List[DiagNote](),
        fix_its: List[DiagFixIt] = List[DiagFixIt](),
    ) -> DiagId:
        return self.emit_diag(
            Severity.WARNING,
            code,
            message,
            abs_start,
            abs_end,
            line_index,
            notes,
            False,
            fix_its,
        )

    def op_count(self) -> Int:
        return self.ir.op_count()

    def block_count(self) -> Int:
        return self.ir.block_count()

    def region_count(self) -> Int:
        return self.ir.region_count()

    def error_count(self) -> Int:
        var n = 0
        for i in range(len(self.diagnostics)):
            if (
                self.diagnostics[i].severity == Severity.ERROR
                and not self.diagnostics[i].depends_on_indeterminate
            ):
                n += 1
        return n

    def warning_count(self) -> Int:
        var n = 0
        for i in range(len(self.diagnostics)):
            if self.diagnostics[i].severity == Severity.WARNING:
                n += 1
        return n

    def innermost_expr_at_rel(self, rel_off: UInt32) -> Optional[Int]:
        """Return index of the narrowest `TypedExprInfo` covering `rel_off`."""
        var best_idx = -1
        var best_len = UInt32.max
        for i in range(len(self.exprs)):
            var info = self.exprs[i]
            var start = info.node_offset
            var end = start + info.node_len
            if rel_off >= start and (
                rel_off < end or (info.node_len == 0 and rel_off == start)
            ):
                if info.node_len <= best_len:
                    best_len = info.node_len
                    best_idx = i
        if best_idx >= 0:
            return Optional(best_idx)
        return None
