"""Bidirectional body checking & CoreIR emission (1:1 `MojoParser` port).

Layer: `mo_v4.sema_expr` (depends on `base`, `syntax`, `vfs`, `query_db`,
`core_ir`, `mojoc_base`, `resolve`, `sig`, `sema_infer`, `sema_traits`,
`sema_overload`).

Core guarantees:
- Every semantic routine cites its upstream C++ counterpart.
- Zero `mojo_source` vs `mojoc_bytecode` branches outside `mojoc_base/`.
- Single canonical `ERROR_TYPE_ID` + out-of-band provenance; `var x: Int = "hi"; print(x.nope)`
  keeps declared type `Int` on `x` and emits BOTH verbatim `mojo 1.3.0` errors.
- Undecided comptime expressions / unresolved symbolic generics produce
  `Indeterminate` and suppress downstream errors (never guessing!).
- Supports optional `completion_cursor_offset` prefix checking for L2 completion.
- Emits per-body `CoreModule` IR with body-relative spans anchored at `anchor_offset`.

# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
# upstream: Mojo/lib/MojoParser/ExprPatterns.cpp
# upstream: Mojo/lib/MojoParser/IREmitter.cpp
# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
# upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp
# upstream: Mojo/lib/MojoParser/ParserStmts.cpp
"""

from std.collections import Dict, List, Optional, Set
from std.memory import Pointer

from mo_v4.base import (
    AnalysisResult,
    AnalysisStatus,
    CancelToken,
    DeclId,
    DiagId,
    DiagNote,
    Diagnostic,
    FileId,
    FileLineIndex,
    INVALID_RAW_ID,
    IndeterminateReason,
    NodeId,
    Severity,
    StringInterner,
    DeclKey,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    ArgSpec,
    BlockId,
    CoreDecl,
    CoreDeclKind,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    CoreTypeStore,
    ERROR_TYPE_ID,
    OpId,
    OriginRef,
    RegionId,
    ValueId,
)
from mo_v4.resolve import (
    ModuleScope,
    PRELUDE_MODULE_NAME,
    ResolverContext,
    ResolvedSymbol,
    ScopeKind,
    lookup_in_module_scope,
    lookup_member,
    lookup_module_wildcard_exports,
    module_scope,
    resolve_export_in_module,
    resolve_path,
)
from mo_v4.interp import (
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
    InterpConfig,
    eval_binary_arith,
    eval_cmp,
    eval_comptime_decl,
    eval_unary_arith,
)
from mo_v4.sema_infer import InferenceState
from mo_v4.sema_overload import (
    CallOperand,
    CallSyntax,
    OverloadCandidate,
    OverloadResolutionKind,
    resolve_overload_set,
)
from mo_v4.sig import (
    ArgSig,
    DeclSignature,
    ParamSig,
    PassingKind,
    SigMemoCache,
    StructLayout,
    build_decl_signature_from_cst,
    decl_signature_cached_idx,
    struct_layout_cached_idx,
)
from mo_v4.syntax import (
    FnDef,
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemEntry,
    ItemKind,
    PARSE_FULL,
    SyntaxKind,
    Visibility,
    parse_source,
)

from mo_v4.sema_expr.conversions import (
    ConversionKind,
    ExprDest,
    ExprDestKind,
    PatternDeclKind,
    can_implicitly_convert,
    can_implicitly_convert_names,
    format_bare_raise_error,
    format_break_outside_loop_error,
    format_cannot_raise_error,
    format_continue_outside_loop_error,
    format_implicit_convert_error,
    format_match_empty_error,
    format_no_attribute_error,
    format_not_subscriptable_error,
    format_raise_outside_error,
    format_return_outside_fn_error,
    format_type_preserving_aliases,
    format_unknown_decl_error,
)
from mo_v4.sema_expr.lint import (
    DecoratorInfo,
    LintConfig,
    check_deprecation_and_warn,
    check_docstring_summary,
    check_unavailable_and_error,
    parse_decorators_from_header,
)
from mo_v4.sema_expr.typed_body import (
    BODY_DESTROY_EXPLICIT,
    BODY_DESTROY_LINEAR,
    BODY_DESTROY_TRIVIAL,
    BODY_PSPACE_BOOL,
    BODY_PSPACE_ENUM,
    BODY_PSPACE_LITERAL_SET,
    BODY_PSPACE_OPEN_CTORS,
    BODY_PSPACE_STRUCT,
    BODY_PSPACE_TOO_COMPLEX,
    BODY_PSPACE_TUPLE,
    BODY_PSPACE_UNION,
    BodyFieldMeta,
    BodyMatchCaseInfo,
    BodyMatchInfo,
    BodyPatternSpaceHint,
    BodyVarMeta,
    ExprContext,
    LIFE_FLAG_CONSUME,
    LIFE_FLAG_DEPENDS_INDET,
    LIFE_FLAG_EXPLICIT_DEINIT,
    LIFE_FLAG_HAS_INIT,
    LIFE_FLAG_INFINITE_LOOP,
    LIFE_FLAG_NO_INIT,
    LIFE_FLAG_TRY_HAS_FINALLY,
    LocalBinding,
    TypedBody,
)


# ===-----------------------------------------------------------------------===#
# CheckBodyOptions & internal token/expression value types
# ===-----------------------------------------------------------------------===#


struct CheckBodyOptions(Copyable, Movable):
    """Configuration controlling body checking, opt-in lints, and completion prefix mode."""

    var enable_lints: Bool
    var lint_config: LintConfig
    var completion_cursor_offset: Optional[UInt32]
    var allow_comptime_fallback: Bool
    var strict_unknown_decl: Bool
    var fuel_limit: UInt32
    var max_expr_nesting_depth: Int
    var file_path: String
    var module_name: String
    var interp_config: InterpConfig

    def __init__(
        out self,
        enable_lints: Bool = False,
        completion_cursor_offset: Optional[UInt32] = None,
        allow_comptime_fallback: Bool = True,
        strict_unknown_decl: Bool = True,
        fuel_limit: UInt32 = UInt32(50000),
        file_path: String = "",
        module_name: String = "",
        lint_config: LintConfig = LintConfig(),
        max_expr_nesting_depth: Int = 1000,
        interp_config: InterpConfig = InterpConfig.default_lsp(),
    ):
        self.enable_lints = enable_lints
        var lc = lint_config.copy()
        if enable_lints:
            lc.enable_lints = True
        self.lint_config = lc^
        self.completion_cursor_offset = completion_cursor_offset
        self.allow_comptime_fallback = allow_comptime_fallback
        self.strict_unknown_decl = strict_unknown_decl
        self.fuel_limit = fuel_limit
        self.max_expr_nesting_depth = max_expr_nesting_depth
        self.file_path = file_path
        self.module_name = module_name
        self.interp_config = interp_config.copy()



@fieldwise_init
struct _FlatTok(Copyable, Movable):
    """Non-trivia CST child handle paired with its absolute file byte span."""

    var handle: GreenHandle
    var kind: SyntaxKind
    var abs_start: UInt32
    var abs_end: UInt32



struct _ExprVal(Copyable, Movable):
    """Typed expression checking result threaded upward during synthesis."""

    var type_id: TypeId
    var type_name: String
    var decl_id: DeclId
    var value_id: ValueId
    var is_mut: Bool
    var is_type_value: Bool
    var is_module: Bool
    var module_name: String
    var literal_text: String
    var is_indeterminate: Bool
    var indeterminate_reason: IndeterminateReason
    var is_error: Bool
    var abs_start: UInt32
    var abs_end: UInt32
    var overload_group: List[DeclId]
    var is_callable_fn: Bool
    var is_method: Bool
    var is_bound_method: Bool
    var is_parametric: Bool
    var explicit_type_arg_count: Int
    var is_transfer: Bool
    var receiver_value_id: ValueId
    var receiver_name: String
    var is_deinit_method: Bool
    var receiver_is_transfer: Bool
    var receiver_from_getattr: Bool
    var place_var_name: String
    var place_field_name: String

    def __init__(
        out self,
        type_id: TypeId = TypeId.INVALID,
        type_name: String = "",
        decl_id: DeclId = DeclId.INVALID,
        value_id: ValueId = ValueId.INVALID,
        is_mut: Bool = False,
        is_type_value: Bool = False,
        is_module: Bool = False,
        module_name: String = "",
        literal_text: String = "",
        is_indeterminate: Bool = False,
        indeterminate_reason: IndeterminateReason = IndeterminateReason.NONE,
        is_error: Bool = False,
        abs_start: UInt32 = UInt32(0),
        abs_end: UInt32 = UInt32(0),
        overload_group: List[DeclId] = List[DeclId](),
        is_callable_fn: Bool = False,
        is_method: Bool = False,
        is_bound_method: Bool = False,
        is_parametric: Bool = False,
        explicit_type_arg_count: Int = 0,
        is_transfer: Bool = False,
        receiver_value_id: ValueId = ValueId.INVALID,
        receiver_name: String = "",
        is_deinit_method: Bool = False,
        receiver_is_transfer: Bool = False,
        receiver_from_getattr: Bool = False,
        place_var_name: String = "",
        place_field_name: String = "",
    ):
        self.type_id = type_id
        self.type_name = type_name
        self.decl_id = decl_id
        self.value_id = value_id
        self.is_mut = is_mut
        self.is_type_value = is_type_value
        self.is_module = is_module
        self.module_name = module_name
        self.literal_text = literal_text
        self.is_indeterminate = is_indeterminate
        self.indeterminate_reason = indeterminate_reason
        self.is_error = is_error
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.overload_group = overload_group.copy()
        self.is_callable_fn = is_callable_fn
        self.is_method = is_method
        self.is_bound_method = is_bound_method
        self.is_parametric = is_parametric
        self.explicit_type_arg_count = explicit_type_arg_count
        self.is_transfer = is_transfer
        self.receiver_value_id = receiver_value_id
        self.receiver_name = receiver_name
        self.is_deinit_method = is_deinit_method
        self.receiver_is_transfer = receiver_is_transfer
        self.receiver_from_getattr = receiver_from_getattr
        self.place_var_name = place_var_name
        self.place_field_name = place_field_name


    @staticmethod
    def error_val(abs_start: UInt32, abs_end: UInt32) -> Self:
        return Self(
            type_id=ERROR_TYPE_ID,
            type_name=String("<error>"),
            is_error=True,
            abs_start=abs_start,
            abs_end=abs_end,
        )

    @staticmethod
    def indet_val(
        reason: IndeterminateReason,
        abs_start: UInt32,
        abs_end: UInt32,
        type_name: String = "",
    ) -> Self:
        return Self(
            type_id=TypeId.INVALID,
            type_name=type_name,
            is_indeterminate=True,
            indeterminate_reason=reason,
            abs_start=abs_start,
            abs_end=abs_end,
        )


struct _ScopeFrame(Copyable, Movable):
    var depth: UInt32
    var names: Dict[String, Int]

    def __init__(out self, depth: UInt32):
        self.depth = depth
        self.names = Dict[String, Int]()



struct _FnFrame(Copyable, Movable):
    var ret_type: TypeId
    var ret_type_name: String
    var ret_decl: DeclId
    var has_explicit_return: Bool
    var has_named_out: Bool
    var raises: Bool
    var raises_type: TypeId
    var is_async: Bool
    var is_init: Bool
    var is_generator: Bool
    var decl_offset: UInt32
    var decl_len: UInt32
    var loop_depth: Int
    var try_depth: Int
    var except_depth: Int
    var where_traits: List[Tuple[String, String]]

    def __init__(
        out self,
        ret_type: TypeId = TypeId.INVALID,
        ret_type_name: String = "",
        ret_decl: DeclId = DeclId.INVALID,
        has_explicit_return: Bool = False,
        has_named_out: Bool = False,
        raises: Bool = False,
        raises_type: TypeId = TypeId.INVALID,
        is_async: Bool = False,
        is_init: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        decl_len: UInt32 = UInt32(0),
        where_traits: List[Tuple[String, String]] = List[Tuple[String, String]](),
    ):
        self.ret_type = ret_type
        self.ret_type_name = ret_type_name
        self.ret_decl = ret_decl
        self.has_explicit_return = has_explicit_return
        self.has_named_out = has_named_out
        self.raises = raises
        self.raises_type = raises_type
        self.is_async = is_async
        self.is_init = is_init
        self.is_generator = False
        self.decl_offset = decl_offset
        self.decl_len = decl_len
        self.loop_depth = 0
        self.try_depth = 0
        self.except_depth = 0
        self.where_traits = where_traits.copy()



struct _EnumOrUnionInfo(Copyable, Movable):
    var name: String
    var decl_id: DeclId
    var variants: List[String]
    var is_union: Bool
    var is_exhaustive: Bool
    var variant_arities: List[Int]

    def __init__(
        out self,
        name: String,
        decl_id: DeclId = DeclId.INVALID,
        variants: List[String] = List[String](),
        is_union: Bool = False,
        is_exhaustive: Bool = True,
        variant_arities: List[Int] = List[Int](),
    ):
        self.name = name
        self.decl_id = decl_id
        self.variants = variants.copy()
        self.is_union = is_union
        self.is_exhaustive = is_exhaustive
        self.variant_arities = variant_arities.copy()


struct _StructLifeInfo(Copyable, Movable):
    var destroy_mode: UInt8
    var custom_else_message: Optional[String]
    var deinit_methods: List[String]
    var fields: List[Tuple[String, String]]

    def __init__(out self):
        self.destroy_mode = BODY_DESTROY_TRIVIAL
        self.custom_else_message = None
        self.deinit_methods = List[String]()
        self.fields = List[Tuple[String, String]]()


struct _MemberInfo(Copyable, Movable):
    var type_name: String
    var type_id: TypeId
    var is_mut: Bool
    var is_type_value: Bool
    var is_indeterminate: Bool
    var is_method: Bool
    var is_deinit_method: Bool
    var is_static_method: Bool
    var alias_target: String
    var decl_id: DeclId

    def __init__(
        out self,
        type_name: String = "",
        type_id: TypeId = TypeId.INVALID,
        is_mut: Bool = False,
        is_type_value: Bool = False,
        is_indeterminate: Bool = False,
        is_method: Bool = False,
        is_deinit_method: Bool = False,
        is_static_method: Bool = False,
        alias_target: String = "",
        decl_id: DeclId = DeclId.INVALID,
    ):
        self.type_name = type_name
        self.type_id = type_id
        self.is_mut = is_mut
        self.is_type_value = is_type_value
        self.is_indeterminate = is_indeterminate
        self.is_method = is_method
        self.is_deinit_method = is_deinit_method
        self.is_static_method = is_static_method
        self.alias_target = alias_target
        self.decl_id = decl_id


struct _TypeCtxFrame(Copyable, Movable):
    var type_name: String
    var type_id: TypeId
    var decl_id: DeclId
    var is_enum_or_union: Bool
    var is_trait: Bool
    var allow_legacy_any_origin: Bool
    var members: Dict[String, _MemberInfo]

    def __init__(
        out self,
        type_name: String,
        type_id: TypeId,
        decl_id: DeclId,
        is_enum_or_union: Bool = False,
        is_trait: Bool = False,
        allow_legacy_any_origin: Bool = False,
    ):
        self.type_name = type_name
        self.type_id = type_id
        self.decl_id = decl_id
        self.is_enum_or_union = is_enum_or_union
        self.is_trait = is_trait
        self.allow_legacy_any_origin = allow_legacy_any_origin
        self.members = Dict[String, _MemberInfo]()



# ===-----------------------------------------------------------------------===#
# Small string / token helpers
# ===-----------------------------------------------------------------------===#


def _trim(s: StringSpan[_]) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and (
        bs[lo] == UInt8(ord(" "))
        or bs[lo] == UInt8(ord("\t"))
        or bs[lo] == UInt8(ord("\n"))
        or bs[lo] == UInt8(ord("\r"))
    ):
        lo += 1
    while hi > lo and (
        bs[hi - 1] == UInt8(ord(" "))
        or bs[hi - 1] == UInt8(ord("\t"))
        or bs[hi - 1] == UInt8(ord("\n"))
        or bs[hi - 1] == UInt8(ord("\r"))
    ):
        hi -= 1
    return String(StringSpan(unsafe_from_utf8=bs[lo:hi]))


def _render_handle_text(arena: GreenArena, h: GreenHandle, mut out: String):
    if h.is_token():
        out += arena.token_text(h)
        return
    if h.is_node():
        var n = arena.node_child_count(h)
        for i in range(n):
            _render_handle_text(arena, arena.node_child_at(h, i), out)


def _node_text(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    _render_handle_text(arena, h, out)
    return out^


def _strip_string_literal_value(raw: String) -> String:
    var bs = raw.as_bytes()
    var n = len(bs)
    var i = 0
    # Skip string prefixes (r, f, t, b, u, rf, etc.)
    while i < n and (
        bs[i] == UInt8(ord("r"))
        or bs[i] == UInt8(ord("R"))
        or bs[i] == UInt8(ord("f"))
        or bs[i] == UInt8(ord("F"))
        or bs[i] == UInt8(ord("t"))
        or bs[i] == UInt8(ord("T"))
        or bs[i] == UInt8(ord("b"))
        or bs[i] == UInt8(ord("B"))
        or bs[i] == UInt8(ord("u"))
        or bs[i] == UInt8(ord("U"))
    ):
        i += 1
    if i >= n:
        return String("")
    var q = bs[i]
    if q != UInt8(ord('"')) and q != UInt8(ord("'")):
        return raw
    if i + 5 < n and bs[i + 1] == q and bs[i + 2] == q:
        var end = n
        if end >= i + 6 and bs[end - 1] == q and bs[end - 2] == q and bs[end - 3] == q:
            end -= 3
        return String(raw[byte = i + 3 : end])
    if i + 1 < n and bs[n - 1] == q:
        return String(raw[byte = i + 1 : n - 1])
    return String(raw[byte = i + 1 : n])


def _strip_backticks(name: String) -> String:
    var bs = name.as_bytes()
    if len(bs) >= 2 and bs[0] == UInt8(ord("`")) and bs[len(bs) - 1] == UInt8(ord("`")):
        return String(name[byte = 1 : len(bs) - 1])
    return name


def _collect_non_trivia(
    arena: GreenArena, node: GreenHandle, base_abs: UInt32
) -> List[_FlatTok]:
    var out = List[_FlatTok]()
    if not node.is_node():
        return out^
    var off = base_abs
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var tlen = arena.child_text_len(ch)
        var k = arena.child_kind(ch)
        if not k.is_trivia() and k != SyntaxKind.TOK_EOF:
            out.append(_FlatTok(ch, k, off, off + tlen))
        off += tlen
    return out^


def _collect_non_trivia_into(
    arena: GreenArena,
    node: GreenHandle,
    base_abs: UInt32,
    mut out: List[_FlatTok],
):
    out.clear()
    if not node.is_node():
        return
    var off = base_abs
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var tlen = arena.child_text_len(ch)
        var k = arena.child_kind(ch)
        if not k.is_trivia() and k != SyntaxKind.TOK_EOF:
            out.append(_FlatTok(ch, k, off, off + tlen))
        off += tlen


def _find_child(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> Optional[Tuple[GreenHandle, UInt32]]:
    """Find first direct child matching `target`, returning `(handle, abs_offset)` relative to `0`."""
    if not node.is_node():
        return None
    var off = UInt32(0)
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var tlen = arena.child_text_len(ch)
        if arena.child_kind(ch) == target:
            return Optional((ch, off))
        off += tlen
    return None


def _is_compiler_intrinsic(name: String) -> Bool:
    return (
        name == "__mlir_op"
        or name == "__mlir_type"
        or name == "__mlir_attr"
        or name == "__mlir_region"
        or name == "__get_current_function_name"
        or name == "__struct_field_ref"
        or name == "__is_run_in_comptime_interpreter"
        or name == "__functions_in_module"
        or name == "__get_address_as_uninit_lvalue"
        or name == "__get_mvalue_as_litref"
        or name == "__get_litref_as_mvalue"
        or name == "__get_address_as_owned_value"
        or name == "__type_of"
        or name == "type_of"
        or name == "origin_of"
        or name == "conforms_to"
        or name == "size_of"
        or name == "align_of"
        or name == "is_defined"
        or name == "rebind"
        or name == "trait_downcast"
        or name == "downcast"
        or name == "MutOrigin"
        or name == "ImmutOrigin"
        or name == "AnyOrigin"
        or name == "StaticConstantOrigin"
        or name == "MutAnyOrigin"
        or name == "ImmutAnyOrigin"
        or name == "MutExternalOrigin"
        or name == "ImmutExternalOrigin"
        or name == "MutUnsafeOrigin"
        or name == "ImmutUnsafeOrigin"
        or name == "Self"
    )


def _is_known_builtin_type_name(name: String) -> Bool:
    return (
        name == "Int"
        or name == "UInt"
        or name == "Int8"
        or name == "Int16"
        or name == "Int32"
        or name == "Int64"
        or name == "Int128"
        or name == "Int256"
        or name == "UInt8"
        or name == "UInt16"
        or name == "UInt32"
        or name == "UInt64"
        or name == "UInt128"
        or name == "UInt256"
        or name == "Float16"
        or name == "Float32"
        or name == "Float64"
        or name == "BFloat16"
        or name == "Bool"
        or name == "None"
        or name == "NoneType"
        or name == "String"
        or name == "StaticString"
        or name == "StringLiteral"
        or name == "StringSlice"
        or name == "StringSpan"
        or name == "IntLiteral"
        or name == "FloatLiteral"
        or name == "SIMD"
        or name == "Scalar"
        or name == "DType"
        or name == "List"
        or name == "Dict"
        or name == "Set"
        or name == "Optional"
        or name == "Tuple"
        or name == "InlineArray"
        or name == "Pointer"
        or name == "UnsafePointer"
        or name == "OpaquePointer"
        or name == "Span"
        or name == "Error"
        or name == "AnyType"
        or name == "Copyable"
        or name == "Movable"
        or name == "ImplicitlyCopyable"
        or name == "TrivialRegisterPassable"
        or name == "Writable"
        or name == "Comparable"
        or name == "Equatable"
        or name == "Hashable"
        or name == "Boolable"
        or name == "Intable"
        or name == "Sized"
        or name == "Iterator"
        or name == "Iterable"
        or name == "Index"
    )


def _is_known_builtin_fn_name(name: String) -> Bool:
    return (
        name == "print"
        or name == "len"
        or name == "range"
        or name == "min"
        or name == "max"
        or name == "abs"
        or name == "ord"
        or name == "chr"
        or name == "repr"
        or name == "enumerate"
        or name == "zip"
        or name == "slice"
        or name == "sorted"
        or name == "reversed"
        or name == "sum"
        or name == "any"
        or name == "all"
        or name == "round"
        or name == "pow"
        or name == "divmod"
        or name == "hash"
        or name == "hex"
        or name == "bin"
        or name == "oct"
        or name == "constrained"
        or name == "debug_assert"
        or name == "assert_equal"
        or name == "assert_true"
        or name == "assert_false"
        or name == "escape"
        or name == "assume"
        or name == "likely"
        or name == "unlikely"
    )


def _is_aug_assign(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.PLUS_EQ
        or k == SyntaxKind.MINUS_EQ
        or k == SyntaxKind.STAR_EQ
        or k == SyntaxKind.SLASH_EQ
        or k == SyntaxKind.SLASH_SLASH_EQ
        or k == SyntaxKind.PERCENT_EQ
        or k == SyntaxKind.AMP_EQ
        or k == SyntaxKind.PIPE_EQ
        or k == SyntaxKind.CARET_EQ
        or k == SyntaxKind.LSHIFT_EQ
        or k == SyntaxKind.RSHIFT_EQ
        or k == SyntaxKind.STAR_STAR_EQ
        or k == SyntaxKind.AT_EQ
    )


def _is_comparison_op(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.EQ_EQ
        or k == SyntaxKind.NEQ
        or k == SyntaxKind.NEQ_DIAMOND
        or k == SyntaxKind.LESS
        or k == SyntaxKind.LEQ
        or k == SyntaxKind.GREATER
        or k == SyntaxKind.GEQ
        or k == SyntaxKind.KW_IS
        or k == SyntaxKind.KW_IN
    )


def _strip_type_params(name: String) -> String:
    var bs = name.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("[")):
            return String(name[byte=0:i])
    return name


def _is_concrete_scalar_type_name(name: String) -> Bool:
    var base = _strip_type_params(name)
    return (
        base == "Int"
        or base == "UInt"
        or base == "Int8"
        or base == "Int16"
        or base == "Int32"
        or base == "Int64"
        or base == "Int128"
        or base == "Int256"
        or base == "UInt8"
        or base == "UInt16"
        or base == "UInt32"
        or base == "UInt64"
        or base == "UInt128"
        or base == "UInt256"
        or base == "Float16"
        or base == "Float32"
        or base == "Float64"
        or base == "BFloat16"
        or base == "Bool"
        or base == "None"
        or base == "NoneType"
        or base == "IntLiteral"
        or base == "FloatLiteral"
        or base == "StringLiteral"
    )


def _is_ident_token_kind(k: SyntaxKind) -> Bool:
    return k.is_ident_like() or k == SyntaxKind.KW_SELF_TYPE


def _split_semicolons(toks: List[_FlatTok]) -> List[Tuple[Int, Int]]:
    """Split a flat token list at top-level `;` separators."""
    var out = List[Tuple[Int, Int]]()
    var n = len(toks)
    var start = 0
    var depth = 0
    for i in range(n):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif k == SyntaxKind.SEMI and depth == 0:
            if i > start:
                out.append((start, i))
            start = i + 1
    if start < n:
        out.append((start, n))
    return out^


def _find_matching_delim(
    toks: List[_FlatTok], open_idx: Int, end_idx: Int
) -> Int:
    var open_k = toks[open_idx].kind
    var close_k = SyntaxKind.R_PAREN
    if open_k == SyntaxKind.L_BRACKET:
        close_k = SyntaxKind.R_BRACKET
    elif open_k == SyntaxKind.L_BRACE:
        close_k = SyntaxKind.R_BRACE
    var depth = 0
    for i in range(open_idx, end_idx):
        var k = toks[i].kind
        if k == open_k:
            depth += 1
        elif k == close_k:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _find_top_level_tok(
    toks: List[_FlatTok], start: Int, end: Int, target: SyntaxKind
) -> Int:
    var depth = 0
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif k == target and depth == 0:
            return i
    return -1


def _split_top_level_commas(
    toks: List[_FlatTok], start: Int, end: Int
) -> List[Tuple[Int, Int]]:
    var out = List[Tuple[Int, Int]]()
    var seg_start = start
    var depth = 0
    var in_lambda_header = False
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif depth == 0:
            if k == SyntaxKind.KW_LAMBDA:
                in_lambda_header = True
            elif k == SyntaxKind.COLON and in_lambda_header:
                in_lambda_header = False
            elif k == SyntaxKind.COMMA and not in_lambda_header:
                if i > seg_start:
                    out.append((seg_start, i))
                seg_start = i + 1
    if seg_start < end:
        out.append((seg_start, end))
    return out^


def _split_top_level_commas_into(
    toks: List[_FlatTok], start: Int, end: Int, mut out: List[Tuple[Int, Int]]
):
    out.clear()
    var seg_start = start
    var depth = 0
    var in_lambda_header = False
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif depth == 0:
            if k == SyntaxKind.KW_LAMBDA:
                in_lambda_header = True
            elif k == SyntaxKind.COLON and in_lambda_header:
                in_lambda_header = False
            elif k == SyntaxKind.COMMA and not in_lambda_header:
                if i > seg_start:
                    out.append((seg_start, i))
                seg_start = i + 1
    if seg_start < end:
        out.append((seg_start, end))


def _copy_tok_slice(
    toks: List[_FlatTok], start: Int, end: Int
) -> List[_FlatTok]:
    var n = end - start if end > start else 0
    var out = List[_FlatTok](capacity=n)
    for i in range(start, end):
        out.append(toks[i].copy())
    return out^


def _binop_prec_static(k: SyntaxKind) -> Int:
    if k == SyntaxKind.KW_OR:
        return 1
    if k == SyntaxKind.KW_AND:
        return 2
    if _is_comparison_op(k):
        return 3
    if k == SyntaxKind.PIPE:
        return 4
    if k == SyntaxKind.CARET:
        return 5
    if k == SyntaxKind.AMP:
        return 6
    if k == SyntaxKind.LSHIFT or k == SyntaxKind.RSHIFT:
        return 7
    if k == SyntaxKind.PLUS or k == SyntaxKind.MINUS:
        return 8
    if (
        k == SyntaxKind.STAR
        or k == SyntaxKind.SLASH
        or k == SyntaxKind.SLASH_SLASH
        or k == SyntaxKind.PERCENT
        or k == SyntaxKind.AT
    ):
        return 9
    if k == SyntaxKind.STAR_STAR:
        return 10
    return -1


def _has_top_level_binop_static(
    toks: List[_FlatTok], start: Int, end: Int, min_prec: Int
) -> Bool:
    var depth = 0
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif depth == 0 and i > start:
            if _binop_prec_static(k) >= min_prec:
                return True
            if (
                k == SyntaxKind.KW_NOT
                and i + 1 < end
                and toks[i + 1].kind == SyntaxKind.KW_IN
                and _binop_prec_static(SyntaxKind.KW_IN) >= min_prec
            ):
                return True
    return False


def _is_ident_byte_local(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _type_mentions_param_name(type_name: String, param_name: String) -> Bool:
    """Return True if `type_name` contains `param_name` as a non-member identifier token."""
    if param_name.byte_length() == 0 or type_name.byte_length() == 0:
        return False
    var bs = type_name.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        if not _is_ident_byte_local(bs[i]):
            i += 1
            continue
        var prev_is_dot = i > 0 and bs[i - 1] == UInt8(ord("."))
        var s = i
        while i < n and _is_ident_byte_local(bs[i]):
            i += 1
        if not prev_is_dot and String(type_name[byte=s:i]) == param_name:
            return True
    return False


def _binop_dunder_name(k: SyntaxKind) -> StaticString:
    if k == SyntaxKind.PLUS:
        return "__add__"
    if k == SyntaxKind.MINUS:
        return "__sub__"
    if k == SyntaxKind.STAR:
        return "__mul__"
    if k == SyntaxKind.SLASH:
        return "__truediv__"
    if k == SyntaxKind.SLASH_SLASH:
        return "__floordiv__"
    if k == SyntaxKind.PERCENT:
        return "__mod__"
    if k == SyntaxKind.STAR_STAR:
        return "__pow__"
    if k == SyntaxKind.AT:
        return "__matmul__"
    if k == SyntaxKind.AMP:
        return "__and__"
    if k == SyntaxKind.PIPE:
        return "__or__"
    if k == SyntaxKind.CARET:
        return "__xor__"
    if k == SyntaxKind.LSHIFT:
        return "__lshift__"
    if k == SyntaxKind.RSHIFT:
        return "__rshift__"
    return ""


def _parse_literal_value_type_name(val_text: String) -> String:
    """Infer primitive type name from an exact literal `alias_value` string (e.g. `False`, `128`)."""
    var v = _trim(val_text)
    if v == "True" or v == "False":
        return String("Bool")
    if v == "None":
        return String("None")
    var bs = v.as_bytes()
    var n = len(bs)
    if n == 0:
        return String("")
    if (bs[0] == UInt8(ord('"')) and bs[n - 1] == UInt8(ord('"'))) or (
        bs[0] == UInt8(ord("'")) and bs[n - 1] == UInt8(ord("'"))
    ):
        if n >= 2:
            return String("StringLiteral")
    var i = 0
    if bs[0] == UInt8(ord("-")) or bs[0] == UInt8(ord("+")):
        i = 1
    if i >= n:
        return String("")
    var has_digit = False
    var has_dot = False
    while i < n:
        var b = bs[i]
        if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
            has_digit = True
        elif b == UInt8(ord("_")):
            pass
        elif b == UInt8(ord(".")) and not has_dot:
            has_dot = True
        elif (b == UInt8(ord("x")) or b == UInt8(ord("X")) or b == UInt8(ord("b")) or b == UInt8(ord("B"))) and i == 1:
            return String("IntLiteral")
        else:
            return String("")
        i += 1
    if not has_digit:
        return String("")
    return String("FloatLiteral") if has_dot else String("IntLiteral")


def _join_tok_text(arena: GreenArena, toks: List[_FlatTok], s: Int, e: Int) -> String:
    var out = String("")
    for i in range(s, e):
        if i > s:
            var prev_k = toks[i - 1].kind
            var cur_k = toks[i].kind
            if (
                prev_k == SyntaxKind.COMMA
                or prev_k == SyntaxKind.COLON
                or prev_k == SyntaxKind.ARROW
            ):
                out += " "
            elif (
                cur_k == SyntaxKind.ARROW
                or cur_k == SyntaxKind.PIPE
                or cur_k == SyntaxKind.KW_IF
                or cur_k == SyntaxKind.KW_ELSE
                or cur_k == SyntaxKind.KW_WHERE
                or prev_k == SyntaxKind.PIPE
                or prev_k == SyntaxKind.KW_IF
                or prev_k == SyntaxKind.KW_ELSE
                or prev_k == SyntaxKind.KW_WHERE
            ):
                out += " "
        out += _node_text(arena, toks[i].handle)
    return _trim(out)


def _is_mlir_intrinsic_name(name: String) -> Bool:
    return (
        name == "__mlir_op"
        or name == "__mlir_type"
        or name == "__mlir_attr"
        or name == "__mlir_region"
        or name == "__mlir_deferred_attr"
        or name == "__mlir_deferred_type"
        or name == "__generator_type"
    )


def _strip_outer_parens(name: String) -> String:
    """Strip trailing `# ...` comments and balanced outer parentheses `(...)` from a type display string."""
    var raw = name
    if "#" in raw:
        var rbs = raw.as_bytes()
        var in_sq = False
        var in_dq = False
        var in_bt = False
        var in_comment = False
        var cleaned = String("")
        var run_start = 0
        for i in range(len(rbs)):
            var c = rbs[i]
            if in_comment:
                if c == UInt8(ord("\n")):
                    in_comment = False
                    run_start = i
                continue
            if c == UInt8(ord("\\")) and (in_sq or in_dq) and i + 1 < len(rbs):
                continue
            if c == UInt8(ord("'")) and not in_dq and not in_bt:
                in_sq = not in_sq
            elif c == UInt8(ord("\"")) and not in_sq and not in_bt:
                in_dq = not in_dq
            elif c == UInt8(ord("`")) and not in_sq and not in_dq:
                in_bt = not in_bt
            elif c == UInt8(ord("#")) and not in_sq and not in_dq and not in_bt:
                if i > run_start:
                    cleaned += String(raw[byte=run_start:i])
                in_comment = True
        if not in_comment and len(rbs) > run_start:
            cleaned += String(raw[byte=run_start : len(rbs)])
        raw = cleaned^
    var cur = _trim(raw)
    while cur.byte_length() >= 2:
        var bs = cur.as_bytes()
        if bs[0] != UInt8(ord("(")) or bs[len(bs) - 1] != UInt8(ord(")")):
            break
        var depth = 0
        var balanced = True
        for i in range(len(bs)):
            var c = bs[i]
            if c == UInt8(ord("(")) or c == UInt8(ord("[")) or c == UInt8(ord("{")):
                depth += 1
            elif c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}")):
                depth -= 1
                if depth == 0 and i < len(bs) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        var next_cur = _trim(StringSpan(unsafe_from_utf8=bs[1 : len(bs) - 1]))
        cur = next_cur^
    return cur


def _is_conditional_alias_expr(raw_expr: String) -> Bool:
    """Return True if `raw_expr` contains a top-level ternary `if ... else ...`."""
    var s = _strip_outer_parens(raw_expr)
    var bs = s.as_bytes()
    var n = len(bs)
    var depth = 0
    for i in range(n):
        var c = bs[i]
        if c == UInt8(ord("(")) or c == UInt8(ord("[")) or c == UInt8(ord("{")):
            depth += 1
        elif c == UInt8(ord(")")) or c == UInt8(ord("]")) or c == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
        elif (
            depth == 0
            and i + 4 <= n
            and bs[i] == UInt8(ord(" "))
            and bs[i + 1] == UInt8(ord("i"))
            and bs[i + 2] == UInt8(ord("f"))
            and bs[i + 3] == UInt8(ord(" "))
        ):
            return True
    return False


def _split_type_args_str(raw_type: String) -> List[String]:
    """Split top-level comma-separated arguments inside `Head[A, B, ...]`, returning `[]` if none."""
    var out = List[String]()
    var s = _strip_outer_parens(raw_type)
    var bs = s.as_bytes()
    var n = len(bs)
    var lb = -1
    var d0 = 0
    for i in range(n):
        var c = bs[i]
        if c == UInt8(ord("[")):
            if d0 == 0:
                lb = i
                break
            d0 += 1
        elif c == UInt8(ord("(")) or c == UInt8(ord("{")):
            d0 += 1
        elif c == UInt8(ord(")")) or c == UInt8(ord("}")) or c == UInt8(ord("]")):
            if d0 > 0:
                d0 -= 1
    if lb < 0 or n <= lb + 1 or bs[n - 1] != UInt8(ord("]")):
        return out^
    var depth = 0
    var seg_s = lb + 1
    for i in range(lb + 1, n - 1):
        var c = bs[i]
        if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
            depth += 1
        elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
        elif c == UInt8(ord(",")) and depth == 0:
            var part = _trim(StringSpan(unsafe_from_utf8=bs[seg_s:i]))
            if part.byte_length() > 0:
                out.append(part)
            seg_s = i + 1
    if seg_s < n - 1:
        var last = _trim(StringSpan(unsafe_from_utf8=bs[seg_s : n - 1]))
        if last.byte_length() > 0:
            out.append(last)
    return out^


def _unwrap_metatype_wrapper(raw_expr: String) -> String:
    """Peel balanced `type[...]` metatype wrapper(s) to expose the inner type expression."""
    var cur = _strip_outer_parens(raw_expr)
    for _ in range(4):
        if cur.byte_length() > 6 and String(cur[byte=0:5]) == "type[":
            var bs = cur.as_bytes()
            if bs[len(bs) - 1] == UInt8(ord("]")):
                cur = _strip_outer_parens(
                    _trim(StringSpan(unsafe_from_utf8=bs[5 : len(bs) - 1]))
                )
                continue
        break
    return cur


def _extract_alias_target_head(raw_expr: String) -> String:
    """Extract the base type/symbol name from an alias RHS expression, or `\"\"` if conditional/non-named."""
    var s = _unwrap_metatype_wrapper(raw_expr)
    if s.byte_length() == 0 or _is_conditional_alias_expr(s):
        return String("")
    var cand = _strip_type_params(s)
    if (
        cand.byte_length() == 0
        or cand == "type"
        or cand == "AnyType"
    ):
        return String("")
    var cbs = cand.as_bytes()
    # Reject expressions containing operators/whitespace after stripping type params.
    for i in range(len(cbs)):
        var c = cbs[i]
        var ok = (
            (c >= UInt8(ord("a")) and c <= UInt8(ord("z")))
            or (c >= UInt8(ord("A")) and c <= UInt8(ord("Z")))
            or (c >= UInt8(ord("0")) and c <= UInt8(ord("9")))
            or c == UInt8(ord("_"))
            or c == UInt8(ord("."))
        )
        if not ok:
            return String("")
    return cand


def _resolve_alias_target_step_decl(
    mut ctx: ResolverContext, mut sig_cache: SigMemoCache, decl_id: DeclId
) -> Tuple[String, DeclId]:
    """Resolve one alias hop returning `(full_target_type_str, target_decl_id)`.

    Follows `FrozenBaseImage` `FlatTypeRecord` links (`METATYPE` / `ALIAS_REF` ->
    target `STRUCT`/`TRAIT`/`ENUM`/`UNION`/`SIMD`/`ALIAS_REF`) with zero name maps,
    and falls back to `decl_signature_cached_idx` (`alias_value` / `alias_type`) for source decls.
    """
    if not decl_id.is_valid():
        return (String(""), DeclId.INVALID)

    # 1. Unified base-image `FlatTypeRecord` alias graph (handles `Int`, `UInt32`,
    #    `Float64`, `Scalar`, `Byte`, `c_int`, `ImmSpan`, `MutPointer`, `StaticString`,
    #    `reflect`, `DynamicCoord`, etc. with zero hardcoded names!).
    if ctx.state.base_image:
        var bidx = INVALID_RAW_ID
        if case .some(ref bind) = ctx.state._decl_bindings.find(decl_id):
            bidx = bind.base_decl_idx
        if bidx != INVALID_RAW_ID:
            var img = ctx.state.base_image.value()
            if case .some(drec) = img.decl_record(bidx):
                if drec.kind != CoreDeclKind.ALIAS.code:
                    return (String(""), DeclId.INVALID)
                var tid = drec.type_id
                var self_name = String(img.get_str(drec.name_sym))
                for _ in range(8):
                    if tid == INVALID_RAW_ID:
                        break
                    if case .some(tr) = img.type_record(tid):
                        var tk = CoreTypeKind(tr.kind)
                        # Peel `type[T]` metatype wrapper.
                        if tk == CoreTypeKind.META_TYPE and tr.primary_type != INVALID_RAW_ID and tr.primary_type != tid:
                            tid = tr.primary_type
                            continue
                        # Peel self-referential `ALIAS_REF` (e.g. `Int -> ALIAS_REF(Int) -> SIMD[DType.int, 1]`).
                        if tk == CoreTypeKind.ALIAS_REF:
                            if tr.decl_id != INVALID_RAW_ID and tr.decl_id != bidx:
                                var target_did = DeclId.INVALID
                                if case .some(td) = ctx.state._register_base_decl(tr.decl_id):
                                    target_did = td.decl_id
                                return (img.format_type(tid), target_did)
                            if tr.primary_type != INVALID_RAW_ID and tr.primary_type != tid:
                                tid = tr.primary_type
                                continue
                            break
                        if tk == CoreTypeKind.SIMD:
                            var simd_did = DeclId.INVALID
                            if tr.decl_id != INVALID_RAW_ID:
                                if case .some(td) = ctx.state._register_base_decl(tr.decl_id):
                                    simd_did = td.decl_id
                            return (img.format_type(tid), simd_did)
                        if (
                            tk == CoreTypeKind.STRUCT
                            or tk == CoreTypeKind.TRAIT
                            or tk == CoreTypeKind.ENUM
                            or tk == CoreTypeKind.UNION
                        ):
                            var owner_did = DeclId.INVALID
                            if tr.decl_id != INVALID_RAW_ID and tr.decl_id != bidx:
                                if case .some(td) = ctx.state._register_base_decl(tr.decl_id):
                                    owner_did = td.decl_id
                            return (img.format_type(tid), owner_did)
                    break
                # Fall back to `value_expr` if non-self-referential.
                if drec.value_expr != INVALID_RAW_ID:
                    var aval = _unwrap_metatype_wrapper(
                        img.format_param_expr(drec.value_expr, quote_strings=False)
                    )
                    if aval.byte_length() > 0 and _strip_type_params(aval) != self_name:
                        return (aval, DeclId.INVALID)
                return (String(""), DeclId.INVALID)

    # 2. Source declaration fallback via `decl_signature_cached_idx`.
    var s_idx_cache = decl_signature_cached_idx(ctx, sig_cache, decl_id)
    if not sig_cache.sig_entries[s_idx_cache].is_known():
        return (String(""), DeclId.INVALID)
    ref so = sig_cache.sig_entries[s_idx_cache].value.value()
    if so.kind != CoreDeclKind.ALIAS:
        return (String(""), DeclId.INVALID)
    if so.alias_value.byte_length() > 0:
        var av = _unwrap_metatype_wrapper(so.alias_value)
        if av != so.name:
            return (av, DeclId.INVALID)
    if so.alias_type.byte_length() > 0:
        var at = _unwrap_metatype_wrapper(so.alias_type)
        if at != so.name:
            return (at, DeclId.INVALID)
    # Fallback for multiline source aliases (`comptime Optional[\n  ...\n] = Optional[DeviceContext[target]]`)
    # where `sig/builder.mojo` returns empty `alias_value` and `alias_type`.
    if case .some(ref sbind) = ctx.state._decl_bindings.find(decl_id):
        if sbind.file_id.is_valid() and sbind.item_idx >= 0:
            if case .some(ref sit) = ctx.state._item_trees.find(sbind.file_id):
                var s_idx = Int(sbind.item_idx)
                if s_idx < len(sit.items):
                    if case .some(ref sgt) = ctx.state._green_trees.find(sbind.file_id):
                        var shdr_opt = _find_child(
                            sgt.arena[],
                            sit.items[s_idx].node_handle,
                            SyntaxKind.HEADER,
                        )
                        if case .some(shp) = shdr_opt:
                            var stoks = List[_FlatTok]()
                            _collect_leaf_non_trivia(
                                sgt.arena[], shp[0], UInt32(0), stoks, True
                            )
                            var eq_i = _find_top_level_tok(
                                stoks, 0, len(stoks), SyntaxKind.EQUAL
                            )
                            if eq_i >= 0 and eq_i + 1 < len(stoks):
                                var rhs_s = _unwrap_metatype_wrapper(
                                    _join_tok_text(
                                        sgt.arena[], stoks, eq_i + 1, len(stoks)
                                    )
                                )
                                if rhs_s.byte_length() > 0 and rhs_s != so.name:
                                    return (rhs_s, DeclId.INVALID)
    return (String(""), DeclId.INVALID)


def _resolve_alias_target_once(
    mut ctx: ResolverContext, mut sig_cache: SigMemoCache, decl_id: DeclId
) -> String:
    """Read the direct target expression of a `CoreDeclKind.ALIAS` declaration."""
    return _resolve_alias_target_step_decl(ctx, sig_cache, decl_id)[0]


def _base_alias_declared_type(mut ctx: ResolverContext, decl_id: DeclId) -> String:
    """Read the declared type annotation of an ALIAS decl from `FrozenBaseImage` or source CST.

    `sig/builder.mojo` blanks `sig.alias_type` whenever `d.value_expr != INVALID`
    and skips `: Type` on source parameterized `comptime` aliases like
    `is_trivially_deinitable[T: AnyType]: Bool = ...`.
    """
    if not decl_id.is_valid():
        return String("")
    var bidx = INVALID_RAW_ID
    var fid = FileId.INVALID
    var mod_name = String("")
    var sym_id = SymId.INVALID
    if case .some(ref bind) = ctx.state._decl_bindings.find(decl_id):
        bidx = bind.base_decl_idx
        fid = bind.file_id
        mod_name = bind.module_name
        sym_id = bind.name_sym
    if bidx != INVALID_RAW_ID and ctx.state.base_image:
        var img = ctx.state.base_image.value()
        if case .some(drec) = img.decl_record(bidx):
            if drec.kind == CoreDeclKind.ALIAS.code and drec.type_id != INVALID_RAW_ID:
                return _unwrap_metatype_wrapper(img.format_type(drec.type_id))
    # Fallback for source-loaded decls (`-I stdlib` shadows `.moimg` with source):
    # look up matching `ItemTree` entry's `DECL_COMPTIME`/`DECL_ALIAS` header `: Type`.
    if fid.is_valid() and sym_id.is_valid():
        var item_idx_i = -1
        if case .some(ref bind) = ctx.state._decl_bindings.find(decl_id):
            item_idx_i = Int(bind.item_idx)
        if case .some(ref it) = ctx.state._item_trees.find(fid):
            var match_idx = -1
            if item_idx_i >= 0 and item_idx_i < len(it.items):
                match_idx = item_idx_i
            else:
                for ii in range(len(it.items)):
                    ref entry = it.items[ii]
                    if (
                        entry.kind == ItemKind.COMPTIME
                        or entry.kind == ItemKind.ALIAS
                    ) and entry.name == sym_id:
                        match_idx = ii
                        break
            if match_idx >= 0:
                var start_off = Int(it.items[match_idx].anchor_rel_offset)
                var ft_opt = ctx.state.vfs.read(fid)
                if ft_opt:
                    var src_arc = ft_opt.value()
                    ref src = src_arc.get().text()
                    var sb = src.as_bytes()
                    var n = len(sb)
                    if start_off >= 0 and start_off < n:
                        var limit = min(n, start_off + 512)
                        var d = 0
                        var eq_p = -1
                        var col_p = -1
                        for si in range(start_off, limit):
                            var b = sb[si]
                            if b == UInt8(ord("[")) or b == UInt8(ord("(")) or b == UInt8(ord("{")):
                                d += 1
                            elif (b == UInt8(ord("]")) or b == UInt8(ord(")")) or b == UInt8(ord("}"))) and d > 0:
                                d -= 1
                            elif d == 0:
                                if b == UInt8(ord("=")):
                                    eq_p = si
                                    break
                                elif b == UInt8(ord(":")):
                                    col_p = si
                                elif b == UInt8(ord("\n")):
                                    break
                        if col_p >= 0 and eq_p > col_p + 1:
                            return _trim(String(src[byte=col_p + 1 : eq_p]))
    _ = mod_name
    return String("")


def _norm_type_ws(s: String) -> String:
    """Collapse ASCII whitespace and trailing commas inside `[...]` for type equality checks."""
    var bs = s.as_bytes()
    var n = len(bs)
    var out = String("")
    var run_start = 0
    for i in range(n):
        var b = bs[i]
        var skip = (
            b == UInt8(ord(" "))
            or b == UInt8(ord("\t"))
            or b == UInt8(ord("\n"))
            or b == UInt8(ord("\r"))
        )
        if not skip and b == UInt8(ord(",")):
            # Skip trailing comma before closing bracket/paren.
            var j = i + 1
            while j < n and (
                bs[j] == UInt8(ord(" "))
                or bs[j] == UInt8(ord("\t"))
                or bs[j] == UInt8(ord("\n"))
                or bs[j] == UInt8(ord("\r"))
            ):
                j += 1
            if j < n and (bs[j] == UInt8(ord("]")) or bs[j] == UInt8(ord(")"))):
                skip = True
        if skip:
            # Skipped bytes are ASCII (< 0x80), so i and i+1 are valid UTF-8 boundaries.
            if i > run_start:
                out += String(s[byte=run_start:i])
            run_start = i + 1
    if run_start < n:
        out += String(s[byte=run_start:n])
    return out^


def _has_name(list: List[String], target: String) -> Bool:
    for i in range(len(list)):
        if list[i] == target:
            return True
    return False


def _collect_leaf_non_trivia(
    arena: GreenArena,
    node: GreenHandle,
    base_abs: UInt32,
    mut out: List[_FlatTok],
    skip_decorators: Bool = True,
):
    if not node.is_node():
        var k = arena.child_kind(node)
        if not k.is_trivia() and k != SyntaxKind.TOK_EOF:
            out.append(_FlatTok(node, k, base_abs, base_abs + arena.child_text_len(node)))
        return
    var nk = arena.child_kind(node)
    if skip_decorators and nk == SyntaxKind.DECORATOR:
        return
    var off = base_abs
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        var tlen = arena.child_text_len(ch)
        if ch.is_node():
            _collect_leaf_non_trivia(arena, ch, off, out, skip_decorators)
        else:
            var ck = arena.child_kind(ch)
            if not ck.is_trivia() and ck != SyntaxKind.TOK_EOF:
                out.append(_FlatTok(ch, ck, off, off + tlen))
        off += tlen


def _extract_header_return_type(
    arena: GreenArena, decl_handle: GreenHandle
) -> Tuple[Bool, String]:
    """Extract `(has_explicit_return, return_type_text)` from a `DECL_FUNC` CST `HEADER`.

    Walks flattened leaf tokens past the function's own `[params]` and `(args)`
    so multiline params, comments, nested `def(...) -> ...` param bounds, and
    `where conforms_to(...)` clauses never corrupt the return type.
    """
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return (False, String(""))
    var toks = List[_FlatTok]()
    _collect_leaf_non_trivia(arena, hdr_opt.value()[0], hdr_opt.value()[1], toks, True)
    var n = len(toks)
    var i = 0
    # Skip `def` / `fn` / `async` / function name.
    while i < n and (
        toks[i].kind == SyntaxKind.KW_DEF
        or toks[i].kind == SyntaxKind.KW_FN
        or toks[i].kind == SyntaxKind.KW_ASYNC
    ):
        i += 1
    if i < n and _is_ident_token_kind(toks[i].kind):
        i += 1
    # Skip optional `[generic params]`.
    if i < n and toks[i].kind == SyntaxKind.L_BRACKET:
        var close_b = _find_matching_delim(toks, i, n)
        if close_b < 0:
            return (False, String(""))
        i = close_b + 1
    # Skip optional `{captures}` if placed before arg list.
    if i < n and toks[i].kind == SyntaxKind.L_BRACE:
        var close_c = _find_matching_delim(toks, i, n)
        if close_c < 0:
            return (False, String(""))
        i = close_c + 1
    # Skip function's own `(args)`.
    if i < n and toks[i].kind == SyntaxKind.L_PAREN:
        var close_p = _find_matching_delim(toks, i, n)
        if close_p < 0:
            return (False, String(""))
        i = close_p + 1
    else:
        return (False, String(""))
    # Scan effects / `-> RetType` stopping before `where`, `:`, or `{` at depth 0.
    var depth = 0
    while i < n:
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
            i += 1
            continue
        if k.is_close_delim():
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0:
            if k == SyntaxKind.KW_WHERE or k == SyntaxKind.COLON:
                return (False, String(""))
            if k == SyntaxKind.ARROW:
                var rs = i + 1
                var re = rs
                var rd = 0
                while re < n:
                    var rk = toks[re].kind
                    if rk.is_open_delim():
                        rd += 1
                    elif rk.is_close_delim() and rd > 0:
                        rd -= 1
                    elif rd == 0 and (
                        rk == SyntaxKind.KW_WHERE
                        or rk == SyntaxKind.COLON
                        or (
                            _is_ident_token_kind(rk)
                            and _node_text(arena, toks[re].handle) == "__accesses"
                        )
                    ):
                        break
                    re += 1
                if re > rs:
                    return (True, _join_tok_text(arena, toks, rs, re))
                return (False, String(""))
        i += 1
    return (False, String(""))


def _extract_header_accesses(
    arena: GreenArena, decl_handle: GreenHandle
) -> String:
    """Extract raw `__accesses(...)` text from a function header, or empty string."""
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return String("")
    var toks = List[_FlatTok]()
    _collect_leaf_non_trivia(arena, hdr_opt.value()[0], UInt32(0), toks, True)
    var n = len(toks)
    var depth = 0
    for i in range(n):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
            continue
        if k.is_close_delim():
            if depth > 0:
                depth -= 1
            continue
        if depth == 0 and k == SyntaxKind.COLON:
            break
        if (
            depth == 0
            and _is_ident_token_kind(k)
            and _node_text(arena, toks[i].handle) == "__accesses"
            and i + 1 < n
            and toks[i + 1].kind == SyntaxKind.L_PAREN
        ):
            var cp = _find_matching_delim(toks, i + 1, n)
            if cp > i + 1:
                var kept = List[String]()
                var cs = i + 2
                var cdepth = 0
                for j in range(i + 2, cp + 1):
                    var at_end = j == cp
                    var split = at_end
                    if not at_end:
                        var jk = toks[j].kind
                        if jk.is_open_delim():
                            cdepth += 1
                        elif jk.is_close_delim() and cdepth > 0:
                            cdepth -= 1
                        elif cdepth == 0 and jk == SyntaxKind.COMMA:
                            split = True
                    if split:
                        if j > cs:
                            var item = String("")
                            for q in range(cs, j):
                                if q > cs:
                                    var pk = toks[q - 1].kind
                                    if pk != SyntaxKind.DOT and toks[q].kind != SyntaxKind.DOT:
                                        item += " "
                                item += _node_text(arena, toks[q].handle)
                            if not item.endswith(".origin"):
                                kept.append(item^)
                        cs = j + 1
                if len(kept) == 0:
                    return String("")
                var out = String("__accesses(")
                for ki in range(len(kept)):
                    if ki > 0:
                        out += ", "
                    out += kept[ki]
                out += ")"
                return out^
    return String("")


def _extract_header_where_traits(
    arena: GreenArena, decl_handle: GreenHandle
) -> List[Tuple[String, String]]:
    """Extract `(target_type_expr, trait_name)` pairs from `where conforms_to(X, T)` clauses."""
    var out = List[Tuple[String, String]]()
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return out^
    var toks = List[_FlatTok]()
    _collect_leaf_non_trivia(arena, hdr_opt.value()[0], hdr_opt.value()[1], toks, True)
    var n = len(toks)
    var depth = 0
    var where_i = -1
    for i in range(n):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif depth == 0 and k == SyntaxKind.KW_WHERE:
            where_i = i + 1
            break
    if where_i < 0:
        return out^
    var i = where_i
    while i + 4 < n:
        if (
            (_is_ident_token_kind(toks[i].kind) or toks[i].kind == SyntaxKind.KW_CONFORMS_TO)
            and _node_text(arena, toks[i].handle) == "conforms_to"
            and toks[i + 1].kind == SyntaxKind.L_PAREN
        ):
            var cp = _find_matching_delim(toks, i + 1, n)
            if cp > i + 1:
                var segs = _split_top_level_commas(toks, i + 2, cp)
                if len(segs) >= 2:
                    var target = _trim(_join_tok_text(arena, toks, segs[0][0], segs[0][1]))
                    var trait_raw = _trim(_join_tok_text(arena, toks, segs[1][0], segs[1][1]))
                    var trait_base = _strip_type_params(_strip_outer_parens(trait_raw))
                    if target.byte_length() > 0 and trait_base.byte_length() > 0:
                        out.append((target, trait_base))
                i = cp + 1
                continue
        i += 1
    return out^


def _extract_header_params_and_args(
    arena: GreenArena, decl_handle: GreenHandle
) -> Tuple[
    List[Tuple[String, String, UInt32, UInt32]],
    List[Tuple[String, String, UInt32, UInt32]],
]:
    """Extract comment-free `(params, args)` from a `DECL_FUNC` CST `HEADER`."""
    var params = List[Tuple[String, String, UInt32, UInt32]]()
    var args = List[Tuple[String, String, UInt32, UInt32]]()
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return (params^, args^)
    var toks = List[_FlatTok]()
    _collect_leaf_non_trivia(arena, hdr_opt.value()[0], hdr_opt.value()[1], toks, True)
    var n = len(toks)
    var i = 0
    while i < n and (
        toks[i].kind == SyntaxKind.KW_DEF
        or toks[i].kind == SyntaxKind.KW_FN
        or toks[i].kind == SyntaxKind.KW_ASYNC
    ):
        i += 1
    if i < n and _is_ident_token_kind(toks[i].kind):
        i += 1
    if i < n and toks[i].kind == SyntaxKind.L_BRACKET:
        var close_b = _find_matching_delim(toks, i, n)
        if close_b > i:
            params = _parse_param_entries_from_slice(arena, toks, i + 1, close_b)
            i = close_b + 1
    if i < n and toks[i].kind == SyntaxKind.L_BRACE:
        var close_c = _find_matching_delim(toks, i, n)
        if close_c >= 0:
            i = close_c + 1
    if i < n and toks[i].kind == SyntaxKind.L_PAREN:
        var close_p = _find_matching_delim(toks, i, n)
        if close_p > i:
            args = _parse_param_entries_from_slice(arena, toks, i + 1, close_p)
    return (params^, args^)


def _parse_param_entries_from_slice(
    arena: GreenArena, toks: List[_FlatTok], start: Int, end: Int
) -> List[Tuple[String, String, UInt32, UInt32]]:
    """Extract `(name, type_annot_str, abs_start, len)` for each param in `[start:end]`."""
    var out = List[Tuple[String, String, UInt32, UInt32]]()
    var segs = _split_top_level_commas(toks, start, end)
    for si in range(len(segs)):
        var s = segs[si][0]
        var e = segs[si][1]
        while s < e and (
            toks[s].kind == SyntaxKind.STAR
            or toks[s].kind == SyntaxKind.STAR_STAR
            or toks[s].kind == SyntaxKind.SLASH
            or toks[s].kind == SyntaxKind.SLASH_SLASH
            or toks[s].kind == SyntaxKind.KW_READ
            or toks[s].kind == SyntaxKind.KW_MUT
            or toks[s].kind == SyntaxKind.KW_VAR
            or toks[s].kind == SyntaxKind.KW_OUT
            or toks[s].kind == SyntaxKind.KW_DEINIT
            or toks[s].kind == SyntaxKind.KW_BORROWED
            or toks[s].kind == SyntaxKind.KW_INOUT
            or toks[s].kind == SyntaxKind.KW_OWNED
            or toks[s].kind == SyntaxKind.KW_IMM
            or toks[s].kind == SyntaxKind.KW_REF
        ):
            var tk_s = toks[s].kind
            # Keep keywords like `mut` when used as the parameter name (`mut: Bool`).
            if (
                tk_s != SyntaxKind.STAR
                and tk_s != SyntaxKind.STAR_STAR
                and tk_s != SyntaxKind.SLASH
                and tk_s != SyntaxKind.SLASH_SLASH
                and s + 1 < e
                and (
                    toks[s + 1].kind == SyntaxKind.COLON
                    or toks[s + 1].kind == SyntaxKind.EQUAL
                    or toks[s + 1].kind == SyntaxKind.COMMA
                )
            ):
                break
            if (
                (
                    tk_s == SyntaxKind.KW_REF
                    or tk_s == SyntaxKind.KW_OUT
                    or tk_s == SyntaxKind.KW_VAR
                    or tk_s == SyntaxKind.KW_MUT
                )
                and s + 1 < e
                and toks[s + 1].kind == SyntaxKind.L_BRACKET
            ):
                var cb = _find_matching_delim(toks, s + 1, e)
                if cb > s:
                    s = cb + 1
                    continue
            s += 1
        if s >= e or not _is_ident_token_kind(toks[s].kind):
            continue
        var pname = _strip_backticks(_node_text(arena, toks[s].handle))
        if pname.byte_length() == 0 or pname == "_":
            continue
        var ty_str = String("")
        var eq_i = _find_top_level_tok(toks, s + 1, e, SyntaxKind.EQUAL)
        var rhs_end = eq_i if eq_i >= 0 else e
        var col_i = _find_top_level_tok(toks, s + 1, rhs_end, SyntaxKind.COLON)
        if col_i >= 0 and col_i + 1 < rhs_end:
            ty_str = _join_tok_text(arena, toks, col_i + 1, rhs_end)
        out.append(
            (pname, ty_str, toks[s].abs_start, toks[s].abs_end - toks[s].abs_start)
        )
    return out^


def _extract_header_out_result_names(
    arena: GreenArena, decl_handle: GreenHandle
) -> List[Tuple[String, String]]:
    """Extract named `out <name>: <Type>` return parameters (excluding `out self`)."""
    var out = List[Tuple[String, String]]()
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return out^
    var toks = List[_FlatTok]()
    _collect_leaf_non_trivia(arena, hdr_opt.value()[0], hdr_opt.value()[1], toks, True)
    var n = len(toks)
    var i = 0
    while i < n and (
        toks[i].kind == SyntaxKind.KW_DEF
        or toks[i].kind == SyntaxKind.KW_FN
        or toks[i].kind == SyntaxKind.KW_ASYNC
    ):
        i += 1
    if i < n and _is_ident_token_kind(toks[i].kind):
        i += 1
    if i < n and toks[i].kind == SyntaxKind.L_BRACKET:
        var cb = _find_matching_delim(toks, i, n)
        if cb > i:
            i = cb + 1
    if i < n and toks[i].kind == SyntaxKind.L_BRACE:
        var cc = _find_matching_delim(toks, i, n)
        if cc >= 0:
            i = cc + 1
    if i >= n or toks[i].kind != SyntaxKind.L_PAREN:
        return out^
    var cp = _find_matching_delim(toks, i, n)
    if cp <= i:
        return out^
    var segs = _split_top_level_commas(toks, i + 1, cp)
    for si in range(len(segs)):
        var s = segs[si][0]
        var e = segs[si][1]
        if s >= e or toks[s].kind != SyntaxKind.KW_OUT:
            continue
        var p = s + 1
        if p < e and toks[p].kind == SyntaxKind.L_BRACKET:
            var cb = _find_matching_delim(toks, p, e)
            if cb > p:
                p = cb + 1
        if p >= e or not _is_ident_token_kind(toks[p].kind):
            continue
        var pname = _strip_backticks(_node_text(arena, toks[p].handle))
        if pname.byte_length() == 0 or pname == "self" or pname == "_":
            continue
        var ty_str = String("")
        var eq_i = _find_top_level_tok(toks, p + 1, e, SyntaxKind.EQUAL)
        var rhs_end = eq_i if eq_i >= 0 else e
        var col_i = _find_top_level_tok(toks, p + 1, rhs_end, SyntaxKind.COLON)
        if col_i >= 0 and col_i + 1 < rhs_end:
            ty_str = _join_tok_text(arena, toks, col_i + 1, rhs_end)
        out.append((pname, ty_str))
    return out^


def _extract_type_decl_name_and_params(
    arena: GreenArena, decl_handle: GreenHandle, abs_off: UInt32
) -> Tuple[String, List[Tuple[String, String, UInt32, UInt32]]]:
    """Extract `(type_name, generic_params)` from a struct/trait/enum/union/extension header."""
    var params = List[Tuple[String, String, UInt32, UInt32]]()
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return (String(""), params^)
    var toks = List[_FlatTok]()
    _collect_leaf_non_trivia(
        arena, hdr_opt.value()[0], abs_off + hdr_opt.value()[1], toks, True
    )
    var n = len(toks)
    var i = 0
    while i < n:
        var k = toks[i].kind
        if (
            k == SyntaxKind.KW_STRUCT
            or k == SyntaxKind.KW_TRAIT
            or k == SyntaxKind.KW_ENUM
            or k == SyntaxKind.KW_UNION
            or k == SyntaxKind.KW_EXTENSION
        ):
            i += 1
            continue
        if _is_ident_token_kind(k):
            var nm = _strip_backticks(_node_text(arena, toks[i].handle))
            if nm == "__extension" or nm == "extension":
                i += 1
                continue
            if i + 1 < n and toks[i + 1].kind == SyntaxKind.L_BRACKET:
                var close_b = _find_matching_delim(toks, i + 1, n)
                if close_b > i + 1:
                    params = _parse_param_entries_from_slice(
                        arena, toks, i + 2, close_b
                    )
            return (nm, params^)
        i += 1
    return (String(""), params^)


def _extract_target_type_base(
    arena: GreenArena, toks: List[_FlatTok], start: Int, end: Int
) -> String:
    """Extract the head type/alias name from a `comptime X = Head[...]` RHS slice."""
    if start >= end:
        return String("")
    if not _is_ident_token_kind(toks[start].kind):
        return String("")
    var head = _strip_backticks(_node_text(arena, toks[start].handle))
    var j = start + 1
    while (
        j + 1 < end
        and toks[j].kind == SyntaxKind.DOT
        and _is_ident_token_kind(toks[j + 1].kind)
    ):
        head += "."
        head += _strip_backticks(_node_text(arena, toks[j + 1].handle))
        j += 2
    if j == end:
        return head
    if j < end and (
        toks[j].kind == SyntaxKind.SUBSCRIPT_LIST
        or toks[j].kind == SyntaxKind.L_BRACKET
    ):
        if toks[j].kind == SyntaxKind.SUBSCRIPT_LIST:
            j += 1
        else:
            var cb = _find_matching_delim(toks, j, end)
            j = cb + 1 if cb >= 0 else end
        if j == end:
            return head
    return String("")


def _resolve_relative_module_name(
    cur_mod: String, cur_pkg: String, is_pkg: Bool, dot_count: Int, rel_name: String
) -> String:
    """Resolve `from .foo import bar` / `from ..foo import bar` to a dotted module name."""
    if dot_count <= 0:
        return rel_name
    var base = cur_pkg
    if is_pkg and cur_mod.byte_length() > 0:
        base = cur_mod
    elif base.byte_length() == 0 and cur_mod.byte_length() > 0:
        var bs = cur_mod.as_bytes()
        var last_dot = -1
        for i in range(len(bs)):
            if bs[i] == UInt8(ord(".")):
                last_dot = i
        if last_dot > 0:
            base = String(cur_mod[byte=0:last_dot])
    var up = dot_count - 1
    while up > 0 and base.byte_length() > 0:
        var bs = base.as_bytes()
        var last_dot = -1
        for i in range(len(bs)):
            if bs[i] == UInt8(ord(".")):
                last_dot = i
        if last_dot >= 0:
            var parent = String(base[byte=0:last_dot])
            base = parent^
        else:
            base = String("")
        up -= 1
    if base.byte_length() == 0:
        return rel_name
    if rel_name.byte_length() == 0:
        return base
    return String(t"{base}.{rel_name}")


def _intern_type_for_name(
    mut body: TypedBody, name: String, decl_id: DeclId = DeclId.INVALID
) -> TypeId:
    """Intern an alias-preserving `TypeId` inside `body.ir.types`."""
    if name.byte_length() == 0:
        return TypeId.INVALID
    if name == "<error>":
        return ERROR_TYPE_ID
    if name == "None" or name == "NoneType":
        return body.ir.types.void_type()
    if name == "Never":
        return body.ir.types.never_type()
    if name == "Bool":
        return body.ir.types.bool_type()
    if name == "IntLiteral":
        return body.ir.types.int_literal_type()
    if name == "FloatLiteral":
        return body.ir.types.float_literal_type()
    if name == "StringLiteral" or (
        name.byte_length() >= 14 and String(name[byte=0:14]) == "StringLiteral["
    ):
        return body.ir.types.string_literal_type()
    if name == "Int":
        # Preserve alias name "Int" — never collapse to SIMD[DType.int, 1].
        var sym = body.ir.intern_str("Int")
        var underlying = body.ir.types.int_type(UInt32(64), False)
        return body.ir.types.alias_ref(decl_id, sym, underlying)
    if name == "UInt":
        var sym = body.ir.intern_str("UInt")
        var underlying = body.ir.types.int_type(UInt32(64), True)
        return body.ir.types.alias_ref(decl_id, sym, underlying)
    if name == "Float64":
        var sym = body.ir.intern_str("Float64")
        var underlying = body.ir.types.float_type(UInt32(64))
        return body.ir.types.alias_ref(decl_id, sym, underlying)
    if name == "Float32":
        var sym = body.ir.intern_str("Float32")
        var underlying = body.ir.types.float_type(UInt32(32))
        return body.ir.types.alias_ref(decl_id, sym, underlying)
    if name == "SIMD" or name == "Scalar":
        var sym = body.ir.intern_str(name)
        var dt = body.ir.types.dtype_type(body.ir.intern_str("DType"))
        return body.ir.types.simd_type(dt, name_sym=sym)
    if name == "DType":
        return body.ir.types.dtype_type(body.ir.intern_str("DType"))
    var sym = body.ir.intern_str(name)
    return body.ir.types.struct_type(decl_id, sym)


# ===-----------------------------------------------------------------------===#
# Compound-header, linear-trait, and fallthrough CST helpers
# ===-----------------------------------------------------------------------===#


def _compound_lead_keyword(
    arena: GreenArena, node: GreenHandle, abs_off: UInt32
) -> Tuple[SyntaxKind, Bool]:
    var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
    if not hdr_opt:
        return (SyntaxKind.ERROR, False)
    var toks = _collect_non_trivia(arena, hdr_opt.value()[0], abs_off + hdr_opt.value()[1])
    if len(toks) == 0:
        return (SyntaxKind.ERROR, False)
    if toks[0].kind == SyntaxKind.KW_COMPTIME and len(toks) > 1:
        return (toks[1].kind, True)
    return (toks[0].kind, False)


def _has_explicit_destroy_decorator(
    arena: GreenArena, decl_handle: GreenHandle
) -> Bool:
    if not decl_handle.is_node():
        return False
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return False
    var hdr = hdr_opt.value()[0]
    for i in range(arena.node_child_count(hdr)):
        var ch = arena.node_child_at(hdr, i)
        if arena.child_kind(ch) != SyntaxKind.DECORATOR:
            continue
        var raw = _node_text(arena, ch)
        if "explicit_destroy" in raw:
            return True
    return False


def _has_decorator_substr(
    arena: GreenArena, decl_handle: GreenHandle, needle: StaticString
) -> Bool:
    if not decl_handle.is_node():
        return False
    for i in range(arena.node_child_count(decl_handle)):
        var ch = arena.node_child_at(decl_handle, i)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.DECORATOR:
            if needle in _node_text(arena, ch):
                return True
        elif ck == SyntaxKind.HEADER:
            for j in range(arena.node_child_count(ch)):
                var hch = arena.node_child_at(ch, j)
                if arena.child_kind(hch) == SyntaxKind.DECORATOR:
                    if needle in _node_text(arena, hch):
                        return True
    return False


def _extract_explicit_destroy_message(
    arena: GreenArena, decl_handle: GreenHandle
) -> Optional[String]:
    if not decl_handle.is_node():
        return None
    var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
    if not hdr_opt:
        return None
    var hdr = hdr_opt.value()[0]
    for i in range(arena.node_child_count(hdr)):
        var ch = arena.node_child_at(hdr, i)
        if arena.child_kind(ch) != SyntaxKind.DECORATOR:
            continue
        var raw = _node_text(arena, ch)
        if "explicit_destroy" not in raw:
            continue
        var bs = raw.as_bytes()
        for j in range(len(bs)):
            if bs[j] == UInt8(ord('"')) or bs[j] == UInt8(ord("'")):
                var q = bs[j]
                var k = j + 1
                while k < len(bs):
                    if bs[k] == UInt8(ord("\\")) and k + 1 < len(bs):
                        k += 2
                        continue
                    if bs[k] == q:
                        return Optional(String(raw[byte = j + 1 : k]))
                    k += 1
                break
    return None


def _detect_linear_trait_clause(
    arena: GreenArena, htoks: List[_FlatTok], start: Int, end: Int
) -> Tuple[Bool, Optional[String]]:
    """Detect `not Deinitable [else "..."]` or `Deinitable where False [else "..."]`."""
    var is_linear = False
    var custom_msg: Optional[String] = None
    var i = start
    while i < end:
        var k = htoks[i].kind
        if k == SyntaxKind.KW_NOT and i + 1 < end:
            if _is_ident_token_kind(htoks[i + 1].kind) and _node_text(arena, htoks[i + 1].handle) == "Deinitable":
                is_linear = True
                if i + 3 < end and htoks[i + 2].kind == SyntaxKind.KW_ELSE and htoks[i + 3].kind.is_string_literal():
                    custom_msg = Optional(_strip_string_literal_value(_node_text(arena, htoks[i + 3].handle)))
                break
        if _is_ident_token_kind(k) and _node_text(arena, htoks[i].handle) == "Deinitable":
            if (
                i + 2 < end
                and htoks[i + 1].kind == SyntaxKind.KW_WHERE
                and _node_text(arena, htoks[i + 2].handle) == "False"
            ):
                is_linear = True
                if i + 4 < end and htoks[i + 3].kind == SyntaxKind.KW_ELSE and htoks[i + 4].kind.is_string_literal():
                    custom_msg = Optional(_strip_string_literal_value(_node_text(arena, htoks[i + 4].handle)))
                break
        i += 1
    return (is_linear, custom_msg^)


def _strip_ref_prefix(name: String) -> String:
    """Strip leading `ref[...] ` / `ref ` / `mut ` / `read ` / `var ` qualifiers from a type name."""
    var s = _trim(_strip_outer_parens(name))
    var bs = s.as_bytes()
    if len(bs) >= 4 and bs[0] == UInt8(ord("r")) and bs[1] == UInt8(ord("e")) and bs[2] == UInt8(ord("f")):
        if bs[3] == UInt8(ord("[")):
            var d = 0
            for i in range(3, len(bs)):
                if bs[i] == UInt8(ord("[")):
                    d += 1
                elif bs[i] == UInt8(ord("]")):
                    d -= 1
                    if d == 0:
                        var rest = _trim(String(s[byte = i + 1 : len(bs)]))
                        if rest.byte_length() > 0:
                            return _strip_outer_parens(rest)
                        break
        elif bs[3] == UInt8(ord(" ")):
            var rest = _trim(String(s[byte = 4 : len(bs)]))
            if rest.byte_length() > 0:
                return _strip_outer_parens(rest)
    return s


def _is_postfix_caret(toks: List[_FlatTok], pos: Int, end: Int) -> Bool:
    """Distinguish postfix transfer `x^` from binary bitwise XOR `x ^ y`."""
    if pos + 1 >= end:
        return True
    var nk = toks[pos + 1].kind
    if (
        nk == SyntaxKind.DOT
        or nk == SyntaxKind.COMMA
        or nk == SyntaxKind.COLON
        or nk == SyntaxKind.SEMI
        or nk == SyntaxKind.R_PAREN
        or nk == SyntaxKind.R_BRACKET
        or nk == SyntaxKind.R_BRACE
        or nk == SyntaxKind.EQUAL
        or nk == SyntaxKind.KW_IF
        or nk == SyntaxKind.KW_ELSE
        or nk == SyntaxKind.KW_FOR
        or nk == SyntaxKind.KW_IN
        or nk == SyntaxKind.KW_AND
        or nk == SyntaxKind.KW_OR
        or nk == SyntaxKind.KW_IS
        or nk == SyntaxKind.KW_AS
        or _is_comparison_op(nk)
        or nk == SyntaxKind.PLUS
        or nk == SyntaxKind.MINUS
        or nk == SyntaxKind.STAR
        or nk == SyntaxKind.STAR_STAR
        or nk == SyntaxKind.SLASH
        or nk == SyntaxKind.SLASH_SLASH
        or nk == SyntaxKind.PERCENT
        or nk == SyntaxKind.AT
        or nk == SyntaxKind.PIPE
        or nk == SyntaxKind.AMP
        or nk == SyntaxKind.LSHIFT
        or nk == SyntaxKind.RSHIFT
    ):
        return True
    return False


def _stmt_slice_may_fall_through(
    arena: GreenArena, toks: List[_FlatTok], start: Int, end: Int
) -> Bool:
    """Conservative check: False only when a statement definitely exits/terminates."""
    if start >= end:
        return True
    var k0 = toks[start].kind
    if k0 == SyntaxKind.KW_RETURN or k0 == SyntaxKind.KW_RAISE:
        return False
    if k0 == SyntaxKind.KW_COMPTIME and start + 1 < end and (
        toks[start + 1].kind == SyntaxKind.KW_ASSERT
        or toks[start + 1].kind == SyntaxKind.KW_MATCH
        or toks[start + 1].kind == SyntaxKind.KW_IF
    ):
        return False
    if k0 == SyntaxKind.ELLIPSIS:
        # Abstract/stub method (`def foo() -> Int: ...`).
        return False
    for i in range(start, end):
        if _is_ident_token_kind(toks[i].kind):
            var t = _node_text(arena, toks[i].handle)
            if (
                t == "__mlir_op"
                or t == "abort"
                or t == "_abort_base"
                or t == "trap"
                or t == "exit"
                or t == "rebind"
                or t == "constrained"
                or t == "unsupported_target_error"
            ):
                return False
        elif toks[i].kind == SyntaxKind.CALL_EXPR:
            var ctoks = List[_FlatTok]()
            _collect_leaf_non_trivia(arena, toks[i].handle, toks[i].abs_start, ctoks, True)
            for ci in range(len(ctoks)):
                if _is_ident_token_kind(ctoks[ci].kind):
                    var ct = _node_text(arena, ctoks[ci].handle)
                    if (
                        ct == "__mlir_op"
                        or ct == "abort"
                        or ct == "_abort_base"
                        or ct == "trap"
                        or ct == "exit"
                        or ct == "rebind"
                        or ct == "constrained"
                        or ct == "unsupported_target_error"
                    ):
                        return False
    return True


def _block_may_fall_through(
    arena: GreenArena, blk_handle: GreenHandle, blk_abs: UInt32
) -> Bool:
    """Conservative fallthrough check matching upstream `return expected at end of function with results`."""
    if not blk_handle.is_node():
        return True
    var n = arena.node_child_count(blk_handle)
    var saw_any_stmt = False
    var saw_non_pass_stmt = False
    var off = blk_abs
    var i = 0
    while i < n:
        var ch = arena.node_child_at(blk_handle, i)
        var tlen = arena.child_text_len(ch)
        var ck = arena.child_kind(ch)
        if ck == SyntaxKind.TRIVIA_GROUP or ck == SyntaxKind.DECORATOR:
            off += tlen
            i += 1
            continue
        if ck == SyntaxKind.STMT_LINE:
            var toks = _collect_non_trivia(arena, ch, off)
            if len(toks) > 0:
                # Ignore standalone docstring literal as stub check.
                if (
                    not saw_any_stmt
                    and len(toks) == 1
                    and toks[0].kind.is_string_literal()
                ):
                    off += tlen
                    i += 1
                    continue
                if len(toks) == 1 and (
                    toks[0].kind == SyntaxKind.ELLIPSIS
                    or toks[0].kind == SyntaxKind.KW_PASS
                ):
                    saw_any_stmt = True
                    if toks[0].kind == SyntaxKind.ELLIPSIS:
                        return False
                    off += tlen
                    i += 1
                    continue
                saw_any_stmt = True
                saw_non_pass_stmt = True
                if not _stmt_slice_may_fall_through(arena, toks, 0, len(toks)):
                    return False
                for ti in range(len(toks)):
                    if toks[ti].kind == SyntaxKind.SEMI and ti + 1 < len(toks):
                        if not _stmt_slice_may_fall_through(arena, toks, ti + 1, len(toks)):
                            return False
        elif (
            ck == SyntaxKind.DECL_VAR
            or ck == SyntaxKind.DECL_ALIAS
            or ck == SyntaxKind.DECL_COMPTIME
            or ck == SyntaxKind.DECL_FUNC
        ):
            if ck == SyntaxKind.DECL_VAR:
                saw_any_stmt = True
                saw_non_pass_stmt = True
            var d_hdr = _find_child(arena, ch, SyntaxKind.HEADER)
            if case .some(dhp) = d_hdr:
                var dtoks = _collect_non_trivia(arena, dhp[0], off + dhp[1])
                if ck == SyntaxKind.DECL_COMPTIME:
                    for dti in range(len(dtoks)):
                        if (
                            dtoks[dti].kind == SyntaxKind.KW_MATCH
                            or dtoks[dti].kind == SyntaxKind.KW_IF
                            or dtoks[dti].kind == SyntaxKind.KW_ASSERT
                        ):
                            return False
                if ck == SyntaxKind.DECL_VAR and not _stmt_slice_may_fall_through(
                    arena, dtoks, 0, len(dtoks)
                ):
                    return False
        elif ck == SyntaxKind.COMPOUND_STMT:
            saw_any_stmt = True
            saw_non_pass_stmt = True
            var lead = _compound_lead_keyword(arena, ch, off)
            var kw = lead[0]
            var is_ct = lead[1]
            # Conservatively treat `comptime if`, `match`, `while True`, `try`, and `__mlir_region`
            # as non-falling-through to guarantee zero false positives on stdlib/kernels.
            if is_ct or kw == SyntaxKind.KW_MATCH or kw == SyntaxKind.KW_TRY or kw == SyntaxKind.KW_MLIR_REGION:
                return False
            if kw == SyntaxKind.KW_WITH:
                var w_blk = _find_child(arena, ch, SyntaxKind.BLOCK)
                if case .some(wbp) = w_blk:
                    if not _block_may_fall_through(arena, wbp[0], off + wbp[1]):
                        return False
                off += tlen
                i += 1
                continue
            if kw == SyntaxKind.KW_WHILE:
                var wh_hdr = _find_child(arena, ch, SyntaxKind.HEADER)
                if case .some(whp) = wh_hdr:
                    var wtoks = _collect_non_trivia(arena, whp[0], off + whp[1])
                    if len(wtoks) >= 2 and _node_text(arena, wtoks[1].handle) == "True":
                        return False
            if kw == SyntaxKind.KW_IF:
                var all_exit = True
                var has_else = False
                var arm_blk = _find_child(arena, ch, SyntaxKind.BLOCK)
                if case .some(abp) = arm_blk:
                    if _block_may_fall_through(arena, abp[0], off + abp[1]):
                        all_exit = False
                else:
                    var ahdr = _find_child(arena, ch, SyntaxKind.HEADER)
                    if case .some(ahp) = ahdr:
                        var atoks = _collect_non_trivia(arena, ahp[0], off + ahp[1])
                        var ci = _find_top_level_tok(atoks, 0, len(atoks), SyntaxKind.COLON)
                        if ci >= 0 and ci + 1 < len(atoks):
                            if _stmt_slice_may_fall_through(arena, atoks, ci + 1, len(atoks)):
                                all_exit = False
                        else:
                            all_exit = False
                var next_off = off + tlen
                var j = i + 1
                while j < n:
                    var nch = arena.node_child_at(blk_handle, j)
                    var nlen = arena.child_text_len(nch)
                    var nck = arena.child_kind(nch)
                    if nck == SyntaxKind.TRIVIA_GROUP:
                        next_off += nlen
                        j += 1
                        continue
                    if nck == SyntaxKind.COMPOUND_STMT:
                        var nkw = _compound_lead_keyword(arena, nch, next_off)[0]
                        if nkw == SyntaxKind.KW_ELIF or nkw == SyntaxKind.KW_ELSE:
                            if nkw == SyntaxKind.KW_ELSE:
                                has_else = True
                            var nb = _find_child(arena, nch, SyntaxKind.BLOCK)
                            if case .some(nbp) = nb:
                                if _block_may_fall_through(arena, nbp[0], next_off + nbp[1]):
                                    all_exit = False
                            else:
                                var nh = _find_child(arena, nch, SyntaxKind.HEADER)
                                if case .some(nhp) = nh:
                                    var ntoks = _collect_non_trivia(arena, nhp[0], next_off + nhp[1])
                                    var nci = _find_top_level_tok(ntoks, 0, len(ntoks), SyntaxKind.COLON)
                                    if nci >= 0 and nci + 1 < len(ntoks):
                                        if _stmt_slice_may_fall_through(arena, ntoks, nci + 1, len(ntoks)):
                                            all_exit = False
                                    else:
                                        all_exit = False
                            next_off += nlen
                            j += 1
                            if nkw == SyntaxKind.KW_ELSE:
                                break
                            continue
                    break
                if has_else and all_exit:
                    return False
                off = next_off
                i = j
                continue
        off += tlen
        i += 1
    return saw_non_pass_stmt


# ===-----------------------------------------------------------------------===#
# FileSemaTables (shared read-mostly Pass-1 tables & per-file lookup caches)
# ===-----------------------------------------------------------------------===#


def _pin_alive[T: AnyType](ref x: T):
    """Extend `x`'s lexical lifetime past `unsafe_origin_cast` borrows."""
    from std.sys import inlined_assembly

    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=x))


struct _TopLevelTypeInfo(Copyable, Movable):
    var tname: String
    var decl_id: DeclId
    var is_enum_or_union: Bool
    var gparams: List[Tuple[String, String, UInt32, UInt32]]
    var deferred_diags: List[Tuple[String, String, UInt32, UInt32]]

    def __init__(
        out self,
        tname: String = "",
        decl_id: DeclId = DeclId.INVALID,
        is_enum_or_union: Bool = False,
        gparams: List[Tuple[String, String, UInt32, UInt32]] = List[
            Tuple[String, String, UInt32, UInt32]
        ](),
        deferred_diags: List[Tuple[String, String, UInt32, UInt32]] = List[
            Tuple[String, String, UInt32, UInt32]
        ](),
    ):
        self.tname = tname
        self.decl_id = decl_id
        self.is_enum_or_union = is_enum_or_union
        self.gparams = gparams.copy()
        self.deferred_diags = deferred_diags.copy()


struct FileSemaTables(Copyable, Movable):
    """Reusable Pass-1 per-file semantic tables & resolver caches.

    Built once by `prepare_file_sema_tables` and shared via non-owning pointer
    inside `_BodyChecker` across all top-level functions and method bodies in
    `check_file_bodies_with_tables`, avoiding O(N_funcs^2) deep copies and
    per-function `StringInterner` allocations.
    """

    var file_id: FileId
    var file_path: String
    var mod_name: String
    var has_base_image: Bool
    var scope: ModuleScope
    var prelude_scope: Optional[ModuleScope]
    var local_fn_sigs: Dict[String, List[DeclSignature]]
    var local_decorators: Dict[String, DecoratorInfo]
    var local_struct_members: Dict[String, Dict[String, _MemberInfo]]
    var local_struct_life_infos: Dict[String, _StructLifeInfo]
    var local_alias_targets: Dict[String, String]
    var local_struct_traits: Dict[String, List[String]]
    var file_scope_symbols: Dict[String, LocalBinding]
    var enum_infos: Dict[String, _EnumOrUnionInfo]
    var top_level_fn_sigs: Dict[UInt32, DeclSignature]
    var top_level_type_infos: Dict[UInt32, _TopLevelTypeInfo]
    var interner: StringInterner
    var synced_rev: UInt64
    var resolved_sym_cache: Dict[
        String, Tuple[List[ResolvedSymbol], IndeterminateReason]
    ]
    var member_entries: List[AnalysisResult[List[ResolvedSymbol]]]
    var member_cache: Dict[String, Int]
    var alias_step_cache: Dict[UInt32, Tuple[String, DeclId]]
    var trait_member_cache: Dict[String, Bool]
    var owner_type_decl_cache: Dict[String, DeclId]

    def __init__(
        out self,
        file_id: FileId,
        file_path: String,
        mod_name: String,
        has_base_image: Bool,
        scope: ModuleScope,
        prelude_scope: Optional[ModuleScope] = None,
    ):
        self.file_id = file_id
        self.file_path = file_path
        self.mod_name = mod_name
        self.has_base_image = has_base_image
        self.scope = scope.copy()
        self.prelude_scope = prelude_scope.copy()
        self.local_fn_sigs = Dict[String, List[DeclSignature]]()
        self.local_decorators = Dict[String, DecoratorInfo]()
        self.local_struct_members = Dict[String, Dict[String, _MemberInfo]]()
        self.local_struct_life_infos = Dict[String, _StructLifeInfo]()
        self.local_alias_targets = Dict[String, String]()
        self.local_struct_traits = Dict[String, List[String]]()
        self.file_scope_symbols = Dict[String, LocalBinding]()
        self.enum_infos = Dict[String, _EnumOrUnionInfo]()
        self.top_level_fn_sigs = Dict[UInt32, DeclSignature]()
        self.top_level_type_infos = Dict[UInt32, _TopLevelTypeInfo]()
        self.interner = StringInterner()
        self.synced_rev = UInt64(0)
        self.resolved_sym_cache = Dict[
            String, Tuple[List[ResolvedSymbol], IndeterminateReason]
        ]()
        self.member_entries = List[AnalysisResult[List[ResolvedSymbol]]]()
        self.member_cache = Dict[String, Int]()
        self.alias_step_cache = Dict[UInt32, Tuple[String, DeclId]]()
        self.trait_member_cache = Dict[String, Bool]()
        self.owner_type_decl_cache = Dict[String, DeclId]()

    def clear_lookup_caches(mut self):
        self.resolved_sym_cache.clear()
        self.member_entries.clear()
        self.member_cache.clear()
        self.alias_step_cache.clear()
        self.trait_member_cache.clear()
        self.owner_type_decl_cache.clear()

    def sync_revision(mut self, rev: UInt64):
        if rev != self.synced_rev:
            self.clear_lookup_caches()
            self.synced_rev = rev


# ===-----------------------------------------------------------------------===#
# Iterative expression-synthesis continuation frames (O(1) C-stack depth)
# ===-----------------------------------------------------------------------===#

comptime _EF_EXPR: UInt8 = 1
comptime _EF_EXPR_CONV: UInt8 = 2
comptime _EF_IF_THEN: UInt8 = 3
comptime _EF_IF_COND: UInt8 = 4
comptime _EF_IF_ELSE: UInt8 = 5
comptime _EF_WALRUS_DONE: UInt8 = 6
comptime _EF_BINOP_START: UInt8 = 7
comptime _EF_BINOP_LOOP: UInt8 = 8
comptime _EF_UNARY_APPLY: UInt8 = 9
comptime _EF_POSTFIX_LOOP: UInt8 = 10
comptime _EF_CALL_EXPR_ENTER: UInt8 = 11
comptime _EF_CALL_EXPR_LOOP: UInt8 = 12
comptime _EF_CALL_START: UInt8 = 13
comptime _EF_CALL_ARG_NEXT: UInt8 = 14
comptime _EF_SUBSCRIPT_START: UInt8 = 15
comptime _EF_SUBSCRIPT_SEG_NEXT: UInt8 = 16
comptime _EF_ATOM_CALL_AFTER_CALLEE: UInt8 = 17
comptime _EF_ATOM_ATTR_AFTER_BASE: UInt8 = 18
comptime _EF_PAREN_CALL_AFTER_BASE: UInt8 = 19
comptime _EF_TUPLE_SEG_NEXT: UInt8 = 20
comptime _EF_LIST_SEG_NEXT: UInt8 = 21
comptime _EF_COMP_STEP: UInt8 = 22
comptime _EF_BRACE_COMP_AFTER_ITER: UInt8 = 23
comptime _EF_BRACE_SEG_NEXT: UInt8 = 24
comptime _EF_POP_SCOPE_RET_INDET: UInt8 = 25
comptime _EF_RELEASE_TOK: UInt8 = 26


struct _ExprFrame(Copyable, Movable):
    """Heap-pooled continuation frame for stack-safe `_synth_expr_slice`."""

    var kind: UInt8
    var tok_id: Int
    var start: Int
    var end: Int
    var pos: Int
    var dest: ExprDest
    var depth_delta: UInt8
    var flags: UInt8
    var i0: Int
    var i1: Int
    var i2: Int
    var pool_id: Int
    var aux_id: Int
    var aux2: Int
    var s_tp: Int
    var s_sp: Int
    var s_cop: Int
    var s_iop: Int
    var s_iap: Int
    var s_itp: Int
    var s_typ: Int
    var u0: UInt32
    var u1: UInt32
    var u2: UInt32
    var h0: GreenHandle
    var op_k: SyntaxKind
    var val0: _ExprVal
    var s0: String

    def __init__(
        out self,
        kind: UInt8,
        tok_id: Int = -1,
        start: Int = 0,
        end: Int = 0,
        pos: Int = 0,
        dest: ExprDest = ExprDest(),
        depth_delta: UInt8 = UInt8(0),
        flags: UInt8 = UInt8(0),
        i0: Int = 0,
        i1: Int = 0,
        i2: Int = 0,
        pool_id: Int = -1,
        aux_id: Int = -1,
        aux2: Int = -1,
        s_tp: Int = 0,
        s_sp: Int = 0,
        s_cop: Int = 0,
        s_iop: Int = 0,
        s_iap: Int = 0,
        s_itp: Int = 0,
        s_typ: Int = 0,
        u0: UInt32 = UInt32(0),
        u1: UInt32 = UInt32(0),
        u2: UInt32 = UInt32(0),
        h0: GreenHandle = GreenHandle.INVALID,
        op_k: SyntaxKind = SyntaxKind.TOK_EOF,
        val0: _ExprVal = _ExprVal(),
        s0: String = "",
    ):
        self.kind = kind
        self.tok_id = tok_id
        self.start = start
        self.end = end
        self.pos = pos
        self.dest = dest.copy()
        self.depth_delta = depth_delta
        self.flags = flags
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.pool_id = pool_id
        self.aux_id = aux_id
        self.aux2 = aux2
        self.s_tp = s_tp
        self.s_sp = s_sp
        self.s_cop = s_cop
        self.s_iop = s_iop
        self.s_iap = s_iap
        self.s_itp = s_itp
        self.s_typ = s_typ
        self.u0 = u0
        self.u1 = u1
        self.u2 = u2
        self.h0 = h0
        self.op_k = op_k
        self.val0 = val0.copy()
        self.s0 = s0


# ===-----------------------------------------------------------------------===#
# _BodyChecker (stateful per-body checker owning local scopes & IR cursor)
# ===-----------------------------------------------------------------------===#


struct _BodyChecker(Deinitable, not Movable):
    var file_id: FileId
    var file_path: String
    var line_index_ptr: MutPointer[FileLineIndex, MutUnsafeUntrackedOrigin]
    var tables_ptr: MutPointer[FileSemaTables, MutUnsafeUntrackedOrigin]
    var sig_cache_ptr: MutPointer[SigMemoCache, MutUnsafeUntrackedOrigin]
    var options: CheckBodyOptions
    var cancel: CancelToken
    var body: TypedBody
    var scopes: List[_ScopeFrame]
    var fn_stack: List[_FnFrame]
    var type_stack: List[_TypeCtxFrame]
    var cur_block: BlockId
    var cur_region: RegionId
    var fuel: UInt32
    var expr_depth: Int
    var _expr_too_deep_diagnosed: Bool
    var _expr_frames: List[_ExprFrame]
    var _expr_tok_pool: List[List[_FlatTok]]
    var _expr_segs_pool: List[List[Tuple[Int, Int]]]
    var _expr_call_ops_pool: List[List[CallOperand]]
    var _expr_ir_ops_pool: List[List[ValueId]]
    var _expr_ir_arg_idxs_pool: List[List[Int]]
    var _expr_ir_arg_xfers_pool: List[List[Bool]]
    var _expr_type_ids_pool: List[List[TypeId]]
    var _expr_unary_pool: List[List[Tuple[Bool, UInt32]]]
    var _expr_tok_used: Int
    var _expr_segs_used: Int
    var _expr_call_ops_used: Int
    var _expr_ir_ops_used: Int
    var _expr_ir_arg_idxs_used: Int
    var _expr_ir_arg_xfers_used: Int
    var _expr_type_ids_used: Int
    var _expr_unary_used: Int
    var _overlay_enum_infos: Dict[String, _EnumOrUnionInfo]
    var _overlay_decorators: Dict[String, DecoratorInfo]
    var _overlay_fn_sigs: Dict[String, List[DeclSignature]]
    var _overlay_struct_members: Dict[String, Dict[String, _MemberInfo]]
    var _overlay_struct_life_infos: Dict[String, _StructLifeInfo]
    var _overlay_alias_targets: Dict[String, String]
    var _overlay_struct_traits: Dict[String, List[String]]
    var _overlay_file_scope_symbols: Dict[String, LocalBinding]
    var _mutate_tables: Bool
    var _collect_deferred_type_diags: Bool
    var _lowered_callee_decls: Dict[String, DeclId]
    var _blk_ops_buf: List[List[OpId]]
    var _has_mlir_op: Bool
    var _suppress_getattr_end: UInt32
    var _emit_method_bodies: Bool
    var _is_method_body_root: Bool
    var extra_bodies: List[TypedBody]
    var in_comptime_branch: Bool
    var stop_for_completion: Bool
    var _has_base_image: Bool
    var _imm_pattern_names: Set[String]
    var _forward_var_names: Set[String]
    var _in_comptime_rhs: Bool
    var _ref_def_ops: Dict[UInt32, OpId]
    var _cur_field_allow_legacy_any_origin: Bool
    var _fn_has_comptime_intrinsic: Bool

    def __init__(
        out self,
        file_id: FileId,
        file_path: String,
        line_index_ptr: MutPointer[FileLineIndex, MutUnsafeUntrackedOrigin],
        tables_ptr: MutPointer[FileSemaTables, MutUnsafeUntrackedOrigin],
        sig_cache_ptr: MutPointer[SigMemoCache, MutUnsafeUntrackedOrigin],
        options: CheckBodyOptions,
        cancel: CancelToken,
        anchor_offset: UInt32,
        body_name: String,
        fn_decl_id: DeclId,
        has_base_image: Bool,
        mutate_tables: Bool = False,
        collect_deferred_type_diags: Bool = False,
    ):
        self.file_id = file_id
        self.file_path = file_path
        self.line_index_ptr = line_index_ptr
        self.tables_ptr = tables_ptr
        self.sig_cache_ptr = sig_cache_ptr
        self.options = options.copy()
        self.cancel = cancel.copy()
        self.body = TypedBody(
            file_id=file_id,
            file_path=file_path,
            anchor_offset=anchor_offset,
            body_name=body_name,
            fn_decl_id=fn_decl_id,
        )
        self.cur_region = self.body.region_id
        self.cur_block = self.body.entry_block
        self.scopes = List[_ScopeFrame]()
        self.scopes.append(_ScopeFrame(UInt32(0)))
        self.fn_stack = List[_FnFrame]()
        self.type_stack = List[_TypeCtxFrame]()
        self.fuel = options.fuel_limit
        self.expr_depth = 0
        self._expr_too_deep_diagnosed = False
        self._expr_frames = List[_ExprFrame]()
        self._expr_tok_pool = List[List[_FlatTok]]()
        self._expr_segs_pool = List[List[Tuple[Int, Int]]]()
        self._expr_call_ops_pool = List[List[CallOperand]]()
        self._expr_ir_ops_pool = List[List[ValueId]]()
        self._expr_ir_arg_idxs_pool = List[List[Int]]()
        self._expr_ir_arg_xfers_pool = List[List[Bool]]()
        self._expr_type_ids_pool = List[List[TypeId]]()
        self._expr_unary_pool = List[List[Tuple[Bool, UInt32]]]()
        self._expr_tok_used = 0
        self._expr_segs_used = 0
        self._expr_call_ops_used = 0
        self._expr_ir_ops_used = 0
        self._expr_ir_arg_idxs_used = 0
        self._expr_ir_arg_xfers_used = 0
        self._expr_type_ids_used = 0
        self._expr_unary_used = 0
        self._overlay_enum_infos = Dict[String, _EnumOrUnionInfo]()
        self._overlay_decorators = Dict[String, DecoratorInfo]()
        self._overlay_fn_sigs = Dict[String, List[DeclSignature]]()
        self._overlay_struct_members = Dict[String, Dict[String, _MemberInfo]]()
        self._overlay_struct_life_infos = Dict[String, _StructLifeInfo]()
        self._overlay_alias_targets = Dict[String, String]()
        self._overlay_struct_traits = Dict[String, List[String]]()
        self._overlay_file_scope_symbols = Dict[String, LocalBinding]()
        self._mutate_tables = mutate_tables
        self._collect_deferred_type_diags = collect_deferred_type_diags
        self._lowered_callee_decls = Dict[String, DeclId]()
        self._blk_ops_buf = List[List[OpId]]()
        self._has_mlir_op = False
        self._suppress_getattr_end = UInt32(0)
        self._emit_method_bodies = False
        self._is_method_body_root = False
        self.extra_bodies = List[TypedBody]()
        self.in_comptime_branch = False
        self.stop_for_completion = False
        self._has_base_image = has_base_image
        self._imm_pattern_names = Set[String]()
        self._forward_var_names = Set[String]()
        self._in_comptime_rhs = False
        self._ref_def_ops = Dict[UInt32, OpId]()
        self._cur_field_allow_legacy_any_origin = False
        self._fn_has_comptime_intrinsic = False

    def _rewrite_ref_to_decl_ref(mut self, vid: ValueId):
        if not vid.is_valid():
            return
        if case .some(oid) = self._ref_def_ops.find(vid.raw):
            var oi = Int(oid.raw)
            if oi >= 0 and oi < len(self.body.ir.ops):
                if self.body.ir.ops[oi].kind == CoreOpKind.LIT_REF:
                    self.body.ir.ops[oi].kind = CoreOpKind.LIT_DECL_REF

    def _emit_body_op(
        mut self,
        block_id: BlockId,
        op: CoreOp,
        operands: List[ValueId] = List[ValueId](),
        result_types: List[TypeId] = List[TypeId](),
        regions: List[RegionId] = List[RegionId](),
    ) -> OpId:
        var oid = self.body.emit_op(
            block_id, op, operands, result_types, regions
        )
        if op.kind == CoreOpKind.LIT_REF:
            var rv = self.body.ir.get_op_result(oid, 0)
            if rv.is_valid():
                self._ref_def_ops[rv.raw] = oid
        var bi = Int(block_id.raw)
        while len(self._blk_ops_buf) <= bi:
            self._blk_ops_buf.append(List[OpId]())
        self._blk_ops_buf[bi].append(oid)
        return oid

    def _finalize_ir_contiguity(mut self):
        """Rewrite `body.ir.block_ops` so every `CoreBlock.op_start..op_count` is strictly contiguous."""
        var total = 0
        for bi in range(len(self._blk_ops_buf)):
            total += len(self._blk_ops_buf[bi])
        if total == 0:
            return
        var new_block_ops = List[OpId](capacity=total)
        for bi in range(len(self.body.ir.blocks)):
            if bi < len(self._blk_ops_buf) and len(self._blk_ops_buf[bi]) > 0:
                self.body.ir.blocks[bi].op_start = UInt32(len(new_block_ops))
                self.body.ir.blocks[bi].op_count = UInt32(
                    len(self._blk_ops_buf[bi])
                )
                for oi in range(len(self._blk_ops_buf[bi])):
                    new_block_ops.append(self._blk_ops_buf[bi][oi])
            else:
                self.body.ir.blocks[bi].op_start = UInt32(0)
                self.body.ir.blocks[bi].op_count = UInt32(0)
        self.body.ir.block_ops = new_block_ops^

    def into_body(deinit self) -> TypedBody:
        return self.body^

    def drain_bodies_into(deinit self, mut out_bodies: List[TypedBody]):
        out_bodies.append(self.body^)
        for eb in self.extra_bodies^:
            out_bodies.append(eb^)

    def drain_into(
        deinit self,
        mut out_bodies: List[TypedBody],
        mut out_diags: List[Diagnostic],
    ):
        for di in range(len(self.body.diagnostics)):
            out_diags.append(self.body.diagnostics[di].copy())
        for ebi in range(len(self.extra_bodies)):
            for edi in range(len(self.extra_bodies[ebi].diagnostics)):
                out_diags.append(self.extra_bodies[ebi].diagnostics[edi].copy())
        out_bodies.append(self.body^)
        for eb in self.extra_bodies^:
            out_bodies.append(eb^)

    def _lower_callee_decl(
        mut self,
        callee_name: String,
        arg_specs: List[ArgSpec],
    ) -> DeclId:
        """Lower a resolved callee signature (aligned to `ir_ops`) into `body.ir.decls`/`body.ir.args`."""
        var key = String(callee_name)
        for i in range(len(arg_specs)):
            key += "|"
            key += String(arg_specs[i].convention.code)
            key += ":"
            if arg_specs[i].name.is_valid():
                key += self.body.ir.resolve_str(arg_specs[i].name)
        if case .some(existing) = self._lowered_callee_decls.find(key):
            return existing
        var d = CoreDecl()
        d.kind = CoreDeclKind.FN
        d.name = (
            self.body.ir.intern_str(callee_name)
            if callee_name.byte_length() > 0
            else SymId.INVALID
        )
        d.arg_start = UInt32(len(self.body.ir.args))
        d.arg_count = UInt32(len(arg_specs))
        for i in range(len(arg_specs)):
            _ = self.body.ir.add_arg(arg_specs[i])
        var did = self.body.ir.add_decl(d)
        self._lowered_callee_decls[key] = did
        return did

    def _consume_fuel(mut self, abs_start: UInt32, abs_end: UInt32) -> Bool:
        if self.cancel.is_cancelled():
            self.body.mark_indeterminate(IndeterminateReason.CANCELLED)
            return False
        if self.fuel == UInt32(0):
            self.body.mark_indeterminate(IndeterminateReason.FUEL_EXHAUSTED)
            _ = self.body.emit_error(
                String("E_FUEL_EXHAUSTED"),
                String("analysis fuel exhausted while checking body"),
                abs_start,
                abs_end,
                self.line_index_ptr[],
            )
            return False
        self.fuel -= UInt32(1)
        return True

    def _push_scope(mut self):
        var d = UInt32(len(self.scopes))
        self.scopes.append(_ScopeFrame(d))

    def _pop_scope(mut self):
        if len(self.scopes) > 1:
            _ = self.scopes.pop()

    def _bind_local(
        mut self,
        mut ctx: ResolverContext,
        name: String,
        type_id: TypeId,
        type_name: String,
        decl_id: DeclId = DeclId.INVALID,
        is_mut: Bool = False,
        is_param: Bool = False,
        is_comptime: Bool = False,
        is_origin: Bool = False,
        abs_offset: UInt32 = UInt32(0),
        length: UInt32 = UInt32(0),
        is_indeterminate: Bool = False,
        is_type_value: Bool = False,
    ):
        if name.byte_length() == 0 or name == "_":
            return
        var sym = ctx.intern_sym(name)
        var depth = UInt32(len(self.scopes) - 1)
        var rel_off = self.body.rel_offset(abs_offset)
        var b = LocalBinding(
            name=sym,
            name_str=name,
            type_id=type_id,
            type_name=type_name,
            decl_id=decl_id,
            is_mut=is_mut,
            is_param=is_param,
            is_comptime=is_comptime,
            is_origin=is_origin,
            decl_offset=rel_off,
            decl_len=length,
            scope_depth=depth,
            is_indeterminate=is_indeterminate,
            is_type_value=is_type_value,
        )
        var idx = self.body.record_binding(b^)
        self.scopes[len(self.scopes) - 1].names[name] = idx

    def _lookup_local_idx(self, name: String) -> Int:
        var i = len(self.scopes) - 1
        while i >= 0:
            if case .some(idx) = self.scopes[i].names.find(name):
                return idx
            i -= 1
        return -1

    def _lookup_local(self, name: String) -> Optional[LocalBinding]:
        var idx = self._lookup_local_idx(name)
        if idx >= 0:
            return Optional(self.body.bindings[idx].copy())
        return None

    def _has_local_alias(self, name: String) -> Bool:
        if len(self._overlay_alias_targets) > 0 and name in self._overlay_alias_targets:
            return True
        return name in self.tables_ptr[].local_alias_targets

    def _lookup_local_alias(self, name: String) -> Optional[String]:
        if len(self._overlay_alias_targets) > 0:
            if case .some(v) = self._overlay_alias_targets.find(name):
                return Optional(v)
        if case .some(v) = self.tables_ptr[].local_alias_targets.find(name):
            return Optional(v)
        return None

    def _set_local_alias(mut self, name: String, val: String):
        if self._mutate_tables:
            self.tables_ptr[].local_alias_targets[name] = val
        else:
            self._overlay_alias_targets[name] = val

    def _has_enum_info(self, name: String) -> Bool:
        if len(self._overlay_enum_infos) > 0 and name in self._overlay_enum_infos:
            return True
        return name in self.tables_ptr[].enum_infos

    def _has_local_struct(self, name: String) -> Bool:
        if len(self._overlay_struct_members) > 0 and name in self._overlay_struct_members:
            return True
        return name in self.tables_ptr[].local_struct_members

    def _has_local_fn_sig(self, name: String) -> Bool:
        if len(self._overlay_fn_sigs) > 0 and name in self._overlay_fn_sigs:
            return True
        return name in self.tables_ptr[].local_fn_sigs

    def _lookup_file_sym(self, name: String) -> Optional[LocalBinding]:
        if len(self._overlay_file_scope_symbols) > 0:
            if case .some(ref fb) = self._overlay_file_scope_symbols.find(name):
                return Optional(fb.copy())
        if case .some(ref fb) = self.tables_ptr[].file_scope_symbols.find(name):
            return Optional(fb.copy())
        return None

    def _set_file_sym(mut self, name: String, owned_binding: LocalBinding):
        if self._mutate_tables:
            self.tables_ptr[].file_scope_symbols[name] = owned_binding.copy()
        else:
            self._overlay_file_scope_symbols[name] = owned_binding.copy()

    def _lookup_member_cached_idx(
        mut self,
        mut ctx: ResolverContext,
        owner_decl: DeclId,
        member_name: String,
    ) -> Int:
        self.tables_ptr[].sync_revision(ctx.db.revision.value)
        var key = String(t"{owner_decl.raw}:{member_name}")
        var bypass = (
            ctx.db.debug_reverify
            or len(ctx.db.active_stack) > 0
            or ctx.db.bypass_memo
        )
        if not bypass:
            if case .some(idx) = self.tables_ptr[].member_cache.find(key):
                return idx
        if len(self.tables_ptr[].member_entries) > 8192:
            self.tables_ptr[].member_entries.clear()
            self.tables_ptr[].member_cache.clear()
        var mr = lookup_member(ctx, owner_decl, member_name)
        if bypass:
            if case .some(idx) = self.tables_ptr[].member_cache.find(key):
                self.tables_ptr[].member_entries[idx] = mr^
                return idx
        var idx = len(self.tables_ptr[].member_entries)
        self.tables_ptr[].member_entries.append(mr^)
        self.tables_ptr[].member_cache[key] = idx
        return idx

    def _resolve_alias_target_step_decl_cached(
        mut self, mut ctx: ResolverContext, decl_id: DeclId
    ) -> Tuple[String, DeclId]:
        if not decl_id.is_valid():
            return (String(""), DeclId.INVALID)
        self.tables_ptr[].sync_revision(ctx.db.revision.value)
        var bypass = (
            ctx.db.debug_reverify
            or len(ctx.db.active_stack) > 0
            or ctx.db.bypass_memo
        )
        if not bypass:
            if case .some(ref cached) = self.tables_ptr[].alias_step_cache.find(
                decl_id.raw
            ):
                return (cached[0], cached[1])
        var res = _resolve_alias_target_step_decl(
            ctx, self.sig_cache_ptr[], decl_id
        )
        if not bypass and len(self.tables_ptr[].alias_step_cache) < 4096:
            self.tables_ptr[].alias_step_cache[decl_id.raw] = res
        return res

    def _sig_idx(mut self, mut ctx: ResolverContext, decl_id: DeclId) -> Int:
        return decl_signature_cached_idx(ctx, self.sig_cache_ptr[], decl_id)

    def _layout_idx(mut self, mut ctx: ResolverContext, decl_id: DeclId) -> Int:
        return struct_layout_cached_idx(ctx, self.sig_cache_ptr[], decl_id)

    def _snapshot_completion(
        mut self,
        dest: ExprDest,
        member_prefix: String = "",
        receiver_type_name: String = "",
    ):
        if self.body.reached_completion_cursor:
            return
        self.body.reached_completion_cursor = True
        self.body.completion_context = dest.context
        self.body.completion_expected_type = dest.expected_type
        self.body.completion_expected_type_name = dest.expected_type_name
        self.body.completion_member_prefix = member_prefix
        self.body.completion_receiver_type_name = receiver_type_name
        var seen = Dict[String, Bool]()
        var snap = List[LocalBinding]()
        var i = len(self.scopes) - 1
        while i >= 0:
            for entry in self.scopes[i].names.items():
                var nm = entry.key
                if nm in seen:
                    continue
                seen[nm] = True
                snap.append(self.body.bindings[entry.value].copy())
            i -= 1
        self.body.completion_locals = snap^
        self.stop_for_completion = True

    def _emit_error(
        mut self,
        code: String,
        message: String,
        abs_start: UInt32,
        abs_end: UInt32,
        notes: List[DiagNote] = List[DiagNote](),
        depends_on_indeterminate: Bool = False,
    ) -> DiagId:
        var dep = depends_on_indeterminate or self.in_comptime_branch
        return self.body.emit_error(
            code, message, abs_start, abs_end, self.line_index_ptr[], notes, dep
        )

    def _emit_expr_too_deep(mut self, abs_start: UInt32, abs_end: UInt32):
        # upstream: Mojo/lib/MojoParser/SharedState.cpp:checkExprTooDeep
        self.body.mark_indeterminate(IndeterminateReason.UPSTREAM_ERROR)
        if self._expr_too_deep_diagnosed:
            return
        self._expr_too_deep_diagnosed = True
        var lc = self.line_index_ptr[].line_col(abs_start)
        var notes = List[DiagNote]()
        notes.append(
            DiagNote(
                String(
                    "the nesting limit is ",
                    self.options.max_expr_nesting_depth,
                    "; raise it with --max-expr-nesting-depth",
                ),
                TextSpan(self.file_path, abs_start, abs_end, lc[0], lc[1]),
            )
        )
        _ = self._emit_error(
            String("E_EXPR_TOO_DEEP"),
            String(
                "expression is nested too deeply; split it into smaller expressions"
            ),
            abs_start,
            abs_end,
            notes,
        )

    def _alloc_tok_slot(mut self) -> Int:
        var idx = self._expr_tok_used
        if idx == len(self._expr_tok_pool):
            self._expr_tok_pool.append(List[_FlatTok]())
        else:
            self._expr_tok_pool[idx].clear()
        self._expr_tok_used = idx + 1
        return idx

    def _alloc_segs_slot(mut self) -> Int:
        var idx = self._expr_segs_used
        if idx == len(self._expr_segs_pool):
            self._expr_segs_pool.append(List[Tuple[Int, Int]]())
        else:
            self._expr_segs_pool[idx].clear()
        self._expr_segs_used = idx + 1
        return idx

    def _alloc_call_ops_slot(mut self) -> Int:
        var idx = self._expr_call_ops_used
        if idx == len(self._expr_call_ops_pool):
            self._expr_call_ops_pool.append(List[CallOperand]())
        else:
            self._expr_call_ops_pool[idx].clear()
        self._expr_call_ops_used = idx + 1
        return idx

    def _alloc_ir_ops_slot(mut self) -> Int:
        var idx = self._expr_ir_ops_used
        if idx == len(self._expr_ir_ops_pool):
            self._expr_ir_ops_pool.append(List[ValueId]())
        else:
            self._expr_ir_ops_pool[idx].clear()
        self._expr_ir_ops_used = idx + 1
        return idx

    def _alloc_ir_arg_idxs_slot(mut self) -> Int:
        var idx = self._expr_ir_arg_idxs_used
        if idx == len(self._expr_ir_arg_idxs_pool):
            self._expr_ir_arg_idxs_pool.append(List[Int]())
        else:
            self._expr_ir_arg_idxs_pool[idx].clear()
        self._expr_ir_arg_idxs_used = idx + 1
        return idx

    def _alloc_ir_arg_xfers_slot(mut self) -> Int:
        var idx = self._expr_ir_arg_xfers_used
        if idx == len(self._expr_ir_arg_xfers_pool):
            self._expr_ir_arg_xfers_pool.append(List[Bool]())
        else:
            self._expr_ir_arg_xfers_pool[idx].clear()
        self._expr_ir_arg_xfers_used = idx + 1
        return idx

    def _alloc_type_ids_slot(mut self) -> Int:
        var idx = self._expr_type_ids_used
        if idx == len(self._expr_type_ids_pool):
            self._expr_type_ids_pool.append(List[TypeId]())
        else:
            self._expr_type_ids_pool[idx].clear()
        self._expr_type_ids_used = idx + 1
        return idx

    def _alloc_unary_slot(mut self) -> Int:
        var idx = self._expr_unary_used
        if idx == len(self._expr_unary_pool):
            self._expr_unary_pool.append(List[Tuple[Bool, UInt32]]())
        else:
            self._expr_unary_pool[idx].clear()
        self._expr_unary_used = idx + 1
        return idx

    def _frame_tok(
        self, root_toks: List[_FlatTok], tok_id: Int, idx: Int
    ) -> _FlatTok:
        if tok_id < 0:
            return root_toks[idx].copy()
        return self._expr_tok_pool[tok_id][idx].copy()

    def _copy_frame_slice(
        self, root_toks: List[_FlatTok], tok_id: Int, start: Int, end: Int
    ) -> List[_FlatTok]:
        if tok_id < 0:
            return _copy_tok_slice(root_toks, start, end)
        return _copy_tok_slice(self._expr_tok_pool[tok_id], start, end)

    def _resolve_symbol_in_scope(
        mut self, mut ctx: ResolverContext, name: String
    ) -> Tuple[List[ResolvedSymbol], IndeterminateReason]:
        self.tables_ptr[].sync_revision(ctx.db.revision.value)
        var can_cache = (
            not ctx.db.debug_reverify
            and len(ctx.db.active_stack) == 0
            and not ctx.db.bypass_memo
        )
        if can_cache:
            if case .some(ref cached) = self.tables_ptr[].resolved_sym_cache.find(
                name
            ):
                return (cached[0].copy(), cached[1])
        var out_hits = List[ResolvedSymbol]()
        var out_reason = IndeterminateReason.NONE
        var res = resolve_path(ctx, self.tables_ptr[].scope, name)
        if res.is_indeterminate():
            out_reason = res.reason
        elif res.is_known() and len(res.value.value()) > 0:
            out_hits = res.value.value().copy()
        # When checking a `std.*` source file whose module name resolves to a
        # prebuilt `BASE_MODULE` (which sets `has_prelude_fallback=False`),
        # still resolve implicit `std.prelude` symbols.
        elif self.tables_ptr[].scope.kind == ScopeKind.BASE_MODULE:
            if case .some(ref ps) = self.tables_ptr[].prelude_scope:
                var pres = resolve_path(ctx, ps, name)
                if pres.is_known() and len(pres.value.value()) > 0:
                    out_hits = pres.value.value().copy()
            elif self.tables_ptr[].scope.name != PRELUDE_MODULE_NAME:
                var prel_res = lookup_in_module_scope(
                    ctx,
                    String(PRELUDE_MODULE_NAME),
                    name,
                    include_local=False,
                    is_wildcard=True,
                )
                if prel_res.is_known() and len(prel_res.value.value()) > 0:
                    out_hits = prel_res.value.value().copy()
        if can_cache and len(self.tables_ptr[].resolved_sym_cache) < 4096:
            self.tables_ptr[].resolved_sym_cache[name] = (
                out_hits.copy(),
                out_reason,
            )
        return (out_hits^, out_reason)

    def _resolve_type_expr(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        start: Int,
        end: Int,
    ) -> Tuple[TypeId, String, DeclId, Bool]:
        """Resolve a type annotation into `(TypeId, alias_preserving_name, DeclId, is_indeterminate)`."""
        if start >= end:
            return (TypeId.INVALID, String(""), DeclId.INVALID, True)
        # Skip leading convention/qualifier tokens (`read`, `mut`, `var`, `out`, `ref`, `deinit`).
        var s = start
        while s < end and (
            toks[s].kind == SyntaxKind.KW_READ
            or toks[s].kind == SyntaxKind.KW_MUT
            or toks[s].kind == SyntaxKind.KW_VAR
            or toks[s].kind == SyntaxKind.KW_OUT
            or toks[s].kind == SyntaxKind.KW_DEINIT
            or toks[s].kind == SyntaxKind.KW_BORROWED
            or toks[s].kind == SyntaxKind.KW_INOUT
            or toks[s].kind == SyntaxKind.KW_OWNED
            or toks[s].kind == SyntaxKind.KW_IMM
        ):
            s += 1
        if s < end and toks[s].kind == SyntaxKind.KW_REF:
            s += 1
            if s < end and toks[s].kind == SyntaxKind.SUBSCRIPT_LIST:
                s += 1
        if s >= end:
            return (TypeId.INVALID, String(""), DeclId.INVALID, True)

        var raw_name = _join_tok_text(arena, toks, s, end)
        var base_name = _strip_type_params(raw_name)
        var is_parameterized = base_name.byte_length() < raw_name.byte_length()

        # Check lexical scope first (type parameters like `T`, local aliases, `Self`).
        var lidx_t = self._lookup_local_idx(base_name)
        if lidx_t >= 0:
            var lb_decl = self.body.bindings[lidx_t].decl_id
            var lb_indet = self.body.bindings[lidx_t].is_indeterminate
            var lb_param = self.body.bindings[lidx_t].is_param
            var lb_ty = self.body.bindings[lidx_t].type_id
            if lb_indet or lb_param:
                var ty = _intern_type_for_name(self.body, raw_name, lb_decl)
                return (ty, raw_name, lb_decl, True)
            var ty = (
                lb_ty
                if not is_parameterized and lb_ty.is_valid()
                else _intern_type_for_name(self.body, raw_name, lb_decl)
            )
            return (ty, raw_name, lb_decl, False)

        # Check pre-registered same-file top-level declarations & imports.
        if case .some(fb) = self._lookup_file_sym(base_name):
            var ty = _intern_type_for_name(self.body, raw_name, fb.decl_id)
            return (ty, raw_name, fb.decl_id, fb.is_indeterminate)

        # `Self` inside struct/trait/enum/union/extension.
        if base_name == "Self" and len(self.type_stack) > 0:
            ref tf = self.type_stack[len(self.type_stack) - 1]
            return (tf.type_id, tf.type_name, tf.decl_id, False)

        # Tuple/fn/trait-composition/meta type annotations.
        if (
            base_name == "def"
            or base_name == "fn"
            or "&" in raw_name
            or "|" in raw_name
        ):
            var ty = _intern_type_for_name(self.body, raw_name)
            return (ty, raw_name, DeclId.INVALID, True)

        # Check module/prelude scope via `ResolverContext`.
        var resolved = self._resolve_symbol_in_scope(ctx, base_name)
        if not resolved[1].is_none():
            var ty = _intern_type_for_name(self.body, raw_name)
            return (ty, raw_name, DeclId.INVALID, True)
        if len(resolved[0]) > 0:
            var sym = resolved[0][0].copy()
            var ty = _intern_type_for_name(self.body, raw_name, sym.decl_id)
            return (ty, raw_name, sym.decl_id, False)

        # Known builtin scalar/container types when no BaseImage is mounted.
        if _is_known_builtin_type_name(base_name):
            var ty = _intern_type_for_name(self.body, raw_name)
            var indet = not _is_concrete_scalar_type_name(base_name) and not self._has_base_image
            return (ty, raw_name, DeclId.INVALID, indet)

        if _is_compiler_intrinsic(base_name):
            var ty = _intern_type_for_name(self.body, raw_name)
            return (ty, raw_name, DeclId.INVALID, True)

        var ty = _intern_type_for_name(self.body, raw_name)
        return (ty, raw_name, DeclId.INVALID, True)

    def _emit_const_op(
        mut self,
        ty: TypeId,
        literal_text: String,
        abs_start: UInt32,
        abs_end: UInt32,
    ) -> ValueId:
        var sym = self.body.ir.intern_str(literal_text)
        var op = CoreOp.make(
            CoreOpKind.BUILTIN_CONST,
            type_id=ty,
            name_sym=sym,
            span_start=abs_start,
            span_end=abs_end,
        )
        var res_tys = List[TypeId]()
        res_tys.append(ty)
        var op_id = self._emit_body_op(
            self.cur_block, op, List[ValueId](), res_tys
        )
        return self.body.ir.get_op_result(op_id, 0)

    def _resolve_decl_for_alias_step(
        mut self, mut ctx: ResolverContext, name: String
    ) -> DeclId:
        """Resolve a base type/alias name in scope or via prelude module."""
        if name.byte_length() == 0:
            return DeclId.INVALID
        var res = self._resolve_symbol_in_scope(ctx, name)
        if len(res[0]) > 0:
            return res[0][0].decl_id
        if case .some(ref pscope) = self.tables_ptr[].prelude_scope:
            var psym = ctx.intern_sym(name)
            if case .some(phits) = pscope.lookup_exported(psym, False, name):
                if len(phits) > 0:
                    return phits[0].decl_id
        var prel_res = lookup_in_module_scope(
            ctx,
            String(PRELUDE_MODULE_NAME),
            name,
            include_local=False,
            is_wildcard=False,
        )
        if prel_res.is_known() and len(prel_res.value.value()) > 0:
            return prel_res.value.value()[0].decl_id
        return DeclId.INVALID

    def _unwrap_alias_chain_ctx(
        mut self,
        mut ctx: ResolverContext,
        start_name: String,
        start_decl: DeclId = DeclId.INVALID,
        max_hops: Int = 16,
    ) -> Tuple[String, DeclId, Bool]:
        """Follow alias chains transitively (`ALIAS_REF` / `local_alias_targets` / `decl_signature.alias_value` / `alias_type`) with cycle guard.

        Returns `(resolved_base_name, resolved_decl_id, is_conditional_or_symbolic)`.
        """
        var cur_name = _strip_type_params(_strip_outer_parens(start_name))
        var cur_decl = start_decl
        var visited = List[String]()
        var is_cond = False
        var hops = 0
        while hops < max_hops and cur_name.byte_length() > 0:
            if _has_name(visited, cur_name):
                break
            visited.append(cur_name)

            # 1. Local same-file alias table.
            if case .some(next_local) = self._lookup_local_alias(cur_name):
                var next_head = _extract_alias_target_head(next_local)
                if next_head.byte_length() > 0 and next_head != cur_name:
                    cur_name = next_head
                    cur_decl = DeclId.INVALID
                    hops += 1
                    continue
                if _is_conditional_alias_expr(next_local):
                    is_cond = True
                    break

            # 1b. Dotted `Owner.Alias` (e.g. `DeviceContext.Optional` or `data_layout_tensor.OffsetViewType`).
            if "." in cur_name:
                var dot_p = -1
                var cbs = cur_name.as_bytes()
                for ci in range(len(cbs)):
                    if cbs[ci] == UInt8(ord(".")):
                        dot_p = ci
                        break
                if dot_p > 0 and dot_p + 1 < len(cbs):
                    var dhead = String(cur_name[byte=0:dot_p])
                    var dtail = String(cur_name[byte=dot_p + 1 : len(cbs)])
                    var h_decl = DeclId.INVALID
                    var dhead_lidx = self._lookup_local_idx(dhead)
                    if dhead_lidx >= 0:
                        var lbase = _strip_type_params(self.body.bindings[dhead_lidx].type_name)
                        if lbase.byte_length() > 0:
                            h_decl = self._resolve_decl_for_alias_step(ctx, lbase)
                    if not h_decl.is_valid():
                        h_decl = self._resolve_decl_for_alias_step(ctx, dhead)
                    if h_decl.is_valid():
                        var mr_idx = self._lookup_member_cached_idx(ctx, h_decl, dtail)
                        if (
                            self.tables_ptr[].member_entries[mr_idx].is_known()
                            and len(self.tables_ptr[].member_entries[mr_idx].value.value()) > 0
                        ):
                            var mh_did = self.tables_ptr[].member_entries[mr_idx].value.value()[0].decl_id
                            var mstep = self._resolve_alias_target_step_decl_cached(ctx, mh_did)
                            var mtarget = mstep[0]
                            if mtarget.byte_length() > 0:
                                if _is_conditional_alias_expr(mtarget):
                                    is_cond = True
                                    break
                                var mhead = _extract_alias_target_head(mtarget)
                                if mhead.byte_length() > 0 and mhead != cur_name:
                                    cur_name = mhead
                                    cur_decl = (
                                        mstep[1]
                                        if mstep[1].is_valid()
                                        else self._resolve_decl_for_alias_step(ctx, mhead)
                                    )
                                    hops += 1
                                    continue

            # 2. Resolve `DeclId` if not yet populated.
            if not cur_decl.is_valid():
                cur_decl = self._resolve_decl_for_alias_step(ctx, cur_name)

            # 3. Follow `CoreDeclKind.ALIAS` via unified `FlatTypeRecord` / `decl_signature` graph.
            if cur_decl.is_valid():
                var step = self._resolve_alias_target_step_decl_cached(ctx, cur_decl)
                var raw_target = step[0]
                if raw_target.byte_length() > 0:
                    if _is_conditional_alias_expr(raw_target):
                        is_cond = True
                        break
                    var next_head = _extract_alias_target_head(raw_target)
                    if next_head.byte_length() > 0 and next_head != cur_name:
                        cur_name = next_head
                        cur_decl = (
                            step[1]
                            if step[1].is_valid()
                            else self._resolve_decl_for_alias_step(ctx, next_head)
                        )
                        hops += 1
                        continue
            break
        return (cur_name, cur_decl, is_cond)

    def _is_simd_like_type_ctx(
        mut self, mut ctx: ResolverContext, name: String, decl_id: DeclId = DeclId.INVALID
    ) -> Bool:
        var b = _strip_type_params(name)
        if b == "SIMD" or b == "Scalar" or b == "Self._Mask" or b == "_Mask":
            return True
        if b == "Int" or b == "UInt" or b == "Bool" or b.byte_length() == 0:
            return False
        var un = self._unwrap_alias_chain_ctx(ctx, b, decl_id)
        return un[0] == "SIMD" or un[0] == "Scalar"

    def _rewrite_self_members_in_type(
        self, raw_type: String, depth: Int = 0
    ) -> String:
        """Substitute `Self.<Alias>` with the alias target recorded on `self.type_stack`."""
        var s = _strip_outer_parens(raw_type)
        if depth > 12 or "Self." not in s or len(self.type_stack) == 0:
            return s
        # Variadic pack unpack `*Self.<Alias>`.
        if s.byte_length() > 1 and s.as_bytes()[0] == UInt8(ord("*")):
            var inner_rw = self._rewrite_self_members_in_type(
                String(s[byte=1 : s.byte_length()]), depth + 1
            )
            return String(t"*{inner_rw}")
        # Direct `Self.<Member>`.
        if s.byte_length() > 5 and String(s[byte=0:5]) == "Self." and "[" not in s:
            var tail = String(s[byte=5 : s.byte_length()])
            for ti in range(len(self.type_stack) - 1, -1, -1):
                ref tf = self.type_stack[ti]
                if case .some(ref info) = tf.members.find(tail):
                    if info.alias_target.byte_length() > 0:
                        return _strip_outer_parens(info.alias_target)
                    if info.type_name.byte_length() > 0 and not info.is_indeterminate:
                        return _strip_outer_parens(info.type_name)
            return s
        # Recurse inside `Head[Arg1, Arg2, ...]`.
        var head = _strip_type_params(s)
        var args = _split_type_args_str(s)
        if len(args) == 0 or head.byte_length() == 0:
            return s
        var out = String(t"{head}[")
        var changed = False
        for i in range(len(args)):
            if i > 0:
                out += ", "
            var ra = self._rewrite_self_members_in_type(args[i], depth + 1)
            if ra != args[i]:
                changed = True
            out += ra
        out += "]"
        return out if changed else s

    def _collect_trait_names_from_text(self, raw_text: String, mut out: List[String]):
        """Split a trait list or `A & B` composition (stripping `where ...` and `[...]`) into bare trait names."""
        var bs = raw_text.as_bytes()
        var n = len(bs)
        var depth = 0
        var seg_s = 0
        for i in range(n + 1):
            var is_end = i == n
            var split = is_end
            if not is_end:
                var c = bs[i]
                if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
                    depth += 1
                elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
                    if depth > 0:
                        depth -= 1
                elif depth == 0 and (c == UInt8(ord(",")) or c == UInt8(ord("&"))):
                    split = True
            if split:
                if i > seg_s:
                    var part = _trim(StringSpan(unsafe_from_utf8=bs[seg_s:i]))
                    # Strip trailing `where ...` conditional conformance clause.
                    var pbs = part.as_bytes()
                    var cut = len(pbs)
                    for j in range(len(pbs)):
                        if (
                            j + 7 <= len(pbs)
                            and pbs[j] == UInt8(ord(" "))
                            and pbs[j + 1] == UInt8(ord("w"))
                            and pbs[j + 2] == UInt8(ord("h"))
                            and pbs[j + 3] == UInt8(ord("e"))
                            and pbs[j + 4] == UInt8(ord("r"))
                            and pbs[j + 5] == UInt8(ord("e"))
                            and pbs[j + 6] == UInt8(ord(" "))
                        ):
                            cut = j
                            break
                    var clean = _extract_alias_target_head(
                        String(StringSpan(unsafe_from_utf8=pbs[0:cut]))
                    )
                    if clean.byte_length() > 0 and not _has_name(out, clean):
                        out.append(clean)
                seg_s = i + 1

    def _has_member_in_traits(
        mut self,
        mut ctx: ResolverContext,
        owner_name: String,
        seed_traits: List[String],
        attr_name: String,
        owner_decl: DeclId = DeclId.INVALID,
    ) -> Bool:
        """Walk declared and inherited trait conformances transitively with cycle guard."""
        self.tables_ptr[].sync_revision(ctx.db.revision.value)
        var has_matching_where = False
        for fi in range(len(self.fn_stack) - 1, -1, -1):
            ref wt = self.fn_stack[fi].where_traits
            for wi in range(len(wt)):
                var target = _strip_type_params(_strip_outer_parens(wt[wi][0]))
                if target == owner_name:
                    has_matching_where = True
                    break
            if has_matching_where:
                break
        var can_cache_tm = (
            len(seed_traits) == 0
            and not has_matching_where
            and len(self._overlay_struct_traits) == 0
            and len(self._overlay_struct_members) == 0
            and not ctx.db.debug_reverify
            and len(ctx.db.active_stack) == 0
            and not ctx.db.bypass_memo
        )
        var tm_key = String("")
        if can_cache_tm:
            tm_key = String(t"{owner_decl.raw}:{owner_name}:{attr_name}")
            if case .some(cached_tm) = self.tables_ptr[].trait_member_cache.find(
                tm_key
            ):
                return cached_tm

        var queue = List[String]()
        var visited = List[String]()
        var search_mods = List[String]()
        if owner_decl.is_valid():
            if case .some(ref obind) = ctx.state._decl_bindings.find(owner_decl):
                if obind.module_name.byte_length() > 0 and not _has_name(
                    search_mods, obind.module_name
                ):
                    search_mods.append(obind.module_name)
        if owner_name.byte_length() > 0:
            visited.append(owner_name)
            # If `owner_name` is itself a trait (e.g. `Some[TileTensorable]`),
            # enqueue it so parent traits (`Tensor.shape`) are walked.
            var owner_is_trait = False
            if owner_decl.is_valid():
                var osig_idx = self._sig_idx(ctx, owner_decl)
                if (
                    self.sig_cache_ptr[].sig_entries[osig_idx].is_known()
                    and self.sig_cache_ptr[].sig_entries[osig_idx].value.value().kind
                    == CoreDeclKind.TRAIT
                ):
                    owner_is_trait = True
            if owner_is_trait:
                queue.append(owner_name)
        for i in range(len(seed_traits)):
            var tn = _strip_type_params(_strip_outer_parens(seed_traits[i]))
            if tn.byte_length() > 0 and not _has_name(visited, tn):
                visited.append(tn)
                queue.append(tn)
        var found_ltr_ov = False
        if len(self._overlay_struct_traits) > 0:
            if case .some(ref ltraits) = self._overlay_struct_traits.find(owner_name):
                found_ltr_ov = True
                for i in range(len(ltraits)):
                    var tn = ltraits[i]
                    if tn.byte_length() > 0 and not _has_name(visited, tn):
                        visited.append(tn)
                        queue.append(tn)
        if not found_ltr_ov:
            if case .some(ref ltraits) = self.tables_ptr[].local_struct_traits.find(owner_name):
                for i in range(len(ltraits)):
                    var tn = ltraits[i]
                    if tn.byte_length() > 0 and not _has_name(visited, tn):
                        visited.append(tn)
                        queue.append(tn)
        if has_matching_where:
            for fi in range(len(self.fn_stack) - 1, -1, -1):
                ref wt = self.fn_stack[fi].where_traits
                for wi in range(len(wt)):
                    var target = _strip_type_params(_strip_outer_parens(wt[wi][0]))
                    if target == owner_name:
                        var tn = wt[wi][1]
                        if tn.byte_length() > 0 and not _has_name(visited, tn):
                            visited.append(tn)
                            queue.append(tn)
        var qi = 0
        while qi < len(queue) and qi < 32:
            var tname = queue[qi]
            qi += 1
            # Same-file trait members & parent traits.
            var found_tm_ov = False
            if len(self._overlay_struct_members) > 0:
                if case .some(ref tmems) = self._overlay_struct_members.find(tname):
                    found_tm_ov = True
                    if attr_name in tmems:
                        if can_cache_tm and len(self.tables_ptr[].trait_member_cache) < 4096:
                            self.tables_ptr[].trait_member_cache[tm_key] = True
                        return True
            if not found_tm_ov:
                if case .some(ref tmems) = self.tables_ptr[].local_struct_members.find(tname):
                    if attr_name in tmems:
                        if can_cache_tm and len(self.tables_ptr[].trait_member_cache) < 4096:
                            self.tables_ptr[].trait_member_cache[tm_key] = True
                        return True
            var found_pt_ov = False
            if len(self._overlay_struct_traits) > 0:
                if case .some(ref ptraits) = self._overlay_struct_traits.find(tname):
                    found_pt_ov = True
                    for pi in range(len(ptraits)):
                        if ptraits[pi].byte_length() > 0 and not _has_name(visited, ptraits[pi]):
                            visited.append(ptraits[pi])
                            queue.append(ptraits[pi])
            if not found_pt_ov:
                if case .some(ref ptraits) = self.tables_ptr[].local_struct_traits.find(tname):
                    for pi in range(len(ptraits)):
                        if ptraits[pi].byte_length() > 0 and not _has_name(visited, ptraits[pi]):
                            visited.append(ptraits[pi])
                            queue.append(ptraits[pi])
            # Cross-file / `FrozenBaseImage` trait members & parent conformances.
            # Resolve in caller scope first, then in the owner's / parent traits' module scopes
            # (handles `Welford -> ReduceOp`, `FiberIo -> Io` when caller didn't import the trait).
            var tdecl = self._resolve_decl_for_alias_step(ctx, tname)
            if not tdecl.is_valid():
                for smi in range(len(search_mods)):
                    var ms_res = lookup_in_module_scope(
                        ctx,
                        search_mods[smi],
                        tname,
                        include_local=True,
                        is_wildcard=False,
                    )
                    if ms_res.is_known() and len(ms_res.value.value()) > 0:
                        tdecl = ms_res.value.value()[0].decl_id
                        break
            if tdecl.is_valid():
                if case .some(ref tbind) = ctx.state._decl_bindings.find(tdecl):
                    if tbind.module_name.byte_length() > 0 and not _has_name(
                        search_mods, tbind.module_name
                    ):
                        search_mods.append(tbind.module_name)
                var mr_idx = self._lookup_member_cached_idx(ctx, tdecl, attr_name)
                if (
                    self.tables_ptr[].member_entries[mr_idx].is_known()
                    and len(self.tables_ptr[].member_entries[mr_idx].value.value()) > 0
                ):
                    if can_cache_tm and len(self.tables_ptr[].trait_member_cache) < 4096:
                        self.tables_ptr[].trait_member_cache[tm_key] = True
                    return True
                var tlay_idx = self._layout_idx(ctx, tdecl)
                if self.sig_cache_ptr[].layout_entries[tlay_idx].is_known():
                    ref tl = self.sig_cache_ptr[].layout_entries[tlay_idx].value.value()
                    for ci in range(len(tl.conformances)):
                        var pn = _strip_type_params(_strip_outer_parens(tl.conformances[ci].trait_name))
                        if pn.byte_length() > 0 and not _has_name(visited, pn):
                            visited.append(pn)
                            queue.append(pn)
                var raw_t = self._resolve_alias_target_step_decl_cached(ctx, tdecl)[0]
                if raw_t.byte_length() > 0:
                    var expanded = List[String]()
                    self._collect_trait_names_from_text(raw_t, expanded)
                    for ei in range(len(expanded)):
                        if not _has_name(visited, expanded[ei]):
                            visited.append(expanded[ei])
                            queue.append(expanded[ei])
                # Source-loaded trait parent list (`trait TileTensorable(Tensor):`).
                var t_fid = FileId.INVALID
                var t_idx = -1
                var t_sym = SymId.INVALID
                if case .some(ref bind) = ctx.state._decl_bindings.find(tdecl):
                    t_fid = bind.file_id
                    t_idx = Int(bind.item_idx)
                    t_sym = bind.name_sym
                if t_fid.is_valid():
                    if case .some(ref it) = ctx.state._item_trees.find(t_fid):
                        if t_idx < 0 and t_sym.is_valid():
                            for ii in range(len(it.items)):
                                if it.items[ii].kind == ItemKind.TRAIT and it.items[ii].name == t_sym:
                                    t_idx = ii
                                    break
                        if t_idx >= 0 and t_idx < len(it.items):
                            if case .some(ref tgt) = ctx.state._green_trees.find(t_fid):
                                var thdr_opt = _find_child(
                                    tgt.arena[],
                                    it.items[t_idx].node_handle,
                                    SyntaxKind.HEADER,
                                )
                                if case .some(thp) = thdr_opt:
                                    var ttoks = List[_FlatTok]()
                                    _collect_leaf_non_trivia(
                                        tgt.arena[], thp[0], UInt32(0), ttoks, True
                                    )
                                    var lp_i = -1
                                    var rp_i = -1
                                    var d_i = 0
                                    for ti in range(len(ttoks)):
                                        var tk = ttoks[ti].kind
                                        if tk == SyntaxKind.L_BRACKET:
                                            d_i += 1
                                        elif tk == SyntaxKind.R_BRACKET and d_i > 0:
                                            d_i -= 1
                                        elif d_i == 0 and tk == SyntaxKind.L_PAREN:
                                            lp_i = ti
                                            d_i = 1
                                        elif lp_i >= 0 and d_i == 1 and tk == SyntaxKind.R_PAREN:
                                            rp_i = ti
                                            break
                                        elif lp_i < 0 and d_i == 0 and tk == SyntaxKind.COLON:
                                            break
                                    if lp_i >= 0 and rp_i > lp_i + 1:
                                        var plist = _join_tok_text(
                                            tgt.arena[], ttoks, lp_i + 1, rp_i
                                        )
                                        var expanded_p = List[String]()
                                        self._collect_trait_names_from_text(plist, expanded_p)
                                        for ei in range(len(expanded_p)):
                                            if not _has_name(visited, expanded_p[ei]):
                                                visited.append(expanded_p[ei])
                                                queue.append(expanded_p[ei])
        if can_cache_tm and len(self.tables_ptr[].trait_member_cache) < 4096:
            self.tables_ptr[].trait_member_cache[tm_key] = False
        return False

    def _is_non_pointer_trivial_reg_passable(
        mut self,
        mut ctx: ResolverContext,
        raw_name: String,
        callee_decl: DeclId = DeclId.INVALID,
    ) -> Bool:
        """True if `raw_name` conforms to TrivialRegisterPassable/RegisterPassable and is not a pointer/span."""
        var base = _strip_type_params(_strip_ref_prefix(_strip_outer_parens(raw_name)))
        if base.byte_length() == 0:
            return False
        if (
            base == "Pointer"
            or base == "MutPointer"
            or base == "ImmPointer"
            or base == "UnsafePointer"
            or base == "OpaquePointer"
            or base == "Span"
            or base == "ImmSpan"
            or base == "MutSpan"
            or base == "StringSpan"
            or base == "StringSlice"
            or base == "Origin"
            or base == "MutOrigin"
            or base == "ImmOrigin"
            or base == "AnyOrigin"
            or base == "String"
            or base == "List"
            or base == "Dict"
            or base == "Set"
        ):
            return False
        if (
            base == "Bool"
            or base == "DType"
            or base == "SIMD"
            or base == "Scalar"
            or _is_concrete_scalar_type_name(base)
        ):
            return True
        var found_tr_ov = False
        if len(self._overlay_struct_traits) > 0:
            if case .some(ref lts) = self._overlay_struct_traits.find(base):
                found_tr_ov = True
                if (
                    _has_name(lts, String("TrivialRegisterPassable"))
                    or _has_name(lts, String("RegisterPassableTrivial"))
                    or _has_name(lts, String("RegisterPassable"))
                ):
                    return True
        if not found_tr_ov:
            if case .some(ref lts) = self.tables_ptr[].local_struct_traits.find(base):
                if (
                    _has_name(lts, String("TrivialRegisterPassable"))
                    or _has_name(lts, String("RegisterPassableTrivial"))
                    or _has_name(lts, String("RegisterPassable"))
                ):
                    return True
        var tdecl = self._resolve_decl_for_alias_step(ctx, base)
        if not tdecl.is_valid() and callee_decl.is_valid():
            if case .some(ref cbind) = ctx.state._decl_bindings.find(callee_decl):
                if cbind.module_name.byte_length() > 0:
                    var cms_r = lookup_in_module_scope(
                        ctx,
                        cbind.module_name,
                        base,
                        include_local=True,
                        is_wildcard=False,
                    )
                    if cms_r.is_known() and len(cms_r.value.value()) > 0:
                        tdecl = cms_r.value.value()[0].decl_id
        if tdecl.is_valid():
            var lay_idx_r = self._layout_idx(ctx, tdecl)
            if self.sig_cache_ptr[].layout_entries[lay_idx_r].is_known():
                ref lay = self.sig_cache_ptr[].layout_entries[lay_idx_r].value.value()
                for ci in range(len(lay.conformances)):
                    var tn = _strip_type_params(_strip_outer_parens(lay.conformances[ci].trait_name))
                    if (
                        tn == "TrivialRegisterPassable"
                        or tn == "RegisterPassableTrivial"
                        or tn == "RegisterPassable"
                    ):
                        return True
            # Source-loaded struct header fallback (`struct ScopeId(..., TrivialRegisterPassable, ...):`).
            var t_fid = FileId.INVALID
            var t_idx = -1
            if case .some(ref bind) = ctx.state._decl_bindings.find(tdecl):
                t_fid = bind.file_id
                t_idx = Int(bind.item_idx)
            if t_fid.is_valid() and t_idx >= 0:
                if case .some(ref it) = ctx.state._item_trees.find(t_fid):
                    if t_idx < len(it.items):
                        if case .some(ref gt) = ctx.state._green_trees.find(t_fid):
                            var hdr_opt = _find_child(
                                gt.arena[],
                                it.items[t_idx].node_handle,
                                SyntaxKind.HEADER,
                            )
                            if case .some(hp) = hdr_opt:
                                var htoks = List[_FlatTok]()
                                _collect_leaf_non_trivia(
                                    gt.arena[], hp[0], hp[1], htoks, True
                                )
                                var d_i = 0
                                var lp_i = -1
                                var rp_i = -1
                                for ti in range(len(htoks)):
                                    var tk = htoks[ti].kind
                                    if tk == SyntaxKind.L_BRACKET:
                                        d_i += 1
                                    elif tk == SyntaxKind.R_BRACKET and d_i > 0:
                                        d_i -= 1
                                    elif d_i == 0 and tk == SyntaxKind.L_PAREN:
                                        lp_i = ti
                                        d_i = 1
                                    elif lp_i >= 0 and d_i == 1 and tk == SyntaxKind.R_PAREN:
                                        rp_i = ti
                                        break
                                    elif lp_i < 0 and d_i == 0 and tk == SyntaxKind.COLON:
                                        break
                                if lp_i >= 0 and rp_i > lp_i + 1:
                                    var plist = _join_tok_text(
                                        gt.arena[], htoks, lp_i + 1, rp_i
                                    )
                                    var ptraits = List[String]()
                                    self._collect_trait_names_from_text(plist, ptraits)
                                    if (
                                        _has_name(ptraits, String("TrivialRegisterPassable"))
                                        or _has_name(ptraits, String("RegisterPassableTrivial"))
                                        or _has_name(ptraits, String("RegisterPassable"))
                                    ):
                                        return True
        return False

    def _eval_const_atom(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        if s >= e or depth > 32:
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        var t0 = toks[s].copy()
        var k0 = t0.kind
        # Parenthesized single expression.
        if k0 == SyntaxKind.L_PAREN and _find_matching_delim(toks, s, e) == e - 1:
            return self._eval_const_or(ctx, arena, toks, s + 1, e - 1, store, depth + 1)
        if e - s == 1:
            if k0 == SyntaxKind.KW_TRUE:
                return ComptimeValue.bool_val(True)
            if k0 == SyntaxKind.KW_FALSE:
                return ComptimeValue.bool_val(False)
            if k0 == SyntaxKind.TOK_INT:
                var txt = _node_text(arena, t0.handle)
                try:
                    var cleaned = String("")
                    var bs = txt.as_bytes()
                    for i in range(len(bs)):
                        if bs[i] != UInt8(ord("_")):
                            cleaned += String(chr(Int(bs[i])))
                    var v = Int64(Int(cleaned))
                    return ComptimeValue.int_val(v)
                except:
                    return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
            if _is_ident_token_kind(k0):
                var nm = _strip_backticks(_node_text(arena, t0.handle))
                # Do not evaluate runtime/symbolic local params.
                for si in range(len(self.scopes) - 1, -1, -1):
                    if case .some(lidx) = self.scopes[si].names.find(nm):
                        ref lb = self.body.bindings[lidx]
                        if lb.is_indeterminate or not lb.is_comptime:
                            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                var res = self._resolve_symbol_in_scope(ctx, nm)
                if len(res[0]) == 1 and res[0][0].decl_id.is_valid():
                    var ir = eval_comptime_decl(
                        ctx, res[0][0].decl_id, self.options.interp_config
                    )
                    if ir.status == AnalysisStatus.KNOWN and ir.value.is_concrete():
                        return store.clone_value_from(ir.values, ir.value)
        # Dotted static member reference like `DType.int32` / `Ordering.sequential` via `eval_comptime_decl`.
        if e - s == 3 and _is_ident_token_kind(k0) and toks[s + 1].kind == SyntaxKind.DOT and _is_ident_token_kind(toks[s + 2].kind):
            var owner_nm = _strip_backticks(_node_text(arena, t0.handle))
            var mem_nm = _strip_backticks(_node_text(arena, toks[s + 2].handle))
            var od = self._resolve_decl_for_alias_step(ctx, owner_nm)
            if od.is_valid():
                var mr_idx = self._lookup_member_cached_idx(ctx, od, mem_nm)
                if (
                    self.tables_ptr[].member_entries[mr_idx].is_known()
                    and len(self.tables_ptr[].member_entries[mr_idx].value.value()) == 1
                ):
                    var md = self.tables_ptr[].member_entries[mr_idx].value.value()[0].decl_id
                    if md.is_valid():
                        var ir = eval_comptime_decl(ctx, md, self.options.interp_config)
                        if ir.status == AnalysisStatus.KNOWN and ir.value.is_concrete():
                            return store.clone_value_from(ir.values, ir.value)
        return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)

    def _eval_const_unary(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        if s >= e or depth > 32:
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        var k = toks[s].kind
        if k == SyntaxKind.KW_NOT:
            var v = self._eval_const_unary(ctx, arena, toks, s + 1, e, store, depth + 1)
            if v.kind == ComptimeValueKind.BOOL:
                return ComptimeValue.bool_val(not v.as_bool())
            if v.kind == ComptimeValueKind.INT:
                return ComptimeValue.bool_val(v.as_int() == 0)
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        if k == SyntaxKind.MINUS:
            var v = self._eval_const_unary(ctx, arena, toks, s + 1, e, store, depth + 1)
            var r = eval_unary_arith(String("neg"), v)
            if r.handled and r.status == AnalysisStatus.KNOWN:
                return r.value
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        if k == SyntaxKind.PLUS:
            return self._eval_const_unary(ctx, arena, toks, s + 1, e, store, depth + 1)
        if k == SyntaxKind.TILDE:
            var v = self._eval_const_unary(ctx, arena, toks, s + 1, e, store, depth + 1)
            var r = eval_unary_arith(String("not"), v)
            if r.handled and r.status == AnalysisStatus.KNOWN:
                return r.value
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        return self._eval_const_atom(ctx, arena, toks, s, e, store, depth + 1)

    def _find_last_top_level(
        self, toks: List[_FlatTok], s: Int, e: Int, k1: SyntaxKind, k2: SyntaxKind = SyntaxKind.TOK_EOF, k3: SyntaxKind = SyntaxKind.TOK_EOF
    ) -> Int:
        var depth = 0
        var last = -1
        for i in range(s, e):
            var k = toks[i].kind
            if k.is_open_delim():
                depth += 1
            elif k.is_close_delim() and depth > 0:
                depth -= 1
            elif depth == 0 and i > s and (k == k1 or (k2 != SyntaxKind.TOK_EOF and k == k2) or (k3 != SyntaxKind.TOK_EOF and k == k3)):
                last = i
        return last

    def _eval_const_mul(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        var p = self._find_last_top_level(
            toks, s, e, SyntaxKind.STAR, SyntaxKind.SLASH_SLASH, SyntaxKind.PERCENT
        )
        if p >= 0:
            var lv = self._eval_const_mul(ctx, arena, toks, s, p, store, depth + 1)
            var rv = self._eval_const_unary(ctx, arena, toks, p + 1, e, store, depth + 1)
            if lv.is_concrete() and rv.is_concrete():
                var op = (
                    String("mul")
                    if toks[p].kind == SyntaxKind.STAR
                    else (
                        String("floordiv")
                        if toks[p].kind == SyntaxKind.SLASH_SLASH
                        else String("rem")
                    )
                )
                var r = eval_binary_arith(op, lv, rv)
                if r.handled and r.status == AnalysisStatus.KNOWN:
                    return r.value
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        return self._eval_const_unary(ctx, arena, toks, s, e, store, depth + 1)

    def _eval_const_add(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        var p = self._find_last_top_level(toks, s, e, SyntaxKind.PLUS, SyntaxKind.MINUS)
        if p >= 0:
            var prev_k = toks[p - 1].kind
            # Do not split unary `-` / `+` following another operator.
            if (
                prev_k == SyntaxKind.PLUS
                or prev_k == SyntaxKind.MINUS
                or prev_k == SyntaxKind.STAR
                or prev_k == SyntaxKind.SLASH_SLASH
                or prev_k == SyntaxKind.PERCENT
                or prev_k == SyntaxKind.KW_NOT
                or prev_k == SyntaxKind.KW_AND
                or prev_k == SyntaxKind.KW_OR
            ):
                return self._eval_const_mul(ctx, arena, toks, s, e, store, depth + 1)
            var lv = self._eval_const_add(ctx, arena, toks, s, p, store, depth + 1)
            var rv = self._eval_const_mul(ctx, arena, toks, p + 1, e, store, depth + 1)
            if lv.is_concrete() and rv.is_concrete():
                var op = String("add") if toks[p].kind == SyntaxKind.PLUS else String("sub")
                var r = eval_binary_arith(op, lv, rv)
                if r.handled and r.status == AnalysisStatus.KNOWN:
                    return r.value
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        return self._eval_const_mul(ctx, arena, toks, s, e, store, depth + 1)

    def _eval_const_cmp(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        var depth_d = 0
        for i in range(s + 1, e):
            var k = toks[i].kind
            if k.is_open_delim():
                depth_d += 1
            elif k.is_close_delim() and depth_d > 0:
                depth_d -= 1
            elif depth_d == 0 and (
                k == SyntaxKind.EQ_EQ
                or k == SyntaxKind.NEQ
                or k == SyntaxKind.LESS
                or k == SyntaxKind.LEQ
                or k == SyntaxKind.GREATER
                or k == SyntaxKind.GEQ
            ):
                var lv = self._eval_const_add(ctx, arena, toks, s, i, store, depth + 1)
                var rv = self._eval_const_add(ctx, arena, toks, i + 1, e, store, depth + 1)
                if lv.is_concrete() and rv.is_concrete():
                    var pred = String("eq")
                    if k == SyntaxKind.NEQ:
                        pred = String("ne")
                    elif k == SyntaxKind.LESS:
                        pred = String("lt")
                    elif k == SyntaxKind.LEQ:
                        pred = String("le")
                    elif k == SyntaxKind.GREATER:
                        pred = String("gt")
                    elif k == SyntaxKind.GEQ:
                        pred = String("ge")
                    var r = eval_cmp(pred, lv, rv, store)
                    if r.handled and r.status == AnalysisStatus.KNOWN:
                        return r.value
                return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        return self._eval_const_add(ctx, arena, toks, s, e, store, depth + 1)

    def _eval_const_and(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        var p = self._find_last_top_level(toks, s, e, SyntaxKind.KW_AND)
        if p >= 0:
            var lv = self._eval_const_and(ctx, arena, toks, s, p, store, depth + 1)
            if lv.kind == ComptimeValueKind.BOOL and not lv.as_bool():
                return ComptimeValue.bool_val(False)
            var rv = self._eval_const_cmp(ctx, arena, toks, p + 1, e, store, depth + 1)
            if lv.kind == ComptimeValueKind.BOOL and rv.kind == ComptimeValueKind.BOOL:
                return ComptimeValue.bool_val(lv.as_bool() and rv.as_bool())
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        return self._eval_const_cmp(ctx, arena, toks, s, e, store, depth + 1)

    def _eval_const_or(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
        mut store: ComptimeValueStore,
        depth: Int,
    ) -> ComptimeValue:
        var p = self._find_last_top_level(toks, s, e, SyntaxKind.KW_OR)
        if p >= 0:
            var lv = self._eval_const_or(ctx, arena, toks, s, p, store, depth + 1)
            if lv.kind == ComptimeValueKind.BOOL and lv.as_bool():
                return ComptimeValue.bool_val(True)
            var rv = self._eval_const_and(ctx, arena, toks, p + 1, e, store, depth + 1)
            if lv.kind == ComptimeValueKind.BOOL and rv.kind == ComptimeValueKind.BOOL:
                return ComptimeValue.bool_val(lv.as_bool() or rv.as_bool())
            return ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
        return self._eval_const_and(ctx, arena, toks, s, e, store, depth + 1)

    def _eval_const_bool(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        s: Int,
        e: Int,
    ) -> Optional[Bool]:
        """Evaluate a constant comptime boolean expression via `mo_v4.interp`, or `None` if symbolic/indeterminate."""
        if s >= e:
            return None
        var store = ComptimeValueStore()
        var v = self._eval_const_or(ctx, arena, toks, s, e, store, 0)
        if v.kind == ComptimeValueKind.BOOL:
            return Optional(v.as_bool())
        if v.kind == ComptimeValueKind.INT:
            return Optional(v.as_int() != 0)
        return None

    def _check_attr_on_type(
        mut self,
        mut ctx: ResolverContext,
        base: _ExprVal,
        attr_name: String,
        attr_start: UInt32,
        attr_end: UInt32,
    ) -> _ExprVal:
        """Resolve member access `base.attr_name` matching upstream `ExprNodes.cpp:2033`."""
        # Suppress cascades on canonical ERROR_TYPE_ID or indeterminate bases.
        if base.is_error or base.type_id == ERROR_TYPE_ID:
            return _ExprVal.error_val(base.abs_start, attr_end)
        if (
            attr_name == "equals"
            and len(self.fn_stack) > 0
            and not self._in_comptime_rhs
        ):
            var ob_eq = _strip_type_params(_strip_outer_parens(base.type_name))
            if (
                ob_eq == "Origin"
                or ob_eq == "ImmOrigin"
                or ob_eq == "MutOrigin"
            ):
                _ = self._emit_error(
                    String("E_ORIGIN_EQ_OUTSIDE_WHERE"),
                    String("origin equality may only be tested in 'where' clauses"),
                    attr_start,
                    attr_end,
                )
        if base.is_indeterminate:
            return _ExprVal.indet_val(
                base.indeterminate_reason, base.abs_start, attr_end
            )

        # Module attribute access: `mod.item`.
        if base.is_module and base.module_name.byte_length() > 0:
            var ms_res = resolve_export_in_module(
                ctx, base.module_name, attr_name
            )
            if ms_res.is_indeterminate():
                return _ExprVal.indet_val(
                    ms_res.reason, base.abs_start, attr_end
                )
            if ms_res.is_known():
                ref hits = ms_res.value.value()
                if len(hits) > 0:
                    var h0 = hits[0].copy()
                    var is_mod = h0.is_module_like()
                    var is_ty = (
                        h0.decl_kind == CoreDeclKind.STRUCT.code
                        or h0.decl_kind == CoreDeclKind.TRAIT.code
                        or h0.decl_kind == CoreDeclKind.ENUM.code
                        or h0.decl_kind == CoreDeclKind.UNION.code
                        or h0.decl_kind == CoreDeclKind.ALIAS.code
                    )
                    var ty = _intern_type_for_name(
                        self.body, attr_name, h0.decl_id
                    )
                    self.body.record_ref(
                        attr_start,
                        attr_end - attr_start,
                        h0.decl_id,
                        attr_name,
                        False,
                        True,
                    )
                    _ = self.body.record_expr(
                        base.abs_start,
                        attr_end - base.abs_start,
                        ty,
                        attr_name,
                        h0.decl_id,
                        False,
                    )
                    return _ExprVal(
                        type_id=ty,
                        type_name=attr_name,
                        decl_id=h0.decl_id,
                        is_type_value=is_ty,
                        is_module=is_mod,
                        module_name=h0.target_module,
                        abs_start=base.abs_start,
                        abs_end=attr_end,
                        overload_group=h0.overload_group,
                    )
            return _ExprVal.indet_val(
                IndeterminateReason.UNRESOLVED_IMPORT, base.abs_start, attr_end
            )

        var owner_name = _strip_type_params(base.type_name)
        var owner_decl = base.decl_id

        # Unwrap existential `Some[Trait]` (e.g. `mut writer: Some[Writer]`) to `Trait`
        # so `writer.write(...)` resolves against the trait's members.
        if owner_name == "Some" and base.type_name.byte_length() > 6:
            var bt_bs = base.type_name.as_bytes()
            if bt_bs[4] == UInt8(ord("[")) and bt_bs[len(bt_bs) - 1] == UInt8(ord("]")):
                var inner = _trim(StringSpan(unsafe_from_utf8=bt_bs[5 : len(bt_bs) - 1]))
                var inner_base = _strip_type_params(inner)
                if inner_base.byte_length() > 0:
                    if "&" in inner_base:
                        # Trait composition `Some[A & B]`: treat members as indeterminate
                        # unless resolved by the full trait-composition solver.
                        return _ExprVal.indet_val(
                            IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                        )
                    owner_name = inner_base
                    owner_decl = DeclId.INVALID

        # Unwrap metatype `type[Foo[...]]` -> `Foo` (e.g. `type[ParameterList[T, values]].values`).
        if owner_name == "type" and base.type_name.byte_length() > 6:
            var bt_bs = base.type_name.as_bytes()
            if bt_bs[4] == UInt8(ord("[")) and bt_bs[len(bt_bs) - 1] == UInt8(ord("]")):
                var inner = _trim(StringSpan(unsafe_from_utf8=bt_bs[5 : len(bt_bs) - 1]))
                var inner_base = _strip_type_params(inner)
                if inner_base.byte_length() > 0:
                    owner_name = inner_base
                    owner_decl = DeclId.INVALID

        # Unwrap `downcast[Value, Trait]` to its target `Trait` bound for member lookup.
        if owner_name == "downcast":
            var dargs = _split_type_args_str(base.type_name)
            if len(dargs) >= 2:
                var target_trait = _strip_type_params(dargs[1])
                if target_trait.byte_length() > 0:
                    owner_name = target_trait
                    owner_decl = DeclId.INVALID

        # Unwrap indexed `TypeList[Trait=T, ...][i]` (e.g. `Self.FullShapes[i]`,
        # `Self._shape_types[i]`, `Self._stride_types[i]`) to element trait bound `T`.
        var raw_bt = _trim(base.type_name)
        if raw_bt.byte_length() > 3 and raw_bt.as_bytes()[raw_bt.byte_length() - 1] == UInt8(ord("]")):
            var rbs = raw_bt.as_bytes()
            var lb_i = -1
            var depth_b = 0
            for i in range(len(rbs) - 1, -1, -1):
                var ch = rbs[i]
                if ch == UInt8(ord("]")):
                    depth_b += 1
                elif ch == UInt8(ord("[")):
                    depth_b -= 1
                    if depth_b == 0:
                        lb_i = i
                        break
            if lb_i > 0:
                var base_expr = _trim(String(raw_bt[byte=0:lb_i]))
                var cur_tl = base_expr
                var tl_ty = String("")
                for _ in range(6):
                    if cur_tl.byte_length() >= 9 and String(cur_tl[byte=0:9]) == "TypeList[":
                        tl_ty = cur_tl
                        break
                    if cur_tl.byte_length() > 5 and String(cur_tl[byte=0:5]) == "Self." and len(self.type_stack) > 0:
                        var m_tail = String(cur_tl[byte=5 : cur_tl.byte_length()])
                        var found_m = False
                        for ti in range(len(self.type_stack) - 1, -1, -1):
                            ref tf = self.type_stack[ti]
                            if case .some(ref minfo) = tf.members.find(m_tail):
                                if minfo.type_name.byte_length() >= 9 and String(minfo.type_name[byte=0:9]) == "TypeList[":
                                    tl_ty = minfo.type_name
                                    found_m = True
                                    break
                                if minfo.alias_target.byte_length() > 0 and minfo.alias_target != cur_tl:
                                    cur_tl = minfo.alias_target
                                    found_m = True
                                    break
                        if tl_ty.byte_length() > 0 or not found_m:
                            break
                    else:
                        break
                if tl_ty.byte_length() > 9:
                    var targs = _split_type_args_str(tl_ty)
                    for ai in range(len(targs)):
                        var ta = _trim(targs[ai])
                        if ta.byte_length() > 6 and String(ta[byte=0:6]) == "Trait=":
                            var trait_nm = _strip_type_params(_trim(String(ta[byte=6 : ta.byte_length()])))
                            if trait_nm.byte_length() > 0:
                                owner_name = trait_nm
                                owner_decl = DeclId.INVALID
                            break

        # Unwrap qualified nested/alias type names like `Self._Storage`, `Self._Impl`, or `DeviceContext.Unknown`.
        var qual_hops = 0
        while qual_hops < 6 and "." in owner_name:
            var obs = owner_name.as_bytes()
            var dot_pos = -1
            for i in range(len(obs)):
                if obs[i] == UInt8(ord(".")):
                    dot_pos = i
                    break
            if dot_pos <= 0 or dot_pos + 1 >= len(obs):
                break
            var head = String(owner_name[byte=0:dot_pos])
            var tail = String(owner_name[byte=dot_pos + 1 : len(obs)])
            var matched_qual = False
            var fallback_indet = False
            if head == "Self":
                for ti in range(len(self.type_stack) - 1, -1, -1):
                    ref tf = self.type_stack[ti]
                    if case .some(ref info) = tf.members.find(tail):
                        var at_head = _extract_alias_target_head(info.alias_target)
                        var ty_head = _extract_alias_target_head(info.type_name)
                        if at_head.byte_length() > 0 and self._has_local_struct(at_head):
                            owner_name = at_head
                            owner_decl = DeclId.INVALID
                            matched_qual = True
                            break
                        if ty_head.byte_length() > 0 and self._has_local_struct(ty_head):
                            owner_name = ty_head
                            owner_decl = DeclId.INVALID
                            matched_qual = True
                            break
                        if at_head.byte_length() > 0:
                            var ad = self._resolve_decl_for_alias_step(ctx, at_head)
                            if ad.is_valid():
                                owner_name = at_head
                                owner_decl = ad
                                matched_qual = True
                                break
                        if ty_head.byte_length() > 0:
                            var td = self._resolve_decl_for_alias_step(ctx, ty_head)
                            if td.is_valid():
                                owner_name = ty_head
                                owner_decl = td
                                matched_qual = True
                                break
                        if info.is_indeterminate:
                            fallback_indet = True
                            break
                        if at_head.byte_length() > 0:
                            owner_name = at_head
                            owner_decl = DeclId.INVALID
                            matched_qual = True
                            break
                        if ty_head.byte_length() > 0:
                            owner_name = ty_head
                            owner_decl = info.decl_id
                            matched_qual = True
                            break
            elif self._has_local_struct(head):
                var q_mem_opt: Optional[_MemberInfo] = None
                var found_qm_ov = False
                if len(self._overlay_struct_members) > 0:
                    if case .some(ref hmems) = self._overlay_struct_members.find(head):
                        found_qm_ov = True
                        if case .some(ref info) = hmems.find(tail):
                            q_mem_opt = Optional(info.copy())
                if not found_qm_ov:
                    if case .some(ref hmems) = self.tables_ptr[].local_struct_members.find(head):
                        if case .some(ref info) = hmems.find(tail):
                            q_mem_opt = Optional(info.copy())
                if case .some(ref info) = q_mem_opt:
                    var at_head = _extract_alias_target_head(info.alias_target)
                    var ty_head = _extract_alias_target_head(info.type_name)
                    if at_head.byte_length() > 0 and self._has_local_struct(at_head):
                        owner_name = at_head
                        owner_decl = DeclId.INVALID
                        matched_qual = True
                    elif ty_head.byte_length() > 0 and self._has_local_struct(ty_head):
                        owner_name = ty_head
                        owner_decl = DeclId.INVALID
                        matched_qual = True
                    elif info.is_indeterminate:
                        fallback_indet = True
                    elif at_head.byte_length() > 0:
                        owner_name = at_head
                        owner_decl = DeclId.INVALID
                        matched_qual = True
                    elif ty_head.byte_length() > 0:
                        owner_name = ty_head
                        owner_decl = info.decl_id
                        matched_qual = True
            else:
                # Cross-file qualified type name (e.g. `DeviceContext.Unknown`, `Buffer.Unknown`).
                var head_decl = self._resolve_decl_for_alias_step(ctx, head)
                if head_decl.is_valid():
                    var h_un = self._unwrap_alias_chain_ctx(ctx, head, head_decl)
                    if h_un[2]:
                        return _ExprVal.indet_val(
                            IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                        )
                    var m_idx = self._lookup_member_cached_idx(ctx, h_un[1], tail)
                    if (
                        self.tables_ptr[].member_entries[m_idx].is_known()
                        and len(self.tables_ptr[].member_entries[m_idx].value.value()) > 0
                    ):
                        var mh0 = self.tables_ptr[].member_entries[m_idx].value.value()[0].copy()
                        var msig_idx = self._sig_idx(ctx, mh0.decl_id)
                        if self.sig_cache_ptr[].sig_entries[msig_idx].is_known():
                            if self.sig_cache_ptr[].sig_entries[msig_idx].value.value().kind == CoreDeclKind.ALIAS:
                                var target = self._resolve_alias_target_step_decl_cached(ctx, mh0.decl_id)[0]
                                if _is_conditional_alias_expr(target):
                                    return _ExprVal.indet_val(
                                        IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                                    )
                                var thead = _extract_alias_target_head(target)
                                if thead.byte_length() > 0:
                                    owner_name = thead
                                    owner_decl = self._resolve_decl_for_alias_step(ctx, thead)
                                    matched_qual = True
                            else:
                                owner_name = tail
                                owner_decl = mh0.decl_id
                                matched_qual = True
                        else:
                            owner_name = tail
                            owner_decl = mh0.decl_id
                            matched_qual = True
                    else:
                        # If `head` has a generic param or alias target, avoid false error on `head.tail`.
                        var h_sig_idx = self._sig_idx(ctx, h_un[1])
                        if (
                            self.sig_cache_ptr[].sig_entries[h_sig_idx].is_known()
                            and self.sig_cache_ptr[].sig_entries[h_sig_idx].value.value().kind
                            == CoreDeclKind.ALIAS
                        ):
                            fallback_indet = True
            if fallback_indet:
                return _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                )
            if not matched_qual:
                break
            qual_hops += 1

        # `FrozenBaseImage` omits struct generic parameter names (`dtype`, `length`, `size`, `_mlir_type`)
        # from `std.simd.SIMD` / `Scalar`; return symbolic indeterminate instead of false error.
        if (
            (owner_name == "SIMD" or owner_name == "Scalar")
            and (
                attr_name == "dtype"
                or attr_name == "length"
                or attr_name == "size"
                or attr_name == "_mlir_type"
            )
        ):
            return _ExprVal.indet_val(
                IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
            )

        # Literal/metatype intrinsic `.value` / `.values` (e.g. `"False".value`, `TypeList[T].values`).
        if (
            (
                owner_name == "IntLiteral"
                or owner_name == "StringLiteral"
                or owner_name == "ParameterList"
                or owner_name == "TypeList"
            )
            and (attr_name == "value" or attr_name == "values")
        ):
            return _ExprVal.indet_val(
                IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
            )

        # Check same-file struct/trait/enum/union/extension members (fields, methods,
        # generic params, comptime aliases, nested decls) — following local alias chains.
        var cur_owner = owner_name
        var alias_hops = 0
        while alias_hops < 8 and cur_owner.byte_length() > 0:
            var cur_mem_opt: Optional[_MemberInfo] = None
            var found_cm_ov = False
            if len(self._overlay_struct_members) > 0:
                if case .some(ref mems) = self._overlay_struct_members.find(cur_owner):
                    found_cm_ov = True
                    if case .some(ref info) = mems.find(attr_name):
                        cur_mem_opt = Optional(info.copy())
            if not found_cm_ov:
                if case .some(ref mems) = self.tables_ptr[].local_struct_members.find(cur_owner):
                    if case .some(ref info) = mems.find(attr_name):
                        cur_mem_opt = Optional(info.copy())
            if case .some(ref info) = cur_mem_opt:
                var out_name = (
                    info.alias_target
                    if info.alias_target.byte_length() > 0
                    else info.type_name
                )
                var out_is_indet = info.is_indeterminate
                if (
                    info.is_mut
                    and out_name.byte_length() > 5
                    and String(out_name[byte=0:5]) == "Self."
                    and "." in String(out_name[byte=5 : out_name.byte_length()])
                ):
                    var f_tail = String(out_name[byte=5 : out_name.byte_length()])
                    var f_dot = -1
                    var f_bs = f_tail.as_bytes()
                    for fdi in range(len(f_bs)):
                        if f_bs[fdi] == UInt8(ord(".")):
                            f_dot = fdi
                            break
                    if f_dot > 0 and f_dot + 1 < len(f_bs):
                        var f_rest = String(f_tail[byte = f_dot + 1 : len(f_bs)])
                        var sub_ok = False
                        if "[" in base.type_name:
                            var targs = _split_type_args_str(base.type_name)
                            var f_rest_base = _strip_type_params(f_rest)
                            for tai in range(len(targs)):
                                var targ_base = _strip_type_params(_strip_outer_parens(targs[tai]))
                                var targ_mem_opt: Optional[_MemberInfo] = None
                                var found_tm_ov = False
                                if len(self._overlay_struct_members) > 0:
                                    if case .some(ref tmems) = self._overlay_struct_members.find(targ_base):
                                        found_tm_ov = True
                                        if case .some(ref aminfo) = tmems.find(f_rest_base):
                                            targ_mem_opt = Optional(aminfo.copy())
                                if not found_tm_ov:
                                    if case .some(ref tmems) = self.tables_ptr[].local_struct_members.find(targ_base):
                                        if case .some(ref aminfo) = tmems.find(f_rest_base):
                                            targ_mem_opt = Optional(aminfo.copy())
                                if case .some(ref aminfo) = targ_mem_opt:
                                    var atgt = (
                                        aminfo.alias_target
                                        if aminfo.alias_target.byte_length() > 0
                                        else aminfo.type_name
                                    )
                                    if atgt.byte_length() > 0:
                                        out_name = atgt
                                        sub_ok = True
                                        break
                        if not sub_ok:
                            out_is_indet = True
                var mty = _intern_type_for_name(self.body, out_name, info.decl_id)
                var rv = ValueId.INVALID
                if not info.is_mut and (not info.is_method or info.is_static_method):
                    self._rewrite_ref_to_decl_ref(base.value_id)
                if (
                    not base.is_type_value
                    and info.is_mut
                    and not info.is_type_value
                    and not info.is_method
                    and attr_end != self._suppress_getattr_end
                ):
                    var sym = self.body.ir.intern_str(attr_name)
                    var gops = List[ValueId]()
                    if base.value_id.is_valid():
                        gops.append(base.value_id)
                    var grtys = List[TypeId]()
                    var eff_rty = mty
                    if not eff_rty.is_valid() and info.is_method:
                        eff_rty = _intern_type_for_name(self.body, String("None"))
                    if eff_rty.is_valid():
                        grtys.append(eff_rty)
                    var goid = self._emit_body_op(
                        self.cur_block,
                        CoreOp.make(
                            CoreOpKind.LIT_GETATTR,
                            type_id=eff_rty,
                            callee_decl=info.decl_id,
                            name_sym=sym,
                            span_start=base.abs_start,
                            span_end=attr_end,
                        ),
                        gops,
                        grtys,
                    )
                    rv = self.body.ir.get_op_result(goid, 0)
                _ = self.body.record_expr(
                    base.abs_start,
                    attr_end - base.abs_start,
                    mty,
                    out_name,
                    info.decl_id,
                    info.is_mut,
                )
                return _ExprVal(
                    type_id=mty,
                    type_name=out_name,
                    decl_id=info.decl_id,
                    value_id=rv,
                    is_mut=info.is_mut,
                    is_type_value=info.is_type_value,
                    is_indeterminate=out_is_indet,
                    indeterminate_reason=(
                        IndeterminateReason.SYMBOLIC_PARAM
                        if out_is_indet
                        else IndeterminateReason.NONE
                    ),
                    abs_start=base.abs_start,
                    abs_end=attr_end,
                    is_callable_fn=info.is_method,
                    is_method=info.is_method,
                    is_bound_method=info.is_method and not base.is_type_value and not info.is_static_method,
                    receiver_value_id=base.value_id,
                    receiver_name=base.place_var_name,
                    is_deinit_method=info.is_deinit_method,
                    receiver_is_transfer=base.is_transfer,
                    receiver_from_getattr=base.place_field_name.byte_length() > 0,
                    place_field_name=String("") if (info.is_method or not info.is_mut) else attr_name,
                )
            if case .some(next_owner) = self._lookup_local_alias(cur_owner):
                if next_owner == cur_owner:
                    break
                cur_owner = _strip_type_params(next_owner)
                alias_hops += 1
                continue
            break

        # If `cur_owner` unwrapped to a different base type (e.g. `Bytes -> SIMD`),
        # also re-resolve `owner_decl` against the unwrapped name for `lookup_member`.
        if cur_owner != owner_name and cur_owner.byte_length() > 0:
            owner_name = cur_owner
            owner_decl = DeclId.INVALID

        # Check enclosing `type_stack` members directly (for `Self.X` and resolved `Owner.X` inside `__extension`).
        if len(self.type_stack) > 0:
            for ti in range(len(self.type_stack) - 1, -1, -1):
                ref tf = self.type_stack[ti]
                if owner_name != "Self" and owner_name != tf.type_name:
                    continue
                if case .some(ref info) = tf.members.find(attr_name):
                    var out_name = (
                        info.alias_target
                        if info.alias_target.byte_length() > 0
                        else info.type_name
                    )
                    var mty = _intern_type_for_name(self.body, out_name, info.decl_id)
                    var rv = ValueId.INVALID
                    if not info.is_mut and (not info.is_method or info.is_static_method):
                        self._rewrite_ref_to_decl_ref(base.value_id)
                    if (
                        not base.is_type_value
                        and info.is_mut
                        and not info.is_type_value
                        and not info.is_method
                        and attr_end != self._suppress_getattr_end
                    ):
                        var sym = self.body.ir.intern_str(attr_name)
                        var gops = List[ValueId]()
                        if base.value_id.is_valid():
                            gops.append(base.value_id)
                        var grtys = List[TypeId]()
                        var eff_rty = mty
                        if not eff_rty.is_valid() and info.is_method:
                            eff_rty = _intern_type_for_name(self.body, String("None"))
                        if eff_rty.is_valid():
                            grtys.append(eff_rty)
                        var goid = self._emit_body_op(
                            self.cur_block,
                            CoreOp.make(
                                CoreOpKind.LIT_GETATTR,
                                type_id=eff_rty,
                                callee_decl=info.decl_id,
                                name_sym=sym,
                                span_start=base.abs_start,
                                span_end=attr_end,
                            ),
                            gops,
                            grtys,
                        )
                        rv = self.body.ir.get_op_result(goid, 0)
                    return _ExprVal(
                        type_id=mty,
                        type_name=out_name,
                        decl_id=info.decl_id,
                        value_id=rv,
                        is_mut=info.is_mut,
                        is_type_value=info.is_type_value,
                        is_indeterminate=info.is_indeterminate,
                        indeterminate_reason=(
                            IndeterminateReason.SYMBOLIC_PARAM
                            if info.is_indeterminate
                            else IndeterminateReason.NONE
                        ),
                        abs_start=base.abs_start,
                        abs_end=attr_end,
                        is_callable_fn=info.is_method,
                        is_method=info.is_method,
                        is_bound_method=info.is_method and not base.is_type_value and not info.is_static_method,
                        receiver_value_id=base.value_id,
                        receiver_name=base.place_var_name,
                        is_deinit_method=info.is_deinit_method,
                        receiver_is_transfer=base.is_transfer,
                        receiver_from_getattr=base.place_field_name.byte_length() > 0,
                        place_field_name=String("") if (info.is_method or not info.is_mut) else attr_name,
                    )

        # Check enclosing `enum` / `union` variants.
        var e_info_opt: Optional[_EnumOrUnionInfo] = None
        if len(self._overlay_enum_infos) > 0:
            if case .some(ref ei_ov) = self._overlay_enum_infos.find(owner_name):
                e_info_opt = Optional(ei_ov.copy())
        if not e_info_opt:
            if case .some(ref ei_tb) = self.tables_ptr[].enum_infos.find(owner_name):
                e_info_opt = Optional(ei_tb.copy())
        if case .some(ref e_info) = e_info_opt:
            for vi in range(len(e_info.variants)):
                if e_info.variants[vi] == attr_name:
                    var ety = _intern_type_for_name(self.body, owner_name, e_info.decl_id)
                    _ = self.body.record_expr(
                        base.abs_start,
                        attr_end - base.abs_start,
                        ety,
                        owner_name,
                        e_info.decl_id,
                        False,
                    )
                    return _ExprVal(
                        type_id=ety,
                        type_name=owner_name,
                        decl_id=e_info.decl_id,
                        abs_start=base.abs_start,
                        abs_end=attr_end,
                    )

        # Resolve owner `DeclId` if not carried directly on `base`.
        if not owner_decl.is_valid() and owner_name.byte_length() > 0:
            var owner_res = self._resolve_symbol_in_scope(ctx, owner_name)
            if len(owner_res[0]) > 0:
                owner_decl = owner_res[0][0].decl_id

        # Query unified member lookup (`FrozenBaseImage` + source `ItemTree` + `__extension`).
        # If direct lookup finds zero hits, follow alias chains transitively via
        # `decl_signature(ctx, decl_id)` (`alias_value` / `alias_type`) with cycle guard.
        if owner_decl.is_valid():
            var eff_owner_decl = owner_decl
            var mem_idx = self._lookup_member_cached_idx(ctx, eff_owner_decl, attr_name)
            if self.tables_ptr[].member_entries[mem_idx].is_indeterminate():
                return _ExprVal.indet_val(
                    self.tables_ptr[].member_entries[mem_idx].reason, base.abs_start, attr_end
                )
            var found_hits = (
                self.tables_ptr[].member_entries[mem_idx].is_known()
                and len(self.tables_ptr[].member_entries[mem_idx].value.value()) > 0
            )
            if not found_hits:
                # Check generic type parameters on the direct declaration first (e.g. `DeviceContext.target`, `Pointer.mut`).
                var direct_sig_idx = self._sig_idx(ctx, eff_owner_decl)
                if self.sig_cache_ptr[].sig_entries[direct_sig_idx].is_known():
                    ref ds = self.sig_cache_ptr[].sig_entries[direct_sig_idx].value.value()
                    for pi in range(len(ds.params)):
                        if ds.params[pi].name == attr_name:
                            self._rewrite_ref_to_decl_ref(base.value_id)
                            return _ExprVal.indet_val(
                                IndeterminateReason.SYMBOLIC_PARAM,
                                base.abs_start,
                                attr_end,
                                ds.params[pi].type_name,
                            )
                var uhops = 0
                var visited = List[String]()
                if owner_name.byte_length() > 0:
                    visited.append(owner_name)
                while uhops < 16 and not found_hits:
                    var step = self._resolve_alias_target_step_decl_cached(ctx, eff_owner_decl)
                    var raw_target = step[0]
                    if raw_target.byte_length() == 0:
                        break
                    if _is_conditional_alias_expr(raw_target):
                        return _ExprVal.indet_val(
                            IndeterminateReason.SYMBOLIC_PARAM,
                            base.abs_start,
                            attr_end,
                        )
                    var next_base = _extract_alias_target_head(raw_target)
                    if next_base.byte_length() == 0 or _has_name(visited, next_base):
                        break
                    visited.append(next_base)
                    var next_decl = (
                        step[1]
                        if step[1].is_valid()
                        else self._resolve_decl_for_alias_step(ctx, next_base)
                    )
                    if not next_decl.is_valid() or next_decl == eff_owner_decl:
                        var sig_fb_idx = self._sig_idx(ctx, eff_owner_decl)
                        var sf_known = self.sig_cache_ptr[].sig_entries[sig_fb_idx].is_known()
                        var sf_is_alias = (
                            sf_known
                            and self.sig_cache_ptr[].sig_entries[sig_fb_idx].value.value().kind
                            == CoreDeclKind.ALIAS
                        )
                        if sf_is_alias:
                            var sf_alias_ty = self.sig_cache_ptr[].sig_entries[sig_fb_idx].value.value().alias_type
                            if sf_alias_ty.byte_length() > 0:
                                var at_head = _extract_alias_target_head(sf_alias_ty)
                                if at_head.byte_length() > 0 and not _has_name(visited, at_head):
                                    next_base = at_head
                                    next_decl = self._resolve_decl_for_alias_step(ctx, at_head)
                        if not next_decl.is_valid() or next_decl == eff_owner_decl:
                            # If `eff_owner_decl` is an alias whose target is unimported/symbolic,
                            # avoid emitting a false E_NO_ATTRIBUTE on the alias name.
                            if sf_is_alias:
                                return _ExprVal.indet_val(
                                    IndeterminateReason.SYMBOLIC_PARAM,
                                    base.abs_start,
                                    attr_end,
                                )
                            break
                    eff_owner_decl = next_decl
                    # Also check same-file members if the unwrapped base is defined locally.
                    var unwrapped_mem_opt: Optional[_MemberInfo] = None
                    var found_um_ov = False
                    if len(self._overlay_struct_members) > 0:
                        if case .some(ref lmems) = self._overlay_struct_members.find(next_base):
                            found_um_ov = True
                            if case .some(ref info) = lmems.find(attr_name):
                                unwrapped_mem_opt = Optional(info.copy())
                    if not found_um_ov:
                        if case .some(ref lmems) = self.tables_ptr[].local_struct_members.find(next_base):
                            if case .some(ref info) = lmems.find(attr_name):
                                unwrapped_mem_opt = Optional(info.copy())
                    if case .some(ref info) = unwrapped_mem_opt:
                            var out_name = (
                                info.alias_target
                                if info.alias_target.byte_length() > 0
                                else info.type_name
                            )
                            var mty = _intern_type_for_name(self.body, out_name, info.decl_id)
                            return _ExprVal(
                                type_id=mty,
                                type_name=out_name,
                                decl_id=info.decl_id,
                                is_mut=info.is_mut,
                                is_type_value=info.is_type_value,
                                is_indeterminate=info.is_indeterminate,
                                indeterminate_reason=(
                                    IndeterminateReason.SYMBOLIC_PARAM
                                    if info.is_indeterminate
                                    else IndeterminateReason.NONE
                                ),
                                abs_start=base.abs_start,
                                abs_end=attr_end,
                                is_callable_fn=info.is_method,
                                is_method=info.is_method,
                                is_bound_method=info.is_method and not base.is_type_value,
                            )
                    mem_idx = self._lookup_member_cached_idx(ctx, eff_owner_decl, attr_name)
                    if self.tables_ptr[].member_entries[mem_idx].is_indeterminate():
                        return _ExprVal.indet_val(
                            self.tables_ptr[].member_entries[mem_idx].reason, base.abs_start, attr_end
                        )
                    found_hits = (
                        self.tables_ptr[].member_entries[mem_idx].is_known()
                        and len(self.tables_ptr[].member_entries[mem_idx].value.value()) > 0
                    )
                    if not found_hits:
                        var hop_sig_idx = self._sig_idx(ctx, eff_owner_decl)
                        if self.sig_cache_ptr[].sig_entries[hop_sig_idx].is_known():
                            ref hs = self.sig_cache_ptr[].sig_entries[hop_sig_idx].value.value()
                            for pi in range(len(hs.params)):
                                if hs.params[pi].name == attr_name:
                                    self._rewrite_ref_to_decl_ref(base.value_id)
                                    return _ExprVal.indet_val(
                                        IndeterminateReason.SYMBOLIC_PARAM,
                                        base.abs_start,
                                        attr_end,
                                        hs.params[pi].type_name,
                                    )
                    uhops += 1
            if self.tables_ptr[].member_entries[mem_idx].is_known():
                if len(self.tables_ptr[].member_entries[mem_idx].value.value()) > 0:
                    var h0 = self.tables_ptr[].member_entries[mem_idx].value.value()[0].copy()
                    var m_ty_name = String("")
                    var m_ty = TypeId.INVALID
                    var val_decl_id = DeclId.INVALID
                    var is_m_fn = False
                    var is_m_ty = False
                    var is_m_mut = False
                    var is_m_field = False
                    var is_m_param = False
                    var sig_idx = self._sig_idx(ctx, h0.decl_id)
                    if self.sig_cache_ptr[].sig_entries[sig_idx].is_known():
                        var s_kind = self.sig_cache_ptr[].sig_entries[sig_idx].value.value().kind
                        if s_kind == CoreDeclKind.FIELD or s_kind == CoreDeclKind.GLOBAL:
                            is_m_field = s_kind == CoreDeclKind.FIELD
                            # Read only the type string before any nested `_sig_idx` can reallocate `sig_entries`.
                            ref s_fg = self.sig_cache_ptr[].sig_entries[sig_idx].value.value()
                            m_ty_name = _strip_outer_parens(
                                s_fg.alias_type if s_fg.alias_type.byte_length() > 0 else s_fg.return_type
                            )
                            if s_kind == CoreDeclKind.FIELD and m_ty_name.byte_length() > 0:
                                var f_raw = m_ty_name
                                var has_self_pref = (
                                    f_raw.byte_length() > 5
                                    and String(f_raw[byte=0:5]) == "Self."
                                )
                                var f_tail = (
                                    String(f_raw[byte=5 : f_raw.byte_length()])
                                    if has_self_pref
                                    else f_raw
                                )
                                var f_head = f_tail
                                var f_rest = String("")
                                var f_bs = f_tail.as_bytes()
                                for fi_d in range(len(f_bs)):
                                    if f_bs[fi_d] == UInt8(ord(".")):
                                        f_head = String(f_tail[byte=0:fi_d])
                                        f_rest = String(f_tail[byte = fi_d + 1 : len(f_bs)])
                                        break
                                var f_base = _strip_type_params(f_head)
                                var ow_sig_idx = self._sig_idx(ctx, eff_owner_decl)
                                if self.sig_cache_ptr[].sig_entries[ow_sig_idx].is_known():
                                    ref ow_sig = self.sig_cache_ptr[].sig_entries[ow_sig_idx].value.value()
                                    for pi in range(len(ow_sig.params)):
                                        if ow_sig.params[pi].name == f_base:
                                            var sub_resolved = False
                                            if f_rest.byte_length() > 0 and "[" in base.type_name:
                                                var targs = _split_type_args_str(base.type_name)
                                                if pi < len(targs):
                                                    var targ_base = _strip_type_params(_strip_outer_parens(targs[pi]))
                                                    var targ_decl = self._resolve_decl_for_alias_step(ctx, targ_base)
                                                    if targ_decl.is_valid():
                                                        var amr_idx = self._lookup_member_cached_idx(ctx, targ_decl, _strip_type_params(f_rest))
                                                        if (
                                                            self.tables_ptr[].member_entries[amr_idx].is_known()
                                                            and len(self.tables_ptr[].member_entries[amr_idx].value.value()) > 0
                                                        ):
                                                            var amr_did = self.tables_ptr[].member_entries[amr_idx].value.value()[0].decl_id
                                                            var astep = self._resolve_alias_target_step_decl_cached(ctx, amr_did)
                                                            if astep[0].byte_length() > 0 and not _is_conditional_alias_expr(astep[0]):
                                                                m_ty_name = astep[0]
                                                                val_decl_id = astep[1]
                                                                sub_resolved = True
                                            if not sub_resolved:
                                                return _ExprVal.indet_val(
                                                    IndeterminateReason.SYMBOLIC_PARAM,
                                                    base.abs_start,
                                                    attr_end,
                                                    m_ty_name,
                                                )
                                            break
                            m_ty_name = _strip_ref_prefix(m_ty_name)
                            if not val_decl_id.is_valid() and m_ty_name.byte_length() > 0:
                                var fb_nm = _strip_type_params(m_ty_name)
                                var ow_mod = String("")
                                if case .some(ref ow_bind) = ctx.state._decl_bindings.find(eff_owner_decl):
                                    ow_mod = ow_bind.module_name
                                if ow_mod.byte_length() > 0:
                                    self.tables_ptr[].sync_revision(ctx.db.revision.value)
                                    var can_cache_ow = (
                                        not ctx.db.debug_reverify
                                        and len(ctx.db.active_stack) == 0
                                        and not ctx.db.bypass_memo
                                    )
                                    var ow_key = String(ow_mod, "\x1f", fb_nm)
                                    var ow_hit = False
                                    if can_cache_ow:
                                        if case .some(cached_did) = self.tables_ptr[].owner_type_decl_cache.find(ow_key):
                                            val_decl_id = cached_did
                                            ow_hit = True
                                    if not ow_hit:
                                        var ow_res = lookup_in_module_scope(
                                            ctx,
                                            ow_mod,
                                            fb_nm,
                                            include_local=False,
                                            is_wildcard=True,
                                        )
                                        var resolved_did = DeclId.INVALID
                                        if ow_res.is_known() and len(ow_res.value.value()) > 0:
                                            resolved_did = ow_res.value.value()[0].decl_id
                                        val_decl_id = resolved_did
                                        if can_cache_ow and ow_res.is_known():
                                            if len(self.tables_ptr[].owner_type_decl_cache) > 4096:
                                                self.tables_ptr[].owner_type_decl_cache.clear()
                                            self.tables_ptr[].owner_type_decl_cache[ow_key] = resolved_did
                                if not val_decl_id.is_valid():
                                    val_decl_id = self._resolve_decl_for_alias_step(ctx, fb_nm)
                            m_ty = _intern_type_for_name(self.body, m_ty_name, val_decl_id)
                            is_m_mut = True
                        elif s_kind == CoreDeclKind.ALIAS:
                            ref s_al = self.sig_cache_ptr[].sig_entries[sig_idx].value.value()
                            is_m_param = len(s_al.params) > 0
                            var s_alias_type = s_al.alias_type
                            var s_alias_value = s_al.alias_value
                            val_decl_id = h0.decl_id
                            var eff_at = (
                                s_alias_type
                                if s_alias_type.byte_length() > 0
                                else _base_alias_declared_type(ctx, h0.decl_id)
                            )
                            if eff_at.byte_length() > 0:
                                var at_c = _strip_outer_parens(eff_at)
                                var at_b = _strip_type_params(at_c)
                                if at_b != "type" and at_b != "AnyType":
                                    if _is_conditional_alias_expr(at_c):
                                        return _ExprVal.indet_val(
                                            IndeterminateReason.SYMBOLIC_PARAM,
                                            base.abs_start,
                                            attr_end,
                                        )
                                    m_ty_name = at_c
                                    m_ty = _intern_type_for_name(self.body, m_ty_name)
                                elif (
                                    "(" in s_alias_value
                                    or "[" in s_alias_value
                                    or "." in s_alias_value
                                    or _is_conditional_alias_expr(s_alias_value)
                                ):
                                    return _ExprVal.indet_val(
                                        IndeterminateReason.SYMBOLIC_PARAM,
                                        base.abs_start,
                                        attr_end,
                                    )
                                else:
                                    m_ty_name = owner_name
                                    m_ty = _intern_type_for_name(self.body, m_ty_name, owner_decl)
                                    if not is_m_param:
                                        val_decl_id = owner_decl
                            elif (
                                "(" in s_alias_value
                                or "[" in s_alias_value
                                or "." in s_alias_value
                                or _is_conditional_alias_expr(s_alias_value)
                            ):
                                # Call/generic/dotted/conditional static alias (e.g. `Self.LayoutType.rank`, `get_gpu_info[...]()`).
                                return _ExprVal.indet_val(
                                    IndeterminateReason.SYMBOLIC_PARAM,
                                    base.abs_start,
                                    attr_end,
                                )
                            else:
                                var owner_is_trait_or_alias = False
                                var osig_idx = self._sig_idx(ctx, eff_owner_decl)
                                if self.sig_cache_ptr[].sig_entries[osig_idx].is_known():
                                    var okind = self.sig_cache_ptr[].sig_entries[osig_idx].value.value().kind
                                    if (
                                        okind == CoreDeclKind.TRAIT
                                        or okind == CoreDeclKind.ALIAS
                                    ):
                                        owner_is_trait_or_alias = True
                                if owner_is_trait_or_alias:
                                    var lit_ty = _parse_literal_value_type_name(s_alias_value)
                                    if lit_ty.byte_length() > 0:
                                        m_ty_name = lit_ty
                                        m_ty = _intern_type_for_name(self.body, m_ty_name)
                                    else:
                                        return _ExprVal.indet_val(
                                            IndeterminateReason.SYMBOLIC_PARAM,
                                            base.abs_start,
                                            attr_end,
                                        )
                                else:
                                    # Static enum/struct alias member (e.g. `Ordering.sequential`, `DType.int32`, `Int.max`, `AddressSpace.generic`).
                                    m_ty_name = owner_name
                                    m_ty = _intern_type_for_name(self.body, m_ty_name, owner_decl)
                                    if not is_m_param:
                                        val_decl_id = owner_decl
                        elif s_kind == CoreDeclKind.FN:
                            ref s_fn = self.sig_cache_ptr[].sig_entries[sig_idx].value.value()
                            m_ty_name = s_fn.name
                            m_ty = _intern_type_for_name(self.body, s_fn.return_type)
                            val_decl_id = h0.decl_id
                            is_m_fn = True
                        elif (
                            s_kind == CoreDeclKind.STRUCT
                            or s_kind == CoreDeclKind.TRAIT
                            or s_kind == CoreDeclKind.ENUM
                            or s_kind == CoreDeclKind.UNION
                        ):
                            ref s_ty = self.sig_cache_ptr[].sig_entries[sig_idx].value.value()
                            m_ty_name = s_ty.name
                            m_ty = _intern_type_for_name(self.body, m_ty_name, h0.decl_id)
                            val_decl_id = h0.decl_id
                            is_m_ty = True
                    if self.options.enable_lints:
                        var s2_idx = self._sig_idx(ctx, h0.decl_id)
                        if self.sig_cache_ptr[].sig_entries[s2_idx].is_known():
                            ref s2 = self.sig_cache_ptr[].sig_entries[s2_idx].value.value()
                            if s2.is_deprecated:
                                var di = DecoratorInfo()
                                di.is_deprecated = True
                                di.deprecation_message = s2.deprecated_message
                                check_deprecation_and_warn(
                                    di,
                                    attr_name,
                                    attr_start,
                                    attr_end,
                                    self.line_index_ptr[],
                                    self.options.lint_config,
                                    self.body,
                                )
                    self.body.record_ref(
                        attr_start,
                        attr_end - attr_start,
                        h0.decl_id,
                        attr_name,
                        False,
                        True,
                    )
                    var rv = ValueId.INVALID
                    if not is_m_field and not is_m_fn:
                        self._rewrite_ref_to_decl_ref(base.value_id)
                    if (
                        not base.is_type_value
                        and is_m_field
                        and attr_end != self._suppress_getattr_end
                    ):
                        var sym = self.body.ir.intern_str(attr_name)
                        var ops = List[ValueId]()
                        if base.value_id.is_valid():
                            ops.append(base.value_id)
                        var op = CoreOp.make(
                            CoreOpKind.LIT_GETATTR,
                            type_id=m_ty,
                            callee_decl=h0.decl_id,
                            name_sym=sym,
                            span_start=base.abs_start,
                            span_end=attr_end,
                        )
                        var res_tys = List[TypeId]()
                        if m_ty.is_valid():
                            res_tys.append(m_ty)
                        var op_id = self._emit_body_op(
                            self.cur_block, op, ops, res_tys
                        )
                        rv = self.body.ir.get_op_result(op_id, 0)
                    var is_deinit_m = False
                    if is_m_fn:
                        var s_dm_idx = self._sig_idx(ctx, h0.decl_id)
                        if self.sig_cache_ptr[].sig_entries[s_dm_idx].is_known():
                            ref s_dm = self.sig_cache_ptr[].sig_entries[s_dm_idx].value.value()
                            for mai in range(len(s_dm.args)):
                                if (
                                    s_dm.args[mai].name == "self"
                                    and s_dm.args[mai].convention == ArgConvention.DEINIT
                                ):
                                    is_deinit_m = True
                                    break
                    _ = self.body.record_expr(
                        base.abs_start,
                        attr_end - base.abs_start,
                        m_ty,
                        m_ty_name,
                        val_decl_id,
                        is_m_mut,
                    )
                    var og = h0.overload_group.copy() if is_m_fn else List[DeclId]()
                    if len(og) == 0 and h0.decl_id.is_valid() and is_m_fn:
                        og.append(h0.decl_id)
                    return _ExprVal(
                        type_id=m_ty,
                        type_name=m_ty_name,
                        decl_id=val_decl_id,
                        value_id=rv,
                        is_mut=is_m_mut,
                        is_type_value=is_m_ty,
                        abs_start=base.abs_start,
                        abs_end=attr_end,
                        overload_group=og,
                        is_callable_fn=is_m_fn,
                        is_method=is_m_fn,
                        is_bound_method=is_m_fn and not base.is_type_value,
                        is_parametric=is_m_param,
                        receiver_value_id=base.value_id,
                        receiver_name=base.place_var_name,
                        is_deinit_method=is_deinit_m,
                        receiver_is_transfer=base.is_transfer,
                        receiver_from_getattr=base.place_field_name.byte_length() > 0,
                        place_field_name=String("") if (is_m_fn or not is_m_field) else attr_name,
                    )

            # Check synthesized methods (`__init__`, `__copyinit__`, `__moveinit__`, `__deinit__`)
            # and `__getattr__` / `__getattr_param__` dynamic attribute providers.
            var lay_idx = self._layout_idx(ctx, eff_owner_decl)
            if self.sig_cache_ptr[].layout_entries[lay_idx].is_known():
                ref lay = self.sig_cache_ptr[].layout_entries[lay_idx].value.value()
                for fi in range(len(lay.fields)):
                    if lay.fields[fi].name == attr_name:
                        var ftn = _strip_outer_parens(lay.fields[fi].type_name)
                        var f_is_gen = False
                        var f_decl = DeclId.INVALID
                        if ftn.byte_length() > 0:
                            var f_tail = (
                                String(ftn[byte=5 : ftn.byte_length()])
                                if (ftn.byte_length() > 5 and String(ftn[byte=0:5]) == "Self.")
                                else ftn
                            )
                            var f_head = f_tail
                            var f_rest = String("")
                            var f_bs = f_tail.as_bytes()
                            for fi_d in range(len(f_bs)):
                                if f_bs[fi_d] == UInt8(ord(".")):
                                    f_head = String(f_tail[byte=0:fi_d])
                                    f_rest = String(f_tail[byte = fi_d + 1 : len(f_bs)])
                                    break
                            var f_base = _strip_type_params(f_head)
                            var ow_sig_idx = self._sig_idx(ctx, eff_owner_decl)
                            if self.sig_cache_ptr[].sig_entries[ow_sig_idx].is_known():
                                ref ow_sig = self.sig_cache_ptr[].sig_entries[ow_sig_idx].value.value()
                                for pi in range(len(ow_sig.params)):
                                    if ow_sig.params[pi].name == f_base:
                                        var sub_ok = False
                                        if f_rest.byte_length() > 0 and "[" in base.type_name:
                                            var targs = _split_type_args_str(base.type_name)
                                            if pi < len(targs):
                                                var targ_base = _strip_type_params(_strip_outer_parens(targs[pi]))
                                                var targ_decl = self._resolve_decl_for_alias_step(ctx, targ_base)
                                                if targ_decl.is_valid():
                                                    var amr_idx = self._lookup_member_cached_idx(ctx, targ_decl, _strip_type_params(f_rest))
                                                    if (
                                                        self.tables_ptr[].member_entries[amr_idx].is_known()
                                                        and len(self.tables_ptr[].member_entries[amr_idx].value.value()) > 0
                                                    ):
                                                        var amr_did = self.tables_ptr[].member_entries[amr_idx].value.value()[0].decl_id
                                                        var astep = self._resolve_alias_target_step_decl_cached(ctx, amr_did)
                                                        if astep[0].byte_length() > 0 and not _is_conditional_alias_expr(astep[0]):
                                                            ftn = astep[0]
                                                            f_decl = astep[1]
                                                            sub_ok = True
                                        if not sub_ok:
                                            f_is_gen = True
                                        break
                        if f_is_gen:
                            return _ExprVal.indet_val(
                                IndeterminateReason.SYMBOLIC_PARAM,
                                base.abs_start,
                                attr_end,
                                ftn,
                            )
                        var fty = _intern_type_for_name(self.body, ftn, f_decl)
                        var rv = ValueId.INVALID
                        if not base.is_type_value and attr_end != self._suppress_getattr_end:
                            var sym = self.body.ir.intern_str(attr_name)
                            var gops = List[ValueId]()
                            if base.value_id.is_valid():
                                gops.append(base.value_id)
                            var grtys = List[TypeId]()
                            if fty.is_valid():
                                grtys.append(fty)
                            var goid = self._emit_body_op(
                                self.cur_block,
                                CoreOp.make(
                                    CoreOpKind.LIT_GETATTR,
                                    type_id=fty,
                                    name_sym=sym,
                                    span_start=base.abs_start,
                                    span_end=attr_end,
                                ),
                                gops,
                                grtys,
                            )
                            rv = self.body.ir.get_op_result(goid, 0)
                        _ = self.body.record_expr(
                            base.abs_start,
                            attr_end - base.abs_start,
                            fty,
                            ftn,
                            f_decl,
                            True,
                        )
                        return _ExprVal(
                            type_id=fty,
                            type_name=ftn,
                            value_id=rv,
                            is_mut=True,
                            abs_start=base.abs_start,
                            abs_end=attr_end,
                            receiver_value_id=base.value_id,
                            receiver_name=base.place_var_name,
                            place_field_name=attr_name,
                        )
                for si in range(len(lay.synthesized_methods)):
                    if lay.synthesized_methods[si].signature.name == attr_name:
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP,
                            base.abs_start,
                            attr_end,
                        )

            var ga_idx = self._lookup_member_cached_idx(ctx, eff_owner_decl, String("__getattr__"))
            if (
                self.tables_ptr[].member_entries[ga_idx].is_known()
                and len(self.tables_ptr[].member_entries[ga_idx].value.value()) > 0
            ):
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )
            var gap_idx = self._lookup_member_cached_idx(
                ctx, eff_owner_decl, String("__getattr_param__")
            )
            if (
                self.tables_ptr[].member_entries[gap_idx].is_known()
                and len(self.tables_ptr[].member_entries[gap_idx].value.value()) > 0
            ):
                self._fn_has_comptime_intrinsic = True
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )

            # Check imported cross-file `__extension <Owner>:` blocks registered on `self.tables_ptr[].scope.extension_decls`
            # (e.g. `from .amd_structured.mla_decode import Attention`, `mla_prefill_generic` extending `SM100MLA`).
            if len(self.tables_ptr[].scope.extension_decls) > 0 and owner_name.byte_length() > 0:
                var ext_target = owner_name
                if ext_target == "Self" and len(self.type_stack) > 0:
                    ext_target = self.type_stack[len(self.type_stack) - 1].type_name
                var ext_target_sym = ctx.intern_sym(ext_target)
                for ex_i in range(len(self.tables_ptr[].scope.extension_decls)):
                    var ext_did = self.tables_ptr[].scope.extension_decls[ex_i]
                    var ext_matches = False
                    var ext_mod = String("")
                    if case .some(ref ebind) = ctx.state._decl_bindings.find(ext_did):
                        if ebind.name_sym == ext_target_sym:
                            ext_matches = True
                            ext_mod = ebind.module_name
                    if not ext_matches:
                        continue
                    if eff_owner_decl.is_valid() and ext_mod.byte_length() > 0:
                        var emod_res = resolve_export_in_module(
                            ctx, ext_mod, ext_target
                        )
                        if emod_res.is_known():
                            ref ehits = emod_res.value.value()
                            if len(ehits) > 0:
                                var same_target = False
                                for ehi in range(len(ehits)):
                                    if ehits[ehi].decl_id == eff_owner_decl:
                                        same_target = True
                                        break
                                if not same_target:
                                    continue
                    var em_idx = self._lookup_member_cached_idx(ctx, ext_did, attr_name)
                    if (
                        self.tables_ptr[].member_entries[em_idx].is_known()
                        and len(self.tables_ptr[].member_entries[em_idx].value.value()) > 0
                    ):
                        var eh0 = self.tables_ptr[].member_entries[em_idx].value.value()[0].copy()
                        var e_sig_idx = self._sig_idx(ctx, eh0.decl_id)
                        var e_is_fn = eh0.decl_kind == CoreDeclKind.FN.code
                        var e_ret_nm = attr_name
                        var e_ret_ty = TypeId.INVALID
                        if self.sig_cache_ptr[].sig_entries[e_sig_idx].is_known():
                            ref es = self.sig_cache_ptr[].sig_entries[e_sig_idx].value.value()
                            if es.kind == CoreDeclKind.FN:
                                e_is_fn = True
                                e_ret_nm = es.name
                                e_ret_ty = _intern_type_for_name(self.body, es.return_type)
                            elif es.kind == CoreDeclKind.ALIAS:
                                e_ret_nm = _strip_outer_parens(
                                    es.alias_type if es.alias_type.byte_length() > 0 else es.alias_value
                                )
                                e_ret_ty = _intern_type_for_name(self.body, e_ret_nm)
                        var e_og = eh0.overload_group.copy() if e_is_fn else List[DeclId]()
                        if len(e_og) == 0 and e_is_fn and eh0.decl_id.is_valid():
                            e_og.append(eh0.decl_id)
                        self.body.record_ref(
                            attr_start,
                            attr_end - attr_start,
                            eh0.decl_id,
                            attr_name,
                            False,
                            True,
                        )
                        return _ExprVal(
                            type_id=e_ret_ty,
                            type_name=e_ret_nm,
                            decl_id=eh0.decl_id,
                            is_mut=False,
                            is_type_value=False,
                            is_indeterminate=not e_is_fn and e_ret_nm.byte_length() == 0,
                            abs_start=base.abs_start,
                            abs_end=attr_end,
                            overload_group=e_og,
                            is_callable_fn=e_is_fn,
                            is_method=e_is_fn,
                            is_bound_method=e_is_fn and not base.is_type_value,
                        )

            # Walk declared & inherited trait conformances (e.g. `Copyable.copy`, parent traits)
            # before emitting E_NO_ATTRIBUTE.
            var seed_traits = List[String]()
            var lay_idx_st = self._layout_idx(ctx, eff_owner_decl)
            if self.sig_cache_ptr[].layout_entries[lay_idx_st].is_known():
                ref lay_t = self.sig_cache_ptr[].layout_entries[lay_idx_st].value.value()
                for ci in range(len(lay_t.conformances)):
                    seed_traits.append(lay_t.conformances[ci].trait_name)
            if self._has_member_in_traits(
                ctx, owner_name, seed_traits, attr_name, eff_owner_decl
            ) or (
                base.type_name.byte_length() > 0
                and base.type_name != owner_name
                and self._has_member_in_traits(
                    ctx, base.type_name, seed_traits, attr_name, eff_owner_decl
                )
            ):
                return _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                )

            # Compiler-provided enum/union intrinsics (`std/builtin/_enum.mojo:108,121`).
            var end_sig_idx = self._sig_idx(ctx, eff_owner_decl)
            var end_sig_known = self.sig_cache_ptr[].sig_entries[end_sig_idx].is_known()
            var end_sig_kind = (
                self.sig_cache_ptr[].sig_entries[end_sig_idx].value.value().kind
                if end_sig_known
                else CoreDeclKind.FN
            )
            var is_enum_owner = (
                self._has_enum_info(owner_name)
                or (
                    end_sig_known
                    and (
                        end_sig_kind == CoreDeclKind.ENUM
                        or end_sig_kind == CoreDeclKind.UNION
                    )
                )
            )
            if is_enum_owner and (
                attr_name == "_get_enum_discriminant"
                or attr_name == "_unsafe_get_enum_payload"
            ):
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )
            # `EnumLike` conformers synthesize case constants from `_enum_case_names` (e.g. `_Ops`).
            if _has_name(seed_traits, String("EnumLike")):
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )
            var found_lts_ov = False
            if len(self._overlay_struct_traits) > 0:
                if case .some(ref lts) = self._overlay_struct_traits.find(owner_name):
                    found_lts_ov = True
                    if _has_name(lts, String("EnumLike")):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
                    if attr_name == "copy" and (
                        _has_name(lts, String("Copyable"))
                        or _has_name(lts, String("ImplicitlyCopyable"))
                    ):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
            if not found_lts_ov:
                if case .some(ref lts) = self.tables_ptr[].local_struct_traits.find(owner_name):
                    if _has_name(lts, String("EnumLike")):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
                    if attr_name == "copy" and (
                        _has_name(lts, String("Copyable"))
                        or _has_name(lts, String("ImplicitlyCopyable"))
                    ):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
            if attr_name == "copy" and (
                _has_name(seed_traits, String("Copyable"))
                or _has_name(seed_traits, String("ImplicitlyCopyable"))
            ):
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )
            if self._has_local_alias(owner_name):
                return _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                )
            if owner_name.byte_length() > 5 and String(owner_name[byte=0:5]) == "Self.":
                var s_tail = String(owner_name[byte=5 : owner_name.byte_length()])
                for ti in range(len(self.type_stack) - 1, -1, -1):
                    ref tf = self.type_stack[ti]
                    if case .some(ref info) = tf.members.find(s_tail):
                        if info.is_indeterminate or info.alias_target.byte_length() > 0:
                            return _ExprVal.indet_val(
                                IndeterminateReason.SYMBOLIC_PARAM,
                                base.abs_start,
                                attr_end,
                            )
            if case .some(fb_own) = self._lookup_file_sym(owner_name):
                if fb_own.decl_id.is_valid():
                    var fs_own_idx = self._sig_idx(ctx, fb_own.decl_id)
                    if (
                        self.sig_cache_ptr[].sig_entries[fs_own_idx].is_known()
                        and self.sig_cache_ptr[].sig_entries[fs_own_idx].value.value().kind
                        == CoreDeclKind.ALIAS
                    ):
                        return _ExprVal.indet_val(
                            IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                        )

            # If `eff_owner_decl` is still an unexpanded `ALIAS` (e.g. conditional/multiline
            # `comptime` type alias such as `MaxPluginForTarget`, `ImmTileTensor`, `MBarType`),
            # mark indeterminate instead of emitting a false E_NO_ATTRIBUTE on the alias name.
            if end_sig_known and end_sig_kind == CoreDeclKind.ALIAS:
                return _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                )

            var found_lms_ov = False
            if len(self._overlay_struct_members) > 0:
                if case .some(ref lms) = self._overlay_struct_members.find(owner_name):
                    found_lms_ov = True
                    if "__getattr__" in lms or "__getattr_param__" in lms:
                        if "__getattr_param__" in lms:
                            self._fn_has_comptime_intrinsic = True
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
            if not found_lms_ov:
                if case .some(ref lms) = self.tables_ptr[].local_struct_members.find(owner_name):
                    if "__getattr__" in lms or "__getattr_param__" in lms:
                        if "__getattr_param__" in lms:
                            self._fn_has_comptime_intrinsic = True
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )

            # Definitively missing attribute! Emit verbatim `mojo 1.3.0` wording.
            var disp_ty = (
                base.type_name if base.type_name.byte_length() > 0 else owner_name
            )
            var msg = format_no_attribute_error(disp_ty, attr_name)
            var did = self._emit_error(
                String("E_NO_ATTRIBUTE"), msg, base.abs_start, attr_end
            )
            self.body.ir.error_provenance.record_node(
                NodeId(self.body.alloc_node_id()), did
            )
            _ = self.body.record_expr(
                base.abs_start,
                attr_end - base.abs_start,
                ERROR_TYPE_ID,
                String("<error>"),
                DeclId.INVALID,
                False,
            )
            return _ExprVal.error_val(base.abs_start, attr_end)

        # No owner `DeclId` resolved: check declared/inherited traits and enum intrinsics before emitting E_NO_ATTRIBUTE.
        if self._has_local_struct(owner_name):
            if (
                self._has_enum_info(owner_name)
                and (
                    attr_name == "_get_enum_discriminant"
                    or attr_name == "_unsafe_get_enum_payload"
                )
            ):
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )
            if self._has_member_in_traits(ctx, owner_name, List[String](), attr_name) or (
                base.type_name.byte_length() > 0
                and base.type_name != owner_name
                and self._has_member_in_traits(ctx, base.type_name, List[String](), attr_name)
            ):
                return _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                )
            var found_lts2_ov = False
            if len(self._overlay_struct_traits) > 0:
                if case .some(ref lts2) = self._overlay_struct_traits.find(owner_name):
                    found_lts2_ov = True
                    if _has_name(lts2, String("EnumLike")):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
                    if attr_name == "copy" and (
                        _has_name(lts2, String("Copyable"))
                        or _has_name(lts2, String("ImplicitlyCopyable"))
                    ):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
            if not found_lts2_ov:
                if case .some(ref lts2) = self.tables_ptr[].local_struct_traits.find(owner_name):
                    if _has_name(lts2, String("EnumLike")):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
                    if attr_name == "copy" and (
                        _has_name(lts2, String("Copyable"))
                        or _has_name(lts2, String("ImplicitlyCopyable"))
                    ):
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                        )
            var msg = format_no_attribute_error(owner_name, attr_name)
            var did = self._emit_error(
                String("E_NO_ATTRIBUTE"), msg, base.abs_start, attr_end
            )
            self.body.ir.error_provenance.record_node(
                NodeId(self.body.alloc_node_id()), did
            )
            return _ExprVal.error_val(base.abs_start, attr_end)

        return _ExprVal.indet_val(
            IndeterminateReason.UNRESOLVED_IMPORT, base.abs_start, attr_end
        )

    def _emit_and_check_conversion(
        mut self,
        mut ctx: ResolverContext,
        val: _ExprVal,
        dest: ExprDest,
        err_start: UInt32,
        err_end: UInt32,
    ) -> _ExprVal:
        """Verify implicit conversion from `val` into `dest` (`ExprConversions.cpp`)."""
        if dest.kind == ExprDestKind.NULL or not dest.has_expected_name():
            return val.copy()
        if val.is_error or val.type_id == ERROR_TYPE_ID:
            return val.copy()
        if val.is_indeterminate:
            return val.copy()

        var src_disp = _strip_ref_prefix(val.type_name)
        if val.literal_text.byte_length() > 0 and src_disp == "StringLiteral":
            src_disp = String(t'StringLiteral["{val.literal_text}"]')
        var dst_disp = _strip_ref_prefix(dest.expected_type_name)
        if len(self.type_stack) > 0:
            ref tf_self = self.type_stack[len(self.type_stack) - 1]
            if src_disp == "Self" and tf_self.type_name.byte_length() > 0:
                src_disp = tf_self.type_name
            if dst_disp == "Self" and tf_self.type_name.byte_length() > 0:
                dst_disp = tf_self.type_name
        if src_disp.byte_length() > 0 and (
            src_disp == dst_disp
            or _norm_type_ws(src_disp) == _norm_type_ws(dst_disp)
        ):
            return val.copy()
        if src_disp == "String" and _strip_type_params(dst_disp) == "StringSpan":
            return val.copy()
        if (
            src_disp.byte_length() > 0
            and not ("[" in src_disp)
            and "[" in dst_disp
            and _strip_type_params(src_disp) == _strip_type_params(dst_disp)
        ):
            self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
            return val.copy()
        if _is_conditional_alias_expr(src_disp) or _is_conditional_alias_expr(dst_disp):
            self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
            return val.copy()
        # Function value (local or imported) assigned to `OptionalReg[FnType]` / `Optional[FnType]` (e.g. plugin hook tables).
        var dst_base_opt = _strip_type_params(dst_disp)
        if dst_base_opt == "OptionalReg" or dst_base_opt == "Optional":
            var is_fn_val = val.is_callable_fn or self._has_local_fn_sig(val.type_name)
            if not is_fn_val and val.decl_id.is_valid():
                var vsig_idx = self._sig_idx(ctx, val.decl_id)
                if (
                    self.sig_cache_ptr[].sig_entries[vsig_idx].is_known()
                    and self.sig_cache_ptr[].sig_entries[vsig_idx].value.value().kind
                    == CoreDeclKind.FN
                ):
                    is_fn_val = True
            if is_fn_val:
                self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                return val.copy()
        # Symbolic `type_of(...)` return/arg types require full type-expression evaluation.
        if "type_of(" in src_disp or "type_of(" in dst_disp:
            self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
            return val.copy()
        # Substitute `Self` inside `Optional[Self]` / `OptionalReg[Self]` with enclosing type name.
        if (dst_disp == "Optional[Self]" or dst_disp == "OptionalReg[Self]") and len(self.type_stack) > 0:
            ref tf = self.type_stack[len(self.type_stack) - 1]
            if _strip_type_params(src_disp) == tf.type_name:
                return val.copy()
        # Element-wise `Tuple[...]` supporting whitespace normalization, bare `Optional`,
        # literal widening, and transitive alias unwrapping (e.g. `StencilPoint = Coord`).
        if _strip_type_params(src_disp) == "Tuple" and _strip_type_params(dst_disp) == "Tuple":
            var sargs = _split_type_args_str(src_disp)
            var dargs = _split_type_args_str(dst_disp)
            if len(sargs) > 0 and len(sargs) == len(dargs):
                var all_ok = True
                for ti in range(len(sargs)):
                    var sa = _norm_type_ws(sargs[ti])
                    var da = _norm_type_ws(dargs[ti])
                    if len(self.type_stack) > 0:
                        ref tf_tup = self.type_stack[len(self.type_stack) - 1]
                        if sa == "Self" and tf_tup.type_name.byte_length() > 0:
                            sa = _norm_type_ws(tf_tup.type_name)
                        if da == "Self" and tf_tup.type_name.byte_length() > 0:
                            da = _norm_type_ws(tf_tup.type_name)
                    if sa == da:
                        continue
                    if sargs[ti] == "Optional" and _strip_type_params(dargs[ti]) == "Optional":
                        continue
                    if dargs[ti] == "Optional" and _strip_type_params(sargs[ti]) == "Optional":
                        continue
                    var ec = can_implicitly_convert_names(sargs[ti], dargs[ti])
                    if ec.is_convertible():
                        continue
                    var su = self._unwrap_alias_chain_ctx(ctx, sargs[ti], DeclId.INVALID)
                    var du = self._unwrap_alias_chain_ctx(ctx, dargs[ti], DeclId.INVALID)
                    if su[2] or du[2]:
                        continue
                    if _norm_type_ws(su[0]) == _norm_type_ws(du[0]):
                        continue
                    var ec2 = can_implicitly_convert_names(su[0], du[0])
                    if ec2.is_convertible():
                        continue
                    var lit_su = _parse_literal_value_type_name(su[0])
                    if lit_su.byte_length() > 0:
                        if _norm_type_ws(lit_su) == _norm_type_ws(du[0]) or can_implicitly_convert_names(lit_su, du[0]).is_convertible():
                            continue
                    all_ok = False
                    break
                if all_ok:
                    return val.copy()

        # Substitute `Self.<Alias>` and check direct conversion FIRST so alias-preserving
        # rules (e.g. `StaticString -> Optional[StaticString]`, `c_int -> c_int`) succeed
        # before falling back to transitive alias-chain unwrapping.
        var src_chk = self._rewrite_self_members_in_type(src_disp)
        var dst_chk = self._rewrite_self_members_in_type(dst_disp)
        if src_chk.byte_length() > 0 and (
            src_chk == dst_chk
            or _norm_type_ws(src_chk) == _norm_type_ws(dst_chk)
        ):
            return val.copy()
        var src_ty_chk = val.type_id
        var dst_ty_chk = dest.expected_type
        if src_chk != src_disp:
            src_ty_chk = _intern_type_for_name(self.body, src_chk)
        if dst_chk != dst_disp:
            dst_ty_chk = _intern_type_for_name(self.body, dst_chk)

        var direct_conv = can_implicitly_convert(
            ctx,
            self.body.ir.types,
            src_ty_chk,
            dst_ty_chk,
            src_chk,
            dst_chk,
            dest.expected_decl,
            type_strings=Optional(self.body.ir.strings.copy()),
        )
        if direct_conv.is_convertible():
            return val.copy()
        if direct_conv.is_indeterminate():
            self.body.mark_indeterminate(direct_conv.reason)
            return val.copy()

        # Fallback: unwrap non-conditional alias chains transitively preserving full type args.
        var src_un_d = val.decl_id
        var src_vis = List[String]()
        var unwrapped_any = False
        for _ in range(8):
            var sb = _strip_type_params(src_chk)
            if "[" in src_chk or sb.byte_length() == 0 or _has_name(src_vis, sb):
                break
            src_vis.append(sb)
            if not src_un_d.is_valid():
                src_un_d = self._resolve_decl_for_alias_step(ctx, sb)
            var step = self._resolve_alias_target_step_decl_cached(ctx, src_un_d)
            var nxt = step[0]
            if nxt.byte_length() == 0:
                break
            if _is_conditional_alias_expr(nxt):
                self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                return val.copy()
            src_chk = nxt
            src_un_d = (
                step[1]
                if step[1].is_valid()
                else self._resolve_decl_for_alias_step(ctx, _strip_type_params(nxt))
            )
            src_ty_chk = _intern_type_for_name(self.body, src_chk, src_un_d)
            unwrapped_any = True
        var eff_dst_decl = dest.expected_decl
        var dst_vis = List[String]()
        for _ in range(8):
            var db = _strip_type_params(dst_chk)
            if "[" in dst_chk or db.byte_length() == 0 or _has_name(dst_vis, db):
                break
            dst_vis.append(db)
            if not eff_dst_decl.is_valid():
                eff_dst_decl = self._resolve_decl_for_alias_step(ctx, db)
            var step = self._resolve_alias_target_step_decl_cached(ctx, eff_dst_decl)
            var nxt = step[0]
            if nxt.byte_length() == 0:
                break
            if _is_conditional_alias_expr(nxt):
                self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                return val.copy()
            dst_chk = nxt
            eff_dst_decl = (
                step[1]
                if step[1].is_valid()
                else self._resolve_decl_for_alias_step(ctx, _strip_type_params(nxt))
            )
            dst_ty_chk = _intern_type_for_name(self.body, dst_chk, eff_dst_decl)
            unwrapped_any = True

        if unwrapped_any:
            if src_chk.byte_length() > 0 and src_chk == dst_chk:
                return val.copy()
            var conv = can_implicitly_convert(
                ctx,
                self.body.ir.types,
                src_ty_chk,
                dst_ty_chk,
                src_chk,
                dst_chk,
                eff_dst_decl,
                type_strings=Optional(self.body.ir.strings.copy()),
            )
            if conv.is_convertible():
                return val.copy()
            if conv.is_indeterminate():
                self.body.mark_indeterminate(conv.reason)
                return val.copy()

        if case .some(lt) = self._lookup_local_alias(_strip_type_params(src_chk)):
            if (
                _is_conditional_alias_expr(lt)
                or _strip_type_params(lt) == _strip_type_params(dst_chk)
            ):
                self.body.mark_indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
                return val.copy()

        var msg = format_implicit_convert_error(src_disp, dst_disp)
        var did = self._emit_error(
            String("E_IMPLICIT_CONVERT"), msg, err_start, err_end
        )
        self.body.ir.error_provenance.record_node(
            NodeId(self.body.alloc_node_id()), did
        )
        return _ExprVal.error_val(err_start, err_end)

    def _finish_check_call(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        callee: _ExprVal,
        call_end: UInt32,
        mut operands: List[CallOperand],
        mut ir_ops: List[ValueId],
        mut ir_arg_orig_idxs: List[Int],
        mut ir_arg_transfers: List[Bool],
        any_error_arg: Bool,
        any_indet_arg: Bool,
    ) -> _ExprVal:
        """Resolve overload set and emit CoreIR for a call whose arguments are synthesized."""

        # Emit CoreIR `lit.call` op with body-relative span.
        var call_op = CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=callee.decl_id,
            span_start=callee.abs_start,
            span_end=call_end,
        )

        # Suppress cascade if callee already errored or is indeterminate.
        if callee.is_error or callee.type_id == ERROR_TYPE_ID:
            _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
            return _ExprVal.error_val(callee.abs_start, call_end)

        # Check deprecation lint on direct/local calls.
        if self.options.enable_lints and callee.type_name.byte_length() > 0:
            var found_dec_ov = False
            if len(self._overlay_decorators) > 0:
                if case .some(ref dec) = self._overlay_decorators.find(callee.type_name):
                    found_dec_ov = True
                    check_deprecation_and_warn(
                        dec,
                        callee.type_name,
                        callee.abs_start,
                        callee.abs_end,
                        self.line_index_ptr[],
                        self.options.lint_config,
                        self.body,
                    )
                    check_unavailable_and_error(
                        dec,
                        callee.type_name,
                        callee.abs_start,
                        callee.abs_end,
                        self.line_index_ptr[],
                        self.options.lint_config,
                        self.body,
                    )
            if not found_dec_ov:
                if case .some(ref dec) = self.tables_ptr[].local_decorators.find(callee.type_name):
                    check_deprecation_and_warn(
                        dec,
                        callee.type_name,
                        callee.abs_start,
                        callee.abs_end,
                        self.line_index_ptr[],
                        self.options.lint_config,
                        self.body,
                    )
                    check_unavailable_and_error(
                        dec,
                        callee.type_name,
                        callee.abs_start,
                        callee.abs_end,
                        self.line_index_ptr[],
                        self.options.lint_config,
                        self.body,
                    )

        # Calling a type value (constructor call `Foo(...)`) returns an instance of `Foo`.
        # First check if `callee` is actually an alias to a function (e.g. `comptime f = g[p]`)
        # or conditional alias, so `default_accelerator()` returns `CompilationTarget` / indet instead
        # of a bogus `default_accelerator` instance type!
        if callee.is_type_value:
            if callee.decl_id.is_valid():
                var csig_idx = self._sig_idx(ctx, callee.decl_id)
                if (
                    self.sig_cache_ptr[].sig_entries[csig_idx].is_known()
                    and self.sig_cache_ptr[].sig_entries[csig_idx].value.value().kind
                    == CoreDeclKind.ALIAS
                ):
                    var aun = self._unwrap_alias_chain_ctx(
                        ctx, callee.type_name, callee.decl_id
                    )
                    if aun[2]:
                        _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
                        return _ExprVal.indet_val(
                            IndeterminateReason.SYMBOLIC_PARAM,
                            callee.abs_start,
                            call_end,
                        )
                    if aun[1].is_valid():
                        var tsig_idx = self._sig_idx(ctx, aun[1])
                        if self.sig_cache_ptr[].sig_entries[tsig_idx].is_known():
                            ref ts = self.sig_cache_ptr[].sig_entries[tsig_idx].value.value()
                            if ts.kind == CoreDeclKind.FN:
                                var frt = _strip_outer_parens(ts.return_type)
                                if frt.byte_length() > 0:
                                    var fty = _intern_type_for_name(self.body, frt)
                                    call_op.type_id = fty
                                    var frtys = List[TypeId]()
                                    if fty.is_valid():
                                        frtys.append(fty)
                                    var foid = self._emit_body_op(
                                        self.cur_block, call_op, ir_ops, frtys
                                    )
                                    var frv = self.body.ir.get_op_result(foid, 0)
                                    return _ExprVal(
                                        type_id=fty,
                                        type_name=frt,
                                        value_id=frv,
                                        abs_start=callee.abs_start,
                                        abs_end=call_end,
                                    )
                                _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
                                return _ExprVal.indet_val(
                                    IndeterminateReason.SYMBOLIC_PARAM,
                                    callee.abs_start,
                                    call_end,
                                )
                    else:
                        # Alias target is unimported/symbolic (e.g. `default_accelerator = get_gpu_target[...]`).
                        var raw_a = self._resolve_alias_target_step_decl_cached(ctx, callee.decl_id)[0]
                        if "[" in raw_a or raw_a.byte_length() == 0:
                            _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
                            return _ExprVal.indet_val(
                                IndeterminateReason.SYMBOLIC_PARAM,
                                callee.abs_start,
                                call_end,
                            )
            var ret_ty = callee.type_id
            var ret_name = callee.type_name
            call_op.type_id = ret_ty
            var res_tys = List[TypeId]()
            if ret_ty.is_valid():
                res_tys.append(ret_ty)
            var oid = self._emit_body_op(self.cur_block, call_op, ir_ops, res_tys)
            var rv = self.body.ir.get_op_result(oid, 0)
            _ = self.body.record_expr(
                callee.abs_start,
                call_end - callee.abs_start,
                ret_ty,
                ret_name,
                callee.decl_id,
                False,
            )
            return _ExprVal(
                type_id=ret_ty,
                type_name=ret_name,
                decl_id=callee.decl_id,
                value_id=rv,
                abs_start=callee.abs_start,
                abs_end=call_end,
            )

        if callee.is_indeterminate:
            _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
            return _ExprVal.indet_val(
                callee.indeterminate_reason, callee.abs_start, call_end
            )

        # Collect candidate signatures from local fn defs or `ResolverContext`.
        var candidates = List[OverloadCandidate]()
        var callee_base = _strip_type_params(callee.type_name)
        var used_local_sigs = False
        if not callee.is_method:
            var found_cs_ov = False
            if len(self._overlay_fn_sigs) > 0:
                if case .some(ref lsigs) = self._overlay_fn_sigs.find(callee_base):
                    found_cs_ov = True
                    used_local_sigs = True
                    for ci in range(len(lsigs)):
                        var cdecl = lsigs[ci].decl_id
                        if not cdecl.is_valid():
                            cdecl = DeclId(UInt32(ci + 1))
                        candidates.append(OverloadCandidate(lsigs[ci].copy(), cdecl))
            if not found_cs_ov:
                if case .some(ref lsigs) = self.tables_ptr[].local_fn_sigs.find(callee_base):
                    used_local_sigs = True
                    for ci in range(len(lsigs)):
                        var cdecl = lsigs[ci].decl_id
                        if not cdecl.is_valid():
                            cdecl = DeclId(UInt32(ci + 1))
                        candidates.append(OverloadCandidate(lsigs[ci].copy(), cdecl))
        if not used_local_sigs and len(callee.overload_group) > 0:
            for ci in range(len(callee.overload_group)):
                var did = callee.overload_group[ci]
                var s_idx = self._sig_idx(ctx, did)
                if self.sig_cache_ptr[].sig_entries[s_idx].is_known():
                    ref s = self.sig_cache_ptr[].sig_entries[s_idx].value.value()
                    if s.kind == CoreDeclKind.FN:
                        candidates.append(OverloadCandidate(s.copy(), did))
        elif not used_local_sigs and callee.decl_id.is_valid():
            var s_idx = self._sig_idx(ctx, callee.decl_id)
            if self.sig_cache_ptr[].sig_entries[s_idx].is_known():
                ref s = self.sig_cache_ptr[].sig_entries[s_idx].value.value()
                if s.kind == CoreDeclKind.FN:
                    candidates.append(OverloadCandidate(s.copy(), callee.decl_id))

        # Strip `self` for bound instance method calls (`obj.method(x)` does not include `self`
        # in `operands`) and named `out <name>: T` return parameters (not call arguments in Mojo 1.3).
        for ci in range(len(candidates)):
            ref csig = candidates[ci].signature
            var needs_strip = False
            for ai in range(len(csig.args)):
                if (
                    csig.args[ai].convention == ArgConvention.OUT
                    and csig.args[ai].name != "self"
                ) or (
                    callee.is_bound_method
                    and (csig.args[ai].is_self or csig.args[ai].name == "self")
                ):
                    needs_strip = True
                    break
            if needs_strip:
                var call_args = List[ArgSig]()
                for ai in range(len(csig.args)):
                    if (
                        csig.args[ai].convention == ArgConvention.OUT
                        and csig.args[ai].name != "self"
                    ):
                        if not csig.has_explicit_return and csig.args[ai].type_name.byte_length() > 0:
                            csig.has_explicit_return = True
                            csig.return_type = csig.args[ai].type_name
                            csig.return_type_id = csig.args[ai].type_id
                    elif (
                        callee.is_bound_method
                        and (csig.args[ai].is_self or csig.args[ai].name == "self")
                    ):
                        continue
                    else:
                        call_args.append(csig.args[ai].copy())
                csig.args = call_args^

        # Filter candidates by explicit `[param1, ...]` count when caller wrote subscripted params.
        if callee.explicit_type_arg_count > 0 and len(candidates) > 1:
            var filtered_cands = List[OverloadCandidate]()
            for ci in range(len(candidates)):
                ref ps = candidates[ci].signature.params
                var has_variadic_p = False
                var explicit_cap = 0
                for pi in range(len(ps)):
                    if ps[pi].is_variadic:
                        has_variadic_p = True
                    if (
                        ps[pi].passing_kind != PassingKind.INFERRED
                        and ps[pi].passing_kind != PassingKind.IMPLICIT
                        and ps[pi].passing_kind != PassingKind.KW_ONLY
                    ):
                        explicit_cap += 1
                if has_variadic_p or explicit_cap >= callee.explicit_type_arg_count:
                    filtered_cands.append(candidates[ci].copy())
            if len(filtered_cands) > 0:
                candidates = filtered_cands^

        # Populate interned TypeIds on candidate args when checking local signatures
        # so `sema_overload.resolve_overload_set` performs exact tier ranking!
        var infer_fuel = (
            self.options.fuel_limit
            if self.options.fuel_limit < UInt32(512)
            else UInt32(512)
        )
        var base_state = InferenceState(fuel_limit=infer_fuel)
        if used_local_sigs and len(candidates) > 0:
            for ci in range(len(candidates)):
                ref csig = candidates[ci].signature
                for ai in range(len(csig.args)):
                    if (
                        not csig.args[ai].type_id.is_valid()
                        and csig.args[ai].type_name.byte_length() > 0
                    ):
                        var ab = _strip_type_params(csig.args[ai].type_name)
                        var adecl = DeclId.INVALID
                        var ares = self._resolve_symbol_in_scope(ctx, ab)
                        if len(ares[0]) > 0:
                            adecl = ares[0][0].decl_id
                        csig.args[ai].type_id = _intern_type_for_name(
                            self.body, csig.args[ai].type_name, adecl
                        )
                if (
                    not csig.return_type_id.is_valid()
                    and csig.return_type.byte_length() > 0
                ):
                    var rb = _strip_type_params(csig.return_type)
                    var rdecl = DeclId.INVALID
                    var rres = self._resolve_symbol_in_scope(ctx, rb)
                    if len(rres[0]) > 0:
                        rdecl = rres[0][0].decl_id
                    csig.return_type_id = _intern_type_for_name(
                        self.body, csig.return_type, rdecl
                    )

        # Avoid spurious overload diagnostics when an argument already errored
        # or is indeterminate (e.g. generic `T` or unimplemented comptime op).
        var ret_ty = TypeId.INVALID
        var ret_name = String("")
        var ret_indet = True
        var selected_raises = False
        var selected_sig_idx = -1

        if len(candidates) > 0 and not any_error_arg and not any_indet_arg:
            var c_pos = self.line_index_ptr[].line_col(callee.abs_start)
            var call_span = TextSpan(
                self.file_path,
                callee.abs_start,
                call_end,
                c_pos[0],
                c_pos[1],
            )
            var ores = resolve_overload_set(
                callee_base,
                candidates,
                operands,
                base_state,
                self.body.ir.types,
                self.body.ir.param_exprs,
                self.body.ir.strings,
                call_span=call_span,
                syntax=CallSyntax.DIRECT_CALL,
            )
            if ores.kind == OverloadResolutionKind.SELECTED:
                if case .some(ref win) = ores.selected:
                    for ci in range(len(candidates)):
                        if (
                            candidates[ci].decl_id == win.decl_id
                            or len(candidates) == 1
                        ):
                            ref ws = candidates[ci].signature
                            if ws.return_type.byte_length() == 0 and not used_local_sigs:
                                ret_name = String("")
                                ret_indet = True
                            else:
                                ret_name = (
                                    _strip_ref_prefix(ws.return_type)
                                    if ws.return_type.byte_length() > 0
                                    else String("None")
                                )
                                var rbase = _strip_type_params(ret_name)
                                var is_gen_ret = False
                                for pi in range(len(ws.params)):
                                    if ws.params[pi].name == rbase or _type_mentions_param_name(
                                        ret_name, ws.params[pi].name
                                    ):
                                        is_gen_ret = True
                                        break
                                if not is_gen_ret and callee.is_method and rbase.byte_length() > 0:
                                    var ow_did = DeclId.INVALID
                                    if case .some(ref cbind) = ctx.state._decl_bindings.find(win.decl_id):
                                        if cbind.owner_decl_id.is_valid():
                                            ow_did = cbind.owner_decl_id
                                        elif cbind.base_decl_idx != INVALID_RAW_ID and ctx.state.base_image:
                                            var bimg = ctx.state.base_image.value()
                                            if case .some(drec) = bimg.decl_record(cbind.base_decl_idx):
                                                if drec.parent_decl != INVALID_RAW_ID:
                                                    if case .some(psym) = ctx.state._register_base_decl(drec.parent_decl):
                                                        ow_did = psym.decl_id
                                    if ow_did.is_valid():
                                        var osig_idx = self._sig_idx(ctx, ow_did)
                                        if self.sig_cache_ptr[].sig_entries[osig_idx].is_known():
                                            ref osig = self.sig_cache_ptr[].sig_entries[osig_idx].value.value()
                                            for pi in range(len(osig.params)):
                                                if osig.params[pi].name == rbase or _type_mentions_param_name(
                                                    ret_name, osig.params[pi].name
                                                ):
                                                    is_gen_ret = True
                                                    break
                                    if (
                                        not is_gen_ret
                                        and rbase.byte_length() == 1
                                        and rbase.as_bytes()[0] >= UInt8(ord("A"))
                                        and rbase.as_bytes()[0] <= UInt8(ord("Z"))
                                        and not self._resolve_decl_for_alias_step(ctx, rbase).is_valid()
                                    ):
                                        is_gen_ret = True
                                if (
                                    rbase == "Self"
                                    or "Self." in ret_name
                                    or is_gen_ret
                                    or (
                                        ret_name.byte_length() >= 8
                                        and String(ret_name[byte=0:8]) == "type_of("
                                    )
                                    or (
                                        ret_name.byte_length() >= 9
                                        and String(ret_name[byte=0:9]) == "downcast["
                                    )
                                    or (
                                        not used_local_sigs
                                        and ("Tuple[(" in ret_name or ", TypeList]" in ret_name)
                                    )
                                ):
                                    ret_indet = True
                                else:
                                    # Never reuse `ws.return_type_id` from a foreign `FrozenBaseImage`
                                    # type store inside `self.body.ir.types`!
                                    ret_ty = (
                                        ws.return_type_id
                                        if used_local_sigs and ws.return_type_id.is_valid()
                                        else _intern_type_for_name(self.body, ret_name)
                                    )
                                    ret_indet = False
                            selected_raises = ws.raises
                            selected_sig_idx = ci
                            break
            elif ores.kind == OverloadResolutionKind.NO_VIABLE:
                # Only emit hard call-mismatch errors on concrete local functions
                # (stdlib `.mojoc` overloads can carry trait packs/implicit ctors
                # handled by S6/full solver).
                if used_local_sigs and len(ores.diags) > 0:
                    # Retry with unwrapped alias names, aliased-import DeclId equality
                    # (`Durability` <-> `VfsDurability`), and `Owner.Optional` -> `Optional[Inner]`
                    # (e.g. `DeviceContext` -> `DeviceContext.Optional`).
                    var retry_cands = List[OverloadCandidate]()
                    var retry_ops = List[CallOperand]()
                    var any_alias_change = False
                    for oi in range(len(operands)):
                        var rop = operands[oi].copy()
                        if rop.type_id.is_valid():
                            var onm = self.body.ir.types.format_type(rop.type_id, self.body.ir.strings)
                            var onm_clean = _strip_ref_prefix(onm)
                            if onm_clean != onm:
                                any_alias_change = True
                                onm = onm_clean
                                rop.type_id = _intern_type_for_name(self.body, onm_clean)
                            if "Self." in onm:
                                any_alias_change = True
                                rop.type_id = TypeId.INVALID
                                retry_ops.append(rop^)
                                continue
                            var op_did = DeclId.INVALID
                            var tidx = Int(rop.type_id.raw)
                            if tidx >= 0 and tidx < len(self.body.ir.types.records):
                                var r_did = self.body.ir.types.records[tidx].decl_id
                                if r_did != INVALID_RAW_ID:
                                    op_did = DeclId(r_did)
                            var o_un = self._unwrap_alias_chain_ctx(ctx, onm, op_did)
                            if o_un[2]:
                                any_alias_change = True
                                rop.type_id = TypeId.INVALID
                            elif o_un[0].byte_length() > 0 and o_un[0] != onm:
                                any_alias_change = True
                                rop.type_id = _intern_type_for_name(self.body, o_un[0], o_un[1])
                        retry_ops.append(rop^)
                    for ci in range(len(candidates)):
                        var rc = candidates[ci].copy()
                        for ai in range(len(rc.signature.args)):
                            var anm = _strip_ref_prefix(rc.signature.args[ai].type_name)
                            if anm.byte_length() > 0:
                                if anm != rc.signature.args[ai].type_name:
                                    any_alias_change = True
                                    rc.signature.args[ai].type_name = anm
                                    rc.signature.args[ai].type_id = _intern_type_for_name(self.body, anm)
                                # Match aliased import against same underlying `DeclId` or `String -> StringSpan`.
                                if ai < len(retry_ops) and retry_ops[ai].type_id.is_valid():
                                    var op_nm = self.body.ir.types.format_type(
                                        retry_ops[ai].type_id, self.body.ir.strings
                                    )
                                    var op_b = _strip_type_params(op_nm)
                                    var arg_b = _strip_type_params(anm)
                                    if op_b == "String" and arg_b == "StringSpan":
                                        any_alias_change = True
                                        rc.signature.args[ai].type_name = op_nm
                                        rc.signature.args[ai].type_id = retry_ops[ai].type_id
                                        continue
                                    if op_b != arg_b and op_b.byte_length() > 0 and arg_b.byte_length() > 0:
                                        var arg_d = self._resolve_decl_for_alias_step(ctx, arg_b)
                                        var op_d = self._resolve_decl_for_alias_step(ctx, op_b)
                                        if not op_d.is_valid():
                                            var o_tidx = Int(retry_ops[ai].type_id.raw)
                                            if o_tidx >= 0 and o_tidx < len(self.body.ir.types.records):
                                                var raw_od = self.body.ir.types.records[o_tidx].decl_id
                                                if raw_od != INVALID_RAW_ID:
                                                    op_d = DeclId(raw_od)
                                        if arg_d.is_valid() and op_d.is_valid() and arg_d == op_d:
                                            any_alias_change = True
                                            rc.signature.args[ai].type_name = op_nm
                                            rc.signature.args[ai].type_id = retry_ops[ai].type_id
                                            continue
                                        if arg_d.is_valid():
                                            var ad_bind_opt = ctx.state._decl_bindings.find(arg_d)
                                            if ad_bind_opt:
                                                var orig_nm = ctx.state.sym_interner.resolve(ad_bind_opt.value().name_sym)
                                                if orig_nm == op_b:
                                                    any_alias_change = True
                                                    rc.signature.args[ai].type_name = op_nm
                                                    rc.signature.args[ai].type_id = retry_ops[ai].type_id
                                                    continue
                                # Check dotted `Owner.Optional` alias targeting `Optional[Inner[...]]`.
                                if "." in anm and ai < len(retry_ops) and retry_ops[ai].type_id.is_valid():
                                    var anm_bs = anm.as_bytes()
                                    var dpos = -1
                                    for di in range(len(anm_bs)):
                                        if anm_bs[di] == UInt8(ord(".")):
                                            dpos = di
                                            break
                                    if dpos > 0 and dpos + 1 < len(anm_bs):
                                        var ahead = String(anm[byte=0:dpos])
                                        var atail = String(anm[byte=dpos + 1 : len(anm_bs)])
                                        var h_decl = self._resolve_decl_for_alias_step(ctx, ahead)
                                        if h_decl.is_valid():
                                            var mr_idx = self._lookup_member_cached_idx(ctx, h_decl, atail)
                                            if (
                                                self.tables_ptr[].member_entries[mr_idx].is_known()
                                                and len(self.tables_ptr[].member_entries[mr_idx].value.value()) > 0
                                            ):
                                                var mr_did = self.tables_ptr[].member_entries[mr_idx].value.value()[0].decl_id
                                                var raw_tgt = self._resolve_alias_target_step_decl_cached(ctx, mr_did)[0]
                                                var op_nm2 = self.body.ir.types.format_type(
                                                    retry_ops[ai].type_id, self.body.ir.strings
                                                )
                                                var op_b2 = _strip_type_params(op_nm2)
                                                if (
                                                    _strip_type_params(raw_tgt) == "Optional"
                                                    or _strip_type_params(raw_tgt) == "OptionalReg"
                                                ):
                                                    var inner_args = _split_type_args_str(raw_tgt)
                                                    if len(inner_args) == 1 and _strip_type_params(inner_args[0]) == op_b2:
                                                        any_alias_change = True
                                                        rc.signature.args[ai].type_name = op_nm2
                                                        rc.signature.args[ai].type_id = retry_ops[ai].type_id
                                                        continue
                                var a_un = self._unwrap_alias_chain_ctx(ctx, anm, DeclId.INVALID)
                                if a_un[2]:
                                    any_alias_change = True
                                    rc.signature.args[ai].type_id = TypeId.INVALID
                                elif a_un[0].byte_length() > 0 and a_un[0] != anm:
                                    any_alias_change = True
                                    rc.signature.args[ai].type_name = a_un[0]
                                    rc.signature.args[ai].type_id = _intern_type_for_name(self.body, a_un[0], a_un[1])
                        retry_cands.append(rc^)
                    if any_alias_change:
                        var ores2 = resolve_overload_set(
                            callee_base,
                            retry_cands,
                            retry_ops,
                            base_state,
                            self.body.ir.types,
                            self.body.ir.param_exprs,
                            self.body.ir.strings,
                            call_span=call_span,
                            syntax=CallSyntax.DIRECT_CALL,
                        )
                        if ores2.kind != OverloadResolutionKind.NO_VIABLE:
                            _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
                            return _ExprVal.indet_val(
                                IndeterminateReason.SYMBOLIC_PARAM,
                                callee.abs_start,
                                call_end,
                            )
                    for di in range(len(ores.diags)):
                        _ = self._emit_error(
                            ores.diags[di].code,
                            ores.diags[di].message,
                            callee.abs_start,
                            call_end,
                        )
                    _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
                    return _ExprVal.error_val(callee.abs_start, call_end)
            elif ores.kind == OverloadResolutionKind.AMBIGUOUS:
                if used_local_sigs and len(ores.diags) > 0:
                    for di in range(len(ores.diags)):
                        _ = self._emit_error(
                            ores.diags[di].code,
                            ores.diags[di].message,
                            callee.abs_start,
                            call_end,
                        )
                    _ = self._emit_body_op(self.cur_block, call_op, ir_ops)
                    return _ExprVal.error_val(callee.abs_start, call_end)
        elif len(candidates) == 1:
            ref ws = candidates[0].signature
            var has_star = False
            for oi in range(len(operands)):
                if operands[oi].is_starred or operands[oi].is_double_starred:
                    has_star = True
                    break
            var arity_ok = True
            if not has_star:
                var has_vararg = False
                var max_args = 0
                var min_req = 0
                for ai in range(len(ws.args)):
                    if ws.args[ai].is_synthetic or ws.args[ai].passing_kind == PassingKind.IMPLICIT:
                        continue
                    if ws.args[ai].is_variadic:
                        has_vararg = True
                        continue
                    max_args += 1
                    if ws.args[ai].default_expr.byte_length() == 0:
                        min_req += 1
                if len(operands) < min_req or (not has_vararg and len(operands) > max_args):
                    arity_ok = False
            var has_non_raising_sibling = False
            if (
                arity_ok
                and ws.raises
                and not used_local_sigs
                and any_indet_arg
                and candidates[0].decl_id.is_valid()
            ):
                var cbidx = INVALID_RAW_ID
                var c_fid = FileId.INVALID
                var c_idx = -1
                var c_sym = SymId.INVALID
                if case .some(ref bind) = ctx.state._decl_bindings.find(candidates[0].decl_id):
                    cbidx = bind.base_decl_idx
                    c_fid = bind.file_id
                    c_idx = Int(bind.item_idx)
                    c_sym = bind.name_sym
                if cbidx != INVALID_RAW_ID and ctx.state.base_image:
                    var img = ctx.state.base_image.value()
                    if case .some(drec) = img.decl_record(cbidx):
                        if drec.parent_decl != INVALID_RAW_ID:
                            var p_opt = ctx.state._register_base_decl(drec.parent_decl)
                            if case .some(pbind) = p_opt:
                                var sib_idx = self._lookup_member_cached_idx(ctx, pbind.decl_id, callee_base)
                                if self.tables_ptr[].member_entries[sib_idx].is_known():
                                    var sibs = self.tables_ptr[].member_entries[sib_idx].value.value().copy()
                                    for si in range(len(sibs)):
                                        var sd = sibs[si].decl_id
                                        if sd == candidates[0].decl_id:
                                            continue
                                        var ss_idx = self._sig_idx(ctx, sd)
                                        if self.sig_cache_ptr[].sig_entries[ss_idx].is_known():
                                            ref ss = self.sig_cache_ptr[].sig_entries[ss_idx].value.value()
                                            if ss.kind == CoreDeclKind.FN and not ss.raises:
                                                has_non_raising_sibling = True
                                                break
                elif c_fid.is_valid() and c_idx >= 0 and c_sym.is_valid():
                    if case .some(ref ctree) = ctx.state._item_trees.find(c_fid):
                        if c_idx < len(ctree.items):
                            var parent_idx = Int(ctree.items[c_idx].parent_idx)
                            var sib_idxs = ctree.find_by_name(c_sym, parent_idx)
                            if len(sib_idxs) > 1:
                                if case .some(ref cgt) = ctx.state._green_trees.find(c_fid):
                                    for si in range(len(sib_idxs)):
                                        var sidx = sib_idxs[si]
                                        if sidx == c_idx or sidx < 0 or sidx >= len(ctree.items):
                                            continue
                                        if ctree.items[sidx].kind != ItemKind.FUNC:
                                            continue
                                        var s_hdr = _find_child(
                                            cgt.arena[],
                                            ctree.items[sidx].node_handle,
                                            SyntaxKind.HEADER,
                                        )
                                        if case .some(shp) = s_hdr:
                                            var stoks = List[_FlatTok]()
                                            _collect_leaf_non_trivia(
                                                cgt.arena[], shp[0], shp[1], stoks, True
                                            )
                                            var sib_raises = False
                                            var depth_s = 0
                                            for ti in range(len(stoks)):
                                                var tk = stoks[ti].kind
                                                if tk == SyntaxKind.L_PAREN or tk == SyntaxKind.L_BRACKET or tk == SyntaxKind.L_BRACE:
                                                    depth_s += 1
                                                elif (tk == SyntaxKind.R_PAREN or tk == SyntaxKind.R_BRACKET or tk == SyntaxKind.R_BRACE) and depth_s > 0:
                                                    depth_s -= 1
                                                elif depth_s == 0 and tk == SyntaxKind.KW_RAISES:
                                                    sib_raises = True
                                                    break
                                            if not sib_raises:
                                                has_non_raising_sibling = True
                                                break
            if arity_ok and not has_non_raising_sibling:
                selected_raises = ws.raises
            if ws.return_type.byte_length() > 0:
                ret_name = _strip_ref_prefix(ws.return_type)
                var rbase = _strip_type_params(ret_name)
                var is_gen_ret = False
                for pi in range(len(ws.params)):
                    if ws.params[pi].name == rbase or _type_mentions_param_name(
                        ret_name, ws.params[pi].name
                    ):
                        is_gen_ret = True
                        break
                if not is_gen_ret and callee.is_method and rbase.byte_length() > 0:
                    var ow_did = DeclId.INVALID
                    if case .some(ref cbind) = ctx.state._decl_bindings.find(candidates[0].decl_id):
                        if cbind.owner_decl_id.is_valid():
                            ow_did = cbind.owner_decl_id
                        elif cbind.base_decl_idx != INVALID_RAW_ID and ctx.state.base_image:
                            var bimg = ctx.state.base_image.value()
                            if case .some(drec) = bimg.decl_record(cbind.base_decl_idx):
                                if drec.parent_decl != INVALID_RAW_ID:
                                    if case .some(psym) = ctx.state._register_base_decl(drec.parent_decl):
                                        ow_did = psym.decl_id
                    if ow_did.is_valid():
                        var osig_idx = self._sig_idx(ctx, ow_did)
                        if self.sig_cache_ptr[].sig_entries[osig_idx].is_known():
                            ref osig = self.sig_cache_ptr[].sig_entries[osig_idx].value.value()
                            for pi in range(len(osig.params)):
                                if osig.params[pi].name == rbase or _type_mentions_param_name(
                                    ret_name, osig.params[pi].name
                                ):
                                    is_gen_ret = True
                                    break
                    if (
                        not is_gen_ret
                        and rbase.byte_length() == 1
                        and rbase.as_bytes()[0] >= UInt8(ord("A"))
                        and rbase.as_bytes()[0] <= UInt8(ord("Z"))
                        and not self._resolve_decl_for_alias_step(ctx, rbase).is_valid()
                    ):
                        is_gen_ret = True
                if (
                    rbase == "Self"
                    or "Self." in ret_name
                    or is_gen_ret
                    or (
                        ret_name.byte_length() >= 8
                        and String(ret_name[byte=0:8]) == "type_of("
                    )
                    or (
                        ret_name.byte_length() >= 9
                        and String(ret_name[byte=0:9]) == "downcast["
                    )
                    or (
                        not used_local_sigs
                        and ("Tuple[(" in ret_name or ", TypeList]" in ret_name)
                    )
                ):
                    ret_indet = True
                else:
                    ret_ty = (
                        ws.return_type_id
                        if used_local_sigs and ws.return_type_id.is_valid()
                        else _intern_type_for_name(self.body, ret_name)
                    )
                    ret_indet = False

        # Effect check: calling a `raises` function outside `try` / non-`raises` fn.
        # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1139
        if selected_raises and len(self.fn_stack) > 0:
            ref fn_ctx = self.fn_stack[len(self.fn_stack) - 1]
            if not fn_ctx.raises and fn_ctx.try_depth == 0:
                var notes = List[DiagNote]()
                var cp = self.line_index_ptr[].line_col(callee.abs_start)
                notes.append(
                    DiagNote(
                        String("try surrounding the call in a 'try' block"),
                        TextSpan(
                            self.file_path,
                            callee.abs_start,
                            call_end,
                            cp[0],
                            cp[1],
                        ),
                    )
                )
                if fn_ctx.decl_len > 0:
                    var fp = self.line_index_ptr[].line_col(fn_ctx.decl_offset)
                    notes.append(
                        DiagNote(
                            String("or mark surrounding function as 'raises'"),
                            TextSpan(
                                self.file_path,
                                fn_ctx.decl_offset,
                                fn_ctx.decl_offset + fn_ctx.decl_len,
                                fp[0],
                                fp[1],
                            ),
                        )
                    )
                _ = self._emit_error(
                    String("E_UNHANDLED_RAISE"),
                    format_cannot_raise_error(),
                    callee.abs_start,
                    call_end,
                    notes,
                )

        if ret_ty.is_valid():
            call_op.type_id = ret_ty
        if callee_base.byte_length() > 0:
            call_op.name_sym = self.body.ir.intern_str(callee_base)
        # Lower callee `CoreDecl` / `ArgSpec` matching `ir_ops` when signature is uniquely known.
        var matched_convs = List[ArgConvention]()
        var has_matched_sig = False
        if selected_sig_idx >= 0 and selected_sig_idx < len(candidates):
            has_matched_sig = True
        elif len(candidates) == 1:
            selected_sig_idx = 0
            has_matched_sig = True
        var call_ir_ops = ir_ops.copy()
        if has_matched_sig and len(ir_ops) > 0:
            ref msig = candidates[selected_sig_idx].signature
            var arg_specs = List[ArgSpec](capacity=len(ir_ops))
            call_ir_ops = List[ValueId](capacity=len(ir_ops))
            for k in range(len(ir_ops)):
                var oi = ir_arg_orig_idxs[k]
                var conv = ArgConvention.READ
                var pname = String("")
                var ptype_name = String("")
                if oi >= 0 and oi < len(operands):
                    var kw = operands[oi].name_str
                    var found_arg = False
                    if kw.byte_length() > 0:
                        for mai in range(len(msig.args)):
                            if msig.args[mai].name == kw:
                                conv = msig.args[mai].convention
                                pname = msig.args[mai].name
                                ptype_name = msig.args[mai].type_name
                                found_arg = True
                                break
                    if not found_arg:
                        var pos_i = 0
                        for mai in range(len(msig.args)):
                            ref marg = msig.args[mai]
                            if marg.is_synthetic or marg.passing_kind == PassingKind.IMPLICIT:
                                continue
                            if callee.is_bound_method and marg.name == "self":
                                continue
                            if marg.is_variadic:
                                conv = marg.convention
                                pname = marg.name
                                ptype_name = marg.type_name
                                break
                            if pos_i == oi:
                                conv = marg.convention
                                pname = marg.name
                                ptype_name = marg.type_name
                                break
                            pos_i += 1
                matched_convs.append(conv)
                var eff_conv = conv
                if (
                    (conv == ArgConvention.VAR or conv == ArgConvention.OWNED)
                    and not ir_arg_transfers[k]
                ):
                    eff_conv = ArgConvention.READ
                var is_ref_param = (
                    conv == ArgConvention.IMM_REF
                    or conv == ArgConvention.MUT_REF
                    or (
                        ptype_name.byte_length() >= 4
                        and String(ptype_name[byte=0:4]) == "ref "
                    )
                    or (
                        ptype_name.byte_length() >= 4
                        and String(ptype_name[byte=0:4]) == "ref["
                    )
                )
                if (
                    eff_conv == ArgConvention.READ
                    and not is_ref_param
                    and not ir_arg_transfers[k]
                    and ptype_name.byte_length() > 0
                    and self._is_non_pointer_trivial_reg_passable(
                        ctx, ptype_name, candidates[selected_sig_idx].decl_id
                    )
                ):
                    continue
                var spec = ArgSpec()
                spec.name = self.body.ir.intern_str(pname) if pname.byte_length() > 0 else SymId.INVALID
                spec.convention = eff_conv
                spec.index = UInt32(len(call_ir_ops))
                if ptype_name.byte_length() > 0:
                    var pt_clean = _strip_ref_prefix(ptype_name)
                    var pt_base = _strip_type_params(pt_clean)
                    var pt_is_generic = False
                    for pi in range(len(msig.params)):
                        if msig.params[pi].name == pt_base or _type_mentions_param_name(
                            pt_clean, msig.params[pi].name
                        ):
                            pt_is_generic = True
                            break
                    if not pt_is_generic and pt_base != "AnyType" and pt_base != "Self":
                        spec.type_id = _intern_type_for_name(self.body, pt_clean)
                    elif (
                        pt_base == "SIMD"
                        or pt_base == "Scalar"
                        or pt_base == "Bool"
                        or pt_base == "DType"
                        or _is_concrete_scalar_type_name(pt_base)
                    ):
                        spec.type_id = _intern_type_for_name(self.body, pt_base)
                call_ir_ops.append(ir_ops[k])
                arg_specs.append(spec)
            if len(arg_specs) > 0:
                var lowered_decl = self._lower_callee_decl(callee_base, arg_specs)
                call_op.callee_decl = lowered_decl
        var res_tys = List[TypeId]()
        if ret_ty.is_valid():
            res_tys.append(ret_ty)
        var oid = self._emit_body_op(self.cur_block, call_op, call_ir_ops, res_tys)
        var rv = self.body.ir.get_op_result(oid, 0)
        # Emit post-call `LIT_DROP` for `deinit self` only on `__deinit__`, explicit `^`
        # transfers, or non-`Deinitable` / linear structs (copyable `Optional.or_else`
        # copies `self` implicitly when not transferred).
        if callee.is_deinit_method or callee_base == "__deinit__":
            var should_drop_receiver = (
                callee_base == "__deinit__" or callee.receiver_is_transfer
            )
            if (
                not should_drop_receiver
                and not callee.receiver_from_getattr
                and callee.receiver_name.byte_length() > 0
            ):
                var rlb_idx = self._lookup_local_idx(callee.receiver_name)
                if rlb_idx >= 0:
                    var rbase = _strip_type_params(self.body.bindings[rlb_idx].type_name)
                    var found_rsli_ov = False
                    if len(self._overlay_struct_life_infos) > 0:
                        if case .some(ref rsli) = self._overlay_struct_life_infos.find(rbase):
                            found_rsli_ov = True
                            if rsli.destroy_mode == BODY_DESTROY_LINEAR:
                                should_drop_receiver = True
                    if not found_rsli_ov:
                        if case .some(ref rsli) = self.tables_ptr[].local_struct_life_infos.find(rbase):
                            if rsli.destroy_mode == BODY_DESTROY_LINEAR:
                                should_drop_receiver = True
            if should_drop_receiver:
                var dops = List[ValueId]()
                if callee.receiver_value_id.is_valid():
                    dops.append(callee.receiver_value_id)
                var dsym = (
                    self.body.ir.intern_str(callee.receiver_name)
                    if callee.receiver_name.byte_length() > 0
                    else SymId.INVALID
                )
                if len(dops) > 0 or dsym.is_valid():
                    _ = self._emit_body_op(
                        self.cur_block,
                        CoreOp.make(
                            CoreOpKind.LIT_DROP,
                            name_sym=dsym,
                            span_start=callee.abs_start,
                            span_end=call_end,
                            flags=LIFE_FLAG_EXPLICIT_DEINIT,
                        ),
                        dops,
                    )
        # Emit post-call `LIT_DROP` for `deinit` args and `LIT_LOAD(CONSUME)` for `x^` args.
        for k in range(len(ir_ops)):
            if k < len(matched_convs) and matched_convs[k] == ArgConvention.DEINIT:
                var dops = List[ValueId]()
                dops.append(ir_ops[k])
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_DROP,
                        span_start=callee.abs_start,
                        span_end=call_end,
                        flags=LIFE_FLAG_EXPLICIT_DEINIT,
                    ),
                    dops,
                )
            elif ir_arg_transfers[k]:
                var lops = List[ValueId]()
                lops.append(ir_ops[k])
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_LOAD,
                        span_start=callee.abs_start,
                        span_end=call_end,
                        flags=LIFE_FLAG_CONSUME,
                    ),
                    lops,
                )
        _ = self.body.record_expr(
            callee.abs_start,
            call_end - callee.abs_start,
            ret_ty,
            ret_name,
            DeclId.INVALID,
            False,
        )
        return _ExprVal(
            type_id=ret_ty,
            type_name=ret_name,
            decl_id=DeclId.INVALID,
            value_id=rv,
            is_indeterminate=ret_indet,
            indeterminate_reason=(
                IndeterminateReason.UNSUPPORTED_OP
                if ret_indet
                else IndeterminateReason.NONE
            ),
            abs_start=callee.abs_start,
            abs_end=call_end,
        )

    def _synth_fn_type_atom(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        idx: Int,
        end: Int,
    ) -> Tuple[_ExprVal, Int]:
        """Synthesize a function-type expression (`def[...](...) -> RetType`)."""
        var a_s = toks[idx].abs_start
        var a_e = toks[idx].abs_end
        self._push_scope()
        var ti = idx + 1
        if ti < end and toks[ti].kind == SyntaxKind.SUBSCRIPT_LIST:
            var gkids = _collect_non_trivia(arena, toks[ti].handle, toks[ti].abs_start)
            var glo = 1 if (len(gkids) > 0 and gkids[0].kind == SyntaxKind.L_BRACKET) else 0
            var ghi = len(gkids) - 1 if (len(gkids) > 0 and gkids[len(gkids) - 1].kind == SyntaxKind.R_BRACKET) else len(gkids)
            var gparams = _parse_param_entries_from_slice(arena, gkids, glo, ghi)
            for gi in range(len(gparams)):
                self._bind_local(
                    ctx,
                    gparams[gi][0],
                    TypeId.INVALID,
                    gparams[gi][1],
                    is_param=True,
                    is_comptime=True,
                    abs_offset=gparams[gi][2],
                    length=gparams[gi][3],
                    is_indeterminate=True,
                )
            ti += 1
        elif ti < end and toks[ti].kind == SyntaxKind.L_BRACKET:
            var cb = _find_matching_delim(toks, ti, end)
            if cb > ti:
                var gparams = _parse_param_entries_from_slice(arena, toks, ti + 1, cb)
                for gi in range(len(gparams)):
                    self._bind_local(
                        ctx,
                        gparams[gi][0],
                        TypeId.INVALID,
                        gparams[gi][1],
                        is_param=True,
                        is_comptime=True,
                        abs_offset=gparams[gi][2],
                        length=gparams[gi][3],
                        is_indeterminate=True,
                    )
                ti = cb + 1
        var end_i = end
        if ti < end and (toks[ti].kind == SyntaxKind.ARG_LIST or toks[ti].kind == SyntaxKind.L_PAREN):
            if toks[ti].kind == SyntaxKind.ARG_LIST:
                ti += 1
            else:
                var cp = _find_matching_delim(toks, ti, end)
                ti = cp + 1 if cp >= 0 else end
        # Advance across trailing qualifiers (`thin`, `abi(...)`, `raises`, `-> RetType`).
        while ti < end_i:
            var tk = toks[ti].kind
            if tk == SyntaxKind.COMMA or tk == SyntaxKind.R_PAREN or tk == SyntaxKind.R_BRACKET or tk == SyntaxKind.EQUAL:
                end_i = ti
                break
            ti += 1
        self._pop_scope()
        var fn_ty_end = toks[end_i - 1].abs_end if end_i > idx else a_e
        return (
            _ExprVal.indet_val(
                IndeterminateReason.UNSUPPORTED_OP, a_s, fn_ty_end, String("def")
            ),
            end_i,
        )

    def _bind_lambda_params(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        idx: Int,
        colon_i: Int,
    ):
        """Parse and bind lambda parameter names into the freshly pushed scope."""
        # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp
        var pi = idx + 1
        var parsed_params = False
        # Optional `[generic params]` or CST `CALL_EXPR(SUBSCRIPT_LIST, ARG_LIST)` for `lambda [i]():`.
        if pi < colon_i and toks[pi].kind == SyntaxKind.CALL_EXPR:
            var ckids = _collect_non_trivia(arena, toks[pi].handle, toks[pi].abs_start)
            for cki in range(len(ckids)):
                var ck = ckids[cki].kind
                if ck == SyntaxKind.SUBSCRIPT_LIST:
                    var gkids = _collect_non_trivia(arena, ckids[cki].handle, ckids[cki].abs_start)
                    var glo = 1 if (len(gkids) > 0 and gkids[0].kind == SyntaxKind.L_BRACKET) else 0
                    var ghi = len(gkids) - 1 if (len(gkids) > 0 and gkids[len(gkids) - 1].kind == SyntaxKind.R_BRACKET) else len(gkids)
                    var gparams = _parse_param_entries_from_slice(arena, gkids, glo, ghi)
                    for gi in range(len(gparams)):
                        self._bind_local(
                            ctx,
                            gparams[gi][0],
                            TypeId.INVALID,
                            gparams[gi][1],
                            is_param=True,
                            is_comptime=True,
                            abs_offset=gparams[gi][2],
                            length=gparams[gi][3],
                            is_indeterminate=True,
                        )
                    parsed_params = True
                elif ck == SyntaxKind.ARG_LIST:
                    var akids = _collect_non_trivia(arena, ckids[cki].handle, ckids[cki].abs_start)
                    var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                    var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                    var pentries = _parse_param_entries_from_slice(arena, akids, alo, ahi)
                    for ei in range(len(pentries)):
                        var pty_nm = pentries[ei][1]
                        var pty_id = _intern_type_for_name(self.body, pty_nm) if pty_nm.byte_length() > 0 else TypeId.INVALID
                        self._bind_local(
                            ctx,
                            pentries[ei][0],
                            pty_id,
                            pty_nm,
                            is_param=True,
                            abs_offset=pentries[ei][2],
                            length=pentries[ei][3],
                            is_indeterminate=True,
                        )
                    parsed_params = True
            pi += 1
        elif pi < colon_i and toks[pi].kind == SyntaxKind.SUBSCRIPT_LIST:
            var gkids = _collect_non_trivia(arena, toks[pi].handle, toks[pi].abs_start)
            var glo = 1 if (len(gkids) > 0 and gkids[0].kind == SyntaxKind.L_BRACKET) else 0
            var ghi = len(gkids) - 1 if (len(gkids) > 0 and gkids[len(gkids) - 1].kind == SyntaxKind.R_BRACKET) else len(gkids)
            var gparams = _parse_param_entries_from_slice(arena, gkids, glo, ghi)
            for gi in range(len(gparams)):
                self._bind_local(
                    ctx,
                    gparams[gi][0],
                    TypeId.INVALID,
                    gparams[gi][1],
                    is_param=True,
                    is_comptime=True,
                    abs_offset=gparams[gi][2],
                    length=gparams[gi][3],
                    is_indeterminate=True,
                )
            pi += 1
            parsed_params = True
        elif pi < colon_i and toks[pi].kind == SyntaxKind.L_BRACKET:
            var cb = _find_matching_delim(toks, pi, colon_i)
            if cb > pi:
                var gparams = _parse_param_entries_from_slice(arena, toks, pi + 1, cb)
                for gi in range(len(gparams)):
                    self._bind_local(
                        ctx,
                        gparams[gi][0],
                        TypeId.INVALID,
                        gparams[gi][1],
                        is_param=True,
                        is_comptime=True,
                        abs_offset=gparams[gi][2],
                        length=gparams[gi][3],
                        is_indeterminate=True,
                    )
                pi = cb + 1
                parsed_params = True
        # Parenthesized `(i: Int, j: Int = 0)`.
        if pi < colon_i and toks[pi].kind == SyntaxKind.L_PAREN:
            var cp = _find_matching_delim(toks, pi, colon_i)
            if cp > pi:
                var pentries = _parse_param_entries_from_slice(arena, toks, pi + 1, cp)
                for ei in range(len(pentries)):
                    var pty_nm = pentries[ei][1]
                    var pty_id = _intern_type_for_name(self.body, pty_nm) if pty_nm.byte_length() > 0 else TypeId.INVALID
                    self._bind_local(
                        ctx,
                        pentries[ei][0],
                        pty_id,
                        pty_nm,
                        is_param=True,
                        abs_offset=pentries[ei][2],
                        length=pentries[ei][3],
                        is_indeterminate=True,
                    )
                parsed_params = True
        if not parsed_params:
            var arr_i = _find_top_level_tok(toks, idx + 1, colon_i, SyntaxKind.ARROW)
            var pend = arr_i if arr_i >= 0 else colon_i
            var psegs = _split_top_level_commas(toks, idx + 1, pend)
            for si in range(len(psegs)):
                var ps = psegs[si][0]
                if ps < psegs[si][1] and _is_ident_token_kind(toks[ps].kind):
                    var pn = _strip_backticks(_node_text(arena, toks[ps].handle))
                    self._bind_local(
                        ctx,
                        pn,
                        TypeId.INVALID,
                        String(""),
                        is_param=True,
                        abs_offset=toks[ps].abs_start,
                        length=toks[ps].abs_end - toks[ps].abs_start,
                        is_indeterminate=True,
                    )

    def _synth_leaf_atom(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        tok: _FlatTok,
        has_next: Bool,
        next_tok: _FlatTok,
        idx: Int,
        dest: ExprDest,
    ) -> Tuple[_ExprVal, Int]:
        """Synthesize a non-recursive leaf expression atom starting at `tok`."""
        var k = tok.kind
        var a_s = tok.abs_start
        var a_e = tok.abs_end

        # Completion cursor check inside partial `.` expression.
        if case .some(cursor) = self.options.completion_cursor_offset:
            if k == SyntaxKind.ATTR_EXPR:
                if a_s <= cursor and cursor <= a_e:
                    var akids = _collect_non_trivia(arena, tok.handle, a_s)
                    var recv_name = String("")
                    if len(akids) > 0 and _is_ident_token_kind(akids[0].kind):
                        var dummy_tok = _FlatTok(
                            GreenHandle.INVALID,
                            SyntaxKind.TOK_EOF,
                            UInt32(0),
                            UInt32(0),
                        )
                        var rval = self._synth_leaf_atom(
                            ctx,
                            arena,
                            akids[0].copy(),
                            False,
                            dummy_tok,
                            0,
                            ExprDest.null(ExprContext.ATTRIBUTE_REF_BASE),
                        )[0].copy()
                        recv_name = rval.type_name
                    self._snapshot_completion(
                        dest, member_prefix=String(""), receiver_type_name=recv_name
                    )
                    return (
                        _ExprVal.indet_val(
                            IndeterminateReason.CANCELLED, a_s, a_e
                        ),
                        idx + 1,
                    )

        # Contextual enum/union variant: `.Variant` / `.Variant(payload)`.
        if k == SyntaxKind.DOT and has_next and _is_ident_token_kind(
            next_tok.kind
        ):
            var vname = _strip_backticks(_node_text(arena, next_tok.handle))
            var vend = next_tok.abs_end
            if dest.has_expected_name():
                var exp_base = _strip_type_params(dest.expected_type_name)
                var ei_hit: Optional[_EnumOrUnionInfo] = None
                if len(self._overlay_enum_infos) > 0:
                    if case .some(ref ei_ov) = self._overlay_enum_infos.find(exp_base):
                        ei_hit = Optional(ei_ov.copy())
                if not ei_hit:
                    if case .some(ref ei_tb) = self.tables_ptr[].enum_infos.find(exp_base):
                        ei_hit = Optional(ei_tb.copy())
                if case .some(ref ei) = ei_hit:
                    for vi in range(len(ei.variants)):
                        if ei.variants[vi] == vname:
                            _ = self.body.record_expr(
                                a_s,
                                vend - a_s,
                                dest.expected_type,
                                dest.expected_type_name,
                                ei.decl_id,
                                False,
                            )
                            return (
                                _ExprVal(
                                    type_id=dest.expected_type,
                                    type_name=dest.expected_type_name,
                                    decl_id=ei.decl_id,
                                    abs_start=a_s,
                                    abs_end=vend,
                                ),
                                idx + 2,
                            )
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM, a_s, vend
                ),
                idx + 2,
            )

        # Literals.
        if k == SyntaxKind.TOK_INT:
            var raw = _node_text(arena, tok.handle)
            var ty = self.body.ir.types.int_literal_type()
            var vid = self._emit_const_op(ty, raw, a_s, a_e)
            _ = self.body.record_expr(a_s, a_e - a_s, ty, String("IntLiteral"))
            return (
                _ExprVal(
                    type_id=ty,
                    type_name=String("IntLiteral"),
                    value_id=vid,
                    literal_text=raw,
                    abs_start=a_s,
                    abs_end=a_e,
                ),
                idx + 1,
            )

        if k == SyntaxKind.TOK_FLOAT:
            var raw = _node_text(arena, tok.handle)
            var ty = self.body.ir.types.float_literal_type()
            var vid = self._emit_const_op(ty, raw, a_s, a_e)
            _ = self.body.record_expr(a_s, a_e - a_s, ty, String("FloatLiteral"))
            return (
                _ExprVal(
                    type_id=ty,
                    type_name=String("FloatLiteral"),
                    value_id=vid,
                    literal_text=raw,
                    abs_start=a_s,
                    abs_end=a_e,
                ),
                idx + 1,
            )

        if k.is_string_literal() or k == SyntaxKind.TOK_BYTES:
            var raw = _node_text(arena, tok.handle)
            var inner = _strip_string_literal_value(raw)
            var ty = self.body.ir.types.string_literal_type()
            var disp = (
                String(t'StringLiteral["{inner}"]')
                if inner.byte_length() > 0
                else String("StringLiteral")
            )
            var vid = self._emit_const_op(ty, inner, a_s, a_e)
            _ = self.body.record_expr(a_s, a_e - a_s, ty, disp)
            return (
                _ExprVal(
                    type_id=ty,
                    type_name=disp,
                    value_id=vid,
                    literal_text=inner,
                    abs_start=a_s,
                    abs_end=a_e,
                ),
                idx + 1,
            )

        if k == SyntaxKind.KW_TRUE or k == SyntaxKind.KW_FALSE:
            var raw = _node_text(arena, tok.handle)
            var ty = self.body.ir.types.bool_type()
            var vid = self._emit_const_op(ty, raw, a_s, a_e)
            _ = self.body.record_expr(a_s, a_e - a_s, ty, String("Bool"))
            return (
                _ExprVal(
                    type_id=ty,
                    type_name=String("Bool"),
                    value_id=vid,
                    literal_text=raw,
                    abs_start=a_s,
                    abs_end=a_e,
                ),
                idx + 1,
            )

        if k == SyntaxKind.KW_NONE:
            var ty = self.body.ir.types.void_type()
            var vid = self._emit_const_op(ty, String("None"), a_s, a_e)
            _ = self.body.record_expr(a_s, a_e - a_s, ty, String("None"))
            return (
                _ExprVal(
                    type_id=ty,
                    type_name=String("None"),
                    value_id=vid,
                    abs_start=a_s,
                    abs_end=a_e,
                ),
                idx + 1,
            )

        if k == SyntaxKind.ELLIPSIS:
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, a_s, a_e
                ),
                idx + 1,
            )

        # `__generator_type[name: Type, ...] Ret` is tokenized as `KW_GENERATOR_TYPE`, not `TOK_IDENT`.
        if k == SyntaxKind.KW_GENERATOR_TYPE:
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP,
                    a_s,
                    a_e,
                    String("__generator_type"),
                ),
                idx + 1,
            )

        if k == SyntaxKind.KW_TYPE_OF:
            self._fn_has_comptime_intrinsic = True
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP,
                    a_s,
                    a_e,
                    String("type_of"),
                ),
                idx + 1,
            )

        # Identifiers / `Self` / soft keywords used as values.
        if _is_ident_token_kind(k):
            var name = _strip_backticks(_node_text(arena, tok.handle))
            if name == "type_of":
                self._fn_has_comptime_intrinsic = True
            # 1. Check lexical locals / params / comptime bindings.
            var lb_lidx = self._lookup_local_idx(name)
            if lb_lidx >= 0:
                var lb_ty_name = self.body.bindings[lb_lidx].type_name
                var lb_ty = self.body.bindings[lb_lidx].type_id
                var lb_decl = self.body.bindings[lb_lidx].decl_id
                var lb_mut = self.body.bindings[lb_lidx].is_mut
                var lb_is_ty = self.body.bindings[lb_lidx].is_type_value
                var lb_is_comptime = self.body.bindings[lb_lidx].is_comptime
                var lb_is_indet = self.body.bindings[lb_lidx].is_indeterminate
                var lb_is_param = False
                if lb_is_ty and lb_decl.is_valid():
                    var lsig_idx = self._sig_idx(ctx, lb_decl)
                    if self.sig_cache_ptr[].sig_entries[lsig_idx].is_known():
                        var lsig_is_alias = (
                            self.sig_cache_ptr[].sig_entries[lsig_idx].value.value().kind
                            == CoreDeclKind.ALIAS
                        )
                        var lsig_no_params = (
                            len(self.sig_cache_ptr[].sig_entries[lsig_idx].value.value().params)
                            == 0
                        )
                        var lsig_alias_ty = (
                            self.sig_cache_ptr[].sig_entries[lsig_idx].value.value().alias_type
                            if lsig_is_alias and lsig_no_params
                            else String("")
                        )
                        if lsig_is_alias:
                            lb_is_param = True
                            if lsig_no_params:
                                var eff_at = (
                                    lsig_alias_ty
                                    if lsig_alias_ty.byte_length() > 0
                                    else _base_alias_declared_type(ctx, lb_decl)
                                )
                                if eff_at.byte_length() > 0:
                                    var at_clean = _strip_outer_parens(eff_at)
                                    var at_base = _strip_type_params(at_clean)
                                    var is_val_ty = (
                                        at_base == "Bool"
                                        or _is_concrete_scalar_type_name(at_base)
                                        or at_base == "String"
                                        or at_base == "StaticString"
                                    )
                                    if (
                                        not is_val_ty
                                        and at_base != "AnyType"
                                        and at_base != "type"
                                        and at_base != "TrivialRegisterPassable"
                                        and at_base != "Copyable"
                                        and at_base != "Movable"
                                    ):
                                        var at_decl = self._resolve_decl_for_alias_step(ctx, at_base)
                                        if at_decl.is_valid():
                                            var at_sig_idx = self._sig_idx(ctx, at_decl)
                                            if self.sig_cache_ptr[].sig_entries[at_sig_idx].is_known():
                                                var ak = self.sig_cache_ptr[].sig_entries[at_sig_idx].value.value().kind
                                                if (
                                                    ak == CoreDeclKind.STRUCT
                                                    or ak == CoreDeclKind.ENUM
                                                    or ak == CoreDeclKind.UNION
                                                ):
                                                    is_val_ty = True
                                    if is_val_ty:
                                        lb_ty_name = at_clean
                                        lb_ty = _intern_type_for_name(self.body, lb_ty_name)
                                        lb_is_ty = False
                var sym = self.body.ir.intern_str(name)
                var ref_op_k = (
                    CoreOpKind.LIT_DECL_REF
                    if (
                        lb_is_comptime
                        or name in self._imm_pattern_names
                        or self._in_comptime_rhs
                    )
                    else CoreOpKind.LIT_REF
                )
                var op = CoreOp.make(
                    ref_op_k,
                    type_id=lb_ty,
                    callee_decl=lb_decl,
                    name_sym=sym,
                    span_start=a_s,
                    span_end=a_e,
                )
                var rtys = List[TypeId]()
                if lb_ty.is_valid():
                    rtys.append(lb_ty)
                var oid = self._emit_body_op(
                    self.cur_block, op, List[ValueId](), rtys
                )
                var rv = self.body.ir.get_op_result(oid, 0)
                _ = self.body.record_expr(
                    a_s, a_e - a_s, lb_ty, lb_ty_name, lb_decl, lb_mut
                )
                self.body.record_ref(a_s, a_e - a_s, lb_decl, name, False, False)
                return (
                    _ExprVal(
                        type_id=lb_ty,
                        type_name=lb_ty_name,
                        decl_id=lb_decl,
                        value_id=rv,
                        is_mut=lb_mut,
                        is_type_value=lb_is_ty,
                        is_indeterminate=lb_is_indet,
                        indeterminate_reason=(
                            IndeterminateReason.SYMBOLIC_PARAM
                            if lb_is_indet
                            else IndeterminateReason.NONE
                        ),
                        abs_start=a_s,
                        abs_end=a_e,
                        is_parametric=lb_is_param,
                        place_var_name=name,
                    ),
                    idx + 1,
                )

            # 1b. Check pre-registered same-file top-level decls & imports (incl. forward refs, `_private`, `from mod import *`).
            if case .some(fb) = self._lookup_file_sym(name):
                var fb_ty_name = fb.type_name
                var fb_is_ty = fb.is_type_value
                var fb_is_param = False
                if fb.decl_id.is_valid():
                    var fsig_idx = self._sig_idx(ctx, fb.decl_id)
                    if self.sig_cache_ptr[].sig_entries[fsig_idx].is_known():
                        var fsig_is_alias = (
                            self.sig_cache_ptr[].sig_entries[fsig_idx].value.value().kind
                            == CoreDeclKind.ALIAS
                        )
                        var fsig_no_params = (
                            len(self.sig_cache_ptr[].sig_entries[fsig_idx].value.value().params)
                            == 0
                        )
                        var fsig_alias_ty = (
                            self.sig_cache_ptr[].sig_entries[fsig_idx].value.value().alias_type
                            if fsig_is_alias and fsig_no_params
                            else String("")
                        )
                        if fsig_is_alias:
                            fb_is_param = True
                            if fsig_no_params:
                                var eff_at = (
                                    fsig_alias_ty
                                    if fsig_alias_ty.byte_length() > 0
                                    else _base_alias_declared_type(ctx, fb.decl_id)
                                )
                                if eff_at.byte_length() > 0:
                                    var at_clean = _strip_outer_parens(eff_at)
                                    var at_base = _strip_type_params(at_clean)
                                    var is_val_ty = (
                                        at_base == "Bool"
                                        or _is_concrete_scalar_type_name(at_base)
                                        or at_base == "String"
                                        or at_base == "StaticString"
                                    )
                                    if (
                                        not is_val_ty
                                        and at_base != "AnyType"
                                        and at_base != "type"
                                        and at_base != "TrivialRegisterPassable"
                                        and at_base != "Copyable"
                                        and at_base != "Movable"
                                    ):
                                        var at_decl = self._resolve_decl_for_alias_step(ctx, at_base)
                                        if at_decl.is_valid():
                                            var at_sig_idx = self._sig_idx(ctx, at_decl)
                                            if self.sig_cache_ptr[].sig_entries[at_sig_idx].is_known():
                                                var ak = self.sig_cache_ptr[].sig_entries[at_sig_idx].value.value().kind
                                                if (
                                                    ak == CoreDeclKind.STRUCT
                                                    or ak == CoreDeclKind.ENUM
                                                    or ak == CoreDeclKind.UNION
                                                ):
                                                    is_val_ty = True
                                    if is_val_ty:
                                        fb_ty_name = at_clean
                                        fb_is_ty = False
                var fb_ty = _intern_type_for_name(self.body, fb_ty_name, fb.decl_id)
                var sym = self.body.ir.intern_str(name)
                var op = CoreOp.make(
                    CoreOpKind.LIT_DECL_REF,
                    type_id=fb_ty,
                    callee_decl=fb.decl_id,
                    name_sym=sym,
                    span_start=a_s,
                    span_end=a_e,
                )
                var rtys = List[TypeId]()
                if fb_ty.is_valid():
                    rtys.append(fb_ty)
                var oid = self._emit_body_op(
                    self.cur_block, op, List[ValueId](), rtys
                )
                var rv = self.body.ir.get_op_result(oid, 0)
                _ = self.body.record_expr(
                    a_s, a_e - a_s, fb_ty, fb_ty_name, fb.decl_id, fb.is_mut
                )
                self.body.record_ref(a_s, a_e - a_s, fb.decl_id, name, False, False)
                return (
                    _ExprVal(
                        type_id=fb_ty,
                        type_name=fb_ty_name,
                        decl_id=fb.decl_id,
                        value_id=rv,
                        is_mut=fb.is_mut,
                        is_type_value=fb_is_ty,
                        is_indeterminate=fb.is_indeterminate,
                        indeterminate_reason=(
                            IndeterminateReason.UNRESOLVED_IMPORT
                            if fb.is_indeterminate
                            else IndeterminateReason.NONE
                        ),
                        abs_start=a_s,
                        abs_end=a_e,
                        is_parametric=fb_is_param,
                    ),
                    idx + 1,
                )

            # 2. Check locally declared functions (for recursion / forward refs).
            var fn_hit = False
            var fn_did = DeclId.INVALID
            var fn_og = List[DeclId]()
            var found_fn_ov = False
            if len(self._overlay_fn_sigs) > 0:
                if case .some(ref lsigs) = self._overlay_fn_sigs.find(name):
                    found_fn_ov = True
                    fn_hit = True
                    fn_did = lsigs[0].decl_id if len(lsigs) > 0 else DeclId.INVALID
                    for i in range(len(lsigs)):
                        if lsigs[i].decl_id.is_valid():
                            fn_og.append(lsigs[i].decl_id)
            if not found_fn_ov:
                if case .some(ref lsigs) = self.tables_ptr[].local_fn_sigs.find(name):
                    fn_hit = True
                    fn_did = lsigs[0].decl_id if len(lsigs) > 0 else DeclId.INVALID
                    for i in range(len(lsigs)):
                        if lsigs[i].decl_id.is_valid():
                            fn_og.append(lsigs[i].decl_id)
            if fn_hit:
                _ = self.body.record_expr(a_s, a_e - a_s, TypeId.INVALID, name, fn_did, False)
                return (
                    _ExprVal(
                        type_id=TypeId.INVALID,
                        type_name=name,
                        decl_id=fn_did,
                        abs_start=a_s,
                        abs_end=a_e,
                        overload_group=fn_og,
                        is_callable_fn=True,
                    ),
                    idx + 1,
                )

            # 3. Check `Self` inside struct/trait/enum/union/extension.
            if name == "Self" and len(self.type_stack) > 0:
                ref tf = self.type_stack[len(self.type_stack) - 1]
                _ = self.body.record_expr(
                    a_s, a_e - a_s, tf.type_id, tf.type_name, tf.decl_id, False
                )
                return (
                    _ExprVal(
                        type_id=tf.type_id,
                        type_name=tf.type_name,
                        decl_id=tf.decl_id,
                        is_type_value=True,
                        abs_start=a_s,
                        abs_end=a_e,
                    ),
                    idx + 1,
                )

            # 4. Check compiler / MLIR intrinsics (incl. `__mlir_deferred_attr`, `__mlir_deferred_type`, `__generator_type`).
            if _is_compiler_intrinsic(name) or _is_mlir_intrinsic_name(name):
                if _is_mlir_intrinsic_name(name):
                    self._has_mlir_op = True
                elif _is_compiler_intrinsic(name):
                    self._fn_has_comptime_intrinsic = True
                return (
                    _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP, a_s, a_e, name
                    ),
                    idx + 1,
                )

            # 5. Query `mo_v4.resolve` (file scope + imports + `std.prelude`).
            var resolved = self._resolve_symbol_in_scope(ctx, name)
            if not resolved[1].is_none():
                return (_ExprVal.indet_val(resolved[1], a_s, a_e, name), idx + 1)
            if len(resolved[0]) > 0:
                var h0 = resolved[0][0].copy()
                var is_mod = h0.is_module_like()
                var is_fn = h0.decl_kind == CoreDeclKind.FN.code
                var is_ty = (
                    h0.decl_kind == CoreDeclKind.STRUCT.code
                    or h0.decl_kind == CoreDeclKind.TRAIT.code
                    or h0.decl_kind == CoreDeclKind.ENUM.code
                    or h0.decl_kind == CoreDeclKind.UNION.code
                    or h0.decl_kind == CoreDeclKind.ALIAS.code
                )
                var ty = _intern_type_for_name(self.body, name, h0.decl_id)
                var val_ty_name = name
                var is_val_indet = False
                var out_is_ty = is_ty
                if h0.decl_kind == CoreDeclKind.ALIAS.code and h0.decl_id.is_valid():
                    var asig_idx = self._sig_idx(ctx, h0.decl_id)
                    if self.sig_cache_ptr[].sig_entries[asig_idx].is_known():
                        var asig_no_params = (
                            len(self.sig_cache_ptr[].sig_entries[asig_idx].value.value().params)
                            == 0
                        )
                        var asig_alias_ty = (
                            self.sig_cache_ptr[].sig_entries[asig_idx].value.value().alias_type
                            if asig_no_params
                            else String("")
                        )
                        var asig_alias_val = (
                            self.sig_cache_ptr[].sig_entries[asig_idx].value.value().alias_value
                            if asig_no_params and asig_alias_ty.byte_length() == 0
                            else String("")
                        )
                        if asig_no_params:
                            if asig_alias_ty.byte_length() > 0:
                                var at_clean = _strip_outer_parens(asig_alias_ty)
                                var at_base = _strip_type_params(at_clean)
                                if at_base != "AnyType" and at_base != "type" and at_base != "TrivialRegisterPassable" and at_base != "Copyable" and at_base != "Movable":
                                    var is_val_ty = (
                                        _is_concrete_scalar_type_name(at_base)
                                        or at_base == "Bool"
                                        or at_base == "String"
                                        or at_base == "StaticString"
                                    )
                                    if not is_val_ty:
                                        var at_decl = self._resolve_decl_for_alias_step(ctx, at_base)
                                        if at_decl.is_valid():
                                            var at_sig_idx = self._sig_idx(ctx, at_decl)
                                            if self.sig_cache_ptr[].sig_entries[at_sig_idx].is_known():
                                                var ak = self.sig_cache_ptr[].sig_entries[at_sig_idx].value.value().kind
                                                if (
                                                    ak == CoreDeclKind.STRUCT
                                                    or ak == CoreDeclKind.ENUM
                                                    or ak == CoreDeclKind.UNION
                                                ):
                                                    is_val_ty = True
                                    if is_val_ty:
                                        val_ty_name = at_clean
                                        ty = _intern_type_for_name(self.body, val_ty_name)
                                        out_is_ty = False
                            elif asig_alias_val.byte_length() > 0:
                                var lit_tn = _parse_literal_value_type_name(asig_alias_val)
                                if lit_tn.byte_length() > 0:
                                    val_ty_name = lit_tn
                                    ty = _intern_type_for_name(self.body, val_ty_name)
                                    out_is_ty = False
                var sym = self.body.ir.intern_str(name)
                var op = CoreOp.make(
                    CoreOpKind.LIT_DECL_REF,
                    type_id=ty,
                    callee_decl=h0.decl_id,
                    name_sym=sym,
                    span_start=a_s,
                    span_end=a_e,
                )
                var rtys = List[TypeId]()
                if ty.is_valid():
                    rtys.append(ty)
                var oid = self._emit_body_op(
                    self.cur_block, op, List[ValueId](), rtys
                )
                var rv = self.body.ir.get_op_result(oid, 0)
                _ = self.body.record_expr(a_s, a_e - a_s, ty, val_ty_name, h0.decl_id, False)
                self.body.record_ref(a_s, a_e - a_s, h0.decl_id, name, False, False)
                var og = h0.overload_group.copy() if is_fn else List[DeclId]()
                if len(og) == 0 and h0.decl_id.is_valid() and is_fn:
                    og.append(h0.decl_id)
                return (
                    _ExprVal(
                        type_id=ty,
                        type_name=val_ty_name,
                        decl_id=h0.decl_id,
                        value_id=rv,
                        is_type_value=out_is_ty,
                        is_module=is_mod,
                        module_name=h0.target_module,
                        is_indeterminate=is_val_indet,
                        abs_start=a_s,
                        abs_end=a_e,
                        overload_group=og,
                        is_callable_fn=is_fn,
                        is_parametric=h0.decl_kind == CoreDeclKind.ALIAS.code,
                    ),
                    idx + 1,
                )

            # 6. Builtin types/functions when BaseImage isn't loaded in unit tests.
            if not self._has_base_image and (
                _is_known_builtin_type_name(name)
                or _is_known_builtin_fn_name(name)
            ):
                var is_ty = _is_known_builtin_type_name(name)
                var ty = _intern_type_for_name(self.body, name) if is_ty else TypeId.INVALID
                return (
                    _ExprVal(
                        type_id=ty,
                        type_name=name,
                        is_type_value=is_ty,
                        is_indeterminate=not is_ty,
                        indeterminate_reason=(
                            IndeterminateReason.UNRESOLVED_IMPORT
                            if not is_ty
                            else IndeterminateReason.NONE
                        ),
                        abs_start=a_s,
                        abs_end=a_e,
                    ),
                    idx + 1,
                )

            # 6b. Forward local `var` referenced inside a `comptime` RHS (e.g. `simd_width_of[p_smem_tile.dtype]()`).
            if self._in_comptime_rhs and name in self._forward_var_names:
                return (
                    _ExprVal.indet_val(
                        IndeterminateReason.SYMBOLIC_PARAM, a_s, a_e, name
                    ),
                    idx + 1,
                )

            # 7. Definitely undefined identifier! Emit verbatim `mojo 1.3.0` wording (with near-miss suggestion).
            if self.options.strict_unknown_decl:
                var unk_msg = format_unknown_decl_error(name)
                if name == "typeof":
                    unk_msg += "; did you mean 'type_of'?"
                elif name.byte_length() >= 3:
                    var max_d = 1 if name.byte_length() <= 4 else 2
                    var best_d = max_d + 1
                    var best_nm = String("")
                    var best_cnt = 0
                    var nb = name.as_bytes()
                    var nlen = len(nb)
                    for si in range(len(self.scopes) - 1, -1, -1):
                        for entry in self.scopes[si].names.items():
                            var cand = entry.key
                            var clen = cand.byte_length()
                            if clen < 3 or cand == name:
                                continue
                            var diff_l = clen - nlen if clen >= nlen else nlen - clen
                            if diff_l > max_d:
                                continue
                            var cb = cand.as_bytes()
                            var prev_r = List[Int](capacity=clen + 1)
                            var cur_r = List[Int](capacity=clen + 1)
                            for j in range(clen + 1):
                                prev_r.append(j)
                                cur_r.append(0)
                            for i in range(1, nlen + 1):
                                cur_r[0] = i
                                var row_min = i
                                for j in range(1, clen + 1):
                                    var cost = 0 if nb[i - 1] == cb[j - 1] else 1
                                    var d = prev_r[j - 1] + cost
                                    var ins = cur_r[j - 1] + 1
                                    var dele = prev_r[j] + 1
                                    if ins < d:
                                        d = ins
                                    if dele < d:
                                        d = dele
                                    cur_r[j] = d
                                    if d < row_min:
                                        row_min = d
                                for j in range(clen + 1):
                                    prev_r[j] = cur_r[j]
                                if row_min > max_d:
                                    prev_r[clen] = max_d + 1
                                    break
                            var dist = prev_r[clen]
                            if dist <= max_d:
                                if dist < best_d:
                                    best_d = dist
                                    best_nm = cand
                                    best_cnt = 1
                                elif dist == best_d and cand != best_nm:
                                    best_cnt += 1
                    if best_cnt == 1 and best_nm.byte_length() > 0:
                        unk_msg += String(t"; did you mean '{best_nm}'?")
                var did = self._emit_error(
                    String("E_UNKNOWN_DECL"),
                    unk_msg,
                    a_s,
                    a_e,
                )
                self.body.ir.error_provenance.record_node(
                    NodeId(self.body.alloc_node_id()), did
                )
                _ = self.body.record_expr(
                    a_s, a_e - a_s, ERROR_TYPE_ID, String("<error>")
                )
                return (_ExprVal.error_val(a_s, a_e), idx + 1)

            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNRESOLVED_IMPORT, a_s, a_e, name
                ),
                idx + 1,
            )

        return (
            _ExprVal.indet_val(IndeterminateReason.UNSUPPORTED_OP, a_s, a_e),
            idx + 1,
        )

    def _finish_apply_subscript_on_val(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        cur: _ExprVal,
        sub_tok: _FlatTok,
        skids: List[_FlatTok],
        segs: List[Tuple[Int, Int]],
        pos_type_args: Int,
    ) -> _ExprVal:
        """Apply `[sub]` postfix after subscript segments have been synthesized."""
        var sub_end = sub_tok.abs_end

        if cur.is_type_value:
            # Parameterized value alias (e.g. `is_trivially_deinitable[Self.T]: Bool`).
            if cur.is_parametric and cur.decl_id.is_valid():
                var asig_idx = self._sig_idx(ctx, cur.decl_id)
                if self.sig_cache_ptr[].sig_entries[asig_idx].is_known():
                    ref asig = self.sig_cache_ptr[].sig_entries[asig_idx].value.value()
                    var eff_at = (
                        asig.alias_type
                        if asig.alias_type.byte_length() > 0
                        else _base_alias_declared_type(ctx, cur.decl_id)
                    )
                    if asig.kind == CoreDeclKind.ALIAS and eff_at.byte_length() > 0:
                        var at_clean = _strip_outer_parens(eff_at)
                        var at_base = _strip_type_params(at_clean)
                        if (
                            at_base == "Bool"
                            or _is_concrete_scalar_type_name(at_base)
                            or at_base == "String"
                            or at_base == "StaticString"
                        ):
                            var vty = _intern_type_for_name(self.body, at_clean)
                            return _ExprVal(
                                type_id=vty,
                                type_name=at_clean,
                                is_type_value=False,
                                abs_start=cur.abs_start,
                                abs_end=sub_end,
                            )
            # Parameterized type application e.g. `List[Int]`.
            var full_nm = String(
                t"{cur.type_name}{_node_text(arena, sub_tok.handle)}"
            )
            var ty = _intern_type_for_name(self.body, full_nm, cur.decl_id)
            return _ExprVal(
                type_id=ty,
                type_name=full_nm,
                decl_id=cur.decl_id,
                is_type_value=True,
                abs_start=cur.abs_start,
                abs_end=sub_end,
            )

        # Generic function / method / parametric alias instantiation (e.g. `f[1]()`, `Self._matches[T, i]()`).
        var cur_base = _strip_type_params(cur.type_name)
        var is_generic_hit = (
            cur.is_callable_fn
            or cur.is_parametric
            or len(cur.overload_group) > 0
        )
        var sig_check_opt: Optional[DeclSignature] = None
        var found_ov_ls = False
        if len(self._overlay_fn_sigs) > 0:
            if case .some(ref lsigs_o) = self._overlay_fn_sigs.find(cur_base):
                is_generic_hit = True
                found_ov_ls = True
                if len(lsigs_o) == 1 and len(lsigs_o[0].params) > 0:
                    sig_check_opt = Optional(lsigs_o[0].copy())
        if not found_ov_ls:
            if case .some(ref lsigs_o) = self.tables_ptr[].local_fn_sigs.find(cur_base):
                is_generic_hit = True
                if len(lsigs_o) == 1 and len(lsigs_o[0].params) > 0:
                    sig_check_opt = Optional(lsigs_o[0].copy())
        if is_generic_hit:
            if case .some(ref sig_o) = sig_check_opt:
                var p_pos = 0
                for si in range(len(segs)):
                    var s0 = segs[si][0]
                    var e0 = segs[si][1]
                    if s0 >= e0:
                        continue
                    if (
                        s0 + 1 < e0
                        and _is_ident_token_kind(skids[s0].kind)
                        and skids[s0 + 1].kind == SyntaxKind.EQUAL
                    ):
                        continue
                    if p_pos < len(sig_o.params):
                        var p_ty_nm = _strip_outer_parens(sig_o.params[p_pos].type_name)
                        if (
                            p_ty_nm == "MutOrigin"
                            or p_ty_nm == "Origin[mut=True]"
                        ) and e0 - s0 == 1 and _is_ident_token_kind(skids[s0].kind):
                            var a_nm = _node_text(arena, skids[s0].handle)
                            if a_nm == "ImmStaticOrigin" or a_nm == "ImmOrigin":
                                _ = self._emit_error(
                                    String("E_ORIGIN_MUT_MISMATCH"),
                                    String(
                                        t"invalid call to '{cur_base}': value passed to '{sig_o.params[p_pos].name}' cannot be converted from 'ImmOrigin' to 'MutOrigin'"
                                    ),
                                    skids[s0].abs_start,
                                    skids[s0].abs_end,
                                )
                    p_pos += 1
            var out = cur.copy()
            out.abs_end = sub_end
            out.explicit_type_arg_count = pos_type_args
            return out^

        if cur.is_error or cur.type_id == ERROR_TYPE_ID:
            return _ExprVal.error_val(cur.abs_start, sub_end)
        if cur.is_indeterminate:
            return _ExprVal.indet_val(
                cur.indeterminate_reason, cur.abs_start, sub_end
            )

        # Empty dereference `ptr[]` on `ArcPointer[T]` / `Pointer[T, ...]` / `MutPointer[T, ...]` / `ImmPointer[T, ...]`.
        if len(segs) == 0 and (
            cur_base == "ArcPointer"
            or cur_base == "Pointer"
            or cur_base == "MutPointer"
            or cur_base == "ImmPointer"
            or cur_base == "UnsafePointer"
        ):
            var cbs = cur.type_name.as_bytes()
            var lb = -1
            for i in range(len(cbs)):
                if cbs[i] == UInt8(ord("[")):
                    lb = i
                    break
            if lb >= 0 and lb + 1 < len(cbs) - 1:
                var inner_end = len(cbs) - 1
                var d = 0
                for i in range(lb + 1, len(cbs) - 1):
                    var c = cbs[i]
                    if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
                        d += 1
                    elif c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}")):
                        if d > 0:
                            d -= 1
                    elif c == UInt8(ord(",")) and d == 0:
                        inner_end = i
                        break
                var pointee = _strip_outer_parens(
                    _trim(StringSpan(unsafe_from_utf8=cbs[lb + 1 : inner_end]))
                )
                if pointee.byte_length() > 0:
                    if pointee == "Self" and len(self.type_stack) > 0:
                        if self.type_stack[len(self.type_stack) - 1].type_name.byte_length() > 0:
                            pointee = self.type_stack[len(self.type_stack) - 1].type_name
                    var pty = _intern_type_for_name(self.body, pointee)
                    return _ExprVal(
                        type_id=pty,
                        type_name=pointee,
                        is_mut=cur_base != "ImmPointer",
                        abs_start=cur.abs_start,
                        abs_end=sub_end,
                    )

        # Concrete scalar types without `__getitem__` (excluding `SIMD` / `Int` and parametric aliases).
        if (
            not cur.is_parametric
            and not cur.is_type_value
            and (cur_base == "Bool" or cur_base == "None" or cur_base == "Float64")
        ):
            if cur.decl_id.is_valid():
                var cds_idx = self._sig_idx(ctx, cur.decl_id)
                ref cds = self.sig_cache_ptr[].sig_entries[cds_idx]
                if cds.is_known() and cds.value.value().kind == CoreDeclKind.ALIAS:
                    return _ExprVal.indet_val(
                        IndeterminateReason.SYMBOLIC_PARAM, cur.abs_start, sub_end
                    )
            _ = self._emit_error(
                String("E_NOT_SUBSCRIPTABLE"),
                format_not_subscriptable_error(cur.type_name),
                cur.abs_start,
                sub_end,
            )
            return _ExprVal.error_val(cur.abs_start, sub_end)
        return _ExprVal.indet_val(
            IndeterminateReason.UNSUPPORTED_OP, cur.abs_start, sub_end
        )



    def _emit_binop(
        mut self,
        mut ctx: ResolverContext,
        op_k: SyntaxKind,
        lhs: _ExprVal,
        rhs: _ExprVal,
    ) -> _ExprVal:
        if lhs.is_error or rhs.is_error:
            return _ExprVal.error_val(lhs.abs_start, rhs.abs_end)
        var core_op = CoreOpKind.POP_GENERIC
        var is_cmp = _is_comparison_op(op_k) or op_k == SyntaxKind.KW_AND or op_k == SyntaxKind.KW_OR
        if op_k == SyntaxKind.PLUS:
            core_op = CoreOpKind.POP_ADD
        elif op_k == SyntaxKind.MINUS:
            core_op = CoreOpKind.POP_SUB
        elif op_k == SyntaxKind.STAR:
            core_op = CoreOpKind.POP_MUL
        elif op_k == SyntaxKind.SLASH or op_k == SyntaxKind.SLASH_SLASH:
            core_op = CoreOpKind.POP_DIV
        elif op_k == SyntaxKind.PERCENT:
            core_op = CoreOpKind.POP_REM
        elif is_cmp:
            core_op = CoreOpKind.POP_CMP

        var res_ty = TypeId.INVALID
        var res_nm = String("")
        var res_indet = lhs.is_indeterminate or rhs.is_indeterminate

        if _is_comparison_op(op_k) or op_k == SyntaxKind.KW_AND or op_k == SyntaxKind.KW_OR:
            var is_logical = op_k == SyntaxKind.KW_AND or op_k == SyntaxKind.KW_OR
            var lhs_base_c = _strip_type_params(lhs.type_name)
            var rhs_base_c = _strip_type_params(rhs.type_name)
            var lhs_is_scalar_c = _is_concrete_scalar_type_name(lhs_base_c) or lhs_base_c == "Bool" or lhs_base_c == "Int" or lhs_base_c == "UInt"
            var rhs_is_scalar_c = _is_concrete_scalar_type_name(rhs_base_c) or rhs_base_c == "Bool" or rhs_base_c == "Int" or rhs_base_c == "UInt"
            var lhs_simd = (
                not is_logical
                and not lhs_is_scalar_c
                and self._is_simd_like_type_ctx(ctx, lhs.type_name, lhs.decl_id)
            )
            var rhs_simd = (
                not is_logical
                and not rhs_is_scalar_c
                and self._is_simd_like_type_ctx(ctx, rhs.type_name, rhs.decl_id)
            )
            if lhs_simd or rhs_simd or res_indet:
                if lhs_simd:
                    res_ty = lhs.type_id
                    res_nm = lhs.type_name
                elif rhs_simd:
                    res_ty = rhs.type_id
                    res_nm = rhs.type_name
                res_indet = True
            else:
                res_ty = self.body.ir.types.bool_type()
                res_nm = String("Bool")
                res_indet = False
        elif not res_indet:
            var dunder = _binop_dunder_name(op_k)
            var lhs_base = _strip_type_params(lhs.type_name)
            var is_scalar_pair = (
                (lhs.type_name == rhs.type_name and _is_concrete_scalar_type_name(lhs_base))
                or (lhs.type_name == "IntLiteral" and rhs.type_name == "Int")
                or (lhs.type_name == "Int" and rhs.type_name == "IntLiteral")
                or (lhs.type_name == "FloatLiteral" and (rhs.type_name == "Float64" or rhs.type_name == "Float32"))
                or (rhs.type_name == "FloatLiteral" and (lhs.type_name == "Float64" or lhs.type_name == "Float32"))
            )
            if is_scalar_pair:
                if lhs.type_name == "IntLiteral" and rhs.type_name == "Int":
                    res_ty = rhs.type_id
                    res_nm = rhs.type_name
                elif lhs.type_name == "FloatLiteral" and (rhs.type_name == "Float64" or rhs.type_name == "Float32"):
                    res_ty = rhs.type_id
                    res_nm = rhs.type_name
                else:
                    res_ty = lhs.type_id
                    res_nm = lhs.type_name
            elif dunder.byte_length() > 0:
                var d_decl = lhs.decl_id
                if not d_decl.is_valid() and lhs_base.byte_length() > 0:
                    var lr = self._resolve_symbol_in_scope(ctx, lhs_base)
                    if len(lr[0]) > 0:
                        d_decl = lr[0][0].decl_id
                var found_ret = String("")
                var ambiguous_ret = False
                if d_decl.is_valid():
                    var owner_params = List[String]()
                    var osig_idx = self._sig_idx(ctx, d_decl)
                    if self.sig_cache_ptr[].sig_entries[osig_idx].is_known():
                        ref osig = self.sig_cache_ptr[].sig_entries[osig_idx].value.value()
                        for opi in range(len(osig.params)):
                            owner_params.append(osig.params[opi].name)
                    var mr_idx = self._lookup_member_cached_idx(ctx, d_decl, String(dunder))
                    if (
                        self.tables_ptr[].member_entries[mr_idx].is_known()
                        and len(self.tables_ptr[].member_entries[mr_idx].value.value()) > 0
                    ):
                        var hits = self.tables_ptr[].member_entries[mr_idx].value.value().copy()
                        for hi in range(len(hits)):
                            var s_idx = self._sig_idx(ctx, hits[hi].decl_id)
                            if not self.sig_cache_ptr[].sig_entries[s_idx].is_known():
                                ambiguous_ret = True
                                break
                            ref sr = self.sig_cache_ptr[].sig_entries[s_idx].value.value()
                            var rt = _strip_outer_parens(sr.return_type)
                            if (
                                rt.byte_length() == 0
                                or "Self" in rt
                                or "pop.const" in rt
                                or (
                                    lhs_base == _strip_type_params(rt)
                                    and rt != lhs.type_name
                                )
                                or (
                                    lhs_base == _strip_type_params(rt)
                                    and len(owner_params) > 0
                                )
                            ):
                                ambiguous_ret = True
                                break
                            for pi in range(len(sr.params)):
                                if _type_mentions_param_name(rt, sr.params[pi].name):
                                    ambiguous_ret = True
                                    break
                            for pi in range(len(owner_params)):
                                if _type_mentions_param_name(rt, owner_params[pi]):
                                    ambiguous_ret = True
                                    break
                            if ambiguous_ret:
                                break
                            if found_ret.byte_length() == 0:
                                found_ret = rt
                            elif found_ret != rt:
                                ambiguous_ret = True
                                break
                if found_ret.byte_length() > 0 and not ambiguous_ret:
                    res_nm = found_ret
                    res_ty = _intern_type_for_name(self.body, res_nm)
                    res_indet = False
                elif lhs.type_name == rhs.type_name and lhs.type_name.byte_length() > 0 and not ambiguous_ret and not d_decl.is_valid():
                    res_ty = lhs.type_id
                    res_nm = lhs.type_name
                else:
                    res_indet = True
            elif lhs.type_name == rhs.type_name and lhs.type_name.byte_length() > 0:
                res_ty = lhs.type_id
                res_nm = lhs.type_name
            else:
                res_indet = True

        var ops = List[ValueId]()
        if lhs.value_id.is_valid():
            ops.append(lhs.value_id)
        if rhs.value_id.is_valid():
            ops.append(rhs.value_id)
        var op = CoreOp.make(
            core_op,
            type_id=res_ty,
            span_start=lhs.abs_start,
            span_end=rhs.abs_end,
        )
        var rtys = List[TypeId]()
        if res_ty.is_valid():
            rtys.append(res_ty)
        var oid = self._emit_body_op(self.cur_block, op, ops, rtys)
        var rv = self.body.ir.get_op_result(oid, 0)
        _ = self.body.record_expr(
            lhs.abs_start, rhs.abs_end - lhs.abs_start, res_ty, res_nm
        )
        return _ExprVal(
            type_id=res_ty,
            type_name=res_nm,
            value_id=rv,
            is_indeterminate=res_indet,
            indeterminate_reason=(
                IndeterminateReason.UNSUPPORTED_OP
                if res_indet
                else IndeterminateReason.NONE
            ),
            abs_start=lhs.abs_start,
            abs_end=rhs.abs_end,
        )

    def _binop_prec(self, k: SyntaxKind) -> Int:
        if k == SyntaxKind.KW_OR:
            return 1
        if k == SyntaxKind.KW_AND:
            return 2
        if _is_comparison_op(k):
            return 3
        if k == SyntaxKind.PIPE:
            return 4
        if k == SyntaxKind.CARET:
            return 5
        if k == SyntaxKind.AMP:
            return 6
        if k == SyntaxKind.LSHIFT or k == SyntaxKind.RSHIFT:
            return 7
        if k == SyntaxKind.PLUS or k == SyntaxKind.MINUS:
            return 8
        if (
            k == SyntaxKind.STAR
            or k == SyntaxKind.SLASH
            or k == SyntaxKind.SLASH_SLASH
            or k == SyntaxKind.PERCENT
            or k == SyntaxKind.AT
        ):
            return 9
        if k == SyntaxKind.STAR_STAR:
            return 10
        return -1

    def _has_top_level_binop(
        self, toks: List[_FlatTok], start: Int, end: Int, min_prec: Int
    ) -> Bool:
        var depth = 0
        for i in range(start, end):
            var k = toks[i].kind
            if k.is_open_delim():
                depth += 1
            elif k.is_close_delim() and depth > 0:
                depth -= 1
            elif depth == 0 and i > start:
                if self._binop_prec(k) >= min_prec:
                    return True
                if (
                    k == SyntaxKind.KW_NOT
                    and i + 1 < end
                    and toks[i + 1].kind == SyntaxKind.KW_IN
                    and self._binop_prec(SyntaxKind.KW_IN) >= min_prec
                ):
                    return True
        return False

    def _synth_expr_slice(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        root_toks: List[_FlatTok],
        start: Int,
        end: Int,
        dest: ExprDest,
    ) -> _ExprVal:
        """Bidirectionally synthesize/check `root_toks[start:end]` iteratively with O(1) C-stack.

        # upstream: Mojo/lib/MojoParser/SharedState.cpp:checkExprTooDeep
        # upstream: Mojo/lib/MojoParser/ParserExprs.cpp:parseExpression
        """
        var base_fp = len(self._expr_frames)
        var base_tp = self._expr_tok_used
        var base_sp = self._expr_segs_used
        var base_cop = self._expr_call_ops_used
        var base_iop = self._expr_ir_ops_used
        var base_iap = self._expr_ir_arg_idxs_used
        var base_itp = self._expr_ir_arg_xfers_used
        var base_typ = self._expr_type_ids_used
        var base_unp = self._expr_unary_used
        var base_dp = self.expr_depth
        if base_fp == 0:
            self._expr_too_deep_diagnosed = False

        self._expr_frames.append(
            _ExprFrame(
                kind=_EF_EXPR,
                tok_id=-1,
                start=start,
                end=end,
                dest=dest,
            )
        )
        var res_val = _ExprVal()
        var res_pos = start
        var dummy_tok = _FlatTok(
            GreenHandle.INVALID, SyntaxKind.TOK_EOF, UInt32(0), UInt32(0)
        )

        while len(self._expr_frames) > base_fp:
            var frame = self._expr_frames.pop()
            var fk = frame.kind

            if fk == _EF_EXPR:
                var s = frame.start
                var e = frame.end
                var tid = frame.tok_id
                if s >= e:
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.UPSTREAM_ERROR, UInt32(0), UInt32(0)
                    )
                    res_pos = e
                    continue
                var st = self._frame_tok(root_toks, tid, s)
                var et = self._frame_tok(root_toks, tid, e - 1)
                if not self._consume_fuel(st.abs_start, et.abs_end):
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.FUEL_EXHAUSTED,
                        st.abs_start,
                        et.abs_end,
                    )
                    res_pos = e
                    continue
                if self.expr_depth >= self.options.max_expr_nesting_depth:
                    self._emit_expr_too_deep(st.abs_start, st.abs_end)
                    res_val = _ExprVal.error_val(st.abs_start, et.abs_end)
                    res_pos = e
                    continue
                self.expr_depth += 1

                # Inline conditional expression: `a if cond else b`.
                var if_i = (
                    _find_top_level_tok(root_toks, s, e, SyntaxKind.KW_IF)
                    if tid < 0
                    else _find_top_level_tok(
                        self._expr_tok_pool[tid], s, e, SyntaxKind.KW_IF
                    )
                )
                if if_i > s:
                    var else_i = (
                        _find_top_level_tok(
                            root_toks, if_i + 1, e, SyntaxKind.KW_ELSE
                        )
                        if tid < 0
                        else _find_top_level_tok(
                            self._expr_tok_pool[tid],
                            if_i + 1,
                            e,
                            SyntaxKind.KW_ELSE,
                        )
                    )
                    if else_i > if_i:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_IF_THEN,
                                tok_id=tid,
                                start=s,
                                end=e,
                                dest=frame.dest,
                                depth_delta=UInt8(1),
                                i0=if_i,
                                i1=else_i,
                                u0=st.abs_start,
                                u1=et.abs_end,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=tid,
                                start=s,
                                end=if_i,
                                dest=frame.dest,
                            )
                        )
                        continue

                # Walrus operator `name := expr`.
                var wal_i = (
                    _find_top_level_tok(root_toks, s, e, SyntaxKind.COLON_EQ)
                    if tid < 0
                    else _find_top_level_tok(
                        self._expr_tok_pool[tid], s, e, SyntaxKind.COLON_EQ
                    )
                )
                if wal_i > s:
                    var wal_is_ident = _is_ident_token_kind(st.kind)
                    var wal_nm = (
                        _strip_backticks(_node_text(arena, st.handle))
                        if wal_is_ident
                        else String("")
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_WALRUS_DONE,
                            depth_delta=UInt8(1),
                            flags=UInt8(1) if wal_is_ident else UInt8(0),
                            u0=st.abs_start,
                            u1=st.abs_end,
                            u2=et.abs_end,
                            s0=wal_nm,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=wal_i + 1,
                            end=e,
                            dest=frame.dest,
                        )
                    )
                    continue

                if (
                    frame.dest.kind != ExprDestKind.NULL
                    and frame.dest.has_expected_name()
                ):
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR_CONV,
                            dest=frame.dest,
                            depth_delta=UInt8(1),
                            u0=st.abs_start,
                            u1=et.abs_end,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_BINOP_START,
                            tok_id=tid,
                            start=s,
                            end=e,
                            dest=frame.dest,
                            depth_delta=UInt8(0),
                            i0=1,
                        )
                    )
                else:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_BINOP_START,
                            tok_id=tid,
                            start=s,
                            end=e,
                            dest=frame.dest,
                            depth_delta=UInt8(1),
                            i0=1,
                        )
                    )
                continue

            if fk == _EF_EXPR_CONV:
                res_val = self._emit_and_check_conversion(
                    ctx, res_val, frame.dest, frame.u0, frame.u1
                )
                self.expr_depth -= Int(frame.depth_delta)
                continue

            if fk == _EF_IF_THEN:
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_IF_COND,
                        tok_id=frame.tok_id,
                        end=frame.end,
                        dest=frame.dest,
                        depth_delta=frame.depth_delta,
                        i1=frame.i1,
                        u0=frame.u0,
                        u1=frame.u1,
                        val0=res_val,
                    )
                )
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_EXPR,
                        tok_id=frame.tok_id,
                        start=frame.i0 + 1,
                        end=frame.i1,
                        dest=ExprDest.null(ExprContext.BOOL_CONDITION),
                    )
                )
                continue

            if fk == _EF_IF_COND:
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_IF_ELSE,
                        depth_delta=frame.depth_delta,
                        u0=frame.u0,
                        u1=frame.u1,
                        val0=frame.val0,
                    )
                )
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_EXPR,
                        tok_id=frame.tok_id,
                        start=frame.i1 + 1,
                        end=frame.end,
                        dest=frame.dest,
                    )
                )
                continue

            if fk == _EF_IF_ELSE:
                self.expr_depth -= Int(frame.depth_delta)
                if frame.val0.type_name == res_val.type_name:
                    res_val = frame.val0.copy()
                else:
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.SYMBOLIC_PARAM, frame.u0, frame.u1
                    )
                continue

            if fk == _EF_WALRUS_DONE:
                if frame.flags != UInt8(0):
                    self._bind_local(
                        ctx,
                        frame.s0,
                        res_val.type_id,
                        res_val.type_name,
                        res_val.decl_id,
                        is_mut=True,
                        abs_offset=frame.u0,
                        length=frame.u1 - frame.u0,
                        is_indeterminate=res_val.is_indeterminate,
                    )
                    if frame.s0.byte_length() > 0 and frame.s0 != "_":
                        var wops = List[ValueId]()
                        if res_val.value_id.is_valid():
                            wops.append(res_val.value_id)
                        var wsym = self.body.ir.intern_str(frame.s0)
                        _ = self._emit_body_op(
                            self.cur_block,
                            CoreOp.make(
                                CoreOpKind.LIT_STORE,
                                type_id=res_val.type_id,
                                name_sym=wsym,
                                span_start=frame.u0,
                                span_end=frame.u2,
                            ),
                            wops,
                        )
                self.expr_depth -= Int(frame.depth_delta)
                continue

            if fk == _EF_BINOP_START:
                var tid = frame.tok_id
                var idx = frame.start
                var e = frame.end
                var min_prec = frame.i0
                var has_binop = (
                    _has_top_level_binop_static(root_toks, idx, e, min_prec)
                    if tid < 0
                    else _has_top_level_binop_static(
                        self._expr_tok_pool[tid], idx, e, min_prec
                    )
                )
                var cur_dest = (
                    ExprDest.null(ExprContext.OPERATOR_OPERAND_VALUE)
                    if has_binop
                    else frame.dest.copy()
                )
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_BINOP_LOOP,
                        tok_id=tid,
                        end=e,
                        dest=frame.dest,
                        depth_delta=frame.depth_delta,
                        flags=UInt8(0),
                        i0=min_prec,
                    )
                )
                # Scan unary prefix chain iteratively (O(1) C-stack even for 10,000 `-` tokens).
                var saved_unp = self._expr_unary_used
                var uid = -1
                while idx < e:
                    var ut = self._frame_tok(root_toks, tid, idx)
                    var uk = ut.kind
                    if uk == SyntaxKind.KW_NOT:
                        if uid < 0:
                            uid = self._alloc_unary_slot()
                        self._expr_unary_pool[uid].append((True, ut.abs_start))
                        cur_dest = ExprDest.null(ExprContext.BOOL_CONDITION)
                        idx += 1
                    elif (
                        uk == SyntaxKind.PLUS
                        or uk == SyntaxKind.MINUS
                        or uk == SyntaxKind.TILDE
                        or uk == SyntaxKind.KW_AWAIT
                        or uk == SyntaxKind.KW_REF
                        or uk == SyntaxKind.KW_MUT
                        or uk == SyntaxKind.KW_READ
                        or uk == SyntaxKind.KW_VAR
                    ):
                        if uid < 0:
                            uid = self._alloc_unary_slot()
                        self._expr_unary_pool[uid].append((False, ut.abs_start))
                        idx += 1
                    else:
                        break
                if uid >= 0:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_UNARY_APPLY,
                            pool_id=uid,
                            aux_id=saved_unp,
                        )
                    )
                if idx >= e:
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.UPSTREAM_ERROR, UInt32(0), UInt32(0)
                    )
                    res_pos = e
                    continue

                var tok = self._frame_tok(root_toks, tid, idx)
                var k = tok.kind
                var a_s = tok.abs_start
                var a_e = tok.abs_end

                # Structured `CALL_EXPR` atom emitted by `mo_v4.syntax.parser`.
                if k == SyntaxKind.CALL_EXPR:
                    var saved_tp = self._expr_tok_used
                    var ck_tid = self._alloc_tok_slot()
                    _collect_non_trivia_into(
                        arena, tok.handle, a_s, self._expr_tok_pool[ck_tid]
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_POSTFIX_LOOP,
                            tok_id=tid,
                            end=e,
                            pos=idx + 1,
                            dest=cur_dest,
                        )
                    )
                    var ck_len = len(self._expr_tok_pool[ck_tid])
                    if ck_len == 0:
                        self._expr_tok_used = saved_tp
                        res_val = _ExprVal.indet_val(
                            IndeterminateReason.UPSTREAM_ERROR, a_s, a_e
                        )
                        continue
                    var arg_idx = ck_len - 1
                    var last_ck = self._expr_tok_pool[ck_tid][arg_idx].copy()
                    if last_ck.kind == SyntaxKind.ARG_LIST and arg_idx >= 1:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_ATOM_CALL_AFTER_CALLEE,
                                dest=cur_dest,
                                u0=last_ck.abs_start,
                                u1=a_e,
                                h0=last_ck.handle,
                                s_tp=saved_tp,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=ck_tid,
                                start=0,
                                end=arg_idx,
                                dest=ExprDest.null(ExprContext.CALL_CALLEE_VALUE),
                            )
                        )
                    else:
                        self._expr_frames.append(
                            _ExprFrame(kind=_EF_RELEASE_TOK, s_tp=saved_tp)
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=ck_tid,
                                start=0,
                                end=ck_len,
                                dest=cur_dest,
                            )
                        )
                    continue

                # Structured `ATTR_EXPR` atom (partial `foo.` or completion cursor).
                if k == SyntaxKind.ATTR_EXPR:
                    var handled_comp = False
                    if case .some(cursor) = self.options.completion_cursor_offset:
                        if a_s <= cursor and cursor <= a_e:
                            var lr = self._synth_leaf_atom(
                                ctx,
                                arena,
                                tok,
                                False,
                                dummy_tok,
                                idx,
                                cur_dest,
                            )
                            res_val = lr[0].copy()
                            res_pos = lr[1]
                            if res_pos < e:
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POSTFIX_LOOP,
                                        tok_id=tid,
                                        end=e,
                                        pos=res_pos,
                                        dest=cur_dest,
                                    )
                                )
                            handled_comp = True
                    if handled_comp:
                        continue
                    var saved_tp = self._expr_tok_used
                    var ak_tid = self._alloc_tok_slot()
                    _collect_non_trivia_into(
                        arena, tok.handle, a_s, self._expr_tok_pool[ak_tid]
                    )
                    var ak_len = len(self._expr_tok_pool[ak_tid])
                    var dot_i = -1
                    if ak_len >= 2:
                        for i in range(ak_len):
                            if self._expr_tok_pool[ak_tid][i].kind == SyntaxKind.DOT:
                                dot_i = i
                                break
                    if ak_len >= 2 and dot_i > 0:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=idx + 1,
                                dest=cur_dest,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_ATOM_ATTR_AFTER_BASE,
                                tok_id=ak_tid,
                                i0=dot_i,
                                u0=a_s,
                                u1=a_e,
                                s_tp=saved_tp,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=ak_tid,
                                start=0,
                                end=dot_i,
                                dest=ExprDest.null(
                                    ExprContext.ATTRIBUTE_REF_BASE
                                ),
                            )
                        )
                    else:
                        self._expr_tok_used = saved_tp
                        res_val = _ExprVal.indet_val(
                            IndeterminateReason.UPSTREAM_ERROR, a_s, a_e
                        )
                        res_pos = idx + 1
                        if res_pos < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=res_pos,
                                    dest=cur_dest,
                                )
                            )
                    continue

                # Function-type expression (`def[...](...) -> RetType`).
                if k == SyntaxKind.KW_DEF or k == SyntaxKind.KW_FN:
                    var fr: Tuple[_ExprVal, Int]
                    if tid < 0:
                        fr = self._synth_fn_type_atom(
                            ctx, arena, root_toks, idx, e
                        )
                    else:
                        var fn_slice = self._copy_frame_slice(
                            root_toks, tid, idx, e
                        )
                        fr = self._synth_fn_type_atom(
                            ctx, arena, fn_slice, 0, len(fn_slice)
                        )
                        fr = (fr[0].copy(), idx + fr[1])
                    res_val = fr[0].copy()
                    res_pos = fr[1]
                    if res_pos < e:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=res_pos,
                                dest=cur_dest,
                            )
                        )
                    continue

                # Lambda expression (`lambda x, y: expr`).
                if k == SyntaxKind.KW_LAMBDA:
                    var colon_i = (
                        _find_top_level_tok(
                            root_toks, idx + 1, e, SyntaxKind.COLON
                        )
                        if tid < 0
                        else _find_top_level_tok(
                            self._expr_tok_pool[tid],
                            idx + 1,
                            e,
                            SyntaxKind.COLON,
                        )
                    )
                    var lam_end_abs = self._frame_tok(root_toks, tid, e - 1).abs_end
                    self._push_scope()
                    if colon_i >= 0:
                        if tid < 0:
                            self._bind_lambda_params(
                                ctx, arena, root_toks, idx, colon_i
                            )
                        else:
                            var hdr_slice = self._copy_frame_slice(
                                root_toks, tid, idx, colon_i
                            )
                            self._bind_lambda_params(
                                ctx, arena, hdr_slice, 0, len(hdr_slice)
                            )
                        if colon_i + 1 < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=e,
                                    dest=cur_dest,
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POP_SCOPE_RET_INDET,
                                    flags=UInt8(1),
                                    u0=a_s,
                                    u1=lam_end_abs,
                                    s0=String("lambda"),
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_EXPR,
                                    tok_id=tid,
                                    start=colon_i + 1,
                                    end=e,
                                    dest=ExprDest.null(ExprContext.CLOSURE),
                                )
                            )
                            continue
                    self._pop_scope()
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP,
                        a_s,
                        lam_end_abs,
                        String("lambda"),
                    )
                    res_pos = e
                    continue

                # Parenthesized expression or tuple literal (unwrap nested single-expr parens iteratively).
                if k == SyntaxKind.L_PAREN:
                    var cur_idx = idx
                    var cur_end = e
                    var close_i = (
                        _find_matching_delim(root_toks, cur_idx, cur_end)
                        if tid < 0
                        else _find_matching_delim(
                            self._expr_tok_pool[tid], cur_idx, cur_end
                        )
                    )
                    var outer_close = close_i
                    var paren_hops = 0
                    var hit_paren_limit = False
                    var tmp_segs_id = self._alloc_segs_slot()
                    var saved_tmp_sp = tmp_segs_id
                    while (
                        close_i > cur_idx
                        and self._frame_tok(root_toks, tid, cur_idx).kind
                        == SyntaxKind.L_PAREN
                    ):
                        if tid < 0:
                            _split_top_level_commas_into(
                                root_toks,
                                cur_idx + 1,
                                close_i,
                                self._expr_segs_pool[tmp_segs_id],
                            )
                        else:
                            _split_top_level_commas_into(
                                self._expr_tok_pool[tid],
                                cur_idx + 1,
                                close_i,
                                self._expr_segs_pool[tmp_segs_id],
                            )
                        if len(self._expr_segs_pool[tmp_segs_id]) != 1:
                            break
                        var is_ = self._expr_segs_pool[tmp_segs_id][0][0]
                        var ie_ = self._expr_segs_pool[tmp_segs_id][0][1]
                        if (
                            ie_ > is_
                            and self._frame_tok(root_toks, tid, is_).kind
                            == SyntaxKind.L_PAREN
                        ):
                            var iclose = (
                                _find_matching_delim(root_toks, is_, ie_)
                                if tid < 0
                                else _find_matching_delim(
                                    self._expr_tok_pool[tid], is_, ie_
                                )
                            )
                            if iclose == ie_ - 1:
                                paren_hops += 1
                                if (
                                    self.expr_depth + paren_hops
                                    > self.options.max_expr_nesting_depth
                                ):
                                    var itok = self._frame_tok(
                                        root_toks, tid, is_
                                    )
                                    var ctok = self._frame_tok(
                                        root_toks, tid, close_i
                                    )
                                    self._expr_segs_used = saved_tmp_sp
                                    self._emit_expr_too_deep(
                                        itok.abs_start, itok.abs_end
                                    )
                                    res_val = _ExprVal.error_val(
                                        a_s, ctok.abs_end
                                    )
                                    res_pos = close_i + 1
                                    hit_paren_limit = True
                                    break
                                cur_idx = is_
                                cur_end = ie_
                                close_i = iclose
                                continue
                        break
                    if hit_paren_limit:
                        if res_pos < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=res_pos,
                                    dest=cur_dest,
                                )
                            )
                        continue
                    self._expr_segs_used = saved_tmp_sp
                    # Handle parser CST shape `[L_PAREN, expr, CALL_EXPR(R_PAREN, ARG_LIST)]` for `(expr)(args)`.
                    if (
                        outer_close < 0
                        and e - 1 > idx
                        and self._frame_tok(root_toks, tid, e - 1).kind
                        == SyntaxKind.CALL_EXPR
                    ):
                        var last_t = self._frame_tok(root_toks, tid, e - 1)
                        var saved_tp = self._expr_tok_used
                        var ck_tid = self._alloc_tok_slot()
                        _collect_non_trivia_into(
                            arena,
                            last_t.handle,
                            last_t.abs_start,
                            self._expr_tok_pool[ck_tid],
                        )
                        var ck_len = len(self._expr_tok_pool[ck_tid])
                        if (
                            ck_len >= 2
                            and self._expr_tok_pool[ck_tid][0].kind
                            == SyntaxKind.R_PAREN
                            and self._expr_tok_pool[ck_tid][ck_len - 1].kind
                            == SyntaxKind.ARG_LIST
                        ):
                            var arg_tok = self._expr_tok_pool[ck_tid][
                                ck_len - 1
                            ].copy()
                            self._expr_tok_used = saved_tp
                            var seg_slot = self._alloc_segs_slot()
                            if tid < 0:
                                _split_top_level_commas_into(
                                    root_toks,
                                    idx + 1,
                                    e - 1,
                                    self._expr_segs_pool[seg_slot],
                                )
                            else:
                                _split_top_level_commas_into(
                                    self._expr_tok_pool[tid],
                                    idx + 1,
                                    e - 1,
                                    self._expr_segs_pool[seg_slot],
                                )
                            var inner_cnt = len(self._expr_segs_pool[seg_slot])
                            var in_s = (
                                self._expr_segs_pool[seg_slot][0][0]
                                if inner_cnt == 1
                                else 0
                            )
                            var in_e = (
                                self._expr_segs_pool[seg_slot][0][1]
                                if inner_cnt == 1
                                else 0
                            )
                            self._expr_segs_used = seg_slot
                            if inner_cnt == 1:
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POSTFIX_LOOP,
                                        tok_id=tid,
                                        end=e,
                                        pos=e,
                                        dest=cur_dest,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_PAREN_CALL_AFTER_BASE,
                                        dest=cur_dest,
                                        u0=arg_tok.abs_start,
                                        u1=last_t.abs_end,
                                        h0=arg_tok.handle,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_EXPR,
                                        tok_id=tid,
                                        start=in_s,
                                        end=in_e,
                                        dest=cur_dest,
                                    )
                                )
                            else:
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POSTFIX_LOOP,
                                        tok_id=tid,
                                        end=e,
                                        pos=e,
                                        dest=cur_dest,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_CALL_START,
                                        dest=cur_dest,
                                        u0=arg_tok.abs_start,
                                        u1=last_t.abs_end,
                                        h0=arg_tok.handle,
                                        val0=_ExprVal.indet_val(
                                            IndeterminateReason.UNSUPPORTED_OP,
                                            a_s,
                                            last_t.abs_end,
                                        ),
                                    )
                                )
                            continue
                        self._expr_tok_used = saved_tp
                    var r_end = close_i if close_i >= 0 else cur_end
                    var r_abs_end = (
                        self._frame_tok(root_toks, tid, r_end).abs_end
                        if close_i >= 0
                        else self._frame_tok(root_toks, tid, cur_end - 1).abs_end
                    )
                    var segs_id = self._alloc_segs_slot()
                    if tid < 0:
                        _split_top_level_commas_into(
                            root_toks,
                            cur_idx + 1,
                            r_end,
                            self._expr_segs_pool[segs_id],
                        )
                    else:
                        _split_top_level_commas_into(
                            self._expr_tok_pool[tid],
                            cur_idx + 1,
                            r_end,
                            self._expr_segs_pool[segs_id],
                        )
                    var n_segs = len(self._expr_segs_pool[segs_id])
                    if n_segs == 1:
                        var s0 = self._expr_segs_pool[segs_id][0][0]
                        var e0 = self._expr_segs_pool[segs_id][0][1]
                        self._expr_segs_used = segs_id
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=outer_close + 1 if outer_close >= 0 else e,
                                dest=cur_dest,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=tid,
                                start=s0,
                                end=e0,
                                dest=cur_dest,
                            )
                        )
                        continue
                    var tup_next_pos = r_end + 1 if close_i >= 0 else e
                    if n_segs == 0:
                        self._expr_segs_used = segs_id
                        var empty_tys = List[TypeId]()
                        var tup_ty = self.body.ir.types.tuple_type(empty_tys)
                        var tup_nm = self.body.ir.types.format_type(
                            tup_ty, self.body.ir.strings
                        )
                        _ = self.body.record_expr(
                            a_s, r_abs_end - a_s, tup_ty, tup_nm
                        )
                        res_val = _ExprVal(
                            type_id=tup_ty,
                            type_name=tup_nm,
                            abs_start=a_s,
                            abs_end=r_abs_end,
                        )
                        res_pos = tup_next_pos
                        if res_pos < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=res_pos,
                                    dest=cur_dest,
                                )
                            )
                        continue
                    var typ_id = self._alloc_type_ids_slot()
                    var f_s0 = self._expr_segs_pool[segs_id][0][0]
                    var f_e0 = self._expr_segs_pool[segs_id][0][1]
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_POSTFIX_LOOP,
                            tok_id=tid,
                            end=e,
                            pos=tup_next_pos,
                            dest=cur_dest,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_TUPLE_SEG_NEXT,
                            tok_id=tid,
                            i0=1,
                            pool_id=segs_id,
                            aux_id=typ_id,
                            s_sp=segs_id,
                            s_typ=typ_id,
                            u0=a_s,
                            u1=r_abs_end,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=f_s0,
                            end=f_e0,
                            dest=ExprDest.null(ExprContext.TUPLE_ELEMENT),
                        )
                    )
                    continue

                # List literal / comprehension `[...]` (`SUBSCRIPT_LIST` in CST).
                if k == SyntaxKind.SUBSCRIPT_LIST or k == SyntaxKind.L_BRACKET:
                    if k == SyntaxKind.SUBSCRIPT_LIST:
                        var saved_tp = self._expr_tok_used
                        var sk_tid = self._alloc_tok_slot()
                        _collect_non_trivia_into(
                            arena, tok.handle, a_s, self._expr_tok_pool[sk_tid]
                        )
                        var sk_len = len(self._expr_tok_pool[sk_tid])
                        if sk_len > 0:
                            var lo = (
                                1
                                if self._expr_tok_pool[sk_tid][0].kind
                                == SyntaxKind.L_BRACKET
                                else 0
                            )
                            var hi = (
                                sk_len - 1
                                if self._expr_tok_pool[sk_tid][sk_len - 1].kind
                                == SyntaxKind.R_BRACKET
                                else sk_len
                            )
                            var for_i = _find_top_level_tok(
                                self._expr_tok_pool[sk_tid],
                                lo,
                                hi,
                                SyntaxKind.KW_FOR,
                            )
                            if for_i > lo:
                                self._push_scope()
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POSTFIX_LOOP,
                                        tok_id=tid,
                                        end=e,
                                        pos=idx + 1,
                                        dest=cur_dest,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POP_SCOPE_RET_INDET,
                                        flags=UInt8(3),
                                        s_tp=saved_tp,
                                        u0=a_s,
                                        u1=a_e,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_COMP_STEP,
                                        tok_id=sk_tid,
                                        pos=lo,
                                        i0=0,
                                        i1=for_i,
                                        i2=hi,
                                        aux_id=for_i,
                                    )
                                )
                                continue
                            var segs_id = self._alloc_segs_slot()
                            _split_top_level_commas_into(
                                self._expr_tok_pool[sk_tid],
                                lo,
                                hi,
                                self._expr_segs_pool[segs_id],
                            )
                            if len(self._expr_segs_pool[segs_id]) > 0:
                                var ls0 = self._expr_segs_pool[segs_id][0][0]
                                var le0 = self._expr_segs_pool[segs_id][0][1]
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POSTFIX_LOOP,
                                        tok_id=tid,
                                        end=e,
                                        pos=idx + 1,
                                        dest=cur_dest,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_LIST_SEG_NEXT,
                                        tok_id=sk_tid,
                                        pool_id=segs_id,
                                        i0=1,
                                        s_tp=saved_tp,
                                        s_sp=segs_id,
                                        u0=a_s,
                                        u1=a_e,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_EXPR,
                                        tok_id=sk_tid,
                                        start=ls0,
                                        end=le0,
                                        dest=ExprDest.null(
                                            ExprContext.COLLECTION_LITERAL
                                        ),
                                    )
                                )
                                continue
                            self._expr_segs_used = segs_id
                        self._expr_tok_used = saved_tp
                        res_val = _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, a_s, a_e
                        )
                        res_pos = idx + 1
                        if res_pos < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=res_pos,
                                    dest=cur_dest,
                                )
                            )
                        continue
                    var b_close = (
                        _find_matching_delim(root_toks, idx, e)
                        if tid < 0
                        else _find_matching_delim(
                            self._expr_tok_pool[tid], idx, e
                        )
                    )
                    var b_end = b_close if b_close >= 0 else e
                    var b_abs_end = (
                        self._frame_tok(root_toks, tid, b_end).abs_end
                        if b_close >= 0
                        else self._frame_tok(root_toks, tid, e - 1).abs_end
                    )
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP, a_s, b_abs_end
                    )
                    res_pos = b_end + 1 if b_close >= 0 else e
                    if res_pos < e:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=res_pos,
                                dest=cur_dest,
                            )
                        )
                    continue

                # Dict / set / struct literal `{...}` (incl. `{field = val, ...}` and comprehensions).
                if k == SyntaxKind.L_BRACE:
                    var close_i = (
                        _find_matching_delim(root_toks, idx, e)
                        if tid < 0
                        else _find_matching_delim(
                            self._expr_tok_pool[tid], idx, e
                        )
                    )
                    var r_end = close_i if close_i >= 0 else e
                    var r_abs_end = (
                        self._frame_tok(root_toks, tid, r_end).abs_end
                        if close_i >= 0
                        else self._frame_tok(root_toks, tid, e - 1).abs_end
                    )
                    var br_next_pos = r_end + 1 if close_i >= 0 else e
                    var for_i = (
                        _find_top_level_tok(
                            root_toks, idx + 1, r_end, SyntaxKind.KW_FOR
                        )
                        if tid < 0
                        else _find_top_level_tok(
                            self._expr_tok_pool[tid],
                            idx + 1,
                            r_end,
                            SyntaxKind.KW_FOR,
                        )
                    )
                    if for_i > idx + 1:
                        var in_i = (
                            _find_top_level_tok(
                                root_toks, for_i + 1, r_end, SyntaxKind.KW_IN
                            )
                            if tid < 0
                            else _find_top_level_tok(
                                self._expr_tok_pool[tid],
                                for_i + 1,
                                r_end,
                                SyntaxKind.KW_IN,
                            )
                        )
                        if in_i > for_i + 1:
                            var if_i = (
                                _find_top_level_tok(
                                    root_toks, in_i + 1, r_end, SyntaxKind.KW_IF
                                )
                                if tid < 0
                                else _find_top_level_tok(
                                    self._expr_tok_pool[tid],
                                    in_i + 1,
                                    r_end,
                                    SyntaxKind.KW_IF,
                                )
                            )
                            var iter_e = if_i if if_i > in_i else r_end
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=br_next_pos,
                                    dest=cur_dest,
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_BRACE_COMP_AFTER_ITER,
                                    tok_id=tid,
                                    start=idx,
                                    end=r_end,
                                    i0=for_i,
                                    i1=in_i,
                                    i2=if_i,
                                    u0=a_s,
                                    u1=r_abs_end,
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_EXPR,
                                    tok_id=tid,
                                    start=in_i + 1,
                                    end=iter_e,
                                    dest=ExprDest.null(ExprContext.FOR_ITERATOR),
                                )
                            )
                            continue
                        res_val = _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, a_s, r_abs_end
                        )
                        res_pos = br_next_pos
                        if res_pos < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=res_pos,
                                    dest=cur_dest,
                                )
                            )
                        continue
                    var segs_id = self._alloc_segs_slot()
                    if tid < 0:
                        _split_top_level_commas_into(
                            root_toks,
                            idx + 1,
                            r_end,
                            self._expr_segs_pool[segs_id],
                        )
                    else:
                        _split_top_level_commas_into(
                            self._expr_tok_pool[tid],
                            idx + 1,
                            r_end,
                            self._expr_segs_pool[segs_id],
                        )
                    if len(self._expr_segs_pool[segs_id]) == 0:
                        self._expr_segs_used = segs_id
                        res_val = _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, a_s, r_abs_end
                        )
                        res_pos = br_next_pos
                        if res_pos < e:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_POSTFIX_LOOP,
                                    tok_id=tid,
                                    end=e,
                                    pos=res_pos,
                                    dest=cur_dest,
                                )
                            )
                        continue
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_POSTFIX_LOOP,
                            tok_id=tid,
                            end=e,
                            pos=br_next_pos,
                            dest=cur_dest,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_BRACE_SEG_NEXT,
                            tok_id=tid,
                            pool_id=segs_id,
                            i0=0,
                            i1=0,
                            s_sp=segs_id,
                            u0=a_s,
                            u1=r_abs_end,
                        )
                    )
                    continue

                # Non-recursive leaf atom (literals, `.Variant`, identifiers, keywords).
                var has_next = idx + 1 < e
                var next_tok = (
                    self._frame_tok(root_toks, tid, idx + 1)
                    if has_next
                    else dummy_tok.copy()
                )
                var pair = self._synth_leaf_atom(
                    ctx, arena, tok, has_next, next_tok, idx, cur_dest
                )
                res_val = pair[0].copy()
                res_pos = pair[1]
                if res_pos < e:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_POSTFIX_LOOP,
                            tok_id=tid,
                            end=e,
                            pos=res_pos,
                            dest=cur_dest,
                        )
                    )
                continue

            if fk == _EF_UNARY_APPLY:
                var uid = frame.pool_id
                for ui in range(len(self._expr_unary_pool[uid]) - 1, -1, -1):
                    var uentry = self._expr_unary_pool[uid][ui]
                    if uentry[0]:
                        var ty = self.body.ir.types.bool_type()
                        res_val = _ExprVal(
                            type_id=ty,
                            type_name=String("Bool"),
                            abs_start=uentry[1],
                            abs_end=res_val.abs_end,
                        )
                    else:
                        res_val.abs_start = uentry[1]
                self._expr_unary_used = frame.aux_id
                continue

            if fk == _EF_POSTFIX_LOOP:
                var tid = frame.tok_id
                var pos = frame.pos
                var e = frame.end
                var cur = res_val.copy()
                var pushed_child = False
                while pos < e:
                    var pt = self._frame_tok(root_toks, tid, pos)
                    var pk = pt.kind
                    if pk == SyntaxKind.DOT:
                        # MLIR dialect/attribute/type literals.
                        if _is_mlir_intrinsic_name(cur.type_name):
                            var last_end = pt.abs_end
                            pos += 1
                            while pos < e:
                                var nt = self._frame_tok(root_toks, tid, pos)
                                var nk = nt.kind
                                if _is_ident_token_kind(nk) or nk == SyntaxKind.DOT:
                                    last_end = nt.abs_end
                                    pos += 1
                                    continue
                                if (
                                    nk == SyntaxKind.SUBSCRIPT_LIST
                                    or nk == SyntaxKind.CALL_EXPR
                                ):
                                    last_end = nt.abs_end
                                    pos += 1
                                    break
                                break
                            cur = _ExprVal.indet_val(
                                IndeterminateReason.UNSUPPORTED_OP,
                                cur.abs_start,
                                last_end,
                            )
                            continue
                        if pos + 1 < e:
                            var nt = self._frame_tok(root_toks, tid, pos + 1)
                            if _is_ident_token_kind(nt.kind):
                                var mname = _strip_backticks(
                                    _node_text(arena, nt.handle)
                                )
                                cur = self._check_attr_on_type(
                                    ctx, cur, mname, nt.abs_start, nt.abs_end
                                )
                                pos += 2
                                continue
                            if nt.kind == SyntaxKind.CALL_EXPR:
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_POSTFIX_LOOP,
                                        tok_id=tid,
                                        end=e,
                                        pos=pos + 2,
                                        dest=frame.dest,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_CALL_EXPR_ENTER,
                                        dest=frame.dest,
                                        flags=UInt8(1),
                                        u0=nt.abs_start,
                                        u1=nt.abs_end,
                                        h0=nt.handle,
                                        val0=cur,
                                    )
                                )
                                pushed_child = True
                                break
                            if nt.kind == SyntaxKind.ATTR_EXPR:
                                var akids = _collect_non_trivia(
                                    arena, nt.handle, nt.abs_start
                                )
                                if len(akids) > 0 and _is_ident_token_kind(
                                    akids[0].kind
                                ):
                                    var mname = _strip_backticks(
                                        _node_text(arena, akids[0].handle)
                                    )
                                    cur = self._check_attr_on_type(
                                        ctx,
                                        cur,
                                        mname,
                                        akids[0].abs_start,
                                        akids[0].abs_end,
                                    )
                                if case .some(cursor) = (
                                    self.options.completion_cursor_offset
                                ):
                                    if cursor >= nt.abs_start:
                                        self._snapshot_completion(
                                            frame.dest,
                                            member_prefix=String(""),
                                            receiver_type_name=cur.type_name,
                                        )
                                pos += 2
                                continue
                        if case .some(cursor) = (
                            self.options.completion_cursor_offset
                        ):
                            if cursor >= pt.abs_start:
                                self._snapshot_completion(
                                    frame.dest,
                                    member_prefix=String(""),
                                    receiver_type_name=cur.type_name,
                                )
                        pos += 1
                        continue
                    if pk == SyntaxKind.ARG_LIST:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=pos + 1,
                                dest=frame.dest,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_CALL_START,
                                dest=frame.dest,
                                u0=pt.abs_start,
                                u1=pt.abs_end,
                                h0=pt.handle,
                                val0=cur,
                            )
                        )
                        pushed_child = True
                        break
                    if pk == SyntaxKind.CALL_EXPR:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=pos + 1,
                                dest=frame.dest,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_CALL_EXPR_ENTER,
                                dest=frame.dest,
                                flags=UInt8(0),
                                u0=pt.abs_start,
                                u1=pt.abs_end,
                                h0=pt.handle,
                                val0=cur,
                            )
                        )
                        pushed_child = True
                        break
                    if pk == SyntaxKind.SUBSCRIPT_LIST:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_POSTFIX_LOOP,
                                tok_id=tid,
                                end=e,
                                pos=pos + 1,
                                dest=frame.dest,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_SUBSCRIPT_START,
                                u0=pt.abs_start,
                                u1=pt.abs_end,
                                h0=pt.handle,
                                op_k=pt.kind,
                                val0=cur,
                            )
                        )
                        pushed_child = True
                        break
                    if pk == SyntaxKind.L_BRACKET and _is_mlir_intrinsic_name(
                        cur.type_name
                    ):
                        var close_b = (
                            _find_matching_delim(root_toks, pos, e)
                            if tid < 0
                            else _find_matching_delim(
                                self._expr_tok_pool[tid], pos, e
                            )
                        )
                        if close_b > pos:
                            var cbt = self._frame_tok(root_toks, tid, close_b)
                            cur = _ExprVal.indet_val(
                                IndeterminateReason.UNSUPPORTED_OP,
                                cur.abs_start,
                                cbt.abs_end,
                            )
                            pos = close_b + 1
                            continue
                    if pk == SyntaxKind.CARET:
                        var is_pf = (
                            _is_postfix_caret(root_toks, pos, e)
                            if tid < 0
                            else _is_postfix_caret(
                                self._expr_tok_pool[tid], pos, e
                            )
                        )
                        if is_pf:
                            cur.abs_end = pt.abs_end
                            cur.is_transfer = True
                            pos += 1
                            continue
                        break
                    break
                if not pushed_child:
                    res_val = cur^
                    res_pos = pos
                continue

            if fk == _EF_CALL_EXPR_ENTER:
                var saved_tp = self._expr_tok_used
                var ck_tid = self._alloc_tok_slot()
                _collect_non_trivia_into(
                    arena, frame.h0, frame.u0, self._expr_tok_pool[ck_tid]
                )
                var ck_len = len(self._expr_tok_pool[ck_tid])
                if ck_len == 0:
                    self._expr_tok_used = saved_tp
                    res_val = frame.val0.copy()
                    continue
                var arg_idx = ck_len - 1
                var has_args = (
                    self._expr_tok_pool[ck_tid][arg_idx].kind
                    == SyntaxKind.ARG_LIST
                )
                var prefix_end = arg_idx if has_args else ck_len
                self._expr_frames.append(
                    _ExprFrame(kind=_EF_RELEASE_TOK, s_tp=saved_tp)
                )
                res_val = frame.val0.copy()
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_CALL_EXPR_LOOP,
                        tok_id=ck_tid,
                        pos=0,
                        end=prefix_end,
                        i0=arg_idx,
                        flags=frame.flags | (UInt8(2) if has_args else UInt8(0)),
                        u1=frame.u1,
                        dest=frame.dest,
                    )
                )
                continue

            if fk == _EF_CALL_EXPR_LOOP:
                var ck_tid = frame.tok_id
                var pi = frame.pos
                var prefix_end = frame.end
                var after_dot = (frame.flags & UInt8(1)) != UInt8(0)
                var has_args = (frame.flags & UInt8(2)) != UInt8(0)
                var cur = res_val.copy()
                var pushed_child = False
                if after_dot and pi < prefix_end:
                    var c0 = self._expr_tok_pool[ck_tid][pi].copy()
                    if _is_ident_token_kind(c0.kind):
                        var mname = _strip_backticks(
                            _node_text(arena, c0.handle)
                        )
                        cur = self._check_attr_on_type(
                            ctx, cur, mname, c0.abs_start, c0.abs_end
                        )
                        pi += 1
                    elif c0.kind == SyntaxKind.CALL_EXPR:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_CALL_EXPR_LOOP,
                                tok_id=ck_tid,
                                pos=pi + 1,
                                end=prefix_end,
                                i0=frame.i0,
                                flags=frame.flags & UInt8(2),
                                u1=frame.u1,
                                dest=frame.dest,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_CALL_EXPR_ENTER,
                                dest=frame.dest,
                                flags=UInt8(1),
                                u0=c0.abs_start,
                                u1=c0.abs_end,
                                h0=c0.handle,
                                val0=cur,
                            )
                        )
                        pushed_child = True
                if not pushed_child:
                    while pi < prefix_end:
                        var cp = self._expr_tok_pool[ck_tid][pi].copy()
                        var pk = cp.kind
                        if pk == SyntaxKind.SUBSCRIPT_LIST:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_CALL_EXPR_LOOP,
                                    tok_id=ck_tid,
                                    pos=pi + 1,
                                    end=prefix_end,
                                    i0=frame.i0,
                                    flags=frame.flags & UInt8(2),
                                    u1=frame.u1,
                                    dest=frame.dest,
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_SUBSCRIPT_START,
                                    u0=cp.abs_start,
                                    u1=cp.abs_end,
                                    h0=cp.handle,
                                    op_k=cp.kind,
                                    val0=cur,
                                )
                            )
                            pushed_child = True
                            break
                        elif pk == SyntaxKind.CALL_EXPR:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_CALL_EXPR_LOOP,
                                    tok_id=ck_tid,
                                    pos=pi + 1,
                                    end=prefix_end,
                                    i0=frame.i0,
                                    flags=frame.flags & UInt8(2),
                                    u1=frame.u1,
                                    dest=frame.dest,
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_CALL_EXPR_ENTER,
                                    dest=frame.dest,
                                    flags=UInt8(0),
                                    u0=cp.abs_start,
                                    u1=cp.abs_end,
                                    h0=cp.handle,
                                    val0=cur,
                                )
                            )
                            pushed_child = True
                            break
                        elif pk == SyntaxKind.DOT and pi + 1 < prefix_end:
                            var np = self._expr_tok_pool[ck_tid][pi + 1].copy()
                            if _is_ident_token_kind(np.kind):
                                var mname = _strip_backticks(
                                    _node_text(arena, np.handle)
                                )
                                cur = self._check_attr_on_type(
                                    ctx, cur, mname, np.abs_start, np.abs_end
                                )
                                pi += 2
                                continue
                            elif np.kind == SyntaxKind.CALL_EXPR:
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_CALL_EXPR_LOOP,
                                        tok_id=ck_tid,
                                        pos=pi + 2,
                                        end=prefix_end,
                                        i0=frame.i0,
                                        flags=frame.flags & UInt8(2),
                                        u1=frame.u1,
                                        dest=frame.dest,
                                    )
                                )
                                self._expr_frames.append(
                                    _ExprFrame(
                                        kind=_EF_CALL_EXPR_ENTER,
                                        dest=frame.dest,
                                        flags=UInt8(1),
                                        u0=np.abs_start,
                                        u1=np.abs_end,
                                        h0=np.handle,
                                        val0=cur,
                                    )
                                )
                                pushed_child = True
                                break
                        elif pk == SyntaxKind.ARG_LIST:
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_CALL_EXPR_LOOP,
                                    tok_id=ck_tid,
                                    pos=pi + 1,
                                    end=prefix_end,
                                    i0=frame.i0,
                                    flags=frame.flags & UInt8(2),
                                    u1=frame.u1,
                                    dest=frame.dest,
                                )
                            )
                            self._expr_frames.append(
                                _ExprFrame(
                                    kind=_EF_CALL_START,
                                    dest=frame.dest,
                                    u0=cp.abs_start,
                                    u1=cp.abs_end,
                                    h0=cp.handle,
                                    val0=cur,
                                )
                            )
                            pushed_child = True
                            break
                        elif pk == SyntaxKind.CARET:
                            if _is_postfix_caret(
                                self._expr_tok_pool[ck_tid], pi, prefix_end
                            ):
                                cur.abs_end = cp.abs_end
                                cur.is_transfer = True
                            else:
                                break
                        pi += 1
                if not pushed_child:
                    if has_args:
                        var atok = self._expr_tok_pool[ck_tid][frame.i0].copy()
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_CALL_START,
                                dest=frame.dest,
                                u0=atok.abs_start,
                                u1=frame.u1,
                                h0=atok.handle,
                                val0=cur,
                            )
                        )
                    else:
                        res_val = cur^
                continue

            if fk == _EF_CALL_START:
                var s_tp = self._expr_tok_used
                var s_sp = self._expr_segs_used
                var s_cop = self._expr_call_ops_used
                var s_iop = self._expr_ir_ops_used
                var s_iap = self._expr_ir_arg_idxs_used
                var s_itp = self._expr_ir_arg_xfers_used
                var raw_tid = self._alloc_tok_slot()
                _collect_non_trivia_into(
                    arena, frame.h0, frame.u0, self._expr_tok_pool[raw_tid]
                )
                var raw_len = len(self._expr_tok_pool[raw_tid])
                var inner_start = 0
                var inner_end = raw_len
                if (
                    inner_start < inner_end
                    and self._expr_tok_pool[raw_tid][inner_start].kind
                    == SyntaxKind.L_PAREN
                ):
                    inner_start += 1
                if (
                    inner_end > inner_start
                    and self._expr_tok_pool[raw_tid][inner_end - 1].kind
                    == SyntaxKind.R_PAREN
                ):
                    inner_end -= 1
                var segs_id = self._alloc_segs_slot()
                _split_top_level_commas_into(
                    self._expr_tok_pool[raw_tid],
                    inner_start,
                    inner_end,
                    self._expr_segs_pool[segs_id],
                )
                var cop_id = self._alloc_call_ops_slot()
                var iop_id = self._alloc_ir_ops_slot()
                var iap_id = self._alloc_ir_arg_idxs_slot()
                var itp_id = self._alloc_ir_arg_xfers_slot()
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_CALL_ARG_NEXT,
                        tok_id=raw_tid,
                        i0=0,
                        i1=cop_id,
                        i2=iop_id,
                        pool_id=segs_id,
                        aux_id=iap_id,
                        aux2=itp_id,
                        s_tp=s_tp,
                        s_sp=s_sp,
                        s_cop=s_cop,
                        s_iop=s_iop,
                        s_iap=s_iap,
                        s_itp=s_itp,
                        u1=frame.u1,
                        flags=UInt8(0),
                        val0=frame.val0,
                    )
                )
                continue

            if fk == _EF_CALL_ARG_NEXT:
                var raw_tid = frame.tok_id
                var segs_id = frame.pool_id
                var cop_id = frame.i1
                var iop_id = frame.i2
                var iap_id = frame.aux_id
                var itp_id = frame.aux2
                var flags = frame.flags
                var any_err = (flags & UInt8(8)) != UInt8(0)
                var any_indet = (flags & UInt8(16)) != UInt8(0)
                if (flags & UInt8(4)) != UInt8(0):
                    var is_star = (flags & UInt8(1)) != UInt8(0)
                    var is_dstar = (flags & UInt8(2)) != UInt8(0)
                    var kw_name: Optional[SymId] = None
                    if (flags & UInt8(32)) != UInt8(0):
                        kw_name = Optional(SymId(frame.u2))
                    if res_val.is_error or res_val.type_id == ERROR_TYPE_ID:
                        any_err = True
                    if res_val.is_indeterminate or (
                        res_val.is_callable_fn and not res_val.type_id.is_valid()
                    ):
                        any_indet = True
                    var op_idx = len(self._expr_call_ops_pool[cop_id])
                    if res_val.value_id.is_valid():
                        self._expr_ir_ops_pool[iop_id].append(res_val.value_id)
                        self._expr_ir_arg_idxs_pool[iap_id].append(op_idx)
                        self._expr_ir_arg_xfers_pool[itp_id].append(
                            res_val.is_transfer
                        )
                    var a_pos = self.line_index_ptr[].line_col(res_val.abs_start)
                    var node_id = NodeId(self.body.alloc_node_id())
                    self._expr_call_ops_pool[cop_id].append(
                        CallOperand(
                            expr_node=node_id,
                            name=kw_name,
                            type_id=res_val.type_id,
                            convention=ArgConvention.READ,
                            is_variadic=False,
                            is_starred=is_star,
                            name_str=frame.s0,
                            is_double_starred=is_dstar,
                            is_rvalue=not res_val.is_mut,
                            is_mutable=res_val.is_mut,
                            span=TextSpan(
                                self.file_path,
                                res_val.abs_start,
                                res_val.abs_end,
                                a_pos[0],
                                a_pos[1],
                            ),
                        )
                    )
                var ai = frame.i0
                var n_segs = len(self._expr_segs_pool[segs_id])
                var pushed_arg = False
                while ai < n_segs:
                    var s = self._expr_segs_pool[segs_id][ai][0]
                    var e = self._expr_segs_pool[segs_id][ai][1]
                    if s >= e:
                        ai += 1
                        continue
                    var next_flags = UInt8(4)
                    if any_err:
                        next_flags |= UInt8(8)
                    if any_indet:
                        next_flags |= UInt8(16)
                    var kw_str = String("")
                    var kw_raw = UInt32(0)
                    var val_s = s
                    var t0 = self._expr_tok_pool[raw_tid][val_s].copy()
                    if t0.kind == SyntaxKind.STAR_STAR:
                        next_flags |= UInt8(2)
                        val_s += 1
                    elif t0.kind == SyntaxKind.STAR:
                        next_flags |= UInt8(1)
                        val_s += 1
                    elif (
                        val_s + 1 < e
                        and _is_ident_token_kind(t0.kind)
                        and self._expr_tok_pool[raw_tid][val_s + 1].kind
                        == SyntaxKind.EQUAL
                    ):
                        kw_str = _node_text(arena, t0.handle)
                        kw_raw = ctx.intern_sym(kw_str).raw
                        next_flags |= UInt8(32)
                        val_s += 2
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_CALL_ARG_NEXT,
                            tok_id=raw_tid,
                            i0=ai + 1,
                            i1=cop_id,
                            i2=iop_id,
                            pool_id=segs_id,
                            aux_id=iap_id,
                            aux2=itp_id,
                            s_tp=frame.s_tp,
                            s_sp=frame.s_sp,
                            s_cop=frame.s_cop,
                            s_iop=frame.s_iop,
                            s_iap=frame.s_iap,
                            s_itp=frame.s_itp,
                            u1=frame.u1,
                            u2=kw_raw,
                            flags=next_flags,
                            val0=frame.val0,
                            s0=kw_str,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=raw_tid,
                            start=val_s,
                            end=e,
                            dest=ExprDest.null(ExprContext.CALL_ARG_VALUE),
                        )
                    )
                    pushed_arg = True
                    break
                if not pushed_arg:
                    var ops = List[CallOperand]()
                    var iops = List[ValueId]()
                    var iidxs = List[Int]()
                    var ixfers = List[Bool]()
                    swap(ops, self._expr_call_ops_pool[cop_id])
                    swap(iops, self._expr_ir_ops_pool[iop_id])
                    swap(iidxs, self._expr_ir_arg_idxs_pool[iap_id])
                    swap(ixfers, self._expr_ir_arg_xfers_pool[itp_id])
                    res_val = self._finish_check_call(
                        ctx,
                        arena,
                        frame.val0,
                        frame.u1,
                        ops,
                        iops,
                        iidxs,
                        ixfers,
                        any_err,
                        any_indet,
                    )
                    swap(ops, self._expr_call_ops_pool[cop_id])
                    swap(iops, self._expr_ir_ops_pool[iop_id])
                    swap(iidxs, self._expr_ir_arg_idxs_pool[iap_id])
                    swap(ixfers, self._expr_ir_arg_xfers_pool[itp_id])
                    self._expr_tok_used = frame.s_tp
                    self._expr_segs_used = frame.s_sp
                    self._expr_call_ops_used = frame.s_cop
                    self._expr_ir_ops_used = frame.s_iop
                    self._expr_ir_arg_idxs_used = frame.s_iap
                    self._expr_ir_arg_xfers_used = frame.s_itp
                continue

            if fk == _EF_SUBSCRIPT_START:
                if _is_mlir_intrinsic_name(frame.val0.type_name):
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP,
                        frame.val0.abs_start,
                        frame.u1,
                    )
                    continue
                var s_tp = self._expr_tok_used
                var s_sp = self._expr_segs_used
                var sk_tid = self._alloc_tok_slot()
                _collect_non_trivia_into(
                    arena, frame.h0, frame.u0, self._expr_tok_pool[sk_tid]
                )
                var sk_len = len(self._expr_tok_pool[sk_tid])
                var lo = (
                    1
                    if (
                        sk_len > 0
                        and self._expr_tok_pool[sk_tid][0].kind
                        == SyntaxKind.L_BRACKET
                    )
                    else 0
                )
                var hi = (
                    sk_len - 1
                    if (
                        sk_len > 0
                        and self._expr_tok_pool[sk_tid][sk_len - 1].kind
                        == SyntaxKind.R_BRACKET
                    )
                    else sk_len
                )
                var segs_id = self._alloc_segs_slot()
                _split_top_level_commas_into(
                    self._expr_tok_pool[sk_tid],
                    lo,
                    hi,
                    self._expr_segs_pool[segs_id],
                )
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_SUBSCRIPT_SEG_NEXT,
                        tok_id=sk_tid,
                        pool_id=segs_id,
                        i0=0,
                        i1=0,
                        s_tp=s_tp,
                        s_sp=s_sp,
                        u0=frame.u0,
                        u1=frame.u1,
                        h0=frame.h0,
                        op_k=frame.op_k,
                        val0=frame.val0,
                    )
                )
                continue

            if fk == _EF_SUBSCRIPT_SEG_NEXT:
                var sk_tid = frame.tok_id
                var segs_id = frame.pool_id
                var si = frame.i0
                var pos_type_args = frame.i1
                var n_segs = len(self._expr_segs_pool[segs_id])
                var pushed_seg = False
                while si < n_segs:
                    var s = self._expr_segs_pool[segs_id][si][0]
                    var e = self._expr_segs_pool[segs_id][si][1]
                    if s >= e:
                        si += 1
                        continue
                    var is_kw_param = False
                    if (
                        s + 1 < e
                        and _is_ident_token_kind(
                            self._expr_tok_pool[sk_tid][s].kind
                        )
                        and self._expr_tok_pool[sk_tid][s + 1].kind
                        == SyntaxKind.EQUAL
                    ):
                        is_kw_param = True
                        s += 2
                    if not is_kw_param:
                        pos_type_args += 1
                    if s >= e:
                        si += 1
                        continue
                    if e - s == 1 and _is_ident_token_kind(
                        self._expr_tok_pool[sk_tid][s].kind
                    ):
                        if (
                            _node_text(
                                arena, self._expr_tok_pool[sk_tid][s].handle
                            )
                            == "_"
                        ):
                            si += 1
                            continue
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_SUBSCRIPT_SEG_NEXT,
                            tok_id=sk_tid,
                            pool_id=segs_id,
                            i0=si + 1,
                            i1=pos_type_args,
                            s_tp=frame.s_tp,
                            s_sp=frame.s_sp,
                            u0=frame.u0,
                            u1=frame.u1,
                            h0=frame.h0,
                            op_k=frame.op_k,
                            val0=frame.val0,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=sk_tid,
                            start=s,
                            end=e,
                            dest=ExprDest.null(ExprContext.SUBSCRIPT),
                        )
                    )
                    pushed_seg = True
                    break
                if not pushed_seg:
                    var skids = List[_FlatTok]()
                    var segs = List[Tuple[Int, Int]]()
                    swap(skids, self._expr_tok_pool[sk_tid])
                    swap(segs, self._expr_segs_pool[segs_id])
                    var sub_tok = _FlatTok(
                        frame.h0, frame.op_k, frame.u0, frame.u1
                    )
                    res_val = self._finish_apply_subscript_on_val(
                        ctx,
                        arena,
                        frame.val0,
                        sub_tok,
                        skids,
                        segs,
                        pos_type_args,
                    )
                    swap(skids, self._expr_tok_pool[sk_tid])
                    swap(segs, self._expr_segs_pool[segs_id])
                    self._expr_tok_used = frame.s_tp
                    self._expr_segs_used = frame.s_sp
                continue

            if fk == _EF_ATOM_CALL_AFTER_CALLEE:
                self._expr_tok_used = frame.s_tp
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_CALL_START,
                        dest=frame.dest,
                        u0=frame.u0,
                        u1=frame.u1,
                        h0=frame.h0,
                        val0=res_val,
                    )
                )
                continue

            if fk == _EF_ATOM_ATTR_AFTER_BASE:
                var ak_tid = frame.tok_id
                var dot_i = frame.i0
                if dot_i + 1 < len(self._expr_tok_pool[ak_tid]):
                    var mt = self._expr_tok_pool[ak_tid][dot_i + 1].copy()
                    if _is_ident_token_kind(mt.kind):
                        var mname = _strip_backticks(
                            _node_text(arena, mt.handle)
                        )
                        res_val = self._check_attr_on_type(
                            ctx, res_val, mname, mt.abs_start, mt.abs_end
                        )
                        self._expr_tok_used = frame.s_tp
                        continue
                self._expr_tok_used = frame.s_tp
                res_val = _ExprVal.indet_val(
                    IndeterminateReason.UPSTREAM_ERROR, frame.u0, frame.u1
                )
                continue

            if fk == _EF_PAREN_CALL_AFTER_BASE:
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_CALL_START,
                        dest=frame.dest,
                        u0=frame.u0,
                        u1=frame.u1,
                        h0=frame.h0,
                        val0=res_val,
                    )
                )
                continue

            if fk == _EF_TUPLE_SEG_NEXT:
                var segs_id = frame.pool_id
                var typ_id = frame.aux_id
                self._expr_type_ids_pool[typ_id].append(res_val.type_id)
                var si = frame.i0
                if si < len(self._expr_segs_pool[segs_id]):
                    var ts = self._expr_segs_pool[segs_id][si][0]
                    var te = self._expr_segs_pool[segs_id][si][1]
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_TUPLE_SEG_NEXT,
                            tok_id=frame.tok_id,
                            i0=si + 1,
                            pool_id=segs_id,
                            aux_id=typ_id,
                            s_sp=frame.s_sp,
                            s_typ=frame.s_typ,
                            u0=frame.u0,
                            u1=frame.u1,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=frame.tok_id,
                            start=ts,
                            end=te,
                            dest=ExprDest.null(ExprContext.TUPLE_ELEMENT),
                        )
                    )
                    continue
                var elem_tys = List[TypeId]()
                swap(elem_tys, self._expr_type_ids_pool[typ_id])
                var tup_ty = self.body.ir.types.tuple_type(elem_tys)
                var tup_nm = self.body.ir.types.format_type(
                    tup_ty, self.body.ir.strings
                )
                _ = self.body.record_expr(
                    frame.u0, frame.u1 - frame.u0, tup_ty, tup_nm
                )
                swap(elem_tys, self._expr_type_ids_pool[typ_id])
                self._expr_segs_used = frame.s_sp
                self._expr_type_ids_used = frame.s_typ
                res_val = _ExprVal(
                    type_id=tup_ty,
                    type_name=tup_nm,
                    abs_start=frame.u0,
                    abs_end=frame.u1,
                )
                continue

            if fk == _EF_LIST_SEG_NEXT:
                var segs_id = frame.pool_id
                var si = frame.i0
                if si < len(self._expr_segs_pool[segs_id]):
                    var ls = self._expr_segs_pool[segs_id][si][0]
                    var le = self._expr_segs_pool[segs_id][si][1]
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_LIST_SEG_NEXT,
                            tok_id=frame.tok_id,
                            pool_id=segs_id,
                            i0=si + 1,
                            s_tp=frame.s_tp,
                            s_sp=frame.s_sp,
                            u0=frame.u0,
                            u1=frame.u1,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=frame.tok_id,
                            start=ls,
                            end=le,
                            dest=ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    )
                    continue
                self._expr_segs_used = frame.s_sp
                self._expr_tok_used = frame.s_tp
                res_val = _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, frame.u0, frame.u1
                )
                continue

            if fk == _EF_COMP_STEP:
                var sk_tid = frame.tok_id
                var lo = frame.pos
                var for_i = frame.aux_id
                var hi = frame.i2
                if frame.i0 == 1:
                    var cur_for = frame.i1
                    var in_i = frame.aux2
                    var if_i = frame.s_sp
                    var clause_e = frame.s_tp
                    var next_for = frame.s_cop
                    var pat_toks = _copy_tok_slice(
                        self._expr_tok_pool[sk_tid], cur_for + 1, in_i
                    )
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        pat_toks,
                        0,
                        len(pat_toks),
                        TypeId.INVALID,
                        String(""),
                        DeclId.INVALID,
                        is_mut=False,
                        is_indet=True,
                    )
                    if next_for > cur_for:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_COMP_STEP,
                                tok_id=sk_tid,
                                pos=lo,
                                i0=0,
                                i1=next_for,
                                i2=hi,
                                aux_id=for_i,
                            )
                        )
                    else:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=sk_tid,
                                start=lo,
                                end=for_i,
                                dest=ExprDest.null(
                                    ExprContext.COLLECTION_LITERAL
                                ),
                            )
                        )
                    if if_i > in_i and if_i + 1 < clause_e:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=sk_tid,
                                start=if_i + 1,
                                end=clause_e,
                                dest=ExprDest.null(ExprContext.BOOL_CONDITION),
                            )
                        )
                    continue
                var cur_for = frame.i1
                var queued = False
                while cur_for >= lo and cur_for < hi:
                    var next_for = _find_top_level_tok(
                        self._expr_tok_pool[sk_tid],
                        cur_for + 1,
                        hi,
                        SyntaxKind.KW_FOR,
                    )
                    var clause_e = next_for if next_for > cur_for else hi
                    var in_i = _find_top_level_tok(
                        self._expr_tok_pool[sk_tid],
                        cur_for + 1,
                        clause_e,
                        SyntaxKind.KW_IN,
                    )
                    if in_i > cur_for + 1:
                        var if_i = _find_top_level_tok(
                            self._expr_tok_pool[sk_tid],
                            in_i + 1,
                            clause_e,
                            SyntaxKind.KW_IF,
                        )
                        var iter_e = if_i if if_i > in_i else clause_e
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_COMP_STEP,
                                tok_id=sk_tid,
                                pos=lo,
                                i0=1,
                                i1=cur_for,
                                i2=hi,
                                aux_id=for_i,
                                aux2=in_i,
                                s_sp=if_i,
                                s_tp=clause_e,
                                s_cop=next_for,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=sk_tid,
                                start=in_i + 1,
                                end=iter_e,
                                dest=ExprDest.null(ExprContext.FOR_ITERATOR),
                            )
                        )
                        queued = True
                        break
                    if next_for <= cur_for:
                        break
                    cur_for = next_for
                if not queued:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=sk_tid,
                            start=lo,
                            end=for_i,
                            dest=ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    )
                continue

            if fk == _EF_BRACE_COMP_AFTER_ITER:
                var tid = frame.tok_id
                var b_idx = frame.start
                var r_end = frame.end
                var for_i = frame.i0
                var in_i = frame.i1
                var if_i = frame.i2
                self._push_scope()
                if tid < 0:
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        root_toks,
                        for_i + 1,
                        in_i,
                        TypeId.INVALID,
                        String(""),
                        DeclId.INVALID,
                        is_mut=False,
                        is_indet=True,
                    )
                else:
                    var pat_toks = _copy_tok_slice(
                        self._expr_tok_pool[tid], for_i + 1, in_i
                    )
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        pat_toks,
                        0,
                        len(pat_toks),
                        TypeId.INVALID,
                        String(""),
                        DeclId.INVALID,
                        is_mut=False,
                        is_indet=True,
                    )
                var col = (
                    _find_top_level_tok(
                        root_toks, b_idx + 1, for_i, SyntaxKind.COLON
                    )
                    if tid < 0
                    else _find_top_level_tok(
                        self._expr_tok_pool[tid],
                        b_idx + 1,
                        for_i,
                        SyntaxKind.COLON,
                    )
                )
                self._expr_frames.append(
                    _ExprFrame(
                        kind=_EF_POP_SCOPE_RET_INDET,
                        flags=UInt8(1),
                        u0=frame.u0,
                        u1=frame.u1,
                    )
                )
                if col >= 0:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=col + 1,
                            end=for_i,
                            dest=ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=b_idx + 1,
                            end=col,
                            dest=ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    )
                else:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=b_idx + 1,
                            end=for_i,
                            dest=ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    )
                if if_i > in_i and if_i + 1 < r_end:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=if_i + 1,
                            end=r_end,
                            dest=ExprDest.null(ExprContext.BOOL_CONDITION),
                        )
                    )
                continue

            if fk == _EF_BRACE_SEG_NEXT:
                var tid = frame.tok_id
                var segs_id = frame.pool_id
                if frame.i1 == 1:
                    if res_val.is_transfer and res_val.value_id.is_valid():
                        var lops = List[ValueId]()
                        lops.append(res_val.value_id)
                        _ = self._emit_body_op(
                            self.cur_block,
                            CoreOp.make(
                                CoreOpKind.LIT_LOAD,
                                span_start=res_val.abs_start,
                                span_end=res_val.abs_end,
                                flags=LIFE_FLAG_CONSUME,
                            ),
                            lops,
                        )
                elif frame.i1 == 2:
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_BRACE_SEG_NEXT,
                            tok_id=tid,
                            pool_id=segs_id,
                            i0=frame.i0,
                            i1=0,
                            s_sp=frame.s_sp,
                            u0=frame.u0,
                            u1=frame.u1,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_EXPR,
                            tok_id=tid,
                            start=frame.i2,
                            end=frame.aux_id,
                            dest=ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    )
                    continue
                var si = frame.i0
                var n_segs = len(self._expr_segs_pool[segs_id])
                var pushed_b = False
                while si < n_segs:
                    var ss = self._expr_segs_pool[segs_id][si][0]
                    var se = self._expr_segs_pool[segs_id][si][1]
                    if ss >= se:
                        si += 1
                        continue
                    var t0 = self._frame_tok(root_toks, tid, ss)
                    if (
                        ss + 1 < se
                        and _is_ident_token_kind(t0.kind)
                        and self._frame_tok(root_toks, tid, ss + 1).kind
                        == SyntaxKind.EQUAL
                    ):
                        # Mojo struct literal `{field = expr, ...}` (checked before `:` so `lambda ():` works).
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_BRACE_SEG_NEXT,
                                tok_id=tid,
                                pool_id=segs_id,
                                i0=si + 1,
                                i1=1,
                                s_sp=frame.s_sp,
                                u0=frame.u0,
                                u1=frame.u1,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=tid,
                                start=ss + 2,
                                end=se,
                                dest=ExprDest.null(
                                    ExprContext.COLLECTION_LITERAL
                                ),
                            )
                        )
                        pushed_b = True
                        break
                    var col = (
                        _find_top_level_tok(
                            root_toks, ss, se, SyntaxKind.COLON
                        )
                        if tid < 0
                        else _find_top_level_tok(
                            self._expr_tok_pool[tid], ss, se, SyntaxKind.COLON
                        )
                    )
                    if col >= 0:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_BRACE_SEG_NEXT,
                                tok_id=tid,
                                pool_id=segs_id,
                                i0=si + 1,
                                i1=2,
                                i2=col + 1,
                                aux_id=se,
                                s_sp=frame.s_sp,
                                u0=frame.u0,
                                u1=frame.u1,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=tid,
                                start=ss,
                                end=col,
                                dest=ExprDest.null(
                                    ExprContext.COLLECTION_LITERAL
                                ),
                            )
                        )
                    else:
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_BRACE_SEG_NEXT,
                                tok_id=tid,
                                pool_id=segs_id,
                                i0=si + 1,
                                i1=0,
                                s_sp=frame.s_sp,
                                u0=frame.u0,
                                u1=frame.u1,
                            )
                        )
                        self._expr_frames.append(
                            _ExprFrame(
                                kind=_EF_EXPR,
                                tok_id=tid,
                                start=ss,
                                end=se,
                                dest=ExprDest.null(
                                    ExprContext.COLLECTION_LITERAL
                                ),
                            )
                        )
                    pushed_b = True
                    break
                if not pushed_b:
                    self._expr_segs_used = frame.s_sp
                    res_val = _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP, frame.u0, frame.u1
                    )
                continue

            if fk == _EF_POP_SCOPE_RET_INDET:
                if (frame.flags & UInt8(1)) != UInt8(0):
                    self._pop_scope()
                if (frame.flags & UInt8(2)) != UInt8(0):
                    self._expr_tok_used = frame.s_tp
                res_val = _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP,
                    frame.u0,
                    frame.u1,
                    frame.s0,
                )
                continue

            if fk == _EF_RELEASE_TOK:
                self._expr_tok_used = frame.s_tp
                continue

            if fk == _EF_BINOP_LOOP:
                var tid = frame.tok_id
                var e = frame.end
                var min_prec = frame.i0
                var lhs = res_val.copy()
                var pos = res_pos
                if (frame.flags & UInt8(1)) != UInt8(0):
                    lhs = self._emit_binop(ctx, frame.op_k, frame.val0, res_val)
                if (frame.flags & UInt8(2)) != UInt8(0):
                    self.expr_depth -= 1
                var pushed_rhs = False
                while pos < e:
                    var op_tok = self._frame_tok(root_toks, tid, pos)
                    var op_k = op_tok.kind
                    var is_not_in = (
                        op_k == SyntaxKind.KW_NOT
                        and pos + 1 < e
                        and self._frame_tok(root_toks, tid, pos + 1).kind
                        == SyntaxKind.KW_IN
                    )
                    var prec = (
                        _binop_prec_static(SyntaxKind.KW_IN)
                        if is_not_in
                        else _binop_prec_static(op_k)
                    )
                    if prec < min_prec:
                        break
                    pos += 1
                    # Handle compound `is not` and `not in`.
                    if (
                        op_k == SyntaxKind.KW_IS
                        and pos < e
                        and self._frame_tok(root_toks, tid, pos).kind
                        == SyntaxKind.KW_NOT
                    ):
                        pos += 1
                    elif is_not_in:
                        op_k = SyntaxKind.KW_IN
                        pos += 1
                    var next_min = (
                        prec if op_k == SyntaxKind.STAR_STAR else prec + 1
                    )
                    var rhs_flags = UInt8(1)
                    if op_k == SyntaxKind.STAR_STAR:
                        if (
                            self.expr_depth
                            >= self.options.max_expr_nesting_depth
                        ):
                            self._emit_expr_too_deep(
                                op_tok.abs_start, op_tok.abs_end
                            )
                            var end_abs = self._frame_tok(
                                root_toks, tid, e - 1
                            ).abs_end
                            lhs = _ExprVal.error_val(lhs.abs_start, end_abs)
                            pos = e
                            break
                        self.expr_depth += 1
                        rhs_flags |= UInt8(2)
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_BINOP_LOOP,
                            tok_id=tid,
                            end=e,
                            dest=frame.dest,
                            depth_delta=frame.depth_delta,
                            flags=rhs_flags,
                            i0=min_prec,
                            op_k=op_k,
                            val0=lhs,
                        )
                    )
                    self._expr_frames.append(
                        _ExprFrame(
                            kind=_EF_BINOP_START,
                            tok_id=tid,
                            start=pos,
                            end=e,
                            dest=ExprDest.null(
                                ExprContext.OPERATOR_OPERAND_VALUE
                            ),
                            depth_delta=UInt8(0),
                            i0=next_min,
                        )
                    )
                    pushed_rhs = True
                    break
                if not pushed_rhs:
                    self.expr_depth -= Int(frame.depth_delta)
                    res_val = lhs^
                    res_pos = pos
                continue

        # Defensive unwind (normal exit leaves all cursors already restored).
        while len(self._expr_frames) > base_fp:
            var uf = self._expr_frames.pop()
            if (
                uf.kind == _EF_POP_SCOPE_RET_INDET
                and (uf.flags & UInt8(1)) != UInt8(0)
            ):
                self._pop_scope()
        self.expr_depth = base_dp
        self._expr_tok_used = base_tp
        self._expr_segs_used = base_sp
        self._expr_call_ops_used = base_cop
        self._expr_ir_ops_used = base_iop
        self._expr_ir_arg_idxs_used = base_iap
        self._expr_ir_arg_xfers_used = base_itp
        self._expr_type_ids_used = base_typ
        self._expr_unary_used = base_unp
        return res_val^

    def _bind_pattern_names(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        start: Int,
        end: Int,
        type_id: TypeId,
        type_name: String,
        decl_id: DeclId,
        is_mut: Bool,
        is_indet: Bool,
        to_file_scope: Bool = False,
        is_comptime: Bool = False,
    ):
        """Bind identifier names in single, tuple, list, struct, or match patterns (`ExprPatterns.cpp`)."""
        var segs = _split_top_level_commas(toks, start, end)
        var is_tuple_pat = len(segs) > 1
        for si in range(len(segs)):
            var s = segs[si][0]
            var e = segs[si][1]
            # Handle or-patterns `p1 | p2`.
            var pipe_i = _find_top_level_tok(toks, s, e, SyntaxKind.PIPE)
            if pipe_i > s and pipe_i + 1 < e:
                self._bind_pattern_names(
                    ctx, arena, toks, s, pipe_i, TypeId.INVALID, String(""), DeclId.INVALID, is_mut, True, to_file_scope
                )
                self._bind_pattern_names(
                    ctx, arena, toks, pipe_i + 1, e, TypeId.INVALID, String(""), DeclId.INVALID, is_mut, True, to_file_scope
                )
                continue
            while s < e and (
                toks[s].kind == SyntaxKind.KW_VAR
                or toks[s].kind == SyntaxKind.KW_REF
                or toks[s].kind == SyntaxKind.KW_MUT
                or toks[s].kind == SyntaxKind.KW_READ
                or toks[s].kind == SyntaxKind.STAR
            ):
                if toks[s].kind == SyntaxKind.KW_REF and s + 1 < e and toks[s + 1].kind == SyntaxKind.SUBSCRIPT_LIST:
                    s += 2
                    continue
                s += 1
            if s >= e:
                continue
            if toks[s].kind == SyntaxKind.L_PAREN:
                var close_i = _find_matching_delim(toks, s, e)
                if close_i > s:
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        toks,
                        s + 1,
                        close_i,
                        TypeId.INVALID,
                        String(""),
                        DeclId.INVALID,
                        is_mut,
                        True,
                        to_file_scope,
                    )
                    continue
            # List destructuring pattern `[(var a), b] = x` (`SUBSCRIPT_LIST`).
            if toks[s].kind == SyntaxKind.SUBSCRIPT_LIST:
                var skids = _collect_non_trivia(arena, toks[s].handle, toks[s].abs_start)
                var slo = 1 if (len(skids) > 0 and skids[0].kind == SyntaxKind.L_BRACKET) else 0
                var shi = len(skids) - 1 if (len(skids) > 0 and skids[len(skids) - 1].kind == SyntaxKind.R_BRACKET) else len(skids)
                self._bind_pattern_names(
                    ctx, arena, skids, slo, shi, TypeId.INVALID, String(""), DeclId.INVALID, is_mut, True, to_file_scope
                )
                continue
            # Struct pattern `{kind = kind, message = msg}`.
            if toks[s].kind == SyntaxKind.L_BRACE:
                var close_i = _find_matching_delim(toks, s, e)
                var r_end = close_i if close_i > s else e
                var fsegs = _split_top_level_commas(toks, s + 1, r_end)
                for fi in range(len(fsegs)):
                    var fs = fsegs[fi][0]
                    var fe = fsegs[fi][1]
                    var eq_i = _find_top_level_tok(toks, fs, fe, SyntaxKind.EQUAL)
                    if eq_i >= 0 and eq_i + 1 < fe:
                        fs = eq_i + 1
                    self._bind_pattern_names(
                        ctx, arena, toks, fs, fe, TypeId.INVALID, String(""), DeclId.INVALID, is_mut, True, to_file_scope
                    )
                continue
            # Match variant / struct pattern `Foo(a, b)` or `.Some(x)` (`CALL_EXPR`).
            if toks[s].kind == SyntaxKind.CALL_EXPR:
                var ckids = _collect_non_trivia(arena, toks[s].handle, toks[s].abs_start)
                if len(ckids) >= 2 and ckids[len(ckids) - 1].kind == SyntaxKind.ARG_LIST:
                    var akids = _collect_non_trivia(
                        arena, ckids[len(ckids) - 1].handle, ckids[len(ckids) - 1].abs_start
                    )
                    var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                    var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                    var asegs = _split_top_level_commas(akids, alo, ahi)
                    for ai in range(len(asegs)):
                        var as_i = asegs[ai][0]
                        var ae_i = asegs[ai][1]
                        var eq_i = _find_top_level_tok(akids, as_i, ae_i, SyntaxKind.EQUAL)
                        if eq_i >= 0 and eq_i + 1 < ae_i:
                            as_i = eq_i + 1
                        self._bind_pattern_names(
                            ctx, arena, akids, as_i, ae_i, TypeId.INVALID, String(""), DeclId.INVALID, is_mut, True, to_file_scope
                        )
                    continue
            if toks[s].kind == SyntaxKind.DOT:
                if s + 1 < e and toks[s + 1].kind == SyntaxKind.CALL_EXPR:
                    self._bind_pattern_names(
                        ctx, arena, toks, s + 1, e, TypeId.INVALID, String(""), DeclId.INVALID, is_mut, True, to_file_scope
                    )
                continue
            if _is_ident_token_kind(toks[s].kind):
                var nm = _strip_backticks(_node_text(arena, toks[s].handle))
                if nm != "_":
                    var bty = TypeId.INVALID if is_tuple_pat else type_id
                    var bnm = String("") if is_tuple_pat else type_name
                    var bdecl = DeclId.INVALID if is_tuple_pat else decl_id
                    var bind_indet = True if is_tuple_pat else is_indet
                    if to_file_scope:
                        self._record_imported_binding(
                            ctx,
                            nm,
                            bty,
                            bnm,
                            bdecl,
                            toks[s].abs_start,
                            toks[s].abs_end - toks[s].abs_start,
                            bind_indet,
                            False,
                            True,
                        )
                    else:
                        self._bind_local(
                            ctx,
                            nm,
                            bty,
                            bnm,
                            bdecl,
                            is_mut=is_mut,
                            is_comptime=is_comptime,
                            abs_offset=toks[s].abs_start,
                            length=toks[s].abs_end - toks[s].abs_start,
                            is_indeterminate=bind_indet,
                        )

    # ===-------------------------------------------------------------------===#
    # Statement checking (`ParserStmts.cpp` / `IREmitter.cpp`)
    # ===-------------------------------------------------------------------===#

    def _check_single_stmt(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        start: Int,
        end: Int,
    ):
        if start >= end:
            return
        var s0 = toks[start].copy()
        var k0 = s0.kind
        var line_end = toks[end - 1].abs_end

        if not self._consume_fuel(s0.abs_start, line_end):
            return

        # Completion prefix stop.
        if case .some(cursor) = self.options.completion_cursor_offset:
            if s0.abs_start > cursor:
                self._snapshot_completion(ExprDest.null())
                return

        if k0 == SyntaxKind.KW_PASS or k0 == SyntaxKind.KW_GLOBAL or k0 == SyntaxKind.KW_NONLOCAL:
            return

        # `break` / `continue` loop checks (`LowerSemanticCF.cpp:660,678`).
        if k0 == SyntaxKind.KW_BREAK:
            var in_loop = (
                len(self.fn_stack) > 0
                and self.fn_stack[len(self.fn_stack) - 1].loop_depth > 0
            )
            if not in_loop:
                _ = self._emit_error(
                    String("E_BREAK_OUTSIDE_LOOP"),
                    format_break_outside_loop_error(),
                    s0.abs_start,
                    s0.abs_end,
                )
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.HLCF_BREAK,
                    span_start=s0.abs_start,
                    span_end=s0.abs_end,
                ),
            )
            return

        if k0 == SyntaxKind.KW_CONTINUE:
            var in_loop = (
                len(self.fn_stack) > 0
                and self.fn_stack[len(self.fn_stack) - 1].loop_depth > 0
            )
            if not in_loop:
                _ = self._emit_error(
                    String("E_CONTINUE_OUTSIDE_LOOP"),
                    format_continue_outside_loop_error(),
                    s0.abs_start,
                    s0.abs_end,
                )
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.HLCF_CONTINUE,
                    span_start=s0.abs_start,
                    span_end=s0.abs_end,
                ),
            )
            return

        # `return [expr]` (`ParserStmts.cpp:1478`).
        if k0 == SyntaxKind.KW_RETURN:
            if len(self.fn_stack) == 0:
                _ = self._emit_error(
                    String("E_RETURN_OUTSIDE_FN"),
                    format_return_outside_fn_error(),
                    s0.abs_start,
                    line_end,
                )
                return
            var fn_ctx = self.fn_stack[len(self.fn_stack) - 1].copy()
            var ops = List[ValueId]()
            if start + 1 < end:
                var ret_dest = (
                    ExprDest.for_return(
                        fn_ctx.ret_type, fn_ctx.ret_type_name, fn_ctx.ret_decl
                    )
                    if fn_ctx.has_explicit_return
                    and fn_ctx.ret_type_name.byte_length() > 0
                    else ExprDest.null(ExprContext.RETURN_VALUE)
                )
                var rsegs = _split_top_level_commas(toks, start + 1, end)
                var rval: _ExprVal
                if len(rsegs) > 1:
                    var elem_tys = List[TypeId]()
                    var any_indet = False
                    for rsi in range(len(rsegs)):
                        if rsegs[rsi][0] >= rsegs[rsi][1]:
                            continue
                        var ev = self._synth_expr_slice(
                            ctx,
                            arena,
                            toks,
                            rsegs[rsi][0],
                            rsegs[rsi][1],
                            ExprDest.null(ExprContext.TUPLE_ELEMENT),
                        )
                        if ev.is_indeterminate:
                            any_indet = True
                        elem_tys.append(ev.type_id)
                    var tup_ty = self.body.ir.types.tuple_type(elem_tys)
                    var tup_nm = self.body.ir.types.format_type(
                        tup_ty, self.body.ir.strings
                    )
                    rval = _ExprVal(
                        type_id=tup_ty,
                        type_name=tup_nm,
                        is_indeterminate=any_indet,
                        indeterminate_reason=(
                            IndeterminateReason.UNSUPPORTED_OP
                            if any_indet
                            else IndeterminateReason.NONE
                        ),
                        abs_start=toks[start + 1].abs_start,
                        abs_end=line_end,
                    )
                    if ret_dest.kind != ExprDestKind.NULL and ret_dest.has_expected_name():
                        rval = self._emit_and_check_conversion(
                            ctx, rval, ret_dest, toks[start + 1].abs_start, line_end
                        )
                else:
                    rval = self._synth_expr_slice(
                        ctx, arena, toks, start + 1, end, ret_dest
                    )
                if rval.value_id.is_valid() and (
                    rval.is_transfer or rval.place_field_name.byte_length() == 0
                ):
                    ops.append(rval.value_id)
            elif (
                fn_ctx.has_explicit_return
                and not fn_ctx.has_named_out
                and fn_ctx.ret_type_name.byte_length() > 0
                and fn_ctx.ret_type_name != "None"
                and fn_ctx.ret_type_name != "NoneType"
            ):
                _ = self._emit_error(
                    String("E_MISSING_RETURN_VALUE"),
                    String(
                        t"missing return value in function returning '{fn_ctx.ret_type_name}'"
                    ),
                    s0.abs_start,
                    s0.abs_end,
                )
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.LIT_RETURN,
                    type_id=fn_ctx.ret_type,
                    span_start=s0.abs_start,
                    span_end=line_end,
                ),
                ops,
            )
            return

        # `raise [expr]` (`ParserStmts.cpp:1687,1714`).
        if k0 == SyntaxKind.KW_RAISE:
            var in_fn = len(self.fn_stack) > 0
            var can_raise = in_fn and (
                self.fn_stack[len(self.fn_stack) - 1].raises
                or self.fn_stack[len(self.fn_stack) - 1].try_depth > 0
            )
            if not can_raise:
                _ = self._emit_error(
                    String("E_RAISE_NOT_ALLOWED"),
                    format_raise_outside_error(),
                    s0.abs_start,
                    line_end,
                )
            elif start + 1 >= end:
                var in_except = (
                    in_fn
                    and self.fn_stack[len(self.fn_stack) - 1].except_depth > 0
                )
                if not in_except:
                    _ = self._emit_error(
                        String("E_BARE_RAISE"),
                        format_bare_raise_error(),
                        s0.abs_start,
                        s0.abs_end,
                    )
            var ops = List[ValueId]()
            if start + 1 < end:
                var ev = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    start + 1,
                    end,
                    ExprDest.null(ExprContext.RAISE_VALUE),
                )
                if ev.value_id.is_valid():
                    ops.append(ev.value_id)
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.HLCF_RAISE,
                    span_start=s0.abs_start,
                    span_end=line_end,
                ),
                ops,
            )
            return

        # `yield [expr]`.
        if k0 == SyntaxKind.KW_YIELD:
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].is_generator = True
            var ops = List[ValueId]()
            if start + 1 < end:
                var yv = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    start + 1,
                    end,
                    ExprDest.null(ExprContext.YIELD_VALUE),
                )
                if yv.value_id.is_valid():
                    ops.append(yv.value_id)
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.LIT_YIELD,
                    span_start=s0.abs_start,
                    span_end=line_end,
                ),
                ops,
            )
            return

        # `assert` / `comptime assert`.
        if k0 == SyntaxKind.KW_ASSERT or (
            k0 == SyntaxKind.KW_COMPTIME
            and start + 1 < end
            and toks[start + 1].kind == SyntaxKind.KW_ASSERT
        ):
            var is_ct = k0 == SyntaxKind.KW_COMPTIME
            var expr_s = start + (2 if is_ct else 1)
            var comma_i = _find_top_level_tok(toks, expr_s, end, SyntaxKind.COMMA)
            var cond_e = comma_i if comma_i >= 0 else end
            var prev_ct_assert = self._in_comptime_rhs
            if is_ct:
                self._in_comptime_rhs = True
            _ = self._synth_expr_slice(
                ctx,
                arena,
                toks,
                expr_s,
                cond_e,
                ExprDest.null(
                    ExprContext.COMPTIME_ASSERT
                    if is_ct
                    else ExprContext.BOOL_CONDITION
                ),
            )
            self._in_comptime_rhs = prev_ct_assert
            if comma_i >= 0 and comma_i + 1 < end:
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    comma_i + 1,
                    end,
                    ExprDest.null(ExprContext.CALL_ARG_VALUE),
                )
            if is_ct:
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.KGEN_PARAM_ASSERT,
                        span_start=s0.abs_start,
                        span_end=line_end,
                    ),
                )
                var eval_res = self._eval_const_bool(ctx, arena, toks, expr_s, cond_e)
                if case .some(cond_val) = eval_res:
                    # In Mojo 1.3.0, `comptime assert False` inside an uninstantiated
                    # function body emits `kgen.param.assert` for elaboration-time checking
                    # (`instantiate_fn`) rather than rejecting dead/generic bodies at parse time.
                    if not cond_val and not self.in_comptime_branch and len(self.fn_stack) == 0:
                        var amsg = String("assertion failed")
                        if comma_i >= 0 and comma_i + 1 < end:
                            var mtxt = _trim(_node_text(arena, toks[comma_i + 1].handle))
                            if mtxt.byte_length() >= 2 and (
                                mtxt.as_bytes()[0] == UInt8(ord("\""))
                                or mtxt.as_bytes()[0] == UInt8(ord("'"))
                            ):
                                amsg = String(mtxt[byte=1 : mtxt.byte_length() - 1])
                        _ = self._emit_error(
                            String("E_COMPTIME_ASSERT"),
                            amsg,
                            s0.abs_start,
                            line_end,
                        )
                    elif not cond_val:
                        self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                else:
                    self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            return

        # `guard [case pat =] expr else: [stmt]` when emitted as `STMT_LINE`.
        if k0 == SyntaxKind.KW_GUARD:
            var else_i = _find_top_level_tok(toks, start + 1, end, SyntaxKind.KW_ELSE)
            var rhs_end = else_i if else_i >= 0 else end
            if (
                start + 1 < rhs_end
                and toks[start + 1].kind == SyntaxKind.KW_CASE
            ):
                var eq_i = _find_top_level_tok(
                    toks, start + 2, rhs_end, SyntaxKind.EQUAL
                )
                if eq_i > start + 2:
                    if eq_i + 1 < rhs_end:
                        _ = self._synth_expr_slice(
                            ctx,
                            arena,
                            toks,
                            eq_i + 1,
                            rhs_end,
                            ExprDest.null(ExprContext.BOOL_CONDITION),
                        )
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        toks,
                        start + 2,
                        eq_i,
                        TypeId.INVALID,
                        String(""),
                        DeclId.INVALID,
                        is_mut=False,
                        is_indet=True,
                    )
                    return
            if start + 1 < rhs_end:
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    start + 1,
                    rhs_end,
                    ExprDest.null(ExprContext.BOOL_CONDITION),
                )
            return

        # `del expr`.
        if k0 == SyntaxKind.KW_DEL:
            if start + 1 < end:
                _ = self._synth_expr_slice(
                    ctx, arena, toks, start + 1, end, ExprDest.null()
                )
            return

        # `case pat = expr` clause split from multi-clause `if` / `elif` / `while` headers.
        if k0 == SyntaxKind.KW_CASE:
            var case_eq_i = _find_top_level_tok(toks, start + 1, end, SyntaxKind.EQUAL)
            if case_eq_i > start + 1:
                if case_eq_i + 1 < end:
                    _ = self._synth_expr_slice(
                        ctx,
                        arena,
                        toks,
                        case_eq_i + 1,
                        end,
                        ExprDest.null(ExprContext.BOOL_CONDITION),
                    )
                self._bind_pattern_names(
                    ctx,
                    arena,
                    toks,
                    start + 1,
                    case_eq_i,
                    TypeId.INVALID,
                    String(""),
                    DeclId.INVALID,
                    is_mut=False,
                    is_indet=True,
                )
                return

        # `var x[: T] [= expr]` / `ref [[origin]] x[: T] = expr` / `comptime X[[params]][: T] = expr` / `alias X[[params]][: T] = expr`.
        if (
            k0 == SyntaxKind.KW_VAR
            or k0 == SyntaxKind.KW_REF
            or k0 == SyntaxKind.KW_COMPTIME
            or k0 == SyntaxKind.KW_ALIAS
        ):
            var is_ct = k0 == SyntaxKind.KW_COMPTIME or k0 == SyntaxKind.KW_ALIAS
            var is_ref = k0 == SyntaxKind.KW_REF
            var decl_s = start + 1
            # Skip optional `[origin]` on `ref [origin] name = expr`.
            if is_ref and decl_s < end:
                if toks[decl_s].kind == SyntaxKind.SUBSCRIPT_LIST:
                    decl_s += 1
                elif toks[decl_s].kind == SyntaxKind.L_BRACKET:
                    var cb = _find_matching_delim(toks, decl_s, end)
                    if cb > decl_s:
                        decl_s = cb + 1
            var eq_i = _find_top_level_tok(toks, decl_s, end, SyntaxKind.EQUAL)
            var lhs_end = eq_i if eq_i >= 0 else end
            var col_i = _find_top_level_tok(toks, decl_s, lhs_end, SyntaxKind.COLON)

            var pat_end = col_i if col_i >= 0 else lhs_end

            # Extract parametric `comptime Foo[A: T, B: U]` parameters before checking type/RHS.
            var has_ct_params = False
            var ct_params = List[Tuple[String, String, UInt32, UInt32]]()
            if is_ct and decl_s + 1 < pat_end:
                if toks[decl_s + 1].kind == SyntaxKind.SUBSCRIPT_LIST:
                    var pkids = _collect_non_trivia(
                        arena, toks[decl_s + 1].handle, toks[decl_s + 1].abs_start
                    )
                    var plo = 1 if (len(pkids) > 0 and pkids[0].kind == SyntaxKind.L_BRACKET) else 0
                    var phi = (
                        len(pkids) - 1
                        if (len(pkids) > 0 and pkids[len(pkids) - 1].kind == SyntaxKind.R_BRACKET)
                        else len(pkids)
                    )
                    ct_params = _parse_param_entries_from_slice(arena, pkids, plo, phi)
                    pat_end = decl_s + 1
                    has_ct_params = True
                elif toks[decl_s + 1].kind == SyntaxKind.L_BRACKET:
                    var cb = _find_matching_delim(toks, decl_s + 1, pat_end)
                    if cb > decl_s + 1:
                        ct_params = _parse_param_entries_from_slice(arena, toks, decl_s + 2, cb)
                        pat_end = decl_s + 1
                        has_ct_params = True

            if has_ct_params:
                self._push_scope()
                for pi in range(len(ct_params)):
                    var pt_nm = ct_params[pi][1]
                    var pt_id = _intern_type_for_name(self.body, pt_nm) if pt_nm.byte_length() > 0 else TypeId.INVALID
                    self._bind_local(
                        ctx,
                        ct_params[pi][0],
                        pt_id,
                        pt_nm,
                        is_param=True,
                        is_comptime=True,
                        abs_offset=ct_params[pi][2],
                        length=ct_params[pi][3],
                        is_indeterminate=True,
                    )

            var ann_ty = TypeId.INVALID
            var ann_name = String("")
            var ann_decl = DeclId.INVALID
            var ann_indet = True
            var has_ann = col_i >= 0 and col_i + 1 < lhs_end
            if has_ann:
                var tr = self._resolve_type_expr(ctx, arena, toks, col_i + 1, lhs_end)
                ann_ty = tr[0]
                ann_name = tr[1]
                ann_decl = tr[2]
                ann_indet = tr[3]

            # Build destination from declared type annotation so
            # `var x: Int = "hi"` checks RHS against `Int` and KEEPS `Int` on `x`!
            var rhs_val = _ExprVal()
            var has_rhs = eq_i >= 0 and eq_i + 1 < end
            var alias_target_base = String("")
            if has_rhs:
                if is_ct:
                    alias_target_base = _extract_target_type_base(
                        arena, toks, eq_i + 1, end
                    )
                var init_dest = (
                    ExprDest.for_var_init(
                        ann_ty,
                        ann_name,
                        ann_decl,
                        PatternDeclKind.VAR,
                    )
                    if has_ann and ann_name.byte_length() > 0
                    else ExprDest.null(
                        ExprContext.ALIAS_VALUE if is_ct else ExprContext.VAR_INIT
                    )
                )
                var prev_ct_rhs = self._in_comptime_rhs
                if is_ct:
                    self._in_comptime_rhs = True
                rhs_val = self._synth_expr_slice(
                    ctx, arena, toks, eq_i + 1, end, init_dest
                )
                self._in_comptime_rhs = prev_ct_rhs

            if has_ct_params:
                self._pop_scope()

            # Bind declared name(s) — preserving declared type even when RHS failed!
            var bind_ty = ann_ty if has_ann else rhs_val.type_id
            var bind_name = ann_name if has_ann else rhs_val.type_name
            var bind_decl = ann_decl if has_ann else rhs_val.decl_id
            if not is_ct and not has_ann:
                if bind_name == "IntLiteral":
                    bind_name = String("Int")
                    bind_ty = _intern_type_for_name(self.body, bind_name)
                    bind_decl = DeclId.INVALID
                elif bind_name == "FloatLiteral":
                    bind_name = String("Float64")
                    bind_ty = _intern_type_for_name(self.body, bind_name)
                    bind_decl = DeclId.INVALID
                elif bind_name == "StringLiteral" or (
                    bind_name.byte_length() >= 14
                    and String(bind_name[byte=0:14]) == "StringLiteral["
                ):
                    bind_name = String("String")
                    bind_ty = _intern_type_for_name(self.body, bind_name)
                    bind_decl = DeclId.INVALID
            var bind_indet = (
                (ann_indet or has_ct_params)
                if has_ann
                else (rhs_val.is_indeterminate or is_ct)
            )
            if has_ann and ann_name.byte_length() > 0 and not ann_indet and not has_ct_params:
                bind_indet = False
            if is_ct and alias_target_base.byte_length() > 0 and decl_s < pat_end and _is_ident_token_kind(toks[decl_s].kind):
                var anm = _strip_backticks(_node_text(arena, toks[decl_s].handle))
                self._set_local_alias(anm, alias_target_base)
            elif is_ct and has_rhs and decl_s < pat_end and _is_ident_token_kind(toks[decl_s].kind):
                var raw_rhs_loc = _join_tok_text(arena, toks, eq_i + 1, end)
                if _is_conditional_alias_expr(raw_rhs_loc):
                    var anm = _strip_backticks(_node_text(arena, toks[decl_s].handle))
                    self._set_local_alias(anm, raw_rhs_loc)

            var pre_bind_name_str = (
                _strip_backticks(_node_text(arena, toks[decl_s].handle))
                if decl_s < pat_end and _is_ident_token_kind(toks[decl_s].kind)
                else String("")
            )
            var shadows_outer = (
                not is_ct
                and has_rhs
                and pat_end == decl_s + 1
                and pre_bind_name_str.byte_length() > 0
                and pre_bind_name_str != "_"
                and self._lookup_local_idx(pre_bind_name_str) >= 0
            )

            self._bind_pattern_names(
                ctx,
                arena,
                toks,
                decl_s,
                pat_end,
                bind_ty,
                bind_name,
                bind_decl,
                is_mut=not is_ct,
                is_indet=bind_indet,
                is_comptime=is_ct,
            )

            # Struct/trait/enum/union field declarations are not runtime stack allocas in the module body.
            if not is_ct and len(self.type_stack) > 0 and len(self.fn_stack) == 0:
                ref top_tf = self.type_stack[len(self.type_stack) - 1]
                if (
                    has_ann
                    and not top_tf.is_trait
                    and not top_tf.allow_legacy_any_origin
                    and not self._cur_field_allow_legacy_any_origin
                    and pre_bind_name_str.byte_length() > 0
                    and (
                        "MutAnyOrigin" in ann_name
                        or "ImmAnyOrigin" in ann_name
                        or "AnyOrigin[" in ann_name
                    )
                ):
                    _ = self._emit_error(
                        String("E_ANY_ORIGIN_FIELD"),
                        String(
                            t"struct fields cannot expose AnyOrigin in their type; {pre_bind_name_str} has type '{ann_name}'"
                        ),
                        s0.abs_start,
                        line_end,
                    )
                return

            # Emit CoreIR `lit.alloca` / `lit.alias` / `lit.store` (shadowing an outer binding) with explicit lifetime flags.
            var op_k = (
                CoreOpKind.LIT_ALIAS
                if is_ct
                else (CoreOpKind.LIT_STORE if shadows_outer else CoreOpKind.LIT_ALLOCA)
            )
            var ops = List[ValueId]()
            if rhs_val.value_id.is_valid():
                ops.append(rhs_val.value_id)
            var bind_name_str = (
                _strip_backticks(_node_text(arena, toks[decl_s].handle))
                if decl_s < pat_end and _is_ident_token_kind(toks[decl_s].kind)
                else String("")
            )
            var bind_sym = (
                self.body.ir.intern_str(bind_name_str)
                if bind_name_str.byte_length() > 0
                else SymId.INVALID
            )
            var rtys = List[TypeId]()
            if bind_ty.is_valid():
                rtys.append(bind_ty)
            var life_flags = UInt8(0)
            if not is_ct:
                if has_rhs:
                    life_flags |= LIFE_FLAG_HAS_INIT
                    if rhs_val.is_transfer:
                        life_flags |= LIFE_FLAG_CONSUME
                else:
                    life_flags |= LIFE_FLAG_NO_INIT
                if bind_indet or self._has_mlir_op or self.in_comptime_branch:
                    life_flags |= LIFE_FLAG_DEPENDS_INDET
                if (
                    self._is_at_body_root()
                    and not shadows_outer
                    and bind_name_str.byte_length() > 0
                    and bind_name_str != "_"
                    and pat_end == decl_s + 1
                ):
                    var bbase = _strip_type_params(bind_name)
                    var dmode = BODY_DESTROY_TRIVIAL
                    var cmsg: Optional[String] = None
                    var dm_methods = List[String]()
                    var fmetas = List[BodyFieldMeta]()
                    var found_sli_v = False
                    if len(self._overlay_struct_life_infos) > 0:
                        if case .some(ref sli) = self._overlay_struct_life_infos.find(bbase):
                            found_sli_v = True
                            dmode = sli.destroy_mode
                            cmsg = sli.custom_else_message.copy()
                            dm_methods = sli.deinit_methods.copy()
                            for fi in range(len(sli.fields)):
                                fmetas.append(
                                    BodyFieldMeta(
                                        sli.fields[fi][0],
                                        BODY_DESTROY_TRIVIAL,
                                        None,
                                        has_rhs,
                                    )
                                )
                    if not found_sli_v:
                        if case .some(ref sli) = self.tables_ptr[].local_struct_life_infos.find(bbase):
                            dmode = sli.destroy_mode
                            cmsg = sli.custom_else_message.copy()
                            dm_methods = sli.deinit_methods.copy()
                            for fi in range(len(sli.fields)):
                                fmetas.append(
                                    BodyFieldMeta(
                                        sli.fields[fi][0],
                                        BODY_DESTROY_TRIVIAL,
                                        None,
                                        has_rhs,
                                    )
                                )
                    self.body.var_metas.append(
                        BodyVarMeta(
                            name=bind_name_str,
                            decl_id=bind_decl,
                            type_name=bind_name,
                            destroy_mode=dmode,
                            custom_else_message=cmsg,
                            deinit_methods=dm_methods,
                            fields=fmetas,
                            initially_initialized=False,
                            is_linear_obligation=(dmode == BODY_DESTROY_LINEAR),
                            is_indeterminate=(
                                bind_indet or self._has_mlir_op or self.in_comptime_branch
                            ),
                            decl_offset=self.body.rel_offset(toks[decl_s].abs_start),
                            decl_len=toks[decl_s].abs_end - toks[decl_s].abs_start,
                        )
                    )
            if not is_ct and pat_end != decl_s + 1 and has_rhs:
                var psegs = _split_top_level_commas(toks, decl_s, pat_end)
                for psi in range(len(psegs)):
                    var ps = psegs[psi][0]
                    var pe = psegs[psi][1]
                    if ps + 1 == pe and _is_ident_token_kind(toks[ps].kind):
                        var pnm = _strip_backticks(_node_text(arena, toks[ps].handle))
                        if pnm.byte_length() > 0 and pnm != "_":
                            var psym = self.body.ir.intern_str(pnm)
                            _ = self._emit_body_op(
                                self.cur_block,
                                CoreOp.make(
                                    CoreOpKind.LIT_ALLOCA,
                                    name_sym=psym,
                                    span_start=toks[ps].abs_start,
                                    span_end=toks[ps].abs_end,
                                    flags=LIFE_FLAG_HAS_INIT | LIFE_FLAG_DEPENDS_INDET,
                                ),
                                List[ValueId](),
                            )
                return
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    op_k,
                    type_id=bind_ty,
                    name_sym=bind_sym,
                    span_start=s0.abs_start,
                    span_end=line_end,
                    flags=life_flags,
                ),
                ops,
                rtys,
            )
            return

        # Local `import` / `from ... import ...`.
        if k0 == SyntaxKind.KW_IMPORT or k0 == SyntaxKind.KW_FROM:
            self._bind_local_import_tokens(ctx, arena, toks, start, end)
            return

        # Assignment (`a = b`, `a.f = b`, `a, b = c`, `[(var a), b] = x`).
        var eq_i = _find_top_level_tok(toks, start, end, SyntaxKind.EQUAL)
        if eq_i > start:
            var has_inline_var = False
            for li in range(start, eq_i):
                if toks[li].kind == SyntaxKind.KW_VAR:
                    has_inline_var = True
                    break
                if toks[li].kind == SyntaxKind.SUBSCRIPT_LIST:
                    var skids = _collect_non_trivia(arena, toks[li].handle, toks[li].abs_start)
                    for ski in range(len(skids)):
                        if skids[ski].kind == SyntaxKind.KW_VAR:
                            has_inline_var = True
                            break
                    if has_inline_var:
                        break
            if has_inline_var:
                self._bind_pattern_names(
                    ctx,
                    arena,
                    toks,
                    start,
                    eq_i,
                    TypeId.INVALID,
                    String(""),
                    DeclId.INVALID,
                    is_mut=True,
                    is_indet=True,
                )
            var lhs_segs = _split_top_level_commas(toks, start, eq_i)
            var is_simple_ident_lhs = (
                eq_i - start == 1
                and _is_ident_token_kind(toks[start].kind)
            )
            var is_tuple_lhs = len(lhs_segs) > 1
            if is_simple_ident_lhs:
                var lhs_nm = _strip_backticks(_node_text(arena, toks[start].handle))
                var rhs_dest = ExprDest.null(ExprContext.ASSIGNMENT)
                var lhs_idx = self._lookup_local_idx(lhs_nm)
                if lhs_idx >= 0:
                    ref lb = self.body.bindings[lhs_idx]
                    if (
                        lb.type_name.byte_length() > 0
                        and not lb.is_indeterminate
                    ):
                        rhs_dest = ExprDest.for_type(
                            lb.type_id,
                            lb.type_name,
                            ExprContext.ASSIGNMENT,
                            lb.decl_id,
                        )
                    self.body.record_ref(
                        toks[start].abs_start,
                        toks[start].abs_end - toks[start].abs_start,
                        lb.decl_id,
                        lhs_nm,
                        True,
                        False,
                    )
                var rhs_val = self._synth_expr_slice(
                    ctx, arena, toks, eq_i + 1, end, rhs_dest
                )
                var store_flags = LIFE_FLAG_CONSUME if rhs_val.is_transfer else UInt8(0)
                var ops = List[ValueId]()
                if rhs_val.value_id.is_valid():
                    ops.append(rhs_val.value_id)
                var lhs_sym = (
                    self.body.ir.intern_str(lhs_nm)
                    if lhs_nm.byte_length() > 0 and lhs_nm != "_"
                    else SymId.INVALID
                )
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_STORE,
                        type_id=rhs_val.type_id,
                        name_sym=lhs_sym,
                        span_start=s0.abs_start,
                        span_end=line_end,
                        flags=store_flags,
                    ),
                    ops,
                )
                return
            if is_tuple_lhs:
                var rhs_val = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    eq_i + 1,
                    end,
                    ExprDest.null(ExprContext.ASSIGNMENT),
                )
                _ = rhs_val
                for lsi in range(len(lhs_segs)):
                    var ls = lhs_segs[lsi][0]
                    var le = lhs_segs[lsi][1]
                    while ls < le and (
                        toks[ls].kind == SyntaxKind.KW_VAR
                        or toks[ls].kind == SyntaxKind.KW_REF
                    ):
                        ls += 1
                    if ls + 1 == le and _is_ident_token_kind(toks[ls].kind):
                        var enm = _strip_backticks(_node_text(arena, toks[ls].handle))
                        if enm.byte_length() > 0 and enm != "_":
                            var esym = self.body.ir.intern_str(enm)
                            _ = self._emit_body_op(
                                self.cur_block,
                                CoreOp.make(
                                    CoreOpKind.LIT_STORE,
                                    name_sym=esym,
                                    span_start=toks[ls].abs_start,
                                    span_end=toks[ls].abs_end,
                                ),
                                List[ValueId](),
                            )
                return
            var prev_sup_ga = self._suppress_getattr_end
            self._suppress_getattr_end = toks[eq_i - 1].abs_end
            var lhs_val = self._synth_expr_slice(
                ctx,
                arena,
                toks,
                start,
                eq_i,
                ExprDest.null(ExprContext.ASSIGNMENT),
            )
            self._suppress_getattr_end = prev_sup_ga
            var rhs_dest = (
                ExprDest.for_type(
                    lhs_val.type_id,
                    lhs_val.type_name,
                    ExprContext.ASSIGNMENT,
                    lhs_val.decl_id,
                )
                if lhs_val.type_name.byte_length() > 0
                and not lhs_val.is_error
                and not lhs_val.is_indeterminate
                else ExprDest.null(ExprContext.ASSIGNMENT)
            )
            var rhs_val = self._synth_expr_slice(
                ctx, arena, toks, eq_i + 1, end, rhs_dest
            )
            var store_flags = LIFE_FLAG_CONSUME if rhs_val.is_transfer else UInt8(0)
            if (
                lhs_val.place_field_name.byte_length() > 0
                and lhs_val.receiver_value_id.is_valid()
            ):
                var sops = List[ValueId]()
                sops.append(lhs_val.receiver_value_id)
                if rhs_val.value_id.is_valid():
                    sops.append(rhs_val.value_id)
                else:
                    var dty = (
                        lhs_val.type_id
                        if lhs_val.type_id.is_valid()
                        else self.body.ir.types.bool_type()
                    )
                    sops.append(
                        self._emit_const_op(
                            dty, String(""), s0.abs_start, line_end
                        )
                    )
                var fsym = self.body.ir.intern_str(lhs_val.place_field_name)
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_SETATTR,
                        type_id=lhs_val.type_id,
                        name_sym=fsym,
                        span_start=s0.abs_start,
                        span_end=line_end,
                        flags=store_flags,
                    ),
                    sops,
                )
            else:
                var ops = List[ValueId]()
                var lhs_sym = SymId.INVALID
                if lhs_val.value_id.is_valid() and rhs_val.value_id.is_valid():
                    ops.append(lhs_val.value_id)
                    ops.append(rhs_val.value_id)
                elif lhs_val.place_var_name.byte_length() > 0:
                    lhs_sym = self.body.ir.intern_str(lhs_val.place_var_name)
                    if rhs_val.value_id.is_valid():
                        ops.append(rhs_val.value_id)
                elif lhs_val.value_id.is_valid():
                    ops.append(lhs_val.value_id)
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_STORE,
                        type_id=lhs_val.type_id,
                        name_sym=lhs_sym,
                        span_start=s0.abs_start,
                        span_end=line_end,
                        flags=store_flags,
                    ),
                    ops,
                )
            return

        # Augmented assignment (`a += b`).
        for i in range(start, end):
            if _is_aug_assign(toks[i].kind):
                var lhs_val = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    start,
                    i,
                    ExprDest.null(ExprContext.INPLACE_BINOP_DEST),
                )
                var rhs_val = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    i + 1,
                    end,
                    ExprDest.null(ExprContext.OPERATOR_OPERAND_VALUE),
                )
                var ops = List[ValueId]()
                var lhs_sym = SymId.INVALID
                if lhs_val.value_id.is_valid() and rhs_val.value_id.is_valid():
                    ops.append(lhs_val.value_id)
                    ops.append(rhs_val.value_id)
                elif lhs_val.place_var_name.byte_length() > 0:
                    lhs_sym = self.body.ir.intern_str(lhs_val.place_var_name)
                    if rhs_val.value_id.is_valid():
                        ops.append(rhs_val.value_id)
                elif lhs_val.value_id.is_valid():
                    ops.append(lhs_val.value_id)
                _ = self._emit_body_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_STORE,
                        type_id=lhs_val.type_id,
                        name_sym=lhs_sym,
                        span_start=s0.abs_start,
                        span_end=line_end,
                    ),
                    ops,
                )
                return

        # Bare expression statement (including docstrings).
        if end - start == 1 and toks[start].kind.is_string_literal():
            if self.options.enable_lints:
                check_docstring_summary(
                    _node_text(arena, toks[start].handle),
                    toks[start].abs_start,
                    toks[start].abs_end,
                    self.line_index_ptr[],
                    self.options.lint_config,
                    self.body,
                )
            return

        _ = self._synth_expr_slice(
            ctx, arena, toks, start, end, ExprDest.null(ExprContext.TOP_LEVEL_STMT)
        )

    def _record_imported_binding(
        mut self,
        mut ctx: ResolverContext,
        nm: String,
        type_id: TypeId,
        type_name: String,
        decl_id: DeclId,
        abs_offset: UInt32,
        length: UInt32,
        is_indet: Bool,
        is_ty: Bool,
        to_file_scope: Bool,
    ):
        if nm.byte_length() == 0 or nm == "_":
            return
        if to_file_scope:
            var sym = ctx.intern_sym(nm)
            self._set_file_sym(
                nm,
                LocalBinding(
                    name=sym,
                    name_str=nm,
                    type_id=type_id,
                    type_name=type_name,
                    decl_id=decl_id,
                    is_mut=False,
                    is_param=False,
                    is_comptime=True,
                    decl_offset=abs_offset,
                    decl_len=length,
                    scope_depth=UInt32(0),
                    is_indeterminate=is_indet,
                    is_type_value=is_ty,
                ),
            )
        else:
            self._bind_local(
                ctx,
                nm,
                type_id,
                type_name,
                decl_id=decl_id,
                is_comptime=True,
                is_indeterminate=is_indet,
                is_type_value=is_ty,
                abs_offset=abs_offset,
                length=length,
            )

    def _bind_local_import_tokens(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        start: Int,
        end: Int,
        to_file_scope: Bool = False,
    ):
        if start >= end:
            return
        if toks[start].kind == SyntaxKind.KW_IMPORT:
            var segs = _split_top_level_commas(toks, start + 1, end)
            for si in range(len(segs)):
                var s = segs[si][0]
                var e = segs[si][1]
                var as_i = _find_top_level_tok(toks, s, e, SyntaxKind.KW_AS)
                if as_i >= 0 and as_i + 1 < e and _is_ident_token_kind(toks[as_i + 1].kind):
                    var alias_nm = _strip_backticks(_node_text(arena, toks[as_i + 1].handle))
                    self._record_imported_binding(
                        ctx,
                        alias_nm,
                        TypeId.INVALID,
                        alias_nm,
                        DeclId.INVALID,
                        toks[as_i + 1].abs_start,
                        toks[as_i + 1].abs_end - toks[as_i + 1].abs_start,
                        True,
                        False,
                        to_file_scope,
                    )
                elif s < e and _is_ident_token_kind(toks[s].kind):
                    var nm = _strip_backticks(_node_text(arena, toks[s].handle))
                    self._record_imported_binding(
                        ctx,
                        nm,
                        TypeId.INVALID,
                        nm,
                        DeclId.INVALID,
                        toks[s].abs_start,
                        toks[s].abs_end - toks[s].abs_start,
                        True,
                        False,
                        to_file_scope,
                    )
            return

        # `from [.][mod.path] import a, b as c` or `from mod import (\n a,\n b\n)` or `from mod import *`
        var imp_i = _find_top_level_tok(toks, start + 1, end, SyntaxKind.KW_IMPORT)
        if imp_i < 0:
            return
        var dot_count = 0
        var mp_i = start + 1
        while mp_i < imp_i and toks[mp_i].kind == SyntaxKind.DOT:
            dot_count += 1
            mp_i += 1
        var rel_mod = String("")
        for mi in range(mp_i, imp_i):
            rel_mod += _node_text(arena, toks[mi].handle)
        var target_mod = _resolve_relative_module_name(
            self.tables_ptr[].scope.name, self.tables_ptr[].scope.package_name, self.tables_ptr[].scope.is_package, dot_count, rel_mod
        )

        # Unwrap optional `(` ... `)` around multiline import items.
        var list_s = imp_i + 1
        var list_e = end
        if list_s < list_e and toks[list_s].kind == SyntaxKind.L_PAREN:
            list_s += 1
        if list_e > list_s and toks[list_e - 1].kind == SyntaxKind.R_PAREN:
            list_e -= 1

        var segs = _split_top_level_commas(toks, list_s, list_e)
        for si in range(len(segs)):
            var s = segs[si][0]
            var e = segs[si][1]
            if s >= e:
                continue
            # Wildcard `from mod import *`.
            if toks[s].kind == SyntaxKind.STAR:
                if target_mod.byte_length() > 0:
                    var wres = lookup_module_wildcard_exports(ctx, target_mod)
                    if wres.is_known():
                        var wsyms = wres.value.value().copy()
                        for wi in range(len(wsyms)):
                            var h0 = wsyms[wi].copy()
                            var nm = ctx.state.sym_interner.resolve(h0.name)
                            if nm.byte_length() == 0 or nm.as_bytes()[0] == UInt8(ord("_")):
                                continue
                            var is_ty = (
                                h0.decl_kind == CoreDeclKind.STRUCT.code
                                or h0.decl_kind == CoreDeclKind.TRAIT.code
                                or h0.decl_kind == CoreDeclKind.ENUM.code
                                or h0.decl_kind == CoreDeclKind.UNION.code
                                or h0.decl_kind == CoreDeclKind.ALIAS.code
                            )
                            var ty = _intern_type_for_name(self.body, nm, h0.decl_id)
                            self._record_imported_binding(
                                ctx, nm, ty, nm, h0.decl_id, toks[s].abs_start, UInt32(1), False, is_ty, to_file_scope
                            )
                continue

            var as_i = _find_top_level_tok(toks, s, e, SyntaxKind.KW_AS)
            var orig_tok = toks[s].copy()
            var bind_tok = toks[as_i + 1].copy() if (as_i >= 0 and as_i + 1 < e) else orig_tok.copy()
            if not _is_ident_token_kind(bind_tok.kind):
                continue
            var orig_nm = _strip_backticks(_node_text(arena, orig_tok.handle))
            var bind_nm = _strip_backticks(_node_text(arena, bind_tok.handle))
            var found_sym: Optional[ResolvedSymbol] = None
            if (
                to_file_scope
                and self.tables_ptr[].scope.name == self.tables_ptr[].mod_name
            ):
                var bsym = ctx.intern_sym(bind_nm)
                if case .some(hits) = self.tables_ptr[].scope.lookup_local(bsym):
                    if len(hits) > 0:
                        found_sym = Optional(hits[0].copy())
            if not found_sym and target_mod.byte_length() > 0:
                var eres = resolve_export_in_module(ctx, target_mod, orig_nm)
                if eres.is_known() and len(eres.value.value()) > 0:
                    found_sym = Optional(eres.value.value()[0].copy())
            if case .some(ref h0) = found_sym:
                var is_ty = (
                    h0.decl_kind == CoreDeclKind.STRUCT.code
                    or h0.decl_kind == CoreDeclKind.TRAIT.code
                    or h0.decl_kind == CoreDeclKind.ENUM.code
                    or h0.decl_kind == CoreDeclKind.UNION.code
                    or h0.decl_kind == CoreDeclKind.ALIAS.code
                )
                var ty = _intern_type_for_name(self.body, bind_nm, h0.decl_id)
                self._record_imported_binding(
                    ctx,
                    bind_nm,
                    ty,
                    bind_nm,
                    h0.decl_id,
                    bind_tok.abs_start,
                    bind_tok.abs_end - bind_tok.abs_start,
                    False,
                    is_ty,
                    to_file_scope,
                )
            else:
                # Module unresolved or missing export (already diagnosed by `resolve`).
                # Mark as indeterminate so downstream uses don't cascade duplicate E_UNKNOWN_DECL.
                self._record_imported_binding(
                    ctx,
                    bind_nm,
                    TypeId.INVALID,
                    bind_nm,
                    DeclId.INVALID,
                    bind_tok.abs_start,
                    bind_tok.abs_end - bind_tok.abs_start,
                    True,
                    False,
                    to_file_scope,
                )

    # ===-------------------------------------------------------------------===#
    # Node / block traversal (incl. skipped bodies, compound stmts, decls)
    # ===-------------------------------------------------------------------===#

    def _check_block_or_skipped(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        blk_handle: GreenHandle,
        blk_abs: UInt32,
    ):
        if not blk_handle.is_node():
            return
        var n = arena.node_child_count(blk_handle)
        if n == 1:
            var only = arena.node_child_at(blk_handle, 0)
            if arena.child_kind(only) == SyntaxKind.TOK_SKIPPED_BODY:
                # Lazily reparse skipped body slice in `PARSE_FULL` mode preserving `blk_abs`.
                var body_text = arena.token_text(only)
                var reparsed = parse_source(body_text, PARSE_FULL)
                self._check_node_children(
                    ctx, reparsed.arena[], reparsed.root, blk_abs
                )
                return
        self._check_node_children(ctx, arena, blk_handle, blk_abs)

    def _check_node_children(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        parent: GreenHandle,
        parent_abs: UInt32,
    ):
        var n = arena.node_child_count(parent)
        # Pre-bind order-independent `comptime` / `alias` declarations in this block.
        var scan_off = parent_abs
        for i in range(n):
            var ch = arena.node_child_at(parent, i)
            var tlen = arena.child_text_len(ch)
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.DECL_COMPTIME or ck == SyntaxKind.DECL_ALIAS:
                var hdr_opt = _find_child(arena, ch, SyntaxKind.HEADER)
                if case .some(hp) = hdr_opt:
                    var htoks = _collect_non_trivia(arena, hp[0], scan_off + hp[1])
                    if len(htoks) >= 2 and _is_ident_token_kind(htoks[1].kind):
                        var cname = _strip_backticks(_node_text(arena, htoks[1].handle))
                        if cname.byte_length() > 0 and cname != "_":
                            var already_here = False
                            if len(self.scopes) > 0:
                                if cname in self.scopes[len(self.scopes) - 1].names:
                                    already_here = True
                            if not already_here:
                                self._bind_local(
                                    ctx,
                                    cname,
                                    TypeId.INVALID,
                                    String(""),
                                    is_comptime=True,
                                    abs_offset=htoks[1].abs_start,
                                    length=htoks[1].abs_end - htoks[1].abs_start,
                                    is_indeterminate=True,
                                )
            elif ck == SyntaxKind.DECL_VAR:
                var dhdr_v = _find_child(arena, ch, SyntaxKind.HEADER)
                if case .some(dvp) = dhdr_v:
                    var vtoks = _collect_non_trivia(arena, dvp[0], scan_off + dvp[1])
                    if len(vtoks) >= 2 and _is_ident_token_kind(vtoks[1].kind):
                        var vname = _strip_backticks(_node_text(arena, vtoks[1].handle))
                        if vname.byte_length() > 0 and vname != "_":
                            self._forward_var_names.add(vname)
            scan_off += tlen
        var off = parent_abs
        var i = 0
        var pending_allow_legacy = False
        while i < n:
            if self.stop_for_completion:
                return
            var ch = arena.node_child_at(parent, i)
            var tlen = arena.child_text_len(ch)
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.COMPOUND_STMT or ck == SyntaxKind.DECL_COMPTIME:
                var lead_info = _compound_lead_keyword(arena, ch, off)
                var lead_kw = lead_info[0]
                var lead_ct = lead_info[1]
                if lead_kw == SyntaxKind.KW_IF:
                    var arm_nodes = List[GreenHandle]()
                    var arm_offs = List[UInt32]()
                    arm_nodes.append(ch)
                    arm_offs.append(off)
                    var has_else = False
                    var next_off = off + tlen
                    var j = i + 1
                    while j < n:
                        var nch = arena.node_child_at(parent, j)
                        var nlen = arena.child_text_len(nch)
                        var nck = arena.child_kind(nch)
                        if nck == SyntaxKind.TRIVIA_GROUP:
                            next_off += nlen
                            j += 1
                            continue
                        if nck == SyntaxKind.COMPOUND_STMT:
                            var nkw = _compound_lead_keyword(arena, nch, next_off)[0]
                            if nkw == SyntaxKind.KW_ELIF:
                                arm_nodes.append(nch)
                                arm_offs.append(next_off)
                                next_off += nlen
                                j += 1
                                continue
                            if nkw == SyntaxKind.KW_ELSE:
                                arm_nodes.append(nch)
                                arm_offs.append(next_off)
                                has_else = True
                                next_off += nlen
                                j += 1
                                break
                        break
                    self._check_if_chain(ctx, arena, arm_nodes, arm_offs, lead_ct, has_else)
                    off = next_off
                    i = j
                    continue
                if lead_kw == SyntaxKind.KW_TRY:
                    var arm_nodes = List[GreenHandle]()
                    var arm_offs = List[UInt32]()
                    arm_nodes.append(ch)
                    arm_offs.append(off)
                    var next_off = off + tlen
                    var j = i + 1
                    while j < n:
                        var nch = arena.node_child_at(parent, j)
                        var nlen = arena.child_text_len(nch)
                        var nck = arena.child_kind(nch)
                        if nck == SyntaxKind.TRIVIA_GROUP:
                            next_off += nlen
                            j += 1
                            continue
                        if nck == SyntaxKind.COMPOUND_STMT:
                            var nkw = _compound_lead_keyword(arena, nch, next_off)[0]
                            if (
                                nkw == SyntaxKind.KW_EXCEPT
                                or nkw == SyntaxKind.KW_ELSE
                                or nkw == SyntaxKind.KW_FINALLY
                            ):
                                arm_nodes.append(nch)
                                arm_offs.append(next_off)
                                next_off += nlen
                                j += 1
                                if nkw == SyntaxKind.KW_FINALLY:
                                    break
                                continue
                        break
                    self._check_try_chain(ctx, arena, arm_nodes, arm_offs)
                    off = next_off
                    i = j
                    continue
                if lead_kw == SyntaxKind.KW_MATCH:
                    var sib_cases = List[GreenHandle]()
                    var sib_offs = List[UInt32]()
                    var has_indented_cases = False
                    var mblk_opt = _find_child(arena, ch, SyntaxKind.BLOCK)
                    if case .some(mbp) = mblk_opt:
                        var mboff = off + mbp[1]
                        for mci in range(arena.node_child_count(mbp[0])):
                            var mch = arena.node_child_at(mbp[0], mci)
                            if arena.child_kind(mch) == SyntaxKind.COMPOUND_STMT:
                                if _compound_lead_keyword(arena, mch, mboff)[0] == SyntaxKind.KW_CASE:
                                    has_indented_cases = True
                                    break
                            mboff += arena.child_text_len(mch)
                    var next_off = off + tlen
                    var j = i + 1
                    if not has_indented_cases:
                        while j < n:
                            var nch = arena.node_child_at(parent, j)
                            var nlen = arena.child_text_len(nch)
                            var nck = arena.child_kind(nch)
                            if nck == SyntaxKind.TRIVIA_GROUP:
                                next_off += nlen
                                j += 1
                                continue
                            if nck == SyntaxKind.COMPOUND_STMT:
                                var nkw = _compound_lead_keyword(arena, nch, next_off)[0]
                                if nkw == SyntaxKind.KW_CASE:
                                    sib_cases.append(nch)
                                    sib_offs.append(next_off)
                                    next_off += nlen
                                    j += 1
                                    continue
                            break
                    self._check_match_stmt(ctx, arena, ch, off, sib_cases, sib_offs)
                    off = next_off
                    i = j
                    continue
            if ck == SyntaxKind.TRIVIA_GROUP:
                self._check_item_node(ctx, arena, ch, off)
                off += tlen
                i += 1
                continue
            if ck == SyntaxKind.DECORATOR:
                if "__allow_legacy_any_origin_fields" in _node_text(arena, ch):
                    pending_allow_legacy = True
                off += tlen
                i += 1
                continue
            var prev_pend_allow = self._cur_field_allow_legacy_any_origin
            if ck == SyntaxKind.DECL_VAR and pending_allow_legacy:
                self._cur_field_allow_legacy_any_origin = True
            pending_allow_legacy = False
            self._check_item_node(ctx, arena, ch, off)
            self._cur_field_allow_legacy_any_origin = prev_pend_allow
            off += tlen
            i += 1

    def _check_item_node(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        node: GreenHandle,
        abs_off: UInt32,
    ):
        if not node.is_node():
            return
        var k = arena.child_kind(node)
        if k == SyntaxKind.TRIVIA_GROUP or k == SyntaxKind.DECORATOR:
            return
        if k == SyntaxKind.MODULE or k == SyntaxKind.BLOCK:
            self._check_node_children(ctx, arena, node, abs_off)
            return

        if case .some(cursor) = self.options.completion_cursor_offset:
            if abs_off > cursor:
                self._snapshot_completion(ExprDest.null())
                return

        if k == SyntaxKind.STMT_LINE:
            var toks = _collect_non_trivia(arena, node, abs_off)
            var stmts = _split_semicolons(toks)
            for si in range(len(stmts)):
                if self.stop_for_completion:
                    return
                self._check_single_stmt(
                    ctx, arena, toks, stmts[si][0], stmts[si][1]
                )
            return

        if k == SyntaxKind.IMPORT_STMT:
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            if case .some(hp) = hdr_opt:
                var toks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
                if len(toks) > 0:
                    self._bind_local_import_tokens(ctx, arena, toks, 0, len(toks))
            return

        if k == SyntaxKind.DECL_VAR or k == SyntaxKind.DECL_ALIAS or k == SyntaxKind.DECL_COMPTIME:
            var prev_allow_legacy = self._cur_field_allow_legacy_any_origin
            if k == SyntaxKind.DECL_VAR and _has_decorator_substr(
                arena, node, "__allow_legacy_any_origin_fields"
            ):
                self._cur_field_allow_legacy_any_origin = True
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            if case .some(hp) = hdr_opt:
                var toks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
                var stmts = _split_semicolons(toks)
                for si in range(len(stmts)):
                    if self.stop_for_completion:
                        self._cur_field_allow_legacy_any_origin = prev_allow_legacy
                        return
                    self._check_single_stmt(
                        ctx, arena, toks, stmts[si][0], stmts[si][1]
                    )
            self._cur_field_allow_legacy_any_origin = prev_allow_legacy
            return

        if k == SyntaxKind.DECL_FUNC:
            self._check_fn_decl(ctx, arena, node, abs_off)
            return

        if (
            k == SyntaxKind.DECL_STRUCT
            or k == SyntaxKind.DECL_TRAIT
            or k == SyntaxKind.DECL_ENUM
            or k == SyntaxKind.DECL_UNION
            or k == SyntaxKind.DECL_EXTENSION
        ):
            self._check_type_decl(ctx, arena, node, abs_off, k)
            return

        if k == SyntaxKind.COMPOUND_STMT:
            self._check_compound_stmt(ctx, arena, node, abs_off)
            return

    def _is_at_body_root(self) -> Bool:
        if len(self.fn_stack) > 1:
            return False
        if len(self.fn_stack) == 1:
            return True
        return len(self.type_stack) == 0

    def _check_if_chain(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        arm_nodes: List[GreenHandle],
        arm_offsets: List[UInt32],
        is_comptime: Bool,
        has_else: Bool,
    ):
        """Lower an `if`/`elif`/`else` chain into ONE `HLCF_RUNTIME_IF` / `HLCF_COMPTIME_IF` op with contiguous child regions."""
        if len(arm_nodes) == 0:
            return
        var op_k = CoreOpKind.HLCF_COMPTIME_IF if is_comptime else CoreOpKind.HLCF_RUNTIME_IF
        var chain_start = arm_offsets[0]
        var last_idx = len(arm_nodes) - 1
        var chain_end = arm_offsets[last_idx] + arena.child_text_len(arm_nodes[last_idx])

        # Evaluate the leading `if` condition inside the header block before branching.
        var cond_ops = List[ValueId]()
        var first_skip_dead_ct = False
        var first_ct_indet = False
        var first_hdr_opt = _find_child(arena, arm_nodes[0], SyntaxKind.HEADER)
        if case .some(fhp) = first_hdr_opt:
            var ftoks = _collect_non_trivia(arena, fhp[0], arm_offsets[0] + fhp[1])
            if len(ftoks) > 0:
                var fk0 = ftoks[0].kind
                var f_is_ct = fk0 == SyntaxKind.KW_COMPTIME
                var fkw_i = 1 if (f_is_ct and len(ftoks) > 1) else 0
                var fcol_i = _find_top_level_tok(ftoks, fkw_i, len(ftoks), SyntaxKind.COLON)
                var fcond_e = fcol_i if fcol_i >= 0 else len(ftoks)
                var fcond_dest = (
                    ExprContext.COMPTIME_IF_CONDITION
                    if f_is_ct
                    else ExprContext.BOOL_CONDITION
                )
                if f_is_ct and fkw_i + 1 < fcond_e and ftoks[fkw_i + 1].kind != SyntaxKind.KW_CASE:
                    var ctv = self._eval_const_bool(ctx, arena, ftoks, fkw_i + 1, fcond_e)
                    if case .some(taken) = ctv:
                        if not taken:
                            first_skip_dead_ct = True
                    else:
                        first_ct_indet = True
                elif f_is_ct:
                    first_ct_indet = True
                if fkw_i + 1 < fcond_e and ftoks[fkw_i + 1].kind != SyntaxKind.KW_CASE:
                    var cv = self._synth_expr_slice(
                        ctx, arena, ftoks, fkw_i + 1, fcond_e, ExprDest.null(fcond_dest)
                    )
                    if cv.value_id.is_valid():
                        cond_ops.append(cv.value_id)

        var needs_empty_else = (not has_else) and (len(arm_nodes) > 1)
        var total_regs = len(arm_nodes) + (1 if needs_empty_else else 0)
        var regs = List[RegionId](capacity=total_regs)
        for _ in range(total_regs):
            regs.append(self.body.ir.new_region(parent_decl=self.body.fn_decl_id))

        _ = self._emit_body_op(
            self.cur_block,
            CoreOp.make(op_k, span_start=chain_start, span_end=chain_end),
            cond_ops,
            List[TypeId](),
            regs,
        )

        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        var prev_ct = self.in_comptime_branch

        for ai in range(len(arm_nodes)):
            var arm_reg = regs[ai]
            var arm_blk = self.body.ir.new_block(arm_reg)
            self.cur_region = arm_reg
            self.cur_block = arm_blk
            self.in_comptime_branch = prev_ct
            var node = arm_nodes[ai]
            var abs_off = arm_offsets[ai]
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            var blk_opt = _find_child(arena, node, SyntaxKind.BLOCK)
            if not hdr_opt:
                continue
            var hdr = hdr_opt.value()[0]
            var hdr_abs = abs_off + hdr_opt.value()[1]
            var toks = _collect_non_trivia(arena, hdr, hdr_abs)
            if len(toks) == 0:
                continue
            var k0 = toks[0].kind
            var arm_ct = k0 == SyntaxKind.KW_COMPTIME
            var kw_idx = 1 if (arm_ct and len(toks) > 1) else 0
            var kw = toks[kw_idx].kind
            var colon_i = _find_top_level_tok(toks, kw_idx, len(toks), SyntaxKind.COLON)
            var cond_end = colon_i if colon_i >= 0 else len(toks)
            var prev_if_imm_pats = self._imm_pattern_names.copy()
            self._push_scope()
            var skip_body = False
            if kw == SyntaxKind.KW_IF or kw == SyntaxKind.KW_ELIF:
                var cond_dest_kind = (
                    ExprContext.COMPTIME_IF_CONDITION
                    if arm_ct
                    else ExprContext.BOOL_CONDITION
                )
                if ai == 0:
                    skip_body = first_skip_dead_ct
                    if first_ct_indet:
                        self.in_comptime_branch = True
                        self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                    # Bind any `if case pat = expr` clauses on the first arm.
                    if kw_idx + 1 < cond_end and toks[kw_idx + 1].kind == SyntaxKind.KW_CASE:
                        var ceq = _find_top_level_tok(toks, kw_idx + 2, cond_end, SyntaxKind.EQUAL)
                        if ceq > kw_idx + 2:
                            if ceq + 1 < cond_end:
                                _ = self._synth_expr_slice(
                                    ctx, arena, toks, ceq + 1, cond_end, ExprDest.null(cond_dest_kind)
                                )
                            self._bind_pattern_names(
                                ctx, arena, toks, kw_idx + 2, ceq, TypeId.INVALID, String(""), DeclId.INVALID, is_mut=False, is_indet=True
                            )
                            if len(self.scopes) > 0:
                                for entry in self.scopes[len(self.scopes) - 1].names.items():
                                    self._imm_pattern_names.add(entry.key)
                else:
                    if arm_ct:
                        if kw_idx + 1 < cond_end and toks[kw_idx + 1].kind != SyntaxKind.KW_CASE:
                            var ctv = self._eval_const_bool(ctx, arena, toks, kw_idx + 1, cond_end)
                            if case .some(taken) = ctv:
                                if not taken:
                                    skip_body = True
                            else:
                                self.in_comptime_branch = True
                                self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                        else:
                            self.in_comptime_branch = True
                            self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                    var c_start = kw_idx + 1
                    var c_depth = 0
                    var clauses = List[Tuple[Int, Int]]()
                    for ci in range(kw_idx + 1, cond_end):
                        var ck = toks[ci].kind
                        if ck.is_open_delim():
                            c_depth += 1
                        elif ck.is_close_delim() and c_depth > 0:
                            c_depth -= 1
                        elif ck == SyntaxKind.SEMI and c_depth == 0:
                            if ci > c_start:
                                clauses.append((c_start, ci))
                            c_start = ci + 1
                    if c_start < cond_end:
                        clauses.append((c_start, cond_end))
                    for cli in range(len(clauses)):
                        var cs = clauses[cli][0]
                        var ce = clauses[cli][1]
                        if cs >= ce:
                            continue
                        if toks[cs].kind == SyntaxKind.KW_CASE:
                            var ceq = _find_top_level_tok(toks, cs + 1, ce, SyntaxKind.EQUAL)
                            if ceq > cs + 1:
                                if ceq + 1 < ce:
                                    _ = self._synth_expr_slice(
                                        ctx, arena, toks, ceq + 1, ce, ExprDest.null(cond_dest_kind)
                                    )
                                self._bind_pattern_names(
                                    ctx, arena, toks, cs + 1, ceq, TypeId.INVALID, String(""), DeclId.INVALID, is_mut=False, is_indet=True
                                )
                                if len(self.scopes) > 0:
                                    for entry in self.scopes[len(self.scopes) - 1].names.items():
                                        self._imm_pattern_names.add(entry.key)
                                continue
                        _ = self._synth_expr_slice(
                            ctx, arena, toks, cs, ce, ExprDest.null(cond_dest_kind)
                        )
            if not skip_body:
                if colon_i >= 0 and colon_i + 1 < len(toks):
                    self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
                if case .some(bp) = blk_opt:
                    self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            self._pop_scope()
            self._imm_pattern_names = prev_if_imm_pats^

        if needs_empty_else:
            _ = self.body.ir.new_block(regs[len(arm_nodes)])

        self.in_comptime_branch = prev_ct
        self.cur_block = prev_blk
        self.cur_region = prev_reg

    def _check_try_chain(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        arm_nodes: List[GreenHandle],
        arm_offsets: List[UInt32],
    ):
        """Lower `try`/`except`/`else`/`finally` into ONE `HLCF_TRY` op with contiguous child regions."""
        if len(arm_nodes) == 0:
            return
        var chain_start = arm_offsets[0]
        var last_idx = len(arm_nodes) - 1
        var chain_end = arm_offsets[last_idx] + arena.child_text_len(arm_nodes[last_idx])
        var try_flags = UInt8(0)
        if case .some(lhp) = _find_child(arena, arm_nodes[last_idx], SyntaxKind.HEADER):
            var ltoks = _collect_non_trivia(arena, lhp[0], arm_offsets[last_idx] + lhp[1])
            if len(ltoks) > 0 and ltoks[0].kind == SyntaxKind.KW_FINALLY:
                try_flags |= LIFE_FLAG_TRY_HAS_FINALLY
        var regs = List[RegionId](capacity=len(arm_nodes))
        for _ in range(len(arm_nodes)):
            regs.append(self.body.ir.new_region(parent_decl=self.body.fn_decl_id))
        _ = self._emit_body_op(
            self.cur_block,
            CoreOp.make(
                CoreOpKind.HLCF_TRY,
                span_start=chain_start,
                span_end=chain_end,
                flags=try_flags,
            ),
            List[ValueId](),
            List[TypeId](),
            regs,
        )
        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        for ai in range(len(arm_nodes)):
            var arm_reg = regs[ai]
            var arm_blk = self.body.ir.new_block(arm_reg)
            self.cur_region = arm_reg
            self.cur_block = arm_blk
            var node = arm_nodes[ai]
            var abs_off = arm_offsets[ai]
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            var blk_opt = _find_child(arena, node, SyntaxKind.BLOCK)
            if not hdr_opt:
                continue
            var toks = _collect_non_trivia(arena, hdr_opt.value()[0], abs_off + hdr_opt.value()[1])
            if len(toks) == 0:
                continue
            var kw = toks[0].kind
            var colon_i = _find_top_level_tok(toks, 0, len(toks), SyntaxKind.COLON)
            var cond_end = colon_i if colon_i >= 0 else len(toks)
            if kw == SyntaxKind.KW_TRY:
                if len(self.fn_stack) > 0:
                    self.fn_stack[len(self.fn_stack) - 1].try_depth += 1
                if colon_i >= 0 and colon_i + 1 < len(toks):
                    self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
                if case .some(bp) = blk_opt:
                    self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
                if len(self.fn_stack) > 0:
                    self.fn_stack[len(self.fn_stack) - 1].try_depth -= 1
            elif kw == SyntaxKind.KW_EXCEPT:
                self._push_scope()
                var as_i = _find_top_level_tok(toks, 1, cond_end, SyntaxKind.KW_AS)
                if as_i >= 0 and as_i + 1 < cond_end and _is_ident_token_kind(toks[as_i + 1].kind):
                    var ename = _node_text(arena, toks[as_i + 1].handle)
                    var ety = _intern_type_for_name(self.body, String("Error"))
                    self._bind_local(
                        ctx, ename, ety, String("Error"), abs_offset=toks[as_i + 1].abs_start, length=toks[as_i + 1].abs_end - toks[as_i + 1].abs_start, is_indeterminate=True
                    )
                elif 1 < cond_end and _is_ident_token_kind(toks[1].kind):
                    var ename = _node_text(arena, toks[1].handle)
                    var ety = _intern_type_for_name(self.body, String("Error"))
                    self._bind_local(
                        ctx, ename, ety, String("Error"), abs_offset=toks[1].abs_start, length=toks[1].abs_end - toks[1].abs_start, is_indeterminate=True
                    )
                if len(self.fn_stack) > 0:
                    self.fn_stack[len(self.fn_stack) - 1].except_depth += 1
                if colon_i >= 0 and colon_i + 1 < len(toks):
                    self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
                if case .some(bp) = blk_opt:
                    self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
                if len(self.fn_stack) > 0:
                    self.fn_stack[len(self.fn_stack) - 1].except_depth -= 1
                self._pop_scope()
            else:
                if colon_i >= 0 and colon_i + 1 < len(toks):
                    self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
                if case .some(bp) = blk_opt:
                    self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
        self.cur_block = prev_blk
        self.cur_region = prev_reg

    def _build_pattern_space_hint(
        self,
        type_name: String,
        mut nodes: List[BodyPatternSpaceHint],
        depth: Int = 0,
    ) -> Tuple[Int, Bool]:
        """Build a flat `BodyPatternSpaceHint` subgraph for `type_name`.

        Returns `(root_node_idx, is_indeterminate)`.
        """
        if depth > 6:
            var idx = len(nodes)
            nodes.append(BodyPatternSpaceHint(BODY_PSPACE_TOO_COMPLEX, type_name, False))
            return (idx, True)
        var clean = _strip_outer_parens(type_name)
        var base = _strip_type_params(clean)
        if base.byte_length() == 0:
            var idx = len(nodes)
            nodes.append(BodyPatternSpaceHint(BODY_PSPACE_OPEN_CTORS, String(""), False))
            return (idx, True)
        if base == "Bool":
            var node = BodyPatternSpaceHint(BODY_PSPACE_BOOL, String("Bool"), True)
            node.case_names.append(String("False"))
            node.case_names.append(String("True"))
            var idx = len(nodes)
            nodes.append(node^)
            return (idx, False)
        if base == "Optional" or base == "OptionalReg":
            var node = BodyPatternSpaceHint(BODY_PSPACE_UNION, clean, True)
            node.case_names.append(String("none"))
            node.payload_arities.append(0)
            node.case_names.append(String("some"))
            node.payload_arities.append(1)
            var idx = len(nodes)
            nodes.append(node^)
            return (idx, False)
        if base == "Tuple":
            var args = _split_type_args_str(clean)
            if len(args) > 0 and len(args) <= 8:
                var child_idxs = List[Int]()
                var any_indet = False
                for ai in range(len(args)):
                    var sub = self._build_pattern_space_hint(args[ai], nodes, depth + 1)
                    child_idxs.append(sub[0])
                    if sub[1]:
                        any_indet = True
                if not any_indet:
                    var node = BodyPatternSpaceHint(BODY_PSPACE_TUPLE, clean, True)
                    node.children = child_idxs^
                    var idx = len(nodes)
                    nodes.append(node^)
                    return (idx, False)
            var idx = len(nodes)
            nodes.append(BodyPatternSpaceHint(BODY_PSPACE_OPEN_CTORS, clean, False))
            return (idx, True)
        var ei_opt: Optional[_EnumOrUnionInfo] = None
        if len(self._overlay_enum_infos) > 0:
            if case .some(ref ei_ov) = self._overlay_enum_infos.find(base):
                ei_opt = Optional(ei_ov.copy())
        if not ei_opt:
            if case .some(ref ei_tb) = self.tables_ptr[].enum_infos.find(base):
                ei_opt = Optional(ei_tb.copy())
        if case .some(ref einfo) = ei_opt:
            if not einfo.is_exhaustive or len(einfo.variants) == 0:
                var idx = len(nodes)
                nodes.append(BodyPatternSpaceHint(BODY_PSPACE_OPEN_CTORS, base, False))
                return (idx, False)
            var kind = BODY_PSPACE_UNION if einfo.is_union else BODY_PSPACE_ENUM
            var node = BodyPatternSpaceHint(kind, base, True)
            for vi in range(len(einfo.variants)):
                node.case_names.append(einfo.variants[vi])
                if einfo.is_union:
                    var ar = einfo.variant_arities[vi] if vi < len(einfo.variant_arities) else 0
                    node.payload_arities.append(ar)
            var idx = len(nodes)
            nodes.append(node^)
            return (idx, False)
        var sli_opt: Optional[_StructLifeInfo] = None
        if len(self._overlay_struct_life_infos) > 0:
            if case .some(ref sli_ov) = self._overlay_struct_life_infos.find(base):
                sli_opt = Optional(sli_ov.copy())
        if not sli_opt:
            if case .some(ref sli_tb) = self.tables_ptr[].local_struct_life_infos.find(base):
                sli_opt = Optional(sli_tb.copy())
        if case .some(ref sli) = sli_opt:
            if len(sli.fields) > 0 and len(sli.fields) <= 8:
                var fnames = List[String]()
                var child_idxs = List[Int]()
                var all_finite = True
                for fi in range(len(sli.fields)):
                    var ftn = sli.fields[fi][1]
                    var sub = self._build_pattern_space_hint(ftn, nodes, depth + 1)
                    if sub[1] or nodes[sub[0]].kind == BODY_PSPACE_LITERAL_SET or nodes[sub[0]].kind == BODY_PSPACE_OPEN_CTORS:
                        all_finite = False
                        break
                    fnames.append(sli.fields[fi][0])
                    child_idxs.append(sub[0])
                if all_finite:
                    var node = BodyPatternSpaceHint(BODY_PSPACE_STRUCT, base, True)
                    node.field_names = fnames^
                    node.children = child_idxs^
                    var idx = len(nodes)
                    nodes.append(node^)
                    return (idx, False)
        if _is_concrete_scalar_type_name(base) or base == "String" or base == "StaticString":
            var idx = len(nodes)
            nodes.append(BodyPatternSpaceHint(BODY_PSPACE_LITERAL_SET, base, False))
            return (idx, False)
        var idx = len(nodes)
        nodes.append(BodyPatternSpaceHint(BODY_PSPACE_OPEN_CTORS, clean, False))
        return (idx, True)

    def _check_match_stmt(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        match_node: GreenHandle,
        match_abs: UInt32,
        sibling_cases: List[GreenHandle],
        sibling_offsets: List[UInt32],
    ):
        """Lower a `match` / `comptime match` statement and record `BodyMatchInfo`."""
        var hdr_opt = _find_child(arena, match_node, SyntaxKind.HEADER)
        var blk_opt = _find_child(arena, match_node, SyntaxKind.BLOCK)
        if not hdr_opt:
            return
        var hdr = hdr_opt.value()[0]
        var hdr_abs = match_abs + hdr_opt.value()[1]
        var toks = _collect_non_trivia(arena, hdr, hdr_abs)
        if len(toks) == 0:
            return
        var is_comptime = toks[0].kind == SyntaxKind.KW_COMPTIME
        var kw_idx = 1 if (is_comptime and len(toks) > 1) else 0
        var colon_i = _find_top_level_tok(toks, kw_idx, len(toks), SyntaxKind.COLON)
        var cond_end = colon_i if colon_i >= 0 else len(toks)

        # Synthesize subject(s) in the enclosing block before branching to case arms.
        var space_nodes = List[BodyPatternSpaceHint]()
        var space_root = 0
        var subject_type_name = String("")
        var subject_decl_id = DeclId.INVALID
        var subject_indet = True
        var subj_segs = _split_top_level_commas(toks, kw_idx + 1, cond_end)
        if len(subj_segs) > 1:
            var child_idxs = List[Int]()
            var any_indet = False
            var combined = String("Tuple[")
            for si in range(len(subj_segs)):
                if subj_segs[si][0] >= subj_segs[si][1]:
                    continue
                var sv = self._synth_expr_slice(
                    ctx, arena, toks, subj_segs[si][0], subj_segs[si][1], ExprDest.null(ExprContext.MATCH_SUBJECT)
                )
                if si > 0:
                    combined += ", "
                combined += sv.type_name
                if sv.is_indeterminate or sv.is_error or sv.type_name.byte_length() == 0:
                    any_indet = True
                else:
                    var sub = self._build_pattern_space_hint(sv.type_name, space_nodes)
                    child_idxs.append(sub[0])
                    if sub[1]:
                        any_indet = True
            combined += "]"
            subject_type_name = combined
            if not any_indet and len(child_idxs) > 0:
                var tnode = BodyPatternSpaceHint(BODY_PSPACE_TUPLE, combined, True)
                tnode.children = child_idxs^
                space_root = len(space_nodes)
                space_nodes.append(tnode^)
                subject_indet = False
        elif kw_idx + 1 < cond_end:
            var sv = self._synth_expr_slice(
                ctx, arena, toks, kw_idx + 1, cond_end, ExprDest.null(ExprContext.MATCH_SUBJECT)
            )
            subject_type_name = sv.type_name
            subject_decl_id = sv.decl_id
            if not sv.is_indeterminate and not sv.is_error and sv.type_name.byte_length() > 0:
                var sp = self._build_pattern_space_hint(sv.type_name, space_nodes)
                space_root = sp[0]
                subject_indet = sp[1]

        # Collect case nodes either from match's indented BLOCK or sibling `case` nodes.
        var case_nodes = List[GreenHandle]()
        var case_offsets = List[UInt32]()
        if case .some(bp) = blk_opt:
            var blk = bp[0]
            var boff = match_abs + bp[1]
            for ci in range(arena.node_child_count(blk)):
                var cch = arena.node_child_at(blk, ci)
                var clen = arena.child_text_len(cch)
                if arena.child_kind(cch) == SyntaxKind.COMPOUND_STMT:
                    var chdr = _find_child(arena, cch, SyntaxKind.HEADER)
                    if case .some(chp) = chdr:
                        var ctoks = _collect_non_trivia(arena, chp[0], boff + chp[1])
                        if len(ctoks) > 0 and ctoks[0].kind == SyntaxKind.KW_CASE:
                            case_nodes.append(cch)
                            case_offsets.append(boff)
                boff += clen
        if len(case_nodes) == 0 and len(sibling_cases) > 0:
            for si in range(len(sibling_cases)):
                case_nodes.append(sibling_cases[si])
                case_offsets.append(sibling_offsets[si])

        # Check whether arms cover the match domain exhaustively so `cfg.mojo`
        # does not fabricate a bypass edge from `header_bb -> join_bb`.
        var has_unguarded_wildcard = False
        var covered_variants = List[String]()
        var subj_clean_base = _strip_type_params(_strip_outer_parens(subject_type_name))
        var has_known_einfo = False
        var known_einfo = _EnumOrUnionInfo(String(""))
        var found_ei_ov = False
        if len(self._overlay_enum_infos) > 0:
            if case .some(ref ei) = self._overlay_enum_infos.find(subj_clean_base):
                has_known_einfo = True
                known_einfo = ei.copy()
                found_ei_ov = True
        if not found_ei_ov:
            if case .some(ref ei) = self.tables_ptr[].enum_infos.find(subj_clean_base):
                has_known_einfo = True
                known_einfo = ei.copy()
        for ci in range(len(case_nodes)):
            var cnode_p = case_nodes[ci]
            var cabs_p = case_offsets[ci]
            var chdr_p = _find_child(arena, cnode_p, SyntaxKind.HEADER)
            if not chdr_p:
                continue
            var ctoks_p = _collect_non_trivia(arena, chdr_p.value()[0], cabs_p + chdr_p.value()[1])
            if len(ctoks_p) == 0:
                continue
            var ccol_p = _find_top_level_tok(ctoks_p, 0, len(ctoks_p), SyntaxKind.COLON)
            var cend_p = ccol_p if ccol_p >= 0 else len(ctoks_p)
            var guard_p = _find_top_level_tok(ctoks_p, 1, cend_p, SyntaxKind.KW_IF)
            if guard_p > 1:
                continue
            var pat_end_p = cend_p
            if pat_end_p == 2 and _node_text(arena, ctoks_p[1].handle) == "_":
                has_unguarded_wildcard = True
            var psegs_p = List[Tuple[Int, Int]]()
            var p_cur = 1
            var p_depth = 0
            for p_i in range(1, pat_end_p):
                var pk = ctoks_p[p_i].kind
                if pk.is_open_delim():
                    p_depth += 1
                elif pk.is_close_delim() and p_depth > 0:
                    p_depth -= 1
                elif pk == SyntaxKind.PIPE and p_depth == 0:
                    psegs_p.append((p_cur, p_i))
                    p_cur = p_i + 1
            if p_cur < pat_end_p:
                psegs_p.append((p_cur, pat_end_p))
            for psi in range(len(psegs_p)):
                var ps = psegs_p[psi][0]
                var pe = psegs_p[psi][1]
                if ps >= pe:
                    continue
                if ps + 1 == pe and _node_text(arena, ctoks_p[ps].handle) == "_":
                    has_unguarded_wildcard = True
                elif (
                    ctoks_p[ps].kind == SyntaxKind.DOT
                    and ps + 1 < pe
                    and (
                        _is_ident_token_kind(ctoks_p[ps + 1].kind)
                        or ctoks_p[ps + 1].kind == SyntaxKind.CALL_EXPR
                    )
                ):
                    var vn = String("")
                    if _is_ident_token_kind(ctoks_p[ps + 1].kind):
                        vn = _strip_backticks(_node_text(arena, ctoks_p[ps + 1].handle))
                    else:
                        var vkids = _collect_non_trivia(arena, ctoks_p[ps + 1].handle, ctoks_p[ps + 1].abs_start)
                        if len(vkids) > 0 and _is_ident_token_kind(vkids[0].kind):
                            vn = _strip_backticks(_node_text(arena, vkids[0].handle))
                    if vn.byte_length() > 0 and not _has_name(covered_variants, vn):
                        covered_variants.append(vn)
                elif (
                    ps + 2 < pe
                    and _is_ident_token_kind(ctoks_p[ps].kind)
                    and ctoks_p[ps + 1].kind == SyntaxKind.DOT
                    and (
                        _is_ident_token_kind(ctoks_p[ps + 2].kind)
                        or ctoks_p[ps + 2].kind == SyntaxKind.CALL_EXPR
                    )
                ):
                    var vn = String("")
                    if _is_ident_token_kind(ctoks_p[ps + 2].kind):
                        vn = _strip_backticks(_node_text(arena, ctoks_p[ps + 2].handle))
                    else:
                        var vkids = _collect_non_trivia(arena, ctoks_p[ps + 2].handle, ctoks_p[ps + 2].abs_start)
                        if len(vkids) > 0 and _is_ident_token_kind(vkids[0].kind):
                            vn = _strip_backticks(_node_text(arena, vkids[0].handle))
                    if vn.byte_length() > 0 and not _has_name(covered_variants, vn):
                        covered_variants.append(vn)
                elif (
                    ps + 1 == pe
                    and _is_ident_token_kind(ctoks_p[ps].kind)
                    and subj_clean_base == "Bool"
                ):
                    var vn = _node_text(arena, ctoks_p[ps].handle)
                    if vn == "True" or vn == "False":
                        if not _has_name(covered_variants, vn):
                            covered_variants.append(vn)
        var is_exhaustive_match = has_unguarded_wildcard or is_comptime
        if not is_exhaustive_match and len(case_nodes) >= 2:
            if subj_clean_base == "Bool":
                if _has_name(covered_variants, "True") and _has_name(covered_variants, "False"):
                    is_exhaustive_match = True
            elif subj_clean_base == "Optional" or subj_clean_base == "OptionalReg":
                if _has_name(covered_variants, "none") and _has_name(covered_variants, "some"):
                    is_exhaustive_match = True
            elif has_known_einfo and known_einfo.is_exhaustive and len(known_einfo.variants) > 0:
                var all_cov = True
                for vi in range(len(known_einfo.variants)):
                    if not _has_name(covered_variants, known_einfo.variants[vi]):
                        all_cov = False
                        break
                if all_cov:
                    is_exhaustive_match = True
            elif not has_known_einfo and subj_clean_base.byte_length() > 0:
                var s_decl = (
                    subject_decl_id
                    if subject_decl_id.is_valid()
                    else self._resolve_decl_for_alias_step(ctx, subj_clean_base)
                )
                if s_decl.is_valid():
                    var s_sig_idx = self._sig_idx(ctx, s_decl)
                    if self.sig_cache_ptr[].sig_entries[s_sig_idx].is_known() and (
                        self.sig_cache_ptr[].sig_entries[s_sig_idx].value.value().kind == CoreDeclKind.ENUM
                        or self.sig_cache_ptr[].sig_entries[s_sig_idx].value.value().kind == CoreDeclKind.UNION
                    ):
                        var vnames = List[String]()
                        var enum_exh = True
                        var s_lay_idx = self._layout_idx(ctx, s_decl)
                        if self.sig_cache_ptr[].layout_entries[s_lay_idx].is_known():
                            ref lay = self.sig_cache_ptr[].layout_entries[s_lay_idx].value.value()
                            for fi in range(len(lay.fields)):
                                if lay.fields[fi].name.byte_length() > 0:
                                    vnames.append(lay.fields[fi].name)
                        if len(vnames) == 0:
                            var s_fid = FileId.INVALID
                            var s_idx = -1
                            if case .some(ref sbind) = ctx.state._decl_bindings.find(s_decl):
                                s_fid = sbind.file_id
                                s_idx = Int(sbind.item_idx)
                            if s_fid.is_valid() and s_idx >= 0:
                                if case .some(ref sit) = ctx.state._item_trees.find(s_fid):
                                    if s_idx < len(sit.items):
                                        if case .some(ref sgt) = ctx.state._green_trees.find(s_fid):
                                            var blk_o = _find_child(
                                                sgt.arena[],
                                                sit.items[s_idx].node_handle,
                                                SyntaxKind.BLOCK,
                                            )
                                            if case .some(sbp) = blk_o:
                                                var sb = sbp[0]
                                                for bi in range(sgt.arena[].node_child_count(sb)):
                                                    var bch = sgt.arena[].node_child_at(sb, bi)
                                                    var bck = sgt.arena[].child_kind(bch)
                                                    if bck == SyntaxKind.STMT_LINE or bck == SyntaxKind.DECL_ALIAS or bck == SyntaxKind.DECL_COMPTIME:
                                                        var btoks = List[_FlatTok]()
                                                        _collect_leaf_non_trivia(sgt.arena[], bch, UInt32(0), btoks, True)
                                                        for bti in range(len(btoks)):
                                                            if (
                                                                _node_text(sgt.arena[], btoks[bti].handle) == "_enum_is_exhaustive"
                                                                and bti + 2 < len(btoks)
                                                                and btoks[bti + 1].kind == SyntaxKind.EQUAL
                                                                and _node_text(sgt.arena[], btoks[bti + 2].handle) == "False"
                                                            ):
                                                                enum_exh = False
                                                    elif bck == SyntaxKind.COMPOUND_STMT:
                                                        var chdr = _find_child(sgt.arena[], bch, SyntaxKind.HEADER)
                                                        if case .some(chp) = chdr:
                                                            var ctoks = _collect_non_trivia(sgt.arena[], chp[0], UInt32(0))
                                                            if len(ctoks) >= 2 and ctoks[0].kind == SyntaxKind.KW_CASE:
                                                                var vn = String("")
                                                                if _is_ident_token_kind(ctoks[1].kind):
                                                                    vn = _strip_backticks(_node_text(sgt.arena[], ctoks[1].handle))
                                                                elif ctoks[1].kind == SyntaxKind.CALL_EXPR:
                                                                    var vkids = _collect_non_trivia(sgt.arena[], ctoks[1].handle, UInt32(0))
                                                                    if len(vkids) > 0 and _is_ident_token_kind(vkids[0].kind):
                                                                        vn = _strip_backticks(_node_text(sgt.arena[], vkids[0].handle))
                                                                if vn.byte_length() > 0 and not _has_name(vnames, vn):
                                                                    vnames.append(vn)
                        if enum_exh and len(vnames) > 0:
                            var all_cov = True
                            for vi in range(len(vnames)):
                                if not _has_name(covered_variants, vnames[vi]):
                                    all_cov = False
                                    break
                            if all_cov:
                                is_exhaustive_match = True
        if (
            not is_exhaustive_match
            and subject_indet
            and len(case_nodes) >= 2
            and len(covered_variants) == len(case_nodes)
        ):
            is_exhaustive_match = True

        var regs = List[RegionId](capacity=len(case_nodes))
        var match_end = match_abs + arena.child_text_len(match_node)
        if len(case_nodes) > 0:
            var last_c = len(case_nodes) - 1
            var cand_end = case_offsets[last_c] + arena.child_text_len(case_nodes[last_c])
            if cand_end > match_end:
                match_end = cand_end
        if is_exhaustive_match and len(case_nodes) >= 2:
            var cur_if_blk = self.cur_block
            for ci in range(len(case_nodes) - 1):
                var then_r = self.body.ir.new_region(parent_decl=self.body.fn_decl_id)
                var else_r = self.body.ir.new_region(parent_decl=self.body.fn_decl_id)
                var if_regs = List[RegionId]()
                if_regs.append(then_r)
                if_regs.append(else_r)
                _ = self._emit_body_op(
                    cur_if_blk,
                    CoreOp.make(
                        CoreOpKind.HLCF_RUNTIME_IF,
                        span_start=match_abs,
                        span_end=match_end,
                    ),
                    List[ValueId](),
                    List[TypeId](),
                    if_regs,
                )
                regs.append(then_r)
                if ci + 1 == len(case_nodes) - 1:
                    regs.append(else_r)
                else:
                    cur_if_blk = self.body.ir.new_block(else_r)
        else:
            for _ in range(len(case_nodes)):
                regs.append(self.body.ir.new_region(parent_decl=self.body.fn_decl_id))
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.HLCF_COMPTIME_MATCH,
                    span_start=match_abs,
                    span_end=match_end,
                ),
                List[ValueId](),
                List[TypeId](),
                regs,
            )

        var match_lc = self.line_index_ptr[].line_col(toks[kw_idx].abs_start)
        var match_indent = Int(match_lc[1]) - 1 if match_lc[1] > UInt32(0) else 0
        var case_infos = List[BodyMatchCaseInfo](capacity=len(case_nodes))
        var prev_blk = self.cur_block
        var prev_reg = self.cur_region

        for ci in range(len(case_nodes)):
            var creg = regs[ci]
            var cblk = self.body.ir.new_block(creg)
            self.cur_region = creg
            self.cur_block = cblk
            var cnode = case_nodes[ci]
            var cabs = case_offsets[ci]
            var chdr_opt = _find_child(arena, cnode, SyntaxKind.HEADER)
            var cblk_opt = _find_child(arena, cnode, SyntaxKind.BLOCK)
            if not chdr_opt:
                continue
            var ctoks = _collect_non_trivia(arena, chdr_opt.value()[0], cabs + chdr_opt.value()[1])
            if len(ctoks) == 0:
                continue
            var ccol_i = _find_top_level_tok(ctoks, 0, len(ctoks), SyntaxKind.COLON)
            var cend = ccol_i if ccol_i >= 0 else len(ctoks)
            var guard_i = _find_top_level_tok(ctoks, 1, cend, SyntaxKind.KW_IF)
            var pat_end = guard_i if guard_i > 1 else cend
            var pat_txt = (
                _join_tok_text(arena, ctoks, 1, pat_end)
                if 1 < pat_end
                else String("_")
            )
            var has_guard = guard_i > 1
            var is_same_line = ccol_i >= 0 and ccol_i + 1 < len(ctoks)
            var c_lc = self.line_index_ptr[].line_col(ctoks[0].abs_start)
            var c_indent = Int(c_lc[1]) - 1 if c_lc[1] > UInt32(0) else 0
            var b_indent = c_indent + 4
            if not is_same_line:
                if case .some(cbp) = cblk_opt:
                    var cbtoks = _collect_non_trivia(arena, cbp[0], cabs + cbp[1])
                    if len(cbtoks) > 0:
                        var b_lc = self.line_index_ptr[].line_col(cbtoks[0].abs_start)
                        if b_lc[1] > UInt32(0):
                            b_indent = Int(b_lc[1]) - 1
            # Validate union pattern parens and enum/union case name casing (`union_fixits`, `match_case_name_fixit`).
            if has_known_einfo and 1 < pat_end:
                var dot_idx = -1
                if ctoks[1].kind == SyntaxKind.DOT and 2 < pat_end and (
                    _is_ident_token_kind(ctoks[2].kind)
                    or ctoks[2].kind == SyntaxKind.CALL_EXPR
                ):
                    dot_idx = 2
                elif (
                    3 < pat_end
                    and _is_ident_token_kind(ctoks[1].kind)
                    and _node_text(arena, ctoks[1].handle) == known_einfo.name
                    and ctoks[2].kind == SyntaxKind.DOT
                    and (
                        _is_ident_token_kind(ctoks[3].kind)
                        or ctoks[3].kind == SyntaxKind.CALL_EXPR
                    )
                ):
                    dot_idx = 3
                if dot_idx >= 0:
                    var cv_name = String("")
                    var cv_start = ctoks[dot_idx].abs_start
                    var cv_end = ctoks[dot_idx].abs_end
                    var is_call_wrapped = ctoks[dot_idx].kind == SyntaxKind.CALL_EXPR
                    if is_call_wrapped:
                        var ckids = _collect_non_trivia(arena, ctoks[dot_idx].handle, ctoks[dot_idx].abs_start)
                        if len(ckids) > 0 and _is_ident_token_kind(ckids[0].kind):
                            cv_name = _strip_backticks(_node_text(arena, ckids[0].handle))
                            cv_start = ckids[0].abs_start
                            cv_end = ckids[0].abs_end
                    else:
                        cv_name = _strip_backticks(_node_text(arena, ctoks[dot_idx].handle))
                    var matched_vi = -1
                    var ci_match = String("")
                    for vi in range(len(known_einfo.variants)):
                        var vn = known_einfo.variants[vi]
                        if vn == cv_name:
                            matched_vi = vi
                            break
                        if vn.lower() == cv_name.lower() and ci_match.byte_length() == 0:
                            ci_match = vn
                    if cv_name.byte_length() > 0 and matched_vi < 0 and ci_match.byte_length() > 0:
                        _ = self._emit_error(
                            String("E_UNKNOWN_CASE"),
                            String(
                                t"'{cv_name}' is not a case of '{known_einfo.name}'; did you mean '{ci_match}'?"
                            ),
                            cv_start,
                            cv_end,
                        )
                    elif matched_vi >= 0 and known_einfo.is_union:
                        var has_parens = is_call_wrapped or (
                            dot_idx + 1 < pat_end
                            and (
                                ctoks[dot_idx + 1].kind == SyntaxKind.ARG_LIST
                                or ctoks[dot_idx + 1].kind == SyntaxKind.L_PAREN
                            )
                        )
                        var var_arity = (
                            known_einfo.variant_arities[matched_vi]
                            if matched_vi < len(known_einfo.variant_arities)
                            else 0
                        )
                        if not has_parens and dot_idx + 1 == pat_end:
                            var wlist = String("(")
                            for wi in range(var_arity):
                                if wi > 0:
                                    wlist += ", "
                                wlist += "_"
                            wlist += ")"
                            var pmsg = (
                                String(
                                    t"pattern for union case '{cv_name}' must have parentheses; add '()' for a case without a payload"
                                )
                                if var_arity == 0
                                else String(
                                    t"pattern for union case '{cv_name}' must have parentheses; add '{wlist}' to match any payload"
                                )
                            )
                            _ = self._emit_error(
                                String("E_UNION_CASE_PARENS"),
                                pmsg,
                                cv_start,
                                cv_end,
                            )
            case_infos.append(
                BodyMatchCaseInfo(
                    pattern_text=pat_txt,
                    has_guard=has_guard,
                    abs_start=ctoks[0].abs_start,
                    abs_end=ctoks[cend - 1].abs_end if cend > 0 else ctoks[0].abs_end,
                    case_indent=c_indent,
                    body_indent=b_indent,
                    is_same_line_body=is_same_line,
                )
            )
            var prev_imm_pats = self._imm_pattern_names.copy()
            self._push_scope()
            # Bind pattern names BEFORE checking the `if <guard>` expression.
            if 1 < pat_end:
                self._bind_pattern_names(
                    ctx, arena, ctoks, 1, pat_end, TypeId.INVALID, String(""), DeclId.INVALID, is_mut=False, is_indet=True
                )
                if len(self.scopes) > 0:
                    for entry in self.scopes[len(self.scopes) - 1].names.items():
                        self._imm_pattern_names.add(entry.key)
            if has_guard and guard_i + 1 < cend:
                _ = self._synth_expr_slice(
                    ctx, arena, ctoks, guard_i + 1, cend, ExprDest.null(ExprContext.BOOL_CONDITION)
                )
            if is_same_line:
                self._check_single_stmt(ctx, arena, ctoks, ccol_i + 1, len(ctoks))
            if case .some(cbp) = cblk_opt:
                self._check_block_or_skipped(ctx, arena, cbp[0], cabs + cbp[1])
            self._pop_scope()
            self._imm_pattern_names = prev_imm_pats^

        self.cur_block = prev_blk
        self.cur_region = prev_reg

        if len(case_nodes) == 0:
            _ = self._emit_error(
                String("E_EMPTY_MATCH"),
                format_match_empty_error(),
                toks[kw_idx].abs_start,
                toks[kw_idx].abs_end,
            )

        if self._is_at_body_root():
            self.body.match_infos.append(
                BodyMatchInfo(
                    abs_start=toks[kw_idx].abs_start,
                    abs_end=toks[kw_idx].abs_end,
                    match_indent=match_indent,
                    is_comptime=is_comptime,
                    subject_type_name=subject_type_name,
                    space_root=space_root,
                    space_nodes=space_nodes^,
                    cases=case_infos^,
                    is_indeterminate=subject_indet and len(case_nodes) > 0,
                )
            )

    def _check_compound_stmt(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        node: GreenHandle,
        abs_off: UInt32,
    ):
        var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
        var blk_opt = _find_child(arena, node, SyntaxKind.BLOCK)
        if not hdr_opt:
            return
        var hdr = hdr_opt.value()[0]
        var hdr_abs = abs_off + hdr_opt.value()[1]
        var toks = _collect_non_trivia(arena, hdr, hdr_abs)
        if len(toks) == 0:
            return

        var k0 = toks[0].kind
        var is_comptime = k0 == SyntaxKind.KW_COMPTIME
        var kw_idx = 1 if (is_comptime and len(toks) > 1) else 0
        var kw = toks[kw_idx].kind

        var colon_i = _find_top_level_tok(toks, kw_idx, len(toks), SyntaxKind.COLON)
        var cond_end = colon_i if colon_i >= 0 else len(toks)

        if kw == SyntaxKind.KW_IF:
            var nodes = List[GreenHandle]()
            var offs = List[UInt32]()
            nodes.append(node)
            offs.append(abs_off)
            self._check_if_chain(ctx, arena, nodes, offs, is_comptime, has_else=False)
            return
        if kw == SyntaxKind.KW_TRY:
            var nodes = List[GreenHandle]()
            var offs = List[UInt32]()
            nodes.append(node)
            offs.append(abs_off)
            self._check_try_chain(ctx, arena, nodes, offs)
            return
        if kw == SyntaxKind.KW_MATCH:
            self._check_match_stmt(
                ctx, arena, node, abs_off, List[GreenHandle](), List[UInt32]()
            )
            return

        if kw == SyntaxKind.KW_WITH:
            var segs = _split_top_level_commas(toks, kw_idx + 1, cond_end)
            var prev_with_pats = self._imm_pattern_names.copy()
            self._push_scope()
            for si in range(len(segs)):
                var s = segs[si][0]
                var e = segs[si][1]
                var as_i = _find_top_level_tok(toks, s, e, SyntaxKind.KW_AS)
                var expr_e = as_i if as_i >= 0 else e
                var cv = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    s,
                    expr_e,
                    ExprDest.null(ExprContext.WITH_CONTEXT_MGR),
                )
                if as_i >= 0 and as_i + 1 < e:
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        toks,
                        as_i + 1,
                        e,
                        cv.type_id,
                        cv.type_name,
                        cv.decl_id,
                        is_mut=True,
                        is_indet=True,
                    )
                    if len(self.scopes) > 0:
                        for entry in self.scopes[len(self.scopes) - 1].names.items():
                            self._imm_pattern_names.add(entry.key)
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            self._pop_scope()
            self._imm_pattern_names = prev_with_pats^
            return

        # Evaluate `for ... in <iter>` ONCE in the enclosing block before entering the loop CFG region.
        var for_in_i = -1
        if kw == SyntaxKind.KW_FOR:
            for_in_i = _find_top_level_tok(toks, kw_idx + 1, cond_end, SyntaxKind.KW_IN)
            if for_in_i >= 0 and for_in_i + 1 < cond_end:
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    for_in_i + 1,
                    cond_end,
                    ExprDest.null(
                        ExprContext.COMPTIME_FOR_SEQ
                        if is_comptime
                        else ExprContext.FOR_ITERATOR
                    ),
                )

        # Emit compound HLCF op with child region.
        var op_k = CoreOpKind.HLCF_RUNTIME_IF
        if kw == SyntaxKind.KW_ELIF:
            op_k = CoreOpKind.HLCF_COMPTIME_IF if is_comptime else CoreOpKind.HLCF_RUNTIME_IF
        elif kw == SyntaxKind.KW_FOR:
            op_k = CoreOpKind.HLCF_COMPTIME_FOR if is_comptime else CoreOpKind.HLCF_RUNTIME_FOR
        elif kw == SyntaxKind.KW_WHILE:
            op_k = CoreOpKind.HLCF_COMPTIME_WHILE if is_comptime else CoreOpKind.HLCF_RUNTIME_WHILE

        var loop_flags = UInt8(0)
        if op_k == CoreOpKind.HLCF_RUNTIME_WHILE and kw_idx + 1 < cond_end:
            var is_inf = False
            if kw_idx + 2 == cond_end and toks[kw_idx + 1].kind == SyntaxKind.KW_TRUE:
                is_inf = True
            elif case .some(cv) = self._eval_const_bool(ctx, arena, toks, kw_idx + 1, cond_end):
                is_inf = cv
            if is_inf:
                loop_flags |= LIFE_FLAG_INFINITE_LOOP

        var child_reg = self.body.ir.new_region(parent_decl=self.body.fn_decl_id)
        var regs = List[RegionId]()
        regs.append(child_reg)
        _ = self._emit_body_op(
            self.cur_block,
            CoreOp.make(
                op_k,
                span_start=abs_off,
                span_end=abs_off + arena.child_text_len(node),
                flags=loop_flags,
            ),
            List[ValueId](),
            List[TypeId](),
            regs,
        )
        var child_blk = self.body.ir.new_block(child_reg)

        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        var prev_ct = self.in_comptime_branch
        self.cur_region = child_reg
        self.cur_block = child_blk

        if kw == SyntaxKind.KW_FOR:
            var in_i = for_in_i
            self._push_scope()
            if in_i > kw_idx + 1:
                self._bind_pattern_names(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 1,
                    in_i,
                    TypeId.INVALID,
                    String(""),
                    DeclId.INVALID,
                    is_mut=True,
                    is_indet=True,
                )
                for fti in range(kw_idx + 1, in_i):
                    if _is_ident_token_kind(toks[fti].kind):
                        var fnm = _strip_backticks(_node_text(arena, toks[fti].handle))
                        if fnm.byte_length() > 0 and fnm != "_":
                            var fsym = self.body.ir.intern_str(fnm)
                            _ = self._emit_body_op(
                                self.cur_block,
                                CoreOp.make(
                                    CoreOpKind.LIT_ALLOCA,
                                    name_sym=fsym,
                                    span_start=toks[fti].abs_start,
                                    span_end=toks[fti].abs_end,
                                    flags=LIFE_FLAG_HAS_INIT | LIFE_FLAG_DEPENDS_INDET,
                                ),
                                List[ValueId](),
                            )
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].loop_depth += 1
            if colon_i >= 0 and colon_i + 1 < len(toks):
                self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].loop_depth -= 1
            self._pop_scope()
        elif kw == SyntaxKind.KW_WHILE:
            var has_case_pat = False
            var case_eq_i = -1
            if (
                kw_idx + 1 < cond_end
                and toks[kw_idx + 1].kind == SyntaxKind.KW_CASE
            ):
                case_eq_i = _find_top_level_tok(
                    toks, kw_idx + 2, cond_end, SyntaxKind.EQUAL
                )
                if case_eq_i > kw_idx + 2:
                    has_case_pat = True
                    if case_eq_i + 1 < cond_end:
                        _ = self._synth_expr_slice(
                            ctx,
                            arena,
                            toks,
                            case_eq_i + 1,
                            cond_end,
                            ExprDest.null(ExprContext.BOOL_CONDITION),
                        )
            if not has_case_pat and kw_idx + 1 < cond_end:
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 1,
                    cond_end,
                    ExprDest.null(ExprContext.BOOL_CONDITION),
                )
            self._push_scope()
            if has_case_pat:
                self._bind_pattern_names(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 2,
                    case_eq_i,
                    TypeId.INVALID,
                    String(""),
                    DeclId.INVALID,
                    is_mut=False,
                    is_indet=True,
                )
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].loop_depth += 1
            if colon_i >= 0 and colon_i + 1 < len(toks):
                self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].loop_depth -= 1
            self._pop_scope()
        elif kw == SyntaxKind.KW_ELIF:
            self._push_scope()
            var cond_dest_kind = (
                ExprContext.COMPTIME_IF_CONDITION
                if is_comptime
                else ExprContext.BOOL_CONDITION
            )
            var clauses = List[Tuple[Int, Int]]()
            var c_start = kw_idx + 1
            var c_depth = 0
            for ci in range(kw_idx + 1, cond_end):
                var ck = toks[ci].kind
                if ck.is_open_delim():
                    c_depth += 1
                elif ck.is_close_delim() and c_depth > 0:
                    c_depth -= 1
                elif ck == SyntaxKind.SEMI and c_depth == 0:
                    if ci > c_start:
                        clauses.append((c_start, ci))
                    c_start = ci + 1
            if c_start < cond_end:
                clauses.append((c_start, cond_end))
            var skip_dead_ct_branch = False
            if is_comptime:
                if (
                    len(clauses) == 1
                    and clauses[0][0] < clauses[0][1]
                    and toks[clauses[0][0]].kind != SyntaxKind.KW_CASE
                ):
                    var ct_val = self._eval_const_bool(
                        ctx, arena, toks, clauses[0][0], clauses[0][1]
                    )
                    if case .some(taken) = ct_val:
                        if not taken:
                            skip_dead_ct_branch = True
                    else:
                        self.in_comptime_branch = True
                        self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
                else:
                    self.in_comptime_branch = True
                    self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            for cli in range(len(clauses)):
                var cs = clauses[cli][0]
                var ce = clauses[cli][1]
                if cs >= ce:
                    continue
                if toks[cs].kind == SyntaxKind.KW_CASE:
                    var case_eq_i = _find_top_level_tok(
                        toks, cs + 1, ce, SyntaxKind.EQUAL
                    )
                    if case_eq_i > cs + 1:
                        if case_eq_i + 1 < ce:
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                toks,
                                case_eq_i + 1,
                                ce,
                                ExprDest.null(cond_dest_kind),
                            )
                        self._bind_pattern_names(
                            ctx,
                            arena,
                            toks,
                            cs + 1,
                            case_eq_i,
                            TypeId.INVALID,
                            String(""),
                            DeclId.INVALID,
                            is_mut=False,
                            is_indet=True,
                        )
                        continue
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    cs,
                    ce,
                    ExprDest.null(cond_dest_kind),
                )
            if not skip_dead_ct_branch:
                if colon_i >= 0 and colon_i + 1 < len(toks):
                    self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
                if case .some(bp) = blk_opt:
                    self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            self._pop_scope()
        elif kw == SyntaxKind.KW_GUARD:
            var else_i = _find_top_level_tok(
                toks, kw_idx + 1, cond_end, SyntaxKind.KW_ELSE
            )
            var rhs_end = else_i if else_i >= 0 else cond_end
            var has_case_pat = False
            var case_eq_i = -1
            if (
                kw_idx + 1 < rhs_end
                and toks[kw_idx + 1].kind == SyntaxKind.KW_CASE
            ):
                case_eq_i = _find_top_level_tok(
                    toks, kw_idx + 2, rhs_end, SyntaxKind.EQUAL
                )
                if case_eq_i > kw_idx + 2:
                    has_case_pat = True
                    if case_eq_i + 1 < rhs_end:
                        _ = self._synth_expr_slice(
                            ctx,
                            arena,
                            toks,
                            case_eq_i + 1,
                            rhs_end,
                            ExprDest.null(ExprContext.BOOL_CONDITION),
                        )
            if not has_case_pat and kw_idx + 1 < rhs_end:
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 1,
                    rhs_end,
                    ExprDest.null(ExprContext.BOOL_CONDITION),
                )
            if is_comptime:
                self.in_comptime_branch = True
                self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
            # Check the `else:` branch before binding guard names into the enclosing scope.
            self._push_scope()
            if colon_i >= 0 and colon_i + 1 < len(toks):
                self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            self._pop_scope()
            if has_case_pat:
                self._bind_pattern_names(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 2,
                    case_eq_i,
                    TypeId.INVALID,
                    String(""),
                    DeclId.INVALID,
                    is_mut=False,
                    is_indet=True,
                )
        elif kw == SyntaxKind.KW_EXCEPT:
            self._push_scope()
            var as_i = _find_top_level_tok(toks, kw_idx + 1, cond_end, SyntaxKind.KW_AS)
            if as_i >= 0 and as_i + 1 < cond_end and _is_ident_token_kind(toks[as_i + 1].kind):
                var ename = _node_text(arena, toks[as_i + 1].handle)
                var ety = _intern_type_for_name(self.body, String("Error"))
                self._bind_local(
                    ctx,
                    ename,
                    ety,
                    String("Error"),
                    abs_offset=toks[as_i + 1].abs_start,
                    length=toks[as_i + 1].abs_end - toks[as_i + 1].abs_start,
                    is_indeterminate=True,
                )
            elif kw_idx + 1 < cond_end and _is_ident_token_kind(toks[kw_idx + 1].kind):
                var ename = _node_text(arena, toks[kw_idx + 1].handle)
                var ety = _intern_type_for_name(self.body, String("Error"))
                self._bind_local(
                    ctx,
                    ename,
                    ety,
                    String("Error"),
                    abs_offset=toks[kw_idx + 1].abs_start,
                    length=toks[kw_idx + 1].abs_end - toks[kw_idx + 1].abs_start,
                    is_indeterminate=True,
                )
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].except_depth += 1
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].except_depth -= 1
            self._pop_scope()
        elif kw == SyntaxKind.KW_WITH:
            var segs = _split_top_level_commas(toks, kw_idx + 1, cond_end)
            self._push_scope()
            for si in range(len(segs)):
                var s = segs[si][0]
                var e = segs[si][1]
                var as_i = _find_top_level_tok(toks, s, e, SyntaxKind.KW_AS)
                var expr_e = as_i if as_i >= 0 else e
                var cv = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    s,
                    expr_e,
                    ExprDest.null(ExprContext.WITH_CONTEXT_MGR),
                )
                if as_i >= 0 and as_i + 1 < e:
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        toks,
                        as_i + 1,
                        e,
                        cv.type_id,
                        cv.type_name,
                        cv.decl_id,
                        is_mut=True,
                        is_indet=True,
                    )
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            self._pop_scope()
        elif kw == SyntaxKind.KW_CASE:
            var case_eq_i = _find_top_level_tok(toks, kw_idx + 1, cond_end, SyntaxKind.EQUAL)
            if case_eq_i > kw_idx + 1 and not blk_opt and colon_i < 0:
                if case_eq_i + 1 < cond_end:
                    _ = self._synth_expr_slice(
                        ctx,
                        arena,
                        toks,
                        case_eq_i + 1,
                        cond_end,
                        ExprDest.null(ExprContext.BOOL_CONDITION),
                    )
                self._bind_pattern_names(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 1,
                    case_eq_i,
                    TypeId.INVALID,
                    String(""),
                    DeclId.INVALID,
                    is_mut=False,
                    is_indet=True,
                )
            else:
                self._push_scope()
                if kw_idx + 1 < cond_end:
                    var pat_end = case_eq_i if case_eq_i > kw_idx + 1 else cond_end
                    if case_eq_i > kw_idx + 1 and case_eq_i + 1 < cond_end:
                        _ = self._synth_expr_slice(
                            ctx,
                            arena,
                            toks,
                            case_eq_i + 1,
                            cond_end,
                            ExprDest.null(ExprContext.BOOL_CONDITION),
                        )
                    self._bind_pattern_names(
                        ctx,
                        arena,
                        toks,
                        kw_idx + 1,
                        pat_end,
                        TypeId.INVALID,
                        String(""),
                        DeclId.INVALID,
                        is_mut=False,
                        is_indet=True,
                    )
                if colon_i >= 0 and colon_i + 1 < len(toks):
                    self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
                if case .some(bp) = blk_opt:
                    self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
                self._pop_scope()
        elif kw == SyntaxKind.KW_MLIR_REGION or (
            _is_ident_token_kind(kw)
            and _node_text(arena, toks[kw_idx].handle) == "__mlir_region"
        ):
            # `__mlir_region name(arg: type, ...):` (e.g. `_coroutine.mojo:37`, `mlir_features.mojo:125`).
            self._push_scope()
            for ti in range(kw_idx + 1, cond_end):
                var tk = toks[ti].kind
                if tk == SyntaxKind.ARG_LIST:
                    var akids = _collect_non_trivia(arena, toks[ti].handle, toks[ti].abs_start)
                    var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                    var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                    var rargs = _parse_param_entries_from_slice(arena, akids, alo, ahi)
                    for rai in range(len(rargs)):
                        self._bind_local(
                            ctx,
                            rargs[rai][0],
                            TypeId.INVALID,
                            rargs[rai][1],
                            is_param=True,
                            abs_offset=rargs[rai][2],
                            length=rargs[rai][3],
                            is_indeterminate=True,
                        )
                elif tk == SyntaxKind.CALL_EXPR:
                    var ckids = _collect_non_trivia(arena, toks[ti].handle, toks[ti].abs_start)
                    for cki in range(len(ckids)):
                        if ckids[cki].kind == SyntaxKind.ARG_LIST:
                            var akids = _collect_non_trivia(arena, ckids[cki].handle, ckids[cki].abs_start)
                            var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                            var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                            var rargs = _parse_param_entries_from_slice(arena, akids, alo, ahi)
                            for rai in range(len(rargs)):
                                self._bind_local(
                                    ctx,
                                    rargs[rai][0],
                                    TypeId.INVALID,
                                    rargs[rai][1],
                                    is_param=True,
                                    abs_offset=rargs[rai][2],
                                    length=rargs[rai][3],
                                    is_indeterminate=True,
                                )
                elif tk == SyntaxKind.L_PAREN:
                    var cp = _find_matching_delim(toks, ti, cond_end)
                    if cp > ti:
                        var rargs = _parse_param_entries_from_slice(arena, toks, ti + 1, cp)
                        for rai in range(len(rargs)):
                            self._bind_local(
                                ctx,
                                rargs[rai][0],
                                TypeId.INVALID,
                                rargs[rai][1],
                                is_param=True,
                                abs_offset=rargs[rai][2],
                                length=rargs[rai][3],
                                is_indeterminate=True,
                            )
                        break
            if colon_i >= 0 and colon_i + 1 < len(toks):
                self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            self._pop_scope()
        else:
            # `else:`, `finally:`
            if colon_i >= 0 and colon_i + 1 < len(toks):
                self._check_single_stmt(ctx, arena, toks, colon_i + 1, len(toks))
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])

        self.in_comptime_branch = prev_ct
        self.cur_block = prev_blk
        self.cur_region = prev_reg

    def _register_fn_sig(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        decl_handle: GreenHandle,
        abs_off: UInt32,
        decl_id: DeclId = DeclId.INVALID,
        add_to_local_fn_sigs: Bool = True,
    ) -> Optional[DeclSignature]:
        var dec = parse_decorators_from_header(arena, decl_handle)
        var fn_nm = String("")
        if case .some(fd) = FnDef.cast(arena, decl_handle):
            fn_nm = fd.name(arena)
        _ = ctx
        var fn_sym = self.tables_ptr[].interner.intern(fn_nm)
        var path = List[SymId]()
        path.append(fn_sym)
        var item = ItemEntry(
            DeclKey(self.file_id, path, UInt32(0)),
            ItemKind.FUNC,
            Visibility.PUBLIC,
            fn_sym,
            Int32(-1),
            decl_handle,
            abs_off,
            UInt64(0),
            True,
        )
        var sres = build_decl_signature_from_cst(
            arena, item, self.tables_ptr[].interner, decl_id
        )
        if not sres.is_known():
            return None
        var sig = sres.value.value().copy()
        # Extract return type directly from flattened CST HEADER tokens so
        # multiline params, `#` comments, nested `def(...) -> ...` bounds, and
        # `where conforms_to(...)` clauses never corrupt `sig.return_type`.
        var cst_ret = _extract_header_return_type(arena, decl_handle)
        sig.has_explicit_return = cst_ret[0]
        sig.return_type = cst_ret[1]
        if not cst_ret[0]:
            sig.return_type_id = TypeId.INVALID
        # Drop phantom empty-name or comment-corrupted args from `sig/builder.mojo`.
        var cleaned_args = List[ArgSig]()
        for ai in range(len(sig.args)):
            var nm = sig.args[ai].name
            if nm.byte_length() > 0 and nm.as_bytes()[0] != UInt8(ord("#")):
                cleaned_args.append(sig.args[ai].copy())
        sig.args = cleaned_args^
        # Rebuild params/args in CST declaration order when `#` comments caused
        # `sig/builder.mojo` to drop or reorder entries (e.g. `num_partitions`, `a_template`).
        var cst_pa = _extract_header_params_and_args(arena, decl_handle)
        for pi in range(len(cst_pa[0])):
            var pn = cst_pa[0][pi][0]
            var found = False
            for ex in range(len(sig.params)):
                if sig.params[ex].name == pn:
                    found = True
                    break
            if not found:
                sig.params.append(ParamSig(pn, cst_pa[0][pi][1]))
        if len(cst_pa[1]) > 0:
            var cst_arg_defaults = Dict[String, String]()
            var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
            if case .some(hp) = hdr_opt:
                var htoks = List[_FlatTok]()
                _collect_leaf_non_trivia(arena, hp[0], hp[1], htoks, True)
                var hn = len(htoks)
                var hi = 0
                while hi < hn and (
                    htoks[hi].kind == SyntaxKind.KW_DEF
                    or htoks[hi].kind == SyntaxKind.KW_FN
                    or htoks[hi].kind == SyntaxKind.KW_ASYNC
                ):
                    hi += 1
                if hi < hn and _is_ident_token_kind(htoks[hi].kind):
                    hi += 1
                if hi < hn and htoks[hi].kind == SyntaxKind.L_BRACKET:
                    var cb = _find_matching_delim(htoks, hi, hn)
                    if cb > hi:
                        hi = cb + 1
                if hi < hn and htoks[hi].kind == SyntaxKind.L_BRACE:
                    var cc = _find_matching_delim(htoks, hi, hn)
                    if cc >= 0:
                        hi = cc + 1
                if hi < hn and htoks[hi].kind == SyntaxKind.L_PAREN:
                    var cp = _find_matching_delim(htoks, hi, hn)
                    if cp > hi:
                        var asegs = _split_top_level_commas(htoks, hi + 1, cp)
                        for si in range(len(asegs)):
                            var s = asegs[si][0]
                            var e = asegs[si][1]
                            var eq_p = _find_top_level_tok(htoks, s, e, SyntaxKind.EQUAL)
                            if eq_p >= 0 and eq_p + 1 < e:
                                while s < eq_p and (
                                    htoks[s].kind == SyntaxKind.STAR
                                    or htoks[s].kind == SyntaxKind.STAR_STAR
                                    or htoks[s].kind == SyntaxKind.SLASH
                                    or htoks[s].kind == SyntaxKind.KW_READ
                                    or htoks[s].kind == SyntaxKind.KW_MUT
                                    or htoks[s].kind == SyntaxKind.KW_VAR
                                    or htoks[s].kind == SyntaxKind.KW_OUT
                                    or htoks[s].kind == SyntaxKind.KW_DEINIT
                                    or htoks[s].kind == SyntaxKind.KW_BORROWED
                                    or htoks[s].kind == SyntaxKind.KW_INOUT
                                    or htoks[s].kind == SyntaxKind.KW_OWNED
                                    or htoks[s].kind == SyntaxKind.KW_IMM
                                    or htoks[s].kind == SyntaxKind.KW_REF
                                ):
                                    if (
                                        htoks[s].kind != SyntaxKind.STAR
                                        and htoks[s].kind != SyntaxKind.STAR_STAR
                                        and htoks[s].kind != SyntaxKind.SLASH
                                        and s + 1 < eq_p
                                        and (
                                            htoks[s + 1].kind == SyntaxKind.COLON
                                            or htoks[s + 1].kind == SyntaxKind.EQUAL
                                        )
                                    ):
                                        break
                                    if (
                                        (
                                            htoks[s].kind == SyntaxKind.KW_REF
                                            or htoks[s].kind == SyntaxKind.KW_OUT
                                            or htoks[s].kind == SyntaxKind.KW_VAR
                                            or htoks[s].kind == SyntaxKind.KW_MUT
                                        )
                                        and s + 1 < eq_p
                                        and htoks[s + 1].kind == SyntaxKind.L_BRACKET
                                    ):
                                        var cb2 = _find_matching_delim(htoks, s + 1, eq_p)
                                        if cb2 > s:
                                            s = cb2 + 1
                                            continue
                                    s += 1
                                if s < eq_p and _is_ident_token_kind(htoks[s].kind):
                                    var anm = _strip_backticks(_node_text(arena, htoks[s].handle))
                                    cst_arg_defaults[anm] = _join_tok_text(arena, htoks, eq_p + 1, e)
            var needs_rebuild = len(cst_pa[1]) != len(sig.args)
            if not needs_rebuild:
                for ai in range(len(cst_pa[1])):
                    if cst_pa[1][ai][0] != sig.args[ai].name:
                        needs_rebuild = True
                        break
            if needs_rebuild:
                var rebuilt = List[ArgSig](capacity=len(cst_pa[1]))
                for ai in range(len(cst_pa[1])):
                    var an = cst_pa[1][ai][0]
                    var aty = cst_pa[1][ai][1]
                    var matched_idx = -1
                    for ex in range(len(sig.args)):
                        if sig.args[ex].name == an:
                            matched_idx = ex
                            break
                    if matched_idx >= 0:
                        var entry = sig.args[matched_idx].copy()
                        if entry.type_name.byte_length() == 0 and aty.byte_length() > 0:
                            entry.type_name = aty
                        if entry.default_expr.byte_length() == 0:
                            if case .some(df) = cst_arg_defaults.find(an):
                                entry.default_expr = df
                        rebuilt.append(entry^)
                    else:
                        var fresh_arg = ArgSig(an, aty)
                        if case .some(df) = cst_arg_defaults.find(an):
                            fresh_arg.default_expr = df
                        rebuilt.append(fresh_arg^)
                # Keep any `self` or special args not emitted by `_extract_header_params_and_args`.
                for ex in range(len(sig.args)):
                    var enm = sig.args[ex].name
                    var seen = False
                    for ri in range(len(rebuilt)):
                        if rebuilt[ri].name == enm:
                            seen = True
                            break
                    if not seen and enm == "self":
                        rebuilt.insert(0, sig.args[ex].copy())
                sig.args = rebuilt^
        var out_results = _extract_header_out_result_names(arena, decl_handle)
        for oi in range(len(out_results)):
            var onm = out_results[oi][0]
            var oty = out_results[oi][1]
            var matched = False
            for ex in range(len(sig.args)):
                if sig.args[ex].name == onm:
                    sig.args[ex].convention = ArgConvention.OUT
                    if sig.args[ex].type_name.byte_length() == 0 and oty.byte_length() > 0:
                        sig.args[ex].type_name = oty
                    matched = True
                    break
            if not matched:
                var oa = ArgSig(onm, oty)
                oa.convention = ArgConvention.OUT
                sig.args.append(oa^)
            if not sig.has_explicit_return and oty.byte_length() > 0:
                sig.has_explicit_return = True
                sig.return_type = oty
        dec.decl_offset = abs_off
        dec.decl_len = arena.child_text_len(decl_handle)
        if self._collect_deferred_type_diags:
            self.tables_ptr[].top_level_fn_sigs[abs_off] = sig.copy()
        if add_to_local_fn_sigs:
            if self._mutate_tables:
                self.tables_ptr[].local_decorators[sig.name] = dec^
                if case .some(ref existing) = self.tables_ptr[].local_fn_sigs.find(
                    sig.name
                ):
                    var copy_list = existing.copy()
                    copy_list.append(sig.copy())
                    self.tables_ptr[].local_fn_sigs[sig.name] = copy_list^
                else:
                    var fresh = List[DeclSignature]()
                    fresh.append(sig.copy())
                    self.tables_ptr[].local_fn_sigs[sig.name] = fresh^
            else:
                self._overlay_decorators[sig.name] = dec^
                var found_ov = False
                if case .some(ref existing) = self._overlay_fn_sigs.find(
                    sig.name
                ):
                    var copy_list = existing.copy()
                    copy_list.append(sig.copy())
                    self._overlay_fn_sigs[sig.name] = copy_list^
                    found_ov = True
                if not found_ov:
                    if case .some(ref existing) = self.tables_ptr[].local_fn_sigs.find(
                        sig.name
                    ):
                        var copy_list = existing.copy()
                        copy_list.append(sig.copy())
                        self._overlay_fn_sigs[sig.name] = copy_list^
                    else:
                        var fresh = List[DeclSignature]()
                        fresh.append(sig.copy())
                        self._overlay_fn_sigs[sig.name] = fresh^
        return Optional(sig^)

    def _preregister_type_decl(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        decl_handle: GreenHandle,
        abs_off: UInt32,
        kind: SyntaxKind,
        to_file_scope: Bool = False,
    ) -> Tuple[String, TypeId, DeclId, Bool, List[Tuple[String, String, UInt32, UInt32]]]:
        var hdr_info = _extract_type_decl_name_and_params(arena, decl_handle, abs_off)
        var tname = hdr_info[0]
        var gparams = hdr_info[1].copy()
        var deferred_diags = List[Tuple[String, String, UInt32, UInt32]]()
        var is_enum_or_union = (
            kind == SyntaxKind.DECL_ENUM or kind == SyntaxKind.DECL_UNION
        )
        var tdecl = DeclId.INVALID
        var tres = self._resolve_symbol_in_scope(ctx, tname)
        if len(tres[0]) > 0:
            tdecl = tres[0][0].decl_id
        var tty = _intern_type_for_name(self.body, tname, tdecl)

        var mem_map = Dict[String, _MemberInfo]()
        # For `__extension`, merge into any already-known same-file members.
        var copied_mm = False
        if len(self._overlay_struct_members) > 0:
            if case .some(ref existing) = self._overlay_struct_members.find(tname):
                mem_map = existing.copy()
                copied_mm = True
        if not copied_mm:
            if case .some(ref existing) = self.tables_ptr[].local_struct_members.find(tname):
                mem_map = existing.copy()

        var life_info = _StructLifeInfo()
        var copied_li = False
        if len(self._overlay_struct_life_infos) > 0:
            if case .some(ref ex_li) = self._overlay_struct_life_infos.find(tname):
                life_info = ex_li.copy()
                copied_li = True
        if not copied_li:
            if case .some(ref ex_li) = self.tables_ptr[].local_struct_life_infos.find(tname):
                life_info = ex_li.copy()
        var dec_info = parse_decorators_from_header(arena, decl_handle)
        if _has_explicit_destroy_decorator(arena, decl_handle):
            life_info.destroy_mode = BODY_DESTROY_LINEAR
            var ed_msg = _extract_explicit_destroy_message(arena, decl_handle)
            if ed_msg:
                life_info.custom_else_message = ed_msg
        _ = dec_info

        # Bind struct/trait/enum/union/extension generic parameters as members (`Self.dtype`, `Self._mlir_value`, ...).
        for gi in range(len(gparams)):
            var gp = gparams[gi].copy()
            var gty = (
                _intern_type_for_name(self.body, gp[1])
                if gp[1].byte_length() > 0
                else TypeId.INVALID
            )
            mem_map[gp[0]] = _MemberInfo(
                type_name=gp[1],
                type_id=gty,
                is_mut=False,
                is_type_value=False,
                is_indeterminate=True,
                is_method=False,
            )

        var variants = List[String]()
        var variant_arities = List[Int]()
        var enum_is_exhaustive = True
        var blk_opt = _find_child(arena, decl_handle, SyntaxKind.BLOCK)
        if case .some(bp) = blk_opt:
            var blk = bp[0]
            var boff = abs_off + bp[1]
            for i in range(arena.node_child_count(blk)):
                var ch = arena.node_child_at(blk, i)
                var ck = arena.child_kind(ch)
                var clen = arena.child_text_len(ch)
                if ck == SyntaxKind.DECL_VAR:
                    var chdr = _find_child(arena, ch, SyntaxKind.HEADER)
                    if case .some(chp) = chdr:
                        var ctoks = _collect_non_trivia(arena, chp[0], boff + chp[1])
                        if len(ctoks) >= 2 and _is_ident_token_kind(ctoks[1].kind):
                            var fnm = _strip_backticks(_node_text(arena, ctoks[1].handle))
                            var col_i = _find_top_level_tok(ctoks, 1, len(ctoks), SyntaxKind.COLON)
                            var eq_i = _find_top_level_tok(ctoks, 1, len(ctoks), SyntaxKind.EQUAL)
                            var aend = eq_i if eq_i >= 0 else len(ctoks)
                            var ftn = String("")
                            var fty = TypeId.INVALID
                            if col_i >= 0 and col_i + 1 < aend:
                                ftn = _join_tok_text(arena, ctoks, col_i + 1, aend)
                                fty = _intern_type_for_name(self.body, ftn)
                            mem_map[fnm] = _MemberInfo(
                                type_name=ftn,
                                type_id=fty,
                                is_mut=True,
                                is_type_value=False,
                                is_indeterminate=False,
                                is_method=False,
                            )
                            var seen_f = False
                            for fli in range(len(life_info.fields)):
                                if life_info.fields[fli][0] == fnm:
                                    seen_f = True
                                    break
                            if not seen_f:
                                life_info.fields.append((fnm, ftn))
                elif ck == SyntaxKind.DECL_ALIAS or ck == SyntaxKind.DECL_COMPTIME:
                    var chdr = _find_child(arena, ch, SyntaxKind.HEADER)
                    if case .some(chp) = chdr:
                        var ctoks = _collect_non_trivia(arena, chp[0], boff + chp[1])
                        if len(ctoks) >= 2 and _is_ident_token_kind(ctoks[1].kind):
                            var anm = _strip_backticks(_node_text(arena, ctoks[1].handle))
                            var eq_i = _find_top_level_tok(ctoks, 1, len(ctoks), SyntaxKind.EQUAL)
                            if (
                                is_enum_or_union
                                and anm == "_enum_is_exhaustive"
                                and eq_i >= 0
                                and eq_i + 1 < len(ctoks)
                                and _node_text(arena, ctoks[eq_i + 1].handle) == "False"
                            ):
                                enum_is_exhaustive = False
                            var target_base = (
                                _extract_target_type_base(arena, ctoks, eq_i + 1, len(ctoks))
                                if eq_i >= 0 and eq_i + 1 < len(ctoks)
                                else String("")
                            )
                            var col_i = _find_top_level_tok(
                                ctoks, 1, eq_i if eq_i >= 0 else len(ctoks), SyntaxKind.COLON
                            )
                            var atn = (
                                _join_tok_text(
                                    arena, ctoks, col_i + 1, eq_i if eq_i >= 0 else len(ctoks)
                                )
                                if col_i >= 0 and col_i + 1 < (eq_i if eq_i >= 0 else len(ctoks))
                                else target_base
                            )
                            mem_map[anm] = _MemberInfo(
                                type_name=atn,
                                type_id=_intern_type_for_name(self.body, atn) if atn.byte_length() > 0 else TypeId.INVALID,
                                is_mut=False,
                                is_type_value=target_base.byte_length() > 0,
                                is_indeterminate=True,
                                is_method=False,
                                alias_target=target_base,
                            )
                elif ck == SyntaxKind.STMT_LINE and is_enum_or_union:
                    var ctoks = _collect_non_trivia(arena, ch, boff)
                    if len(ctoks) >= 3 and _node_text(arena, ctoks[0].handle) == "_enum_is_exhaustive":
                        if ctoks[1].kind == SyntaxKind.EQUAL and _node_text(arena, ctoks[2].handle) == "False":
                            enum_is_exhaustive = False
                elif ck == SyntaxKind.COMPOUND_STMT and is_enum_or_union:
                    var chdr = _find_child(arena, ch, SyntaxKind.HEADER)
                    if case .some(chp) = chdr:
                        var ctoks = _collect_non_trivia(arena, chp[0], boff + chp[1])
                        if (
                            len(ctoks) >= 2
                            and ctoks[0].kind == SyntaxKind.KW_CASE
                            and (
                                _is_ident_token_kind(ctoks[1].kind)
                                or ctoks[1].kind == SyntaxKind.CALL_EXPR
                            )
                        ):
                            var cname = String("")
                            var cname_start = ctoks[1].abs_start
                            var cname_end = ctoks[1].abs_end
                            var has_case_parens = False
                            var arity = 0
                            if ctoks[1].kind == SyntaxKind.CALL_EXPR:
                                var ckids = _collect_non_trivia(arena, ctoks[1].handle, ctoks[1].abs_start)
                                if len(ckids) > 0 and _is_ident_token_kind(ckids[0].kind):
                                    cname = _strip_backticks(_node_text(arena, ckids[0].handle))
                                    cname_start = ckids[0].abs_start
                                    cname_end = ckids[0].abs_end
                                if len(ckids) >= 2 and ckids[len(ckids) - 1].kind == SyntaxKind.ARG_LIST:
                                    has_case_parens = True
                                    var akids = _collect_non_trivia(
                                        arena, ckids[len(ckids) - 1].handle, ckids[len(ckids) - 1].abs_start
                                    )
                                    var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                                    var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                                    var asegs = _split_top_level_commas(akids, alo, ahi)
                                    for asi in range(len(asegs)):
                                        if asegs[asi][0] < asegs[asi][1]:
                                            arity += 1
                            else:
                                cname = _strip_backticks(_node_text(arena, ctoks[1].handle))
                                has_case_parens = len(ctoks) >= 3 and (
                                    ctoks[2].kind == SyntaxKind.ARG_LIST
                                    or ctoks[2].kind == SyntaxKind.L_PAREN
                                )
                                if kind == SyntaxKind.DECL_UNION and has_case_parens:
                                    if ctoks[2].kind == SyntaxKind.ARG_LIST:
                                        var akids = _collect_non_trivia(arena, ctoks[2].handle, ctoks[2].abs_start)
                                        var alo = 1 if (len(akids) > 0 and akids[0].kind == SyntaxKind.L_PAREN) else 0
                                        var ahi = len(akids) - 1 if (len(akids) > 0 and akids[len(akids) - 1].kind == SyntaxKind.R_PAREN) else len(akids)
                                        var asegs = _split_top_level_commas(akids, alo, ahi)
                                        for asi in range(len(asegs)):
                                            if asegs[asi][0] < asegs[asi][1]:
                                                arity += 1
                                    elif ctoks[2].kind == SyntaxKind.L_PAREN:
                                        var cp_u = _find_matching_delim(ctoks, 2, len(ctoks))
                                        if cp_u > 2:
                                            var asegs = _split_top_level_commas(ctoks, 3, cp_u)
                                            for asi in range(len(asegs)):
                                                if asegs[asi][0] < asegs[asi][1]:
                                                    arity += 1
                            if cname.byte_length() > 0:
                                variants.append(cname)
                                if kind == SyntaxKind.DECL_UNION:
                                    if not has_case_parens:
                                        if self._collect_deferred_type_diags:
                                            deferred_diags.append(
                                                (
                                                    String("E_UNION_CASE_PARENS"),
                                                    String(
                                                        t"union case '{cname}' must have parentheses; add '()' for a case without a payload"
                                                    ),
                                                    cname_start,
                                                    cname_end,
                                                )
                                            )
                                        elif not to_file_scope:
                                            _ = self._emit_error(
                                                String("E_UNION_CASE_PARENS"),
                                                String(
                                                    t"union case '{cname}' must have parentheses; add '()' for a case without a payload"
                                                ),
                                                cname_start,
                                                cname_end,
                                            )
                                elif kind == SyntaxKind.DECL_ENUM and has_case_parens:
                                    if self._collect_deferred_type_diags:
                                        deferred_diags.append(
                                            (
                                                String("E_ENUM_CASE_PAYLOAD"),
                                                String(
                                                    t"enum case '{cname}' cannot have a payload; use 'union' instead of 'enum'"
                                                ),
                                                cname_start,
                                                ctoks[1].abs_end,
                                            )
                                        )
                                    elif not to_file_scope:
                                        _ = self._emit_error(
                                            String("E_ENUM_CASE_PAYLOAD"),
                                            String(
                                                t"enum case '{cname}' cannot have a payload; use 'union' instead of 'enum'"
                                            ),
                                            cname_start,
                                            ctoks[1].abs_end,
                                        )
                                variant_arities.append(arity)
                elif ck == SyntaxKind.DECL_FUNC:
                    var msig = self._register_fn_sig(
                        ctx, arena, ch, boff, add_to_local_fn_sigs=False
                    )
                    if case .some(ref ms) = msig:
                        var is_deinit_self = False
                        var has_self_arg = False
                        for mai in range(len(ms.args)):
                            if ms.args[mai].name == "self":
                                has_self_arg = True
                                if ms.args[mai].convention == ArgConvention.DEINIT:
                                    is_deinit_self = True
                                break
                        if ms.name == "__deinit__":
                            if life_info.destroy_mode == BODY_DESTROY_TRIVIAL:
                                life_info.destroy_mode = BODY_DESTROY_EXPLICIT
                        elif is_deinit_self:
                            var seen_dm = False
                            for dmi in range(len(life_info.deinit_methods)):
                                if life_info.deinit_methods[dmi] == ms.name:
                                    seen_dm = True
                                    break
                            if not seen_dm:
                                life_info.deinit_methods.append(ms.name)
                        mem_map[ms.name] = _MemberInfo(
                            type_name=ms.return_type,
                            type_id=TypeId.INVALID,
                            is_mut=False,
                            is_type_value=False,
                            is_indeterminate=False,
                            is_method=True,
                            is_deinit_method=is_deinit_self,
                            is_static_method=not has_self_arg,
                        )
                elif (
                    ck == SyntaxKind.DECL_STRUCT
                    or ck == SyntaxKind.DECL_TRAIT
                    or ck == SyntaxKind.DECL_ENUM
                    or ck == SyntaxKind.DECL_UNION
                ):
                    var nested = self._preregister_type_decl(
                        ctx, arena, ch, boff, ck, to_file_scope=False
                    )
                    if nested[0].byte_length() > 0:
                        mem_map[nested[0]] = _MemberInfo(
                            type_name=nested[0],
                            type_id=nested[1],
                            is_mut=False,
                            is_type_value=True,
                            is_indeterminate=False,
                            is_method=False,
                            decl_id=nested[2],
                        )
                boff += clen

        if tname.byte_length() > 0:
            if self._mutate_tables:
                self.tables_ptr[].local_struct_members[tname] = mem_map^
            else:
                self._overlay_struct_members[tname] = mem_map^
            var hdr_t_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
            if case .some(htp) = hdr_t_opt:
                var htoks = List[_FlatTok]()
                _collect_leaf_non_trivia(arena, htp[0], abs_off + htp[1], htoks, True)
                var hi = 0
                var hn = len(htoks)
                while hi < hn and htoks[hi].kind != SyntaxKind.L_PAREN and htoks[hi].kind != SyntaxKind.COLON and htoks[hi].kind != SyntaxKind.KW_WHERE:
                    if htoks[hi].kind == SyntaxKind.L_BRACKET:
                        var cb = _find_matching_delim(htoks, hi, hn)
                        if cb > hi:
                            hi = cb + 1
                            continue
                    hi += 1
                if hi < hn and htoks[hi].kind == SyntaxKind.L_PAREN:
                    var cp = _find_matching_delim(htoks, hi, hn)
                    if cp > hi + 1:
                        var trait_txt = _join_tok_text(arena, htoks, hi + 1, cp)
                        var traits = List[String]()
                        var copied_ex_t = False
                        if len(self._overlay_struct_traits) > 0:
                            if case .some(ref ex_t) = self._overlay_struct_traits.find(tname):
                                traits = ex_t.copy()
                                copied_ex_t = True
                        if not copied_ex_t:
                            if case .some(ref ex_t) = self.tables_ptr[].local_struct_traits.find(tname):
                                traits = ex_t.copy()
                        self._collect_trait_names_from_text(trait_txt, traits)
                        if (
                            kind == SyntaxKind.DECL_TRAIT
                            and _has_explicit_destroy_decorator(arena, decl_handle)
                            and _has_name(traits, String("Deinitable"))
                        ):
                            if self._collect_deferred_type_diags:
                                deferred_diags.append(
                                    (
                                        String("E_EXPLICIT_DESTROY_DEINITABLE"),
                                        String("@explicit_destroy cannot be used on a trait that conforms to Deinitable"),
                                        abs_off,
                                        htoks[hi].abs_start,
                                    )
                                )
                            elif not to_file_scope:
                                _ = self._emit_error(
                                    String("E_EXPLICIT_DESTROY_DEINITABLE"),
                                    String("@explicit_destroy cannot be used on a trait that conforms to Deinitable"),
                                    abs_off,
                                    htoks[hi].abs_start,
                                )
                        if len(traits) > 0:
                            if self._mutate_tables:
                                self.tables_ptr[].local_struct_traits[tname] = traits^
                            else:
                                self._overlay_struct_traits[tname] = traits^
                        # Detect `not Deinitable [else "..."]` or `Deinitable where False [else "..."]`.
                        var lin_info = _detect_linear_trait_clause(arena, htoks, hi + 1, cp)
                        if lin_info[0]:
                            life_info.destroy_mode = BODY_DESTROY_LINEAR
                            if lin_info[1]:
                                life_info.custom_else_message = lin_info[1]
            if kind == SyntaxKind.DECL_STRUCT or kind == SyntaxKind.DECL_EXTENSION:
                if self._mutate_tables:
                    self.tables_ptr[].local_struct_life_infos[tname] = life_info^
                else:
                    self._overlay_struct_life_infos[tname] = life_info^
            if is_enum_or_union:
                var e_info = _EnumOrUnionInfo(
                    tname,
                    tdecl,
                    variants,
                    kind == SyntaxKind.DECL_UNION,
                    enum_is_exhaustive,
                    variant_arities,
                )
                if self._mutate_tables:
                    self.tables_ptr[].enum_infos[tname] = e_info^
                else:
                    self._overlay_enum_infos[tname] = e_info^
            if to_file_scope and kind != SyntaxKind.DECL_EXTENSION:
                var sym = ctx.intern_sym(tname)
                self._set_file_sym(
                    tname,
                    LocalBinding(
                        name=sym,
                        name_str=tname,
                        type_id=tty,
                        type_name=tname,
                        decl_id=tdecl,
                        is_mut=False,
                        is_param=False,
                        is_comptime=True,
                        decl_offset=abs_off,
                        decl_len=arena.child_text_len(decl_handle),
                        scope_depth=UInt32(0),
                        is_indeterminate=False,
                        is_type_value=True,
                    ),
                )
        if self._collect_deferred_type_diags:
            self.tables_ptr[].top_level_type_infos[abs_off] = _TopLevelTypeInfo(
                tname, tdecl, is_enum_or_union, gparams, deferred_diags
            )
        return (tname, tty, tdecl, is_enum_or_union, gparams^)

    def _preregister_top_level_decl(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        node: GreenHandle,
        abs_off: UInt32,
    ):
        if not node.is_node():
            return
        var k = arena.child_kind(node)
        if k == SyntaxKind.IMPORT_STMT:
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            if case .some(hp) = hdr_opt:
                var toks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
                if len(toks) > 0:
                    self._bind_local_import_tokens(
                        ctx, arena, toks, 0, len(toks), to_file_scope=True
                    )
            return
        if k == SyntaxKind.DECL_FUNC:
            _ = self._register_fn_sig(ctx, arena, node, abs_off)
            return
        if (
            k == SyntaxKind.DECL_STRUCT
            or k == SyntaxKind.DECL_TRAIT
            or k == SyntaxKind.DECL_ENUM
            or k == SyntaxKind.DECL_UNION
            or k == SyntaxKind.DECL_EXTENSION
        ):
            _ = self._preregister_type_decl(
                ctx, arena, node, abs_off, k, to_file_scope=True
            )
            return
        if (
            k == SyntaxKind.DECL_ALIAS
            or k == SyntaxKind.DECL_COMPTIME
            or k == SyntaxKind.DECL_VAR
        ):
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            if case .some(hp) = hdr_opt:
                var toks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
                if len(toks) >= 2:
                    var is_ct = (
                        k == SyntaxKind.DECL_ALIAS
                        or k == SyntaxKind.DECL_COMPTIME
                    )
                    var decl_s = 1
                    if toks[0].kind == SyntaxKind.KW_REF and decl_s < len(toks):
                        if toks[decl_s].kind == SyntaxKind.SUBSCRIPT_LIST:
                            decl_s += 1
                    var eq_i = _find_top_level_tok(toks, decl_s, len(toks), SyntaxKind.EQUAL)
                    var lhs_end = eq_i if eq_i >= 0 else len(toks)
                    var col_i = _find_top_level_tok(toks, decl_s, lhs_end, SyntaxKind.COLON)
                    var pat_end = col_i if col_i >= 0 else lhs_end
                    var psegs = _split_top_level_commas(toks, decl_s, pat_end)
                    if len(psegs) > 1 or (
                        decl_s < pat_end
                        and (
                            toks[decl_s].kind == SyntaxKind.L_PAREN
                            or toks[decl_s].kind == SyntaxKind.SUBSCRIPT_LIST
                        )
                    ):
                        self._bind_pattern_names(
                            ctx,
                            arena,
                            toks,
                            decl_s,
                            pat_end,
                            TypeId.INVALID,
                            String(""),
                            DeclId.INVALID,
                            is_mut=not is_ct,
                            is_indet=True,
                            to_file_scope=True,
                        )
                    elif decl_s < len(toks) and _is_ident_token_kind(toks[decl_s].kind):
                        var nm = _strip_backticks(_node_text(arena, toks[decl_s].handle))
                        if nm.byte_length() > 0 and nm != "_":
                            var tbase = (
                                _extract_target_type_base(arena, toks, eq_i + 1, len(toks))
                                if is_ct and eq_i >= 0 and eq_i + 1 < len(toks)
                                else String("")
                            )
                            var has_tbase = tbase.byte_length() > 0
                            if has_tbase:
                                self._set_local_alias(nm, tbase)
                            elif is_ct and eq_i >= 0 and eq_i + 1 < len(toks):
                                var raw_rhs = _join_tok_text(arena, toks, eq_i + 1, len(toks))
                                if _is_conditional_alias_expr(raw_rhs):
                                    self._set_local_alias(nm, raw_rhs)
                            var sym = ctx.intern_sym(nm)
                            var ty_nm = tbase if has_tbase else nm
                            var ty = _intern_type_for_name(self.body, ty_nm)
                            self._set_file_sym(
                                nm,
                                LocalBinding(
                                    name=sym,
                                    name_str=nm,
                                    type_id=ty,
                                    type_name=nm,
                                    decl_id=DeclId.INVALID,
                                    is_mut=not is_ct,
                                    is_param=False,
                                    is_comptime=is_ct,
                                    decl_offset=toks[decl_s].abs_start,
                                    decl_len=toks[decl_s].abs_end - toks[decl_s].abs_start,
                                    scope_depth=UInt32(0),
                                    is_indeterminate=is_ct,
                                    is_type_value=has_tbase,
                                ),
                            )

    def _check_fn_decl(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        decl_handle: GreenHandle,
        abs_off: UInt32,
        decl_id: DeclId = DeclId.INVALID,
        is_method: Bool = False,
        already_registered: Bool = False,
    ):
        var sig_opt: Optional[DeclSignature] = None
        var used_cached_sig = False
        if len(self.fn_stack) == 0 and not self._collect_deferred_type_diags:
            if case .some(ref cached_sig) = self.tables_ptr[].top_level_fn_sigs.find(
                abs_off
            ):
                sig_opt = Optional(cached_sig.copy())
                used_cached_sig = True
        if not used_cached_sig:
            sig_opt = self._register_fn_sig(
                ctx,
                arena,
                decl_handle,
                abs_off,
                decl_id,
                add_to_local_fn_sigs=(
                    not is_method
                    and not already_registered
                    and len(self.fn_stack) == 0
                ),
            )
        var fn_name = sig_opt.value().name if sig_opt else String("")
        if len(self.fn_stack) > 0 and fn_name.byte_length() > 0:
            self._bind_local(
                ctx,
                fn_name,
                TypeId.INVALID,
                fn_name,
                abs_offset=abs_off,
                length=UInt32(0),
                is_indeterminate=True,
            )
        var ret_name = sig_opt.value().return_type if sig_opt else String("")
        var has_exp_ret = sig_opt.value().has_explicit_return if sig_opt else False
        var raises = sig_opt.value().raises if sig_opt else False
        var is_init = sig_opt.value().is_init if sig_opt else False
        var is_async = sig_opt.value().is_async if sig_opt else False

        var fn_name_start = abs_off
        var fn_name_end = abs_off + arena.child_text_len(decl_handle)
        var hdr_span_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
        if case .some(hp_sp) = hdr_span_opt:
            var htoks_sp = _collect_non_trivia(arena, hp_sp[0], abs_off + hp_sp[1])
            for hi in range(len(htoks_sp)):
                var hk = htoks_sp[hi].kind
                if (
                    hk == SyntaxKind.KW_DEF
                    or hk == SyntaxKind.KW_FN
                    or hk == SyntaxKind.KW_ASYNC
                    or hk == SyntaxKind.DECORATOR
                ):
                    continue
                if _is_ident_token_kind(hk):
                    fn_name_start = htoks_sp[hi].abs_start
                    fn_name_end = htoks_sp[hi].abs_end
                    break

        var ret_ty = TypeId.INVALID
        var ret_decl = DeclId.INVALID
        if has_exp_ret and ret_name.byte_length() > 0:
            var rb = _strip_type_params(ret_name)
            var rb_lidx = self._lookup_local_idx(rb)
            if rb == "Self" and len(self.type_stack) > 0:
                ref tf = self.type_stack[len(self.type_stack) - 1]
                ret_ty = tf.type_id
                ret_decl = tf.decl_id
            elif rb_lidx >= 0:
                ret_decl = self.body.bindings[rb_lidx].decl_id
                ret_ty = _intern_type_for_name(self.body, ret_name, ret_decl)
            elif case .some(fb) = self._lookup_file_sym(rb):
                ret_decl = fb.decl_id
                ret_ty = _intern_type_for_name(self.body, ret_name, ret_decl)
            else:
                var rres = self._resolve_symbol_in_scope(ctx, rb)
                if len(rres[0]) > 0:
                    ret_decl = rres[0][0].decl_id
                ret_ty = _intern_type_for_name(self.body, ret_name, ret_decl)

        var is_top_body_root = len(self.fn_stack) == 0 and (
            not is_method or self._is_method_body_root
        )
        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        if not is_top_body_root:
            var fn_reg = self.body.ir.new_region(parent_decl=decl_id)
            var fn_blk = self.body.ir.new_block(fn_reg)
            var regs = List[RegionId]()
            regs.append(fn_reg)
            var fn_sym = self.body.ir.intern_str(fn_name)
            _ = self._emit_body_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.LIT_FN,
                    type_id=ret_ty,
                    callee_decl=decl_id,
                    name_sym=fn_sym,
                    span_start=abs_off,
                    span_end=abs_off + arena.child_text_len(decl_handle),
                ),
                List[ValueId](),
                List[TypeId](),
                regs,
            )
            self.cur_region = fn_reg
            self.cur_block = fn_blk

        var has_named_out = False
        if case .some(ref sig_chk) = sig_opt:
            for ai in range(len(sig_chk.args)):
                if (
                    sig_chk.args[ai].convention == ArgConvention.OUT
                    and sig_chk.args[ai].name != "self"
                ):
                    has_named_out = True
                    break
        var saved_has_mlir = self._has_mlir_op
        var saved_has_ct_intr = self._fn_has_comptime_intrinsic
        self._has_mlir_op = False
        self._fn_has_comptime_intrinsic = False
        self._push_scope()
        self.fn_stack.append(
            _FnFrame(
                ret_type=ret_ty,
                ret_type_name=ret_name,
                ret_decl=ret_decl,
                has_explicit_return=has_exp_ret,
                has_named_out=has_named_out,
                raises=raises,
                is_async=is_async,
                is_init=is_init,
                decl_offset=abs_off,
                decl_len=arena.child_text_len(decl_handle),
                where_traits=_extract_header_where_traits(arena, decl_handle),
            )
        )

        # Bind type/comptime parameters and runtime arguments.
        if case .some(ref sig) = sig_opt:
            for pi in range(len(sig.params)):
                var p = sig.params[pi].copy()
                var pty = _intern_type_for_name(self.body, p.type_name)
                self._bind_local(
                    ctx,
                    p.name,
                    pty,
                    p.type_name,
                    is_param=True,
                    is_comptime=True,
                    abs_offset=abs_off,
                    length=UInt32(0),
                    is_indeterminate=True,
                    is_type_value=(p.type_name == "AnyType" or p.type_name == "TrivialRegisterPassable" or p.type_name == "Copyable" or p.type_name == "Movable"),
                )
            for ai in range(len(sig.args)):
                var a = sig.args[ai].copy()
                var aty_name = a.type_name
                var adecl = DeclId.INVALID
                var a_indet = True
                if a.is_variadic:
                    a_indet = True
                elif a.name == "self" and len(self.type_stack) > 0:
                    ref tf = self.type_stack[len(self.type_stack) - 1]
                    aty_name = tf.type_name
                    adecl = tf.decl_id
                    a_indet = False
                elif aty_name.byte_length() > 0:
                    var ab = _strip_type_params(aty_name)
                    if ab == "Self" and len(self.type_stack) > 0:
                        ref tf = self.type_stack[len(self.type_stack) - 1]
                        aty_name = tf.type_name
                        adecl = tf.decl_id
                        a_indet = False
                    elif case .some(fb) = self._lookup_file_sym(ab):
                        adecl = fb.decl_id
                        a_indet = fb.is_indeterminate
                    else:
                        var ares = self._resolve_symbol_in_scope(ctx, ab)
                        if len(ares[0]) > 0:
                            adecl = ares[0][0].decl_id
                            a_indet = False
                        elif _is_concrete_scalar_type_name(ab):
                            a_indet = False
                var aty = _intern_type_for_name(self.body, aty_name, adecl)
                self._bind_local(
                    ctx,
                    a.name,
                    aty,
                    aty_name,
                    decl_id=adecl,
                    is_mut=(
                        a.convention == ArgConvention.MUT
                        or a.convention == ArgConvention.VAR
                        or a.convention == ArgConvention.OUT
                    ),
                    is_param=True,
                    abs_offset=abs_off,
                    length=UInt32(0),
                    is_indeterminate=a_indet,
                )
                if is_top_body_root and a.name.byte_length() > 0 and a.name != "_":
                    var is_out_self = (
                        a.name == "self" and a.convention == ArgConvention.OUT
                    )
                    var is_deinit_param = a.convention == ArgConvention.DEINIT
                    var is_owned_arg = (
                        not is_deinit_param
                        and (
                            a.convention == ArgConvention.VAR
                            or a.convention == ArgConvention.OWNED
                        )
                    )
                    var is_self_param = a.name == "self"
                    var abase = _strip_type_params(aty_name)
                    var is_self_typed_param = (
                        len(self.type_stack) > 0
                        and abase == self.type_stack[len(self.type_stack) - 1].type_name
                    )
                    var is_field_tracked_param = (
                        is_out_self
                        or is_owned_arg
                        or is_self_param
                        or is_self_typed_param
                    )
                    if is_field_tracked_param:
                        var dmode = BODY_DESTROY_TRIVIAL
                        var cmsg: Optional[String] = None
                        var dm_methods = List[String]()
                        var fmetas = List[BodyFieldMeta]()
                        var found_sli = False
                        if len(self._overlay_struct_life_infos) > 0:
                            if case .some(ref sli) = self._overlay_struct_life_infos.find(abase):
                                found_sli = True
                                if is_owned_arg:
                                    dmode = sli.destroy_mode
                                    cmsg = sli.custom_else_message.copy()
                                    dm_methods = sli.deinit_methods.copy()
                                for fi in range(len(sli.fields)):
                                    var f_init = not is_out_self
                                    fmetas.append(
                                        BodyFieldMeta(
                                            sli.fields[fi][0],
                                            BODY_DESTROY_TRIVIAL,
                                            None,
                                            f_init,
                                        )
                                    )
                        if not found_sli:
                            if case .some(ref sli) = self.tables_ptr[].local_struct_life_infos.find(abase):
                                found_sli = True
                                if is_owned_arg:
                                    dmode = sli.destroy_mode
                                    cmsg = sli.custom_else_message.copy()
                                    dm_methods = sli.deinit_methods.copy()
                                for fi in range(len(sli.fields)):
                                    var f_init = not is_out_self
                                    fmetas.append(
                                        BodyFieldMeta(
                                            sli.fields[fi][0],
                                            BODY_DESTROY_TRIVIAL,
                                            None,
                                            f_init,
                                        )
                                    )
                        var init_state = (
                            (found_sli and len(fmetas) == 0)
                            if is_out_self
                            else True
                        )
                        if (
                            is_out_self
                            or dmode == BODY_DESTROY_LINEAR
                            or (
                                (
                                    is_self_param
                                    or is_self_typed_param
                                    or a.convention == ArgConvention.DEINIT
                                )
                                and len(fmetas) > 0
                            )
                        ):
                            self.body.var_metas.append(
                                BodyVarMeta(
                                    name=a.name,
                                    decl_id=adecl,
                                    type_name=aty_name,
                                    destroy_mode=dmode,
                                    custom_else_message=cmsg,
                                    deinit_methods=dm_methods,
                                    fields=fmetas,
                                    initially_initialized=init_state,
                                    is_linear_obligation=(dmode == BODY_DESTROY_LINEAR),
                                    is_indeterminate=a_indet or self._has_mlir_op,
                                    decl_offset=self.body.rel_offset(abs_off),
                                    decl_len=UInt32(0),
                                )
                            )

        if is_top_body_root:
            var acc_txt = _extract_header_accesses(arena, decl_handle)
            if acc_txt.byte_length() > 0:
                self.body.access_contract_text = acc_txt^

        if (
            is_top_body_root
            and has_exp_ret
            and "origin_of(" in ret_name
            and "ImmOrigin(" not in ret_name
            and "_get_owned_interior" not in ret_name
        ):
            var rp_pos = ret_name.find("origin_of(")
            if case .some(opi) = rp_pos:
                var inner_s = opi + 10
                var inner_e = ret_name.find(")", inner_s)
                if case .some(ce_i) = inner_e:
                    var arg_nm = _trim(String(ret_name[byte=inner_s:ce_i]))
                    if arg_nm.byte_length() > 0 and "," not in arg_nm and "." not in arg_nm:
                        if case .some(ref sig_rp) = sig_opt:
                            for ai in range(len(sig_rp.args)):
                                ref a_rp = sig_rp.args[ai]
                                if a_rp.name == arg_nm and a_rp.convention == ArgConvention.READ:
                                    var at_rp = _strip_outer_parens(a_rp.type_name)
                                    var is_gen_t = False
                                    for pi in range(len(sig_rp.params)):
                                        if sig_rp.params[pi].name == at_rp:
                                            var pt_c = sig_rp.params[pi].type_name
                                            if (
                                                "RegisterPassable" not in pt_c
                                                and "NonRegisterPassable" not in pt_c
                                                and "AnyType" not in pt_c
                                                and (pt_c == "Movable" or pt_c == "Copyable" or pt_c == "Deinitable")
                                            ):
                                                is_gen_t = True
                                            break
                                    if is_gen_t:
                                        var rp_start = abs_off
                                        if case .some(hp_rp) = _find_child(arena, decl_handle, SyntaxKind.HEADER):
                                            var rptoks = List[_FlatTok]()
                                            _collect_leaf_non_trivia(arena, hp_rp[0], abs_off + hp_rp[1], rptoks, True)
                                            for rti in range(len(rptoks)):
                                                if _node_text(arena, rptoks[rti].handle) == "origin_of":
                                                    rp_start = rptoks[rti].abs_start
                                                    break
                                        _ = self._emit_error(
                                            String("E_REG_PASSABLE_ORIGIN_RET"),
                                            String(
                                                t"cannot return '{arg_nm}'s origin, because it might expand to a RegisterPassable type; use a 'ref' argument with an ImmOrigin instead"
                                            ),
                                            rp_start,
                                            rp_start + UInt32(9),
                                        )
                                    break

        # Inline body after `:` or indented `BLOCK`.
        var has_inline_body = False
        var inline_may_fall_through = True
        var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
        if case .some(hp) = hdr_opt:
            var htoks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
            var col_i = _find_top_level_tok(htoks, 0, len(htoks), SyntaxKind.COLON)
            if col_i >= 0 and col_i + 1 < len(htoks):
                has_inline_body = True
                inline_may_fall_through = _stmt_slice_may_fall_through(
                    arena, htoks, col_i + 1, len(htoks)
                )
                self._check_single_stmt(ctx, arena, htoks, col_i + 1, len(htoks))

        var blk_opt = _find_child(arena, decl_handle, SyntaxKind.BLOCK)
        var blk_may_fall_through = True
        if case .some(bp) = blk_opt:
            blk_may_fall_through = _block_may_fall_through(
                arena, bp[0], abs_off + bp[1]
            )
            self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])

        var is_generator_fn = (
            len(self.fn_stack) > 0
            and self.fn_stack[len(self.fn_stack) - 1].is_generator
        )
        var in_trait = (
            len(self.type_stack) > 0
            and self.type_stack[len(self.type_stack) - 1].is_trait
        )
        if (
            has_exp_ret
            and not has_named_out
            and not is_init
            and not is_generator_fn
            and not in_trait
            and not self._has_mlir_op
            and not self.body.has_indeterminate
            and not self._fn_has_comptime_intrinsic
            and ret_name.byte_length() > 0
            and ret_name != "None"
            and ret_name != "NoneType"
            and ret_name != "Never"
            and (has_inline_body or Bool(blk_opt))
        ):
            var falls_through = (
                blk_may_fall_through
                if Bool(blk_opt)
                else inline_may_fall_through
            )
            if falls_through:
                # upstream: Mojo/lib/MojoParser/ParserStmts.cpp (return expected at end of function with results)
                _ = self._emit_error(
                    String("E_MISSING_RETURN"),
                    String("return expected at end of function with results"),
                    fn_name_start,
                    fn_name_end,
                )

        if is_top_body_root and self._has_mlir_op:
            for vmi in range(len(self.body.var_metas)):
                self.body.var_metas[vmi].is_indeterminate = True

        self._has_mlir_op = saved_has_mlir
        self._fn_has_comptime_intrinsic = saved_has_ct_intr
        _ = self.fn_stack.pop()
        self._pop_scope()
        self.cur_block = prev_blk
        self.cur_region = prev_reg

    # upstream: Mojo/lib/MojoParser/StructEmitter.cpp
    def _check_type_decl(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        decl_handle: GreenHandle,
        abs_off: UInt32,
        kind: SyntaxKind,
    ):
        var tname = String("")
        var tty = TypeId.INVALID
        var tdecl = DeclId.INVALID
        var is_enum_or_union = False
        var gparams = List[Tuple[String, String, UInt32, UInt32]]()
        var used_cached_type_info = False
        if not self._collect_deferred_type_diags:
            if case .some(ref cached_ti) = self.tables_ptr[].top_level_type_infos.find(
                abs_off
            ):
                used_cached_type_info = True
                tname = cached_ti.tname
                tdecl = cached_ti.decl_id
                is_enum_or_union = cached_ti.is_enum_or_union
                gparams = cached_ti.gparams.copy()
                tty = _intern_type_for_name(self.body, tname, tdecl)
                for ddi in range(len(cached_ti.deferred_diags)):
                    ref dd = cached_ti.deferred_diags[ddi]
                    _ = self._emit_error(dd[0], dd[1], dd[2], dd[3])
        if not used_cached_type_info:
            var info = self._preregister_type_decl(
                ctx, arena, decl_handle, abs_off, kind, to_file_scope=False
            )
            tname = info[0]
            tty = info[1]
            tdecl = info[2]
            is_enum_or_union = info[3]
            gparams = info[4].copy()

        var op_k = CoreOpKind.LIT_STRUCT
        if kind == SyntaxKind.DECL_TRAIT:
            op_k = CoreOpKind.LIT_TRAIT
        elif kind == SyntaxKind.DECL_ENUM:
            op_k = CoreOpKind.LIT_ENUM
        elif kind == SyntaxKind.DECL_UNION:
            op_k = CoreOpKind.LIT_UNION
        elif kind == SyntaxKind.DECL_EXTENSION:
            op_k = CoreOpKind.LIT_EXTENSION

        var tsym = self.body.ir.intern_str(tname)
        var treg = self.body.ir.new_region(parent_decl=tdecl)
        var tblk = self.body.ir.new_block(treg)
        var regs = List[RegionId]()
        regs.append(treg)
        _ = self._emit_body_op(
            self.cur_block,
            CoreOp.make(
                op_k,
                type_id=tty,
                callee_decl=tdecl,
                name_sym=tsym,
                span_start=abs_off,
                span_end=abs_off + arena.child_text_len(decl_handle),
            ),
            List[ValueId](),
            List[TypeId](),
            regs,
        )

        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        self.cur_region = treg
        self.cur_block = tblk
        var frame = _TypeCtxFrame(
            tname,
            tty,
            tdecl,
            is_enum_or_union,
            kind == SyntaxKind.DECL_TRAIT,
            _has_decorator_substr(
                arena, decl_handle, "__allow_legacy_any_origin_fields"
            ),
        )
        if len(self._overlay_struct_members) > 0:
            if case .some(ref mems) = self._overlay_struct_members.find(tname):
                frame.members = mems.copy()
        if len(frame.members) == 0:
            if case .some(ref mems) = self.tables_ptr[].local_struct_members.find(
                tname
            ):
                frame.members = mems.copy()
        self.type_stack.append(frame^)
        self._push_scope()

        # Bind generic parameters inside the type body scope as well (`dtype`, `T`, `Elt`, ...).
        for gi in range(len(gparams)):
            var gp = gparams[gi].copy()
            var gty = (
                _intern_type_for_name(self.body, gp[1])
                if gp[1].byte_length() > 0
                else TypeId.INVALID
            )
            self._bind_local(
                ctx,
                gp[0],
                gty,
                gp[1],
                is_param=True,
                is_comptime=True,
                abs_offset=gp[2],
                length=gp[3],
                is_indeterminate=True,
            )
        if kind == SyntaxKind.DECL_EXTENSION and tdecl.is_valid():
            var ext_params = List[Tuple[String, String]]()
            var tsig_idx = self._sig_idx(ctx, tdecl)
            if self.sig_cache_ptr[].sig_entries[tsig_idx].is_known():
                ref tsig = self.sig_cache_ptr[].sig_entries[tsig_idx].value.value()
                for pi in range(len(tsig.params)):
                    ext_params.append((tsig.params[pi].name, tsig.params[pi].type_name))
            # Supplement from target struct CST header so params following `#` comments
            # (dropped by `sig/builder.mojo`) remain visible as `Self.<param>` inside `__extension`.
            if case .some(ref tbind) = ctx.state._decl_bindings.find(tdecl):
                if tbind.file_id.is_valid() and tbind.item_idx >= 0:
                    if case .some(ref ttree) = ctx.state._item_trees.find(tbind.file_id):
                        var ti_idx = Int(tbind.item_idx)
                        if ti_idx < len(ttree.items):
                            if case .some(ref tgt) = ctx.state._green_trees.find(tbind.file_id):
                                var thdr = _extract_type_decl_name_and_params(
                                    tgt.arena[],
                                    ttree.items[ti_idx].node_handle,
                                    ttree.items[ti_idx].anchor_rel_offset,
                                )
                                for pi in range(len(thdr[1])):
                                    var pnm = thdr[1][pi][0]
                                    var pty = thdr[1][pi][1]
                                    var seen_p = False
                                    for ep_i in range(len(ext_params)):
                                        if ext_params[ep_i][0] == pnm:
                                            seen_p = True
                                            break
                                    if not seen_p and pnm.byte_length() > 0:
                                        ext_params.append((pnm, pty))
            for pi in range(len(ext_params)):
                var tp_name = ext_params[pi][0]
                var tp_type = ext_params[pi][1]
                var bound_already = False
                for gi in range(len(gparams)):
                    if gparams[gi][0] == tp_name:
                        bound_already = True
                        break
                if not bound_already and tp_name.byte_length() > 0:
                    var tpty = (
                        _intern_type_for_name(self.body, tp_type)
                        if tp_type.byte_length() > 0
                        else TypeId.INVALID
                    )
                    self._bind_local(
                        ctx,
                        tp_name,
                        tpty,
                        tp_type,
                        is_param=True,
                        is_comptime=True,
                        abs_offset=abs_off,
                        length=UInt32(0),
                        is_indeterminate=True,
                    )
                    if len(self.type_stack) > 0:
                        self.type_stack[len(self.type_stack) - 1].members[tp_name] = _MemberInfo(
                            type_name=tp_type,
                            type_id=tpty,
                            is_mut=False,
                            is_type_value=False,
                            is_indeterminate=True,
                            is_method=False,
                        )

        var blk_opt = _find_child(arena, decl_handle, SyntaxKind.BLOCK)
        if case .some(bp) = blk_opt:
            var blk = bp[0]
            var boff = abs_off + bp[1]
            # Check methods inside the type with `is_method=True` so they don't overwrite top-level `local_fn_sigs`.
            var pending_allow_legacy = False
            for i in range(arena.node_child_count(blk)):
                var ch = arena.node_child_at(blk, i)
                var ck = arena.child_kind(ch)
                var clen = arena.child_text_len(ch)
                if ck == SyntaxKind.DECL_FUNC:
                    if self._emit_method_bodies:
                        var mc = _BodyChecker(
                            file_id=self.file_id,
                            file_path=self.file_path,
                            line_index_ptr=self.line_index_ptr,
                            tables_ptr=self.tables_ptr,
                            sig_cache_ptr=self.sig_cache_ptr,
                            options=self.options,
                            cancel=self.cancel,
                            anchor_offset=boff,
                            body_name=tname,
                            fn_decl_id=DeclId.INVALID,
                            has_base_image=self._has_base_image,
                            mutate_tables=False,
                        )
                        mc._is_method_body_root = True
                        mc._emit_method_bodies = True
                        mc.type_stack = List[_TypeCtxFrame](capacity=len(self.type_stack))
                        for tfi in range(len(self.type_stack)):
                            ref src_tf = self.type_stack[tfi]
                            var re_ty = (
                                _intern_type_for_name(mc.body, src_tf.type_name, src_tf.decl_id)
                                if src_tf.type_name.byte_length() > 0
                                else TypeId.INVALID
                            )
                            var new_tf = _TypeCtxFrame(
                                src_tf.type_name,
                                re_ty,
                                src_tf.decl_id,
                                src_tf.is_enum_or_union,
                                src_tf.is_trait,
                                src_tf.allow_legacy_any_origin,
                            )
                            new_tf.members = src_tf.members.copy()
                            mc.type_stack.append(new_tf^)
                        # Seed enclosing type generic params & imports into method scope with fresh TypeIds.
                        mc._push_scope()
                        for si in range(len(self.scopes)):
                            for entry in self.scopes[si].names.items():
                                ref b = self.body.bindings[entry.value]
                                if b.is_comptime:
                                    var b_re_ty = (
                                        _intern_type_for_name(mc.body, b.type_name, b.decl_id)
                                        if b.type_name.byte_length() > 0
                                        else TypeId.INVALID
                                    )
                                    mc._bind_local(
                                        ctx,
                                        b.name_str,
                                        b_re_ty,
                                        b.type_name,
                                        b.decl_id,
                                        b.is_mut,
                                        b.is_param,
                                        True,
                                        b.is_origin,
                                        self.body.anchor_offset + b.decl_offset,
                                        b.decl_len,
                                        b.is_indeterminate,
                                        b.is_type_value,
                                    )
                        mc._check_fn_decl(ctx, arena, ch, boff, is_method=True)
                        mc._pop_scope()
                        mc._finalize_ir_contiguity()
                        mc^.drain_bodies_into(self.extra_bodies)
                    else:
                        self._check_fn_decl(ctx, arena, ch, boff, is_method=True)
                    pending_allow_legacy = False
                elif ck == SyntaxKind.TRIVIA_GROUP:
                    self._check_item_node(ctx, arena, ch, boff)
                elif ck == SyntaxKind.DECORATOR:
                    if "__allow_legacy_any_origin_fields" in _node_text(arena, ch):
                        pending_allow_legacy = True
                else:
                    var prev_pend_allow = self._cur_field_allow_legacy_any_origin
                    if ck == SyntaxKind.DECL_VAR and pending_allow_legacy:
                        self._cur_field_allow_legacy_any_origin = True
                    pending_allow_legacy = False
                    self._check_item_node(ctx, arena, ch, boff)
                    self._cur_field_allow_legacy_any_origin = prev_pend_allow
                boff += clen

        self._pop_scope()
        _ = self.type_stack.pop()
        self.cur_block = prev_blk
        self.cur_region = prev_reg


# ===-----------------------------------------------------------------------===#
# Public Entry Points (`docs/v4/wave5_contracts.md` §4)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/IREmitter.cpp
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
def check_body(
    mut ctx: ResolverContext,
    file_id: FileId,
    fn_node_handle: GreenHandle,
    anchor_offset: UInt32,
    base_types: List[TypeId],
    base_origins: List[OriginRef],
    cancel: CancelToken,
    options: CheckBodyOptions = CheckBodyOptions(),
) -> AnalysisResult[TypedBody]:
    """Bidirectionally check one function/struct/enum/union body and emit CoreIR."""
    _ = base_types
    _ = base_origins
    if cancel.is_cancelled():
        return AnalysisResult[TypedBody].indeterminate(
            IndeterminateReason.CANCELLED
        )

    var gt_opt = ctx.green_tree_for_file(file_id)
    if not gt_opt:
        return AnalysisResult[TypedBody].indeterminate(
            IndeterminateReason.UPSTREAM_ERROR
        )
    var gt = gt_opt.value().copy()
    var full_text = gt.render()
    var line_index = FileLineIndex(full_text)
    var fpath = options.file_path
    if fpath.byte_length() == 0:
        if case .some(p) = ctx.state.vfs.path_for_file_id(file_id):
            fpath = p

    var mod_name = options.module_name
    if mod_name.byte_length() == 0:
        mod_name = ctx.state._derive_module_name_for_file(file_id)
    var scope = ModuleScope(ScopeKind.SOURCE_MODULE, mod_name, file_id)
    var prelude_scope: Optional[ModuleScope] = None
    var ms_res = module_scope(ctx, mod_name)
    if ms_res.is_known():
        scope = ms_res.value.value().copy()
        if scope.kind == ScopeKind.BASE_MODULE:
            var prel_res = module_scope(ctx, String(PRELUDE_MODULE_NAME))
            if prel_res.is_known():
                prelude_scope = Optional(prel_res.value.value().copy())
    else:
        var prel_res = module_scope(ctx, String(PRELUDE_MODULE_NAME))
        if prel_res.is_known():
            scope = prel_res.value.value().copy()

    var has_base = Bool(ctx.state.base_image)
    var sig_cache = SigMemoCache()
    var tables = FileSemaTables(
        file_id=file_id,
        file_path=fpath,
        mod_name=mod_name,
        has_base_image=has_base,
        scope=scope,
        prelude_scope=prelude_scope,
    )
    var tables_ptr = Pointer(to=tables).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var sig_cache_ptr = Pointer(to=sig_cache).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var li_ptr = Pointer(to=line_index).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var checker = _BodyChecker(
        file_id=file_id,
        file_path=fpath,
        line_index_ptr=li_ptr,
        tables_ptr=tables_ptr,
        sig_cache_ptr=sig_cache_ptr,
        options=options,
        cancel=cancel,
        anchor_offset=anchor_offset,
        body_name=mod_name,
        fn_decl_id=DeclId.INVALID,
        has_base_image=has_base,
        mutate_tables=True,
    )
    checker._check_item_node(ctx, gt.arena[], fn_node_handle, anchor_offset)
    checker._finalize_ir_contiguity()
    _pin_alive(tables)
    _pin_alive(sig_cache)
    _pin_alive(line_index)
    if cancel.is_cancelled():
        return AnalysisResult[TypedBody].indeterminate(
            IndeterminateReason.CANCELLED
        )
    return AnalysisResult[TypedBody].known(checker^.into_body())


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp
def prepare_file_sema_tables(
    mut ctx: ResolverContext,
    file_id: FileId,
    tree: GreenTree,
    line_index: FileLineIndex,
    cancel: CancelToken,
    options: CheckBodyOptions,
    mut sig_cache: SigMemoCache,
) -> FileSemaTables:
    """Build Pass-1 `FileSemaTables` once for a file (clearing `TypeId`s on signatures)."""
    var fpath = options.file_path
    if fpath.byte_length() == 0:
        if case .some(p) = ctx.state.vfs.path_for_file_id(file_id):
            fpath = p

    var mod_name = options.module_name
    if mod_name.byte_length() == 0:
        mod_name = ctx.state._derive_module_name_for_file(file_id)
    var scope = ModuleScope(ScopeKind.SOURCE_MODULE, mod_name, file_id)
    var prelude_scope: Optional[ModuleScope] = None
    var ms_res = module_scope(ctx, mod_name)
    if ms_res.is_known():
        scope = ms_res.value.value().copy()
        if scope.kind == ScopeKind.BASE_MODULE:
            var prel_res = module_scope(ctx, String(PRELUDE_MODULE_NAME))
            if prel_res.is_known():
                prelude_scope = Optional(prel_res.value.value().copy())
    else:
        var prel_res = module_scope(ctx, String(PRELUDE_MODULE_NAME))
        if prel_res.is_known():
            scope = prel_res.value.value().copy()

    var has_base = Bool(ctx.state.base_image)
    var tables = FileSemaTables(
        file_id=file_id,
        file_path=fpath,
        mod_name=mod_name,
        has_base_image=has_base,
        scope=scope,
        prelude_scope=prelude_scope,
    )
    tables.synced_rev = ctx.db.revision.value
    sig_cache.sync_revision(ctx.db.revision.value)
    if cancel.is_cancelled():
        return tables^

    var li_copy = line_index.copy()
    var tables_ptr = Pointer(to=tables).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var sig_cache_ptr = Pointer(to=sig_cache).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var li_ptr = Pointer(to=li_copy).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var checker = _BodyChecker(
        file_id=file_id,
        file_path=fpath,
        line_index_ptr=li_ptr,
        tables_ptr=tables_ptr,
        sig_cache_ptr=sig_cache_ptr,
        options=options,
        cancel=cancel,
        anchor_offset=UInt32(0),
        body_name=mod_name,
        fn_decl_id=DeclId.INVALID,
        has_base_image=has_base,
        mutate_tables=True,
        collect_deferred_type_diags=True,
    )
    checker._emit_method_bodies = True

    # Pass 1: Pre-register ALL top-level declarations & imports (functions,
    # structs, traits, enums, unions, extensions, comptime aliases, vars,
    # wildcard/relative/multiline imports) so forward references and `_private`
    # sibling decls resolve cleanly in Pass 2.
    var root = tree.root
    var off = UInt32(0)
    var child_count = tree.arena[].node_child_count(root)
    for i in range(child_count):
        var ch = tree.arena[].node_child_at(root, i)
        var tlen = tree.arena[].child_text_len(ch)
        checker._preregister_top_level_decl(ctx, tree.arena[], ch, off)
        off += tlen

    _pin_alive(tables)
    _pin_alive(sig_cache)
    _pin_alive(li_copy)

    # Clear per-body TypeIds on Pass-1 signatures ONCE so Pass-2 bodies never
    # copy/clear `local_fn_sigs` per function or method.
    for fn_entry in tables.local_fn_sigs.items():
        var cleared = List[DeclSignature](capacity=len(fn_entry.value))
        for fi in range(len(fn_entry.value)):
            var fs = fn_entry.value[fi].copy()
            fs.return_type_id = TypeId.INVALID
            for ai in range(len(fs.args)):
                fs.args[ai].type_id = TypeId.INVALID
            cleared.append(fs^)
        tables.local_fn_sigs[fn_entry.key] = cleared^
    for off_entry in tables.top_level_fn_sigs.items():
        var fs = off_entry.value.copy()
        fs.return_type_id = TypeId.INVALID
        for ai in range(len(fs.args)):
            fs.args[ai].type_id = TypeId.INVALID
        tables.top_level_fn_sigs[off_entry.key] = fs^
    return tables^


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp
# upstream: Mojo/lib/MojoParser/IREmitter.cpp
def check_file_bodies_with_tables(
    mut ctx: ResolverContext,
    mut tables: FileSemaTables,
    mut sig_cache: SigMemoCache,
    tree: GreenTree,
    line_index: FileLineIndex,
    cancel: CancelToken,
    options: CheckBodyOptions = CheckBodyOptions(),
    min_byte: UInt32 = UInt32(0),
    max_byte: UInt32 = UInt32.max,
    only_child_indices: Optional[List[Int]] = None,
) -> Tuple[List[TypedBody], List[Diagnostic]]:
    """Run Pass-2 body checking against prebuilt `FileSemaTables` (optionally filtered)."""
    var bodies = List[TypedBody]()
    var all_diags = List[Diagnostic]()
    if cancel.is_cancelled():
        return (bodies^, all_diags^)

    tables.sync_revision(ctx.db.revision.value)
    sig_cache.sync_revision(ctx.db.revision.value)
    var has_idx_filter = Bool(only_child_indices)
    var idx_filter_set = Set[Int]()
    if case .some(ref only_list) = only_child_indices:
        for oi in range(len(only_list)):
            idx_filter_set.add(only_list[oi])
    var is_filtered = (
        has_idx_filter or min_byte > UInt32(0) or max_byte < UInt32.max
    )

    var li_copy = line_index.copy()
    var tables_ptr = Pointer(to=tables).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var sig_cache_ptr = Pointer(to=sig_cache).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var li_ptr = Pointer(to=li_copy).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var file_id = tables.file_id
    var fpath = tables.file_path
    var mod_name = tables.mod_name
    var has_base = tables.has_base_image
    var root = tree.root
    var child_count = tree.arena[].node_child_count(root)

    var checker = _BodyChecker(
        file_id=file_id,
        file_path=fpath,
        line_index_ptr=li_ptr,
        tables_ptr=tables_ptr,
        sig_cache_ptr=sig_cache_ptr,
        options=options,
        cancel=cancel,
        anchor_offset=UInt32(0),
        body_name=mod_name,
        fn_decl_id=DeclId.INVALID,
        has_base_image=has_base,
        mutate_tables=not is_filtered,
    )
    checker._emit_method_bodies = True

    # Pass 2: Check matching top-level items (functions, structs, enums, unions, stmts).
    var off = UInt32(0)
    for i in range(child_count):
        if cancel.is_cancelled() or checker.stop_for_completion:
            break
        var ch = tree.arena[].node_child_at(root, i)
        var tlen = tree.arena[].child_text_len(ch)
        if is_filtered:
            if has_idx_filter and i not in idx_filter_set:
                off += tlen
                continue
            var ch_end = off + tlen
            var overlaps = (
                (ch_end > min_byte and off <= max_byte)
                if tlen > UInt32(0)
                else (off >= min_byte and off <= max_byte)
            )
            if not overlaps:
                off += tlen
                continue
        var ck = tree.arena[].child_kind(ch)
        if ck == SyntaxKind.DECL_FUNC:
            var item_checker = _BodyChecker(
                file_id=file_id,
                file_path=fpath,
                line_index_ptr=li_ptr,
                tables_ptr=tables_ptr,
                sig_cache_ptr=sig_cache_ptr,
                options=options,
                cancel=cancel,
                anchor_offset=off,
                body_name=mod_name,
                fn_decl_id=DeclId.INVALID,
                has_base_image=has_base,
                mutate_tables=False,
            )
            item_checker._emit_method_bodies = True
            item_checker._check_fn_decl(
                ctx, tree.arena[], ch, off, already_registered=True
            )
            item_checker._finalize_ir_contiguity()
            item_checker^.drain_into(bodies, all_diags)
        else:
            checker._check_item_node(ctx, tree.arena[], ch, off)
        off += tlen

    # Include top-level module body, method bodies, & diagnostics.
    checker._finalize_ir_contiguity()
    checker^.drain_into(bodies, all_diags)

    _pin_alive(tables)
    _pin_alive(sig_cache)
    _pin_alive(li_copy)
    return (bodies^, all_diags^)


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp
# upstream: Mojo/lib/MojoParser/IREmitter.cpp
def check_file_bodies_from_tree(
    mut ctx: ResolverContext,
    file_id: FileId,
    tree: GreenTree,
    line_index: FileLineIndex,
    cancel: CancelToken,
    options: CheckBodyOptions = CheckBodyOptions(),
) -> Tuple[List[TypedBody], List[Diagnostic]]:
    """Bidirectionally check every top-level body using an already-parsed `GreenTree`."""
    if cancel.is_cancelled():
        return (List[TypedBody](), List[Diagnostic]())
    var sig_cache = SigMemoCache()
    var tables = prepare_file_sema_tables(
        ctx, file_id, tree, line_index, cancel, options, sig_cache
    )
    return check_file_bodies_with_tables(
        ctx, tables, sig_cache, tree, line_index, cancel, options
    )


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp
# upstream: Mojo/lib/MojoParser/IREmitter.cpp
def check_file_bodies(
    mut ctx: ResolverContext,
    file_id: FileId,
    text: String,
    cancel: CancelToken,
    options: CheckBodyOptions = CheckBodyOptions(),
) -> Tuple[List[TypedBody], List[Diagnostic]]:
    """Parse and bidirectionally check every top-level body in a Mojo source file."""
    if cancel.is_cancelled():
        return (List[TypedBody](), List[Diagnostic]())
    var tree = parse_source(
        text, PARSE_FULL, max_expr_nesting_depth=options.max_expr_nesting_depth
    )
    var line_index = FileLineIndex(text)
    return check_file_bodies_from_tree(
        ctx, file_id, tree, line_index, cancel, options
    )
