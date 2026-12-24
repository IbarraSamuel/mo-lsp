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

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisResult,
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
    BlockId,
    CoreDeclKind,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    CoreTypeStore,
    ERROR_TYPE_ID,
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
    lookup_member,
    module_scope,
    resolve_path,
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
    StructLayout,
    build_decl_signature_from_cst,
    decl_signature,
    struct_layout,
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
    ExprContext,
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
    var is_parametric: Bool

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
        is_parametric: Bool = False,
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
        self.is_parametric = is_parametric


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

    def __init__(
        out self,
        ret_type: TypeId = TypeId.INVALID,
        ret_type_name: String = "",
        ret_decl: DeclId = DeclId.INVALID,
        has_explicit_return: Bool = False,
        raises: Bool = False,
        raises_type: TypeId = TypeId.INVALID,
        is_async: Bool = False,
        is_init: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        decl_len: UInt32 = UInt32(0),
    ):
        self.ret_type = ret_type
        self.ret_type_name = ret_type_name
        self.ret_decl = ret_decl
        self.has_explicit_return = has_explicit_return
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



struct _EnumOrUnionInfo(Copyable, Movable):
    var name: String
    var decl_id: DeclId
    var variants: List[String]

    def __init__(
        out self,
        name: String,
        decl_id: DeclId = DeclId.INVALID,
        variants: List[String] = List[String](),
    ):
        self.name = name
        self.decl_id = decl_id
        self.variants = variants.copy()



struct _MemberInfo(Copyable, Movable):
    var type_name: String
    var type_id: TypeId
    var is_mut: Bool
    var is_type_value: Bool
    var is_indeterminate: Bool
    var is_method: Bool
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
        alias_target: String = "",
        decl_id: DeclId = DeclId.INVALID,
    ):
        self.type_name = type_name
        self.type_id = type_id
        self.is_mut = is_mut
        self.is_type_value = is_type_value
        self.is_indeterminate = is_indeterminate
        self.is_method = is_method
        self.alias_target = alias_target
        self.decl_id = decl_id


struct _TypeCtxFrame(Copyable, Movable):
    var type_name: String
    var type_id: TypeId
    var decl_id: DeclId
    var is_enum_or_union: Bool
    var members: Dict[String, _MemberInfo]

    def __init__(
        out self,
        type_name: String,
        type_id: TypeId,
        decl_id: DeclId,
        is_enum_or_union: Bool = False,
    ):
        self.type_name = type_name
        self.type_id = type_id
        self.decl_id = decl_id
        self.is_enum_or_union = is_enum_or_union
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
    for i in range(start, end):
        var k = toks[i].kind
        if k.is_open_delim():
            depth += 1
        elif k.is_close_delim() and depth > 0:
            depth -= 1
        elif k == SyntaxKind.COMMA and depth == 0:
            if i > seg_start:
                out.append((seg_start, i))
            seg_start = i + 1
    if seg_start < end:
        out.append((seg_start, end))
    return out^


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
            elif cur_k == SyntaxKind.ARROW or cur_k == SyntaxKind.PIPE:
                out += " "
            elif prev_k == SyntaxKind.PIPE:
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
    """Strip balanced outer parentheses `(...)` from a type display string."""
    var cur = _trim(name)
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


def _unwrap_known_stdlib_alias_base(base_name: String) -> String:
    """Map Mojo 1.3.0 stdlib type aliases to their owning struct for member lookup.

    `FrozenBaseImage` does not always preserve `trec.decl_id` across alias chains
    such as `UInt32 -> Scalar[DType.uint32] -> SIMD[DType.uint32, 1]`. Display
    names stay alias-preserving; this is consulted only as a fallback when direct
    `lookup_member` on the alias finds zero hits.
    """
    if (
        base_name == "Scalar"
        or base_name == "Int"
        or base_name == "UInt"
        or base_name == "Byte"
        or base_name == "Index"
        or base_name == "SIMDLength"
        or base_name == "Int8"
        or base_name == "Int16"
        or base_name == "Int32"
        or base_name == "Int64"
        or base_name == "Int128"
        or base_name == "Int256"
        or base_name == "UInt8"
        or base_name == "UInt16"
        or base_name == "UInt32"
        or base_name == "UInt64"
        or base_name == "UInt128"
        or base_name == "UInt256"
        or base_name == "Float16"
        or base_name == "Float32"
        or base_name == "Float64"
        or base_name == "BFloat16"
        or base_name == "Float4_e2m1fn"
        or base_name == "Float8_e4m3fn"
        or base_name == "Float8_e4m3fnuz"
        or base_name == "Float8_e5m2"
        or base_name == "Float8_e5m2fnuz"
        or base_name == "Float8_e8m0fnu"
    ):
        return String("SIMD")
    if base_name == "ImmSpan" or base_name == "MutSpan":
        return String("Span")
    if (
        base_name == "ImmPointer"
        or base_name == "MutPointer"
        or base_name == "UnsafePointer"
        or base_name == "OutParam"
        or base_name == "OpaquePointer"
        or base_name == "ImmOpaquePointer"
        or base_name == "MutOpaquePointer"
    ):
        return String("Pointer")
    if base_name == "reflect":
        return String("Reflected")
    if (
        base_name == "StaticString"
        or base_name == "ImmStringSlice"
        or base_name == "MutStringSlice"
        or base_name == "StringSlice"
        or base_name == "ImmStringSpan"
        or base_name == "MutStringSpan"
    ):
        return String("StringSpan")
    return String("")


def _unwrap_c_numeric_alias(name: String) -> String:
    """Unwrap POSIX/C integer and float typedef aliases for implicit conversions."""
    if name == "c_int" or name == "c_pid_t" or name == "pid_t":
        return String("Int32")
    if name == "c_uint" or name == "in_addr_t":
        return String("UInt32")
    if name == "c_short":
        return String("Int16")
    if name == "c_ushort" or name == "in_port_t":
        return String("UInt16")
    if name == "c_long" or name == "c_longlong" or name == "off_t":
        return String("Int64")
    if name == "c_ulong" or name == "c_ulonglong":
        return String("UInt64")
    if name == "c_ssize_t" or name == "ssize_t" or name == "Py_ssize_t":
        return String("Int")
    if name == "c_size_t" or name == "size_t":
        return String("UInt")
    if name == "c_char" or name == "c_schar":
        return String("Int8")
    if name == "c_uchar":
        return String("UInt8")
    if name == "c_float":
        return String("Float32")
    if name == "c_double":
        return String("Float64")
    return String("")


def _is_simd_like_type_name(name: String) -> Bool:
    var b = _strip_type_params(name)
    if b == "SIMD" or b == "Scalar" or b == "Self._Mask" or b == "_Mask":
        return True
    return _unwrap_known_stdlib_alias_base(b) == "SIMD" and b != "Int" and b != "UInt"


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
                        rk == SyntaxKind.KW_WHERE or rk == SyntaxKind.COLON
                    ):
                        break
                    re += 1
                if re > rs:
                    return (True, _join_tok_text(arena, toks, rs, re))
                return (False, String(""))
        i += 1
    return (False, String(""))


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
            if (
                (
                    toks[s].kind == SyntaxKind.KW_REF
                    or toks[s].kind == SyntaxKind.KW_OUT
                    or toks[s].kind == SyntaxKind.KW_VAR
                    or toks[s].kind == SyntaxKind.KW_MUT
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
    if start + 1 == end:
        return head
    if start + 1 < end and (
        toks[start + 1].kind == SyntaxKind.SUBSCRIPT_LIST
        or toks[start + 1].kind == SyntaxKind.L_BRACKET
    ):
        var j = start + 1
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
    var sym = body.ir.intern_str(name)
    return body.ir.types.struct_type(decl_id, sym)


# ===-----------------------------------------------------------------------===#
# _BodyChecker (stateful per-body checker owning local scopes & IR cursor)
# ===-----------------------------------------------------------------------===#


struct _BodyChecker(Deinitable, not Movable):
    var file_id: FileId
    var file_path: String
    var line_index: FileLineIndex
    var scope: ModuleScope
    var prelude_scope: Optional[ModuleScope]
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
    var enum_infos: Dict[String, _EnumOrUnionInfo]
    var local_decorators: Dict[String, DecoratorInfo]
    var local_fn_sigs: Dict[String, List[DeclSignature]]
    var local_struct_members: Dict[String, Dict[String, _MemberInfo]]
    var local_alias_targets: Dict[String, String]
    var file_scope_symbols: Dict[String, LocalBinding]
    var in_comptime_branch: Bool
    var stop_for_completion: Bool
    var _has_base_image: Bool

    def __init__(
        out self,
        file_id: FileId,
        file_path: String,
        line_index: FileLineIndex,
        scope: ModuleScope,
        options: CheckBodyOptions,
        cancel: CancelToken,
        anchor_offset: UInt32,
        body_name: String,
        fn_decl_id: DeclId,
        has_base_image: Bool,
        prelude_scope: Optional[ModuleScope] = None,
    ):
        self.file_id = file_id
        self.file_path = file_path
        self.line_index = line_index.copy()
        self.options = options.copy()
        self.cancel = cancel.copy()
        self.scope = scope.copy()
        self.prelude_scope = prelude_scope.copy()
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
        self.enum_infos = Dict[String, _EnumOrUnionInfo]()
        self.local_decorators = Dict[String, DecoratorInfo]()
        self.local_fn_sigs = Dict[String, List[DeclSignature]]()
        self.local_struct_members = Dict[String, Dict[String, _MemberInfo]]()
        self.local_alias_targets = Dict[String, String]()
        self.file_scope_symbols = Dict[String, LocalBinding]()
        self.in_comptime_branch = False
        self.stop_for_completion = False
        self._has_base_image = has_base_image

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
                self.line_index,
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

    def _lookup_local(self, name: String) -> Optional[LocalBinding]:
        var i = len(self.scopes) - 1
        while i >= 0:
            if case .some(idx) = self.scopes[i].names.find(name):
                return Optional(self.body.bindings[idx].copy())
            i -= 1
        return None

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
            code, message, abs_start, abs_end, self.line_index, notes, dep
        )

    def _resolve_symbol_in_scope(
        mut self, mut ctx: ResolverContext, name: String
    ) -> Tuple[List[ResolvedSymbol], IndeterminateReason]:
        var res = resolve_path(ctx, self.scope, name)
        if res.is_indeterminate():
            return (List[ResolvedSymbol](), res.reason)
        if res.is_known():
            var hits = res.value.value().copy()
            if len(hits) > 0:
                return (hits^, IndeterminateReason.NONE)
        # When checking a `std.*` source file whose module name resolves to a
        # prebuilt `BASE_MODULE` (which sets `has_prelude_fallback=False`),
        # still resolve implicit `std.prelude` symbols.
        if self.scope.kind == ScopeKind.BASE_MODULE:
            if case .some(ref ps) = self.prelude_scope:
                var pres = resolve_path(ctx, ps, name)
                if pres.is_known():
                    var phits = pres.value.value().copy()
                    if len(phits) > 0:
                        return (phits^, IndeterminateReason.NONE)
            elif self.scope.name != PRELUDE_MODULE_NAME:
                var prel_res = module_scope(ctx, String(PRELUDE_MODULE_NAME))
                if prel_res.is_known():
                    var pscope = prel_res.value.value().copy()
                    var sym = ctx.intern_sym(name)
                    if case .some(phits) = pscope.lookup_exported(sym, True, name):
                        if len(phits) > 0:
                            return (phits.copy(), IndeterminateReason.NONE)
        return (List[ResolvedSymbol](), IndeterminateReason.NONE)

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
        if case .some(lb) = self._lookup_local(base_name):
            if lb.is_indeterminate or lb.is_param:
                var ty = _intern_type_for_name(self.body, raw_name, lb.decl_id)
                return (ty, raw_name, lb.decl_id, True)
            var ty = (
                lb.type_id
                if not is_parameterized and lb.type_id.is_valid()
                else _intern_type_for_name(self.body, raw_name, lb.decl_id)
            )
            return (ty, raw_name, lb.decl_id, False)

        # Check pre-registered same-file top-level declarations & imports.
        if case .some(fb) = self.file_scope_symbols.find(base_name):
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
        var op_id = self.body.emit_op(
            self.cur_block, op, List[ValueId](), res_tys
        )
        return self.body.ir.get_op_result(op_id, 0)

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
        if base.is_indeterminate:
            return _ExprVal.indet_val(
                base.indeterminate_reason, base.abs_start, attr_end
            )

        # Module attribute access: `mod.item`.
        if base.is_module and base.module_name.byte_length() > 0:
            var ms_res = module_scope(ctx, base.module_name)
            if ms_res.is_indeterminate():
                return _ExprVal.indet_val(
                    ms_res.reason, base.abs_start, attr_end
                )
            if ms_res.is_known():
                var ms = ms_res.value.value().copy()
                var sym_id = ctx.intern_sym(attr_name)
                if case .some(hits) = ms.lookup_exported(sym_id, False, attr_name):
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

        # Unwrap qualified nested/alias type names like `Self._Impl` or `DeviceContext.Unknown`.
        var qual_hops = 0
        while qual_hops < 4 and "." in owner_name:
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
            if head == "Self":
                for ti in range(len(self.type_stack) - 1, -1, -1):
                    ref tf = self.type_stack[ti]
                    if case .some(ref info) = tf.members.find(tail):
                        if info.alias_target.byte_length() > 0:
                            owner_name = _strip_type_params(info.alias_target)
                            owner_decl = DeclId.INVALID
                            matched_qual = True
                            break
                        if info.is_indeterminate:
                            return _ExprVal.indet_val(
                                IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                            )
                        if info.type_name.byte_length() > 0:
                            owner_name = _strip_type_params(info.type_name)
                            owner_decl = info.decl_id
                            matched_qual = True
                            break
            elif case .some(ref hmems) = self.local_struct_members.find(head):
                if case .some(ref info) = hmems.find(tail):
                    if info.alias_target.byte_length() > 0:
                        owner_name = _strip_type_params(info.alias_target)
                        owner_decl = DeclId.INVALID
                        matched_qual = True
                    elif info.is_indeterminate:
                        return _ExprVal.indet_val(
                            IndeterminateReason.SYMBOLIC_PARAM, base.abs_start, attr_end
                        )
                    elif info.type_name.byte_length() > 0:
                        owner_name = _strip_type_params(info.type_name)
                        owner_decl = info.decl_id
                        matched_qual = True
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
            if case .some(ref mems) = self.local_struct_members.find(cur_owner):
                if case .some(ref info) = mems.find(attr_name):
                    var out_name = (
                        info.alias_target
                        if info.alias_target.byte_length() > 0
                        else info.type_name
                    )
                    var mty = _intern_type_for_name(self.body, out_name, info.decl_id)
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
                    )
            if case .some(next_owner) = self.local_alias_targets.find(cur_owner):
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

        # Check enclosing `type_stack` members directly (for `Self.X`).
        if owner_name == "Self":
            for ti in range(len(self.type_stack) - 1, -1, -1):
                ref tf = self.type_stack[ti]
                if case .some(ref info) = tf.members.find(attr_name):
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
                    )

        # Check enclosing `enum` / `union` variants.
        if case .some(ref e_info) = self.enum_infos.find(owner_name):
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
        # If the direct alias finds zero hits, follow alias chains (`decl_signature.alias_type`
        # and Mojo 1.3.0 stdlib aliases such as `UInt32 -> SIMD`, `ImmSpan -> Span`).
        if owner_decl.is_valid():
            var eff_owner_decl = owner_decl
            var mem_res = lookup_member(ctx, eff_owner_decl, attr_name)
            if mem_res.is_indeterminate():
                return _ExprVal.indet_val(
                    mem_res.reason, base.abs_start, attr_end
                )
            var found_hits = mem_res.is_known() and len(mem_res.value.value()) > 0
            if not found_hits:
                var uhops = 0
                var seen_name = owner_name
                while uhops < 6 and not found_hits:
                    var next_base = String("")
                    var sb = _unwrap_known_stdlib_alias_base(seen_name)
                    if sb.byte_length() > 0 and sb != seen_name:
                        next_base = sb
                    if next_base.byte_length() == 0:
                        var sig_o = decl_signature(ctx, eff_owner_decl)
                        if sig_o.is_known():
                            var so = sig_o.value.value().copy()
                            if so.kind == CoreDeclKind.ALIAS and so.alias_type.byte_length() > 0:
                                var cand = _strip_type_params(_strip_outer_parens(so.alias_type))
                                if (
                                    cand.byte_length() > 0
                                    and cand != seen_name
                                    and cand != "type"
                                    and cand != "AnyType"
                                ):
                                    next_base = cand
                    if next_base.byte_length() == 0:
                        break
                    var alt_res = self._resolve_symbol_in_scope(ctx, next_base)
                    if len(alt_res[0]) == 0:
                        # Fall back to prelude module (or `std.reflection` for `Reflected`).
                        var fallback_mod = (
                            String("std.reflection")
                            if next_base == "Reflected"
                            else String(PRELUDE_MODULE_NAME)
                        )
                        if next_base != "Reflected":
                            if case .some(ref pscope) = self.prelude_scope:
                                var psym = ctx.intern_sym(next_base)
                                if case .some(phits) = pscope.lookup_exported(psym, False, next_base):
                                    if len(phits) > 0:
                                        eff_owner_decl = phits[0].decl_id
                                        seen_name = next_base
                                        mem_res = lookup_member(ctx, eff_owner_decl, attr_name)
                                        found_hits = mem_res.is_known() and len(mem_res.value.value()) > 0
                                        uhops += 1
                                        continue
                        var prel_res = module_scope(ctx, fallback_mod)
                        if prel_res.is_known():
                            var pms = prel_res.value.value().copy()
                            var psym = ctx.intern_sym(next_base)
                            if case .some(phits) = pms.lookup_exported(psym, False, next_base):
                                if len(phits) > 0:
                                    eff_owner_decl = phits[0].decl_id
                                    seen_name = next_base
                                    mem_res = lookup_member(ctx, eff_owner_decl, attr_name)
                                    found_hits = mem_res.is_known() and len(mem_res.value.value()) > 0
                                    uhops += 1
                                    continue
                        break
                    eff_owner_decl = alt_res[0][0].decl_id
                    seen_name = next_base
                    mem_res = lookup_member(ctx, eff_owner_decl, attr_name)
                    if mem_res.is_indeterminate():
                        return _ExprVal.indet_val(
                            mem_res.reason, base.abs_start, attr_end
                        )
                    found_hits = mem_res.is_known() and len(mem_res.value.value()) > 0
                    uhops += 1
            if mem_res.is_known():
                var hits = mem_res.value.value().copy()
                if len(hits) > 0:
                    var h0 = hits[0].copy()
                    var m_ty_name = String("")
                    var m_ty = TypeId.INVALID
                    var val_decl_id = DeclId.INVALID
                    var is_m_fn = False
                    var is_m_ty = False
                    var is_m_mut = False
                    var sig_res = decl_signature(ctx, h0.decl_id)
                    if sig_res.is_known():
                        var s = sig_res.value.value().copy()
                        if s.kind == CoreDeclKind.FIELD or s.kind == CoreDeclKind.GLOBAL:
                            m_ty_name = _strip_outer_parens(
                                s.alias_type if s.alias_type.byte_length() > 0 else s.return_type
                            )
                            m_ty = _intern_type_for_name(self.body, m_ty_name)
                            is_m_mut = True
                        elif s.kind == CoreDeclKind.ALIAS:
                            if s.alias_type.byte_length() > 0:
                                m_ty_name = _strip_outer_parens(s.alias_type)
                                m_ty = _intern_type_for_name(self.body, m_ty_name)
                            else:
                                # Static enum/struct alias member (e.g. `Ordering.sequential`, `DType.int32`, `Int.max`).
                                m_ty_name = owner_name
                                m_ty = _intern_type_for_name(self.body, m_ty_name, owner_decl)
                                val_decl_id = owner_decl
                        elif s.kind == CoreDeclKind.FN:
                            m_ty_name = s.name
                            m_ty = _intern_type_for_name(self.body, s.return_type)
                            val_decl_id = h0.decl_id
                            is_m_fn = True
                        elif (
                            s.kind == CoreDeclKind.STRUCT
                            or s.kind == CoreDeclKind.TRAIT
                            or s.kind == CoreDeclKind.ENUM
                            or s.kind == CoreDeclKind.UNION
                        ):
                            m_ty_name = s.name
                            m_ty = _intern_type_for_name(self.body, m_ty_name, h0.decl_id)
                            val_decl_id = h0.decl_id
                            is_m_ty = True
                    if self.options.enable_lints and sig_res.is_known():
                        var s2 = sig_res.value.value().copy()
                        if s2.is_deprecated:
                            var di = DecoratorInfo()
                            di.is_deprecated = True
                            di.deprecation_message = s2.deprecated_message
                            check_deprecation_and_warn(
                                di,
                                attr_name,
                                attr_start,
                                attr_end,
                                self.line_index,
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
                    var op_id = self.body.emit_op(
                        self.cur_block, op, ops, res_tys
                    )
                    var rv = self.body.ir.get_op_result(op_id, 0)
                    _ = self.body.record_expr(
                        base.abs_start,
                        attr_end - base.abs_start,
                        m_ty,
                        m_ty_name,
                        val_decl_id,
                        is_m_mut,
                    )
                    var og = h0.overload_group.copy()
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
                    )

            # Check synthesized methods (`__init__`, `__copyinit__`, `__moveinit__`, `__deinit__`)
            # and `__getattr__` / `__getattr_param__` dynamic attribute providers.
            var lay_res = struct_layout(ctx, eff_owner_decl)
            if lay_res.is_known():
                var lay = lay_res.value.value().copy()
                for fi in range(len(lay.fields)):
                    if lay.fields[fi].name == attr_name:
                        var ftn = _strip_outer_parens(lay.fields[fi].type_name)
                        var fty = _intern_type_for_name(self.body, ftn)
                        _ = self.body.record_expr(
                            base.abs_start,
                            attr_end - base.abs_start,
                            fty,
                            ftn,
                            DeclId.INVALID,
                            True,
                        )
                        return _ExprVal(
                            type_id=fty,
                            type_name=ftn,
                            is_mut=True,
                            abs_start=base.abs_start,
                            abs_end=attr_end,
                        )
                for si in range(len(lay.synthesized_methods)):
                    if lay.synthesized_methods[si].signature.name == attr_name:
                        return _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP,
                            base.abs_start,
                            attr_end,
                        )

            var ga_res = lookup_member(ctx, eff_owner_decl, String("__getattr__"))
            if ga_res.is_known() and len(ga_res.value.value()) > 0:
                return _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, base.abs_start, attr_end
                )
            var gap_res = lookup_member(
                ctx, eff_owner_decl, String("__getattr_param__")
            )
            if gap_res.is_known() and len(gap_res.value.value()) > 0:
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

        # No owner `DeclId` resolved: if this is a known local struct whose members
        # we fully collected OR a concrete scalar without BaseImage, check carefully.
        if owner_name in self.local_struct_members:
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

        var src_disp = _strip_outer_parens(val.type_name)
        if val.literal_text.byte_length() > 0 and src_disp == "StringLiteral":
            src_disp = String(t'StringLiteral["{val.literal_text}"]')
        var dst_disp = _strip_outer_parens(dest.expected_type_name)

        # Unwrap C numeric typedef aliases and same-file alias targets for checking,
        # while keeping original alias-preserving names for diagnostics.
        var src_chk = src_disp
        var dst_chk = dst_disp
        var src_ty_chk = val.type_id
        var dst_ty_chk = dest.expected_type
        var c_src = _unwrap_c_numeric_alias(_strip_type_params(src_chk))
        if c_src.byte_length() > 0:
            src_chk = c_src
            src_ty_chk = _intern_type_for_name(self.body, src_chk)
        var c_dst = _unwrap_c_numeric_alias(_strip_type_params(dst_chk))
        if c_dst.byte_length() > 0:
            dst_chk = c_dst
            dst_ty_chk = _intern_type_for_name(self.body, dst_chk)

        var conv = can_implicitly_convert(
            ctx,
            self.body.ir.types,
            src_ty_chk,
            dst_ty_chk,
            src_chk,
            dst_chk,
            dest.expected_decl,
            type_strings=Optional(self.body.ir.strings.copy()),
        )
        if conv.is_convertible():
            return val.copy()
        if conv.is_indeterminate():
            self.body.mark_indeterminate(conv.reason)
            return val.copy()

        var msg = format_implicit_convert_error(src_disp, dst_disp)
        var did = self._emit_error(
            String("E_IMPLICIT_CONVERT"), msg, err_start, err_end
        )
        self.body.ir.error_provenance.record_node(
            NodeId(self.body.alloc_node_id()), did
        )
        return _ExprVal.error_val(err_start, err_end)

    def _check_call(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        callee: _ExprVal,
        arg_list_node: GreenHandle,
        arg_list_abs: UInt32,
        call_end: UInt32,
        dest: ExprDest,
    ) -> _ExprVal:
        """Check call arguments, run `sema_overload.resolve_overload_set`, and propagate `raises`."""
        var raw_toks = _collect_non_trivia(arena, arg_list_node, arg_list_abs)
        var inner_start = 0
        var inner_end = len(raw_toks)
        if inner_start < inner_end and raw_toks[inner_start].kind == SyntaxKind.L_PAREN:
            inner_start += 1
        if inner_end > inner_start and raw_toks[inner_end - 1].kind == SyntaxKind.R_PAREN:
            inner_end -= 1

        var arg_segs = _split_top_level_commas(raw_toks, inner_start, inner_end)
        var operands = List[CallOperand](capacity=len(arg_segs))
        var ir_ops = List[ValueId]()
        var any_error_arg = False
        var any_indet_arg = False

        for ai in range(len(arg_segs)):
            var s = arg_segs[ai][0]
            var e = arg_segs[ai][1]
            if s >= e:
                continue
            var is_starred = False
            var is_dstarred = False
            var kw_name: Optional[SymId] = None
            var kw_str = String("")
            var val_s = s
            if raw_toks[val_s].kind == SyntaxKind.STAR_STAR:
                is_dstarred = True
                val_s += 1
            elif raw_toks[val_s].kind == SyntaxKind.STAR:
                is_starred = True
                val_s += 1
            elif (
                val_s + 1 < e
                and _is_ident_token_kind(raw_toks[val_s].kind)
                and raw_toks[val_s + 1].kind == SyntaxKind.EQUAL
            ):
                kw_str = _node_text(arena, raw_toks[val_s].handle)
                kw_name = Optional(ctx.intern_sym(kw_str))
                val_s += 2
            var aval = self._synth_expr_slice(
                ctx,
                arena,
                raw_toks,
                val_s,
                e,
                ExprDest.null(ExprContext.CALL_ARG_VALUE),
            )
            if aval.is_error or aval.type_id == ERROR_TYPE_ID:
                any_error_arg = True
            if aval.is_indeterminate:
                any_indet_arg = True
            if aval.value_id.is_valid():
                ir_ops.append(aval.value_id)
            var a_pos = self.line_index.line_col(aval.abs_start)
            operands.append(
                CallOperand(
                    expr_node=NodeId(self.body.alloc_node_id()),
                    name=kw_name,
                    type_id=aval.type_id,
                    convention=ArgConvention.READ,
                    is_variadic=False,
                    is_starred=is_starred,
                    name_str=kw_str,
                    is_double_starred=is_dstarred,
                    is_rvalue=not aval.is_mut,
                    is_mutable=aval.is_mut,
                    span=TextSpan(
                        self.file_path,
                        aval.abs_start,
                        aval.abs_end,
                        a_pos[0],
                        a_pos[1],
                    ),
                )
            )

        # Emit CoreIR `lit.call` op with body-relative span.
        var call_op = CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=callee.decl_id,
            span_start=callee.abs_start,
            span_end=call_end,
        )

        # Suppress cascade if callee already errored or is indeterminate.
        if callee.is_error or callee.type_id == ERROR_TYPE_ID:
            _ = self.body.emit_op(self.cur_block, call_op, ir_ops)
            return _ExprVal.error_val(callee.abs_start, call_end)

        # Check deprecation lint on direct/local calls.
        if self.options.enable_lints and callee.type_name.byte_length() > 0:
            if case .some(ref dec) = self.local_decorators.find(callee.type_name):
                check_deprecation_and_warn(
                    dec,
                    callee.type_name,
                    callee.abs_start,
                    callee.abs_end,
                    self.line_index,
                    self.options.lint_config,
                    self.body,
                )
                check_unavailable_and_error(
                    dec,
                    callee.type_name,
                    callee.abs_start,
                    callee.abs_end,
                    self.line_index,
                    self.options.lint_config,
                    self.body,
                )

        # Calling a type value (constructor call `Foo(...)`) returns an instance of `Foo`.
        if callee.is_type_value:
            var ret_ty = callee.type_id
            var ret_name = callee.type_name
            call_op.type_id = ret_ty
            var res_tys = List[TypeId]()
            if ret_ty.is_valid():
                res_tys.append(ret_ty)
            var oid = self.body.emit_op(self.cur_block, call_op, ir_ops, res_tys)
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
            _ = self.body.emit_op(self.cur_block, call_op, ir_ops)
            return _ExprVal.indet_val(
                callee.indeterminate_reason, callee.abs_start, call_end
            )

        # Collect candidate signatures from local fn defs or `ResolverContext`.
        var candidates = List[OverloadCandidate]()
        var callee_base = _strip_type_params(callee.type_name)
        var used_local_sigs = False
        if not callee.is_method:
            if case .some(ref lsigs) = self.local_fn_sigs.find(callee_base):
                used_local_sigs = True
                for ci in range(len(lsigs)):
                    var cdecl = lsigs[ci].decl_id
                    if not cdecl.is_valid():
                        cdecl = DeclId(UInt32(ci + 1))
                    candidates.append(OverloadCandidate(lsigs[ci].copy(), cdecl))
        if not used_local_sigs and len(callee.overload_group) > 0:
            for ci in range(len(callee.overload_group)):
                var did = callee.overload_group[ci]
                var sres = decl_signature(ctx, did)
                if sres.is_known():
                    var s = sres.value.value().copy()
                    if s.kind == CoreDeclKind.FN:
                        candidates.append(OverloadCandidate(s^, did))
        elif not used_local_sigs and callee.decl_id.is_valid():
            var sres = decl_signature(ctx, callee.decl_id)
            if sres.is_known():
                var s = sres.value.value().copy()
                if s.kind == CoreDeclKind.FN:
                    candidates.append(OverloadCandidate(s^, callee.decl_id))

        # Populate interned TypeIds on candidate args when checking local signatures
        # so `sema_overload.resolve_overload_set` performs exact tier ranking!
        var base_state = InferenceState(fuel_limit=self.options.fuel_limit)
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

        if len(candidates) > 0 and not any_error_arg and not any_indet_arg:
            var c_pos = self.line_index.line_col(callee.abs_start)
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
                            ret_name = (
                                _strip_outer_parens(ws.return_type)
                                if ws.return_type.byte_length() > 0
                                else String("None")
                            )
                            var rbase = _strip_type_params(ret_name)
                            if (
                                rbase == "Self"
                                or (
                                    ret_name.byte_length() >= 8
                                    and String(ret_name[byte=0:8]) == "type_of("
                                )
                            ):
                                ret_indet = True
                            else:
                                ret_ty = (
                                    ws.return_type_id
                                    if ws.return_type_id.is_valid()
                                    else _intern_type_for_name(self.body, ret_name)
                                )
                                ret_indet = False
                            selected_raises = ws.raises
                            break
            elif ores.kind == OverloadResolutionKind.NO_VIABLE:
                # Only emit hard call-mismatch errors on concrete local functions
                # (stdlib `.mojoc` overloads can carry trait packs/implicit ctors
                # handled by S6/full solver).
                if used_local_sigs and len(ores.diags) > 0:
                    for di in range(len(ores.diags)):
                        _ = self._emit_error(
                            ores.diags[di].code,
                            ores.diags[di].message,
                            callee.abs_start,
                            call_end,
                        )
                    _ = self.body.emit_op(self.cur_block, call_op, ir_ops)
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
                    _ = self.body.emit_op(self.cur_block, call_op, ir_ops)
                    return _ExprVal.error_val(callee.abs_start, call_end)
        elif len(candidates) == 1:
            ref ws = candidates[0].signature
            selected_raises = ws.raises
            if ws.return_type.byte_length() > 0:
                ret_name = _strip_outer_parens(ws.return_type)
                var rbase = _strip_type_params(ret_name)
                if (
                    rbase == "Self"
                    or (
                        ret_name.byte_length() >= 8
                        and String(ret_name[byte=0:8]) == "type_of("
                    )
                ):
                    ret_indet = True
                else:
                    ret_ty = (
                        ws.return_type_id
                        if ws.return_type_id.is_valid()
                        else _intern_type_for_name(self.body, ret_name)
                    )
                    ret_indet = False

        # Effect check: calling a `raises` function outside `try` / non-`raises` fn.
        # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1139
        if selected_raises and len(self.fn_stack) > 0:
            ref fn_ctx = self.fn_stack[len(self.fn_stack) - 1]
            if not fn_ctx.raises and fn_ctx.try_depth == 0:
                var notes = List[DiagNote]()
                var cp = self.line_index.line_col(callee.abs_start)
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
                    var fp = self.line_index.line_col(fn_ctx.decl_offset)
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
        var res_tys = List[TypeId]()
        if ret_ty.is_valid():
            res_tys.append(ret_ty)
        var oid = self.body.emit_op(self.cur_block, call_op, ir_ops, res_tys)
        var rv = self.body.ir.get_op_result(oid, 0)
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

    def _synth_atom(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        idx: Int,
        end: Int,
        dest: ExprDest,
    ) -> Tuple[_ExprVal, Int]:
        """Synthesize a primary expression atom starting at `toks[idx]`."""
        if idx >= end:
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UPSTREAM_ERROR, UInt32(0), UInt32(0)
                ),
                end,
            )

        var tok = toks[idx].copy()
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
                        var rval = self._synth_atom(
                            ctx, arena, akids, 0, 1, ExprDest.null(ExprContext.ATTRIBUTE_REF_BASE)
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

        # Structured `CALL_EXPR` node emitted by `mo_v4.syntax.parser`.
        if k == SyntaxKind.CALL_EXPR:
            var ckids = _collect_non_trivia(arena, tok.handle, a_s)
            if len(ckids) == 0:
                return (
                    _ExprVal.indet_val(
                        IndeterminateReason.UPSTREAM_ERROR, a_s, a_e
                    ),
                    idx + 1,
                )
            var arg_idx = len(ckids) - 1
            if ckids[arg_idx].kind == SyntaxKind.ARG_LIST and arg_idx >= 1:
                var callee_val = self._synth_expr_slice(
                    ctx,
                    arena,
                    ckids,
                    0,
                    arg_idx,
                    ExprDest.null(ExprContext.CALL_CALLEE_VALUE),
                )
                var res = self._check_call(
                    ctx,
                    arena,
                    callee_val,
                    ckids[arg_idx].handle,
                    ckids[arg_idx].abs_start,
                    a_e,
                    dest,
                )
                return (res^, idx + 1)
            return (
                self._synth_expr_slice(ctx, arena, ckids, 0, len(ckids), dest),
                idx + 1,
            )

        # Structured `ATTR_EXPR` node emitted by `mo_v4.syntax.parser` (partial `foo.`).
        if k == SyntaxKind.ATTR_EXPR:
            var akids = _collect_non_trivia(arena, tok.handle, a_s)
            if len(akids) >= 2:
                var dot_i = -1
                for i in range(len(akids)):
                    if akids[i].kind == SyntaxKind.DOT:
                        dot_i = i
                        break
                if dot_i > 0:
                    var base_val = self._synth_expr_slice(
                        ctx,
                        arena,
                        akids,
                        0,
                        dot_i,
                        ExprDest.null(ExprContext.ATTRIBUTE_REF_BASE),
                    )
                    if dot_i + 1 < len(akids) and _is_ident_token_kind(
                        akids[dot_i + 1].kind
                    ):
                        var mname = _strip_backticks(
                            _node_text(arena, akids[dot_i + 1].handle)
                        )
                        return (
                            self._check_attr_on_type(
                                ctx,
                                base_val,
                                mname,
                                akids[dot_i + 1].abs_start,
                                akids[dot_i + 1].abs_end,
                            ),
                            idx + 1,
                        )
                    return (
                        _ExprVal.indet_val(
                            IndeterminateReason.UPSTREAM_ERROR, a_s, a_e
                        ),
                        idx + 1,
                    )
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UPSTREAM_ERROR, a_s, a_e
                ),
                idx + 1,
            )

        # Contextual enum/union variant: `.Variant` / `.Variant(payload)`.
        if k == SyntaxKind.DOT and idx + 1 < end and _is_ident_token_kind(
            toks[idx + 1].kind
        ):
            var vname = _strip_backticks(_node_text(arena, toks[idx + 1].handle))
            var vend = toks[idx + 1].abs_end
            if dest.has_expected_name():
                var exp_base = _strip_type_params(dest.expected_type_name)
                if case .some(ref ei) = self.enum_infos.find(exp_base):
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

        # Function-type expression (`def[a: MutOrigin](ref [a] arg: Int) thin abi(.c) -> Int`).
        if k == SyntaxKind.KW_DEF or k == SyntaxKind.KW_FN:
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

        # Lambda expression (`lambda x, y: expr`, `lambda [T](x: Int) {imm} -> Int: expr`).
        # upstream: Mojo/lib/MojoParser/ClosureEmitter.cpp
        if k == SyntaxKind.KW_LAMBDA:
            var colon_i = _find_top_level_tok(toks, idx + 1, end, SyntaxKind.COLON)
            self._push_scope()
            if colon_i >= 0:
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
                if colon_i + 1 < end:
                    _ = self._synth_expr_slice(
                        ctx,
                        arena,
                        toks,
                        colon_i + 1,
                        end,
                        ExprDest.null(ExprContext.CLOSURE),
                    )
            self._pop_scope()
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP,
                    a_s,
                    toks[end - 1].abs_end,
                    String("lambda"),
                ),
                end,
            )

        # Parenthesized expression or tuple literal (unwrap nested single-expr parens iteratively).
        if k == SyntaxKind.L_PAREN:
            var cur_idx = idx
            var cur_end = end
            var close_i = _find_matching_delim(toks, cur_idx, cur_end)
            var paren_hops = 0
            while close_i > cur_idx and toks[cur_idx].kind == SyntaxKind.L_PAREN:
                var inner_segs = _split_top_level_commas(toks, cur_idx + 1, close_i)
                if len(inner_segs) != 1:
                    break
                var is_ = inner_segs[0][0]
                var ie_ = inner_segs[0][1]
                if ie_ > is_ and toks[is_].kind == SyntaxKind.L_PAREN:
                    var iclose = _find_matching_delim(toks, is_, ie_)
                    if iclose == ie_ - 1:
                        paren_hops += 1
                        if paren_hops > self.options.max_expr_nesting_depth:
                            self.body.mark_indeterminate(IndeterminateReason.UPSTREAM_ERROR)
                            _ = self._emit_error(
                                String("E_EXPR_TOO_DEEP"),
                                String("expression is nested too deeply; split it into smaller expressions"),
                                toks[is_].abs_start,
                                toks[is_].abs_end,
                            )
                            return (_ExprVal.error_val(a_s, toks[close_i].abs_end), close_i + 1)
                        cur_idx = is_
                        cur_end = ie_
                        close_i = iclose
                        continue
                break
            var outer_close = _find_matching_delim(toks, idx, end)
            if self.expr_depth >= self.options.max_expr_nesting_depth or self.expr_depth >= 128:
                self.body.mark_indeterminate(IndeterminateReason.UPSTREAM_ERROR)
                if self.expr_depth >= self.options.max_expr_nesting_depth:
                    _ = self._emit_error(
                        String("E_EXPR_TOO_DEEP"),
                        String("expression is nested too deeply; split it into smaller expressions"),
                        toks[cur_idx].abs_start,
                        toks[cur_idx].abs_end,
                    )
                var stop_end = outer_close + 1 if outer_close >= 0 else end
                var stop_abs = toks[outer_close].abs_end if outer_close >= 0 else toks[end - 1].abs_end
                return (_ExprVal.error_val(a_s, stop_abs), stop_end)
            # Handle parser CST shape `[L_PAREN, expr, CALL_EXPR(R_PAREN, ARG_LIST)]` for `(expr)(args)`.
            if outer_close < 0 and end - 1 > idx and toks[end - 1].kind == SyntaxKind.CALL_EXPR:
                var ckids = _collect_non_trivia(arena, toks[end - 1].handle, toks[end - 1].abs_start)
                if (
                    len(ckids) >= 2
                    and ckids[0].kind == SyntaxKind.R_PAREN
                    and ckids[len(ckids) - 1].kind == SyntaxKind.ARG_LIST
                ):
                    var inner_segs = _split_top_level_commas(toks, idx + 1, end - 1)
                    var base_v = (
                        self._synth_expr_slice(
                            ctx, arena, toks, inner_segs[0][0], inner_segs[0][1], dest
                        )
                        if len(inner_segs) == 1
                        else _ExprVal.indet_val(
                            IndeterminateReason.UNSUPPORTED_OP, a_s, toks[end - 1].abs_end
                        )
                    )
                    var called = self._check_call(
                        ctx,
                        arena,
                        base_v,
                        ckids[len(ckids) - 1].handle,
                        ckids[len(ckids) - 1].abs_start,
                        toks[end - 1].abs_end,
                        dest,
                    )
                    return (called^, end)
            var r_end = close_i if close_i >= 0 else cur_end
            var r_abs_end = toks[r_end].abs_end if close_i >= 0 else toks[cur_end - 1].abs_end
            var segs = _split_top_level_commas(toks, cur_idx + 1, r_end)
            if len(segs) == 1:
                var inner_v = self._synth_expr_slice(
                    ctx, arena, toks, segs[0][0], segs[0][1], dest
                )
                return (inner_v^, outer_close + 1 if outer_close >= 0 else end)
            var elem_tys = List[TypeId]()
            for si in range(len(segs)):
                var ev = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    segs[si][0],
                    segs[si][1],
                    ExprDest.null(ExprContext.TUPLE_ELEMENT),
                )
                elem_tys.append(ev.type_id)
            var tup_ty = self.body.ir.types.tuple_type(elem_tys)
            var tup_nm = self.body.ir.types.format_type(
                tup_ty, self.body.ir.strings
            )
            _ = self.body.record_expr(a_s, r_abs_end - a_s, tup_ty, tup_nm)
            return (
                _ExprVal(
                    type_id=tup_ty,
                    type_name=tup_nm,
                    abs_start=a_s,
                    abs_end=r_abs_end,
                ),
                r_end + 1 if close_i >= 0 else end,
            )

        # List literal / comprehension `[...]` (`SUBSCRIPT_LIST` in CST).
        if k == SyntaxKind.SUBSCRIPT_LIST or k == SyntaxKind.L_BRACKET:
            if k == SyntaxKind.SUBSCRIPT_LIST:
                var skids = _collect_non_trivia(arena, tok.handle, a_s)
                if len(skids) > 0:
                    var lo = 1 if skids[0].kind == SyntaxKind.L_BRACKET else 0
                    var hi = (
                        len(skids) - 1
                        if skids[len(skids) - 1].kind == SyntaxKind.R_BRACKET
                        else len(skids)
                    )
                    var for_i = _find_top_level_tok(skids, lo, hi, SyntaxKind.KW_FOR)
                    if for_i > lo:
                        var in_i = _find_top_level_tok(skids, for_i + 1, hi, SyntaxKind.KW_IN)
                        if in_i > for_i + 1:
                            var if_i = _find_top_level_tok(skids, in_i + 1, hi, SyntaxKind.KW_IF)
                            var iter_e = if_i if if_i > in_i else hi
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                skids,
                                in_i + 1,
                                iter_e,
                                ExprDest.null(ExprContext.FOR_ITERATOR),
                            )
                            self._push_scope()
                            self._bind_pattern_names(
                                ctx,
                                arena,
                                skids,
                                for_i + 1,
                                in_i,
                                TypeId.INVALID,
                                String(""),
                                DeclId.INVALID,
                                is_mut=False,
                                is_indet=True,
                            )
                            if if_i > in_i and if_i + 1 < hi:
                                _ = self._synth_expr_slice(
                                    ctx,
                                    arena,
                                    skids,
                                    if_i + 1,
                                    hi,
                                    ExprDest.null(ExprContext.BOOL_CONDITION),
                                )
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                skids,
                                lo,
                                for_i,
                                ExprDest.null(ExprContext.COLLECTION_LITERAL),
                            )
                            self._pop_scope()
                        else:
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                skids,
                                lo,
                                for_i,
                                ExprDest.null(ExprContext.COLLECTION_LITERAL),
                            )
                    else:
                        var segs = _split_top_level_commas(skids, lo, hi)
                        for si in range(len(segs)):
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                skids,
                                segs[si][0],
                                segs[si][1],
                                ExprDest.null(ExprContext.COLLECTION_LITERAL),
                            )
                return (
                    _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP, a_s, a_e
                    ),
                    idx + 1,
                )
            var close_i = _find_matching_delim(toks, idx, end)
            var r_end = close_i if close_i >= 0 else end
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP,
                    a_s,
                    toks[r_end].abs_end if close_i >= 0 else toks[end - 1].abs_end,
                ),
                r_end + 1 if close_i >= 0 else end,
            )

        # Dict / set / struct literal `{...}` (incl. `{field = val, ...}` and comprehensions).
        if k == SyntaxKind.L_BRACE:
            var close_i = _find_matching_delim(toks, idx, end)
            var r_end = close_i if close_i >= 0 else end
            var r_abs_end = toks[r_end].abs_end if close_i >= 0 else toks[end - 1].abs_end
            var for_i = _find_top_level_tok(toks, idx + 1, r_end, SyntaxKind.KW_FOR)
            if for_i > idx + 1:
                var in_i = _find_top_level_tok(toks, for_i + 1, r_end, SyntaxKind.KW_IN)
                if in_i > for_i + 1:
                    var if_i = _find_top_level_tok(toks, in_i + 1, r_end, SyntaxKind.KW_IF)
                    var iter_e = if_i if if_i > in_i else r_end
                    _ = self._synth_expr_slice(
                        ctx, arena, toks, in_i + 1, iter_e, ExprDest.null(ExprContext.FOR_ITERATOR)
                    )
                    self._push_scope()
                    self._bind_pattern_names(
                        ctx, arena, toks, for_i + 1, in_i, TypeId.INVALID, String(""), DeclId.INVALID, is_mut=False, is_indet=True
                    )
                    if if_i > in_i and if_i + 1 < r_end:
                        _ = self._synth_expr_slice(
                            ctx, arena, toks, if_i + 1, r_end, ExprDest.null(ExprContext.BOOL_CONDITION)
                        )
                    var col = _find_top_level_tok(toks, idx + 1, for_i, SyntaxKind.COLON)
                    if col >= 0:
                        _ = self._synth_expr_slice(
                            ctx, arena, toks, idx + 1, col, ExprDest.null(ExprContext.COLLECTION_LITERAL)
                        )
                        _ = self._synth_expr_slice(
                            ctx, arena, toks, col + 1, for_i, ExprDest.null(ExprContext.COLLECTION_LITERAL)
                        )
                    else:
                        _ = self._synth_expr_slice(
                            ctx, arena, toks, idx + 1, for_i, ExprDest.null(ExprContext.COLLECTION_LITERAL)
                        )
                    self._pop_scope()
            else:
                var segs = _split_top_level_commas(toks, idx + 1, r_end)
                for si in range(len(segs)):
                    var ss = segs[si][0]
                    var se = segs[si][1]
                    if ss >= se:
                        continue
                    if (
                        ss + 1 < se
                        and _is_ident_token_kind(toks[ss].kind)
                        and toks[ss + 1].kind == SyntaxKind.EQUAL
                    ):
                        # Mojo struct literal `{field = expr, ...}` (checked before `:` so `lambda ():` works).
                        _ = self._synth_expr_slice(
                            ctx,
                            arena,
                            toks,
                            ss + 2,
                            se,
                            ExprDest.null(ExprContext.COLLECTION_LITERAL),
                        )
                    else:
                        var col = _find_top_level_tok(toks, ss, se, SyntaxKind.COLON)
                        if col >= 0:
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                toks,
                                ss,
                                col,
                                ExprDest.null(ExprContext.COLLECTION_LITERAL),
                            )
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                toks,
                                col + 1,
                                se,
                                ExprDest.null(ExprContext.COLLECTION_LITERAL),
                            )
                        else:
                            _ = self._synth_expr_slice(
                                ctx,
                                arena,
                                toks,
                                ss,
                                se,
                                ExprDest.null(ExprContext.COLLECTION_LITERAL),
                            )
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UNSUPPORTED_OP, a_s, r_abs_end
                ),
                r_end + 1 if close_i >= 0 else end,
            )

        # Identifiers / `Self` / soft keywords used as values.
        if _is_ident_token_kind(k):
            var name = _strip_backticks(_node_text(arena, tok.handle))
            # 1. Check lexical locals / params / comptime bindings.
            if case .some(lb) = self._lookup_local(name):
                var sym = self.body.ir.intern_str(name)
                var op = CoreOp.make(
                    CoreOpKind.LIT_REF,
                    type_id=lb.type_id,
                    callee_decl=lb.decl_id,
                    name_sym=sym,
                    span_start=a_s,
                    span_end=a_e,
                )
                var rtys = List[TypeId]()
                if lb.type_id.is_valid():
                    rtys.append(lb.type_id)
                var oid = self.body.emit_op(
                    self.cur_block, op, List[ValueId](), rtys
                )
                var rv = self.body.ir.get_op_result(oid, 0)
                _ = self.body.record_expr(
                    a_s, a_e - a_s, lb.type_id, lb.type_name, lb.decl_id, lb.is_mut
                )
                self.body.record_ref(a_s, a_e - a_s, lb.decl_id, name, False, False)
                return (
                    _ExprVal(
                        type_id=lb.type_id,
                        type_name=lb.type_name,
                        decl_id=lb.decl_id,
                        value_id=rv,
                        is_mut=lb.is_mut,
                        is_type_value=lb.is_type_value,
                        is_indeterminate=lb.is_indeterminate,
                        indeterminate_reason=(
                            IndeterminateReason.SYMBOLIC_PARAM
                            if lb.is_indeterminate
                            else IndeterminateReason.NONE
                        ),
                        abs_start=a_s,
                        abs_end=a_e,
                    ),
                    idx + 1,
                )

            # 1b. Check pre-registered same-file top-level decls & imports (incl. forward refs, `_private`, `from mod import *`).
            if case .some(fb) = self.file_scope_symbols.find(name):
                var fb_ty = _intern_type_for_name(self.body, fb.type_name, fb.decl_id)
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
                var oid = self.body.emit_op(
                    self.cur_block, op, List[ValueId](), rtys
                )
                var rv = self.body.ir.get_op_result(oid, 0)
                _ = self.body.record_expr(
                    a_s, a_e - a_s, fb_ty, fb.type_name, fb.decl_id, fb.is_mut
                )
                self.body.record_ref(a_s, a_e - a_s, fb.decl_id, name, False, False)
                return (
                    _ExprVal(
                        type_id=fb_ty,
                        type_name=fb.type_name,
                        decl_id=fb.decl_id,
                        value_id=rv,
                        is_mut=fb.is_mut,
                        is_type_value=fb.is_type_value,
                        is_indeterminate=fb.is_indeterminate,
                        indeterminate_reason=(
                            IndeterminateReason.UNRESOLVED_IMPORT
                            if fb.is_indeterminate
                            else IndeterminateReason.NONE
                        ),
                        abs_start=a_s,
                        abs_end=a_e,
                    ),
                    idx + 1,
                )

            # 2. Check locally declared functions (for recursion / forward refs).
            if case .some(ref lsigs) = self.local_fn_sigs.find(name):
                var did = lsigs[0].decl_id if len(lsigs) > 0 else DeclId.INVALID
                var og = List[DeclId]()
                for i in range(len(lsigs)):
                    if lsigs[i].decl_id.is_valid():
                        og.append(lsigs[i].decl_id)
                _ = self.body.record_expr(a_s, a_e - a_s, TypeId.INVALID, name, did, False)
                return (
                    _ExprVal(
                        type_id=TypeId.INVALID,
                        type_name=name,
                        decl_id=did,
                        abs_start=a_s,
                        abs_end=a_e,
                        overload_group=og,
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
                var oid = self.body.emit_op(
                    self.cur_block, op, List[ValueId](), rtys
                )
                var rv = self.body.ir.get_op_result(oid, 0)
                _ = self.body.record_expr(a_s, a_e - a_s, ty, name, h0.decl_id, False)
                self.body.record_ref(a_s, a_e - a_s, h0.decl_id, name, False, False)
                var og = h0.overload_group.copy()
                if len(og) == 0 and h0.decl_id.is_valid() and is_fn:
                    og.append(h0.decl_id)
                return (
                    _ExprVal(
                        type_id=ty,
                        type_name=name,
                        decl_id=h0.decl_id,
                        value_id=rv,
                        is_type_value=is_ty,
                        is_module=is_mod,
                        module_name=h0.target_module,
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

            # 7. Definitely undefined identifier! Emit verbatim `mojo 1.3.0` error.
            if self.options.strict_unknown_decl:
                var did = self._emit_error(
                    String("E_UNKNOWN_DECL"),
                    format_unknown_decl_error(name),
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

    def _apply_subscript_on_val(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        cur: _ExprVal,
        sub_tok: _FlatTok,
    ) -> _ExprVal:
        """Apply `[sub]` postfix (MLIR intrinsic, type application, generic fn instantiation, or subscript)."""
        var sub_end = sub_tok.abs_end
        # MLIR intrinsics (`__mlir_op[...]`, `__mlir_attr[...]`, `__mlir_type[...]`, `__mlir_region[...]`)
        # embed raw MLIR template backtick strings and `_type=` metadata — not Mojo declarations.
        if _is_mlir_intrinsic_name(cur.type_name):
            return _ExprVal.indet_val(
                IndeterminateReason.UNSUPPORTED_OP, cur.abs_start, sub_end
            )

        var skids = _collect_non_trivia(arena, sub_tok.handle, sub_tok.abs_start)
        var lo = 1 if (len(skids) > 0 and skids[0].kind == SyntaxKind.L_BRACKET) else 0
        var hi = (
            len(skids) - 1
            if (len(skids) > 0 and skids[len(skids) - 1].kind == SyntaxKind.R_BRACKET)
            else len(skids)
        )
        var segs = _split_top_level_commas(skids, lo, hi)
        for si in range(len(segs)):
            var s = segs[si][0]
            var e = segs[si][1]
            if s >= e:
                continue
            # Skip keyword parameter name (`foo[width=4]`, `CompilationTarget[_mlir_value=...]`).
            if (
                s + 1 < e
                and _is_ident_token_kind(skids[s].kind)
                and skids[s + 1].kind == SyntaxKind.EQUAL
            ):
                s += 2
            if s >= e:
                continue
            # Skip bare partial-application wildcard `_` (`takes_closure[_, Int]`).
            if e - s == 1 and _is_ident_token_kind(skids[s].kind):
                if _node_text(arena, skids[s].handle) == "_":
                    continue
            _ = self._synth_expr_slice(
                ctx,
                arena,
                skids,
                s,
                e,
                ExprDest.null(ExprContext.SUBSCRIPT),
            )

        if cur.is_type_value:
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
        if (
            cur.is_callable_fn
            or cur.is_parametric
            or len(cur.overload_group) > 0
            or cur_base in self.local_fn_sigs
        ):
            var out = cur.copy()
            out.abs_end = sub_end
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
                    var pty = _intern_type_for_name(self.body, pointee)
                    return _ExprVal(
                        type_id=pty,
                        type_name=pointee,
                        is_mut=cur_base != "ImmPointer",
                        abs_start=cur.abs_start,
                        abs_end=sub_end,
                    )

        # Concrete scalar types without `__getitem__` (excluding `SIMD` / `Int`).
        if cur_base == "Bool" or cur_base == "None" or cur_base == "Float64":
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

    def _apply_call_expr_on_val(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        base_val: _ExprVal,
        call_tok: _FlatTok,
        after_dot: Bool,
        dest: ExprDest,
    ) -> _ExprVal:
        """Apply a CST `CALL_EXPR` node emitted by `parser.mojo` as a postfix operation on `base_val`.

        `parser.mojo` wraps only the single preceding token into `CALL_EXPR`, so:
        - `self.ptr(x)` is `[self, DOT, CALL_EXPR(ptr, ARG_LIST(x))]`
        - `f[1]()` is `[f, CALL_EXPR(SUBSCRIPT_LIST([1]), ARG_LIST(()))]`
        - `a.b[T](x)` is `[a, DOT, b, CALL_EXPR(SUBSCRIPT_LIST([T]), ARG_LIST(x))]`
        """
        var ckids = _collect_non_trivia(arena, call_tok.handle, call_tok.abs_start)
        if len(ckids) == 0:
            return base_val.copy()
        var arg_idx = len(ckids) - 1
        var has_args = ckids[arg_idx].kind == SyntaxKind.ARG_LIST
        var prefix_end = arg_idx if has_args else len(ckids)
        var cur = base_val.copy()
        var pi = 0
        if after_dot and pi < prefix_end:
            if _is_ident_token_kind(ckids[pi].kind):
                var mname = _strip_backticks(_node_text(arena, ckids[pi].handle))
                cur = self._check_attr_on_type(
                    ctx, cur, mname, ckids[pi].abs_start, ckids[pi].abs_end
                )
                pi += 1
            elif ckids[pi].kind == SyntaxKind.CALL_EXPR:
                cur = self._apply_call_expr_on_val(
                    ctx, arena, cur, ckids[pi], True, dest
                )
                pi += 1
        while pi < prefix_end:
            var pk = ckids[pi].kind
            if pk == SyntaxKind.SUBSCRIPT_LIST:
                cur = self._apply_subscript_on_val(ctx, arena, cur, ckids[pi])
            elif pk == SyntaxKind.CALL_EXPR:
                cur = self._apply_call_expr_on_val(
                    ctx, arena, cur, ckids[pi], False, dest
                )
            elif pk == SyntaxKind.DOT and pi + 1 < prefix_end:
                if _is_ident_token_kind(ckids[pi + 1].kind):
                    var mname = _strip_backticks(
                        _node_text(arena, ckids[pi + 1].handle)
                    )
                    cur = self._check_attr_on_type(
                        ctx,
                        cur,
                        mname,
                        ckids[pi + 1].abs_start,
                        ckids[pi + 1].abs_end,
                    )
                    pi += 2
                    continue
                elif ckids[pi + 1].kind == SyntaxKind.CALL_EXPR:
                    cur = self._apply_call_expr_on_val(
                        ctx, arena, cur, ckids[pi + 1], True, dest
                    )
                    pi += 2
                    continue
            elif pk == SyntaxKind.ARG_LIST:
                cur = self._check_call(
                    ctx,
                    arena,
                    cur,
                    ckids[pi].handle,
                    ckids[pi].abs_start,
                    ckids[pi].abs_end,
                    dest,
                )
            elif pk == SyntaxKind.CARET:
                cur.abs_end = ckids[pi].abs_end
            pi += 1
        if has_args:
            cur = self._check_call(
                ctx,
                arena,
                cur,
                ckids[arg_idx].handle,
                ckids[arg_idx].abs_start,
                call_tok.abs_end,
                dest,
            )
        return cur^

    def _synth_postfix(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        idx: Int,
        end: Int,
        dest: ExprDest,
    ) -> Tuple[_ExprVal, Int]:
        """Parse postfix `.attr`, `[sub]`, `(args)`, `CALL_EXPR`, and `^` transfer chains."""
        var pair = self._synth_atom(ctx, arena, toks, idx, end, dest)
        var cur = pair[0].copy()
        var pos = pair[1]

        while pos < end:
            var k = toks[pos].kind
            if k == SyntaxKind.DOT:
                # MLIR dialect/attribute/type literals (`__mlir_attr.`...``, `__mlir_type.`...``, `__mlir_op.pop.add`).
                if _is_mlir_intrinsic_name(cur.type_name):
                    var last_end = toks[pos].abs_end
                    pos += 1
                    while pos < end:
                        var nk = toks[pos].kind
                        if _is_ident_token_kind(nk) or nk == SyntaxKind.DOT:
                            last_end = toks[pos].abs_end
                            pos += 1
                            continue
                        if nk == SyntaxKind.SUBSCRIPT_LIST or nk == SyntaxKind.CALL_EXPR:
                            last_end = toks[pos].abs_end
                            pos += 1
                            break
                        break
                    cur = _ExprVal.indet_val(
                        IndeterminateReason.UNSUPPORTED_OP, cur.abs_start, last_end
                    )
                    continue
                if pos + 1 < end and _is_ident_token_kind(toks[pos + 1].kind):
                    var mtok = toks[pos + 1].copy()
                    var mname = _strip_backticks(_node_text(arena, mtok.handle))
                    cur = self._check_attr_on_type(
                        ctx, cur, mname, mtok.abs_start, mtok.abs_end
                    )
                    pos += 2
                    continue
                if pos + 1 < end and toks[pos + 1].kind == SyntaxKind.CALL_EXPR:
                    cur = self._apply_call_expr_on_val(
                        ctx, arena, cur, toks[pos + 1], True, dest
                    )
                    pos += 2
                    continue
                if pos + 1 < end and toks[pos + 1].kind == SyntaxKind.ATTR_EXPR:
                    var akids = _collect_non_trivia(
                        arena, toks[pos + 1].handle, toks[pos + 1].abs_start
                    )
                    if len(akids) > 0 and _is_ident_token_kind(akids[0].kind):
                        var mname = _strip_backticks(
                            _node_text(arena, akids[0].handle)
                        )
                        cur = self._check_attr_on_type(
                            ctx, cur, mname, akids[0].abs_start, akids[0].abs_end
                        )
                    if case .some(cursor) = self.options.completion_cursor_offset:
                        if cursor >= toks[pos + 1].abs_start:
                            self._snapshot_completion(
                                dest,
                                member_prefix=String(""),
                                receiver_type_name=cur.type_name,
                            )
                    pos += 2
                    continue
                if case .some(cursor) = self.options.completion_cursor_offset:
                    if cursor >= toks[pos].abs_start:
                        self._snapshot_completion(
                            dest,
                            member_prefix=String(""),
                            receiver_type_name=cur.type_name,
                        )
                pos += 1
                continue
            if k == SyntaxKind.ARG_LIST:
                cur = self._check_call(
                    ctx,
                    arena,
                    cur,
                    toks[pos].handle,
                    toks[pos].abs_start,
                    toks[pos].abs_end,
                    dest,
                )
                pos += 1
                continue
            if k == SyntaxKind.CALL_EXPR:
                cur = self._apply_call_expr_on_val(
                    ctx, arena, cur, toks[pos], False, dest
                )
                pos += 1
                continue
            if k == SyntaxKind.SUBSCRIPT_LIST:
                cur = self._apply_subscript_on_val(ctx, arena, cur, toks[pos])
                pos += 1
                continue
            if k == SyntaxKind.CARET:
                # Transfer suffix `x^` preserves type.
                cur.abs_end = toks[pos].abs_end
                pos += 1
                continue
            break

        return (cur^, pos)

    def _synth_unary(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        idx: Int,
        end: Int,
        dest: ExprDest,
    ) -> Tuple[_ExprVal, Int]:
        if idx >= end:
            return (
                _ExprVal.indet_val(
                    IndeterminateReason.UPSTREAM_ERROR, UInt32(0), UInt32(0)
                ),
                end,
            )
        var k = toks[idx].kind
        if k == SyntaxKind.KW_NOT:
            var r = self._synth_unary(
                ctx, arena, toks, idx + 1, end, ExprDest.null(ExprContext.BOOL_CONDITION)
            )
            var ty = self.body.ir.types.bool_type()
            var val = _ExprVal(
                type_id=ty,
                type_name=String("Bool"),
                abs_start=toks[idx].abs_start,
                abs_end=r[0].abs_end,
            )
            return (val^, r[1])
        if (
            k == SyntaxKind.PLUS
            or k == SyntaxKind.MINUS
            or k == SyntaxKind.TILDE
            or k == SyntaxKind.KW_AWAIT
            or k == SyntaxKind.KW_REF
            or k == SyntaxKind.KW_MUT
            or k == SyntaxKind.KW_READ
            or k == SyntaxKind.KW_VAR
        ):
            var r = self._synth_unary(ctx, arena, toks, idx + 1, end, dest)
            var v = r[0].copy()
            v.abs_start = toks[idx].abs_start
            return (v^, r[1])
        return self._synth_postfix(ctx, arena, toks, idx, end, dest)

    def _emit_binop(
        mut self,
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
            var lhs_simd = _is_simd_like_type_name(lhs.type_name)
            var rhs_simd = _is_simd_like_type_name(rhs.type_name)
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
            if lhs.type_name == rhs.type_name and lhs.type_name.byte_length() > 0:
                res_ty = lhs.type_id
                res_nm = lhs.type_name
            elif lhs.type_name == "IntLiteral" and rhs.type_name == "Int":
                res_ty = rhs.type_id
                res_nm = rhs.type_name
            elif lhs.type_name == "Int" and rhs.type_name == "IntLiteral":
                res_ty = lhs.type_id
                res_nm = lhs.type_name
            elif lhs.type_name == "FloatLiteral" and (
                rhs.type_name == "Float64" or rhs.type_name == "Float32"
            ):
                res_ty = rhs.type_id
                res_nm = rhs.type_name
            elif rhs.type_name == "FloatLiteral" and (
                lhs.type_name == "Float64" or lhs.type_name == "Float32"
            ):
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
        var oid = self.body.emit_op(self.cur_block, op, ops, rtys)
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

    def _synth_binop_prec(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        idx: Int,
        end: Int,
        min_prec: Int,
        dest: ExprDest,
    ) -> Tuple[_ExprVal, Int]:
        var res = self._synth_unary(ctx, arena, toks, idx, end, dest)
        var lhs = res[0].copy()
        var pos = res[1]

        while pos < end:
            var op_k = toks[pos].kind
            var prec = self._binop_prec(op_k)
            if prec < min_prec:
                break
            var op_pos = pos
            pos += 1
            # Handle compound `is not` and `not in`.
            if op_k == SyntaxKind.KW_IS and pos < end and toks[pos].kind == SyntaxKind.KW_NOT:
                pos += 1
            elif op_k == SyntaxKind.KW_NOT and pos < end and toks[pos].kind == SyntaxKind.KW_IN:
                op_k = SyntaxKind.KW_IN
                pos += 1
            var next_min = prec if op_k == SyntaxKind.STAR_STAR else prec + 1
            var rres = self._synth_binop_prec(
                ctx,
                arena,
                toks,
                pos,
                end,
                next_min,
                ExprDest.null(ExprContext.OPERATOR_OPERAND_VALUE),
            )
            lhs = self._emit_binop(toks[op_pos].kind, lhs, rres[0])
            pos = rres[1]

        return (lhs^, pos)

    def _synth_expr_slice(
        mut self,
        mut ctx: ResolverContext,
        arena: GreenArena,
        toks: List[_FlatTok],
        start: Int,
        end: Int,
        dest: ExprDest,
    ) -> _ExprVal:
        """Bidirectionally synthesize/check `toks[start:end]` against `dest`."""
        if start >= end:
            return _ExprVal.indet_val(
                IndeterminateReason.UPSTREAM_ERROR, UInt32(0), UInt32(0)
            )
        if not self._consume_fuel(toks[start].abs_start, toks[end - 1].abs_end):
            return _ExprVal.indet_val(
                IndeterminateReason.FUEL_EXHAUSTED,
                toks[start].abs_start,
                toks[end - 1].abs_end,
            )
        if self.expr_depth >= self.options.max_expr_nesting_depth or self.expr_depth >= 128:
            self.body.mark_indeterminate(IndeterminateReason.UPSTREAM_ERROR)
            if self.expr_depth >= self.options.max_expr_nesting_depth:
                _ = self._emit_error(
                    String("E_EXPR_TOO_DEEP"),
                    String("expression is nested too deeply; split it into smaller expressions"),
                    toks[start].abs_start,
                    toks[start].abs_end,
                )
            return _ExprVal.error_val(toks[start].abs_start, toks[end - 1].abs_end)
        self.expr_depth += 1

        # Inline conditional expression: `a if cond else b`.
        var if_i = _find_top_level_tok(toks, start, end, SyntaxKind.KW_IF)
        if if_i > start:
            var else_i = _find_top_level_tok(toks, if_i + 1, end, SyntaxKind.KW_ELSE)
            if else_i > if_i:
                var tval = self._synth_expr_slice(
                    ctx, arena, toks, start, if_i, dest
                )
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    if_i + 1,
                    else_i,
                    ExprDest.null(ExprContext.BOOL_CONDITION),
                )
                var fval = self._synth_expr_slice(
                    ctx, arena, toks, else_i + 1, end, dest
                )
                self.expr_depth -= 1
                if tval.type_name == fval.type_name:
                    return tval^
                return _ExprVal.indet_val(
                    IndeterminateReason.SYMBOLIC_PARAM,
                    toks[start].abs_start,
                    toks[end - 1].abs_end,
                )

        # Walrus operator `name := expr`.
        var wal_i = _find_top_level_tok(toks, start, end, SyntaxKind.COLON_EQ)
        if wal_i > start:
            var rhs = self._synth_expr_slice(
                ctx, arena, toks, wal_i + 1, end, dest
            )
            if _is_ident_token_kind(toks[start].kind):
                var nm = _strip_backticks(_node_text(arena, toks[start].handle))
                self._bind_local(
                    ctx,
                    nm,
                    rhs.type_id,
                    rhs.type_name,
                    rhs.decl_id,
                    is_mut=True,
                    abs_offset=toks[start].abs_start,
                    length=toks[start].abs_end - toks[start].abs_start,
                    is_indeterminate=rhs.is_indeterminate,
                )
            self.expr_depth -= 1
            return rhs^

        var res = self._synth_binop_prec(ctx, arena, toks, start, end, 1, dest)
        var val = res[0].copy()
        if dest.kind != ExprDestKind.NULL and dest.has_expected_name():
            val = self._emit_and_check_conversion(
                ctx, val, dest, toks[start].abs_start, toks[end - 1].abs_end
            )
        self.expr_depth -= 1
        return val^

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
            _ = self.body.emit_op(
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
            _ = self.body.emit_op(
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
                if rval.value_id.is_valid():
                    ops.append(rval.value_id)
            elif (
                fn_ctx.has_explicit_return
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
            _ = self.body.emit_op(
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
            _ = self.body.emit_op(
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
            _ = self.body.emit_op(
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
                _ = self.body.emit_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.KGEN_PARAM_ASSERT,
                        span_start=s0.abs_start,
                        span_end=line_end,
                    ),
                )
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
                rhs_val = self._synth_expr_slice(
                    ctx, arena, toks, eq_i + 1, end, init_dest
                )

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
            var bind_indet = (
                (ann_indet or has_ct_params)
                if has_ann
                else (rhs_val.is_indeterminate or is_ct)
            )
            if has_ann and ann_name.byte_length() > 0 and not ann_indet and not has_ct_params:
                bind_indet = False
            if is_ct and alias_target_base.byte_length() > 0 and decl_s < pat_end and _is_ident_token_kind(toks[decl_s].kind):
                var anm = _strip_backticks(_node_text(arena, toks[decl_s].handle))
                self.local_alias_targets[anm] = alias_target_base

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
            )

            # Emit CoreIR `lit.alloca` / `lit.store` / `lit.alias`.
            var op_k = CoreOpKind.LIT_ALIAS if is_ct else CoreOpKind.LIT_ALLOCA
            var ops = List[ValueId]()
            if rhs_val.value_id.is_valid():
                ops.append(rhs_val.value_id)
            var bind_sym = (
                self.body.ir.intern_str(
                    _strip_backticks(_node_text(arena, toks[decl_s].handle))
                )
                if decl_s < pat_end
                else SymId.INVALID
            )
            var rtys = List[TypeId]()
            if bind_ty.is_valid():
                rtys.append(bind_ty)
            _ = self.body.emit_op(
                self.cur_block,
                CoreOp.make(
                    op_k,
                    type_id=bind_ty,
                    name_sym=bind_sym,
                    span_start=s0.abs_start,
                    span_end=line_end,
                ),
                ops,
                rtys,
            )
            return

        # Local `import` / `from ... import ...`.
        if k0 == SyntaxKind.KW_IMPORT or k0 == SyntaxKind.KW_FROM:
            self._bind_local_import_tokens(ctx, arena, toks, start, end)
            return

        # Assignment (`a = b`, `a, b = c`, `[(var a), b] = x`).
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
            var lhs_val = self._synth_expr_slice(
                ctx,
                arena,
                toks,
                start,
                eq_i,
                ExprDest.null(ExprContext.ASSIGNMENT),
            )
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
            var ops = List[ValueId]()
            if lhs_val.value_id.is_valid():
                ops.append(lhs_val.value_id)
            if rhs_val.value_id.is_valid():
                ops.append(rhs_val.value_id)
            _ = self.body.emit_op(
                self.cur_block,
                CoreOp.make(
                    CoreOpKind.LIT_STORE,
                    type_id=lhs_val.type_id,
                    span_start=s0.abs_start,
                    span_end=line_end,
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
                if lhs_val.value_id.is_valid():
                    ops.append(lhs_val.value_id)
                if rhs_val.value_id.is_valid():
                    ops.append(rhs_val.value_id)
                _ = self.body.emit_op(
                    self.cur_block,
                    CoreOp.make(
                        CoreOpKind.LIT_STORE,
                        type_id=lhs_val.type_id,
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
                    self.line_index,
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
            self.file_scope_symbols[nm] = LocalBinding(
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
            )
        else:
            self._bind_local(
                ctx,
                nm,
                type_id,
                type_name,
                decl_id=decl_id,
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
            self.scope.name, self.scope.package_name, self.scope.is_package, dot_count, rel_mod
        )
        var ms_opt: Optional[ModuleScope] = None
        if target_mod.byte_length() > 0:
            var ms_res = module_scope(ctx, target_mod)
            if ms_res.is_known():
                ms_opt = Optional(ms_res.value.value().copy())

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
                if case .some(ref ms) = ms_opt:
                    for entry in ms.bindings.items():
                        var nm = String(ctx.state.sym_interner.resolve(entry.key))
                        if nm.byte_length() == 0 or nm.as_bytes()[0] == UInt8(ord("_")):
                            continue
                        if len(entry.value) == 0:
                            continue
                        var h0 = entry.value[0].copy()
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
                    for entry in ms.reexports.items():
                        var nm = String(ctx.state.sym_interner.resolve(entry.key))
                        if nm.byte_length() == 0 or nm.as_bytes()[0] == UInt8(ord("_")):
                            continue
                        if len(entry.value) == 0:
                            continue
                        var h0 = entry.value[0].copy()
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
            if case .some(ref ms) = ms_opt:
                var osym = ctx.intern_sym(orig_nm)
                if case .some(hits) = ms.lookup_local(osym):
                    if len(hits) > 0:
                        found_sym = Optional(hits[0].copy())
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
        var off = parent_abs
        var n = arena.node_child_count(parent)
        for i in range(n):
            if self.stop_for_completion:
                return
            var ch = arena.node_child_at(parent, i)
            var tlen = arena.child_text_len(ch)
            self._check_item_node(ctx, arena, ch, off)
            off += tlen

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
            var hdr_opt = _find_child(arena, node, SyntaxKind.HEADER)
            if case .some(hp) = hdr_opt:
                var toks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
                var stmts = _split_semicolons(toks)
                for si in range(len(stmts)):
                    if self.stop_for_completion:
                        return
                    self._check_single_stmt(
                        ctx, arena, toks, stmts[si][0], stmts[si][1]
                    )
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

        # Emit compound HLCF op with child region.
        var op_k = CoreOpKind.HLCF_RUNTIME_IF
        if kw == SyntaxKind.KW_IF or kw == SyntaxKind.KW_ELIF:
            op_k = CoreOpKind.HLCF_COMPTIME_IF if is_comptime else CoreOpKind.HLCF_RUNTIME_IF
        elif kw == SyntaxKind.KW_FOR:
            op_k = CoreOpKind.HLCF_COMPTIME_FOR if is_comptime else CoreOpKind.HLCF_RUNTIME_FOR
        elif kw == SyntaxKind.KW_WHILE:
            op_k = CoreOpKind.HLCF_COMPTIME_WHILE if is_comptime else CoreOpKind.HLCF_RUNTIME_WHILE
        elif kw == SyntaxKind.KW_TRY:
            op_k = CoreOpKind.HLCF_TRY
        elif kw == SyntaxKind.KW_MATCH:
            op_k = CoreOpKind.HLCF_COMPTIME_MATCH if is_comptime else CoreOpKind.HLCF_RUNTIME_IF

        var child_reg = self.body.ir.new_region(parent_decl=self.body.fn_decl_id)
        var child_blk = self.body.ir.new_block(child_reg)
        var regs = List[RegionId]()
        regs.append(child_reg)
        _ = self.body.emit_op(
            self.cur_block,
            CoreOp.make(
                op_k,
                span_start=abs_off,
                span_end=abs_off + arena.child_text_len(node),
            ),
            List[ValueId](),
            List[TypeId](),
            regs,
        )

        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        var prev_ct = self.in_comptime_branch
        self.cur_region = child_reg
        self.cur_block = child_blk

        if kw == SyntaxKind.KW_FOR:
            var in_i = _find_top_level_tok(toks, kw_idx + 1, cond_end, SyntaxKind.KW_IN)
            var iter_val = _ExprVal()
            if in_i >= 0 and in_i + 1 < cond_end:
                iter_val = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    in_i + 1,
                    cond_end,
                    ExprDest.null(
                        ExprContext.COMPTIME_FOR_SEQ
                        if is_comptime
                        else ExprContext.FOR_ITERATOR
                    ),
                )
            self._push_scope()
            _ = iter_val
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
        elif kw == SyntaxKind.KW_IF or kw == SyntaxKind.KW_ELIF:
            if is_comptime:
                self.in_comptime_branch = True
                self.body.mark_indeterminate(IndeterminateReason.UNSUPPORTED_OP)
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
        elif kw == SyntaxKind.KW_TRY:
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].try_depth += 1
            if case .some(bp) = blk_opt:
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            if len(self.fn_stack) > 0:
                self.fn_stack[len(self.fn_stack) - 1].try_depth -= 1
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
        elif kw == SyntaxKind.KW_MATCH:
            if kw_idx + 1 < cond_end:
                _ = self._synth_expr_slice(
                    ctx,
                    arena,
                    toks,
                    kw_idx + 1,
                    cond_end,
                    ExprDest.null(ExprContext.MATCH_SUBJECT),
                )
            var case_count = 0
            if case .some(bp) = blk_opt:
                var blk = bp[0]
                for ci in range(arena.node_child_count(blk)):
                    var cch = arena.node_child_at(blk, ci)
                    if arena.child_kind(cch) == SyntaxKind.COMPOUND_STMT:
                        case_count += 1
                self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])
            if case_count == 0:
                _ = self._emit_error(
                    String("E_EMPTY_MATCH"),
                    format_match_empty_error(),
                    toks[kw_idx].abs_start,
                    toks[kw_idx].abs_end,
                )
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
        elif (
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
        var local_interner = StringInterner()
        var fn_sym = local_interner.intern(fn_nm)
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
            arena, item, local_interner, decl_id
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
        # Supplement any params/args dropped or corrupted by `#` comments in `sig/builder.mojo`.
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
        for ai in range(len(cst_pa[1])):
            var an = cst_pa[1][ai][0]
            var found = False
            for ex in range(len(sig.args)):
                if sig.args[ex].name == an:
                    found = True
                    break
            if not found:
                sig.args.append(ArgSig(an, cst_pa[1][ai][1]))
        dec.decl_offset = abs_off
        dec.decl_len = arena.child_text_len(decl_handle)
        if add_to_local_fn_sigs:
            self.local_decorators[sig.name] = dec^
            if case .some(ref existing) = self.local_fn_sigs.find(sig.name):
                var copy_list = existing.copy()
                copy_list.append(sig.copy())
                self.local_fn_sigs[sig.name] = copy_list^
            else:
                var fresh = List[DeclSignature]()
                fresh.append(sig.copy())
                self.local_fn_sigs[sig.name] = fresh^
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
        if kind == SyntaxKind.DECL_EXTENSION:
            if case .some(ref existing) = self.local_struct_members.find(tname):
                mem_map = existing.copy()
        elif case .some(ref existing) = self.local_struct_members.find(tname):
            mem_map = existing.copy()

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
                elif ck == SyntaxKind.DECL_ALIAS or ck == SyntaxKind.DECL_COMPTIME:
                    var chdr = _find_child(arena, ch, SyntaxKind.HEADER)
                    if case .some(chp) = chdr:
                        var ctoks = _collect_non_trivia(arena, chp[0], boff + chp[1])
                        if len(ctoks) >= 2 and _is_ident_token_kind(ctoks[1].kind):
                            var anm = _strip_backticks(_node_text(arena, ctoks[1].handle))
                            var eq_i = _find_top_level_tok(ctoks, 1, len(ctoks), SyntaxKind.EQUAL)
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
                elif ck == SyntaxKind.COMPOUND_STMT and is_enum_or_union:
                    var chdr = _find_child(arena, ch, SyntaxKind.HEADER)
                    if case .some(chp) = chdr:
                        var ctoks = _collect_non_trivia(arena, chp[0], boff + chp[1])
                        if (
                            len(ctoks) >= 2
                            and ctoks[0].kind == SyntaxKind.KW_CASE
                            and _is_ident_token_kind(ctoks[1].kind)
                        ):
                            variants.append(_strip_backticks(_node_text(arena, ctoks[1].handle)))
                elif ck == SyntaxKind.DECL_FUNC:
                    var msig = self._register_fn_sig(
                        ctx, arena, ch, boff, add_to_local_fn_sigs=False
                    )
                    if case .some(ref ms) = msig:
                        mem_map[ms.name] = _MemberInfo(
                            type_name=ms.return_type,
                            type_id=TypeId.INVALID,
                            is_mut=False,
                            is_type_value=False,
                            is_indeterminate=False,
                            is_method=True,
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
            self.local_struct_members[tname] = mem_map^
            if is_enum_or_union:
                self.enum_infos[tname] = _EnumOrUnionInfo(tname, tdecl, variants)
            if to_file_scope and kind != SyntaxKind.DECL_EXTENSION:
                var sym = ctx.intern_sym(tname)
                self.file_scope_symbols[tname] = LocalBinding(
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
                                self.local_alias_targets[nm] = tbase
                            var sym = ctx.intern_sym(nm)
                            var ty_nm = tbase if has_tbase else nm
                            var ty = _intern_type_for_name(self.body, ty_nm)
                            self.file_scope_symbols[nm] = LocalBinding(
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
        var sig_opt = self._register_fn_sig(
            ctx,
            arena,
            decl_handle,
            abs_off,
            decl_id,
            add_to_local_fn_sigs=(not is_method and not already_registered),
        )
        var fn_name = sig_opt.value().name if sig_opt else String("")
        var ret_name = sig_opt.value().return_type if sig_opt else String("")
        var has_exp_ret = sig_opt.value().has_explicit_return if sig_opt else False
        var raises = sig_opt.value().raises if sig_opt else False
        var is_init = sig_opt.value().is_init if sig_opt else False
        var is_async = sig_opt.value().is_async if sig_opt else False

        var ret_ty = TypeId.INVALID
        var ret_decl = DeclId.INVALID
        if has_exp_ret and ret_name.byte_length() > 0:
            var rb = _strip_type_params(ret_name)
            if rb == "Self" and len(self.type_stack) > 0:
                ref tf = self.type_stack[len(self.type_stack) - 1]
                ret_ty = tf.type_id
                ret_decl = tf.decl_id
            elif case .some(lb) = self._lookup_local(rb):
                ret_decl = lb.decl_id
                ret_ty = _intern_type_for_name(self.body, ret_name, ret_decl)
            elif case .some(fb) = self.file_scope_symbols.find(rb):
                ret_decl = fb.decl_id
                ret_ty = _intern_type_for_name(self.body, ret_name, ret_decl)
            else:
                var rres = self._resolve_symbol_in_scope(ctx, rb)
                if len(rres[0]) > 0:
                    ret_decl = rres[0][0].decl_id
                ret_ty = _intern_type_for_name(self.body, ret_name, ret_decl)

        var fn_reg = self.body.ir.new_region(parent_decl=decl_id)
        var fn_blk = self.body.ir.new_block(fn_reg)
        var regs = List[RegionId]()
        regs.append(fn_reg)
        var fn_sym = self.body.ir.intern_str(fn_name)
        _ = self.body.emit_op(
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

        var prev_blk = self.cur_block
        var prev_reg = self.cur_region
        self.cur_region = fn_reg
        self.cur_block = fn_blk

        self._push_scope()
        self.fn_stack.append(
            _FnFrame(
                ret_type=ret_ty,
                ret_type_name=ret_name,
                ret_decl=ret_decl,
                has_explicit_return=has_exp_ret,
                raises=raises,
                is_async=is_async,
                is_init=is_init,
                decl_offset=abs_off,
                decl_len=arena.child_text_len(decl_handle),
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
                if a.name == "self" and len(self.type_stack) > 0:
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
                    elif case .some(fb) = self.file_scope_symbols.find(ab):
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

        # Inline body after `:` or indented `BLOCK`.
        var hdr_opt = _find_child(arena, decl_handle, SyntaxKind.HEADER)
        if case .some(hp) = hdr_opt:
            var htoks = _collect_non_trivia(arena, hp[0], abs_off + hp[1])
            var col_i = _find_top_level_tok(htoks, 0, len(htoks), SyntaxKind.COLON)
            if col_i >= 0 and col_i + 1 < len(htoks):
                self._check_single_stmt(ctx, arena, htoks, col_i + 1, len(htoks))

        var blk_opt = _find_child(arena, decl_handle, SyntaxKind.BLOCK)
        if case .some(bp) = blk_opt:
            self._check_block_or_skipped(ctx, arena, bp[0], abs_off + bp[1])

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
        var info = self._preregister_type_decl(
            ctx, arena, decl_handle, abs_off, kind, to_file_scope=False
        )
        var tname = info[0]
        var tty = info[1]
        var tdecl = info[2]
        var is_enum_or_union = info[3]
        var gparams = info[4].copy()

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
        _ = self.body.emit_op(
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
        var frame = _TypeCtxFrame(tname, tty, tdecl, is_enum_or_union)
        if case .some(ref mems) = self.local_struct_members.find(tname):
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

        var blk_opt = _find_child(arena, decl_handle, SyntaxKind.BLOCK)
        if case .some(bp) = blk_opt:
            var blk = bp[0]
            var boff = abs_off + bp[1]
            # Check methods inside the type with `is_method=True` so they don't overwrite top-level `local_fn_sigs`.
            for i in range(arena.node_child_count(blk)):
                var ch = arena.node_child_at(blk, i)
                var ck = arena.child_kind(ch)
                var clen = arena.child_text_len(ch)
                if ck == SyntaxKind.DECL_FUNC:
                    self._check_fn_decl(ctx, arena, ch, boff, is_method=True)
                else:
                    self._check_item_node(ctx, arena, ch, boff)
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
    var checker = _BodyChecker(
        file_id=file_id,
        file_path=fpath,
        line_index=line_index,
        scope=scope,
        options=options,
        cancel=cancel,
        anchor_offset=anchor_offset,
        body_name=mod_name,
        fn_decl_id=DeclId.INVALID,
        has_base_image=has_base,
        prelude_scope=prelude_scope,
    )
    checker._check_item_node(ctx, gt.arena[], fn_node_handle, anchor_offset)
    if cancel.is_cancelled():
        return AnalysisResult[TypedBody].indeterminate(
            IndeterminateReason.CANCELLED
        )
    return AnalysisResult[TypedBody].known(checker.body.copy())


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
    var bodies = List[TypedBody]()
    var all_diags = List[Diagnostic]()
    if cancel.is_cancelled():
        return (bodies^, all_diags^)

    var tree = parse_source(
        text, PARSE_FULL, max_expr_nesting_depth=options.max_expr_nesting_depth
    )
    var line_index = FileLineIndex(text)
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
    var root = tree.root
    var checker = _BodyChecker(
        file_id=file_id,
        file_path=fpath,
        line_index=line_index,
        scope=scope,
        options=options,
        cancel=cancel,
        anchor_offset=UInt32(0),
        body_name=mod_name,
        fn_decl_id=DeclId.INVALID,
        has_base_image=has_base,
        prelude_scope=prelude_scope,
    )

    # Pass 1: Pre-register ALL top-level declarations & imports (functions,
    # structs, traits, enums, unions, extensions, comptime aliases, vars,
    # wildcard/relative/multiline imports) so forward references and `_private`
    # sibling decls resolve cleanly in Pass 2.
    var off = UInt32(0)
    var child_count = tree.arena[].node_child_count(root)
    for i in range(child_count):
        var ch = tree.arena[].node_child_at(root, i)
        var tlen = tree.arena[].child_text_len(ch)
        checker._preregister_top_level_decl(ctx, tree.arena[], ch, off)
        off += tlen

    # Pass 2: Check all top-level items (functions, structs, enums, unions, stmts).
    off = UInt32(0)
    for i in range(child_count):
        if cancel.is_cancelled() or checker.stop_for_completion:
            break
        var ch = tree.arena[].node_child_at(root, i)
        var tlen = tree.arena[].child_text_len(ch)
        var ck = tree.arena[].child_kind(ch)
        if ck == SyntaxKind.DECL_FUNC:
            var item_checker = _BodyChecker(
                file_id=file_id,
                file_path=fpath,
                line_index=line_index,
                scope=scope,
                options=options,
                cancel=cancel,
                anchor_offset=off,
                body_name=mod_name,
                fn_decl_id=DeclId.INVALID,
                has_base_image=has_base,
                prelude_scope=prelude_scope,
            )
            item_checker.local_fn_sigs = checker.local_fn_sigs.copy()
            item_checker.local_decorators = checker.local_decorators.copy()
            item_checker.local_struct_members = checker.local_struct_members.copy()
            item_checker.local_alias_targets = checker.local_alias_targets.copy()
            item_checker.file_scope_symbols = checker.file_scope_symbols.copy()
            item_checker.enum_infos = checker.enum_infos.copy()
            item_checker._check_fn_decl(
                ctx, tree.arena[], ch, off, already_registered=True
            )
            for di in range(len(item_checker.body.diagnostics)):
                all_diags.append(item_checker.body.diagnostics[di].copy())
            bodies.append(item_checker.body.copy())
        else:
            checker._check_item_node(ctx, tree.arena[], ch, off)
        off += tlen

    # Include top-level module body & diagnostics (variables, statements, structs, etc.).
    for di in range(len(checker.body.diagnostics)):
        all_diags.append(checker.body.diagnostics[di].copy())
    bodies.append(checker.body.copy())

    return (bodies^, all_diags^)
