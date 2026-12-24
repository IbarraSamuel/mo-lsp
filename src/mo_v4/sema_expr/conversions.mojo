"""Bidirectional `ExprDest`, implicit conversions, and exact `mojo 1.3.0` diagnostics.

Layer: `mo_v4.sema_expr`.
Every type-display helper preserves alias names (`'Int'`, `'StringLiteral["hi"]'`)
and never leaks expanded `'SIMD[...]'` representations.

# upstream: Mojo/lib/MojoParser/ExprDest.cpp
# upstream: Mojo/lib/MojoParser/ExprConversions.cpp
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
"""

from std.collections import List, Optional

from mo_v4.base import (
    DeclId,
    INVALID_RAW_ID,
    IndeterminateReason,
    StringInterner,
    SymId,
    TypeId,
)
from mo_v4.core_ir import (
    CoreDeclKind,
    CoreTypeKind,
    CoreTypeStore,
    ERROR_TYPE_ID,
)
from mo_v4.resolve import ResolverContext, lookup_member
from mo_v4.sig import decl_signature

from mo_v4.sema_overload.fitness import (
    NAME_CONV_EXACT,
    NAME_CONV_FLOAT_LIT_TO_FLOAT,
    NAME_CONV_FN_TO_CLOSURE,
    NAME_CONV_IMPLICIT_CTOR,
    NAME_CONV_INDETERMINATE,
    NAME_CONV_INT_LIT_TO_FLOAT,
    NAME_CONV_INT_LIT_TO_INT,
    NAME_CONV_NEVER,
    NAME_CONV_NONE_TO_OPTIONAL,
    NAME_CONV_REJECT,
    NAME_CONV_STRING_LIT_TO_STR,
    NAME_CONV_TRAIT_UPCAST,
    NAME_CONV_VALUE_TO_OPTIONAL,
    NAME_CONV_ZERO_COST_ALIAS,
    classify_builtin_conversion_names,
    is_known_builtin_scalar_name,
    is_optional_type_name,
    strip_outer_parens,
    strip_type_params,
    trim_type_ws,
)
from mo_v4.sema_expr.typed_body import ExprContext


# ===-----------------------------------------------------------------------===#
# PatternDeclKind & ExprDest (1:1 port of upstream `ExprDest.cpp`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct PatternDeclKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Declaration mode for variable/pattern targets.

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:195 (operator<<)
    """

    var code: UInt8

    comptime NONE = Self(0)
    comptime VAR = Self(1)
    comptime REF = Self(2)
    comptime BIND = Self(3)

    def as_str(self) -> StaticString:
        if self.code == 1:
            return "kVar"
        if self.code == 2:
            return "kRef"
        if self.code == 3:
            return "kBind"
        return "kNone"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct ExprDestKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Discriminator matching upstream `ExprDest` representation variants.

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:168 (operator<<)
    """

    var code: UInt8

    comptime NULL = Self(0)
    comptime EXPECTED_TYPE = Self(1)
    comptime VAR_INIT = Self(2)
    comptime LVALUE_TYPE = Self(3)
    comptime CONTEXTUAL_TYPE = Self(4)

    def as_str(self) -> StaticString:
        if self.code == 1:
            return "ASTType"
        if self.code == 2:
            return "VarDeclOp"
        if self.code == 3:
            return "LValueInitializerType"
        if self.code == 4:
            return "LValueContextualType"
        return "NullRepresentation"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct ExprDest(Copyable, Movable):
    """Destination specification threaded downward through bidirectional checking.

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:215 (getExpectedTypeIfSpecified)
    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:233 (resetForError)
    """

    var kind: ExprDestKind
    var context: ExprContext
    var expected_type: TypeId
    var expected_type_name: String
    var expected_decl: DeclId
    var pattern_decl_kind: PatternDeclKind
    var is_mut: Bool
    var is_discarded: Bool
    var has_error: Bool

    def __init__(
        out self,
        kind: ExprDestKind = ExprDestKind.NULL,
        context: ExprContext = ExprContext.TOP_LEVEL_STMT,
        expected_type: TypeId = TypeId.INVALID,
        expected_type_name: String = "",
        expected_decl: DeclId = DeclId.INVALID,
        pattern_decl_kind: PatternDeclKind = PatternDeclKind.NONE,
        is_mut: Bool = False,
        is_discarded: Bool = False,
        has_error: Bool = False,
    ):
        self.kind = kind
        self.context = context
        self.expected_type = expected_type
        self.expected_type_name = expected_type_name
        self.expected_decl = expected_decl
        self.pattern_decl_kind = pattern_decl_kind
        self.is_mut = is_mut
        self.is_discarded = is_discarded
        self.has_error = has_error

    @staticmethod
    def null(context: ExprContext = ExprContext.TOP_LEVEL_STMT) -> Self:
        return Self(kind=ExprDestKind.NULL, context=context)

    @staticmethod
    def for_type(
        ty: TypeId,
        type_name: String,
        context: ExprContext,
        decl_id: DeclId = DeclId.INVALID,
    ) -> Self:
        return Self(
            kind=ExprDestKind.EXPECTED_TYPE,
            context=context,
            expected_type=ty,
            expected_type_name=type_name,
            expected_decl=decl_id,
        )

    @staticmethod
    def for_var_init(
        ty: TypeId,
        type_name: String,
        decl_id: DeclId = DeclId.INVALID,
        pattern_kind: PatternDeclKind = PatternDeclKind.VAR,
    ) -> Self:
        return Self(
            kind=ExprDestKind.VAR_INIT,
            context=ExprContext.VAR_INIT,
            expected_type=ty,
            expected_type_name=type_name,
            expected_decl=decl_id,
            pattern_decl_kind=pattern_kind,
        )

    @staticmethod
    def for_return(
        ty: TypeId,
        type_name: String,
        decl_id: DeclId = DeclId.INVALID,
    ) -> Self:
        return Self(
            kind=ExprDestKind.EXPECTED_TYPE,
            context=ExprContext.RETURN_VALUE,
            expected_type=ty,
            expected_type_name=type_name,
            expected_decl=decl_id,
        )

    @staticmethod
    def for_contextual(
        ty: TypeId,
        type_name: String,
        context: ExprContext,
        decl_id: DeclId = DeclId.INVALID,
    ) -> Self:
        return Self(
            kind=ExprDestKind.CONTEXTUAL_TYPE,
            context=context,
            expected_type=ty,
            expected_type_name=type_name,
            expected_decl=decl_id,
        )

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:215 (ExprDest::getExpectedTypeIfSpecified)
    def get_expected_type_if_specified(self) -> Optional[TypeId]:
        if self.kind == ExprDestKind.NULL:
            return None
        if not self.expected_type.is_valid():
            return None
        return Optional(self.expected_type)

    def has_expected_name(self) -> Bool:
        return (
            self.kind != ExprDestKind.NULL
            and self.expected_type_name.byte_length() > 0
        )

    # upstream: Mojo/lib/MojoParser/ExprDest.cpp:233 (ExprDest::resetForError)
    def reset_for_error(mut self):
        self.has_error = True


# ===-----------------------------------------------------------------------===#
# Exact `mojo 1.3.0` diagnostic message formatters
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadSet.cpp:894 (cannot implicitly convert)
def format_implicit_convert_error(
    src_type_name: String, dst_type_name: String
) -> String:
    """Format verbatim `mojo 1.3.0` implicit-conversion error."""
    var src_clean = strip_outer_parens(src_type_name)
    var dst_clean = strip_outer_parens(dst_type_name)
    return String(
        t"cannot implicitly convert '{src_clean}' value to '{dst_clean}'"
    )


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:2053 (value has no attribute)
def format_no_attribute_error(type_name: String, attr_name: String) -> String:
    """Format verbatim `mojo 1.3.0` missing-attribute error."""
    return String(t"'{type_name}' value has no attribute '{attr_name}'")


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:1032 (use of unknown declaration)
def format_unknown_decl_error(name: String) -> String:
    """Format verbatim `mojo 1.3.0` unknown declaration error."""
    return String(t"use of unknown declaration '{name}'")


# upstream: Mojo/lib/MojoParser/ExprNodes.cpp:2049 (not subscriptable)
def format_not_subscriptable_error(type_name: String) -> String:
    return String(
        t"'{type_name}' is not subscriptable, it does not implement the `__getitem__`/`__setitem__` methods"
    )


# upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1139
def format_cannot_raise_error() -> String:
    return String(
        "cannot call function that may raise in a context that cannot raise"
    )


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1687
def format_raise_outside_error() -> String:
    return String(
        "'raise' requires a surrounding 'try' block or the enclosing function to declare 'raises'"
    )


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1714
def format_bare_raise_error() -> String:
    return String(
        "a bare 'raise' can only re-raise an error in an 'except' block; raise an explicit error value instead"
    )


# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:660
def format_break_outside_loop_error() -> String:
    return String("'break' is not inside a loop")


# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:678
def format_continue_outside_loop_error() -> String:
    return String("'continue' is not inside a loop")


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:1478
def format_return_outside_fn_error() -> String:
    return String(
        "'return' must be inside a function; move this into a function body"
    )


# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:2534
def format_match_empty_error() -> String:
    return String("'match' statement must have at least one case")


# ===-----------------------------------------------------------------------===#
# Alias-preserving type display helpers
# ===-----------------------------------------------------------------------===#


def _starts_with(s: StringSpan[_], pfx: StaticString) -> Bool:
    var sb = s.as_bytes()
    var pb = pfx.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _strip_params(name: String) -> String:
    return strip_type_params(name)


def _trim_ws(s: String) -> String:
    return trim_type_ws(s)


def format_type_preserving_aliases(
    types: CoreTypeStore,
    strings: StringInterner,
    ty: TypeId,
    literal_text: String = "",
) -> String:
    """Format `ty` preserving alias names (`Int`, never `SIMD[...]`) and string literal values."""
    if not ty.is_valid() or ty == ERROR_TYPE_ID:
        return String("<error>")
    var rec = types.get(ty)
    if rec.kind == CoreTypeKind.STRING_LITERAL and literal_text.byte_length() > 0:
        return String(t'StringLiteral["{literal_text}"]')
    if rec.kind == CoreTypeKind.ALIAS_REF:
        var nm = strings.resolve(SymId(rec.name_sym))
        if nm.byte_length() > 0:
            if rec.child_count == 0:
                return nm
            return types.format_type(ty, strings)
    return types.format_type(ty, strings)


# ===-----------------------------------------------------------------------===#
# Implicit conversion classification & rules (`ExprConversions.cpp`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ConversionKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var code: UInt8

    comptime NONE = Self(0)
    comptime EXACT = Self(1)
    comptime ZERO_COST_ALIAS = Self(2)
    comptime NEVER_TO_ANY = Self(3)
    comptime INT_LITERAL_TO_INT = Self(4)
    comptime INT_LITERAL_TO_FLOAT = Self(5)
    comptime FLOAT_LITERAL_TO_FLOAT = Self(6)
    comptime STRING_LITERAL_TO_STR = Self(7)
    comptime NONE_TO_OPTIONAL = Self(8)
    comptime VALUE_TO_OPTIONAL = Self(9)
    comptime TRAIT_UPCAST = Self(10)
    comptime FN_TO_CLOSURE = Self(11)
    comptime IMPLICIT_CTOR = Self(12)
    comptime VARIADIC_UPCAST = Self(13)
    comptime ERROR_POISON = Self(14)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 1:
            return "exact"
        if c == 2:
            return "zero_cost_alias"
        if c == 3:
            return "never_to_any"
        if c == 4:
            return "int_literal_to_int"
        if c == 5:
            return "int_literal_to_float"
        if c == 6:
            return "float_literal_to_float"
        if c == 7:
            return "string_literal_to_str"
        if c == 8:
            return "none_to_optional"
        if c == 9:
            return "value_to_optional"
        if c == 10:
            return "trait_upcast"
        if c == 11:
            return "fn_to_closure"
        if c == 12:
            return "implicit_ctor"
        if c == 13:
            return "variadic_upcast"
        if c == 14:
            return "error_poison"
        return "none"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct ConversionStatus(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var code: UInt8

    comptime CONVERTIBLE = Self(0)
    comptime NOT_CONVERTIBLE = Self(1)
    comptime INDETERMINATE = Self(2)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "convertible"
        if self.code == 1:
            return "not_convertible"
        return "indeterminate"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct ConversionOutcome(Copyable, Movable):
    """Tri-state outcome of `can_implicitly_convert`."""

    var status: ConversionStatus
    var kind: ConversionKind
    var reason: IndeterminateReason
    var detail: String

    def __init__(
        out self,
        status: ConversionStatus,
        kind: ConversionKind = ConversionKind.NONE,
        reason: IndeterminateReason = IndeterminateReason.NONE,
        detail: String = "",
    ):
        self.status = status
        self.kind = kind
        self.reason = reason
        self.detail = detail

    @staticmethod
    def yes(kind: ConversionKind) -> Self:
        return Self(ConversionStatus.CONVERTIBLE, kind)

    @staticmethod
    def no(detail: String = "") -> Self:
        return Self(
            ConversionStatus.NOT_CONVERTIBLE,
            ConversionKind.NONE,
            IndeterminateReason.NONE,
            detail,
        )

    @staticmethod
    def indeterminate(reason: IndeterminateReason) -> Self:
        return Self(
            ConversionStatus.INDETERMINATE,
            ConversionKind.NONE,
            reason,
        )

    @always_inline
    def is_convertible(self) -> Bool:
        return self.status == ConversionStatus.CONVERTIBLE

    @always_inline
    def is_rejected(self) -> Bool:
        return self.status == ConversionStatus.NOT_CONVERTIBLE

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == ConversionStatus.INDETERMINATE


def _check_nominal_implicit_ctor(
    mut ctx: ResolverContext,
    src_name: String,
    dst_decl: DeclId,
) -> ConversionOutcome:
    """Check whether `dst_decl` declares an `@implicit def __init__` accepting `src_name`."""
    if not dst_decl.is_valid():
        return ConversionOutcome.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var init_res = lookup_member(ctx, dst_decl, String("__init__"))
    if init_res.is_indeterminate():
        return ConversionOutcome.indeterminate(init_res.reason)
    if not init_res.is_known():
        return ConversionOutcome.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var syms = init_res.value.value().copy()
    if len(syms) == 0:
        return ConversionOutcome.no()
    var src_base = _strip_params(src_name)
    var saw_indet = False
    for i in range(len(syms)):
        var cand_id = syms[i].decl_id
        if not cand_id.is_valid():
            continue
        var sig_res = decl_signature(ctx, cand_id)
        if sig_res.is_indeterminate():
            saw_indet = True
            continue
        if not sig_res.is_known():
            continue
        var sig = sig_res.value.value().copy()
        if not sig.is_implicit_conversion:
            continue
        # Require single non-self, non-synthetic argument (ignoring defaulted trailing args).
        var non_self = 0
        var first_arg_ty = String("")
        var too_many_req = False
        for ai in range(len(sig.args)):
            var a = sig.args[ai].copy()
            if a.is_self or a.is_synthetic or a.name == "self":
                continue
            if non_self == 0:
                first_arg_ty = _trim_ws(a.type_name)
                non_self += 1
            elif a.default_expr.byte_length() == 0:
                too_many_req = True
                break
        if too_many_req or non_self != 1:
            continue
        var arg_base = _strip_params(first_arg_ty)
        if arg_base == src_base:
            return ConversionOutcome.yes(ConversionKind.IMPLICIT_CTOR)
        if arg_base == "StringLiteral" and _starts_with(src_name, "StringLiteral"):
            return ConversionOutcome.yes(ConversionKind.IMPLICIT_CTOR)
        if arg_base == "IntLiteral" and src_base == "IntLiteral":
            return ConversionOutcome.yes(ConversionKind.IMPLICIT_CTOR)
        if arg_base == "FloatLiteral" and src_base == "FloatLiteral":
            return ConversionOutcome.yes(ConversionKind.IMPLICIT_CTOR)
        if (src_base == "None" and arg_base == "NoneType") or (
            src_base == "NoneType" and arg_base == "None"
        ):
            return ConversionOutcome.yes(ConversionKind.NONE_TO_OPTIONAL)
    if saw_indet:
        return ConversionOutcome.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    return ConversionOutcome.no()


def _conversion_kind_from_name_code(code: UInt8) -> ConversionKind:
    if code == NAME_CONV_EXACT:
        return ConversionKind.EXACT
    if code == NAME_CONV_ZERO_COST_ALIAS:
        return ConversionKind.ZERO_COST_ALIAS
    if code == NAME_CONV_NEVER:
        return ConversionKind.NEVER_TO_ANY
    if code == NAME_CONV_INT_LIT_TO_INT:
        return ConversionKind.INT_LITERAL_TO_INT
    if code == NAME_CONV_INT_LIT_TO_FLOAT:
        return ConversionKind.INT_LITERAL_TO_FLOAT
    if code == NAME_CONV_FLOAT_LIT_TO_FLOAT:
        return ConversionKind.FLOAT_LITERAL_TO_FLOAT
    if code == NAME_CONV_STRING_LIT_TO_STR:
        return ConversionKind.STRING_LITERAL_TO_STR
    if code == NAME_CONV_NONE_TO_OPTIONAL:
        return ConversionKind.NONE_TO_OPTIONAL
    if code == NAME_CONV_VALUE_TO_OPTIONAL:
        return ConversionKind.VALUE_TO_OPTIONAL
    if code == NAME_CONV_TRAIT_UPCAST:
        return ConversionKind.TRAIT_UPCAST
    if code == NAME_CONV_FN_TO_CLOSURE:
        return ConversionKind.FN_TO_CLOSURE
    if code == NAME_CONV_IMPLICIT_CTOR:
        return ConversionKind.IMPLICIT_CTOR
    return ConversionKind.NONE


def _contains_error_type_name(name: String) -> Bool:
    return "<error>" in name


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:2199 (classifyImplicitConversionImpl)
# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:2514 (emitImplicitConversionToType)
def can_implicitly_convert_names(
    src_name_in: String,
    dst_name_in: String,
    src_is_error: Bool = False,
    dst_is_error: Bool = False,
    src_is_unknown: Bool = False,
    dst_is_unknown: Bool = False,
) -> ConversionOutcome:
    """Classify implicit convertibility purely from alias-preserving type names.

    CAUTION: Must never collapse `Int` to `SIMD` or falsely accept invalid
    builtin conversions like `StringLiteral["hi"] -> Int`.
    """
    # Upstream ExprConversions.cpp:2523 — suppress cascading diagnostics when
    # either side is already canonical `ERROR_TYPE_ID` (including `Tuple[..., <error>]`).
    if src_is_error or dst_is_error:
        return ConversionOutcome.yes(ConversionKind.ERROR_POISON)
    if src_is_unknown or dst_is_unknown:
        return ConversionOutcome.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM
        )

    var src_name = strip_outer_parens(src_name_in)
    var dst_name = strip_outer_parens(dst_name_in)
    if src_name.byte_length() == 0 or dst_name.byte_length() == 0:
        return ConversionOutcome.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM
        )
    if _contains_error_type_name(src_name) or _contains_error_type_name(dst_name):
        return ConversionOutcome.yes(ConversionKind.ERROR_POISON)
    if src_name == "<unknown>" or dst_name == "<unknown>":
        return ConversionOutcome.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM
        )

    var code = classify_builtin_conversion_names(src_name, dst_name)
    if code == NAME_CONV_INDETERMINATE:
        return ConversionOutcome.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM
        )
    if code == NAME_CONV_REJECT:
        return ConversionOutcome.no()
    return ConversionOutcome.yes(_conversion_kind_from_name_code(code))


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:2199 (classifyImplicitConversionImpl)
def can_implicitly_convert(
    mut ctx: ResolverContext,
    types: CoreTypeStore,
    src_type: TypeId,
    dst_type: TypeId,
    src_name: String,
    dst_name: String,
    dst_decl: DeclId = DeclId.INVALID,
    type_strings: Optional[StringInterner] = None,
) -> ConversionOutcome:
    """Full implicit-conversion check combining fast rules, alias unwrap, and `@implicit` ctors."""
    var src_err = src_type == ERROR_TYPE_ID or types.is_error(src_type)
    var dst_err = dst_type == ERROR_TYPE_ID or types.is_error(dst_type)
    if src_err or dst_err:
        return ConversionOutcome.yes(ConversionKind.ERROR_POISON)

    var eff_src_name = src_name
    var eff_dst_name = dst_name

    if src_type.is_valid() and dst_type.is_valid():
        if src_type == dst_type:
            return ConversionOutcome.yes(ConversionKind.EXACT)
        if types.types_equivalent_expanded(src_type, dst_type):
            return ConversionOutcome.yes(ConversionKind.ZERO_COST_ALIAS)
        var su = types.unwrap_alias(src_type)
        var du = types.unwrap_alias(dst_type)
        var sr = types.get(su)
        var dr = types.get(du)
        if sr.kind == CoreTypeKind.NEVER:
            return ConversionOutcome.yes(ConversionKind.NEVER_TO_ANY)
        if sr.kind == CoreTypeKind.TYPE_PARAM or dr.kind == CoreTypeKind.TYPE_PARAM:
            return ConversionOutcome.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if dr.kind == CoreTypeKind.TRAIT:
            return ConversionOutcome.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        # `Bool` <-> `i1` structural zero-cost equivalence.
        if (sr.kind == CoreTypeKind.BOOL and dr.kind == CoreTypeKind.INT and dr.aux == 1) or (
            dr.kind == CoreTypeKind.BOOL and sr.kind == CoreTypeKind.INT and sr.aux == 1
        ):
            return ConversionOutcome.yes(ConversionKind.ZERO_COST_ALIAS)
        if sr.kind == CoreTypeKind.FN and dr.kind == CoreTypeKind.FN:
            if (
                sr.child_count == dr.child_count
                and sr.primary_type == dr.primary_type
            ):
                return ConversionOutcome.yes(ConversionKind.FN_TO_CLOSURE)
            return ConversionOutcome.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if sr.kind == CoreTypeKind.TUPLE and dr.kind == CoreTypeKind.TUPLE:
            if sr.child_count != dr.child_count:
                return ConversionOutcome.no(
                    String("tuple arity mismatch")
                )
            var sc = types.get_children(su)
            var dc = types.get_children(du)
            var saw_indet = False
            for i in range(len(sc)):
                var sub = can_implicitly_convert(
                    ctx,
                    types,
                    sc[i],
                    dc[i],
                    String(""),
                    String(""),
                    type_strings=type_strings,
                )
                if sub.is_rejected():
                    return sub^
                if sub.is_indeterminate():
                    saw_indet = True
            if saw_indet:
                return ConversionOutcome.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            return ConversionOutcome.yes(ConversionKind.EXACT)
        # If an alias wraps a builtin target (e.g. `_CastFn[dst] = OptionalReg[...]`),
        # retry name classification against the unwrapped underlying name without
        # mutating the caller's display name.
        if case .some(ref tstrings) = type_strings:
            if su != src_type:
                var u_src = types.format_type(su, tstrings)
                if sr.kind != CoreTypeKind.STRUCT:
                    if u_src.byte_length() > 0:
                        eff_src_name = u_src^
                elif (
                    is_optional_type_name(strip_type_params(u_src))
                    or is_known_builtin_scalar_name(strip_type_params(u_src))
                ):
                    eff_src_name = u_src^
            if du != dst_type:
                var u_dst = types.format_type(du, tstrings)
                if dr.kind != CoreTypeKind.STRUCT:
                    if u_dst.byte_length() > 0:
                        eff_dst_name = u_dst^
                elif (
                    is_optional_type_name(strip_type_params(u_dst))
                    or is_known_builtin_scalar_name(strip_type_params(u_dst))
                    or strip_type_params(u_dst) == "Variant"
                ):
                    eff_dst_name = u_dst^

    var name_res = can_implicitly_convert_names(
        src_name,
        dst_name,
        src_is_error=src_err,
        dst_is_error=dst_err,
        src_is_unknown=not src_type.is_valid() and src_name.byte_length() == 0,
        dst_is_unknown=not dst_type.is_valid() and dst_name.byte_length() == 0,
    )
    if not name_res.is_indeterminate():
        return name_res^

    if eff_src_name != src_name or eff_dst_name != dst_name:
        var alias_res = can_implicitly_convert_names(
            eff_src_name,
            eff_dst_name,
            src_is_error=src_err,
            dst_is_error=dst_err,
        )
        if not alias_res.is_indeterminate():
            return alias_res^

    # Consult destination declaration kind before looking up `@implicit __init__`:
    # traits require conformance checking (indeterminate here), and aliases
    # (e.g. `c_int = Int32`, `_DumpPath = Variant[...]`) must be checked against
    # their target expression rather than rejecting for lacking `__init__`.
    if dst_decl.is_valid() and src_name.byte_length() > 0:
        var dsig_res = decl_signature(ctx, dst_decl)
        if dsig_res.is_known():
            var dsig = dsig_res.value.value().copy()
            if dsig.kind == CoreDeclKind.TRAIT or dsig.kind == CoreDeclKind.FN:
                return ConversionOutcome.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
            if dsig.kind == CoreDeclKind.ALIAS:
                if dsig.alias_value.byte_length() > 0:
                    var av_res = can_implicitly_convert_names(
                        src_name,
                        dsig.alias_value,
                        src_is_error=src_err,
                        dst_is_error=dst_err,
                    )
                    if not av_res.is_indeterminate():
                        return av_res^
                return ConversionOutcome.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
        var ctor_res = _check_nominal_implicit_ctor(ctx, src_name, dst_decl)
        if not ctor_res.is_indeterminate():
            return ctor_res^

    return name_res^
