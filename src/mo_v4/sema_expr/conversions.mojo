"""Bidirectional `ExprDest`, implicit conversions, and exact `mojo 1.3.0` diagnostics.

Layer: `mo_v4.sema_expr`.
Every type-display helper preserves alias names (`'Int'`, `'StringLiteral["hi"]'`)
and never leaks expanded `'SIMD[...]'` representations.

# upstream: Mojo/lib/MojoParser/ExprDest.cpp
# upstream: Mojo/lib/MojoParser/ExprConversions.cpp
# upstream: Mojo/lib/MojoParser/OverloadSet.cpp
# upstream: Mojo/lib/MojoParser/ExprNodes.cpp
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    DeclId,
    INVALID_RAW_ID,
    IndeterminateReason,
    StringInterner,
    SymId,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    CoreDeclKind,
    CoreTypeKind,
    CoreTypeStore,
    ERROR_TYPE_ID,
)
from mo_v4.resolve import (
    ModuleScope,
    ResolverContext,
    ScopeKind,
    lookup_member,
    resolve_path,
)
from mo_v4.sema_infer import InferenceState
from mo_v4.sema_traits import (
    WhereClause,
    check_where_clause,
    conforms_by_name,
    is_subtrait_by_name,
    parse_where_clause,
)
from mo_v4.sig import (
    DeclSignature,
    ParamSig,
    PassingKind,
    SynthesizedMethodKind,
    decl_signature,
    struct_layout,
)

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
    is_bool_type_name,
    is_concrete_dtype_token,
    is_known_builtin_scalar_name,
    is_optional_type_name,
    simd_dtype_arg,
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


def _is_ident_byte_conv(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _is_nonmat_literal_conversion(src_name: String, dst_name: String) -> Bool:
    """True iff `src_name` is a nonmaterializable literal that freely materializes to `dst_name`.

    # upstream: Mojo/lib/MojoParser/ParamInf.cpp:433-462
    """
    var sb = _strip_params(src_name)
    if sb != "IntLiteral" and sb != "FloatLiteral" and sb != "StringLiteral":
        return False
    var code = classify_builtin_conversion_names(src_name, dst_name)
    return (
        code == NAME_CONV_INT_LIT_TO_INT
        or code == NAME_CONV_INT_LIT_TO_FLOAT
        or code == NAME_CONV_FLOAT_LIT_TO_FLOAT
        or code == NAME_CONV_STRING_LIT_TO_STR
    )


def _nonmat_literal_target(src_name: String) -> String:
    var sb = _strip_params(src_name)
    if sb == "IntLiteral":
        return String("Int")
    if sb == "FloatLiteral":
        return String("Float64")
    if sb == "StringLiteral":
        return String("String")
    return src_name


def _split_type_args_conv(raw: String) -> List[String]:
    var out = List[String]()
    var bs = raw.as_bytes()
    var n = len(bs)
    var lb = -1
    var rb = -1
    var depth = 0
    for i in range(n):
        var c = bs[i]
        if c == UInt8(ord("[")):
            if depth == 0 and lb < 0:
                lb = i
            depth += 1
        elif c == UInt8(ord("]")) and depth > 0:
            depth -= 1
            if depth == 0 and lb >= 0:
                rb = i
                break
    if lb < 0 or rb <= lb + 1:
        return out^
    var d = 0
    var seg_s = lb + 1
    var in_q: UInt8 = 0
    var esc = False
    for i in range(lb + 1, rb):
        var c = bs[i]
        if in_q != 0:
            if esc:
                esc = False
            elif c == UInt8(ord("\\")):
                esc = True
            elif c == in_q:
                in_q = 0
            continue
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            in_q = c
            continue
        if c == UInt8(ord("[")) or c == UInt8(ord("(")) or c == UInt8(ord("{")):
            d += 1
        elif (
            c == UInt8(ord("]")) or c == UInt8(ord(")")) or c == UInt8(ord("}"))
        ) and d > 0:
            d -= 1
        elif c == UInt8(ord(",")) and d == 0:
            var seg = _trim_ws(String(raw[byte=seg_s:i]))
            if seg.byte_length() > 0:
                out.append(seg)
            seg_s = i + 1
    var last = _trim_ws(String(raw[byte=seg_s:rb]))
    if last.byte_length() > 0:
        out.append(last)
    return out^


def _origin_expr_requires_mut(raw: String) -> Bool:
    var s = _trim_ws(raw)
    if (
        s == "MutOrigin"
        or s == "MutStaticOrigin"
        or s == "MutAnyOrigin"
        or s == "MutExternalOrigin"
        or s == "MutUnsafeOrigin"
    ):
        return True
    if not _starts_with(s, "Origin[") and not _starts_with(s, "AnyOrigin["):
        return False
    var args = _split_type_args_conv(s)
    for i in range(len(args)):
        var a = _trim_ws(args[i])
        if _starts_with(a, "mut"):
            var eq = -1
            var abs_ = a.as_bytes()
            for j in range(3, len(abs_)):
                if abs_[j] == UInt8(ord(" ")) or abs_[j] == UInt8(ord("\t")):
                    continue
                if abs_[j] == UInt8(ord("=")):
                    eq = j
                break
            if eq >= 0:
                var rhs = _trim_ws(String(a[byte=eq + 1 : len(abs_)]))
                if rhs == "True" or rhs == "Bool(True)":
                    return True
    return False


def _ref_arg_requires_mut(
    ref_prefix: String, fn_params: List[ParamSig]
) -> Bool:
    """True iff `ref[O]` names a mutable origin or origin param requiring `mut=True`.

    # upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:84-90
    """
    var p = _trim_ws(ref_prefix)
    if p.byte_length() == 0:
        return False
    var pb = p.as_bytes()
    if pb[0] == UInt8(ord("[")) and pb[len(pb) - 1] == UInt8(ord("]")):
        p = _trim_ws(String(p[byte=1 : len(pb) - 1]))
    if p.byte_length() == 0:
        return False
    if _origin_expr_requires_mut(p):
        return True
    for i in range(len(fn_params)):
        if fn_params[i].name == p:
            return _origin_expr_requires_mut(fn_params[i].type_name)
    return False


def _strip_self_dot(name: String) -> Tuple[Bool, String]:
    var s = _trim_ws(name)
    if _starts_with(s, "Self."):
        return (True, String(s[byte=5 : s.byte_length()]))
    return (False, s)


def _substitute_param_bindings_in_type(
    ty_str: String,
    struct_params: List[ParamSig],
    dst_args: List[String],
    fn_params: List[ParamSig] = List[ParamSig](),
) -> String:
    if len(struct_params) == 0 or len(dst_args) == 0:
        return ty_str
    var self_pmap = Dict[String, String]()
    var bare_pmap = Dict[String, String]()
    var cnt = min(len(struct_params), len(dst_args))
    for i in range(cnt):
        var pname = struct_params[i].name
        if pname.byte_length() == 0:
            continue
        var pval = _trim_ws(dst_args[i])
        self_pmap[pname] = pval
        var shadowed = False
        for fi in range(len(fn_params)):
            if fn_params[fi].name == pname:
                shadowed = True
                break
        if not shadowed:
            bare_pmap[pname] = pval
    var b = ty_str.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    var bracket_depth = 0
    while i < n:
        var ch = b[i]
        if ch == UInt8(ord("[")):
            bracket_depth += 1
            out.write("[")
            i += 1
            continue
        if ch == UInt8(ord("]")):
            if bracket_depth > 0:
                bracket_depth -= 1
            out.write("]")
            i += 1
            continue
        if (
            (ch >= UInt8(ord("a")) and ch <= UInt8(ord("z")))
            or (ch >= UInt8(ord("A")) and ch <= UInt8(ord("Z")))
            or ch == UInt8(ord("_"))
        ):
            var s = i
            i += 1
            while i < n and _is_ident_byte_conv(b[i]):
                i += 1
            var ident = String(StringSpan(unsafe_from_utf8=b[s:i]))
            if ident == "Self" and i < n and b[i] == UInt8(ord(".")):
                var j = i + 1
                while j < n and _is_ident_byte_conv(b[j]):
                    j += 1
                var member = String(StringSpan(unsafe_from_utf8=b[i + 1 : j]))
                if member.byte_length() > 0:
                    if case .some(rep) = self_pmap.find(member):
                        out.write(rep)
                        i = j
                        continue
            # Lowered `std.mojoc` method signatures omit `Self.` inside `[...]`
            # (e.g. `SIMD.__init__(value: Scalar[dtype])`). Substitute unshadowed
            # bare struct params in type-arg position as well as exact matches.
            var allow_bare = bracket_depth > 0 or (s == 0 and i == n)
            if allow_bare:
                var prev_is_dot = s > 0 and b[s - 1] == UInt8(ord("."))
                var next_is_dot = i < n and b[i] == UInt8(ord("."))
                var k = i
                while k < n and (
                    b[k] == UInt8(ord(" ")) or b[k] == UInt8(ord("\t"))
                ):
                    k += 1
                var next_is_eq = k < n and b[k] == UInt8(ord("="))
                if not prev_is_dot and not next_is_dot and not next_is_eq:
                    if case .some(rep) = bare_pmap.find(ident):
                        out.write(rep)
                        continue
            out.write(ident)
            continue
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
        i += 1
    return out^


def _split_top_level_amp(raw: String) -> List[String]:
    var out = List[String]()
    var bs = raw.as_bytes()
    var n = len(bs)
    var depth = 0
    var seg_s = 0
    for i in range(n):
        var c = bs[i]
        if c == UInt8(ord("[")) or c == UInt8(ord("(")):
            depth += 1
        elif (c == UInt8(ord("]")) or c == UInt8(ord(")"))) and depth > 0:
            depth -= 1
        elif c == UInt8(ord("&")) and depth == 0:
            var part = _trim_ws(String(raw[byte=seg_s:i]))
            if part.byte_length() > 0:
                out.append(part^)
            seg_s = i + 1
    var tail = _trim_ws(String(raw[byte=seg_s:n]))
    if tail.byte_length() > 0:
        out.append(tail^)
    return out^


def _is_trait_param_bound_impl(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    bound_name: String,
    mut visited: List[String],
) -> Bool:
    """True iff `bound_name` resolves to a trait declaration (or trait alias/composition)."""
    var bn = strip_outer_parens(_trim_ws(bound_name))
    if bn.byte_length() == 0:
        return False
    if _starts_with(bn, "type[") and bn.as_bytes()[bn.byte_length() - 1] == UInt8(
        ord("]")
    ):
        bn = _trim_ws(String(bn[byte=5 : bn.byte_length() - 1]))
    var parts = _split_top_level_amp(bn)
    if len(parts) > 1:
        for pi in range(len(parts)):
            if not _is_trait_param_bound_impl(ctx, scope, parts[pi], visited):
                return False
        return True
    var b = _strip_params(bn)
    if b.byte_length() == 0:
        return False
    if b == "AnyType":
        return True
    for vi in range(len(visited)):
        if visited[vi] == b:
            return False
    visited.append(b)
    var res = resolve_path(ctx, scope, b)
    if not res.is_known():
        _ = visited.pop()
        return False
    var syms = res.value.value().copy()
    for si in range(len(syms)):
        ref sym = syms[si]
        if sym.decl_kind == CoreDeclKind.TRAIT.code:
            _ = visited.pop()
            return True
        if sym.decl_kind == CoreDeclKind.ALIAS.code and sym.decl_id.is_valid():
            var sig_r = decl_signature(ctx, sym.decl_id)
            if sig_r.is_known():
                ref sig = sig_r.value.value()
                if sig.alias_value.byte_length() > 0 and _is_trait_param_bound_impl(
                    ctx, scope, sig.alias_value, visited
                ):
                    _ = visited.pop()
                    return True
    _ = visited.pop()
    return False


def _is_trait_param_bound(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    bound_name: String,
) -> Bool:
    var visited = List[String]()
    return _is_trait_param_bound_impl(ctx, scope, bound_name, visited)


def _type_satisfies_bound(
    mut ctx: ResolverContext,
    src_name: String,
    bound_name: String,
    caller_param_bounds: Dict[String, String],
    scope: ModuleScope,
    bound_verified_trait: Bool = False,
) -> UInt8:
    """Return 1=CONFORMS, 0=DOES_NOT_CONFORM, 2=INDETERMINATE."""
    var bn = _trim_ws(bound_name)
    # Split top-level trait intersections (`A & B & ...`) from lowered `TRAIT_TYPE`.
    var conjuncts = List[String]()
    var bbytes = bn.as_bytes()
    var bdepth = 0
    var bseg_start = 0
    for bi in range(len(bbytes)):
        var bc = bbytes[bi]
        if bc == UInt8(ord("[")) or bc == UInt8(ord("(")) or bc == UInt8(ord("{")):
            bdepth += 1
        elif bc == UInt8(ord("]")) or bc == UInt8(ord(")")) or bc == UInt8(ord("}")):
            if bdepth > 0:
                bdepth -= 1
        elif bc == UInt8(ord("&")) and bdepth == 0:
            var part = _trim_ws(String(bn[byte=bseg_start:bi]))
            if part.byte_length() > 0:
                conjuncts.append(part^)
            bseg_start = bi + 1
    if len(conjuncts) > 0:
        var tail = _trim_ws(String(bn[byte=bseg_start : bn.byte_length()]))
        if tail.byte_length() > 0:
            conjuncts.append(tail^)
    if len(conjuncts) > 1:
        var saw_indet_c = False
        for ci in range(len(conjuncts)):
            var cr = _type_satisfies_bound(
                ctx,
                src_name,
                conjuncts[ci],
                caller_param_bounds,
                scope,
                bound_verified_trait=False,
            )
            if cr == UInt8(0):
                return UInt8(0)
            if cr == UInt8(2):
                saw_indet_c = True
        return UInt8(2) if saw_indet_c else UInt8(1)
    var bb = _strip_params(bn)
    if bb.byte_length() == 0 or bb == "AnyType":
        return UInt8(1)
    if not bound_verified_trait and not _is_trait_param_bound(ctx, scope, bn):
        return UInt8(0)
    var eff_src = _nonmat_literal_target(src_name)
    var eb = _strip_params(eff_src)
    var empty_state = InferenceState()
    if case .some(cb) = caller_param_bounds.find(eb):
        var cb_clean = _trim_ws(cb)
        if _strip_params(cb_clean) == bb:
            return UInt8(1)
        if is_subtrait_by_name(ctx, scope, cb_clean, bn):
            return UInt8(1)
        var conf_cb = conforms_by_name(ctx, scope, cb_clean, bn, empty_state)
        if conf_cb.is_conforms():
            return UInt8(1)
        if conf_cb.is_does_not_conform():
            return UInt8(0)
        return UInt8(2)
    var conf = conforms_by_name(ctx, scope, eff_src, bn, empty_state)
    if conf.is_conforms():
        return UInt8(1)
    if conf.is_does_not_conform():
        return UInt8(0)
    return UInt8(2)


def _is_bare_ident_conv(s: String) -> Bool:
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    var b0 = bs[0]
    if not (
        (b0 >= UInt8(ord("a")) and b0 <= UInt8(ord("z")))
        or (b0 >= UInt8(ord("A")) and b0 <= UInt8(ord("Z")))
        or b0 == UInt8(ord("_"))
    ):
        return False
    for i in range(1, len(bs)):
        if not _is_ident_byte_conv(bs[i]):
            return False
    return True


def _is_symbolic_or_unbound_type_arg(
    arg: String,
    struct_params: List[ParamSig],
    dst_args: List[String],
    fn_params: List[ParamSig],
) -> Bool:
    var a = _trim_ws(arg)
    if a.byte_length() == 0:
        return True
    if (
        "=" in a
        or "*" in a
        or "_mlir_origin" in a
        or "type_of(" in a
        or "downcast[" in a
        or "Self." in a
        or "#" in a
    ):
        return True
    if _is_bare_ident_conv(a):
        for fi in range(len(fn_params)):
            if fn_params[fi].name == a:
                return True
        for pi in range(len(struct_params)):
            if struct_params[pi].name == a and pi >= len(dst_args):
                return True
    return False


def _match_implicit_ctor_type(
    mut ctx: ResolverContext,
    src_name: String,
    raw_arg_ty: String,
    struct_params: List[ParamSig],
    dst_args: List[String],
    caller_param_bounds: Dict[String, String],
    scope: ModuleScope,
    fn_params: List[ParamSig] = List[ParamSig](),
) -> UInt8:
    """Return 1=match, 0=reject, 2=indeterminate for a single `@implicit __init__` arg."""
    var raw_trimmed = _trim_ws(raw_arg_ty)
    var src_base = _strip_params(src_name)
    var raw_arg_base = _strip_params(raw_trimmed)

    # Check variadic `Tuple[*...]` (and lowered `std.mojoc` `Tuple[TypeList[...]]`)
    # BEFORE substituting `Self.<param>` so `Tuple[*Self.Ts]` never collapses to `Tuple[*Int]`.
    if raw_arg_base == "Tuple" and src_base == "Tuple":
        var ra_elems = _split_type_args_conv(raw_trimmed)
        var s_elems = _split_type_args_conv(src_name)
        var is_star_pack = len(ra_elems) == 1 and _starts_with(ra_elems[0], "*")
        var is_typelist_pack = (
            len(ra_elems) == 1
            and _starts_with(_trim_ws(ra_elems[0]), "TypeList[")
        )
        var is_witness_typelist_pack = False
        var witness_param = String("")
        if len(ra_elems) == 2 and _starts_with(_trim_ws(ra_elems[1]), "TypeList["):
            var w0 = _strip_self_dot(_trim_ws(ra_elems[0]))[1]
            if w0 == "values":
                is_witness_typelist_pack = True
            elif w0.byte_length() > 7 and String(
                w0[byte=w0.byte_length() - 7 : w0.byte_length()]
            ) == ".values":
                is_witness_typelist_pack = True
                witness_param = String(w0[byte=0 : w0.byte_length() - 7])
        if is_star_pack or is_typelist_pack or is_witness_typelist_pack:
            var pack_idx = -1
            if is_star_pack:
                var pack_raw = _trim_ws(
                    String(ra_elems[0][byte=1 : ra_elems[0].byte_length()])
                )
                var pack_p = _strip_self_dot(pack_raw)[1]
                # Lowered `std.mojoc` signatures may spell `Tuple[*Self.Ts]` as `Tuple[*Ts.values]`.
                if pack_p.byte_length() > 7 and String(
                    pack_p[byte=pack_p.byte_length() - 7 : pack_p.byte_length()]
                ) == ".values":
                    var trimmed_p = String(pack_p[byte=0 : pack_p.byte_length() - 7])
                    pack_p = trimmed_p^
                for pi in range(len(struct_params)):
                    if struct_params[pi].name == pack_p and (
                        struct_params[pi].is_variadic
                        or _starts_with(_trim_ws(struct_params[pi].type_name), "TypeList")
                    ):
                        pack_idx = pi
                        break
            else:
                for pi in range(len(struct_params)):
                    if (
                        witness_param.byte_length() > 0
                        and struct_params[pi].name != witness_param
                    ):
                        continue
                    if struct_params[pi].is_variadic or _starts_with(
                        _trim_ws(struct_params[pi].type_name), "TypeList"
                    ):
                        pack_idx = pi
                        break
            if pack_idx < 0:
                return UInt8(0)
            var pack_bound = _trim_ws(struct_params[pack_idx].type_name)
            if _starts_with(pack_bound, "TypeList["):
                var tl_args = _split_type_args_conv(pack_bound)
                if len(tl_args) > 0:
                    pack_bound = tl_args[0]
            if len(dst_args) > 0:
                if len(s_elems) != len(dst_args):
                    return UInt8(0)
                var saw_ind = False
                for ei in range(len(s_elems)):
                    var er = _match_implicit_ctor_type(
                        ctx,
                        s_elems[ei],
                        dst_args[ei],
                        List[ParamSig](),
                        List[String](),
                        caller_param_bounds,
                        scope,
                    )
                    if er == UInt8(0):
                        return UInt8(0)
                    if er == UInt8(2):
                        saw_ind = True
                return UInt8(2) if saw_ind else UInt8(1)
            if len(s_elems) == 0:
                return UInt8(1)
            var pack_bound_verified = False
            var pb_base_chk = _strip_params(_trim_ws(pack_bound))
            if pb_base_chk.byte_length() > 0 and ctx.state.base_image:
                for tri in range(len(struct_params[pack_idx].traits)):
                    var td = struct_params[pack_idx].traits[tri].trait_decl
                    if (
                        struct_params[pack_idx].traits[tri].name == pb_base_chk
                        and td.is_valid()
                    ):
                        if case .some(rec) = ctx.state.base_image.value().decl_record(
                            td.raw
                        ):
                            if rec.kind == CoreDeclKind.TRAIT.code:
                                pack_bound_verified = True
                                break
            var saw_ind_p = False
            for ei in range(len(s_elems)):
                var br = _type_satisfies_bound(
                    ctx,
                    s_elems[ei],
                    pack_bound,
                    caller_param_bounds,
                    scope,
                    bound_verified_trait=pack_bound_verified,
                )
                if br == UInt8(0):
                    return UInt8(0)
                if br == UInt8(2):
                    saw_ind_p = True
            return UInt8(2) if saw_ind_p else UInt8(1)

    var first_arg_ty = _substitute_param_bindings_in_type(
        raw_trimmed, struct_params, dst_args, fn_params
    )
    var arg_base = _strip_params(first_arg_ty)
    # `Scalar[dtype]` is a zero-cost alias for `SIMD[dtype, 1]` (M5 preserves the alias in BaseImage).
    # Normalize both sides symmetrically so symbolic `Scalar[dt]` matches `SIMD[dt, 1]` / `Scalar[Self.dt]`.
    if arg_base == "Scalar":
        var sc_args = _split_type_args_conv(first_arg_ty)
        if len(sc_args) == 1:
            first_arg_ty = String("SIMD[", _trim_ws(sc_args[0]), ", 1]")
            arg_base = String("SIMD")
    var eff_src_name = src_name
    var eff_src_base = src_base
    if eff_src_base == "Scalar":
        var src_sc_args = _split_type_args_conv(eff_src_name)
        if len(src_sc_args) == 1:
            eff_src_name = String("SIMD[", _trim_ws(src_sc_args[0]), ", 1]")
            eff_src_base = String("SIMD")

    # Fixed-arity Tuple: require exact arity and per-element compatibility.
    if arg_base == "Tuple" and eff_src_base == "Tuple":
        var a_elems = _split_type_args_conv(first_arg_ty)
        var s_elems = _split_type_args_conv(eff_src_name)
        if len(a_elems) != len(s_elems):
            return UInt8(0)
        var saw_ind_f = False
        for ei in range(len(a_elems)):
            var er = _match_implicit_ctor_type(
                ctx,
                s_elems[ei],
                a_elems[ei],
                struct_params,
                dst_args,
                caller_param_bounds,
                scope,
            )
            if er == UInt8(0):
                return UInt8(0)
            if er == UInt8(2):
                saw_ind_f = True
        return UInt8(2) if saw_ind_f else UInt8(1)

    if arg_base == "StringLiteral" and _starts_with(src_name, "StringLiteral"):
        return UInt8(1)
    if arg_base == "IntLiteral" and src_base == "IntLiteral":
        return UInt8(1)
    if arg_base == "FloatLiteral" and src_base == "FloatLiteral":
        return UInt8(1)
    if (src_base == "None" and arg_base == "NoneType") or (
        src_base == "NoneType" and arg_base == "None"
    ):
        return UInt8(1)
    if arg_base == eff_src_base:
        if "[" in first_arg_ty and "[" in eff_src_name:
            if _trim_ws(first_arg_ty) == _trim_ws(eff_src_name):
                return UInt8(1)
            var code = classify_builtin_conversion_names(
                eff_src_name, first_arg_ty
            )
            if code == NAME_CONV_EXACT or code == NAME_CONV_ZERO_COST_ALIAS:
                return UInt8(1)
            if code == NAME_CONV_REJECT:
                return UInt8(0)
            # Compare generic/origin arguments element-by-element so concrete
            # mismatches (`SIMD[DType.float32, 2]` -> `Scalar[DType.float32]`,
            # `Wrap[Int]` -> `Wrap[String]`, `Foo[Int]` -> `Foo[Self.T]`,
            # `List[Int]` -> `Optional[List[String]]`,
            # `CStringSpan[origin_of(s)]` -> `Optional[CStringSpan[ImmStaticOrigin]]`)
            # reject even when `raw_trimmed` already contained `[`.
            var a_targs = _split_type_args_conv(first_arg_ty)
            var s_targs = _split_type_args_conv(eff_src_name)
            if len(a_targs) != len(s_targs):
                for ti in range(len(a_targs)):
                    if (
                        "=" in a_targs[ti]
                        or "*" in a_targs[ti]
                        or "_mlir_origin" in a_targs[ti]
                    ):
                        return UInt8(2)
                for ti in range(len(s_targs)):
                    if (
                        "=" in s_targs[ti]
                        or "*" in s_targs[ti]
                        or "_mlir_origin" in s_targs[ti]
                    ):
                        return UInt8(2)
                return UInt8(0)
            var saw_ind_g = False
            for ti in range(len(a_targs)):
                var at = _trim_ws(a_targs[ti])
                var st = _trim_ws(s_targs[ti])
                if at == st:
                    continue
                if _is_symbolic_or_unbound_type_arg(
                    at, struct_params, dst_args, fn_params
                ) or _is_symbolic_or_unbound_type_arg(
                    st, struct_params, List[String](), fn_params
                ):
                    saw_ind_g = True
                    continue
                var tr = _match_implicit_ctor_type(
                    ctx,
                    st,
                    at,
                    List[ParamSig](),
                    List[String](),
                    caller_param_bounds,
                    scope,
                )
                if tr == UInt8(0):
                    return UInt8(0)
                if tr == UInt8(2):
                    saw_ind_g = True
            return UInt8(2) if saw_ind_g else UInt8(1)
        return UInt8(1)
    # Concrete scalar alias (e.g. `Float32`, `Int32`) vs normalized `Scalar[dt]` -> `SIMD[dt, 1]`.
    # Only accept exact/zero-cost alias equivalence (never 2-step implicit ctor chains).
    if arg_base == "SIMD" and simd_dtype_arg(src_name).byte_length() > 0:
        var sc_code = classify_builtin_conversion_names(src_name, first_arg_ty)
        if sc_code == NAME_CONV_EXACT or sc_code == NAME_CONV_ZERO_COST_ALIAS:
            return UInt8(1)
        if sc_code == NAME_CONV_REJECT:
            return UInt8(0)
        if sc_code == NAME_CONV_INDETERMINATE:
            return UInt8(2)
    # Nonmaterializable literal materialization into single `@implicit __init__`
    # (never allows general 2-step `A -> B -> C` for non-literals).
    if _is_nonmat_literal_conversion(src_name, first_arg_ty):
        return UInt8(1)

    # Partially bound struct param (`var v: PartiallyBoundParam = 1` where arg is `Self.T`).
    var sd = _strip_self_dot(first_arg_ty)
    var cand_param = sd[1]
    if len(struct_params) > 0:
        for pi in range(len(struct_params)):
            if struct_params[pi].name != cand_param:
                continue
            if pi < len(dst_args):
                # Already explicitly bound and substituted above, did not match.
                return UInt8(0)
            var pbound = struct_params[pi].type_name
            var pb_base = _strip_params(_trim_ws(pbound))
            if pb_base == "AnyType":
                return UInt8(1)
            if _is_trait_param_bound(ctx, scope, pbound):
                return _type_satisfies_bound(
                    ctx,
                    src_name,
                    pbound,
                    caller_param_bounds,
                    scope,
                    bound_verified_trait=True,
                )
            if len(struct_params[pi].traits) > 0:
                var saw_ind_tr = False
                for tri in range(len(struct_params[pi].traits)):
                    var tr_name = struct_params[pi].traits[tri].name
                    var tr_decl = struct_params[pi].traits[tri].trait_decl
                    var tr_verified = False
                    if tr_decl.is_valid() and ctx.state.base_image:
                        if case .some(rec) = ctx.state.base_image.value().decl_record(
                            tr_decl.raw
                        ):
                            if rec.kind == CoreDeclKind.TRAIT.code:
                                tr_verified = True
                    if not tr_verified and not _is_trait_param_bound(
                        ctx, scope, tr_name
                    ):
                        return UInt8(0)
                    var br_tr = _type_satisfies_bound(
                        ctx,
                        src_name,
                        tr_name,
                        caller_param_bounds,
                        scope,
                        bound_verified_trait=True,
                    )
                    if br_tr == UInt8(0):
                        return UInt8(0)
                    if br_tr == UInt8(2):
                        saw_ind_tr = True
                return UInt8(2) if saw_ind_tr else UInt8(1)
            return UInt8(0)
    return UInt8(0)


def _substitute_conv_where_params(
    raw: String,
    struct_params: List[ParamSig],
    dst_args: List[String],
) -> String:
    if len(struct_params) == 0 or len(dst_args) == 0:
        return raw
    var pmap = Dict[String, String]()
    var cnt = min(len(struct_params), len(dst_args))
    for i in range(cnt):
        if struct_params[i].name.byte_length() > 0:
            pmap[struct_params[i].name] = _trim_ws(dst_args[i])
    var b = raw.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    while i < n:
        var ch = b[i]
        if (
            (ch >= UInt8(ord("a")) and ch <= UInt8(ord("z")))
            or (ch >= UInt8(ord("A")) and ch <= UInt8(ord("Z")))
            or ch == UInt8(ord("_"))
        ):
            var s = i
            i += 1
            while i < n and (
                (b[i] >= UInt8(ord("a")) and b[i] <= UInt8(ord("z")))
                or (b[i] >= UInt8(ord("A")) and b[i] <= UInt8(ord("Z")))
                or (b[i] >= UInt8(ord("0")) and b[i] <= UInt8(ord("9")))
                or b[i] == UInt8(ord("_"))
            ):
                i += 1
            var ident = String(StringSpan(unsafe_from_utf8=b[s:i]))
            if ident == "Self" and i < n and b[i] == UInt8(ord(".")):
                var j = i + 1
                while j < n and (
                    (b[j] >= UInt8(ord("a")) and b[j] <= UInt8(ord("z")))
                    or (b[j] >= UInt8(ord("A")) and b[j] <= UInt8(ord("Z")))
                    or (b[j] >= UInt8(ord("0")) and b[j] <= UInt8(ord("9")))
                    or b[j] == UInt8(ord("_"))
                ):
                    j += 1
                var member = String(StringSpan(unsafe_from_utf8=b[i + 1 : j]))
                if case .some(rep) = pmap.find(member):
                    out.write(rep)
                    i = j
                    continue
            if case .some(rep) = pmap.find(ident):
                out.write(rep)
            else:
                out.write(ident)
            continue
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
        i += 1
    return out^


def _match_single_implicit_init_sig(
    mut ctx: ResolverContext,
    sig: DeclSignature,
    src_name: String,
    struct_params: List[ParamSig],
    dst_args: List[String],
    src_is_mutable: Bool,
    src_mut_known: Bool,
    caller_param_bounds: Dict[String, String],
    scope: ModuleScope,
    assumptions: List[WhereClause] = List[WhereClause](),
    dst_name: String = "",
) -> Tuple[UInt8, ConversionKind]:
    if not sig.is_implicit_conversion:
        return (UInt8(0), ConversionKind.NONE)
    var non_self = 0
    var first_arg_ty = String("")
    var first_arg_conv = ArgConvention.READ
    var first_arg_ref_prefix = String("")
    var too_many_req = False
    for ai in range(len(sig.args)):
        var a = sig.args[ai].copy()
        if (
            a.is_self
            or a.is_synthetic
            or a.passing_kind == PassingKind.IMPLICIT
            or a.name == "self"
        ):
            continue
        if non_self == 0:
            first_arg_ty = _trim_ws(a.type_name)
            if first_arg_ty == "Self" and dst_name.byte_length() > 0:
                first_arg_ty = _trim_ws(dst_name)
            first_arg_conv = a.convention
            first_arg_ref_prefix = a.ref_prefix
            non_self += 1
        elif a.default_expr.byte_length() == 0:
            too_many_req = True
            break
    if too_many_req or non_self != 1:
        return (UInt8(0), ConversionKind.NONE)
    if (
        first_arg_conv == ArgConvention.REF
        and _ref_arg_requires_mut(first_arg_ref_prefix, sig.params)
        and src_mut_known
        and not src_is_mutable
    ):
        return (UInt8(0), ConversionKind.NONE)
    var mr = _match_implicit_ctor_type(
        ctx,
        src_name,
        first_arg_ty,
        struct_params,
        dst_args,
        caller_param_bounds,
        scope,
        sig.params,
    )
    if mr == UInt8(1):
        # Evaluate `@implicit __init__` `where` clauses against caller assumptions
        # (`conformance_parametric_constraint_alias.mojo:102-118`).
        if len(sig.where_clauses) > 0:
            var wst = InferenceState(fuel_limit=UInt32(256))
            for wi in range(len(sig.where_clauses)):
                var wtxt = _substitute_conv_where_params(
                    sig.where_clauses[wi].text, struct_params, dst_args
                )
                var wc = parse_where_clause(wtxt, sig.where_clauses[wi].message)
                var wres = check_where_clause(
                    ctx, wst, wc, scope=scope, assumptions=assumptions
                )
                if wres.is_does_not_conform():
                    return (UInt8(0), ConversionKind.NONE)
                if wres.is_indeterminate():
                    return (UInt8(2), ConversionKind.NONE)
        var sb = _strip_params(src_name)
        var ab = _strip_params(first_arg_ty)
        if (sb == "None" and ab == "NoneType") or (sb == "NoneType" and ab == "None"):
            return (UInt8(1), ConversionKind.NONE_TO_OPTIONAL)
        return (UInt8(1), ConversionKind.IMPLICIT_CTOR)
    return (mr, ConversionKind.NONE)


def _check_nominal_implicit_ctor(
    mut ctx: ResolverContext,
    src_name: String,
    dst_decl: DeclId,
    dst_name: String = "",
    src_is_mutable: Bool = True,
    src_mut_known: Bool = False,
    caller_param_bounds: Dict[String, String] = Dict[String, String](),
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    assumptions: List[WhereClause] = List[WhereClause](),
) -> ConversionOutcome:
    """Check whether `dst_decl` declares an `@implicit def __init__` (or `@fieldwise_init("implicit")`) accepting `src_name`."""
    if not dst_decl.is_valid():
        return ConversionOutcome.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var struct_params = List[ParamSig]()
    var dsig_res = decl_signature(ctx, dst_decl)
    if dsig_res.is_known():
        struct_params = dsig_res.value.value().params.copy()
    var dst_args = _split_type_args_conv(dst_name) if dst_name.byte_length() > 0 else List[String]()

    var init_res = lookup_member(ctx, dst_decl, String("__init__"))
    if init_res.is_indeterminate():
        return ConversionOutcome.indeterminate(init_res.reason)
    if not init_res.is_known():
        return ConversionOutcome.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var syms = init_res.value.value().copy()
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
        var m = _match_single_implicit_init_sig(
            ctx,
            sig,
            src_name,
            struct_params,
            dst_args,
            src_is_mutable,
            src_mut_known,
            caller_param_bounds,
            scope,
            assumptions,
            dst_name,
        )
        if m[0] == UInt8(1):
            return ConversionOutcome.yes(m[1])
        if m[0] == UInt8(2):
            saw_indet = True

    # Synthesized `@fieldwise_init("implicit")` fallback (never inverting `resolve -> sig`).
    if len(syms) == 0:
        var lay_res = struct_layout(ctx, dst_decl)
        if lay_res.is_known():
            var lay = lay_res.value.value().copy()
            if (
                lay.kind == CoreDeclKind.STRUCT
                and lay.has_fieldwise_init_decorator
                and lay.fieldwise_init_implicit
                and not lay.has_explicit_init
            ):
                for mi in range(len(lay.synthesized_methods)):
                    if lay.synthesized_methods[mi].kind == SynthesizedMethodKind.FIELDWISE_INIT:
                        var m_syn = _match_single_implicit_init_sig(
                            ctx,
                            lay.synthesized_methods[mi].signature,
                            src_name,
                            struct_params,
                            dst_args,
                            src_is_mutable,
                            src_mut_known,
                            caller_param_bounds,
                            scope,
                            assumptions,
                            dst_name,
                        )
                        if m_syn[0] == UInt8(1):
                            return ConversionOutcome.yes(m_syn[1])
                        if m_syn[0] == UInt8(2):
                            saw_indet = True
        elif lay_res.is_indeterminate():
            saw_indet = True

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


def _is_int_lit_token_conv(s: String) -> Bool:
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    var i = 1 if (len(bs) > 1 and bs[0] == UInt8(ord("-"))) else 0
    if i >= len(bs):
        return False
    while i < len(bs):
        if bs[i] < UInt8(ord("0")) or bs[i] > UInt8(ord("9")):
            return False
        i += 1
    return True


def _norm_dtype_token_conv(raw: String) -> String:
    var s = _trim_ws(raw)
    var tok: String
    if _starts_with(s, "DType."):
        tok = String(s[byte=6:])
    elif _starts_with(s, "."):
        tok = String(s[byte=1:])
    else:
        return String("")
    if is_concrete_dtype_token(tok):
        return tok^
    return String("")


def _has_concrete_type_arg_mismatch(src_name: String, dst_name: String) -> Bool:
    """True only for provably incompatible concrete builtin or generic type args."""
    if classify_builtin_conversion_names(src_name, dst_name) == NAME_CONV_REJECT:
        return True
    if " where " in src_name or " where " in dst_name:
        return False
    if not ("[" in src_name and "[" in dst_name):
        return False
    if _strip_params(src_name) != _strip_params(dst_name):
        return False
    var s_args = _split_type_args_conv(src_name)
    var d_args = _split_type_args_conv(dst_name)
    if len(s_args) == 0 or len(s_args) != len(d_args):
        return False
    for i in range(len(s_args)):
        var st = _trim_ws(s_args[i])
        var at = _trim_ws(d_args[i])
        if st == at or st == "_" or at == "_":
            continue
        if (
            "=" in st
            or "=" in at
            or "*" in st
            or "*" in at
            or "[" in st
            or "[" in at
            or "(" in st
            or "(" in at
            or "#" in st
            or "#" in at
        ):
            continue
        if _is_int_lit_token_conv(st) and _is_int_lit_token_conv(at):
            return True
        var sdt = _norm_dtype_token_conv(st)
        var adt = _norm_dtype_token_conv(at)
        if sdt.byte_length() > 0 and adt.byte_length() > 0:
            if sdt != adt:
                return True
            continue
        if (st == "True" or st == "False") and (at == "True" or at == "False"):
            return True
        if classify_builtin_conversion_names(st, at) == NAME_CONV_REJECT:
            return True
    return False


def _resolve_simd_decl_for_alias(
    mut ctx: ResolverContext, scope: ModuleScope
) -> DeclId:
    var res = resolve_path(ctx, scope, String("SIMD"))
    if res.is_known():
        var syms = res.value.value().copy()
        for i in range(len(syms)):
            if (
                syms[i].decl_kind == CoreDeclKind.STRUCT.code
                and syms[i].decl_id.is_valid()
            ):
                return syms[i].decl_id
    var res_fq = resolve_path(ctx, scope, String("std.simd.SIMD"))
    if res_fq.is_known():
        var syms_fq = res_fq.value.value().copy()
        for i in range(len(syms_fq)):
            if (
                syms_fq[i].decl_kind == CoreDeclKind.STRUCT.code
                and syms_fq[i].decl_id.is_valid()
            ):
                return syms_fq[i].decl_id
    return DeclId.INVALID


def _resolve_alias_dst_for_ctor(
    mut ctx: ResolverContext,
    dst_decl: DeclId,
    dst_name: String,
    dsig_in: DeclSignature,
    scope: ModuleScope,
) -> Tuple[DeclId, String, Bool]:
    """Resolve non-conditional alias chain to `(nominal_decl, dst_name, is_simd_scalar_alias)`."""
    var cur_decl = dst_decl
    var cur_name = dst_name
    var cur_sig = dsig_in.copy()
    var visited_decls = List[UInt32]()
    for _ in range(8):
        if cur_sig.kind != CoreDeclKind.ALIAS:
            break
        if cur_decl.is_valid():
            var seen = False
            for vi in range(len(visited_decls)):
                if visited_decls[vi] == cur_decl.raw:
                    seen = True
                    break
            if seen:
                return (DeclId.INVALID, String(""), False)
            visited_decls.append(cur_decl.raw)
        var cur_base = _strip_params(_trim_ws(cur_name))
        if " if " in cur_sig.alias_value and " else " in cur_sig.alias_value:
            return (DeclId.INVALID, String(""), False)
        var dt = simd_dtype_arg(cur_name)
        if dt.byte_length() == 0 and cur_sig.alias_value.byte_length() > 0:
            dt = simd_dtype_arg(cur_sig.alias_value)
        var av_base = _strip_params(_trim_ws(cur_sig.alias_value))
        var is_scalar_base = cur_base == "Scalar" or av_base == "Scalar"
        if (dt.byte_length() > 0 or is_scalar_base) and not is_bool_type_name(
            cur_base
        ):
            var simd_decl = _resolve_simd_decl_for_alias(ctx, scope)
            if not simd_decl.is_valid():
                return (DeclId.INVALID, String(""), False)
            var simd_dst_name: String
            if dt.byte_length() > 0:
                simd_dst_name = String("SIMD[DType.", dt, ", 1]")
            else:
                var s_args = _split_type_args_conv(cur_name)
                if len(s_args) == 1:
                    simd_dst_name = String(
                        "SIMD[", _trim_ws(s_args[0]), ", 1]"
                    )
                else:
                    simd_dst_name = String("SIMD")
            return (simd_decl, simd_dst_name^, True)
        if cur_sig.alias_value.byte_length() == 0:
            return (DeclId.INVALID, String(""), False)
        var next_name: String
        if len(cur_sig.params) > 0:
            var cur_args = _split_type_args_conv(cur_name)
            if len(cur_args) == 0:
                return (DeclId.INVALID, String(""), False)
            next_name = _substitute_param_bindings_in_type(
                cur_sig.alias_value, cur_sig.params, cur_args
            )
        else:
            next_name = _trim_ws(cur_sig.alias_value)
        if " if " in next_name and " else " in next_name:
            return (DeclId.INVALID, String(""), False)
        var next_base = _strip_params(next_name)
        if next_base.byte_length() == 0 or next_base == cur_base:
            return (DeclId.INVALID, String(""), False)
        if (
            simd_dtype_arg(next_name).byte_length() > 0
            or next_base == "Scalar"
        ) and not is_bool_type_name(next_base):
            var simd_decl_n = _resolve_simd_decl_for_alias(ctx, scope)
            if not simd_decl_n.is_valid():
                return (DeclId.INVALID, String(""), False)
            var ndt = simd_dtype_arg(next_name)
            var simd_dst_n: String
            if ndt.byte_length() > 0:
                simd_dst_n = String("SIMD[DType.", ndt, ", 1]")
            else:
                var ns_args = _split_type_args_conv(next_name)
                if len(ns_args) == 1:
                    simd_dst_n = String(
                        "SIMD[", _trim_ws(ns_args[0]), ", 1]"
                    )
                else:
                    simd_dst_n = String("SIMD")
            return (simd_decl_n, simd_dst_n^, True)
        var nres = resolve_path(ctx, scope, next_base)
        if not nres.is_known():
            return (DeclId.INVALID, String(""), False)
        var nsyms = nres.value.value().copy()
        var next_decl = DeclId.INVALID
        for ni in range(len(nsyms)):
            var dk = nsyms[ni].decl_kind
            if (
                dk == CoreDeclKind.TRAIT.code or dk == CoreDeclKind.FN.code
            ) and nsyms[ni].decl_id.is_valid():
                return (DeclId.INVALID, String(""), False)
            if (
                dk == CoreDeclKind.STRUCT.code
                or dk == CoreDeclKind.ENUM.code
                or dk == CoreDeclKind.UNION.code
                or dk == CoreDeclKind.ALIAS.code
            ) and nsyms[ni].decl_id.is_valid():
                next_decl = nsyms[ni].decl_id
                break
        if not next_decl.is_valid():
            return (DeclId.INVALID, String(""), False)
        var nsig_res = decl_signature(ctx, next_decl)
        if not nsig_res.is_known():
            return (DeclId.INVALID, String(""), False)
        var next_sig = nsig_res.value.value().copy()
        if (
            next_sig.kind == CoreDeclKind.STRUCT
            or next_sig.kind == CoreDeclKind.ENUM
            or next_sig.kind == CoreDeclKind.UNION
        ):
            return (next_decl, next_name^, False)
        if next_sig.kind == CoreDeclKind.ALIAS:
            cur_decl = next_decl
            cur_name = next_name^
            cur_sig = next_sig^
            continue
        return (DeclId.INVALID, String(""), False)
    return (DeclId.INVALID, String(""), False)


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
    src_is_mutable: Bool = True,
    src_mut_known: Bool = False,
    caller_param_bounds: Dict[String, String] = Dict[String, String](),
    scope: ModuleScope = ModuleScope(ScopeKind.SOURCE_MODULE, ""),
    assumptions: List[WhereClause] = List[WhereClause](),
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
        # Guard `types_equivalent_expanded` because `core_ir/types.mojo` does not
        # compare `name_sym`, and `_intern_type_for_name` drops generic params on
        # `STRUCT` records. Reject only provably concrete mismatches so symbolic,
        # defaulted, and aliased same-`decl_id` structs remain unaffected.
        var su_eq = types.unwrap_alias(src_type)
        var du_eq = types.unwrap_alias(dst_type)
        var sr_eq = types.get(su_eq)
        var dr_eq = types.get(du_eq)
        var eq_names_ok = True
        if (
            sr_eq.kind == CoreTypeKind.STRUCT
            or sr_eq.kind == CoreTypeKind.UNION
            or sr_eq.kind == CoreTypeKind.ENUM
            or sr_eq.kind == CoreTypeKind.TRAIT
            or sr_eq.kind == CoreTypeKind.TYPE_PARAM
            or (
                sr_eq.kind == CoreTypeKind.SIMD
                and sr_eq.param_expr == INVALID_RAW_ID
                and dr_eq.param_expr == INVALID_RAW_ID
            )
        ):
            if sr_eq.name_sym != dr_eq.name_sym or (
                sr_eq.child_count == 0
                and sr_eq.param_count == 0
                and dr_eq.child_count == 0
                and dr_eq.param_count == 0
                and _trim_ws(eff_src_name) != _trim_ws(eff_dst_name)
            ):
                if _has_concrete_type_arg_mismatch(eff_src_name, eff_dst_name):
                    eq_names_ok = False
        if eq_names_ok and types.types_equivalent_expanded(src_type, dst_type):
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
    # (e.g. `c_int = Int32`, `Int`, `Scalar[dt]`, `comptime Alias = Target`)
    # resolve through non-conditional chains to their nominal target.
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
                var resolved = _resolve_alias_dst_for_ctor(
                    ctx, dst_decl, dst_name, dsig, scope
                )
                if not resolved[0].is_valid():
                    return ConversionOutcome.indeterminate(
                        IndeterminateReason.SYMBOLIC_PARAM
                    )
                if resolved[2]:
                    var sb_chk = _strip_params(src_name)
                    var sdt_chk = simd_dtype_arg(src_name)
                    var src_is_simd_fam = (
                        sdt_chk.byte_length() > 0
                        or sb_chk == "SIMD"
                        or sb_chk == "Scalar"
                    )
                    var dst_dt_sym = simd_dtype_arg(resolved[1]).byte_length() == 0
                    if src_is_simd_fam and (
                        sdt_chk.byte_length() == 0 or dst_dt_sym
                    ):
                        return ConversionOutcome.indeterminate(
                            IndeterminateReason.SYMBOLIC_PARAM
                        )
                var alias_ctor_res = _check_nominal_implicit_ctor(
                    ctx,
                    src_name,
                    resolved[0],
                    dst_name=resolved[1],
                    src_is_mutable=src_is_mutable,
                    src_mut_known=src_mut_known,
                    caller_param_bounds=caller_param_bounds,
                    scope=scope,
                    assumptions=assumptions,
                )
                if not alias_ctor_res.is_indeterminate():
                    return alias_ctor_res^
                return ConversionOutcome.indeterminate(
                    IndeterminateReason.SYMBOLIC_PARAM
                )
        var ctor_res = _check_nominal_implicit_ctor(
            ctx,
            src_name,
            dst_decl,
            dst_name=dst_name,
            src_is_mutable=src_is_mutable,
            src_mut_known=src_mut_known,
            caller_param_bounds=caller_param_bounds,
            scope=scope,
            assumptions=assumptions,
        )
        if not ctor_res.is_indeterminate():
            return ctor_res^

    return name_res^
