"""Overload fitness ranking and diagnostic helpers for `mo_v4.sema_overload`.

1:1 port of upstream `Mojo/lib/MojoParser/OverloadFitness.cpp` and
`OverloadFitness.h`.

# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp
# upstream: Mojo/lib/MojoParser/OverloadFitness.h
"""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import (
    DiagId,
    DiagNote,
    Diagnostic,
    IndeterminateReason,
    Severity,
    StringInterner,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    CoreTypeKind,
    CoreTypeStore,
)


# ===-----------------------------------------------------------------------===#
# Validity & ordering enums
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadFitness.h:OverloadFitness::Validity
@fieldwise_init
struct FitnessValidity(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Validity discriminant ordered from worst to best (`INVALID < INCONCLUSIVE < VALID`)."""

    var code: UInt8

    comptime INVALID = Self(0)  # kInvalid
    comptime CONSTRAINT_INCONCLUSIVE = Self(1)  # kFunctionConstraintInconclusive
    comptime VALID = Self(2)  # kValid

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    @always_inline
    def __lt__(self, other: Self) -> Bool:
        return self.code < other.code

    @always_inline
    def __le__(self, other: Self) -> Bool:
        return self.code <= other.code

    @always_inline
    def __gt__(self, other: Self) -> Bool:
        return self.code > other.code

    @always_inline
    def __ge__(self, other: Self) -> Bool:
        return self.code >= other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "invalid"
        if self.code == 1:
            return "constraint_inconclusive"
        if self.code == 2:
            return "valid"
        return "invalid"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::isBetter
@fieldwise_init
struct FitnessOrder(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Three-way comparison outcome between two `OverloadFitness` values."""

    var code: UInt8

    comptime BETTER = Self(0)
    comptime EQUAL = Self(1)
    comptime WORSE = Self(2)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "better"
        if self.code == 1:
            return "equal"
        if self.code == 2:
            return "worse"
        return "equal"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# ===-----------------------------------------------------------------------===#
# OverloadFitness
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadFitness.h:OverloadFitness
# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::isBetter
struct OverloadFitness(Copyable, Equatable, Movable):
    """Exact ranking metrics and validity for one overload candidate trial.

    Ranking tiers verbatim from `OverloadFitness.cpp:isBetter`:
      1. `num_implicit_conversions` (0 exact, +1 nonmaterializable / empty vararg,
         +2 normal implicit conversion / nonmaterializable self conversion)
      2. `passes_var_arg_argument` (False < True; non-variadic beats variadic)
      3. `num_mismatched_conventions` (+1 reg-passable in memory / rvalue->ref,
         +2 address-space copy / lvalue->owned or deinit)
      4. `num_param_bindings` (fewer bound parameters wins: `foo(Int)` > `foo[T](T)`)
    """

    var validity: FitnessValidity
    var num_implicit_conversions: Int
    var passes_var_arg_argument: Bool
    var num_mismatched_conventions: Int
    var num_param_bindings: Int
    var failure_diag: Optional[Diagnostic]
    var unprovable_reasons: List[IndeterminateReason]
    var unprovable_descriptions: List[String]
    var operands_needing_origin: List[Int]

    def __init__(
        out self,
        validity: FitnessValidity = FitnessValidity.VALID,
        num_implicit_conversions: Int = 0,
        passes_var_arg_argument: Bool = False,
        num_mismatched_conventions: Int = 0,
        num_param_bindings: Int = 0,
        failure_diag: Optional[Diagnostic] = None,
        unprovable_reasons: List[IndeterminateReason] = List[
            IndeterminateReason
        ](),
        unprovable_descriptions: List[String] = List[String](),
        operands_needing_origin: List[Int] = List[Int](),
    ):
        self.validity = validity
        self.num_implicit_conversions = num_implicit_conversions
        self.passes_var_arg_argument = passes_var_arg_argument
        self.num_mismatched_conventions = num_mismatched_conventions
        self.num_param_bindings = num_param_bindings
        self.failure_diag = failure_diag.copy()
        self.unprovable_reasons = unprovable_reasons.copy()
        self.unprovable_descriptions = unprovable_descriptions.copy()
        self.operands_needing_origin = operands_needing_origin.copy()

    def __init__(out self, *, copy: Self):
        self.validity = copy.validity
        self.num_implicit_conversions = copy.num_implicit_conversions
        self.passes_var_arg_argument = copy.passes_var_arg_argument
        self.num_mismatched_conventions = copy.num_mismatched_conventions
        self.num_param_bindings = copy.num_param_bindings
        self.failure_diag = copy.failure_diag.copy()
        self.unprovable_reasons = copy.unprovable_reasons.copy()
        self.unprovable_descriptions = copy.unprovable_descriptions.copy()
        self.operands_needing_origin = copy.operands_needing_origin.copy()

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.validity == rhs.validity
            and self.num_implicit_conversions == rhs.num_implicit_conversions
            and self.passes_var_arg_argument == rhs.passes_var_arg_argument
            and self.num_mismatched_conventions
            == rhs.num_mismatched_conventions
            and self.num_param_bindings == rhs.num_param_bindings
        )

    @staticmethod
    def valid(
        num_implicit_conversions: Int = 0,
        passes_var_arg_argument: Bool = False,
        num_mismatched_conventions: Int = 0,
        num_param_bindings: Int = 0,
        operands_needing_origin: List[Int] = List[Int](),
    ) -> Self:
        """Build a definitely viable candidate fitness (`kValid`)."""
        return Self(
            validity=FitnessValidity.VALID,
            num_implicit_conversions=num_implicit_conversions,
            passes_var_arg_argument=passes_var_arg_argument,
            num_mismatched_conventions=num_mismatched_conventions,
            num_param_bindings=num_param_bindings,
            operands_needing_origin=operands_needing_origin,
        )

    @staticmethod
    def constraint_inconclusive(
        reason: IndeterminateReason,
        description: String = "",
        num_implicit_conversions: Int = 0,
        passes_var_arg_argument: Bool = False,
        num_mismatched_conventions: Int = 0,
        num_param_bindings: Int = 0,
        operands_needing_origin: List[Int] = List[Int](),
    ) -> Self:
        """Build an inconclusive candidate fitness (`kFunctionConstraintInconclusive`)."""
        var reasons = List[IndeterminateReason]()
        reasons.append(reason)
        var descs = List[String]()
        if description.byte_length() > 0:
            descs.append(description)
        return Self(
            validity=FitnessValidity.CONSTRAINT_INCONCLUSIVE,
            num_implicit_conversions=num_implicit_conversions,
            passes_var_arg_argument=passes_var_arg_argument,
            num_mismatched_conventions=num_mismatched_conventions,
            num_param_bindings=num_param_bindings,
            unprovable_reasons=reasons,
            unprovable_descriptions=descs,
            operands_needing_origin=operands_needing_origin,
        )

    @staticmethod
    def invalid(diag: Diagnostic) -> Self:
        """Build a definitively rejected candidate fitness (`kInvalid`)."""
        return Self(
            validity=FitnessValidity.INVALID,
            failure_diag=Optional[Diagnostic](diag.copy()),
        )

    @always_inline
    def is_valid(self) -> Bool:
        return self.validity == FitnessValidity.VALID

    @always_inline
    def is_inconclusive(self) -> Bool:
        return self.validity == FitnessValidity.CONSTRAINT_INCONCLUSIVE

    @always_inline
    def is_valid_or_inconclusive(self) -> Bool:
        return self.validity >= FitnessValidity.CONSTRAINT_INCONCLUSIVE

    @always_inline
    def is_invalid(self) -> Bool:
        return self.validity == FitnessValidity.INVALID

    def primary_indeterminate_reason(self) -> IndeterminateReason:
        if len(self.unprovable_reasons) > 0:
            return self.unprovable_reasons[0]
        return IndeterminateReason.SYMBOLIC_PARAM

    # upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::isBetter
    def is_better(self, other: Self) -> Bool:
        """Return True iff `self` ranks strictly better than `other`.

        Precondition mirrors upstream: both candidates should have validity
        `>= CONSTRAINT_INCONCLUSIVE`. If `self` is invalid, returns False.
        """
        if not self.is_valid_or_inconclusive():
            return False
        if not other.is_valid_or_inconclusive():
            return True

        # Tier 1: Fewer implicit conversions wins (0 exact < 1 nonmat/empty
        # vararg < 2 implicit ctor conversion / nonmat self).
        if self.num_implicit_conversions != other.num_implicit_conversions:
            return (
                self.num_implicit_conversions < other.num_implicit_conversions
            )

        # Tier 2: Non-variadic beats variadic (`False < True`).
        if self.passes_var_arg_argument != other.passes_var_arg_argument:
            return (
                not self.passes_var_arg_argument
            ) and other.passes_var_arg_argument

        # Tier 3: Fewer convention mismatches wins.
        if self.num_mismatched_conventions != other.num_mismatched_conventions:
            return (
                self.num_mismatched_conventions
                < other.num_mismatched_conventions
            )

        # Tier 4: Fewer bound parameters wins (`foo(Int)` beats `foo[T](T)`).
        return self.num_param_bindings < other.num_param_bindings

    # upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::isBetter
    def compare(self, other: Self) -> FitnessOrder:
        """Three-way fitness comparison returning `BETTER`, `EQUAL`, or `WORSE`."""
        if not self.is_valid_or_inconclusive():
            if other.is_valid_or_inconclusive():
                return FitnessOrder.WORSE
            return FitnessOrder.EQUAL
        if not other.is_valid_or_inconclusive():
            return FitnessOrder.BETTER
        if self.is_better(other):
            return FitnessOrder.BETTER
        if other.is_better(self):
            return FitnessOrder.WORSE
        return FitnessOrder.EQUAL


# ===-----------------------------------------------------------------------===#
# Upstream penalty & conversion classification helpers
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:458-461
comptime IMPLICIT_CONVERSION_WEIGHT_EXACT: Int = 0
comptime IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE: Int = 1
comptime IMPLICIT_CONVERSION_WEIGHT_EMPTY_VARARG: Int = 1
comptime IMPLICIT_CONVERSION_WEIGHT_NORMAL: Int = 2
comptime IMPLICIT_CONVERSION_WEIGHT_NONMAT_SELF: Int = 2


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:1765-1797
def convention_mismatch_penalty(
    expected_conv: ArgConvention,
    operand_is_rvalue: Bool,
    operand_is_mvalue: Bool,
    operand_is_type_match: Bool,
    is_register_passable: Bool = False,
    copies_addr_space: Bool = False,
) -> Int:
    """Compute exact upstream calling-convention mismatch penalty for ranking."""
    var penalty = 0

    # Register-passable value passed in memory (non-register convention).
    if is_register_passable and expected_conv != ArgConvention.READ:
        if (
            expected_conv == ArgConvention.MUT
            or expected_conv == ArgConvention.OUT
            or expected_conv == ArgConvention.REF
            or expected_conv == ArgConvention.IMM_REF
            or expected_conv == ArgConvention.MUT_REF
        ):
            penalty += 1

    # Copying out of the operand's address space is penalized like an implicit copy.
    if operand_is_mvalue and copies_addr_space:
        penalty += 2

    # Owned vs borrowed overload tiebreaking (`ParamInf.cpp:1782-1797`).
    if operand_is_type_match:
        var is_owned = (
            expected_conv == ArgConvention.VAR
            or expected_conv == ArgConvention.OWNED
            or expected_conv == ArgConvention.DEINIT
        )
        if not operand_is_rvalue:
            # Borrowing/lvalue passed to owned/deinit requires implicit copy (+2).
            if is_owned:
                penalty += 2
        else:
            # RValue decaying to borrowed/ref (+1).
            if not is_owned:
                penalty += 1

    return penalty


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:OverloadFitness::evaluateDirectCall
def is_implicit_conversion_ctor_allowed(
    is_implicit_convert_syntax: Bool,
    candidate_is_implicit_ctor: Bool,
) -> Bool:
    """Implicit conversions may only use constructors marked `@implicit`."""
    if not is_implicit_convert_syntax:
        return True
    return candidate_is_implicit_ctor


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:445-462
def unwrap_alias_type(types: CoreTypeStore, ty: TypeId) -> TypeId:
    """Unwrap `ALIAS_REF` layers to the underlying canonical type (for comparison only)."""
    var cur = ty
    var steps = 0
    while steps < 16:
        var rec = types.get(cur)
        if rec.kind != CoreTypeKind.ALIAS_REF:
            return cur
        var next_ty = TypeId(rec.primary_type)
        if not next_ty.is_valid() or next_ty == cur:
            return cur
        cur = next_ty
        steps += 1
    return cur


# ===-----------------------------------------------------------------------===#
# Shared alias-preserving type-name & builtin implicit-conversion helpers
# ===-----------------------------------------------------------------------===#


def _starts_with_bytes(s: StringSpan[_], pfx: StaticString) -> Bool:
    var sb = s.as_bytes()
    var pb = pfx.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def trim_type_ws(s: String) -> String:
    """Trim leading and trailing ASCII whitespace from a type display string."""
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
    return String(s[byte=lo:hi])


def strip_outer_parens(name: String) -> String:
    """Strip balanced outer `(...)` wrapping a single type expression.

    Leaves empty `()`, tuple expressions `(A, B)`, and non-wrapping groups
    like `(A)(B)` untouched.
    """
    var cur = trim_type_ws(name)
    while True:
        var bs = cur.as_bytes()
        var n = len(bs)
        if n <= 2 or bs[0] != UInt8(ord("(")) or bs[n - 1] != UInt8(ord(")")):
            break
        var pdepth = 0
        var bdepth = 0
        var has_top_comma = False
        var wraps_whole = True
        for i in range(n - 1):
            var b = bs[i]
            if b == UInt8(ord("(")):
                pdepth += 1
            elif b == UInt8(ord(")")):
                pdepth -= 1
                if pdepth == 0:
                    wraps_whole = False
                    break
            elif b == UInt8(ord("[")):
                bdepth += 1
            elif b == UInt8(ord("]")):
                if bdepth > 0:
                    bdepth -= 1
            elif b == UInt8(ord(",")) and pdepth == 1 and bdepth == 0:
                has_top_comma = True
                break
        if not wraps_whole or has_top_comma or pdepth != 1:
            break
        var inner = trim_type_ws(String(cur[byte=1 : n - 1]))
        if inner.byte_length() == 0:
            break
        cur = inner^
    return cur^


def strip_type_params(name: String) -> String:
    """Strip `[...]` parameter list from a type name while preserving alias names."""
    var cleaned = strip_outer_parens(name)
    var bs = cleaned.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("[")):
            return trim_type_ws(String(cleaned[byte=0:i]))
    return cleaned^


def extract_type_arg(name: String, index: Int) -> String:
    """Extract the `index`-th top-level bracketed parameter argument from `name`."""
    var cleaned = strip_outer_parens(name)
    var bs = cleaned.as_bytes()
    var n = len(bs)
    var depth = 0
    var pdepth = 0
    var seg_start = -1
    var cur_idx = 0
    for i in range(n):
        var b = bs[i]
        if b == UInt8(ord("[")):
            if depth == 0:
                seg_start = i + 1
            depth += 1
        elif b == UInt8(ord("]")):
            depth -= 1
            if depth == 0 and seg_start >= 0:
                if cur_idx == index:
                    return trim_type_ws(String(cleaned[byte=seg_start:i]))
                return String("")
        elif b == UInt8(ord("(")):
            pdepth += 1
        elif b == UInt8(ord(")")):
            if pdepth > 0:
                pdepth -= 1
        elif (
            b == UInt8(ord(","))
            and depth == 1
            and pdepth == 0
            and seg_start >= 0
        ):
            if cur_idx == index:
                return trim_type_ws(String(cleaned[byte=seg_start:i]))
            cur_idx += 1
            seg_start = i + 1
    return String("")


def extract_first_type_arg(name: String) -> String:
    """Extract the first top-level bracketed parameter argument from `name`."""
    return extract_type_arg(name, 0)


def is_int_type_name(base: String) -> Bool:
    """Return True for Mojo 1.3.0 integer scalar alias names (incl. `Byte`, `UInt64`)."""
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
        or base == "Byte"
        or base == "Index"
        or base == "SIMDLength"
    )


def is_float_type_name(base: String) -> Bool:
    """Return True for Mojo 1.3.0 floating-point scalar alias names."""
    return (
        base == "Float16"
        or base == "Float32"
        or base == "Float64"
        or base == "BFloat16"
        or base == "Float"
        or base == "Float4_e2m1fn"
        or base == "Float8_e5m2"
        or base == "Float8_e5m2fnuz"
        or base == "Float8_e4m3fn"
        or base == "Float8_e4m3fnuz"
        or base == "Float8_e8m0fnu"
    )


def is_bool_type_name(base: String) -> Bool:
    """Return True for `Bool` or MLIR `i1`."""
    return base == "Bool" or base == "i1"


def is_string_target_name(base: String) -> Bool:
    """Return True for string literal/view/owning types in Mojo 1.3.0."""
    return (
        base == "StringLiteral"
        or base == "StaticString"
        or base == "String"
        or base == "StringSlice"
        or base == "StringSpan"
    )


def is_optional_type_name(base: String) -> Bool:
    """Return True for `Optional` or `OptionalReg`."""
    return base == "Optional" or base == "OptionalReg"


def is_span_type_name(base: String) -> Bool:
    """Return True for `Span`, `ImmSpan`, or `MutSpan`."""
    return base == "Span" or base == "ImmSpan" or base == "MutSpan"


def is_pointer_type_name(base: String) -> Bool:
    """Return True for `Pointer`, `ImmPointer`, or `MutPointer`."""
    return base == "Pointer" or base == "ImmPointer" or base == "MutPointer"


def _is_fit_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _is_cond_type_expr(s: String) -> Bool:
    """Return True for a top-level conditional type `A if <cond> else B`."""
    if "if" not in s or "else" not in s:
        return False
    var bs = s.as_bytes()
    var n = len(bs)
    var pd = 0
    var bd = 0
    var cd = 0
    var if_pos = -1
    var if_depth = 0
    var else_pos = -1
    var i = 0
    while i < n:
        var c = bs[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("'")):
            var q = c
            i += 1
            while i < n:
                if bs[i] == UInt8(ord("\\")) and i + 1 < n:
                    i += 2
                    continue
                if bs[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == UInt8(ord("(")):
            pd += 1
        elif c == UInt8(ord(")")) and pd > 0:
            pd -= 1
        elif c == UInt8(ord("[")):
            bd += 1
        elif c == UInt8(ord("]")) and bd > 0:
            bd -= 1
        elif c == UInt8(ord("{")):
            cd += 1
        elif c == UInt8(ord("}")) and cd > 0:
            cd -= 1
        elif pd == 0 and bd == 0 and cd == 0 and _is_fit_ident_byte(c):
            var ks = i
            while i < n and _is_fit_ident_byte(bs[i]):
                i += 1
            var prev_dot = ks > 0 and bs[ks - 1] == UInt8(ord("."))
            if not prev_dot:
                var kw = StringSpan(unsafe_from_utf8=bs[ks:i])
                if kw == "if":
                    if if_pos < 0:
                        if_pos = ks
                    else:
                        if_depth += 1
                elif kw == "else" and if_pos >= 0:
                    if if_depth == 0:
                        else_pos = ks
                        break
                    else:
                        if_depth -= 1
            continue
        i += 1
    if if_pos <= 0 or else_pos <= if_pos + 2:
        return False
    var then_s = trim_type_ws(String(s[byte=0:if_pos]))
    var cond_s = trim_type_ws(String(s[byte = if_pos + 2 : else_pos]))
    var else_s = trim_type_ws(String(s[byte = else_pos + 4 :]))
    return (
        then_s.byte_length() > 0
        and cond_s.byte_length() > 0
        and else_s.byte_length() > 0
    )


def is_symbolic_type_expr(name: String) -> Bool:
    """Return True for dependent type expressions (`type_of(...)`, `downcast[...]`, `A if c else B`)."""
    var cleaned = strip_outer_parens(name)
    if cleaned == "type_of" or _starts_with_bytes(cleaned, "type_of("):
        return True
    if _starts_with_bytes(cleaned, "downcast["):
        return True
    if _is_cond_type_expr(cleaned):
        return True
    return False


def is_int_dtype_token(dt: String) -> Bool:
    return (
        dt == "int"
        or dt == "uint"
        or dt == "int8"
        or dt == "int16"
        or dt == "int32"
        or dt == "int64"
        or dt == "int128"
        or dt == "int256"
        or dt == "uint8"
        or dt == "uint16"
        or dt == "uint32"
        or dt == "uint64"
        or dt == "uint128"
        or dt == "uint256"
    )


def is_float_dtype_token(dt: String) -> Bool:
    return (
        dt == "float16"
        or dt == "float32"
        or dt == "float64"
        or dt == "bfloat16"
        or dt == "float4_e2m1fn"
        or dt == "float8_e5m2"
        or dt == "float8_e5m2fnuz"
        or dt == "float8_e4m3fn"
        or dt == "float8_e4m3fnuz"
        or dt == "float8_e8m0fnu"
    )


def is_concrete_dtype_token(dt: String) -> Bool:
    return (
        dt == "bool"
        or is_int_dtype_token(dt)
        or is_float_dtype_token(dt)
    )


def _normalize_dtype_token(raw_in: String) -> String:
    """Normalize `DType.uint64` / `.uint64` -> `'uint64'`; empty if symbolic."""
    var raw = trim_type_ws(raw_in)
    var tok: String
    if _starts_with_bytes(raw, "DType."):
        tok = String(raw[byte=6:])
    elif _starts_with_bytes(raw, "."):
        tok = String(raw[byte=1:])
    else:
        return String("")
    if is_concrete_dtype_token(tok):
        return tok^
    return String("")


def simd_dtype_arg(name: String) -> String:
    """Return canonical concrete dtype token for scalar alias, `Scalar[...]`, or `SIMD[...]`."""
    var trimmed = trim_type_ws(name)
    var base = strip_type_params(trimmed)
    if base == "Int":
        return String("int")
    if base == "UInt":
        return String("uint")
    if base == "Int8":
        return String("int8")
    if base == "Int16":
        return String("int16")
    if base == "Int32":
        return String("int32")
    if base == "Int64":
        return String("int64")
    if base == "Int128":
        return String("int128")
    if base == "Int256":
        return String("int256")
    if base == "UInt8" or base == "Byte":
        return String("uint8")
    if base == "UInt16":
        return String("uint16")
    if base == "UInt32":
        return String("uint32")
    if base == "UInt64":
        return String("uint64")
    if base == "UInt128":
        return String("uint128")
    if base == "UInt256":
        return String("uint256")
    if base == "Float16":
        return String("float16")
    if base == "Float32":
        return String("float32")
    if base == "Float64":
        return String("float64")
    if base == "BFloat16":
        return String("bfloat16")
    if base == "Float4_e2m1fn":
        return String("float4_e2m1fn")
    if base == "Float8_e5m2":
        return String("float8_e5m2")
    if base == "Float8_e5m2fnuz":
        return String("float8_e5m2fnuz")
    if base == "Float8_e4m3fn":
        return String("float8_e4m3fn")
    if base == "Float8_e4m3fnuz":
        return String("float8_e4m3fnuz")
    if base == "Float8_e8m0fnu":
        return String("float8_e8m0fnu")
    if base == "Bool" or base == "i1":
        return String("bool")
    if base == "Scalar" or base == "SIMD":
        return _normalize_dtype_token(extract_type_arg(trimmed, 0))
    return String("")


def simd_width_arg(name: String) -> String:
    """Return SIMD lane width token (`'1'` for scalar aliases/`Scalar[...]`), or `''` if unknown/symbolic."""
    var trimmed = trim_type_ws(name)
    var base = strip_type_params(trimmed)
    if (
        base == "Scalar"
        or is_bool_type_name(base)
        or (
            is_int_type_name(base)
            and base != "Index"
            and base != "SIMDLength"
        )
        or (is_float_type_name(base) and base != "Float")
    ):
        return String("1")
    if base == "SIMD":
        var w = extract_type_arg(trimmed, 1)
        if w.byte_length() == 0:
            return String("")
        if _starts_with_bytes(w, "length="):
            w = trim_type_ws(String(w[byte=7:]))
        var wb = w.as_bytes()
        for i in range(len(wb)):
            if wb[i] < UInt8(ord("0")) or wb[i] > UInt8(ord("9")):
                return String("")
        return w^
    return String("")


def is_known_builtin_scalar_name(base: String) -> Bool:
    """Return True for concrete builtin scalar/string/none types."""
    return (
        is_int_type_name(base)
        or is_float_type_name(base)
        or is_bool_type_name(base)
        or base == "None"
        or base == "NoneType"
        or base == "IntLiteral"
        or base == "FloatLiteral"
        or is_string_target_name(base)
        or base == "Bytes"
        or base == "SIMD"
        or base == "Scalar"
        or base == "DType"
    )


# Classification codes returned by `classify_builtin_conversion_names`.
comptime NAME_CONV_INDETERMINATE: UInt8 = 0
comptime NAME_CONV_REJECT: UInt8 = 1
comptime NAME_CONV_EXACT: UInt8 = 2
comptime NAME_CONV_ZERO_COST_ALIAS: UInt8 = 3
comptime NAME_CONV_NEVER: UInt8 = 4
comptime NAME_CONV_INT_LIT_TO_INT: UInt8 = 5
comptime NAME_CONV_INT_LIT_TO_FLOAT: UInt8 = 6
comptime NAME_CONV_FLOAT_LIT_TO_FLOAT: UInt8 = 7
comptime NAME_CONV_STRING_LIT_TO_STR: UInt8 = 8
comptime NAME_CONV_NONE_TO_OPTIONAL: UInt8 = 9
comptime NAME_CONV_VALUE_TO_OPTIONAL: UInt8 = 10
comptime NAME_CONV_TRAIT_UPCAST: UInt8 = 11
comptime NAME_CONV_FN_TO_CLOSURE: UInt8 = 12
comptime NAME_CONV_IMPLICIT_CTOR: UInt8 = 13


def name_conv_weight(code: UInt8) -> Int:
    """Map `NAME_CONV_*` code to `OverloadFitness` implicit-conversion weight, or -1 if non-convertible."""
    if (
        code == NAME_CONV_EXACT
        or code == NAME_CONV_ZERO_COST_ALIAS
        or code == NAME_CONV_NEVER
    ):
        return IMPLICIT_CONVERSION_WEIGHT_EXACT
    if (
        code == NAME_CONV_INT_LIT_TO_INT
        or code == NAME_CONV_INT_LIT_TO_FLOAT
        or code == NAME_CONV_FLOAT_LIT_TO_FLOAT
        or code == NAME_CONV_STRING_LIT_TO_STR
    ):
        return IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE
    if (
        code == NAME_CONV_NONE_TO_OPTIONAL
        or code == NAME_CONV_VALUE_TO_OPTIONAL
        or code == NAME_CONV_TRAIT_UPCAST
        or code == NAME_CONV_FN_TO_CLOSURE
        or code == NAME_CONV_IMPLICIT_CTOR
    ):
        return IMPLICIT_CONVERSION_WEIGHT_NORMAL
    return -1


# upstream: Mojo/lib/MojoParser/ExprConversions.cpp:2199 (classifyImplicitConversionImpl)
def classify_builtin_conversion_names(
    src_name_in: String,
    dst_name_in: String,
    depth: Int = 0,
) -> UInt8:
    """Classify builtin/stdlib implicit conversions purely from alias-preserving type names.

    Matches Mojo 1.3.0 stdlib `@implicit` constructors (`SIMD`, `Optional`,
    `OptionalReg`, `Span`, `String`, `StringSpan`/`StringSlice`/`StaticString`)
    without collapsing alias display names or falsely accepting invalid scalar
    casts (e.g. `StringLiteral["hi"] -> Int`, `Bool -> Int`, `FloatLiteral -> Int`).
    """
    if depth > 4:
        return NAME_CONV_INDETERMINATE

    var src_name = strip_outer_parens(src_name_in)
    var dst_name = strip_outer_parens(dst_name_in)
    if src_name.byte_length() == 0 or dst_name.byte_length() == 0:
        return NAME_CONV_INDETERMINATE
    if src_name == "<unknown>" or dst_name == "<unknown>":
        return NAME_CONV_INDETERMINATE

    if src_name == dst_name:
        return NAME_CONV_EXACT
    if src_name == "Never":
        return NAME_CONV_NEVER

    var src_base = strip_type_params(src_name)
    var dst_base = strip_type_params(dst_name)

    if dst_base == "AnyType":
        return NAME_CONV_TRAIT_UPCAST
    if dst_base == "Some":
        var some_inner = extract_first_type_arg(dst_name)
        if some_inner == "AnyType":
            return NAME_CONV_TRAIT_UPCAST
        return NAME_CONV_INDETERMINATE

    # Dependent type expressions (`type_of(x)`, `downcast[...]`) cannot be
    # proven or disproved from names alone.
    if is_symbolic_type_expr(src_name) or is_symbolic_type_expr(dst_name):
        return NAME_CONV_INDETERMINATE

    # `Bool` <-> `i1` (zero-cost representation equivalence).
    if is_bool_type_name(src_base) and is_bool_type_name(dst_base):
        return NAME_CONV_ZERO_COST_ALIAS

    # `None` / `NoneType` -> `Optional[T]` / `OptionalReg[T]`.
    if src_base == "None" or src_base == "NoneType":
        if dst_base == "None" or dst_base == "NoneType":
            return NAME_CONV_EXACT
        if is_optional_type_name(dst_base):
            return NAME_CONV_NONE_TO_OPTIONAL
        if is_known_builtin_scalar_name(dst_base):
            return NAME_CONV_REJECT
        return NAME_CONV_INDETERMINATE

    # `Optional[T]` <-> `OptionalReg[T]` (stdlib/std/collections/optional.mojo:302,1388).
    if is_optional_type_name(src_base) and is_optional_type_name(dst_base):
        var src_inner = extract_first_type_arg(src_name)
        var dst_inner = extract_first_type_arg(dst_name)
        if src_inner.byte_length() == 0 or dst_inner.byte_length() == 0:
            return NAME_CONV_INDETERMINATE
        var inner_code = classify_builtin_conversion_names(
            src_inner, dst_inner, depth + 1
        )
        if inner_code == NAME_CONV_EXACT or inner_code == NAME_CONV_ZERO_COST_ALIAS:
            if src_base == dst_base:
                return NAME_CONV_EXACT
            return NAME_CONV_IMPLICIT_CTOR
        if inner_code == NAME_CONV_INDETERMINATE:
            return NAME_CONV_INDETERMINATE
        return NAME_CONV_REJECT

    # Value `T` -> `Optional[T]` / `OptionalReg[T]` (optional.mojo:207,1353).
    if is_optional_type_name(dst_base):
        var inner = extract_first_type_arg(dst_name)
        if inner.byte_length() == 0:
            return NAME_CONV_INDETERMINATE
        var inner_code = classify_builtin_conversion_names(
            src_name, inner, depth + 1
        )
        if name_conv_weight(inner_code) >= 0:
            return NAME_CONV_VALUE_TO_OPTIONAL
        if inner_code == NAME_CONV_INDETERMINATE:
            return NAME_CONV_INDETERMINATE
        return NAME_CONV_REJECT

    # Value `T` -> `Variant[T1, T2, ...]` (stdlib/std/utils/variant.mojo:603).
    if dst_base == "Variant":
        var saw_indet = False
        var v_count = 0
        var v_idx = 0
        while v_idx < 32:
            var member = extract_type_arg(dst_name, v_idx)
            if member.byte_length() == 0:
                break
            v_count += 1
            if "*" in member:
                return NAME_CONV_INDETERMINATE
            var mc = classify_builtin_conversion_names(
                src_name, member, depth + 1
            )
            if name_conv_weight(mc) >= 0:
                return NAME_CONV_IMPLICIT_CTOR
            if mc == NAME_CONV_INDETERMINATE:
                saw_indet = True
            v_idx += 1
        if v_count == 0 or saw_indet:
            return NAME_CONV_INDETERMINATE
        return NAME_CONV_REJECT

    # `Pointer` / `MutPointer` / `ImmPointer` aliases (`std/memory/pointer.mojo:137,153`).
    if is_pointer_type_name(src_base) and is_pointer_type_name(dst_base):
        if src_base == "ImmPointer" and dst_base == "MutPointer":
            return NAME_CONV_REJECT
        var src_elem = extract_first_type_arg(src_name)
        var dst_elem = extract_first_type_arg(dst_name)
        if src_elem.byte_length() == 0 or dst_elem.byte_length() == 0:
            return NAME_CONV_INDETERMINATE
        var elem_code = classify_builtin_conversion_names(
            src_elem, dst_elem, depth + 1
        )
        if elem_code == NAME_CONV_REJECT:
            return NAME_CONV_REJECT
        if (
            elem_code == NAME_CONV_EXACT
            or elem_code == NAME_CONV_ZERO_COST_ALIAS
        ) and dst_base == "Pointer":
            return NAME_CONV_ZERO_COST_ALIAS
        return NAME_CONV_INDETERMINATE

    # `StaticTuple[Self._int_type, Self.size]` -> `IndexList` (`std/utils/index.mojo:190`).
    if src_base == "StaticTuple" and dst_base == "IndexList":
        var src_elem = extract_first_type_arg(src_name)
        if src_elem.byte_length() > 0:
            var src_elem_base = strip_type_params(src_elem)
            if (
                is_float_type_name(src_elem_base)
                or is_bool_type_name(src_elem_base)
                or is_string_target_name(src_elem_base)
                or src_elem_base == "None"
                or src_elem_base == "NoneType"
            ):
                return NAME_CONV_REJECT
        return NAME_CONV_IMPLICIT_CTOR

    # `List[T]` / `Array[T, N]` -> `Span[T, _]` / `ImmSpan[T, _]` / `MutSpan[T, _]`
    # (`stdlib/std/collections/span.mojo:327,351`).
    if (
        src_base == "List"
        or src_base == "Array"
        or src_base == "Span"
        or src_base == "MutSpan"
        or src_base == "ImmSpan"
    ) and is_span_type_name(dst_base):
        if src_base == "ImmSpan" and dst_base == "MutSpan":
            return NAME_CONV_REJECT
        if (
            src_base == "List"
            or src_base == "Array"
            or (src_base == "Span" and dst_base == "ImmSpan")
            or (src_base == "MutSpan" and (dst_base == "Span" or dst_base == "ImmSpan"))
            or src_base == dst_base
        ):
            var src_elem = extract_first_type_arg(src_name)
            var dst_elem = extract_first_type_arg(dst_name)
            if src_elem.byte_length() == 0 or dst_elem.byte_length() == 0:
                return NAME_CONV_INDETERMINATE
            var elem_code = classify_builtin_conversion_names(
                src_elem, dst_elem, depth + 1
            )
            if (
                elem_code == NAME_CONV_EXACT
                or elem_code == NAME_CONV_ZERO_COST_ALIAS
            ):
                if src_base == dst_base:
                    return NAME_CONV_INDETERMINATE
                return NAME_CONV_IMPLICIT_CTOR
            if elem_code == NAME_CONV_INDETERMINATE:
                return NAME_CONV_INDETERMINATE
            return NAME_CONV_REJECT

    # `StringLiteral[...]` -> `String`, `StaticString`, `StringSlice`, `StringSpan`.
    if src_base == "StringLiteral":
        if is_string_target_name(dst_base):
            return NAME_CONV_STRING_LIT_TO_STR
        if is_known_builtin_scalar_name(dst_base):
            return NAME_CONV_REJECT
        return NAME_CONV_INDETERMINATE

    # `IntLiteral` -> integer/byte/float scalar aliases and `SIMD`/`Scalar`
    # (`stdlib/std/simd.mojo:962`, `stdlib/std/builtin/float_literal.mojo:48`).
    if src_base == "IntLiteral":
        if is_int_type_name(dst_base) or dst_base == "IntLiteral":
            return NAME_CONV_INT_LIT_TO_INT
        if is_float_type_name(dst_base) or dst_base == "FloatLiteral":
            return NAME_CONV_INT_LIT_TO_FLOAT
        if dst_base == "SIMD" or dst_base == "Scalar":
            var dst_dt = simd_dtype_arg(dst_name)
            if dst_dt == "bool":
                return NAME_CONV_REJECT
            if is_float_dtype_token(dst_dt):
                return NAME_CONV_INT_LIT_TO_FLOAT
            return NAME_CONV_INT_LIT_TO_INT
        if is_known_builtin_scalar_name(dst_base):
            return NAME_CONV_REJECT
        return NAME_CONV_INDETERMINATE

    # `FloatLiteral` -> float scalar aliases and floating `SIMD`/`Scalar`
    # (`stdlib/std/simd.mojo:1121`).
    if src_base == "FloatLiteral":
        if is_float_type_name(dst_base) or dst_base == "FloatLiteral":
            return NAME_CONV_FLOAT_LIT_TO_FLOAT
        if dst_base == "SIMD" or dst_base == "Scalar":
            var dst_dt = simd_dtype_arg(dst_name)
            if is_int_dtype_token(dst_dt) or dst_dt == "bool":
                return NAME_CONV_REJECT
            return NAME_CONV_FLOAT_LIT_TO_FLOAT
        if is_known_builtin_scalar_name(dst_base):
            return NAME_CONV_REJECT
        return NAME_CONV_INDETERMINATE

    # `String` / `StaticString` / `StringSlice` / `StringSpan` family
    # (`stdlib/std/collections/string/string.mojo:444,465`,
    #  `stdlib/std/collections/string/string_span.mojo:203,225,297,313`).
    if is_string_target_name(src_base) and is_string_target_name(dst_base):
        if src_base == dst_base:
            if src_base == "StringSpan" or src_base == "StringSlice":
                var s_orig = extract_first_type_arg(src_name)
                var d_orig = extract_first_type_arg(dst_name)
                if s_orig.byte_length() > 0 and d_orig.byte_length() > 0 and s_orig != d_orig:
                    return NAME_CONV_INDETERMINATE
            return NAME_CONV_EXACT
        if (src_base == "StringSlice" and dst_base == "StringSpan") or (
            src_base == "StringSpan" and dst_base == "StringSlice"
        ):
            var s_orig = extract_first_type_arg(src_name)
            var d_orig = extract_first_type_arg(dst_name)
            if s_orig.byte_length() > 0 and d_orig.byte_length() > 0 and s_orig != d_orig:
                return NAME_CONV_INDETERMINATE
            return NAME_CONV_ZERO_COST_ALIAS
        if src_base == "StaticString":
            if dst_base == "String" or dst_base == "StringSlice" or dst_base == "StringSpan":
                return NAME_CONV_IMPLICIT_CTOR
        if src_base == "String":
            if dst_base == "StringSlice" or dst_base == "StringSpan":
                return NAME_CONV_IMPLICIT_CTOR
            if dst_base == "StaticString":
                return NAME_CONV_REJECT
        if (src_base == "StringSpan" or src_base == "StringSlice") and (
            dst_base == "StaticString" or dst_base == "String"
        ):
            if extract_first_type_arg(src_name) == "ImmStaticOrigin":
                return NAME_CONV_IMPLICIT_CTOR
            return NAME_CONV_REJECT
        return NAME_CONV_REJECT

    # Scalar alias / `Scalar[d]` / `SIMD[d, w]` equivalence & splat (`simd.mojo:981,1037`).
    var src_dt = simd_dtype_arg(src_name)
    var dst_dt = simd_dtype_arg(dst_name)
    var src_is_simd_family = (
        src_dt.byte_length() > 0 or src_base == "SIMD" or src_base == "Scalar"
    )
    var dst_is_simd_family = (
        dst_dt.byte_length() > 0 or dst_base == "SIMD" or dst_base == "Scalar"
    )
    if src_is_simd_family and dst_is_simd_family:
        var src_w = simd_width_arg(src_name)
        var dst_w = simd_width_arg(dst_name)
        if src_dt.byte_length() > 0 and dst_dt.byte_length() > 0:
            if src_dt != dst_dt:
                return NAME_CONV_REJECT
            if src_w.byte_length() > 0 and dst_w.byte_length() > 0:
                if src_w == dst_w:
                    return NAME_CONV_ZERO_COST_ALIAS
                if src_w == "1" and dst_base == "SIMD":
                    return NAME_CONV_IMPLICIT_CTOR
                return NAME_CONV_REJECT
            return NAME_CONV_INDETERMINATE
        return NAME_CONV_INDETERMINATE

    # `@implicit def SIMDLength.__init__(out self, value: Int, /)`
    # (`stdlib/std/builtin/simd_length.mojo:70`).
    if src_base == "Int" and dst_base == "SIMDLength":
        return NAME_CONV_IMPLICIT_CTOR

    # `@implicit def SIMD.__init__(out self, value: SIMDLength, /)`
    # (`stdlib/std/simd.mojo`). Exclude `Bool`/`i1` (distinct struct, not `SIMD`).
    if (
        src_base == "SIMDLength"
        and dst_is_simd_family
        and not is_bool_type_name(dst_base)
    ):
        return NAME_CONV_IMPLICIT_CTOR

    # `OpaquePointer` / `MutOpaquePointer` / `ImmOpaquePointer` <-> `Pointer[NoneType, ...]`.
    var src_is_opaque = (
        src_base == "OpaquePointer"
        or src_base == "MutOpaquePointer"
        or src_base == "ImmOpaquePointer"
    )
    var dst_is_opaque = (
        dst_base == "OpaquePointer"
        or dst_base == "MutOpaquePointer"
        or dst_base == "ImmOpaquePointer"
    )
    if (
        src_is_opaque
        and is_pointer_type_name(dst_base)
        and extract_first_type_arg(dst_name) == "NoneType"
    ) or (
        dst_is_opaque
        and is_pointer_type_name(src_base)
        and extract_first_type_arg(src_name) == "NoneType"
    ):
        if (src_base == "ImmOpaquePointer" and dst_base == "MutPointer") or (
            src_base == "ImmPointer" and dst_base == "MutOpaquePointer"
        ):
            return NAME_CONV_REJECT
        return NAME_CONV_ZERO_COST_ALIAS

    # Distinct concrete builtin scalars do NOT implicitly convert to each other
    # (`String -> Int`, `Bool -> Int`, `Int -> Bool`, `Float64 -> Int`, etc.).
    if is_known_builtin_scalar_name(src_base) and is_known_builtin_scalar_name(
        dst_base
    ):
        if src_base == dst_base:
            if src_base == "SIMD" or src_base == "Scalar":
                return NAME_CONV_INDETERMINATE
            return NAME_CONV_EXACT
        return NAME_CONV_REJECT

    # Same nominal base name (e.g. `Tuple[IntLiteral, IntLiteral] -> Tuple[Int, Int]`,
    # `List[Int]` vs `List[T]`).
    if src_base == dst_base:
        if src_base == "Tuple":
            var s_elems = List[String]()
            var d_elems = List[String]()
            var idx = 0
            while idx < 32:
                var se = extract_type_arg(src_name, idx)
                if se.byte_length() == 0:
                    break
                s_elems.append(se^)
                idx += 1
            idx = 0
            while idx < 32:
                var de = extract_type_arg(dst_name, idx)
                if de.byte_length() == 0:
                    break
                d_elems.append(de^)
                idx += 1
            if len(s_elems) == 0 or len(d_elems) == 0:
                return NAME_CONV_INDETERMINATE
            for i in range(len(s_elems)):
                if "*" in s_elems[i] or s_elems[i] == "<error>":
                    return NAME_CONV_INDETERMINATE
            for i in range(len(d_elems)):
                if "*" in d_elems[i] or d_elems[i] == "<error>":
                    return NAME_CONV_INDETERMINATE
            if len(s_elems) != len(d_elems):
                return NAME_CONV_REJECT
            var saw_indet = False
            var worst = NAME_CONV_EXACT
            for i in range(len(s_elems)):
                var ec = classify_builtin_conversion_names(
                    s_elems[i], d_elems[i], depth + 1
                )
                if ec == NAME_CONV_REJECT:
                    return NAME_CONV_REJECT
                if ec == NAME_CONV_INDETERMINATE:
                    saw_indet = True
                elif name_conv_weight(ec) > name_conv_weight(worst):
                    worst = ec
            if saw_indet:
                return NAME_CONV_INDETERMINATE
            return worst
        return NAME_CONV_INDETERMINATE

    # Function -> function/closure compatibility.
    if _starts_with_bytes(src_name, "def(") or _starts_with_bytes(src_name, "fn("):
        if _starts_with_bytes(dst_name, "def(") or _starts_with_bytes(dst_name, "fn("):
            return NAME_CONV_FN_TO_CLOSURE

    return NAME_CONV_INDETERMINATE


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:445-462
def is_nonmaterializable_conversion(
    types: CoreTypeStore,
    src_ty: TypeId,
    dst_ty: TypeId,
    strings: StringInterner,
) -> Bool:
    """Return True if `src_ty` is a literal type with a nonmaterializable target matching `dst_ty`."""
    var src_c = unwrap_alias_type(types, src_ty)
    var dst_c = unwrap_alias_type(types, dst_ty)
    var sk = types.get(src_c).kind
    var dk = types.get(dst_c).kind
    var dst_name = types.format_type(dst_ty, strings)
    var dst_base = strip_type_params(dst_name)
    if sk == CoreTypeKind.INT_LITERAL:
        if dk == CoreTypeKind.INT or dk == CoreTypeKind.FLOAT:
            return True
        if dk == CoreTypeKind.SIMD or dst_base == "SIMD" or dst_base == "Scalar":
            return simd_dtype_arg(dst_name) != "bool"
        return is_int_type_name(dst_base) or is_float_type_name(dst_base)
    if sk == CoreTypeKind.FLOAT_LITERAL:
        if dk == CoreTypeKind.FLOAT:
            return True
        if dk == CoreTypeKind.SIMD or dst_base == "SIMD" or dst_base == "Scalar":
            var dst_dt = simd_dtype_arg(dst_name)
            return not is_int_dtype_token(dst_dt) and dst_dt != "bool"
        return is_float_type_name(dst_base)
    if sk == CoreTypeKind.STRING_LITERAL:
        return (
            dst_base == "String"
            or dst_base == "StaticString"
            or dst_base == "StringSlice"
            or dst_base == "StringSpan"
        )
    return False



# ===-----------------------------------------------------------------------===#
# Diagnostic formatting helpers
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:diagnoseFailedRefTypeConversion
def diagnose_failed_ref_conversion(
    operand_is_rvalue: Bool,
    operand_is_mvalue: Bool,
    operand_elem_name: String,
    expected_elem_name: String,
    operand_is_mutable: Bool,
    expected_is_mutable: Bool,
    operand_addr_space_differs: Bool,
    span: TextSpan,
) -> DiagNote:
    """Produce a tailored note explaining why a value failed to bind to `ref T`."""
    if operand_is_rvalue:
        return DiagNote(String("cannot bind an RValue to a reference"), span)
    if not operand_is_mvalue:
        return DiagNote(
            String("operand does not have a memory representation"), span
        )
    if (
        operand_elem_name.byte_length() > 0
        and expected_elem_name.byte_length() > 0
        and operand_elem_name != expected_elem_name
    ):
        return DiagNote(
            String(
                t"operand element type {operand_elem_name} doesn't match"
                t" expected element type {expected_elem_name}"
            ),
            span,
        )
    if operand_addr_space_differs:
        return DiagNote(
            String(
                "operand address space doesn't match expected address space"
            ),
            span,
        )
    if expected_is_mutable and not operand_is_mutable:
        return DiagNote(
            String(
                t"operand mutability {operand_is_mutable} doesn't match"
                t" expected mutability {expected_is_mutable}"
            ),
            span,
        )
    return DiagNote(String("operand origin doesn't match expected origin"), span)


# upstream: Mojo/lib/MojoParser/OverloadFitness.cpp:emitWrongTypeDiag
def format_wrong_type_diag(
    arg_name: String,
    src_type_name: String,
    dst_type_name: String,
    is_implicit_convert: Bool,
    is_converting_type_value: Bool,
    span: TextSpan,
    extra_notes: List[DiagNote] = List[DiagNote](),
) -> Diagnostic:
    """Format an argument type mismatch matching upstream `emitWrongTypeDiag`."""
    var msg: String
    if is_implicit_convert:
        msg = String(
            t"cannot implicitly convert '{src_type_name}' value to"
            t" '{dst_type_name}'"
        )
    elif arg_name.byte_length() > 0:
        if is_converting_type_value:
            msg = String(
                t"value passed to {arg_name} cannot be converted from type"
                t" value {dst_type_name} to an instance of {dst_type_name};"
                t" did you mean to instantiate {dst_type_name}?"
            )
        else:
            msg = String(
                t"value passed to {arg_name} cannot be converted from"
                t" {src_type_name} to {dst_type_name}"
            )
    else:
        if is_converting_type_value:
            msg = String(
                t"value cannot be converted from type value {dst_type_name}"
                t" to an instance of {dst_type_name}; did you mean to"
                t" instantiate {dst_type_name}?"
            )
        else:
            msg = String(
                t"value cannot be converted from {src_type_name} to"
                t" {dst_type_name}"
            )
    return Diagnostic(
        DiagId.INVALID,
        Severity.ERROR,
        String("E_TYPE_MISMATCH"),
        msg,
        span,
        extra_notes,
    )
