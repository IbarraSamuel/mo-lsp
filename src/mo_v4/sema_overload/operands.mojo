"""Call operand matching and convention checking for `mo_v4.sema_overload`.

1:1 port of upstream `Mojo/lib/MojoParser/CallOperands.cpp` and
`include/Mojo/MojoParser/CallOperands.h`.

# upstream: Mojo/lib/MojoParser/CallOperands.cpp
"""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import (
    DiagId,
    DiagNote,
    Diagnostic,
    NodeId,
    Severity,
    StringInterner,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import ArgConvention
from mo_v4.sig import ArgSig, PassingKind, VariadicKind

from .fitness import convention_mismatch_penalty


# ===-----------------------------------------------------------------------===#
# CallSyntax & ArgUnpackStyle
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/CallOperands.cpp:stringifyCallSyntax
@fieldwise_init
struct CallSyntax(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Reason a call site was formed, matching `LIT::CallSyntax`."""

    var code: UInt8

    comptime PARAM_BINDINGS = Self(0)
    comptime DIRECT_CALL = Self(1)
    comptime INDIRECT_CALL = Self(2)
    comptime METHOD_CALL = Self(3)
    comptime TYPE_CALL = Self(4)
    comptime OPERATOR = Self(5)
    comptime REVERSED_OPERATOR = Self(6)
    comptime SUBSCRIPT = Self(7)
    comptime ATTRIBUTE = Self(8)
    comptime IMPLICIT_CONVERT = Self(9)
    comptime IMPLICIT_COPY_CTOR = Self(10)
    comptime IMPLICIT_MOVE_CTOR = Self(11)
    comptime DESTRUCTOR = Self(12)
    comptime TUPLE_GET_ITEM = Self(13)
    comptime METHOD_CALL_SYNTHETIC = Self(14)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    # upstream: Mojo/lib/MojoParser/CallOperands.cpp:stringifyCallSyntax
    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "param_bindings"
        if c == 1:
            return "direct_call"
        if c == 2:
            return "indirect_call"
        if c == 3:
            return "method_call"
        if c == 4:
            return "type_call"
        if c == 5:
            return "operator"
        if c == 6:
            return "reversed_operator"
        if c == 7:
            return "subscript"
        if c == 8:
            return "attribute"
        if c == 9:
            return "implicit_convert"
        if c == 10:
            return "implicit_copy"
        if c == 11:
            return "implicit_move"
        if c == 12:
            return "destructor"
        if c == 13:
            return "tuple_get_item"
        if c == 14:
            return "method_call_synthetic"
        return "direct_call"

    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:getCalleeKind
    def callee_kind(self) -> StaticString:
        var c = self.code
        if c == 1 or c == 4 or c == 9 or c == 10 or c == 11:
            return "function"
        if c == 0 or c == 2:
            return "value"
        return "method"

    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:filterDecls
    @always_inline
    def allows_implicit_conversions(self) -> Bool:
        """Disallow chained implicit conversions (`A -> B -> C`)."""
        return self != Self.IMPLICIT_CONVERT

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/CallOperands.cpp:CallOperands::assignToPogs
@fieldwise_init
struct ArgUnpackStyle(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Unpacking style for a call operand."""

    var code: UInt8

    comptime POSITIONAL = Self(0)  # kPositional
    comptime KEYWORD = Self(1)  # kKeyword
    comptime STAR = Self(2)  # *args unpack
    comptime STAR_STAR = Self(3)  # **kwargs unpack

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
            return "positional"
        if self.code == 1:
            return "keyword"
        if self.code == 2:
            return "star"
        if self.code == 3:
            return "star_star"
        return "positional"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# ===-----------------------------------------------------------------------===#
# CallOperand & OperandAssignment
# ===-----------------------------------------------------------------------===#


# Sentinel indices mirroring `CallOperands::PogAssignment`.
comptime ASSIGN_UNSPECIFIED: Int = -1  # kPA_Unspecified
comptime ASSIGN_DEFAULT: Int = -2  # kPA_Default
comptime ASSIGN_VARIADIC: Int = -3  # kPA_Variadic


# upstream: Mojo/include/Mojo/MojoParser/CallOperands.h:OperandValue
struct CallOperand(Copyable, Movable):
    """Single argument operand passed at a call site."""

    var expr_node: NodeId
    var name: Optional[SymId]
    var name_str: String
    var type_id: TypeId
    var convention: ArgConvention
    var is_variadic: Bool
    var is_starred: Bool
    var is_double_starred: Bool
    var unpack_style: ArgUnpackStyle
    var is_self: Bool
    var is_rvalue: Bool
    var is_mutable: Bool
    var is_mut_unknown: Bool
    var is_mvalue: Bool
    var is_initialized: Bool
    var is_register_passable: Bool
    var copies_addr_space: Bool
    var span: TextSpan

    def __init__(
        out self,
        expr_node: NodeId = NodeId.INVALID,
        name: Optional[SymId] = None,
        type_id: TypeId = TypeId.INVALID,
        convention: ArgConvention = ArgConvention.READ,
        is_variadic: Bool = False,
        is_starred: Bool = False,
        *,
        name_str: String = "",
        is_double_starred: Bool = False,
        is_self: Bool = False,
        is_rvalue: Bool = True,
        is_mutable: Bool = False,
        is_mut_unknown: Bool = False,
        is_mvalue: Bool = False,
        is_initialized: Bool = True,
        is_register_passable: Bool = False,
        copies_addr_space: Bool = False,
        span: TextSpan = TextSpan(),
    ):
        self.expr_node = expr_node
        self.name = name
        self.name_str = name_str
        self.type_id = type_id
        self.convention = convention
        self.is_variadic = is_variadic
        self.is_starred = is_starred
        self.is_double_starred = is_double_starred
        if is_double_starred:
            self.unpack_style = ArgUnpackStyle.STAR_STAR
        elif is_starred:
            self.unpack_style = ArgUnpackStyle.STAR
        elif Bool(name) or name_str.byte_length() > 0:
            self.unpack_style = ArgUnpackStyle.KEYWORD
        else:
            self.unpack_style = ArgUnpackStyle.POSITIONAL
        self.is_self = is_self
        self.is_rvalue = is_rvalue
        self.is_mutable = is_mutable
        self.is_mut_unknown = is_mut_unknown
        self.is_mvalue = is_mvalue
        self.is_initialized = is_initialized
        self.is_register_passable = is_register_passable
        self.copies_addr_space = copies_addr_space
        self.span = span.copy()

    def __init__(out self, *, copy: Self):
        self.expr_node = copy.expr_node
        self.name = copy.name
        self.name_str = copy.name_str
        self.type_id = copy.type_id
        self.convention = copy.convention
        self.is_variadic = copy.is_variadic
        self.is_starred = copy.is_starred
        self.is_double_starred = copy.is_double_starred
        self.unpack_style = copy.unpack_style
        self.is_self = copy.is_self
        self.is_rvalue = copy.is_rvalue
        self.is_mutable = copy.is_mutable
        self.is_mut_unknown = copy.is_mut_unknown
        self.is_mvalue = copy.is_mvalue
        self.is_initialized = copy.is_initialized
        self.is_register_passable = copy.is_register_passable
        self.copies_addr_space = copy.copies_addr_space
        self.span = copy.span.copy()

    @always_inline
    def is_keyword(self) -> Bool:
        return self.unpack_style == ArgUnpackStyle.KEYWORD

    @always_inline
    def is_star_star(self) -> Bool:
        return self.unpack_style == ArgUnpackStyle.STAR_STAR

    @always_inline
    def is_star(self) -> Bool:
        return self.unpack_style == ArgUnpackStyle.STAR

    def resolved_name(self, strings: Optional[StringInterner]) -> String:
        if self.name_str.byte_length() > 0:
            return self.name_str
        if case .some(sym) = self.name:
            if case .some(ref interner) = strings:
                return interner.resolve(sym)
        return String("")


# upstream: Mojo/include/Mojo/MojoParser/CallOperands.h:CallOperands::PogAssignment
struct OperandAssignment(Copyable, Movable):
    """Mapping from signature `ArgSig` positions to call operand indices."""

    var arg_to_operand: List[Int]
    var pos_variadic_idxs: List[Int]
    var kw_variadic_idxs: List[Int]
    var self_stripped: Bool
    var convention_mismatches: Int
    var needs_origin_idxs: List[Int]
    var ok: Bool
    var error_diag: Optional[Diagnostic]

    def __init__(out self):
        self.arg_to_operand = List[Int]()
        self.pos_variadic_idxs = List[Int]()
        self.kw_variadic_idxs = List[Int]()
        self.self_stripped = False
        self.convention_mismatches = 0
        self.needs_origin_idxs = List[Int]()
        self.ok = True
        self.error_diag = None

    def __init__(out self, *, copy: Self):
        self.arg_to_operand = copy.arg_to_operand.copy()
        self.pos_variadic_idxs = copy.pos_variadic_idxs.copy()
        self.kw_variadic_idxs = copy.kw_variadic_idxs.copy()
        self.self_stripped = copy.self_stripped
        self.convention_mismatches = copy.convention_mismatches
        self.needs_origin_idxs = copy.needs_origin_idxs.copy()
        self.ok = copy.ok
        self.error_diag = copy.error_diag.copy()

    @staticmethod
    def fail(diag: Diagnostic) -> Self:
        var out = Self()
        out.ok = False
        out.error_diag = Optional[Diagnostic](diag.copy())
        return out^


# ===-----------------------------------------------------------------------===#
# Convention checking
# ===-----------------------------------------------------------------------===#


def _effective_arg_convention(arg: ArgSig) -> ArgConvention:
    """Resolve `ref`/`mut`/`imm` prefix overrides on `ArgSig`."""
    if arg.convention == ArgConvention.REF:
        if arg.ref_prefix == "mut":
            return ArgConvention.MUT_REF
        if arg.ref_prefix == "imm" or arg.ref_prefix == "read":
            return ArgConvention.IMM_REF
    return arg.convention


# upstream: Mojo/lib/MojoParser/ParamInf.cpp:1750-1799
def check_operand_convention(
    arg: ArgSig,
    operand: CallOperand,
    operand_idx: Int,
    syntax: CallSyntax,
    mut needs_origin: Bool,
) -> Optional[Diagnostic]:
    """Validate operand passing convention against `arg` (`read`/`mut`/`var`/`out`/`deinit`/`ref`).

    Returns `None` when valid, or an error `Diagnostic` when incompatible.
    """
    needs_origin = False
    var expected = _effective_arg_convention(arg)

    # `out self` in constructor calls (`T(...)`, implicit convert/copy/move) is
    # synthesized by call emission from the destination slot.
    if (
        arg.is_self
        and expected == ArgConvention.OUT
        and (
            syntax == CallSyntax.TYPE_CALL
            or syntax == CallSyntax.IMPLICIT_CONVERT
            or syntax == CallSyntax.IMPLICIT_COPY_CTOR
            or syntax == CallSyntax.IMPLICIT_MOVE_CTOR
        )
    ):
        return None

    # `read`: accepts any value (rvalue decay penalized separately for ranking).
    if expected == ArgConvention.READ:
        return None

    # `var` / `owned`: accepts rvalues, movable/owned values, or copyable lvalues
    # (lvalue implicit copy penalty is +2 in `convention_mismatch_penalty`).
    if expected == ArgConvention.VAR or expected == ArgConvention.OWNED:
        return None

    # `mut`: requires a mutable memory location (cannot bind rvalue or immutable).
    if expected == ArgConvention.MUT:
        if operand.is_mut_unknown and not operand.is_rvalue:
            return None
        var is_mut_ok = operand.convention == ArgConvention.MUT or (
            operand.convention == ArgConvention.MUT_REF
        ) or (operand.is_mutable and not operand.is_rvalue)
        if operand.is_rvalue and operand.convention != ArgConvention.MUT:
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"cannot pass temporary rvalue to 'mut' argument"
                        t" '{arg.name}'"
                    ),
                    operand.span,
                )
            )
        if not is_mut_ok:
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"cannot pass immutable value to 'mut' argument"
                        t" '{arg.name}'"
                    ),
                    operand.span,
                )
            )
        return None

    # `out`: requires a writable destination slot (uninitialized or `out`/`mut` ref).
    if expected == ArgConvention.OUT:
        var is_out_ok = (
            operand.convention == ArgConvention.OUT
            or operand.convention == ArgConvention.MUT
            or operand.convention == ArgConvention.MUT_REF
            or (not operand.is_rvalue and operand.is_mutable)
            or (not operand.is_initialized and not operand.is_rvalue)
        )
        if not is_out_ok:
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"argument '{arg.name}' with 'out' convention requires"
                        t" a writable memory location"
                    ),
                    operand.span,
                )
            )
        return None

    # `deinit`: consumes ownership (cannot destroy an immutable borrowed ref).
    if expected == ArgConvention.DEINIT:
        var is_deinit_ok = (
            operand.is_rvalue
            or operand.convention == ArgConvention.VAR
            or operand.convention == ArgConvention.OWNED
            or operand.convention == ArgConvention.DEINIT
        )
        if not is_deinit_ok and operand.convention == ArgConvention.IMM_REF:
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"cannot pass immutable reference to 'deinit' argument"
                        t" '{arg.name}'"
                    ),
                    operand.span,
                )
            )
        if (
            not is_deinit_ok
            and operand.convention == ArgConvention.READ
            and not operand.is_mutable
        ):
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"cannot pass immutable value to 'deinit' argument"
                        t" '{arg.name}'"
                    ),
                    operand.span,
                )
            )
        return None

    # `mut ref` (`ref [mut]`): requires a mutable memory location (no RValues).
    if expected == ArgConvention.MUT_REF:
        if operand.is_rvalue:
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"cannot bind an RValue to mutable reference argument"
                        t" '{arg.name}'"
                    ),
                    operand.span,
                )
            )
        if operand.is_mut_unknown:
            return None
        if not (
            operand.is_mutable
            or operand.convention == ArgConvention.MUT
            or operand.convention == ArgConvention.MUT_REF
        ):
            return Optional[Diagnostic](
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_CONVENTION_MISMATCH"),
                    String(
                        t"cannot bind immutable value to mutable reference"
                        t" argument '{arg.name}'"
                    ),
                    operand.span,
                )
            )
        return None

    # `ref` / `imm ref`: memory values bind directly; RValues require origin
    # materialization spill (`ParamInf.cpp:1758-1762`).
    if expected == ArgConvention.REF or expected == ArgConvention.IMM_REF:
        if operand.is_rvalue and not operand.is_mvalue:
            needs_origin = True
        return None

    return None


# ===-----------------------------------------------------------------------===#
# match_call_operands (1:1 port of CallOperands::assignToPogs)
# ===-----------------------------------------------------------------------===#


def _check_single_value(
    operand: CallOperand,
    arg_name: String,
) -> Optional[Diagnostic]:
    """Reject `*` / `**` unpack into a non-variadic argument."""
    # upstream: Mojo/lib/MojoParser/CallOperands.cpp:113-126
    if (
        operand.unpack_style == ArgUnpackStyle.POSITIONAL
        or operand.unpack_style == ArgUnpackStyle.KEYWORD
    ):
        return None
    return Optional[Diagnostic](
        Diagnostic(
            DiagId.INVALID,
            Severity.ERROR,
            String("E_INVALID_UNPACK"),
            String(
                "unpack is only supported when the callee accepts a variadic"
            ),
            operand.span,
        )
    )


def _find_kw_arg(
    operands: List[CallOperand],
    start_idx: Int,
    target_name: String,
    strings: Optional[StringInterner],
) -> Int:
    """Return operand index matching keyword `target_name`, or `-1`."""
    if target_name.byte_length() == 0:
        return -1
    for i in range(start_idx, len(operands)):
        if operands[i].is_keyword():
            if operands[i].resolved_name(strings) == target_name:
                return i
    return -1


def _remove_index(mut items: List[Int], target: Int):
    for i in range(len(items)):
        if items[i] == target:
            _ = items.pop(i)
            return


# upstream: Mojo/lib/MojoParser/CallOperands.cpp:CallOperands::assignToPogs
def match_call_operands(
    args: List[ArgSig],
    operands: List[CallOperand],
    call_span: TextSpan,
    syntax: CallSyntax = CallSyntax.DIRECT_CALL,
    is_static_method: Bool = False,
    has_self_operand: Bool = False,
    is_parameter_list: Bool = False,
    strings: Optional[StringInterner] = None,
) -> OperandAssignment:
    """Match call operands to callee `ArgSig` entries verbatim per `CallOperands::assignToPogs`.

    Handles:
      - `self` receiver binding (and static method receiver stripping)
      - Positional, keyword (in any order, e.g. `foo(kw=42, 7)`), pos-only (`/`),
        kw-only (`*`), and default arguments
      - Positional variadics (`*args` / packs) and keyword variadics (`**kwargs`)
      - Single-`**` unpack validation
      - Calling-convention checks (`read`, `mut`, `var`, `out`, `deinit`, `ref`)
        and mismatch penalties for overload ranking
    """
    var result = OperandAssignment()
    var num_operands = len(operands)
    var op_idx = 0

    # upstream: Mojo/lib/MojoParser/OverloadSet.cpp:775-779
    # Static methods drop the leading receiver `self` operand before matching.
    var effective_has_self = has_self_operand
    if (
        not effective_has_self
        and num_operands > 0
        and operands[0].is_self
    ):
        effective_has_self = True
    if effective_has_self and is_static_method and num_operands > 0:
        op_idx = 1
        result.self_stripped = True
    var base_op_idx = op_idx

    # For constructor calls (`T(...)`, implicit convert/copy/move), `out self`
    # is synthesized implicitly if caller did not supply a `self` operand.
    var synthesize_self = (
        syntax == CallSyntax.TYPE_CALL
        or syntax == CallSyntax.IMPLICIT_CONVERT
        or syntax == CallSyntax.IMPLICIT_COPY_CTOR
        or syntax == CallSyntax.IMPLICIT_MOVE_CTOR
    )

    var skipped_kw = List[Int]()
    var pos_only_names = List[String]()
    var kind_str = "parameter" if is_parameter_list else "argument"

    for i in range(len(args)):
        ref arg = args[i]
        var passing_kind = arg.passing_kind
        if passing_kind == PassingKind.POS_ONLY:
            pos_only_names.append(arg.name)

        # Ignore synthetic/implicit operands (e.g. out byref result or error slot).
        if arg.is_synthetic or passing_kind == PassingKind.IMPLICIT:
            result.arg_to_operand.append(ASSIGN_UNSPECIFIED)
            continue

        # Synthesized `out self` slot for constructor calls without explicit self.
        if (
            arg.is_self
            and synthesize_self
            and not effective_has_self
            and _effective_arg_convention(arg) == ArgConvention.OUT
        ):
            result.arg_to_operand.append(ASSIGN_UNSPECIFIED)
            continue

        # Skip keyword and `**` operands while matching positional slots so
        # `foo(kw=42, 7)` matches identically to upstream.
        while op_idx < num_operands and (
            operands[op_idx].unpack_style == ArgUnpackStyle.KEYWORD
            or operands[op_idx].unpack_style == ArgUnpackStyle.STAR_STAR
        ):
            skipped_kw.append(op_idx)
            op_idx += 1

        # Positional variadic (`*args`) or variadic pack.
        if (
            arg.variadic_kind == VariadicKind.POS_VARARG
            or arg.variadic_kind == VariadicKind.PACK_VARARG
            or (
                arg.is_variadic
                and arg.variadic_kind != VariadicKind.KW_VARARG
            )
        ):
            result.arg_to_operand.append(ASSIGN_VARIADIC)
            while op_idx < num_operands:
                if (
                    not operands[op_idx].is_keyword()
                    and operands[op_idx].unpack_style != ArgUnpackStyle.STAR_STAR
                ):
                    result.pos_variadic_idxs.append(op_idx)
                    var needs_orig = False
                    var conv_err = check_operand_convention(
                        arg, operands[op_idx], op_idx, syntax, needs_orig
                    )
                    if case .some(ref d) = conv_err:
                        return OperandAssignment.fail(d)
                    if needs_orig:
                        result.needs_origin_idxs.append(op_idx)
                    result.convention_mismatches += convention_mismatch_penalty(
                        _effective_arg_convention(arg),
                        operands[op_idx].is_rvalue,
                        operands[op_idx].is_mvalue,
                        True,
                        operands[op_idx].is_register_passable,
                        operands[op_idx].copies_addr_space,
                    )
                else:
                    skipped_kw.append(op_idx)
                op_idx += 1
            continue

        # Keyword variadic (`**kwargs`).
        if arg.variadic_kind == VariadicKind.KW_VARARG:
            result.arg_to_operand.append(ASSIGN_VARIADIC)
            result.kw_variadic_idxs = skipped_kw.copy()
            skipped_kw.clear()

            while op_idx < num_operands:
                if (
                    operands[op_idx].unpack_style == ArgUnpackStyle.KEYWORD
                    or operands[op_idx].unpack_style == ArgUnpackStyle.STAR_STAR
                ):
                    result.kw_variadic_idxs.append(op_idx)
                    op_idx += 1
                else:
                    # Unassigned positional operands are errors caught below.
                    break

            # Upstream forbids combining a `**` unpack with any other keyword arg.
            if len(result.kw_variadic_idxs) != 1:
                for k_idx in range(len(result.kw_variadic_idxs)):
                    var o_idx = result.kw_variadic_idxs[k_idx]
                    if operands[o_idx].unpack_style != ArgUnpackStyle.STAR_STAR:
                        continue
                    var notes = List[DiagNote]()
                    for other_k in range(len(result.kw_variadic_idxs)):
                        var other_o = result.kw_variadic_idxs[other_k]
                        if other_o != o_idx:
                            notes.append(
                                DiagNote(
                                    String(
                                        "other keyword argument specified here"
                                    ),
                                    operands[other_o].span,
                                )
                            )
                            break
                    return OperandAssignment.fail(
                        Diagnostic(
                            DiagId.INVALID,
                            Severity.ERROR,
                            String("E_INVALID_UNPACK"),
                            String(
                                "combining a '**' unpack with other keyword"
                                " arguments for '**kwargs' is not supported"
                            ),
                            operands[o_idx].span,
                            notes,
                        )
                    )

            for k_idx in range(len(result.kw_variadic_idxs)):
                var o_idx = result.kw_variadic_idxs[k_idx]
                var needs_orig = False
                var conv_err = check_operand_convention(
                    arg, operands[o_idx], o_idx, syntax, needs_orig
                )
                if case .some(ref d) = conv_err:
                    return OperandAssignment.fail(d)
                if needs_orig:
                    result.needs_origin_idxs.append(o_idx)
            continue

        # Bind positional operand to `POS_OR_KW` or `POS_ONLY` slot.
        if op_idx < num_operands and (
            passing_kind == PassingKind.POS_OR_KW
            or passing_kind == PassingKind.POS_ONLY
        ):
            var unpack_err = _check_single_value(operands[op_idx], arg.name)
            if case .some(ref d) = unpack_err:
                return OperandAssignment.fail(d)
            var needs_orig = False
            var conv_err = check_operand_convention(
                arg, operands[op_idx], op_idx, syntax, needs_orig
            )
            if case .some(ref d) = conv_err:
                return OperandAssignment.fail(d)
            if needs_orig:
                result.needs_origin_idxs.append(op_idx)
            result.convention_mismatches += convention_mismatch_penalty(
                _effective_arg_convention(arg),
                operands[op_idx].is_rvalue,
                operands[op_idx].is_mvalue,
                True,
                operands[op_idx].is_register_passable,
                operands[op_idx].copies_addr_space,
            )
            result.arg_to_operand.append(op_idx)
            op_idx += 1
            continue

        # Bind keyword operand when slot allows keywords (`POS_OR_KW` or `KW_ONLY`).
        if (
            passing_kind != PassingKind.POS_ONLY
            and passing_kind != PassingKind.IMPLICIT
        ):
            var kw_idx = _find_kw_arg(operands, base_op_idx, arg.name, strings)
            if kw_idx >= 0:
                var unpack_err = _check_single_value(operands[kw_idx], arg.name)
                if case .some(ref d) = unpack_err:
                    return OperandAssignment.fail(d)
                var needs_orig = False
                var conv_err = check_operand_convention(
                    arg, operands[kw_idx], kw_idx, syntax, needs_orig
                )
                if case .some(ref d) = conv_err:
                    return OperandAssignment.fail(d)
                if needs_orig:
                    result.needs_origin_idxs.append(kw_idx)
                result.convention_mismatches += convention_mismatch_penalty(
                    _effective_arg_convention(arg),
                    operands[kw_idx].is_rvalue,
                    operands[kw_idx].is_mvalue,
                    True,
                    operands[kw_idx].is_register_passable,
                    operands[kw_idx].copies_addr_space,
                )
                result.arg_to_operand.append(kw_idx)
                _remove_index(skipped_kw, kw_idx)
                continue

        # Parameters in a parameter list can be inferred when omitted.
        if is_parameter_list:
            result.arg_to_operand.append(ASSIGN_UNSPECIFIED)
            continue

        # Default argument fallback.
        if arg.default_expr.byte_length() > 0:
            result.arg_to_operand.append(ASSIGN_DEFAULT)
            continue

        # Missing required argument: special error if a `**` unpack was given.
        for o_idx in range(base_op_idx, num_operands):
            if operands[o_idx].unpack_style == ArgUnpackStyle.STAR_STAR:
                return OperandAssignment.fail(
                    Diagnostic(
                        DiagId.INVALID,
                        Severity.ERROR,
                        String("E_MISSING_ARG"),
                        String(
                            t"kwargs unpack can only satisfy another kwargs"
                            t" argument, it can't fulfill {arg.name}"
                        ),
                        operands[o_idx].span,
                    )
                )

        return OperandAssignment.fail(
            Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                String("E_MISSING_ARG"),
                String(t"missing required {kind_str}: '{arg.name}'"),
                call_span,
            )
        )

    # Check for excess positional or keyword operands.
    if op_idx != num_operands or len(skipped_kw) > 0:
        var bad_idx = op_idx if op_idx != num_operands else skipped_kw[0]
        ref bad_op = operands[bad_idx]
        var notes = List[DiagNote]()
        var msg: String
        if bad_op.is_keyword():
            var kw_name = bad_op.resolved_name(strings)
            msg = String(t"unexpected keyword {kind_str} '{kw_name}'")
            for p_idx in range(len(pos_only_names)):
                if pos_only_names[p_idx] == kw_name:
                    notes.append(
                        DiagNote(
                            String(
                                t"argument '{kw_name}' is positional-only"
                            ),
                            bad_op.span,
                        )
                    )
                    break
        else:
            msg = String(t"unexpected {kind_str}")
        return OperandAssignment.fail(
            Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                String("E_UNEXPECTED_ARG"),
                msg,
                bad_op.span,
                notes,
            )
        )

    return result^
