"""Mojo 1.3.* token definitions, trivia items, and TokenStream container."""

from std.collections import List
from mo_check.ir.ids import DiagId, FileId, FileSpan, SliceSpan
from mo_check.ir.interner import StringInterner


enum TriviaKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Kind of non-semantic source trivia attached to tokens."""

    case comment
    case whitespace
    case newline
    case line_continuation


@fieldwise_init
struct TriviaItem(Copyable, Deinitable, Equatable, ImplicitlyCopyable):
    """A single span of leading trivia attached to a token."""

    var kind: TriviaKind
    var span: FileSpan


@fieldwise_init
struct StringLitFlags(Equatable, Hashable, TrivialRegisterPassable):
    """Lexical flags describing a string, bytes, t-string, or f-string token."""

    var is_raw: Bool
    var is_triple: Bool
    var is_bytes: Bool
    var is_tstring: Bool
    var is_fstring: Bool
    var quote_char: UInt8
    var prefix_len: UInt8

    comptime NONE = Self(False, False, False, False, False, 0, 0)


enum TokenKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Complete Mojo 1.3.* lexical token kinds."""

    # Structural & special markers
    case eof
    case error
    case newline
    case indent
    case dedent

    # Identifiers
    case identifier
    case escaped_identifier  # `...` backtick verbatim identifier / MLIR fragment

    # Literals
    case int_lit
    case float_lit
    case string_lit
    case t_string_lit
    case f_string_lit

    # Single-character punctuators
    case percent  # %
    case amp  # &
    case l_paren  # (
    case r_paren  # )
    case star  # *
    case plus  # +
    case comma  # ,
    case minus  # -
    case dot  # .
    case slash  # /
    case colon  # :
    case semi  # ;
    case less  # <
    case equal  # =
    case greater  # >
    case at  # @
    case l_square  # [
    case r_square  # ]
    case caret  # ^
    case l_brace  # {
    case pipe  # |
    case r_brace  # }
    case tilde  # ~

    # Multi-character punctuators
    case exclaim_equal  # !=
    case percent_equal  # %=
    case amp_equal  # &=
    case star_star  # **
    case star_equal  # *=
    case plus_equal  # +=
    case minus_equal  # -=
    case minus_greater  # ->
    case slash_slash  # //
    case slash_equal  # /=
    case colon_equal  # :=
    case less_less  # <<
    case less_equal  # <=
    case less_greater  # <>
    case equal_equal  # ==
    case greater_equal  # >=
    case right_right  # >>
    case at_equal  # @=
    case caret_equal  # ^=
    case pipe_equal  # |=
    case star_star_equal  # **=
    case dot_dot_dot  # ...
    case slash_slash_equal  # //=
    case less_less_equal  # <<=
    case right_right_equal  # >>=

    # Hard keywords (soft/contextual keywords remain `identifier`)
    case kw_underscore  # _
    case kw_and
    case kw_as
    case kw_assert
    case kw_break
    case kw_case
    case kw_class
    case kw_comptime
    case kw_continue
    case kw_def
    case kw_del
    case kw_elif
    case kw_else
    case kw_except
    case kw_fn  # Lexed explicitly so parser emits removed-keyword diagnostic
    case kw_false  # False
    case kw_finally
    case kw_for
    case kw_from
    case kw_global
    case kw_if
    case kw_import
    case kw_in
    case kw_is
    case kw_lambda
    case kw_match
    case kw_none  # None
    case kw_nonlocal
    case kw_not
    case kw_or
    case kw_pass
    case kw_raise
    case kw_ref
    case kw_return
    case kw_self_type  # Self
    case kw_struct
    case kw_trait
    case kw_true  # True
    case kw_try
    case kw_var
    case kw_while
    case kw_with
    case kw_yield

    # Mojo-specific hard keywords
    case kw_async  # __async or async
    case kw_await  # __await or await
    case kw_extension  # __extension
    case kw_generator_type  # __generator_type
    case kw_get_address_as_uninit_lvalue
    case kw_get_mvalue_as_litref
    case kw_get_litref_as_mvalue
    case kw_get_address_as_owned_value
    case kw_guard  # guard / __guard
    case kw_mlir_region  # __mlir_region
    case kw_origin_of
    case kw_type_of
    case kw_conforms_to
    case kw_functions_in_module
    case kw_get_current_function_name
    case kw_struct_field_ref
    case kw_is_run_in_comptime_interpreter
    case kw___match
    case kw_enum  # enum / __enum
    case kw_union  # union / __union

    def is_identifier_or_escaped(self) -> Bool:
        return self == Self.identifier or self == Self.escaped_identifier

    def is_keyword(self) -> Bool:
        match self:
            case (
                .eof
                | .error
                | .newline
                | .indent
                | .dedent
                | .identifier
                | .escaped_identifier
                | .int_lit
                | .float_lit
                | .string_lit
                | .t_string_lit
                | .f_string_lit
                | .percent
                | .amp
                | .l_paren
                | .r_paren
                | .star
                | .plus
                | .comma
                | .minus
                | .dot
                | .slash
                | .colon
                | .semi
                | .less
                | .equal
                | .greater
                | .at
                | .l_square
                | .r_square
                | .caret
                | .l_brace
                | .pipe
                | .r_brace
                | .tilde
                | .exclaim_equal
                | .percent_equal
                | .amp_equal
                | .star_star
                | .star_equal
                | .plus_equal
                | .minus_equal
                | .minus_greater
                | .slash_slash
                | .slash_equal
                | .colon_equal
                | .less_less
                | .less_equal
                | .less_greater
                | .equal_equal
                | .greater_equal
                | .right_right
                | .at_equal
                | .caret_equal
                | .pipe_equal
                | .star_star_equal
                | .dot_dot_dot
                | .slash_slash_equal
                | .less_less_equal
                | .right_right_equal
            ):
                return False
            case _:
                return True

    def is_stmt_keyword(self) -> Bool:
        match self:
            case (
                .kw_assert
                | .kw_break
                | .kw_continue
                | .kw_del
                | .kw_elif
                | .kw_else
                | .kw_except
                | .kw_finally
                | .kw_for
                | .kw_from
                | .kw_global
                | .kw_if
                | .kw_import
                | .kw_match
                | .kw___match
                | .kw_nonlocal
                | .kw_pass
                | .kw_raise
                | .kw_return
                | .kw_try
                | .kw_while
                | .kw_with
                | .kw_yield
                | .kw_guard
            ):
                return True
            case _:
                return False

    def is_decl_keyword(self) -> Bool:
        match self:
            case (
                .kw_class
                | .kw_comptime
                | .kw_def
                | .kw_fn
                | .kw_struct
                | .kw_trait
                | .kw_enum
                | .kw_union
                | .kw_extension
                | .kw_async
                | .kw_var
                | .kw_mlir_region
            ):
                return True
            case _:
                return False


def lookup_keyword(s: StringSpan[_]) -> Tuple[TokenKind, Bool]:
    """Map an identifier spelling to (TokenKind, is_unprefixed_async).

    Soft/contextual keywords (out, mut, imm, read, deinit, where, raises, thin,
    abi, capturing, escaping, register_passable) intentionally remain
    TokenKind.identifier so they remain valid variable/parameter names.
    """
    var n = s.byte_length()
    if n == 0:
        return (TokenKind.identifier, False)
    var b0 = s.as_bytes()[0]

    if b0 == UInt8(ord("_")):
        if s == "_":
            return (TokenKind.kw_underscore, False)
        if s == "__async":
            return (TokenKind.kw_async, False)
        if s == "__await":
            return (TokenKind.kw_await, False)
        if s == "__extension":
            return (TokenKind.kw_extension, False)
        if s == "__generator_type":
            return (TokenKind.kw_generator_type, False)
        if s == "__get_address_as_uninit_lvalue":
            return (TokenKind.kw_get_address_as_uninit_lvalue, False)
        if s == "__get_mvalue_as_litref":
            return (TokenKind.kw_get_mvalue_as_litref, False)
        if s == "__get_litref_as_mvalue":
            return (TokenKind.kw_get_litref_as_mvalue, False)
        if s == "__get_address_as_owned_value":
            return (TokenKind.kw_get_address_as_owned_value, False)
        if s == "__guard":
            return (TokenKind.kw_guard, False)
        if s == "__as":
            # Deprecated spelling of `as` (accepted by MojoParser for `except`).
            return (TokenKind.kw_as, False)
        if s == "__mlir_region":
            return (TokenKind.kw_mlir_region, False)
        if s == "__functions_in_module":
            return (TokenKind.kw_functions_in_module, False)
        if s == "__get_current_function_name":
            return (TokenKind.kw_get_current_function_name, False)
        if s == "__struct_field_ref":
            return (TokenKind.kw_struct_field_ref, False)
        if s == "__is_run_in_comptime_interpreter":
            return (TokenKind.kw_is_run_in_comptime_interpreter, False)
        if s == "__match":
            return (TokenKind.kw___match, False)
        if s == "__enum":
            return (TokenKind.kw_enum, False)
        if s == "__union":
            return (TokenKind.kw_union, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("a")):
        if s == "and":
            return (TokenKind.kw_and, False)
        if s == "as":
            return (TokenKind.kw_as, False)
        if s == "assert":
            return (TokenKind.kw_assert, False)
        if s == "async":
            return (TokenKind.kw_async, True)
        if s == "await":
            return (TokenKind.kw_await, True)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("b")):
        if s == "break":
            return (TokenKind.kw_break, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("c")):
        if s == "case":
            return (TokenKind.kw_case, False)
        if s == "class":
            return (TokenKind.kw_class, False)
        if s == "comptime":
            return (TokenKind.kw_comptime, False)
        if s == "conforms_to":
            return (TokenKind.kw_conforms_to, False)
        if s == "continue":
            return (TokenKind.kw_continue, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("d")):
        if s == "def":
            return (TokenKind.kw_def, False)
        if s == "del":
            return (TokenKind.kw_del, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("e")):
        if s == "elif":
            return (TokenKind.kw_elif, False)
        if s == "else":
            return (TokenKind.kw_else, False)
        if s == "enum":
            return (TokenKind.kw_enum, False)
        if s == "except":
            return (TokenKind.kw_except, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("f")):
        if s == "finally":
            return (TokenKind.kw_finally, False)
        if s == "fn":
            return (TokenKind.kw_fn, False)
        if s == "for":
            return (TokenKind.kw_for, False)
        if s == "from":
            return (TokenKind.kw_from, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("F")):
        if s == "False":
            return (TokenKind.kw_false, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("g")):
        if s == "global":
            return (TokenKind.kw_global, False)
        if s == "guard":
            # Hard keyword since Mojo 1.3.0.dev2026121017 (alias of `__guard`).
            return (TokenKind.kw_guard, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("i")):
        if s == "if":
            return (TokenKind.kw_if, False)
        if s == "import":
            return (TokenKind.kw_import, False)
        if s == "in":
            return (TokenKind.kw_in, False)
        if s == "is":
            return (TokenKind.kw_is, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("l")):
        if s == "lambda":
            return (TokenKind.kw_lambda, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("m")):
        if s == "match":
            return (TokenKind.kw_match, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("n")):
        if s == "nonlocal":
            return (TokenKind.kw_nonlocal, False)
        if s == "not":
            return (TokenKind.kw_not, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("N")):
        if s == "None":
            return (TokenKind.kw_none, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("o")):
        if s == "or":
            return (TokenKind.kw_or, False)
        if s == "origin_of":
            return (TokenKind.kw_origin_of, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("p")):
        if s == "pass":
            return (TokenKind.kw_pass, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("r")):
        if s == "raise":
            return (TokenKind.kw_raise, False)
        if s == "ref":
            return (TokenKind.kw_ref, False)
        if s == "return":
            return (TokenKind.kw_return, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("s")):
        if s == "struct":
            return (TokenKind.kw_struct, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("S")):
        if s == "Self":
            return (TokenKind.kw_self_type, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("t")):
        if s == "trait":
            return (TokenKind.kw_trait, False)
        if s == "try":
            return (TokenKind.kw_try, False)
        if s == "type_of":
            return (TokenKind.kw_type_of, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("T")):
        if s == "True":
            return (TokenKind.kw_true, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("u")):
        if s == "union":
            return (TokenKind.kw_union, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("v")):
        if s == "var":
            return (TokenKind.kw_var, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("w")):
        if s == "while":
            return (TokenKind.kw_while, False)
        if s == "with":
            return (TokenKind.kw_with, False)
        return (TokenKind.identifier, False)

    if b0 == UInt8(ord("y")):
        if s == "yield":
            return (TokenKind.kw_yield, False)
        return (TokenKind.identifier, False)

    return (TokenKind.identifier, False)


@fieldwise_init
struct Token(Copyable, Deinitable, ImplicitlyCopyable):
    """A single lexed token with exact byte FileSpan and metadata."""

    var kind: TokenKind
    var span: FileSpan
    var line: UInt32
    var col: UInt32
    var indent_col: Int32
    var sym: UInt32
    var int_val: UInt64
    var int_overflow: Bool
    var str_flags: StringLitFlags
    var trivia_span: SliceSpan
    var diag_id: DiagId
    var is_unprefixed_async: Bool

    def is_start_of_line(self) -> Bool:
        return self.indent_col >= 0

    def is_soft_kw(self, interner: StringInterner, kw: StringSpan[_]) -> Bool:
        if self.kind != TokenKind.identifier:
            return False
        return interner.resolve_ref(self.sym)[byte=0:] == kw


struct TokenStream(Movable):
    """Complete token and trivia stream for a single source buffer."""

    var file_id: FileId
    var tokens: List[Token]
    var trivia: List[TriviaItem]
    var was_cancelled: Bool

    def __init__(out self, file_id: FileId):
        self.file_id = file_id
        self.tokens = List[Token]()
        self.trivia = List[TriviaItem]()
        self.was_cancelled = False

    def __len__(self) -> Int:
        return len(self.tokens)
