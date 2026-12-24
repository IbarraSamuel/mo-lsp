"""Complete Mojo 1.3.0 token and CST interior node kinds, parse modes, and flags."""

from std.hash import Hasher

# ---------------------------------------------------------------------------
# Parse modes (dual-phase LazyParsing.md)
# ---------------------------------------------------------------------------

comptime PARSE_FULL: UInt8 = 0
comptime PARSE_LAZY_DECL: UInt8 = 1
comptime PARSE_TOP_SKIP: UInt8 = 2

# ---------------------------------------------------------------------------
# Node / token metadata flags (UInt16 bitmask)
# ---------------------------------------------------------------------------

comptime FLAG_UNCLOSED_DELIM: UInt16 = 1 << 0
comptime FLAG_MISMATCH_DELIM: UInt16 = 1 << 1
comptime FLAG_UNCLOSED_STR: UInt16 = 1 << 2
comptime FLAG_UNCLOSED_TRIPLE: UInt16 = 1 << 3
comptime FLAG_UNCLOSED_BACKTICK: UInt16 = 1 << 4
comptime FLAG_HAS_TAB: UInt16 = 1 << 5
comptime FLAG_MIXED_INDENT: UInt16 = 1 << 6
comptime FLAG_HAS_CONTINUATION: UInt16 = 1 << 7
comptime FLAG_HAS_TRIPLE: UInt16 = 1 << 8
comptime FLAG_EOF_NO_NL: UInt16 = 1 << 9
comptime FLAG_TRAILING_CONTINUATION: UInt16 = 1 << 10
comptime FLAG_HAS_ERROR: UInt16 = 1 << 11
comptime FLAG_IS_MISSING: UInt16 = 1 << 12
comptime FLAG_COL0_RECOVERY: UInt16 = 1 << 13
comptime FLAG_STR_RAW: UInt16 = 1 << 14

comptime FLAG_HAS_LEX_ERROR: UInt16 = (
    FLAG_UNCLOSED_DELIM
    | FLAG_MISMATCH_DELIM
    | FLAG_UNCLOSED_STR
    | FLAG_UNCLOSED_TRIPLE
    | FLAG_UNCLOSED_BACKTICK
    | FLAG_COL0_RECOVERY
)

# ---------------------------------------------------------------------------
# Logical-line header & line classifications
# ---------------------------------------------------------------------------

comptime HDR_NONE: UInt8 = 0
comptime HDR_DECL_FUNC: UInt8 = 1
comptime HDR_DECL_STRUCT: UInt8 = 2
comptime HDR_DECL_TRAIT: UInt8 = 3
comptime HDR_DECL_ENUM: UInt8 = 4
comptime HDR_DECL_UNION: UInt8 = 5
comptime HDR_DECL_EXTENSION: UInt8 = 6
comptime HDR_DECL_ALIAS: UInt8 = 7
comptime HDR_DECL_COMPTIME: UInt8 = 8
comptime HDR_DECL_VAR: UInt8 = 9
comptime HDR_IMPORT: UInt8 = 10
comptime HDR_COMPOUND: UInt8 = 11

comptime LINE_BLANK: UInt8 = 0
comptime LINE_COMMENT: UInt8 = 1
comptime LINE_CODE: UInt8 = 2


@fieldwise_init
struct SyntaxKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Compact 16-bit tag covering all Mojo 1.3.0 tokens, trivia, and CST nodes."""

    var value: UInt16

    # --- Trivia & special tokens (0..15) ---
    comptime TOK_EOF = Self(0)
    comptime TOK_WS = Self(1)
    comptime TOK_NEWLINE = Self(2)
    comptime TOK_CONTINUATION = Self(3)
    comptime TOK_COMMENT = Self(4)
    comptime TOK_INDENT = Self(5)
    comptime TOK_DEDENT = Self(6)
    comptime TOK_SKIPPED_BODY = Self(7)
    comptime ERROR = Self(8)
    comptime MISSING = Self(9)

    # --- Identifiers & literals (16..31) ---
    comptime TOK_IDENT = Self(16)
    comptime TOK_BACKTICK = Self(17)
    comptime TOK_INT = Self(18)
    comptime TOK_FLOAT = Self(19)
    comptime TOK_STRING = Self(20)
    comptime TOK_RAW_STRING = Self(21)
    comptime TOK_BYTES = Self(22)
    comptime TOK_FSTRING = Self(23)
    comptime TOK_TSTRING = Self(24)
    comptime TOK_TRIPLE_STRING = Self(25)

    # --- Single-character punctuators / operators / delimiters (32..63) ---
    comptime PERCENT = Self(32)  # %
    comptime AMP = Self(33)  # &
    comptime L_PAREN = Self(34)  # (
    comptime R_PAREN = Self(35)  # )
    comptime STAR = Self(36)  # *
    comptime PLUS = Self(37)  # +
    comptime COMMA = Self(38)  # ,
    comptime MINUS = Self(39)  # -
    comptime DOT = Self(40)  # .
    comptime SLASH = Self(41)  # /
    comptime COLON = Self(42)  # :
    comptime SEMI = Self(43)  # ;
    comptime LESS = Self(44)  # <
    comptime EQUAL = Self(45)  # =
    comptime GREATER = Self(46)  # >
    comptime AT = Self(47)  # @
    comptime L_BRACKET = Self(48)  # [
    comptime R_BRACKET = Self(49)  # ]
    comptime CARET = Self(50)  # ^
    comptime L_BRACE = Self(51)  # {
    comptime PIPE = Self(52)  # |
    comptime R_BRACE = Self(53)  # }
    comptime TILDE = Self(54)  # ~
    comptime BACKSLASH = Self(55)  # \

    # --- Multi-character punctuators / operators (64..95) ---
    comptime NEQ = Self(64)  # !=
    comptime PERCENT_EQ = Self(65)  # %=
    comptime AMP_EQ = Self(66)  # &=
    comptime STAR_STAR = Self(67)  # **
    comptime STAR_EQ = Self(68)  # *=
    comptime PLUS_EQ = Self(69)  # +=
    comptime MINUS_EQ = Self(70)  # -=
    comptime ARROW = Self(71)  # ->
    comptime SLASH_SLASH = Self(72)  # //
    comptime SLASH_EQ = Self(73)  # /=
    comptime COLON_EQ = Self(74)  # :=
    comptime LSHIFT = Self(75)  # <<
    comptime LEQ = Self(76)  # <=
    comptime NEQ_DIAMOND = Self(77)  # <>
    comptime EQ_EQ = Self(78)  # ==
    comptime GEQ = Self(79)  # >=
    comptime RSHIFT = Self(80)  # >>
    comptime AT_EQ = Self(81)  # @=
    comptime CARET_EQ = Self(82)  # ^=
    comptime PIPE_EQ = Self(83)  # |=
    comptime STAR_STAR_EQ = Self(84)  # **=
    comptime ELLIPSIS = Self(85)  # ...
    comptime SLASH_SLASH_EQ = Self(86)  # //=
    comptime LSHIFT_EQ = Self(87)  # <<=
    comptime RSHIFT_EQ = Self(88)  # >>=

    # --- Keywords: hard & Mojo 1.3.0 contextual/magic (96..191) ---
    comptime KW_UNDERSCORE = Self(96)  # _
    comptime KW_ALIAS = Self(97)
    comptime KW_AND = Self(98)
    comptime KW_AS = Self(99)  # as / __as
    comptime KW_ASSERT = Self(100)
    comptime KW_ASYNC = Self(101)  # async / __async
    comptime KW_AWAIT = Self(102)  # await / __await
    comptime KW_BORROWED = Self(103)
    comptime KW_BREAK = Self(104)
    comptime KW_CASE = Self(105)
    comptime KW_CLASS = Self(106)
    comptime KW_COMPTIME = Self(107)
    comptime KW_CONFORMS_TO = Self(108)
    comptime KW_CONTINUE = Self(109)
    comptime KW_DEF = Self(110)
    comptime KW_DEINIT = Self(111)
    comptime KW_DEL = Self(112)
    comptime KW_ELIF = Self(113)
    comptime KW_ELSE = Self(114)
    comptime KW_ENUM = Self(115)  # enum / __enum
    comptime KW_EXCEPT = Self(116)
    comptime KW_FALSE = Self(117)  # False
    comptime KW_FINALLY = Self(118)
    comptime KW_FN = Self(119)
    comptime KW_FOR = Self(120)
    comptime KW_FROM = Self(121)
    comptime KW_GLOBAL = Self(122)
    comptime KW_GUARD = Self(123)  # guard / __guard
    comptime KW_IF = Self(124)
    comptime KW_IMM = Self(125)
    comptime KW_IMPORT = Self(126)
    comptime KW_IN = Self(127)
    comptime KW_INOUT = Self(128)
    comptime KW_IS = Self(129)
    comptime KW_LAMBDA = Self(130)
    comptime KW_MATCH = Self(131)
    comptime KW_MUT = Self(132)
    comptime KW_NONE = Self(133)  # None
    comptime KW_NONLOCAL = Self(134)
    comptime KW_NOT = Self(135)
    comptime KW_OR = Self(136)
    comptime KW_ORIGIN_OF = Self(137)
    comptime KW_OUT = Self(138)
    comptime KW_OWNED = Self(139)
    comptime KW_PASS = Self(140)
    comptime KW_RAISE = Self(141)
    comptime KW_RAISES = Self(142)
    comptime KW_READ = Self(143)
    comptime KW_REF = Self(144)
    comptime KW_RETURN = Self(145)
    comptime KW_SELF_TYPE = Self(146)  # Self
    comptime KW_STRUCT = Self(147)
    comptime KW_TRAIT = Self(148)
    comptime KW_TRUE = Self(149)  # True
    comptime KW_TRY = Self(150)
    comptime KW_TYPE_OF = Self(151)
    comptime KW_UNION = Self(152)  # union / __union
    comptime KW_VAR = Self(153)
    comptime KW_WHERE = Self(154)
    comptime KW_WHILE = Self(155)
    comptime KW_WITH = Self(156)
    comptime KW_YIELD = Self(157)
    comptime KW_EXTENSION = Self(158)  # __extension
    comptime KW_GENERATOR_TYPE = Self(159)  # __generator_type
    comptime KW_GET_ADDRESS_AS_UNINIT_LVALUE = Self(160)
    comptime KW_GET_MVALUE_AS_LITREF = Self(161)
    comptime KW_GET_LITREF_AS_MVALUE = Self(162)
    comptime KW_GET_ADDRESS_AS_OWNED_VALUE = Self(163)
    comptime KW_MLIR_REGION = Self(164)  # __mlir_region
    comptime KW_FUNCTIONS_IN_MODULE = Self(165)
    comptime KW_GET_CURRENT_FUNCTION_NAME = Self(166)
    comptime KW_STRUCT_FIELD_REF = Self(167)
    comptime KW_IS_RUN_IN_COMPTIME_INTERPRETER = Self(168)
    comptime KW___MATCH = Self(169)

    # --- CST interior node kinds (200..255) ---
    comptime MODULE = Self(200)
    comptime DECL_FUNC = Self(201)
    comptime DECL_STRUCT = Self(202)
    comptime DECL_TRAIT = Self(203)
    comptime DECL_ENUM = Self(204)
    comptime DECL_UNION = Self(205)
    comptime DECL_EXTENSION = Self(206)
    comptime DECL_ALIAS = Self(207)
    comptime DECL_COMPTIME = Self(208)
    comptime DECL_VAR = Self(209)
    comptime IMPORT_STMT = Self(210)
    comptime COMPOUND_STMT = Self(211)
    comptime HEADER = Self(212)
    comptime BLOCK = Self(213)
    comptime STMT_LINE = Self(214)
    comptime TRIVIA_GROUP = Self(215)
    comptime DECORATOR = Self(216)
    comptime PARAM_LIST = Self(217)
    comptime ARG_LIST = Self(218)
    comptime SUBSCRIPT_LIST = Self(219)
    comptime ATTR_EXPR = Self(220)
    comptime CALL_EXPR = Self(221)
    comptime ERROR_NODE = Self(222)
    comptime MISSING_NODE = Self(223)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def __hash__[H: Hasher](self, mut hasher: H):
        self.value.__hash__(hasher)

    @always_inline
    def is_node(self) -> Bool:
        return self.value >= 200

    @always_inline
    def is_token(self) -> Bool:
        return self.value < 200

    @always_inline
    def is_trivia(self) -> Bool:
        return (
            self.value == Self.TOK_WS.value
            or self.value == Self.TOK_NEWLINE.value
            or self.value == Self.TOK_CONTINUATION.value
            or self.value == Self.TOK_COMMENT.value
        )

    @always_inline
    def is_literal(self) -> Bool:
        return (
            self.value >= Self.TOK_INT.value
            and self.value <= Self.TOK_TRIPLE_STRING.value
        )

    @always_inline
    def is_string_literal(self) -> Bool:
        return (
            self.value >= Self.TOK_STRING.value
            and self.value <= Self.TOK_TRIPLE_STRING.value
        )

    @always_inline
    def is_keyword(self) -> Bool:
        return self.value >= 96 and self.value < 192

    @always_inline
    def is_soft_keyword(self) -> Bool:
        return (
            self.value == Self.KW_ALIAS.value
            or self.value == Self.KW_BORROWED.value
            or self.value == Self.KW_DEINIT.value
            or self.value == Self.KW_IMM.value
            or self.value == Self.KW_INOUT.value
            or self.value == Self.KW_MUT.value
            or self.value == Self.KW_OUT.value
            or self.value == Self.KW_OWNED.value
            or self.value == Self.KW_RAISES.value
            or self.value == Self.KW_READ.value
            or self.value == Self.KW_WHERE.value
        )

    @always_inline
    def is_ident_like(self) -> Bool:
        return (
            self.value == Self.TOK_IDENT.value
            or self.value == Self.TOK_BACKTICK.value
            or self.is_soft_keyword()
        )

    @always_inline
    def is_decl_node(self) -> Bool:
        return (
            self.value >= Self.DECL_FUNC.value
            and self.value <= Self.DECL_VAR.value
        )

    @always_inline
    def is_type_decl_node(self) -> Bool:
        return (
            self.value >= Self.DECL_STRUCT.value
            and self.value <= Self.DECL_EXTENSION.value
        )

    @always_inline
    def is_punct(self) -> Bool:
        return self.value >= 32 and self.value < 96

    @always_inline
    def is_open_delim(self) -> Bool:
        return (
            self.value == Self.L_PAREN.value
            or self.value == Self.L_BRACKET.value
            or self.value == Self.L_BRACE.value
        )

    @always_inline
    def is_close_delim(self) -> Bool:
        return (
            self.value == Self.R_PAREN.value
            or self.value == Self.R_BRACKET.value
            or self.value == Self.R_BRACE.value
        )

    def write_to[W: Writer](self, mut writer: W):
        writer.write(self.name())

    def name(self) -> String:
        if self == Self.TOK_EOF:
            return "TOK_EOF"
        if self == Self.TOK_WS:
            return "TOK_WS"
        if self == Self.TOK_NEWLINE:
            return "TOK_NEWLINE"
        if self == Self.TOK_CONTINUATION:
            return "TOK_CONTINUATION"
        if self == Self.TOK_COMMENT:
            return "TOK_COMMENT"
        if self == Self.TOK_INDENT:
            return "TOK_INDENT"
        if self == Self.TOK_DEDENT:
            return "TOK_DEDENT"
        if self == Self.TOK_SKIPPED_BODY:
            return "TOK_SKIPPED_BODY"
        if self == Self.ERROR:
            return "ERROR"
        if self == Self.MISSING:
            return "MISSING"
        if self == Self.TOK_IDENT:
            return "TOK_IDENT"
        if self == Self.TOK_BACKTICK:
            return "TOK_BACKTICK"
        if self == Self.TOK_INT:
            return "TOK_INT"
        if self == Self.TOK_FLOAT:
            return "TOK_FLOAT"
        if self == Self.TOK_STRING:
            return "TOK_STRING"
        if self == Self.TOK_RAW_STRING:
            return "TOK_RAW_STRING"
        if self == Self.TOK_BYTES:
            return "TOK_BYTES"
        if self == Self.TOK_FSTRING:
            return "TOK_FSTRING"
        if self == Self.TOK_TSTRING:
            return "TOK_TSTRING"
        if self == Self.TOK_TRIPLE_STRING:
            return "TOK_TRIPLE_STRING"
        if self == Self.MODULE:
            return "MODULE"
        if self == Self.DECL_FUNC:
            return "DECL_FUNC"
        if self == Self.DECL_STRUCT:
            return "DECL_STRUCT"
        if self == Self.DECL_TRAIT:
            return "DECL_TRAIT"
        if self == Self.DECL_ENUM:
            return "DECL_ENUM"
        if self == Self.DECL_UNION:
            return "DECL_UNION"
        if self == Self.DECL_EXTENSION:
            return "DECL_EXTENSION"
        if self == Self.DECL_ALIAS:
            return "DECL_ALIAS"
        if self == Self.DECL_COMPTIME:
            return "DECL_COMPTIME"
        if self == Self.DECL_VAR:
            return "DECL_VAR"
        if self == Self.IMPORT_STMT:
            return "IMPORT_STMT"
        if self == Self.COMPOUND_STMT:
            return "COMPOUND_STMT"
        if self == Self.HEADER:
            return "HEADER"
        if self == Self.BLOCK:
            return "BLOCK"
        if self == Self.STMT_LINE:
            return "STMT_LINE"
        if self == Self.TRIVIA_GROUP:
            return "TRIVIA_GROUP"
        if self == Self.DECORATOR:
            return "DECORATOR"
        if self == Self.PARAM_LIST:
            return "PARAM_LIST"
        if self == Self.ARG_LIST:
            return "ARG_LIST"
        if self == Self.SUBSCRIPT_LIST:
            return "SUBSCRIPT_LIST"
        if self == Self.ATTR_EXPR:
            return "ATTR_EXPR"
        if self == Self.CALL_EXPR:
            return "CALL_EXPR"
        if self == Self.ERROR_NODE:
            return "ERROR_NODE"
        if self == Self.MISSING_NODE:
            return "MISSING_NODE"
        return String(t"SyntaxKind({self.value})")


@always_inline
def _span_eq_kw(
    bytes: Span[UInt8, _], start: Int, end: Int, kw: StaticString
) -> Bool:
    var kbs = kw.as_bytes()
    if end - start != len(kbs):
        return False
    for i in range(len(kbs)):
        if bytes[start + i] != kbs[i]:
            return False
    return True


def lookup_keyword(bytes: Span[UInt8, _], start: Int, end: Int) -> SyntaxKind:
    """Map an identifier byte slice to its exact Mojo 1.3.0 SyntaxKind (or TOK_IDENT)."""
    var n = end - start
    if n == 0 or n > 32:
        return SyntaxKind.TOK_IDENT
    var b0 = bytes[start]

    if b0 == UInt8(ord("_")):
        if n == 1:
            return SyntaxKind.KW_UNDERSCORE
        if _span_eq_kw(bytes, start, end, "__async"):
            return SyntaxKind.KW_ASYNC
        if _span_eq_kw(bytes, start, end, "__await"):
            return SyntaxKind.KW_AWAIT
        if _span_eq_kw(bytes, start, end, "__extension"):
            return SyntaxKind.KW_EXTENSION
        if _span_eq_kw(bytes, start, end, "__generator_type"):
            return SyntaxKind.KW_GENERATOR_TYPE
        if _span_eq_kw(bytes, start, end, "__get_address_as_uninit_lvalue"):
            return SyntaxKind.KW_GET_ADDRESS_AS_UNINIT_LVALUE
        if _span_eq_kw(bytes, start, end, "__get_mvalue_as_litref"):
            return SyntaxKind.KW_GET_MVALUE_AS_LITREF
        if _span_eq_kw(bytes, start, end, "__get_litref_as_mvalue"):
            return SyntaxKind.KW_GET_LITREF_AS_MVALUE
        if _span_eq_kw(bytes, start, end, "__get_address_as_owned_value"):
            return SyntaxKind.KW_GET_ADDRESS_AS_OWNED_VALUE
        if _span_eq_kw(bytes, start, end, "__guard"):
            return SyntaxKind.KW_GUARD
        if _span_eq_kw(bytes, start, end, "__as"):
            return SyntaxKind.KW_AS
        if _span_eq_kw(bytes, start, end, "__mlir_region"):
            return SyntaxKind.KW_MLIR_REGION
        if _span_eq_kw(bytes, start, end, "__functions_in_module"):
            return SyntaxKind.KW_FUNCTIONS_IN_MODULE
        if _span_eq_kw(bytes, start, end, "__get_current_function_name"):
            return SyntaxKind.KW_GET_CURRENT_FUNCTION_NAME
        if _span_eq_kw(bytes, start, end, "__struct_field_ref"):
            return SyntaxKind.KW_STRUCT_FIELD_REF
        if _span_eq_kw(bytes, start, end, "__is_run_in_comptime_interpreter"):
            return SyntaxKind.KW_IS_RUN_IN_COMPTIME_INTERPRETER
        if _span_eq_kw(bytes, start, end, "__match"):
            return SyntaxKind.KW___MATCH
        if _span_eq_kw(bytes, start, end, "__enum"):
            return SyntaxKind.KW_ENUM
        if _span_eq_kw(bytes, start, end, "__union"):
            return SyntaxKind.KW_UNION
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("a")):
        if _span_eq_kw(bytes, start, end, "alias"):
            return SyntaxKind.KW_ALIAS
        if _span_eq_kw(bytes, start, end, "and"):
            return SyntaxKind.KW_AND
        if _span_eq_kw(bytes, start, end, "as"):
            return SyntaxKind.KW_AS
        if _span_eq_kw(bytes, start, end, "assert"):
            return SyntaxKind.KW_ASSERT
        if _span_eq_kw(bytes, start, end, "async"):
            return SyntaxKind.KW_ASYNC
        if _span_eq_kw(bytes, start, end, "await"):
            return SyntaxKind.KW_AWAIT
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("b")):
        if _span_eq_kw(bytes, start, end, "borrowed"):
            return SyntaxKind.KW_BORROWED
        if _span_eq_kw(bytes, start, end, "break"):
            return SyntaxKind.KW_BREAK
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("c")):
        if _span_eq_kw(bytes, start, end, "case"):
            return SyntaxKind.KW_CASE
        if _span_eq_kw(bytes, start, end, "class"):
            return SyntaxKind.KW_CLASS
        if _span_eq_kw(bytes, start, end, "comptime"):
            return SyntaxKind.KW_COMPTIME
        if _span_eq_kw(bytes, start, end, "conforms_to"):
            return SyntaxKind.KW_CONFORMS_TO
        if _span_eq_kw(bytes, start, end, "continue"):
            return SyntaxKind.KW_CONTINUE
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("d")):
        if _span_eq_kw(bytes, start, end, "def"):
            return SyntaxKind.KW_DEF
        if _span_eq_kw(bytes, start, end, "deinit"):
            return SyntaxKind.KW_DEINIT
        if _span_eq_kw(bytes, start, end, "del"):
            return SyntaxKind.KW_DEL
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("e")):
        if _span_eq_kw(bytes, start, end, "elif"):
            return SyntaxKind.KW_ELIF
        if _span_eq_kw(bytes, start, end, "else"):
            return SyntaxKind.KW_ELSE
        if _span_eq_kw(bytes, start, end, "enum"):
            return SyntaxKind.KW_ENUM
        if _span_eq_kw(bytes, start, end, "except"):
            return SyntaxKind.KW_EXCEPT
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("f")):
        if _span_eq_kw(bytes, start, end, "finally"):
            return SyntaxKind.KW_FINALLY
        if _span_eq_kw(bytes, start, end, "fn"):
            return SyntaxKind.KW_FN
        if _span_eq_kw(bytes, start, end, "for"):
            return SyntaxKind.KW_FOR
        if _span_eq_kw(bytes, start, end, "from"):
            return SyntaxKind.KW_FROM
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("F")):
        if _span_eq_kw(bytes, start, end, "False"):
            return SyntaxKind.KW_FALSE
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("g")):
        if _span_eq_kw(bytes, start, end, "global"):
            return SyntaxKind.KW_GLOBAL
        if _span_eq_kw(bytes, start, end, "guard"):
            return SyntaxKind.KW_GUARD
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("i")):
        if _span_eq_kw(bytes, start, end, "if"):
            return SyntaxKind.KW_IF
        if _span_eq_kw(bytes, start, end, "imm"):
            return SyntaxKind.KW_IMM
        if _span_eq_kw(bytes, start, end, "import"):
            return SyntaxKind.KW_IMPORT
        if _span_eq_kw(bytes, start, end, "in"):
            return SyntaxKind.KW_IN
        if _span_eq_kw(bytes, start, end, "inout"):
            return SyntaxKind.KW_INOUT
        if _span_eq_kw(bytes, start, end, "is"):
            return SyntaxKind.KW_IS
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("l")):
        if _span_eq_kw(bytes, start, end, "lambda"):
            return SyntaxKind.KW_LAMBDA
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("m")):
        if _span_eq_kw(bytes, start, end, "match"):
            return SyntaxKind.KW_MATCH
        if _span_eq_kw(bytes, start, end, "mut"):
            return SyntaxKind.KW_MUT
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("n")):
        if _span_eq_kw(bytes, start, end, "nonlocal"):
            return SyntaxKind.KW_NONLOCAL
        if _span_eq_kw(bytes, start, end, "not"):
            return SyntaxKind.KW_NOT
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("N")):
        if _span_eq_kw(bytes, start, end, "None"):
            return SyntaxKind.KW_NONE
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("o")):
        if _span_eq_kw(bytes, start, end, "or"):
            return SyntaxKind.KW_OR
        if _span_eq_kw(bytes, start, end, "origin_of"):
            return SyntaxKind.KW_ORIGIN_OF
        if _span_eq_kw(bytes, start, end, "out"):
            return SyntaxKind.KW_OUT
        if _span_eq_kw(bytes, start, end, "owned"):
            return SyntaxKind.KW_OWNED
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("p")):
        if _span_eq_kw(bytes, start, end, "pass"):
            return SyntaxKind.KW_PASS
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("r")):
        if _span_eq_kw(bytes, start, end, "raise"):
            return SyntaxKind.KW_RAISE
        if _span_eq_kw(bytes, start, end, "raises"):
            return SyntaxKind.KW_RAISES
        if _span_eq_kw(bytes, start, end, "read"):
            return SyntaxKind.KW_READ
        if _span_eq_kw(bytes, start, end, "ref"):
            return SyntaxKind.KW_REF
        if _span_eq_kw(bytes, start, end, "return"):
            return SyntaxKind.KW_RETURN
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("s")):
        if _span_eq_kw(bytes, start, end, "struct"):
            return SyntaxKind.KW_STRUCT
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("S")):
        if _span_eq_kw(bytes, start, end, "Self"):
            return SyntaxKind.KW_SELF_TYPE
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("t")):
        if _span_eq_kw(bytes, start, end, "trait"):
            return SyntaxKind.KW_TRAIT
        if _span_eq_kw(bytes, start, end, "try"):
            return SyntaxKind.KW_TRY
        if _span_eq_kw(bytes, start, end, "type_of"):
            return SyntaxKind.KW_TYPE_OF
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("T")):
        if _span_eq_kw(bytes, start, end, "True"):
            return SyntaxKind.KW_TRUE
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("u")):
        if _span_eq_kw(bytes, start, end, "union"):
            return SyntaxKind.KW_UNION
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("v")):
        if _span_eq_kw(bytes, start, end, "var"):
            return SyntaxKind.KW_VAR
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("w")):
        if _span_eq_kw(bytes, start, end, "where"):
            return SyntaxKind.KW_WHERE
        if _span_eq_kw(bytes, start, end, "while"):
            return SyntaxKind.KW_WHILE
        if _span_eq_kw(bytes, start, end, "with"):
            return SyntaxKind.KW_WITH
        return SyntaxKind.TOK_IDENT

    if b0 == UInt8(ord("y")):
        if _span_eq_kw(bytes, start, end, "yield"):
            return SyntaxKind.KW_YIELD
        return SyntaxKind.TOK_IDENT

    return SyntaxKind.TOK_IDENT
