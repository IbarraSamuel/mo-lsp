"""Full Mojo 1.3.* span-preserving recursive-descent and Pratt parser."""

from std.collections import List
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.ids import DiagId, ExprId, FileId, FileSpan, SliceSpan, StmtId
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from .ast import (
    AstAccessSpec,
    AstArgConvention,
    AstArgUnpackStyle,
    AstBinaryOp,
    AstCallArg,
    AstCaptureConv,
    AstCaptureItem,
    AstChainedCmpOp,
    AstCompClause,
    AstComptimeDecl,
    AstCondClause,
    AstConformanceSpec,
    AstConstraint,
    AstDefDecl,
    AstDictEntry,
    AstExceptClause,
    AstFnSignature,
    AstIfArm,
    AstImportItem,
    AstInterpPart,
    AstMagicKind,
    AstMatchCase,
    AstParamSpec,
    AstPassingKind,
    AstTypeDecl,
    AstTypeDeclKind,
    AstUnaryOp,
    AstWithItem,
    AttrSpanMeta,
    CallDelimMeta,
    ExceptClauseKind,
    ExprKind,
    FileAstArena,
    LocalSpan,
    StmtKind,
)
from .lexer import lex_subrange
from .tokens import Token, TokenKind, TokenStream


enum _ScopeCtx(Equatable, Hashable, ImplicitlyCopyable):
    case module_scope
    case fn_scope
    case struct_scope
    case enum_union_scope
    case trait_scope
    case extension_scope


# Pratt operator precedence levels (matching MojoParser Precedence enum)
comptime PREC_INVALID: Int = 0
comptime PREC_UNPACK: Int = 1
comptime PREC_ASSIGN_EXPR: Int = 2
comptime PREC_AS_PAT: Int = 3
comptime PREC_IF_ELSE: Int = 4
comptime PREC_BOOL_OR: Int = 5
comptime PREC_BOOL_AND: Int = 6
comptime PREC_BOOL_NOT: Int = 7
comptime PREC_COMPARISON: Int = 8
comptime PREC_VAR_REF_PAT: Int = 9
comptime PREC_OR: Int = 10
comptime PREC_XOR: Int = 11
comptime PREC_AND: Int = 12
comptime PREC_SHIFT: Int = 13
comptime PREC_SUM: Int = 14
comptime PREC_TERM: Int = 15
comptime PREC_FACTOR: Int = 16
comptime PREC_POWER: Int = 17
comptime PREC_AWAIT: Int = 18
comptime PREC_PRIMARY: Int = 19


def _is_primary_expr_start(kind: TokenKind) -> Bool:
    match kind:
        case (
            .plus
            | .minus
            | .tilde
            | .star
            | .kw_await
            | .kw_not
            | .kw_var
            | .kw_ref
            | .equal_equal
            | .kw_comptime
            | .identifier
            | .escaped_identifier
            | .int_lit
            | .float_lit
            | .string_lit
            | .t_string_lit
            | .f_string_lit
            | .kw_false
            | .kw_true
            | .kw_self_type
            | .kw_underscore
            | .kw_none
            | .dot_dot_dot
            | .dot
            | .l_paren
            | .l_square
            | .l_brace
            | .kw_async
            | .kw_def
            | .kw_fn
            | .kw_lambda
            | .kw_generator_type
            | .kw_get_mvalue_as_litref
            | .kw_get_litref_as_mvalue
            | .kw_get_address_as_owned_value
            | .kw_get_address_as_uninit_lvalue
            | .kw_conforms_to
            | .kw_origin_of
            | .kw_type_of
            | .kw_functions_in_module
            | .kw_get_current_function_name
            | .kw_struct_field_ref
            | .kw_is_run_in_comptime_interpreter
        ):
            return True
        case _:
            return False


def _is_soft_effect_kw(s: StringSpan[_]) -> Bool:
    return (
        s == "raises"
        or s == "capturing"
        or s == "escaping"
        or s == "thin"
        or s == "register_passable"
        or s == "abi"
        or s == "where"
        or s == "__accesses"
    )


def _is_soft_convention_name(s: StringSpan[_]) -> Bool:
    return s == "out" or s == "mut" or s == "imm" or s == "read"


def _is_augmented_assign(kind: TokenKind) -> Optional[AstBinaryOp]:
    match kind:
        case .plus_equal:
            return AstBinaryOp.aug_add
        case .minus_equal:
            return AstBinaryOp.aug_sub
        case .star_equal:
            return AstBinaryOp.aug_mul
        case .at_equal:
            return AstBinaryOp.aug_matmul
        case .slash_equal:
            return AstBinaryOp.aug_true_div
        case .slash_slash_equal:
            return AstBinaryOp.aug_floor_div
        case .percent_equal:
            return AstBinaryOp.aug_mod
        case .star_star_equal:
            return AstBinaryOp.aug_pow
        case .pipe_equal:
            return AstBinaryOp.aug_bit_or
        case .caret_equal:
            return AstBinaryOp.aug_bit_xor
        case .amp_equal:
            return AstBinaryOp.aug_bit_and
        case .less_less_equal:
            return AstBinaryOp.aug_lshift
        case .right_right_equal:
            return AstBinaryOp.aug_rshift
        case _:
            return None


def _is_magic_kw(kind: TokenKind) -> Optional[AstMagicKind]:
    match kind:
        case .kw_origin_of:
            return AstMagicKind.magic_origin_of
        case .kw_type_of:
            return AstMagicKind.magic_type_of
        case .kw_conforms_to:
            return AstMagicKind.magic_conforms_to
        case .kw_get_mvalue_as_litref:
            return AstMagicKind.get_mvalue_as_litref
        case .kw_get_litref_as_mvalue:
            return AstMagicKind.get_litref_as_mvalue
        case .kw_get_address_as_uninit_lvalue:
            return AstMagicKind.get_address_as_uninit_lvalue
        case .kw_get_address_as_owned_value:
            return AstMagicKind.get_address_as_owned_value
        case .kw_functions_in_module:
            return AstMagicKind.functions_in_module
        case .kw_get_current_function_name:
            return AstMagicKind.get_current_function_name
        case .kw_struct_field_ref:
            return AstMagicKind.struct_field_ref
        case .kw_is_run_in_comptime_interpreter:
            return AstMagicKind.is_run_in_comptime_interpreter
        case _:
            return None


def _is_eol_byte(b: UInt8) -> Bool:
    return (
        b == UInt8(ord("\n")) or b == UInt8(ord("\r")) or b == 0x0B or b == 0x0C
    )


def _is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord("'")) or b == UInt8(ord('"'))


def _match_prefix(b: UInt8, lower: UInt8) -> Bool:
    return b == lower or b == (lower - 32)


def _is_triple_at(
    bytes: Span[UInt8, _], pos: Int, end: Int, quote: UInt8
) -> Bool:
    return (
        pos + 2 < end
        and bytes[pos] == quote
        and bytes[pos + 1] == quote
        and bytes[pos + 2] == quote
    )


def _skip_plain_str_in_interp(
    bytes: Span[UInt8, _], mut p: Int, end: Int, quote: UInt8, is_triple: Bool
) -> Int:
    while p < end:
        var b = bytes[p]
        if b == UInt8(ord("\\")):
            p += 1
            if p < end:
                if (
                    bytes[p] == UInt8(ord("\r"))
                    and p + 1 < end
                    and bytes[p + 1] == UInt8(ord("\n"))
                ):
                    p += 2
                else:
                    p += 1
            continue
        if b == quote:
            if not is_triple:
                return p + 1
            if _is_triple_at(bytes, p, end, quote):
                return p + 3
            p += 1
            continue
        if not is_triple and (b == UInt8(ord("\n")) or b == UInt8(ord("\r"))):
            return p
        p += 1
    return p


def _skip_nested_interp_str(
    bytes: Span[UInt8, _], mut p: Int, end: Int, quote: UInt8, is_triple: Bool
) -> Int:
    while p < end:
        var b = bytes[p]
        if b == UInt8(ord("{")):
            if p + 1 < end and bytes[p + 1] == UInt8(ord("{")):
                p += 2
                continue
            p = _find_matching_rbrace(bytes, p, end, is_triple)
            continue
        if b == UInt8(ord("}")):
            if p + 1 < end and bytes[p + 1] == UInt8(ord("}")):
                p += 2
                continue
            p += 1
            continue
        if b == UInt8(ord("\\")):
            if p + 1 < end and (
                bytes[p + 1] == UInt8(ord("{"))
                or bytes[p + 1] == UInt8(ord("}"))
            ):
                p += 1
                continue
            p += 1
            if p < end:
                p += 1
            continue
        if b == quote:
            if not is_triple:
                return p + 1
            if _is_triple_at(bytes, p, end, quote):
                return p + 3
            p += 1
            continue
        p += 1
    return p


def _find_matching_rbrace(
    bytes: Span[UInt8, _], lbrace_pos: Int, end: Int, is_triple: Bool
) -> Int:
    """Given `bytes[lbrace_pos] == '{'`, return index just past matching `}`."""
    var p = lbrace_pos + 1
    var depth = 1
    var paren_depth = 0
    var in_format_spec = False
    while p < end and depth > 0:
        var b = bytes[p]
        if b == UInt8(ord("{")):
            depth += 1
            p += 1
        elif b == UInt8(ord("}")):
            depth -= 1
            if depth == 0:
                return p + 1
            p += 1
        elif b == UInt8(ord("(")) or b == UInt8(ord("[")):
            paren_depth += 1
            p += 1
        elif b == UInt8(ord(")")) or b == UInt8(ord("]")):
            if paren_depth > 0:
                paren_depth -= 1
            p += 1
        elif (
            depth == 1
            and paren_depth == 0
            and not in_format_spec
            and b == UInt8(ord(":"))
            and not (p + 1 < end and bytes[p + 1] == UInt8(ord("=")))
        ):
            in_format_spec = True
            p += 1
        elif is_triple and not in_format_spec and b == UInt8(ord("#")):
            while (
                p < end
                and bytes[p] != UInt8(ord("\n"))
                and bytes[p] != UInt8(ord("\r"))
                and bytes[p] != 0x0B
                and bytes[p] != 0x0C
            ):
                p += 1
        elif b == UInt8(ord("\\")):
            p += 1
            if p < end:
                p += 1
        elif _is_quote(b):
            var is_tr = _is_triple_at(bytes, p, end, b)
            p += 3 if is_tr else 1
            p = _skip_plain_str_in_interp(bytes, p, end, b, is_tr)
        elif (
            p + 1 < end
            and _is_quote(bytes[p + 1])
            and (
                _match_prefix(b, UInt8(ord("r")))
                or _match_prefix(b, UInt8(ord("b")))
                or _match_prefix(b, UInt8(ord("t")))
                or _match_prefix(b, UInt8(ord("f")))
            )
        ):
            var q = bytes[p + 1]
            var is_tr = _is_triple_at(bytes, p + 1, end, q)
            var is_interp = _match_prefix(b, UInt8(ord("t"))) or _match_prefix(
                b, UInt8(ord("f"))
            )
            p += 1 + (3 if is_tr else 1)
            if is_interp:
                p = _skip_nested_interp_str(bytes, p, end, q, is_tr)
            else:
                p = _skip_plain_str_in_interp(bytes, p, end, q, is_tr)
        elif (
            p + 2 < end
            and _is_quote(bytes[p + 2])
            and (
                (
                    _match_prefix(b, UInt8(ord("r")))
                    and _match_prefix(bytes[p + 1], UInt8(ord("t")))
                )
                or (
                    _match_prefix(b, UInt8(ord("t")))
                    and _match_prefix(bytes[p + 1], UInt8(ord("r")))
                )
                or (
                    _match_prefix(b, UInt8(ord("r")))
                    and _match_prefix(bytes[p + 1], UInt8(ord("b")))
                )
                or (
                    _match_prefix(b, UInt8(ord("b")))
                    and _match_prefix(bytes[p + 1], UInt8(ord("r")))
                )
                or (
                    _match_prefix(b, UInt8(ord("r")))
                    and _match_prefix(bytes[p + 1], UInt8(ord("f")))
                )
                or (
                    _match_prefix(b, UInt8(ord("f")))
                    and _match_prefix(bytes[p + 1], UInt8(ord("r")))
                )
            )
        ):
            var q = bytes[p + 2]
            var is_tr = _is_triple_at(bytes, p + 2, end, q)
            var is_interp = (
                _match_prefix(b, UInt8(ord("t")))
                or _match_prefix(bytes[p + 1], UInt8(ord("t")))
                or _match_prefix(b, UInt8(ord("f")))
                or _match_prefix(bytes[p + 1], UInt8(ord("f")))
            )
            p += 2 + (3 if is_tr else 1)
            if is_interp:
                p = _skip_nested_interp_str(bytes, p, end, q, is_tr)
            else:
                p = _skip_plain_str_in_interp(bytes, p, end, q, is_tr)
        else:
            p += 1
    return p


comptime MAX_PARSE_EXPR_DEPTH: Int = 1000
comptime MAX_PARSE_STMT_DEPTH: Int = 256


struct _Parser[origin: ImmOrigin](Movable):
    var streams: List[TokenStream]
    var pos: Int
    var source: StringSpan[Self.origin]
    var scope_stack: List[_ScopeCtx]
    var arena: FileAstArena
    var expr_depth: Int
    var stmt_depth: Int
    var max_expr_depth: Int
    var depth_diag_id: DiagId
    var cancel: CancelToken

    def __init__(
        out self,
        var stream: TokenStream,
        source: StringSpan[Self.origin],
        max_expr_depth: Int = MAX_PARSE_EXPR_DEPTH,
        cancel: CancelToken = CancelToken.none(),
    ):
        var fid = stream.file_id
        var lex_cancelled = stream.was_cancelled
        self.streams = List[TokenStream]()
        self.streams.append(stream^)
        self.pos = 0
        self.source = source
        self.scope_stack = List[_ScopeCtx]()
        self.scope_stack.append(_ScopeCtx.module_scope)
        self.arena = FileAstArena(fid)
        self.arena.cancelled = lex_cancelled
        self.expr_depth = 0
        self.stmt_depth = 0
        self.max_expr_depth = (
            max_expr_depth if max_expr_depth > 0 else MAX_PARSE_EXPR_DEPTH
        )
        self.depth_diag_id = DiagId.INVALID
        self.cancel = cancel

    def take_arena(deinit self) -> FileAstArena:
        return self.arena^

    def _cur_scope(self) -> _ScopeCtx:
        return self.scope_stack[len(self.scope_stack) - 1]

    def _peek(
        self, offset: Int = 0
    ) -> Token __accesses(imm self.streams, imm self.pos):
        ref toks = self.streams[len(self.streams) - 1].tokens
        var idx = self.pos + offset
        var n = len(toks)
        if idx < 0:
            return toks[0]
        if idx >= n:
            return toks[n - 1]
        return toks[idx]

    def _advance(mut self) -> Token:
        var tok = self._peek()
        var n = len(self.streams[len(self.streams) - 1].tokens)
        if self.pos < n - 1:
            self.pos += 1
        return tok

    def _at_end(self) -> Bool:
        return self._peek().kind == TokenKind.eof

    def _is_in_stmt(self) -> Bool:
        var k = self._peek().kind
        return (
            k != TokenKind.eof
            and k != TokenKind.newline
            and k != TokenKind.dedent
        )

    def _is_compound_comptime_start(self) -> Bool:
        if self._peek().kind != TokenKind.kw_comptime:
            return False
        var nxt = self._peek(1).kind
        return (
            nxt == TokenKind.kw_if
            or nxt == TokenKind.kw_for
            or nxt == TokenKind.kw_match
            or nxt == TokenKind.kw___match
            or nxt == TokenKind.kw_guard
        )

    def _is_plain_string_lit(
        self, eid: ExprId
    ) -> Bool __accesses(imm self.arena.exprs):
        if case .string_lit(_, is_bytes) = self.arena.expr_kind(eid):
            return not is_bytes
        return False

    def _extract_where_paren_tuple(
        mut self, parsed: ExprId, mut diag: DiagnosticEngine
    ) -> Tuple[ExprId, ExprId]:
        if case .paren(inner) = self.arena.get_expr(parsed).kind:
            var inner_sp = self.arena.expr_span(inner)
            if case .tuple_lit(tup_slice) = self.arena.get_expr(inner).kind:
                if tup_slice.count != 2:
                    _ = self._emit_error(
                        diag,
                        inner_sp,
                        "E-PARSE-WHERE-TUPLE",
                        (
                            "a 'where' clause takes a condition and an optional"
                            " message: 'where (condition, \"message\")'"
                        ),
                    )
                    return (parsed, ExprId.INVALID)
                var elems = self.arena.view_expr_ids(tup_slice)
                if not self._is_plain_string_lit(elems[1]):
                    _ = self._emit_error(
                        diag,
                        self.arena.expr_span(elems[1]),
                        "E-PARSE-WHERE-MSG",
                        (
                            "the message in a 'where' clause must be a string"
                            " literal"
                        ),
                    )
                    return (elems[0], ExprId.INVALID)
                return (elems[0], elems[1])
        return (parsed, ExprId.INVALID)

    def _is_dotted_decl_ref(self, eid: ExprId) -> Bool:
        var cur = eid
        while True:
            match self.arena.get_expr(cur).kind:
                case .decl_ref(_, _):
                    return True
                case .attr_ref(base, _, _):
                    cur = base
                case _:
                    return False

    def _is_valid_decorator_expr(self, dec_id: ExprId) -> Bool:
        var kind = self.arena.get_expr(dec_id).kind
        if case .decl_ref(_, _) = kind:
            return True
        if case .call(callee, _) = kind:
            return self._is_dotted_decl_ref(callee)
        return False

    def _unpack_decorator(
        self, dec_id: ExprId, interner: StringInterner
    ) -> Tuple[String, Bool, SliceSpan]:
        var kind = self.arena.get_expr(dec_id).kind
        if case .decl_ref(sym, _) = kind:
            return (interner.resolve(sym), False, SliceSpan.EMPTY)
        if case .call(callee, args_span) = kind:
            if case .decl_ref(sym, _) = self.arena.get_expr(callee).kind:
                return (interner.resolve(sym), True, args_span)
        return (String(""), False, SliceSpan.EMPTY)

    def _validate_deprecated_decorator(
        mut self,
        dec_sp: FileSpan,
        is_call: Bool,
        args_span: SliceSpan,
        interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) __accesses(
        imm self.streams,
        imm self.pos,
        mut self.arena.has_errors,
        imm self.arena.exprs,
        imm self.arena._call_arg_pool,
    ):
        if not is_call:
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "@deprecated requires a reason message or a replacement"
                    " symbol (with 'use')"
                ),
            )
            return
        if args_span.count != 1:
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "@deprecated accepts either a reason message or a"
                    " replacement symbol (with 'use')"
                ),
            )
            return
        var arg = self.arena.view_call_args(args_span)[0]
        if arg.unpack_style == AstArgUnpackStyle.positional:
            if not self._is_plain_string_lit(arg.value):
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(arg.value),
                    "E-PARSE-INVALID-DECORATOR",
                    "'reason' argument must be a string literal",
                )
            return
        if (
            arg.unpack_style == AstArgUnpackStyle.keyword
            and arg.keyword_sym != 0
        ):
            var kw_name = interner.resolve(arg.keyword_sym)
            if kw_name == "reason":
                if not self._is_plain_string_lit(arg.value):
                    _ = self._emit_error(
                        diag,
                        self.arena.expr_span(arg.value),
                        "E-PARSE-INVALID-DECORATOR",
                        "'reason' argument must be a string literal",
                    )
                return
            if kw_name == "use":
                if case .decl_ref(_, _) = self.arena.expr_kind(arg.value):
                    return
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(arg.value),
                    "E-PARSE-INVALID-DECORATOR",
                    "'use' must reference a symbol",
                )
                return
        _ = self._emit_error(
            diag,
            dec_sp,
            "E-PARSE-INVALID-DECORATOR",
            (
                "deprecated must specify either a message or a symbol (with"
                " the 'use' argument)"
            ),
        )

    def _validate_stable_decl_decorator(
        mut self,
        dec_sp: FileSpan,
        is_call: Bool,
        args_span: SliceSpan,
        interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) __accesses(
        imm self.streams,
        imm self.pos,
        mut self.arena.has_errors,
        imm self.arena.exprs,
        imm self.arena._call_arg_pool,
    ):
        if not is_call:
            return
        if args_span.count != 1:
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "@stable accepts only one argument, either 'since' or"
                    " 'recursive'"
                ),
            )
            return
        var arg = self.arena.view_call_args(args_span)[0]
        if (
            arg.unpack_style != AstArgUnpackStyle.keyword
            or arg.keyword_sym == 0
        ):
            _ = self._emit_error(
                diag,
                self.arena.expr_span(arg.value),
                "E-PARSE-INVALID-DECORATOR",
                (
                    "@stable requires a keyword argument ('since' or"
                    " 'recursive'), not a positional argument"
                ),
            )
            return
        var kw_name = interner.resolve(arg.keyword_sym)
        if kw_name == "since":
            if not self._is_plain_string_lit(arg.value):
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(arg.value),
                    "E-PARSE-INVALID-DECORATOR",
                    "'since' argument must be a string literal",
                )
            return
        if kw_name == "recursive":
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                "@stable(recursive=True) is only valid on import statements",
            )
            return
        _ = self._emit_error(
            diag,
            arg.span,
            "E-PARSE-INVALID-DECORATOR",
            "@stable only accepts keyword arguments 'since' or 'recursive'",
        )

    def _validate_unavailable_decorator(
        mut self,
        dec_sp: FileSpan,
        is_call: Bool,
        args_span: SliceSpan,
        interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) __accesses(
        imm self.streams,
        imm self.pos,
        mut self.arena.has_errors,
        imm self.arena.exprs,
        imm self.arena._call_arg_pool,
    ):
        if not is_call:
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "@unavailable requires a reason message or a replacement"
                    " symbol (with 'use')"
                ),
            )
            return
        if args_span.count != 1:
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "@unavailable accepts either a reason message or a"
                    " replacement symbol (with 'use')"
                ),
            )
            return
        var arg = self.arena.view_call_args(args_span)[0]
        if arg.unpack_style == AstArgUnpackStyle.positional:
            if not self._is_plain_string_lit(arg.value):
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(arg.value),
                    "E-PARSE-INVALID-DECORATOR",
                    "'reason' argument must be a string literal",
                )
            return
        if (
            arg.unpack_style == AstArgUnpackStyle.keyword
            and arg.keyword_sym != 0
        ):
            var kw_name = interner.resolve(arg.keyword_sym)
            if kw_name == "reason":
                if not self._is_plain_string_lit(arg.value):
                    _ = self._emit_error(
                        diag,
                        self.arena.expr_span(arg.value),
                        "E-PARSE-INVALID-DECORATOR",
                        "'reason' argument must be a string literal",
                    )
                return
            if kw_name == "use":
                if case .decl_ref(_, _) = self.arena.expr_kind(arg.value):
                    return
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(arg.value),
                    "E-PARSE-INVALID-DECORATOR",
                    "'use' must reference a symbol",
                )
                return
        _ = self._emit_error(
            diag,
            dec_sp,
            "E-PARSE-INVALID-DECORATOR",
            (
                "unavailable must specify either a message or a symbol (with"
                " the 'use' argument)"
            ),
        )

    def _validate_decl_deprecated_stable_decorators(
        mut self,
        decorators: SliceSpan,
        interner: StringInterner,
        mut diag: DiagnosticEngine,
        is_fn_decl: Bool = False,
    ):
        if decorators.is_empty():
            return
        var dec_ids = self.arena.view_expr_ids(decorators)
        var has_deprecated = False
        var has_stable = False
        var has_unavailable = False
        for i in range(len(dec_ids)):
            var did = dec_ids[i]
            var dec_sp = self.arena.expr_span(did)
            var info = self._unpack_decorator(did, interner)
            var name = info[0]
            var is_call = info[1]
            var args_span = info[2]
            if name == "deprecated":
                self._validate_deprecated_decorator(
                    dec_sp, is_call, args_span, interner, diag
                )
                if has_unavailable:
                    _ = self._emit_error(
                        diag,
                        dec_sp,
                        "E-PARSE-INVALID-DECORATOR",
                        "@unavailable and @deprecated cannot be used together",
                    )
                has_deprecated = True
            elif name == "stable":
                self._validate_stable_decl_decorator(
                    dec_sp, is_call, args_span, interner, diag
                )
                if has_unavailable:
                    _ = self._emit_error(
                        diag,
                        dec_sp,
                        "E-PARSE-INVALID-DECORATOR",
                        "@unavailable and @stable cannot be used together",
                    )
                has_stable = True
            elif name == "unavailable":
                if not is_fn_decl:
                    _ = self._emit_error(
                        diag,
                        dec_sp,
                        "E-PARSE-INVALID-DECORATOR",
                        (
                            "@unavailable can only be applied to functions and"
                            " methods"
                        ),
                    )
                else:
                    self._validate_unavailable_decorator(
                        dec_sp, is_call, args_span, interner, diag
                    )
                    if has_deprecated:
                        _ = self._emit_error(
                            diag,
                            dec_sp,
                            "E-PARSE-INVALID-DECORATOR",
                            (
                                "@unavailable and @deprecated cannot be used"
                                " together"
                            ),
                        )
                    if has_stable:
                        _ = self._emit_error(
                            diag,
                            dec_sp,
                            "E-PARSE-INVALID-DECORATOR",
                            "@unavailable and @stable cannot be used together",
                        )
                has_unavailable = True
            elif is_fn_decl and (name == "__parameter" or name == "parameter"):
                _ = self._emit_error(
                    diag,
                    dec_sp,
                    "E-PARSE-REMOVED-DECORATOR",
                    "'@"
                    + name
                    + "' closures are no longer supported; remove the"
                    " decorator and declare the captures in a capture list"
                    " like '{var}' or '{mut x}'",
                )
            elif is_fn_decl and (
                name == "__copy_capture" or name == "__move_capture"
            ):
                _ = self._emit_error(
                    diag,
                    dec_sp,
                    "E-PARSE-REMOVED-DECORATOR",
                    "'@"
                    + name
                    + "' is no longer supported; list the captures in a"
                    " capture list like '{var x}' instead",
                )

    def _validate_simple_comptime_decorators(
        mut self,
        decorators: SliceSpan,
        interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        if decorators.is_empty():
            return
        var dec_ids = self.arena.view_expr_ids(decorators)
        if self._cur_scope() == _ScopeCtx.fn_scope:
            _ = self._emit_error(
                diag,
                self.arena.expr_span(dec_ids[0]),
                "E-PARSE-INVALID-DECORATOR",
                (
                    "'comptime' statement in function body does not support"
                    " decorators; remove the decorator"
                ),
            )
            return
        for i in range(len(dec_ids)):
            var did = dec_ids[i]
            var dec_sp = self.arena.expr_span(did)
            var info = self._unpack_decorator(did, interner)
            var name = info[0]
            var is_call = info[1]
            var args_span = info[2]
            if name == "doc_hidden" and not is_call:
                continue
            if name == "deprecated":
                self._validate_deprecated_decorator(
                    dec_sp, is_call, args_span, interner, diag
                )
                continue
            if name == "stable":
                self._validate_stable_decl_decorator(
                    dec_sp, is_call, args_span, interner, diag
                )
                continue
            if name == "unavailable":
                _ = self._emit_error(
                    diag,
                    dec_sp,
                    "E-PARSE-INVALID-DECORATOR",
                    "@unavailable can only be applied to functions and methods",
                )
                continue
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "decorator on 'comptime' declaration is unsupported;"
                    " remove, replace, or correct the decorator"
                ),
            )

    def _validate_var_decorators(
        mut self,
        decorators: SliceSpan,
        is_ref: Bool,
        target: ExprId,
        interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        if decorators.is_empty():
            return
        var dec_ids = self.arena.view_expr_ids(decorators)
        if is_ref:
            _ = self._emit_error(
                diag,
                self.arena.expr_span(dec_ids[0]),
                "E-PARSE-INVALID-DECORATOR",
                (
                    "'ref' statement does not support decorators; remove the"
                    " decorator"
                ),
            )
            return
        var scope = self._cur_scope()
        if scope == _ScopeCtx.fn_scope:
            var single_decl_ref = False
            if case .decl_ref(_, _) = self.arena.get_expr(target).kind:
                single_decl_ref = True
            for i in range(len(dec_ids)):
                var did = dec_ids[i]
                var dec_sp = self.arena.expr_span(did)
                var info = self._unpack_decorator(did, interner)
                var name = info[0]
                var is_call = info[1]
                var args_span = info[2]
                var ok = (
                    name == "__address_space"
                    and is_call
                    and args_span.count == 1
                    and single_decl_ref
                )
                if ok:
                    var args = self.arena.view_call_args(args_span)
                    if args[0].unpack_style != AstArgUnpackStyle.positional:
                        ok = False
                if not ok:
                    _ = self._emit_error(
                        diag,
                        dec_sp,
                        "E-PARSE-INVALID-DECORATOR",
                        (
                            "'var' statement in function body does not support"
                            " decorators; remove the decorator"
                        ),
                    )
            return
        if scope == _ScopeCtx.struct_scope:
            for i in range(len(dec_ids)):
                var did = dec_ids[i]
                var dec_sp = self.arena.expr_span(did)
                var info = self._unpack_decorator(did, interner)
                var name = info[0]
                var is_call = info[1]
                var args_span = info[2]
                if name == "doc_hidden" and not is_call:
                    continue
                if name == "__allow_legacy_any_origin_fields" and not is_call:
                    continue
                if name == "__annotation" and is_call and args_span.count >= 1:
                    var args = self.arena.view_call_args(args_span)
                    var all_pos = True
                    for j in range(len(args)):
                        if args[j].unpack_style != AstArgUnpackStyle.positional:
                            all_pos = False
                            break
                    if all_pos:
                        continue
                _ = self._emit_error(
                    diag,
                    dec_sp,
                    "E-PARSE-INVALID-DECORATOR",
                    "decorators not supported on this statement",
                )
            return
        _ = self._emit_error(
            diag,
            self.arena.expr_span(dec_ids[0]),
            "E-PARSE-INVALID-DECORATOR",
            "decorators not supported on this statement",
        )

    def _validate_import_decorators(
        mut self,
        decorators: SliceSpan,
        is_from: Bool,
        items: List[AstImportItem],
        interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        if decorators.is_empty():
            return
        var dec_ids = self.arena.view_expr_ids(decorators)
        if not is_from:
            _ = self._emit_error(
                diag,
                self.arena.expr_span(dec_ids[0]),
                "E-PARSE-INVALID-DECORATOR",
                (
                    "'import' statement does not support decorators; remove"
                    " the decorator"
                ),
            )
            return
        var has_wildcard_or_alias = False
        for k in range(len(items)):
            if items[k].is_wildcard or items[k].as_sym != 0:
                has_wildcard_or_alias = True
                break
        for i in range(len(dec_ids)):
            var did = dec_ids[i]
            var dec_sp = self.arena.expr_span(did)
            if has_wildcard_or_alias:
                _ = self._emit_error(
                    diag,
                    dec_sp,
                    "E-PARSE-INVALID-DECORATOR",
                    (
                        "'from' statement with wildcard or 'as' alias does"
                        " not support decorators"
                    ),
                )
                continue
            var info = self._unpack_decorator(did, interner)
            var name = info[0]
            var is_call = info[1]
            var args_span = info[2]
            if name == "__doc_inline" and not is_call:
                continue
            if name == "stable" and is_call and args_span.count == 1:
                var args = self.arena.view_call_args(args_span)
                if (
                    args[0].unpack_style == AstArgUnpackStyle.keyword
                    and args[0].keyword_sym != 0
                    and interner.resolve(args[0].keyword_sym) == "recursive"
                ):
                    if case .bool_lit(v) = self.arena.get_expr(
                        args[0].value
                    ).kind:
                        if v:
                            continue
            _ = self._emit_error(
                diag,
                dec_sp,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "'from' statement supports only the @stable(recursive=True)"
                    " and @__doc_inline decorators; remove the decorator"
                ),
            )

    def _span(self, start_byte: UInt32, end_byte: UInt32) -> FileSpan:
        return FileSpan(self.arena.file_id, start_byte, end_byte)

    def _prev_end_byte(self) -> UInt32:
        if self.pos > 0:
            return (
                self.streams[len(self.streams) - 1]
                .tokens[self.pos - 1]
                .span.end_byte
            )
        return self._peek().span.start_byte

    def _cur_diag_span(self) -> FileSpan:
        var tok = self._peek()
        if (
            tok.kind == TokenKind.newline
            or tok.kind == TokenKind.eof
            or tok.kind == TokenKind.dedent
        ):
            if self.pos > 0:
                var prev = self.streams[len(self.streams) - 1].tokens[
                    self.pos - 1
                ]
                return FileSpan(
                    self.arena.file_id, prev.span.end_byte, prev.span.end_byte
                )
        return tok.span

    def _emit_error(
        mut self,
        mut diag: DiagnosticEngine,
        span: FileSpan,
        code: String,
        message: String,
    ) -> DiagId __accesses(
        imm self.streams, imm self.pos, mut self.arena.has_errors
    ):
        var cur = self._peek()
        if cur.kind == TokenKind.error and cur.diag_id.is_valid():
            self.arena.has_errors = True
            return cur.diag_id
        self.arena.has_errors = True
        return diag.emit(code, span, message, DiagnosticSeverity.error)

    def _emit_err_expr(
        mut self,
        mut diag: DiagnosticEngine,
        span: FileSpan,
        code: String,
        message: String,
    ) -> ExprId:
        var did = self._emit_error(diag, span, code, message)
        return self.arena.make_error_expr(did, span)

    def _emit_err_stmt(
        mut self,
        mut diag: DiagnosticEngine,
        span: FileSpan,
        code: String,
        message: String,
    ) -> StmtId:
        var did = self._emit_error(diag, span, code, message)
        return self.arena.make_error_stmt(did, span)

    def _expect(
        mut self,
        kind: TokenKind,
        code: String,
        message: String,
        mut diag: DiagnosticEngine,
    ) -> Tuple[Bool, Token, DiagId]:
        if self._peek().kind == kind:
            return (True, self._advance(), DiagId.INVALID)
        var sp = self._cur_diag_span()
        var did = self._emit_error(diag, sp, code, message)
        return (False, self._peek(), did)

    def _consume_if(mut self, kind: TokenKind) -> Bool:
        if self._peek().kind == kind:
            _ = self._advance()
            return True
        return False

    def _is_soft_kw(self, interner: StringInterner, kw: StringSpan[_]) -> Bool:
        return self._peek().is_soft_kw(interner, kw)

    def _consume_if_soft_kw(
        mut self, interner: StringInterner, kw: StringSpan[_]
    ) -> Bool:
        if self._is_soft_kw(interner, kw):
            _ = self._advance()
            return True
        return False

    def _is_col0_top_level_decl_starter_tok(self, tok: Token) -> Bool:
        if tok.indent_col != 0:
            return False
        match tok.kind:
            case (
                .kw_def
                | .kw_fn
                | .kw_struct
                | .kw_trait
                | .kw_enum
                | .kw_union
                | .kw_extension
                | .kw_comptime
                | .kw_from
                | .kw_import
                | .at
                | .kw_async
            ):
                return True
            case _:
                return False

    def _sync_to_stmt_end(mut self, stop_at_semi: Bool = False):
        var depth = 0
        var advanced = False
        while not self._at_end():
            var tok = self._peek()
            var k = tok.kind
            if self._is_col0_top_level_decl_starter_tok(tok):
                break
            if (
                k == TokenKind.l_paren
                or k == TokenKind.l_square
                or k == TokenKind.l_brace
            ):
                depth += 1
                _ = self._advance()
                advanced = True
                continue
            if (
                k == TokenKind.r_paren
                or k == TokenKind.r_square
                or k == TokenKind.r_brace
            ):
                if depth > 0:
                    depth -= 1
                    _ = self._advance()
                    advanced = True
                    continue
                if not advanced:
                    _ = self._advance()
                break
            if depth == 0:
                if k == TokenKind.newline:
                    _ = self._advance()
                    break
                if k == TokenKind.dedent:
                    break
                if stop_at_semi and k == TokenKind.semi:
                    break
            _ = self._advance()
            advanced = True

    def _infix_info(self) -> Tuple[Int, AstBinaryOp, Bool]:
        """Return (precedence, AstBinaryOp, is_right_assoc)."""
        var k = self._peek().kind
        match k:
            case .plus:
                return (PREC_SUM, AstBinaryOp.add, False)
            case .minus:
                return (PREC_SUM, AstBinaryOp.sub, False)
            case .star:
                return (PREC_TERM, AstBinaryOp.mul, False)
            case .at:
                return (PREC_TERM, AstBinaryOp.matmul, False)
            case .slash:
                return (PREC_TERM, AstBinaryOp.true_div, False)
            case .slash_slash:
                return (PREC_TERM, AstBinaryOp.floor_div, False)
            case .percent:
                return (PREC_TERM, AstBinaryOp.mod, False)
            case .kw_or:
                return (PREC_BOOL_OR, AstBinaryOp.bool_or, False)
            case .kw_and:
                return (PREC_BOOL_AND, AstBinaryOp.bool_and, False)
            case .kw_not:
                if self._peek(1).kind == TokenKind.kw_in:
                    return (PREC_COMPARISON, AstBinaryOp.cmp_not_in, False)
                return (PREC_INVALID, AstBinaryOp.add, False)
            case .kw_in:
                return (PREC_COMPARISON, AstBinaryOp.cmp_in, False)
            case .kw_is:
                return (PREC_COMPARISON, AstBinaryOp.cmp_is, False)
            case .less:
                return (PREC_COMPARISON, AstBinaryOp.cmp_lt, False)
            case .less_equal:
                return (PREC_COMPARISON, AstBinaryOp.cmp_le, False)
            case .greater:
                return (PREC_COMPARISON, AstBinaryOp.cmp_gt, False)
            case .greater_equal:
                return (PREC_COMPARISON, AstBinaryOp.cmp_ge, False)
            case .exclaim_equal:
                return (PREC_COMPARISON, AstBinaryOp.cmp_ne, False)
            case .equal_equal:
                return (PREC_COMPARISON, AstBinaryOp.cmp_eq, False)
            case .pipe:
                return (PREC_OR, AstBinaryOp.bit_or, False)
            case .caret:
                return (PREC_XOR, AstBinaryOp.bit_xor, False)
            case .amp:
                return (PREC_AND, AstBinaryOp.bit_and, False)
            case .less_less:
                return (PREC_SHIFT, AstBinaryOp.lshift, False)
            case .right_right:
                return (PREC_SHIFT, AstBinaryOp.rshift, False)
            case .kw_if:
                return (PREC_IF_ELSE, AstBinaryOp.add, True)
            case .kw_var:
                return (PREC_VAR_REF_PAT, AstBinaryOp.type_pat, False)
            case .kw_ref:
                return (PREC_VAR_REF_PAT, AstBinaryOp.type_pat, False)
            case .star_star:
                return (PREC_POWER, AstBinaryOp.pow, True)
            case .colon_equal:
                return (PREC_ASSIGN_EXPR, AstBinaryOp.walrus, False)
            case .kw_as:
                return (PREC_AS_PAT, AstBinaryOp.as_pat, False)
            case _:
                return (PREC_INVALID, AstBinaryOp.add, False)

    def _is_terminator(
        self, kind: TokenKind, stop_at_if: Bool, stop_at_as: Bool
    ) -> Bool:
        if stop_at_if and kind == TokenKind.kw_if:
            return True
        if stop_at_as and kind == TokenKind.kw_as:
            return True
        return False

    def _skip_to_eof(mut self):
        while not self._at_end():
            _ = self._advance()

    def _parse_expr(
        mut self,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
        min_prec: Int = PREC_UNPACK,
        stop_at_if: Bool = False,
        stop_at_as: Bool = False,
        stop_at_where: Bool = False,
    ) -> ExprId:
        if self.expr_depth >= self.max_expr_depth:
            var tok = self._peek()
            if not self.depth_diag_id.is_valid():
                self.depth_diag_id = self._emit_error(
                    diag,
                    tok.span,
                    "E-PARSE-NESTING-LIMIT",
                    (
                        "expression is nested too deeply; split it into smaller"
                        " expressions"
                    ),
                )
                diag.add_note(
                    self.depth_diag_id,
                    tok.span,
                    "the nesting limit is "
                    + String(self.max_expr_depth)
                    + "; raise it with --max-expr-nesting-depth",
                )
            self._skip_to_eof()
            return self.arena.make_error_expr(self.depth_diag_id, tok.span)
        self.expr_depth += 1
        var res = self._parse_expr_body(
            interner, diag, min_prec, stop_at_if, stop_at_as, stop_at_where
        )
        self.expr_depth -= 1
        return res

    def _parse_expr_body(
        mut self,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
        min_prec: Int = PREC_UNPACK,
        stop_at_if: Bool = False,
        stop_at_as: Bool = False,
        stop_at_where: Bool = False,
    ) -> ExprId:
        var lhs = self._parse_primary(interner, diag)
        while self._is_in_stmt():
            var cur_k = self._peek().kind
            if self._is_terminator(cur_k, stop_at_if, stop_at_as):
                break
            if stop_at_where and self._is_soft_kw(interner, "where"):
                break
            var info = self._infix_info()
            var prec = info[0]
            var op = info[1]
            var is_right = info[2]
            if prec < min_prec or prec == PREC_INVALID:
                break

            var op_tok = self._advance()

            if op_tok.kind == TokenKind.kw_if and min_prec <= PREC_IF_ELSE:
                var cond = self._parse_expr(
                    interner,
                    diag,
                    PREC_IF_ELSE + 1,
                    stop_at_if,
                    stop_at_as,
                    stop_at_where,
                )
                var else_ok = self._expect(
                    TokenKind.kw_else,
                    "E-PARSE-EXPECTED-ELSE",
                    "expected 'else' in conditional expression",
                    diag,
                )
                if not else_ok[0]:
                    return self.arena.make_error_expr(else_ok[2], op_tok.span)
                var false_expr = self._parse_expr(
                    interner,
                    diag,
                    PREC_IF_ELSE,
                    stop_at_if,
                    stop_at_as,
                    stop_at_where,
                )
                var sp = self._span(
                    self.arena.expr_span(lhs).start_byte,
                    self.arena.expr_span(false_expr).end_byte,
                )
                lhs = self.arena.alloc_expr(
                    ExprKind.if_else(lhs, cond, false_expr), sp
                )
                continue

            if op_tok.kind == TokenKind.kw_is and self._consume_if(
                TokenKind.kw_not
            ):
                op = AstBinaryOp.cmp_is_not
            elif op_tok.kind == TokenKind.kw_not and self._consume_if(
                TokenKind.kw_in
            ):
                op = AstBinaryOp.cmp_not_in
                prec = PREC_COMPARISON

            var sub_prec = prec if is_right else (prec + 1)
            var rhs = self._parse_expr(
                interner,
                diag,
                sub_prec,
                stop_at_if,
                stop_at_as,
                stop_at_where,
            )

            if prec == PREC_COMPARISON:
                lhs = self._parse_chained_cmp(
                    lhs, rhs, op, op_tok.span, interner, diag
                )
            else:
                var sp = self._span(
                    self.arena.expr_span(lhs).start_byte,
                    self.arena.expr_span(rhs).end_byte,
                )
                lhs = self.arena.alloc_expr(
                    ExprKind.binary_op(op, lhs, rhs), sp
                )

        return lhs

    def _parse_chained_cmp(
        mut self,
        first_lhs: ExprId,
        first_rhs: ExprId,
        first_op: AstBinaryOp,
        first_op_span: FileSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var next_info = self._infix_info()
        if not self._is_in_stmt() or next_info[0] != PREC_COMPARISON:
            var sp = self._span(
                self.arena.expr_span(first_lhs).start_byte,
                self.arena.expr_span(first_rhs).end_byte,
            )
            return self.arena.alloc_expr(
                ExprKind.binary_op(first_op, first_lhs, first_rhs), sp
            )

        var operands = List[ExprId]()
        var ops = List[AstChainedCmpOp]()
        operands.append(first_lhs)
        operands.append(first_rhs)
        ops.append(AstChainedCmpOp(first_op, first_op_span))

        while self._is_in_stmt():
            var info = self._infix_info()
            if info[0] != PREC_COMPARISON:
                break
            var op_tok = self._advance()
            var cmp_op = info[1]
            if op_tok.kind == TokenKind.kw_is and self._consume_if(
                TokenKind.kw_not
            ):
                cmp_op = AstBinaryOp.cmp_is_not
            elif op_tok.kind == TokenKind.kw_not and self._consume_if(
                TokenKind.kw_in
            ):
                cmp_op = AstBinaryOp.cmp_not_in
            var next_rhs = self._parse_expr(interner, diag, PREC_OR)
            operands.append(next_rhs)
            ops.append(AstChainedCmpOp(cmp_op, op_tok.span))

        var last_eid = operands[len(operands) - 1]
        var sp = self._span(
            self.arena.expr_span(first_lhs).start_byte,
            self.arena.expr_span(last_eid).end_byte,
        )
        return self.arena.alloc_expr(
            ExprKind.chained_cmp(
                self.arena.push_expr_ids(operands),
                self.arena.push_cmp_ops(ops),
            ),
            sp,
        )

    def _parse_expr_list(
        mut self,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
        allow_star: Bool = True,
        min_prec: Int = PREC_UNPACK,
        stop_at_if: Bool = False,
        stop_at_as: Bool = False,
    ) -> ExprId:
        var first = self._parse_starred_or_expr(
            interner, diag, allow_star, min_prec, stop_at_if, stop_at_as
        )
        if not self._consume_if(TokenKind.comma):
            return first

        var items = List[ExprId]()
        items.append(first)
        while self._is_in_stmt():
            var k = self._peek().kind
            if (
                k == TokenKind.colon
                or k == TokenKind.equal
                or k == TokenKind.r_paren
                or k == TokenKind.r_square
                or k == TokenKind.r_brace
                or k == TokenKind.semi
                or self._is_terminator(k, stop_at_if, stop_at_as)
            ):
                break
            if not _is_primary_expr_start(k):
                break
            items.append(
                self._parse_starred_or_expr(
                    interner, diag, allow_star, min_prec, stop_at_if, stop_at_as
                )
            )
            if not self._consume_if(TokenKind.comma):
                break

        var start_b = self.arena.expr_span(items[0]).start_byte
        var end_b = self._prev_end_byte()
        return self.arena.alloc_expr(
            ExprKind.tuple_lit(self.arena.push_expr_ids(items)),
            self._span(start_b, end_b),
        )

    def _parse_starred_or_expr(
        mut self,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
        allow_star: Bool,
        min_prec: Int,
        stop_at_if: Bool,
        stop_at_as: Bool,
    ) -> ExprId:
        if allow_star and self._peek().kind == TokenKind.star:
            var star_tok = self._advance()
            var sub = self._parse_expr(
                interner, diag, PREC_OR, stop_at_if, stop_at_as
            )
            var sp = self._span(
                star_tok.span.start_byte,
                self.arena.expr_span(sub).end_byte,
            )
            return self.arena.alloc_expr(
                ExprKind.unary_op(AstUnaryOp.unpack_star, sub), sp
            )
        return self._parse_expr(
            interner, diag, min_prec, stop_at_if, stop_at_as
        )

    def _parse_primary(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var tok = self._peek()
        var expr_id: ExprId

        match tok.kind:
            case .plus | .minus | .tilde | .star | .kw_await | .kw_var | .kw_ref | .equal_equal | .kw_comptime | .kw_not:
                if tok.kind == TokenKind.kw_await and tok.is_unprefixed_async:
                    _ = diag.emit(
                        "W-PARSE-UNPREFIXED-AWAIT",
                        tok.span,
                        "unprefixed 'await' is unstable; use '__await'",
                        DiagnosticSeverity.warning,
                    )
                _ = self._advance()
                if tok.kind == TokenKind.kw_comptime:
                    var lp = self._expect(
                        TokenKind.l_paren,
                        "E-PARSE-COMPTIME-PAREN",
                        "expected '(' after 'comptime'",
                        diag,
                    )
                    if not lp[0]:
                        return self.arena.make_error_expr(lp[2], tok.span)
                    var inner = self._parse_lparen_expr(
                        lp[1].span, interner, diag
                    )
                    var sp = self._span(
                        tok.span.start_byte,
                        self.arena.expr_span(inner).end_byte,
                    )
                    expr_id = self.arena.alloc_expr(
                        ExprKind.unary_op(AstUnaryOp.comptime_expr, inner), sp
                    )
                else:
                    var u_op = AstUnaryOp.neg
                    var sub_prec = PREC_FACTOR
                    if tok.kind == TokenKind.plus:
                        u_op = AstUnaryOp.pos
                    elif tok.kind == TokenKind.minus:
                        u_op = AstUnaryOp.neg
                    elif tok.kind == TokenKind.tilde:
                        u_op = AstUnaryOp.invert
                    elif tok.kind == TokenKind.star:
                        u_op = AstUnaryOp.unpack_star
                        sub_prec = PREC_UNPACK
                    elif tok.kind == TokenKind.kw_await:
                        u_op = AstUnaryOp.await_expr
                        sub_prec = PREC_PRIMARY
                    elif tok.kind == TokenKind.kw_not:
                        u_op = AstUnaryOp.bool_not
                        sub_prec = PREC_BOOL_NOT
                    elif tok.kind == TokenKind.kw_var:
                        u_op = AstUnaryOp.var_pat
                        sub_prec = PREC_VAR_REF_PAT
                    elif tok.kind == TokenKind.kw_ref:
                        u_op = AstUnaryOp.ref_pat
                        sub_prec = PREC_VAR_REF_PAT
                    elif tok.kind == TokenKind.equal_equal:
                        u_op = AstUnaryOp.prefix_eq
                        sub_prec = PREC_FACTOR
                    var sub = self._parse_expr(interner, diag, sub_prec)
                    var sp = self._span(
                        tok.span.start_byte,
                        self.arena.expr_span(sub).end_byte,
                    )
                    expr_id = self.arena.alloc_expr(
                        ExprKind.unary_op(u_op, sub), sp
                    )

            case .identifier | .escaped_identifier:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.decl_ref(
                        tok.sym, tok.kind == TokenKind.escaped_identifier
                    ),
                    tok.span,
                )

            case .int_lit:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.int_lit(tok.int_val, tok.int_overflow, tok.sym),
                    tok.span,
                )

            case .float_lit:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.float_lit(tok.sym), tok.span
                )

            case .kw_true | .kw_false:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.bool_lit(tok.kind == TokenKind.kw_true), tok.span
                )

            case .kw_none:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(ExprKind.none_lit(), tok.span)

            case .kw_self_type:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.self_type_lit(), tok.span
                )

            case .kw_underscore:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.discard_lit(), tok.span
                )

            case .dot_dot_dot:
                _ = self._advance()
                expr_id = self.arena.alloc_expr(
                    ExprKind.ellipsis_lit(), tok.span
                )

            case .string_lit | .t_string_lit | .f_string_lit:
                expr_id = self._parse_string_or_tstring_concat(interner, diag)

            case .dot:
                var dot_tok = self._advance()
                var mem = self._peek()
                if (
                    mem.kind == TokenKind.identifier
                    or mem.kind == TokenKind.escaped_identifier
                    or mem.kind.is_keyword()
                ):
                    _ = self._advance()
                    expr_id = self.arena.alloc_expr(
                        ExprKind.inferred_attr_ref(
                            mem.sym, mem.kind == TokenKind.escaped_identifier
                        ),
                        self._span(dot_tok.span.start_byte, mem.span.end_byte),
                    )
                    self.arena.set_attr_span_meta(
                        expr_id,
                        AttrSpanMeta(
                            dot_tok.span.start_byte,
                            LocalSpan(mem.span.start_byte, mem.span.end_byte),
                        ),
                    )
                else:
                    var did = self._emit_error(
                        diag,
                        dot_tok.span,
                        "E-PARSE-EXPECTED-MEMBER",
                        "expected member identifier after '.'",
                    )
                    self.arena.has_errors = True
                    expr_id = self.arena.alloc_expr(
                        ExprKind.inferred_attr_ref(
                            StringInterner.SYM_EMPTY, False
                        ),
                        dot_tok.span,
                    )
                    self.arena.set_attr_span_meta(
                        expr_id,
                        AttrSpanMeta(dot_tok.span.start_byte, LocalSpan.EMPTY),
                    )
                    self.arena.set_partial_expr_diag(expr_id, did)
                    return expr_id

            case .l_paren:
                _ = self._advance()
                expr_id = self._parse_lparen_expr(tok.span, interner, diag)

            case .l_square:
                _ = self._advance()
                expr_id = self._parse_lsquare_expr(tok.span, interner, diag)

            case .l_brace:
                _ = self._advance()
                expr_id = self._parse_lbrace_expr(tok.span, interner, diag)

            case .kw_async | .kw_def | .kw_fn:
                expr_id = self._parse_fn_type(interner, diag)

            case .kw_generator_type:
                expr_id = self._parse_generator_type(interner, diag)

            case .kw_lambda:
                expr_id = self._parse_lambda_expr(interner, diag)

            case (
                .kw_origin_of
                | .kw_type_of
                | .kw_conforms_to
                | .kw_get_mvalue_as_litref
                | .kw_get_litref_as_mvalue
                | .kw_get_address_as_uninit_lvalue
                | .kw_get_address_as_owned_value
                | .kw_functions_in_module
                | .kw_get_current_function_name
                | .kw_struct_field_ref
                | .kw_is_run_in_comptime_interpreter
            ):
                expr_id = self._parse_magic_call(interner, diag)

            case _:
                var sp = self._cur_diag_span()
                return self._emit_err_expr(
                    diag,
                    sp,
                    "E-PARSE-UNEXPECTED-TOKEN",
                    "unexpected token in expression",
                )

        # Postfix loop: .attr, (args), [subscripts], postfix ^
        while self._is_in_stmt():
            var pk = self._peek().kind
            if pk == TokenKind.dot:
                var dot_tok = self._advance()
                var mem = self._peek()
                if (
                    mem.kind == TokenKind.identifier
                    or mem.kind == TokenKind.escaped_identifier
                    or mem.kind.is_keyword()
                ):
                    _ = self._advance()
                    var sp = self._span(
                        self.arena.expr_span(expr_id).start_byte,
                        mem.span.end_byte,
                    )
                    expr_id = self.arena.alloc_expr(
                        ExprKind.attr_ref(
                            expr_id,
                            mem.sym,
                            mem.kind == TokenKind.escaped_identifier,
                        ),
                        sp,
                    )
                    self.arena.set_attr_span_meta(
                        expr_id,
                        AttrSpanMeta(
                            dot_tok.span.start_byte,
                            LocalSpan(mem.span.start_byte, mem.span.end_byte),
                        ),
                    )
                else:
                    var did = self._emit_error(
                        diag,
                        mem.span,
                        "E-PARSE-EXPECTED-MEMBER",
                        "expected attribute name after '.'",
                    )
                    self.arena.has_errors = True
                    var sp = self._span(
                        self.arena.expr_span(expr_id).start_byte,
                        dot_tok.span.end_byte,
                    )
                    expr_id = self.arena.alloc_expr(
                        ExprKind.attr_ref(
                            expr_id,
                            StringInterner.SYM_EMPTY,
                            False,
                        ),
                        sp,
                    )
                    self.arena.set_attr_span_meta(
                        expr_id,
                        AttrSpanMeta(dot_tok.span.start_byte, LocalSpan.EMPTY),
                    )
                    self.arena.set_partial_expr_diag(expr_id, did)
                    break
            elif pk == TokenKind.l_paren:
                expr_id = self._parse_call_suffix(expr_id, interner, diag)
            elif pk == TokenKind.l_square:
                expr_id = self._parse_subscript_suffix(expr_id, interner, diag)
            elif pk == TokenKind.caret:
                var caret_peek = self._peek()
                var next_tok = self._peek(1)
                var next_k = next_tok.kind
                var is_binary_xor = (
                    next_k != TokenKind.dot
                    and next_k != TokenKind.star
                    and _is_primary_expr_start(next_k)
                    and next_k != TokenKind.newline
                    and next_k != TokenKind.dedent
                    and next_k != TokenKind.eof
                )
                # Disambiguate postfix transfer `x^ + 1` / `x^ - 1` from binary
                # XOR `x ^ -1` / `x ^ +1`: when `^` is attached to LHS with no
                # space and `+`/`-` is followed by whitespace (binary op), treat
                # `^` as postfix transfer.
                if is_binary_xor and (
                    next_k == TokenKind.plus or next_k == TokenKind.minus
                ):
                    var tok2 = self._peek(2)
                    var caret_attached = (
                        caret_peek.span.start_byte
                        == self.arena.expr_span(expr_id).end_byte
                    )
                    var op_spaced_rhs = (
                        tok2.span.start_byte > next_tok.span.end_byte
                    )
                    if caret_attached and op_spaced_rhs:
                        is_binary_xor = False
                if is_binary_xor:
                    break
                var caret_tok = self._advance()
                var sp = self._span(
                    self.arena.expr_span(expr_id).start_byte,
                    caret_tok.span.end_byte,
                )
                expr_id = self.arena.alloc_expr(
                    ExprKind.unary_op(AstUnaryOp.transfer_caret, expr_id), sp
                )
            else:
                break

        return expr_id

    def _parse_string_or_tstring_concat(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var first = self._peek()
        var start_b = first.span.start_byte
        var end_b = first.span.end_byte
        var syms = List[UInt32]()
        var parts = List[AstInterpPart]()
        var is_fstring = first.kind == TokenKind.f_string_lit
        var is_bytes = first.str_flags.is_bytes

        while self._peek().kind == first.kind and self._is_in_stmt():
            var tok = self._advance()
            end_b = tok.span.end_byte
            if first.kind == TokenKind.string_lit:
                syms.append(tok.sym)
            else:
                self._extract_interp_parts(tok, parts, interner, diag)

        var sp = self._span(start_b, end_b)
        if first.kind == TokenKind.string_lit:
            return self.arena.alloc_expr(
                ExprKind.string_lit(self.arena.push_syms(syms), is_bytes), sp
            )
        return self.arena.alloc_expr(
            ExprKind.tstring_lit(
                self.arena.push_interp_parts(parts), is_fstring
            ),
            sp,
        )

    def _extract_interp_parts(
        mut self,
        tok: Token,
        mut parts: List[AstInterpPart],
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        var flags = tok.str_flags
        var open_len = Int(flags.prefix_len) + (3 if flags.is_triple else 1)
        var close_len = 3 if flags.is_triple else 1
        var body_start = Int(tok.span.start_byte) + open_len
        var body_end = Int(tok.span.end_byte) - close_len
        if body_end < body_start:
            return

        var bytes = self.source.as_bytes()
        var p = body_start
        var lit_start = p
        var cur_line = tok.line
        var cur_line_start = Int(tok.span.start_byte) - Int(tok.col) + 1

        while p < body_end:
            var b = bytes[p]
            if b == UInt8(ord("{")):
                if p + 1 < body_end and bytes[p + 1] == UInt8(ord("{")):
                    p += 2
                    continue
                if p > lit_start:
                    var lsym = interner.intern(self.source[byte=lit_start:p])
                    parts.append(
                        AstInterpPart(
                            is_expr=False,
                            literal_sym=lsym,
                            expr=ExprId.INVALID,
                            span=self._span(UInt32(lit_start), UInt32(p)),
                        )
                    )
                var close_p = _find_matching_rbrace(
                    bytes, p, body_end, flags.is_triple
                )
                var expr_start = p + 1
                var expr_end = close_p - 1 if close_p > p + 1 else close_p
                var expr_id = self._parse_interp_expr(
                    expr_start,
                    expr_end,
                    cur_line,
                    cur_line_start,
                    interner,
                    diag,
                )
                parts.append(
                    AstInterpPart(
                        is_expr=True,
                        literal_sym=0,
                        expr=expr_id,
                        span=self._span(UInt32(p), UInt32(close_p)),
                    )
                )
                # Update line tracking across the skipped interpolation
                var q = expr_start
                while q < close_p:
                    var qb = bytes[q]
                    if qb == UInt8(ord("\n")) or qb == 0x0B or qb == 0x0C:
                        cur_line += 1
                        cur_line_start = q + 1
                    elif qb == UInt8(ord("\r")):
                        if q + 1 < close_p and bytes[q + 1] == UInt8(ord("\n")):
                            q += 1
                        cur_line += 1
                        cur_line_start = q + 1
                    q += 1
                p = close_p
                lit_start = p
                continue

            if b == UInt8(ord("}")):
                if p + 1 < body_end and bytes[p + 1] == UInt8(ord("}")):
                    p += 2
                    continue
                p += 1
                continue

            if b == UInt8(ord("\\")):
                if flags.is_raw:
                    if p + 1 < body_end and (
                        bytes[p + 1] == UInt8(flags.quote_char)
                        or bytes[p + 1] == UInt8(ord("\\"))
                    ):
                        p += 2
                    else:
                        p += 1
                    continue
                if p + 1 < body_end and (
                    bytes[p + 1] == UInt8(ord("{"))
                    or bytes[p + 1] == UInt8(ord("}"))
                ):
                    p += 1
                    continue
                p += 1
                if p < body_end:
                    var eb = bytes[p]
                    if eb == UInt8(ord("\n")) or eb == 0x0B or eb == 0x0C:
                        cur_line += 1
                        cur_line_start = p + 1
                    elif eb == UInt8(ord("\r")):
                        if p + 1 < body_end and bytes[p + 1] == UInt8(
                            ord("\n")
                        ):
                            p += 1
                        cur_line += 1
                        cur_line_start = p + 1
                    p += 1
                continue

            if b == UInt8(ord("\n")) or b == 0x0B or b == 0x0C:
                cur_line += 1
                cur_line_start = p + 1
            elif b == UInt8(ord("\r")):
                if p + 1 < body_end and bytes[p + 1] == UInt8(ord("\n")):
                    p += 1
                cur_line += 1
                cur_line_start = p + 1
            p += 1

        if body_end > lit_start:
            var lsym = interner.intern(self.source[byte=lit_start:body_end])
            parts.append(
                AstInterpPart(
                    is_expr=False,
                    literal_sym=lsym,
                    expr=ExprId.INVALID,
                    span=self._span(UInt32(lit_start), UInt32(body_end)),
                )
            )

    def _parse_interp_expr(
        mut self,
        start_byte: Int,
        end_byte: Int,
        base_line: UInt32,
        base_line_start: Int,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var sub_stream = lex_subrange(
            self.arena.file_id,
            self.source,
            start_byte,
            end_byte,
            base_line,
            base_line_start,
            interner,
            diag,
        )
        var saved_pos = self.pos
        self.streams.append(sub_stream^)
        self.pos = 0
        var eid: ExprId
        if self._peek().kind == TokenKind.eof:
            eid = self._emit_err_expr(
                diag,
                self._span(UInt32(start_byte), UInt32(end_byte)),
                "E-PARSE-EMPTY-INTERP",
                "empty expression in template string interpolation",
            )
        else:
            eid = self._parse_expr_list(interner, diag)
            if self._peek().kind != TokenKind.eof:
                var trailing = self._peek()
                _ = self._emit_error(
                    diag,
                    trailing.span,
                    "E-PARSE-TRAILING-INTERP",
                    (
                        "unexpected trailing tokens in template string"
                        " interpolation"
                    ),
                )
        _ = self.streams.pop()
        self.pos = saved_pos
        return eid

    def _parse_lparen_expr(
        mut self,
        lparen_span: FileSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        if self._peek().kind == TokenKind.r_paren:
            var rp = self._advance()
            var empty_sp = self._span(lparen_span.start_byte, rp.span.end_byte)
            var tup = self.arena.alloc_expr(
                ExprKind.tuple_lit(SliceSpan.EMPTY), empty_sp
            )
            return self.arena.alloc_expr(ExprKind.paren(tup), empty_sp)

        var first = self._parse_starred_or_expr(
            interner, diag, True, PREC_UNPACK, False, False
        )

        # Generator expression `(expr for ...)`
        if self._peek().kind == TokenKind.kw_for:
            var clauses = self._parse_comp_clauses(interner, diag)
            var rp_ok = self._expect(
                TokenKind.r_paren,
                "E-PARSE-UNCLOSED-PAREN",
                "expected ')' to close parenthesized expression",
                diag,
            )
            var end_b = rp_ok[1].span.end_byte if rp_ok[
                0
            ] else self._prev_end_byte()
            var full_sp = self._span(lparen_span.start_byte, end_b)
            var inner_sp = self.arena.expr_span(first)
            var lc = self.arena.alloc_expr(
                ExprKind.list_comp(
                    first, self.arena.push_comp_clauses(clauses)
                ),
                inner_sp,
            )
            return self.arena.alloc_expr(ExprKind.paren(lc), full_sp)

        if self._consume_if(TokenKind.comma):
            var items = List[ExprId]()
            items.append(first)
            while self._peek().kind != TokenKind.r_paren and not self._at_end():
                items.append(
                    self._parse_starred_or_expr(
                        interner, diag, True, PREC_UNPACK, False, False
                    )
                )
                if not self._consume_if(TokenKind.comma):
                    break
            var rp_ok = self._expect(
                TokenKind.r_paren,
                "E-PARSE-UNCLOSED-PAREN",
                "expected ')' to close tuple expression",
                diag,
            )
            var end_b = rp_ok[1].span.end_byte if rp_ok[
                0
            ] else self._prev_end_byte()
            var full_sp = self._span(lparen_span.start_byte, end_b)
            var tup = self.arena.alloc_expr(
                ExprKind.tuple_lit(self.arena.push_expr_ids(items)), full_sp
            )
            return self.arena.alloc_expr(ExprKind.paren(tup), full_sp)

        var rp_ok = self._expect(
            TokenKind.r_paren,
            "E-PARSE-UNCLOSED-PAREN",
            "expected ')' to close parenthesized expression",
            diag,
        )
        if not rp_ok[0]:
            return self.arena.make_error_expr(rp_ok[2], lparen_span)
        var full_sp = self._span(lparen_span.start_byte, rp_ok[1].span.end_byte)
        return self.arena.alloc_expr(ExprKind.paren(first), full_sp)

    def _parse_comp_clauses(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> List[AstCompClause]:
        var clauses = List[AstCompClause]()
        while (
            self._peek().kind == TokenKind.kw_for
            or self._peek().kind == TokenKind.kw_if
        ):
            if self._peek().kind == TokenKind.kw_for:
                var for_tok = self._advance()
                var target = self._parse_expr_list(
                    interner, diag, True, PREC_VAR_REF_PAT, False, False
                )
                var in_ok = self._expect(
                    TokenKind.kw_in,
                    "E-PARSE-COMP-IN",
                    "expected 'in' in comprehension",
                    diag,
                )
                if not in_ok[0]:
                    break
                var iter_e = self._parse_expr(
                    interner, diag, PREC_BOOL_OR, stop_at_if=True
                )
                var sp = self._span(
                    for_tok.span.start_byte,
                    self.arena.expr_span(iter_e).end_byte,
                )
                clauses.append(
                    AstCompClause(
                        is_for=True, target=target, expr=iter_e, span=sp
                    )
                )
            else:
                var if_tok = self._advance()
                var cond = self._parse_expr(
                    interner, diag, PREC_BOOL_OR, stop_at_if=True
                )
                var sp = self._span(
                    if_tok.span.start_byte,
                    self.arena.expr_span(cond).end_byte,
                )
                clauses.append(
                    AstCompClause(
                        is_for=False, target=ExprId.INVALID, expr=cond, span=sp
                    )
                )
        return clauses^

    def _parse_lsquare_expr(
        mut self,
        lsq_span: FileSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        if self._peek().kind == TokenKind.r_square:
            var rsq = self._advance()
            return self.arena.alloc_expr(
                ExprKind.list_lit(SliceSpan.EMPTY),
                self._span(lsq_span.start_byte, rsq.span.end_byte),
            )

        var first = self._parse_starred_or_expr(
            interner, diag, True, PREC_UNPACK, False, False
        )
        if self._peek().kind == TokenKind.kw_for:
            var clauses = self._parse_comp_clauses(interner, diag)
            var rsq_ok = self._expect(
                TokenKind.r_square,
                "E-PARSE-UNCLOSED-BRACKET",
                "expected ']' to close list comprehension",
                diag,
            )
            var end_b = rsq_ok[1].span.end_byte if rsq_ok[
                0
            ] else self._prev_end_byte()
            return self.arena.alloc_expr(
                ExprKind.list_comp(
                    first, self.arena.push_comp_clauses(clauses)
                ),
                self._span(lsq_span.start_byte, end_b),
            )

        var items = List[ExprId]()
        items.append(first)
        while self._consume_if(TokenKind.comma):
            if self._peek().kind == TokenKind.r_square or self._at_end():
                break
            items.append(
                self._parse_starred_or_expr(
                    interner, diag, True, PREC_UNPACK, False, False
                )
            )
        var rsq_ok = self._expect(
            TokenKind.r_square,
            "E-PARSE-UNCLOSED-BRACKET",
            "expected ']' to close list literal",
            diag,
        )
        if not rsq_ok[0]:
            return self.arena.make_error_expr(rsq_ok[2], lsq_span)
        return self.arena.alloc_expr(
            ExprKind.list_lit(self.arena.push_expr_ids(items)),
            self._span(lsq_span.start_byte, rsq_ok[1].span.end_byte),
        )

    def _parse_lbrace_expr(
        mut self,
        lbrace_span: FileSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        if self._peek().kind == TokenKind.r_brace:
            var rb = self._advance()
            return self.arena.alloc_expr(
                ExprKind.dict_lit(SliceSpan.EMPTY),
                self._span(lbrace_span.start_byte, rb.span.end_byte),
            )

        # Check for named-field struct literal: `{field = expr, ...}`
        if (
            self._peek().kind.is_identifier_or_escaped()
            and self._peek(1).kind == TokenKind.equal
        ):
            return self._parse_set_or_struct_init(
                lbrace_span, True, ExprId.INVALID, interner, diag
            )

        # Check for dict unpacking `{**d, ...}`
        if self._peek().kind == TokenKind.star_star:
            return self._parse_dict_lit_tail(
                lbrace_span,
                False,
                ExprId.INVALID,
                ExprId.INVALID,
                interner,
                diag,
            )

        var first = self._parse_starred_or_expr(
            interner, diag, True, PREC_UNPACK, False, False
        )
        if self._consume_if(TokenKind.colon):
            var val = self._parse_expr(interner, diag)
            if self._peek().kind == TokenKind.kw_for:
                var clauses = self._parse_comp_clauses(interner, diag)
                var rb_ok = self._expect(
                    TokenKind.r_brace,
                    "E-PARSE-UNCLOSED-BRACE",
                    "expected '}' to close dict comprehension",
                    diag,
                )
                var end_b = rb_ok[1].span.end_byte if rb_ok[
                    0
                ] else self._prev_end_byte()
                return self.arena.alloc_expr(
                    ExprKind.dict_comp(
                        first, val, self.arena.push_comp_clauses(clauses)
                    ),
                    self._span(lbrace_span.start_byte, end_b),
                )
            return self._parse_dict_lit_tail(
                lbrace_span, True, first, val, interner, diag
            )

        if self._peek().kind == TokenKind.kw_for:
            var clauses = self._parse_comp_clauses(interner, diag)
            var rb_ok = self._expect(
                TokenKind.r_brace,
                "E-PARSE-UNCLOSED-BRACE",
                "expected '}' to close set comprehension",
                diag,
            )
            var end_b = rb_ok[1].span.end_byte if rb_ok[
                0
            ] else self._prev_end_byte()
            return self.arena.alloc_expr(
                ExprKind.set_comp(first, self.arena.push_comp_clauses(clauses)),
                self._span(lbrace_span.start_byte, end_b),
            )

        return self._parse_set_or_struct_init(
            lbrace_span, False, first, interner, diag
        )

    def _parse_dict_lit_tail(
        mut self,
        lbrace_span: FileSpan,
        has_first: Bool,
        first_k: ExprId,
        first_v: ExprId,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var entries = List[AstDictEntry]()
        if has_first:
            var sp = self._span(
                self.arena.expr_span(first_k).start_byte,
                self.arena.expr_span(first_v).end_byte,
            )
            entries.append(
                AstDictEntry(
                    key=first_k,
                    value=first_v,
                    is_kw_field=False,
                    is_unpack=False,
                    span=sp,
                )
            )
            if not self._consume_if(TokenKind.comma):
                var rb_ok = self._expect(
                    TokenKind.r_brace,
                    "E-PARSE-UNCLOSED-BRACE",
                    "expected '}' to close dict literal",
                    diag,
                )
                if not rb_ok[0]:
                    return self.arena.make_error_expr(rb_ok[2], lbrace_span)
                return self.arena.alloc_expr(
                    ExprKind.dict_lit(self.arena.push_dict_entries(entries)),
                    self._span(lbrace_span.start_byte, rb_ok[1].span.end_byte),
                )

        while self._peek().kind != TokenKind.r_brace and not self._at_end():
            if self._peek().kind == TokenKind.star_star:
                var ss = self._advance()
                var val = self._parse_expr(interner, diag, PREC_OR)
                entries.append(
                    AstDictEntry(
                        key=ExprId.INVALID,
                        value=val,
                        is_kw_field=False,
                        is_unpack=True,
                        span=self._span(
                            ss.span.start_byte,
                            self.arena.expr_span(val).end_byte,
                        ),
                    )
                )
            else:
                var k = self._parse_expr(interner, diag)
                var col_ok = self._expect(
                    TokenKind.colon,
                    "E-PARSE-DICT-COLON",
                    "expected ':' after dictionary key",
                    diag,
                )
                if not col_ok[0]:
                    return self.arena.make_error_expr(col_ok[2], lbrace_span)
                var v = self._parse_expr(interner, diag)
                entries.append(
                    AstDictEntry(
                        key=k,
                        value=v,
                        is_kw_field=False,
                        is_unpack=False,
                        span=self._span(
                            self.arena.expr_span(k).start_byte,
                            self.arena.expr_span(v).end_byte,
                        ),
                    )
                )
            if not self._consume_if(TokenKind.comma):
                break

        var rb_ok = self._expect(
            TokenKind.r_brace,
            "E-PARSE-UNCLOSED-BRACE",
            "expected '}' to close dict literal",
            diag,
        )
        if not rb_ok[0]:
            return self.arena.make_error_expr(rb_ok[2], lbrace_span)
        return self.arena.alloc_expr(
            ExprKind.dict_lit(self.arena.push_dict_entries(entries)),
            self._span(lbrace_span.start_byte, rb_ok[1].span.end_byte),
        )

    def _parse_set_or_struct_init(
        mut self,
        lbrace_span: FileSpan,
        parse_first: Bool,
        first_expr: ExprId,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var entries = List[AstDictEntry]()
        if not parse_first and first_expr.is_valid():
            entries.append(
                AstDictEntry(
                    key=ExprId.INVALID,
                    value=first_expr,
                    is_kw_field=False,
                    is_unpack=False,
                    span=self.arena.expr_span(first_expr),
                )
            )
            if not self._consume_if(TokenKind.comma):
                var rb_ok = self._expect(
                    TokenKind.r_brace,
                    "E-PARSE-UNCLOSED-BRACE",
                    "expected '}' to close brace initializer",
                    diag,
                )
                if not rb_ok[0]:
                    return self.arena.make_error_expr(rb_ok[2], lbrace_span)
                return self.arena.alloc_expr(
                    ExprKind.set_init_lit(
                        self.arena.push_dict_entries(entries)
                    ),
                    self._span(lbrace_span.start_byte, rb_ok[1].span.end_byte),
                )

        while self._peek().kind != TokenKind.r_brace and not self._at_end():
            if (
                self._peek().kind.is_identifier_or_escaped()
                and self._peek(1).kind == TokenKind.equal
            ):
                var fld = self._advance()
                _ = self._advance()  # '='
                var key_ref = self.arena.alloc_expr(
                    ExprKind.decl_ref(
                        fld.sym, fld.kind == TokenKind.escaped_identifier
                    ),
                    fld.span,
                )
                var val = self._parse_expr(interner, diag)
                entries.append(
                    AstDictEntry(
                        key=key_ref,
                        value=val,
                        is_kw_field=True,
                        is_unpack=False,
                        span=self._span(
                            fld.span.start_byte,
                            self.arena.expr_span(val).end_byte,
                        ),
                    )
                )
            else:
                var elem = self._parse_starred_or_expr(
                    interner, diag, True, PREC_UNPACK, False, False
                )
                entries.append(
                    AstDictEntry(
                        key=ExprId.INVALID,
                        value=elem,
                        is_kw_field=False,
                        is_unpack=False,
                        span=self.arena.expr_span(elem),
                    )
                )
            if not self._consume_if(TokenKind.comma):
                break

        var rb_ok = self._expect(
            TokenKind.r_brace,
            "E-PARSE-UNCLOSED-BRACE",
            "expected '}' to close brace initializer",
            diag,
        )
        if not rb_ok[0]:
            return self.arena.make_error_expr(rb_ok[2], lbrace_span)
        return self.arena.alloc_expr(
            ExprKind.set_init_lit(self.arena.push_dict_entries(entries)),
            self._span(lbrace_span.start_byte, rb_ok[1].span.end_byte),
        )

    def _parse_call_arg_list(
        mut self,
        end_kind: TokenKind,
        allow_slices: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> List[AstCallArg]:
        var args = List[AstCallArg]()
        while (
            self._peek().kind != end_kind
            and self._peek().kind != TokenKind.newline
            and self._peek().kind != TokenKind.dedent
            and not self._at_end()
        ):
            if self._peek().kind == TokenKind.star_star:
                var ss = self._advance()
                var val = self._parse_expr(interner, diag)
                args.append(
                    AstCallArg(
                        value=val,
                        keyword_sym=0,
                        unpack_style=AstArgUnpackStyle.star_star,
                        span=self._span(
                            ss.span.start_byte,
                            self.arena.expr_span(val).end_byte,
                        ),
                        keyword_span=LocalSpan.EMPTY,
                    )
                )
            elif self._peek().kind == TokenKind.star:
                var st = self._advance()
                var val = self._parse_expr(interner, diag, PREC_OR)
                args.append(
                    AstCallArg(
                        value=val,
                        keyword_sym=0,
                        unpack_style=AstArgUnpackStyle.star,
                        span=self._span(
                            st.span.start_byte,
                            self.arena.expr_span(val).end_byte,
                        ),
                        keyword_span=LocalSpan.EMPTY,
                    )
                )
            elif (
                self._peek().kind.is_identifier_or_escaped()
                or self._peek().kind == TokenKind.kw_ref
            ) and self._peek(1).kind == TokenKind.equal:
                var kw_tok = self._advance()
                _ = self._advance()  # '='
                var val: ExprId
                if allow_slices and self._peek().kind == TokenKind.colon:
                    val = self._parse_slice_suffix(
                        ExprId.INVALID,
                        self._peek().span.start_byte,
                        interner,
                        diag,
                    )
                else:
                    val = self._parse_expr(interner, diag)
                    if allow_slices and self._peek().kind == TokenKind.colon:
                        val = self._parse_slice_suffix(
                            val,
                            self.arena.expr_span(val).start_byte,
                            interner,
                            diag,
                        )
                args.append(
                    AstCallArg(
                        value=val,
                        keyword_sym=kw_tok.sym,
                        unpack_style=AstArgUnpackStyle.keyword,
                        span=self._span(
                            kw_tok.span.start_byte,
                            self.arena.expr_span(val).end_byte,
                        ),
                        keyword_span=LocalSpan(
                            kw_tok.span.start_byte, kw_tok.span.end_byte
                        ),
                    )
                )
            elif allow_slices and self._peek().kind == TokenKind.colon:
                var slice_e = self._parse_slice_suffix(
                    ExprId.INVALID,
                    self._peek().span.start_byte,
                    interner,
                    diag,
                )
                args.append(
                    AstCallArg(
                        value=slice_e,
                        keyword_sym=0,
                        unpack_style=AstArgUnpackStyle.positional,
                        span=self.arena.expr_span(slice_e),
                        keyword_span=LocalSpan.EMPTY,
                    )
                )
            else:
                var val = self._parse_expr(interner, diag)
                if allow_slices and self._peek().kind == TokenKind.colon:
                    val = self._parse_slice_suffix(
                        val,
                        self.arena.expr_span(val).start_byte,
                        interner,
                        diag,
                    )
                elif (
                    not allow_slices
                    and len(args) == 0
                    and self._peek().kind == TokenKind.kw_for
                ):
                    var clauses = self._parse_comp_clauses(interner, diag)
                    var sp = self._span(
                        self.arena.expr_span(val).start_byte,
                        self._prev_end_byte(),
                    )
                    val = self.arena.alloc_expr(
                        ExprKind.list_comp(
                            val, self.arena.push_comp_clauses(clauses)
                        ),
                        sp,
                    )
                args.append(
                    AstCallArg(
                        value=val,
                        keyword_sym=0,
                        unpack_style=AstArgUnpackStyle.positional,
                        span=self.arena.expr_span(val),
                        keyword_span=LocalSpan.EMPTY,
                    )
                )

            if not self._consume_if(TokenKind.comma):
                break
        return args^

    def _parse_slice_suffix(
        mut self,
        start_expr: ExprId,
        start_byte: UInt32,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var col1 = self._advance()  # ':'
        var stop_expr = ExprId.INVALID
        var step_expr = ExprId.INVALID
        var end_b = col1.span.end_byte

        var k = self._peek().kind
        if (
            k != TokenKind.colon
            and k != TokenKind.comma
            and k != TokenKind.r_square
            and not self._at_end()
        ):
            stop_expr = self._parse_expr(interner, diag)
            end_b = self.arena.expr_span(stop_expr).end_byte

        if self._consume_if(TokenKind.colon):
            end_b = self._prev_end_byte()
            var k2 = self._peek().kind
            if (
                k2 != TokenKind.comma
                and k2 != TokenKind.r_square
                and not self._at_end()
            ):
                step_expr = self._parse_expr(interner, diag)
                end_b = self.arena.expr_span(step_expr).end_byte

        return self.arena.alloc_expr(
            ExprKind.slice_lit(start_expr, stop_expr, step_expr),
            self._span(start_byte, end_b),
        )

    def _parse_call_suffix(
        mut self,
        callee: ExprId,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var lp = self._advance()  # '('
        var args = self._parse_call_arg_list(
            TokenKind.r_paren, False, interner, diag
        )
        var rp_ok = self._expect(
            TokenKind.r_paren,
            "E-PARSE-UNCLOSED-CALL",
            "expected ')' in call argument list",
            diag,
        )
        if not rp_ok[0]:
            self.arena.has_errors = True
            var end_b = lp.span.end_byte
            if len(args) > 0 and args[len(args) - 1].span.end_byte > end_b:
                end_b = args[len(args) - 1].span.end_byte
            if self._prev_end_byte() > end_b:
                end_b = self._prev_end_byte()
            var sp = self._span(self.arena.expr_span(callee).start_byte, end_b)
            var eid = self.arena.alloc_expr(
                ExprKind.call(callee, self.arena.push_call_args(args)), sp
            )
            self.arena.set_call_delim_meta(
                eid, CallDelimMeta(lp.span.start_byte, CallDelimMeta.UNCLOSED)
            )
            self.arena.set_partial_expr_diag(eid, rp_ok[2])
            return eid
        var sp = self._span(
            self.arena.expr_span(callee).start_byte,
            rp_ok[1].span.end_byte,
        )
        var eid = self.arena.alloc_expr(
            ExprKind.call(callee, self.arena.push_call_args(args)), sp
        )
        self.arena.set_call_delim_meta(
            eid, CallDelimMeta(lp.span.start_byte, rp_ok[1].span.start_byte)
        )
        return eid

    def _parse_subscript_suffix(
        mut self,
        base: ExprId,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> ExprId:
        var lsq = self._advance()  # '['
        var args = self._parse_call_arg_list(
            TokenKind.r_square, True, interner, diag
        )
        var rsq_ok = self._expect(
            TokenKind.r_square,
            "E-PARSE-UNCLOSED-SUBSCRIPT",
            "expected ']' in subscript expression",
            diag,
        )
        if not rsq_ok[0]:
            self.arena.has_errors = True
            var end_b = lsq.span.end_byte
            if len(args) > 0 and args[len(args) - 1].span.end_byte > end_b:
                end_b = args[len(args) - 1].span.end_byte
            if self._prev_end_byte() > end_b:
                end_b = self._prev_end_byte()
            var sp = self._span(self.arena.expr_span(base).start_byte, end_b)
            var eid = self.arena.alloc_expr(
                ExprKind.subscript(base, self.arena.push_call_args(args)), sp
            )
            self.arena.set_call_delim_meta(
                eid, CallDelimMeta(lsq.span.start_byte, CallDelimMeta.UNCLOSED)
            )
            self.arena.set_partial_expr_diag(eid, rsq_ok[2])
            return eid
        var sp = self._span(
            self.arena.expr_span(base).start_byte,
            rsq_ok[1].span.end_byte,
        )
        var eid = self.arena.alloc_expr(
            ExprKind.subscript(base, self.arena.push_call_args(args)), sp
        )
        self.arena.set_call_delim_meta(
            eid, CallDelimMeta(lsq.span.start_byte, rsq_ok[1].span.start_byte)
        )
        return eid

    def _parse_magic_call(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var kw_tok = self._advance()
        var mkind = _is_magic_kw(kw_tok.kind).value()
        if (
            mkind == AstMagicKind.is_run_in_comptime_interpreter
            and self._peek().kind != TokenKind.l_paren
        ):
            return self.arena.alloc_expr(
                ExprKind.magic_call(mkind, SliceSpan.EMPTY), kw_tok.span
            )
        var lp_ok = self._expect(
            TokenKind.l_paren,
            "E-PARSE-MAGIC-PAREN",
            "expected '(' after builtin intrinsic",
            diag,
        )
        if not lp_ok[0]:
            return self.arena.make_error_expr(lp_ok[2], kw_tok.span)
        var args = self._parse_call_arg_list(
            TokenKind.r_paren, False, interner, diag
        )
        var rp_ok = self._expect(
            TokenKind.r_paren,
            "E-PARSE-UNCLOSED-CALL",
            "expected ')' in builtin intrinsic call",
            diag,
        )
        if not rp_ok[0]:
            self.arena.has_errors = True
            var end_b = lp_ok[1].span.end_byte
            if len(args) > 0 and args[len(args) - 1].span.end_byte > end_b:
                end_b = args[len(args) - 1].span.end_byte
            if self._prev_end_byte() > end_b:
                end_b = self._prev_end_byte()
            var eid = self.arena.alloc_expr(
                ExprKind.magic_call(mkind, self.arena.push_call_args(args)),
                self._span(kw_tok.span.start_byte, end_b),
            )
            self.arena.set_call_delim_meta(
                eid,
                CallDelimMeta(lp_ok[1].span.start_byte, CallDelimMeta.UNCLOSED),
            )
            self.arena.set_partial_expr_diag(eid, rp_ok[2])
            return eid
        var eid = self.arena.alloc_expr(
            ExprKind.magic_call(mkind, self.arena.push_call_args(args)),
            self._span(kw_tok.span.start_byte, rp_ok[1].span.end_byte),
        )
        self.arena.set_call_delim_meta(
            eid,
            CallDelimMeta(lp_ok[1].span.start_byte, rp_ok[1].span.start_byte),
        )
        return eid

    def _parse_ref_origin_opt(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        if not self._consume_if(TokenKind.l_square):
            return ExprId.INVALID
        var origin_e = self._parse_expr_list(interner, diag)
        var rsq_ok = self._expect(
            TokenKind.r_square,
            "E-PARSE-REF-ORIGIN-RBRACKET",
            "expected ']' after 'ref' origin",
            diag,
        )
        if not rsq_ok[0]:
            return self.arena.make_error_expr(rsq_ok[2], self._cur_diag_span())
        return origin_e

    def _parse_arg_or_param_list(
        mut self,
        end_kind: TokenKind,
        is_param_list: Bool,
        is_fn_type: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> Tuple[Bool, List[AstParamSpec]]:
        var specs = List[AstParamSpec]()
        var seen_double_slash = False
        var seen_pos_slash = False
        var seen_star = False
        var seen_varargs = False
        var seen_kwargs = False
        var current_passing = (
            AstPassingKind.infer_only if is_param_list else AstPassingKind.pos_or_kw
        )

        if self._peek().kind == end_kind:
            return (True, specs^)

        while (
            self._peek().kind != end_kind
            and self._peek().kind != TokenKind.newline
            and self._peek().kind != TokenKind.dedent
            and not self._at_end()
        ):
            var item_start = self._peek().span.start_byte

            # `//` inferred parameter separator
            if self._peek().kind == TokenKind.slash_slash:
                var ds_tok = self._advance()
                if not is_param_list:
                    _ = self._emit_error(
                        diag,
                        ds_tok.span,
                        "E-PARSE-SLASH-SLASH-IN-ARGS",
                        "'//' is only allowed in parameter lists '[...]'",
                    )
                elif len(specs) == 0:
                    _ = self._emit_error(
                        diag,
                        ds_tok.span,
                        "E-PARSE-LEADING-SLASH-SLASH",
                        "expected parameter before '//'",
                    )
                elif seen_double_slash or seen_pos_slash or seen_star:
                    _ = self._emit_error(
                        diag,
                        ds_tok.span,
                        "E-PARSE-DUP-SLASH-SLASH",
                        "duplicate or misplaced '//' in parameter list",
                    )
                else:
                    seen_double_slash = True
                    current_passing = AstPassingKind.pos_or_kw
                if not self._consume_if(TokenKind.comma):
                    break
                continue

            # `/` positional-only separator
            if self._peek().kind == TokenKind.slash:
                var sl_tok = self._advance()
                if seen_pos_slash or seen_star or len(specs) == 0:
                    _ = self._emit_error(
                        diag,
                        sl_tok.span,
                        "E-PARSE-BAD-POS-SLASH",
                        "invalid '/' separator in parameter/argument list",
                    )
                else:
                    seen_pos_slash = True
                    for idx in range(len(specs)):
                        if specs[idx].passing == AstPassingKind.pos_or_kw or (
                            not seen_double_slash
                            and specs[idx].passing == AstPassingKind.infer_only
                        ):
                            specs[idx].passing = AstPassingKind.pos_only
                    if current_passing == AstPassingKind.infer_only:
                        current_passing = AstPassingKind.pos_or_kw
                if not self._consume_if(TokenKind.comma):
                    break
                continue

            # Bare `*` keyword-only separator
            if self._peek().kind == TokenKind.star and (
                self._peek(1).kind == TokenKind.comma
                or self._peek(1).kind == end_kind
            ):
                var st_tok = self._advance()
                if seen_star or seen_varargs:
                    _ = self._emit_error(
                        diag,
                        st_tok.span,
                        "param-two-star-markers",
                        "cannot have two '*' markers in the same argument list",
                    )
                else:
                    seen_star = True
                    current_passing = AstPassingKind.kw_only
                if not self._consume_if(TokenKind.comma):
                    break
                continue

            # Parse optional convention: out, mut, imm, read, var, deinit, ref[origin]
            # Note: inside `[...]`, soft keywords `out`/`mut`/`imm`/`read`/`deinit`
            # followed by `:` or `=` or `,` or `]` are parameter names, not conventions!
            var conv = AstArgConvention.unspecified
            var ref_origin = ExprId.INVALID
            var conv_tok = self._peek()
            var kw_span = LocalSpan.EMPTY

            var next_k = self._peek(1).kind
            var is_param_name_clash = is_param_list and (
                next_k == TokenKind.colon
                or next_k == TokenKind.equal
                or next_k == TokenKind.comma
                or next_k == end_kind
            )
            if not is_param_name_clash:
                if conv_tok.kind == TokenKind.kw_var:
                    _ = self._advance()
                    conv = AstArgConvention.owned_var
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                elif conv_tok.kind == TokenKind.kw_ref:
                    _ = self._advance()
                    conv = AstArgConvention.ref_arg
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                    ref_origin = self._parse_ref_origin_opt(interner, diag)
                elif self._consume_if_soft_kw(interner, "out"):
                    conv = AstArgConvention.out
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                    if not is_param_list:
                        ref_origin = self._parse_ref_origin_opt(interner, diag)
                elif self._consume_if_soft_kw(interner, "mut"):
                    conv = AstArgConvention.mut
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                elif self._consume_if_soft_kw(interner, "imm"):
                    conv = AstArgConvention.imm
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                elif self._consume_if_soft_kw(interner, "read"):
                    conv = AstArgConvention.read_deprecated
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                elif self._consume_if_soft_kw(interner, "deinit"):
                    conv = AstArgConvention.deinit_arg
                    kw_span = LocalSpan(
                        conv_tok.span.start_byte, conv_tok.span.end_byte
                    )
                    if is_fn_type:
                        _ = self._emit_error(
                            diag,
                            conv_tok.span,
                            "E-PARSE-DEINIT-FN-TYPE",
                            (
                                "'deinit' convention is not allowed in function"
                                " types"
                            ),
                        )

            # Check for `*args` or `**kwargs`
            var passing = current_passing
            var is_variadic_star = False
            var is_variadic_kw = False
            if self._peek().kind == TokenKind.star_star:
                var ss_tok = self._advance()
                if is_param_list:
                    _ = self._emit_error(
                        diag,
                        ss_tok.span,
                        "E-PARSE-KWARGS-IN-PARAMS",
                        (
                            "'**' keyword variadic parameters are not allowed"
                            " in '[...]'"
                        ),
                    )
                if seen_kwargs:
                    _ = self._emit_error(
                        diag,
                        ss_tok.span,
                        "E-PARSE-DUP-KWARGS",
                        "duplicate '**' parameter",
                    )
                seen_kwargs = True
                is_variadic_kw = True
                passing = AstPassingKind.variadic_kw
            elif self._peek().kind == TokenKind.star:
                var st_tok = self._advance()
                if seen_star or seen_varargs:
                    _ = self._emit_error(
                        diag,
                        st_tok.span,
                        "param-two-star-markers",
                        "cannot have two '*' markers in the same argument list",
                    )
                seen_star = True
                seen_varargs = True
                is_variadic_star = True
                passing = AstPassingKind.variadic_pos
                current_passing = AstPassingKind.kw_only

            # Name or unnamed type (in fn_type)
            var name_sym: UInt32 = 0
            var name_span = LocalSpan.EMPTY
            var type_expr = ExprId.INVALID
            var default_expr = ExprId.INVALID

            if is_fn_type:
                # In fn_type: `def(Int, mut a: String, *args: *Ts)` — lookahead if `name :` or `name ,`?
                # Wait: in `def(Int)`, `Int` is a type, NOT a name!
                # A parameter has a name iff it is followed by `:` (or `=`!).
                if (
                    self._peek().kind.is_identifier_or_escaped()
                    or self._peek().kind == TokenKind.kw_underscore
                ) and (
                    self._peek(1).kind == TokenKind.colon
                    or self._peek(1).kind == TokenKind.equal
                ):
                    var ntok = self._advance()
                    name_sym = ntok.sym
                    name_span = LocalSpan(
                        ntok.span.start_byte, ntok.span.end_byte
                    )
                elif is_variadic_star or is_variadic_kw:
                    if self._peek().kind.is_identifier_or_escaped():
                        var ntok = self._advance()
                        name_sym = ntok.sym
                        name_span = LocalSpan(
                            ntok.span.start_byte, ntok.span.end_byte
                        )
                    else:
                        type_expr = self._parse_expr(interner, diag)
                else:
                    type_expr = self._parse_expr(interner, diag)
            else:
                if (
                    self._peek().kind.is_identifier_or_escaped()
                    or self._peek().kind == TokenKind.kw_underscore
                ):
                    var ntok = self._advance()
                    name_sym = ntok.sym
                    name_span = LocalSpan(
                        ntok.span.start_byte, ntok.span.end_byte
                    )
                else:
                    var sp = self._cur_diag_span()
                    _ = self._emit_error(
                        diag,
                        sp,
                        "E-PARSE-EXPECTED-PARAM-NAME",
                        "expected parameter or argument name",
                    )
                    return (False, specs^)

            # Optional `: Type` (including `: *Ts` pack type)
            if self._consume_if(TokenKind.colon):
                if is_variadic_star and self._peek().kind == TokenKind.star:
                    var pack_star = self._advance()
                    var pack_inner = self._parse_expr(interner, diag)
                    type_expr = self.arena.alloc_expr(
                        ExprKind.unary_op(AstUnaryOp.unpack_star, pack_inner),
                        self._span(
                            pack_star.span.start_byte,
                            self.arena.expr_span(pack_inner).end_byte,
                        ),
                    )
                    passing = AstPassingKind.variadic_pack
                else:
                    type_expr = self._parse_expr(interner, diag)

            # Optional `= Default`
            if self._consume_if(TokenKind.equal):
                default_expr = self._parse_expr(interner, diag)

            var end_b = self._prev_end_byte()
            specs.append(
                AstParamSpec(
                    name_sym=name_sym,
                    convention=conv,
                    ref_origin_expr=ref_origin,
                    passing=passing,
                    type_expr=type_expr,
                    default_expr=default_expr,
                    span=self._span(item_start, end_b),
                    kw_span=kw_span,
                    name_span=name_span,
                )
            )

            if not self._consume_if(TokenKind.comma):
                break

        if is_param_list and not seen_double_slash:
            for idx in range(len(specs)):
                if specs[idx].passing == AstPassingKind.infer_only:
                    specs[idx].passing = AstPassingKind.pos_or_kw

        return (True, specs^)

    def _parse_optional_param_list(
        mut self,
        is_fn_type: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> Tuple[Bool, SliceSpan]:
        if not self._consume_if(TokenKind.l_square):
            return (True, SliceSpan.EMPTY)
        var parsed = self._parse_arg_or_param_list(
            TokenKind.r_square, True, is_fn_type, interner, diag
        )
        var rsq_ok = self._expect(
            TokenKind.r_square,
            "E-PARSE-UNCLOSED-PARAMS",
            "expected ']' after parameter list",
            diag,
        )
        if not rsq_ok[0]:
            return (False, SliceSpan.EMPTY)
        return (parsed[0], self.arena.push_params(parsed[1]))

    def _parse_effects(
        mut self,
        is_fn_type: Bool,
        mut is_raising: Bool,
        mut error_type: ExprId,
        mut is_thin: Bool,
        mut abi_sym: UInt32,
        mut abi_expr: ExprId,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> Bool:
        while self._peek().kind == TokenKind.identifier:
            var tok = self._peek()
            var sp_str = interner.resolve_ref(tok.sym)[byte=0:]
            if not _is_soft_effect_kw(sp_str):
                break
            if sp_str == "where" or sp_str == "__accesses":
                break
            if sp_str == "raises":
                _ = self._advance()
                if is_raising:
                    _ = self._emit_error(
                        diag,
                        tok.span,
                        "E-PARSE-DUP-EFFECT",
                        "duplicate 'raises' effect",
                    )
                is_raising = True
                if abi_sym != 0 and interner.resolve_ref(abi_sym) == "C":
                    _ = self._emit_error(
                        diag,
                        tok.span,
                        "E-PARSE-CABI-RAISES",
                        "'abi(\"C\")' function may not be marked 'raises'",
                    )
                var nxt = self._peek()
                var nxt_is_effect = (
                    nxt.kind == TokenKind.identifier
                    and _is_soft_effect_kw(
                        interner.resolve_ref(nxt.sym)[byte=0:]
                    )
                )
                if (
                    not nxt_is_effect
                    and not nxt.is_start_of_line()
                    and nxt.kind != TokenKind.l_brace
                    and _is_primary_expr_start(nxt.kind)
                ):
                    error_type = self._parse_expr(interner, diag, PREC_PRIMARY)
            elif sp_str == "thin":
                _ = self._advance()
                if not is_fn_type:
                    _ = self._emit_error(
                        diag,
                        tok.span,
                        "E-PARSE-THIN-ONLY-FN-TYPE",
                        (
                            "function effect 'thin' may only be used on"
                            " function types"
                        ),
                    )
                elif is_thin:
                    _ = self._emit_error(
                        diag,
                        tok.span,
                        "E-PARSE-DUP-EFFECT",
                        "duplicate 'thin' effect",
                    )
                is_thin = True
            elif sp_str == "capturing" or sp_str == "escaping":
                _ = self._advance()
                _ = self._emit_error(
                    diag,
                    tok.span,
                    "E-PARSE-REMOVED-EFFECT",
                    "removed function effect; use a closure capture list '{}'",
                )
                return False
            elif sp_str == "register_passable":
                _ = self._advance()
                _ = diag.emit(
                    "W-PARSE-DEPRECATED-EFFECT",
                    tok.span,
                    (
                        "'register_passable' effect is deprecated; use"
                        " 'RegisterPassable & def(...)'"
                    ),
                    DiagnosticSeverity.warning,
                )
            elif sp_str == "abi":
                var abi_kw = self._advance()
                var lp_ok = self._expect(
                    TokenKind.l_paren,
                    "E-PARSE-ABI-PAREN",
                    "expected '(' after 'abi'",
                    diag,
                )
                if not lp_ok[0]:
                    return False
                if abi_expr.is_valid():
                    _ = self._emit_error(
                        diag,
                        abi_kw.span,
                        "E-PARSE-DUP-EFFECT",
                        (
                            "'abi()' effect was already specified; remove the"
                            " duplicate"
                        ),
                    )
                # `abi(<expr>)`: a `CallingConvention` expression such as
                # `.c` / `.mojo` / `CallingConvention.c`, or the legacy
                # string literal form `"C"` / `"Mojo"`.
                abi_expr = self._parse_expr(interner, diag)
                abi_sym = self._abi_sym_from_expr(abi_expr, interner)
                var rp_ok = self._expect(
                    TokenKind.r_paren,
                    "E-PARSE-ABI-RPAREN",
                    "expected ')' after 'abi' operand",
                    diag,
                )
                if not rp_ok[0]:
                    return False
        return True

    def _abi_sym_from_expr(
        mut self, eid: ExprId, mut interner: StringInterner
    ) -> UInt32:
        """Normalizes an `abi(...)` operand to a legacy calling-convention
        symbol (`"C"` / `"Mojo"`), or 0 when it is not statically obvious.
        """
        var u = self.arena.unwrap_parens(eid)
        if not u.is_valid():
            return 0
        var name_sym: UInt32
        match self.arena.get_expr(u).kind:
            case .string_lit(syms_span, _):
                if syms_span.count == 1:
                    var raw = interner.resolve(
                        self.arena.view_syms(syms_span)[0]
                    )
                    if raw.byte_length() >= 2:
                        return interner.intern(
                            raw[byte = 1 : raw.byte_length() - 1]
                        )
                return 0
            case .inferred_attr_ref(msym, _):
                name_sym = msym
            case .attr_ref(_, msym, _):
                name_sym = msym
            case _:
                return 0
        var nm = interner.resolve(name_sym)
        if nm == "c" or nm == "C":
            return interner.intern("C")
        if nm == "mojo" or nm == "Mojo":
            return interner.intern("Mojo")
        return 0

    def _skip_past_close_paren(mut self):
        """Error recovery: skip to (and consume) the `)` closing the current
        parenthesized group, without crossing a statement boundary."""
        var depth = 0
        while not self._at_end():
            var k = self._peek().kind
            if (
                k == TokenKind.l_paren
                or k == TokenKind.l_square
                or k == TokenKind.l_brace
            ):
                depth += 1
            elif (
                k == TokenKind.r_paren
                or k == TokenKind.r_square
                or k == TokenKind.r_brace
            ):
                if depth == 0:
                    if k == TokenKind.r_paren:
                        _ = self._advance()
                    return
                depth -= 1
            elif depth == 0 and (
                k == TokenKind.newline
                or k == TokenKind.colon
                or k == TokenKind.dedent
            ):
                return
            _ = self._advance()

    def _parse_accesses_clause(
        mut self,
        mut nested_origin_access: UInt8,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> SliceSpan:
        """Parses zero or more `__accesses(...)` clauses (MojoParser
        `ParsedArgumentList::parseAccessesIfPresent`, `Signatures.cpp:1926`).

        Accepts `__accesses("__unsafe_nested_origins_read_only"|
        "__unsafe_nested_origins_read_none")` (sets `nested_origin_access` to
        1 / 2) and `__accesses(none|imm|mut <path>, ... [,])`. Returns the
        `SliceSpan[AstAccessSpec]` of refined specifiers.
        """
        var specs = List[AstAccessSpec]()
        while self._is_soft_kw(interner, "__accesses"):
            var kw_tok = self._advance()
            var lp_ok = self._expect(
                TokenKind.l_paren,
                "E-PARSE-ACCESSES-LPAREN",
                "expected '(' after '__accesses'",
                diag,
            )
            if not lp_ok[0]:
                break
            var already_specified = nested_origin_access != 0 or len(specs) > 0

            # Temporary string form used by the nested-origin promise.
            if self._peek().kind == TokenKind.string_lit:
                var s_tok = self._advance()
                var raw = interner.resolve(s_tok.sym)
                var rp_s = self._expect(
                    TokenKind.r_paren,
                    "E-PARSE-ACCESSES-RPAREN",
                    "expected ')' after access-set string",
                    diag,
                )
                if not rp_s[0]:
                    self._skip_past_close_paren()
                var inner = String("")
                if raw.byte_length() >= 2:
                    inner = String(raw[byte = 1 : raw.byte_length() - 1])
                if (
                    inner != "__unsafe_nested_origins_read_only"
                    and inner != "__unsafe_nested_origins_read_none"
                ):
                    _ = self._emit_error(
                        diag,
                        kw_tok.span,
                        "E-PARSE-ACCESSES-UNSUPPORTED",
                        String("unsupported experimental access set ", raw),
                    )
                    continue
                if already_specified:
                    _ = self._emit_error(
                        diag,
                        kw_tok.span,
                        "E-PARSE-ACCESSES-DUP",
                        "'__accesses' clause was already specified",
                    )
                nested_origin_access = UInt8(
                    1
                ) if inner == "__unsafe_nested_origins_read_only" else UInt8(2)
                continue

            if already_specified:
                _ = self._emit_error(
                    diag,
                    kw_tok.span,
                    "E-PARSE-ACCESSES-DUP",
                    "'__accesses' clause was already specified",
                )
            if self._consume_if(TokenKind.r_paren):
                _ = self._emit_error(
                    diag,
                    kw_tok.span,
                    "E-PARSE-ACCESSES-EMPTY",
                    "'__accesses' requires at least one access specifier",
                )
                continue

            while True:
                var spec_tok = self._peek()
                var kind: UInt8
                if self._consume_if_soft_kw(interner, "none"):
                    kind = 0
                elif self._consume_if_soft_kw(interner, "imm"):
                    kind = 1
                elif self._consume_if_soft_kw(interner, "mut"):
                    kind = 2
                else:
                    _ = self._emit_error(
                        diag,
                        self._cur_diag_span(),
                        "E-PARSE-ACCESSES-SPEC",
                        "expected 'none', 'imm', or 'mut' access specifier",
                    )
                    self._skip_past_close_paren()
                    break
                var oe = self._parse_expr(interner, diag, PREC_PRIMARY)
                specs.append(
                    AstAccessSpec(
                        kind=kind,
                        origin_expr=oe,
                        span=self._span(
                            spec_tok.span.start_byte, self._prev_end_byte()
                        ),
                    )
                )
                if self._consume_if(TokenKind.r_paren):
                    break
                if not self._consume_if(TokenKind.comma):
                    _ = self._emit_error(
                        diag,
                        self._cur_diag_span(),
                        "E-PARSE-ACCESSES-COMMA",
                        "expected ',' or ')' after access specifier",
                    )
                    self._skip_past_close_paren()
                    break
                if self._consume_if(TokenKind.r_paren):
                    break
        return self.arena.push_access_specs(specs)

    def _parse_bare_lambda_args(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> List[AstParamSpec]:
        """Parses an unparenthesized, untyped lambda argument list
        `lambda x, y=1: ...` (MojoParser `kBareLambdaArgList`), stopping at
        `:`, `->`, or `{`."""
        var specs = List[AstParamSpec]()
        while (
            self._peek().kind.is_identifier_or_escaped()
            or self._peek().kind == TokenKind.kw_underscore
        ):
            var name_tok = self._advance()
            var default_expr = ExprId.INVALID
            if self._consume_if(TokenKind.equal):
                default_expr = self._parse_expr(interner, diag)
            specs.append(
                AstParamSpec(
                    name_sym=name_tok.sym,
                    convention=AstArgConvention.unspecified,
                    ref_origin_expr=ExprId.INVALID,
                    passing=AstPassingKind.pos_or_kw,
                    type_expr=ExprId.INVALID,
                    default_expr=default_expr,
                    span=self._span(
                        name_tok.span.start_byte, self._prev_end_byte()
                    ),
                    kw_span=LocalSpan.EMPTY,
                    name_span=LocalSpan(
                        name_tok.span.start_byte, name_tok.span.end_byte
                    ),
                )
            )
            if self._peek().kind == TokenKind.colon:
                break
            if not self._consume_if(TokenKind.comma):
                var k = self._peek().kind
                if k != TokenKind.minus_greater and k != TokenKind.l_brace:
                    _ = self._emit_error(
                        diag,
                        self._cur_diag_span(),
                        "E-PARSE-BARE-LAMBDA",
                        (
                            "bare lambda arguments must be untyped names; use"
                            " 'lambda (x: T): expr' for typed arguments"
                        ),
                    )
                break
        return specs^

    def _parse_capture_list(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> Tuple[Bool, Bool, AstCaptureConv, SliceSpan]:
        """Return (ok, has_capture_list, default_capture, SliceSpan[AstCaptureItem]).
        """
        if not self._consume_if(TokenKind.l_brace):
            return (
                True,
                False,
                AstCaptureConv.unspecified,
                SliceSpan.EMPTY,
            )

        var captures = List[AstCaptureItem]()
        var default_cap = AstCaptureConv.unspecified

        while (
            self._peek().kind != TokenKind.r_brace
            and self._peek().kind != TokenKind.newline
            and self._peek().kind != TokenKind.dedent
            and not self._at_end()
        ):
            var conv_tok = self._peek()
            var item_start = conv_tok.span.start_byte
            var conv = AstCaptureConv.unspecified
            var kw_span = LocalSpan.EMPTY

            if self._consume_if(TokenKind.kw_var):
                kw_span = LocalSpan(
                    conv_tok.span.start_byte, conv_tok.span.end_byte
                )
                if self._consume_if(TokenKind.caret):
                    conv = AstCaptureConv.var_move
                else:
                    conv = AstCaptureConv.var_copy
            elif self._consume_if_soft_kw(interner, "mut"):
                kw_span = LocalSpan(
                    conv_tok.span.start_byte, conv_tok.span.end_byte
                )
                conv = AstCaptureConv.mut
            elif self._consume_if_soft_kw(interner, "imm"):
                kw_span = LocalSpan(
                    conv_tok.span.start_byte, conv_tok.span.end_byte
                )
                conv = AstCaptureConv.imm
            elif self._consume_if_soft_kw(interner, "read"):
                kw_span = LocalSpan(
                    conv_tok.span.start_byte, conv_tok.span.end_byte
                )
                conv = AstCaptureConv.read_deprecated
            elif self._consume_if(TokenKind.kw_ref):
                kw_span = LocalSpan(
                    conv_tok.span.start_byte, conv_tok.span.end_byte
                )
                conv = AstCaptureConv.ref_cap

            if self._peek().kind.is_identifier_or_escaped():
                var name_tok = self._advance()
                if self._consume_if(TokenKind.caret):
                    if (
                        conv != AstCaptureConv.var_copy
                        and conv != AstCaptureConv.unspecified
                    ):
                        _ = self._emit_error(
                            diag,
                            name_tok.span,
                            "E-PARSE-CAPTURE-CARET",
                            "'^' in capture list requires 'var' convention",
                        )
                        return (False, True, default_cap, SliceSpan.EMPTY)
                    conv = AstCaptureConv.var_move
                elif conv == AstCaptureConv.unspecified:
                    conv = AstCaptureConv.imm
                captures.append(
                    AstCaptureItem(
                        name_sym=name_tok.sym,
                        convention=conv,
                        span=self._span(item_start, self._prev_end_byte()),
                        kw_span=kw_span,
                        name_span=LocalSpan(
                            name_tok.span.start_byte, name_tok.span.end_byte
                        ),
                    )
                )
            elif conv != AstCaptureConv.unspecified:
                if default_cap != AstCaptureConv.unspecified:
                    _ = self._emit_error(
                        diag,
                        self._cur_diag_span(),
                        "E-PARSE-DUP-DEFAULT-CAPTURE",
                        "duplicate default capture convention in capture list",
                    )
                    return (False, True, default_cap, SliceSpan.EMPTY)
                default_cap = conv
            else:
                _ = self._emit_error(
                    diag,
                    self._cur_diag_span(),
                    "E-PARSE-BAD-CAPTURE",
                    "expected capture convention or identifier in capture list",
                )
                return (False, True, default_cap, SliceSpan.EMPTY)

            if not self._consume_if(TokenKind.comma):
                break

        var rb_ok = self._expect(
            TokenKind.r_brace,
            "E-PARSE-UNCLOSED-CAPTURE",
            "expected '}' to close capture list",
            diag,
        )
        if not rb_ok[0]:
            return (False, True, default_cap, SliceSpan.EMPTY)
        return (True, True, default_cap, self.arena.push_captures(captures))

    def _parse_return_type_if_present(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        if not self._consume_if(TokenKind.minus_greater):
            return ExprId.INVALID
        var ref_origin = ExprId.INVALID
        var is_ref = False
        if self._peek().kind == TokenKind.kw_ref:
            var ref_tok = self._advance()
            is_ref = True
            ref_origin = self._parse_ref_origin_opt(interner, diag)
            if not ref_origin.is_valid():
                _ = self._emit_error(
                    diag,
                    ref_tok.span,
                    "E-PARSE-REF-RET-ORIGIN",
                    "'ref' return type requires an origin specifier '[origin]'",
                )
        var ty = self._parse_expr(
            interner, diag, PREC_UNPACK, stop_at_where=True
        )
        if is_ref and ref_origin.is_valid():
            var sp = self._span(
                self.arena.expr_span(ref_origin).start_byte,
                self.arena.expr_span(ty).end_byte,
            )
            return self.arena.alloc_expr(
                ExprKind.binary_op(AstBinaryOp.type_pat, ref_origin, ty), sp
            )
        return ty

    def _parse_else_msg(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var msg_expr = self._parse_expr(interner, diag)
        var unwrapped = self.arena.unwrap_parens(msg_expr)
        match self.arena.get_expr(unwrapped).kind:
            case .string_lit(_, _):
                return msg_expr
            case _:
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(msg_expr),
                    "E-PARSE-ELSE-MSG-NOT-STR",
                    "the message after 'else' must be a string literal",
                )
                return msg_expr

    def _parse_where_clauses(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> SliceSpan:
        if not self._is_soft_kw(interner, "where"):
            return SliceSpan.EMPTY
        var where_tok = self._advance()
        var clauses = List[AstConstraint]()
        while not self._at_end():
            var c_start = self._peek().span.start_byte
            var parsed = self._parse_expr(interner, diag, stop_at_where=True)
            var wt = self._extract_where_paren_tuple(parsed, diag)
            var cond = wt[0]
            var msg = wt[1]

            if self._is_in_stmt() and self._peek().kind == TokenKind.kw_else:
                var else_tok = self._advance()
                if msg.is_valid():
                    _ = self._emit_error(
                        diag,
                        else_tok.span,
                        "E-PARSE-WHERE-DUP-MSG",
                        "a 'where' clause takes at most one message",
                    )
                    _ = self._parse_else_msg(interner, diag)
                else:
                    msg = self._parse_else_msg(interner, diag)

            var end_b = self._prev_end_byte()
            clauses.append(
                AstConstraint(
                    condition=cond,
                    else_msg_expr=msg,
                    span=self._span(
                        c_start if len(clauses)
                        > 0 else where_tok.span.start_byte,
                        end_b,
                    ),
                )
            )
            if self._consume_if(TokenKind.comma):
                continue
            if self._is_in_stmt() and self._consume_if_soft_kw(
                interner, "where"
            ):
                continue
            break
        return self.arena.push_constraints(clauses)

    def _parse_fn_type(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var start_tok = self._peek()
        var is_async = False
        var is_unprefixed_async = False
        if self._peek().kind == TokenKind.kw_async:
            var atok = self._advance()
            is_async = True
            is_unprefixed_async = atok.is_unprefixed_async
            if is_unprefixed_async:
                _ = diag.emit(
                    "W-PARSE-UNPREFIXED-ASYNC",
                    atok.span,
                    "unprefixed 'async' is unstable; use '__async'",
                    DiagnosticSeverity.warning,
                )

        if self._peek().kind == TokenKind.kw_fn:
            var fn_tok = self._advance()
            _ = self._emit_error(
                diag,
                fn_tok.span,
                "E-PARSE-REMOVED-FN",
                "'fn' has been removed; use 'def' instead",
            )
        else:
            var def_ok = self._expect(
                TokenKind.kw_def,
                "E-PARSE-EXPECTED-DEF",
                "expected 'def' in function type",
                diag,
            )
            if not def_ok[0]:
                return self.arena.make_error_expr(def_ok[2], start_tok.span)

        var params_res = self._parse_optional_param_list(True, interner, diag)
        if not params_res[0]:
            return self._emit_err_expr(
                diag,
                start_tok.span,
                "E-PARSE-FN-TYPE",
                "invalid function type parameters",
            )

        var lp_ok = self._expect(
            TokenKind.l_paren,
            "E-PARSE-FN-TYPE-LPAREN",
            "expected '(' for function type argument list",
            diag,
        )
        if not lp_ok[0]:
            return self.arena.make_error_expr(lp_ok[2], start_tok.span)

        var args_res = self._parse_arg_or_param_list(
            TokenKind.r_paren, False, True, interner, diag
        )
        var rp_ok = self._expect(
            TokenKind.r_paren,
            "E-PARSE-FN-TYPE-RPAREN",
            "expected ')' in function type argument list",
            diag,
        )
        if not rp_ok[0]:
            return self.arena.make_error_expr(rp_ok[2], start_tok.span)

        var is_raising = False
        var error_type = ExprId.INVALID
        var is_thin = False
        var abi_sym: UInt32 = 0
        var abi_expr = ExprId.INVALID
        _ = self._parse_effects(
            True,
            is_raising,
            error_type,
            is_thin,
            abi_sym,
            abi_expr,
            interner,
            diag,
        )

        var origin_set_expr = ExprId.INVALID
        if self._consume_if(TokenKind.l_square):
            origin_set_expr = self._parse_expr(interner, diag)
            var rsq_ok = self._expect(
                TokenKind.r_square,
                "E-PARSE-FN-ORIGIN-RBRACKET",
                "expected ']' in function type origin set",
                diag,
            )
            if not rsq_ok[0]:
                return self.arena.make_error_expr(rsq_ok[2], start_tok.span)

        var ret_ty = self._parse_return_type_if_present(interner, diag)
        var where_c = self._parse_where_clauses(interner, diag)
        if not where_c.is_empty() and not is_thin:
            _ = self._emit_error(
                diag,
                start_tok.span,
                "E-PARSE-FN-TYPE-WHERE",
                (
                    "trailing 'where' constraints are only supported on 'thin'"
                    " function types"
                ),
            )
        var nested_origin_access: UInt8 = 0
        var access_specs = self._parse_accesses_clause(
            nested_origin_access, interner, diag
        )

        var sp = self._span(start_tok.span.start_byte, self._prev_end_byte())
        var sig_idx = self.arena.push_fn_sig(
            AstFnSignature(
                params=params_res[1],
                args=self.arena.push_params(args_res[1]),
                captures=SliceSpan.EMPTY,
                has_capture_list=False,
                default_capture=AstCaptureConv.unspecified,
                is_async=is_async,
                is_unprefixed_async=is_unprefixed_async,
                is_raising=is_raising,
                error_type=error_type,
                is_thin=is_thin,
                abi_sym=abi_sym,
                origin_set_expr=origin_set_expr,
                return_type=ret_ty,
                where_clauses=where_c,
                span=sp,
                abi_expr=abi_expr,
                nested_origin_access=nested_origin_access,
                access_specs=access_specs,
            )
        )
        return self.arena.alloc_expr(ExprKind.fn_type(sig_idx), sp)

    def _parse_generator_type(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var kw_tok = self._advance()
        var params_res = self._parse_optional_param_list(True, interner, diag)
        if not params_res[0]:
            return self._emit_err_expr(
                diag,
                kw_tok.span,
                "E-PARSE-GEN-TYPE",
                "invalid '__generator_type' parameters",
            )
        var body_ty = self._parse_expr(interner, diag)
        var sp = self._span(
            kw_tok.span.start_byte,
            self.arena.expr_span(body_ty).end_byte,
        )
        return self.arena.alloc_expr(
            ExprKind.generator_type(params_res[1], body_ty), sp
        )

    def _parse_lambda_expr(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> ExprId:
        var lam_tok = self._advance()
        var params_res = self._parse_optional_param_list(False, interner, diag)
        if not params_res[0]:
            return self._emit_err_expr(
                diag,
                lam_tok.span,
                "E-PARSE-LAMBDA-PARAMS",
                "invalid lambda parameters",
            )

        var args = List[AstParamSpec]()
        var is_raising = False
        var error_type = ExprId.INVALID
        var is_thin = False
        var abi_sym: UInt32 = 0
        var abi_expr = ExprId.INVALID

        if self._peek().kind == TokenKind.l_paren:
            _ = self._advance()
            var args_res = self._parse_arg_or_param_list(
                TokenKind.r_paren, False, False, interner, diag
            )
            args = args_res[1].copy()
            var rp_ok = self._expect(
                TokenKind.r_paren,
                "E-PARSE-LAMBDA-RPAREN",
                "expected ')' in lambda argument list",
                diag,
            )
            if not rp_ok[0]:
                return self.arena.make_error_expr(rp_ok[2], lam_tok.span)
            _ = self._parse_effects(
                False,
                is_raising,
                error_type,
                is_thin,
                abi_sym,
                abi_expr,
                interner,
                diag,
            )
        elif (
            self._peek().kind.is_identifier_or_escaped()
            or self._peek().kind == TokenKind.kw_underscore
        ):
            args = self._parse_bare_lambda_args(interner, diag)

        var cap_res = self._parse_capture_list(interner, diag)
        var ret_ty = self._parse_return_type_if_present(interner, diag)
        var where_c = self._parse_where_clauses(interner, diag)
        var nested_origin_access: UInt8 = 0
        var access_specs = self._parse_accesses_clause(
            nested_origin_access, interner, diag
        )
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-LAMBDA-COLON",
            "expected ':' before lambda body expression",
            diag,
        )
        if not col_ok[0]:
            return self.arena.make_error_expr(col_ok[2], lam_tok.span)

        var body_expr = self._parse_expr(interner, diag)
        var sp = self._span(
            lam_tok.span.start_byte,
            self.arena.expr_span(body_expr).end_byte,
        )
        var sig_idx = self.arena.push_fn_sig(
            AstFnSignature(
                params=params_res[1],
                args=self.arena.push_params(args),
                captures=cap_res[3],
                has_capture_list=cap_res[1],
                default_capture=cap_res[2],
                is_async=False,
                is_unprefixed_async=False,
                is_raising=is_raising,
                error_type=error_type,
                is_thin=is_thin,
                abi_sym=abi_sym,
                origin_set_expr=ExprId.INVALID,
                return_type=ret_ty,
                where_clauses=where_c,
                span=sp,
                abi_expr=abi_expr,
                nested_origin_access=nested_origin_access,
                access_specs=access_specs,
            )
        )
        return self.arena.alloc_expr(
            ExprKind.lambda_expr(sig_idx, body_expr), sp
        )

    def _parse_suite(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> SliceSpan:
        """Parse either a single-line `;`-delimited suite or an INDENT..DEDENT block.
        """
        var stmts = List[StmtId]()

        if self._consume_if(TokenKind.newline):
            if not self._consume_if(TokenKind.indent):
                var sp = self._cur_diag_span()
                var did = self._emit_error(
                    diag,
                    sp,
                    "E-PARSE-EXPECTED-INDENT",
                    "expected an indented block",
                )
                stmts.append(self.arena.make_error_stmt(did, sp))
                return self.arena.push_stmt_ids(stmts)

            while not self._at_end() and self._peek().kind != TokenKind.dedent:
                if self.arena.cancelled or self.cancel.is_cancelled():
                    self.arena.cancelled = True
                    break
                if self._consume_if(TokenKind.newline):
                    continue
                var before_pos = self.pos
                self._parse_stmt_into(stmts, interner, diag)
                if self.arena.cancelled:
                    break
                if self.pos == before_pos and not self._at_end():
                    _ = self._advance()

            _ = self._consume_if(TokenKind.dedent)
            return self.arena.push_stmt_ids(stmts)

        # Single-line suite: `stmt (';' stmt)* [';'] NEWLINE`
        while self._is_in_stmt():
            if self._is_compound_comptime_start():
                stmts.append(
                    self._parse_comptime_stmt(SliceSpan.EMPTY, interner, diag)
                )
                return self.arena.push_stmt_ids(stmts)
            stmts.append(self._parse_simple_stmt(interner, diag))
            if not self._consume_if(TokenKind.semi):
                break
        if self._is_in_stmt():
            var extra = self._peek()
            var did = self._emit_error(
                diag,
                extra.span,
                "E-PARSE-UNEXPECTED-TOKEN",
                "unexpected token after statement",
            )
            stmts.append(self.arena.make_error_stmt(did, extra.span))
            self._sync_to_stmt_end()
        else:
            _ = self._consume_if(TokenKind.newline)
        if len(stmts) == 0:
            var sp = self._cur_diag_span()
            var did = self._emit_error(
                diag, sp, "E-PARSE-EMPTY-SUITE", "expected statement after ':'"
            )
            stmts.append(self.arena.make_error_stmt(did, sp))
        return self.arena.push_stmt_ids(stmts)

    def _extract_docstring_sym(self, body: SliceSpan) -> UInt32:
        if body.is_empty():
            return 0
        var ids = self.arena.view_stmt_ids(body)
        if case .expr_stmt(eid) = self.arena.get_stmt(ids[0]).kind:
            if case .string_lit(syms_span, is_b) = self.arena.get_expr(
                eid
            ).kind:
                if not is_b and syms_span.count > 0:
                    return self.arena.view_syms(syms_span)[0]
        return 0

    def _parse_stmt_into(
        mut self,
        mut out: List[StmtId],
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        if self.arena.cancelled or self.cancel.is_cancelled():
            self.arena.cancelled = True
            return
        if self.stmt_depth >= MAX_PARSE_STMT_DEPTH:
            var tok = self._peek()
            if not self.depth_diag_id.is_valid():
                self.depth_diag_id = self._emit_error(
                    diag,
                    tok.span,
                    "E-PARSE-NESTING-LIMIT",
                    "maximum statement nesting depth exceeded",
                )
            self._skip_to_eof()
            out.append(self.arena.make_error_stmt(self.depth_diag_id, tok.span))
            return
        self.stmt_depth += 1
        self._parse_stmt_into_body(out, interner, diag)
        self.stmt_depth -= 1

    def _parse_stmt_into_body(
        mut self,
        mut out: List[StmtId],
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ):
        # Decorators
        var decorators = List[ExprId]()
        while self._peek().kind == TokenKind.at:
            var at_tok = self._advance()
            var dec_e = self._parse_expr(interner, diag)
            var is_err_expr = False
            if case .error_expr(_) = self.arena.get_expr(dec_e).kind:
                is_err_expr = True
            if not is_err_expr and not self._is_valid_decorator_expr(dec_e):
                _ = self._emit_error(
                    diag,
                    self.arena.expr_span(dec_e),
                    "E-PARSE-INVALID-DECORATOR",
                    "invalid expression in decorator",
                )
            decorators.append(dec_e)
            var nl_ok = self._expect(
                TokenKind.newline,
                "E-PARSE-DECORATOR-NEWLINE",
                "expected newline after decorator",
                diag,
            )
            if not nl_ok[0]:
                self._sync_to_stmt_end()
                out.append(self.arena.make_error_stmt(nl_ok[2], at_tok.span))
                return

        var dec_span = self.arena.push_expr_ids(decorators)
        var tok = self._peek()

        if (
            tok.kind == TokenKind.kw_def
            or tok.kind == TokenKind.kw_fn
            or tok.kind == TokenKind.kw_async
        ):
            out.append(self._parse_def_decl(dec_span, interner, diag))
            return

        if (
            tok.kind == TokenKind.kw_struct
            or tok.kind == TokenKind.kw_enum
            or tok.kind == TokenKind.kw_union
            or tok.kind == TokenKind.kw_trait
            or tok.kind == TokenKind.kw_extension
        ):
            out.append(self._parse_type_decl(dec_span, interner, diag))
            return

        if self._is_compound_comptime_start():
            out.append(self._parse_comptime_stmt(dec_span, interner, diag))
            return

        if (
            not dec_span.is_empty()
            and tok.kind != TokenKind.kw_comptime
            and tok.kind != TokenKind.kw_var
            and tok.kind != TokenKind.kw_ref
            and tok.kind != TokenKind.kw_import
            and tok.kind != TokenKind.kw_from
        ):
            var did = self._emit_error(
                diag,
                tok.span,
                "E-PARSE-INVALID-DECORATOR",
                (
                    "decorators may only precede declarations ('def', 'struct',"
                    " 'comptime', 'var', or 'import')"
                ),
            )
            out.append(self.arena.make_error_stmt(did, tok.span))
            self._sync_to_stmt_end()
            return

        if tok.kind == TokenKind.kw_case:
            if self._cur_scope() == _ScopeCtx.enum_union_scope:
                out.append(self._parse_enum_case_decl(interner, diag))
                return
            var did = self._emit_error(
                diag,
                tok.span,
                "E-PARSE-UNEXPECTED-CASE",
                "'case' is only valid inside 'match', 'enum', or 'union'",
            )
            out.append(self.arena.make_error_stmt(did, tok.span))
            self._sync_to_stmt_end()
            return

        if tok.kind == TokenKind.kw_if:
            out.append(self._parse_if_stmt(False, interner, diag))
            return

        if tok.kind == TokenKind.kw_guard:
            out.append(self._parse_guard_stmt(False, interner, diag))
            return

        if tok.kind == TokenKind.kw_match or tok.kind == TokenKind.kw___match:
            out.append(self._parse_match_stmt(False, interner, diag))
            return

        if tok.kind == TokenKind.kw_for:
            out.append(self._parse_for_stmt(False, interner, diag))
            return

        if tok.kind == TokenKind.kw_while:
            out.append(self._parse_while_stmt(interner, diag))
            return

        if tok.kind == TokenKind.kw_try:
            out.append(self._parse_try_stmt(interner, diag))
            return

        if tok.kind == TokenKind.kw_with:
            out.append(self._parse_with_stmt(interner, diag))
            return

        if tok.kind == TokenKind.kw_mlir_region:
            out.append(self._parse_mlir_region_decl(interner, diag))
            return

        # Simple statements (possibly `;`-separated on a single line)
        var first_dec = dec_span
        while self._is_in_stmt():
            if self._is_compound_comptime_start():
                out.append(self._parse_comptime_stmt(first_dec, interner, diag))
                return
            out.append(
                self._parse_simple_stmt(interner, diag, decorators=first_dec)
            )
            first_dec = SliceSpan.EMPTY
            if not self._consume_if(TokenKind.semi):
                break
        if self._is_in_stmt():
            var extra = self._peek()
            var did = self._emit_error(
                diag,
                extra.span,
                "E-PARSE-UNEXPECTED-TOKEN",
                "unexpected token after statement",
            )
            out.append(self.arena.make_error_stmt(did, extra.span))
            self._sync_to_stmt_end()
        else:
            _ = self._consume_if(TokenKind.newline)

    def _parse_def_decl(
        mut self,
        decorators: SliceSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        self._validate_decl_deprecated_stable_decorators(
            decorators, interner, diag, is_fn_decl=True
        )
        var start_tok = self._peek()
        var is_async = False
        var is_unprefixed_async = False
        var is_removed_fn = False

        if self._peek().kind == TokenKind.kw_async:
            var atok = self._advance()
            is_async = True
            is_unprefixed_async = atok.is_unprefixed_async
            if is_unprefixed_async:
                _ = diag.emit(
                    "W-PARSE-UNPREFIXED-ASYNC",
                    atok.span,
                    "unprefixed 'async' is unstable; use '__async'",
                    DiagnosticSeverity.warning,
                )

        var kw_span: LocalSpan
        if self._peek().kind == TokenKind.kw_fn:
            var fn_tok = self._advance()
            kw_span = LocalSpan(fn_tok.span.start_byte, fn_tok.span.end_byte)
            is_removed_fn = True
            _ = self._emit_error(
                diag,
                fn_tok.span,
                "E-PARSE-REMOVED-FN",
                "'fn' has been removed; use 'def' instead",
            )
        else:
            var def_ok = self._expect(
                TokenKind.kw_def,
                "E-PARSE-EXPECTED-DEF",
                "expected 'def' after '__async'",
                diag,
            )
            if not def_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(def_ok[2], start_tok.span)
            kw_span = LocalSpan(
                def_ok[1].span.start_byte, def_ok[1].span.end_byte
            )

        var name_tok = self._peek()
        var name_sym: UInt32
        var in_type_body = (
            self._cur_scope() == _ScopeCtx.struct_scope
            or self._cur_scope() == _ScopeCtx.trait_scope
            or self._cur_scope() == _ScopeCtx.extension_scope
            or self._cur_scope() == _ScopeCtx.enum_union_scope
        )
        if name_tok.kind.is_identifier_or_escaped():
            name_sym = self._advance().sym
        elif name_tok.kind.is_keyword() and in_type_body:
            name_sym = self._advance().sym
        elif name_tok.kind.is_keyword():
            var did = self._emit_error(
                diag,
                name_tok.span,
                "E-PARSE-EXPECTED-FN-NAME",
                "'"
                + interner.resolve(name_tok.sym)
                + "' cannot be used as a function name in this context",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, name_tok.span)
        else:
            var did = self._emit_error(
                diag,
                name_tok.span,
                "E-PARSE-EXPECTED-FN-NAME",
                "expected function name",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, name_tok.span)

        var params_res = self._parse_optional_param_list(False, interner, diag)
        if not params_res[0]:
            self._sync_to_stmt_end()
            return self._emit_err_stmt(
                diag,
                start_tok.span,
                "E-PARSE-FN-PARAMS",
                "invalid function parameters",
            )

        var lp_ok = self._expect(
            TokenKind.l_paren,
            "E-PARSE-EXPECTED-LPAREN",
            "expected '(' for function arguments",
            diag,
        )
        if not lp_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(lp_ok[2], start_tok.span)

        var args_res = self._parse_arg_or_param_list(
            TokenKind.r_paren, False, False, interner, diag
        )
        var rp_ok = self._expect(
            TokenKind.r_paren,
            "E-PARSE-UNCLOSED-ARGS",
            "expected ')' after function arguments",
            diag,
        )
        if not rp_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(rp_ok[2], start_tok.span)

        var is_raising = False
        var error_type = ExprId.INVALID
        var is_thin = False
        var abi_sym: UInt32 = 0
        var abi_expr = ExprId.INVALID
        _ = self._parse_effects(
            False,
            is_raising,
            error_type,
            is_thin,
            abi_sym,
            abi_expr,
            interner,
            diag,
        )

        var cap_res = self._parse_capture_list(interner, diag)
        var ret_ty = self._parse_return_type_if_present(interner, diag)
        var where_c = self._parse_where_clauses(interner, diag)
        var nested_origin_access: UInt8 = 0
        var access_specs = self._parse_accesses_clause(
            nested_origin_access, interner, diag
        )

        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after function signature",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], start_tok.span)

        self.scope_stack.append(_ScopeCtx.fn_scope)
        var body = self._parse_suite(interner, diag)
        _ = self.scope_stack.pop()

        var doc_sym = self._extract_docstring_sym(body)
        var sp = self._span(start_tok.span.start_byte, self._prev_end_byte())
        var sig = AstFnSignature(
            params=params_res[1],
            args=self.arena.push_params(args_res[1]),
            captures=cap_res[3],
            has_capture_list=cap_res[1],
            default_capture=cap_res[2],
            is_async=is_async,
            is_unprefixed_async=is_unprefixed_async,
            is_raising=is_raising,
            error_type=error_type,
            is_thin=is_thin,
            abi_sym=abi_sym,
            origin_set_expr=ExprId.INVALID,
            return_type=ret_ty,
            where_clauses=where_c,
            span=sp,
            abi_expr=abi_expr,
            nested_origin_access=nested_origin_access,
            access_specs=access_specs,
        )
        var idx = self.arena.push_def_decl(
            AstDefDecl(
                decorators=decorators,
                name_sym=name_sym,
                sig=sig,
                body=body,
                docstring_sym=doc_sym,
                is_removed_fn_kw=is_removed_fn,
                span=sp,
                kw_span=kw_span,
                name_span=LocalSpan(
                    name_tok.span.start_byte, name_tok.span.end_byte
                ),
            )
        )
        return self.arena.alloc_stmt(StmtKind.def_decl(idx), sp)

    def _parse_conformance_list(
        mut self,
        allow_constraints: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> Tuple[Bool, SliceSpan]:
        if not self._consume_if(TokenKind.l_paren):
            return (True, SliceSpan.EMPTY)
        var items = List[AstConformanceSpec]()
        while (
            self._peek().kind != TokenKind.r_paren
            and self._peek().kind != TokenKind.newline
            and self._peek().kind != TokenKind.dedent
            and not self._at_end()
        ):
            var c_start = self._peek().span.start_byte
            var is_negated = False
            if self._peek().kind == TokenKind.kw_not:
                var not_tok = self._advance()
                if not allow_constraints:
                    _ = self._emit_error(
                        diag,
                        not_tok.span,
                        "E-PARSE-NOT-CONFORMANCE",
                        (
                            "'not' conformances are only supported on"
                            " struct/enum/union declarations"
                        ),
                    )
                is_negated = True

            var trait_e = self._parse_expr(
                interner, diag, PREC_UNPACK, stop_at_where=True
            )
            var where_cond = ExprId.INVALID
            var else_msg = ExprId.INVALID

            if self._is_soft_kw(interner, "where"):
                var wtok = self._advance()
                if not allow_constraints:
                    _ = self._emit_error(
                        diag,
                        wtok.span,
                        "E-PARSE-CONFORMANCE-WHERE",
                        (
                            "'where' clauses in conformance lists are only"
                            " supported on structs"
                        ),
                    )
                if is_negated:
                    _ = self._emit_error(
                        diag,
                        wtok.span,
                        "E-PARSE-NOT-WHERE",
                        "'not' conformance does not support a 'where' clause",
                    )
                var parsed = self._parse_expr(interner, diag)
                var wt = self._extract_where_paren_tuple(parsed, diag)
                where_cond = wt[0]
                else_msg = wt[1]

            if self._peek().kind == TokenKind.kw_else:
                var else_tok = self._advance()
                if not where_cond.is_valid() and not is_negated:
                    _ = self._emit_error(
                        diag,
                        else_tok.span,
                        "E-PARSE-CONFORMANCE-ELSE",
                        (
                            "a conformance message requires a 'where' clause"
                            " or a 'not' conformance"
                        ),
                    )
                elif else_msg.is_valid():
                    _ = self._emit_error(
                        diag,
                        else_tok.span,
                        "E-PARSE-WHERE-DUP-MSG",
                        "a 'where' clause takes at most one message",
                    )
                var parsed_msg = self._parse_else_msg(interner, diag)
                if not else_msg.is_valid():
                    else_msg = parsed_msg

            items.append(
                AstConformanceSpec(
                    trait_expr=trait_e,
                    is_negated=is_negated,
                    where_cond=where_cond,
                    else_msg_expr=else_msg,
                    span=self._span(c_start, self._prev_end_byte()),
                )
            )
            if not self._consume_if(TokenKind.comma):
                break

        var rp_ok = self._expect(
            TokenKind.r_paren,
            "E-PARSE-UNCLOSED-CONFORMANCE",
            "expected ')' after conformance list",
            diag,
        )
        if not rp_ok[0]:
            return (False, SliceSpan.EMPTY)
        return (True, self.arena.push_conformances(items))

    def _parse_type_decl(
        mut self,
        decorators: SliceSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        self._validate_decl_deprecated_stable_decorators(
            decorators, interner, diag, is_fn_decl=False
        )
        var kw_tok = self._advance()
        var decl_kind = AstTypeDeclKind.struct_decl
        var body_ctx = _ScopeCtx.struct_scope
        var allow_constraints = True

        if kw_tok.kind == TokenKind.kw_enum:
            if interner.resolve_ref(kw_tok.sym) == "__enum":
                _ = diag.emit(
                    "W-PARSE-DEPRECATED-ENUM",
                    kw_tok.span,
                    "'__enum' is deprecated; use 'enum'",
                    DiagnosticSeverity.warning,
                )
            decl_kind = AstTypeDeclKind.enum_decl
            body_ctx = _ScopeCtx.enum_union_scope
        elif kw_tok.kind == TokenKind.kw_union:
            if interner.resolve_ref(kw_tok.sym) == "__union":
                _ = diag.emit(
                    "W-PARSE-DEPRECATED-UNION",
                    kw_tok.span,
                    "'__union' is deprecated; use 'union'",
                    DiagnosticSeverity.warning,
                )
            decl_kind = AstTypeDeclKind.union_decl
            body_ctx = _ScopeCtx.enum_union_scope
        elif kw_tok.kind == TokenKind.kw_trait:
            decl_kind = AstTypeDeclKind.trait_decl
            body_ctx = _ScopeCtx.trait_scope
            allow_constraints = False
        elif kw_tok.kind == TokenKind.kw_extension:
            decl_kind = AstTypeDeclKind.extension_decl
            body_ctx = _ScopeCtx.extension_scope
            allow_constraints = False

        var name_tok = self._peek()
        var name_sym: UInt32
        var target_expr = ExprId.INVALID
        if name_tok.kind.is_identifier_or_escaped():
            name_sym = self._advance().sym
            if decl_kind == AstTypeDeclKind.extension_decl:
                target_expr = self.arena.alloc_expr(
                    ExprKind.decl_ref(
                        name_sym,
                        name_tok.kind == TokenKind.escaped_identifier,
                    ),
                    name_tok.span,
                )
        else:
            var did = self._emit_error(
                diag,
                name_tok.span,
                "E-PARSE-EXPECTED-TYPE-NAME",
                "expected type declaration name",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, name_tok.span)

        var params_span = SliceSpan.EMPTY
        if (
            decl_kind != AstTypeDeclKind.trait_decl
            and decl_kind != AstTypeDeclKind.extension_decl
        ):
            var pres = self._parse_optional_param_list(False, interner, diag)
            if not pres[0]:
                self._sync_to_stmt_end()
                return self._emit_err_stmt(
                    diag,
                    kw_tok.span,
                    "E-PARSE-TYPE-PARAMS",
                    "invalid type parameters",
                )
            params_span = pres[1]
        elif self._peek().kind == TokenKind.l_square:
            var lsq = self._peek().span
            var did = self._emit_error(
                diag,
                lsq,
                "E-PARSE-UNEXPECTED-PARAMS",
                "traits and extensions do not take '[...]' parameter lists",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, lsq)

        var conf_res = self._parse_conformance_list(
            allow_constraints, interner, diag
        )
        if not conf_res[0]:
            self._sync_to_stmt_end()
            return self._emit_err_stmt(
                diag,
                kw_tok.span,
                "E-PARSE-CONFORMANCE-LIST",
                "invalid conformance list",
            )

        var where_c = SliceSpan.EMPTY
        if self._is_soft_kw(interner, "where"):
            if not allow_constraints:
                var did = self._emit_error(
                    diag,
                    self._peek().span,
                    "E-PARSE-UNEXPECTED-WHERE",
                    "'where' clauses are not supported on traits or extensions",
                )
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(did, kw_tok.span)
            where_c = self._parse_where_clauses(interner, diag)

        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' before type body",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], kw_tok.span)

        self.scope_stack.append(body_ctx)
        var body = self._parse_suite(interner, diag)
        _ = self.scope_stack.pop()

        var doc_sym = self._extract_docstring_sym(body)
        var sp = self._span(kw_tok.span.start_byte, self._prev_end_byte())
        var idx = self.arena.push_type_decl(
            AstTypeDecl(
                kind=decl_kind,
                decorators=decorators,
                name_sym=name_sym,
                target_expr=target_expr,
                params=params_span,
                conformances=conf_res[1],
                where_clauses=where_c,
                body=body,
                docstring_sym=doc_sym,
                span=sp,
                kw_span=LocalSpan(kw_tok.span.start_byte, kw_tok.span.end_byte),
                name_span=LocalSpan(
                    name_tok.span.start_byte, name_tok.span.end_byte
                ),
            )
        )
        return self.arena.alloc_stmt(StmtKind.type_decl(idx), sp)

    def _parse_enum_case_decl(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> StmtId:
        var case_tok = self._advance()
        var name_tok = self._peek()
        if not name_tok.kind.is_identifier_or_escaped():
            var did = self._emit_error(
                diag,
                name_tok.span,
                "E-PARSE-ENUM-CASE-NAME",
                "expected variant name after 'case'",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, name_tok.span)
        _ = self._advance()

        var payloads = List[ExprId]()
        var has_parens = False
        if self._consume_if(TokenKind.l_paren):
            has_parens = True
            while self._peek().kind != TokenKind.r_paren and not self._at_end():
                payloads.append(self._parse_expr(interner, diag))
                if not self._consume_if(TokenKind.comma):
                    break
            var rp_ok = self._expect(
                TokenKind.r_paren,
                "E-PARSE-ENUM-CASE-RPAREN",
                "expected ')' after union variant payload types",
                diag,
            )
            if not rp_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(rp_ok[2], case_tok.span)

        if self._is_in_stmt():
            var extra = self._peek()
            var did = self._emit_error(
                diag,
                extra.span,
                "E-PARSE-UNEXPECTED-TOKEN",
                "unexpected token after 'case' declaration",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, extra.span)
        _ = self._consume_if(TokenKind.newline)
        var sp = self._span(case_tok.span.start_byte, self._prev_end_byte())
        var sid = self.arena.alloc_stmt(
            StmtKind.enum_case_decl(
                name_tok.sym,
                self.arena.push_expr_ids(payloads),
                has_parens,
                0,
            ),
            sp,
        )
        self.arena.set_stmt_sub_spans(
            sid,
            LocalSpan(case_tok.span.start_byte, case_tok.span.end_byte),
            LocalSpan(name_tok.span.start_byte, name_tok.span.end_byte),
        )
        return sid

    def _parse_comptime_stmt(
        mut self,
        decorators: SliceSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var ct_tok = self._advance()
        var nxt = self._peek().kind

        if nxt == TokenKind.kw_assert:
            if not decorators.is_empty():
                _ = self._emit_error(
                    diag,
                    ct_tok.span,
                    "E-PARSE-DECORATOR-ON-COMPTIME-CF",
                    "'comptime assert' does not support decorators",
                )
            _ = self._advance()
            var cond = self._parse_expr(interner, diag)
            var msg = ExprId.INVALID
            if self._consume_if(TokenKind.comma):
                if self._is_in_stmt() and self._peek().kind != TokenKind.semi:
                    msg = self._parse_expr(interner, diag)
            var sp = self._span(ct_tok.span.start_byte, self._prev_end_byte())
            return self.arena.alloc_stmt(
                StmtKind.assert_stmt(cond, msg, True), sp
            )

        if (
            nxt == TokenKind.kw_if
            or nxt == TokenKind.kw_for
            or nxt == TokenKind.kw_match
            or nxt == TokenKind.kw___match
            or nxt == TokenKind.kw_guard
        ) and not decorators.is_empty():
            _ = self._emit_error(
                diag,
                self.arena.expr_span(self.arena.view_expr_ids(decorators)[0]),
                "E-PARSE-DECORATOR-ON-COMPTIME-CF",
                (
                    "compound 'comptime' statement does not support"
                    " decorators; remove the decorator"
                ),
            )

        if nxt == TokenKind.kw_if:
            return self._parse_if_stmt(True, interner, diag)

        if nxt == TokenKind.kw_for:
            return self._parse_for_stmt(True, interner, diag)

        if nxt == TokenKind.kw_match or nxt == TokenKind.kw___match:
            return self._parse_match_stmt(True, interner, diag)

        if nxt == TokenKind.kw_guard:
            return self._parse_guard_stmt(True, interner, diag)

        if (
            self._peek().kind.is_stmt_keyword()
            or self._peek().kind.is_decl_keyword()
        ):
            var bad = self._peek()
            var did = self._emit_error(
                diag,
                bad.span,
                "E-PARSE-BAD-COMPTIME",
                "'comptime' cannot precede this keyword",
            )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, bad.span)

        self._validate_simple_comptime_decorators(decorators, interner, diag)

        # Single-target `comptime Name[...]: Type where ... = val`
        if self._peek().kind.is_identifier_or_escaped() and (
            self._peek(1).kind == TokenKind.l_square
            or self._peek(1).kind == TokenKind.colon
            or self._peek(1).kind == TokenKind.equal
            or self._peek(1).kind == TokenKind.semi
            or self._peek(1).kind == TokenKind.newline
            or self._peek(1).kind == TokenKind.dedent
            or self._peek(1).kind == TokenKind.eof
            or self._peek(1).is_soft_kw(interner, "where")
        ):
            var name_tok = self._advance()
            var params_res = self._parse_optional_param_list(
                False, interner, diag
            )
            if not params_res[0]:
                self._sync_to_stmt_end()
                return self._emit_err_stmt(
                    diag,
                    ct_tok.span,
                    "E-PARSE-COMPTIME-PARAMS",
                    "invalid parameter list in 'comptime' declaration",
                )
            var type_ann = ExprId.INVALID
            if self._consume_if(TokenKind.colon):
                type_ann = self._parse_expr(
                    interner, diag, PREC_UNPACK, stop_at_where=True
                )
            var where_c = self._parse_where_clauses(interner, diag)
            var init_expr = ExprId.INVALID
            if self._consume_if(TokenKind.equal):
                init_expr = self._parse_expr_list(interner, diag)
            if not init_expr.is_valid():
                if self._cur_scope() != _ScopeCtx.trait_scope:
                    var did = self._emit_error(
                        diag,
                        ct_tok.span,
                        "E-PARSE-COMPTIME-EQUAL",
                        (
                            "only traits may contain a comptime member without"
                            " an initializer"
                        ),
                    )
                    return self.arena.make_error_stmt(did, ct_tok.span)
                elif not type_ann.is_valid():
                    var did = self._emit_error(
                        diag,
                        ct_tok.span,
                        "E-PARSE-COMPTIME-TYPE",
                        (
                            "comptime value without an initializer must have a"
                            " type"
                        ),
                    )
                    return self.arena.make_error_stmt(did, ct_tok.span)
            var sp = self._span(ct_tok.span.start_byte, self._prev_end_byte())
            var idx = self.arena.push_comptime_decl(
                AstComptimeDecl(
                    decorators=decorators,
                    name_sym=name_tok.sym,
                    target_expr=ExprId.INVALID,
                    params=params_res[1],
                    type_ann=type_ann,
                    where_clauses=where_c,
                    init_expr=init_expr,
                    docstring_sym=0,
                    span=sp,
                    kw_span=LocalSpan(
                        ct_tok.span.start_byte, ct_tok.span.end_byte
                    ),
                    name_span=LocalSpan(
                        name_tok.span.start_byte, name_tok.span.end_byte
                    ),
                )
            )
            return self.arena.alloc_stmt(StmtKind.comptime_decl(idx), sp)

        # Destructuring `comptime (a, b) = p` / `comptime a, b = p`
        var target = self._parse_expr_list(interner, diag)
        var type_ann = ExprId.INVALID
        if self._consume_if(TokenKind.colon):
            type_ann = self._parse_expr(interner, diag)
        if self._peek().kind != TokenKind.equal:
            var did: DiagId
            if case .error_expr(ed) = self.arena.get_expr(target).kind:
                did = ed
            else:
                var sp = self._cur_diag_span()
                did = self._emit_error(
                    diag,
                    sp,
                    "E-PARSE-COMPTIME-EQUAL",
                    "expected '=' after 'comptime' declaration",
                )
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(did, ct_tok.span)
        _ = self._advance()  # consume '='
        var init_expr = self._parse_expr_list(interner, diag)
        var sp = self._span(ct_tok.span.start_byte, self._prev_end_byte())
        var idx = self.arena.push_comptime_decl(
            AstComptimeDecl(
                decorators=decorators,
                name_sym=0,
                target_expr=target,
                params=SliceSpan.EMPTY,
                type_ann=type_ann,
                where_clauses=SliceSpan.EMPTY,
                init_expr=init_expr,
                docstring_sym=0,
                span=sp,
                kw_span=LocalSpan(ct_tok.span.start_byte, ct_tok.span.end_byte),
                name_span=LocalSpan.EMPTY,
            )
        )
        return self.arena.alloc_stmt(StmtKind.comptime_decl(idx), sp)

    def _parse_var_stmt(
        mut self,
        decorators: SliceSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var kw_tok = self._advance()
        var is_ref = kw_tok.kind == TokenKind.kw_ref
        var target = self._parse_expr_list(interner, diag)
        var type_ann = ExprId.INVALID
        if self._consume_if(TokenKind.colon):
            type_ann = self._parse_expr(interner, diag)
        var init_expr = ExprId.INVALID
        if self._consume_if(TokenKind.equal):
            init_expr = self._parse_expr_list(interner, diag)
        self._validate_var_decorators(
            decorators, is_ref, target, interner, diag
        )
        var sp = self._span(kw_tok.span.start_byte, self._prev_end_byte())
        var sid = self.arena.alloc_stmt(
            StmtKind.var_decl(decorators, target, type_ann, init_expr, is_ref),
            sp,
        )
        var var_name_span = LocalSpan.EMPTY
        if target.is_valid():
            if case .decl_ref(_, _) = self.arena.get_expr(target).kind:
                var tsp = self.arena.expr_span(target)
                var_name_span = LocalSpan(tsp.start_byte, tsp.end_byte)
        self.arena.set_stmt_sub_spans(
            sid,
            LocalSpan(kw_tok.span.start_byte, kw_tok.span.end_byte),
            var_name_span,
        )
        return sid

    def _parse_import_stmt(
        mut self,
        decorators: SliceSpan,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var start_tok = self._advance()
        var items = List[AstImportItem]()
        var is_from = start_tok.kind == TokenKind.kw_from

        if not is_from:
            while not self._at_end():
                var i_start = self._peek().span.start_byte
                var mod_path = List[UInt32]()
                var seg_spans = List[LocalSpan]()
                if not self._peek().kind.is_identifier_or_escaped():
                    var did = self._emit_error(
                        diag,
                        self._peek().span,
                        "E-PARSE-IMPORT-NAME",
                        "expected module name after 'import'",
                    )
                    self._sync_to_stmt_end()
                    return self.arena.make_error_stmt(did, start_tok.span)
                var first_seg = self._advance()
                mod_path.append(first_seg.sym)
                seg_spans.append(
                    LocalSpan(
                        first_seg.span.start_byte, first_seg.span.end_byte
                    )
                )
                while self._consume_if(TokenKind.dot):
                    if not self._peek().kind.is_identifier_or_escaped():
                        var did = self._emit_error(
                            diag,
                            self._cur_diag_span(),
                            "E-PARSE-IMPORT-MODULE",
                            "expected module name",
                        )
                        self._sync_to_stmt_end()
                        return self.arena.make_error_stmt(did, start_tok.span)
                    var seg_tok = self._advance()
                    mod_path.append(seg_tok.sym)
                    seg_spans.append(
                        LocalSpan(
                            seg_tok.span.start_byte, seg_tok.span.end_byte
                        )
                    )
                var as_sym: UInt32 = 0
                var as_span = LocalSpan.EMPTY
                if self._consume_if(TokenKind.kw_as):
                    if not self._peek().kind.is_identifier_or_escaped():
                        var did = self._emit_error(
                            diag,
                            self._cur_diag_span(),
                            "E-PARSE-IMPORT-ALIAS",
                            "expected name to bind import",
                        )
                        self._sync_to_stmt_end()
                        return self.arena.make_error_stmt(did, start_tok.span)
                    var as_tok = self._advance()
                    as_sym = as_tok.sym
                    as_span = LocalSpan(
                        as_tok.span.start_byte, as_tok.span.end_byte
                    )
                items.append(
                    AstImportItem(
                        relative_dots=0,
                        module_path=self.arena.push_syms(mod_path),
                        name_sym=0,
                        as_sym=as_sym,
                        is_wildcard=False,
                        span=self._span(i_start, self._prev_end_byte()),
                        segment_spans=self.arena.push_local_spans(seg_spans),
                        name_span=LocalSpan.EMPTY,
                        as_span=as_span,
                    )
                )
                if not self._consume_if(TokenKind.comma):
                    break
        else:
            var rel_dots: UInt16 = 0
            while (
                self._peek().kind == TokenKind.dot
                or self._peek().kind == TokenKind.dot_dot_dot
            ):
                if self._peek().kind == TokenKind.dot_dot_dot:
                    rel_dots += 3
                else:
                    rel_dots += 1
                _ = self._advance()

            var mod_path = List[UInt32]()
            var seg_spans = List[LocalSpan]()
            if self._peek().kind.is_identifier_or_escaped():
                var first_seg = self._advance()
                mod_path.append(first_seg.sym)
                seg_spans.append(
                    LocalSpan(
                        first_seg.span.start_byte, first_seg.span.end_byte
                    )
                )
                while self._consume_if(TokenKind.dot):
                    if not self._peek().kind.is_identifier_or_escaped():
                        var did = self._emit_error(
                            diag,
                            self._cur_diag_span(),
                            "E-PARSE-IMPORT-MODULE",
                            "expected module name",
                        )
                        self._sync_to_stmt_end()
                        return self.arena.make_error_stmt(did, start_tok.span)
                    var seg_tok = self._advance()
                    mod_path.append(seg_tok.sym)
                    seg_spans.append(
                        LocalSpan(
                            seg_tok.span.start_byte, seg_tok.span.end_byte
                        )
                    )
            if rel_dots == 0 and len(mod_path) == 0:
                var did = self._emit_error(
                    diag,
                    self._cur_diag_span(),
                    "E-PARSE-IMPORT-MODULE",
                    "expected module name",
                )
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(did, start_tok.span)
            var mod_span = self.arena.push_syms(mod_path)
            var seg_span_slice = self.arena.push_local_spans(seg_spans)

            var imp_ok = self._expect(
                TokenKind.kw_import,
                "E-PARSE-FROM-IMPORT",
                "expected 'import' in 'from ... import ...'",
                diag,
            )
            if not imp_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(imp_ok[2], start_tok.span)

            if self._consume_if(TokenKind.star):
                items.append(
                    AstImportItem(
                        relative_dots=rel_dots,
                        module_path=mod_span,
                        name_sym=0,
                        as_sym=0,
                        is_wildcard=True,
                        span=self._span(
                            start_tok.span.start_byte, self._prev_end_byte()
                        ),
                        segment_spans=seg_span_slice,
                        name_span=LocalSpan.EMPTY,
                        as_span=LocalSpan.EMPTY,
                    )
                )
            else:
                var in_parens = self._consume_if(TokenKind.l_paren)
                while not self._at_end():
                    if in_parens and self._peek().kind == TokenKind.r_paren:
                        break
                    var i_start = self._peek().span.start_byte
                    if not self._peek().kind.is_identifier_or_escaped():
                        var did = self._emit_error(
                            diag,
                            self._peek().span,
                            "E-PARSE-IMPORT-TARGET",
                            "expected symbol name in 'from ... import ...'",
                        )
                        self._sync_to_stmt_end()
                        return self.arena.make_error_stmt(did, start_tok.span)
                    var sym_tok = self._advance()
                    var sym = sym_tok.sym
                    var name_sp = LocalSpan(
                        sym_tok.span.start_byte, sym_tok.span.end_byte
                    )
                    var as_sym: UInt32 = 0
                    var as_span = LocalSpan.EMPTY
                    if self._consume_if(TokenKind.kw_as):
                        if not self._peek().kind.is_identifier_or_escaped():
                            var did = self._emit_error(
                                diag,
                                self._cur_diag_span(),
                                "E-PARSE-IMPORT-ALIAS",
                                "expected name to bind import",
                            )
                            self._sync_to_stmt_end()
                            return self.arena.make_error_stmt(
                                did, start_tok.span
                            )
                        var as_tok = self._advance()
                        as_sym = as_tok.sym
                        as_span = LocalSpan(
                            as_tok.span.start_byte, as_tok.span.end_byte
                        )
                    items.append(
                        AstImportItem(
                            relative_dots=rel_dots,
                            module_path=mod_span,
                            name_sym=sym,
                            as_sym=as_sym,
                            is_wildcard=False,
                            span=self._span(i_start, self._prev_end_byte()),
                            segment_spans=seg_span_slice,
                            name_span=name_sp,
                            as_span=as_span,
                        )
                    )
                    if not self._consume_if(TokenKind.comma):
                        break
                if in_parens:
                    var rp_ok = self._expect(
                        TokenKind.r_paren,
                        "E-PARSE-IMPORT-RPAREN",
                        "expected ')' after import list",
                        diag,
                    )
                    if not rp_ok[0]:
                        self._sync_to_stmt_end()
                        return self.arena.make_error_stmt(
                            rp_ok[2], start_tok.span
                        )
                    if len(items) == 0:
                        var did = self._emit_error(
                            diag,
                            rp_ok[1].span,
                            "E-PARSE-IMPORT-NAME",
                            "expected construct name to import",
                        )
                        self._sync_to_stmt_end()
                        return self.arena.make_error_stmt(did, start_tok.span)

        self._validate_import_decorators(
            decorators, is_from, items, interner, diag
        )
        var sp = self._span(start_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.import_stmt(
                decorators, self.arena.push_import_items(items), is_from
            ),
            sp,
        )

    def _parse_cond_clause_list(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> Tuple[Bool, SliceSpan]:
        var clauses = List[AstCondClause]()
        var semi_span = FileSpan.INVALID
        while True:
            var c_start = self._peek().span.start_byte
            if self._consume_if(TokenKind.kw_case):
                var pat = self._parse_expr_list(
                    interner, diag, True, PREC_AS_PAT, False, False
                )
                var eq_ok = self._expect(
                    TokenKind.equal,
                    "E-PARSE-CASE-EQUAL",
                    "expected '=' after 'case' pattern",
                    diag,
                )
                if not eq_ok[0]:
                    return (False, SliceSpan.EMPTY)
                var expr = self._parse_expr(interner, diag)
                clauses.append(
                    AstCondClause(
                        is_pattern=True,
                        pattern=pat,
                        expr=expr,
                        span=self._span(c_start, self._prev_end_byte()),
                    )
                )
            else:
                var expr = self._parse_expr(interner, diag)
                clauses.append(
                    AstCondClause(
                        is_pattern=False,
                        pattern=ExprId.INVALID,
                        expr=expr,
                        span=self._span(c_start, self._prev_end_byte()),
                    )
                )
            if self._peek().kind == TokenKind.semi:
                semi_span = self._advance().span
            else:
                break
        if semi_span.file.is_valid():
            _ = diag.emit(
                "W-PARSE-DEPRECATED-SEMI-CLAUSE",
                semi_span,
                (
                    "semicolon-separated clauses in 'if' and 'guard'"
                    " statements are deprecated"
                ),
                DiagnosticSeverity.warning,
            )
        return (True, self.arena.push_cond_clauses(clauses))

    def _parse_if_stmt(
        mut self,
        is_comptime: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var if_tok = self._advance()  # 'if'
        var arms = List[AstIfArm]()

        var cond_res = self._parse_cond_clause_list(interner, diag)
        if not cond_res[0]:
            self._sync_to_stmt_end()
            return self._emit_err_stmt(
                diag, if_tok.span, "E-PARSE-IF-COND", "invalid 'if' condition"
            )
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after 'if' condition",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], if_tok.span)
        var first_body = self._parse_suite(interner, diag)
        arms.append(
            AstIfArm(clauses=cond_res[1], body=first_body, kw_span=if_tok.span)
        )

        while self._peek().kind == TokenKind.kw_elif:
            var elif_tok = self._advance()
            var elif_cond = self._parse_cond_clause_list(interner, diag)
            if not elif_cond[0]:
                self._sync_to_stmt_end()
                return self._emit_err_stmt(
                    diag,
                    elif_tok.span,
                    "E-PARSE-ELIF-COND",
                    "invalid 'elif' condition",
                )
            var ec_ok = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'elif' condition",
                diag,
            )
            if not ec_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(ec_ok[2], elif_tok.span)
            var elif_body = self._parse_suite(interner, diag)
            arms.append(
                AstIfArm(
                    clauses=elif_cond[1],
                    body=elif_body,
                    kw_span=elif_tok.span,
                )
            )

        var else_body = SliceSpan.EMPTY
        if self._consume_if(TokenKind.kw_else):
            var el_ok = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'else'",
                diag,
            )
            if not el_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(el_ok[2], if_tok.span)
            else_body = self._parse_suite(interner, diag)

        var sp = self._span(if_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.if_stmt(
                self.arena.push_if_arms(arms), else_body, is_comptime
            ),
            sp,
        )

    def _parse_guard_stmt(
        mut self,
        is_comptime: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var g_tok = self._advance()  # 'guard' / '__guard'
        if interner.resolve_ref(g_tok.sym) == "__guard":
            _ = diag.emit(
                "W-PARSE-DEPRECATED-GUARD",
                g_tok.span,
                "'__guard' is deprecated; use 'guard'",
                DiagnosticSeverity.warning,
            )
        var clauses_res = self._parse_cond_clause_list(interner, diag)
        if not clauses_res[0]:
            self._sync_to_stmt_end()
            return self._emit_err_stmt(
                diag,
                g_tok.span,
                "E-PARSE-GUARD-COND",
                "invalid 'guard' condition",
            )
        var else_ok = self._expect(
            TokenKind.kw_else,
            "E-PARSE-GUARD-ELSE",
            "expected 'else' after 'guard' condition",
            diag,
        )
        if not else_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(else_ok[2], g_tok.span)
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after 'guard ... else'",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], g_tok.span)
        var else_body = self._parse_suite(interner, diag)
        var sp = self._span(g_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.guard_stmt(clauses_res[1], else_body, is_comptime), sp
        )

    def _parse_match_stmt(
        mut self,
        is_comptime: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var m_tok = self._advance()  # 'match' / '__match'
        var match_indent = m_tok.indent_col
        var subject = self._parse_expr_list(interner, diag)
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after match subject",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], m_tok.span)

        var nl_ok = self._expect(
            TokenKind.newline,
            "E-PARSE-MATCH-NEWLINE",
            "expected newline after 'match ...:'",
            diag,
        )
        if not nl_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(nl_ok[2], m_tok.span)

        var python_indented = self._consume_if(TokenKind.indent)
        var cases = List[AstMatchCase]()

        while not self._at_end():
            if self._consume_if(TokenKind.newline):
                continue
            if python_indented and self._peek().kind == TokenKind.dedent:
                break
            if self._peek().kind != TokenKind.kw_case:
                break
            if not python_indented and match_indent >= 0:
                if (
                    self._peek().indent_col >= 0
                    and self._peek().indent_col != match_indent
                ):
                    break

            var c_tok = self._advance()
            var pat = self._parse_expr_list(
                interner, diag, True, PREC_AS_PAT, stop_at_if=True
            )
            var guard_expr = ExprId.INVALID
            if self._consume_if(TokenKind.kw_if):
                guard_expr = self._parse_expr(interner, diag)
            var c_col_ok = self._expect(
                TokenKind.colon,
                "E-PARSE-CASE-COLON",
                "expected ':' after case pattern",
                diag,
            )
            if not c_col_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(c_col_ok[2], c_tok.span)
            var c_body = self._parse_suite(interner, diag)
            cases.append(
                AstMatchCase(
                    pattern=pat,
                    guard_expr=guard_expr,
                    body=c_body,
                    span=self._span(
                        c_tok.span.start_byte, self._prev_end_byte()
                    ),
                )
            )

        if python_indented:
            _ = self._consume_if(TokenKind.dedent)

        if len(cases) == 0:
            var did = self._emit_error(
                diag,
                m_tok.span,
                "E-PARSE-EMPTY-MATCH",
                "'match' statement requires at least one 'case' arm",
            )
            return self.arena.make_error_stmt(did, m_tok.span)

        var sp = self._span(m_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.match_stmt(
                subject, self.arena.push_match_cases(cases), is_comptime
            ),
            sp,
        )

    def _parse_for_stmt(
        mut self,
        is_comptime: Bool,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
    ) -> StmtId:
        var f_tok = self._advance()  # 'for'
        var target = self._parse_expr_list(
            interner, diag, True, PREC_VAR_REF_PAT, False, False
        )
        var in_ok = self._expect(
            TokenKind.kw_in,
            "E-PARSE-FOR-IN",
            "expected 'in' in 'for' loop",
            diag,
        )
        if not in_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(in_ok[2], f_tok.span)
        var iter_expr = self._parse_expr_list(interner, diag)
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after 'for' loop header",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], f_tok.span)
        var body = self._parse_suite(interner, diag)
        var else_body = SliceSpan.EMPTY
        if self._consume_if(TokenKind.kw_else):
            var el_ok = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'else'",
                diag,
            )
            if not el_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(el_ok[2], f_tok.span)
            else_body = self._parse_suite(interner, diag)
        var sp = self._span(f_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.for_stmt(target, iter_expr, body, else_body, is_comptime),
            sp,
        )

    def _parse_while_stmt(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> StmtId:
        var w_tok = self._advance()  # 'while'
        var clauses_res = self._parse_cond_clause_list(interner, diag)
        if not clauses_res[0]:
            self._sync_to_stmt_end()
            return self._emit_err_stmt(
                diag,
                w_tok.span,
                "E-PARSE-WHILE-COND",
                "invalid 'while' condition",
            )
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after 'while' condition",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], w_tok.span)
        var body = self._parse_suite(interner, diag)
        var else_body = SliceSpan.EMPTY
        if self._consume_if(TokenKind.kw_else):
            var el_ok = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'else'",
                diag,
            )
            if not el_ok[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(el_ok[2], w_tok.span)
            else_body = self._parse_suite(interner, diag)
        var sp = self._span(w_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.while_stmt(clauses_res[1], body, else_body), sp
        )

    def _parse_try_stmt(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> StmtId:
        var t_tok = self._advance()  # 'try'
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after 'try'",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], t_tok.span)
        var try_body = self._parse_suite(interner, diag)
        var excepts = List[AstExceptClause]()

        while self._peek().kind == TokenKind.kw_except:
            var ex_tok = self._advance()
            var ex_kind = ExceptClauseKind.catch_all_bare
            var target = ExprId.INVALID
            var err_type = ExprId.INVALID
            if self._peek().kind != TokenKind.colon and self._is_in_stmt():
                if self._peek().kind == TokenKind.kw_as:
                    var as_tok = self._advance()
                    if interner.resolve_ref(as_tok.sym) == "__as":
                        _ = diag.emit(
                            "W-PARSE-DEPRECATED-EXCEPT-AS",
                            as_tok.span,
                            "'__as' is deprecated; use 'as'",
                            DiagnosticSeverity.warning,
                        )
                    # `except as e:` / `except __as e:`
                    ex_kind = ExceptClauseKind.catch_all_bind
                    var btok = self._peek()
                    if (
                        btok.kind.is_identifier_or_escaped()
                        or btok.kind == TokenKind.kw_underscore
                    ):
                        _ = self._advance()
                        target = self.arena.alloc_expr(
                            ExprKind.decl_ref(
                                btok.sym,
                                btok.kind == TokenKind.escaped_identifier,
                            ),
                            btok.span,
                        )
                    else:
                        target = self._emit_err_expr(
                            diag,
                            self._cur_diag_span(),
                            "E-PARSE-EXCEPT-AS-NAME",
                            "expected identifier after 'as' in 'except' clause",
                        )
                else:
                    var first_e = self._parse_expr(
                        interner, diag, stop_at_as=True
                    )
                    if self._peek().kind == TokenKind.kw_as:
                        var as_tok = self._advance()
                        if interner.resolve_ref(as_tok.sym) == "__as":
                            _ = diag.emit(
                                "W-PARSE-DEPRECATED-EXCEPT-AS",
                                as_tok.span,
                                "'__as' is deprecated; use 'as'",
                                DiagnosticSeverity.warning,
                            )
                        # `except Type as e:` / `except Type __as e:`
                        ex_kind = ExceptClauseKind.typed
                        err_type = first_e
                        var btok = self._peek()
                        if (
                            btok.kind.is_identifier_or_escaped()
                            or btok.kind == TokenKind.kw_underscore
                        ):
                            _ = self._advance()
                            target = self.arena.alloc_expr(
                                ExprKind.decl_ref(
                                    btok.sym,
                                    btok.kind == TokenKind.escaped_identifier,
                                ),
                                btok.span,
                            )
                        else:
                            target = self._emit_err_expr(
                                diag,
                                self._cur_diag_span(),
                                "E-PARSE-EXCEPT-AS-NAME",
                                (
                                    "expected identifier after 'as' in 'except'"
                                    " clause"
                                ),
                            )
                    else:
                        var fu = self.arena.unwrap_parens(first_e)
                        var is_explicit_type_expr = False
                        if fu.is_valid():
                            match self.arena.get_expr(fu).kind:
                                case .attr_ref(_, _, _) | .subscript(_, _):
                                    is_explicit_type_expr = True
                                case _:
                                    pass
                        if is_explicit_type_expr:
                            ex_kind = ExceptClauseKind.typed
                            err_type = first_e
                        else:
                            ex_kind = ExceptClauseKind.legacy_ident
                            target = first_e
            var ex_col = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'except' clause",
                diag,
            )
            if not ex_col[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(ex_col[2], ex_tok.span)
            var ex_body = self._parse_suite(interner, diag)
            excepts.append(
                AstExceptClause(
                    kind=ex_kind,
                    target_expr=target,
                    body=ex_body,
                    span=self._span(
                        ex_tok.span.start_byte, self._prev_end_byte()
                    ),
                    type_expr=err_type,
                )
            )

        var else_body = SliceSpan.EMPTY
        if self._consume_if(TokenKind.kw_else):
            var el_col = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'else'",
                diag,
            )
            if not el_col[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(el_col[2], t_tok.span)
            else_body = self._parse_suite(interner, diag)

        var fin_body = SliceSpan.EMPTY
        if self._consume_if(TokenKind.kw_finally):
            var fin_col = self._expect(
                TokenKind.colon,
                "E-PARSE-EXPECTED-COLON",
                "expected ':' after 'finally'",
                diag,
            )
            if not fin_col[0]:
                self._sync_to_stmt_end()
                return self.arena.make_error_stmt(fin_col[2], t_tok.span)
            fin_body = self._parse_suite(interner, diag)

        var sp = self._span(t_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.try_stmt(
                try_body,
                self.arena.push_except_clauses(excepts),
                else_body,
                fin_body,
            ),
            sp,
        )

    def _parse_with_stmt(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> StmtId:
        var w_tok = self._advance()  # 'with'
        var items = List[AstWithItem]()
        while not self._at_end():
            var i_start = self._peek().span.start_byte
            var ctx_e = self._parse_expr(interner, diag, stop_at_as=True)
            var tgt_e = ExprId.INVALID
            if self._consume_if(TokenKind.kw_as):
                tgt_e = self._parse_expr(interner, diag)
            items.append(
                AstWithItem(
                    context_expr=ctx_e,
                    target_expr=tgt_e,
                    span=self._span(i_start, self._prev_end_byte()),
                )
            )
            if not self._consume_if(TokenKind.comma):
                break
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after 'with' clause",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], w_tok.span)
        var body = self._parse_suite(interner, diag)
        var sp = self._span(w_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.with_stmt(self.arena.push_with_items(items), body), sp
        )

    def _parse_mlir_region_decl(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ) -> StmtId:
        var mr_tok = self._advance()
        var name_tok = self._peek()
        var name_sym: UInt32 = 0
        if name_tok.kind.is_identifier_or_escaped():
            name_sym = self._advance().sym
        var params = List[AstParamSpec]()
        if self._consume_if(TokenKind.l_paren):
            var parsed = self._parse_arg_or_param_list(
                TokenKind.r_paren, False, False, interner, diag
            )
            params = parsed[1].copy()
            _ = self._expect(
                TokenKind.r_paren,
                "E-PARSE-MLIR-REGION-RPAREN",
                "expected ')' in '__mlir_region'",
                diag,
            )
        var col_ok = self._expect(
            TokenKind.colon,
            "E-PARSE-EXPECTED-COLON",
            "expected ':' after '__mlir_region' header",
            diag,
        )
        if not col_ok[0]:
            self._sync_to_stmt_end()
            return self.arena.make_error_stmt(col_ok[2], mr_tok.span)
        var body = self._parse_suite(interner, diag)
        var sp = self._span(mr_tok.span.start_byte, self._prev_end_byte())
        return self.arena.alloc_stmt(
            StmtKind.mlir_region_decl(
                name_sym, self.arena.push_params(params), body
            ),
            sp,
        )

    def _parse_simple_stmt(
        mut self,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
        decorators: SliceSpan = SliceSpan.EMPTY,
    ) -> StmtId:
        var tok = self._peek()

        if tok.kind == TokenKind.kw_pass:
            _ = self._advance()
            return self.arena.alloc_stmt(StmtKind.pass_stmt(), tok.span)

        if tok.kind == TokenKind.dot_dot_dot:
            _ = self._advance()
            return self.arena.alloc_stmt(StmtKind.ellipsis_stmt(), tok.span)

        if tok.kind == TokenKind.kw_break:
            _ = self._advance()
            return self.arena.alloc_stmt(StmtKind.break_stmt(), tok.span)

        if tok.kind == TokenKind.kw_continue:
            _ = self._advance()
            return self.arena.alloc_stmt(StmtKind.continue_stmt(), tok.span)

        if tok.kind == TokenKind.kw_return:
            _ = self._advance()
            var val = ExprId.INVALID
            if self._is_in_stmt() and self._peek().kind != TokenKind.semi:
                val = self._parse_expr_list(interner, diag)
            return self.arena.alloc_stmt(
                StmtKind.return_stmt(val),
                self._span(tok.span.start_byte, self._prev_end_byte()),
            )

        if tok.kind == TokenKind.kw_raise:
            _ = self._advance()
            var val = ExprId.INVALID
            if self._is_in_stmt() and self._peek().kind != TokenKind.semi:
                val = self._parse_expr(interner, diag)
            return self.arena.alloc_stmt(
                StmtKind.raise_stmt(val),
                self._span(tok.span.start_byte, self._prev_end_byte()),
            )

        if tok.kind == TokenKind.kw_assert:
            _ = self._advance()
            var cond = self._parse_expr(interner, diag)
            var msg = ExprId.INVALID
            if self._consume_if(TokenKind.comma):
                if self._is_in_stmt() and self._peek().kind != TokenKind.semi:
                    msg = self._parse_expr(interner, diag)
            return self.arena.alloc_stmt(
                StmtKind.assert_stmt(cond, msg, False),
                self._span(tok.span.start_byte, self._prev_end_byte()),
            )

        if tok.kind == TokenKind.kw_del:
            _ = self._advance()
            var tgt = self._parse_expr_list(interner, diag)
            return self.arena.alloc_stmt(
                StmtKind.del_stmt(tgt),
                self._span(tok.span.start_byte, self._prev_end_byte()),
            )

        if tok.kind == TokenKind.kw_yield:
            _ = self._advance()
            var val = ExprId.INVALID
            if self._is_in_stmt() and self._peek().kind != TokenKind.semi:
                val = self._parse_expr_list(interner, diag)
            return self.arena.alloc_stmt(
                StmtKind.yield_stmt(val),
                self._span(tok.span.start_byte, self._prev_end_byte()),
            )

        if tok.kind == TokenKind.kw_global or tok.kind == TokenKind.kw_nonlocal:
            var is_global = tok.kind == TokenKind.kw_global
            _ = self._advance()
            var syms = List[UInt32]()
            while self._peek().kind.is_identifier_or_escaped():
                syms.append(self._advance().sym)
                if not self._consume_if(TokenKind.comma):
                    break
            var sym_span = self.arena.push_syms(syms)
            var sp = self._span(tok.span.start_byte, self._prev_end_byte())
            if is_global:
                return self.arena.alloc_stmt(StmtKind.global_stmt(sym_span), sp)
            return self.arena.alloc_stmt(StmtKind.nonlocal_stmt(sym_span), sp)

        if tok.kind == TokenKind.kw_comptime:
            return self._parse_comptime_stmt(decorators, interner, diag)

        if tok.kind == TokenKind.kw_var or tok.kind == TokenKind.kw_ref:
            return self._parse_var_stmt(decorators, interner, diag)

        if tok.kind == TokenKind.kw_import or tok.kind == TokenKind.kw_from:
            return self._parse_import_stmt(decorators, interner, diag)

        # Expression, annotated assignment (`x: T = v`), assignment chain (`a = b = c`), or augmented assignment (`+=`)
        var lhs = self._parse_expr_list(interner, diag)
        if self._consume_if(TokenKind.colon):
            var type_ann = self._parse_expr(interner, diag)
            var init_expr = ExprId.INVALID
            if self._consume_if(TokenKind.equal):
                init_expr = self._parse_expr_list(interner, diag)
            var sp = self._span(
                self.arena.expr_span(lhs).start_byte,
                self._prev_end_byte(),
            )
            return self.arena.alloc_stmt(
                StmtKind.var_decl(
                    SliceSpan.EMPTY, lhs, type_ann, init_expr, False
                ),
                sp,
            )

        if self._consume_if(TokenKind.equal):
            var targets = List[ExprId]()
            targets.append(lhs)
            var rhs = self._parse_expr_list(interner, diag)
            while self._consume_if(TokenKind.equal):
                targets.append(rhs)
                rhs = self._parse_expr_list(interner, diag)
            var combined = rhs
            var idx = len(targets) - 1
            while idx >= 0:
                var t = targets[idx]
                var sp = self._span(
                    self.arena.expr_span(t).start_byte,
                    self.arena.expr_span(combined).end_byte,
                )
                combined = self.arena.alloc_expr(
                    ExprKind.binary_op(AstBinaryOp.assign, t, combined), sp
                )
                idx -= 1
            var stmt_sp = self.arena.expr_span(combined)
            return self.arena.alloc_stmt(StmtKind.expr_stmt(combined), stmt_sp)

        if case .some(aug_op) = _is_augmented_assign(self._peek().kind):
            _ = self._advance()
            var rhs = self._parse_expr_list(interner, diag)
            var sp = self._span(
                self.arena.expr_span(lhs).start_byte,
                self.arena.expr_span(rhs).end_byte,
            )
            var aug_e = self.arena.alloc_expr(
                ExprKind.binary_op(aug_op, lhs, rhs), sp
            )
            return self.arena.alloc_stmt(StmtKind.expr_stmt(aug_e), sp)

        var expr_sp = self.arena.expr_span(lhs)
        return self.arena.alloc_stmt(StmtKind.expr_stmt(lhs), expr_sp)

    def parse_module(
        mut self, mut interner: StringInterner, mut diag: DiagnosticEngine
    ):
        var top_stmts = List[StmtId]()
        while not self._at_end():
            if self.arena.cancelled or self.cancel.is_cancelled():
                self.arena.cancelled = True
                break
            if self._consume_if(TokenKind.newline):
                continue
            if self._consume_if(TokenKind.dedent):
                continue
            var before_pos = self.pos
            self._parse_stmt_into(top_stmts, interner, diag)
            if self.arena.cancelled:
                break
            if self.pos == before_pos and not self._at_end():
                _ = self._advance()

        if not self.arena.cancelled and self._peek().kind != TokenKind.eof:
            var rem = self._peek()
            var did = self._emit_error(
                diag,
                rem.span,
                "E-PARSE-TRAILING-TOKEN",
                "unexpected trailing token at end of module",
            )
            top_stmts.append(self.arena.make_error_stmt(did, rem.span))

        self.arena.module_stmts = self.arena.push_stmt_ids(top_stmts)


def parse_tokens(
    var stream: TokenStream,
    source: StringSpan[_],
    mut interner: StringInterner,
    mut diag: DiagnosticEngine,
    max_expr_nesting_depth: Int = MAX_PARSE_EXPR_DEPTH,
    cancel: CancelToken = CancelToken.none(),
) -> FileAstArena:
    """Parse a TokenStream into a FileAstArena, verifying complete EOF consumption.
    """
    var parser = _Parser(
        stream^,
        source,
        max_expr_depth=max_expr_nesting_depth,
        cancel=cancel,
    )
    parser.parse_module(interner, diag)
    return parser^.take_arena()


def parse_source(
    file_id: FileId,
    source: StringSpan[_],
    mut interner: StringInterner,
    mut diag: DiagnosticEngine,
    max_expr_nesting_depth: Int = MAX_PARSE_EXPR_DEPTH,
    cancel: CancelToken = CancelToken.none(),
) -> FileAstArena:
    """Lex and parse a Mojo 1.3.* source buffer into a FileAstArena."""
    from .lexer import lex_source

    var stream = lex_source(file_id, source, interner, diag, cancel=cancel)
    return parse_tokens(
        stream^,
        source,
        interner,
        diag,
        max_expr_nesting_depth=max_expr_nesting_depth,
        cancel=cancel,
    )
