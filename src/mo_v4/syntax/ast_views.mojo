"""Zero-cost typed AST views over CST GreenHandles (4 bytes each)."""

from std.collections import List

from .green import GreenArena, GreenHandle
from .syntax_kind import (
    FLAG_IS_MISSING,
    FLAG_UNCLOSED_DELIM,
    SyntaxKind,
)


def _find_child_kind(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> Optional[GreenHandle]:
    if not node.is_node():
        return None
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == target:
            return ch
    return None


def _find_decl_name_token(
    arena: GreenArena, decl: GreenHandle
) -> Optional[GreenHandle]:
    var hdr_opt = _find_child_kind(arena, decl, SyntaxKind.HEADER)
    if not hdr_opt:
        return None
    var hdr = hdr_opt.value()
    var n = arena.node_child_count(hdr)
    var seen_decl_kw = False
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        if ch.is_node():
            continue
        var k = arena.child_kind(ch)
        if k.is_trivia():
            continue
        if not seen_decl_kw:
            if (
                k == SyntaxKind.KW_ASYNC
                or k == SyntaxKind.KW_DEF
                or k == SyntaxKind.KW_FN
                or k == SyntaxKind.KW_STRUCT
                or k == SyntaxKind.KW_CLASS
                or k == SyntaxKind.KW_TRAIT
                or k == SyntaxKind.KW_ENUM
                or k == SyntaxKind.KW_UNION
                or k == SyntaxKind.KW_EXTENSION
                or k == SyntaxKind.KW_ALIAS
                or k == SyntaxKind.KW_COMPTIME
                or k == SyntaxKind.KW_VAR
            ):
                if k != SyntaxKind.KW_ASYNC:
                    seen_decl_kw = True
                continue
            continue
        if k.is_ident_like():
            return ch
        return None
    return None


def _collect_decorators(
    arena: GreenArena, decl: GreenHandle
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    var hdr_opt = _find_child_kind(arena, decl, SyntaxKind.HEADER)
    if not hdr_opt:
        return out^
    var hdr = hdr_opt.value()
    var n = arena.node_child_count(hdr)
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        if arena.child_kind(ch) == SyntaxKind.DECORATOR:
            out.append(ch)
    return out^


def _collect_param_lists(
    arena: GreenArena, decl: GreenHandle
) -> List[ParamList]:
    var out = List[ParamList]()
    var hdr_opt = _find_child_kind(arena, decl, SyntaxKind.HEADER)
    if not hdr_opt:
        return out^
    var hdr = hdr_opt.value()
    var n = arena.node_child_count(hdr)
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        if arena.child_kind(ch) == SyntaxKind.PARAM_LIST:
            out.append(ParamList(ch))
    return out^


def _header_has_keyword(
    arena: GreenArena, decl: GreenHandle, target: SyntaxKind
) -> Bool:
    var hdr_opt = _find_child_kind(arena, decl, SyntaxKind.HEADER)
    if not hdr_opt:
        return False
    var hdr = hdr_opt.value()
    var n = arena.node_child_count(hdr)
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        if ch.is_token() and arena.child_kind(ch) == target:
            return True
    return False


def _header_has_token(
    arena: GreenArena, decl: GreenHandle, target: SyntaxKind
) -> Bool:
    return _header_has_keyword(arena, decl, target)


def _node_name(arena: GreenArena, decl: GreenHandle) -> String:
    var tok = _find_decl_name_token(arena, decl)
    if not tok:
        return ""
    return arena.token_text(tok.value())


def _collect_child_kind(
    arena: GreenArena, parent: GreenHandle, target: SyntaxKind
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    var blk_opt = _find_child_kind(arena, parent, SyntaxKind.BLOCK)
    if not blk_opt:
        return out^
    var blk = blk_opt.value()
    var n = arena.node_child_count(blk)
    for i in range(n):
        var ch = arena.node_child_at(blk, i)
        if arena.child_kind(ch) == target:
            out.append(ch)
    return out^


def _collect_variants(
    arena: GreenArena, parent: GreenHandle
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    var blk_opt = _find_child_kind(arena, parent, SyntaxKind.BLOCK)
    if not blk_opt:
        return out^
    var blk = blk_opt.value()
    var n = arena.node_child_count(blk)
    for i in range(n):
        var ch = arena.node_child_at(blk, i)
        if arena.child_kind(ch) != SyntaxKind.COMPOUND_STMT:
            continue
        var hdr_opt = _find_child_kind(arena, ch, SyntaxKind.HEADER)
        if not hdr_opt:
            continue
        var hdr = hdr_opt.value()
        for j in range(arena.node_child_count(hdr)):
            var tok = arena.node_child_at(hdr, j)
            var tk = arena.child_kind(tok)
            if tk.is_trivia():
                continue
            if tk == SyntaxKind.KW_CASE:
                out.append(ch)
            break
    return out^


def _collect_items(
    arena: GreenArena, list_node: GreenHandle
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    if not list_node.is_node():
        return out^
    var n = arena.node_child_count(list_node)
    for i in range(n):
        var ch = arena.node_child_at(list_node, i)
        var k = arena.child_kind(ch)
        if (
            k.is_trivia()
            or k == SyntaxKind.L_PAREN
            or k == SyntaxKind.R_PAREN
            or k == SyntaxKind.L_BRACKET
            or k == SyntaxKind.R_BRACKET
            or k == SyntaxKind.COMMA
            or k == SyntaxKind.MISSING
        ):
            continue
        out.append(ch)
    return out^


@fieldwise_init
struct ParamList(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.PARAM_LIST:
            return Self(handle)
        return None

    def is_type_params(self, arena: GreenArena) -> Bool:
        if arena.node_child_count(self.handle) == 0:
            return False
        return (
            arena.child_kind(arena.node_child_at(self.handle, 0))
            == SyntaxKind.L_BRACKET
        )

    def is_unclosed(self, arena: GreenArena) -> Bool:
        var fl = arena.child_flags(self.handle)
        return (fl & (FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING)) != 0

    def items(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_items(arena, self.handle)


@fieldwise_init
struct ArgList(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.ARG_LIST:
            return Self(handle)
        return None

    def is_unclosed(self, arena: GreenArena) -> Bool:
        var fl = arena.child_flags(self.handle)
        return (fl & (FLAG_UNCLOSED_DELIM | FLAG_IS_MISSING)) != 0

    def args(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_items(arena, self.handle)


@fieldwise_init
struct FnDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.DECL_FUNC:
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def body(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.BLOCK)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def decorators(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_decorators(arena, self.handle)

    def is_async(self, arena: GreenArena) -> Bool:
        return _header_has_keyword(arena, self.handle, SyntaxKind.KW_ASYNC)

    def has_raises(self, arena: GreenArena) -> Bool:
        return _header_has_keyword(arena, self.handle, SyntaxKind.KW_RAISES)

    def has_where_clause(self, arena: GreenArena) -> Bool:
        return _header_has_keyword(arena, self.handle, SyntaxKind.KW_WHERE)

    def param_lists(self, arena: GreenArena) -> List[ParamList]:
        return _collect_param_lists(arena, self.handle)

    def type_params(self, arena: GreenArena) -> Optional[ParamList]:
        var pls = _collect_param_lists(arena, self.handle)
        for i in range(len(pls)):
            if pls[i].is_type_params(arena):
                return pls[i]
        return None

    def params(self, arena: GreenArena) -> Optional[ParamList]:
        var pls = _collect_param_lists(arena, self.handle)
        for i in range(len(pls)):
            if not pls[i].is_type_params(arena):
                return pls[i]
        return None


@fieldwise_init
struct StructDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if (
            handle.is_node()
            and arena.child_kind(handle) == SyntaxKind.DECL_STRUCT
        ):
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def body(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.BLOCK)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def decorators(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_decorators(arena, self.handle)

    def param_lists(self, arena: GreenArena) -> List[ParamList]:
        return _collect_param_lists(arena, self.handle)

    def has_where_clause(self, arena: GreenArena) -> Bool:
        return _header_has_keyword(arena, self.handle, SyntaxKind.KW_WHERE)

    def methods(self, arena: GreenArena) -> List[FnDef]:
        var raw = _collect_child_kind(arena, self.handle, SyntaxKind.DECL_FUNC)
        var out = List[FnDef](capacity=len(raw))
        for i in range(len(raw)):
            out.append(FnDef(raw[i]))
        return out^

    def fields(self, arena: GreenArena) -> List[VarDef]:
        var raw = _collect_child_kind(arena, self.handle, SyntaxKind.DECL_VAR)
        var out = List[VarDef](capacity=len(raw))
        for i in range(len(raw)):
            out.append(VarDef(raw[i]))
        return out^


@fieldwise_init
struct TraitDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.DECL_TRAIT:
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def body(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.BLOCK)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def decorators(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_decorators(arena, self.handle)

    def param_lists(self, arena: GreenArena) -> List[ParamList]:
        return _collect_param_lists(arena, self.handle)

    def has_where_clause(self, arena: GreenArena) -> Bool:
        return _header_has_keyword(arena, self.handle, SyntaxKind.KW_WHERE)

    def methods(self, arena: GreenArena) -> List[FnDef]:
        var raw = _collect_child_kind(arena, self.handle, SyntaxKind.DECL_FUNC)
        var out = List[FnDef](capacity=len(raw))
        for i in range(len(raw)):
            out.append(FnDef(raw[i]))
        return out^


@fieldwise_init
struct EnumDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.DECL_ENUM:
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def body(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.BLOCK)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def decorators(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_decorators(arena, self.handle)

    def variants(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_variants(arena, self.handle)

    def methods(self, arena: GreenArena) -> List[FnDef]:
        var raw = _collect_child_kind(arena, self.handle, SyntaxKind.DECL_FUNC)
        var out = List[FnDef](capacity=len(raw))
        for i in range(len(raw)):
            out.append(FnDef(raw[i]))
        return out^


@fieldwise_init
struct UnionDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.DECL_UNION:
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def body(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.BLOCK)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def decorators(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_decorators(arena, self.handle)

    def variants(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_variants(arena, self.handle)

    def methods(self, arena: GreenArena) -> List[FnDef]:
        var raw = _collect_child_kind(arena, self.handle, SyntaxKind.DECL_FUNC)
        var out = List[FnDef](capacity=len(raw))
        for i in range(len(raw)):
            out.append(FnDef(raw[i]))
        return out^


@fieldwise_init
struct ExtensionDef(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if (
            handle.is_node()
            and arena.child_kind(handle) == SyntaxKind.DECL_EXTENSION
        ):
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def body(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.BLOCK)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def has_where_clause(self, arena: GreenArena) -> Bool:
        return _header_has_keyword(arena, self.handle, SyntaxKind.KW_WHERE)

    def methods(self, arena: GreenArena) -> List[FnDef]:
        var raw = _collect_child_kind(arena, self.handle, SyntaxKind.DECL_FUNC)
        var out = List[FnDef](capacity=len(raw))
        for i in range(len(raw)):
            out.append(FnDef(raw[i]))
        return out^


@fieldwise_init
struct AliasDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.DECL_ALIAS:
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def has_type_annotation(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.COLON)

    def has_initializer(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.EQUAL)


@fieldwise_init
struct ComptimeDef(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if (
            handle.is_node()
            and arena.child_kind(handle) == SyntaxKind.DECL_COMPTIME
        ):
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def has_type_annotation(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.COLON)

    def has_initializer(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.EQUAL)


@fieldwise_init
struct VarDef(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if handle.is_node() and arena.child_kind(handle) == SyntaxKind.DECL_VAR:
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_decl_name_token(arena, self.handle)

    def name(self, arena: GreenArena) -> String:
        return _node_name(arena, self.handle)

    def has_type_annotation(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.COLON)

    def has_initializer(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.EQUAL)


@fieldwise_init
struct ImportStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if (
            handle.is_node()
            and arena.child_kind(handle) == SyntaxKind.IMPORT_STMT
        ):
            return Self(handle)
        return None

    def header(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.HEADER)

    def is_from_import(self, arena: GreenArena) -> Bool:
        var hdr_opt = self.header(arena)
        if not hdr_opt:
            return False
        var hdr = hdr_opt.value()
        for i in range(arena.node_child_count(hdr)):
            var ch = arena.node_child_at(hdr, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            return k == SyntaxKind.KW_FROM
        return False

    def is_relative(self, arena: GreenArena) -> Bool:
        return _header_has_token(arena, self.handle, SyntaxKind.DOT)


# ---------------------------------------------------------------------------
# Additive structured CST views (4 bytes each, PARSE_STRUCTURED mode)
# ---------------------------------------------------------------------------


def _first_non_trivia_child(
    arena: GreenArena, node: GreenHandle
) -> Optional[GreenHandle]:
    if not node.is_node():
        return None
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        if not arena.child_kind(ch).is_trivia():
            return ch
    return None


def _last_non_trivia_child(
    arena: GreenArena, node: GreenHandle
) -> Optional[GreenHandle]:
    if not node.is_node():
        return None
    var n = arena.node_child_count(node)
    for idx in range(n):
        var ch = arena.node_child_at(node, n - 1 - idx)
        if not arena.child_kind(ch).is_trivia():
            return ch
    return None


def _collect_children_by_kind(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    if not node.is_node():
        return out^
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == target:
            out.append(ch)
    return out^


def _collect_non_trivia_children(
    arena: GreenArena, node: GreenHandle
) -> List[GreenHandle]:
    var out = List[GreenHandle]()
    if not node.is_node():
        return out^
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        if not arena.child_kind(ch).is_trivia():
            out.append(ch)
    return out^


def _is_conv_kw(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.KW_MUT
        or k == SyntaxKind.KW_READ
        or k == SyntaxKind.KW_OUT
        or k == SyntaxKind.KW_VAR
        or k == SyntaxKind.KW_DEINIT
        or k == SyntaxKind.KW_OWNED
        or k == SyntaxKind.KW_BORROWED
        or k == SyntaxKind.KW_INOUT
        or k == SyntaxKind.KW_IMM
        or k == SyntaxKind.KW_REF
    )


def _cast_exact(
    arena: GreenArena, handle: GreenHandle, target: SyntaxKind
) -> Bool:
    return handle.is_node() and arena.child_kind(handle) == target


# --- Header clause & import item views ---


@fieldwise_init
struct ParamItem(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.PARAM_ITEM):
            return Self(handle)
        return None

    def is_separator(self, arena: GreenArena) -> Bool:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) != 1:
            return False
        var k = arena.child_kind(items[0])
        return (
            k == SyntaxKind.SLASH
            or k == SyntaxKind.SLASH_SLASH
            or k == SyntaxKind.STAR
        )

    def is_variadic(self, arena: GreenArena) -> Bool:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) < 2:
            return False
        var k = arena.child_kind(items[0])
        return k == SyntaxKind.STAR or k == SyntaxKind.STAR_STAR

    def convention_node(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        var idx = 0
        if idx < len(items) and (
            arena.child_kind(items[idx]) == SyntaxKind.STAR
            or arena.child_kind(items[idx]) == SyntaxKind.STAR_STAR
        ):
            idx += 1
        if idx < len(items):
            var k = arena.child_kind(items[idx])
            if _is_conv_kw(k) and idx + 1 < len(items):
                var nk = arena.child_kind(items[idx + 1])
                if nk != SyntaxKind.TYPE_ANNOTATION and nk != SyntaxKind.EQUAL:
                    return items[idx]
            if k == SyntaxKind.REF_TYPE_EXPR:
                return items[idx]
        return None

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        for i in range(len(items)):
            var ch = items[i]
            var k = arena.child_kind(ch)
            if (
                k == SyntaxKind.STAR
                or k == SyntaxKind.STAR_STAR
                or k == SyntaxKind.REF_TYPE_EXPR
            ):
                continue
            if _is_conv_kw(k) and i + 1 < len(items):
                var nk = arena.child_kind(items[i + 1])
                if nk != SyntaxKind.TYPE_ANNOTATION and nk != SyntaxKind.EQUAL:
                    continue
            if k == SyntaxKind.TYPE_ANNOTATION or k == SyntaxKind.EQUAL:
                break
            if ch.is_token() and (
                k.is_ident_like() or k == SyntaxKind.KW_REF
            ):
                return ch
            return None
        return None

    def name(self, arena: GreenArena) -> String:
        var tok = self.name_token(arena)
        if not tok:
            return ""
        return arena.token_text(tok.value())

    def type_annotation(self, arena: GreenArena) -> Optional[TypeAnnotation]:
        var ch = _find_child_kind(arena, self.handle, SyntaxKind.TYPE_ANNOTATION)
        if ch:
            return TypeAnnotation(ch.value())
        return None

    def default_value(self, arena: GreenArena) -> Optional[GreenHandle]:
        var seen_eq = False
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            if seen_eq:
                if k != SyntaxKind.MISSING:
                    return ch
                return None
            if k == SyntaxKind.EQUAL:
                seen_eq = True
        return None


@fieldwise_init
struct TraitComposition(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.TRAIT_COMPOSITION):
            return Self(handle)
        return None

    def traits(self, arena: GreenArena) -> List[GreenHandle]:
        var out = List[GreenHandle]()
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if not k.is_trivia() and k != SyntaxKind.AMP:
                out.append(ch)
        return out^


@fieldwise_init
struct WhereItem(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.WHERE_ITEM):
            return Self(handle)
        return None

    def expr(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)


@fieldwise_init
struct WhereClause(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.WHERE_CLAUSE):
            return Self(handle)
        return None

    def items(self, arena: GreenArena) -> List[WhereItem]:
        var raw = _collect_children_by_kind(
            arena, self.handle, SyntaxKind.WHERE_ITEM
        )
        var out = List[WhereItem](capacity=len(raw))
        for i in range(len(raw)):
            out.append(WhereItem(raw[i]))
        return out^


@fieldwise_init
struct ConformanceItem(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.CONFORMANCE_ITEM):
            return Self(handle)
        return None

    def has_where_clause(self, arena: GreenArena) -> Bool:
        return Bool(
            _find_child_kind(arena, self.handle, SyntaxKind.WHERE_CLAUSE)
        )

    def where_clause(self, arena: GreenArena) -> Optional[WhereClause]:
        var ch = _find_child_kind(arena, self.handle, SyntaxKind.WHERE_CLAUSE)
        if ch:
            return WhereClause(ch.value())
        return None


@fieldwise_init
struct ConformanceList(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.CONFORMANCE_LIST):
            return Self(handle)
        return None

    def items(self, arena: GreenArena) -> List[ConformanceItem]:
        var raw = _collect_children_by_kind(
            arena, self.handle, SyntaxKind.CONFORMANCE_ITEM
        )
        var out = List[ConformanceItem](capacity=len(raw))
        for i in range(len(raw)):
            out.append(ConformanceItem(raw[i]))
        return out^


@fieldwise_init
struct ReturnClause(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.RETURN_CLAUSE):
            return Self(handle)
        return None

    def return_type(self, arena: GreenArena) -> Optional[GreenHandle]:
        var seen_arrow = False
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            if seen_arrow:
                return ch
            if k == SyntaxKind.ARROW:
                seen_arrow = True
        return None

    def is_ref_return(self, arena: GreenArena) -> Bool:
        var rt = self.return_type(arena)
        return Bool(rt) and arena.child_kind(rt.value()) == SyntaxKind.REF_TYPE_EXPR


@fieldwise_init
struct RaisesClause(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.RAISES_CLAUSE):
            return Self(handle)
        return None

    def error_type(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)


@fieldwise_init
struct EffectClause(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.EFFECT_CLAUSE):
            return Self(handle)
        return None

    def effect_kind(self, arena: GreenArena) -> String:
        var first = _first_non_trivia_child(arena, self.handle)
        if not first or not first.value().is_token():
            return ""
        return arena.token_text(first.value())

    def args(self, arena: GreenArena) -> Optional[ArgList]:
        var ch = _find_child_kind(arena, self.handle, SyntaxKind.ARG_LIST)
        if ch:
            return ArgList(ch.value())
        return None


@fieldwise_init
struct ImportItem(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.IMPORT_ITEM):
            return Self(handle)
        return None

    def name_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)

    def alias_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        var seen_as = False
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            if seen_as:
                return ch
            if k == SyntaxKind.KW_AS:
                seen_as = True
        return None


@fieldwise_init
struct ImportClause(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.IMPORT_CLAUSE):
            return Self(handle)
        return None

    def items(self, arena: GreenArena) -> List[ImportItem]:
        var raw = _collect_children_by_kind(
            arena, self.handle, SyntaxKind.IMPORT_ITEM
        )
        var out = List[ImportItem](capacity=len(raw))
        for i in range(len(raw)):
            out.append(ImportItem(raw[i]))
        return out^


@fieldwise_init
struct TypeAnnotation(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.TYPE_ANNOTATION):
            return Self(handle)
        return None

    def type_expr(self, arena: GreenArena) -> Optional[GreenHandle]:
        var seen_colon = False
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            if seen_colon:
                return ch
            if k == SyntaxKind.COLON:
                seen_colon = True
        return None


@fieldwise_init
struct InlineSuite(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.INLINE_SUITE):
            return Self(handle)
        return None


# --- Statement views ---


@fieldwise_init
struct StmtList(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.STMT_LIST):
            return Self(handle)
        return None

    def statements(self, arena: GreenArena) -> List[GreenHandle]:
        var out = List[GreenHandle]()
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if not k.is_trivia() and k != SyntaxKind.SEMI:
                out.append(ch)
        return out^


@fieldwise_init
struct ExprStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.EXPR_STMT):
            return Self(handle)
        return None

    def expr(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)


@fieldwise_init
struct AssignStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.ASSIGN_STMT):
            return Self(handle)
        return None

    def target(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)

    def annotation(self, arena: GreenArena) -> Optional[TypeAnnotation]:
        var ch = _find_child_kind(arena, self.handle, SyntaxKind.TYPE_ANNOTATION)
        if ch:
            return TypeAnnotation(ch.value())
        return None

    def value(self, arena: GreenArena) -> Optional[GreenHandle]:
        var seen_eq = False
        var last: Optional[GreenHandle] = None
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            if k == SyntaxKind.EQUAL:
                seen_eq = True
                continue
            if seen_eq:
                last = ch
        return last


@fieldwise_init
struct AugAssignStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.AUG_ASSIGN_STMT):
            return Self(handle)
        return None

    def target(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)

    def value(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _last_non_trivia_child(arena, self.handle)


@fieldwise_init
struct ReturnStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.RETURN_STMT):
            return Self(handle)
        return None

    def value(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2:
            return items[1]
        return None


@fieldwise_init
struct YieldStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.YIELD_STMT):
            return Self(handle)
        return None

    def value(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2:
            return items[1]
        return None


@fieldwise_init
struct RaiseStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.RAISE_STMT):
            return Self(handle)
        return None

    def error_expr(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2:
            return items[1]
        return None


@fieldwise_init
struct AssertStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.ASSERT_STMT):
            return Self(handle)
        return None

    def condition(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2:
            return items[1]
        return None


@fieldwise_init
struct DelStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.DEL_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct PassStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.PASS_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct BreakStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.BREAK_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct ContinueStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.CONTINUE_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct GlobalStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.GLOBAL_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct CondChain(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.COND_CHAIN):
            return Self(handle)
        return None

    def items(self, arena: GreenArena) -> List[GreenHandle]:
        var out = List[GreenHandle]()
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if not k.is_trivia() and k != SyntaxKind.SEMI:
                out.append(ch)
        return out^


@fieldwise_init
struct CaseBinding(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.CASE_BINDING):
            return Self(handle)
        return None

    def pattern(self, arena: GreenArena) -> Optional[CasePattern]:
        var ch = _find_child_kind(arena, self.handle, SyntaxKind.CASE_PATTERN)
        if ch:
            return CasePattern(ch.value())
        return None

    def scrutinee(self, arena: GreenArena) -> Optional[GreenHandle]:
        var seen_eq = False
        for i in range(arena.node_child_count(self.handle)):
            var ch = arena.node_child_at(self.handle, i)
            var k = arena.child_kind(ch)
            if k.is_trivia():
                continue
            if not seen_eq:
                if k == SyntaxKind.EQUAL:
                    seen_eq = True
                continue
            if k != SyntaxKind.MISSING:
                return ch
        return None


@fieldwise_init
struct IfStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.IF_STMT):
            return Self(handle)
        return None

    def condition(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2 and arena.child_kind(items[1]) != SyntaxKind.COLON:
            return items[1]
        return None


@fieldwise_init
struct ElifStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.ELIF_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct ElseStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.ELSE_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct ForStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.FOR_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct WhileStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.WHILE_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct WithItem(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.WITH_ITEM):
            return Self(handle)
        return None


@fieldwise_init
struct WithStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.WITH_STMT):
            return Self(handle)
        return None

    def items(self, arena: GreenArena) -> List[WithItem]:
        var raw = _collect_children_by_kind(
            arena, self.handle, SyntaxKind.WITH_ITEM
        )
        var out = List[WithItem](capacity=len(raw))
        for i in range(len(raw)):
            out.append(WithItem(raw[i]))
        return out^


@fieldwise_init
struct TryStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.TRY_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct ExceptStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.EXCEPT_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct FinallyStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.FINALLY_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct MatchStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.MATCH_STMT):
            return Self(handle)
        return None

    def subject(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2 and arena.child_kind(items[1]) != SyntaxKind.COLON:
            return items[1]
        return None


@fieldwise_init
struct CaseStmt(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.CASE_STMT):
            return Self(handle)
        return None

    def pattern(self, arena: GreenArena) -> Optional[CasePattern]:
        var ch = _find_child_kind(arena, self.handle, SyntaxKind.CASE_PATTERN)
        if ch:
            return CasePattern(ch.value())
        return None


@fieldwise_init
struct GuardStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.GUARD_STMT):
            return Self(handle)
        return None

    def condition(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        for i in range(len(items)):
            var k = arena.child_kind(items[i])
            if k == SyntaxKind.KW_COMPTIME or k == SyntaxKind.KW_GUARD:
                continue
            if k == SyntaxKind.KW_ELSE or k == SyntaxKind.COLON:
                return None
            return items[i]
        return None


@fieldwise_init
struct ComptimeIfStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.COMPTIME_IF_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct ComptimeForStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.COMPTIME_FOR_STMT):
            return Self(handle)
        return None


@fieldwise_init
struct MlirRegionStmt(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.MLIR_REGION_STMT):
            return Self(handle)
        return None


# --- Expression & pattern views ---


@fieldwise_init
struct BinaryExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.BINARY_EXPR):
            return Self(handle)
        return None

    def lhs(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 1:
            return items[0]
        return None

    def op(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 2:
            return items[1]
        return None

    def rhs(self, arena: GreenArena) -> Optional[GreenHandle]:
        var items = _collect_non_trivia_children(arena, self.handle)
        if len(items) >= 3:
            return items[2]
        return None


@fieldwise_init
struct UnaryExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.UNARY_EXPR):
            return Self(handle)
        return None

    def op(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)

    def operand(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _last_non_trivia_child(arena, self.handle)


@fieldwise_init
struct CompareExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.COMPARE_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct BoolExpr(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.BOOL_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct TernaryExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.TERNARY_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct TransferExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.TRANSFER_EXPR):
            return Self(handle)
        return None

    def operand(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)


@fieldwise_init
struct WalrusExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.WALRUS_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct ParenExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.PAREN_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct TupleExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.TUPLE_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct ListExpr(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.LIST_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct DictItem(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.DICT_ITEM):
            return Self(handle)
        return None


@fieldwise_init
struct DictExpr(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.DICT_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct SetExpr(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.SET_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct CompClause(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.COMP_CLAUSE):
            return Self(handle)
        return None


@fieldwise_init
struct CompExpr(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if not handle.is_node():
            return None
        var k = arena.child_kind(handle)
        if (
            k == SyntaxKind.LIST_COMP
            or k == SyntaxKind.DICT_COMP
            or k == SyntaxKind.SET_COMP
            or k == SyntaxKind.GEN_EXPR
        ):
            return Self(handle)
        return None

    def clauses(self, arena: GreenArena) -> List[CompClause]:
        var raw = _collect_children_by_kind(
            arena, self.handle, SyntaxKind.COMP_CLAUSE
        )
        var out = List[CompClause](capacity=len(raw))
        for i in range(len(raw)):
            out.append(CompClause(raw[i]))
        return out^


@fieldwise_init
struct SubscriptExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.SUBSCRIPT_EXPR):
            return Self(handle)
        return None

    def target(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _first_non_trivia_child(arena, self.handle)

    def subscripts(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _find_child_kind(arena, self.handle, SyntaxKind.SUBSCRIPT_LIST)


@fieldwise_init
struct SliceExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.SLICE_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct StarredExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.STARRED_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct KeywordArg(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.KEYWORD_ARG):
            return Self(handle)
        return None


@fieldwise_init
struct LambdaExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.LAMBDA_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct FnTypeExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.FN_TYPE_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct ImplicitStringConcat(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.IMPLICIT_STRING_CONCAT):
            return Self(handle)
        return None

    def parts(self, arena: GreenArena) -> List[GreenHandle]:
        return _collect_non_trivia_children(arena, self.handle)


@fieldwise_init
struct IntrinsicExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.INTRINSIC_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct MlirExpr(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.MLIR_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct DotEnumExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.DOT_ENUM_EXPR):
            return Self(handle)
        return None

    def member_token(self, arena: GreenArena) -> Optional[GreenHandle]:
        return _last_non_trivia_child(arena, self.handle)


@fieldwise_init
struct RefTypeExpr(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.REF_TYPE_EXPR):
            return Self(handle)
        return None


@fieldwise_init
struct CasePattern(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.CASE_PATTERN):
            return Self(handle)
        return None


@fieldwise_init
struct OrPattern(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.OR_PATTERN):
            return Self(handle)
        return None


@fieldwise_init
struct AsPattern(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.AS_PATTERN):
            return Self(handle)
        return None


@fieldwise_init
struct RefBindingPattern(
    Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable
):
    var handle: GreenHandle

    @staticmethod
    def cast(arena: GreenArena, handle: GreenHandle) -> Optional[Self]:
        if _cast_exact(arena, handle, SyntaxKind.REF_BINDING_PATTERN):
            return Self(handle)
        return None


# ---------------------------------------------------------------------------
# Trivia & comment helper accessors
# ---------------------------------------------------------------------------


@always_inline
def is_comment_token(arena: GreenArena, handle: GreenHandle) -> Bool:
    return (
        handle.is_token() and arena.child_kind(handle) == SyntaxKind.TOK_COMMENT
    )


def _collect_comments_recursive(
    arena: GreenArena, handle: GreenHandle, mut out: List[GreenHandle]
):
    if handle.is_token():
        if arena.child_kind(handle) == SyntaxKind.TOK_COMMENT:
            out.append(handle)
        return
    for i in range(arena.node_child_count(handle)):
        _collect_comments_recursive(arena, arena.node_child_at(handle, i), out)


def leading_comments(
    arena: GreenArena, node: GreenHandle
) -> List[GreenHandle]:
    """Return `TOK_COMMENT` tokens appearing before the first non-trivia child of `node`."""
    var out = List[GreenHandle]()
    if not node.is_node():
        return out^
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.TRIVIA_GROUP:
            _collect_comments_recursive(arena, ch, out)
            continue
        if not k.is_trivia():
            break
        if k == SyntaxKind.TOK_COMMENT:
            out.append(ch)
    return out^


def trailing_comment(
    arena: GreenArena, node: GreenHandle
) -> Optional[GreenHandle]:
    """Return inline trailing `TOK_COMMENT` after the last non-trivia child of `node`."""
    if not node.is_node():
        return None
    var n = arena.node_child_count(node)
    var last_sig = -1
    for i in range(n):
        var k = arena.child_kind(arena.node_child_at(node, i))
        if not k.is_trivia() and k != SyntaxKind.TRIVIA_GROUP:
            last_sig = i
    var start = last_sig + 1 if last_sig >= 0 else 0
    for i in range(start, n):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.TOK_NEWLINE:
            return None
        if k == SyntaxKind.TOK_COMMENT:
            return ch
    return None


def dangling_comments(
    arena: GreenArena, node: GreenHandle
) -> List[GreenHandle]:
    """Return `TOK_COMMENT` tokens in trailing trivia/comment-only groups after the last code child."""
    var out = List[GreenHandle]()
    if not node.is_node():
        return out^
    var n = arena.node_child_count(node)
    var last_code = -1
    for i in range(n):
        var k = arena.child_kind(arena.node_child_at(node, i))
        if not k.is_trivia() and k != SyntaxKind.TRIVIA_GROUP:
            last_code = i
    var start = last_code + 1 if last_code >= 0 else 0
    var saw_nl = last_code < 0
    for i in range(start, n):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.TRIVIA_GROUP:
            _collect_comments_recursive(arena, ch, out)
            continue
        if k == SyntaxKind.TOK_NEWLINE:
            saw_nl = True
        elif k == SyntaxKind.TOK_COMMENT and saw_nl:
            out.append(ch)
    return out^


def count_blank_lines_in_trivia(arena: GreenArena, node: GreenHandle) -> Int:
    """Count empty (whitespace-only) lines contained within a trivia node."""
    if not node.is_node():
        return 0
    var blank_lines = 0
    var line_has_comment = False
    for i in range(arena.node_child_count(node)):
        var ch = arena.node_child_at(node, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.TOK_COMMENT:
            line_has_comment = True
        elif k == SyntaxKind.TOK_NEWLINE:
            if not line_has_comment:
                blank_lines += 1
            line_has_comment = False
    return blank_lines
