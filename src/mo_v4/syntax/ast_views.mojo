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
