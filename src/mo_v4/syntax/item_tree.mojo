"""ItemTree extraction from LAZY_DECL / TOP_SKIP (or FULL) CSTs.

Guarantees:
- Extracts top-level and nested declaration items (types, functions, methods,
  fields, aliases, comptime decls, extensions, imports, and enum/union variants)
  without entering function bodies.
- Assigns stable `DeclKey(file, path, disambiguator)` IDs.
- Records item-relative `anchor_rel_offset` (invariant under lines inserted above).
- Computes `header_hash` (`fnv1a_64`) STRICTLY over non-trivia tokens inside
  `HEADER` — excluding bodies, trivia/comments/whitespace/newlines, absolute
  offsets, and any syntax errors inside bodies.
"""

from std.collections import List
from std.hash import Hasher

from mo_v4.base import DeclKey, FileId, StringInterner, SymId

from .green import GreenArena, GreenHandle, GreenTree
from .syntax_kind import SyntaxKind


comptime _FNV_OFFSET: UInt64 = 0xCBF2_9CE4_8422_2325
comptime _FNV_PRIME: UInt64 = 0x0000_0100_0000_01B3


@always_inline
def _fnv_byte(mut h: UInt64, b: UInt8):
    h = (h ^ UInt64(b)) * _FNV_PRIME


@always_inline
def _fnv_u16(mut h: UInt64, v: UInt16):
    _fnv_byte(h, UInt8(v & 0xFF))
    _fnv_byte(h, UInt8((v >> 8) & 0xFF))


@always_inline
def _fnv_u32(mut h: UInt64, v: UInt32):
    _fnv_byte(h, UInt8(v & 0xFF))
    _fnv_byte(h, UInt8((v >> 8) & 0xFF))
    _fnv_byte(h, UInt8((v >> 16) & 0xFF))
    _fnv_byte(h, UInt8((v >> 24) & 0xFF))


@always_inline
def _fnv_u64(mut h: UInt64, v: UInt64):
    _fnv_u32(h, UInt32(v & 0xFFFF_FFFF))
    _fnv_u32(h, UInt32((v >> 32) & 0xFFFF_FFFF))


def _hash_header_tokens(arena: GreenArena, hnode: GreenHandle, mut h: UInt64):
    """Feed strictly non-trivia leaf tokens inside `hnode` into FNV-1a state."""
    if hnode.is_token():
        var td = arena.token_data(hnode)
        var kind = SyntaxKind(td.kind)
        if kind.is_trivia():
            return
        _fnv_u16(h, td.kind)
        _fnv_u32(h, td.text_len)
        var tbs = arena.token_bytes_span(hnode)
        for i in range(len(tbs)):
            _fnv_byte(h, tbs[i])
        return

    var clen = arena.node_child_count(hnode)
    for i in range(clen):
        _hash_header_tokens(arena, arena.node_child_at(hnode, i), h)


def compute_header_hash(arena: GreenArena, hdr: GreenHandle) -> UInt64:
    """Compute `fnv1a_64` over non-trivia tokens in `HEADER` only."""
    var h = _FNV_OFFSET
    _hash_header_tokens(arena, hdr, h)
    return h


@fieldwise_init
struct ItemKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    var value: UInt8

    comptime FUNC = Self(0)
    comptime STRUCT = Self(1)
    comptime TRAIT = Self(2)
    comptime ENUM = Self(3)
    comptime UNION = Self(4)
    comptime EXTENSION = Self(5)
    comptime ALIAS = Self(6)
    comptime COMPTIME = Self(7)
    comptime VAR = Self(8)
    comptime IMPORT = Self(9)
    comptime VARIANT = Self(10)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def __hash__[H: Hasher](self, mut hasher: H):
        self.value.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        if self == Self.FUNC:
            writer.write("FUNC")
        elif self == Self.STRUCT:
            writer.write("STRUCT")
        elif self == Self.TRAIT:
            writer.write("TRAIT")
        elif self == Self.ENUM:
            writer.write("ENUM")
        elif self == Self.UNION:
            writer.write("UNION")
        elif self == Self.EXTENSION:
            writer.write("EXTENSION")
        elif self == Self.ALIAS:
            writer.write("ALIAS")
        elif self == Self.COMPTIME:
            writer.write("COMPTIME")
        elif self == Self.VAR:
            writer.write("VAR")
        elif self == Self.IMPORT:
            writer.write("IMPORT")
        elif self == Self.VARIANT:
            writer.write("VARIANT")
        else:
            writer.write("UNKNOWN")


@fieldwise_init
struct Visibility(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    var value: UInt8

    comptime PUBLIC = Self(0)
    comptime PRIVATE = Self(1)
    comptime DUNDER = Self(2)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def __hash__[H: Hasher](self, mut hasher: H):
        self.value.__hash__(hasher)

    def write_to[W: Writer](self, mut writer: W):
        if self == Self.PUBLIC:
            writer.write("PUBLIC")
        elif self == Self.PRIVATE:
            writer.write("PRIVATE")
        else:
            writer.write("DUNDER")


def _classify_visibility(name_bytes: Span[UInt8, _]) -> Visibility:
    var n = len(name_bytes)
    if n >= 4:
        if (
            name_bytes[0] == UInt8(ord("_"))
            and name_bytes[1] == UInt8(ord("_"))
            and name_bytes[n - 1] == UInt8(ord("_"))
            and name_bytes[n - 2] == UInt8(ord("_"))
        ):
            return Visibility.DUNDER
    if n >= 1 and name_bytes[0] == UInt8(ord("_")):
        return Visibility.PRIVATE
    return Visibility.PUBLIC


struct ItemEntry(Copyable, Movable):
    var key: DeclKey
    var kind: ItemKind
    var visibility: Visibility
    var name: SymId
    var parent_idx: Int32
    var node_handle: GreenHandle
    var anchor_rel_offset: UInt32
    var header_hash: UInt64
    var has_body: Bool

    def __init__(
        out self,
        var key: DeclKey,
        kind: ItemKind,
        visibility: Visibility,
        name: SymId,
        parent_idx: Int32,
        node_handle: GreenHandle,
        anchor_rel_offset: UInt32,
        header_hash: UInt64,
        has_body: Bool,
    ):
        self.key = key^
        self.kind = kind
        self.visibility = visibility
        self.name = name
        self.parent_idx = parent_idx
        self.node_handle = node_handle
        self.anchor_rel_offset = anchor_rel_offset
        self.header_hash = header_hash
        self.has_body = has_body

    def __init__(out self, *, copy: Self):
        self.key = copy.key.copy()
        self.kind = copy.kind
        self.visibility = copy.visibility
        self.name = copy.name
        self.parent_idx = copy.parent_idx
        self.node_handle = copy.node_handle
        self.anchor_rel_offset = copy.anchor_rel_offset
        self.header_hash = copy.header_hash
        self.has_body = copy.has_body


struct ItemTree(Copyable, Movable, Sized):
    var file_id: FileId
    var items: List[ItemEntry]
    var tree_hash: UInt64

    def __init__(out self, file_id: FileId):
        self.file_id = file_id
        self.items = List[ItemEntry]()
        self.tree_hash = _FNV_OFFSET

    def __init__(out self, *, copy: Self):
        self.file_id = copy.file_id
        self.items = copy.items.copy()
        self.tree_hash = copy.tree_hash

    def __len__(self) -> Int:
        return len(self.items)

    def top_level_indices(self) -> List[Int]:
        var out = List[Int]()
        for i in range(len(self.items)):
            if self.items[i].parent_idx < 0:
                out.append(i)
        return out^

    def children_of(self, parent_idx: Int) -> List[Int]:
        var out = List[Int]()
        var target = Int32(parent_idx)
        for i in range(len(self.items)):
            if self.items[i].parent_idx == target:
                out.append(i)
        return out^

    def find_by_name(self, name_sym: SymId, parent_idx: Int = -1) -> List[Int]:
        var out = List[Int]()
        var target = Int32(parent_idx)
        for i in range(len(self.items)):
            if (
                self.items[i].parent_idx == target
                and self.items[i].name == name_sym
            ):
                out.append(i)
        return out^


def _find_child_handle(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> GreenHandle:
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == target:
            return ch
    return GreenHandle.INVALID


def _normalize_header_name(
    var raw: String, k: SyntaxKind, rel_off: UInt32
) -> Tuple[String, UInt32]:
    """Strip balanced outer backticks from `TOK_BACKTICK` names and advance `rel_off`.
    """
    if k == SyntaxKind.TOK_BACKTICK:
        var n = raw.byte_length()
        if n >= 2:
            var bs = raw.as_bytes()
            if bs[0] == UInt8(ord("`")) and bs[n - 1] == UInt8(ord("`")):
                return (String(raw[byte = 1 : n - 1]), rel_off + UInt32(1))
    return (raw^, rel_off)


def _header_name_and_rel_offset(
    arena: GreenArena,
    hdr: GreenHandle,
    is_import: Bool,
    is_variant: Bool,
) -> Tuple[String, UInt32]:
    """Return `(item_name_text, rel_byte_offset_from_item_start)`."""
    var n = arena.node_child_count(hdr)
    var rel_off: UInt32 = 0
    var seen_kw = False
    for i in range(n):
        var ch = arena.node_child_at(hdr, i)
        var tlen = arena.child_text_len(ch)
        if ch.is_node():
            if seen_kw and arena.child_kind(ch) == SyntaxKind.CALL_EXPR:
                var inner_rel = rel_off
                var inner_n = arena.node_child_count(ch)
                for ii in range(inner_n):
                    var ich = arena.node_child_at(ch, ii)
                    var itlen = arena.child_text_len(ich)
                    if ich.is_token():
                        var ik = arena.child_kind(ich)
                        if ik.is_trivia():
                            inner_rel += itlen
                            continue
                        if ik.is_ident_like():
                            return _normalize_header_name(
                                arena.token_text(ich), ik, inner_rel
                            )
                        break
                    inner_rel += itlen
            rel_off += tlen
            continue
        var k = arena.child_kind(ch)
        if k.is_trivia():
            rel_off += tlen
            continue
        if not seen_kw:
            if is_import:
                if k == SyntaxKind.KW_IMPORT or k == SyntaxKind.KW_FROM:
                    seen_kw = True
                    rel_off += tlen
                    continue
            elif is_variant:
                if k == SyntaxKind.KW_CASE:
                    seen_kw = True
                    rel_off += tlen
                    continue
            elif (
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
                    seen_kw = True
                rel_off += tlen
                continue
            rel_off += tlen
            continue
        if is_import and k == SyntaxKind.DOT:
            rel_off += tlen
            continue
        if k.is_ident_like():
            return _normalize_header_name(arena.token_text(ch), k, rel_off)
        return ("", rel_off)
    return ("", 0)


def _node_kind_to_item_kind(k: SyntaxKind) -> Optional[ItemKind]:
    if k == SyntaxKind.DECL_FUNC:
        return ItemKind.FUNC
    if k == SyntaxKind.DECL_STRUCT:
        return ItemKind.STRUCT
    if k == SyntaxKind.DECL_TRAIT:
        return ItemKind.TRAIT
    if k == SyntaxKind.DECL_ENUM:
        return ItemKind.ENUM
    if k == SyntaxKind.DECL_UNION:
        return ItemKind.UNION
    if k == SyntaxKind.DECL_EXTENSION:
        return ItemKind.EXTENSION
    if k == SyntaxKind.DECL_ALIAS:
        return ItemKind.ALIAS
    if k == SyntaxKind.DECL_COMPTIME:
        return ItemKind.COMPTIME
    if k == SyntaxKind.DECL_VAR:
        return ItemKind.VAR
    if k == SyntaxKind.IMPORT_STMT:
        return ItemKind.IMPORT
    return None


def _count_prior_same_key(
    items: List[ItemEntry], parent_idx: Int32, name: SymId
) -> UInt32:
    var count: UInt32 = 0
    for i in range(len(items)):
        if items[i].parent_idx == parent_idx and items[i].name == name:
            count += 1
    return count


def _extract_scope_children(
    arena: GreenArena,
    scope_block: GreenHandle,
    parent_idx: Int32,
    parent_is_enum_or_union: Bool,
    scope_path: List[SymId],
    mut interner: StringInterner,
    mut tree: ItemTree,
):
    var n = arena.node_child_count(scope_block)
    for i in range(n):
        var ch = arena.node_child_at(scope_block, i)
        if not ch.is_node():
            continue
        var ck = arena.child_kind(ch)

        var ik_opt = _node_kind_to_item_kind(ck)
        var is_variant = False
        if (
            not ik_opt
            and parent_is_enum_or_union
            and ck == SyntaxKind.COMPOUND_STMT
        ):
            var chdr = _find_child_handle(arena, ch, SyntaxKind.HEADER)
            if chdr.is_valid():
                for j in range(arena.node_child_count(chdr)):
                    var tok = arena.node_child_at(chdr, j)
                    var tk = arena.child_kind(tok)
                    if tk.is_trivia():
                        continue
                    if tk == SyntaxKind.KW_CASE:
                        ik_opt = ItemKind.VARIANT
                        is_variant = True
                    break
        if not ik_opt:
            continue

        var ik = ik_opt.value()
        var hdr = _find_child_handle(arena, ch, SyntaxKind.HEADER)
        if not hdr.is_valid():
            continue
        var blk = _find_child_handle(arena, ch, SyntaxKind.BLOCK)
        var is_import = ik == ItemKind.IMPORT
        var info = _header_name_and_rel_offset(
            arena, hdr, is_import, is_variant
        )
        var name_str = info[0]
        var rel_off = info[1]
        var name_sym = interner.intern(name_str)
        var vis = _classify_visibility(name_str.as_bytes())
        var disamb = _count_prior_same_key(tree.items, parent_idx, name_sym)
        var path = scope_path.copy()
        path.append(name_sym)
        var key = DeclKey(tree.file_id, path.copy(), disamb)
        var hhash = compute_header_hash(arena, hdr)
        var entry_idx = Int32(len(tree.items))
        tree.items.append(
            ItemEntry(
                key^,
                ik,
                vis,
                name_sym,
                parent_idx,
                ch,
                rel_off,
                hhash,
                blk.is_valid(),
            )
        )

        # Recurse ONLY into type-like declaration bodies (never function bodies).
        if blk.is_valid() and ck.is_type_decl_node():
            var child_is_eu = (
                ck == SyntaxKind.DECL_ENUM or ck == SyntaxKind.DECL_UNION
            )
            _extract_scope_children(
                arena, blk, entry_idx, child_is_eu, path, interner, tree
            )


def _compute_tree_hash(tree: ItemTree) -> UInt64:
    var h = _FNV_OFFSET
    for i in range(len(tree.items)):
        ref it = tree.items[i]
        _fnv_byte(h, it.kind.value)
        _fnv_byte(h, it.visibility.value)
        _fnv_u32(h, UInt32(it.parent_idx))
        _fnv_u32(h, it.name.raw)
        _fnv_u32(h, it.key.disambiguator)
        _fnv_u32(h, it.anchor_rel_offset)
        _fnv_u64(h, it.header_hash)
    return h


def extract_item_tree(
    file_id: FileId,
    arena: GreenArena,
    root: GreenHandle,
    mut interner: StringInterner,
) -> ItemTree:
    """Extract an `ItemTree` from a `LAZY_DECL`, `TOP_SKIP`, or `FULL` CST root.
    """
    var tree = ItemTree(file_id)
    if root.is_node():
        var root_path = List[SymId]()
        _extract_scope_children(
            arena, root, -1, False, root_path, interner, tree
        )
    tree.tree_hash = _compute_tree_hash(tree)
    return tree^


def extract_item_tree_from_tree(
    file_id: FileId,
    tree: GreenTree,
    mut interner: StringInterner,
) -> ItemTree:
    return extract_item_tree(file_id, tree.arena[], tree.root, interner)
