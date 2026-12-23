"""Immutable structurally shared `PersistentMap[K, V]` and `PersistentVec[T]`.

Designed for zero-undo-log speculative trials: cloning a map or vector is O(1),
updates copy only the root-to-leaf path (`<= 13` levels for 32-way HAMT, `<= 7`
levels for 32-way vector trie), and all untouched subtrees remain shared via
reference-counted immutable nodes.
"""

from std.collections import List, Optional
from std.hash import Hashable, hash
from std.memory import ArcPointer

from mo_v4.base.hash import mix64


comptime _TRIE_BITS: Int = 5
comptime _TRIE_WIDTH: Int = 32
comptime _TRIE_MASK: Int = 31
comptime _HAMT_MAX_SHIFT: Int = 60


@always_inline
def _popcount32(x: UInt32) -> Int:
    var v = x
    v = v - ((v >> UInt32(1)) & UInt32(0x5555_5555))
    v = (v & UInt32(0x3333_3333)) + ((v >> UInt32(2)) & UInt32(0x3333_3333))
    v = (v + (v >> UInt32(4))) & UInt32(0x0F0F_0F0F)
    return Int((v * UInt32(0x0101_0101)) >> UInt32(24))


def _list_insert[T: Copyable & Deinitable](
    src: List[T], idx: Int, var val: T
) -> List[T]:
    var n = len(src)
    var out = List[T](capacity=n + 1)
    for i in range(idx):
        out.append(src[i].copy())
    out.append(val^)
    for i in range(idx, n):
        out.append(src[i].copy())
    return out^


def _list_replace[T: Copyable & Deinitable](
    src: List[T], idx: Int, var val: T
) -> List[T]:
    var n = len(src)
    var out = List[T](capacity=n)
    for i in range(idx):
        out.append(src[i].copy())
    out.append(val^)
    for i in range(idx + 1, n):
        out.append(src[i].copy())
    return out^


def _list_remove[T: Copyable & Deinitable](src: List[T], idx: Int) -> List[T]:
    var n = len(src)
    var out = List[T](capacity=n - 1 if n > 0 else 0)
    for i in range(n):
        if i != idx:
            out.append(src[i].copy())
    return out^


# ===-----------------------------------------------------------------------===#
# PersistentMap (32-way bitmap-indexed HAMT)
# ===-----------------------------------------------------------------------===#


struct _MapEntry[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](Copyable, Movable):
    var key: Self.K
    var value: Self.V
    var key_hash: UInt64

    def __init__(out self, var key: Self.K, var value: Self.V, key_hash: UInt64):
        self.key = key^
        self.value = value^
        self.key_hash = key_hash


struct _HamtNode[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](Copyable, Movable):
    var entry_bitmap: UInt32
    var child_bitmap: UInt32
    var entries: List[_MapEntry[Self.K, Self.V]]
    var children: List[ArcPointer[_HamtNode[Self.K, Self.V]]]
    var collisions: List[_MapEntry[Self.K, Self.V]]

    def __init__(out self):
        self.entry_bitmap = UInt32(0)
        self.child_bitmap = UInt32(0)
        self.entries = List[_MapEntry[Self.K, Self.V]]()
        self.children = List[ArcPointer[_HamtNode[Self.K, Self.V]]]()
        self.collisions = List[_MapEntry[Self.K, Self.V]]()

    def __init__(
        out self,
        entry_bitmap: UInt32,
        child_bitmap: UInt32,
        var entries: List[_MapEntry[Self.K, Self.V]],
        var children: List[ArcPointer[_HamtNode[Self.K, Self.V]]],
        var collisions: List[_MapEntry[Self.K, Self.V]],
    ):
        self.entry_bitmap = entry_bitmap
        self.child_bitmap = child_bitmap
        self.entries = entries^
        self.children = children^
        self.collisions = collisions^

    def is_empty(self) -> Bool:
        return (
            self.entry_bitmap == 0
            and self.child_bitmap == 0
            and len(self.collisions) == 0
        )


def _make_pair_node[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](
    a: _MapEntry[K, V],
    b: _MapEntry[K, V],
    shift: Int,
) -> ArcPointer[_HamtNode[K, V]]:
    if shift >= _HAMT_MAX_SHIFT:
        var cols = List[_MapEntry[K, V]](capacity=2)
        cols.append(a.copy())
        cols.append(b.copy())
        return ArcPointer(
            _HamtNode[K, V](
                UInt32(0),
                UInt32(0),
                List[_MapEntry[K, V]](),
                List[ArcPointer[_HamtNode[K, V]]](),
                cols^,
            )
        )
    var sa = Int((a.key_hash >> UInt64(shift)) & UInt64(_TRIE_MASK))
    var sb = Int((b.key_hash >> UInt64(shift)) & UInt64(_TRIE_MASK))
    if sa != sb:
        var entries = List[_MapEntry[K, V]](capacity=2)
        if sa < sb:
            entries.append(a.copy())
            entries.append(b.copy())
        else:
            entries.append(b.copy())
            entries.append(a.copy())
        var bm = (UInt32(1) << UInt32(sa)) | (UInt32(1) << UInt32(sb))
        return ArcPointer(
            _HamtNode[K, V](
                bm,
                UInt32(0),
                entries^,
                List[ArcPointer[_HamtNode[K, V]]](),
                List[_MapEntry[K, V]](),
            )
        )
    var child = _make_pair_node(a, b, shift + _TRIE_BITS)
    var children = List[ArcPointer[_HamtNode[K, V]]](capacity=1)
    children.append(child)
    return ArcPointer(
        _HamtNode[K, V](
            UInt32(0),
            UInt32(1) << UInt32(sa),
            List[_MapEntry[K, V]](),
            children^,
            List[_MapEntry[K, V]](),
        )
    )


def _hamt_get[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](
    root: ArcPointer[_HamtNode[K, V]],
    key: K,
    key_hash: UInt64,
) -> Optional[V]:
    var cur = root
    var shift = 0
    while True:
        ref node = cur.ptr()[]
        if shift >= _HAMT_MAX_SHIFT:
            for i in range(len(node.collisions)):
                if node.collisions[i].key == key:
                    return Optional(node.collisions[i].value.copy())
            return None
        var slot = Int((key_hash >> UInt64(shift)) & UInt64(_TRIE_MASK))
        var bit = UInt32(1) << UInt32(slot)
        if (node.entry_bitmap & bit) != 0:
            var e_idx = _popcount32(node.entry_bitmap & (bit - UInt32(1)))
            if node.entries[e_idx].key == key:
                return Optional(node.entries[e_idx].value.copy())
            return None
        if (node.child_bitmap & bit) != 0:
            var c_idx = _popcount32(node.child_bitmap & (bit - UInt32(1)))
            var next_node = node.children[c_idx]
            cur = next_node
            shift += _TRIE_BITS
            continue
        return None


def _hamt_insert[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](
    node_arc: ArcPointer[_HamtNode[K, V]],
    entry: _MapEntry[K, V],
    shift: Int,
) -> Tuple[ArcPointer[_HamtNode[K, V]], Bool]:
    ref node = node_arc.ptr()[]
    if shift >= _HAMT_MAX_SHIFT:
        for i in range(len(node.collisions)):
            if node.collisions[i].key == entry.key:
                var new_cols = _list_replace(node.collisions, i, entry.copy())
                return (
                    ArcPointer(
                        _HamtNode[K, V](
                            UInt32(0),
                            UInt32(0),
                            List[_MapEntry[K, V]](),
                            List[ArcPointer[_HamtNode[K, V]]](),
                            new_cols^,
                        )
                    ),
                    False,
                )
        var new_cols = _list_insert(
            node.collisions, len(node.collisions), entry.copy()
        )
        return (
            ArcPointer(
                _HamtNode[K, V](
                    UInt32(0),
                    UInt32(0),
                    List[_MapEntry[K, V]](),
                    List[ArcPointer[_HamtNode[K, V]]](),
                    new_cols^,
                )
            ),
            True,
        )

    var slot = Int((entry.key_hash >> UInt64(shift)) & UInt64(_TRIE_MASK))
    var bit = UInt32(1) << UInt32(slot)
    var below = bit - UInt32(1)

    if (node.entry_bitmap & bit) != 0:
        var e_idx = _popcount32(node.entry_bitmap & below)
        if node.entries[e_idx].key == entry.key:
            var new_entries = _list_replace(node.entries, e_idx, entry.copy())
            return (
                ArcPointer(
                    _HamtNode[K, V](
                        node.entry_bitmap,
                        node.child_bitmap,
                        new_entries^,
                        node.children.copy(),
                        List[_MapEntry[K, V]](),
                    )
                ),
                False,
            )
        var new_child = _make_pair_node(
            node.entries[e_idx], entry, shift + _TRIE_BITS
        )
        var c_idx = _popcount32(node.child_bitmap & below)
        var new_entries = _list_remove(node.entries, e_idx)
        var new_children = _list_insert(node.children, c_idx, new_child)
        return (
            ArcPointer(
                _HamtNode[K, V](
                    node.entry_bitmap ^ bit,
                    node.child_bitmap | bit,
                    new_entries^,
                    new_children^,
                    List[_MapEntry[K, V]](),
                )
            ),
            True,
        )

    if (node.child_bitmap & bit) != 0:
        var c_idx = _popcount32(node.child_bitmap & below)
        var res = _hamt_insert(node.children[c_idx], entry, shift + _TRIE_BITS)
        var new_children = _list_replace(node.children, c_idx, res[0])
        return (
            ArcPointer(
                _HamtNode[K, V](
                    node.entry_bitmap,
                    node.child_bitmap,
                    node.entries.copy(),
                    new_children^,
                    List[_MapEntry[K, V]](),
                )
            ),
            res[1],
        )

    var e_idx = _popcount32(node.entry_bitmap & below)
    var new_entries = _list_insert(node.entries, e_idx, entry.copy())
    return (
        ArcPointer(
            _HamtNode[K, V](
                node.entry_bitmap | bit,
                node.child_bitmap,
                new_entries^,
                node.children.copy(),
                List[_MapEntry[K, V]](),
            )
        ),
        True,
    )


def _hamt_remove[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](
    node_arc: ArcPointer[_HamtNode[K, V]],
    key: K,
    key_hash: UInt64,
    shift: Int,
) -> Tuple[Optional[ArcPointer[_HamtNode[K, V]]], Bool]:
    ref node = node_arc.ptr()[]
    if shift >= _HAMT_MAX_SHIFT:
        for i in range(len(node.collisions)):
            if node.collisions[i].key == key:
                if len(node.collisions) == 1:
                    return (None, True)
                var new_cols = _list_remove(node.collisions, i)
                return (
                    Optional(
                        ArcPointer(
                            _HamtNode[K, V](
                                UInt32(0),
                                UInt32(0),
                                List[_MapEntry[K, V]](),
                                List[ArcPointer[_HamtNode[K, V]]](),
                                new_cols^,
                            )
                        )
                    ),
                    True,
                )
        return (Optional(node_arc), False)

    var slot = Int((key_hash >> UInt64(shift)) & UInt64(_TRIE_MASK))
    var bit = UInt32(1) << UInt32(slot)
    var below = bit - UInt32(1)

    if (node.entry_bitmap & bit) != 0:
        var e_idx = _popcount32(node.entry_bitmap & below)
        if node.entries[e_idx].key != key:
            return (Optional(node_arc), False)
        var new_ebm = node.entry_bitmap ^ bit
        if new_ebm == 0 and node.child_bitmap == 0:
            return (None, True)
        var new_entries = _list_remove(node.entries, e_idx)
        return (
            Optional(
                ArcPointer(
                    _HamtNode[K, V](
                        new_ebm,
                        node.child_bitmap,
                        new_entries^,
                        node.children.copy(),
                        List[_MapEntry[K, V]](),
                    )
                )
            ),
            True,
        )

    if (node.child_bitmap & bit) != 0:
        var c_idx = _popcount32(node.child_bitmap & below)
        var res = _hamt_remove(
            node.children[c_idx], key, key_hash, shift + _TRIE_BITS
        )
        if not res[1]:
            return (Optional(node_arc), False)
        if case .some(new_child) = res[0]:
            var new_children = _list_replace(node.children, c_idx, new_child)
            return (
                Optional(
                    ArcPointer(
                        _HamtNode[K, V](
                            node.entry_bitmap,
                            node.child_bitmap,
                            node.entries.copy(),
                            new_children^,
                            List[_MapEntry[K, V]](),
                        )
                    )
                ),
                True,
            )
        var new_cbm = node.child_bitmap ^ bit
        if node.entry_bitmap == 0 and new_cbm == 0:
            return (None, True)
        var new_children = _list_remove(node.children, c_idx)
        return (
            Optional(
                ArcPointer(
                    _HamtNode[K, V](
                        node.entry_bitmap,
                        new_cbm,
                        node.entries.copy(),
                        new_children^,
                        List[_MapEntry[K, V]](),
                    )
                )
            ),
            True,
        )

    return (Optional(node_arc), False)


def _hamt_collect_items[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](
    node_arc: ArcPointer[_HamtNode[K, V]],
    mut out: List[Tuple[K, V]],
):
    ref node = node_arc.ptr()[]
    for i in range(len(node.entries)):
        out.append((node.entries[i].key.copy(), node.entries[i].value.copy()))
    for i in range(len(node.collisions)):
        out.append(
            (node.collisions[i].key.copy(), node.collisions[i].value.copy())
        )
    for i in range(len(node.children)):
        _hamt_collect_items(node.children[i], out)


struct PersistentMap[
    K: Copyable & Deinitable & Equatable & Hashable,
    V: Copyable & Deinitable,
](Copyable, ImplicitlyCopyable, Movable, Sized):
    """Immutable structurally shared hash map (32-way bitmap-indexed HAMT)."""

    var _root: Optional[ArcPointer[_HamtNode[Self.K, Self.V]]]
    var _len: Int

    def __init__(out self):
        self._root = None
        self._len = 0

    def __init__(
        out self,
        root: Optional[ArcPointer[_HamtNode[Self.K, Self.V]]],
        length: Int,
    ):
        self._root = root
        self._len = length

    @always_inline
    def __len__(self) -> Int:
        return self._len

    @always_inline
    def is_empty(self) -> Bool:
        return self._len == 0

    def get(self, key: Self.K) -> Optional[Self.V]:
        if case .some(root) = self._root:
            var kh = mix64(UInt64(hash(key)))
            return _hamt_get(root, key, kh)
        return None

    def contains(self, key: Self.K) -> Bool:
        return Bool(self.get(key))

    def insert(self, key: Self.K, var value: Self.V) -> Self:
        """Return a new map with `key -> value`, sharing all untouched subtrees."""
        var kh = mix64(UInt64(hash(key)))
        var entry = _MapEntry[Self.K, Self.V](key.copy(), value^, kh)
        if case .some(root) = self._root:
            var res = _hamt_insert(root, entry, 0)
            var next_len = self._len + 1 if res[1] else self._len
            return Self(Optional(res[0]), next_len)
        var slot = Int(kh & UInt64(_TRIE_MASK))
        var entries = List[_MapEntry[Self.K, Self.V]](capacity=1)
        entries.append(entry^)
        var root_node = ArcPointer(
            _HamtNode[Self.K, Self.V](
                UInt32(1) << UInt32(slot),
                UInt32(0),
                entries^,
                List[ArcPointer[_HamtNode[Self.K, Self.V]]](),
                List[_MapEntry[Self.K, Self.V]](),
            )
        )
        return Self(Optional(root_node), 1)

    def remove(self, key: Self.K) -> Self:
        """Return a new map without `key`, or an O(1) clone if absent."""
        if case .some(root) = self._root:
            var kh = mix64(UInt64(hash(key)))
            var res = _hamt_remove(root, key, kh, 0)
            if not res[1]:
                return self.copy()
            return Self(res[0], self._len - 1)
        return Self()

    def items(self) -> List[Tuple[Self.K, Self.V]]:
        var out = List[Tuple[Self.K, Self.V]](capacity=self._len)
        if case .some(root) = self._root:
            _hamt_collect_items(root, out)
        return out^

    def shares_root(self, other: Self) -> Bool:
        """Return True iff both maps point at the exact same root allocation."""
        if case .some(lr) = self._root:
            if case .some(rr) = other._root:
                return lr is rr
            return False
        return not other._root


# ===-----------------------------------------------------------------------===#
# PersistentVec (32-way bit-partitioned trie with immutable tail)
# ===-----------------------------------------------------------------------===#


struct _VecNode[T: Copyable & Deinitable](Copyable, Movable):
    var leaves: List[Self.T]
    var children: List[ArcPointer[_VecNode[Self.T]]]

    def __init__(
        out self,
        var leaves: List[Self.T],
        var children: List[ArcPointer[_VecNode[Self.T]]],
    ):
        self.leaves = leaves^
        self.children = children^


def _vec_tail_offset(length: Int) -> Int:
    if length <= 0:
        return 0
    return ((length - 1) >> _TRIE_BITS) << _TRIE_BITS


def _vec_new_path[T: Copyable & Deinitable](
    level: Int, leaf: ArcPointer[_VecNode[T]]
) -> ArcPointer[_VecNode[T]]:
    if level == 0:
        return leaf
    var children = List[ArcPointer[_VecNode[T]]](capacity=1)
    children.append(_vec_new_path(level - _TRIE_BITS, leaf))
    return ArcPointer(_VecNode[T](List[T](), children^))


def _vec_push_leaf[T: Copyable & Deinitable](
    level: Int,
    node_arc: ArcPointer[_VecNode[T]],
    leaf: ArcPointer[_VecNode[T]],
    leaf_start: Int,
) -> ArcPointer[_VecNode[T]]:
    ref node = node_arc.ptr()[]
    var child_idx = (leaf_start >> level) & _TRIE_MASK
    if level == _TRIE_BITS:
        var new_children = _list_insert(
            node.children, len(node.children), leaf
        )
        return ArcPointer(_VecNode[T](List[T](), new_children^))
    if child_idx < len(node.children):
        var updated = _vec_push_leaf(
            level - _TRIE_BITS, node.children[child_idx], leaf, leaf_start
        )
        var new_children = _list_replace(node.children, child_idx, updated)
        return ArcPointer(_VecNode[T](List[T](), new_children^))
    var new_children = _list_insert(
        node.children,
        len(node.children),
        _vec_new_path(level - _TRIE_BITS, leaf),
    )
    return ArcPointer(_VecNode[T](List[T](), new_children^))


def _vec_pop_leaf[T: Copyable & Deinitable](
    level: Int,
    node_arc: ArcPointer[_VecNode[T]],
    leaf_start: Int,
) -> Optional[ArcPointer[_VecNode[T]]]:
    ref node = node_arc.ptr()[]
    var child_idx = (leaf_start >> level) & _TRIE_MASK
    if level == _TRIE_BITS:
        if child_idx == 0:
            return None
        var new_children = List[ArcPointer[_VecNode[T]]](capacity=child_idx)
        for i in range(child_idx):
            new_children.append(node.children[i])
        return Optional(ArcPointer(_VecNode[T](List[T](), new_children^)))
    var sub = _vec_pop_leaf(
        level - _TRIE_BITS, node.children[child_idx], leaf_start
    )
    if case .some(new_child) = sub:
        var new_children = _list_replace(node.children, child_idx, new_child)
        return Optional(ArcPointer(_VecNode[T](List[T](), new_children^)))
    if child_idx == 0:
        return None
    var new_children = List[ArcPointer[_VecNode[T]]](capacity=child_idx)
    for i in range(child_idx):
        new_children.append(node.children[i])
    return Optional(ArcPointer(_VecNode[T](List[T](), new_children^)))


def _vec_leaf_for[T: Copyable & Deinitable](
    root: ArcPointer[_VecNode[T]],
    shift: Int,
    idx: Int,
) -> ArcPointer[_VecNode[T]]:
    var cur = root
    var level = shift
    while level > 0:
        var child_idx = (idx >> level) & _TRIE_MASK
        var next_node = cur.ptr()[].children[child_idx]
        cur = next_node
        level -= _TRIE_BITS
    return cur


def _vec_set[T: Copyable & Deinitable](
    level: Int,
    node_arc: ArcPointer[_VecNode[T]],
    idx: Int,
    var val: T,
) -> ArcPointer[_VecNode[T]]:
    ref node = node_arc.ptr()[]
    if level == 0:
        var new_leaves = _list_replace(node.leaves, idx & _TRIE_MASK, val^)
        return ArcPointer(
            _VecNode[T](new_leaves^, List[ArcPointer[_VecNode[T]]]())
        )
    var child_idx = (idx >> level) & _TRIE_MASK
    var updated = _vec_set(
        level - _TRIE_BITS, node.children[child_idx], idx, val^
    )
    var new_children = _list_replace(node.children, child_idx, updated)
    return ArcPointer(_VecNode[T](List[T](), new_children^))


struct PersistentVec[T: Copyable & Deinitable](
    Copyable, ImplicitlyCopyable, Movable, Sized
):
    """Immutable structurally shared vector (32-way bit-partitioned trie + tail)."""

    var _root: Optional[ArcPointer[_VecNode[Self.T]]]
    var _tail: Optional[ArcPointer[List[Self.T]]]
    var _len: Int
    var _shift: Int

    def __init__(out self):
        self._root = None
        self._tail = None
        self._len = 0
        self._shift = 0

    def __init__(
        out self,
        root: Optional[ArcPointer[_VecNode[Self.T]]],
        tail: Optional[ArcPointer[List[Self.T]]],
        length: Int,
        shift: Int,
    ):
        self._root = root
        self._tail = tail
        self._len = length
        self._shift = shift

    @always_inline
    def __len__(self) -> Int:
        return self._len

    @always_inline
    def is_empty(self) -> Bool:
        return self._len == 0

    def get(self, idx: Int) -> Optional[Self.T]:
        if idx < 0 or idx >= self._len:
            return None
        var tail_off = _vec_tail_offset(self._len)
        if idx >= tail_off:
            if case .some(tail) = self._tail:
                return Optional(tail.ptr()[][idx - tail_off].copy())
            return None
        if case .some(root) = self._root:
            var leaf = _vec_leaf_for(root, self._shift, idx)
            return Optional(leaf.ptr()[].leaves[idx & _TRIE_MASK].copy())
        return None

    def push(self, var val: Self.T) -> Self:
        """Return a new vector with `val` appended, sharing unmodified nodes."""
        if self._len == 0:
            var t = List[Self.T](capacity=1)
            t.append(val^)
            return Self(None, Optional(ArcPointer(t^)), 1, 0)

        var tail_off = _vec_tail_offset(self._len)
        var tail_len = self._len - tail_off
        if tail_len < _TRIE_WIDTH:
            var old_tail = self._tail.value()
            var new_tail = _list_insert(old_tail.ptr()[], tail_len, val^)
            return Self(
                self._root,
                Optional(ArcPointer(new_tail^)),
                self._len + 1,
                self._shift,
            )

        # Tail is full (32 elements): commit it as a leaf into the trie.
        var leaf = ArcPointer(
            _VecNode[Self.T](
                self._tail.value().ptr()[].copy(),
                List[ArcPointer[_VecNode[Self.T]]](),
            )
        )
        var next_tail = List[Self.T](capacity=1)
        next_tail.append(val^)
        if tail_off == 0:
            return Self(
                Optional(leaf),
                Optional(ArcPointer(next_tail^)),
                self._len + 1,
                0,
            )
        var old_root = self._root.value()
        if (tail_off >> _TRIE_BITS) >= (1 << self._shift):
            var new_children = List[ArcPointer[_VecNode[Self.T]]](capacity=2)
            new_children.append(old_root)
            new_children.append(_vec_new_path(self._shift, leaf))
            var new_root = ArcPointer(
                _VecNode[Self.T](List[Self.T](), new_children^)
            )
            return Self(
                Optional(new_root),
                Optional(ArcPointer(next_tail^)),
                self._len + 1,
                self._shift + _TRIE_BITS,
            )
        var updated_root = _vec_push_leaf(self._shift, old_root, leaf, tail_off)
        return Self(
            Optional(updated_root),
            Optional(ArcPointer(next_tail^)),
            self._len + 1,
            self._shift,
        )

    def set(self, idx: Int, var val: Self.T) raises -> Self:
        """Return a new vector with element `idx` replaced."""
        if idx < 0 or idx >= self._len:
            raise Error(
                t"PersistentVec index {idx} out of bounds (len={self._len})"
            )
        var tail_off = _vec_tail_offset(self._len)
        if idx >= tail_off:
            var old_tail = self._tail.value()
            var new_tail = _list_replace(old_tail.ptr()[], idx - tail_off, val^)
            return Self(
                self._root,
                Optional(ArcPointer(new_tail^)),
                self._len,
                self._shift,
            )
        var new_root = _vec_set(self._shift, self._root.value(), idx, val^)
        return Self(
            Optional(new_root),
            self._tail,
            self._len,
            self._shift,
        )

    def pop(self) -> Self:
        """Return a new vector without its last element (empty stays empty)."""
        if self._len <= 1:
            return Self()
        var tail_off = _vec_tail_offset(self._len)
        var tail_len = self._len - tail_off
        if tail_len > 1:
            var old_tail = self._tail.value()
            var new_tail = List[Self.T](capacity=tail_len - 1)
            for i in range(tail_len - 1):
                new_tail.append(old_tail.ptr()[][i].copy())
            return Self(
                self._root,
                Optional(ArcPointer(new_tail^)),
                self._len - 1,
                self._shift,
            )
        var new_tail_off = tail_off - _TRIE_WIDTH
        var old_root = self._root.value()
        var pulled_leaf = _vec_leaf_for(old_root, self._shift, new_tail_off)
        var new_tail = pulled_leaf.ptr()[].leaves.copy()
        if self._shift == 0:
            return Self(None, Optional(ArcPointer(new_tail^)), self._len - 1, 0)
        var new_root_opt = _vec_pop_leaf(self._shift, old_root, new_tail_off)
        var new_shift = self._shift
        if case .some(var nr) = new_root_opt:
            while new_shift > 0 and len(nr.ptr()[].children) == 1:
                var only = nr.ptr()[].children[0]
                nr = only
                new_shift -= _TRIE_BITS
            return Self(
                Optional(nr),
                Optional(ArcPointer(new_tail^)),
                self._len - 1,
                new_shift,
            )
        return Self(None, Optional(ArcPointer(new_tail^)), self._len - 1, 0)

    def shares_root(self, other: Self) -> Bool:
        """Return True iff both vectors share the exact same root trie allocation."""
        if case .some(lr) = self._root:
            if case .some(rr) = other._root:
                return lr is rr
            return False
        return not other._root

    def shares_tail(self, other: Self) -> Bool:
        """Return True iff both vectors share the exact same tail allocation."""
        if case .some(lt) = self._tail:
            if case .some(rt) = other._tail:
                return lt is rt
            return False
        return not other._tail
