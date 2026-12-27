"""Access contract representation, `__accesses(...)` parser, and checker.

Implements Mojo 1.3.0 explicit `__accesses(...)` contract parsing and
field-sensitive body/call enforcement over CoreIR places and two-tier origins.

# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1158-1529
"""

from std.collections import Dict, List, Optional

from mo_v4.base import DiagId, DiagNote, Diagnostic, Severity, TextSpan
from mo_v4.core_ir import OriginKind, OriginRef, OriginTable


# ===-----------------------------------------------------------------------===#
# AccessKind
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct AccessKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Permission or operation kind in an `__accesses(...)` contract.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1482-1528
    """

    var code: UInt8

    comptime READ = Self(0)
    comptime MUT = Self(1)
    comptime TAKE = Self(2)
    comptime INIT = Self(3)
    comptime DEINIT = Self(4)
    comptime NONE = Self(5)

    @always_inline
    def is_none(self) -> Bool:
        return self.code == 5

    @always_inline
    def is_mutating(self) -> Bool:
        return (
            self.code == 1
            or self.code == 2
            or self.code == 3
            or self.code == 4
        )

    def allows(self, required: AccessKind) -> Bool:
        """True if holding `self` access permits performing `required`."""
        if self.code == 5:  # NONE
            return False
        if required.code == 5:
            return True
        if self.code == required.code:
            return True
        if self.code == 1:  # MUT permits READ, MUT, INIT (overwrite)
            return required.code == 0 or required.code == 3
        if self.code == 2:  # TAKE permits READ, TAKE
            return required.code == 0
        if self.code == 4:  # DEINIT permits READ, DEINIT
            return required.code == 0
        return False

    def verb_str(self) -> StaticString:
        if self.code == 0:
            return "reading"
        if self.code == 1:
            return "mutating"
        if self.code == 2:
            return "taking"
        if self.code == 3:
            return "initializing"
        if self.code == 4:
            return "deinitializing"
        return "accessing"

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "read"
        if self.code == 1:
            return "mut"
        if self.code == 2:
            return "take"
        if self.code == 3:
            return "init"
        if self.code == 4:
            return "deinit"
        return "none"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# ===-----------------------------------------------------------------------===#
# Path helpers
# ===-----------------------------------------------------------------------===#


def _is_ws(b: Byte) -> Bool:
    return b == 0x20 or b == 0x09 or b == 0x0A or b == 0x0D


def _trim_slice(bytes: Span[Byte, _], start: Int, end: Int) -> Tuple[Int, Int]:
    var s = start
    var e = end
    while s < e and _is_ws(bytes[s]):
        s += 1
    while e > s and _is_ws(bytes[e - 1]):
        e -= 1
    return (s, e)


def _str_from_slice(bytes: Span[Byte, _], start: Int, end: Int) -> String:
    if end <= start:
        return String("")
    return String(StringSpan(unsafe_from_utf8=bytes[start:end]))


def _split_dotted_path(path: String) -> List[String]:
    """Splits `a.b.c` into `['a', 'b', 'c']`, dropping empty segments."""
    var out = List[String]()
    var bs = path.as_bytes()
    var n = len(bs)
    var seg_start = 0
    for i in range(n):
        if bs[i] == 0x2E:  # '.'
            var tr = _trim_slice(bs, seg_start, i)
            if tr[1] > tr[0]:
                out.append(_str_from_slice(bs, tr[0], tr[1]))
            seg_start = i + 1
    var tr = _trim_slice(bs, seg_start, n)
    if tr[1] > tr[0]:
        out.append(_str_from_slice(bs, tr[0], tr[1]))
    return out^


def _path_covers(allowed: List[String], accessed: List[String]) -> Bool:
    """True if `allowed` is equal to or a dotted prefix of `accessed`.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1485-1486
    Field sensitivity: permission for `pair.first` does NOT cover `pair`.
    """
    if len(allowed) == 0 or len(allowed) > len(accessed):
        return False
    for i in range(len(allowed)):
        if allowed[i] != accessed[i]:
            return False
    return True


def _strip_quotes(s: String) -> Tuple[String, Bool]:
    var bs = s.as_bytes()
    var n = len(bs)
    if n >= 2 and (
        (bs[0] == 0x22 and bs[n - 1] == 0x22)
        or (bs[0] == 0x27 and bs[n - 1] == 0x27)
    ):
        return (_str_from_slice(bs, 1, n - 1), True)
    return (s, False)


def _is_valid_ident_start_byte(b: UInt8) -> Bool:
    return (
        (b >= 0x61 and b <= 0x7A)
        or (b >= 0x41 and b <= 0x5A)
        or b == 0x5F
    )


def _is_valid_ident_cont_byte(b: UInt8) -> Bool:
    return _is_valid_ident_start_byte(b) or (b >= 0x30 and b <= 0x39)


def _is_valid_ident_part(s: String) -> Bool:
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    for i in range(len(bs)):
        if not _is_valid_ident_cont_byte(bs[i]):
            return False
    return True


# ===-----------------------------------------------------------------------===#
# AccessEntry & AccessContract
# ===-----------------------------------------------------------------------===#


struct AccessEntry(Copyable, Movable):
    """One parsed clause inside `__accesses(...)`.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1159-1167
    """

    var path: String
    var segments: List[String]
    var kind: AccessKind
    var origin: OriginRef
    var span: TextSpan
    var is_origin_param: Bool

    def __init__(
        out self,
        path: String,
        kind: AccessKind,
        origin: OriginRef = OriginRef.INVALID,
        span: TextSpan = TextSpan.unknown(),
        is_origin_param: Bool = False,
    ):
        self.path = path
        self.segments = _split_dotted_path(path)
        self.kind = kind
        self.origin = origin
        self.span = span.copy()
        self.is_origin_param = is_origin_param

    def root(self) -> String:
        if len(self.segments) > 0:
            return self.segments[0]
        return self.path


struct AccessContract(Copyable, Movable):
    """Parsed `__accesses(...)` contract attached to a function or method.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1159-1167,1439-1466
    """

    var entries: List[AccessEntry]
    var has_contract: Bool
    var nested_read_only: Bool
    var nested_read_none: Bool
    var is_indeterminate: Bool
    var parse_error: String
    var clause_span: TextSpan

    def __init__(
        out self,
        has_contract: Bool = False,
        clause_span: TextSpan = TextSpan.unknown(),
    ):
        self.entries = List[AccessEntry]()
        self.has_contract = has_contract
        self.nested_read_only = False
        self.nested_read_none = False
        self.is_indeterminate = False
        self.parse_error = String("")
        self.clause_span = clause_span.copy()

    def is_valid(self) -> Bool:
        return self.parse_error.byte_length() == 0

    def is_empty(self) -> Bool:
        return not self.has_contract and len(self.entries) == 0

    def add_entry(
        mut self,
        path: String,
        kind: AccessKind,
        origin: OriginRef = OriginRef.INVALID,
        span: TextSpan = TextSpan.unknown(),
    ):
        self.has_contract = True
        self.entries.append(AccessEntry(path, kind, origin, span))

    def has_root(self, root_name: String) -> Bool:
        for i in range(len(self.entries)):
            if (
                not self.entries[i].is_origin_param
                and self.entries[i].root() == root_name
            ):
                return True
        return False

    def lookup_exact(self, path: String) -> Optional[AccessKind]:
        var segs = _split_dotted_path(path)
        for i in range(len(self.entries)):
            if len(self.entries[i].segments) == len(segs) and _path_covers(
                self.entries[i].segments, segs
            ):
                return Optional(self.entries[i].kind)
        return None

    def allows_access(self, path: String, required: AccessKind) -> Bool:
        """True if `self` permits performing `required` access on `path`.

        Roots not mentioned in `entries` are unrestricted (default Mojo
        convention semantics). When a root IS mentioned (even via a subfield
        like `imm pair.first`), only accesses covered by an entry for that root
        with sufficient permission are allowed.

        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1503-1520
        """
        if not self.has_contract or self.is_indeterminate:
            return True
        var segs = _split_dotted_path(path)
        if len(segs) == 0:
            return True
        var root = segs[0]
        if not self.has_root(root):
            return True
        for i in range(len(self.entries)):
            ref ent = self.entries[i]
            if ent.is_origin_param or ent.root() != root:
                continue
            if _path_covers(ent.segments, segs) and ent.kind.allows(required):
                return True
        return False


# ===-----------------------------------------------------------------------===#
# `__accesses(...)` Parser
# ===-----------------------------------------------------------------------===#


def _parse_access_keyword(kw: String) -> Optional[AccessKind]:
    if kw == "none":
        return Optional(AccessKind.NONE)
    if kw == "imm" or kw == "read":
        return Optional(AccessKind.READ)
    if kw == "mut":
        return Optional(AccessKind.MUT)
    if kw == "take" or kw == "var" or kw == "owned":
        return Optional(AccessKind.TAKE)
    if kw == "init" or kw == "out":
        return Optional(AccessKind.INIT)
    if kw == "deinit":
        return Optional(AccessKind.DEINIT)
    return None


def _strip_accesses_wrapper(text: String) -> String:
    """Strips optional `__accesses(...)` or outer `(...)` wrapper."""
    var bs = text.as_bytes()
    var tr = _trim_slice(bs, 0, len(bs))
    var inner = _str_from_slice(bs, tr[0], tr[1])
    var prefix = String("__accesses")
    if inner.startswith(prefix):
        var ibs_pre = inner.as_bytes()
        var plen = prefix.byte_length()
        if plen == len(ibs_pre) or not _is_valid_ident_cont_byte(ibs_pre[plen]):
            var rest = _str_from_slice(ibs_pre, plen, len(ibs_pre))
            var rbs = rest.as_bytes()
            var rtr = _trim_slice(rbs, 0, len(rbs))
            inner = _str_from_slice(rbs, rtr[0], rtr[1])
    var ibs = inner.as_bytes()
    if len(ibs) >= 2 and ibs[0] == 0x28 and ibs[len(ibs) - 1] == 0x29:
        var ptr = _trim_slice(ibs, 1, len(ibs) - 1)
        return _str_from_slice(ibs, ptr[0], ptr[1])
    return inner


def _skip_quoted_bytes(bs: Span[UInt8, _], start: Int) -> Int:
    var n = len(bs)
    var q = bs[start]
    if start + 2 < n and bs[start + 1] == q and bs[start + 2] == q:
        var i = start + 3
        while i < n:
            if bs[i] == 0x5C and i + 1 < n:  # '\\'
                i += 2
                continue
            if i + 2 < n and bs[i] == q and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
            i += 1
        return n
    var i = start + 1
    while i < n:
        if bs[i] == 0x5C and i + 1 < n:  # '\\'
            i += 2
            continue
        if bs[i] == q:
            return i + 1
        i += 1
    return n


def _strip_comments_quote_aware(text: String) -> String:
    var bs = text.as_bytes()
    var n = len(bs)
    var out = String("")
    var i = 0
    while i < n:
        var c = bs[i]
        if c == 0x22 or c == 0x27:  # '"' or "'"
            var q_end = _skip_quoted_bytes(bs, i)
            out.write(StringSpan(unsafe_from_utf8=bs[i:q_end]))
            i = q_end
            continue
        if c == 0x23:  # '#'
            while i < n and bs[i] != 0x0A:  # '\n'
                i += 1
            continue
        out.write(StringSpan(unsafe_from_utf8=bs[i : i + 1]))
        i += 1
    return out^


def parse_accesses_contract(
    clause_text: String,
    clause_span: TextSpan = TextSpan.unknown(),
) -> AccessContract:
    """Parses a Mojo 1.3.0 `__accesses(...)` clause into an `AccessContract`.

    Supports:
    - `none x`, `imm x` / `read x`, `mut x`, `take x`, `init x`, `deinit x`
    - Dotted field paths: `imm pair.first, mut pair.second`
    - Legacy string annotations:
      `"__unsafe_nested_origins_read_only"`, `"__unsafe_nested_origins_read_none"`

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1439-1466
    """
    var contract = AccessContract(has_contract=False, clause_span=clause_span)
    var stripped = _strip_comments_quote_aware(clause_text)
    var body = _strip_accesses_wrapper(stripped)
    if body.byte_length() == 0:
        return contract^

    var bs = body.as_bytes()
    var n = len(bs)
    var item_start = 0
    var nest = 0
    var i = 0
    while i <= n:
        var at_end = i == n
        if not at_end and (bs[i] == 0x22 or bs[i] == 0x27):  # '"' or "'"
            i = _skip_quoted_bytes(bs, i)
            continue
        if not at_end:
            var cb = bs[i]
            if cb == 0x28 or cb == 0x5B or cb == 0x7B:  # '(', '[', '{'
                nest += 1
                i += 1
                continue
            if cb == 0x29 or cb == 0x5D or cb == 0x7D:  # ')', ']', '}'
                if nest > 0:
                    nest -= 1
                i += 1
                continue
            if cb != 0x2C or nest > 0:  # ','
                i += 1
                continue
        var tr = _trim_slice(bs, item_start, i)
        item_start = i + 1
        i += 1
        if tr[1] <= tr[0]:
            continue
        var item = _str_from_slice(bs, tr[0], tr[1])
        var q = _strip_quotes(item)
        if q[1]:
            if q[0] == "__unsafe_nested_origins_read_only":
                contract.has_contract = True
                contract.nested_read_only = True
                continue
            if q[0] == "__unsafe_nested_origins_read_none":
                contract.has_contract = True
                contract.nested_read_none = True
                contract.nested_read_only = True
                continue
            contract.parse_error = String(
                t"unsupported __accesses annotation '{q[0]}'"
            )
            continue

        # Split `<perm> <path>` on first whitespace run.
        var ibs = item.as_bytes()
        var sp_pos = -1
        for k in range(len(ibs)):
            if _is_ws(ibs[k]):
                sp_pos = k
                break
        if sp_pos < 0:
            contract.parse_error = String(
                t"invalid __accesses entry '{item}'; expected '<perm> <origin>'"
            )
            continue
        var perm_str = _str_from_slice(ibs, 0, sp_pos)
        var ptr = _trim_slice(ibs, sp_pos, len(ibs))
        var path_str = _str_from_slice(ibs, ptr[0], ptr[1])
        var kind_opt = _parse_access_keyword(perm_str)
        if not kind_opt:
            contract.parse_error = String(
                t"unknown access permission '{perm_str}' in '__accesses'"
            )
            continue
        if path_str.byte_length() == 0:
            contract.parse_error = String(
                t"missing origin path after '{perm_str}' in '__accesses'"
            )
            continue
        # Validate dotted identifier / element path strictly without trimming around '.'.
        var pbs = path_str.as_bytes()
        var pn = len(pbs)
        var pi = 0
        var valid_segs = False
        while pi < pn:
            if not _is_valid_ident_start_byte(pbs[pi]):
                valid_segs = False
                break
            pi += 1
            while pi < pn and _is_valid_ident_cont_byte(pbs[pi]):
                pi += 1
            while pi < pn and pbs[pi] == 0x5B:  # '['
                var delim_stack = List[UInt8]()
                var closed = False
                while pi < pn:
                    if pbs[pi] == 0x22 or pbs[pi] == 0x27:
                        pi = _skip_quoted_bytes(pbs, pi)
                        continue
                    var cb = pbs[pi]
                    if cb == 0x5B:  # '['
                        delim_stack.append(UInt8(0x5D))
                    elif cb == 0x28:  # '('
                        delim_stack.append(UInt8(0x29))
                    elif cb == 0x7B:  # '{'
                        delim_stack.append(UInt8(0x7D))
                    elif cb == 0x5D or cb == 0x29 or cb == 0x7D:
                        if (
                            len(delim_stack) == 0
                            or delim_stack[len(delim_stack) - 1] != cb
                        ):
                            break
                        _ = delim_stack.pop()
                        if len(delim_stack) == 0:
                            pi += 1
                            closed = True
                            break
                    pi += 1
                if not closed:
                    pi = pn + 1
                    break
            if pi > pn:
                valid_segs = False
                break
            if pi == pn:
                valid_segs = True
                break
            if pbs[pi] != 0x2E:  # '.'
                valid_segs = False
                break
            pi += 1
            valid_segs = False
        if not valid_segs:
            contract.parse_error = String(
                t"invalid origin path '{path_str}' in '__accesses'"
            )
            continue
        contract.add_entry(path_str, kind_opt.value(), OriginRef.INVALID, clause_span)

    return contract^


def resolve_contract_origins(
    mut contract: AccessContract, named_origins: Dict[String, OriginRef]
):
    """Bind parsed single-segment origin-parameter entries to their `OriginRef`s.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1441-1466
    Separates named generic origin-parameter entries (`is_origin_param=True`)
    from argument-storage entries so storage and pointee accesses stay distinct.
    """
    if not contract.has_contract or len(named_origins) == 0:
        return
    for i in range(len(contract.entries)):
        if len(contract.entries[i].segments) == 1:
            if case .some(orig) = named_origins.find(contract.entries[i].path):
                if orig.is_valid():
                    contract.entries[i].origin = orig
                    contract.entries[i].is_origin_param = True


# ===-----------------------------------------------------------------------===#
# Access contract checking
# ===-----------------------------------------------------------------------===#


def _make_contract_diag(
    path: String,
    required: AccessKind,
    span: TextSpan,
    clause_span: TextSpan,
    diag_id: DiagId,
) -> Diagnostic:
    var notes = List[DiagNote]()
    if clause_span.file_path != "<unknown>" or clause_span.start_byte != 0:
        notes.append(DiagNote(String("access contract declared here"), clause_span))
    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1521-1523
    var msg = String(
        t"function access contract does not permit {required.verb_str()}"
        t" origin '{path}'"
    )
    return Diagnostic(
        diag_id,
        Severity.ERROR,
        String("E_ACCESS_CONTRACT_VIOLATION"),
        msg,
        span,
        notes,
        depends_on_indeterminate=False,
    )


def check_access_contract(
    contract: AccessContract,
    path: String,
    required: AccessKind,
    span: TextSpan,
    depends_on_indeterminate: Bool = False,
    diag_id: DiagId = DiagId(0),
) -> Optional[Diagnostic]:
    """Checks one access `(path, required)` against `contract`.

    Suppresses diagnostics when `depends_on_indeterminate` or
    `contract.is_indeterminate` is True.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1487-1529
    """
    if not contract.has_contract:
        return None
    if depends_on_indeterminate or contract.is_indeterminate:
        return None
    if required == AccessKind.NONE:
        return None
    if contract.allows_access(path, required):
        return None
    return Optional(
        _make_contract_diag(
            path, required, span, contract.clause_span, diag_id
        )
    )


def _origin_matches_entry(
    table: OriginTable,
    allowed_ref: OriginRef,
    accessed_ref: OriginRef,
) -> Bool:
    """Walks `accessed_ref` parents to check containment under `allowed_ref`."""
    if not allowed_ref.is_valid() or not accessed_ref.is_valid():
        return False
    var cur = accessed_ref
    for _ in range(32):
        if cur == allowed_ref:
            return True
        if case .some(rec) = table.get(cur):
            if (
                rec.kind == OriginKind.INTERIOR
                or rec.kind == OriginKind.ORIGIN_ELEMENT
                or rec.kind == OriginKind.WITNESS_ORIGIN
            ):
                cur = rec.parent
                continue
        break
    return False


def check_access_contract_origin(
    contract: AccessContract,
    table: OriginTable,
    accessed_origin: OriginRef,
    origin_label: String,
    required: AccessKind,
    span: TextSpan,
    depends_on_indeterminate: Bool = False,
    diag_id: DiagId = DiagId(0),
) -> Optional[Diagnostic]:
    """Checks an `OriginRef` access against `contract` entries carrying origins.

    Distributes over `OriginKind.UNION` and skips `EMPTY`/`UNTRACKED`/`ANY`/`STATIC`.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1494-1528
    """
    if (
        not contract.has_contract
        or depends_on_indeterminate
        or contract.is_indeterminate
        or required == AccessKind.NONE
        or not accessed_origin.is_valid()
    ):
        return None

    var stack = List[OriginRef]()
    stack.append(accessed_origin)
    var steps = 0
    while len(stack) > 0 and steps < 64:
        steps += 1
        var cur = stack.pop()
        if not cur.is_valid():
            continue
        if case .some(rec) = table.get(cur):
            if rec.kind == OriginKind.UNION:
                var mems = table.get_members(cur)
                for mi in range(len(mems)):
                    stack.append(mems[mi])
                continue
            if (
                rec.kind == OriginKind.EMPTY
                or rec.kind == OriginKind.UNTRACKED
                or rec.kind == OriginKind.ANY
                or rec.kind == OriginKind.STATIC
            ):
                continue

        # Check if any contract entry applies to `cur` via origin lineage.
        var root_matches = False
        var permitted = False
        var matched_label = origin_label
        for ei in range(len(contract.entries)):
            ref ent = contract.entries[ei]
            if not ent.origin.is_valid():
                continue
            var same_root = _origin_matches_entry(
                table, ent.origin, cur
            ) or _origin_matches_entry(table, cur, ent.origin)
            if not same_root:
                continue
            root_matches = True
            if ent.path.byte_length() > 0:
                matched_label = ent.path
            if (
                _origin_matches_entry(table, ent.origin, cur)
                and ent.kind.allows(required)
            ):
                permitted = True
                break
        if root_matches and not permitted:
            return Optional(
                _make_contract_diag(
                    matched_label, required, span, contract.clause_span, diag_id
                )
            )
    return None
